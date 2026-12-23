#include "gpu_model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include <cuda_runtime.h>
#include <sys/mman.h>

#include "../cuda/exl3_gemv.hpp"
#include "../cuda/ops.hpp"
#include "../model/ngram.hpp"
#include "../quant/fp16.hpp"

namespace xxq {

namespace {
constexpr size_t kArenaFloats = 12u * 1024u * 1024u;  // 48 MiB activation bump arena
inline void cuda_ok(cudaError_t e, const char* what) { cuda::check_cuda(e, what); }
inline bool is_bf16(const TensorRef& t) { return t.dtype == "BF16"; }
}  // namespace

GpuModel::GpuModel(const ModelWeights& w, int expert_cache_slots, int64_t max_context_tokens,
                   int ram_expert_slots, const std::string& kv_path) : W_(w) {
    H_ = W_.cfg.hc_count;
    D_ = W_.cfg.hidden_size;
    if (W_.cfg.hidden_size != 2048) throw std::runtime_error("GpuModel currently expects hidden_size 2048");
    exp_slots_ = std::max(1, expert_cache_slots);
    max_context_tokens_ = std::max<int64_t>(8, max_context_tokens);
    kv_dim_ = W_.cfg.num_key_value_heads * W_.cfg.head_dim;
    pooled_blocks_cap_ = (uint64_t)(max_context_tokens_ / W_.cfg.indexer_compress_ratio + 2);
    gpu_kv_cap_ = (int)std::min<int64_t>(max_context_tokens_, 8192);
    if (const char* e = std::getenv("XXQ_GPU_KV_TOKENS")) {
        int v = std::atoi(e);
        gpu_kv_cap_ = std::max(0, std::min(v, (int)max_context_tokens_));
    }
    qsa_slot_.assign(W_.cfg.num_hidden_layers, -1);
    n_qsa_ = 0;
    for (int i = 0; i < W_.cfg.num_hidden_layers; ++i)
        if (W_.layers[i].is_full) qsa_slot_[i] = n_qsa_++;
    {
        std::string kp = kv_path;
        if (kp.empty()) {
            const char* e = std::getenv("XXQ_KV_FILE");
            kp = e ? e : "/tmp/opencode/xxq_kv.bin";
        }
        int cache_blocks = 8192;
        if (const char* e = std::getenv("XXQ_KV_CACHE_BLOCKS")) cache_blocks = std::atoi(e);
        kv_.open(kp, n_qsa_, kv_dim_, max_context_tokens_, W_.cfg.indexer_head_dim, cache_blocks);
    }
    // rotary inv_freq
    inv_freq_len_ = W_.cfg.rotary_dim / 2;
    std::vector<float> inv(inv_freq_len_);
    for (int i = 0; i < inv_freq_len_; ++i)
        inv[i] = (float)(1.0 / std::pow(W_.cfg.rope_theta, (2.0 * i) / (double)W_.cfg.rotary_dim));
    cuda_ok(cudaMalloc(&inv_freq_dev_, inv.size() * sizeof(float)), "cudaMalloc inv_freq");
    vram_bytes_ += inv.size() * sizeof(float);
    cuda_ok(cudaMemcpy(inv_freq_dev_, inv.data(), inv.size() * sizeof(float), cudaMemcpyHostToDevice),
             "copy inv_freq");

    upload_sections();

    exl3_ws_bytes_ = cuda::exl3_gemv_workspace_bytes(8192, 8192, 1);
    cuda_ok(cudaMalloc(&exl3_ws_, exl3_ws_bytes_), "cudaMalloc exl3 ws");
    cuda_ok(cudaMemset(exl3_ws_, 0, exl3_ws_bytes_), "zero exl3 ws");
    vram_bytes_ += exl3_ws_bytes_;

    arena_floats_ = kArenaFloats;
    cuda_ok(cudaMalloc(&arena_, arena_floats_ * sizeof(float)), "cudaMalloc arena");
    vram_bytes_ += arena_floats_ * sizeof(float);

    alloc_state();

    // Disk KV gather/upload staging and per-QSA-layer writeback staging.
    kv_tmp_dev_.assign((size_t)n_qsa_, nullptr);
    kv_tmp_pin_.assign((size_t)n_qsa_, nullptr);
    pooled_tmp_dev_.assign((size_t)n_qsa_, nullptr);
    pooled_tmp_pin_.assign((size_t)n_qsa_, nullptr);
    pooled_pending_block_.assign((size_t)n_qsa_, -1);
    for (int s = 0; s < n_qsa_; ++s) {
        size_t kvb = (size_t)2 * kv_dim_ * sizeof(uint16_t);
        cuda_ok(cudaMalloc(&kv_tmp_dev_[s], kvb), "cudaMalloc kv tmp");
        cuda_ok(cudaHostAlloc(&kv_tmp_pin_[s], kvb, cudaHostAllocDefault), "cudaHostAlloc kv tmp");
        vram_bytes_ += kvb;
        size_t pb = (size_t)W_.cfg.indexer_head_dim * sizeof(uint16_t);
        cuda_ok(cudaMalloc(&pooled_tmp_dev_[s], pb), "cudaMalloc pooled tmp");
        cuda_ok(cudaHostAlloc(&pooled_tmp_pin_[s], pb, cudaHostAllocDefault), "cudaHostAlloc pooled tmp");
        vram_bytes_ += pb;
    }
    gather_cap_tokens_ = std::max(2060, W_.cfg.indexer_block_topk * W_.cfg.indexer_compress_ratio + 16);
    if (gather_cap_tokens_ < W_.cfg.indexer_sparse_threshold + 16)
        gather_cap_tokens_ = W_.cfg.indexer_sparse_threshold + 16;
    {
        size_t gbytes = (size_t)gather_cap_tokens_ * kv_dim_ * sizeof(uint16_t);
        cuda_ok(cudaMalloc(&gather_k_dev_, gbytes), "cudaMalloc gather k");
        cuda_ok(cudaMalloc(&gather_v_dev_, gbytes), "cudaMalloc gather v");
        cuda_ok(cudaHostAlloc(&gather_k_pin_, gbytes, cudaHostAllocDefault), "cudaHostAlloc gather k");
        cuda_ok(cudaHostAlloc(&gather_v_pin_, gbytes, cudaHostAllocDefault), "cudaHostAlloc gather v");
        cuda_ok(cudaHostAlloc(&indices_pin_, (size_t)gather_cap_tokens_ * sizeof(int32_t),
                              cudaHostAllocDefault), "cudaHostAlloc indices");
        vram_bytes_ += gbytes * 2;
    }

    exp_record_size_ = W_.pack.expert_record_size;
    if (exp_record_size_ == 0) throw std::runtime_error("expert record size missing");
    size_t cache_bytes = (size_t)exp_slots_ * (size_t)exp_record_size_;
    cuda_ok(cudaMalloc(&exp_cache_dev_, cache_bytes), "cudaMalloc expert cache");
    vram_bytes_ += cache_bytes;
    exp_staging_.resize((size_t)exp_record_size_);
    exp_keys_.assign((size_t)exp_slots_, -1);
    exp_lru_.clear();
    exp_loaded_ = 0;

    ram_slots_ = std::max(0, ram_expert_slots);
    if (ram_slots_ > 0) {
        ram_bytes_ = (size_t)ram_slots_ * (size_t)exp_record_size_;
        ram_cache_ = (uint8_t*)mmap(nullptr, ram_bytes_, PROT_READ | PROT_WRITE,
                                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (ram_cache_ == MAP_FAILED) {
            ram_cache_ = nullptr;
            throw std::runtime_error("mmap RAM expert cache failed");
        }
        madvise(ram_cache_, ram_bytes_, MADV_HUGEPAGE);
        ram_keys_.assign((size_t)ram_slots_, -1);
        ram_lru_.clear();
        cuda_ok(cudaHostAlloc(&pin_stage_, (size_t)exp_record_size_, cudaHostAllocDefault),
                "cudaHostAlloc expert staging");
    }
    cuda_ok(cudaHostAlloc(&route_pin_, 128, cudaHostAllocDefault), "cudaHostAlloc route staging");

    reset();
}

GpuModel::~GpuModel() {
    if (dense_dev_) cudaFree(dense_dev_);
    if (lmhead_dev_) cudaFree(lmhead_dev_);
    if (arena_) cudaFree(arena_);
    if (exl3_ws_) cudaFree(exl3_ws_);
    if (inv_freq_dev_) cudaFree(inv_freq_dev_);
    if (ple_conv_state_) cudaFree(ple_conv_state_);
    for (auto& s : state_dev_) {
        if (s.conv) cudaFree(s.conv);
        if (s.gdn) cudaFree(s.gdn);
        if (s.k_cache) cudaFree(s.k_cache);
        if (s.v_cache) cudaFree(s.v_cache);
        if (s.pooled) cudaFree(s.pooled);
        if (s.raw_block) cudaFree(s.raw_block);
    }
    if (exp_cache_dev_) cudaFree(exp_cache_dev_);
    if (ram_cache_) munmap(ram_cache_, ram_bytes_);
    if (pin_stage_) cudaFreeHost(pin_stage_);
    if (route_pin_) cudaFreeHost(route_pin_);
    for (auto* p : kv_tmp_dev_) if (p) cudaFree(p);
    for (auto* p : kv_tmp_pin_) if (p) cudaFreeHost(p);
    for (auto* p : pooled_tmp_dev_) if (p) cudaFree(p);
    for (auto* p : pooled_tmp_pin_) if (p) cudaFreeHost(p);
    if (gather_k_dev_) cudaFree(gather_k_dev_);
    if (gather_v_dev_) cudaFree(gather_v_dev_);
    if (gather_k_pin_) cudaFreeHost(gather_k_pin_);
    if (gather_v_pin_) cudaFreeHost(gather_v_pin_);
    if (indices_pin_) cudaFreeHost(indices_pin_);
}

void GpuModel::upload_sections() {
    auto upload = [&](const std::string& name, uint8_t** out_dev, size_t& out_size) {
        const PackSection& sec = W_.pack.section(name);
        out_size = (size_t)sec.size;
        cuda_ok(cudaMalloc(out_dev, out_size), ("cudaMalloc section " + name).c_str());
        vram_bytes_ += out_size;
        std::vector<uint8_t> buf(std::min<size_t>(out_size, 8u << 20));
        size_t done = 0;
        while (done < out_size) {
            size_t n = std::min<size_t>(buf.size(), out_size - done);
            W_.file.pread(buf.data(), n, sec.offset + done);
            cuda_ok(cudaMemcpy(*out_dev + done, buf.data(), n, cudaMemcpyHostToDevice),
                     ("upload section " + name).c_str());
            done += n;
        }
    };
    upload("dense", &dense_dev_, dense_size_);
    upload("lm_head", &lmhead_dev_, lmhead_size_);
}

void GpuModel::alloc_state() {
    const ModelConfig& cfg = W_.cfg;
    state_dev_.resize(cfg.num_hidden_layers);
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        if (W_.layers[i].is_full) {
            size_t kv_count = (size_t)std::max(1, gpu_kv_cap_) * (size_t)kv_dim_;
            size_t kv_bytes = kv_count * 2;
            size_t pool_bytes = (size_t)pooled_blocks_cap_ * (size_t)cfg.indexer_head_dim * 2;
            size_t raw_bytes = (size_t)4 * (size_t)cfg.indexer_head_dim * 2;
            cuda_ok(cudaMalloc(&state_dev_[i].k_cache, kv_bytes), "cudaMalloc qsa k cache");
            cuda_ok(cudaMalloc(&state_dev_[i].v_cache, kv_bytes), "cudaMalloc qsa v cache");
            cuda_ok(cudaMalloc(&state_dev_[i].pooled, pool_bytes), "cudaMalloc qsa pooled");
            cuda_ok(cudaMalloc(&state_dev_[i].raw_block, raw_bytes), "cudaMalloc qsa raw block");
            vram_bytes_ += kv_bytes * 2 + pool_bytes + raw_bytes;
            continue;
        }
        int conv_dim = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim +
                       cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        size_t conv_bytes = (size_t)conv_dim * cfg.linear_conv_kernel_dim * 2;
        size_t gdn_bytes = (size_t)cfg.linear_num_value_heads * cfg.linear_key_head_dim *
                           cfg.linear_value_head_dim * 2;
        cuda_ok(cudaMalloc(&state_dev_[i].conv, conv_bytes), "cudaMalloc gdn conv state");
        cuda_ok(cudaMalloc(&state_dev_[i].gdn, gdn_bytes), "cudaMalloc gdn recurrent state");
        vram_bytes_ += conv_bytes + gdn_bytes;
    }
    if (W_.has_ple) {
        int win = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
        size_t bytes = (size_t)H_ * D_ * win * 2;
        cuda_ok(cudaMalloc(&ple_conv_state_, bytes), "cudaMalloc ple conv state");
        vram_bytes_ += bytes;
    }
}

void GpuModel::reset() {
    const ModelConfig& cfg = W_.cfg;
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        if (state_dev_[i].conv) {
            cuda_ok(cudaMemset(state_dev_[i].conv, 0,
                               (size_t)(2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim +
                                        cfg.linear_num_value_heads * cfg.linear_value_head_dim) *
                                   cfg.linear_conv_kernel_dim * 2),
                     "memset conv");
        }
        if (state_dev_[i].gdn) {
            cuda_ok(cudaMemset(state_dev_[i].gdn, 0,
                               (size_t)cfg.linear_num_value_heads * cfg.linear_key_head_dim *
                                   cfg.linear_value_head_dim * 2),
                     "memset gdn");
        }
    }
    if (ple_conv_state_) {
        int win = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
        cuda_ok(cudaMemset(ple_conv_state_, 0, (size_t)H_ * D_ * win * 2), "memset ple");
    }
    ple_ids_[0] = cfg.eos_token_id;
    ple_ids_[1] = cfg.eos_token_id;
    kv_.reset_session();
    for (auto& b : pooled_pending_block_) b = -1;
    kv_deferred_pos_ = -1;
    cache_len_ = 0;
}

float* GpuModel::alloc_f32(int n) {
    size_t nn = (size_t)((n + 31) / 32 * 32);
    if (arena_used_ + nn > arena_floats_) throw std::runtime_error("GPU arena exhausted");
    float* p = arena_ + arena_used_;
    arena_used_ += nn;
    return p;
}

uint8_t* GpuModel::tensor_dev_ptr(const TensorRef& t) const {
    if (!t.valid) throw std::runtime_error("invalid tensor ref");
    const PackSection& sec = W_.pack.section(t.section);
    uint8_t* base = nullptr;
    if (t.section == "dense") base = dense_dev_;
    else if (t.section == "lm_head") base = lmhead_dev_;
    else throw std::runtime_error("section not uploaded to VRAM: " + t.section);
    return base + (t.offset - sec.offset);
}

const uint16_t* GpuModel::tensor_dev_u16(const TensorRef& t) const {
    return reinterpret_cast<const uint16_t*>(tensor_dev_ptr(t));
}

const uint16_t* GpuModel::exl3_ptr(const std::string& section, uint64_t abs_off) const {
    const PackSection& sec = W_.pack.section(section);
    uint8_t* base = nullptr;
    if (section == "dense") base = dense_dev_;
    else if (section == "lm_head") base = lmhead_dev_;
    else throw std::runtime_error("section not uploaded to VRAM: " + section);
    return reinterpret_cast<const uint16_t*>(base + (abs_off - sec.offset));
}

uint8_t* GpuModel::expert_slot_base(int layer, int expert) {
    int64_t key = (int64_t)layer * 100000 + expert;
    int slot = -1;
    for (int s = 0; s < exp_slots_; ++s) {
        if (exp_keys_[(size_t)s] == key) { slot = s; break; }
    }
    if (slot >= 0) {
        exp_hits_++;
        auto it = std::find(exp_lru_.begin(), exp_lru_.end(), (int64_t)slot);
        if (it != exp_lru_.end()) exp_lru_.erase(it);
        exp_lru_.insert(exp_lru_.begin(), slot);
        return exp_cache_dev_ + (size_t)slot * exp_record_size_;
    }
    exp_misses_++;
    if ((int)exp_lru_.size() < exp_slots_) {
        for (int s = 0; s < exp_slots_; ++s)
            if (exp_keys_[(size_t)s] == -1) { slot = s; break; }
        if (slot < 0) throw std::runtime_error("expert cache free slot bug");
        exp_loaded_++;
    } else {
        slot = (int)exp_lru_.back();
        exp_lru_.pop_back();
        exp_keys_[(size_t)slot] = -1;
    }
    auto tl0 = std::chrono::steady_clock::now();
    uint64_t off = W_.pack.expert_offset(layer, expert);
    const size_t rec = (size_t)exp_record_size_;
    uint8_t* base = exp_cache_dev_ + (size_t)slot * rec;
    const uint8_t* src = nullptr;
    // Host RAM cache lookup / fill.
    int rslot = -1;
    if (ram_slots_ > 0) {
        for (int s = 0; s < ram_slots_; ++s)
            if (ram_keys_[(size_t)s] == key) { rslot = s; break; }
        if (rslot >= 0) {
            ram_hits_++;
            auto it = std::find(ram_lru_.begin(), ram_lru_.end(), (int64_t)rslot);
            if (it != ram_lru_.end()) ram_lru_.erase(it);
            ram_lru_.insert(ram_lru_.begin(), rslot);
        } else {
            ram_misses_++;
            if ((int)ram_lru_.size() < ram_slots_) {
                for (int s = 0; s < ram_slots_; ++s)
                    if (ram_keys_[(size_t)s] == -1) { rslot = s; break; }
            } else {
                rslot = (int)ram_lru_.back();
                ram_lru_.pop_back();
                ram_keys_[(size_t)rslot] = -1;
            }
            uint8_t* dst = ram_cache_ + (size_t)rslot * rec;
            W_.file.pread(dst, rec, off);
            ram_keys_[(size_t)rslot] = key;
            ram_lru_.insert(ram_lru_.begin(), rslot);
        }
        src = ram_cache_ + (size_t)rslot * rec;
        if (pin_stage_) {
            std::memcpy(pin_stage_, src, rec);
            cuda_ok(cudaMemcpy(base, pin_stage_, rec, cudaMemcpyHostToDevice), "copy expert record");
        } else {
            cuda_ok(cudaMemcpy(base, src, rec, cudaMemcpyHostToDevice), "copy expert record");
        }
    } else {
        W_.file.pread(exp_staging_.data(), rec, off);
        cuda_ok(cudaMemcpy(base, exp_staging_.data(), rec, cudaMemcpyHostToDevice), "copy expert record");
    }
    exp_load_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
    exp_keys_[(size_t)slot] = key;
    exp_lru_.insert(exp_lru_.begin(), slot);
    return base;
}

void GpuModel::gemv_exl3_ptrs(const uint16_t* tr, const uint16_t* suh, const uint16_t* svh, int kt,
                              int nt, int words16, const float* x, float* y, int round_half_out) {
    int n_in = kt * 16, n_out = nt * 16;
    cuda::exl3_gemv(tr, suh, svh, kt, nt, words16, x, n_in, y, n_out, 1, exl3_ws_, 0);
    if (round_half_out) cuda::round_half_f32(y, y, n_out);
}

void GpuModel::gemv_exl3_dense(const Exl3Ref& r, const std::string& section, const float* x, float* y,
                               int round_half_out) {
    if (!r.valid) throw std::runtime_error("invalid EXL3 ref");
    gemv_exl3_ptrs(exl3_ptr(section, r.trellis_off), exl3_ptr(section, r.suh_off),
                   exl3_ptr(section, r.svh_off), r.kt, r.nt, r.words16, x, y, round_half_out);
}

void GpuModel::ple_prepare_emb(int64_t token, float* emb_dev) {
    const ModelConfig& cfg = W_.cfg;
    const int head_dim = 128;
    const int num_heads = 16;
    const int ple_dim = cfg.ple_embed_dim;
    if (W_.pack.ple_row_bytes != 66) throw std::runtime_error("PLE row bytes changed");
    int64_t hist[3] = {ple_ids_[0], ple_ids_[1], token};
    std::vector<int64_t> uids;
    ngram::compute_uids(hist, cfg.ngram_size, cfg.heads_per_ngram,
                        W_.ple.aux.layer_multipliers.data(), W_.ple.aux.head_offsets.data(),
                        W_.ple.aux.head_vocab_sizes.data(), cfg.eos_token_id, uids);
    std::vector<uint16_t> words(W_.pack.ple_row_bytes / 2);
    std::vector<float> emb((size_t)ple_dim);
    std::vector<uint16_t> row_bits;
    for (int h = 0; h < num_heads; ++h) {
        int64_t uid = uids[h];
        uint64_t shard = (uint64_t)uid / W_.pack.ple_rows_per_shard;
        uint64_t row = (uint64_t)uid % W_.pack.ple_rows_per_shard;
        W_.file.pread(words.data(), words.size() * 2, W_.pack.ple_row_offset((int)shard, row));
        ngram::decode_row(words.data(), W_.ple.aux.head_bias.data() + (size_t)h * head_dim, head_dim, 4,
                          row_bits);
        for (int d = 0; d < head_dim; ++d) emb[(size_t)h * head_dim + d] = f16_to_f32(row_bits[d]);
    }
    ple_ids_[0] = ple_ids_[1];
    ple_ids_[1] = token;
    cuda_ok(cudaMemcpy(emb_dev, emb.data(), emb.size() * sizeof(float), cudaMemcpyHostToDevice),
             "copy ple emb");
}

void GpuModel::hc_mix_gpu(const HCWeights& hc, const float* streams, bool combine, float* post_dev,
                          float* mixed_dev) {
    const int hc_dim = H_ * D_;
    float* normed = alloc_f32(hc_dim);
    const uint16_t* norm_w = tensor_dev_u16(hc.hc_norm);
    cuda::rms_norm(streams, norm_w, is_bf16(hc.hc_norm), normed, H_, D_, H_, 1.0f,
                   (float)W_.cfg.rms_norm_eps, 1, false);
    int rank = (int)hc.down.shape[0];
    if ((int)hc.down.shape[1] != hc_dim) throw std::runtime_error("hc down shape");
    float* dm = alloc_f32(rank);
    cuda::matvec_raw(tensor_dev_u16(hc.down), is_bf16(hc.down), normed, dm, rank, hc_dim);
    cuda::silu_div(dm, dm, rank, (float)H_);
    float* g = alloc_f32(hc_dim);
    cuda::matvec_raw(tensor_dev_u16(hc.up), is_bf16(hc.up), dm, g, hc_dim, rank);
    cuda::hc_mixed(normed, g, mixed_dev, H_, D_);
    if (combine) {
        if (!hc.inject.valid) throw std::runtime_error("hc inject missing");
        float* dinj = alloc_f32(H_);
        cuda::matvec_raw(tensor_dev_u16(hc.inject), is_bf16(hc.inject), normed, dinj, H_, hc_dim);
        cuda::hc_post(dinj, post_dev, H_);
    }
}

void GpuModel::gdn_layer_gpu(const LayerWeights& lw, LayerStateDev& ls, const float* x_half, float* out) {
    const ModelConfig& cfg = W_.cfg;
    const int nk = cfg.linear_num_key_heads, nv = cfg.linear_num_value_heads;
    const int kd = cfg.linear_key_head_dim, vd = cfg.linear_value_head_dim;
    const int channels = 2 * nk * kd + nv * vd;
    const int zn = nv * vd;
    float* qkv = alloc_f32(channels);
    gemv_exl3_dense(lw.gdn.in_qkv, "dense", x_half, qkv, 0);
    float* z = alloc_f32(zn);
    gemv_exl3_dense(lw.gdn.in_z, "dense", x_half, z, 0);
    float* b = alloc_f32(nv);
    cuda::matvec_raw(tensor_dev_u16(lw.gdn.in_b), is_bf16(lw.gdn.in_b), x_half, b, nv, D_);
    float* a = alloc_f32(nv);
    cuda::matvec_raw(tensor_dev_u16(lw.gdn.in_a), is_bf16(lw.gdn.in_a), x_half, a, nv, D_);
    float* beta = alloc_f32(nv);
    float* gv = alloc_f32(nv);
    cuda::gdn_beta_g(b, a, tensor_dev_u16(lw.gdn.dt_bias), tensor_dev_u16(lw.gdn.a_log), beta, gv,
                     nv);
    float* conv_out = alloc_f32(channels);
    cuda::gdn_conv_step(qkv, tensor_dev_u16(lw.gdn.conv1d), ls.conv, conv_out, channels,
                        cfg.linear_conv_kernel_dim);
    float* core = alloc_f32(zn);
    cuda::gdn_recurrence(conv_out, gv, beta, ls.gdn, core, nk, nv, kd, vd);
    float* norm_half = alloc_f32(zn);
    cuda::gated_rms_norm_sigmoid(core, tensor_dev_u16(lw.gdn.norm), z, norm_half, nv, vd,
                                 (float)cfg.rms_norm_eps);
    gemv_exl3_dense(lw.gdn.out_proj, "dense", norm_half, out, 0);
}

void GpuModel::gather_qsa_kv_to_device(int slot, const int32_t* tokens, int n_tokens) {
    if (n_tokens > gather_cap_tokens_) throw std::runtime_error("QSA gather capacity exceeded");
    kv_.gather(slot, tokens, n_tokens, gather_k_pin_, gather_v_pin_);
    const size_t bytes = (size_t)n_tokens * (size_t)kv_dim_ * sizeof(uint16_t);
    cuda_ok(cudaMemcpyAsync(gather_k_dev_, gather_k_pin_, bytes, cudaMemcpyHostToDevice, 0),
             "qsa gather k h2d");
    cuda_ok(cudaMemcpyAsync(gather_v_dev_, gather_v_pin_, bytes, cudaMemcpyHostToDevice, 0),
             "qsa gather v h2d");
}

void GpuModel::flush_kv_disk() {
    bool any = (kv_deferred_pos_ >= 0);
    for (int64_t b : pooled_pending_block_)
        if (b >= 0) any = true;
    if (!any) return;
    cuda_ok(cudaStreamSynchronize(0), "kv flush sync");
    if (kv_deferred_pos_ >= 0) {
        for (int s = 0; s < n_qsa_; ++s)
            kv_.append_token(s, kv_deferred_pos_, kv_tmp_pin_[s], kv_tmp_pin_[s] + kv_dim_);
        kv_deferred_pos_ = -1;
    }
    for (int s = 0; s < n_qsa_; ++s) {
        if (pooled_pending_block_[s] >= 0) {
            kv_.write_pooled(s, pooled_pending_block_[s], pooled_tmp_pin_[s]);
            pooled_pending_block_[s] = -1;
        }
    }
}

void GpuModel::qsa_layer_gpu(const LayerWeights& lw, LayerStateDev& ls, const float* x_half,
                             int64_t pos, float* out) {
    const ModelConfig& cfg = W_.cfg;
    const int qh = cfg.num_attention_heads, kvh = cfg.num_key_value_heads, hd = cfg.head_dim;
    const int qdim = qh * hd, kvdim = kvh * hd;
    const int ih = cfg.indexer_n_heads, id = cfg.indexer_head_dim;
    const int cr = cfg.indexer_compress_ratio;
    const float eps = (float)cfg.rms_norm_eps;
    const int layer_idx = (int)(&ls - state_dev_.data());
    const int slot = qsa_slot_.at(layer_idx);
    const bool use_gpu_kv = ((pos + 1) <= gpu_kv_cap_);

    // --- indexer planes ----------------------------------------------------------------
    float* qk = alloc_f32((ih + 1) * id);
    gemv_exl3_dense(lw.qsa.index_qk, "dense", x_half, qk, 1);
    // raw_k = last 128 columns of the half-rounded index_qk projection; current block slot
    cuda::store_half_bits(qk + (size_t)ih * id, ls.raw_block + (size_t)(pos % cr) * id, id);
    float* qln = alloc_f32((size_t)ih * id);
    cuda::rms_norm(qk, tensor_dev_u16(lw.qsa.q_layernorm), is_bf16(lw.qsa.q_layernorm), qln, ih, id,
                   1, 1.0f, eps, 0, true);
    float* qidx = alloc_f32((size_t)ih * id);
    cuda::rope_apply(qln, qidx, ih, id, cfg.rotary_dim, pos, inv_freq_dev_);
    if ((pos + 1) % cr == 0) {
        int64_t block_idx = pos / cr;
        if ((uint64_t)block_idx >= pooled_blocks_cap_)
            throw std::runtime_error("QSA pooled capacity exceeded (increase max_context_tokens)");
        float* mean = alloc_f32(id);
        cuda::pool_mean4(ls.raw_block, mean, id);
        float* pnorm = alloc_f32(id);
        cuda::rms_norm(mean, tensor_dev_u16(lw.qsa.k_layernorm), is_bf16(lw.qsa.k_layernorm), pnorm, 1,
                       id, 1, 1.0f, eps, 0, true);
        float* prope = alloc_f32(id);
        cuda::rope_apply(pnorm, prope, 1, id, cfg.rotary_dim, pos + 1 - cr, inv_freq_dev_);
        cuda::store_half_bits(prope, ls.pooled + (size_t)block_idx * id, id);
        // Queue the pooled sidecar disk write (flushed after this forward's stream sync).
        cuda_ok(cudaMemcpyAsync(pooled_tmp_pin_[slot], ls.pooled + (size_t)block_idx * id,
                                (size_t)id * sizeof(uint16_t), cudaMemcpyDeviceToHost, 0),
                 "pooled d2h");
        pooled_pending_block_[slot] = block_idx;
    }

    // --- main projections --------------------------------------------------------------
    float* qg = alloc_f32(qh * 2 * hd);
    gemv_exl3_dense(lw.qsa.q_proj, "dense", x_half, qg, 1);
    float* kp = alloc_f32(kvdim);
    gemv_exl3_dense(lw.qsa.k_proj, "dense", x_half, kp, 1);
    float* vp = alloc_f32(kvdim);
    gemv_exl3_dense(lw.qsa.v_proj, "dense", x_half, vp, 1);
    float* qraw = alloc_f32(qdim);
    float* gg = alloc_f32(qdim);
    cuda::deinterleave_qg(qg, qraw, gg, qh, hd);
    float* qrope = alloc_f32(qdim);
    cuda::norm_rope_fused(qraw, qrope, qh, hd, cfg.rotary_dim, tensor_dev_u16(lw.qsa.q_norm), 1.0f, eps,
                          pos, inv_freq_dev_);
    float* krope = alloc_f32(kvdim);
    cuda::norm_rope_fused(kp, krope, kvh, hd, cfg.rotary_dim, tensor_dev_u16(lw.qsa.k_norm), 1.0f, eps,
                          pos, inv_freq_dev_);

    if (use_gpu_kv) {
        cuda::store_half_bits(krope, ls.k_cache + (size_t)pos * kvdim, kvdim);
        cuda::store_half_bits(vp, ls.v_cache + (size_t)pos * kvdim, kvdim);
        // Queue K/V copy for the deferred disk append at the end of forward.
        cuda_ok(cudaMemcpyAsync(kv_tmp_pin_[slot], ls.k_cache + (size_t)pos * kvdim,
                                (size_t)kvdim * sizeof(uint16_t), cudaMemcpyDeviceToHost, 0),
                 "kv cache d2h k");
        cuda_ok(cudaMemcpyAsync(kv_tmp_pin_[slot] + kvdim, ls.v_cache + (size_t)pos * kvdim,
                                (size_t)kvdim * sizeof(uint16_t), cudaMemcpyDeviceToHost, 0),
                 "kv cache d2h v");
        kv_deferred_pos_ = pos;
    } else {
        cuda::store_half_bits(krope, kv_tmp_dev_[slot], kvdim);
        cuda::store_half_bits(vp, kv_tmp_dev_[slot] + kvdim, kvdim);
        cuda_ok(cudaMemcpyAsync(kv_tmp_pin_[slot], kv_tmp_dev_[slot],
                                (size_t)2 * kvdim * sizeof(uint16_t), cudaMemcpyDeviceToHost, 0),
                 "kv disk d2h");
        cuda_ok(cudaStreamSynchronize(0), "qsa kv d2h sync");
        kv_.append_token(slot, pos, kv_tmp_pin_[slot], kv_tmp_pin_[slot] + kvdim);
    }

    // --- token selection ---------------------------------------------------------------
    const int64_t visible = pos + 1;
    const bool sparse = visible > cfg.indexer_sparse_threshold;
    int n_tokens = 0;
    const int32_t* indices_dev = nullptr;
    if (!sparse) {
        n_tokens = (int)visible;
    } else {
        int64_t nb = visible / cr;
        if ((uint64_t)nb > pooled_blocks_cap_) throw std::runtime_error("QSA pooled nb capacity");
        float* bscores = alloc_f32((int)nb);
        cuda::qsa_block_scores(qidx, ls.pooled, (int)nb, ih, id, 1.0f / std::sqrt((float)id), bscores);
        int ksel = (int)std::min<int64_t>(cfg.indexer_block_topk, nb);
        int32_t* sel_dev = reinterpret_cast<int32_t*>(alloc_f32((ksel + 3) / 4 + 2));
        cuda::qsa_topk_blocks(bscores, (int)nb, ksel, sel_dev);
        int64_t tail = visible - nb * cr;
        n_tokens = (int)((int64_t)ksel * cr + tail);
        int32_t* idx_buf = reinterpret_cast<int32_t*>(alloc_f32((n_tokens + 3) / 4 + 2));
        cuda::qsa_expand_indices(sel_dev, ksel, (int)nb, (int)visible, cr, idx_buf, n_tokens);
        indices_dev = idx_buf;
    }

    const uint16_t* k_src = ls.k_cache;
    const uint16_t* v_src = ls.v_cache;
    const int32_t* attn_indices = indices_dev;
    if (!use_gpu_kv) {
        if (n_tokens > gather_cap_tokens_) throw std::runtime_error("QSA gather token capacity");
        std::vector<int32_t> host_tokens((size_t)n_tokens);
        if (!sparse) {
            for (int i = 0; i < n_tokens; ++i) host_tokens[(size_t)i] = i;
        } else {
            cuda_ok(cudaMemcpyAsync(indices_pin_, indices_dev, (size_t)n_tokens * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, 0),
                     "qsa indices d2h");
            cuda_ok(cudaStreamSynchronize(0), "qsa indices sync");
            std::memcpy(host_tokens.data(), indices_pin_, (size_t)n_tokens * sizeof(int32_t));
        }
        gather_qsa_kv_to_device(slot, host_tokens.data(), n_tokens);
        k_src = gather_k_dev_;
        v_src = gather_v_dev_;
        attn_indices = nullptr;
    }

    float* asc = alloc_f32(qh * n_tokens);
    float* aprobs = alloc_f32(qh * n_tokens);
    cuda::attn_scores(qrope, k_src, attn_indices, n_tokens, kvdim, qh, kvh, hd,
                      1.0f / std::sqrt((float)hd), asc);
    cuda::attn_softmax(asc, aprobs, n_tokens, qh);
    float* o_pre = alloc_f32(qdim);
    cuda::attn_pv(aprobs, v_src, attn_indices, n_tokens, kvdim, qh, kvh, hd, o_pre);
    cuda::sigmoid_gate_mul_half(o_pre, gg, qdim);
    gemv_exl3_dense(lw.qsa.o_proj, "dense", o_pre, out, 0);
}

void GpuModel::moe_layer_gpu(const LayerWeights& lw, int layer_idx, const float* x_half, float* out,
                             std::vector<int32_t>* sel_out) {
    static const bool mprof = std::getenv("XXQ_PROFILE") != nullptr;
    auto pnow = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double mt_route=0, mt_sel=0, mt_load=0, mt_pre=0, mt_experts=0, mt_shared=0;
    double t0 = pnow();
    const ModelConfig& cfg = W_.cfg;
    const int H = cfg.hidden_size, I = cfg.moe_intermediate_size;
    const int E = cfg.num_experts, K = cfg.num_experts_per_tok;
    float* logits = alloc_f32(E);
    cuda::matvec_raw(tensor_dev_u16(lw.moe.gate), is_bf16(lw.moe.gate), x_half, logits, E, H);
    // sel[K] and rw[K] in one contiguous 64B device block, copied once to pinned host memory.
    float* route_dev = alloc_f32(K + K);
    int32_t* sel_dev = reinterpret_cast<int32_t*>(route_dev);
    float* rw_dev = route_dev + K;
    cuda::moe_route(logits, E, K, sel_dev, rw_dev);
    double t1 = pnow(); mt_route += t1 - t0;
    cuda_ok(cudaMemcpyAsync(route_pin_, route_dev, (K + K) * 4, cudaMemcpyDeviceToHost, 0),
             "copy route async");
    cuda_ok(cudaStreamSynchronize(0), "sync route");
    double t2 = pnow(); mt_sel += t2 - t1;
    int32_t sel[64];
    float rw[64];
    std::memcpy(sel, route_pin_, K * sizeof(int32_t));
    std::memcpy(rw, route_pin_ + K * 4, K * sizeof(float));
    if (sel_out) sel_out->assign(sel, sel + K);
    float* routed = alloc_f32(H);
    cuda_ok(cudaMemset(routed, 0, H * sizeof(float)), "memset routed");

    const ExpertLayout& L = W_.pack.layout;
    const int kt_gu = H / 16, nt_gu = I / 16;
    const int kt_d = I / 16, nt_d = H / 16;
    // Pre-load all selected expert records before launching any compute so synchronous copies never
    // wait behind the GPU work of an earlier expert in this layer.
    uint8_t* bases[64];
    for (int k = 0; k < K; ++k) bases[k] = expert_slot_base(layer_idx, sel[k]);
    double t3 = pnow(); mt_load += t3 - t2;
    const bool grouped = (K <= 16 && kt_gu == 128 && nt_gu == 32 && kt_d == 32 && nt_d == 128);
    float* dy_all = nullptr;
    if (grouped) {
        // One launch for all experts' gate+up (fused activation H128 per block), then all down.
        cuda::MoeGateUpExpert gu[16];
        for (int k = 0; k < K; ++k) {
            uint8_t* base = bases[k];
            auto u16 = [&](uint64_t off) { return reinterpret_cast<const uint16_t*>(base + off); };
            gu[k].gate_trellis = u16(L.gate_trellis);
            gu[k].gate_suh = u16(L.gate_suh);
            gu[k].gate_svh = u16(L.gate_svh);
            gu[k].up_trellis = u16(L.up_trellis);
            gu[k].up_suh = u16(L.up_suh);
            gu[k].up_svh = u16(L.up_svh);
        }
        float* gu_gate = alloc_f32((size_t)K * I);
        float* gu_up = alloc_f32((size_t)K * I);
        cuda::moe_gate_up_grouped(gu, K, kt_gu, nt_gu, 4, x_half, gu_gate, gu_up, I, exl3_ws_, 0);
        cuda::silu_mul_half(gu_gate, gu_up, gu_gate, K * I);
        dy_all = alloc_f32((size_t)K * H);
        cuda::MoeDownExpert dn[16];
        for (int k = 0; k < K; ++k) {
            uint8_t* base = bases[k];
            auto u16 = [&](uint64_t off) { return reinterpret_cast<const uint16_t*>(base + off); };
            dn[k].down_trellis = u16(L.down_trellis);
            dn[k].down_suh = u16(L.down_suh);
            dn[k].down_svh = u16(L.down_svh);
            dn[k].x = gu_gate + (size_t)k * I;
            dn[k].y = dy_all + (size_t)k * H;
            (void)rw[k];
        }
        cuda::moe_down_grouped(dn, K, kt_d, nt_d, 2, exl3_ws_, 0);
    } else {
        for (int k = 0; k < K; ++k) {
            uint8_t* base = bases[k];
            auto u16 = [&](uint64_t off) { return reinterpret_cast<const uint16_t*>(base + off); };
            float* gy = alloc_f32(I);
            gemv_exl3_ptrs(u16(L.gate_trellis), u16(L.gate_suh), u16(L.gate_svh), kt_gu, nt_gu, 64, x_half,
                           gy, 1);
            float* uy = alloc_f32(I);
            gemv_exl3_ptrs(u16(L.up_trellis), u16(L.up_suh), u16(L.up_svh), kt_gu, nt_gu, 64, x_half, uy, 1);
            cuda::silu_mul_half(gy, uy, gy, I);
            float* dy = alloc_f32(H);
            gemv_exl3_ptrs(u16(L.down_trellis), u16(L.down_suh), u16(L.down_svh), kt_d, nt_d, 64, gy, dy,
                           0);
            cuda::weighted_add(routed, dy, rw[k], H);
        }
    }

    double t4 = pnow(); mt_experts += t4 - t3;
    float* sg = alloc_f32(1);
    cuda::matvec_raw(tensor_dev_u16(lw.moe.shared_gate), is_bf16(lw.moe.shared_gate), x_half, sg, 1, H);
    float* sgy = alloc_f32(I);
    gemv_exl3_dense(lw.moe.shared.gate, "dense", x_half, sgy, 1);
    float* suy = alloc_f32(I);
    gemv_exl3_dense(lw.moe.shared.up, "dense", x_half, suy, 1);
    cuda::silu_mul_half(sgy, suy, sgy, I);
    float* sdown = alloc_f32(H);
    gemv_exl3_dense(lw.moe.shared.down, "dense", sgy, sdown, 0);
    if (grouped)
        cuda::moe_weighted_finalize_grouped(dy_all, rw_dev, sdown, sg, out, H, K);
    else
        cuda::moe_finalize(routed, sdown, sg, out, H);
    if (mprof) cuda::check_cuda(cudaStreamSynchronize(0), "moe sync");
    double t5 = pnow(); mt_shared += t5 - t4;
    if (mprof) {
        std::fprintf(stderr, "moeprof[%d]: route=%.4f selcopy=%.4f load=%.4f experts=%.4f shared=%.4f total=%.4f\n",
                     layer_idx, mt_route, mt_sel, mt_load, mt_experts, mt_shared, t5 - t0);
    }
}

GpuModelResult GpuModel::forward(int64_t token, const GpuModelOptions& opt) {
    const ModelConfig& cfg = W_.cfg;
    if (token < 0 || token >= cfg.vocab_size) throw std::runtime_error("token out of range");
    if (cache_len_ >= max_context_tokens_)
        throw std::runtime_error("GpuModel max_context_tokens exceeded");
    const int64_t pos = cache_len_;
    arena_used_ = 0;
    static const bool prof = std::getenv("XXQ_PROFILE") != nullptr;
    auto pnow = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double t_ple = 0, t_hc = 0, t_gdn = 0, t_qsa = 0, t_moe = 0, t_apply = 0, t_head = 0;
    auto sync_if_prof = [&]() { if (prof) cudaStreamSynchronize(0); };
    GpuModelResult res;
    if (opt.trace) {
        res.trace.enabled = true;
        res.trace.layers.resize(cfg.num_hidden_layers);
    }

    auto emb = W_.embed_row(token);
    float* embed_dev = alloc_f32(D_);
    cuda_ok(cudaMemcpy(embed_dev, emb.data(), emb.size() * sizeof(float), cudaMemcpyHostToDevice),
             "copy embed");
    if (opt.trace) res.trace.embed = emb;
    float* streams = alloc_f32(H_ * D_);
    cuda::expand_streams(embed_dev, streams, H_, D_);
    if (!W_.has_ple && opt.trace) {
        // CPU trace captures expanded streams when no PLE layer exists.
    }

    auto cvt = [&](const float* dev, int n) {
        std::vector<float> v((size_t)n);
        cuda_ok(cudaMemcpy(v.data(), dev, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost), "trace copy");
        return v;
    };

    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        if (W_.has_ple && cfg.ple_before_layer(i)) {
            sync_if_prof(); double tp0 = pnow();
            float* emb_ple = alloc_f32(cfg.ple_embed_dim);
            ple_prepare_emb(token, emb_ple);
            float* key = alloc_f32(H_ * D_);
            cuda::matvec_raw(tensor_dev_u16(W_.ple.key_proj), is_bf16(W_.ple.key_proj), emb_ple, key,
                             H_ * D_, cfg.ple_embed_dim);
            cuda::round_half_f32(key, key, H_ * D_);
            float* value = alloc_f32(D_);
            cuda::matvec_raw(tensor_dev_u16(W_.ple.value_proj), is_bf16(W_.ple.value_proj), emb_ple,
                             value, D_, cfg.ple_embed_dim);
            cuda::round_half_f32(value, value, D_);
            float* key_n = alloc_f32(H_ * D_);
            cuda::rms_norm(key, tensor_dev_u16(W_.ple.norm_key), is_bf16(W_.ple.norm_key), key_n, H_, D_,
                           H_, 1.0f, (float)cfg.rms_norm_eps, 0, false);
            float* query_n = alloc_f32(H_ * D_);
            cuda::rms_norm(streams, tensor_dev_u16(W_.ple.norm_query), is_bf16(W_.ple.norm_query), query_n,
                           H_, D_, H_, 1.0f, (float)cfg.rms_norm_eps, 0, false);
            float* gated = alloc_f32(H_ * D_);
            cuda::ple_gate(key_n, query_n, value, gated, H_, D_, 1.0f / std::sqrt((float)D_));
            float* normed = alloc_f32(H_ * D_);
            cuda::rms_norm(gated, tensor_dev_u16(W_.ple.norm_conv), is_bf16(W_.ple.norm_conv), normed, H_,
                           D_, H_, 1.0f, (float)cfg.rms_norm_eps, 0, true);
            int win = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
            cuda::ple_conv_step(tensor_dev_u16(W_.ple.conv1d), ple_conv_state_, normed, gated, streams,
                                H_ * D_, win, cfg.ngram_size);
            sync_if_prof(); t_ple += pnow() - tp0;
            if (opt.trace) res.trace.streams_ple = cvt(streams, H_ * D_);
        }
        const LayerWeights& lw = W_.layers[i];
        GpuTraceLayer* lt = opt.trace ? &res.trace.layers[i] : nullptr;
        float* post = alloc_f32(H_);
        float* mixed = alloc_f32(D_);
        sync_if_prof(); double thc0 = pnow();
        hc_mix_gpu(lw.attn_hc, streams, true, post, mixed);
        sync_if_prof(); t_hc += pnow() - thc0;
        if (lt) {
            lt->attn_in = cvt(mixed, D_);
            lt->attn_post = cvt(post, H_);
        }
        float* attn_out = alloc_f32(D_);
        float* attn_out_dummy = attn_out;
        (void)attn_out_dummy;
        sync_if_prof(); double ta0 = pnow();
        if (!lw.is_full) gdn_layer_gpu(lw, state_dev_[i], mixed, attn_out);
        else qsa_layer_gpu(lw, state_dev_[i], mixed, pos, attn_out);
        sync_if_prof(); if (!lw.is_full) t_gdn += pnow() - ta0; else t_qsa += pnow() - ta0;
        if (lt) lt->attn_out = cvt(attn_out, D_);
        sync_if_prof(); double tap0 = pnow();
        cuda::apply_streams(streams, post, attn_out, H_, D_);
        sync_if_prof(); t_apply += pnow() - tap0;

        float* post2 = alloc_f32(H_);
        float* mixed2 = alloc_f32(D_);
        sync_if_prof(); thc0 = pnow();
        hc_mix_gpu(lw.mlp_hc, streams, true, post2, mixed2);
        sync_if_prof(); t_hc += pnow() - thc0;
        if (lt) {
            lt->mlp_in = cvt(mixed2, D_);
            lt->mlp_post = cvt(post2, H_);
        }
        float* mlp_out = alloc_f32(D_);
        sync_if_prof(); double tm0 = pnow();
        moe_layer_gpu(lw, i, mixed2, mlp_out, lt ? &lt->moe_sel : nullptr);
        sync_if_prof(); t_moe += pnow() - tm0;
        if (lt) lt->mlp_out = cvt(mlp_out, D_);
        sync_if_prof(); tap0 = pnow();
        cuda::apply_streams(streams, post2, mlp_out, H_, D_);
        sync_if_prof(); t_apply += pnow() - tap0;
        if (lt) lt->streams = cvt(streams, H_ * D_);
    }

    sync_if_prof(); double th0 = pnow();
    float* mixer_post = alloc_f32(H_);
    float* final_mixed = alloc_f32(D_);
    hc_mix_gpu(W_.mixer, streams, false, mixer_post, final_mixed);
    if (opt.trace) res.trace.final_mixed = cvt(final_mixed, D_);

    if (opt.compute_logits) {
        float* logits = alloc_f32(cfg.vocab_size);
        gemv_exl3_dense(W_.lm_head, "lm_head", final_mixed, logits, 1);
        res.logits.resize((size_t)cfg.vocab_size);
        cuda_ok(cudaMemcpy(res.logits.data(), logits, res.logits.size() * sizeof(float),
                           cudaMemcpyDeviceToHost),
                 "copy logits");
    }
    sync_if_prof(); t_head = pnow() - th0;
    if (prof) {
        std::fprintf(stderr, "prof[%lld]: ple=%.4f hc=%.4f gdn=%.4f qsa=%.4f moe=%.4f apply=%.4f head=%.4f exp_load=%.4f\n",
                     (long long)pos, t_ple, t_hc, t_gdn, t_qsa, t_moe, t_apply, t_head, exp_load_s_);
    }
    flush_kv_disk();
    cache_len_ = pos + 1;
    return res;
}

}  // namespace xxq
