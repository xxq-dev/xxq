#include "gpu_model.hpp"
#include "engine_common.hpp"
#include "engine_log.hpp"

#include "../cuda/vision_ops.hpp"
#include "../vision/preprocess.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <immintrin.h>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include <cuda_runtime.h>
#include <sys/mman.h>
#include <liburing.h>
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>

#include "../cuda/exl3_gemv.hpp"
#include "../cuda/prefill_ops.hpp"
#include "../cuda/qsa_indexer.hpp"
#include "../cuda/ggml_prefill.hpp"
#include "../cuda/ops.hpp"
#include "../model/ngram.hpp"
#include "../quant/exl3.hpp"
#include "../quant/fp16.hpp"

// CUDA loads kernel functions lazily on first launch. Auto-sized expert caches fill almost all
// VRAM, so the first launch of a rarely-used kernel variant (e.g. a small-remainder GGML GEMV for
// one quant type) can fail with cudaErrorMemoryAllocation. Request eager module loading before the
// CUDA runtime initializes, while VRAM is still free.
namespace {
struct CudaEagerModuleLoading {
    CudaEagerModuleLoading() { setenv("CUDA_MODULE_LOADING", "EAGER", 1); }
} cuda_eager_module_loading;
}  // namespace

namespace xxq {

bool GpuModel::ensure_kv_registered(int slot, int64_t block_needed) {
    if (!kv_.host_ptr()) return false;
    if (slot < 0 || slot >= n_qsa_) return false;
    if ((int)kv_reg_blocks_.size() != n_qsa_) kv_reg_blocks_.assign((size_t)n_qsa_, 0);
    const int64_t max_blocks = kv_.max_blocks();
    const int64_t want = std::min<int64_t>(max_blocks, block_needed + 1);
    if (want <= kv_reg_blocks_[(size_t)slot]) return true;
    const int64_t chunk_blocks = 2048;  // 2048 * 8 KiB = 16 MiB
    uint8_t* map = reinterpret_cast<uint8_t*>(kv_.host_ptr());
    const int64_t block_bytes = kv_.block_bytes();
    while (kv_reg_blocks_[(size_t)slot] < want) {
        const int64_t start = kv_reg_blocks_[(size_t)slot];
        const int64_t n = std::min<int64_t>(chunk_blocks, max_blocks - start);
        const size_t off = ((size_t)slot * (size_t)max_blocks + (size_t)start) * (size_t)block_bytes;
        const size_t bytes = (size_t)n * (size_t)block_bytes;
        cudaError_t e = cudaHostRegister(map + off, bytes,
                                         cudaHostRegisterMapped | cudaHostRegisterPortable);
        if (e != cudaSuccess) {
            cudaGetLastError();
            log_warn("cudaHostRegister KV chunk failed (%s)", cudaGetErrorString(e));
            return false;
        }
        if (!kv_gpu_mapped_) {
            void* dp = nullptr;
            cudaError_t ge = cudaHostGetDevicePointer(&dp, map, 0);
            if (ge != cudaSuccess || dp != map) {
                if (ge != cudaSuccess) cudaGetLastError();
                log_warn("KV GPU UVA mapping unavailable; falling back");
                cudaHostUnregister(map + off);
                return false;
            }
        }
        kv_reg_blocks_[(size_t)slot] += n;
    }
    return true;
}

void GpuModel::unregister_kv_chunks() {
    if (!kv_.host_ptr()) return;
    const int64_t max_blocks = kv_.max_blocks();
    const int64_t block_bytes = kv_.block_bytes();
    const int64_t chunk_blocks = 2048;
    uint8_t* map = reinterpret_cast<uint8_t*>(kv_.host_ptr());
    for (int slot = 0; slot < n_qsa_ && slot < (int)kv_reg_blocks_.size(); ++slot) {
        int64_t start = 0;
        while (start < kv_reg_blocks_[(size_t)slot]) {
            const int64_t n = std::min<int64_t>(chunk_blocks, max_blocks - start);
            const size_t off = ((size_t)slot * (size_t)max_blocks + (size_t)start) * (size_t)block_bytes;
            cudaHostUnregister(map + off);
            start += n;
        }
    }
    kv_reg_blocks_.assign((size_t)n_qsa_, 0);
}

GpuModel::GpuModel(const ModelWeights& w, const EngineOptions& opts) : W_(w), opts_(opts) {
    H_ = W_.cfg.hc_count;
    D_ = W_.cfg.hidden_size;
    vision_max_pixels_ = std::max<int64_t>(65536, opts_.vision_max_pixels);
    if (W_.cfg.hidden_size != 2048) throw std::runtime_error("GpuModel currently expects hidden_size 2048");
    exp_slots_ = opts_.expert_slots;  // <= 0 selects auto-sizing from free VRAM after static allocs
    max_context_tokens_ = std::max<int64_t>(8, opts_.max_context);
    kv_dim_ = W_.cfg.num_key_value_heads * W_.cfg.head_dim;
    kv_heads_ = W_.cfg.num_key_value_heads;
    kv_scale_count_ = kv_heads_ * 8;
    kv_q8_ = !opts_.kv_fp16;
    hc_tc_ = kv_q8_;
    if (kv_q8_ && (W_.cfg.head_dim != 256 || kv_dim_ != kv_heads_ * 256))
        throw std::runtime_error("INT8 KV requires head_dim 256");
    pooled_blocks_cap_ = (uint64_t)(max_context_tokens_ / W_.cfg.indexer_compress_ratio + 2);
    qsa_slot_.assign(W_.cfg.num_hidden_layers, -1);
    n_qsa_ = 0;
    for (int i = 0; i < W_.cfg.num_hidden_layers; ++i)
        if (W_.layers[i].is_full) qsa_slot_[i] = n_qsa_++;
    int gpu_kv_tokens = opts_.gpu_kv_tokens;
    if (gpu_kv_tokens < 0) gpu_kv_tokens = -1;  // resolved after static VRAM allocations below
    gpu_kv_cap_ = gpu_kv_tokens >= 0 ? std::min(gpu_kv_tokens, (int)max_context_tokens_) : 0;
    {
        int64_t kv_max_blocks = (max_context_tokens_ + 3) / 4 + 1;
        if (kv_q8_) kv_max_blocks = (kv_max_blocks + 63) & ~(int64_t)63;
        const size_t kv_blk_bytes = kv_q8_ ? (size_t)(8 * kv_dim_ + 16 * kv_scale_count_)
                                           : (size_t)kv_dim_ * 16u;
        const size_t kv_bytes = (size_t)n_qsa_ * (size_t)kv_max_blocks * kv_blk_bytes;
        {
            constexpr size_t kStartupReserve = 1ull << 30;  // 1 GiB OS/staging margin
            const size_t avail = read_mem_available_bytes();
            const size_t ram_b = (opts_.ram_cache_enabled && opts_.ram_expert_slots > 0)
                ? (size_t)opts_.ram_expert_slots * (size_t)W_.source.expert_record_size : 0;
            if (avail > 0 && ram_b + kv_bytes + kStartupReserve > avail) {
                char msg[320];
                std::snprintf(
                    msg, sizeof(msg),
                    "not enough RAM for RAM-only KV cache (max_context=%lld needs ~%.0f MiB KV%s "
                    "+ 1024 MiB reserve, MemAvailable=%.0f MiB). Close other apps to free RAM or "
                    "lower --max-context.",
                    (long long)max_context_tokens_,
                    (double)kv_bytes / (1024.0 * 1024.0),
                    ram_b ? " + explicit RAM experts" : "",
                    (double)avail / (1024.0 * 1024.0));
                throw std::runtime_error(msg);
            }
        }
        kv_.open("", n_qsa_, kv_dim_, max_context_tokens_, W_.cfg.indexer_head_dim, 0,
                 "ram", kv_q8_, kv_heads_);
        if (kv_q8_)
            log_info("KV quantization: int8 per-32-dim-block scales (default; --kv-fp16 for fp16)");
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
    // Top-down GPU KV mirror sizing: hold the whole context in VRAM when it fits in a small
    // fraction of free VRAM; otherwise size the mirror continuously from the available budget.
    // Smaller --max-context naturally yields a larger fraction of residency; larger contexts
    // fall back to host-mapped KV with no fixed context threshold.
    if (opts_.gpu_kv_tokens < 0) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            const size_t per_tok_all = (size_t)std::max(1, n_qsa_) * kv_token_bytes();
            const size_t desired = (size_t)max_context_tokens_ * per_tok_all;
            const size_t budget = std::max<size_t>(64ull << 20,
                std::min<size_t>(desired, std::max<size_t>(64ull << 20, free_b / 32)));
            const int64_t cap_tokens = (int64_t)(budget / std::max<size_t>(1, per_tok_all));
            int tok = (int)std::min<int64_t>(max_context_tokens_, cap_tokens);
            if (tok >= 64) tok = std::max(256, tok & ~63);
            else tok = tok > 0 ? tok : 0;
            gpu_kv_cap_ = tok;
            log_info("GPU KV mirror auto: %d tokens (%.1f MiB budget, %.1f MiB free)",
                     gpu_kv_cap_, (double)budget / (1024.0 * 1024.0),
                     (double)free_b / (1024.0 * 1024.0));
        }
    }
    if (W_.has_ple) {
        const uint16_t* mul1 = exl3::mul1_table_bits();
        cuda_ok(cudaMalloc(&ple_mul1_dev_, 65536u * sizeof(uint16_t)), "cudaMalloc ple mul1");
        cuda_ok(cudaMemcpy(ple_mul1_dev_, mul1, 65536u * sizeof(uint16_t), cudaMemcpyHostToDevice),
                 "copy ple mul1");
        const size_t bias_bytes = W_.ple.aux.head_bias.size() * sizeof(uint16_t);
        cuda_ok(cudaMalloc(&ple_head_bias_dev_, bias_bytes), "cudaMalloc ple head bias");
        cuda_ok(cudaMemcpy(ple_head_bias_dev_, W_.ple.aux.head_bias.data(), bias_bytes,
                           cudaMemcpyHostToDevice), "copy ple head bias");
        vram_bytes_ += 65536u * sizeof(uint16_t) + bias_bytes;
        ple_ident_map_rows_ = 12288u * 16u;
        cuda_ok(cudaMalloc(&ple_ident_map_dev_, ple_ident_map_rows_ * sizeof(int32_t)),
                "cudaMalloc ple ident map");
        vram_bytes_ += ple_ident_map_rows_ * sizeof(int32_t);
        std::vector<int32_t> ident(ple_ident_map_rows_);
        for (size_t i = 0; i < ident.size(); ++i) ident[i] = (int32_t)i;
        cuda_ok(cudaMemcpy(ple_ident_map_dev_, ident.data(),
                           ident.size() * sizeof(int32_t), cudaMemcpyHostToDevice),
                "copy ple ident map");
    }
    const bool want_dflash2 = !opts_.dflash2_path.empty();
    mtp_probe_ = W_.mtp.present && opts_.mtp_probe;
    mtp_spec_ = !want_dflash2 && W_.mtp.present && opts_.mtp_width > 0;
    if (want_dflash2) {
        std::string df_err;
        if (!dflash2_.load(opts_.dflash2_path, W_.cfg.hidden_size, W_.cfg.vocab_size, df_err))
            throw std::runtime_error("failed to load DFlash2 drafter: " + df_err);
        df_tap_next_layer_.clear();
        for (int lid : dflash2_.cfg().target_layer_ids) {
            const int next_l = lid + 1;
            if (next_l < 0 || next_l >= W_.cfg.num_hidden_layers)
                throw std::runtime_error("dflash2 target_layer_id out of range: " + std::to_string(lid));
            df_tap_next_layer_.push_back(next_l);
        }
        const size_t ver_bytes = (size_t)max_verify_rows_ * (size_t)dflash2_.tap_ld() * sizeof(float);
        cuda_ok(cudaMalloc(&df_ver_taps_dev_, ver_bytes), "cudaMalloc dflash2 ver taps");
        vram_bytes_ += dflash2_.vram_bytes() + ver_bytes;
        df_mask_emb_host_ = W_.embed_row(dflash2_.cfg().mask_token_id);
        exl3_multi_ws_bytes_ = cuda::exl3_gemv_workspace_bytes(8192, 8192, 8);
        cuda_ok(cudaMalloc(&exl3_multi_ws_, exl3_multi_ws_bytes_), "cudaMalloc exl3 multi ws");
        cuda_ok(cudaMemset(exl3_multi_ws_, 0, exl3_multi_ws_bytes_), "zero exl3 multi ws");
        vram_bytes_ += exl3_multi_ws_bytes_;
        // DFlash2 verification shares the batch verify buffers with MTP; allocate them up
        // front so startup cache sizing accounts for them.
        ensure_verify_buffers();
    }
    if (mtp_probe_ || mtp_spec_) {
        const SectionMeta& msec = W_.source.section("mtp");
        mtp_size_ = (size_t)msec.size;
        cuda_ok(cudaMalloc(&mtp_dev_, mtp_size_), "cudaMalloc mtp section");
        vram_bytes_ += mtp_size_;
        upload_section_to_vram("mtp", mtp_dev_, mtp_size_);
        if (mtp_probe_) {
            cuda_ok(cudaMalloc(&mtp_last_hidden_dev_, (size_t)H_ * D_ * sizeof(float)),
                     "cudaMalloc mtp hidden");
            vram_bytes_ += (size_t)H_ * D_ * sizeof(float);
        }
        if (mtp_spec_) {
            init_mtp_spec_fields();
            ensure_verify_buffers();
        }
        if (W_.is_gguf && (mtp_spec_ || mtp_probe_)) {
            const auto& el = W_.source.gguf_mtp_expert;
            mtp_stage_rec_ = (size_t)el.record_bytes;
            mtp_stage_k_ = W_.cfg.num_experts_per_tok;
            const size_t bytes = mtp_stage_rec_ * (size_t)mtp_stage_k_;
            cuda_ok(cudaMalloc(&mtp_stage_dev_, bytes), "cudaMalloc mtp expert stage");
            vram_bytes_ += bytes;
            void* hp = nullptr;
            if (cudaHostAlloc(&hp, bytes, cudaHostAllocDefault) == cudaSuccess) {
                mtp_stage_pin_ = reinterpret_cast<uint8_t*>(hp);
                mtp_stage_pin_pinned_ = true;
            } else {
                (void)cudaGetLastError();
                if (posix_memalign(&hp, 4096, (bytes + 4095) / 4096 * 4096) != 0)
                    throw std::runtime_error("mtp expert stage host allocation failed");
                mtp_stage_pin_ = reinterpret_cast<uint8_t*>(hp);
                mtp_stage_pin_pinned_ = false;
            }
        }
    }

    exl3_ws_bytes_ = cuda::exl3_gemv_workspace_bytes(8192, 8192, 1);
    cuda_ok(cudaMalloc(&exl3_ws_, exl3_ws_bytes_), "cudaMalloc exl3 ws");
    cuda_ok(cudaMemset(exl3_ws_, 0, exl3_ws_bytes_), "zero exl3 ws");
    vram_bytes_ += exl3_ws_bytes_;

    arena_floats_ = kArenaFloats;
    cuda_ok(cudaMalloc(&arena_, arena_floats_ * sizeof(float)), "cudaMalloc arena");
    vram_bytes_ += arena_floats_ * sizeof(float);

    alloc_state();
    {
        size_t hc_scratch = (256ull * 8192ull + 8192ull * 256ull) * sizeof(uint16_t);
        cuda_ok(cudaMalloc(&hc_down16_, 256ull * 8192ull * sizeof(uint16_t)),
                 "cudaMalloc hc down16");
        cuda_ok(cudaMalloc(&hc_up16_, 8192ull * 256ull * sizeof(uint16_t)),
                 "cudaMalloc hc up16");
        vram_bytes_ += hc_scratch;
    }
    if (mtp_probe_ || mtp_spec_) {
        const ModelConfig& cfg = W_.cfg;
        LayerStateDev s{};
        const size_t kv_count = (size_t)std::max(1, gpu_kv_cap_) * (size_t)kv_dim_;
        size_t pool_bytes = (size_t)pooled_blocks_cap_ * (size_t)cfg.indexer_head_dim * 2;
        size_t raw_bytes = (size_t)4 * (size_t)cfg.indexer_head_dim * 2;
        if (kv_q8_) {
            const size_t kv_data = kv_count;  // int8 bytes per K/V mirror
            const size_t kv_sc = (size_t)std::max(1, gpu_kv_cap_) * (size_t)kv_scale_count_ * sizeof(uint16_t);
            cuda_ok(cudaMalloc(&s.kq_cache, kv_data), "cudaMalloc mtp kq");
            cuda_ok(cudaMalloc(&s.vq_cache, kv_data), "cudaMalloc mtp vq");
            cuda_ok(cudaMalloc(&s.kq_scale, kv_sc), "cudaMalloc mtp kqs");
            cuda_ok(cudaMalloc(&s.vq_scale, kv_sc), "cudaMalloc mtp vqs");
            vram_bytes_ += kv_data * 2 + kv_sc * 2;
        } else {
            const size_t kv_bytes = kv_count * 2;
            cuda_ok(cudaMalloc(&s.k_cache, kv_bytes), "cudaMalloc mtp k");
            cuda_ok(cudaMalloc(&s.v_cache, kv_bytes), "cudaMalloc mtp v");
            vram_bytes_ += kv_bytes * 2;
        }
        cuda_ok(cudaMalloc(&s.pooled, pool_bytes), "cudaMalloc mtp pooled");
        cuda_ok(cudaMalloc(&s.raw_block, raw_bytes), "cudaMalloc mtp raw block");
        cuda_ok(cudaMemset(s.raw_block, 0, raw_bytes), "zero mtp raw block");
        vram_bytes_ += pool_bytes + raw_bytes;
        state_dev_.push_back(s);
        qsa_slot_.push_back(0);
        mtp_state_idx_ = (int)state_dev_.size() - 1;
    }

    // Disk KV gather/upload staging and per-QSA-layer writeback staging.
    kv_tmp_dev_.assign((size_t)n_qsa_, nullptr);
    kv_tmp_pin_.assign((size_t)n_qsa_, nullptr);
    if (kv_q8_) {
        kv_tmp_scale_dev_.assign((size_t)n_qsa_, nullptr);
        kv_tmp_scale_pin_.assign((size_t)n_qsa_, nullptr);
    }
    pooled_tmp_dev_.assign((size_t)n_qsa_, nullptr);
    pooled_tmp_pin_.assign((size_t)n_qsa_, nullptr);
    pooled_pending_block_.assign((size_t)n_qsa_, -1);
    for (int s = 0; s < n_qsa_; ++s) {
        size_t kvb = kv_q8_ ? (size_t)2 * kv_dim_ : (size_t)2 * kv_dim_ * sizeof(uint16_t);
        cuda_ok(cudaMalloc(&kv_tmp_dev_[s], kvb), "cudaMalloc kv tmp");
        cuda_ok(cudaHostAlloc(&kv_tmp_pin_[s], kvb, cudaHostAllocDefault), "cudaHostAlloc kv tmp");
        vram_bytes_ += kvb;
        if (kv_q8_) {
            const size_t scb = (size_t)2 * kv_scale_count_ * sizeof(uint16_t);
            cuda_ok(cudaMalloc(&kv_tmp_scale_dev_[s], scb), "cudaMalloc kv scale tmp");
            cuda_ok(cudaHostAlloc(&kv_tmp_scale_pin_[s], scb, cudaHostAllocDefault),
                     "cudaHostAlloc kv scale tmp");
            vram_bytes_ += scb;
        }
        size_t pb = (size_t)W_.cfg.indexer_head_dim * sizeof(uint16_t);
        cuda_ok(cudaMalloc(&pooled_tmp_dev_[s], pb), "cudaMalloc pooled tmp");
        cuda_ok(cudaHostAlloc(&pooled_tmp_pin_[s], pb, cudaHostAllocDefault), "cudaHostAlloc pooled tmp");
        vram_bytes_ += pb;
    }
    gather_cap_tokens_ = std::max(2060, W_.cfg.indexer_block_topk * W_.cfg.indexer_compress_ratio + 16);
    if (gather_cap_tokens_ < W_.cfg.indexer_sparse_threshold + 16)
        gather_cap_tokens_ = W_.cfg.indexer_sparse_threshold + 16;
    {
        if (kv_q8_) {
            const size_t gbytes = (size_t)gather_cap_tokens_ * (size_t)kv_dim_;
            const size_t gsc = (size_t)gather_cap_tokens_ * (size_t)kv_scale_count_ * sizeof(uint16_t);
            // Device gather buffers hold 2x gather_cap_tokens_ to allow deduplicated m=2 MTP verify.
            cuda_ok(cudaMalloc(&gather_kq_dev_, gbytes * 2), "cudaMalloc gather kq");
            cuda_ok(cudaMalloc(&gather_vq_dev_, gbytes * 2), "cudaMalloc gather vq");
            cuda_ok(cudaMalloc(&gather_ks_dev_, gsc * 2), "cudaMalloc gather ks");
            cuda_ok(cudaMalloc(&gather_vs_dev_, gsc * 2), "cudaMalloc gather vs");
            cuda_ok(cudaHostAlloc(&gather_kq_pin_, gbytes, cudaHostAllocDefault),
                     "cudaHostAlloc gather kq");
            cuda_ok(cudaHostAlloc(&gather_vq_pin_, gbytes, cudaHostAllocDefault),
                     "cudaHostAlloc gather vq");
            cuda_ok(cudaHostAlloc(&gather_ks_pin_, gsc, cudaHostAllocDefault),
                     "cudaHostAlloc gather ks");
            cuda_ok(cudaHostAlloc(&gather_vs_pin_, gsc, cudaHostAllocDefault),
                     "cudaHostAlloc gather vs");
            vram_bytes_ += gbytes * 4 + gsc * 4;
        } else {
            size_t gbytes = (size_t)gather_cap_tokens_ * kv_dim_ * sizeof(uint16_t);
            cuda_ok(cudaMalloc(&gather_k_dev_, gbytes), "cudaMalloc gather k");
            cuda_ok(cudaMalloc(&gather_v_dev_, gbytes), "cudaMalloc gather v");
            cuda_ok(cudaHostAlloc(&gather_k_pin_, gbytes, cudaHostAllocDefault),
                     "cudaHostAlloc gather k");
            cuda_ok(cudaHostAlloc(&gather_v_pin_, gbytes, cudaHostAllocDefault),
                     "cudaHostAlloc gather v");
            vram_bytes_ += gbytes * 2;
        }
        cuda_ok(cudaHostAlloc(&indices_pin_, (size_t)gather_cap_tokens_ * sizeof(int32_t),
                              cudaHostAllocDefault), "cudaHostAlloc indices");
    }
    if (kv_q8_ && n_qsa_ > 0) {
        const size_t slabs = 2 * (size_t)n_qsa_ + 1;
        const size_t cap = (size_t)gather_cap_tokens_;
        const size_t kbytes = slabs * cap * (size_t)kv_dim_;
        const size_t sbytes = slabs * cap * (size_t)kv_scale_count_ * sizeof(uint16_t);
        bool ok = true;
        ok &= cudaMalloc(&qsa_cache_kq_, kbytes) == cudaSuccess;
        if (!ok) (void)cudaGetLastError();
        ok &= cudaMalloc(&qsa_cache_vq_, kbytes) == cudaSuccess;
        if (!ok) (void)cudaGetLastError();
        ok &= cudaMalloc(&qsa_cache_ks_, sbytes) == cudaSuccess;
        if (!ok) (void)cudaGetLastError();
        ok &= cudaMalloc(&qsa_cache_vs_, sbytes) == cudaSuccess;
        if (!ok) (void)cudaGetLastError();
        ok &= cudaMalloc(&qsa_cache_idx_, slabs * cap * sizeof(int32_t)) == cudaSuccess;
        if (!ok) (void)cudaGetLastError();
        if (ok) {
            qsa_cache_slabs_ = slabs;
            qsa_cache_cap_ = cap;
            vram_bytes_ += kbytes * 2 + sbytes * 2 + slabs * cap * sizeof(int32_t);
            qsa_layer_slab_.resize((size_t)n_qsa_);
            qsa_layer_prev_slab_.resize((size_t)n_qsa_);
            qsa_slab_n_.assign(slabs, 0);
            qsa_free_slab_ = 2 * n_qsa_;
            for (int i = 0; i < n_qsa_; ++i) {
                qsa_layer_slab_[(size_t)i] = i;
                qsa_layer_prev_slab_[(size_t)i] = n_qsa_ + i;
            }
            log_info("QSA selected-KV cache: %d slabs x %zu tokens (%.1f MiB VRAM)", (int)slabs, cap,
                     (double)(kbytes * 2 + sbytes * 2 + slabs * cap * sizeof(int32_t)) /
                         (1024.0 * 1024.0));
        } else {
            if (qsa_cache_kq_) cudaFree(qsa_cache_kq_);
            if (qsa_cache_vq_) cudaFree(qsa_cache_vq_);
            if (qsa_cache_ks_) cudaFree(qsa_cache_ks_);
            if (qsa_cache_vs_) cudaFree(qsa_cache_vs_);
            if (qsa_cache_idx_) cudaFree(qsa_cache_idx_);
            qsa_cache_kq_ = qsa_cache_vq_ = nullptr;
            qsa_cache_ks_ = qsa_cache_vs_ = nullptr;
            qsa_cache_idx_ = nullptr;
            qsa_cache_slabs_ = qsa_cache_cap_ = 0;
        }
    }

    exp_record_size_ = W_.source.expert_record_size;
    if (exp_record_size_ == 0) throw std::runtime_error("expert record size missing");
    if (W_.source.format == ModelSource::Format::Gguf && W_.cfg.num_experts > 0) {
        // Persistent grouped-prefill workspace: sized consistently before the expert cache so the
        // cache auto-sizer accounts for it and prefill never has to evict cached experts.
        const size_t want = 96ull << 20;
        void* wp = nullptr;
        if (cudaMalloc(&wp, want) == cudaSuccess) {
            gguf_moe_ws_ = reinterpret_cast<uint8_t*>(wp);
            gguf_moe_ws_bytes_ = want;
            vram_bytes_ += want;
        } else {
            (void)cudaGetLastError();
        }
        void* tp = nullptr;
        if (cudaHostAlloc(&tp, 16ull * 64ull * sizeof(cuda::F16GemmTask), cudaHostAllocDefault) ==
            cudaSuccess) {
            gguf_task_pin_ = tp;
            for (int s = 0; s < 16; ++s) {
                (void)cudaEventCreateWithFlags(&gguf_task_ev_[s], cudaEventDisableTiming);
                gguf_task_used_[s] = false;
            }
            for (int s = 0; s < 4; ++s)
                (void)cudaEventCreateWithFlags(&gguf_stage_ev_[s], cudaEventDisableTiming);
            gguf_stage_done_valid_[0] = gguf_stage_done_valid_[1] = false;
            gguf_task_next_ = 0;
        } else {
            (void)cudaGetLastError();
        }
    }
    const int n_layers_ec = W_.cfg.num_hidden_layers;
    const int n_experts_ec = W_.cfg.num_experts;
    const int max_keys_ec = n_layers_ec * n_experts_ec;
    packed_experts_ = W_.is_gguf && n_layers_ec > 0 && n_experts_ec > 0;
    layer_rec_.assign((size_t)n_layers_ec, (size_t)exp_record_size_);
    if (packed_experts_) {
        if ((int)W_.source.gguf_expert.size() != n_layers_ec)
            throw std::runtime_error("GGUF expert layout missing");
        for (int l = 0; l < n_layers_ec; ++l) {
            const size_t r = (size_t)W_.source.gguf_expert[(size_t)l].record_bytes;
            if (r == 0 || r > (size_t)exp_record_size_)
                throw std::runtime_error("invalid GGUF expert record size");
            layer_rec_[(size_t)l] = r;
        }
    }
    if (!packed_experts_) {
        if (exp_slots_ <= 0) {
            size_t free_b = 0, total_b = 0;
            cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo auto expert cache");
            // Leave headroom for lazy EXL3 workspaces, prefill temp arena, and KV mirror repairs.
            const size_t reserve = 128ull << 20;
            const size_t avail = (free_b > reserve) ? (free_b - reserve) : 0;
            int auto_slots = (int)(avail / (size_t)exp_record_size_);
            auto_slots = std::max(256, std::min(auto_slots, max_keys_ec));
            exp_slots_ = auto_slots;
            log_info("auto expert cache slots=%d (free=%.0f MiB, reserve=128 MiB)", exp_slots_,
                     (double)free_b / (1024.0 * 1024.0));
        }
        exp_slots_ = std::max(1, exp_slots_);
        if (exp_slots_ < n_experts_ec) {
            log_warn("expert cache slots %d raised to %d (one full MoE layer) for correctness",
                     exp_slots_, n_experts_ec);
            exp_slots_ = n_experts_ec;
        }
        exp_cache_bytes_ = (size_t)exp_slots_ * (size_t)exp_record_size_;
        cuda_ok(cudaMalloc(&exp_cache_dev_, exp_cache_bytes_), "cudaMalloc expert cache");
        vram_bytes_ += exp_cache_bytes_;
        exp_layer_slots_.assign((size_t)n_layers_ec, 0);
        exp_layer_off_.assign((size_t)n_layers_ec + 1, 0);
        exp_layer_byte_off_.assign((size_t)n_layers_ec + 1, 0);
        exp_slot_layer_.assign((size_t)exp_slots_, 0);
        init_expert_cache_meta();

        ram_slots_ = std::max(0, opts_.ram_expert_slots);
        if (!opts_.ram_cache_enabled) ram_slots_ = 0;
        if (ram_slots_ <= 0 && opts_.ram_cache_enabled && exp_record_size_ > 0) {
            const size_t avail = read_mem_available_bytes();
            const size_t total_ram = read_mem_total_bytes();
            const size_t kv_ram = kv_.memory_bytes() + (mtp_spec_ ? mtp_kv_bytes_ : 0) +
                                  (dflash2_.loaded() ? dflash2_.host_bytes() : 0);
            const size_t cap = total_ram ? (total_ram * 68u / 100u) : 0;
            const size_t kRamReserve = 1ull << 30;
            const size_t avail_cap = (avail > kRamReserve) ? avail - kRamReserve : 0;
            const size_t total_budget = total_ram ? std::min(cap, avail_cap) : avail_cap;
            const size_t engine_budget = total_budget > kv_ram ? total_budget - kv_ram : 0;
            int auto_ram = (int)std::min<size_t>(engine_budget / (size_t)exp_record_size_,
                                                 (size_t)max_keys_ec);
            if (auto_ram > 0 && auto_ram < max_keys_ec)
                auto_ram = std::min(max_keys_ec, auto_ram + 48);
            if (auto_ram < 0) auto_ram = 0;
            ram_slots_ = auto_ram;
            if (ram_slots_ > 0) {
                log_info("auto RAM expert cache slots=%d (%.0f MiB; budget=%.0f MiB, kv=%.0f MiB, avail=%.0f MiB, total=%.0f MiB)",
                         ram_slots_, (double)ram_slots_ * (double)exp_record_size_ / (1024.0 * 1024.0),
                         (double)(engine_budget + kv_ram) / (1024.0 * 1024.0),
                         (double)kv_ram / (1024.0 * 1024.0), (double)avail / (1024.0 * 1024.0),
                         (double)total_ram / (1024.0 * 1024.0));
            }
        }
        if (ram_slots_ > 0) {
            ram_bytes_ = (size_t)ram_slots_ * (size_t)exp_record_size_;
            ram_layer_slots_.assign((size_t)n_layers_ec, 0);
            ram_layer_off_.assign((size_t)n_layers_ec + 1, 0);
            ram_layer_byte_off_.assign((size_t)n_layers_ec + 1, 0);
            ram_slot_layer_.assign((size_t)ram_slots_, 0);
        }
    } else {
        auto alloc_tier_slots = [&](size_t budget_bytes, const std::vector<int>& caps,
                                    std::vector<int>& out, size_t& used_bytes) {
            out.assign((size_t)n_layers_ec, 0);
            used_bytes = 0;
            size_t total_cap_bytes = 0;
            for (int l = 0; l < n_layers_ec; ++l)
                total_cap_bytes += (size_t)caps[(size_t)l] * layer_rec_[(size_t)l];
            if (budget_bytes >= total_cap_bytes) {
                out = caps;
                used_bytes = total_cap_bytes;
                return;
            }
            const double frac =
                total_cap_bytes ? (double)budget_bytes / (double)total_cap_bytes : 0.0;
            for (int l = 0; l < n_layers_ec; ++l) {
                int sl = (int)(frac * (double)caps[(size_t)l]);
                if (sl < 0) sl = 0;
                if (sl > caps[(size_t)l]) sl = caps[(size_t)l];
                out[(size_t)l] = sl;
                used_bytes += (size_t)sl * layer_rec_[(size_t)l];
            }
            bool progress = true;
            while (progress) {
                progress = false;
                int best = -1;
                size_t best_rec = SIZE_MAX;
                for (int l = 0; l < n_layers_ec; ++l) {
                    if (out[(size_t)l] >= caps[(size_t)l]) continue;
                    const size_t r = layer_rec_[(size_t)l];
                    if (used_bytes + r > budget_bytes) continue;
                    if (r < best_rec) { best = l; best_rec = r; }
                }
                if (best >= 0) {
                    out[(size_t)best]++;
                    used_bytes += layer_rec_[(size_t)best];
                    progress = true;
                }
            }
        };
        auto build_packed_layout = [&](const std::vector<int>& slots_per_layer,
                                       std::vector<int>& layer_off,
                                       std::vector<size_t>& byte_off,
                                       std::vector<int>& slot_layer, size_t& total_bytes) {
            layer_off.assign((size_t)n_layers_ec + 1, 0);
            byte_off.assign((size_t)n_layers_ec + 1, 0);
            size_t bytes = 0;
            for (int l = 0; l < n_layers_ec; ++l) {
                layer_off[(size_t)l + 1] = layer_off[(size_t)l] + slots_per_layer[(size_t)l];
                bytes = (bytes + 255ull) & ~255ull;
                byte_off[(size_t)l] = bytes;
                bytes += (size_t)slots_per_layer[(size_t)l] * layer_rec_[(size_t)l];
            }
            bytes = (bytes + 255ull) & ~255ull;
            byte_off[(size_t)n_layers_ec] = bytes;
            slot_layer.assign((size_t)layer_off[(size_t)n_layers_ec], 0);
            for (int l = 0; l < n_layers_ec; ++l)
                for (int k = 0; k < slots_per_layer[(size_t)l]; ++k)
                    slot_layer[(size_t)layer_off[(size_t)l] + (size_t)k] = l;
            total_bytes = bytes;
        };
        std::vector<int> exp_caps((size_t)n_layers_ec, n_experts_ec);
        std::vector<int> ram_caps((size_t)n_layers_ec, n_experts_ec);
        size_t free_b = 0, total_b = 0;
        cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo auto expert cache");
        const size_t reserve = 64ull << 20;
        size_t vbudget = (free_b > reserve) ? (free_b - reserve) : 0;
        if (max_context_tokens_ > gpu_kv_cap_) {
            const int64_t cap_toks =
                ((max_context_tokens_ + 16383) / 16384) * 16384;
            const size_t pre_kv_reserve = (size_t)cap_toks * kv_token_bytes();
            vbudget = (vbudget > pre_kv_reserve + (8ull << 20)) ? vbudget - pre_kv_reserve : 0;
        }
        if (exp_slots_ > 0) {
            const size_t want = (size_t)exp_slots_ * (size_t)exp_record_size_;
            if (want < vbudget) vbudget = want;
        }
        size_t vused = 0;
        alloc_tier_slots(vbudget, exp_caps, exp_layer_slots_, vused);
        long long total_v_slots = 0;
        for (int v : exp_layer_slots_) total_v_slots += v;
        exp_slots_ = (int)total_v_slots;
        build_packed_layout(exp_layer_slots_, exp_layer_off_, exp_layer_byte_off_,
                            exp_slot_layer_, exp_cache_bytes_);
        if (exp_cache_bytes_ > 0) {
            cuda_ok(cudaMalloc(&exp_cache_dev_, exp_cache_bytes_), "cudaMalloc expert cache");
            vram_bytes_ += exp_cache_bytes_;
        }
        if (exp_slots_ > 0)
            log_info("auto expert cache slots=%d (%.0f MiB packed; free=%.0f MiB, reserve=64 MiB)",
                     exp_slots_, (double)exp_cache_bytes_ / (1024.0 * 1024.0),
                     (double)free_b / (1024.0 * 1024.0));
        init_expert_cache_meta();

        ram_slots_ = std::max(0, opts_.ram_expert_slots);
        if (!opts_.ram_cache_enabled) ram_slots_ = 0;
        const size_t kRamSpareSlotsPerLayer = 12;
        for (int l = 0; l < n_layers_ec; ++l) {
            const int rem = std::max(0, n_experts_ec - exp_layer_slots_[(size_t)l]);
            ram_caps[(size_t)l] =
                std::min<int>(n_experts_ec, rem + (int)kRamSpareSlotsPerLayer);
        }
        if (opts_.ram_cache_enabled) {
            const bool auto_ram_mode = (opts_.ram_expert_slots <= 0);
            size_t rbudget = 0;
            double log_avail = 0, log_total = 0, log_budget = 0, log_kv = 0;
            if (!auto_ram_mode) {
                rbudget = (size_t)opts_.ram_expert_slots * (size_t)exp_record_size_;
            } else {
                const size_t avail = read_mem_available_bytes();
                const size_t total_ram = read_mem_total_bytes();
                const size_t kv_ram = kv_.memory_bytes() + (mtp_spec_ ? mtp_kv_bytes_ : 0) +
                                      (dflash2_.loaded() ? dflash2_.host_bytes() : 0);
                const size_t cap = total_ram ? (total_ram * 68u / 100u) : 0;
                const size_t kRamReserve = 1ull << 30;
                const size_t avail_cap = (avail > kRamReserve) ? avail - kRamReserve : 0;
                const size_t total_budget = total_ram ? std::min(cap, avail_cap) : avail_cap;
                rbudget = total_budget > kv_ram ? total_budget - kv_ram : 0;
                if (W_.is_gguf && mtp_spec_ && W_.source.gguf_mtp_expert.record_bytes > 0) {
                    const size_t mtp_host =
                        (size_t)n_experts_ec * (size_t)W_.source.gguf_mtp_expert.record_bytes;
                    rbudget = rbudget > mtp_host ? rbudget - mtp_host : 0;
                }
                log_avail = (double)avail / (1024.0 * 1024.0);
                log_total = (double)total_ram / (1024.0 * 1024.0);
                log_budget = (double)total_budget / (1024.0 * 1024.0);
                log_kv = (double)kv_ram / (1024.0 * 1024.0);
            }
            size_t rused = 0;
            alloc_tier_slots(rbudget, ram_caps, ram_layer_slots_, rused);
            long long total_r_slots = 0;
            for (int v : ram_layer_slots_) total_r_slots += v;
            ram_slots_ = (int)total_r_slots;
            build_packed_layout(ram_layer_slots_, ram_layer_off_, ram_layer_byte_off_,
                                ram_slot_layer_, ram_bytes_);
            if (auto_ram_mode && ram_slots_ > 0) {
                log_info("auto RAM expert cache slots=%d (%.0f MiB; budget=%.0f MiB, kv=%.0f MiB, avail=%.0f MiB, total=%.0f MiB)",
                         ram_slots_, (double)ram_bytes_ / (1024.0 * 1024.0), log_budget, log_kv,
                         log_avail, log_total);
            }
        }
    }
    if (ram_bytes_ > 0) {
        void* pinned = nullptr;
        cudaError_t he = cudaHostAlloc(&pinned, ram_bytes_, cudaHostAllocDefault);
        if (he == cudaSuccess) {
            ram_cache_ = reinterpret_cast<uint8_t*>(pinned);
            ram_pinned_ = true;
            log_info("RAM expert cache pinned %.0f MiB", (double)ram_bytes_ / (1024.0 * 1024.0));
        } else {
            cudaGetLastError();
            ram_cache_ = (uint8_t*)mmap(nullptr, ram_bytes_, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (ram_cache_ == MAP_FAILED) {
                ram_cache_ = nullptr;
                throw std::runtime_error("RAM expert cache allocation failed");
            }
            madvise(ram_cache_, ram_bytes_, MADV_HUGEPAGE);
            ram_pinned_ = false;
        }
        init_ram_cache_meta();
    } else {
        if (!packed_experts_) {
            ram_layer_slots_.assign((size_t)n_layers_ec, 0);
            ram_layer_off_.assign((size_t)n_layers_ec + 1, 0);
            ram_layer_byte_off_.assign((size_t)n_layers_ec + 1, 0);
            ram_slot_layer_.clear();
        } else if (ram_layer_slots_.empty()) {
            ram_layer_slots_.assign((size_t)n_layers_ec, 0);
            ram_layer_off_.assign((size_t)n_layers_ec + 1, 0);
            ram_layer_byte_off_.assign((size_t)n_layers_ec + 1, 0);
            ram_slot_layer_.clear();
        }
        init_ram_cache_meta();
    }
    if (W_.is_gguf && mtp_spec_ && W_.source.gguf_mtp_expert.record_bytes > 0) {
        const auto& mel = W_.source.gguf_mtp_expert;
        mtp_exp_cache_bytes_ = (size_t)n_experts_ec * (size_t)mel.record_bytes;
        void* mp = nullptr;
        if (cudaHostAlloc(&mp, mtp_exp_cache_bytes_, cudaHostAllocDefault) == cudaSuccess) {
            mtp_exp_cache_host_ = reinterpret_cast<uint8_t*>(mp);
            mtp_exp_cache_pinned_ = true;
        } else {
            (void)cudaGetLastError();
            if (posix_memalign(&mp, 4096, (mtp_exp_cache_bytes_ + 4095) & ~(size_t)4095) != 0)
                throw std::runtime_error("MTP expert host cache allocation failed");
            mtp_exp_cache_host_ = reinterpret_cast<uint8_t*>(mp);
            mtp_exp_cache_pinned_ = false;
        }
        for (int e = 0; e < n_experts_ec; ++e)
            read_mtp_expert_host(e, mtp_exp_cache_host_ + (size_t)e * (size_t)mel.record_bytes);
        log_info("MTP expert host cache %.0f MiB",
                 (double)mtp_exp_cache_bytes_ / (1024.0 * 1024.0));
    }
    kv_reg_blocks_.assign((size_t)n_qsa_, 0);
    if (kv_.host_ptr() && kv_.memory_bytes() > 0) {
        // Register only the chunks actually reached by the session (16 MiB block ranges per slot)
        // so short/medium contexts do not pin the full max-context KV reservation.
        if (ensure_kv_registered(0, 0)) {
            kv_map_dev_ = reinterpret_cast<uint16_t*>(kv_.host_ptr());
            kv_gpu_mapped_ = true;
            log_info("KV host-mapped to GPU (lazy 16 MiB chunks)");
        }
    }
    cuda_ok(cudaHostAlloc(&pin_ring_, (size_t)kPinRingSlots * (size_t)exp_record_size_,
                          cudaHostAllocDefault), "cudaHostAlloc expert ring");
    cuda_ok(cudaHostAlloc(&demote_buf_a_, (size_t)exp_record_size_, cudaHostAllocDefault),
             "cudaHostAlloc demote a");
    cuda_ok(cudaHostAlloc(&demote_buf_b_, (size_t)exp_record_size_, cudaHostAllocDefault),
             "cudaHostAlloc demote b");
    cuda_ok(cudaEventCreateWithFlags(&demote_ev_, cudaEventDisableTiming), "cudaEventCreate demote");
    {
        void* pstage = nullptr;
        const size_t sb = (size_t)kExpStageSlots * (size_t)exp_record_size_;
        if (cudaHostAlloc(&pstage, sb, cudaHostAllocDefault) == cudaSuccess) {
            exp_stage_buf_ = reinterpret_cast<uint8_t*>(pstage);
            exp_stage_pinned_ = true;
        } else {
            cudaGetLastError();
            void* q = nullptr;
            if (posix_memalign(&q, 4096, (sb + 4095) / 4096 * 4096) == 0)
                exp_stage_buf_ = reinterpret_cast<uint8_t*>(q);
        }
    }
    if (packed_experts_ && exp_record_size_ > 0) {
        const size_t dsb = (size_t)kDecodeStageSlots * (size_t)exp_record_size_;
        if (cudaMalloc(&decode_stage_dev_, dsb) == cudaSuccess) {
            vram_bytes_ += dsb;
        } else {
            (void)cudaGetLastError();
            decode_stage_dev_ = nullptr;
        }
    }
    pin_ring_ev_.resize(kPinRingSlots);
    for (auto& ev : pin_ring_ev_) {
        cuda_ok(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate pin ring");
    }
    pin_ring_busy_.assign(kPinRingSlots, 0);
    cuda_ok(cudaStreamCreateWithFlags(&aux_stream_, cudaStreamNonBlocking), "cudaStreamCreate aux");
    cuda_ok(cudaEventCreateWithFlags(&route_kernel_ev_, cudaEventDisableTiming), "cudaEventCreate route");
    cuda_ok(cudaEventCreateWithFlags(&route_copy_ev_, cudaEventDisableTiming), "cudaEventCreate route copy");
    open_odirect_fds();
    cuda_ok(cudaHostAlloc(&route_pin_, 128, cudaHostAllocDefault), "cudaHostAlloc route staging");
    cuda_ok(cudaHostAlloc(&route_map_host_, 256, cudaHostAllocMapped), "cudaHostAlloc route mapped");
    cuda_ok(cudaHostGetDevicePointer((void**)&route_map_dev_, route_map_host_, 0), "route mapped devptr");
    std::memset(route_map_host_, 0, 256);
    expert_copy_ev_.resize((size_t)W_.cfg.num_hidden_layers);
    for (auto& ev : expert_copy_ev_)
        cuda_ok(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate expert copy");
    cuda_ok(cudaMalloc(&ntok_dev_, sizeof(int32_t)), "cudaMalloc ntok scratch");
    vram_bytes_ += sizeof(int32_t);
    if (n_qsa_ > 0) {
        cuda_ok(cudaMalloc(&qsa_idx_maxnorm_, (size_t)n_qsa_ * sizeof(float)),
                "cudaMalloc qsa indexer maxnorm");
        vram_bytes_ += (size_t)n_qsa_ * sizeof(float);
    }
    qsa_idx_tracked_.assign((size_t)std::max(1, n_qsa_), 0);

    if (!opts_.trace_path.empty()) {
        trace_writer_.open(opts_.trace_path, W_.cfg.num_hidden_layers, W_.cfg.num_experts,
                           W_.cfg.num_experts_per_tok, D_, opts_.trace_prefill);
    }
    if (!opts_.forecaster_path.empty()) {
        std::string fc_err;
        if (forecaster_.load(opts_.forecaster_path, W_.cfg.num_hidden_layers, W_.cfg.num_experts,
                             D_, fc_err)) {
            fc_admit_on_ = opts_.fc_admit;
            fc_admit_margin_ = opts_.fc_admit_margin;
            fc_swap_budget_ = std::max(0, opts_.fc_swap_budget);
            fc_swap_theta_ = opts_.fc_swap_theta;
            forecaster_.set_range_weights(opts_.fc_r1, opts_.fc_r2, opts_.fc_r3, opts_.fc_r4);
            cuda_ok(cudaEventCreateWithFlags(&fc_swap_ev_, cudaEventDisableTiming), "cudaEventCreate fc swap");
            log_info("forecaster policy: admit=%d margin=%.3f swap_budget=%d swap_theta=%.3f",
                     fc_admit_on_ ? 1 : 0, fc_admit_margin_, fc_swap_budget_, fc_swap_theta_);
        } else {
            throw std::runtime_error("failed loading forecaster: " + fc_err);
        }
    }
    if (trace_writer_.enabled() || forecaster_.loaded()) {
        const size_t LK = (size_t)W_.cfg.num_hidden_layers * (size_t)W_.cfg.num_experts_per_tok;
        trace_dec_sel_.assign(LK, 0);
        trace_dec_rw_.assign(LK, 0);
        trace_hidden_f32_.assign((size_t)D_, 0.0f);
        trace_hidden_f16_.assign((size_t)D_, 0);
    }

    reset();
}

GpuModel::~GpuModel() {
    forecaster_.shutdown();
    if (decode_hidden_ev_) { cudaEventDestroy(decode_hidden_ev_); decode_hidden_ev_ = nullptr; }
    if (decode_hidden_pin_) { cudaFreeHost(decode_hidden_pin_); decode_hidden_pin_ = nullptr; }
    if (lmhead_host_thread_.joinable()) lmhead_host_thread_.join();
    if (lmhead_host_) {
        if (lmhead_host_pinned_) cudaFreeHost(lmhead_host_);
        else free(lmhead_host_);
        lmhead_host_ = nullptr;
    }
    if (fc_swap_ev_) { cudaEventDestroy(fc_swap_ev_); fc_swap_ev_ = nullptr; }
    if (ple_prefetch_thread_.joinable()) ple_prefetch_thread_.join();
    if (ple_pf_thread_.joinable()) ple_pf_thread_.join();
    if (ple_pf_buf_) { ::free(ple_pf_buf_); ple_pf_buf_ = nullptr; }
    if (exp_prefetch_thread_.joinable()) exp_prefetch_thread_.join();
    if (vision_ws_) { cudaFree(vision_ws_); vision_ws_ = nullptr; }
    if (vision_weight_cache_) { cudaFree(vision_weight_cache_); vision_weight_cache_ = nullptr; }
    if (exp_prefetch_buf_) {
        if (exp_prefetch_pinned_) cudaFreeHost(exp_prefetch_buf_);
        else free(exp_prefetch_buf_);
    }
    if (gguf_moe_ws_) { cudaFree(gguf_moe_ws_); gguf_moe_ws_ = nullptr; gguf_moe_ws_bytes_ = 0; }
    if (gguf_task_pin_) { cudaFreeHost(gguf_task_pin_); gguf_task_pin_ = nullptr; }
    for (int i = 0; i < GpuModel::kScatterPinSlots; ++i) {
        if (scatter_ev_[i]) { cudaEventDestroy(scatter_ev_[i]); scatter_ev_[i] = nullptr; }
        if (scatter_pin_[i]) { cudaFreeHost(scatter_pin_[i]); scatter_pin_[i] = nullptr; }
        scatter_pin_bytes_[i] = 0;
        scatter_ev_used_[i] = false;
    }
    for (auto& ev : gguf_task_ev_) {
        if (ev) { cudaEventDestroy(ev); ev = nullptr; }
    }
    for (auto& ev : gguf_stage_ev_) {
        if (ev) { cudaEventDestroy(ev); ev = nullptr; }
    }
    if (exp_prefetch_buf2_) cudaFreeHost(exp_prefetch_buf2_);
    if (exp_prefetch_buf_ev_) { cudaEventDestroy(exp_prefetch_buf_ev_); exp_prefetch_buf_ev_ = nullptr; }
    if (exp_prefetch_bounce_) free(exp_prefetch_bounce_);
    if (demote_buf_a_) cudaFreeHost(demote_buf_a_);
    if (demote_buf_b_) cudaFreeHost(demote_buf_b_);
    if (demote_ev_) cudaEventDestroy(demote_ev_);
    if (dense_dev_) cudaFree(dense_dev_);
    if (lmhead_dev_) cudaFree(lmhead_dev_);
    if (mtp_dev_) cudaFree(mtp_dev_);
    if (mtp_stage_dev_) { cudaFree(mtp_stage_dev_); mtp_stage_dev_ = nullptr; }
    if (mtp_exp_cache_host_) {
        if (mtp_exp_cache_pinned_) cudaFreeHost(mtp_exp_cache_host_);
        else free(mtp_exp_cache_host_);
        mtp_exp_cache_host_ = nullptr;
    }
    if (mtp_stage_pin_) {
        if (mtp_stage_pin_pinned_) cudaFreeHost(mtp_stage_pin_);
        else free(mtp_stage_pin_);
        mtp_stage_pin_ = nullptr;
    }
    if (mtp_last_hidden_dev_) cudaFree(mtp_last_hidden_dev_);
    if (df_ver_taps_dev_) { cudaFree(df_ver_taps_dev_); df_ver_taps_dev_ = nullptr; }
    free_mtp_spec_buffers();
    if (arena_) cudaFree(arena_);
    if (exl3_ws_) cudaFree(exl3_ws_);
    if (exl3_multi_ws_) cudaFree(exl3_multi_ws_);
    if (exl3_preh_dev_) cudaFree(exl3_preh_dev_);
    if (moe_preh_pin_) cudaFreeHost(moe_preh_pin_);
    if (inv_freq_dev_) cudaFree(inv_freq_dev_);
    if (mrope_buf_) cudaFree(mrope_buf_);
    if (ple_conv_state_) cudaFree(ple_conv_state_);
    if (hc_down16_) cudaFree(hc_down16_);
    if (hc_up16_) cudaFree(hc_up16_);
    if (kv_wb_pin_) cudaFreeHost(kv_wb_pin_);
    for (int i = 0; i < 2; ++i) {
        if (qsa_load_ev_[i]) {
            cudaEventSynchronize(qsa_load_ev_[i]);
            cudaEventDestroy(qsa_load_ev_[i]);
            qsa_load_ev_[i] = nullptr;
        }
    }
    if (qsa_load_done_ev_) {
        cudaEventSynchronize(qsa_load_done_ev_);
        cudaEventDestroy(qsa_load_done_ev_);
        qsa_load_done_ev_ = nullptr;
    }
    if (qsa_load_stream_) {
        cudaStreamSynchronize(qsa_load_stream_);
        cudaStreamDestroy(qsa_load_stream_);
        qsa_load_stream_ = nullptr;
    }
    if (qsa_load_pin_) {
        cudaFreeHost(qsa_load_pin_);
        qsa_load_pin_ = nullptr;
        qsa_load_pin_bytes_ = 0;
    }
    if (ple_ident_map_dev_) cudaFree(ple_ident_map_dev_);
    if (ple_mul1_dev_) cudaFree(ple_mul1_dev_);
    if (ple_head_bias_dev_) cudaFree(ple_head_bias_dev_);
    for (auto& s : state_dev_) {
        if (s.conv) cudaFree(s.conv);
        if (s.gdn) cudaFree(s.gdn);
        if (s.k_cache) cudaFree(s.k_cache);
        if (s.v_cache) cudaFree(s.v_cache);
        if (s.kq_cache) cudaFree(s.kq_cache);
        if (s.vq_cache) cudaFree(s.vq_cache);
        if (s.kq_scale) cudaFree(s.kq_scale);
        if (s.vq_scale) cudaFree(s.vq_scale);
        if (s.pooled) cudaFree(s.pooled);
        if (s.raw_block) cudaFree(s.raw_block);
    }
    if (exp_cache_dev_) cudaFree(exp_cache_dev_);
    if (kv_gpu_mapped_ || !kv_reg_blocks_.empty()) {
        unregister_kv_chunks();
        kv_gpu_mapped_ = false;
        kv_map_dev_ = nullptr;
    }
    if (ram_cache_) {
        if (ram_pinned_) cudaFreeHost(ram_cache_);
        else munmap(ram_cache_, ram_bytes_);
    }
    for (auto ev : ram_slot_ev_) if (ev) cudaEventDestroy(ev);
    if (exp_stage_buf_) {
        if (exp_stage_pinned_) cudaFreeHost(exp_stage_buf_);
        else free(exp_stage_buf_);
        exp_stage_buf_ = nullptr;
    }
    if (decode_stage_dev_) {
        cudaFree(decode_stage_dev_);
        decode_stage_dev_ = nullptr;
    }
    if (pin_ring_) cudaFreeHost(pin_ring_);
    for (auto ev : pin_ring_ev_) if (ev) cudaEventDestroy(ev);
    if (route_kernel_ev_) cudaEventDestroy(route_kernel_ev_);
    if (route_copy_ev_) cudaEventDestroy(route_copy_ev_);
    if (aux_stream_) cudaStreamDestroy(aux_stream_);
    close_odirect_fds();
    if (exp_bounce_) { free(exp_bounce_); exp_bounce_ = nullptr; exp_bounce_size_ = 0; }
    for (auto ev : expert_copy_ev_) if (ev) cudaEventDestroy(ev);
    if (route_map_host_) cudaFreeHost(route_map_host_);
    if (route_pin_) cudaFreeHost(route_pin_);
    for (auto* p : kv_tmp_dev_) if (p) cudaFree(p);
    for (auto* p : kv_tmp_pin_) if (p) cudaFreeHost(p);
    for (auto* p : kv_tmp_scale_dev_) if (p) cudaFree(p);
    for (auto* p : kv_tmp_scale_pin_) if (p) cudaFreeHost(p);
    for (auto* p : pooled_tmp_dev_) if (p) cudaFree(p);
    for (auto* p : pooled_tmp_pin_) if (p) cudaFreeHost(p);
    if (gather_k_dev_) cudaFree(gather_k_dev_);
    if (gather_v_dev_) cudaFree(gather_v_dev_);
    if (gather_k_pin_) cudaFreeHost(gather_k_pin_);
    if (gather_v_pin_) cudaFreeHost(gather_v_pin_);
    if (gather_kq_dev_) cudaFree(gather_kq_dev_);
    if (gather_vq_dev_) cudaFree(gather_vq_dev_);
    if (gather_ks_dev_) cudaFree(gather_ks_dev_);
    if (gather_vs_dev_) cudaFree(gather_vs_dev_);
    if (gather_kq_pin_) cudaFreeHost(gather_kq_pin_);
    if (gather_vq_pin_) cudaFreeHost(gather_vq_pin_);
    if (gather_ks_pin_) cudaFreeHost(gather_ks_pin_);
    if (gather_vs_pin_) cudaFreeHost(gather_vs_pin_);
    if (indices_pin_) cudaFreeHost(indices_pin_);
    if (ntok_dev_) cudaFree(ntok_dev_);
    if (qsa_cache_kq_) cudaFree(qsa_cache_kq_);
    if (qsa_cache_vq_) cudaFree(qsa_cache_vq_);
    if (qsa_cache_ks_) cudaFree(qsa_cache_ks_);
    if (qsa_cache_vs_) cudaFree(qsa_cache_vs_);
    if (qsa_cache_idx_) cudaFree(qsa_cache_idx_);
    if (qsa_idx_maxnorm_) cudaFree(qsa_idx_maxnorm_);
    if (pref_k_) cudaFree(pref_k_);
    if (pref_v_) cudaFree(pref_v_);
    if (pref_kq_) cudaFree(pref_kq_);
    if (pref_vq_) cudaFree(pref_vq_);
    if (pref_kqs_) cudaFree(pref_kqs_);
    if (pref_vqs_) cudaFree(pref_vqs_);
}

void GpuModel::init_mtp_spec_fields() {
    const ModelConfig& cfg = W_.cfg;
    mtp_kv_block_bytes_ = kv_q8_ ? (int64_t)(8 * kv_dim_ + 16 * kv_scale_count_) : 8192;
    mtp_kv_max_blocks_ = (max_context_tokens_ + 3) / 4 + 1;
    if (kv_q8_) mtp_kv_max_blocks_ = (mtp_kv_max_blocks_ + 63) & ~(int64_t)63;
    mtp_kv_chunk_blocks_ = kv_q8_ ? 4096 : 2048;
    mtp_kv_bytes_ = (size_t)mtp_kv_max_blocks_ * (size_t)mtp_kv_block_bytes_;
    void* p = mmap(nullptr, mtp_kv_bytes_, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) throw std::runtime_error("MTP KV mmap failed");
    mtp_kv_host_ = reinterpret_cast<uint8_t*>(p);
    mtp_kv_dev_ = reinterpret_cast<uint16_t*>(p);
    mtp_kv_reg_blocks_ = 0;
    // Establish UVA mapping on a small first chunk; remaining chunks are registered lazily.
    const int64_t chunk_blocks = mtp_kv_chunk_blocks_;
    const size_t first_bytes = (size_t)std::min<int64_t>(chunk_blocks, mtp_kv_max_blocks_) *
                               (size_t)mtp_kv_block_bytes_;
    cudaError_t e = cudaHostRegister(mtp_kv_host_, first_bytes,
                                     cudaHostRegisterMapped | cudaHostRegisterPortable);
    if (e != cudaSuccess) {
        cudaGetLastError();
        ::munmap(mtp_kv_host_, mtp_kv_bytes_);
        mtp_kv_host_ = nullptr;
        mtp_kv_dev_ = nullptr;
        throw std::runtime_error("MTP KV cudaHostRegister failed");
    }
    void* dp = nullptr;
    cudaError_t ge = cudaHostGetDevicePointer(&dp, mtp_kv_host_, 0);
    if (ge != cudaSuccess || dp != mtp_kv_host_) {
        if (ge != cudaSuccess) cudaGetLastError();
        cudaHostUnregister(mtp_kv_host_);
        ::munmap(mtp_kv_host_, mtp_kv_bytes_);
        mtp_kv_host_ = nullptr;
        mtp_kv_dev_ = nullptr;
        throw std::runtime_error("MTP KV UVA mapping unavailable");
    }
    mtp_kv_reg_blocks_ = std::min<int64_t>(chunk_blocks, mtp_kv_max_blocks_);
    mtp_kv_uva_ok_ = true;
    gdn_layer_ord_.assign((size_t)cfg.num_hidden_layers, -1);
    n_gdn_layers_ = 0;
    for (int i = 0; i < cfg.num_hidden_layers; ++i)
        if (!W_.layers[i].is_full) gdn_layer_ord_[(size_t)i] = n_gdn_layers_++;
    const size_t hc = (size_t)H_ * D_;
    cuda_ok(cudaMalloc(&target_last_hidden_dev_, hc * sizeof(float)), "mtp target hidden");
    cuda_ok(cudaMalloc(&mtp_stack_prev_dev_, hc * sizeof(float)), "mtp prev stack");
    cuda_ok(cudaMalloc(&mtp_stack_cur_dev_, hc * sizeof(float)), "mtp cur stack");
    vram_bytes_ += 3 * hc * sizeof(float);
    cuda_ok(cudaMemset(target_last_hidden_dev_, 0, hc * sizeof(float)), "zero mtp target hidden");
    log_info("MTP speculative mode enabled: draft KV host %.0f MiB (lazy mapped)",
             (double)mtp_kv_bytes_ / (1024.0 * 1024.0));
}

void GpuModel::free_mtp_spec_buffers() {
    if (mtp_kv_host_) {
        if (mtp_kv_uva_ok_) {
            const int64_t chunk_blocks = mtp_kv_chunk_blocks_;
            int64_t start = 0;
            while (start < mtp_kv_reg_blocks_) {
                const int64_t n = std::min<int64_t>(chunk_blocks, mtp_kv_max_blocks_ - start);
                cudaHostUnregister(mtp_kv_host_ + (size_t)start * (size_t)mtp_kv_block_bytes_);
                start += n;
            }
        }
        ::munmap(mtp_kv_host_, mtp_kv_bytes_);
        mtp_kv_host_ = nullptr;
        mtp_kv_dev_ = nullptr;
        mtp_kv_reg_blocks_ = 0;
    }
    auto cfree = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    cfree(target_last_hidden_dev_);
    cfree(mtp_stack_prev_dev_);
    cfree(mtp_stack_cur_dev_);
    cfree(verify_hidden_dev_);
    cfree(verify_gdn_mixed_);
    cfree(verify_ple_normed_);
    if (snap_gdn_) { cudaFree(snap_gdn_); snap_gdn_ = nullptr; }
    if (snap_ple_) { cudaFree(snap_ple_); snap_ple_ = nullptr; }
    if (snap_qsa_raw_) { cudaFree(snap_qsa_raw_); snap_qsa_raw_ = nullptr; }
    if (verify_qsa_raw_) { cudaFree(verify_qsa_raw_); verify_qsa_raw_ = nullptr; }
    if (verify_sel_pin_) { cudaFreeHost(verify_sel_pin_); verify_sel_pin_ = nullptr; }
    if (verify_rw_pin_) { cudaFreeHost(verify_rw_pin_); verify_rw_pin_ = nullptr; }
    if (argmax_scratch_) { cudaFree(argmax_scratch_); argmax_scratch_ = nullptr; }
    if (argmax_out_dev_) { cudaFree(argmax_out_dev_); argmax_out_dev_ = nullptr; }
    if (argmax_pin_) { cudaFreeHost(argmax_pin_); argmax_pin_ = nullptr; }
    argmax_capacity_rows_ = 0;
    verify_buffers_allocated_ = false;
}

bool GpuModel::ensure_mtp_kv_registered(int64_t block_needed) {
    if (!mtp_kv_host_ || !mtp_kv_uva_ok_) return false;
    const int64_t want = std::min<int64_t>(mtp_kv_max_blocks_, block_needed + 1);
    if (want <= mtp_kv_reg_blocks_) return true;
    const int64_t chunk_blocks = mtp_kv_chunk_blocks_;
    while (mtp_kv_reg_blocks_ < want) {
        const int64_t start = mtp_kv_reg_blocks_;
        const int64_t n = std::min<int64_t>(chunk_blocks, mtp_kv_max_blocks_ - start);
        cudaError_t e = cudaHostRegister(mtp_kv_host_ + (size_t)start * (size_t)mtp_kv_block_bytes_,
                                         (size_t)n * (size_t)mtp_kv_block_bytes_,
                                         cudaHostRegisterMapped | cudaHostRegisterPortable);
        if (e != cudaSuccess) {
            cudaGetLastError();
            log_warn("MTP KV chunk register failed: %s", cudaGetErrorString(e));
            return false;
        }
        mtp_kv_reg_blocks_ += n;
    }
    return true;
}

void GpuModel::upload_section_to_vram(const std::string& name, uint8_t* dev, size_t size,
                                     bool keep_host_cache) {
    const SectionMeta& sec = W_.source.section(name);
    (void)size;
    std::vector<uint8_t> buf(8u << 20);
    for (const auto& kv : sec.tensors) {
        const TensorMeta& t = kv.second;
        if (t.size == 0) continue;
        if (t.host_blob) {
            auto bit = W_.source.raw_blobs.find(name + "/" + t.name);
            if (bit == W_.source.raw_blobs.end() || bit->second.size() != t.size)
                throw std::runtime_error("missing host blob for tensor " + t.name);
            cuda_ok(cudaMemcpy(dev + t.offset, bit->second.data(), t.size,
                               cudaMemcpyHostToDevice),
                     ("upload blob " + t.name).c_str());
            continue;
        }
        uint64_t done = 0;
        while (done < t.size) {
            const size_t n = (size_t)std::min<uint64_t>(buf.size(), t.size - done);
            W_.source.read_at(t.src_file, buf.data(), n, t.src_offset + done);
            cuda_ok(cudaMemcpy(dev + t.offset + done, buf.data(), n, cudaMemcpyHostToDevice),
                     ("upload tensor " + t.name).c_str());
            done += n;
        }
        // Static sections live in VRAM for the whole session; drop their host page-cache pages
        // so that memory is available to the expert page-cache tier. lm_head is kept warm
        // because long prefill temporarily releases its VRAM and reloads it per request.
        if (!keep_host_cache)
            (void)::posix_fadvise(W_.source.file_fd(t.src_file), (off_t)t.src_offset,
                                  (off_t)t.size, POSIX_FADV_DONTNEED);
    }
}
void GpuModel::upload_sections() {
    auto upload = [&](const std::string& name, uint8_t** out_dev, size_t& out_size) {
        const SectionMeta& sec = W_.source.section(name);
        out_size = (size_t)sec.size;
        cuda_ok(cudaMalloc(out_dev, out_size), ("cudaMalloc section " + name).c_str());
        vram_bytes_ += out_size;
        upload_section_to_vram(name, *out_dev, out_size, name == "lm_head");
    };
    upload("dense", &dense_dev_, dense_size_);
    upload("lm_head", &lmhead_dev_, lmhead_size_);
}

void GpuModel::alloc_state() {
    const ModelConfig& cfg = W_.cfg;
    state_dev_.resize(cfg.num_hidden_layers);
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        if (W_.layers[i].is_full) {
            const size_t kv_tokens = (size_t)std::max(1, gpu_kv_cap_);
            const size_t kv_count = kv_tokens * (size_t)kv_dim_;
            size_t pool_bytes = (size_t)pooled_blocks_cap_ * (size_t)cfg.indexer_head_dim * 2;
            size_t raw_bytes = (size_t)4 * (size_t)cfg.indexer_head_dim * 2;
            if (kv_q8_) {
                const size_t kv_data = kv_count;  // int8 K/V bytes
                const size_t kv_sc = kv_tokens * (size_t)kv_scale_count_ * sizeof(uint16_t);
                cuda_ok(cudaMalloc(&state_dev_[i].kq_cache, kv_data), "cudaMalloc qsa kq cache");
                cuda_ok(cudaMalloc(&state_dev_[i].vq_cache, kv_data), "cudaMalloc qsa vq cache");
                cuda_ok(cudaMalloc(&state_dev_[i].kq_scale, kv_sc), "cudaMalloc qsa kq scale");
                cuda_ok(cudaMalloc(&state_dev_[i].vq_scale, kv_sc), "cudaMalloc qsa vq scale");
                vram_bytes_ += kv_data * 2 + kv_sc * 2;
            } else {
                const size_t kv_bytes = kv_count * 2;
                cuda_ok(cudaMalloc(&state_dev_[i].k_cache, kv_bytes), "cudaMalloc qsa k cache");
                cuda_ok(cudaMalloc(&state_dev_[i].v_cache, kv_bytes), "cudaMalloc qsa v cache");
                vram_bytes_ += kv_bytes * 2;
            }
            cuda_ok(cudaMalloc(&state_dev_[i].pooled, pool_bytes), "cudaMalloc qsa pooled");
            cuda_ok(cudaMalloc(&state_dev_[i].raw_block, raw_bytes), "cudaMalloc qsa raw block");
            vram_bytes_ += pool_bytes + raw_bytes;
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
    clear_vision_context();
    if (mtp_spec_ && mtp_state_idx_ >= 0) {
        mtp_len_ = 0;
        if (state_dev_[(size_t)mtp_state_idx_].raw_block)
            cuda_ok(cudaMemset(state_dev_[(size_t)mtp_state_idx_].raw_block, 0,
                               (size_t)4 * cfg.indexer_head_dim * 2), "zero mtp raw");
        if (target_last_hidden_dev_)
            cuda_ok(cudaMemset(target_last_hidden_dev_, 0, (size_t)H_ * D_ * sizeof(float)),
                     "zero mtp target hidden");
    }
    kv_.reset_session();
    qsa_kv_cache_reset();
    if (qsa_idx_maxnorm_ && n_qsa_ > 0)
        cuda_ok(cudaMemsetAsync(qsa_idx_maxnorm_, 0, (size_t)n_qsa_ * sizeof(float), 0),
                "reset qsa indexer maxnorm");
    std::fill(qsa_idx_tracked_.begin(), qsa_idx_tracked_.end(), 0);
    for (auto& b : pooled_pending_block_) b = -1;
    if (cache_len_ > kv_hwm_tokens_) kv_hwm_tokens_ = cache_len_;
    kv_deferred_pos_ = -1;
    cache_len_ = 0;
    trace_new_req_ = true;
    fc_swap_pending_ = false;
    for (int s : fc_pin_slots_) ram_protected_[(size_t)s] &= (uint8_t)~4u;
    fc_pin_slots_.clear();
    if (forecaster_.loaded()) forecaster_.mark_new_request();
    if (dflash2_.loaded()) dflash2_.reset();
}

void GpuModel::note_kv_hwm(int64_t tokens) {
    if (tokens > kv_hwm_tokens_) kv_hwm_tokens_ = tokens;
}

bool GpuModel::check_ram_headroom(int64_t needed_tokens, std::string& err_out) const {
    if (cache_len_ > kv_hwm_tokens_) kv_hwm_tokens_ = cache_len_;
    const size_t avail = read_mem_available_bytes();
    if (avail == 0) return true;  // unavailable /proc/meminfo
    constexpr size_t kRuntimeReserve = 512ull << 20;  // 512 MiB anti-swap floor
    constexpr size_t kWarnFloor = 1024ull << 20;      // 1 GiB early warning
    constexpr size_t kCriticalFloor = 256ull << 20;   // refuse even without KV growth
    const int64_t extra_tokens = needed_tokens > kv_hwm_tokens_ ? (needed_tokens - kv_hwm_tokens_) : 0;
    const size_t kv_layers = (size_t)n_qsa_ + (mtp_spec_ ? 1u : 0u);
    const size_t extra_bytes = (size_t)extra_tokens * kv_layers * (size_t)kv_.token_bytes();
    if (extra_bytes > 0) {
        if (avail < extra_bytes + kRuntimeReserve) {
            char msg[360];
            std::snprintf(
                msg, sizeof(msg),
                "request needs ~%.0f MiB more RAM for KV (%lld -> %lld tok) + 512 MiB reserve, "
                "but only %.0f MiB MemAvailable. Close other apps to free RAM, shorten the prompt, "
                "lower --max-context, or quit/restart xxq.",
                (double)extra_bytes / (1024.0 * 1024.0),
                (long long)kv_hwm_tokens_, (long long)needed_tokens,
                (double)avail / (1024.0 * 1024.0));
            err_out = msg;
            log_warn("low memory: %s", msg);
            return false;
        }
        if (avail < extra_bytes + kWarnFloor) {
            log_warn("low system RAM headroom: %.0f MiB MemAvailable for ~%.0f MiB KV growth "
                     "(%lld -> %lld tok); close other apps to avoid swapping",
                     (double)avail / (1024.0 * 1024.0),
                     (double)extra_bytes / (1024.0 * 1024.0),
                     (long long)kv_hwm_tokens_, (long long)needed_tokens);
        }
        return true;
    }
    if (avail < kCriticalFloor) {
        char msg[300];
        std::snprintf(
            msg, sizeof(msg),
            "system RAM critically low (only %.0f MiB MemAvailable); refusing request to avoid "
            "swapping. Close other apps to free RAM or quit/restart xxq with a smaller --max-context.",
            (double)avail / (1024.0 * 1024.0));
        err_out = msg;
        log_warn("low memory: %s", msg);
        return false;
    }
    if (avail < kWarnFloor) {
        log_warn("system RAM is low (%.0f MiB MemAvailable); OS may start swapping if memory "
                 "usage grows — close other apps or restart xxq with a smaller --max-context",
                 (double)avail / (1024.0 * 1024.0));
    }
    return true;
}

void GpuModel::save_checkpoint(const std::string& path) {
    const ModelConfig& cfg = W_.cfg;
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("save_checkpoint: cannot open " + path);
    const uint32_t magic = kv_q8_ ? 0x38515858u : 0x43515858u;  // q8 checkpoints are distinct
    std::fwrite(&magic, sizeof(magic), 1, f);
    int64_t cl = cache_len_;
    int64_t pids[2] = {ple_ids_[0], ple_ids_[1]};
    std::fwrite(&cl, sizeof(cl), 1, f);
    std::fwrite(pids, sizeof(int64_t), 2, f);
    auto write_dev = [&](const void* dev, size_t bytes) {
        std::vector<uint8_t> buf(bytes);
        if (bytes) cuda_ok(cudaMemcpy(buf.data(), dev, bytes, cudaMemcpyDeviceToHost), "ckpt d2h");
        if (bytes && std::fwrite(buf.data(), 1, bytes, f) != bytes)
            throw std::runtime_error("save_checkpoint: short write");
    };
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        const LayerStateDev& ls = state_dev_[(size_t)i];
        if (ls.conv) {
            size_t conv_bytes = (size_t)(2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim +
                                         cfg.linear_num_value_heads * cfg.linear_value_head_dim) *
                                cfg.linear_conv_kernel_dim * 2;
            size_t gdn_bytes = (size_t)cfg.linear_num_value_heads * cfg.linear_key_head_dim *
                               cfg.linear_value_head_dim * 2;
            write_dev(ls.conv, conv_bytes);
            write_dev(ls.gdn, gdn_bytes);
        } else {
            size_t pool_bytes = (size_t)pooled_blocks_cap_ * cfg.indexer_head_dim * 2;
            size_t raw_bytes = (size_t)4 * cfg.indexer_head_dim * 2;
            write_dev(ls.pooled, pool_bytes);
            write_dev(ls.raw_block, raw_bytes);
        }
    }
    if (ple_conv_state_) {
        int win = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
        write_dev(ple_conv_state_, (size_t)H_ * D_ * win * 2);
    }
    std::fclose(f);
}

void GpuModel::load_checkpoint(const std::string& path) {
    const ModelConfig& cfg = W_.cfg;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("load_checkpoint: cannot open " + path);
    uint32_t magic = 0;
    int64_t cl = 0, pids[2] = {0, 0};
    const uint32_t want_magic = kv_q8_ ? 0x38515858u : 0x43515858u;
    if (std::fread(&magic, sizeof(magic), 1, f) != 1 || magic != want_magic)
        throw std::runtime_error("load_checkpoint: bad magic or KV mode mismatch");
    if (std::fread(&cl, sizeof(cl), 1, f) != 1 || std::fread(pids, sizeof(int64_t), 2, f) != 2)
        throw std::runtime_error("load_checkpoint: short header");
    if (cl < 0 || cl > max_context_tokens_)
        throw std::runtime_error("load_checkpoint: cache_len exceeds max_context");
    auto read_dev = [&](void* dev, size_t bytes) {
        std::vector<uint8_t> buf(bytes);
        if (bytes && std::fread(buf.data(), 1, bytes, f) != bytes)
            throw std::runtime_error("load_checkpoint: short read");
        if (bytes) cuda_ok(cudaMemcpy(dev, buf.data(), bytes, cudaMemcpyHostToDevice), "ckpt h2d");
    };
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        const LayerStateDev& ls = state_dev_[(size_t)i];
        if (ls.conv) {
            size_t conv_bytes = (size_t)(2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim +
                                         cfg.linear_num_value_heads * cfg.linear_value_head_dim) *
                                cfg.linear_conv_kernel_dim * 2;
            size_t gdn_bytes = (size_t)cfg.linear_num_value_heads * cfg.linear_key_head_dim *
                               cfg.linear_value_head_dim * 2;
            read_dev(ls.conv, conv_bytes);
            read_dev(ls.gdn, gdn_bytes);
        } else {
            size_t pool_bytes = (size_t)pooled_blocks_cap_ * cfg.indexer_head_dim * 2;
            size_t raw_bytes = (size_t)4 * cfg.indexer_head_dim * 2;
            read_dev(ls.pooled, pool_bytes);
            read_dev(ls.raw_block, raw_bytes);
        }
    }
    if (ple_conv_state_) {
        int win = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
        read_dev(ple_conv_state_, (size_t)H_ * D_ * win * 2);
    }
    if (std::fgetc(f) != EOF) throw std::runtime_error("load_checkpoint: trailing bytes");
    std::fclose(f);
    cache_len_ = cl;
    ple_ids_[0] = pids[0];
    ple_ids_[1] = pids[1];
    if (qsa_idx_maxnorm_ && n_qsa_ > 0)
        cuda_ok(cudaMemsetAsync(qsa_idx_maxnorm_, 0, (size_t)n_qsa_ * sizeof(float), 0),
                "reset qsa indexer maxnorm on load");
    std::fill(qsa_idx_tracked_.begin(), qsa_idx_tracked_.end(), 0);
    for (auto& b : pooled_pending_block_) b = -1;
    kv_deferred_pos_ = -1;
}

float* GpuModel::alloc_f32(int n) {
    size_t nn = (size_t)((n + 31) / 32 * 32);
    if (arena_used_ + nn > arena_floats_) {
        char msg[160];
        std::snprintf(msg, sizeof(msg), "GPU arena exhausted (used=%zu req=%zu cap=%zu)",
                      (size_t)arena_used_, (size_t)nn, (size_t)arena_floats_);
        throw std::runtime_error(msg);
    }
    float* p = arena_ + arena_used_;
    arena_used_ += nn;
    return p;
}

uint8_t* GpuModel::tensor_dev_ptr(const TensorRef& t) const {
    if (!t.valid) throw std::runtime_error("invalid tensor ref");
    const SectionMeta& sec = W_.source.section(t.section);
    uint8_t* base = nullptr;
    if (t.section == "dense") base = dense_dev_;
    else if (t.section == "lm_head") base = lmhead_dev_;
    else if (t.section == "mtp" && mtp_dev_) base = mtp_dev_;
    else throw std::runtime_error("section not uploaded to VRAM: " + t.section);
    return base + (t.offset - sec.offset);
}

const uint16_t* GpuModel::tensor_dev_u16(const TensorRef& t) const {
    return reinterpret_cast<const uint16_t*>(tensor_dev_ptr(t));
}

const uint16_t* GpuModel::exl3_ptr(const std::string& section, uint64_t abs_off) const {
    const SectionMeta& sec = W_.source.section(section);
    uint8_t* base = nullptr;
    if (section == "dense") base = dense_dev_;
    else if (section == "lm_head") base = lmhead_dev_;
    else if (section == "mtp" && mtp_dev_) base = mtp_dev_;
    else throw std::runtime_error("section not uploaded to VRAM: " + section);
    return reinterpret_cast<const uint16_t*>(base + (abs_off - sec.offset));
}

void GpuModel::release_lmhead_vram() {
    if (!lmhead_dev_) return;
    cudaDeviceSynchronize();
    cudaFree(lmhead_dev_);
    lmhead_dev_ = nullptr;
    vram_bytes_ -= lmhead_size_;
    start_lmhead_host_prefetch();
}

void GpuModel::start_lmhead_host_prefetch() {
    if (lmhead_size_ == 0 || lmhead_host_ != nullptr || lmhead_host_thread_.joinable()) return;
    lmhead_host_err_.clear();
    lmhead_host_ready_ = false;
    lmhead_host_thread_ = std::thread([this]() {
        void* p = nullptr;
        bool pinned = true;
        if (cudaHostAlloc(&p, lmhead_size_, cudaHostAllocDefault) != cudaSuccess) {
            (void)cudaGetLastError();
            pinned = false;
            if (posix_memalign(&p, 4096, (lmhead_size_ + 4095) & ~(size_t)4095) != 0) {
                lmhead_host_err_ = "lm_head host allocation failed";
                return;
            }
        }
        try {
            const SectionMeta& sec = W_.source.section("lm_head");
            uint8_t* dst = reinterpret_cast<uint8_t*>(p);
            std::vector<uint8_t> scrape;
            for (const auto& kv : sec.tensors) {
                const TensorMeta& t = kv.second;
                if (t.size == 0) continue;
                if (t.host_blob) {
                    auto bit = W_.source.raw_blobs.find("lm_head/" + t.name);
                    if (bit == W_.source.raw_blobs.end() || bit->second.size() != t.size)
                        throw std::runtime_error("missing host blob for tensor " + t.name);
                    std::memcpy(dst + t.offset, bit->second.data(), t.size);
                    continue;
                }
                uint64_t done = 0;
                while (done < t.size) {
                    const size_t n = (size_t)std::min<uint64_t>(16ull << 20, t.size - done);
                    W_.source.read_at(t.src_file, dst + t.offset + done, n, t.src_offset + done);
                    done += n;
                }
            }
            lmhead_host_ = dst;
            lmhead_host_pinned_ = pinned;
            lmhead_host_ready_ = true;
        } catch (const std::exception& e) {
            lmhead_host_err_ = e.what();
            if (pinned) cudaFreeHost(p);
            else free(p);
        } catch (...) {
            lmhead_host_err_ = "lm_head prefetch failed";
            if (pinned) cudaFreeHost(p);
            else free(p);
        }
    });
}

void GpuModel::reload_lmhead_vram() {
    if (lmhead_dev_ || lmhead_size_ == 0) return;
    if (lmhead_host_thread_.joinable()) lmhead_host_thread_.join();
    size_t free_b = 0, total_b = 0;
    cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo lmhead reload");
    const size_t need = lmhead_size_ + (16ull << 20);
    if (free_b < need && exp_slots_ > 256 && exp_record_size_ > 0) {
        const size_t short_b = need - free_b;
        const int drop = (int)((short_b + (size_t)exp_record_size_ - 1) / (size_t)exp_record_size_) + 8;
        const int target = std::max(256, exp_slots_ - drop);
        if (target < exp_slots_) resize_expert_cache(target);
    }
    cuda_ok(cudaMalloc(&lmhead_dev_, lmhead_size_), "cudaMalloc lmhead reload");
    vram_bytes_ += lmhead_size_;
    if (lmhead_host_ready_ && lmhead_host_ != nullptr) {
        cuda_ok(cudaMemcpyAsync(lmhead_dev_, lmhead_host_, lmhead_size_,
                                cudaMemcpyHostToDevice, 0),
                 "reload lm_head from host mirror");
        cuda_ok(cudaStreamSynchronize(0), "reload lm_head sync");
        // Release the mirror immediately so it never reduces MemAvailable for decode/KV
        // admission (the next prefill prefetches it again while its arena runs).
        if (lmhead_host_pinned_) cudaFreeHost(lmhead_host_);
        else free(lmhead_host_);
        lmhead_host_ = nullptr;
        lmhead_host_pinned_ = false;
        lmhead_host_ready_ = false;
        return;
    }
    if (!lmhead_host_err_.empty()) {
        // Prefetch failed; fall back to a direct page-cache upload.
        lmhead_host_err_.clear();
    }
    upload_section_to_vram("lm_head", lmhead_dev_, lmhead_size_, true);
}

void GpuModel::release_gpu_kv_mirror() {
    if (mirror_released_) return;
    cudaDeviceSynchronize();
    const ModelConfig& cfg = W_.cfg;
    const size_t per_layer = (size_t)std::max(1, gpu_kv_cap_) * kv_token_bytes();
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        if (!W_.layers[i].is_full) continue;
        LayerStateDev& ls = state_dev_[(size_t)i];
        if (ls.k_cache) { cudaFree(ls.k_cache); ls.k_cache = nullptr; }
        if (ls.v_cache) { cudaFree(ls.v_cache); ls.v_cache = nullptr; }
        if (ls.kq_cache) { cudaFree(ls.kq_cache); ls.kq_cache = nullptr; }
        if (ls.vq_cache) { cudaFree(ls.vq_cache); ls.vq_cache = nullptr; }
        if (ls.kq_scale) { cudaFree(ls.kq_scale); ls.kq_scale = nullptr; }
        if (ls.vq_scale) { cudaFree(ls.vq_scale); ls.vq_scale = nullptr; }
        vram_bytes_ -= per_layer;
        mirror_freed_bytes_ += per_layer;
    }
    mirror_released_ = true;
}

void GpuModel::ensure_gpu_kv_mirror() {
    if (!mirror_released_) return;
    const ModelConfig& cfg = W_.cfg;
    const size_t kv_tokens = (size_t)std::max(1, gpu_kv_cap_);
    const size_t per_layer = kv_tokens * kv_token_bytes();
    const size_t need = per_layer * (size_t)cfg.n_full_layers;
    size_t free_b = 0, total_b = 0;
    cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo mirror restore");
    if (free_b < need + (64ull << 20)) {
        const size_t short_b = need + (64ull << 20) - free_b;
        const int drop = std::min(exp_slots_ - 256, (int)((short_b + exp_record_size_ - 1) / exp_record_size_));
        if (drop > 0) resize_expert_cache(exp_slots_ - drop);
    }
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        if (!W_.layers[i].is_full) continue;
        LayerStateDev& ls = state_dev_[(size_t)i];
        if (kv_q8_) {
            const size_t kv_data = kv_tokens * (size_t)kv_dim_;
            const size_t kv_sc = kv_tokens * (size_t)kv_scale_count_ * sizeof(uint16_t);
            cuda_ok(cudaMalloc(&ls.kq_cache, kv_data), "cudaMalloc qsa kq restore");
            cuda_ok(cudaMalloc(&ls.vq_cache, kv_data), "cudaMalloc qsa vq restore");
            cuda_ok(cudaMalloc(&ls.kq_scale, kv_sc), "cudaMalloc qsa kq scale restore");
            cuda_ok(cudaMalloc(&ls.vq_scale, kv_sc), "cudaMalloc qsa vq scale restore");
        } else {
            const size_t kv_bytes = kv_tokens * (size_t)kv_dim_ * sizeof(uint16_t);
            cuda_ok(cudaMalloc(&ls.k_cache, kv_bytes), "cudaMalloc qsa k restore");
            cuda_ok(cudaMalloc(&ls.v_cache, kv_bytes), "cudaMalloc qsa v restore");
        }
        vram_bytes_ += per_layer;
    }
    mirror_released_ = false;
    mirror_freed_bytes_ = 0;
}

void GpuModel::print_cache_summary() const {
    int vram_occ = 0, ram_occ = 0, dup = 0, either = 0;
    if (!exp_map_.empty() && exp_map_.size() == ram_map_.size()) {
        for (size_t i = 0; i < exp_map_.size(); ++i) {
            const bool v = exp_map_[i] >= 0, r = ram_map_[i] >= 0;
            vram_occ += v; ram_occ += r; dup += (v && r); either += (v || r);
        }
    }
    std::fprintf(stderr,
                 "[cache] vram=%d/%d ram=%d/%d ram_free=%zu dup=%d unique=%d exp_hits=%llu exp_misses=%llu "
                 "ram_hits=%llu ram_misses=%llu\n",
                 vram_occ, exp_slots_, ram_occ, ram_slots_, ram_free_total_, dup, either,
                 (unsigned long long)exp_hits_, (unsigned long long)exp_misses_,
                 (unsigned long long)ram_hits_, (unsigned long long)ram_misses_);
}

}  // namespace xxq
