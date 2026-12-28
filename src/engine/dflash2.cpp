#include "engine/dflash2.hpp"
#include "cuda/dflash2_ops.hpp"
#include "engine/engine_log.hpp"
#include "util/json.hpp"
#include "loader/safetensors.hpp"
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace xxq {
namespace {

inline void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("dflash2 cuda error (") + what + "): " + cudaGetErrorString(e));
}

inline size_t align256(size_t n) { return (n + 255ull) & ~255ull; }

bool parse_config_json(const std::filesystem::path& p, DFlash2Config& cfg, std::string& err) {
    std::ifstream ifs(p);
    if (!ifs) return true;  // optional
    std::stringstream ss;
    ss << ifs.rdbuf();
    Json j;
    try {
        j = Json::parse(ss.str());
    } catch (const std::exception& e) {
        err = std::string("failed parsing dflash2 config.json: ") + e.what();
        return false;
    }
    auto gi = [&](const Json& obj, const char* k, int& dst) {
        if (obj.is_object() && obj.contains(k) && !obj.at(k).is_null()) dst = (int)obj.at(k).as_int();
    };
    auto gf = [&](const Json& obj, const char* k, float& dst) {
        if (obj.is_object() && obj.contains(k) && !obj.at(k).is_null()) dst = (float)obj.at(k).as_double();
    };
    gi(j, "hidden_size", cfg.hidden_size);
    gi(j, "intermediate_size", cfg.intermediate_size);
    gi(j, "vocab_size", cfg.vocab_size);
    gi(j, "num_hidden_layers", cfg.num_layers);
    gi(j, "num_attention_heads", cfg.num_heads);
    gi(j, "num_key_value_heads", cfg.num_kv_heads);
    gi(j, "head_dim", cfg.head_dim);
    gi(j, "sliding_window", cfg.sliding_window);
    gi(j, "block_size", cfg.block_size);
    gf(j, "rms_norm_eps", cfg.rms_norm_eps);
    gf(j, "rope_theta", cfg.rope_theta);
    if (j.contains("dflash_config") && j.at("dflash_config").is_object()) {
        const Json& dc = j.at("dflash_config");
        gi(dc, "block_size", cfg.block_size);
        gi(dc, "conv_group_size", cfg.conv_group_size);
        gi(dc, "selector_rank", cfg.selector_rank);
        gi(dc, "selector_top_k", cfg.selector_top_k);
        gi(dc, "mask_token_id", cfg.mask_token_id);
        if (dc.contains("target_layer_ids") && dc.at("target_layer_ids").is_array()) {
            cfg.target_layer_ids.clear();
            for (const auto& v : dc.at("target_layer_ids").arr) cfg.target_layer_ids.push_back((int)v.as_int());
        }
    }
    return true;
}

}  // namespace

DFlash2Drafter::~DFlash2Drafter() { unload(); }

void DFlash2Drafter::unload() {
    auto dfree = [](auto*& p) {
        if (p) { cudaFree(p); p = nullptr; }
    };
    auto hfree = [](auto*& p) {
        if (p) { cudaFreeHost(p); p = nullptr; }
    };
    dfree(w_dev_);
    hfree(cb_host_);
    pred_dev_ = succ_dev_ = nullptr;
    dfree(k_ring_);
    dfree(v_ring_);
    dfree(taps_bf16_);
    dfree(ctx_f32_);
    dfree(ctx_bf16_);
    dfree(x_f32_);
    dfree(xn_f32_);
    dfree(xn_bf16_);
    dfree(dyn_f32_);
    dfree(bh_f32_);
    dfree(bh_bf16_);
    dfree(q_f32_);
    dfree(k_f32_);
    dfree(v_f32_);
    dfree(q_rot_);
    dfree(ao_bf16_);
    dfree(tmp_f32_);
    dfree(gate_f32_);
    dfree(up_f32_);
    dfree(mlp_bf16_);
    dfree(h_sel_f32_);
    dfree(logits_dev_);
    dfree(cand_ids_);
    dfree(cand_lp_);
    dfree(out_ids_dev_);
    hfree(out_ids_pin_);
    hfree(block_emb_pin_);
    layers_.clear();
    loaded_ = false;
    vram_bytes_ = 0;
    host_bytes_ = 0;
    ctx_len_ = 0;
    min_pos_ = 0;
}

void DFlash2Drafter::reset() {
    ctx_len_ = 0;
    min_pos_ = 0;
}

bool DFlash2Drafter::load(const std::string& path, int expected_hidden, int expected_vocab,
                          std::string& err) {
    unload();
    namespace fs = std::filesystem;
    fs::path st_path(path);
    fs::path cfg_path;
    if (fs::is_directory(st_path)) {
        cfg_path = st_path / "config.json";
        st_path = st_path / "model.safetensors";
    } else {
        cfg_path = st_path.parent_path() / "config.json";
    }
    if (!fs::is_regular_file(st_path)) {
        err = "dflash2 safetensors not found: " + st_path.string();
        return false;
    }
    cfg_ = DFlash2Config{};
    if (!cfg_path.empty() && fs::is_regular_file(cfg_path)) {
        if (!parse_config_json(cfg_path, cfg_, err)) return false;
    }
    if (cfg_.hidden_size != expected_hidden) {
        err = "dflash2 hidden_size mismatch";
        return false;
    }
    if (cfg_.vocab_size != expected_vocab) {
        err = "dflash2 vocab_size mismatch";
        return false;
    }
    if (cfg_.head_dim != 128 || cfg_.block_size < 2 || cfg_.block_size > 16 ||
        cfg_.num_layers < 1 || cfg_.target_layer_ids.empty()) {
        err = "dflash2 unsupported geometry";
        return false;
    }

    try {
        SafetensorsFile sf;
        sf.open(st_path.string());
        struct FdGuard {
            int fd = -1;
            ~FdGuard() { if (fd >= 0) ::close(fd); }
        } fg{::open(st_path.string().c_str(), O_RDONLY)};
        if (fg.fd < 0)
            throw std::runtime_error("dflash2 failed opening safetensors fd: " + st_path.string());
        auto read_t = [&](const TensorEntry& ti, void* dst) {
            const uint64_t nb = sf.nbytes(ti);
            if (SafetensorsFile::pread_exact(fg.fd, dst, (size_t)nb, sf.abs_begin(ti)) != (ssize_t)nb)
                throw std::runtime_error("dflash2 short read at offset " + std::to_string(ti.begin));
        };

        auto find_t = [&](const std::string& name) -> const TensorEntry& {
            auto it = sf.tensors.find(name);
            if (it == sf.tensors.end())
                throw std::runtime_error("dflash2 missing tensor: " + name);
            if (it->second.dtype != "BF16")
                throw std::runtime_error("dflash2 expected BF16 tensor: " + name);
            return it->second;
        };

        // Plan GPU weight slab vs host-mapped selector codebooks.
        size_t gpu_total = 0;
        std::vector<std::pair<std::string, size_t>> gpu_plan;
        auto plan_gpu = [&](const std::string& name) -> size_t {
            const auto& ti = find_t(name);
            const size_t off = gpu_total;
            gpu_plan.push_back({name, off});
            gpu_total += align256((size_t)sf.nbytes(ti));
            return off;
        };
        const size_t off_fc = plan_gpu("fc.weight");
        const size_t off_hn = plan_gpu("hidden_norm.weight");
        const size_t off_nm = plan_gpu("norm.weight");
        const size_t off_sh = plan_gpu("candidate_selector.hidden_projection.weight");

        struct LayerOffs {
            size_t attn_norm, ffn_norm, q_norm, k_norm, base_a, base_f, conv_a, conv_f;
            size_t q, k, v, o, gate, up, down;
        };
        std::vector<LayerOffs> loffs((size_t)cfg_.num_layers);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            auto& lo = loffs[(size_t)l];
            lo.attn_norm = plan_gpu(p + "input_layernorm.weight");
            lo.ffn_norm = plan_gpu(p + "post_attention_layernorm.weight");
            lo.q_norm = plan_gpu(p + "self_attn.q_norm.weight");
            lo.k_norm = plan_gpu(p + "self_attn.k_norm.weight");
            lo.base_a = plan_gpu(p + "attention_conv.base_kernel");
            lo.base_f = plan_gpu(p + "mlp_conv.base_kernel");
            lo.conv_a = plan_gpu(p + "attention_conv.kernel_projection.weight");
            lo.conv_f = plan_gpu(p + "mlp_conv.kernel_projection.weight");
            lo.q = plan_gpu(p + "self_attn.q_proj.weight");
            lo.k = plan_gpu(p + "self_attn.k_proj.weight");
            lo.v = plan_gpu(p + "self_attn.v_proj.weight");
            lo.o = plan_gpu(p + "self_attn.o_proj.weight");
            lo.gate = plan_gpu(p + "mlp.gate_proj.weight");
            lo.up = plan_gpu(p + "mlp.up_proj.weight");
            lo.down = plan_gpu(p + "mlp.down_proj.weight");
        }

        // Verify fc input width matches target_layer_ids.size() * hidden_size.
        const auto& fc_ti = find_t("fc.weight");
        if (fc_ti.shape.size() != 2 || (int)fc_ti.shape[0] != cfg_.hidden_size ||
            (int)fc_ti.shape[1] != tap_ld()) {
            throw std::runtime_error("dflash2 fc.weight shape does not match target_layer_ids");
        }

        ck(cudaMalloc(&w_dev_, gpu_total), "malloc weights");
        vram_bytes_ += gpu_total;
        std::vector<uint8_t> staging;
        for (const auto& [name, off] : gpu_plan) {
            const auto& ti = sf.tensors.at(name);
            const size_t nb = (size_t)sf.nbytes(ti);
            staging.resize(nb);
            read_t(ti, staging.data());
            ck(cudaMemcpy(w_dev_ + off, staging.data(), nb, cudaMemcpyHostToDevice),
               "upload weight");
        }
        auto ptr = [&](size_t off) -> const uint16_t* {
            return reinterpret_cast<const uint16_t*>(w_dev_ + off);
        };
        fc_w_ = ptr(off_fc);
        hidden_norm_w_ = ptr(off_hn);
        norm_w_ = ptr(off_nm);
        sel_h_w_ = ptr(off_sh);
        layers_.resize((size_t)cfg_.num_layers);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const auto& lo = loffs[(size_t)l];
            layers_[(size_t)l] = LayerPtrs{
                ptr(lo.attn_norm), ptr(lo.ffn_norm), ptr(lo.q_norm), ptr(lo.k_norm),
                ptr(lo.base_a), ptr(lo.base_f), ptr(lo.conv_a), ptr(lo.conv_f),
                ptr(lo.q), ptr(lo.k), ptr(lo.v), ptr(lo.o),
                ptr(lo.gate), ptr(lo.up), ptr(lo.down),
            };
        }

        // Load selector codebooks into pinned host-mapped memory (saves ~242.5 MiB VRAM!).
        const auto& pred_ti = find_t("candidate_selector.predecessor_codebook");
        const auto& succ_ti = find_t("candidate_selector.successor_codebook");
        const size_t pred_off = 0;
        const size_t succ_off = align256((size_t)sf.nbytes(pred_ti));
        const size_t cb_bytes = succ_off + align256((size_t)sf.nbytes(succ_ti));
        ck(cudaHostAlloc(&cb_host_, cb_bytes, cudaHostAllocMapped), "hostalloc codebooks");
        host_bytes_ += cb_bytes;
        read_t(pred_ti, reinterpret_cast<uint8_t*>(cb_host_) + pred_off);
        read_t(succ_ti, reinterpret_cast<uint8_t*>(cb_host_) + succ_off);
        void* cb_dev_ptr = nullptr;
        ck(cudaHostGetDevicePointer(&cb_dev_ptr, cb_host_, 0), "hostgetdevptr codebooks");
        pred_dev_ = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(cb_dev_ptr) + pred_off);
        succ_dev_ = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(cb_dev_ptr) + succ_off);

        // Sliding-window KV rings: +block_size+8 extra slots so drafting a block never overwrites
        // the oldest context slot needed by row 0 of that block.
        ring_cap_ = cfg_.sliding_window + cfg_.block_size + 8;
        const size_t kv_elems = (size_t)cfg_.num_layers * (size_t)ring_cap_ *
                                (size_t)cfg_.num_kv_heads * (size_t)cfg_.head_dim;
        ck(cudaMalloc(&k_ring_, kv_elems * sizeof(uint16_t)), "malloc k_ring");
        ck(cudaMalloc(&v_ring_, kv_elems * sizeof(uint16_t)), "malloc v_ring");
        vram_bytes_ += kv_elems * 2 * sizeof(uint16_t);

        // Reusable scratch buffers.
        const int H = cfg_.hidden_size, I = cfg_.intermediate_size;
        const int G = H / cfg_.conv_group_size;
        const int ld_dyn = 4 * G;
        const int AQ = cfg_.num_heads * cfg_.head_dim;
        const int AKV = cfg_.num_kv_heads * cfg_.head_dim;
        const int B = cfg_.block_size;
        const int maxR = std::max(kCtxChunk, B);
        auto am = [&](auto*& p, size_t count) {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(p)>>;
            ck(cudaMalloc(&p, count * sizeof(T)), "malloc scratch");
            vram_bytes_ += count * sizeof(T);
        };
        am(taps_bf16_, (size_t)kCtxChunk * tap_ld());
        am(ctx_f32_, (size_t)kCtxChunk * H);
        am(ctx_bf16_, (size_t)kCtxChunk * H);
        am(x_f32_, (size_t)B * H);
        am(xn_f32_, (size_t)B * H);
        am(xn_bf16_, (size_t)B * H);
        am(dyn_f32_, (size_t)B * ld_dyn);
        am(bh_f32_, (size_t)B * H);
        am(bh_bf16_, (size_t)B * H);
        am(q_f32_, (size_t)B * AQ);
        am(k_f32_, (size_t)maxR * AKV);
        am(v_f32_, (size_t)maxR * AKV);
        am(q_rot_, (size_t)B * AQ);
        am(ao_bf16_, (size_t)B * AQ);
        am(tmp_f32_, (size_t)B * H);
        am(gate_f32_, (size_t)B * I);
        am(up_f32_, (size_t)B * I);
        am(mlp_bf16_, (size_t)B * I);
        am(h_sel_f32_, (size_t)B * cfg_.selector_rank);
        am(logits_dev_, (size_t)(B - 1) * cfg_.vocab_size);
        am(cand_ids_, (size_t)(B - 1) * cfg_.selector_top_k);
        am(cand_lp_, (size_t)(B - 1) * cfg_.selector_top_k);
        am(out_ids_dev_, (size_t)(B - 1));
        ck(cudaHostAlloc(&out_ids_pin_, (size_t)(B - 1) * sizeof(int32_t), cudaHostAllocDefault),
           "hostalloc out_ids");
        ck(cudaHostAlloc(&block_emb_pin_, (size_t)B * H * sizeof(float), cudaHostAllocDefault),
           "hostalloc block_emb");
        loaded_ = true;
        log_info("dflash2 loaded: %s (layers=%d block=%d window=%d conv_g=%d rank=%d topk=%d "
                 "vram=%.1f MiB host_cb=%.1f MiB)",
                 st_path.string().c_str(), cfg_.num_layers, cfg_.block_size, cfg_.sliding_window,
                 cfg_.conv_group_size, cfg_.selector_rank, cfg_.selector_top_k,
                 vram_bytes_ / (1024.0 * 1024.0), host_bytes_ / (1024.0 * 1024.0));
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        unload();
        return false;
    }
}

void DFlash2Drafter::commit_context(const float* taps_dev, int64_t pos0, int n_rows,
                                    cudaStream_t s) {
    if (!loaded_ || n_rows <= 0) return;
    const int H = cfg_.hidden_size, AKV = cfg_.num_kv_heads * cfg_.head_dim;
    const int tld = tap_ld();
    const size_t ring_layer = (size_t)ring_cap_ * AKV;
    // Skip rows older than sliding_window to keep prefill fast on 200K-512K prompts.
    const int keep = std::min(n_rows, cfg_.sliding_window);
    const int skip = n_rows - keep;
    for (int off = skip; off < n_rows; off += kCtxChunk) {
        const int m = std::min(kCtxChunk, n_rows - off);
        const int64_t p0 = pos0 + off;
        dflash2::f32_to_bf16(taps_dev + (size_t)off * tld, taps_bf16_, (int64_t)m * tld, s);
        dflash2::bf16_linear(taps_bf16_, fc_w_, ctx_f32_, m, H, tld, s);
        dflash2::rms_norm(ctx_f32_, hidden_norm_w_, nullptr, ctx_bf16_, m, H, cfg_.rms_norm_eps, s);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const LayerPtrs& L = layers_[(size_t)l];
            dflash2::bf16_linear(ctx_bf16_, L.k, k_f32_, m, AKV, H, s);
            dflash2::bf16_linear(ctx_bf16_, L.v, v_f32_, m, AKV, H, s);
            dflash2::qk_norm_rope_store(nullptr, k_f32_, v_f32_, nullptr, L.k_norm, nullptr,
                                        k_ring_ + (size_t)l * ring_layer,
                                        v_ring_ + (size_t)l * ring_layer,
                                        p0, m, cfg_.num_heads, cfg_.num_kv_heads, cfg_.head_dim,
                                        ring_cap_, cfg_.rms_norm_eps, cfg_.rope_theta, s);
        }
    }
    const int64_t new_end = pos0 + n_rows;
    if (new_end > ctx_len_) ctx_len_ = new_end;
    if (ctx_len_ - cfg_.sliding_window > min_pos_)
        min_pos_ = ctx_len_ - cfg_.sliding_window;
}

void DFlash2Drafter::commit_context_bf16_host(const uint16_t* taps_bf16_host, int64_t pos0,
                                              int n_rows, cudaStream_t s) {
    if (!loaded_ || n_rows <= 0) return;
    const int H = cfg_.hidden_size, AKV = cfg_.num_kv_heads * cfg_.head_dim;
    const int tld = tap_ld();
    const size_t ring_layer = (size_t)ring_cap_ * AKV;
    const int keep = std::min(n_rows, cfg_.sliding_window);
    const int skip = n_rows - keep;
    for (int off = skip; off < n_rows; off += kCtxChunk) {
        const int m = std::min(kCtxChunk, n_rows - off);
        const int64_t p0 = pos0 + off;
        ck(cudaMemcpyAsync(taps_bf16_, taps_bf16_host + (size_t)off * tld,
                           (size_t)m * tld * sizeof(uint16_t), cudaMemcpyHostToDevice, s),
           "dflash2 ctx bf16 h2d");
        dflash2::bf16_linear(taps_bf16_, fc_w_, ctx_f32_, m, H, tld, s);
        dflash2::rms_norm(ctx_f32_, hidden_norm_w_, nullptr, ctx_bf16_, m, H, cfg_.rms_norm_eps, s);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const LayerPtrs& L = layers_[(size_t)l];
            dflash2::bf16_linear(ctx_bf16_, L.k, k_f32_, m, AKV, H, s);
            dflash2::bf16_linear(ctx_bf16_, L.v, v_f32_, m, AKV, H, s);
            dflash2::qk_norm_rope_store(nullptr, k_f32_, v_f32_, nullptr, L.k_norm, nullptr,
                                        k_ring_ + (size_t)l * ring_layer,
                                        v_ring_ + (size_t)l * ring_layer,
                                        p0, m, cfg_.num_heads, cfg_.num_kv_heads, cfg_.head_dim,
                                        ring_cap_, cfg_.rms_norm_eps, cfg_.rope_theta, s);
        }
        ck(cudaStreamSynchronize(s), "dflash2 ctx bf16 sync");
    }
    const int64_t new_end = pos0 + n_rows;
    if (new_end > ctx_len_) ctx_len_ = new_end;
    if (ctx_len_ - cfg_.sliding_window > min_pos_)
        min_pos_ = ctx_len_ - cfg_.sliding_window;
}

void DFlash2Drafter::copy_tap_rows_bf16_to_host(const float* src_dev, uint16_t* dst_host,
                                                int dst_row_stride, int rows, int hidden,
                                                cudaStream_t s) {
    if (!loaded_ || rows <= 0) return;
    const int max_rows = (kCtxChunk * tap_ld()) / hidden;
    for (int off = 0; off < rows; off += max_rows) {
        const int m = std::min(max_rows, rows - off);
        dflash2::f32_to_bf16(src_dev + (size_t)off * hidden, taps_bf16_, (int64_t)m * hidden, s);
        ck(cudaMemcpy2DAsync(dst_host + (size_t)off * dst_row_stride,
                             (size_t)dst_row_stride * sizeof(uint16_t),
                             taps_bf16_, (size_t)hidden * sizeof(uint16_t),
                             (size_t)hidden * sizeof(uint16_t), (size_t)m,
                             cudaMemcpyDeviceToHost, s),
           "dflash2 tap d2h");
        ck(cudaStreamSynchronize(s), "dflash2 tap d2h sync");
    }
}

float* DFlash2Drafter::run_backbone(const float* anchor_emb, const float* mask_emb,
                                    int64_t pos0, int draft_w, cudaStream_t s) {
    const int H = cfg_.hidden_size, I = cfg_.intermediate_size;
    const int G = H / cfg_.conv_group_size;
    const int ld_dyn = 4 * G;
    const int AQ = cfg_.num_heads * cfg_.head_dim;
    const int AKV = cfg_.num_kv_heads * cfg_.head_dim;
    const int B = draft_w + 1;
    const size_t ring_layer = (size_t)ring_cap_ * AKV;

    std::memcpy(block_emb_pin_, anchor_emb, (size_t)H * sizeof(float));
    for (int t = 1; t < B; ++t)
        std::memcpy(block_emb_pin_ + (size_t)t * H, mask_emb, (size_t)H * sizeof(float));
    ck(cudaMemcpyAsync(x_f32_, block_emb_pin_, (size_t)B * H * sizeof(float),
                       cudaMemcpyHostToDevice, s), "upload block emb");

    for (int l = 0; l < cfg_.num_layers; ++l) {
        const LayerPtrs& L = layers_[(size_t)l];
        // Attention sublayer with grouped dynamic two-tap conv wrapper.
        dflash2::rms_norm(x_f32_, L.attn_norm, xn_f32_, xn_bf16_, B, H, cfg_.rms_norm_eps, s);
        dflash2::bf16_linear(xn_bf16_, L.conv_a, dyn_f32_, B, ld_dyn, H, s);
        dflash2::dyn_conv2(xn_f32_, dyn_f32_, ld_dyn, 0, L.base_a, 0, nullptr, bh_bf16_, false,
                           B, H, cfg_.conv_group_size, s);
        dflash2::bf16_linear(bh_bf16_, L.q, q_f32_, B, AQ, H, s);
        dflash2::bf16_linear(bh_bf16_, L.k, k_f32_, B, AKV, H, s);
        dflash2::bf16_linear(bh_bf16_, L.v, v_f32_, B, AKV, H, s);
        dflash2::qk_norm_rope_store(q_f32_, k_f32_, v_f32_, L.q_norm, L.k_norm, q_rot_,
                                    k_ring_ + (size_t)l * ring_layer,
                                    v_ring_ + (size_t)l * ring_layer,
                                    pos0, B, cfg_.num_heads, cfg_.num_kv_heads, cfg_.head_dim,
                                    ring_cap_, cfg_.rms_norm_eps, cfg_.rope_theta, s);
        dflash2::gqa_window_attn_bf16(q_rot_,
                                      k_ring_ + (size_t)l * ring_layer,
                                      v_ring_ + (size_t)l * ring_layer,
                                      ao_bf16_, pos0, B, cfg_.num_heads, cfg_.num_kv_heads,
                                      cfg_.head_dim, ring_cap_, cfg_.sliding_window, min_pos_, s);
        dflash2::bf16_linear(ao_bf16_, L.o, tmp_f32_, B, H, AQ, s);
        dflash2::dyn_conv2(tmp_f32_, dyn_f32_, ld_dyn, 2 * G, L.base_a, 2 * H, x_f32_, nullptr, true,
                           B, H, cfg_.conv_group_size, s);

        // SwiGLU MLP sublayer with grouped dynamic two-tap conv wrapper.
        dflash2::rms_norm(x_f32_, L.ffn_norm, xn_f32_, xn_bf16_, B, H, cfg_.rms_norm_eps, s);
        dflash2::bf16_linear(xn_bf16_, L.conv_f, dyn_f32_, B, ld_dyn, H, s);
        dflash2::dyn_conv2(xn_f32_, dyn_f32_, ld_dyn, 0, L.base_f, 0, nullptr, bh_bf16_, false,
                           B, H, cfg_.conv_group_size, s);
        dflash2::bf16_linear(bh_bf16_, L.gate, gate_f32_, B, I, H, s);
        dflash2::bf16_linear(bh_bf16_, L.up, up_f32_, B, I, H, s);
        dflash2::silu_mul_bf16(gate_f32_, up_f32_, mlp_bf16_, (int64_t)B * I, s);
        dflash2::bf16_linear(mlp_bf16_, L.down, tmp_f32_, B, H, I, s);
        dflash2::dyn_conv2(tmp_f32_, dyn_f32_, ld_dyn, 2 * G, L.base_f, 2 * H, x_f32_, nullptr, true,
                           B, H, cfg_.conv_group_size, s);
    }

    // Final norm on rows 1..B-1 (draft positions only; row 0 is the known anchor).
    dflash2::rms_norm(x_f32_ + H, norm_w_, tmp_f32_, xn_bf16_, draft_w, H, cfg_.rms_norm_eps, s);
    dflash2::bf16_linear(xn_bf16_, sel_h_w_, h_sel_f32_, draft_w, cfg_.selector_rank, H, s);
    return tmp_f32_;
}

void DFlash2Drafter::select_drafts(int32_t anchor_id, int draft_w, int32_t* out_drafts_host,
                                   cudaStream_t s) {
    dflash2::row_topk_logprobs(logits_dev_, draft_w, cfg_.vocab_size, cfg_.selector_top_k,
                               cand_ids_, cand_lp_, s);
    dflash2::candidate_path_argmax(cand_ids_, cand_lp_, h_sel_f32_, pred_dev_, succ_dev_,
                                   anchor_id, draft_w, cfg_.selector_top_k, cfg_.selector_rank,
                                   out_ids_dev_, s);
    ck(cudaMemcpyAsync(out_ids_pin_, out_ids_dev_, (size_t)draft_w * sizeof(int32_t),
                       cudaMemcpyDeviceToHost, s), "dflash2 out d2h");
    ck(cudaStreamSynchronize(s), "dflash2 out sync");
    std::memcpy(out_drafts_host, out_ids_pin_, (size_t)draft_w * sizeof(int32_t));
}

}  // namespace xxq
