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
#include "../cuda/ggml_gemv.hpp"
#include "../cuda/prefill_ops.hpp"
#include "../cuda/qsa_indexer.hpp"
#include "../cuda/ops.hpp"
#include "../model/ngram.hpp"
#include "../quant/exl3.hpp"
#include "../quant/fp16.hpp"
#include "../ggml/ggml_quant.hpp"

namespace xxq {

void GpuModel::ple_prefetch_async(int64_t token) {
    const ModelConfig& cfg = W_.cfg;
    if (!W_.has_ple) return;
    int64_t hist[3] = {ple_ids_[0], ple_ids_[1], token};
    std::vector<int64_t> uids;
    ngram::compute_uids(hist, cfg.ngram_size, cfg.heads_per_ngram,
                        W_.ple.aux.layer_multipliers.data(), W_.ple.aux.head_offsets.data(),
                        W_.ple.aux.head_vocab_sizes.data(), cfg.eos_token_id, uids);
    for (int h = 0; h < 16 && h < (int)uids.size(); ++h) {
        const int64_t uid = uids[(size_t)h];
        const uint64_t shard = (uint64_t)uid / W_.source.ple_rows_per_shard;
        const uint64_t row = (uint64_t)uid % W_.source.ple_rows_per_shard;
        const uint64_t off = W_.source.ple_row_offset((int)shard, row);
        const uint64_t page = off & ~(uint64_t)4095;
        (void)::posix_fadvise(W_.source.file_fd(W_.source.ple_file), (off_t)page, 4096,
                              POSIX_FADV_WILLNEED);
    }
}

void GpuModel::prefetch_ple_pages(const int64_t* toks, int n, int64_t id0, int64_t id1) {
    if (!W_.has_ple) return;
    const ModelConfig& cfg = W_.cfg;
    const int fd = W_.source.file_fd(W_.source.ple_file);
    std::vector<int64_t> uids;
    int64_t p0 = id0, p1 = id1;
    for (int t = 0; t < n; ++t) {
        const int64_t tok = toks[t];
        int64_t hist[3] = {p0, p1, tok};
        ngram::compute_uids(hist, cfg.ngram_size, cfg.heads_per_ngram,
                            W_.ple.aux.layer_multipliers.data(), W_.ple.aux.head_offsets.data(),
                            W_.ple.aux.head_vocab_sizes.data(), cfg.eos_token_id, uids);
        for (int h = 0; h < 16 && h < (int)uids.size(); ++h) {
            const int64_t uid = uids[(size_t)h];
            const uint64_t shard = (uint64_t)uid / W_.source.ple_rows_per_shard;
            const uint64_t row = (uint64_t)uid % W_.source.ple_rows_per_shard;
            const uint64_t off = W_.source.ple_row_offset((int)shard, row);
            const uint64_t page = off & ~(uint64_t)4095;
            (void)::posix_fadvise(fd, (off_t)page, 4096, POSIX_FADV_WILLNEED);
        }
        p0 = p1;
        p1 = tok;
    }
}

void GpuModel::ple_prepare_emb(int64_t token, float* emb_dev) {
    const ModelConfig& cfg = W_.cfg;
    const int head_dim = 128;
    const int num_heads = 16;
    const int ple_dim = cfg.ple_embed_dim;
    if (W_.source.ple_row_bytes != 66 && !W_.source.ple_q8)
        throw std::runtime_error("PLE row bytes changed");
    if (W_.source.ple_q8 && W_.source.ple_row_bytes != 136)
        throw std::runtime_error("PLE Q8 row bytes changed");
    int64_t hist[3] = {ple_ids_[0], ple_ids_[1], token};
    std::vector<int64_t> uids;
    ngram::compute_uids(hist, cfg.ngram_size, cfg.heads_per_ngram,
                        W_.ple.aux.layer_multipliers.data(), W_.ple.aux.head_offsets.data(),
                        W_.ple.aux.head_vocab_sizes.data(), cfg.eos_token_id, uids);
    std::vector<float> emb((size_t)ple_dim);
    if (W_.source.ple_q8) {
        std::vector<uint8_t> row_bytes((size_t)W_.source.ple_row_bytes);
        for (int h = 0; h < num_heads; ++h) {
            int64_t uid = uids[h];
            uint64_t shard = (uint64_t)uid / W_.source.ple_rows_per_shard;
            uint64_t row = (uint64_t)uid % W_.source.ple_rows_per_shard;
            W_.source.read_at(W_.source.ple_file, row_bytes.data(), row_bytes.size(),
                              W_.source.ple_row_offset((int)shard, row));
            ggml::dequant_row(ggml::kQ8_0, row_bytes.data(), (size_t)head_dim,
                              emb.data() + (size_t)h * head_dim);
        }
    } else {
        std::vector<uint16_t> words(W_.source.ple_row_bytes / 2);
        std::vector<uint16_t> row_bits;
        for (int h = 0; h < num_heads; ++h) {
            int64_t uid = uids[h];
            uint64_t shard = (uint64_t)uid / W_.source.ple_rows_per_shard;
            uint64_t row = (uint64_t)uid % W_.source.ple_rows_per_shard;
            W_.source.read_at(W_.source.ple_file, words.data(), words.size() * 2,
                              W_.source.ple_row_offset((int)shard, row));
            ngram::decode_row(words.data(), W_.ple.aux.head_bias.data() + (size_t)h * head_dim,
                              head_dim, 4, row_bits);
            for (int d = 0; d < head_dim; ++d) emb[(size_t)h * head_dim + d] = f16_to_f32(row_bits[d]);
        }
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
    const int rank = hc.down.n_out;
    if (hc.down.n_in != hc_dim) throw std::runtime_error("hc down shape");
    float* dm = alloc_f32(rank);
    if (combine && !hc.inject.valid()) throw std::runtime_error("hc inject missing");
    const bool raw_fast = hc.down.is_raw() && hc.up.is_raw() &&
                          (!combine || hc.inject.is_raw()) &&
                          (hc.down.t.dtype == "F16" || hc.down.t.dtype == "BF16") &&
                          hc.up.t.dtype == hc.down.t.dtype &&
                          (!combine || hc.inject.t.dtype == hc.down.t.dtype);
    if (raw_fast) {
        cuda::hc_down_inject_decode(tensor_dev_u16(hc.down.t), is_bf16(hc.down.t),
                                    combine ? tensor_dev_u16(hc.inject.t) : nullptr,
                                    combine ? is_bf16(hc.inject.t) : false,
                                    normed, dm, post_dev, rank, H_, hc_dim);
        if (H_ == 4 && (rank & 7) == 0 && rank <= 1024) {
            cuda::hc_up_mixed_decode(tensor_dev_u16(hc.up.t), is_bf16(hc.up.t),
                                     dm, normed, mixed_dev, rank, H_, D_);
        } else {
            float* g = alloc_f32(hc_dim);
            cuda::matvec_raw_fast(tensor_dev_u16(hc.up.t), is_bf16(hc.up.t), dm, g, hc_dim, rank);
            cuda::hc_mixed(normed, g, mixed_dev, H_, D_);
        }
        return;
    }
    if (W_.is_gguf && hc.down.is_ggml() && hc.up.is_ggml() &&
        (!combine || hc.inject.is_ggml()) &&
        (!combine || hc.inject.t.ggml_type == hc.down.t.ggml_type)) {
        const int type = hc.down.t.ggml_type;
        const void* wd = tensor_dev_ptr(hc.down.t);
        const void* wi = combine ? tensor_dev_ptr(hc.inject.t) : nullptr;
        const bool ok_di = cuda::ggml_hc_down_inject(
            wd, rank, wi, combine ? hc.inject.n_out : 0, normed, hc_dim, type, dm,
            combine ? post_dev : nullptr, true, (float)H_, combine, (float)H_, 0);
        if (ok_di &&
            cuda::ggml_hc_up_mixed(tensor_dev_ptr(hc.up.t), hc.up.t.ggml_type, dm, normed,
                                   mixed_dev, H_, D_, hc.up.n_in, 0))
            return;
        if (ok_di) {
            float* g = alloc_f32(hc_dim);
            dense_gemv(hc.up, dm, g, false);
            cuda::hc_mixed(normed, g, mixed_dev, H_, D_);
            return;
        }
    }
    // Generic path (GGML-quantized HC projections): same operations, dense backend dispatch.
    dense_gemv(hc.down, normed, dm, false);
    cuda::silu_div(dm, dm, rank, (float)H_);
    if (combine) {
        float* inj = alloc_f32(H_);
        dense_gemv(hc.inject, normed, inj, false);
        cuda::hc_post_batch(inj, post_dev, 1, H_, 0);
    }
    float* g = alloc_f32(hc_dim);
    dense_gemv(hc.up, dm, g, false);
    cuda::hc_mixed(normed, g, mixed_dev, H_, D_);
}

void GpuModel::gdn_layer_gpu(const LayerWeights& lw, LayerStateDev& ls, const float* x_half, float* out) {
    const ModelConfig& cfg = W_.cfg;
    const int nk = cfg.linear_num_key_heads, nv = cfg.linear_num_value_heads;
    const int kd = cfg.linear_key_head_dim, vd = cfg.linear_value_head_dim;
    const int channels = 2 * nk * kd + nv * vd;
    const int zn = nv * vd;
    float* qkv = alloc_f32(channels);
    dense_gemv(lw.gdn.in_qkv, x_half, qkv, 0);
    float* z = alloc_f32(zn);
    dense_gemv(lw.gdn.in_z, x_half, z, 0);
    float* beta = alloc_f32(nv);
    float* gv = alloc_f32(nv);
    if (lw.gdn.a_is_ssm_neg) {
        cuda::gdn_ba_fused_f32a(tensor_dev_u16(lw.gdn.in_b), tensor_dev_u16(lw.gdn.in_a),
                                is_bf16(lw.gdn.in_b), tensor_dev_u16(lw.gdn.dt_bias),
                                reinterpret_cast<const float*>(tensor_dev_ptr(lw.gdn.a_log)),
                                x_half, beta, gv, nv, D_);
    } else {
        cuda::gdn_ba_fused(tensor_dev_u16(lw.gdn.in_b), tensor_dev_u16(lw.gdn.in_a),
                           is_bf16(lw.gdn.in_b), tensor_dev_u16(lw.gdn.dt_bias),
                           tensor_dev_u16(lw.gdn.a_log), x_half, beta, gv, nv, D_);
    }
    float* conv_out = alloc_f32(channels);
    cuda::gdn_conv_step(qkv, tensor_dev_u16(lw.gdn.conv1d), ls.conv, conv_out, channels,
                        cfg.linear_conv_kernel_dim);
    float* core = alloc_f32(zn);
    cuda::gdn_recurrence(conv_out, gv, beta, ls.gdn, core, nk, nv, kd, vd,
                         lw.gdn.vhead_interleaved, 0);
    float* norm_half = alloc_f32(zn);
    cuda::gated_rms_norm_sigmoid(core, tensor_dev_u16(lw.gdn.norm), z, norm_half, nv, vd,
                                 (float)cfg.rms_norm_eps);
    dense_gemv(lw.gdn.out_proj, norm_half, out, 0);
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

void GpuModel::gather_qsa_q8_kv_to_device(int slot, const int32_t* tokens, int n_tokens) {
    if (n_tokens > gather_cap_tokens_) throw std::runtime_error("QSA q8 gather capacity exceeded");
    kv_.gather_q8(slot, tokens, n_tokens, gather_kq_pin_, gather_vq_pin_, gather_ks_pin_,
                  gather_vs_pin_);
    const size_t dbytes = (size_t)n_tokens * (size_t)kv_dim_;
    const size_t sbytes = (size_t)n_tokens * (size_t)kv_scale_count_ * sizeof(uint16_t);
    cuda_ok(cudaMemcpyAsync(gather_kq_dev_, gather_kq_pin_, dbytes, cudaMemcpyHostToDevice, 0),
             "qsa gather kq h2d");
    cuda_ok(cudaMemcpyAsync(gather_vq_dev_, gather_vq_pin_, dbytes, cudaMemcpyHostToDevice, 0),
             "qsa gather vq h2d");
    cuda_ok(cudaMemcpyAsync(gather_ks_dev_, gather_ks_pin_, sbytes, cudaMemcpyHostToDevice, 0),
             "qsa gather ks h2d");
    cuda_ok(cudaMemcpyAsync(gather_vs_dev_, gather_vs_pin_, sbytes, cudaMemcpyHostToDevice, 0),
             "qsa gather vs h2d");
}

void GpuModel::qsa_kv_cache_reset() {
    for (int& n : qsa_slab_n_) n = 0;
    const int nq = (int)qsa_layer_slab_.size();
    for (int i = 0; i < nq; ++i) {
        qsa_layer_slab_[(size_t)i] = i;
        if (i < (int)qsa_layer_prev_slab_.size())
            qsa_layer_prev_slab_[(size_t)i] = nq + i;
    }
    qsa_free_slab_ = qsa_cache_slabs_ > 0 ? (int)qsa_cache_slabs_ - 1 : 0;
}

void GpuModel::flush_kv_disk() {
    bool any = (kv_deferred_pos_ >= 0);
    for (int64_t b : pooled_pending_block_)
        if (b >= 0) any = true;
    if (!any) return;
    cuda_ok(cudaStreamSynchronize(0), "kv flush sync");
    if (kv_deferred_pos_ >= 0) {
        if (kv_q8_) {
            for (int s = 0; s < n_qsa_; ++s) {
                const int8_t* kp8 = reinterpret_cast<const int8_t*>(kv_tmp_pin_[s]);
                kv_.append_token_q8(s, kv_deferred_pos_, kp8, kp8 + kv_dim_,
                                    kv_tmp_scale_pin_[s],
                                    kv_tmp_scale_pin_[s] + kv_scale_count_);
            }
        } else {
            for (int s = 0; s < n_qsa_; ++s)
                kv_.append_token(s, kv_deferred_pos_, kv_tmp_pin_[s], kv_tmp_pin_[s] + kv_dim_);
        }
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
    const char* sec = lw.is_mtp ? "mtp" : "dense";
    const bool use_gpu_kv = ((pos + 1) <= gpu_kv_cap_ &&
                             (kv_q8_ ? state_dev_[layer_idx].kq_cache != nullptr
                                     : state_dev_[layer_idx].k_cache != nullptr));
    const bool dprof = opts_.profile;
    auto dnow = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double dt0 = dprof ? dnow() : 0.0, dt_idx = 0, dt_qkv = 0, dt_sel = 0, dt_gather = 0, dt_attn = 0, dt_out = 0;
    uint64_t kv_m0 = kv_.cache_misses(), kv_r0 = kv_.file_reads();
    if (dprof) cudaStreamSynchronize(0);

    // --- indexer planes ----------------------------------------------------------------
    float* qk = alloc_f32((ih + 1) * id);
    dense_gemv(lw.qsa.index_qk, x_half, qk, 1);
    // raw_k = last 128 columns of the half-rounded index_qk projection; current block slot
    cuda::store_half_bits(qk + (size_t)ih * id, ls.raw_block + (size_t)(pos % cr) * id, id);
    float* qln = alloc_f32((size_t)ih * id);
    cuda::rms_norm(qk, tensor_dev_u16(lw.qsa.q_layernorm), is_bf16(lw.qsa.q_layernorm), qln, ih, id,
                   1, 1.0f, eps, 0, true);
    float* qidx = alloc_f32((size_t)ih * id);
    cuda::rope_apply(qln, qidx, ih, id, cfg.rotary_dim, pos, inv_freq_dev_, mrope_ptr());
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
        cuda::rope_apply(pnorm, prope, 1, id, cfg.rotary_dim, pos + 1 - cr, inv_freq_dev_, mrope_ptr());
        cuda::store_half_bits(prope, ls.pooled + (size_t)block_idx * id, id);
    }
    if (dprof) { cudaStreamSynchronize(0); double t = dnow(); dt_idx = t - dt0; dt0 = t; }

    // --- main projections --------------------------------------------------------------
    float* qg = alloc_f32(qh * 2 * hd);
    dense_gemv(lw.qsa.q_proj, x_half, qg, 1);
    float* kp = alloc_f32(kvdim);
    float* vp = alloc_f32(kvdim);
    const Exl3Ref& kr = lw.qsa.k_proj.exl3;
    const Exl3Ref& vr = lw.qsa.v_proj.exl3;
    (void)sec;
    if (!(lw.qsa.k_proj.is_exl3() && lw.qsa.v_proj.is_exl3() && kr.valid && vr.valid &&
          kr.kt == vr.kt && kr.nt == vr.nt && kr.words16 == vr.words16 &&
          cuda::exl3_k5_pair_decode_exact(
              exl3_ptr(lw.qsa.k_proj.section, kr.trellis_off), exl3_ptr(lw.qsa.k_proj.section, kr.suh_off),
              exl3_ptr(lw.qsa.k_proj.section, kr.svh_off),
              exl3_ptr(lw.qsa.v_proj.section, vr.trellis_off), exl3_ptr(lw.qsa.v_proj.section, vr.suh_off),
              exl3_ptr(lw.qsa.v_proj.section, vr.svh_off),
              kr.kt, kr.nt, kr.words16, x_half, kp, vp, true, false, exl3_ws_, 0))) {
        dense_gemv(lw.qsa.k_proj, x_half, kp, 1);
        dense_gemv(lw.qsa.v_proj, x_half, vp, 1);
    }
    float* qraw = alloc_f32(qdim);
    float* gg = alloc_f32(qdim);
    cuda::deinterleave_qg(qg, qraw, gg, qh, hd);
    float* qrope = alloc_f32(qdim);
    cuda::norm_rope_fused(qraw, qrope, qh, hd, cfg.rotary_dim, tensor_dev_u16(lw.qsa.q_norm), 1.0f, eps,
                          pos, inv_freq_dev_, mrope_ptr());
    float* krope = alloc_f32(kvdim);
    cuda::norm_rope_fused(kp, krope, kvh, hd, cfg.rotary_dim, tensor_dev_u16(lw.qsa.k_norm), 1.0f, eps,
                          pos, inv_freq_dev_, mrope_ptr());
    if (dprof) { cudaStreamSynchronize(0); double t = dnow(); dt_qkv = t - dt0; dt0 = t; }

    if (kv_q8_) {
        int8_t* kq = reinterpret_cast<int8_t*>(alloc_f32((int)((kvdim + 3) / 4)));
        int8_t* vq = reinterpret_cast<int8_t*>(alloc_f32((int)((kvdim + 3) / 4)));
        const int sc_bytes = kv_scale_count_ * (int)sizeof(uint16_t);
        uint16_t* ks = reinterpret_cast<uint16_t*>(alloc_f32((sc_bytes + 3) / 4));
        uint16_t* vs = reinterpret_cast<uint16_t*>(alloc_f32((sc_bytes + 3) / 4));
        cuda::quantize_kv_f32_to_q8(krope, vp, kq, vq, ks, vs, 1, kvdim, kvh, 0);
        if (use_gpu_kv) {
            cuda_ok(cudaMemcpyAsync(ls.kq_cache + (size_t)pos * kvdim, kq, (size_t)kvdim,
                                    cudaMemcpyDeviceToDevice, 0), "q8 mirror k");
            cuda_ok(cudaMemcpyAsync(ls.vq_cache + (size_t)pos * kvdim, vq, (size_t)kvdim,
                                    cudaMemcpyDeviceToDevice, 0), "q8 mirror v");
            cuda_ok(cudaMemcpyAsync(ls.kq_scale + (size_t)pos * kv_scale_count_, ks,
                                    (size_t)kv_scale_count_ * sizeof(uint16_t), cudaMemcpyDeviceToDevice,
                                    0), "q8 mirror ks");
            cuda_ok(cudaMemcpyAsync(ls.vq_scale + (size_t)pos * kv_scale_count_, vs,
                                    (size_t)kv_scale_count_ * sizeof(uint16_t), cudaMemcpyDeviceToDevice,
                                    0), "q8 mirror vs");
            if (!skip_kv_write_) {
                int8_t* pin8 = reinterpret_cast<int8_t*>(kv_tmp_pin_[slot]);
                cuda_ok(cudaMemcpyAsync(pin8, kq, (size_t)kvdim, cudaMemcpyDeviceToHost, 0),
                         "q8 cache d2h k");
                cuda_ok(cudaMemcpyAsync(pin8 + kvdim, vq, (size_t)kvdim, cudaMemcpyDeviceToHost, 0),
                         "q8 cache d2h v");
                cuda_ok(cudaMemcpyAsync(kv_tmp_scale_pin_[slot], ks,
                                        (size_t)kv_scale_count_ * sizeof(uint16_t),
                                        cudaMemcpyDeviceToHost, 0), "q8 cache d2h ks");
                cuda_ok(cudaMemcpyAsync(kv_tmp_scale_pin_[slot] + kv_scale_count_, vs,
                                        (size_t)kv_scale_count_ * sizeof(uint16_t),
                                        cudaMemcpyDeviceToHost, 0), "q8 cache d2h vs");
                kv_deferred_pos_ = pos;
            }
        } else if (kv_gpu_mapped_) {
            if (!ensure_kv_registered(slot, pos / 4)) {
                kv_gpu_mapped_ = false;
                throw std::runtime_error("KV GPU chunk registration failed during decode");
            }
            if (!skip_kv_write_) {
                const int64_t block = pos / 4;
                const int loc = (int)(pos % 4);
                const size_t blk_b = (size_t)kv_block_bytes();
                uint8_t* blk = reinterpret_cast<uint8_t*>(kv_map_dev_) +
                               ((size_t)slot * (size_t)kv_.max_blocks() + (size_t)block) * blk_b;
                cuda::store_q8_planar_token(kq, vq, ks, vs, blk, loc, kvdim, kvh, 0);
            }
        } else {
            int8_t* tmp8 = reinterpret_cast<int8_t*>(kv_tmp_dev_[slot]);
            cuda_ok(cudaMemcpyAsync(tmp8, kq, (size_t)kvdim, cudaMemcpyDeviceToDevice, 0),
                     "q8 tmp k");
            cuda_ok(cudaMemcpyAsync(tmp8 + kvdim, vq, (size_t)kvdim, cudaMemcpyDeviceToDevice, 0),
                     "q8 tmp v");
            cuda_ok(cudaMemcpyAsync(kv_tmp_scale_dev_[slot], ks,
                                    (size_t)kv_scale_count_ * sizeof(uint16_t),
                                    cudaMemcpyDeviceToDevice, 0), "q8 tmp ks");
            cuda_ok(cudaMemcpyAsync(kv_tmp_scale_dev_[slot] + kv_scale_count_, vs,
                                    (size_t)kv_scale_count_ * sizeof(uint16_t),
                                    cudaMemcpyDeviceToDevice, 0), "q8 tmp vs");
            int8_t* pin8 = reinterpret_cast<int8_t*>(kv_tmp_pin_[slot]);
            cuda_ok(cudaMemcpyAsync(pin8, tmp8, (size_t)2 * kvdim, cudaMemcpyDeviceToHost, 0),
                     "q8 disk d2h");
            cuda_ok(cudaMemcpyAsync(kv_tmp_scale_pin_[slot], kv_tmp_scale_dev_[slot],
                                    (size_t)2 * kv_scale_count_ * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, 0), "q8 disk scales d2h");
            cuda_ok(cudaStreamSynchronize(0), "qsa q8 kv d2h sync");
            kv_.append_token_q8(slot, pos, pin8, pin8 + kvdim, kv_tmp_scale_pin_[slot],
                                kv_tmp_scale_pin_[slot] + kv_scale_count_);
        }
    } else if (use_gpu_kv) {
        cuda::store_half_bits(krope, ls.k_cache + (size_t)pos * kvdim, kvdim);
        cuda::store_half_bits(vp, ls.v_cache + (size_t)pos * kvdim, kvdim);
        // Queue K/V copy for the deferred disk append at the end of forward.
        if (!skip_kv_write_) {
            cuda_ok(cudaMemcpyAsync(kv_tmp_pin_[slot], ls.k_cache + (size_t)pos * kvdim,
                                    (size_t)kvdim * sizeof(uint16_t), cudaMemcpyDeviceToHost, 0),
                     "kv cache d2h k");
            cuda_ok(cudaMemcpyAsync(kv_tmp_pin_[slot] + kvdim, ls.v_cache + (size_t)pos * kvdim,
                                    (size_t)kvdim * sizeof(uint16_t), cudaMemcpyDeviceToHost, 0),
                     "kv cache d2h v");
            kv_deferred_pos_ = pos;
        }
    } else if (kv_gpu_mapped_) {
        if (!ensure_kv_registered(slot, pos / 4)) {
            kv_gpu_mapped_ = false;
            throw std::runtime_error("KV GPU chunk registration failed during decode");
        }
        if (!skip_kv_write_) {
            const int64_t block = pos / 4;
            const int loc = (int)(pos % 4);
            const size_t base = ((size_t)slot * (size_t)kv_.max_blocks() + (size_t)block) *
                                (size_t)(8 * kvdim);
            uint16_t* blk = kv_map_dev_ + base;
            cuda::store_half_planar_kv(krope, vp, blk + (size_t)loc * kvdim,
                                       blk + (size_t)(4 * kvdim + loc * kvdim), kvdim, 0);
        }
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
        int32_t* sel_dev = reinterpret_cast<int32_t*>(alloc_f32(ksel));
        cuda::qsa_topk_blocks(bscores, (int)nb, ksel, sel_dev);
        int64_t tail = visible - nb * cr;
        n_tokens = (int)((int64_t)ksel * cr + tail);
        int32_t* idx_buf = reinterpret_cast<int32_t*>(alloc_f32(n_tokens));
        cuda::qsa_expand_indices(sel_dev, ksel, (int)nb, (int)visible, cr, idx_buf, n_tokens);
        indices_dev = idx_buf;
    }

    if (dprof) { cudaStreamSynchronize(0); double t = dnow(); dt_sel = t - dt0; dt0 = t; }

    float* o_pre = alloc_f32(qdim);
    float* asc = alloc_f32(qh * n_tokens);
    float* aprobs = alloc_f32(qh * n_tokens);
    if (kv_q8_) {
        const int8_t* kq_src = ls.kq_cache;
        const int8_t* vq_src = ls.vq_cache;
        const uint16_t* ks_src = ls.kq_scale;
        const uint16_t* vs_src = ls.vq_scale;
        const int32_t* q8_indices = indices_dev;
        if (!use_gpu_kv) {
            if (n_tokens > gather_cap_tokens_) throw std::runtime_error("QSA gather token capacity");
            if (kv_gpu_mapped_) {
                const int64_t slot_block_base = (int64_t)slot * (int64_t)kv_.max_blocks();
                if (qsa_cache_kq_ && qsa_cache_slabs_ > 0 && sparse &&
                    (size_t)n_tokens <= qsa_cache_cap_ && slot >= 0 &&
                    slot < (int)qsa_layer_slab_.size()) {
                    const int prev0_slab = qsa_layer_slab_[(size_t)slot];
                    const int prev1_slab = qsa_layer_prev_slab_[(size_t)slot];
                    const int cur_slab = qsa_free_slab_;
                    const int prev0_n = qsa_slab_n_[(size_t)prev0_slab];
                    const int prev1_n = qsa_slab_n_[(size_t)prev1_slab];
                    cuda::kv_gather_planar_q8_cached(
                        kv_map_dev_, slot_block_base, indices_dev, n_tokens,
                        qsa_slab_idx(prev0_slab), prev0_n, qsa_slab_kq(prev0_slab),
                        qsa_slab_vq(prev0_slab), qsa_slab_ks(prev0_slab), qsa_slab_vs(prev0_slab),
                        qsa_slab_idx(prev1_slab), prev1_n, qsa_slab_kq(prev1_slab),
                        qsa_slab_vq(prev1_slab), qsa_slab_ks(prev1_slab), qsa_slab_vs(prev1_slab),
                        qsa_slab_kq(cur_slab), qsa_slab_vq(cur_slab), qsa_slab_ks(cur_slab),
                        qsa_slab_vs(cur_slab), qsa_slab_idx(cur_slab), kvdim, kvh, 0);
                    qsa_slab_n_[(size_t)cur_slab] = n_tokens;
                    qsa_layer_prev_slab_[(size_t)slot] = prev0_slab;
                    qsa_layer_slab_[(size_t)slot] = cur_slab;
                    qsa_free_slab_ = prev1_slab;
                    kq_src = qsa_slab_kq(cur_slab);
                    vq_src = qsa_slab_vq(cur_slab);
                    ks_src = qsa_slab_ks(cur_slab);
                    vs_src = qsa_slab_vs(cur_slab);
                    q8_indices = nullptr;
                } else {
                    cuda::kv_gather_planar_q8(kv_map_dev_, slot_block_base, indices_dev, n_tokens,
                                              gather_kq_dev_, gather_vq_dev_, gather_ks_dev_,
                                              gather_vs_dev_, kvdim, kvh, 0);
                    kq_src = gather_kq_dev_;
                    vq_src = gather_vq_dev_;
                    ks_src = gather_ks_dev_;
                    vs_src = gather_vs_dev_;
                    q8_indices = nullptr;
                }
            } else {
                std::vector<int32_t> host_tokens((size_t)n_tokens);
                if (!sparse) {
                    for (int i = 0; i < n_tokens; ++i) host_tokens[(size_t)i] = i;
                } else {
                    cuda_ok(cudaMemcpyAsync(indices_pin_, indices_dev,
                                            (size_t)n_tokens * sizeof(int32_t),
                                            cudaMemcpyDeviceToHost, 0), "qsa indices d2h");
                    cuda_ok(cudaStreamSynchronize(0), "qsa indices sync");
                    std::memcpy(host_tokens.data(), indices_pin_,
                                (size_t)n_tokens * sizeof(int32_t));
                }
                gather_qsa_q8_kv_to_device(slot, host_tokens.data(), n_tokens);
                kq_src = gather_kq_dev_;
                vq_src = gather_vq_dev_;
                ks_src = gather_ks_dev_;
                vs_src = gather_vs_dev_;
                q8_indices = nullptr;
            }
        }
        if (dprof) { cudaStreamSynchronize(0); double t = dnow(); dt_gather = t - dt0; dt0 = t; }
        const float scale = 1.0f / std::sqrt((float)hd);
        cuda::attn_scores_q8(qrope, kq_src, ks_src, q8_indices, n_tokens, kvdim, qh, kvh, hd,
                             scale, asc);
        cuda::attn_softmax(asc, aprobs, n_tokens, qh);
        cuda::attn_pv_q8(aprobs, vq_src, vs_src, q8_indices, n_tokens, kvdim, qh, kvh, hd, o_pre);
    } else {
        const uint16_t* k_src = ls.k_cache;
        const uint16_t* v_src = ls.v_cache;
        const int32_t* attn_indices = indices_dev;
        if (!use_gpu_kv) {
            if (n_tokens > gather_cap_tokens_) throw std::runtime_error("QSA gather token capacity");
            if (kv_gpu_mapped_) {
                const int64_t slot_block_base = (int64_t)slot * (int64_t)kv_.max_blocks();
                cuda::kv_gather_planar(kv_map_dev_, slot_block_base, indices_dev, n_tokens,
                                       gather_k_dev_, gather_v_dev_, kvdim, 0);
                k_src = gather_k_dev_;
                v_src = gather_v_dev_;
                attn_indices = nullptr;
            } else {
                std::vector<int32_t> host_tokens((size_t)n_tokens);
                if (!sparse) {
                    for (int i = 0; i < n_tokens; ++i) host_tokens[(size_t)i] = i;
                } else {
                    cuda_ok(cudaMemcpyAsync(indices_pin_, indices_dev,
                                            (size_t)n_tokens * sizeof(int32_t),
                                            cudaMemcpyDeviceToHost, 0),
                             "qsa indices d2h");
                    cuda_ok(cudaStreamSynchronize(0), "qsa indices sync");
                    std::memcpy(host_tokens.data(), indices_pin_,
                                (size_t)n_tokens * sizeof(int32_t));
                }
                gather_qsa_kv_to_device(slot, host_tokens.data(), n_tokens);
                k_src = gather_k_dev_;
                v_src = gather_v_dev_;
                attn_indices = nullptr;
            }
        }
        if (dprof) { cudaStreamSynchronize(0); double t = dnow(); dt_gather = t - dt0; dt0 = t; }
        // Single-query attention: the grid over (selected token, q-head) parallelizes across all
        // SMs and is ~2.5-3x faster than the 2-block batched decode kernel (microbench: dense
        // n=300 28.7us vs 74.2us; sparse n=2048 226.7us vs 561.0us at locked 2400MHz).
        cuda::attn_scores(qrope, k_src, attn_indices, n_tokens, kvdim, qh, kvh, hd,
                          1.0f / std::sqrt((float)hd), asc);
        cuda::attn_softmax(asc, aprobs, n_tokens, qh);
        cuda::attn_pv(aprobs, v_src, attn_indices, n_tokens, kvdim, qh, kvh, hd, o_pre);
    }
    if (dprof) { cudaStreamSynchronize(0); double t = dnow(); dt_attn = t - dt0; dt0 = t; }
    cuda::sigmoid_gate_mul_half(o_pre, gg, qdim);
    dense_gemv(lw.qsa.o_proj, o_pre, out, 0);
    if (dprof) {
        cudaStreamSynchronize(0); double t = dnow(); dt_out = t - dt0;
        std::fprintf(stderr,
                     "qsadec[layer=%d pos=%lld n=%d sparse=%d gpu_kv=%d]: idx=%.4f qkv=%.4f sel=%.4f gather=%.4f attn=%.4f out=%.4f total=%.4f kv_r=%llu kv_m=%llu\n",
                     layer_idx, (long long)pos, n_tokens, sparse ? 1 : 0, use_gpu_kv ? 1 : 0,
                     dt_idx, dt_qkv, dt_sel, dt_gather, dt_attn, dt_out,
                     t - (dnow() - (dt_idx + dt_qkv + dt_sel + dt_gather + dt_attn + dt_out)),
                     (unsigned long long)(kv_.file_reads() - kv_r0),
                     (unsigned long long)(kv_.cache_misses() - kv_m0));
        std::fflush(stderr);
    }
}

void GpuModel::moe_layer_gpu(const LayerWeights& lw, int layer_idx, const float* x_half, float* out,
                             std::vector<int32_t>* sel_out) {
    if (fc_swap_pending_) wait_pending_forecast_swaps();
    const bool mprof = opts_.profile;
    auto pnow = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double mt_route=0, mt_sel=0, mt_load=0, mt_experts=0, mt_shared=0;
    double t0 = pnow();
    const ModelConfig& cfg = W_.cfg;
    const int H = cfg.hidden_size, I = cfg.moe_intermediate_size;
    const int E = cfg.num_experts, K = cfg.num_experts_per_tok;
    float* logits = alloc_f32(E);
    float* sg = alloc_f32(1);
    cuda::moe_gate_shared_gate_decode(tensor_dev_u16(lw.moe.gate), is_bf16(lw.moe.gate),
                                      tensor_dev_u16(lw.moe.shared_gate),
                                      is_bf16(lw.moe.shared_gate), x_half, logits, sg, E, H);
    // Mapped pinned route output: layout sel[16] ints @0, rw[16] floats @64, flag @128.
    int32_t* sel_map_dev = reinterpret_cast<int32_t*>(route_map_dev_);
    float* rw_map_dev = reinterpret_cast<float*>(route_map_dev_ + 64);
    int* flag_map_dev = reinterpret_cast<int*>(route_map_dev_ + 128);
    volatile int* flag_host = reinterpret_cast<volatile int*>(reinterpret_cast<char*>(route_map_host_) + 128);
    *flag_host = 0;
    cuda::moe_route_mapped(logits, E, K, sel_map_dev, rw_map_dev, flag_map_dev, 0);
    double t1 = pnow(); mt_route += t1 - t0;

    const ExpertLayout& L = W_.source.layout;
    const int kt_gu = H / 16, nt_gu = I / 16;
    const int kt_d = I / 16, nt_d = H / 16;
    const bool is_exl3_fmt = W_.source.format == ModelSource::Format::Exl3;
    const bool is_gguf_fmt = W_.source.format == ModelSource::Format::Gguf;
    const bool grouped = (is_exl3_fmt && K <= 16 && kt_gu == 128 && nt_gu == 32 && kt_d == 32 &&
                          nt_d == 128) ||
                         (is_gguf_fmt && K <= 16 && (H % 256) == 0 && (I % 256) == 0 &&
                          layer_idx >= 0 &&
                          layer_idx < (int)W_.source.gguf_expert.size());
    // Shared expert (5-bit EXL3 dense weights) is queued immediately after the route kernel on
    // the main stream; the host polls the mapped route flag and resolves routed experts while the
    // GPU executes the shared expert.
    float* sgy = alloc_f32(I);
    float* suy = alloc_f32(I);
    const auto& sgr = lw.moe.shared.gate;
    const auto& sur = lw.moe.shared.up;
    bool shared_gu_done = false;
    if (W_.is_gguf && sgr.is_ggml() && sur.is_ggml() &&
        sgr.t.ggml_type == sur.t.ggml_type) {
        cuda::GgmlGroupedGateUp gup{};
        gup.gate[0] = tensor_dev_ptr(sgr.t);
        gup.up[0] = tensor_dev_ptr(sur.t);
        gup.act[0] = sgy;
        gup.x[0] = x_half;
        gup.n_in = H;
        gup.n_out = I;
        shared_gu_done = cuda::ggml_moe_gate_up_silu_grouped(gup, 1, sgr.t.ggml_type, 0);
    }
    if (!shared_gu_done &&
        !(sgr.is_exl3() && sur.is_exl3() && sgr.exl3.valid && sur.exl3.valid &&
          sgr.exl3.kt == sur.exl3.kt && sgr.exl3.nt == sur.exl3.nt &&
          sgr.exl3.words16 == sur.exl3.words16 &&
          cuda::exl3_k5_pair_decode_exact(
              exl3_ptr(sgr.section, sgr.exl3.trellis_off), exl3_ptr(sgr.section, sgr.exl3.suh_off),
              exl3_ptr(sgr.section, sgr.exl3.svh_off),
              exl3_ptr(sur.section, sur.exl3.trellis_off), exl3_ptr(sur.section, sur.exl3.suh_off),
              exl3_ptr(sur.section, sur.exl3.svh_off),
              sgr.exl3.kt, sgr.exl3.nt, sgr.exl3.words16, x_half, sgy, suy, true, true, exl3_ws_, 0))) {
        dense_gemv(sgr, x_half, sgy, !W_.is_gguf);
        dense_gemv(sur, x_half, suy, !W_.is_gguf);
        if (W_.is_gguf) cuda::silu_mul_f32(sgy, suy, sgy, I);
        else cuda::silu_mul_half(sgy, suy, sgy, I);
    }
    float* sdown = alloc_f32(H);
    const auto& sdr = lw.moe.shared.down;
    if (!(sdr.is_exl3() && sdr.exl3.valid &&
          cuda::exl3_k5_single_decode_exact(
              exl3_ptr(sdr.section, sdr.exl3.trellis_off), exl3_ptr(sdr.section, sdr.exl3.suh_off),
              exl3_ptr(sdr.section, sdr.exl3.svh_off), sdr.exl3.kt, sdr.exl3.nt, sdr.exl3.words16,
              sgy, sdown, false, exl3_ws_, 0))) {
        dense_gemv(sdr, sgy, sdown, false);
    }

    {
        uint64_t spins = 0;
        while (*flag_host == 0) {
            asm volatile("pause" ::: "memory");
            if ((++spins & 0x3fffffffULL) == 0) {
                uint64_t checks = spins >> 30;
                if (checks >= 8) {
                    cudaError_t qe = cudaStreamSynchronize(0);
                    cuda_ok(qe, "route spin timeout");
                    if (*flag_host == 0) throw std::runtime_error("moe route mapped flag not set");
                    break;
                }
            }
        }
    }
    for (int s : zc_pin_slots_) ram_protected_[(size_t)s] &= (uint8_t)~2u;
    zc_pin_slots_.clear();
    double t2 = pnow(); mt_sel += t2 - t1;
    int32_t sel[64];
    float rw[64];
    std::memcpy(sel, reinterpret_cast<const char*>(route_map_host_) + 0, K * sizeof(int32_t));
    if (packed_experts_) {
        protect_clear();
        for (int k = 0; k < K; ++k) protect_add(layer_idx * E + sel[k]);
    }
    std::memcpy(rw, reinterpret_cast<const char*>(route_map_host_) + 64, K * sizeof(float));
    if (sel_out) sel_out->assign(sel, sel + K);
    if ((trace_writer_.enabled() || forecaster_.loaded()) && !in_prefill_ && layer_idx >= 0 &&
        layer_idx < W_.cfg.num_hidden_layers) {
        const size_t base = (size_t)layer_idx * (size_t)K;
        for (int k = 0; k < K; ++k) {
            trace_dec_sel_[base + (size_t)k] = (uint8_t)sel[k];
            if (trace_writer_.enabled())
                trace_dec_rw_[base + (size_t)k] = TraceWriter::float_to_f16(rw[k]);
        }
    }

    uint8_t* bases[64];
    float* dy_all = nullptr;
    float* routed = nullptr;
    double t3 = t2;
    const bool zero_copy = grouped && !in_prefill_ && ram_slots_ > 0 && ram_pinned_;
    if (grouped) {
        for (int k = 0; k < K; ++k) bases[k] = nullptr;
        std::vector<int> hit_k, miss_k, file_k;
        hit_k.reserve((size_t)K);
        miss_k.reserve((size_t)K);
        file_k.reserve((size_t)K);
        constexpr uint64_t admit_k = 0;
        constexpr bool demote_on = true;
        const bool use_fc_admit = forecaster_.ready() && fc_admit_on_;
        const bool layer_has_free = exp_layer_has_free(layer_idx);
        const float victim_s = (use_fc_admit && !layer_has_free)
                               ? peek_vram_victim_score(layer_idx) : 0.0f;
        const uint32_t victim_f = (!use_fc_admit && !layer_has_free)
                                  ? peek_vram_victim_freq(layer_idx) : 0;
        auto admitted = [&](int midx) {
            if (layer_has_free) return true;
            if (packed_experts_ && (layer_idx < 0 || exp_layer_slots_[(size_t)layer_idx] == 0))
                return false;
            if (use_fc_admit) return forecaster_.score(midx) >= victim_s + fc_admit_margin_;
            return admit_k == 0 ||
                   (uint64_t)(exp_freq_[(size_t)midx] + 8u) >= (uint64_t)victim_f * admit_k;
        };
        decode_stage_slot_ = 0;
        if (zero_copy) {
            // Protect every RAM slot selected by this layer up front so promotions/evictions
            // triggered while classifying the same layer cannot displace a selected source.
            for (int k = 0; k < K; ++k) {
                const int midx = layer_idx * E + sel[k];
                if (midx < 0 || midx >= (int)ram_map_.size()) continue;
                const int rs = ram_map_[(size_t)midx];
                if (rs >= 0 && !(ram_protected_[(size_t)rs] & 2u)) {
                    ram_protected_[(size_t)rs] |= 2u;
                    zc_pin_slots_.push_back(rs);
                }
            }
            for (int k = 0; k < K; ++k) {
                const int midx = layer_idx * E + sel[k];
                const int slot = (midx >= 0 && midx < (int)exp_map_.size()) ? exp_map_[(size_t)midx] : -1;
                if (slot >= 0) {
                    bases[k] = expert_slot_base(layer_idx, sel[k]);
                    hit_k.push_back(k);
                } else if (midx >= 0 && midx < (int)ram_map_.size() &&
                           ram_map_[(size_t)midx] >= 0) {
                    if (admitted(midx)) {
                        const int rs = ram_map_[(size_t)midx];
                        if (rs >= 0 && (ram_protected_[(size_t)rs] & 2u))
                            ram_protected_[(size_t)rs] &= (uint8_t)~2u;
                        bases[k] = demote_on ? promote_expert_demote(layer_idx, sel[k])
                                             : expert_slot_base(layer_idx, sel[k]);
                        if (!bases[k]) bases[k] = decode_expert_ptr(layer_idx, sel[k]);
                    } else {
                        uint8_t* src = decode_expert_ptr(layer_idx, sel[k]);
                        uint8_t* stg = stage_ram_expert_vram(layer_idx, sel[k]);
                        bases[k] = stg ? stg : src;
                    }
                    hit_k.push_back(k);
                } else {
                    file_k.push_back(k);
                }
            }
        } else {
            for (int k = 0; k < K; ++k) {
                const int midx = layer_idx * E + sel[k];
                const bool in_vram = (midx >= 0 && midx < (int)exp_map_.size() &&
                                      exp_map_[(size_t)midx] >= 0);
                if (in_vram) {
                    bases[k] = expert_slot_base(layer_idx, sel[k]);
                    hit_k.push_back(k);
                } else {
                    miss_k.push_back(k);
                }
            }
        }
        dy_all = alloc_f32((size_t)K * H);
        float* act_all = is_gguf_fmt ? alloc_f32((size_t)K * I) : nullptr;
        const int ks_gu = (K <= 16 && ((kt_gu / 8) % 8) == 0 &&
                           (size_t)2 * K * 8 * (nt_gu * 16) <= 262144) ? 8 : 4;
        const int ks_dn = (K <= 16 && ((kt_d / 8) % 4) == 0 &&
                           (size_t)K * 4 * (nt_d * 16) <= 262144) ? 4 : 2;
        auto run_subset = [&](const std::vector<int>& ks) {
            const int n = (int)ks.size();
            if (n <= 0) return;
            if (is_gguf_fmt) {
                const GgufExpertLayout& el = W_.source.gguf_expert.at((size_t)layer_idx);
                cuda::GgmlGroupedGateUp gup{};
                gup.n_in = H;
                gup.n_out = I;
                cuda::GgmlGroupedDown gdn{};
                gdn.n_in = I;
                gdn.n_out = H;
                for (int e = 0; e < n; ++e) {
                    const int k = ks[(size_t)e];
                    const uint8_t* base = bases[k];
                    gup.gate[e] = base + el.gate_off;
                    gup.up[e] = base + el.up_off;
                    gup.act[e] = act_all + (size_t)k * I;
                    gup.x[e] = x_half;
                    gdn.down[e] = base + el.down_off;
                    gdn.x[e] = act_all + (size_t)k * I;
                    gdn.y[e] = dy_all + (size_t)k * H;
                }
                if (!cuda::ggml_moe_gate_up_silu_grouped(gup, n, el.gate_type, 0))
                    throw std::runtime_error("ggml grouped gate/up gemv failed");
                if (!cuda::ggml_moe_down_grouped(gdn, n, el.down_type, 0))
                    throw std::runtime_error("ggml grouped down gemv failed");
                return;
            }
            cuda::MoeGateUpExpert gu[16];
            for (int e = 0; e < n; ++e) {
                uint8_t* base = bases[ks[(size_t)e]];
                auto u16 = [&](uint64_t off) { return reinterpret_cast<const uint16_t*>(base + off); };
                gu[e].gate_trellis = u16(L.gate_trellis);
                gu[e].gate_suh = u16(L.gate_suh);
                gu[e].gate_svh = u16(L.gate_svh);
                gu[e].up_trellis = u16(L.up_trellis);
                gu[e].up_suh = u16(L.up_suh);
                gu[e].up_svh = u16(L.up_svh);
            }
            float* gu_gate = alloc_f32((size_t)n * I);
            float* gu_up = alloc_f32((size_t)n * I);
            cuda::moe_gate_up_grouped(gu, n, kt_gu, nt_gu, ks_gu, x_half, gu_gate, gu_up, I,
                                      exl3_ws_, 0);
            cuda::silu_mul_half(gu_gate, gu_up, gu_gate, n * I);
            cuda::MoeDownExpert dn[16];
            for (int e = 0; e < n; ++e) {
                const int k = ks[(size_t)e];
                uint8_t* base = bases[k];
                auto u16 = [&](uint64_t off) { return reinterpret_cast<const uint16_t*>(base + off); };
                dn[e].down_trellis = u16(L.down_trellis);
                dn[e].down_suh = u16(L.down_suh);
                dn[e].down_svh = u16(L.down_svh);
                dn[e].x = gu_gate + (size_t)e * I;
                dn[e].y = dy_all + (size_t)k * H;
            }
            cuda::moe_down_grouped(dn, n, kt_d, nt_d, ks_dn, exl3_ws_, 0);
        };
        // Start VRAM/RAM-hit and zero-copy experts immediately; then prefetch file misses while hit
        // kernels execute, queue their async copies, and append miss kernel work after copies.
        if (zero_copy && expert_copies_pending_) finish_expert_copies(layer_idx);
        run_subset(hit_k);
        if (zero_copy && !file_k.empty()) {
            int32_t fsel[64];
            for (size_t i = 0; i < file_k.size(); ++i) fsel[i] = sel[file_k[i]];
            prefetch_experts_host_decode(layer_idx, fsel, (int)file_k.size());
            for (int k : file_k) {
                const int midx = layer_idx * E + sel[k];
                const int e = sel[k];
                uint8_t* staged = nullptr;
                for (int i = 0; i < exp_stage_count_; ++i) {
                    if (exp_stage_meta_[i].layer == layer_idx && exp_stage_meta_[i].expert == e) {
                        staged = exp_stage_buf_ + (size_t)i * (size_t)exp_record_size_;
                        break;
                    }
                }
                const bool admit_ram =
                    !use_fc_admit || !packed_experts_ ||
                    forecaster_.score(midx) >= peek_ram_victim_score(layer_idx);
                if (admitted(midx)) {
                    bases[k] = demote_on ? promote_expert_demote(layer_idx, e)
                                         : expert_slot_base(layer_idx, e);
                    if (!bases[k]) bases[k] = decode_expert_ptr(layer_idx, e);
                } else if (staged && !admit_ram) {
                    // Reuse the prefetched record without copying it into and evicting a RAM cache
                    // slot. Prefer a DMA H2D copy into the per-layer VRAM stage so the expert GEMV
                    // reads at VRAM bandwidth; fall back to zero-copy from the pinned staging
                    // buffer when no stage slot is free. The next layer's route flag cannot complete
                    // until this layer's MoE kernels finish, so the staging slot is safe to reuse.
                    staged_expert_used(layer_idx, e);
                    uint8_t* dst = nullptr;
                    if (decode_stage_dev_ && aux_stream_ &&
                        decode_stage_slot_ < kDecodeStageSlots) {
                        dst = decode_stage_dev_ +
                              (size_t)decode_stage_slot_++ * (size_t)exp_record_size_;
                        cuda_ok(cudaMemcpyAsync(dst, staged, expert_rec_bytes(layer_idx),
                                                cudaMemcpyHostToDevice, aux_stream_),
                                "decode file expert stage H2D");
                        expert_copies_pending_ = true;
                    }
                    bases[k] = dst ? dst : staged;
                } else {
                    bases[k] = decode_expert_ptr(layer_idx, e);
                }
                miss_k.push_back(k);
            }
        }
        if (!miss_k.empty()) {
            if (!zero_copy) {
                std::vector<int32_t> miss_sel(miss_k.size());
                for (size_t i = 0; i < miss_k.size(); ++i)
                    miss_sel[i] = sel[miss_k[i]];
                if (!in_prefill_)
                    prefetch_experts_host_decode(layer_idx, miss_sel.data(), (int)miss_k.size());
                for (int k : miss_k) bases[k] = expert_slot_base(layer_idx, sel[k]);
            }
            finish_expert_copies(layer_idx);
            run_subset(miss_k);
        }
        t3 = pnow(); mt_load += t3 - t2;
    } else {
        if (!in_prefill_) prefetch_experts_host_decode(layer_idx, sel, K);
        for (int k = 0; k < K; ++k) bases[k] = expert_slot_base(layer_idx, sel[k]);
        finish_expert_copies(layer_idx);
        t3 = pnow(); mt_load += t3 - t2;
        routed = alloc_f32(H);
        cuda_ok(cudaMemset(routed, 0, H * sizeof(float)), "memset routed");
        for (int k = 0; k < K; ++k) {
            uint8_t* base = bases[k];
            float* gy = alloc_f32(I);
            if (!is_exl3_fmt) {
                expert_gemv(base, layer_idx, 0, x_half, gy, false);
                float* uy = alloc_f32(I);
                expert_gemv(base, layer_idx, 1, x_half, uy, false);
                cuda::silu_mul_f32(gy, uy, gy, I);
                float* dy = alloc_f32(H);
                expert_gemv(base, layer_idx, 2, gy, dy, false);
                cuda::weighted_add(routed, dy, rw[k], H);
            } else {
                auto u16 = [&](uint64_t off) { return reinterpret_cast<const uint16_t*>(base + off); };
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
    }
    double t4 = pnow(); mt_experts += t4 - t3;
    if (grouped)
        cuda::moe_weighted_finalize_grouped(dy_all, rw_map_dev, sdown, sg, out, H, K);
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
    if (mtp_spec_) {
        if (mtp_len_ != pos) throw std::runtime_error("MTP state desynchronized in forward");
        mtp_prepare_kv_batch(&token, target_last_hidden_dev_, pos, 1, true);
    }
    const bool prof = opts_.profile;
    const bool evprof = opts_.profile;
    auto pnow = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double host_t0 = pnow();
    std::vector<cudaEvent_t> evs;
    std::vector<const char*> evlbl;
    size_t evn = 0;
    auto ev_ensure = [&]() {
        if (!evs.empty()) return;
        const size_t cap = (size_t)cfg.num_hidden_layers * 16 + 64;
        evs.resize(cap);
        for (auto& e : evs) cudaEventCreate(&e);
        evlbl.reserve(cap);
    };
    auto ev_mark = [&](const char* lbl) {
        if (!evprof) return;
        ev_ensure();
        if (evn < evs.size()) {
            cudaEventRecord(evs[evn], 0);
            if (evn > 0) evlbl.push_back(lbl);
            evn++;
        }
    };
    ev_mark("start");
    double t_ple = 0, t_hc = 0, t_gdn = 0, t_qsa = 0, t_moe = 0, t_apply = 0, t_head = 0;
    auto sync_if_prof = [&]() { if (prof) cudaStreamSynchronize(0); };
    GpuModelResult res;
    if (opt.trace) {
        res.trace.enabled = true;
        res.trace.layers.resize(cfg.num_hidden_layers);
    }

    if (W_.has_ple) ple_prefetch_async(token);
    auto emb = W_.embed_row(token);
    float* embed_dev = alloc_f32(D_);
    cuda_ok(cudaMemcpy(embed_dev, emb.data(), emb.size() * sizeof(float), cudaMemcpyHostToDevice),
             "copy embed");
    if (opt.trace) res.trace.embed = emb;
    float* streams = alloc_f32(H_ * D_);
    cuda::expand_streams(embed_dev, streams, H_, D_);
    ev_mark("embed");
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
            ev_mark("ple");
            float* emb_ple = alloc_f32(cfg.ple_embed_dim);
            ple_prepare_emb(token, emb_ple);
            float* key = alloc_f32(H_ * D_);
            cuda::matvec_raw_fast(tensor_dev_u16(W_.ple.key_proj), is_bf16(W_.ple.key_proj), emb_ple, key,
                             H_ * D_, cfg.ple_embed_dim);
            cuda::round_half_f32(key, key, H_ * D_);
            float* value = alloc_f32(D_);
            cuda::matvec_raw_fast(tensor_dev_u16(W_.ple.value_proj), is_bf16(W_.ple.value_proj), emb_ple,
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
            ev_mark("ple");
            if (opt.trace) res.trace.streams_ple = cvt(streams, H_ * D_);
        }
        const LayerWeights& lw = W_.layers[i];
        GpuTraceLayer* lt = opt.trace ? &res.trace.layers[i] : nullptr;
        float* post = alloc_f32(H_);
        float* mixed = alloc_f32(D_);
        sync_if_prof(); double thc0 = pnow();
        ev_mark("hc");
        hc_mix_gpu(lw.attn_hc, streams, true, post, mixed);
        if (dflash2_.loaded()) {
            const int dslot = dflash2_tap_slot(i);
            if (dslot >= 0) {
                cuda_ok(cudaMemcpyAsync(df_ver_taps_dev_ + (size_t)dslot * D_, mixed,
                                        (size_t)D_ * sizeof(float), cudaMemcpyDeviceToDevice, 0),
                        "dflash2 fwd tap");
            }
        }
        sync_if_prof(); t_hc += pnow() - thc0;
        ev_mark("hc");
        if (lt) {
            lt->attn_in = cvt(mixed, D_);
            lt->attn_post = cvt(post, H_);
        }
        float* attn_out = alloc_f32(D_);
        float* attn_out_dummy = attn_out;
        (void)attn_out_dummy;
        sync_if_prof(); double ta0 = pnow();
        ev_mark(lw.is_full ? "qsa" : "gdn");
        if (!lw.is_full) gdn_layer_gpu(lw, state_dev_[i], mixed, attn_out);
        else qsa_layer_gpu(lw, state_dev_[i], mixed, pos, attn_out);
        sync_if_prof(); if (!lw.is_full) t_gdn += pnow() - ta0; else t_qsa += pnow() - ta0;
        ev_mark(lw.is_full ? "qsa" : "gdn");
        if (lt) lt->attn_out = cvt(attn_out, D_);
        sync_if_prof(); double tap0 = pnow();
        ev_mark("apply");
        cuda::apply_streams(streams, post, attn_out, H_, D_);
        sync_if_prof(); t_apply += pnow() - tap0;
        ev_mark("apply");

        float* post2 = alloc_f32(H_);
        float* mixed2 = alloc_f32(D_);
        sync_if_prof(); thc0 = pnow();
        ev_mark("hc");
        hc_mix_gpu(lw.mlp_hc, streams, true, post2, mixed2);
        sync_if_prof(); t_hc += pnow() - thc0;
        ev_mark("hc");
        if (lt) {
            lt->mlp_in = cvt(mixed2, D_);
            lt->mlp_post = cvt(post2, H_);
        }
        float* mlp_out = alloc_f32(D_);
        sync_if_prof(); double tm0 = pnow();
        ev_mark("moe");
        moe_layer_gpu(lw, i, mixed2, mlp_out, lt ? &lt->moe_sel : nullptr);
        sync_if_prof(); t_moe += pnow() - tm0;
        ev_mark("moe");
        if (lt) lt->mlp_out = cvt(mlp_out, D_);
        sync_if_prof(); tap0 = pnow();
        ev_mark("apply");
        cuda::apply_streams(streams, post2, mlp_out, H_, D_);
        sync_if_prof(); t_apply += pnow() - tap0;
        ev_mark("apply");
        if (lt) lt->streams = cvt(streams, H_ * D_);
    }

    sync_if_prof(); double th0 = pnow();
    ev_mark("hc");
    if (mtp_probe_) cuda::round_half_f32(mtp_last_hidden_dev_, streams, H_ * D_, 0);
    if (mtp_spec_) cuda::round_half_f32(target_last_hidden_dev_, streams, H_ * D_, 0);
    float* mixer_post = alloc_f32(H_);
    float* final_mixed = alloc_f32(D_);
    hc_mix_gpu(W_.mixer, streams, false, mixer_post, final_mixed);
    const bool need_hidden =
        (trace_writer_.enabled() || forecaster_.loaded()) && !in_prefill_;
    if (need_hidden) {
        if (!decode_hidden_pin_) {
            void* p = nullptr;
            cuda_ok(cudaHostAlloc(&p, (size_t)D_ * sizeof(float), cudaHostAllocDefault),
                    "cudaHostAlloc decode hidden");
            decode_hidden_pin_ = reinterpret_cast<float*>(p);
        }
        if (!decode_hidden_ev_) {
            cuda_ok(cudaEventCreateWithFlags(&decode_hidden_ev_, cudaEventDisableTiming),
                    "create decode hidden event");
        }
        cuda_ok(cudaMemcpyAsync(decode_hidden_pin_, final_mixed,
                                (size_t)D_ * sizeof(float), cudaMemcpyDeviceToHost, 0),
                "trace decode hidden d2h");
        cuda_ok(cudaEventRecord(decode_hidden_ev_, 0), "record decode hidden event");
    }
    // Queue lm_head behind the hidden D2H copy before the host waits, so GPU work is not gated
    // on the CPU reading hidden state and submitting the forecaster window.
    float* logits = nullptr;
    if (opt.compute_logits) {
        logits = alloc_f32(cfg.vocab_size);
        dense_gemv(W_.lm_head, final_mixed, logits, 1);
        if (opt.argmax_only) {
            if (!argmax_scratch_) {
                const size_t am_scratch =
                    (size_t)cuda::kArgmaxBlocks * 2 * sizeof(float);
                cuda_ok(cudaMalloc(&argmax_scratch_, am_scratch), "cudaMalloc decode argmax scratch");
                cuda_ok(cudaMalloc(&argmax_out_dev_, sizeof(int32_t)), "cudaMalloc decode argmax out");
                cuda_ok(cudaHostAlloc(&argmax_pin_, sizeof(int32_t), cudaHostAllocDefault),
                        "cudaHostAlloc decode argmax pin");
                vram_bytes_ += am_scratch + sizeof(int32_t);
            }
            cuda::argmax_rows(logits, 1, cfg.vocab_size, argmax_out_dev_, argmax_scratch_, 0);
        }
    }
    if (need_hidden) {
        cuda_ok(cudaEventSynchronize(decode_hidden_ev_), "decode hidden sync");
        const float* h = decode_hidden_pin_;
        if (trace_writer_.enabled()) {
            for (int d = 0; d < D_; ++d)
                trace_hidden_f16_[(size_t)d] = TraceWriter::float_to_f16(h[d]);
            trace_writer_.write_record(1, 1, trace_new_req_, trace_hidden_f16_.data(),
                                       trace_dec_sel_.data(), trace_dec_rw_.data());
            trace_new_req_ = false;
        }
        if (forecaster_.loaded()) {
            forecaster_.submit_window(trace_dec_sel_.data(), nullptr, 1, cfg.num_experts_per_tok,
                                      h, false);
        }
    }
    ev_mark("hc");
    ev_mark("head");
    if (opt.trace) res.trace.final_mixed = cvt(final_mixed, D_);

    if (opt.compute_logits) {
        if (opt.argmax_only) {
            cuda_ok(cudaMemcpy(argmax_pin_, argmax_out_dev_, sizeof(int32_t),
                               cudaMemcpyDeviceToHost),
                     "copy argmax");
            res.argmax_token = argmax_pin_[0];
        } else {
            res.logits.resize((size_t)cfg.vocab_size);
            cuda_ok(cudaMemcpy(res.logits.data(), logits, res.logits.size() * sizeof(float),
                               cudaMemcpyDeviceToHost),
                     "copy logits");
        }
    }
    ev_mark("head");
    sync_if_prof(); t_head = pnow() - th0;
    if (evprof && evn > 1) {
        cudaStreamSynchronize(0);
        double acc_embed = 0, acc_ple = 0, acc_hc = 0, acc_gdn = 0, acc_qsa = 0, acc_apply = 0, acc_moe = 0, acc_head = 0, acc_other = 0;
        for (size_t k = 1; k < evn; ++k) {
            float ms = 0;
            cudaEventElapsedTime(&ms, evs[k - 1], evs[k]);
            const char* lbl = (k - 1 < evlbl.size()) ? evlbl[k - 1] : "x";
            if (!strcmp(lbl, "embed")) acc_embed += ms;
            else if (!strcmp(lbl, "ple")) acc_ple += ms;
            else if (!strcmp(lbl, "hc")) acc_hc += ms;
            else if (!strcmp(lbl, "gdn")) acc_gdn += ms;
            else if (!strcmp(lbl, "qsa")) acc_qsa += ms;
            else if (!strcmp(lbl, "apply")) acc_apply += ms;
            else if (!strcmp(lbl, "moe")) acc_moe += ms;
            else if (!strcmp(lbl, "head")) acc_head += ms;
            else acc_other += ms;
        }
        const double host_ms = (pnow() - host_t0) * 1000.0;
        if (opts_.profile) {
            std::vector<std::pair<float, std::pair<int, const char*>>> iv;
            for (size_t k = 1; k < evn; ++k) {
                float ms2 = 0; cudaEventElapsedTime(&ms2, evs[k - 1], evs[k]);
                iv.push_back({ms2, {(int)k, (k - 1 < evlbl.size()) ? evlbl[k - 1] : "x"}});
            }
            std::sort(iv.begin(), iv.end(), [](auto& a, auto& b) { return a.first > b.first; });
            for (size_t q = 0; q < iv.size() && q < 14; ++q)
                std::fprintf(stderr, "  evtop idx=%d lbl=%s ms=%.3f\n", iv[q].second.first, iv[q].second.second, iv[q].first);
        }
        const double sum = acc_embed + acc_ple + acc_hc + acc_gdn + acc_qsa + acc_apply + acc_moe + acc_head + acc_other;
        std::fprintf(stderr, "evprof[%lld]: sum=%.2f host=%.2f embed=%.2f ple=%.2f hc=%.2f gdn=%.2f qsa=%.2f moe=%.2f apply=%.2f head=%.2f other=%.2f ms\n",
                     (long long)pos, sum, host_ms, acc_embed, acc_ple, acc_hc, acc_gdn, acc_qsa, acc_moe, acc_apply, acc_head, acc_other);
        for (auto& e : evs) cudaEventDestroy(e);
    }
    if (prof) {
        std::fprintf(stderr, "prof[%lld]: ple=%.4f hc=%.4f gdn=%.4f qsa=%.4f moe=%.4f apply=%.4f head=%.4f exp_load=%.4f\n",
                     (long long)pos, t_ple, t_hc, t_gdn, t_qsa, t_moe, t_apply, t_head, exp_load_s_);
    }
    flush_kv_disk();
    if (dflash2_.loaded()) dflash2_.commit_context(df_ver_taps_dev_, pos, 1, 0);
    cache_len_ = pos + 1;
    return res;
}

}  // namespace xxq
