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
#include "../cuda/ggml_prefill.hpp"
#include "../cuda/prefill_ops.hpp"
#include "../cuda/qsa_indexer.hpp"
#include "../cuda/ops.hpp"
#include "../model/ngram.hpp"
#include "../quant/exl3.hpp"
#include "../quant/fp16.hpp"
#include "../ggml/ggml_quant.hpp"

namespace xxq {

void GpuModel::hc_mix_prefill(const HCWeights& hc, const float* streams_batch, bool combine,
                              float* post_batch, float* mixed_batch, int m,
                              const float* apply_post, const float* apply_y) {
    const int hc_dim = H_ * D_;
    const int rank = hc.down.n_out;
    if (hc.down.n_in != hc_dim) throw std::runtime_error("hc down shape");
    static const bool hprof = opts_.profile;
    auto hnow = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double h0=0,h1=0,h2=0,h3=0,h4=0,h5=0,h6=0;
    if (hprof) { cudaStreamSynchronize(0); h0 = hnow(); }
    const bool hc_tc_on = hc_tc_ && hc.down.is_raw() && hc.up.is_raw() &&
                          (!combine || hc.inject.is_raw());
    constexpr bool hc_fp16_acc = false;
    if (hc_tc_on && H_ == 4 && D_ == 2048 && rank == 256 && hc_down16_ && hc_up16_) {
        const bool down_bf = is_bf16(hc.down.t);
        const bool up_bf = is_bf16(hc.up.t);
        const void* down_raw = tensor_dev_ptr(hc.down.t);
        const void* up_raw = tensor_dev_ptr(hc.up.t);
        const void* down_ptr = down_raw;
        const void* up_ptr = up_raw;
        if (down_bf || ((uintptr_t)down_raw & 15u) != 0) {
            cuda::hc_tc_convert_weight(down_raw, down_bf, hc_down16_, 256 * 8192, 0);
            down_ptr = hc_down16_;
        }
        if (up_bf || ((uintptr_t)up_raw & 15u) != 0) {
            cuda::hc_tc_convert_weight(up_raw, up_bf, hc_up16_, 8192 * 256, 0);
            up_ptr = hc_up16_;
        }
        const void* winj = nullptr;
        bool wi_bf = false;
        if (combine) {
            if (!hc.inject.valid()) throw std::runtime_error("hc inject missing");
            winj = tensor_dev_u16(hc.inject.t);
            wi_bf = is_bf16(hc.inject.t);
        }
        float* dinj_fused = combine ? alloc_f32(m * H_) : nullptr;
        const int kMaxSubM = 1280;
        const int hc_cap = std::min(m, kMaxSubM);
        uint16_t* hc_normed16 = reinterpret_cast<uint16_t*>(
            alloc_f32((int)(((size_t)hc_cap * 8192 + 1) / 2)));
        uint16_t* hc_dm16 = reinterpret_cast<uint16_t*>(
            alloc_f32((int)(((size_t)hc_cap * 256 + 1) / 2)));
        double t_rms = 0, t_down = 0, t_up = 0;
        for (int off = 0; off < m; off += kMaxSubM) {
            const int m_sub = std::min(kMaxSubM, m - off);
            const float* ssub = streams_batch + (size_t)off * H_ * D_;
            float* dinj_sub = combine ? (dinj_fused + (size_t)off * H_) : nullptr;
            double q0 = hprof ? hnow() : 0.0;
            cuda::hc_tc_rmsnorm_inject_half(ssub, m_sub, tensor_dev_u16(hc.hc_norm),
                                            is_bf16(hc.hc_norm), winj, wi_bf, hc_normed16,
                                            dinj_sub, (float)W_.cfg.rms_norm_eps, 0);
            if (hprof) { cudaStreamSynchronize(0); double q1 = hnow(); t_rms += q1 - q0; q0 = q1; }
            cuda::hc_tc_down_silu(hc_normed16, down_ptr, hc_dm16, m_sub, hc_fp16_acc, 0);
            if (hprof) { cudaStreamSynchronize(0); double q1 = hnow(); t_down += q1 - q0; q0 = q1; }
            cuda::hc_tc_up_mixed(hc_dm16, up_ptr, hc_normed16,
                                 mixed_batch + (size_t)off * D_, m_sub, hc_fp16_acc, 0);
            if (hprof) { cudaStreamSynchronize(0); t_up += hnow() - q0; }
        }
        if (hprof)
            std::fprintf(stderr, "hcpf_parts[m=%d c=%d]: rms=%.4f down=%.4f up=%.4f\n", m,
                         combine ? 1 : 0, t_rms, t_down, t_up);
        if (combine) cuda::hc_post_batch(dinj_fused, post_batch, m, H_, 0);
        if (hprof) {
            cudaStreamSynchronize(0);
            h6 = hnow();
            std::fprintf(stderr, "hcpf_tc[m=%d c=%d]: total=%.5f\n", m, combine ? 1 : 0,
                         h6 - h0);
            std::fflush(stderr);
        }
        return;
    }
    if (W_.is_gguf && hc.down.is_ggml() && hc.up.is_ggml() &&
        (!combine || hc.inject.is_ggml()) && H_ == 4 && D_ == 2048 && rank == 256 &&
        hc_down16_ && hc_up16_) {
        // GGUF HC projections are GGML-quantized: dequantize once for this call into the F16
        // scratch weights, then use the fused half-precision HC tensor-core path.
        cuda::ggml_dequant_to_f16(tensor_dev_ptr(hc.down.t), hc.down.t.ggml_type, 256 * 8192,
                                  reinterpret_cast<uint16_t*>(hc_down16_), 0);
        cuda::ggml_dequant_to_f16(tensor_dev_ptr(hc.up.t), hc.up.t.ggml_type, 8192 * 256,
                                  reinterpret_cast<uint16_t*>(hc_up16_), 0);
        uint16_t* inj16 = nullptr;
        if (combine) {
            if (!hc.inject.valid()) throw std::runtime_error("hc inject missing");
            inj16 = reinterpret_cast<uint16_t*>(alloc_f32(16384));
            cuda::ggml_dequant_to_f16(tensor_dev_ptr(hc.inject.t), hc.inject.t.ggml_type, 4 * 8192,
                                      inj16, 0);
        }
        float* dinj_fused = combine ? alloc_f32(m * H_) : nullptr;
        const int kMaxSubM = 1280;
        const int hc_cap = std::min(m, kMaxSubM);
        uint16_t* hc_normed16 = reinterpret_cast<uint16_t*>(
            alloc_f32((int)(((size_t)hc_cap * 8192 + 1) / 2)));
        uint16_t* hc_dm16 = reinterpret_cast<uint16_t*>(
            alloc_f32((int)(((size_t)hc_cap * 256 + 1) / 2)));
        for (int off = 0; off < m; off += kMaxSubM) {
            const int m_sub = std::min(kMaxSubM, m - off);
            const float* ssub = streams_batch + (size_t)off * H_ * D_;
            float* dinj_sub = combine ? (dinj_fused + (size_t)off * H_) : nullptr;
            if (apply_post != nullptr && apply_y != nullptr) {
                // Deferred MoE residual: fold the stream update into this RMSNorm pass (same
                // float4 fma + reduction order as moe_apply_streams followed by rmsnorm).
                cuda::hc_tc_apply_rmsnorm_inject_half(
                    const_cast<float*>(ssub), apply_post + (size_t)off * H_,
                    apply_y + (size_t)off * D_, m_sub, tensor_dev_u16(hc.hc_norm),
                    is_bf16(hc.hc_norm), inj16, false, hc_normed16, dinj_sub,
                    (float)W_.cfg.rms_norm_eps, 0);
            } else {
                cuda::hc_tc_rmsnorm_inject_half(ssub, m_sub, tensor_dev_u16(hc.hc_norm),
                                                is_bf16(hc.hc_norm), inj16, false, hc_normed16,
                                                dinj_sub, (float)W_.cfg.rms_norm_eps, 0);
            }
            cuda::hc_tc_down_silu(hc_normed16, hc_down16_, hc_dm16, m_sub, hc_fp16_acc, 0);
            cuda::hc_tc_up_mixed(hc_dm16, hc_up16_, hc_normed16,
                                 mixed_batch + (size_t)off * D_, m_sub, hc_fp16_acc, 0);
        }
        if (combine) cuda::hc_post_batch(dinj_fused, post_batch, m, H_, 0);
        if (hprof) {
            cudaStreamSynchronize(0);
            h6 = hnow();
            std::fprintf(stderr, "hcpf_tcggml[m=%d c=%d]: total=%.5f\n", m, combine ? 1 : 0,
                         h6 - h0);
            std::fflush(stderr);
        }
        return;
    }
    const bool raw_ok = hc.down.is_raw() && hc.up.is_raw() && (!combine || hc.inject.is_raw()) &&
                        (hc.down.t.dtype == "F16" || hc.down.t.dtype == "BF16");
    float* normed = alloc_f32(m * hc_dim);
    float* dinj_fused = nullptr;
    constexpr bool hc_fuse_rms_inj = true;
    const bool do_rms_inj_fuse = raw_ok && hc_fuse_rms_inj && combine && hc.inject.valid() &&
                                 m >= 64 && H_ == 4 && D_ == 2048 && rank == 256;
    if (do_rms_inj_fuse) {
        dinj_fused = alloc_f32(m * H_);
        cuda::hc_rmsnorm_inject_fused(streams_batch, tensor_dev_u16(hc.hc_norm),
                                      is_bf16(hc.hc_norm), tensor_dev_u16(hc.inject.t),
                                      is_bf16(hc.inject.t), normed, dinj_fused, m,
                                      (float)W_.cfg.rms_norm_eps, 0);
    } else {
        cuda::rms_norm(streams_batch, tensor_dev_u16(hc.hc_norm), is_bf16(hc.hc_norm), normed,
                       m * H_, D_, H_, 1.0f, (float)W_.cfg.rms_norm_eps, 1, false);
    }
    if (hprof) { cudaStreamSynchronize(0); h1 = hnow(); }
    float* dm = alloc_f32(m * rank);
    dense_gemv_rows(hc.down, normed, m, dm, false);
    if (hprof) { cudaStreamSynchronize(0); h2 = hnow(); }
    cuda::silu_div(dm, dm, m * rank, (float)H_);
    constexpr bool hc_fuse = true;
    const bool fuse_up = raw_ok && hc_fuse && m >= 64 && rank == 256 && H_ == 4 && D_ == 2048;
    if (fuse_up) {
        cuda::raw_gemm_up_mixed(tensor_dev_u16(hc.up.t), is_bf16(hc.up.t), dm, normed,
                                mixed_batch, m, rank, H_, D_, 0);
        if (hprof) { cudaStreamSynchronize(0); h3 = hnow(); h4 = h3; }
    } else {
        float* g = alloc_f32(m * hc_dim);
        dense_gemv_rows(hc.up, dm, m, g, false);
        if (hprof) { cudaStreamSynchronize(0); h3 = hnow(); }
        cuda::hc_mixed_batch(normed, g, mixed_batch, m, H_, D_, 0);
        if (hprof) { cudaStreamSynchronize(0); h4 = hnow(); }
    }
    if (combine) {
        if (!hc.inject.valid()) throw std::runtime_error("hc inject missing");
        float* dinj = dinj_fused;
        if (!dinj) {
            dinj = alloc_f32(m * H_);
            dense_gemv_rows(hc.inject, normed, m, dinj, false);
        }
        if (hprof) { cudaStreamSynchronize(0); h5 = hnow(); }
        cuda::hc_post_batch(dinj, post_batch, m, H_, 0);
        if (hprof) { cudaStreamSynchronize(0); h6 = hnow(); }
    } else if (hprof) { h5 = h4; h6 = h4; }
    if (hprof) {
        std::fprintf(stderr, "hcpf[m=%d c=%d]: rms=%.5f down=%.5f up=%.5f mixed=%.5f inject=%.5f post=%.5f total=%.5f\n",
                     m, combine?1:0, h1-h0, h2-h1, h3-h2, h4-h3, h5-h4, h6-h5, h6-h0);
        std::fflush(stderr);
    }
}

void GpuModel::apply_hc_mix_prefill(const HCWeights& hc, float* streams_batch,
                                   const float* post_in, const float* y_in, int m, float* post_out,
                                   float* mixed_out) {
    const int hc_dim = H_ * D_;
    const int rank = hc.down.n_out;
    if (hc.down.n_in != hc_dim) throw std::runtime_error("hc down shape");
    constexpr bool hc_fp16_acc = false;
    if (hc_tc_ && hc.down.is_raw() && hc.up.is_raw() && hc.inject.is_raw() &&
        H_ == 4 && D_ == 2048 && rank == 256 && hc_down16_ && hc_up16_) {
        const bool down_bf = is_bf16(hc.down.t);
        const bool up_bf = is_bf16(hc.up.t);
        const void* down_raw = tensor_dev_ptr(hc.down.t);
        const void* up_raw = tensor_dev_ptr(hc.up.t);
        const void* down_ptr = down_raw;
        const void* up_ptr = up_raw;
        if (down_bf || ((uintptr_t)down_raw & 15u) != 0) {
            cuda::hc_tc_convert_weight(down_raw, down_bf, hc_down16_, 256 * 8192, 0);
            down_ptr = hc_down16_;
        }
        if (up_bf || ((uintptr_t)up_raw & 15u) != 0) {
            cuda::hc_tc_convert_weight(up_raw, up_bf, hc_up16_, 8192 * 256, 0);
            up_ptr = hc_up16_;
        }
        if (!hc.inject.valid()) throw std::runtime_error("hc inject missing");
        const void* winj = tensor_dev_u16(hc.inject.t);
        const bool wi_bf = is_bf16(hc.inject.t);
        float* dinj_fused = alloc_f32(m * H_);
        const int kMaxSubM = 1280;
        const int hc_cap = std::min(m, kMaxSubM);
        uint16_t* hc_normed16 = reinterpret_cast<uint16_t*>(
            alloc_f32((int)(((size_t)hc_cap * 8192 + 1) / 2)));
        uint16_t* hc_dm16 = reinterpret_cast<uint16_t*>(
            alloc_f32((int)(((size_t)hc_cap * 256 + 1) / 2)));
        static const bool hprof2 = opts_.profile;
        auto hnow2 = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        double t_rms2 = 0, t_down2 = 0, t_up2 = 0;
        for (int off = 0; off < m; off += kMaxSubM) {
            const int m_sub = std::min(kMaxSubM, m - off);
            double q0 = hprof2 ? hnow2() : 0.0;
            cuda::hc_tc_apply_rmsnorm_inject_half(
                streams_batch + (size_t)off * H_ * D_, post_in + (size_t)off * H_,
                y_in + (size_t)off * D_, m_sub, tensor_dev_u16(hc.hc_norm),
                is_bf16(hc.hc_norm), winj, wi_bf, hc_normed16,
                dinj_fused + (size_t)off * H_, (float)W_.cfg.rms_norm_eps, 0);
            if (hprof2) { cudaStreamSynchronize(0); double q1 = hnow2(); t_rms2 += q1 - q0; q0 = q1; }
            cuda::hc_tc_down_silu(hc_normed16, down_ptr, hc_dm16, m_sub, hc_fp16_acc, 0);
            if (hprof2) { cudaStreamSynchronize(0); double q1 = hnow2(); t_down2 += q1 - q0; q0 = q1; }
            cuda::hc_tc_up_mixed(hc_dm16, up_ptr, hc_normed16,
                                 mixed_out + (size_t)off * D_, m_sub, hc_fp16_acc, 0);
            if (hprof2) { cudaStreamSynchronize(0); t_up2 += hnow2() - q0; }
        }
        if (hprof2)
            std::fprintf(stderr, "hcap_parts[m=%d]: rms=%.4f down=%.4f up=%.4f\n", m, t_rms2,
                         t_down2, t_up2);
        cuda::hc_post_batch(dinj_fused, post_out, m, H_, 0);
        return;
    }
    if (W_.is_gguf && hc.down.is_ggml() && hc.up.is_ggml() && hc.inject.is_ggml() &&
        H_ == 4 && D_ == 2048 && rank == 256 && hc_down16_ && hc_up16_) {
        cuda::ggml_dequant_to_f16(tensor_dev_ptr(hc.down.t), hc.down.t.ggml_type, 256 * 8192,
                                  reinterpret_cast<uint16_t*>(hc_down16_), 0);
        cuda::ggml_dequant_to_f16(tensor_dev_ptr(hc.up.t), hc.up.t.ggml_type, 8192 * 256,
                                  reinterpret_cast<uint16_t*>(hc_up16_), 0);
        uint16_t* inj16 = reinterpret_cast<uint16_t*>(alloc_f32(16384));
        cuda::ggml_dequant_to_f16(tensor_dev_ptr(hc.inject.t), hc.inject.t.ggml_type, 4 * 8192,
                                  inj16, 0);
        float* dinj_fused = alloc_f32(m * H_);
        const int kMaxSubM = 1280;
        const int hc_cap = std::min(m, kMaxSubM);
        uint16_t* hc_normed16 = reinterpret_cast<uint16_t*>(
            alloc_f32((int)(((size_t)hc_cap * 8192 + 1) / 2)));
        uint16_t* hc_dm16 = reinterpret_cast<uint16_t*>(
            alloc_f32((int)(((size_t)hc_cap * 256 + 1) / 2)));
        for (int off = 0; off < m; off += kMaxSubM) {
            const int m_sub = std::min(kMaxSubM, m - off);
            cuda::hc_tc_apply_rmsnorm_inject_half(
                streams_batch + (size_t)off * H_ * D_, post_in + (size_t)off * H_,
                y_in + (size_t)off * D_, m_sub, tensor_dev_u16(hc.hc_norm),
                is_bf16(hc.hc_norm), inj16, false, hc_normed16,
                dinj_fused + (size_t)off * H_, (float)W_.cfg.rms_norm_eps, 0);
            cuda::hc_tc_down_silu(hc_normed16, hc_down16_, hc_dm16, m_sub, hc_fp16_acc, 0);
            cuda::hc_tc_up_mixed(hc_dm16, hc_up16_, hc_normed16,
                                 mixed_out + (size_t)off * D_, m_sub, hc_fp16_acc, 0);
        }
        cuda::hc_post_batch(dinj_fused, post_out, m, H_, 0);
        return;
    }
    cuda::apply_streams_batch(streams_batch, post_in, y_in, m, H_, D_, 0);
    hc_mix_prefill(hc, streams_batch, true, post_out, mixed_out, m);
}

void GpuModel::gdn_layer_prefill(const LayerWeights& lw, LayerStateDev& ls,
                                 const float* mixed_batch, const uint16_t* in_qkv_w16, int m,
                                 float* out_batch) {
    static const bool gprof = opts_.profile;
    auto gnow = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double gt0 = gnow();
    const ModelConfig& cfg = W_.cfg;
    const int nk = cfg.linear_num_key_heads, nv = cfg.linear_num_value_heads;
    const int kd = cfg.linear_key_head_dim, vd = cfg.linear_value_head_dim;
    const int channels = 2 * nk * kd + nv * vd;
    const int zn = nv * vd;
    if (W_.is_gguf) {
        // GGUF GDN layout: qkv/z live at the base, the F16 dense-projection scratch region is
        // reused as conv_out, and after conv the dead qkv buffer hosts core + norm_half. This
        // keeps the peak attention scratch at qkv+z+scratch instead of five per-token buffers.
        auto scratch_floats_for = [&](const LinearWeight& w) -> size_t {
            if (!w.valid() || !w.is_ggml() || m < 16 || (w.n_in % 64) != 0 ||
                (w.n_out % 2) != 0)
                return 0;
            size_t f = ((size_t)w.n_out * (size_t)w.n_in + (size_t)m * (size_t)w.n_in + 1) / 2;
            return (f + 31) / 32 * 32;
        };
        const size_t scratch_f = std::max({scratch_floats_for(lw.gdn.in_qkv),
                                           scratch_floats_for(lw.gdn.in_z),
                                           scratch_floats_for(lw.gdn.out_proj)});
        const size_t ch_f = (size_t)m * (size_t)channels;
        const size_t zn_f = (size_t)m * (size_t)zn;
        float* qkv = alloc_f32((int)ch_f);
        float* z = alloc_f32((int)zn_f);
        const size_t scratch_pos = arena_used_;
        float* scratch = alloc_f32((int)std::max(scratch_f, ch_f));
        float* b = alloc_f32(m * nv);
        float* a = alloc_f32(m * nv);
        float* beta = alloc_f32(m * nv);
        float* gv = alloc_f32(m * nv);
        // Convert the shared GDN projection input once and reuse it across in_qkv/in_z/in_b/in_a.
        // The F16 weights (dequantized or BF16-converted per call) are allocated after this block
        // inside the same dense scratch region, so the peak stays within scratch_floats_for().
        const size_t dense_saved = arena_used_;
        uint16_t* xh_mixed = nullptr;
        size_t dense_tail = scratch_pos;
        const int shared_nin = lw.gdn.in_qkv.valid() ? lw.gdn.in_qkv.n_in : 0;
        if (m >= 16 && shared_nin > 16 && (shared_nin % 32) == 0 && lw.gdn.in_qkv.is_ggml() &&
            (shared_nin % 64) == 0 && (lw.gdn.in_qkv.n_out % 2) == 0) {
            arena_used_ = scratch_pos;
            xh_mixed = reinterpret_cast<uint16_t*>(alloc_f32((int)(((size_t)m * shared_nin + 1) / 2)));
            cuda::f32_to_f16_bits(mixed_batch, xh_mixed, (int64_t)m * shared_nin, 0);
            dense_tail = arena_used_;
        }
        auto run_proj = [&](const LinearWeight& w, float* y, const uint16_t* w16) {
            arena_used_ = dense_tail;
            dense_gemv_rows_pre(w, mixed_batch, xh_mixed, shared_nin, w16, m, y, false);
            arena_used_ = dense_saved;
        };
        auto run_proj_t = [&](const TensorRef& t, float* y) {
            arena_used_ = dense_tail;
            dense_gemv_rows_tensor_pre(t, mixed_batch, xh_mixed, shared_nin, m, y, false);
            arena_used_ = dense_saved;
        };
        run_proj(lw.gdn.in_qkv, qkv, m >= 16 ? in_qkv_w16 : nullptr);
        run_proj(lw.gdn.in_z, z, nullptr);
        run_proj_t(lw.gdn.in_b, b);
        run_proj_t(lw.gdn.in_a, a);
        arena_used_ = dense_saved;
        auto with_dense_scratch = [&](const std::function<void()>& fn) {
            const size_t saved = arena_used_;
            arena_used_ = scratch_pos;
            fn();
            arena_used_ = saved;
        };
        if (lw.gdn.a_is_ssm_neg) {
            cuda::gdn_beta_g_batch_f32a(b, a, tensor_dev_u16(lw.gdn.dt_bias),
                                        reinterpret_cast<const float*>(tensor_dev_ptr(lw.gdn.a_log)),
                                        beta, gv, m, nv, 0);
        } else {
            cuda::gdn_beta_g_batch(b, a, tensor_dev_u16(lw.gdn.dt_bias),
                                   tensor_dev_u16(lw.gdn.a_log), beta, gv, m, nv, 0);
        }
        if (gprof) cudaStreamSynchronize(0);
        double gt1 = gnow();
        const bool reuse_core_norm = 2 * zn_f <= ch_f;
        float* core = reuse_core_norm ? qkv : alloc_f32((int)zn_f);
        const bool out_dense_pre =
            m >= 16 && lw.gdn.out_proj.valid() && lw.gdn.out_proj.n_in == zn &&
            lw.gdn.out_proj.n_out == D_ &&
            ((lw.gdn.out_proj.is_ggml() && (zn % 64) == 0 && (D_ % 2) == 0) ||
             (lw.gdn.out_proj.is_raw() &&
              (lw.gdn.out_proj.t.dtype == "F16" || lw.gdn.out_proj.t.dtype == "BF16") &&
              (zn % 32) == 0 && (D_ % 2) == 0));
        float* norm_half = nullptr;
        uint16_t* norm_half16 = nullptr;
        if (out_dense_pre) {
            norm_half16 = reinterpret_cast<uint16_t*>(
                reuse_core_norm ? (qkv + zn_f)
                                : alloc_f32((int)(((size_t)m * (size_t)zn + 1) / 2)));
        } else {
            norm_half = reuse_core_norm ? (qkv + zn_f) : alloc_f32((int)zn_f);
        }
        float* conv_out = scratch;
        cuda::gdn_conv_chunk(qkv, tensor_dev_u16(lw.gdn.conv1d), ls.conv, conv_out, m, channels,
                             cfg.linear_conv_kernel_dim, 0);
        if (gprof) cudaStreamSynchronize(0);
        double gt2 = gnow();
        if (kv_q8_ && m >= 256)
            cuda::gdn_recurrence_chunk_wy(conv_out, gv, beta, ls.gdn, core, m, nk, nv, kd, vd,
                                           lw.gdn.vhead_interleaved, 0);
        else
            cuda::gdn_recurrence_chunk(conv_out, gv, beta, ls.gdn, core, m, nk, nv, kd, vd,
                                       lw.gdn.vhead_interleaved, 0);
        if (gprof) cudaStreamSynchronize(0);
        double gt3 = gnow();
        if (out_dense_pre) {
            cuda::gated_rms_norm_sigmoid_f16(core, tensor_dev_u16(lw.gdn.norm), z, norm_half16,
                                             m * nv, vd, (float)cfg.rms_norm_eps, 0);
        } else {
            cuda::gated_rms_norm_sigmoid(core, tensor_dev_u16(lw.gdn.norm), z, norm_half, m * nv,
                                         vd, (float)cfg.rms_norm_eps, 0);
        }
        if (gprof) cudaStreamSynchronize(0);
        double gt4 = gnow();
        with_dense_scratch([&] {
            if (out_dense_pre)
                dense_gemv_rows_pre(lw.gdn.out_proj, nullptr, norm_half16, zn, nullptr, m,
                                    out_batch, false);
            else
                dense_gemv_rows(lw.gdn.out_proj, norm_half, m, out_batch, false);
        });
        if (gprof) {
            cudaStreamSynchronize(0);
            double gt5 = gnow();
            std::fprintf(stderr,
                         "gdnpf[m=%d]: proj=%.5f conv=%.5f rec=%.5f norm=%.5f outproj=%.5f total=%.5f\n",
                         m, gt1 - gt0, gt2 - gt1, gt3 - gt2, gt4 - gt3, gt5 - gt4, gt5 - gt0);
        }
        return;
    }
    float* qkv = alloc_f32(m * channels);
    dense_gemv_rows(lw.gdn.in_qkv, mixed_batch, m, qkv, false);
    float* z = alloc_f32(m * zn);
    dense_gemv_rows(lw.gdn.in_z, mixed_batch, m, z, false);
    float* b = alloc_f32(m * nv);
    dense_gemv_rows_tensor(lw.gdn.in_b, mixed_batch, m, b, false);
    float* a = alloc_f32(m * nv);
    dense_gemv_rows_tensor(lw.gdn.in_a, mixed_batch, m, a, false);
    float* beta = alloc_f32(m * nv);
    float* gv = alloc_f32(m * nv);
    if (lw.gdn.a_is_ssm_neg) {
        cuda::gdn_beta_g_batch_f32a(b, a, tensor_dev_u16(lw.gdn.dt_bias),
                                    reinterpret_cast<const float*>(tensor_dev_ptr(lw.gdn.a_log)),
                                    beta, gv, m, nv, 0);
    } else {
        cuda::gdn_beta_g_batch(b, a, tensor_dev_u16(lw.gdn.dt_bias), tensor_dev_u16(lw.gdn.a_log),
                               beta, gv, m, nv, 0);
    }
    if (gprof) cudaStreamSynchronize(0);
    double gt1 = gnow();
    constexpr bool gdn_wy_on = true;
    constexpr bool gdn_fuse_out = true;
    const bool use_wy_bf16 = kv_q8_ && gdn_wy_on && m >= 256 && kd == 128 && vd == 128 &&
                             lw.gdn.out_proj.is_exl3();
    const bool pack_core = use_wy_bf16 && gdn_fuse_out && m >= 16 && m <= 4096 &&
                           lw.gdn.out_proj.valid();
    float* core = pack_core
        ? alloc_f32((int)(((size_t)m * (size_t)zn + 1) / 2))
        : alloc_f32((size_t)m * zn);
    double gt2 = gt1, gt3 = gt1;
    if (use_wy_bf16) {
        uint16_t* conv_packed = reinterpret_cast<uint16_t*>(
            alloc_f32((int)(((size_t)m * (size_t)channels + 1) / 2)));
        cuda::gdn_conv_chunk_bf16(qkv, tensor_dev_u16(lw.gdn.conv1d), ls.conv, conv_packed, m,
                                  channels, cfg.linear_conv_kernel_dim, 0);
        if (gprof) cudaStreamSynchronize(0);
        gt2 = gnow();
        float* qk_inv = alloc_f32((size_t)m * (size_t)nk * 2);
        cuda::gdn_norm_qk_inv_bf16(conv_packed, qk_inv, qk_inv + (size_t)m * nk, m, nk, nv, kd, 0);
        cuda::gdn_recurrence_chunk_wy_bf16(conv_packed, qk_inv, qk_inv + (size_t)m * nk, gv, beta,
                                           ls.gdn, core, m, nk, nv, kd, vd, pack_core,
                                           lw.gdn.vhead_interleaved, 0);
        if (gprof) cudaStreamSynchronize(0);
        gt3 = gnow();
    } else {
        float* conv_out = alloc_f32(m * channels);
        cuda::gdn_conv_chunk(qkv, tensor_dev_u16(lw.gdn.conv1d), ls.conv, conv_out, m, channels,
                             cfg.linear_conv_kernel_dim, 0);
        if (gprof) cudaStreamSynchronize(0);
        gt2 = gnow();
        if (kv_q8_ && gdn_wy_on && m >= 256)
            cuda::gdn_recurrence_chunk_wy(conv_out, gv, beta, ls.gdn, core, m, nk, nv, kd, vd,
                                           lw.gdn.vhead_interleaved, 0);
        else
            cuda::gdn_recurrence_chunk(conv_out, gv, beta, ls.gdn, core, m, nk, nv, kd, vd,
                                       lw.gdn.vhead_interleaved, 0);
        if (gprof) cudaStreamSynchronize(0);
        gt3 = gnow();
    }
    float* norm_half = nullptr;
    bool fused_out = false;
    if (kv_q8_ && gdn_fuse_out && m >= 16 && m <= 4096) {
        fused_out = dense_gemv_rows_gated_norm(lw.gdn.out_proj, core, z, tensor_dev_u16(lw.gdn.norm),
            is_bf16(lw.gdn.norm), m, out_batch, (float)cfg.rms_norm_eps, false, pack_core);
    }
    if (!fused_out) {
        if (pack_core) throw std::runtime_error("GDN packed core fallback unsupported");
        norm_half = alloc_f32(m * zn);
        cuda::gated_rms_norm_sigmoid(core, tensor_dev_u16(lw.gdn.norm), z, norm_half, m * nv, vd,
                                     (float)cfg.rms_norm_eps, 0);
    }
    if (gprof) cudaStreamSynchronize(0);
    double gt4 = gnow();
    if (!fused_out) dense_gemv_rows(lw.gdn.out_proj, norm_half, m, out_batch, false);
    if (gprof) {
        cudaStreamSynchronize(0);
        double gt5 = gnow();
        std::fprintf(stderr, "gdnpf[m=%d]: proj=%.5f conv=%.5f rec=%.5f norm=%.5f outproj=%.5f total=%.5f\n",
                     m, gt1 - gt0, gt2 - gt1, gt3 - gt2, gt4 - gt3, gt5 - gt4, gt5 - gt0);
    }
}

void GpuModel::start_ple_prefetch_chunk(const int64_t* tokens, int n, int64_t id0, int64_t id1) {
    if (!W_.has_ple || n <= 0) return;
    if (ple_pf_thread_.joinable()) ple_pf_thread_.join();
    const int num_heads = 16;
    const int row_bytes = (int)W_.source.ple_row_bytes;
    if ((W_.source.ple_q8 && row_bytes != 136) || (!W_.source.ple_q8 && row_bytes != 66))
        throw std::runtime_error("PLE row bytes changed");
    const size_t need = (size_t)n * (size_t)num_heads * (size_t)row_bytes;
    if (ple_pf_buf_cap_ < need) {
        if (ple_pf_buf_) ::free(ple_pf_buf_);
        ple_pf_buf_ = nullptr;
        ple_pf_buf_cap_ = 0;
        void* p = nullptr;
        const size_t alloc = (need + 4095) / 4096 * 4096;
        if (posix_memalign(&p, 4096, alloc) != 0)
            throw std::runtime_error("PLE prefetch buffer allocation failed");
        ple_pf_buf_ = reinterpret_cast<uint8_t*>(p);
        ple_pf_buf_cap_ = alloc;
    }
    ple_pf_tokens_ = tokens;
    ple_pf_len_ = n;
    {
        std::lock_guard<std::mutex> lk(ple_pf_mu_);
        ple_pf_done_batches_ = 0;
        ple_pf_total_batches_ = (n + 4095) / 4096;
        ple_pf_error_ = false;
        ple_pf_error_msg_.clear();
    }
    ple_pf_thread_ = std::thread([this, tokens, n, id0, id1]() {
        try {
            const ModelConfig& cfg = W_.cfg;
            const int num_heads = 16;
            const int row_bytes = (int)W_.source.ple_row_bytes;
            struct PleRing {
                struct io_uring ring{};
                bool ok = false;
                PleRing() { ok = (io_uring_queue_init(1024, &ring, 0) == 0); }
                ~PleRing() { if (ok) io_uring_queue_exit(&ring); }
            };
            PleRing ring_holder;
            if (!ring_holder.ok)
                throw std::runtime_error("io_uring_queue_init failed for PLE prefetch");
            struct io_uring& ring = ring_holder.ring;
            struct PleReq { uint64_t off; uint32_t idx; };
            constexpr unsigned kQDepth = 1024;
            struct io_uring_cqe* cqes[kQDepth];
            int64_t hist0 = id0, hist1 = id1;
            int batch_index = 0;
            for (int b0 = 0; b0 < n; b0 += 4096, ++batch_index) {
                const int m = std::min(4096, n - b0);
                std::vector<PleReq> reqs;
                reqs.reserve((size_t)m * (size_t)num_heads);
                std::vector<int64_t> uids;
                for (int t = 0; t < m; ++t) {
                    const int64_t tok = tokens[b0 + t];
                    int64_t hist[3] = {hist0, hist1, tok};
                    ngram::compute_uids(hist, cfg.ngram_size, cfg.heads_per_ngram,
                                        W_.ple.aux.layer_multipliers.data(),
                                        W_.ple.aux.head_offsets.data(),
                                        W_.ple.aux.head_vocab_sizes.data(), cfg.eos_token_id, uids);
                    for (int h = 0; h < num_heads; ++h) {
                        const int64_t uid = uids[(size_t)h];
                        const uint64_t shard = (uint64_t)uid / W_.source.ple_rows_per_shard;
                        const uint64_t row = (uint64_t)uid % W_.source.ple_rows_per_shard;
                        const uint64_t off = W_.source.ple_row_offset((int)shard, row);
                        reqs.push_back({off,
                                        (uint32_t)((size_t)(b0 + t) * (size_t)num_heads + (size_t)h)});
                    }
                    hist0 = hist1;
                    hist1 = tok;
                }
                std::sort(reqs.begin(), reqs.end(), [](const PleReq& a, const PleReq& b) {
                    if (a.off != b.off) return a.off < b.off;
                    return a.idx < b.idx;
                });
                const int nreq = (int)reqs.size();
                int submitted = 0, completed = 0;
                while (completed < nreq) {
                    while (submitted < nreq && submitted - completed < (int)kQDepth) {
                        struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
                        if (!sqe) break;
                        const int i = submitted;
                        uint8_t* dst = ple_pf_buf_ + (size_t)reqs[(size_t)i].idx * (size_t)row_bytes;
                        io_uring_prep_read(sqe, W_.source.file_fd(W_.source.ple_file), dst,
                                           row_bytes, (off_t)reqs[(size_t)i].off);
                        io_uring_sqe_set_data64(sqe, (uint64_t)i);
                        submitted++;
                    }
                    if (submitted > completed) {
                        int r = io_uring_submit(&ring);
                        if (r < 0)
                            throw std::runtime_error("io_uring_submit failed for PLE prefetch");
                    }
                    struct io_uring_cqe* one = nullptr;
                    int c = io_uring_wait_cqe(&ring, &one);
                    if (c < 0)
                        throw std::runtime_error("io_uring_wait_cqe failed for PLE prefetch");
                    unsigned nr = io_uring_peek_batch_cqe(&ring, cqes, kQDepth);
                    if (nr == 0) {
                        if (one->res != row_bytes) {
                            io_uring_cqe_seen(&ring, one);
                            throw std::runtime_error("short PLE prefetch row read");
                        }
                        io_uring_cqe_seen(&ring, one);
                        completed++;
                    } else {
                        unsigned lim = nr < kQDepth ? nr : kQDepth;
                        for (unsigned i = 0; i < lim; ++i) {
                            struct io_uring_cqe* cq = cqes[i];
                            if (cq->res != row_bytes) {
                                for (unsigned j = 0; j < lim; ++j) io_uring_cqe_seen(&ring, cqes[j]);
                                throw std::runtime_error("short PLE prefetch row read");
                            }
                            io_uring_cqe_seen(&ring, cq);
                        }
                        completed += (int)lim;
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(ple_pf_mu_);
                    ple_pf_done_batches_ = batch_index + 1;
                }
                ple_pf_cv_.notify_all();
            }
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(ple_pf_mu_);
            ple_pf_error_ = true;
            ple_pf_error_msg_ = e.what();
            ple_pf_cv_.notify_all();
        } catch (...) {
            std::lock_guard<std::mutex> lk(ple_pf_mu_);
            ple_pf_error_ = true;
            ple_pf_error_msg_ = "unknown PLE prefetch error";
            ple_pf_cv_.notify_all();
        }
    });
}

void GpuModel::wait_ple_prefetch_chunk() {
    if (ple_pf_thread_.joinable()) ple_pf_thread_.join();
    if (ple_pf_error_) {
        const std::string msg = ple_pf_error_msg_;
        ple_pf_error_ = false;
        throw std::runtime_error("PLE prefetch failed: " + msg);
    }
}

void GpuModel::ple_prepare_emb_batch(const int64_t* tokens, int m, float* emb_dev) {
    static const bool pprof = opts_.profile;
    auto pnow = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double pt0 = pprof ? pnow() : 0.0, pt_uid = 0, pt_sort = 0, pt_read = 0, pt_decode = 0, pt_h2d = 0;
    const ModelConfig& cfg = W_.cfg;
    const int num_heads = 16;
    const int row_bytes = (int)W_.source.ple_row_bytes;
    if ((W_.source.ple_q8 && row_bytes != 136) || (!W_.source.ple_q8 && row_bytes != 66))
        throw std::runtime_error("PLE row bytes changed");
    const int total_rows = m * num_heads;
    auto decode_q8_rows = [&](const uint8_t* raw, const int32_t* map, float* emb_host) {
        const int head_dim = 128;
        const int ple_dim = cfg.ple_embed_dim;
        for (int idx = 0; idx < total_rows; ++idx) {
            const int u = map ? map[idx] : idx;
            const uint8_t* src = raw + (size_t)u * (size_t)row_bytes;
            ggml::dequant_row(ggml::kQ8_0, src, (size_t)head_dim,
                              emb_host + (size_t)idx * (size_t)head_dim);
        }
        (void)ple_dim;
    };
    if (ple_pf_tokens_ && tokens >= ple_pf_tokens_ &&
        tokens + (size_t)m <= ple_pf_tokens_ + (size_t)ple_pf_len_ && ple_pf_buf_) {
        const size_t rel = (size_t)(tokens - ple_pf_tokens_);
        if (rel % 4096 == 0 && m > 12288) {
            // The raw-row prefetch worker fills 4096-token batches; consume a large chunk in
            // prefetched tiles instead of falling back to a synchronous read of every ngram row.
            for (int sub = 0; sub < m; sub += 4096) {
                const int len = std::min(4096, m - sub);
                ple_prepare_emb_batch(tokens + sub, len,
                                      emb_dev + (size_t)sub * (size_t)cfg.ple_embed_dim);
            }
            return;
        }
        if (rel % 4096 == 0 && m <= 12288 && total_rows <= (int)ple_ident_map_rows_) {
            const int bi = (int)(rel / 4096);
            const int last_bi = (int)((rel + (size_t)m - 1) / 4096);
            {
                std::unique_lock<std::mutex> lk(ple_pf_mu_);
                ple_pf_cv_.wait(lk, [&]() {
                    return ple_pf_done_batches_ > last_bi || ple_pf_error_;
                });
                if (ple_pf_error_) {
                    const std::string msg = ple_pf_error_msg_;
                    lk.unlock();
                    throw std::runtime_error("PLE prefetch failed: " + msg);
                }
            }
            if (m == 1) {
                ple_ids_[0] = ple_ids_[1];
                ple_ids_[1] = tokens[0];
            } else if (m >= 2) {
                ple_ids_[0] = tokens[m - 2];
                ple_ids_[1] = tokens[m - 1];
            }
            const int saved_arena = (int)arena_used_;
            const uint8_t* src = ple_pf_buf_ + rel * (size_t)num_heads * (size_t)row_bytes;
            if (W_.source.ple_q8) {
                std::vector<float> emb_host((size_t)total_rows * 128);
                decode_q8_rows(src, nullptr, emb_host.data());
                cuda_ok(cudaMemcpyAsync(emb_dev, emb_host.data(),
                                        emb_host.size() * sizeof(float),
                                        cudaMemcpyHostToDevice, 0),
                        "ple q8 prefetch emb h2d");
            } else {
                const size_t raw_bytes = (size_t)total_rows * (size_t)row_bytes;
                uint16_t* raw_dev = reinterpret_cast<uint16_t*>(
                    alloc_f32((int)((raw_bytes + 3) / 4)));
                cuda_ok(cudaMemcpy(raw_dev, src, raw_bytes, cudaMemcpyHostToDevice),
                        "ple prefetch rows h2d");
                cuda::ple_decode_rows(raw_dev, ple_ident_map_dev_, ple_mul1_dev_,
                                      ple_head_bias_dev_, emb_dev, total_rows, row_bytes,
                                      num_heads, 0);
            }
            arena_used_ = saved_arena;
            if (pprof) {
                double n = pnow();
                std::fprintf(stderr,
                             "pleprep[m=%d pf_batch=%d]: uid=%.4f sort=%.4f read=%.4f decode=%.4f copyh2d=%.4f total=%.4f\n",
                             m, bi, 0.0, 0.0, 0.0, n - pt0, 0.0, n - pt0);
            }
            return;
        }
    }
    std::vector<int64_t> a_ids((size_t)total_rows);
    int64_t id0 = ple_ids_[0], id1 = ple_ids_[1];
    for (int t = 0; t < m; ++t) {
        const int64_t tok = tokens[t];
        int64_t hist[3] = {id0, id1, tok};
        std::vector<int64_t> uids;
        ngram::compute_uids(hist, cfg.ngram_size, cfg.heads_per_ngram,
                            W_.ple.aux.layer_multipliers.data(), W_.ple.aux.head_offsets.data(),
                            W_.ple.aux.head_vocab_sizes.data(), cfg.eos_token_id, uids);
        for (int h = 0; h < num_heads; ++h) a_ids[(size_t)t * num_heads + h] = uids[(size_t)h];
        id0 = id1;
        id1 = tok;
    }
    ple_ids_[0] = id0;
    ple_ids_[1] = id1;
    if (pprof) { double n = pnow(); pt_uid = n - pt0; pt0 = n; }

    struct PleReq { uint64_t off; int head; int idx; };
    std::vector<PleReq> reqs;
    reqs.reserve((size_t)total_rows);
    for (int idx = 0; idx < total_rows; ++idx) {
        const int64_t uid = a_ids[(size_t)idx];
        const uint64_t shard = (uint64_t)uid / W_.source.ple_rows_per_shard;
        const uint64_t row = (uint64_t)uid % W_.source.ple_rows_per_shard;
        reqs.push_back({W_.source.ple_row_offset((int)shard, row), idx % num_heads, idx});
    }
    std::sort(reqs.begin(), reqs.end(), [](const PleReq& a, const PleReq& b) {
        if (a.off != b.off) return a.off < b.off;
        if (a.head != b.head) return a.head < b.head;
        return a.idx < b.idx;
    });
    std::vector<uint64_t> uniq_off;
    std::vector<int> uniq_head;
    std::vector<int> row_to_uniq((size_t)total_rows);
    uniq_off.reserve((size_t)total_rows);
    uniq_head.reserve((size_t)total_rows);
    for (const auto& r : reqs) {
        if (uniq_off.empty() || r.off != uniq_off.back() || r.head != uniq_head.back()) {
            uniq_off.push_back(r.off);
            uniq_head.push_back(r.head);
        }
        row_to_uniq[(size_t)r.idx] = (int)uniq_off.size() - 1;
    }
    const int n_unique = (int)uniq_off.size();
    if (pprof) { double n = pnow(); pt_sort = n - pt0; pt0 = n; }
    std::vector<uint8_t> rows_raw((size_t)n_unique * (size_t)row_bytes);

    struct PleRing {
        struct io_uring ring{};
        bool ok = false;
        PleRing() { ok = (io_uring_queue_init(1024, &ring, 0) == 0); }
        ~PleRing() { if (ok) io_uring_queue_exit(&ring); }
    };
    static PleRing ring_holder;
    if (!ring_holder.ok) throw std::runtime_error("io_uring_queue_init failed for PLE batch");
    struct io_uring& ring = ring_holder.ring;
    constexpr unsigned kQDepth = 1024;
    int submitted = 0, completed = 0;
    struct io_uring_cqe* cqes[kQDepth];
    while (completed < n_unique) {
        while (submitted < n_unique && submitted - completed < (int)kQDepth) {
            struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
            if (!sqe) break;
            uint8_t* dst = rows_raw.data() + (size_t)submitted * (size_t)row_bytes;
            io_uring_prep_read(sqe, W_.source.file_fd(W_.source.ple_file), dst, row_bytes,
                               (off_t)uniq_off[(size_t)submitted]);
            io_uring_sqe_set_data64(sqe, (uint64_t)submitted);
            submitted++;
        }
        if (submitted > completed) {
            int r = io_uring_submit(&ring);
            if (r < 0) throw std::runtime_error("io_uring_submit failed for PLE batch");
        }
        // Wait once, then harvest all ready completions in one batch.
        struct io_uring_cqe* one = nullptr;
        int c = io_uring_wait_cqe(&ring, &one);
        if (c < 0) throw std::runtime_error("io_uring_wait_cqe failed for PLE batch");
        unsigned nr = io_uring_peek_batch_cqe(&ring, cqes, kQDepth);
        if (nr == 0) {
            if (one->res != row_bytes) {
                io_uring_cqe_seen(&ring, one);
                throw std::runtime_error("short PLE ngram row read");
            }
            io_uring_cqe_seen(&ring, one);
            completed++;
        } else {
            unsigned lim = nr < kQDepth ? nr : kQDepth;
            for (unsigned i = 0; i < lim; ++i) {
                struct io_uring_cqe* cq = cqes[i];
                if (cq->res != row_bytes) {
                    for (unsigned j = 0; j < lim; ++j) io_uring_cqe_seen(&ring, cqes[j]);
                    throw std::runtime_error("short PLE ngram row read");
                }
                io_uring_cqe_seen(&ring, cq);
            }
            completed += (int)lim;
        }
    }
    if (pprof) { double n = pnow(); pt_read = n - pt0; pt0 = n; }
    // Decode the unique rows and scatter into emb_dev [m][16][128].
    const int saved_arena = (int)arena_used_;
    if (W_.source.ple_q8) {
        std::vector<float> emb_host((size_t)total_rows * 128);
        decode_q8_rows(rows_raw.data(), row_to_uniq.data(), emb_host.data());
        cuda_ok(cudaMemcpyAsync(emb_dev, emb_host.data(), emb_host.size() * sizeof(float),
                                cudaMemcpyHostToDevice, 0),
                "ple q8 batch emb h2d");
    } else {
        const size_t raw_bytes = (size_t)n_unique * (size_t)row_bytes;
        uint16_t* raw_dev = reinterpret_cast<uint16_t*>(alloc_f32((int)((raw_bytes + 3) / 4)));
        int32_t* map_dev = reinterpret_cast<int32_t*>(alloc_f32(total_rows));
        cuda_ok(cudaMemcpyAsync(raw_dev, rows_raw.data(), raw_bytes, cudaMemcpyHostToDevice, 0),
                 "ple raw rows h2d");
        cuda_ok(cudaMemcpyAsync(map_dev, row_to_uniq.data(), (size_t)total_rows * sizeof(int32_t),
                                cudaMemcpyHostToDevice, 0), "ple row map h2d");
        cuda::ple_decode_rows(raw_dev, map_dev, ple_mul1_dev_, ple_head_bias_dev_, emb_dev,
                              total_rows, row_bytes, num_heads, 0);
    }
    arena_used_ = saved_arena;
    if (pprof) {
        double n = pnow(); pt_decode = n - pt0; pt_h2d = 0;
        std::fprintf(stderr, "pleprep[m=%d uniq=%d]: uid=%.4f sort=%.4f read=%.4f decode=%.4f copyh2d=%.4f total=%.4f\n",
                     m, n_unique, pt_uid, pt_sort, pt_read, pt_decode, pt_h2d, n - (pt0 - (pt_uid+pt_sort+pt_read+pt_decode)));
    }
}

void GpuModel::ple_prefill(const float* ple_emb, int m, float* streams_batch,
                           float* normed_out) {
    const ModelConfig& cfg = W_.cfg;
    const int hc_dim = H_ * D_;
    float* key_all = alloc_f32(m * hc_dim);
    dense_gemv_rows_tensor(W_.ple.key_proj, ple_emb, m, key_all, false);
    cuda::round_half_f32(key_all, key_all, m * hc_dim);
    float* value_all = alloc_f32(m * D_);
    dense_gemv_rows_tensor(W_.ple.value_proj, ple_emb, m, value_all, false);
    cuda::round_half_f32(value_all, value_all, m * D_);
    const float eps = (float)cfg.rms_norm_eps;
    float* key_n = alloc_f32(m * hc_dim);
    cuda::rms_norm(key_all, tensor_dev_u16(W_.ple.norm_key), is_bf16(W_.ple.norm_key), key_n,
                   m * H_, D_, H_, 1.0f, eps, 0, false);
    float* query_n = alloc_f32(m * hc_dim);
    cuda::rms_norm(streams_batch, tensor_dev_u16(W_.ple.norm_query),
                   is_bf16(W_.ple.norm_query), query_n, m * H_, D_, H_, 1.0f, eps, 0, false);
    float* gated = alloc_f32(m * hc_dim);
    cuda::ple_gate_batch(key_n, query_n, value_all, gated, m, H_, D_,
                         1.0f / std::sqrt((float)D_));
    float* normed = alloc_f32(m * hc_dim);
    cuda::rms_norm(gated, tensor_dev_u16(W_.ple.norm_conv), is_bf16(W_.ple.norm_conv), normed,
                   m * H_, D_, H_, 1.0f, eps, 0, true);
    if (normed_out) {
        cuda_ok(cudaMemcpyAsync(normed_out, normed, (size_t)m * hc_dim * sizeof(float),
                                cudaMemcpyDeviceToDevice, 0), "capture ple normed");
    }
    const int win = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
    cuda::ple_conv_chunk(tensor_dev_u16(W_.ple.conv1d), ple_conv_state_, normed, gated,
                         streams_batch, m, hc_dim, win, cfg.ngram_size);
}

void GpuModel::ple_prefill_exact(const float* ple_emb, int m, float* streams_batch,
                                 float* normed_out) {
    const ModelConfig& cfg = W_.cfg;
    const int hc_dim = H_ * D_;
    const int win = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
    const size_t base = arena_used_;
    for (int t = 0; t < m; ++t) {
        arena_used_ = base;
        const float* emb = ple_emb + (size_t)t * cfg.ple_embed_dim;
        float* streams = streams_batch + (size_t)t * hc_dim;
        float* key = alloc_f32(hc_dim);
        cuda::matvec_raw_fast(tensor_dev_u16(W_.ple.key_proj), is_bf16(W_.ple.key_proj), emb, key,
                              hc_dim, cfg.ple_embed_dim);
        cuda::round_half_f32(key, key, hc_dim);
        float* value = alloc_f32(D_);
        cuda::matvec_raw_fast(tensor_dev_u16(W_.ple.value_proj), is_bf16(W_.ple.value_proj), emb,
                              value, D_, cfg.ple_embed_dim);
        cuda::round_half_f32(value, value, D_);
        float* key_n = alloc_f32(hc_dim);
        cuda::rms_norm(key, tensor_dev_u16(W_.ple.norm_key), is_bf16(W_.ple.norm_key), key_n, H_, D_,
                       H_, 1.0f, (float)cfg.rms_norm_eps, 0, false);
        float* query_n = alloc_f32(hc_dim);
        cuda::rms_norm(streams, tensor_dev_u16(W_.ple.norm_query), is_bf16(W_.ple.norm_query),
                       query_n, H_, D_, H_, 1.0f, (float)cfg.rms_norm_eps, 0, false);
        float* gated = alloc_f32(hc_dim);
        cuda::ple_gate(key_n, query_n, value, gated, H_, D_, 1.0f / std::sqrt((float)D_));
        float* normed = alloc_f32(hc_dim);
        cuda::rms_norm(gated, tensor_dev_u16(W_.ple.norm_conv), is_bf16(W_.ple.norm_conv), normed, H_,
                       D_, H_, 1.0f, (float)cfg.rms_norm_eps, 0, true);
        if (normed_out) {
            cuda_ok(cudaMemcpyAsync(normed_out + (size_t)t * hc_dim, normed,
                                    (size_t)hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, 0),
                     "capture ple normed exact");
        }
        cuda::ple_conv_step(tensor_dev_u16(W_.ple.conv1d), ple_conv_state_, normed, gated, streams,
                            hc_dim, win, cfg.ngram_size);
    }
    arena_used_ = base;
}

void GpuModel::ensure_prefill_kv(int64_t tokens) {
    if (tokens <= pref_kv_cap_) return;
    const int64_t new_cap = std::max<int64_t>(tokens, pref_kv_cap_ + 16384);
    const size_t per_tok = kv_token_bytes();
    const size_t total = (size_t)new_cap * per_tok;
    const size_t old_total = (size_t)pref_kv_cap_ * per_tok;
    {
        size_t free_b = 0, total_b = 0;
        cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo prefill kv");
        const size_t need = total > old_total ? total - old_total : 0;
        if (need + (16ull << 20) > free_b) {
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "prefill KV staging needs %.0f MiB but only %.0f MiB VRAM is free; "
                          "use a smaller max-context or the token-loop decode path",
                          need / (1024.0 * 1024.0), free_b / (1024.0 * 1024.0));
            throw std::runtime_error(msg);
        }
    }
    if (pref_k_) { cudaFree(pref_k_); pref_k_ = nullptr; }
    if (pref_v_) { cudaFree(pref_v_); pref_v_ = nullptr; }
    if (pref_kq_) { cudaFree(pref_kq_); pref_kq_ = nullptr; }
    if (pref_vq_) { cudaFree(pref_vq_); pref_vq_ = nullptr; }
    if (pref_kqs_) { cudaFree(pref_kqs_); pref_kqs_ = nullptr; }
    if (pref_vqs_) { cudaFree(pref_vqs_); pref_vqs_ = nullptr; }
    if (kv_q8_) {
        const size_t data_b = (size_t)new_cap * (size_t)kv_dim_;
        const size_t sc_b = (size_t)new_cap * (size_t)kv_scale_count_ * sizeof(uint16_t);
        cuda_ok(cudaMalloc(&pref_kq_, data_b), "cudaMalloc pref kq");
        cuda_ok(cudaMalloc(&pref_vq_, data_b), "cudaMalloc pref vq");
        cuda_ok(cudaMalloc(&pref_kqs_, sc_b), "cudaMalloc pref kqs");
        cuda_ok(cudaMalloc(&pref_vqs_, sc_b), "cudaMalloc pref vqs");
    } else {
        const size_t bytes = (size_t)new_cap * (size_t)kv_dim_ * sizeof(uint16_t);
        cuda_ok(cudaMalloc(&pref_k_, bytes), "cudaMalloc pref k");
        cuda_ok(cudaMalloc(&pref_v_, bytes), "cudaMalloc pref v");
    }
    vram_bytes_ = vram_bytes_ + total - old_total;
    pref_kv_cap_ = new_cap;
}

void GpuModel::free_prefill_kv() {
    const size_t old_total = (size_t)pref_kv_cap_ * kv_token_bytes();
    if (pref_k_) { cudaFree(pref_k_); pref_k_ = nullptr; }
    if (pref_v_) { cudaFree(pref_v_); pref_v_ = nullptr; }
    if (pref_kq_) { cudaFree(pref_kq_); pref_kq_ = nullptr; }
    if (pref_vq_) { cudaFree(pref_vq_); pref_vq_ = nullptr; }
    if (pref_kqs_) { cudaFree(pref_kqs_); pref_kqs_ = nullptr; }
    if (pref_vqs_) { cudaFree(pref_vqs_); pref_vqs_ = nullptr; }
    vram_bytes_ -= old_total;
    pref_kv_cap_ = 0;
}

void GpuModel::qsa_layer_prefill(const LayerWeights& lw, LayerStateDev& ls,
                                 const float* mixed_batch, int m, int64_t pos0, float* out_batch,
                                 bool load_prior_kv, bool force_long) {
    static const bool qprof = opts_.profile;
    auto qnow = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double qt0 = qnow(), qt_proj = 0, qt_loop = 0, qt_attn_batch = 0, qt_out = 0, qt_disk_sync = 0, qt_disk_append = 0;
    static const bool qlprof = opts_.profile;
    double lsc = 0, ltk = 0, lex = 0;
    const ModelConfig& cfg = W_.cfg;
    const int qh = cfg.num_attention_heads, kvh = cfg.num_key_value_heads, hd = cfg.head_dim;
    const int qdim = qh * hd, kvdim = kvh * hd;
    const int ih = cfg.indexer_n_heads, id = cfg.indexer_head_dim;
    const int cr = cfg.indexer_compress_ratio;
    const float eps = (float)cfg.rms_norm_eps;
    const int layer_idx = (int)(&ls - state_dev_.data());
    const int slot = qsa_slot_.at(layer_idx);
    const bool long_ctx = force_long || (pos0 + m > gpu_kv_cap_);
    // Dense (pre-sparse-threshold) query rows at the start of this chunk, if any.
    int nd = 0;
    while (nd < m && (pos0 + nd + 1) <= (int64_t)cfg.indexer_sparse_threshold) ++nd;
    // Top-down KV access plan for long-context prefill: a large chunk reuses the whole prior KV
    // buffer once (async load); a small incremental chunk gathers only the prior tokens its sparse
    // queries actually select. The crossover is derived from tokens, never from a context threshold.
    const int64_t nmax_est = (int64_t)cfg.indexer_block_topk * cr + cr - 1;
    const bool gather_prior = long_ctx && load_prior_kv && pos0 > 0 && nd == 0 &&
                              ((int64_t)m * nmax_est < pos0);
    const bool full_prior_load = long_ctx && load_prior_kv && pos0 > 0 && !gather_prior;
    std::jthread qsa_load_thread;
    std::exception_ptr qsa_load_exc = nullptr;
    if (qprof) cudaStreamSynchronize(0);
    if (long_ctx) {
        ensure_prefill_kv(pos0 + m);
        if (full_prior_load) {
            const int64_t step = 4096;
            if (kv_q8_) {
                const size_t per_tok = kv_token_bytes();
                const size_t per_buf = (size_t)step * per_tok;
                if (qsa_load_pin_bytes_ < 2 * per_buf) {
                    for (int i = 0; i < 2; ++i) {
                        if (qsa_load_ev_[i]) cudaEventSynchronize(qsa_load_ev_[i]);
                    }
                    if (qsa_load_pin_) cudaFreeHost(qsa_load_pin_);
                    qsa_load_pin_ = nullptr;
                    qsa_load_pin_bytes_ = 0;
                    uint8_t* pin = nullptr;
                    cuda_ok(cudaHostAlloc(&pin, 2 * per_buf, cudaHostAllocDefault),
                             "cudaHostAlloc qsa load staging");
                    qsa_load_pin_ = pin;
                    qsa_load_pin_bytes_ = 2 * per_buf;
                }
                for (int i = 0; i < 2; ++i) {
                    if (!qsa_load_ev_[i])
                        cuda_ok(cudaEventCreateWithFlags(&qsa_load_ev_[i], cudaEventDisableTiming),
                                 "create qsa load event");
                }
                if (!qsa_load_done_ev_)
                    cuda_ok(cudaEventCreateWithFlags(&qsa_load_done_ev_, cudaEventDisableTiming),
                             "create qsa load done event");
                const size_t data_step = (size_t)step * (size_t)kvdim;
                const size_t scale_step = (size_t)step * (size_t)kv_scale_count_;
                if (!qsa_load_stream_) {
                    int least_pri = 0, greatest_pri = 0;
                    cudaError_t pe = cudaDeviceGetStreamPriorityRange(&least_pri, &greatest_pri);
                    if (pe != cudaSuccess) { (void)cudaGetLastError(); greatest_pri = 0; }
                    cuda_ok(cudaStreamCreateWithPriority(&qsa_load_stream_, cudaStreamNonBlocking,
                                                         greatest_pri),
                             "create qsa load stream");
                }
                cudaStream_t qstream = qsa_load_stream_;
                qsa_load_thread = std::jthread(
                    [this, &qsa_load_exc, slot, pos0, step, per_buf, data_step, scale_step,
                     kvdim, qstream]() {
                        try {
                            int step_idx = 0;
                            for (int64_t t0 = 0; t0 < pos0; t0 += step, ++step_idx) {
                                const int n = (int)std::min<int64_t>(step, pos0 - t0);
                                const int b = step_idx & 1;
                                if (step_idx >= 2)
                                    cuda_ok(cudaEventSynchronize(qsa_load_ev_[b]),
                                            "wait qsa load staging");
                                uint8_t* bp = qsa_load_pin_ + (size_t)b * per_buf;
                                int8_t* hk = reinterpret_cast<int8_t*>(bp);
                                int8_t* hv = hk + data_step;
                                uint16_t* hks = reinterpret_cast<uint16_t*>(hv + data_step);
                                uint16_t* hvs = hks + scale_step;
                                kv_.read_sequential_q8(slot, t0, n, hk, hv, hks, hvs);
                                cuda_ok(cudaMemcpyAsync(pref_kq_ + (size_t)t0 * kvdim, hk,
                                                        (size_t)n * kvdim,
                                                        cudaMemcpyHostToDevice, qstream),
                                         "prefill q8 ctx k h2d");
                                cuda_ok(cudaMemcpyAsync(pref_vq_ + (size_t)t0 * kvdim, hv,
                                                        (size_t)n * kvdim,
                                                        cudaMemcpyHostToDevice, qstream),
                                         "prefill q8 ctx v h2d");
                                cuda_ok(cudaMemcpyAsync(pref_kqs_ + (size_t)t0 * kv_scale_count_,
                                                        hks,
                                                        (size_t)n * kv_scale_count_ *
                                                            sizeof(uint16_t),
                                                        cudaMemcpyHostToDevice, qstream),
                                         "prefill q8 ctx ks h2d");
                                cuda_ok(cudaMemcpyAsync(pref_vqs_ + (size_t)t0 * kv_scale_count_,
                                                        hvs,
                                                        (size_t)n * kv_scale_count_ *
                                                            sizeof(uint16_t),
                                                        cudaMemcpyHostToDevice, qstream),
                                         "prefill q8 ctx vs h2d");
                                cuda_ok(cudaEventRecord(qsa_load_ev_[b], qstream),
                                         "record qsa load staging");
                            }
                            cuda_ok(cudaEventRecord(qsa_load_done_ev_, qstream),
                                     "record qsa load done");
                        } catch (...) {
                            qsa_load_exc = std::current_exception();
                        }
                    });
            } else {
                std::vector<uint16_t> hk((size_t)step * kvdim), hv((size_t)step * kvdim);
                for (int64_t t0 = 0; t0 < pos0; t0 += step) {
                    const int n = (int)std::min<int64_t>(step, pos0 - t0);
                    kv_.read_sequential(slot, t0, n, hk.data(), hv.data());
                    cuda_ok(cudaMemcpyAsync(pref_k_ + (size_t)t0 * kvdim, hk.data(),
                                            (size_t)n * kvdim * sizeof(uint16_t),
                                            cudaMemcpyHostToDevice, 0),
                             "prefill ctx k h2d");
                    cuda_ok(cudaMemcpyAsync(pref_v_ + (size_t)t0 * kvdim, hv.data(),
                                            (size_t)n * kvdim * sizeof(uint16_t),
                                            cudaMemcpyHostToDevice, 0),
                             "prefill ctx v h2d");
                }
            }
            if (!kv_q8_) cuda_ok(cudaStreamSynchronize(0), "prefill ctx sync");
        }
    }
    // Batched two-pass attention is used for all prefill chunks. Each query attends to at most
    // 2051 tokens (dense visible <=2051 or sparse top-512 blocks*4 + tail<=3), fitting nmax=2060.
    const int nmax = 2060;
    const bool batch_attn = (m >= 1);
    const bool chunk_may_sparse = (pos0 + (int64_t)m > (int64_t)cfg.indexer_sparse_threshold);
    if (qprof) cudaStreamSynchronize(0);

    float* qk_all = alloc_f32(m * (ih + 1) * id);
    float* qg_all = alloc_f32(m * qh * 2 * hd);
    float* kp_all = alloc_f32(m * kvdim);
    float* vp_all = alloc_f32(m * kvdim);
    {
        const size_t proj_mark = arena_used_;
        uint16_t* xh = nullptr;
        const int nin = lw.qsa.q_proj.valid() ? lw.qsa.q_proj.n_in : 0;
        if (m >= 16 && nin > 16 && (nin % 32) == 0 && lw.qsa.q_proj.is_ggml() &&
            (nin % 64) == 0 && (lw.qsa.q_proj.n_out % 2) == 0) {
            xh = reinterpret_cast<uint16_t*>(alloc_f32((int)(((size_t)m * nin + 1) / 2)));
            cuda::f32_to_f16_bits(mixed_batch, xh, (int64_t)m * nin, 0);
        }
        const size_t proj_tail = arena_used_;
        auto qproj = [&](const LinearWeight& w, float* y) {
            arena_used_ = proj_tail;
            dense_gemv_rows_pre(w, mixed_batch, xh, nin, nullptr, m, y, true);
        };
        qproj(lw.qsa.index_qk, qk_all);
        qproj(lw.qsa.q_proj, qg_all);
        qproj(lw.qsa.k_proj, kp_all);
        qproj(lw.qsa.v_proj, vp_all);
        arena_used_ = proj_mark;
    }
    if (qprof) { cudaStreamSynchronize(0); qt_proj = qnow() - qt0; }
    double ql0 = qnow();
    float* o_pre_all = alloc_f32(m * qdim);
    uint16_t* o_pre16 = nullptr;
    int32_t* idx_all = nullptr;
    float* qrope_all = nullptr;
    float* gg_all = nullptr;
    float* attn_probs = nullptr;
    float* attn_probs_half = nullptr;
    int32_t* ntok_dev = nullptr;
    std::vector<int32_t> ntok_host;
    float* qidx_all = nullptr;
    if (batch_attn) {
        if (chunk_may_sparse) {
            idx_all = reinterpret_cast<int32_t*>(alloc_f32((size_t)m * nmax));
            qidx_all = alloc_f32((size_t)m * ih * id);
        }
        qrope_all = alloc_f32((size_t)m * qdim);
        gg_all = alloc_f32((size_t)m * qdim);
        // Attention score/softmax scratch lives in the q_proj output qg_all buffer, which is
        // dead once q_prep has consumed it (stream ordering makes the reuse safe). If it does
        // not fit (small m), allocate it separately.
        const size_t attn_floats = (size_t)std::min(m, 128) * (size_t)qh * (size_t)nmax;
        const size_t attn_half_floats = attn_floats / 2;
        const size_t qg_floats = (size_t)m * (size_t)qh * 2u * (size_t)hd;
        if (attn_floats + attn_half_floats <= qg_floats) {
            attn_probs = qg_all;
            attn_probs_half = qg_all + attn_floats;
        } else {
            attn_probs = alloc_f32((int)attn_floats);
            attn_probs_half = alloc_f32((int)attn_half_floats);
        }
        ntok_dev = reinterpret_cast<int32_t*>(alloc_f32(m));
        ntok_host.assign((size_t)m, 0);
    }
    const int base = (int)arena_used_;
    if (cfg.rotary_dim != 64) throw std::runtime_error("qsa batch prep expects rotary_dim 64");
    for (int t = 0; t < m; ++t) {
        const int64_t visible = pos0 + t + 1;
        if (t >= nd) {
            const int64_t nb = visible / cr;
            if ((uint64_t)nb > pooled_blocks_cap_)
                throw std::runtime_error("QSA pooled nb capacity");
            const int ksel = (int)std::min<int64_t>(cfg.indexer_block_topk, nb);
            ntok_host[(size_t)t] = (int32_t)((int64_t)ksel * cr + (visible - nb * cr));
        } else {
            ntok_host[(size_t)t] = (int32_t)visible;
        }
    }
    const int64_t bi_first = pos0 / cr;
    const int64_t nb_done = (pos0 + (int64_t)m) / cr - pos0 / cr;
    const int64_t bi_last = bi_first + nb_done - 1;
    if (nb_done > 0 && (uint64_t)bi_last >= pooled_blocks_cap_)
        throw std::runtime_error("QSA pooled capacity exceeded");
    const int qk_stride = (ih + 1) * id;
    const size_t raw_bytes = (size_t)cr * id * sizeof(uint16_t);
    uint8_t* raw_old = nullptr;
    if (nb_done > 0) {
        raw_old = reinterpret_cast<uint8_t*>(alloc_f32((int)((raw_bytes + 3) / 4)));
        cuda_ok(cudaMemcpyAsync(raw_old, ls.raw_block, raw_bytes, cudaMemcpyDeviceToDevice, 0),
                "qsa raw snapshot");
    }
    cuda::qsa_raw_tail(qk_all, ls.raw_block, pos0, m, cr, qk_stride, ih, 0);
    if (nb_done > 0) {
        cuda::qsa_pool_batch(qk_all, raw_old, tensor_dev_u16(lw.qsa.k_layernorm),
                             is_bf16(lw.qsa.k_layernorm), ls.pooled, pos0, bi_first, nb_done,
                             qk_stride, ih, eps, inv_freq_dev_, mrope_ptr(), 0);
    }
    cuda::qsa_q_prep_batch(qg_all, qrope_all, gg_all, tensor_dev_u16(lw.qsa.q_norm),
                           is_bf16(lw.qsa.q_norm), pos0, m, qh, eps, inv_freq_dev_, mrope_ptr(), 0);
    if (kv_q8_) {
        const size_t th_bytes = (size_t)m * (size_t)kvdim * sizeof(uint16_t);
        uint16_t* tmp_kh = reinterpret_cast<uint16_t*>(alloc_f32((int)((th_bytes + 3) / 4)));
        uint16_t* tmp_vh = reinterpret_cast<uint16_t*>(alloc_f32((int)((th_bytes + 3) / 4)));
        cuda::qsa_kv_prep_batch(kp_all, vp_all, tensor_dev_u16(lw.qsa.k_norm),
                                is_bf16(lw.qsa.k_norm), tmp_kh, tmp_vh, pos0, m, kvh, kvdim, eps,
                                inv_freq_dev_, mrope_ptr(), 0);
        int8_t* kq_dst = long_ctx ? (pref_kq_ + (size_t)pos0 * kvdim)
                                  : (ls.kq_cache + (size_t)pos0 * kvdim);
        int8_t* vq_dst = long_ctx ? (pref_vq_ + (size_t)pos0 * kvdim)
                                  : (ls.vq_cache + (size_t)pos0 * kvdim);
        uint16_t* ks_dst = long_ctx ? (pref_kqs_ + (size_t)pos0 * kv_scale_count_)
                                    : (ls.kq_scale + (size_t)pos0 * kv_scale_count_);
        uint16_t* vs_dst = long_ctx ? (pref_vqs_ + (size_t)pos0 * kv_scale_count_)
                                    : (ls.vq_scale + (size_t)pos0 * kv_scale_count_);
        cuda::quantize_kv_half_to_q8(tmp_kh, tmp_vh, kq_dst, vq_dst, ks_dst, vs_dst, m, kvdim,
                                     kv_heads_, 0);
    } else {
        uint16_t* k_base = long_ctx ? (pref_k_ + (size_t)pos0 * kvdim)
                                    : (ls.k_cache + (size_t)pos0 * kvdim);
        uint16_t* v_base = long_ctx ? (pref_v_ + (size_t)pos0 * kvdim)
                                    : (ls.v_cache + (size_t)pos0 * kvdim);
        cuda::qsa_kv_prep_batch(kp_all, vp_all, tensor_dev_u16(lw.qsa.k_norm),
                                is_bf16(lw.qsa.k_norm), k_base, v_base, pos0, m, kvh, kvdim, eps,
                                inv_freq_dev_, mrope_ptr(), 0);
    }
    if (nd < m)
        cuda::qsa_index_q_prep(qk_all, tensor_dev_u16(lw.qsa.q_layernorm),
                               is_bf16(lw.qsa.q_layernorm), qidx_all, pos0, nd, m - nd, qk_stride,
                               ih, id, eps, inv_freq_dev_, mrope_ptr(), 0);
    if (batch_attn) {
        if (nd < m) {
            if (!idx_all || !qidx_all) throw std::runtime_error("qsa sparse buffers missing");
            const int K = cfg.indexer_block_topk;
            const int64_t max_nb_all = (pos0 + (int64_t)m) / cr;
            const size_t avail_bytes =
                (arena_floats_ > (size_t)base ? arena_floats_ - (size_t)base : 0) * sizeof(float);
            uint64_t score_budget = 64ull << 20;
            if (avail_bytes > (64ull << 20)) {
                const uint64_t dyn = 2ull * (uint64_t)(avail_bytes - (40ull << 20));
                score_budget = std::min<uint64_t>(512ull << 20, std::max<uint64_t>(64ull << 20, dyn));
            }
            constexpr bool qsa_idx_old = false;
            const bool use_tc_idx = !qsa_idx_old && K == 512 && ih == 4 && id == 128 && cr == 4 &&
                                    qsa_idx_maxnorm_ != nullptr &&
                                    slot >= 0 && slot < (int)qsa_idx_tracked_.size();
            // Bound per-batch selection scratch independent of context length so the arena
            // reservation stays bounded at 200k+ contexts (128/256-row batches).
            constexpr size_t kQsaSelectScratchFloats = 8u << 20;
            const size_t nb_safe = (size_t)std::max<int64_t>(1, max_nb_all);
            const size_t stride_safe = (nb_safe + 7) & ~(size_t)7;
            const size_t per_row_tc = (size_t)K + 256u + stride_safe / 2u + 2048u + 4u;
            const size_t per_row_mem = use_tc_idx ? per_row_tc : (nb_safe + 4u);
            const int max_mb_mem =
                (int)std::max<size_t>(1, std::min<size_t>(256u, kQsaSelectScratchFloats / per_row_mem));
            int r0 = nd;
            while (r0 < m) {
                int mb = (int)std::max<int64_t>(1, std::min<int64_t>(
                    m - r0, std::min<int64_t>(
                                (int64_t)(score_budget / (4 * (size_t)max_nb_all + 1)),
                                max_mb_mem)));
                const int64_t nb_max = (pos0 + r0 + mb) / cr;
                arena_used_ = base;
                int32_t* sel_buf = reinterpret_cast<int32_t*>(alloc_f32((size_t)mb * K));
                double lt = 0;
                if (use_tc_idx) {
                    const int score_stride = (int)((nb_max + 7) & ~7ll);
                    float* q_half_f = alloc_f32((int)(((size_t)mb * 4 * 128 * 2 + 3) / 4));
                    float* scores16_f = alloc_f32((int)(((size_t)mb * score_stride * 2 + 3) / 4));
                    int32_t* cand_idx =
                        reinterpret_cast<int32_t*>(alloc_f32((size_t)mb * 2048));
                    int32_t* cand_count = reinterpret_cast<int32_t*>(alloc_f32((size_t)mb));
                    float* row_eps = alloc_f32(mb);
                    int* row_ovf = reinterpret_cast<int*>(alloc_f32((size_t)mb));
                    if (qlprof) { cudaStreamSynchronize(0); lt = qnow(); }
                    cuda::qsa_indexer_select_prefill_tc(
                        slot, n_qsa_, qidx_all + (size_t)r0 * ih * id, ih * id, ls.pooled,
                        qsa_idx_maxnorm_, &qsa_idx_tracked_[(size_t)slot], q_half_f, scores16_f,
                        cand_idx, cand_count, row_eps, row_ovf, sel_buf, mb, pos0 + r0, cr, 0);
                    if (qlprof) { cudaStreamSynchronize(0); double n = qnow(); lsc += n - lt; lt = n; }
                } else {
                    float* scores = alloc_f32((size_t)mb * (size_t)nb_max);
                    if (qlprof) { cudaStreamSynchronize(0); lt = qnow(); }
                    cuda::qsa_block_scores_batch(qidx_all + (size_t)r0 * ih * id, ih * id,
                                                 ls.pooled, scores, pos0 + r0, mb, (int)nb_max, ih,
                                                 id, 1.0f / std::sqrt((float)id), cr, 0);
                    if (qlprof) { cudaStreamSynchronize(0); double n = qnow(); lsc += n - lt; lt = n; }
                    cuda::qsa_topk_blocks_batch(scores, sel_buf, pos0 + r0, mb, (int)nb_max, K, cr,
                                                0);
                    if (qlprof) { cudaStreamSynchronize(0); double n = qnow(); ltk += n - lt; lt = n; }
                }
                cuda::qsa_expand_indices_batch(sel_buf, idx_all + (size_t)r0 * nmax, pos0 + r0, mb,
                                               cr, K, nmax, 0);
                if (qlprof) { cudaStreamSynchronize(0); lex += qnow() - lt; }
                r0 += mb;
            }
            arena_used_ = base;
        }

        // Sparse incremental path: deduplicate selected prior tokens, remap indices into a compact
        // prefix of the prefill KV staging buffer, and gather only those token rows from the RAM KV.
        if (gather_prior && nd < m) {
            if (!idx_all) throw std::runtime_error("qsa sparse indices buffer missing");
            const size_t n_ent = (size_t)m * (size_t)nmax;
            std::vector<int32_t> idx_h(n_ent);
            cuda_ok(cudaMemcpyAsync(idx_h.data(), idx_all, n_ent * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, 0), "qsa sparse idx d2h");
            cuda_ok(cudaStreamSynchronize(0), "qsa sparse idx sync");
            std::unordered_map<int32_t, int32_t> remap;
            remap.reserve((size_t)m * 256u + 64u);
            std::vector<int32_t> prior_ids;
            for (int t = 0; t < m; ++t) {
                const int n = ntok_host[(size_t)t];
                for (int j = 0; j < n; ++j) {
                    int32_t& v = idx_h[(size_t)t * nmax + j];
                    if (v < 0 || v >= pos0) continue;
                    auto ins = remap.emplace(v, (int32_t)prior_ids.size());
                    if (ins.second) prior_ids.push_back(v);
                    v = ins.first->second;
                }
            }
            const int n_prior = (int)prior_ids.size();
            if (n_prior > 0) {
                if (kv_q8_) {
                    const size_t hb = (size_t)n_prior * (size_t)kvdim;
                    const size_t sb = (size_t)n_prior * (size_t)kv_scale_count_ * sizeof(uint16_t);
                    std::vector<int8_t> hk(hb), hv(hb);
                    std::vector<uint16_t> hks(sb / 2), hvs(sb / 2);
                    kv_.gather_q8(slot, prior_ids.data(), n_prior, hk.data(), hv.data(),
                                  hks.data(), hvs.data());
                    cuda_ok(cudaMemcpyAsync(pref_kq_, hk.data(), hb, cudaMemcpyHostToDevice, 0),
                            "qsa gather k h2d");
                    cuda_ok(cudaMemcpyAsync(pref_vq_, hv.data(), hb, cudaMemcpyHostToDevice, 0),
                            "qsa gather v h2d");
                    cuda_ok(cudaMemcpyAsync(pref_kqs_, hks.data(), sb, cudaMemcpyHostToDevice, 0),
                            "qsa gather ks h2d");
                    cuda_ok(cudaMemcpyAsync(pref_vqs_, hvs.data(), sb, cudaMemcpyHostToDevice, 0),
                            "qsa gather vs h2d");
                } else {
                    const size_t hb = (size_t)n_prior * (size_t)kvdim * sizeof(uint16_t);
                    std::vector<uint16_t> hk((size_t)n_prior * (size_t)kvdim);
                    std::vector<uint16_t> hv((size_t)n_prior * (size_t)kvdim);
                    kv_.gather(slot, prior_ids.data(), n_prior, hk.data(), hv.data());
                    cuda_ok(cudaMemcpyAsync(pref_k_, hk.data(), hb, cudaMemcpyHostToDevice, 0),
                            "qsa gather k16 h2d");
                    cuda_ok(cudaMemcpyAsync(pref_v_, hv.data(), hb, cudaMemcpyHostToDevice, 0),
                            "qsa gather v16 h2d");
                }
            }
            cuda_ok(cudaMemcpyAsync(idx_all, idx_h.data(), n_ent * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, 0), "qsa sparse idx h2d");
        }
        if (qprof) cudaStreamSynchronize(0);
        double qa0 = qnow(); qt_loop = qa0 - ql0;
        cuda_ok(cudaMemcpyAsync(ntok_dev, ntok_host.data(), (size_t)m * sizeof(int32_t),
                                cudaMemcpyHostToDevice, 0),
                 "qsa ntok h2d");
        if (qsa_load_thread.joinable()) {
            qsa_load_thread.join();
            if (qsa_load_exc) std::rethrow_exception(qsa_load_exc);
            cuda_ok(cudaStreamWaitEvent(0, qsa_load_done_ev_, 0),
                     "qsa load wait on compute stream");
        }
        auto run_attn_chunked = [&](const float* qb, const int32_t* ind_b,
                                    const int32_t* ntok_b, int rows, float* ob) {
            for (int r0 = 0; r0 < rows; r0 += 128) {
                const int mc = std::min(128, rows - r0);
                if (kv_q8_) {
                    const int8_t* kq_src = long_ctx ? pref_kq_ : ls.kq_cache;
                    const int8_t* vq_src = long_ctx ? pref_vq_ : ls.vq_cache;
                    const uint16_t* ks_src = long_ctx ? pref_kqs_ : ls.kq_scale;
                    const uint16_t* vs_src = long_ctx ? pref_vqs_ : ls.vq_scale;
                    cuda::qsa_batch_attention_q8(
                        qb + (size_t)r0 * qdim, kq_src, ks_src, vq_src, vs_src,
                        ind_b ? (ind_b + (size_t)r0 * nmax) : nullptr, ntok_b + r0, mc, nmax,
                        ob + (size_t)r0 * qdim, attn_probs,
                        reinterpret_cast<void*>(attn_probs_half), kvdim, kv_heads_, 0);
                } else {
                    const uint16_t* k_src_b = long_ctx ? pref_k_ : ls.k_cache;
                    const uint16_t* v_src_b = long_ctx ? pref_v_ : ls.v_cache;
                    cuda::qsa_batch_attention(qb + (size_t)r0 * qdim, k_src_b, v_src_b,
                                              ind_b ? (ind_b + (size_t)r0 * nmax) : nullptr,
                                              ntok_b + r0, mc, nmax,
                                              ob + (size_t)r0 * qdim, attn_probs, kvdim, 0);
                }
            }
        };
        if (nd > 0) run_attn_chunked(qrope_all, nullptr, ntok_dev, nd, o_pre_all);
        if (nd < m) {
            if (!idx_all) throw std::runtime_error("qsa sparse indices buffer missing");
            run_attn_chunked(qrope_all + (size_t)nd * qdim, idx_all + (size_t)nd * nmax,
                             ntok_dev + nd, m - nd, o_pre_all + (size_t)nd * qdim);
        }
        const bool out_dense_pre =
            m >= 16 && lw.qsa.o_proj.valid() && lw.qsa.o_proj.n_in == qdim &&
            lw.qsa.o_proj.n_out == D_ &&
            ((lw.qsa.o_proj.is_ggml() && (qdim % 64) == 0 && (D_ % 2) == 0) ||
             (lw.qsa.o_proj.is_raw() &&
              (lw.qsa.o_proj.t.dtype == "F16" || lw.qsa.o_proj.t.dtype == "BF16") &&
              (qdim % 32) == 0 && (D_ % 2) == 0));
        if (out_dense_pre) {
            o_pre16 = reinterpret_cast<uint16_t*>(qg_all);
            cuda::sigmoid_gate_mul_f16(o_pre_all, gg_all, o_pre16, m * qdim, 0);
        } else {
            cuda::sigmoid_gate_mul_half(o_pre_all, gg_all, m * qdim, 0);
        }
        if (qprof) { cudaStreamSynchronize(0); qt_attn_batch = qnow() - qa0; }
    } else if (qprof) {
        cudaStreamSynchronize(0); qt_loop = qnow() - ql0;
    }
    if (qprof) cudaStreamSynchronize(0);
    double qo0 = qnow();
    arena_used_ = base;
    if (o_pre16 != nullptr)
        dense_gemv_rows_pre(lw.qsa.o_proj, nullptr, o_pre16, qdim, nullptr, m, out_batch, false);
    else
        dense_gemv_rows(lw.qsa.o_proj, o_pre_all, m, out_batch, false);
    if (qprof) { cudaStreamSynchronize(0); qt_out = qnow() - qo0; }

    // K/V writeback is deferred to the end of each layer's superchunk in forward_prefill:
    // one bulk D2H copy per QSA layer/superchunk instead of one stream sync per 256-token subchunk.
    (void)qt_disk_sync; (void)qt_disk_append;
    if (qprof) {
        std::fprintf(stderr, "qsapf[layer? m=%d pos0=%lld long=%d batch=%d]: proj=%.4f loop=%.4f attn_batch=%.4f out=%.4f disk_sync=%.4f disk_append=%.4f total=%.4f sc=%.4f tk=%.4f ex=%.4f\n",
                     m, (long long)pos0, (int)long_ctx, (int)batch_attn, qt_proj, qt_loop, qt_attn_batch, qt_out, qt_disk_sync, qt_disk_append, qnow() - qt0, lsc, ltk, lex);
        std::fflush(stderr);
    }
}

void GpuModel::moe_layer_prefill(const LayerWeights& lw, int layer_idx, const float* x_batch,
                                 int m, float* out_batch, float* streams_apply,
                                 const float* post_apply) {
    static const bool mprof = opts_.profile;
    auto pnow = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double p_t0 = pnow();
    double p_route = 0, p_shared = 0, p_load = 0;
    const ModelConfig& cfg = W_.cfg;
    const int H = cfg.hidden_size, I = cfg.moe_intermediate_size;
    const int E = cfg.num_experts, K = cfg.num_experts_per_tok;
    const int total_assign = m * K;
    float* logits = alloc_f32((size_t)m * E);
    dense_gemv_rows_tensor(lw.moe.gate, x_batch, m, logits, false);
    int32_t* sel_dev = reinterpret_cast<int32_t*>(alloc_f32((size_t)m * K));
    float* rw_dev = alloc_f32((size_t)m * K);
    cuda::moe_route_batch(logits, m, E, K, sel_dev, rw_dev, 0);
    cuda_ok(cudaEventRecord(route_kernel_ev_, 0), "record prefill route event");
    cuda_ok(cudaStreamWaitEvent(aux_stream_, route_kernel_ev_, 0), "aux wait prefill route");
    std::vector<int32_t> hsel((size_t)m * K);
    std::vector<float> hrw((size_t)m * K);
    cuda_ok(cudaMemcpyAsync(hsel.data(), sel_dev, (size_t)m * K * 4, cudaMemcpyDeviceToHost, aux_stream_),
             "moe chunk sel d2h");
    cuda_ok(cudaMemcpyAsync(hrw.data(), rw_dev, (size_t)m * K * 4, cudaMemcpyDeviceToHost, aux_stream_),
             "moe chunk rw d2h");
    cuda_ok(cudaEventRecord(route_copy_ev_, aux_stream_), "record prefill route copy event");
    // Shared expert compute is independent of routing; launch it now on the main stream so it runs
    // while the host waits for routing and streams expert records from RAM/disk.
    float* sg = alloc_f32(m);
    dense_gemv_rows_tensor(lw.moe.shared_gate, x_batch, m, sg, false);
    float* sdown = alloc_f32((size_t)m * H);
    const int shared_aux_mark = (int)arena_used_;
    if (W_.is_gguf) {
        // Shared expert in bounded token tiles: gate/up scratch, activation, and down scratch
        // stay fixed per tile instead of scaling with the full superchunk. When several tiles
        // run, dequantize the three shared projections once and share the gate/up input F16.
        constexpr int kSharedTile = 4096;
        const LinearWeight& swg = lw.moe.shared.gate;
        const LinearWeight& swu = lw.moe.shared.up;
        const LinearWeight& swd = lw.moe.shared.down;
        const bool shared_ggml_ok = [&]() {
            const LinearWeight* ws[3] = {&swg, &swu, &swd};
            for (const LinearWeight* w : ws) {
                if (!w->valid() || !w->is_ggml() || (w->n_in % 64) != 0 || (w->n_out % 2) != 0)
                    return false;
            }
            return true;
        }();
        const bool cache_shared_w = m > kSharedTile && shared_ggml_ok;
        uint16_t* swg16 = nullptr;
        uint16_t* swu16 = nullptr;
        uint16_t* swd16 = nullptr;
        size_t shared_work_end = (size_t)shared_aux_mark;
        if (cache_shared_w) {
            arena_used_ = (size_t)shared_aux_mark;
            auto cache_one = [&](const LinearWeight& w) -> uint16_t* {
                const size_t we = (size_t)w.n_out * (size_t)w.n_in;
                uint16_t* dst = reinterpret_cast<uint16_t*>(alloc_f32((int)((we + 1) / 2)));
                cuda::ggml_dequant_to_f16(tensor_dev_ptr(w.t), w.t.ggml_type, (int)we, dst, 0);
                return dst;
            };
            swg16 = cache_one(swg);
            swu16 = cache_one(swu);
            swd16 = cache_one(swd);
            shared_work_end = arena_used_;
        }
        const int shared_nin = swg.valid() ? swg.n_in : 0;
        const bool share_shared_x =
            shared_ggml_ok && swu.n_in == shared_nin &&
            swu.n_out % 2 == 0;
        for (int off = 0; off < m; off += kSharedTile) {
            const int mm = std::min(kSharedTile, m - off);
            arena_used_ = shared_work_end;
            float* sgy = alloc_f32((size_t)mm * I);
            float* suy = alloc_f32((size_t)mm * I);
            const size_t tile_mark = arena_used_;
            uint16_t* xh = nullptr;
            if (share_shared_x && mm >= 16 && shared_nin > 16 && (shared_nin % 32) == 0) {
                xh = reinterpret_cast<uint16_t*>(
                    alloc_f32((int)(((size_t)mm * shared_nin + 1) / 2)));
                cuda::f32_to_f16_bits(x_batch + (size_t)off * D_, xh,
                                      (int64_t)mm * shared_nin, 0);
            }
            const size_t tile_tail = arena_used_;
            const float* xoff = x_batch + (size_t)off * D_;
            arena_used_ = tile_tail;
            dense_gemv_rows_pre(swg, xoff, xh, shared_nin, swg16, mm, sgy, true);
            arena_used_ = tile_tail;
            dense_gemv_rows_pre(swu, xoff, xh, shared_nin, swu16, mm, suy, true);
            cuda::silu_mul_f32(sgy, suy, sgy, mm * I, 0);
            arena_used_ = tile_mark;  // xh no longer needed
            dense_gemv_rows_pre(swd, sgy, nullptr, 0, swd16, mm, sdown + (size_t)off * H,
                                false);
        }
        arena_used_ = (size_t)shared_aux_mark;
    } else {
        float* sgy = alloc_f32((size_t)m * I);
        float* suy = alloc_f32((size_t)m * I);
        if (m <= 4096) {
            dense_gemv_rows(lw.moe.shared.gate, x_batch, m, sgy, true);
            dense_gemv_rows(lw.moe.shared.up, x_batch, m, suy, true);
        } else {
            for (int off = 0; off < m; off += 4096) {
                const int mm = std::min(4096, m - off);
                dense_gemv_rows(lw.moe.shared.gate, x_batch + (size_t)off * D_, mm,
                                     sgy + (size_t)off * I, true);
                dense_gemv_rows(lw.moe.shared.up, x_batch + (size_t)off * D_, mm,
                                     suy + (size_t)off * I, true);
            }
        }
        cuda::silu_mul_half(sgy, suy, sgy, m * I, 0);
        if (m <= 4096) {
            dense_gemv_rows(lw.moe.shared.down, sgy, m, sdown, false);
        } else {
            for (int off = 0; off < m; off += 4096) {
                const int mm = std::min(4096, m - off);
                dense_gemv_rows(lw.moe.shared.down, sgy + (size_t)off * I, mm,
                                     sdown + (size_t)off * H, false);
            }
        }
        arena_used_ = (size_t)shared_aux_mark;
    }
    cuda_ok(cudaEventSynchronize(route_copy_ev_), "moe chunk route sync");
    if (trace_writer_.dump_prefill() && trace_pf_S_ > 0 && layer_idx >= 0 &&
        layer_idx < W_.cfg.num_hidden_layers) {
        const size_t L = (size_t)W_.cfg.num_hidden_layers;
        for (int t = 0; t < m; ++t) {
            const int tok = trace_pf_bsub_ + t;
            if (tok < 0 || tok >= trace_pf_S_) continue;
            const size_t dst = ((size_t)tok * L + (size_t)layer_idx) * (size_t)K;
            for (int k = 0; k < K; ++k) {
                trace_pf_sel_[dst + (size_t)k] = (uint8_t)hsel[(size_t)t * K + k];
                trace_pf_rw_[dst + (size_t)k] = TraceWriter::float_to_f16(hrw[(size_t)t * K + k]);
            }
        }
    }
    double p_t1 = pnow(); p_route = p_t1 - p_t0;
    double load0 = exp_load_s_;
    std::vector<int> cnt((size_t)E, 0), off((size_t)E + 1, 0), cur((size_t)E, 0);
    for (int i = 0; i < total_assign; ++i) cnt[(size_t)hsel[(size_t)i]]++;
    if (prefill_track_counts_ && layer_idx >= 0 &&
        layer_idx < W_.cfg.num_hidden_layers &&
        !prefill_admit_done_.empty() &&
        prefill_admit_done_.size() >= (size_t)W_.cfg.num_hidden_layers &&
        prefill_counts_.size() >= (size_t)W_.cfg.num_hidden_layers * (size_t)E) {
        const size_t base_key = (size_t)layer_idx * (size_t)E;
        for (int e = 0; e < E; ++e) {
            if (cnt[(size_t)e] == 0) continue;
            prefill_counts_[base_key + (size_t)e] += (uint32_t)cnt[(size_t)e];
        }
        if (prefill_ram_fill_ && !prefill_admit_done_[(size_t)layer_idx] &&
            !(prefill_defer_fill_ && layer_idx > 0)) {
            select_prefill_admit(layer_idx);
        }
    }
    for (int e = 0; e < E; ++e) off[(size_t)e + 1] = off[(size_t)e] + cnt[(size_t)e];
    std::vector<int32_t> htoken((size_t)total_assign), hassign((size_t)m * K);
    for (int t = 0; t < m; ++t) {
        for (int k = 0; k < K; ++k) {
            const int e = hsel[(size_t)t * K + k];
            const int r = off[(size_t)e] + cur[(size_t)e]++;
            htoken[(size_t)r] = t;
            hassign[(size_t)t * K + k] = r;
        }
    }
    (void)hrw;
    int32_t* token_ids_dev = reinterpret_cast<int32_t*>(alloc_f32((size_t)total_assign));
    int32_t* sel_assign_dev = reinterpret_cast<int32_t*>(alloc_f32((size_t)m * K));
    cuda_ok(cudaMemcpyAsync(token_ids_dev, htoken.data(), (size_t)total_assign * 4,
                            cudaMemcpyHostToDevice, 0), "moe token ids h2d");
    cuda_ok(cudaMemcpyAsync(sel_assign_dev, hassign.data(), (size_t)m * K * 4,
                            cudaMemcpyHostToDevice, 0), "moe sel assign h2d");

    const ExpertLayout& L = W_.source.layout;
    uint16_t* gate_rows = nullptr;
    uint16_t* up_rows = nullptr;
    constexpr bool moe_grouped_on = true;
    const size_t peak_grouped_bytes =
        (size_t)total_assign * (size_t)H * 4u + (16ull << 20);
    const size_t arena_free_bytes =
        (arena_floats_ > arena_used_ ? arena_floats_ - arena_used_ : 0) * sizeof(float);
    const bool grouped_full = moe_grouped_on && kv_q8_ && K == 8 && H == 2048 && I == 512 &&
                              peak_grouped_bytes <= arena_free_bytes;
    float* dy_all = nullptr;
    void* dy_half = nullptr;
    int after_a_gate_mark = 0;
    if (W_.source.format != ModelSource::Format::Gguf) {
        gate_rows = reinterpret_cast<uint16_t*>(
            alloc_f32((int)(((size_t)total_assign * I + 1) / 2)));
        up_rows = reinterpret_cast<uint16_t*>(
            alloc_f32((int)(((size_t)total_assign * I + 1) / 2)));
        if (kv_q8_) {
            if (!grouped_full) dy_half = alloc_f32((size_t)total_assign * H / 2);
        } else {
            dy_all = alloc_f32((size_t)total_assign * H);
        }
    }

    // Resolve expert pointers. GGUF prefill reads records straight from the tier that holds them
    // (VRAM cache pointer or pinned RAM zero-copy pointer) so prefill never evicts or duplicates
    // cached experts; only genuinely missing records are staged from disk.
    const size_t rec_bytes = (size_t)exp_record_size_;
    std::vector<int> slot_e((size_t)E, -1);
    std::vector<const uint8_t*> exp_ptr;
    double p_load_start = p_t1;
    if (W_.source.format != ModelSource::Format::Gguf) {
        std::vector<int32_t> missing;
        missing.reserve((size_t)E);
        for (int e = 0; e < E; ++e) {
            if (cnt[(size_t)e] == 0) continue;
            const int midx = layer_idx * E + e;
            const bool in_vram = (midx >= 0 && midx < (int)exp_map_.size() && exp_map_[(size_t)midx] >= 0);
            const bool in_ram = (ram_slots_ > 0 && midx >= 0 && midx < (int)ram_map_.size() &&
                                 ram_map_[(size_t)midx] >= 0);
            if (!in_vram && !in_ram) missing.push_back(e);
        }
        size_t mi = 0;
        while (mi < missing.size()) {
            const int n = (int)std::min<size_t>((size_t)kExpStageSlots, missing.size() - mi);
            prefetch_experts_host_decode(layer_idx, missing.data() + mi, n);
            for (int j = 0; j < n; ++j) {
                const int e = missing[mi + (size_t)j];
                (void)expert_slot_base(layer_idx, e);
                slot_e[(size_t)e] = exp_map_[(size_t)(layer_idx * E + e)];
            }
            mi += (size_t)n;
        }
        for (int e = 0; e < E; ++e) {
            if (cnt[(size_t)e] == 0 || slot_e[(size_t)e] >= 0) continue;
            (void)expert_slot_base(layer_idx, e);
            slot_e[(size_t)e] = exp_map_[(size_t)(layer_idx * E + e)];
        }
        sync_expert_copies();
    }
    double p_t2 = pnow(); p_load += p_t2 - p_load_start;
    std::thread hot_copy_thread;
    if (W_.source.format == ModelSource::Format::Gguf) {
        const GgufExpertLayout& el = W_.source.gguf_expert.at((size_t)layer_idx);
        const bool use_fused_quant =
            cuda::quant_gemm_type_supported(el.gate_type) &&
            cuda::quant_gemm_type_supported(el.up_type) &&
            cuda::quant_gemm_type_supported(el.down_type) && (H % 256) == 0 &&
            (I % 256) == 0 && (I % 32) == 0 && (H % 32) == 0;
        const size_t rec_pf = (size_t)exp_record_size_;
        const bool pf_ready = exp_prefetch_ready_buf_ != nullptr &&
                              exp_prefetch_ready_layer_ == layer_idx;
        const bool pf_mask_valid = exp_prefetch_skip_layer_ == layer_idx &&
                                   (int)exp_prefetch_skip_.size() == E;
        if (prefill_ram_fill_ && prefill_defer_fill_ && layer_idx > 0 &&
            !prefill_admit_done_.empty() &&
            layer_idx < W_.cfg.num_hidden_layers &&
            !prefill_admit_done_[(size_t)layer_idx]) {
            select_prefill_admit(layer_idx);
        }
        exp_ptr.assign((size_t)E, nullptr);
        {
            std::vector<int32_t> missing;
            missing.reserve((size_t)E);
            for (int e = 0; e < E; ++e) {
                if (cnt[(size_t)e] == 0) continue;
                const int midx = layer_idx * E + e;
                const bool in_vram = (midx >= 0 && midx < (int)exp_map_.size() &&
                                      exp_map_[(size_t)midx] >= 0);
                const bool in_ram = (ram_slots_ > 0 && midx >= 0 && midx < (int)ram_map_.size() &&
                                     ram_map_[(size_t)midx] >= 0);
                if (!in_vram && !in_ram) missing.push_back(e);
            }
            auto admit_flag = [&](int e) -> bool {
                const int key = layer_idx * E + e;
                return prefill_ram_fill_ && key >= 0 && key < (int)prefill_admit_.size() &&
                       prefill_admit_[(size_t)key] != 0;
            };
            // Only reserve experts that fit in the current free slots of each tier. Counting
            // room up front prevents over-filling a layer past its free slots (which would make
            // prefill_expert_ptr evict an expert already staged for this same layer and leave
            // stale pointers in exp_ptr).
            const int li = packed_experts_ ? layer_idx : 0;
            int vram_room = (li >= 0 && li < (int)exp_free_layers_.size())
                                ? (int)exp_free_layers_[(size_t)li].size() : 0;
            int ram_room = (ram_slots_ > 0 && ram_pinned_ && li >= 0 &&
                            li < (int)ram_free_layers_.size())
                               ? (int)ram_free_layers_[(size_t)li].size() : 0;
            std::vector<int32_t> to_cache;
            to_cache.reserve((size_t)(vram_room + ram_room));
            for (int e : missing) {
                if (admit_flag(e) && ram_room > 0) {
                    to_cache.push_back(e);
                    ram_room--;
                } else if (vram_room > 0) {
                    to_cache.push_back(e);
                    vram_room--;
                }
            }
            size_t mi = 0;
            while (mi < to_cache.size()) {
                const int n = (int)std::min<size_t>((size_t)kExpStageSlots, to_cache.size() - mi);
                prefetch_experts_host_decode(layer_idx, to_cache.data() + mi, n);
                for (int j = 0; j < n; ++j) {
                    const int e = to_cache[mi + (size_t)j];
                    exp_ptr[(size_t)e] = prefill_expert_ptr(layer_idx, e, admit_flag(e));
                }
                sync_expert_copies();
                mi += (size_t)n;
            }
            for (int e = 0; e < E; ++e) {
                if (cnt[(size_t)e] == 0 || exp_ptr[(size_t)e]) continue;
                const int key = layer_idx * E + e;
                if (exp_map_[(size_t)key] >= 0 || ram_map_[(size_t)key] >= 0) {
                    exp_ptr[(size_t)e] = prefill_expert_ptr(layer_idx, e, false);
                } else if (pf_ready && use_fused_quant && pf_mask_valid &&
                           exp_prefetch_skip_[(size_t)e] == 0) {
                    // Missing expert already staged in the pinned layer prefetch buffer: feed it
                    // through the async host->device group staging path instead of a disk read.
                    exp_ptr[(size_t)e] =
                        exp_prefetch_ready_buf_ + (size_t)e * rec_pf;
                }
            }
            sync_expert_copies();
            double p_t2b = pnow(); p_load += p_t2b - p_t2; p_t2 = p_t2b;
        }
        static_assert(sizeof(cuda::F16QuantGemmTask) == sizeof(cuda::F16GemmTask),
                      "task ring buffer is shared between fused and dequant prefill paths");
        // Streaming finalize accumulates routed expert outputs per token as each expert group
        // completes, so no [m*K][H] FP32 activation buffer is needed (the main long-context
        // prefill arena consumer). Out_batch holds the per-token accumulator.
        const bool streaming_finalize = use_fused_quant && out_batch != nullptr && m >= 16;
        const int32_t* tid_dev = reinterpret_cast<const int32_t*>(token_ids_dev);
        float* dy_all_g = streaming_finalize ? nullptr : alloc_f32((size_t)total_assign * H);
        auto run_quant_gemm = [&](const void* wptr, int wtype, const float* xin, int rows,
                                  int n_in, int n_out, float* yout) {
            if (rows >= 16) {
                const size_t we = (size_t)n_out * (size_t)n_in;
                const size_t xe = (size_t)rows * (size_t)n_in;
                const size_t tmark = arena_used_;
                float* tsc = alloc_f32((int)((we + xe + 1) / 2));
                uint16_t* wh = reinterpret_cast<uint16_t*>(tsc);
                uint16_t* xh = wh + we;
                cuda::ggml_dequant_to_f16(wptr, wtype, (int)we, wh, 0);
                cuda::f32_to_f16_bits(xin, xh, (int64_t)xe, 0);
                if (rows < 192) cuda::f16_gemm_tc_small(xh, wh, yout, rows, n_out, n_in, 0);
                else cuda::f16_gemm_tc(xh, wh, yout, rows, n_out, n_in, 0);
                arena_used_ = tmark;
            } else {
                if (!cuda::ggml_gemv_rows(wptr, wtype, xin, rows, n_in, yout, n_out, 0))
                    throw std::runtime_error("ggml_gemv_rows failed");
            }
        };
        auto run_fallback_expert = [&](int e) {
            const int r0 = off[(size_t)e];
            const int c = cnt[(size_t)e];
            const uint8_t* base = exp_ptr[(size_t)e];
            if (!base) {
                read_expert_host(layer_idx, e, exp_stage_buf_);
                base = exp_stage_buf_;
            }
            for (int sub = 0; sub < c; sub += 512) {
                const int rc = std::min(512, c - sub);
                const size_t mark = arena_used_;
                float* xe = alloc_f32(rc * H);
                cuda::gather_rows_f32(x_batch, H, tid_dev + r0 + sub, xe, rc, 0);
                float* gy = alloc_f32(rc * I);
                float* uy = alloc_f32(rc * I);
                run_quant_gemm(base + el.gate_off, el.gate_type, xe, rc, H, I, gy);
                run_quant_gemm(base + el.up_off, el.up_type, xe, rc, H, I, uy);
                cuda::silu_mul_f32(gy, uy, gy, rc * I, 0);
                run_quant_gemm(base + el.down_off, el.down_type, gy, rc, I, H,
                               dy_all_g + (size_t)(r0 + sub) * H);
                arena_used_ = mark;
            }
        };
        // Grouped batched expert GEMM: stream expert records for the group into a small VRAM
        // staging buffer with async H2D (overlapped with the previous group's tensor-core work),
        // then run one batched TC GEMM for gate+up and one for down. Experts already resident in
        // the VRAM cache are read directly.
        const size_t whi_g = (size_t)H * (size_t)I;
        const size_t per_exp_w_bytes = streaming_finalize ? 0 : 3 * whi_g * 2;
        const size_t per_row_bytes =
            (size_t)H * (streaming_finalize ? 6 : 2) + (size_t)I * 4 * 2;
        const size_t task_bytes = 16ull * 64ull * sizeof(cuda::F16GemmTask) + 256;
        const size_t rec_l = (size_t)el.record_bytes;
        int row_cap = streaming_finalize ? 4096 : 1536;
        int gmax = 10;
        auto ws_need = [&](int gm, int rc) -> size_t {
            return (size_t)gm * per_exp_w_bytes + 2ull * (size_t)gm * (size_t)exp_record_size_ +
                   (size_t)rc * per_row_bytes + task_bytes;
        };
        while (gmax > 1 && row_cap > 256 && ws_need(gmax, row_cap) > gguf_moe_ws_bytes_) {
            if (row_cap > 512) row_cap -= 256;
            else gmax--;
        }
        const size_t ws_avail = gguf_moe_ws_bytes_;
        struct FusedEntry {
            int e;
            int row_start;
            int rows;
            int local;
        };
        struct FusedGroup {
            std::vector<FusedEntry> entries;
            int rows = 0;
        };
        int active_scatter_slot = -1;
        if (gguf_moe_ws_ && m >= 16 && ws_need(gmax, row_cap) <= ws_avail) {
            const size_t wbuf_bytes = (size_t)gmax * per_exp_w_bytes;
            uint16_t* Wbuf = streaming_finalize
                                 ? nullptr
                                 : reinterpret_cast<uint16_t*>(gguf_moe_ws_);
            uint16_t* Abuf = reinterpret_cast<uint16_t*>(gguf_moe_ws_ + wbuf_bytes);
            float* Gout = reinterpret_cast<float*>(Abuf + (size_t)row_cap * H);
            float* Uout = Gout + (size_t)row_cap * I;
            float* dy_grp =
                streaming_finalize ? (Uout + (size_t)row_cap * I) : nullptr;
            uint8_t* task_base =
                streaming_finalize
                    ? reinterpret_cast<uint8_t*>(dy_grp + (size_t)row_cap * H)
                    : reinterpret_cast<uint8_t*>(Uout + (size_t)row_cap * I);
            cuda::F16GemmTask* task_dev = reinterpret_cast<cuda::F16GemmTask*>(task_base);
            uint8_t* stage[2] = {
                task_base + 16ull * 64ull * sizeof(cuda::F16GemmTask),
                task_base + 16ull * 64ull * sizeof(cuda::F16GemmTask) +
                    (size_t)gmax * (size_t)exp_record_size_};
            auto launch_tasks = [&](const std::vector<cuda::F16GemmTask>& tv, int blocks) {
                if (gguf_task_pin_ && gguf_task_ev_[0]) {
                    const int slot = gguf_task_next_++ & 15;
                    if (gguf_task_used_[slot]) {
                        cuda_ok(cudaEventSynchronize(gguf_task_ev_[slot]),
                                "gguf task ring wait");
                        gguf_task_used_[slot] = false;
                    }
                    auto* pin = reinterpret_cast<cuda::F16GemmTask*>(gguf_task_pin_) + slot * 64;
                    cuda::F16GemmTask* dev = task_dev + slot * 64;
                    const size_t bytes = tv.size() * sizeof(cuda::F16GemmTask);
                    std::memcpy(pin, tv.data(), bytes);
                    cuda_ok(cudaMemcpyAsync(dev, pin, bytes, cudaMemcpyHostToDevice, 0),
                            "gguf tasks h2d");
                    cuda::f16_gemm_tc_tasks(dev, (int)tv.size(), blocks, 0);
                    cuda_ok(cudaEventRecord(gguf_task_ev_[slot], 0), "gguf task ev");
                    gguf_task_used_[slot] = true;
                } else {
                    const size_t bytes = tv.size() * sizeof(cuda::F16GemmTask);
                    cuda_ok(cudaMemcpy(task_dev, tv.data(), bytes, cudaMemcpyHostToDevice),
                            "gguf tasks h2d");
                    cuda::f16_gemm_tc_tasks(task_dev, (int)tv.size(), blocks, 0);
                }
            };
            auto launch_quant_tasks = [&](const std::vector<cuda::F16QuantGemmTask>& tv,
                                          int blocks, int wtype) {
                if (gguf_task_pin_ && gguf_task_ev_[0]) {
                    const int slot = gguf_task_next_++ & 15;
                    if (gguf_task_used_[slot]) {
                        cuda_ok(cudaEventSynchronize(gguf_task_ev_[slot]),
                                "gguf quant task ring wait");
                        gguf_task_used_[slot] = false;
                    }
                    auto* pin = reinterpret_cast<cuda::F16QuantGemmTask*>(gguf_task_pin_) + slot * 64;
                    auto* dev = reinterpret_cast<cuda::F16QuantGemmTask*>(task_dev) + slot * 64;
                    const size_t bytes = tv.size() * sizeof(cuda::F16QuantGemmTask);
                    std::memcpy(pin, tv.data(), bytes);
                    cuda_ok(cudaMemcpyAsync(dev, pin, bytes, cudaMemcpyHostToDevice, 0),
                            "gguf quant tasks h2d");
                    cuda::f16_quant_gemm_tasks_dyn(dev, (int)tv.size(), blocks, wtype, 0);
                    cuda_ok(cudaEventRecord(gguf_task_ev_[slot], 0), "gguf quant task ev");
                    gguf_task_used_[slot] = true;
                } else {
                    auto* dev = reinterpret_cast<cuda::F16QuantGemmTask*>(task_dev);
                    const size_t bytes = tv.size() * sizeof(cuda::F16QuantGemmTask);
                    cuda_ok(cudaMemcpy(dev, tv.data(), bytes, cudaMemcpyHostToDevice),
                            "gguf quant tasks h2d");
                    cuda::f16_quant_gemm_tasks_dyn(dev, (int)tv.size(), blocks, wtype, 0);
                }
            };
            auto is_host_ptr = [&](const uint8_t* p) -> bool {
                const uintptr_t a = reinterpret_cast<uintptr_t>(p);
                const uintptr_t lo = reinterpret_cast<uintptr_t>(exp_cache_dev_);
                const uintptr_t hi = lo + exp_cache_bytes_;
                return a < lo || a >= hi;
            };
            // Build expert groups for this layer.
            std::vector<FusedGroup> groups;
            std::vector<int> fallback_experts;
            if (streaming_finalize) {
                std::vector<uint8_t> used((size_t)E, 0);
                for (int e = 0; e < E; ++e) {
                    const int c = cnt[(size_t)e];
                    if (c == 0) continue;
                    if (c > row_cap) {
                        used[(size_t)e] = 1;
                        for (int rel = 0; rel < c; rel += row_cap) {
                            const int nr = std::min(row_cap, c - rel);
                            FusedGroup g;
                            g.rows = nr;
                            g.entries.push_back({e, off[(size_t)e] + rel, nr, 0});
                            groups.push_back(std::move(g));
                        }
                    }
                }
                // Co-occurrence-aware packing: group experts that route together for the same
                // tokens, minimizing how often a token's accumulator row is updated per layer.
                std::vector<uint32_t> cooc((size_t)E * (size_t)E, 0);
                for (int t = 0; t < m; ++t) {
                    for (int a = 0; a < K; ++a) {
                        const int ea = hsel[(size_t)t * K + a];
                        for (int b = a + 1; b < K; ++b) {
                            const int eb = hsel[(size_t)t * K + b];
                            cooc[(size_t)ea * E + eb]++;
                            cooc[(size_t)eb * E + ea]++;
                        }
                    }
                }
                while (true) {
                    int seed = -1, seed_c = 0;
                    for (int e = 0; e < E; ++e)
                        if (!used[(size_t)e] && cnt[(size_t)e] > seed_c) {
                            seed = e;
                            seed_c = cnt[(size_t)e];
                        }
                    if (seed < 0) break;
                    FusedGroup g;
                    auto add_entry = [&](int e) {
                        g.entries.push_back({e, off[(size_t)e], cnt[(size_t)e], g.rows});
                        g.rows += cnt[(size_t)e];
                        used[(size_t)e] = 1;
                    };
                    add_entry(seed);
                    while ((int)g.entries.size() < gmax) {
                        int best = -1;
                        uint64_t best_score = 0;
                        int best_cnt = -1;
                        for (int e = 0; e < E; ++e) {
                            if (used[(size_t)e] || cnt[(size_t)e] == 0) continue;
                            if (g.rows + cnt[(size_t)e] > row_cap) continue;
                            uint64_t score = 0;
                            for (const auto& en : g.entries)
                                score += cooc[(size_t)en.e * E + e];
                            if (best < 0 || score > best_score ||
                                (score == best_score && cnt[(size_t)e] > best_cnt)) {
                                best = e;
                                best_score = score;
                                best_cnt = cnt[(size_t)e];
                            }
                        }
                        if (best < 0) break;
                        add_entry(best);
                    }
                    groups.push_back(std::move(g));
                }
            } else {
                for (int e = 0; e < E;) {
                    if (cnt[(size_t)e] == 0) {
                        ++e;
                        continue;
                    }
                    if (cnt[(size_t)e] > row_cap) {
                        fallback_experts.push_back(e);
                        ++e;
                        continue;
                    }
                    FusedGroup g;
                    int j = e;
                    while (j < E && (int)g.entries.size() < gmax) {
                        const int c = cnt[(size_t)j];
                        if (c > 0) {
                            if (!g.entries.empty() && g.rows + c > row_cap) break;
                            g.entries.push_back({j, off[(size_t)j], c, g.rows});
                            g.rows += c;
                        }
                        ++j;
                    }
                    if (!g.entries.empty()) groups.push_back(std::move(g));
                    e = j;
                }
            }
            struct GroupScatter {
                const int32_t* tok_ids = nullptr;
                const int32_t* tok_ptr = nullptr;
                const int32_t* ent_row = nullptr;
                const float* ent_w = nullptr;
                int ntok = 0;
            };
            std::vector<GroupScatter> group_scatter(groups.size());
            std::vector<float> scatter_host;
            if (streaming_finalize) {
                std::vector<int32_t> row_group((size_t)total_assign),
                    row_local((size_t)total_assign);
                for (size_t gi = 0; gi < groups.size(); ++gi) {
                    const auto& g = groups[gi];
                    for (const auto& en : g.entries)
                        for (int i = 0; i < en.rows; ++i) {
                            const int r = en.row_start + i;
                            row_group[(size_t)r] = (int32_t)gi;
                            row_local[(size_t)r] = en.local + i;
                        }
                }
                struct Csr {
                    std::vector<int32_t> tok_ids, tok_ptr, ent_row;
                    std::vector<float> ent_w;
                    int last_t = -1;
                };
                std::vector<Csr> csr(groups.size());
                for (int t = 0; t < m; ++t) {
                    for (int k = 0; k < K; ++k) {
                        const int r = hassign[(size_t)t * K + k];
                        const size_t gi = (size_t)row_group[(size_t)r];
                        Csr& c = csr[gi];
                        if (c.last_t != t) {
                            c.last_t = t;
                            c.tok_ids.push_back(t);
                            c.tok_ptr.push_back((int32_t)c.ent_row.size());
                        }
                        c.ent_row.push_back(row_local[(size_t)r]);
                        c.ent_w.push_back(hrw[(size_t)t * K + k]);
                    }
                }
                size_t n_tok = 0, n_ptr = 0, n_row = 0, n_w = 0;
                for (auto& c : csr) {
                    c.tok_ptr.push_back((int32_t)c.ent_row.size());
                    n_tok += c.tok_ids.size();
                    n_ptr += c.tok_ptr.size();
                    n_row += c.ent_row.size();
                    n_w += c.ent_w.size();
                }
                const size_t n_int = n_tok + n_ptr + n_row;
                const size_t n_floats = n_int + n_w;
                if (n_floats > 0) {
                    float* meta_dev = alloc_f32((int)n_floats);
                    scatter_host.assign(n_floats, 0.0f);
                    int32_t* hi = reinterpret_cast<int32_t*>(scatter_host.data());
                    float* hw = scatter_host.data() + n_int;
                    size_t cur = 0, ow = 0;
                    std::vector<size_t> off_tok(groups.size()), off_ptr(groups.size()),
                        off_row(groups.size()), off_w(groups.size());
                    for (size_t gi = 0; gi < groups.size(); ++gi) {
                        Csr& c = csr[gi];
                        off_tok[gi] = cur;
                        std::copy(c.tok_ids.begin(), c.tok_ids.end(), hi + cur);
                        cur += c.tok_ids.size();
                        off_ptr[gi] = cur;
                        std::copy(c.tok_ptr.begin(), c.tok_ptr.end(), hi + cur);
                        cur += c.tok_ptr.size();
                        off_row[gi] = cur;
                        std::copy(c.ent_row.begin(), c.ent_row.end(), hi + cur);
                        cur += c.ent_row.size();
                        off_w[gi] = ow;
                        std::copy(c.ent_w.begin(), c.ent_w.end(), hw + ow);
                        ow += c.ent_w.size();
                    }
                    const size_t bytes = n_floats * 4;
                    bool copied = false;
                    if (bytes <= (32ull << 20)) {
                        const int slot = scatter_slot_++ & (kScatterPinSlots - 1);
                        if (scatter_ev_used_[slot]) {
                            cuda_ok(cudaEventSynchronize(scatter_ev_[slot]),
                                    "moe scatter pin slot wait");
                            scatter_ev_used_[slot] = false;
                        }
                        if (scatter_pin_bytes_[slot] < bytes) {
                            if (scatter_pin_[slot]) {
                                cudaFreeHost(scatter_pin_[slot]);
                                scatter_pin_[slot] = nullptr;
                                scatter_pin_bytes_[slot] = 0;
                            }
                            void* sp = nullptr;
                            if (cudaHostAlloc(&sp, bytes, cudaHostAllocDefault) == cudaSuccess) {
                                scatter_pin_[slot] = sp;
                                scatter_pin_bytes_[slot] = bytes;
                            } else {
                                (void)cudaGetLastError();
                            }
                        }
                        if (scatter_pin_[slot] && scatter_pin_bytes_[slot] >= bytes) {
                            std::memcpy(scatter_pin_[slot], scatter_host.data(), bytes);
                            cuda_ok(cudaMemcpyAsync(meta_dev, scatter_pin_[slot], bytes,
                                                    cudaMemcpyHostToDevice, 0),
                                    "moe scatter metadata h2d");
                            copied = true;
                            active_scatter_slot = slot;
                        }
                    }
                    if (!copied)
                        cuda_ok(cudaMemcpy(meta_dev, scatter_host.data(), bytes,
                                           cudaMemcpyHostToDevice),
                                "moe scatter metadata h2d sync");
                    const int32_t* di = reinterpret_cast<const int32_t*>(meta_dev);
                    const float* dw = reinterpret_cast<const float*>(di + n_int);
                    for (size_t gi = 0; gi < groups.size(); ++gi) {
                        auto& gs = group_scatter[gi];
                        gs.tok_ids = di + off_tok[gi];
                        gs.tok_ptr = di + off_ptr[gi];
                        gs.ent_row = di + off_row[gi];
                        gs.ent_w = dw + off_w[gi];
                        gs.ntok = (int)csr[gi].tok_ids.size();
                    }
                }
                cuda::moe_init_shared_output(sdown, sg, out_batch, m, H, 0);
            }
            auto issue_stage_copies = [&](const FusedGroup& grp, int buf) -> bool {
                bool any = false;
                for (size_t gi = 0; gi < grp.entries.size(); ++gi) {
                    const int e = grp.entries[gi].e;
                    const uint8_t* p = exp_ptr[(size_t)e];
                    if (p && !is_host_ptr(p)) continue;
                    if (!any) {
                        if (gguf_stage_done_valid_[buf] && gguf_stage_ev_[2 + buf]) {
                            cuda_ok(cudaStreamWaitEvent(aux_stream_, gguf_stage_ev_[2 + buf], 0),
                                    "gguf stage aux wait done");
                            gguf_stage_done_valid_[buf] = false;
                        }
                        any = true;
                    }
                    if (!p) {
                        read_expert_host(layer_idx, e, exp_stage_buf_);
                        cuda_ok(cudaMemcpy(stage[buf] + gi * (size_t)exp_record_size_,
                                           exp_stage_buf_, rec_l, cudaMemcpyHostToDevice),
                                "gguf stage missing expert h2d");
                        continue;
                    }
                    if (!exp_stage_pinned_ && !ram_pinned_) {
                        cuda_ok(cudaMemcpy(stage[buf] + gi * (size_t)exp_record_size_, p, rec_l,
                                           cudaMemcpyHostToDevice),
                                "gguf stage expert h2d sync");
                        continue;
                    }
                    cuda_ok(cudaMemcpyAsync(stage[buf] + gi * (size_t)exp_record_size_, p, rec_l,
                                            cudaMemcpyHostToDevice, aux_stream_),
                            "gguf stage expert h2d");
                }
                if (any && gguf_stage_ev_[buf]) {
                    cuda_ok(cudaEventRecord(gguf_stage_ev_[buf], aux_stream_),
                            "gguf stage ready ev");
                }
                return any;
            };
            std::vector<cuda::F16GemmTask> tasks;
            tasks.reserve((size_t)gmax * 2 + 2);
            bool stage_ready[2] = {false, false};
            if (!groups.empty()) stage_ready[0] = issue_stage_copies(groups[0], 0);
            for (size_t g = 0; g < groups.size(); ++g) {
                const FusedGroup& grp = groups[g];
                const int ne = (int)grp.entries.size();
                const int buf = (int)(g & 1);
                if (stage_ready[buf]) {
                    cuda_ok(cudaStreamWaitEvent(0, gguf_stage_ev_[buf], 0),
                            "gguf stage compute wait");
                    stage_ready[buf] = false;
                }
                const int rows = grp.rows;
                std::vector<const uint8_t*> bases((size_t)ne);
                for (int gi = 0; gi < ne; ++gi) {
                    const int e = grp.entries[(size_t)gi].e;
                    const uint8_t* p = exp_ptr[(size_t)e];
                    bases[(size_t)gi] =
                        (p && !is_host_ptr(p)) ? p
                                               : stage[buf] + (size_t)gi * (size_t)exp_record_size_;
                }
                if (!use_fused_quant) {
                    std::vector<cuda::GgmlDequantMat> gu_mats, dn_mats;
                    gu_mats.reserve((size_t)2 * ne);
                    dn_mats.reserve((size_t)ne);
                    for (int gi = 0; gi < ne; ++gi) {
                        const uint8_t* base = bases[(size_t)gi];
                        uint16_t* wslot = Wbuf + (size_t)gi * (3 * whi_g);
                        if (el.gate_type == el.up_type) {
                            gu_mats.push_back({base + el.gate_off, wslot});
                            gu_mats.push_back({base + el.up_off, wslot + whi_g});
                        } else {
                            cuda::ggml_dequant_to_f16(base + el.gate_off, el.gate_type, (int)whi_g,
                                                      wslot, 0);
                            cuda::ggml_dequant_to_f16(base + el.up_off, el.up_type, (int)whi_g,
                                                      wslot + whi_g, 0);
                        }
                        dn_mats.push_back({base + el.down_off, wslot + 2 * whi_g});
                    }
                    if (!gu_mats.empty() &&
                        !cuda::ggml_dequant_multi_to_f16(gu_mats.data(), (int)gu_mats.size(),
                                                        el.gate_type, (int)whi_g, 0)) {
                        for (size_t qi = 0; qi < gu_mats.size(); ++qi)
                            cuda::ggml_dequant_to_f16(gu_mats[qi].src, el.gate_type, (int)whi_g,
                                                      reinterpret_cast<uint16_t*>(gu_mats[qi].dst), 0);
                    }
                    if (!dn_mats.empty() &&
                        !cuda::ggml_dequant_multi_to_f16(dn_mats.data(), (int)dn_mats.size(),
                                                        el.down_type, (int)whi_g, 0)) {
                        for (size_t qi = 0; qi < dn_mats.size(); ++qi)
                            cuda::ggml_dequant_to_f16(dn_mats[qi].src, el.down_type, (int)whi_g,
                                                      reinterpret_cast<uint16_t*>(dn_mats[qi].dst), 0);
                    }
                    if (gguf_stage_ev_[2 + buf]) {
                        cuda_ok(cudaEventRecord(gguf_stage_ev_[2 + buf], 0),
                                "gguf stage done ev");
                        gguf_stage_done_valid_[buf] = true;
                    }
                }
                if (g + 1 < groups.size())
                    stage_ready[buf ^ 1] = issue_stage_copies(groups[g + 1], buf ^ 1);
                {
                    cuda::GatherGroup gg{};
                    gg.ne = std::min(ne, 10);
                    for (int gi = 0; gi < gg.ne; ++gi) {
                        const auto& en = grp.entries[(size_t)gi];
                        gg.e[gi] = {en.row_start, en.local, en.rows};
                    }
                    if (gg.ne != ne)
                        throw std::runtime_error("gather group exceeds task capacity");
                    cuda::gather_group_f32_to_f16(x_batch, H, tid_dev, Abuf, gg, 0);
                }
                if (use_fused_quant) {
                    std::vector<cuda::F16QuantGemmTask> gu, gu_alt, dn;
                    gu.reserve((size_t)gmax * 2 + 2);
                    gu_alt.reserve((size_t)gmax + 2);
                    dn.reserve((size_t)gmax + 2);
                    const bool same_gu = (el.gate_type == el.up_type);
                    const int n_tiles_g = (I + 63) / 64;
                    const int n_tiles_d = (H + 63) / 64;
                    // Per-task tile height: a 256-row tile pays the fixed weight-dequant cost once
                    // for twice the rows, so it wins whenever the 128-row padded row count is even
                    // (or large enough that the extra padding is smaller than a second dequant).
                    auto pick_bm = [](int c) -> int {
                        const int n128 = (c + 127) / 128;
                        const int n256 = (c + 255) / 256;
                        constexpr int kDequantCostRows = 48;
                        return n256 * (256 + kDequantCostRows) < n128 * (128 + kDequantCostRows)
                                   ? 256
                                   : 128;
                    };
                    // Mixed BM128/256 tasks run in one kernel launch with the larger tiles first
                    // (longest-processing-time order) so both tile sizes share full waves.
                    auto finalize_list = [](std::vector<cuda::F16QuantGemmTask>& v) -> int {
                        std::stable_sort(v.begin(), v.end(),
                                         [](const cuda::F16QuantGemmTask& a,
                                            const cuda::F16QuantGemmTask& b) {
                                             const bool a256 = a.m_tiles * 128 < a.m;
                                             const bool b256 = b.m_tiles * 128 < b.m;
                                             return a256 > b256;
                                         });
                        int blocks = 0;
                        for (auto& t : v) {
                            t.block_start = blocks;
                            blocks += t.m_tiles * ((t.n + 63) / 64);
                        }
                        return blocks;
                    };
                    for (int gi = 0; gi < ne; ++gi) {
                        const auto& en = grp.entries[(size_t)gi];
                        const int c = en.rows;
                        const int r_off = en.local;
                        const int bm = pick_bm(c);
                        const int m_tiles = (c + bm - 1) / bm;
                        const uint8_t* base = bases[(size_t)gi];
                        cuda::F16QuantGemmTask gt{};
                        gt.a = Abuf + (size_t)r_off * H;
                        gt.b = base + el.gate_off;
                        gt.y = Gout + (size_t)r_off * I;
                        gt.m = c;
                        gt.n = I;
                        gt.k = H;
                        gt.m_tiles = m_tiles;
                        gt.n_tiles = n_tiles_g;
                        gu.push_back(gt);
                        gt.b = base + el.up_off;
                        gt.y = Uout + (size_t)r_off * I;
                        if (same_gu)
                            gu.push_back(gt);
                        else
                            gu_alt.push_back(gt);
                    }
                    const int gu_blocks = finalize_list(gu);
                    const int alt_blocks = finalize_list(gu_alt);
                    if (!gu.empty())
                        launch_quant_tasks(gu, gu_blocks, el.gate_type);
                    if (!gu_alt.empty())
                        launch_quant_tasks(gu_alt, alt_blocks, el.up_type);
                    cuda::silu_mul_f32_to_f16(Gout, Uout, Abuf, (int64_t)rows * I, 0);
                    for (int gi = 0; gi < ne; ++gi) {
                        const auto& en = grp.entries[(size_t)gi];
                        const int c = en.rows;
                        const int r_off = en.local;
                        const int bm = pick_bm(c);
                        const int m_tiles = (c + bm - 1) / bm;
                        const uint8_t* base = bases[(size_t)gi];
                        cuda::F16QuantGemmTask dt{};
                        dt.a = Abuf + (size_t)r_off * I;
                        dt.b = base + el.down_off;
                        dt.y = (streaming_finalize ? dy_grp : dy_all_g) +
                               (size_t)(streaming_finalize ? r_off : en.row_start) * H;
                        dt.m = c;
                        dt.n = H;
                        dt.k = I;
                        dt.m_tiles = m_tiles;
                        dt.n_tiles = n_tiles_d;
                        dn.push_back(dt);
                    }
                    const int dn_blocks = finalize_list(dn);
                    if (!dn.empty())
                        launch_quant_tasks(dn, dn_blocks, el.down_type);
                    if (gguf_stage_ev_[2 + buf]) {
                        cuda_ok(cudaEventRecord(gguf_stage_ev_[2 + buf], 0),
                                "gguf stage done ev");
                        gguf_stage_done_valid_[buf] = true;
                    }
                    if (streaming_finalize) {
                        const auto& gs = group_scatter[g];
                        if (gs.ntok > 0)
                            cuda::moe_scatter_add_group(dy_grp, gs.tok_ids, gs.tok_ptr, gs.ent_row,
                                                        gs.ent_w, out_batch, H, gs.ntok, 0);
                    }
                } else {
                    tasks.clear();
                    int blocks = 0;
                    const int n_tiles_g = (I + 127) / 128;
                    for (int gi = 0; gi < ne; ++gi) {
                        const auto& en = grp.entries[(size_t)gi];
                        const int c = en.rows;
                        const int r_off = en.local;
                        const int m_tiles = (c + 63) / 64;
                        uint16_t* wslot = Wbuf + (size_t)gi * (3 * whi_g);
                        cuda::F16GemmTask gt{};
                        gt.a = Abuf + (size_t)r_off * H;
                        gt.b = wslot;
                        gt.y = Gout + (size_t)r_off * I;
                        gt.m = c;
                        gt.n = I;
                        gt.k = H;
                        gt.m_tiles = m_tiles;
                        gt.n_tiles = n_tiles_g;
                        gt.block_start = blocks;
                        tasks.push_back(gt);
                        blocks += m_tiles * n_tiles_g;
                        gt.b = wslot + whi_g;
                        gt.y = Uout + (size_t)r_off * I;
                        gt.block_start = blocks;
                        tasks.push_back(gt);
                        blocks += m_tiles * n_tiles_g;
                    }
                    launch_tasks(tasks, blocks);
                    cuda::silu_mul_f32_to_f16(Gout, Uout, Abuf, (int64_t)rows * I, 0);
                    tasks.clear();
                    blocks = 0;
                    const int n_tiles_d = (H + 127) / 128;
                    for (int gi = 0; gi < ne; ++gi) {
                        const auto& en = grp.entries[(size_t)gi];
                        const int c = en.rows;
                        const int r_off = en.local;
                        const int m_tiles = (c + 63) / 64;
                        uint16_t* wslot = Wbuf + (size_t)gi * (3 * whi_g);
                        cuda::F16GemmTask dt{};
                        dt.a = Abuf + (size_t)r_off * I;
                        dt.b = wslot + 2 * whi_g;
                        dt.y = dy_all_g + (size_t)en.row_start * H;
                        dt.m = c;
                        dt.n = H;
                        dt.k = I;
                        dt.m_tiles = m_tiles;
                        dt.n_tiles = n_tiles_d;
                        dt.block_start = blocks;
                        tasks.push_back(dt);
                        blocks += m_tiles * n_tiles_d;
                    }
                    launch_tasks(tasks, blocks);
                }
            }
            if (active_scatter_slot >= 0) {
                const int slot = active_scatter_slot;
                if (!scatter_ev_[slot]) {
                    cuda_ok(cudaEventCreateWithFlags(&scatter_ev_[slot], cudaEventDisableTiming),
                            "moe scatter pin event");
                }
                cuda_ok(cudaEventRecord(scatter_ev_[slot], 0), "moe scatter pin event record");
                scatter_ev_used_[slot] = true;
            }
            for (int e : fallback_experts) run_fallback_expert(e);
        } else {
            for (int e = 0; e < E; ++e) {
                if (cnt[(size_t)e] == 0) continue;
                run_fallback_expert(e);
            }
        }
        if (streaming_finalize) {
            if (streams_apply && post_apply)
                cuda::moe_apply_streams(out_batch, streams_apply, post_apply, m, H, H_, 0);
        } else if (streams_apply && post_apply) {
            cuda::moe_weighted_finalize_apply(dy_all_g, false, sel_assign_dev, rw_dev, sdown, sg,
                                              nullptr, streams_apply, post_apply, m, H, K, H_, 0);
        } else {
            cuda::moe_weighted_finalize_chunk(dy_all_g, sel_assign_dev, rw_dev, sdown, sg,
                                              out_batch, m, H, K, 0);
        }
        if (hot_copy_thread.joinable()) hot_copy_thread.join();
        double p_t3g = pnow();
        if (mprof) {
            std::fprintf(stderr,
                         "moepf_gguf[layer %d m=%d]: route=%.4f load=%.4f compute=%.4f total=%.4f\n",
                         layer_idx, m, p_route, p_load, p_t3g - p_t2, p_t3g - p_t0);
            std::fflush(stderr);
        }
        p_load += exp_load_s_ - load0;
        return;
    }
    if (prefill_ram_fill_ && prefill_defer_fill_ && layer_idx > 0 &&
        !prefill_admit_done_.empty() &&
        layer_idx < W_.cfg.num_hidden_layers &&
        !prefill_admit_done_[(size_t)layer_idx]) {
        select_prefill_admit(layer_idx);
        if (exp_prefetch_ready_buf_ && exp_prefetch_ready_layer_ == layer_idx && ram_pinned_)
            hot_copy_thread = std::thread([this, layer_idx]() {
                fill_hot_ram_from_prefetch(layer_idx, false);
            });
    }

    std::vector<int16_t> slot_all((size_t)total_assign);
    for (int e = 0; e < E; ++e) {
        if (cnt[(size_t)e] == 0) continue;
        const int16_t s = (int16_t)slot_e[(size_t)e];
        for (int r = off[(size_t)e]; r < off[(size_t)e + 1]; ++r) slot_all[(size_t)r] = s;
    }
    struct WaveInfo { int base, rows, gu_off, gu_cnt, dn_off, dn_cnt; };
    std::vector<WaveInfo> waves;
    std::vector<cuda::MoePrehTask> gu_all, dn_all;
    gu_all.reserve((size_t)4 * (E + total_assign / 64 + 2));
    dn_all.reserve((size_t)16 * (E + total_assign / 64 + 2));
    int max_wave = 0;
    bool full_wave_built = false;
    {
        constexpr int kTaskM = 64;
        constexpr int kChunksPerWave = 40;   // gate/up: 4*40=160 blocks = 2 full 80-block waves
        constexpr int kSliceRows = kChunksPerWave * kTaskM;
        auto build_wave = [&](int base, int rows, int e0, int e1) {
            WaveInfo wi{};
            wi.base = base; wi.rows = rows;
            wi.gu_off = (int)gu_all.size();
            wi.dn_off = (int)dn_all.size();
            for (int ee = e0; ee < e1; ++ee) {
                if (cnt[(size_t)ee] == 0) continue;
                const int r0 = std::max(off[(size_t)ee], base);
                const int r1 = std::min(off[(size_t)ee + 1], base + rows);
                if (r0 >= r1) continue;
                const int16_t slot = (int16_t)slot_e[(size_t)ee];
                for (int r = r0; r < r1; r += kTaskM) {
                    const int16_t rc = (int16_t)std::min(kTaskM, r1 - r);
                    const int32_t a0 = (int32_t)(r - base);
                    for (int nb = 0; nb < I / 128; ++nb)
                        gu_all.push_back({a0, r, rc, (int16_t)nb, (int32_t)slot});
                    for (int nb = 0; nb < H / 128; ++nb)
                        dn_all.push_back({a0, r, rc, (int16_t)nb, (int32_t)slot});
                }
            }
            wi.gu_cnt = (int)gu_all.size() - wi.gu_off;
            wi.dn_cnt = (int)dn_all.size() - wi.dn_off;
            if (wi.gu_cnt > 0) {
                waves.push_back(wi);
                max_wave = std::max(max_wave, rows);
            }
        };
        if (grouped_full) {
            build_wave(0, total_assign, 0, E);
            full_wave_built = !waves.empty();
        }
        int e = 0;
        while (!grouped_full && e < E) {
            while (e < E && cnt[(size_t)e] == 0) ++e;
            if (e >= E) break;
            const int e0 = e;
            if (cnt[(size_t)e] > kSliceRows) {
                const int total = cnt[(size_t)e];
                for (int sub = 0; sub < total; sub += kSliceRows) {
                    const int rows = std::min(kSliceRows, total - sub);
                    build_wave(off[(size_t)e] + sub, rows, e, e + 1);
                }
                ++e;
                continue;
            }
            int chunks = 0;
            int e1 = e;
            while (e1 < E) {
                if (cnt[(size_t)e1] == 0) { ++e1; continue; }
                const int cch = (cnt[(size_t)e1] + kTaskM - 1) / kTaskM;
                if (chunks > 0 && chunks + cch > kChunksPerWave) break;
                chunks += cch;
                ++e1;
            }
            build_wave(off[(size_t)e0], off[(size_t)e1] - off[(size_t)e0], e0, e1);
            e = e1;
        }
    }
    // Copy routing metadata + all task lists to device using a persistent pinned staging buffer.
    const size_t slot_bytes = (size_t)total_assign * sizeof(int16_t);
    const size_t gu_bytes = gu_all.size() * sizeof(cuda::MoePrehTask);
    const size_t dn_bytes = dn_all.size() * sizeof(cuda::MoePrehTask);
    const size_t pin_need = slot_bytes + gu_bytes + dn_bytes;
    if (!moe_preh_pin_ || moe_preh_pin_bytes_ < pin_need) {
        if (moe_preh_pin_) cudaFreeHost(moe_preh_pin_);
        moe_preh_pin_ = nullptr;
        moe_preh_pin_bytes_ = 0;
        size_t cap = std::max<size_t>(pin_need, 512ull * 1024ull);
        cuda_ok(cudaHostAlloc(&moe_preh_pin_, cap, cudaHostAllocDefault), "moe preh pinned staging");
        moe_preh_pin_bytes_ = cap;
    }
    uint8_t* pin_b = reinterpret_cast<uint8_t*>(moe_preh_pin_);
    int16_t* pin_slot = reinterpret_cast<int16_t*>(pin_b);
    cuda::MoePrehTask* pin_gu = reinterpret_cast<cuda::MoePrehTask*>(pin_b + slot_bytes);
    cuda::MoePrehTask* pin_dn = reinterpret_cast<cuda::MoePrehTask*>(pin_b + slot_bytes + gu_bytes);
    std::memcpy(pin_slot, slot_all.data(), slot_bytes);
    if (gu_bytes) std::memcpy(pin_gu, gu_all.data(), gu_bytes);
    if (dn_bytes) std::memcpy(pin_dn, dn_all.data(), dn_bytes);
    int16_t* slot_dev = reinterpret_cast<int16_t*>(alloc_f32((int)((slot_bytes + 3) / 4)));
    cuda::MoePrehTask* gu_dev = reinterpret_cast<cuda::MoePrehTask*>(
        alloc_f32((int)((gu_bytes + 3) / 4)));
    cuda::MoePrehTask* dn_dev = reinterpret_cast<cuda::MoePrehTask*>(
        alloc_f32((int)((dn_bytes + 3) / 4)));
    cuda_ok(cudaMemcpyAsync(slot_dev, pin_slot, slot_bytes, cudaMemcpyHostToDevice, 0),
            "moe slot map h2d");
    if (gu_bytes)
        cuda_ok(cudaMemcpyAsync(gu_dev, pin_gu, gu_bytes, cudaMemcpyHostToDevice, 0),
                "moe gu tasks h2d");
    if (dn_bytes)
        cuda_ok(cudaMemcpyAsync(dn_dev, pin_dn, dn_bytes, cudaMemcpyHostToDevice, 0),
                "moe dn tasks h2d");

    const size_t a_halves = (size_t)std::max(max_wave, 1) * (size_t)H;
    const int a_floats = (int)((a_halves + 1) / 2);
    float* a_gate = alloc_f32(a_floats);
    after_a_gate_mark = (int)arena_used_;
    float* a_up = alloc_f32(a_floats);
    double w_pre=0, w_gu=0, w_silu=0, w_pred=0, w_dn=0;
    auto wnow = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    for (const auto& w : waves) {
        const int base = w.base, rows = w.rows;
        double wt0 = mprof ? wnow() : 0;
        if (grouped_full && full_wave_built) {
            cuda::moe_preh_precompute_dual_grouped(
                x_batch, D_, sel_assign_dev, slot_dev, exp_cache_dev_, rec_bytes,
                L.gate_suh, L.up_suh, reinterpret_cast<void*>(a_gate),
                reinterpret_cast<void*>(a_up), m, H, K, 0);
        } else {
            cuda::moe_preh_precompute_dual(x_batch, D_, token_ids_dev + base,
                                           exp_cache_dev_, rec_bytes, L.gate_suh, L.up_suh,
                                           slot_dev + base, reinterpret_cast<void*>(a_gate),
                                           reinterpret_cast<void*>(a_up), rows, H, 0);
        }
        if (mprof) { cudaStreamSynchronize(0); double x = wnow(); w_pre += x - wt0; wt0 = x; }
        cuda::moe_preh_gemm_tasks_dual(gu_dev + w.gu_off, w.gu_cnt, 4, H, I,
                                       L.gate_trellis, L.gate_svh, L.up_trellis, L.up_svh,
                                       a_gate, a_up, exp_cache_dev_, rec_bytes, gate_rows,
                                       up_rows, true, true, 0);
        if (mprof) { cudaStreamSynchronize(0); double x = wnow(); w_gu += x - wt0; wt0 = x; }
        cuda::moe_preh_precompute_down_silu_half(
            gate_rows, up_rows, I, base, exp_cache_dev_, rec_bytes, L.down_suh,
            slot_dev + base, reinterpret_cast<void*>(a_gate), rows, I, 0);
        if (mprof) { cudaStreamSynchronize(0); double x = wnow(); w_silu += x - wt0; wt0 = x; }
        if (grouped_full && full_wave_built) {
            // A_up is consumed by the gate/up GEMM above; reuse its arena space for dy_half.
            arena_used_ = (size_t)after_a_gate_mark;
            dy_half = alloc_f32((size_t)total_assign * H / 2);
        }
        if (kv_q8_) {
            cuda::moe_preh_gemm_tasks(dn_dev + w.dn_off, w.dn_cnt, 4, I, H,
                                      exp_cache_dev_, rec_bytes, L.down_trellis, L.down_svh,
                                      a_gate, dy_half, true, true, 0);
        } else {
            cuda::moe_preh_gemm_tasks(dn_dev + w.dn_off, w.dn_cnt, 4, I, H,
                                      exp_cache_dev_, rec_bytes, L.down_trellis, L.down_svh,
                                      a_gate, dy_all, false, false, 0);
        }
        if (mprof) { cudaStreamSynchronize(0); w_dn += wnow() - wt0; }
    }

    if (mprof) cuda_ok(cudaStreamSynchronize(0), "moepf detail sync");
    double p_t3 = pnow();
    if (streams_apply && post_apply) {
        cuda::moe_weighted_finalize_apply(kv_q8_ ? dy_half : (void*)dy_all, kv_q8_,
                                          sel_assign_dev, rw_dev, sdown, sg,
                                          streams_apply ? nullptr : out_batch, streams_apply,
                                          post_apply, m, H, K, H_, 0);
    } else if (kv_q8_) {
        cuda::moe_weighted_finalize_chunk_half(dy_half, sel_assign_dev, rw_dev, sdown, sg,
                                               out_batch, m, H, K, 0);
    } else {
        cuda::moe_weighted_finalize_chunk(dy_all, sel_assign_dev, rw_dev, sdown, sg, out_batch, m,
                                          H, K, 0);
    }
    if (mprof) {
        cuda_ok(cudaStreamSynchronize(0), "moepf detail sync2");
        double p_t4 = pnow();
        p_shared = p_t4 - p_t3;
        if (hot_copy_thread.joinable()) hot_copy_thread.join();
        std::fprintf(stderr, "moepf_det[layer %d m=%d]: route=%.4f load=%.4f pre=%.4f gu=%.4f silu=%.4f pred=%.4f dn=%.4f fin=%.4f total=%.4f tasks=%zu waves=%zu\n",
                     layer_idx, m, p_route, p_load, w_pre, w_gu, w_silu, w_pred, w_dn, p_shared, p_t4 - p_t0, gu_all.size(), waves.size());
        std::fflush(stderr);
    } else if (hot_copy_thread.joinable()) {
        hot_copy_thread.join();
    }
    p_load += exp_load_s_ - load0;
}

void GpuModel::forward_prefill(const std::vector<int64_t>& tokens,
                               const std::function<void(int64_t)>& on_progress) {
    const ModelConfig& cfg = W_.cfg;
    static const bool pprof = opts_.profile;
    const bool progress = opts_.profile;
    auto t_start_pf = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    auto pnow = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double tp_hc = 0, tp_gdn = 0, tp_qsa = 0, tp_moe = 0, tp_apply = 0, tp_ple = 0, tp_embed = 0;
    double tp_prefwait = 0, tp_preload = 0, tp_kvwb = 0, tp_kvd2h = 0, tp_kvapp = 0;
    double tp_emball = 0;
    auto psync = [&]() { if (pprof) cudaStreamSynchronize(0); };
    if (tokens.empty()) return;
    in_prefill_ = true;
    if (cache_len_ + (int64_t)tokens.size() > max_context_tokens_)
        throw std::runtime_error("GpuModel max_context_tokens exceeded");
    constexpr int kSub = 256;          // intra-layer token tile
    constexpr int kSuperShort = 8192;  // short-path stream tile (VRAM-resident KV chunks)
    const size_t total_new = tokens.size();
    const bool prefill_start_empty = (cache_len_ == 0);
    const size_t total_experts_all0 =
        (size_t)cfg.num_hidden_layers * (size_t)cfg.num_experts;
    const bool refresh_prompt_cache =
        prefill_start_empty && W_.is_gguf && tokens.size() >= (size_t)cfg.num_experts &&
        ((size_t)exp_slots_ + (size_t)ram_slots_ < total_experts_all0);
    prefill_track_counts_ = prefill_start_empty;
    if (refresh_prompt_cache) {
        if (prefill_counts_.size() < total_experts_all0)
            prefill_counts_.assign(total_experts_all0, 0u);
        std::fill(prefill_counts_.begin(), prefill_counts_.end(), 0u);
    }
    prefill_defer_fill_ = false;
    // Once the pinned RAM expert cache has been filled (e.g. by startup warmup), keep its
    // hot set stable across prompts instead of re-admitting and evicting records each prefill.
    const bool ram_cache_has_free = ram_slots_ <= 0 || !ram_cache_primed_;
    if (prefill_start_empty && !prefill_admit_.empty() && ram_cache_has_free) {
        std::fill(prefill_admit_.begin(), prefill_admit_.end(), (uint8_t)0);
        std::fill(prefill_counts_.begin(), prefill_counts_.end(), 0u);
        std::fill(prefill_admit_done_.begin(), prefill_admit_done_.end(), (uint8_t)0);
        prefill_admit_n_ = 0;
    }
    // Worst-case dense projection scratch allocated by dense_gemv_rows' TC conversion path for
    // the attention phase (GDN/QSA projections) and the MoE phase (gate/shared expert).
    size_t attn_proj_we = 0, attn_proj_nin = 0, moe_proj_we = 0, moe_proj_nin = 0;
    size_t qsa_out_we = 0, qsa_out_nin = 0, gdn_cache_floats = 0;
    size_t shared_cache_floats = 0;
    auto note_proj = [&](const LinearWeight& lw, size_t& we, size_t& nin) {
        if (!lw.valid() || !lw.is_ggml()) return;
        const size_t w = (size_t)lw.n_out * (size_t)lw.n_in;
        if (w > we) { we = w; nin = (size_t)lw.n_in; }
    };
    for (int l = 0; l < W_.cfg.num_hidden_layers; ++l) {
        const LayerWeights& lw = W_.layers[(size_t)l];
        if (!lw.is_full) {
            note_proj(lw.gdn.in_qkv, attn_proj_we, attn_proj_nin);
            note_proj(lw.gdn.in_z, attn_proj_we, attn_proj_nin);
            note_proj(lw.gdn.out_proj, attn_proj_we, attn_proj_nin);
            // Multi-subtile GDN reuses the dequantized in_qkv weights across 1024-token tiles.
            if (lw.gdn.in_qkv.is_ggml() && (lw.gdn.in_qkv.n_in % 64) == 0 &&
                (lw.gdn.in_qkv.n_out % 2) == 0) {
                const size_t wf =
                    ((size_t)lw.gdn.in_qkv.n_out * (size_t)lw.gdn.in_qkv.n_in + 1) / 2;
                if (wf > gdn_cache_floats) gdn_cache_floats = wf;
            }
        } else {
            note_proj(lw.qsa.q_proj, attn_proj_we, attn_proj_nin);
            note_proj(lw.qsa.k_proj, attn_proj_we, attn_proj_nin);
            note_proj(lw.qsa.v_proj, attn_proj_we, attn_proj_nin);
            note_proj(lw.qsa.o_proj, attn_proj_we, attn_proj_nin);
            note_proj(lw.qsa.o_proj, qsa_out_we, qsa_out_nin);
            note_proj(lw.qsa.index_qk, attn_proj_we, attn_proj_nin);
        }
        note_proj(lw.moe.shared.gate, moe_proj_we, moe_proj_nin);
        note_proj(lw.moe.shared.up, moe_proj_we, moe_proj_nin);
        note_proj(lw.moe.shared.down, moe_proj_we, moe_proj_nin);
        {
            const LinearWeight* sws[3] = {&lw.moe.shared.gate, &lw.moe.shared.up,
                                          &lw.moe.shared.down};
            size_t sum = 0;
            bool ok = true;
            for (const LinearWeight* w : sws) {
                if (!w->valid() || !w->is_ggml() || (w->n_in % 64) != 0 ||
                    (w->n_out % 2) != 0) {
                    ok = false;
                    break;
                }
                sum += ((size_t)w->n_out * (size_t)w->n_in + 1) / 2;
            }
            if (ok && sum > shared_cache_floats) shared_cache_floats = sum;
        }
    }
    const bool gguf_attn_layout = W_.is_gguf;
    const size_t gdn_channels = [&]() {
        const ModelConfig& c = W_.cfg;
        return 2u * (size_t)c.linear_num_key_heads * (size_t)c.linear_key_head_dim +
               (size_t)c.linear_num_value_heads * (size_t)c.linear_value_head_dim;
    }();
    const size_t gdn_zn = (size_t)cfg.linear_num_value_heads * (size_t)cfg.linear_value_head_dim;
    const size_t gdn_lin_floats = 2 * gdn_channels + gdn_zn;
    const size_t qsa_qdim = (size_t)cfg.num_attention_heads * (size_t)cfg.head_dim;
    const size_t qsa_kvdim = (size_t)cfg.num_key_value_heads * (size_t)cfg.head_dim;
    const size_t qsa_per_token_floats =
        ((size_t)cfg.indexer_n_heads + 1u) * (size_t)cfg.indexer_head_dim +
        (size_t)cfg.num_attention_heads * 2u * (size_t)cfg.head_dim + 2u * qsa_kvdim + qsa_qdim +
        2060u + (size_t)cfg.indexer_n_heads * (size_t)cfg.indexer_head_dim + qsa_qdim + qsa_qdim +
        qsa_kvdim;
    // Fixed peak of one PLE sub-tile (kSub tokens) including its dense projection scratch.
    size_t ple_sub_peak_floats = 0;
    if (W_.has_ple) {
        const size_t pt = (size_t)kSub;
        const size_t hc = (size_t)H_ * (size_t)D_;
        auto ple_scratch = [&](const TensorRef& t) -> size_t {
            if (!t.valid || t.numel() == 0 || t.shape.size() < 2) return 0;
            const size_t n_out = (size_t)t.shape[0], n_in = (size_t)t.shape[1];
            if (pt < 16 || (n_in % 32) != 0 || (n_out % 2) != 0) return 0;
            return (t.numel() + pt * n_in + 1) / 2;
        };
        const size_t key_scr = ple_scratch(W_.ple.key_proj);
        const size_t val_scr = ple_scratch(W_.ple.value_proj);
        ple_sub_peak_floats =
            std::max({pt * hc + key_scr, pt * (5u * hc + (size_t)D_),
                      pt * (2u * hc + (size_t)D_) + val_scr});
    }
    // Whether every routed-expert layer can use the fused quantized GEMM + streaming finalize
    // path (no [m*K][H] routed-output buffer in the activation arena).
    const bool gguf_stream_moe =
        [&]() {
            if (W_.source.format != ModelSource::Format::Gguf || W_.cfg.num_experts <= 0)
                return false;
            const ModelConfig& c = W_.cfg;
            const size_t H = (size_t)c.hidden_size, I = (size_t)c.moe_intermediate_size;
            if ((H % 256) != 0 || (I % 256) != 0 || (I % 32) != 0 || (H % 32) != 0)
                return false;
            if ((int)W_.source.gguf_expert.size() != c.num_hidden_layers) return false;
            for (const auto& el : W_.source.gguf_expert)
                if (!cuda::quant_gemm_type_supported(el.gate_type) ||
                    !cuda::quant_gemm_type_supported(el.up_type) ||
                    !cuda::quant_gemm_type_supported(el.down_type))
                    return false;
            return true;
        }();
    auto prefill_stage_need = [&](size_t chunk_s, size_t& attn_out, size_t& moe_out) {
        const ModelConfig& c = W_.cfg;
        const size_t D = (size_t)c.hidden_size, I = (size_t)c.moe_intermediate_size;
        const size_t E = (size_t)c.num_experts, K = (size_t)c.num_experts_per_tok;
        const size_t tile = std::min<size_t>(chunk_s, 1024u);
        const size_t layer_base = chunk_s * (2u * D + (size_t)H_);
        if (gguf_attn_layout) {
            // GDN: qkv + z + shared scratch region (max of conv_out and dense F16 scratch).
            const size_t gdn_dense_scratch =
                attn_proj_we > 0 ? (attn_proj_we + tile * attn_proj_nin + 1u) / 2u : 0;
            const size_t gdn_extra = (2u * gdn_zn <= gdn_channels) ? 0u : 2u * gdn_zn;
            const size_t gdn_live =
                tile * (gdn_channels + gdn_zn + gdn_extra +
                        4u * (size_t)c.linear_num_value_heads + 32u);
            const size_t gdn_region = std::max(tile * gdn_channels, gdn_dense_scratch);
            const size_t gdn_cache = chunk_s > 1024u ? gdn_cache_floats : 0u;
            const size_t gdn_inner = gdn_live + gdn_cache + gdn_region;
            // QSA: per-sub-tile persistent buffers plus bounded selection / out-proj scratch.
            size_t qsa_live = tile * qsa_per_token_floats;
            const size_t attn_f = std::min<size_t>(tile, 128u) * (size_t)c.num_attention_heads * 2060u;
            const size_t qg_f =
                tile * (size_t)c.num_attention_heads * 2u * (size_t)c.head_dim;
            if (attn_f + attn_f / 2u > qg_f) qsa_live += attn_f + attn_f / 2u;
            const size_t qsa_out_scratch =
                qsa_out_we > 0 ? (qsa_out_we + tile * qsa_out_nin + 1u) / 2u : 0;
            const int cr = std::max(1, c.indexer_compress_ratio);
            const size_t nb_est = std::max<size_t>(
                1u, (size_t)(((int64_t)max_context_tokens_ + cr - 1) / cr));
            const size_t stride = (nb_est + 7u) & ~7ull;
            const size_t per_row =
                std::max<size_t>((size_t)c.indexer_block_topk + 256u + stride / 2u + 2048u + 4u,
                                 nb_est + 4u);
            size_t sel_rows = std::min<size_t>(tile, 256u);
            sel_rows = std::max<size_t>(
                1u, std::min<size_t>(sel_rows, (8u << 20) / std::max<size_t>(1u, per_row)));
            const size_t sel_floats = sel_rows * per_row;
            const size_t qsa_inner = qsa_live + std::max(sel_floats, qsa_out_scratch);
            attn_out = layer_base + chunk_s * (size_t)H_ + std::max(gdn_inner, qsa_inner);
            // MoE: routed shared-expert work runs in <=4096-token tiles; streaming finalize
            // removes the K*D routed-output buffer when the fused quant path is available.
            const size_t moe_tile = std::min<size_t>(chunk_s, 4096u);
            const size_t moe_kd = gguf_stream_moe ? 0u : K * D;
            moe_out = layer_base + chunk_s * (moe_kd + D + 4u * K + E) + moe_tile * 2u * I;
            if (moe_proj_we > 0) {
                const bool shared_cache = chunk_s > 4096u && shared_cache_floats > 0;
                moe_out += shared_cache ? (shared_cache_floats +
                                           (moe_tile * moe_proj_nin + 1u) / 2u)
                                        : (moe_proj_we + moe_tile * moe_proj_nin + 1u) / 2u;
            }
        } else {
            // GDN attention-phase scratch: per-token qkv/z/conv/core buffers for the 1024-token
            // sub-tile plus the larger F16 dense projection scratch added below for GGUF.
            const size_t gdn_tile_floats = tile * (gdn_lin_floats * 9u / 8u + 1024u);
            attn_out = layer_base * 2u + gdn_tile_floats;
            moe_out = layer_base + chunk_s * (K * D + D + 2u * I + E);
        }
    };
    auto prefill_temp_need = [&](size_t chunk_s) -> size_t {
        const ModelConfig& c = W_.cfg;
        size_t attn = 0, moe = 0;
        prefill_stage_need(chunk_s, attn, moe);
        if (gguf_attn_layout) {
            const size_t layer_base = chunk_s * (2u * (size_t)c.hidden_size + (size_t)H_);
            const size_t ple = W_.has_ple
                                   ? layer_base +
                                         chunk_s * (size_t)c.ple_embed_dim + ple_sub_peak_floats
                                   : 0u;
            // Bounded headroom for alignment/padding and the small scatter-metadata arena block.
            return std::max(std::max(attn, moe), ple) + (6u << 20);
        }
        const size_t ple = chunk_s * ((size_t)c.ple_embed_dim + 6148u) + (8u << 20);
        // Busy EXL3 MoE/wave scratch can peak above the analytic estimate; keep a larger margin.
        return std::max(std::max(attn, moe), ple) + (12u << 20);
    };
    if (mtp_spec_ && mtp_len_ != cache_len_)
        throw std::runtime_error("MTP state desynchronized in forward_prefill");
    if (!(cache_len_ + (int64_t)total_new > gpu_kv_cap_ ||
          (cache_len_ == 0 && total_new > (size_t)gpu_kv_cap_))) {
        // Short/mirror-resident prefill path needs the GPU KV mirror.
        if (total_new <= (size_t)gpu_kv_cap_) ensure_gpu_kv_mirror();
    }
    // I/O policy: buffered page-cache reads for short prompts (keeps the decode page-cache tier
    // warm), direct reads when a long streaming prefill would otherwise evict that tier.
    const bool cross_mirror = (cache_len_ + (int64_t)total_new > gpu_kv_cap_);
    const bool buffered_prefill = !cross_mirror;
    if (buffered_prefill) {
        close_odirect_fds();
    } else if (!using_odirect()) {
        open_odirect_fds();
    }
    const bool ple_pf = false;         // legacy page-fadvise prefetch
    const bool ple_raw_pf = true;      // io_uring raw-row prefetch overlaps PLE lookups with layer compute
    const bool will_long_ctx = cross_mirror;
    const bool prefetch_double_static = false;  // low-RAM default: one layer staging buffer
    const size_t total_experts_all =
        (size_t)cfg.num_hidden_layers * (size_t)cfg.num_experts;
    const bool cache_cant_cover_all =
        (size_t)exp_slots_ + (size_t)ram_slots_ < total_experts_all;
    const bool layer_prefetch = will_long_ctx && cfg.num_experts > 0 && exp_record_size_ > 0 &&
                                (!packed_experts_ || cache_cant_cover_all);
    const bool gguf_layer_prefetch =
        layer_prefetch && W_.source.format == ModelSource::Format::Gguf;
    if (layer_prefetch && !exp_prefetch_buf_) {
        const size_t pbytes = (size_t)cfg.num_experts * (size_t)exp_record_size_;
        void* pbuf = nullptr;
        if (cudaHostAlloc(&pbuf, pbytes, cudaHostAllocDefault) == cudaSuccess) {
            exp_prefetch_buf_ = reinterpret_cast<uint8_t*>(pbuf);
            exp_prefetch_pinned_ = true;
        } else {
            cudaGetLastError();
            if (posix_memalign(&pbuf, 4096, pbytes) != 0)
                throw std::runtime_error("expert prefetch buffer allocation failed");
            exp_prefetch_buf_ = reinterpret_cast<uint8_t*>(pbuf);
            exp_prefetch_pinned_ = false;
        }
        if (exp_prefetch_pinned_ && prefetch_double_static) {
            void* pbuf2 = nullptr;
            if (cudaHostAlloc(&pbuf2, pbytes, cudaHostAllocDefault) == cudaSuccess) {
                exp_prefetch_buf2_ = reinterpret_cast<uint8_t*>(pbuf2);
            } else {
                (void)cudaGetLastError();
            }
        }
        void* bbuf = nullptr;
        if (posix_memalign(&bbuf, 4096, (size_t)exp_record_size_ + 8192) != 0)
            throw std::runtime_error("expert prefetch bounce allocation failed");
        exp_prefetch_bounce_ = reinterpret_cast<uint8_t*>(bbuf);
        if (!exp_prefetch_buf_ev_)
            cuda_ok(cudaEventCreateWithFlags(&exp_prefetch_buf_ev_, cudaEventDisableTiming),
                    "create prefetch buffer event");
    }
    const bool prefetch_double = (exp_prefetch_buf2_ != nullptr);
    auto launch_prefetch = [&](int layer, cudaEvent_t wait_ev) {
        if (exp_prefetch_thread_.joinable()) {
            exp_prefetch_thread_.join();
            if (!exp_prefetch_error_.empty())
                throw std::runtime_error("expert prefetch failed: " + exp_prefetch_error_);
        }
        exp_prefetch_error_.clear();
        uint8_t* dst = exp_prefetch_buf_;
        if (prefetch_double && exp_prefetch_ready_buf_ == exp_prefetch_buf_)
            dst = exp_prefetch_buf2_;
        exp_prefetch_dst_buf_ = dst;
        exp_prefetch_target_ = layer;
        // Snapshot experts already resident in VRAM or the pinned RAM cache: their file pages
        // may have been dropped, so the prefetch thread skips them and the layer preload uses
        // the resident copy / pinned RAM directly.
        exp_prefetch_skip_layer_ = -1;
        if (W_.source.format == ModelSource::Format::Gguf &&
            layer >= 0 && layer < cfg.num_hidden_layers &&
            ((ram_pinned_ && ram_slots_ > 0) || exp_slots_ > 0)) {
            const int E = cfg.num_experts;
            exp_prefetch_skip_.assign((size_t)E, 0);
            for (int e = 0; e < E; ++e) {
                const int key = layer * E + e;
                const bool in_ram = key >= 0 && key < (int)ram_map_.size() &&
                                    ram_map_[(size_t)key] >= 0;
                const bool in_vram = key >= 0 && key < (int)exp_map_.size() &&
                                     exp_map_[(size_t)key] >= 0;
                if (in_ram || in_vram) exp_prefetch_skip_[(size_t)e] = 1;
            }
            exp_prefetch_skip_layer_ = layer;
        }
        exp_prefetch_thread_ = std::thread([this, layer, dst, wait_ev]() {
            try {
                if (wait_ev) (void)cudaEventSynchronize(wait_ev);
                prefetch_expert_layer_host(layer, dst);
            } catch (const std::exception& e) {
                exp_prefetch_error_ = e.what();
            } catch (...) {
                exp_prefetch_error_ = "unknown prefetch error";
            }
        });
    };
    auto wait_prefetch_for = [&](int layer) {
        if (exp_prefetch_thread_.joinable()) {
            exp_prefetch_thread_.join();
            if (!exp_prefetch_error_.empty())
                throw std::runtime_error("expert prefetch failed: " + exp_prefetch_error_);
            if (exp_prefetch_target_ != layer)
                throw std::runtime_error("expert prefetch target mismatch");
            exp_prefetch_ready_layer_ = layer;
            exp_prefetch_ready_buf_ = exp_prefetch_dst_buf_;
        } else {
            exp_prefetch_ready_layer_ = -1;
            exp_prefetch_ready_buf_ = nullptr;
        }
    };
    auto cleanup_prefetch = [&]() {
        if (exp_prefetch_thread_.joinable()) exp_prefetch_thread_.join();
        exp_prefetch_ready_layer_ = -1;
        exp_prefetch_ready_buf_ = nullptr;
        exp_prefetch_target_ = -1;
        exp_prefetch_error_.clear();
        exp_prefetch_dst_buf_ = nullptr;
        exp_prefetch_skip_layer_ = -1;
        // The layer prefetch buffer is only needed while a streaming prefill is running; release
        // its pinned host memory so decode can use it as page cache.
        if (exp_prefetch_buf_) {
            if (exp_prefetch_pinned_) cudaFreeHost(exp_prefetch_buf_);
            else free(exp_prefetch_buf_);
            exp_prefetch_buf_ = nullptr;
            exp_prefetch_pinned_ = false;
        }
        if (exp_prefetch_buf2_) { cudaFreeHost(exp_prefetch_buf2_); exp_prefetch_buf2_ = nullptr; }
        if (exp_prefetch_bounce_) { free(exp_prefetch_bounce_); exp_prefetch_bounce_ = nullptr; }
    };
    // Top-down prefill planner: derive the streaming chunk size from the VRAM available after
    // reserving layer KV staging, activation arena, and a safety margin. No context threshold is
    // special-cased; smaller context frees VRAM and continuously grows the streaming chunk.
    const bool long_only = (cache_len_ == 0 && total_new > (size_t)gpu_kv_cap_);
    size_t super_long = total_new;
    const int saved_exp_slots = exp_slots_;
    const size_t saved_exp_cache_bytes = exp_cache_bytes_;
    bool shrunk_experts = false;
    if (cross_mirror) {
        size_t free_b = 0, total_b = 0;
        const size_t max_pos = (size_t)(cache_len_ + (int64_t)total_new);
        // ensure_prefill_kv grows in 16k-token steps; reserve the exact rounded capacity so the
        // arena planner never overcommits VRAM against a later KV staging growth.
        const size_t pref_cap_toks = ((max_pos + 16383) / 16384) * 16384;
        const size_t pref_bytes = pref_cap_toks * kv_token_bytes();
        auto arena_bytes_for = [&](size_t S) -> size_t {
            return (S * (size_t)H_ * (size_t)D_ + prefill_temp_need(S)) * sizeof(float);
        };
        const size_t est_stream = std::min<size_t>((size_t)kSuperShort, total_new);
        const size_t need_pref = pref_bytes + arena_bytes_for(est_stream) + (100ull << 20);
        // Streaming long prefill does not use the small GPU KV mirror or lm_head.
        release_lmhead_vram();
        release_gpu_kv_mirror();
        cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo prefill plan freed");
        // Streaming prefill sweeps all layer experts once per superchunk. When activation
        // buffering (not expert residency) limits the superchunk, trading expert-cache VRAM for a
        // larger superchunk cuts disk/H2D weight sweeps far more than the cache loss costs; the
        // cache is restored after prefill. Packed (GGUF) caches are resized to one layer's worth.
        const bool pack_resize = packed_experts_ && exp_slots_ > (int)cfg.num_experts &&
                                 cache_cant_cover_all && total_new > (size_t)cfg.num_experts;
        if ((pack_resize || (!packed_experts_ && need_pref > free_b)) &&
            exp_slots_ > (int)cfg.num_experts) {
            resize_expert_cache(cfg.num_experts);
            shrunk_experts = true;
            cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo prefill plan 2");
        }
        // GGUF dense projections scratch lives inside the activation arena; legacy EXL3 keeps
        // its lazy GEMM workspaces outside it, so only EXL3 needs the larger external margin.
        const size_t margin = W_.is_gguf ? (24ull << 20) : (200ull << 20);
        const size_t budget = (free_b > pref_bytes + margin) ? free_b - pref_bytes - margin : 0;
        size_t lo = 1, hi = total_new, s_fit = 1;
        if (budget > 0) {
            while (lo <= hi) {
                const size_t mid = lo + (hi - lo) / 2;
                if (arena_bytes_for(mid) <= budget) {
                    s_fit = mid;
                    lo = mid + 1;
                } else {
                    if (mid == 0) break;
                    hi = mid - 1;
                }
            }
        }
        super_long = std::min(total_new, std::max<size_t>(s_fit, 1));
        if (opts_.profile) {
            std::fprintf(stderr, "[pf] plan pref=%.0fMiB free=%.0fMiB super_long=%zu chunks=%zu long_only=%d\n",
                         pref_bytes / (1024.0 * 1024.0), free_b / (1024.0 * 1024.0), super_long,
                         (total_new + super_long - 1) / super_long, long_only ? 1 : 0);
            std::fflush(stderr);
        }
    }
    const int64_t short_room = std::max<int64_t>(0, (int64_t)gpu_kv_cap_ - cache_len_);
    const size_t short_cap = long_only ? 0
                                       : std::min<size_t>({(size_t)kSuperShort, total_new,
                                                           (size_t)short_room});
    size_t short_chunk = short_cap;
    if (!cross_mirror && short_cap > 0) {
        auto arena_bytes_for = [&](size_t S) -> size_t {
            return (S * (size_t)H_ * (size_t)D_ + prefill_temp_need(S)) * sizeof(float);
        };
        const size_t need_full = arena_bytes_for(short_cap);
        if (need_full > arena_floats_ * sizeof(float)) {
            // Short path still sizes its token chunk top-down from real free VRAM after borrowing
            // lm_head' space; large prompts may need a few mirror-resident chunks.
            release_lmhead_vram();
            size_t free_b = 0, total_b = 0;
            cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo short prefill plan");
            const size_t margin = 16ull << 20;  // matches cudaMalloc's +16 MiB headroom
            const size_t budget = free_b > margin ? free_b - margin : 0;
            size_t lo = 1, hi = short_cap, s_fit = 1;
            if (budget > 0) {
                while (lo <= hi) {
                    const size_t mid = lo + (hi - lo) / 2;
                    if (arena_bytes_for(mid) <= budget) {
                        s_fit = mid;
                        lo = mid + 1;
                    } else {
                        if (mid == 0) break;
                        hi = mid - 1;
                    }
                }
            }
            short_chunk = std::max<size_t>(s_fit, 1);
            if (opts_.profile) {
                std::fprintf(stderr, "[pf] short plan cap=%zu free=%.0fMiB chunk=%zu chunks=%zu\n",
                             short_cap, free_b / (1024.0 * 1024.0), short_chunk,
                             (total_new + short_chunk - 1) / short_chunk);
                std::fflush(stderr);
            }
        }
    }
    const size_t super_max = std::max(short_chunk, cross_mirror ? super_long : size_t{0});
    const size_t temp_need_floats = prefill_temp_need(super_max);
    // Prefill needs a much larger activation arena (streams buffer for the superchunk + stage temps);
    // allocate it lazily for the duration of this call and restore the small decode arena afterwards.
    const size_t prefill_need = super_max * (size_t)H_ * (size_t)D_ + temp_need_floats;
    float* saved_arena = arena_;
    size_t saved_arena_floats = arena_floats_;
    size_t saved_arena_used = arena_used_;
    bool temp_arena = false;
    if (prefill_need > arena_floats_) {
        const size_t need_bytes = prefill_need * sizeof(float) + (16ull << 20);
        size_t free_b = 0, total_b = 0;
        cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo prefill arena");
        if (need_bytes > free_b && lmhead_dev_) {
            // Short-context prefill skips the long-path planner; free the unused lm_head for the
            // duration of this call (restored below) so auto-sized expert caches do not OOM.
            release_lmhead_vram();
            cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo prefill arena 2");
        }
        if (!packed_experts_ && need_bytes > free_b && !shrunk_experts && exp_slots_ > 256) {
            resize_expert_cache(256);
            shrunk_experts = true;
            cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo prefill arena 3");
        }
        cuda_ok(cudaMalloc(&arena_, prefill_need * sizeof(float)), "cudaMalloc prefill arena");
        vram_bytes_ += prefill_need * sizeof(float);
        arena_floats_ = prefill_need;
        arena_used_ = 0;
        temp_arena = true;
    }
    size_t off = 0;
    bool allocated_long = false;
    try {
    std::vector<std::pair<size_t, int>> chunk_plan;
    {
        int64_t cl = cache_len_;
        size_t o = 0;
        while (o < tokens.size()) {
            const int64_t remaining = (int64_t)tokens.size() - (int64_t)o;
            int S;
            const bool long_ctx_plan = long_only || (cl >= gpu_kv_cap_);
            if (!long_ctx_plan) {
                S = (int)std::min<int64_t>((int64_t)kSuperShort, remaining);
                S = (int)std::min<int64_t>((int64_t)S, (int64_t)gpu_kv_cap_ - cl);
                if (S > (int)super_max) S = (int)super_max;
            } else {
                const int64_t chunks = std::max<int64_t>(
                    1, (remaining + (int64_t)super_long - 1) / (int64_t)super_long);
                S = (int)std::min<int64_t>((int64_t)super_long,
                                           (remaining + chunks - 1) / chunks);
            }
            if (S <= 0) throw std::runtime_error("forward_prefill: cannot make progress");
            chunk_plan.push_back({o, S});
            o += (size_t)S;
            cl += S;
        }
    }
    int last_ple_layer = -1;
    if (W_.has_ple) {
        for (int i = 0; i < cfg.num_hidden_layers; ++i)
            if (cfg.ple_before_layer(i)) last_ple_layer = i;
    }
    const int64_t pf_init0 = ple_ids_[0], pf_init1 = ple_ids_[1];
    auto start_chunk_ple_pf = [&](size_t ci) {
        if (!W_.has_ple || !ple_raw_pf || ci >= chunk_plan.size()) return;
        const size_t o = chunk_plan[ci].first;
        const int len = chunk_plan[ci].second;
        int64_t id0 = pf_init0, id1 = pf_init1;
        if (o >= 2) { id0 = tokens[o - 2]; id1 = tokens[o - 1]; }
        else if (o == 1) { id0 = pf_init1; id1 = tokens[0]; }
        start_ple_prefetch_chunk(tokens.data() + o, len, id0, id1);
    };
    bool ple_pf_started = false;
    bool gguf_pf_event_valid = false;
    bool pf_moe_pending = false;
    float* pf_pending_post = nullptr;
    float* pf_pending_y = nullptr;
    if (W_.has_ple && ple_raw_pf && !chunk_plan.empty()) {
        start_chunk_ple_pf(0);
        ple_pf_started = true;
    }
    struct EmbedChunk {
        std::vector<int32_t> tok_uid;
        std::vector<int8_t> tok_vision;
        std::vector<uint16_t> embed_unique;
    };
    auto prepare_embed_chunk = [&](size_t chunk_off, int chunk_len, int64_t chunk_pos) {
        EmbedChunk out;
        out.tok_uid.assign((size_t)chunk_len, -1);
        out.tok_vision.assign((size_t)chunk_len, 0);
        std::vector<int64_t> uids;
        std::unordered_map<int64_t, int32_t> uid_map;
        uid_map.reserve((size_t)chunk_len * 2u);
        for (int t = 0; t < chunk_len; ++t) {
            const int64_t tok = tokens[chunk_off + (size_t)t];
            if (tok < 0 || tok >= cfg.vocab_size)
                throw std::runtime_error("token out of range");
            const int64_t gpos = chunk_pos + (int64_t)t;
            bool vis = false;
            for (const auto& sp : vision_spans_) {
                if (gpos >= sp.pos_start && gpos < sp.pos_start + sp.n_rows) {
                    vis = true;
                    break;
                }
            }
            if (vis) {
                out.tok_vision[(size_t)t] = 1;
                continue;
            }
            auto ins = uid_map.emplace(tok, (int32_t)uids.size());
            if (ins.second) uids.push_back(tok);
            out.tok_uid[(size_t)t] = ins.first->second;
        }
        if (uids.size() > 1) {
            std::sort(uids.begin(), uids.end());
            std::unordered_map<int64_t, int32_t> sorted_map;
            sorted_map.reserve(uids.size() * 2u);
            for (size_t i = 0; i < uids.size(); ++i) sorted_map[uids[i]] = (int32_t)i;
            for (int t = 0; t < chunk_len; ++t) {
                if (out.tok_vision[(size_t)t]) continue;
                out.tok_uid[(size_t)t] = sorted_map[tokens[chunk_off + (size_t)t]];
            }
        }
        const size_t erow_bytes = (size_t)D_ * 2;
        out.embed_unique.resize(uids.size() * (size_t)D_);
        if (!uids.empty()) {
            const int efd = W_.source.file_fd(W_.embed.src_file);
            bool ok_batch = false;
            struct EIoRing {
                struct io_uring ring{};
                bool ok = false;
                EIoRing() { ok = (io_uring_queue_init(128, &ring, 0) == 0); }
                ~EIoRing() { if (ok) io_uring_queue_exit(&ring); }
            };
            EIoRing holder;
            if (holder.ok && efd >= 0) {
                struct io_uring& ring = holder.ring;
                constexpr int kQD = 64;
                size_t next = 0, done = 0;
                int inflight = 0;
                bool bad = false;
                while (done < uids.size() && !bad) {
                    while (next < uids.size() && inflight < kQD) {
                        struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
                        if (!sqe) break;
                        io_uring_prep_read(sqe, efd,
                                           out.embed_unique.data() + next * (size_t)D_,
                                           (unsigned)erow_bytes,
                                           (off_t)(W_.embed.src_offset +
                                                   (uint64_t)uids[next] * erow_bytes));
                        io_uring_sqe_set_data64(sqe, (uint64_t)next);
                        ++next;
                        ++inflight;
                    }
                    if (inflight == 0) { bad = true; break; }
                    if (io_uring_submit(&ring) < 0) { bad = true; break; }
                    struct io_uring_cqe* cqe = nullptr;
                    if (io_uring_wait_cqe(&ring, &cqe) < 0) { bad = true; break; }
                    struct io_uring_cqe* batch[32];
                    unsigned nr = io_uring_peek_batch_cqe(&ring, batch, 32);
                    if (nr == 0) { batch[0] = cqe; nr = 1; }
                    for (unsigned bi = 0; bi < nr; ++bi) {
                        struct io_uring_cqe* cq = batch[bi];
                        if (cq->res != (int)erow_bytes) bad = true;
                        io_uring_cqe_seen(&ring, cq);
                        --inflight;
                        ++done;
                    }
                }
                ok_batch = !bad && done == uids.size();
            }
            if (!ok_batch) {
                for (size_t i = 0; i < uids.size(); ++i)
                    W_.source.read_at(W_.embed.src_file,
                                      out.embed_unique.data() + i * (size_t)D_,
                                      erow_bytes, W_.embed.src_offset +
                                      (uint64_t)uids[i] * erow_bytes);
            }
        }
        return out;
    };
    EmbedChunk embed_prefetched;
    bool embed_pf_ready = false;
    std::string embed_pf_error;
    std::jthread embed_pf_thread;
    size_t chunk_idx = 0;
    while (off < tokens.size()) {
        if (chunk_idx >= chunk_plan.size() || chunk_plan[chunk_idx].first != off)
            throw std::runtime_error("forward_prefill: chunk plan mismatch");
        const int S = chunk_plan[chunk_idx].second;
        const bool long_ctx = long_only || (cache_len_ >= gpu_kv_cap_);
        prefill_ram_fill_ = prefill_start_empty && ram_cache_has_free &&
                            (off + (size_t)S >= tokens.size());
        if (long_ctx) {
            ensure_prefill_kv(cache_len_ + S);
            allocated_long = true;
        }
        const int64_t pos_chunk0 = cache_len_;
        if (progress) {
            double el = pnow() - t_start_pf;
            std::fprintf(stderr, "[pf] superchunk start pos=%lld S=%d long=%d elapsed=%.1fs\n",
                         (long long)pos_chunk0, S, long_ctx ? 1 : 0, el);
            std::fflush(stderr);
        }
        if (layer_prefetch) {
            launch_prefetch(0, (gguf_layer_prefetch && gguf_pf_event_valid)
                                   ? exp_prefetch_buf_ev_
                                   : nullptr);
        }
        arena_used_ = 0;
        float* streams = alloc_f32((size_t)S * H_ * D_);
        const int persist_end = (int)arena_used_;
        std::vector<uint16_t> kv_host_k, kv_host_v;
        std::vector<int8_t> kv_host_kq, kv_host_vq;
        std::vector<uint16_t> kv_host_ks, kv_host_vs;
        double temb0 = pnow();
        static const bool eprof = opts_.profile;
        double te_prep = 0, te_cpu = 0, te_h2d = 0, te_gpu = 0;
        EmbedChunk cur_embed;
        double te_mark = pnow();
        if (embed_pf_thread.joinable()) {
            embed_pf_thread.join();
            if (!embed_pf_error.empty()) {
                const std::string msg = embed_pf_error;
                embed_pf_error.clear();
                throw std::runtime_error("embedding prefetch failed: " + msg);
            }
            if (!embed_pf_ready) throw std::runtime_error("embedding prefetch missing");
            cur_embed = std::move(embed_prefetched);
            embed_pf_ready = false;
        } else {
            cur_embed = prepare_embed_chunk(off, S, pos_chunk0);
        }
        if (eprof) te_prep = pnow() - te_mark;
        const bool embed_bf16 = (W_.embed.dtype == "BF16");
        for (int sub = 0; sub < S; sub += kSub) {
            const int m = std::min(kSub, S - sub);
            arena_used_ = persist_end;
            double tc0 = eprof ? pnow() : 0.0;
            std::vector<float> emb_host((size_t)m * D_);
            for (int t = 0; t < m; ++t) {
                const int tt = sub + t;
                const int64_t gpos = pos_chunk0 + tt;
                if (cur_embed.tok_vision[(size_t)tt]) {
                    const float* vrow = nullptr;
                    for (const auto& sp : vision_spans_) {
                        if (gpos >= sp.pos_start && gpos < sp.pos_start + sp.n_rows) {
                            vrow = vision_rows_.data() +
                                   (sp.row_start + (gpos - sp.pos_start)) * (int64_t)D_;
                            break;
                        }
                    }
                    if (vrow) std::memcpy(emb_host.data() + (size_t)t * D_, vrow,
                                          (size_t)D_ * sizeof(float));
                    continue;
                }
                const uint16_t* raw =
                    cur_embed.embed_unique.data() + (size_t)cur_embed.tok_uid[(size_t)tt] * (size_t)D_;
                float* dst = emb_host.data() + (size_t)t * D_;
                if (embed_bf16) {
                    int i = 0;
                    for (; i + 16 <= D_; i += 16) {
                        const __m256i h = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(raw + i));
                        const __m256i lo = _mm256_slli_epi32(
                            _mm256_cvtepu16_epi32(_mm256_castsi256_si128(h)), 16);
                        const __m256i hi = _mm256_slli_epi32(
                            _mm256_cvtepu16_epi32(_mm256_extracti128_si256(h, 1)), 16);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), lo);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 8), hi);
                    }
                    for (; i < D_; ++i) {
                        const uint32_t u = (uint32_t)raw[i] << 16;
                        std::memcpy(dst + i, &u, 4);
                    }
                } else {
                    for (int i = 0; i < D_; ++i) dst[i] = f16_to_f32(raw[i]);
                }
            }
            double tc1 = eprof ? pnow() : 0.0;
            if (eprof) te_cpu += tc1 - tc0;
            float* emb_dev = alloc_f32(m * D_);
            cuda_ok(cudaMemcpy(emb_dev, emb_host.data(), emb_host.size() * sizeof(float),
                               cudaMemcpyHostToDevice),
                     "copy prefill emb");
            double tc2 = eprof ? pnow() : 0.0;
            if (eprof) te_h2d += tc2 - tc1;
            psync(); double te0 = pnow();
            cuda::expand_streams_batch(emb_dev, m, streams + (size_t)sub * H_ * D_, H_, D_, 0);
            psync(); tp_embed += pnow() - te0;
            if (eprof) te_gpu += pnow() - tc2;
        }
        const size_t embed_uniq_count =
            D_ > 0 ? cur_embed.embed_unique.size() / (size_t)D_ : 0;
        {
            EmbedChunk empty;
            cur_embed = std::move(empty);
        }
        if (chunk_idx + 1 < chunk_plan.size()) {
            const size_t noff = chunk_plan[chunk_idx + 1].first;
            const int nlen = chunk_plan[chunk_idx + 1].second;
            const int64_t npos = pos_chunk0 + (int64_t)S;
            embed_pf_ready = false;
            embed_pf_error.clear();
            embed_pf_thread = std::jthread(
                [this, &tokens, noff, nlen, npos, &prepare_embed_chunk,
                 &embed_prefetched, &embed_pf_ready, &embed_pf_error]() {
                    try {
                        embed_prefetched = prepare_embed_chunk(noff, (int)nlen, npos);
                        embed_pf_ready = true;
                    } catch (const std::exception& e) {
                        embed_pf_error = e.what();
                    } catch (...) {
                        embed_pf_error = "unknown error";
                    }
                });
        }
        if (eprof) {
            std::fprintf(stderr, "embprof[S=%d uniq=%zu]: prep=%.4f cpu=%.4f h2d=%.4f gpu=%.4f total=%.4f\n",
                         S, embed_uniq_count, te_prep, te_cpu, te_h2d, te_gpu, pnow() - temb0);
        }
        tp_emball += pnow() - temb0;
        int df_cap_s0 = S, df_cap_n = 0;
        std::vector<uint16_t> df_pf_taps_bf16;
        if (dflash2_.loaded() && S > 0) {
            const int64_t win = dflash2_.cfg().sliding_window;
            const int64_t tail_start = std::max<int64_t>(0, (int64_t)tokens.size() - win);
            df_cap_s0 = (int)std::max<int64_t>(0, tail_start - (int64_t)off);
            if (df_cap_s0 < S) {
                df_cap_n = S - df_cap_s0;
                df_pf_taps_bf16.resize((size_t)df_cap_n * (size_t)dflash2_.tap_ld());
            }
        }
        for (int i = 0; i < cfg.num_hidden_layers; ++i) {
            const LayerWeights& lw = W_.layers[i];
            if (i == 1 && W_.has_ple && S > 0 && ple_pf) {
                if (ple_prefetch_thread_.joinable()) ple_prefetch_thread_.join();
                const int64_t pf_id0 = ple_ids_[0], pf_id1 = ple_ids_[1];
                ple_prefetch_thread_ = std::thread([this, &tokens, off, S, pf_id0, pf_id1]() {
                    prefetch_ple_pages(tokens.data() + off, S, pf_id0, pf_id1);
                });
            }
            if (layer_prefetch && !gguf_layer_prefetch) {
                double pw0 = pnow();
                wait_prefetch_for(i);
                double pw1 = pnow();
                tp_prefwait += pw1 - pw0;
                {
                    // Stage this layer's expert records into VRAM before batch-0 attention so the
                    // async H2D overlaps HC/attention compute; stream 0 must be idle before any
                    // previous-layer slots can be overwritten.
                    cuda_ok(cudaStreamSynchronize(0), "layer prefetch preload sync");
                    const size_t rec = (size_t)exp_record_size_;
                    if (prefill_defer_fill_ && exp_slots_ == cfg.num_experts &&
                        exp_prefetch_pinned_ && exp_prefetch_ready_buf_) {
                        init_expert_cache_meta();
                        for (int e = 0; e < cfg.num_experts; ++e) {
                            const int key = i * cfg.num_experts + e;
                            exp_map_[(size_t)key] = e;
                            exp_slot_mapidx_[(size_t)e] = key;
                            lru_push_front(e, exp_prev_, exp_next_, exp_head_, exp_tail_);
                            exp_loaded_++;
                        }
                        exp_free_layers_.assign(1, {});
                        exp_free_total_ = 0;
                        const int E = cfg.num_experts;
                        for (int e = 0; e < E; ++e) {
                            const int key = i * E + e;
                            const int rslot = (key >= 0 && key < (int)ram_map_.size())
                                ? ram_map_[(size_t)key] : -1;
                            if (rslot >= 0 && ram_pinned_) {
                                const uint8_t* src = ram_slot_ptr(rslot);
                                cuda_ok(cudaMemcpyAsync(exp_cache_dev_ + (size_t)e * rec, src,
                                                        rec, cudaMemcpyHostToDevice, aux_stream_),
                                        "bulk expert layer H2D from RAM");
                                continue;
                            }
                            const bool skipped = exp_prefetch_skip_layer_ == i &&
                                                 e < (int)exp_prefetch_skip_.size() &&
                                                 exp_prefetch_skip_[(size_t)e] != 0;
                            if (skipped) {
                                // The RAM slot was evicted after the prefetch snapshot: read it
                                // now (rare) into the layer bounce buffer.
                                const int saved_layer = exp_prefetch_ready_layer_;
                                uint8_t* saved_buf = exp_prefetch_ready_buf_;
                                exp_prefetch_ready_layer_ = -1;
                                exp_prefetch_ready_buf_ = nullptr;
                                load_expert_record(exp_prefetch_bounce_, i, e, false);
                                exp_prefetch_ready_layer_ = saved_layer;
                                exp_prefetch_ready_buf_ = saved_buf;
                                cuda_ok(cudaMemcpyAsync(exp_cache_dev_ + (size_t)e * rec,
                                                        exp_prefetch_bounce_, rec,
                                                        cudaMemcpyHostToDevice, aux_stream_),
                                        "bulk expert layer H2D fallback");
                            } else {
                                const uint8_t* src = exp_prefetch_ready_buf_ + (size_t)e * rec;
                                cuda_ok(cudaMemcpyAsync(exp_cache_dev_ + (size_t)e * rec, src,
                                                        rec, cudaMemcpyHostToDevice, aux_stream_),
                                        "bulk expert layer H2D");
                            }
                        }
                        expert_copies_pending_ = true;
                    } else {
                        for (int e = 0; e < cfg.num_experts; ++e)
                            (void)expert_slot_base(i, e);
                    }
                    // Once the async copies from the prefetch buffer complete, the next layer's
                    // host prefetch can refill it while this layer's attention/MoE execute.
                    if (exp_prefetch_buf_ev_) {
                        cuda_ok(cudaEventRecord(exp_prefetch_buf_ev_, aux_stream_),
                                "record prefetch buf event");
                        if (i + 1 < cfg.num_hidden_layers)
                            launch_prefetch(i + 1, exp_prefetch_buf_ev_);
                    }
                }

                tp_preload += pnow() - pw1;
            }
            // Batch several 256-token subchunks into one MoE call so each expert's weights
            // are read from VRAM once per batch instead of once per subchunk.
            const size_t temp_floats = arena_floats_ - (size_t)persist_end;
            auto batch_fits = [&](int b) -> bool {
                size_t attn_req = 0, moe_req = 0;
                prefill_stage_need((size_t)b, attn_req, moe_req);
                return std::max(attn_req, moe_req) + (2u << 20) <= temp_floats;
            };
            int kMoeBatchTokens = 256;
            if (batch_fits(S)) {
                kMoeBatchTokens = S;
            } else {
                int blo = 256, bhi = (int)std::min<size_t>((size_t)S, 1u << 20);
                while (blo <= bhi) {
                    int mid = ((blo + bhi) / 2) & ~255;
                    if (mid < 256) mid = 256;
                    if (batch_fits(mid)) { kMoeBatchTokens = mid; blo = mid + 256; }
                    else bhi = mid - 256;
                }
            }
            if (opts_.profile) {
                std::fprintf(stderr, "[pf] batch_tokens=%d temp=%.0fMiB\n", kMoeBatchTokens,
                             temp_floats * sizeof(float) / (1024.0 * 1024.0));
            }
            // Single-bsub chunks can defer the MoE residual stream update into the next layer's
            // HC RMSNorm (one stream read-modify-write pass instead of two).
            const bool can_defer_moe = (kMoeBatchTokens == S) && S >= 16 && gguf_stream_moe &&
                                       W_.is_gguf && H_ == 4 && D_ == 2048;
            for (int bsub = 0; bsub < S; bsub += kMoeBatchTokens) {
                const int batch_tokens = std::min(kMoeBatchTokens, S - bsub);
                trace_pf_bsub_ = bsub;
                if (trace_writer_.dump_prefill() && i == 0 && bsub == 0) {
                    const size_t need = (size_t)S * (size_t)cfg.num_hidden_layers *
                                        (size_t)cfg.num_experts_per_tok;
                    trace_pf_S_ = S;
                    trace_pf_sel_.assign(need, 0);
                    trace_pf_rw_.assign(need, 0);
                }
                arena_used_ = persist_end;
                // Two D-sized batch buffers are reused across phases on stream order:
                //   buf_a: HC-mix input -> HC apply output (MoE input)
                //   buf_b: attention output -> HC apply input -> MoE/MLP output
                float* buf_a = alloc_f32((size_t)batch_tokens * D_);
                float* buf_b = alloc_f32((size_t)batch_tokens * D_);
                float* post_all = alloc_f32((size_t)batch_tokens * H_);
                float* post2_all = alloc_f32((size_t)batch_tokens * H_);
                float* mixed_all = buf_a;
                float* mixed2_all = buf_a;
                float* attn_out_batch = buf_b;
                float* mlp_out_all = buf_b;
                const int keep_end = (int)arena_used_;
                float* batch_streams = streams + (size_t)bsub * H_ * D_;
                // PLE runs sequentially over the batch's tokens (causal conv state).
                if (W_.has_ple && cfg.ple_before_layer(i)) {
                    arena_used_ = keep_end;
                    psync(); double t0p = pnow();
                    float* ple_emb_all = alloc_f32((size_t)batch_tokens * cfg.ple_embed_dim);
                    ple_prepare_emb_batch(tokens.data() + off + (size_t)bsub, batch_tokens,
                                          ple_emb_all);
                    psync(); tp_ple += pnow() - t0p;
                    const int ple_base = (int)arena_used_;
                    for (int local = 0; local < batch_tokens; local += kSub) {
                        const int m = std::min(kSub, batch_tokens - local);
                        const int sub = bsub + local;
                        float* srow = streams + (size_t)sub * H_ * D_;
                        arena_used_ = ple_base;
                        psync(); double t1p = pnow();
                        ple_prefill(ple_emb_all + (size_t)local * cfg.ple_embed_dim, m, srow);
                        psync(); tp_ple += pnow() - t1p;
                    }
                }
                // Attention-phase inputs (freed before HC MLP/MoE temp).
                arena_used_ = keep_end;
                const int attn_keep_end = keep_end;
                arena_used_ = attn_keep_end;
                psync(); double th0p = pnow();
                const float* apply_post = pf_moe_pending ? pf_pending_post : nullptr;
                const float* apply_y = pf_moe_pending ? pf_pending_y : nullptr;
                hc_mix_prefill(lw.attn_hc, batch_streams, true, post_all, mixed_all, batch_tokens,
                               apply_post, apply_y);
                pf_moe_pending = false;
                if (df_cap_n > 0) {
                    const int dslot = dflash2_tap_slot(i);
                    if (dslot >= 0) {
                        const int ov0 = std::max(bsub, df_cap_s0);
                        const int ov1 = std::min(bsub + batch_tokens, df_cap_s0 + df_cap_n);
                        if (ov1 > ov0) {
                            const int tld = dflash2_.tap_ld();
                            dflash2_.copy_tap_rows_bf16_to_host(
                                mixed_all + (size_t)(ov0 - bsub) * D_,
                                df_pf_taps_bf16.data() + (size_t)(ov0 - df_cap_s0) * tld +
                                    (size_t)dslot * D_,
                                tld, ov1 - ov0, D_, 0);
                        }
                    }
                }
                psync(); tp_hc += pnow() - th0p;
                arena_used_ = attn_keep_end;
                const int attn_work_end = attn_keep_end;
                if (!lw.is_full) {
                    double tatt0 = pnow();
                    constexpr int kGdnSub = 1024;
                    uint16_t* in_qkv_w16 = nullptr;
                    size_t gdn_work_end = attn_work_end;
                    if (batch_tokens > kGdnSub && lw.gdn.in_qkv.is_ggml() &&
                        (lw.gdn.in_qkv.n_in % 64) == 0 && (lw.gdn.in_qkv.n_out % 2) == 0) {
                        arena_used_ = attn_work_end;
                        const size_t we =
                            (size_t)lw.gdn.in_qkv.n_out * (size_t)lw.gdn.in_qkv.n_in;
                        in_qkv_w16 = reinterpret_cast<uint16_t*>(
                            alloc_f32((int)((we + 1) / 2)));
                        cuda::ggml_dequant_to_f16(tensor_dev_ptr(lw.gdn.in_qkv.t),
                                                  lw.gdn.in_qkv.t.ggml_type, (int)we, in_qkv_w16,
                                                  0);
                        gdn_work_end = arena_used_;
                    }
                    for (int local = 0; local < batch_tokens; local += kGdnSub) {
                        const int m = std::min(kGdnSub, batch_tokens - local);
                        arena_used_ = gdn_work_end;
                        gdn_layer_prefill(lw, state_dev_[i], mixed_all + (size_t)local * D_,
                                          in_qkv_w16, m, attn_out_batch + (size_t)local * D_);
                    }
                    psync(); tp_gdn += pnow() - tatt0;
                } else {
                    double tatt0 = pnow();
                    constexpr int kQsaSub = 1024;  // attention tile chunk
                    for (int local = 0; local < batch_tokens; local += kQsaSub) {
                        const int m = std::min(kQsaSub, batch_tokens - local);
                        const int sub = bsub + local;
                        const int64_t pos0 = pos_chunk0 + sub;
                        arena_used_ = attn_work_end;
                        qsa_layer_prefill(lw, state_dev_[i], mixed_all + (size_t)local * D_, m, pos0,
                                          attn_out_batch + (size_t)local * D_,
                                          long_ctx && sub == 0, long_ctx);
                    }
                    psync(); tp_qsa += pnow() - tatt0;
                }
                // Keep attention-phase inputs (post_all, attn_out_batch) alive until the fused
                // HC apply finishes; its scratch allocations come from the arena.
                arena_used_ = attn_work_end;
                psync(); double th1p = pnow();
                apply_hc_mix_prefill(lw.mlp_hc, batch_streams, post_all, attn_out_batch,
                                     batch_tokens, post2_all, mixed2_all);
                psync(); tp_hc += pnow() - th1p;
                arena_used_ = keep_end;
                psync(); double tm0p = pnow();
                arena_used_ = (size_t)keep_end;
                const bool defer_moe =
                    can_defer_moe && (i + 1 < cfg.num_hidden_layers) &&
                    !(W_.has_ple && cfg.ple_before_layer(i + 1));
                if (gguf_layer_prefetch) {
                    double pw0 = pnow();
                    wait_prefetch_for(i);
                    tp_prefwait += pnow() - pw0;
                }
                moe_layer_prefill(lw, i, mixed2_all, batch_tokens, mlp_out_all,
                                  defer_moe ? nullptr : batch_streams,
                                  defer_moe ? nullptr : post2_all);
                if (gguf_layer_prefetch && exp_prefetch_buf_ev_) {
                    cuda_ok(cudaEventRecord(exp_prefetch_buf_ev_, aux_stream_),
                            "record gguf prefetch buf event");
                    gguf_pf_event_valid = true;
                    if (i + 1 < cfg.num_hidden_layers)
                        launch_prefetch(i + 1, exp_prefetch_buf_ev_);
                }
                if (defer_moe) {
                    pf_moe_pending = true;
                    pf_pending_post = post2_all;
                    pf_pending_y = mlp_out_all;
                }
                psync(); tp_moe += pnow() - tm0p;

                arena_used_ = keep_end;
                // apply_streams is fused into the MoE finalize epilogue above.
                psync();
                arena_used_ = persist_end;
            }
            if (i == last_ple_layer && ple_pf_started) {
                wait_ple_prefetch_chunk();
                ple_pf_started = false;
                if (chunk_idx + 1 < chunk_plan.size()) {
                    start_chunk_ple_pf(chunk_idx + 1);
                    ple_pf_started = true;
                }
            }
            double kw0 = pnow();
            if (lw.is_full) {
                const int slot = qsa_slot_.at(i);
                auto ensure_kv_wb_pin = [&](size_t need) -> uint8_t* {
                    if (kv_wb_pin_bytes_ < need) {
                        if (kv_wb_pin_) { cudaFreeHost(kv_wb_pin_); kv_wb_pin_ = nullptr; kv_wb_pin_bytes_ = 0; }
                        size_t cap = (need + 4095) & ~(size_t)4095;
                        cuda_ok(cudaHostAlloc(&kv_wb_pin_, cap, cudaHostAllocDefault),
                                "cudaHostAlloc kv writeback staging");
                        kv_wb_pin_bytes_ = cap;
                    }
                    return kv_wb_pin_;
                };
                if (kv_q8_) {
                    const size_t nvals = (size_t)S * (size_t)kv_dim_;
                    const size_t nsc = (size_t)S * (size_t)kv_scale_count_;
                    const size_t kbytes = nvals;
                    const size_t sbytes = nsc * sizeof(uint16_t);
                    const size_t off_v = (kbytes + 255) & ~(size_t)255;
                    const size_t off_ks = (off_v + kbytes + 255) & ~(size_t)255;
                    const size_t off_vs = (off_ks + sbytes + 255) & ~(size_t)255;
                    uint8_t* pin = ensure_kv_wb_pin(off_vs + sbytes);
                    int8_t* h_kq = reinterpret_cast<int8_t*>(pin);
                    int8_t* h_vq = reinterpret_cast<int8_t*>(pin + off_v);
                    uint16_t* h_ks = reinterpret_cast<uint16_t*>(pin + off_ks);
                    uint16_t* h_vs = reinterpret_cast<uint16_t*>(pin + off_vs);
                    const int8_t* k_src =
                        long_ctx ? (pref_kq_ + (size_t)pos_chunk0 * kv_dim_)
                                 : (state_dev_[i].kq_cache + (size_t)pos_chunk0 * kv_dim_);
                    const int8_t* v_src =
                        long_ctx ? (pref_vq_ + (size_t)pos_chunk0 * kv_dim_)
                                 : (state_dev_[i].vq_cache + (size_t)pos_chunk0 * kv_dim_);
                    const uint16_t* ks_src =
                        long_ctx ? (pref_kqs_ + (size_t)pos_chunk0 * kv_scale_count_)
                                 : (state_dev_[i].kq_scale + (size_t)pos_chunk0 * kv_scale_count_);
                    const uint16_t* vs_src =
                        long_ctx ? (pref_vqs_ + (size_t)pos_chunk0 * kv_scale_count_)
                                 : (state_dev_[i].vq_scale + (size_t)pos_chunk0 * kv_scale_count_);
                    cuda_ok(cudaMemcpyAsync(h_kq, k_src, kbytes, cudaMemcpyDeviceToHost, 0),
                            "prefill q8 kv k bulk d2h");
                    cuda_ok(cudaMemcpyAsync(h_vq, v_src, kbytes, cudaMemcpyDeviceToHost, 0),
                            "prefill q8 kv v bulk d2h");
                    cuda_ok(cudaMemcpyAsync(h_ks, ks_src, sbytes, cudaMemcpyDeviceToHost, 0),
                            "prefill q8 kv ks bulk d2h");
                    cuda_ok(cudaMemcpyAsync(h_vs, vs_src, sbytes, cudaMemcpyDeviceToHost, 0),
                            "prefill q8 kv vs bulk d2h");
                    cuda_ok(cudaStreamSynchronize(0), "prefill q8 kv bulk sync");
                    double kd1 = pnow(); tp_kvd2h += kd1 - kw0;
                    kv_.append_range_q8(slot, pos_chunk0, S, h_kq, h_vq, h_ks, h_vs);
                    tp_kvapp += pnow() - kd1;
                } else {
                    const size_t nvals = (size_t)S * (size_t)kv_dim_;
                    const size_t bytes = nvals * sizeof(uint16_t);
                    const size_t off_v = (bytes + 255) & ~(size_t)255;
                    uint8_t* pin = ensure_kv_wb_pin(off_v + bytes);
                    uint16_t* h_k = reinterpret_cast<uint16_t*>(pin);
                    uint16_t* h_v = reinterpret_cast<uint16_t*>(pin + off_v);
                    const uint16_t* k_src = long_ctx ? (pref_k_ + (size_t)pos_chunk0 * kv_dim_)
                                                     : (state_dev_[i].k_cache + (size_t)pos_chunk0 * kv_dim_);
                    const uint16_t* v_src = long_ctx ? (pref_v_ + (size_t)pos_chunk0 * kv_dim_)
                                                     : (state_dev_[i].v_cache + (size_t)pos_chunk0 * kv_dim_);
                    cuda_ok(cudaMemcpyAsync(h_k, k_src, bytes, cudaMemcpyDeviceToHost, 0),
                            "prefill kv k bulk d2h");
                    cuda_ok(cudaMemcpyAsync(h_v, v_src, bytes, cudaMemcpyDeviceToHost, 0),
                            "prefill kv v bulk d2h");
                    cuda_ok(cudaStreamSynchronize(0), "prefill kv bulk sync");
                    kv_.append_range(slot, pos_chunk0, S, h_k, h_v);
                }
            }
            psync(); tp_kvwb += pnow() - kw0;
        }
        if (trace_writer_.dump_prefill() && trace_pf_S_ == S && S > 0) {
            const size_t L = (size_t)cfg.num_hidden_layers;
            const size_t K = (size_t)cfg.num_experts_per_tok;
            const size_t LK = L * K;
            const size_t avail_f = (arena_floats_ > (size_t)persist_end) ? (arena_floats_ - (size_t)persist_end) : 0;
            const int max_bt = (int)std::min<size_t>(1024, avail_f / (size_t)D_);
            if (max_bt > 0) {
                trace_hidden_f32_.resize((size_t)max_bt * (size_t)D_);
                for (int b = 0; b < S; b += max_bt) {
                    const int bt = std::min(max_bt, S - b);
                    arena_used_ = persist_end;
                    float* pf_final = alloc_f32((size_t)bt * (size_t)D_);
                    hc_mix_prefill(W_.mixer, streams + (size_t)b * H_ * D_, false, nullptr,
                                   pf_final, bt);
                    cuda_ok(cudaMemcpyAsync(trace_hidden_f32_.data(), pf_final,
                                            (size_t)bt * (size_t)D_ * sizeof(float),
                                            cudaMemcpyDeviceToHost, 0),
                            "trace prefill hidden d2h");
                    cuda_ok(cudaStreamSynchronize(0), "trace prefill hidden sync");
                    for (int t = 0; t < bt; ++t) {
                        const float* row = trace_hidden_f32_.data() + (size_t)t * (size_t)D_;
                        for (int d = 0; d < D_; ++d)
                            trace_hidden_f16_[(size_t)d] = TraceWriter::float_to_f16(row[d]);
                        const size_t rbase = (size_t)(b + t) * LK;
                        trace_writer_.write_record(1, 1, trace_new_req_, trace_hidden_f16_.data(),
                                                   trace_pf_sel_.data() + rbase,
                                                   trace_pf_rw_.data() + rbase);
                        trace_new_req_ = false;
                    }
                }
            }
            trace_pf_S_ = 0;
        }
        if (mtp_spec_) {
            arena_used_ = persist_end;
            mtp_prepare_prompt_superchunk(tokens.data() + off, streams, S, pos_chunk0);
        }
        if (dflash2_.loaded() && df_cap_n > 0) {
            dflash2_.commit_context_bf16_host(df_pf_taps_bf16.data(), pos_chunk0 + df_cap_s0,
                                              df_cap_n, 0);
            std::vector<uint16_t>().swap(df_pf_taps_bf16);
        }
        arena_used_ = 0;
        cache_len_ += S;
        off += (size_t)S;
        ++chunk_idx;
        if (ple_prefetch_thread_.joinable()) ple_prefetch_thread_.join();
        if (on_progress) on_progress((int64_t)off);
        if (progress) {
            double el = pnow() - t_start_pf;
            std::fprintf(stderr, "[pf] superchunk done  pos=%lld S=%d elapsed=%.1fs rate=%.1f tok/s\n",
                         (long long)(cache_len_ - S), S, el, (double)cache_len_ / (el > 1e-9 ? el : 1));
            std::fflush(stderr);
        }
    }
    if (ple_pf_thread_.joinable()) ple_pf_thread_.join();
    if (ple_pf_buf_) { ::free(ple_pf_buf_); ple_pf_buf_ = nullptr; ple_pf_buf_cap_ = 0; }
    ple_pf_tokens_ = nullptr;
    ple_pf_len_ = 0;
    if (allocated_long) free_prefill_kv();
    } catch (...) {
        if (ple_prefetch_thread_.joinable()) ple_prefetch_thread_.join();
        if (ple_pf_thread_.joinable()) ple_pf_thread_.join();
        if (ple_pf_buf_) { ::free(ple_pf_buf_); ple_pf_buf_ = nullptr; ple_pf_buf_cap_ = 0; }
        ple_pf_tokens_ = nullptr;
        ple_pf_len_ = 0;
        if (layer_prefetch) cleanup_prefetch();
        if (allocated_long) free_prefill_kv();
        if (temp_arena) {
            cudaFree(arena_);
            vram_bytes_ -= arena_floats_ * sizeof(float);
            arena_ = saved_arena;
            arena_floats_ = saved_arena_floats;
            arena_used_ = saved_arena_used;
        }
        if (!lmhead_dev_) { try { reload_lmhead_vram(); } catch (...) {} }
        if (shrunk_experts) {
            try { resize_expert_cache(saved_exp_slots); } catch (...) {}
        }
        if (mirror_released_ && cache_len_ + (int64_t)total_new <= gpu_kv_cap_) {
            try { ensure_gpu_kv_mirror(); } catch (...) {}
        }
        in_prefill_ = false;
        prefill_ram_fill_ = false;
        prefill_track_counts_ = false;
        prefill_defer_fill_ = false;
        throw;
    }
    if (pprof) {
        std::fprintf(stderr, "prefill_prof: embed=%.3f emball=%.3f ple=%.3f hc=%.3f gdn=%.3f qsa=%.3f moe=%.3f apply=%.3f prefwait=%.3f preload=%.3f kvwb=%.3f kv_d2h=%.3f kv_app=%.3f\n",
                     tp_embed, tp_emball, tp_ple, tp_hc, tp_gdn, tp_qsa, tp_moe, tp_apply, tp_prefwait, tp_preload, tp_kvwb, tp_kvd2h, tp_kvapp);
    }
    if (ram_slots_ > 0 && !ram_cache_primed_) {
        const int occupied = ram_slots_ - ram_free_total_;
        if (occupied * 4 >= ram_slots_ * 3) ram_cache_primed_ = true;
    }
    double trs0 = pnow();
    if (temp_arena) {
        cudaFree(arena_);
        vram_bytes_ -= arena_floats_ * sizeof(float);
        arena_ = saved_arena;
        arena_floats_ = saved_arena_floats;
        arena_used_ = saved_arena_used;
    }
    if (layer_prefetch) cleanup_prefetch();
    if (!lmhead_dev_ && cache_len_ >= 0) reload_lmhead_vram();
    if (shrunk_experts) {
        const int max_keys = W_.cfg.num_hidden_layers * W_.cfg.num_experts;
        int target_slots = std::min(max_keys, saved_exp_slots);
        // After a streaming prefill the prefetch staging buffer is freed and the GPU KV mirror
        // stays released for host-mapped KV; all remaining VRAM can serve the decode expert cache.
        // Keep headroom for lm_head and for restoring the mirror if a later short request needs it.
        size_t free_b = 0, total_b = 0;
        if (exp_record_size_ > 0 && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            const size_t old_bytes = exp_cache_bytes_;
            const size_t avail = free_b + old_bytes;
            // Mirror restore adaptively shrinks the expert cache when VRAM is needed, so keep
            // only a small safety margin instead of reserving the whole released mirror.
            const size_t reserve = 64ull << 20;
            size_t target_bytes = saved_exp_slots * (size_t)exp_record_size_;
            if (packed_experts_) target_bytes = saved_exp_cache_bytes;
            if (avail > reserve && avail - reserve > target_bytes) target_bytes = avail - reserve;
            target_slots = (int)std::min<size_t>((size_t)max_keys,
                                                 target_bytes / (size_t)exp_record_size_);
        }
        if (target_slots > exp_slots_) {
            while (target_slots > exp_slots_) {
                try {
                    resize_expert_cache(target_slots);
                    break;
                } catch (const std::exception&) {
                    if (target_slots - exp_slots_ <= 32) {
                        target_slots = exp_slots_;
                        break;
                    }
                    const int step = std::max(32, (target_slots - exp_slots_) / 8);
                    target_slots = std::max(exp_slots_, target_slots - step);
                }
            }
            if (refresh_prompt_cache) {
                refresh_prefix_expert_cache();
            } else {
                warm_vram_from_ram();
            }
        }
    }
    if (kv_wb_pin_) {
        cudaFreeHost(kv_wb_pin_);
        kv_wb_pin_ = nullptr;
        kv_wb_pin_bytes_ = 0;
    }
    if (qsa_load_pin_) {
        cudaFreeHost(qsa_load_pin_);
        qsa_load_pin_ = nullptr;
        qsa_load_pin_bytes_ = 0;
    }
    for (int i = 0; i < kScatterPinSlots; ++i) {
        if (scatter_ev_used_[i]) {
            cudaEventSynchronize(scatter_ev_[i]);
            scatter_ev_used_[i] = false;
        }
        if (scatter_pin_[i]) {
            cudaFreeHost(scatter_pin_[i]);
            scatter_pin_[i] = nullptr;
            scatter_pin_bytes_[i] = 0;
        }
    }
    dedup_tiers();
    log_info("post-prefill expert cache: %d VRAM slots, %d RAM slots", exp_slots_, ram_slots_);
    {
        // After prefill, decode expert misses use buffered reads so the OS page cache becomes a
        // third (clean, reclaimable) expert tier: repeated misses become memory reads with no SSD I/O.
        close_odirect_fds();
        for (int fi = 0; fi < W_.source.source_file_count(); ++fi) {
            if (fi == W_.source.ple_file) continue;
            (void)::posix_fadvise(W_.source.file_fd(fi), 0, 0, POSIX_FADV_RANDOM);
        }
        drop_page_cache_for_ram_keys();
    }
    in_prefill_ = false;
    prefill_ram_fill_ = false;
    prefill_track_counts_ = false;
    prefill_defer_fill_ = false;
    if (pprof) {
        std::fprintf(stderr, "prefill_tail: restore_cleanup=%.3f\n", pnow() - trs0);
    }
}

}  // namespace xxq
