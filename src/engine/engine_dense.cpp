#include "gpu_model.hpp"
#include "engine_common.hpp"
#include "engine_log.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include <cuda_runtime.h>

#include "../cuda/exl3_gemv.hpp"
#include "../cuda/ggml_gemv.hpp"
#include "../cuda/ggml_prefill.hpp"
#include "../cuda/prefill_ops.hpp"
#include "../cuda/ops.hpp"
#include "../quant/exl3.hpp"
#include "../quant/fp16.hpp"

namespace xxq {

void GpuModel::gemv_exl3_ptrs(const uint16_t* tr, const uint16_t* suh, const uint16_t* svh, int kt,
                              int nt, int words16, const float* x, float* y, int round_half_out) {
    int n_in = kt * 16, n_out = nt * 16;
    cuda::exl3_gemv(tr, suh, svh, kt, nt, words16, x, n_in, y, n_out, 1, exl3_ws_, 0);
    if (round_half_out) cuda::round_half_f32(y, y, n_out);
}

void GpuModel::expert_gemv(const uint8_t* base, int layer, int proj, const float* x, float* y,
                           bool round_out) {
    const ModelConfig& cfg = W_.cfg;
    if (W_.source.format == ModelSource::Format::Gguf) {
        const GgufExpertLayout& el = W_.source.gguf_expert.at((size_t)layer);
        const int H = cfg.hidden_size, I = cfg.moe_intermediate_size;
        const int n_in = proj == 2 ? I : H;
        const int n_out = proj == 2 ? H : I;
        const uint32_t off = proj == 0 ? el.gate_off : (proj == 1 ? el.up_off : el.down_off);
        const int type = proj == 0 ? el.gate_type : (proj == 1 ? el.up_type : el.down_type);
        if (!cuda::ggml_gemv(base + off, type, x, y, n_out, n_in, 0))
            throw std::runtime_error("ggml_gemv unsupported expert projection");
        if (round_out && !W_.is_gguf) cuda::round_half_f32(y, y, n_out);
        return;
    }
    const ExpertLayout& L = W_.source.layout;
    const int H = cfg.hidden_size, I = cfg.moe_intermediate_size;
    const int kt = (proj == 2 ? I : H) / 16;
    const int nt = (proj == 2 ? H : I) / 16;
    uint64_t tr, su, sv;
    if (proj == 0) { tr = L.gate_trellis; su = L.gate_suh; sv = L.gate_svh; }
    else if (proj == 1) { tr = L.up_trellis; su = L.up_suh; sv = L.up_svh; }
    else { tr = L.down_trellis; su = L.down_suh; sv = L.down_svh; }
    auto u16 = [&](uint64_t off) { return reinterpret_cast<const uint16_t*>(base + off); };
    gemv_exl3_ptrs(u16(tr), u16(su), u16(sv), kt, nt, 64, x, y, round_out ? 1 : 0);
}

void GpuModel::dense_gemv(const LinearWeight& w, const float* x, float* y, bool round_half_out) {
    if (!w.valid()) throw std::runtime_error("invalid linear weight");
    if (w.is_exl3()) {
        const Exl3Ref& r = w.exl3;
        gemv_exl3_ptrs(exl3_ptr(w.section, r.trellis_off), exl3_ptr(w.section, r.suh_off),
                       exl3_ptr(w.section, r.svh_off), r.kt, r.nt, r.words16, x, y,
                       round_half_out ? 1 : 0);
        return;
    }
    if (w.is_ggml()) {
        const void* ptr = tensor_dev_ptr(w.t);
        if (!cuda::ggml_gemv(ptr, w.t.ggml_type, x, y, w.n_out, w.n_in, 0))
            throw std::runtime_error("ggml_gemv unsupported shape/type for " + w.t.name);
        if (round_half_out && !W_.is_gguf) cuda::round_half_f32(y, y, w.n_out);
        return;
    }
    const uint16_t* ptr = tensor_dev_u16(w.t);
    if (w.t.dtype != "F16" && w.t.dtype != "BF16") throw std::runtime_error("unsupported raw dtype " + w.t.dtype);
    cuda::matvec_raw_fast(ptr, w.t.dtype == "BF16", x, y, w.n_out, w.n_in, 0);
    if (round_half_out && !W_.is_gguf) cuda::round_half_f32(y, y, w.n_out);
}

void GpuModel::dense_gemv_rows(const LinearWeight& w, const float* x, int m, float* y,
                               bool round_out) {
    if (!w.valid()) throw std::runtime_error("invalid linear weight");
    if (w.is_exl3()) {
        const Exl3Ref& r = w.exl3;
        const int n_in = r.kt * 16, n_out = r.nt * 16;
        if (m <= 8) {
            if (m >= 2 && !exl3_multi_ws_) {
                exl3_multi_ws_bytes_ = cuda::exl3_gemv_workspace_bytes(8192, 8192, 8);
                cuda_ok(cudaMalloc(&exl3_multi_ws_, exl3_multi_ws_bytes_), "cudaMalloc exl3 multi ws");
                cuda_ok(cudaMemset(exl3_multi_ws_, 0, exl3_multi_ws_bytes_), "zero exl3 multi ws");
                vram_bytes_ += exl3_multi_ws_bytes_;
            }
            if (m >= 2 &&
                cuda::exl3_gemv_multi_exact(exl3_ptr(w.section, r.trellis_off),
                                            exl3_ptr(w.section, r.suh_off),
                                            exl3_ptr(w.section, r.svh_off), r.kt, r.nt, r.words16,
                                            x, n_in, y, n_out, m, exl3_multi_ws_, 0)) {
                if (round_out) cuda::round_half_f32(y, y, m * n_out);
                return;
            }
            for (int row = 0; row < m; ++row)
                gemv_exl3_ptrs(exl3_ptr(w.section, r.trellis_off), exl3_ptr(w.section, r.suh_off),
                               exl3_ptr(w.section, r.svh_off), r.kt, r.nt, r.words16,
                               x + (size_t)row * n_in, y + (size_t)row * n_out, round_out ? 1 : 0);
            return;
        }
        if (m >= 16 && m <= 4096 && n_in >= 128 && n_out % 128 == 0) {
            const size_t need = (size_t)m * (size_t)n_in * 2;
            if (!exl3_preh_dev_ || exl3_preh_bytes_ < need) {
                if (exl3_preh_dev_) { cudaFree(exl3_preh_dev_); vram_bytes_ -= exl3_preh_bytes_; }
                size_t cap = 20ull * 1024ull * 1024ull;
                if (cap < need) cap = (need + 4095) & ~(size_t)4095;
                cuda_ok(cudaMalloc(&exl3_preh_dev_, cap), "cudaMalloc exl3 preh scratch");
                exl3_preh_bytes_ = cap;
                vram_bytes_ += cap;
            }
            if (cuda::exl3_gemv_rows_preh(exl3_ptr(w.section, r.trellis_off),
                                          exl3_ptr(w.section, r.suh_off),
                                          exl3_ptr(w.section, r.svh_off), r.kt, r.nt, r.words16, x,
                                          n_in, y, n_out, m, round_out, exl3_ws_, exl3_preh_dev_, 0))
                return;
        }
        cuda::exl3_gemv_rows(exl3_ptr(w.section, r.trellis_off),
                             exl3_ptr(w.section, r.suh_off),
                             exl3_ptr(w.section, r.svh_off), r.kt, r.nt, r.words16, x, n_in, y,
                             n_out, m, round_out, exl3_ws_, 0);
        return;
    }
    if (w.is_ggml()) {
        const void* ptr = tensor_dev_ptr(w.t);
        if (m >= 16 && (w.n_in % 64) == 0 && (w.n_out % 2) == 0) {
            const size_t we = (size_t)w.n_out * (size_t)w.n_in;
            const size_t xe = (size_t)m * (size_t)w.n_in;
            const size_t mark = arena_used_;
            float* sc = alloc_f32((int)((we + xe + 1) / 2));
            uint16_t* wh = reinterpret_cast<uint16_t*>(sc);
            uint16_t* xh = wh + we;
            cuda::ggml_dequant_to_f16(ptr, w.t.ggml_type, (int)we, wh, 0);
            cuda::f32_to_f16_bits(x, xh, (int64_t)xe, 0);
            if (m < 192) cuda::f16_gemm_tc_small(xh, wh, y, m, w.n_out, w.n_in, 0);
            else cuda::f16_gemm_tc(xh, wh, y, m, w.n_out, w.n_in, 0);
            arena_used_ = mark;
            return;
        }
        if (!cuda::ggml_gemv_rows(ptr, w.t.ggml_type, x, m, w.n_in, y, w.n_out, 0))
            throw std::runtime_error("ggml_gemv_rows unsupported shape/type for " + w.t.name);
        if (round_out && !W_.is_gguf) cuda::round_half_f32(y, y, m * w.n_out);
        return;
    }
    const uint16_t* ptr = tensor_dev_u16(w.t);
    if (w.t.dtype != "F16" && w.t.dtype != "BF16") throw std::runtime_error("unsupported raw dtype " + w.t.dtype);
    const bool bf = w.t.dtype == "BF16";
    if (m <= 8) {
        cuda::matvec_raw_rows(ptr, bf, x, m, w.n_in, y, w.n_out, 0, 0.0f, 0);
        if (round_out && !W_.is_gguf) cuda::round_half_f32(y, y, m * w.n_out);
        return;
    }
    if (m >= 16 && (w.n_in % 32) == 0 && (w.n_out % 2) == 0) {
        const size_t we = (size_t)w.n_out * (size_t)w.n_in;
        const size_t xe = (size_t)m * (size_t)w.n_in;
        const size_t mark = arena_used_;
        float* sc = alloc_f32((int)((we + xe + 1) / 2));
        uint16_t* wh = reinterpret_cast<uint16_t*>(sc);
        uint16_t* xh = wh + we;
        if (bf) cuda::bf16_to_f16(ptr, wh, (int64_t)we, 0);
        else cuda_ok(cudaMemcpyAsync(wh, ptr, we * 2, cudaMemcpyDeviceToDevice, 0),
                     "f16 raw weight copy");
        cuda::f32_to_f16_bits(x, xh, (int64_t)xe, 0);
        if (m < 192) cuda::f16_gemm_tc_small(xh, wh, y, m, w.n_out, w.n_in, 0);
        else cuda::f16_gemm_tc(xh, wh, y, m, w.n_out, w.n_in, 0);
        arena_used_ = mark;
        return;
    }
    cuda::raw_gemm(ptr, bf, x, m, w.n_in, y, w.n_out, 0);
    if (round_out && !W_.is_gguf) cuda::round_half_f32(y, y, m * w.n_out);
}

void GpuModel::dense_gemv_rows_tensor(const TensorRef& t, const float* x, int m, float* y,
                                      bool round_out) {
    LinearWeight w;
    w.kind = LinearWeight::Kind::kRaw;
    w.n_out = (int)t.shape[0];
    w.n_in = (int)t.shape[1];
    w.section = t.section;
    w.t = t;
    dense_gemv_rows(w, x, m, y, round_out);
}

void GpuModel::dense_gemv_rows_pre(const LinearWeight& w, const float* x, const uint16_t* xh,
                                   int xh_nin, const uint16_t* w16, int m, float* y,
                                   bool round_out) {
    if (!w.valid()) throw std::runtime_error("invalid linear weight");
    if (m < 16 || (xh == nullptr && w16 == nullptr)) {
        dense_gemv_rows(w, x, m, y, round_out);
        return;
    }
    const bool ggml = w.is_ggml();
    const bool raw16 = w.is_raw() && (w.t.dtype == "F16" || w.t.dtype == "BF16");
    const bool align_ok = ggml ? ((w.n_in % 64) == 0 && (w.n_out % 2) == 0)
                               : ((w.n_in % 32) == 0 && (w.n_out % 2) == 0);
    if ((!ggml && !raw16) || !align_ok || (w16 != nullptr && !ggml)) {
        dense_gemv_rows(w, x, m, y, round_out);
        return;
    }
    const bool use_xh = xh != nullptr && xh_nin == w.n_in;
    const size_t we = (size_t)w.n_out * (size_t)w.n_in;
    const size_t xe = (size_t)m * (size_t)w.n_in;
    const size_t mark = arena_used_;
    uint16_t* wh = nullptr;
    if (w16 != nullptr) {
        wh = const_cast<uint16_t*>(w16);
    } else {
        float* sc = alloc_f32((int)((we + 1) / 2));
        wh = reinterpret_cast<uint16_t*>(sc);
        const void* ptr = tensor_dev_ptr(w.t);
        if (ggml)
            cuda::ggml_dequant_to_f16(ptr, w.t.ggml_type, (int)we, wh, 0);
        else if (w.t.dtype == "BF16")
            cuda::bf16_to_f16(ptr, wh, (int64_t)we, 0);
        else
            cuda_ok(cudaMemcpyAsync(wh, ptr, we * 2, cudaMemcpyDeviceToDevice, 0),
                     "f16 raw weight copy");
    }
    const uint16_t* xptr = use_xh ? xh : nullptr;
    if (!use_xh) {
        float* xs = alloc_f32((int)((xe + 1) / 2));
        uint16_t* xt = reinterpret_cast<uint16_t*>(xs);
        cuda::f32_to_f16_bits(x, xt, (int64_t)xe, 0);
        xptr = xt;
    }
    if (m < 192)
        cuda::f16_gemm_tc_small(xptr, wh, y, m, w.n_out, w.n_in, 0);
    else
        cuda::f16_gemm_tc(xptr, wh, y, m, w.n_out, w.n_in, 0);
    arena_used_ = mark;
}

void GpuModel::dense_gemv_rows_tensor_pre(const TensorRef& t, const float* x, const uint16_t* xh,
                                          int xh_nin, int m, float* y, bool round_out) {
    LinearWeight w;
    w.kind = LinearWeight::Kind::kRaw;
    w.n_out = (int)t.shape[0];
    w.n_in = (int)t.shape[1];
    w.section = t.section;
    w.t = t;
    dense_gemv_rows_pre(w, x, xh, xh_nin, nullptr, m, y, round_out);
}

bool GpuModel::dense_gemv_rows_gated_norm(const LinearWeight& w, const float* core,
                                          const float* gate, const void* norm_w, bool norm_bf16,
                                          int m, float* y, float eps, bool round_out,
                                          bool core_bf16) {
    if (!w.valid() || !w.is_exl3()) return false;  // callers fall back to separate norm + gemm
    const Exl3Ref& r = w.exl3;
    const int n_in = r.kt * 16, n_out = r.nt * 16;
    if (m < 16 || m > 4096 || n_in < 128 || n_out % 128 != 0) return false;
    const size_t need = (size_t)m * (size_t)n_in * 2;
    if (!exl3_preh_dev_ || exl3_preh_bytes_ < need) {
        if (exl3_preh_dev_) { cudaFree(exl3_preh_dev_); vram_bytes_ -= exl3_preh_bytes_; }
        size_t cap = 20ull * 1024ull * 1024ull;
        if (cap < need) cap = (need + 4095) & ~(size_t)4095;
        cuda_ok(cudaMalloc(&exl3_preh_dev_, cap), "cudaMalloc exl3 preh scratch fused");
        exl3_preh_bytes_ = cap;
        vram_bytes_ += cap;
    }
    return cuda::exl3_gemv_rows_preh_gated_norm(
        exl3_ptr(w.section, r.trellis_off), exl3_ptr(w.section, r.suh_off),
        exl3_ptr(w.section, r.svh_off), r.kt, r.nt, r.words16, core, gate, norm_w, norm_bf16, y,
        m, eps, round_out, exl3_ws_, exl3_preh_dev_, 0, core_bf16);
}

void GpuModel::dense_gemv_rows_pad(const LinearWeight& w, const float* x, int m, float* y,
                                   bool round_out) {
    if (m <= 0) return;
    if (!w.valid()) throw std::runtime_error("invalid linear weight");
    if (m == 1) { dense_gemv(w, x, y, round_out); return; }
    if (m < 8) {
        if (w.is_exl3()) {
            const Exl3Ref& r = w.exl3;
            const int n_in = r.kt * 16, n_out = r.nt * 16;
            float* xp = alloc_f32(8 * n_in);
            float* yp = alloc_f32(8 * n_out);
            cuda_ok(cudaMemsetAsync(xp, 0, (size_t)8 * n_in * sizeof(float), 0), "gemv pad memset");
            cuda_ok(cudaMemcpyAsync(xp, x, (size_t)m * n_in * sizeof(float),
                                    cudaMemcpyDeviceToDevice, 0), "gemv pad x");
            cuda::exl3_gemv_rows(exl3_ptr(w.section, r.trellis_off), exl3_ptr(w.section, r.suh_off),
                                 exl3_ptr(w.section, r.svh_off), r.kt, r.nt, r.words16, xp, n_in,
                                 yp, n_out, 8, round_out, exl3_ws_, 0);
            cuda_ok(cudaMemcpyAsync(y, yp, (size_t)m * n_out * sizeof(float),
                                    cudaMemcpyDeviceToDevice, 0), "gemv pad y");
            return;
        }
    }
    dense_gemv_rows(w, x, m, y, round_out);
}

}  // namespace xxq
