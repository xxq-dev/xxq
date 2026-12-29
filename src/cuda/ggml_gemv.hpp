// CUDA kernels for GGML-quantized matrix-vector products (fp32 accumulation).
//
// Weight layout: row-major [n_out][n_in], n_in contiguous, quantized with the GGML block types
// understood by src/ggml/ggml_quant.{hpp,cpp}. Dequantization is bit-exact with that CPU
// reference (dequantized fp32 values have identical bit patterns); see src/cuda/ggml_gemv.cu.
//
// Deterministic accumulation order: for every output row, each of the 32 lanes accumulates its
// own partial sum over blocks in increasing block index and elements in the type's fixed lane
// element order, then the warp reduces with a fixed shuffle tree (offsets 16, 8, 4, 2, 1).
// ggml_gemv and ggml_gemv_rows use the same per-row order, so each row result is bit-identical
// between single-row and multi-row calls (and independent of m). This order differs from the
// CPU dot_row's single sequential accumulator, so compare against CPU with ~1e-4 relative
// tolerance.
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace xxq::cuda {

// Device-to-device dequantization of n_elems values to IEEE half bit patterns (round-to-nearest-
// even), matching dequant_row() from src/ggml/ggml_quant.cpp then an IEEE fp32->fp16 conversion.
// n_elems must be a positive multiple of the type's block element count (any value for scalar
// types); unsupported types, invalid geometry, null pointers or misaligned pointers are ignored.
// Alignment: dst must be 2-byte aligned; src must satisfy the type's alignment requirement listed
// below for ggml_gemv (F32: 4 bytes; F16/BF16 and all block types except Q4_K/Q5_K: 2 bytes;
// Q4_K/Q5_K: 8 bytes).
void ggml_dequant_to_f16(const void* src, int type, int n_elems, uint16_t* dst,
                         cudaStream_t s = 0);
// Batched dequantization: n_mats matrices with identical type/geometry in one launch.
struct GgmlDequantMat {
    const void* src;
    void* dst;
};
bool ggml_dequant_multi_to_f16(const GgmlDequantMat* mats, int n_mats, int type, int n_elems,
                              cudaStream_t s = 0);

// Single row GEMV: y[n_out] = W[n_out, n_in] * x[n_in], x is fp32, y is fp32.
// Returns false (without launching) on unsupported type, invalid shape/geometry, null pointers
// or unsatisfied alignment. Alignment: x and y 4 bytes; w per-type alignment above (x 16 bytes
// enables vectorized activation loads, otherwise the kernel falls back to scalar loads).
bool ggml_gemv(const void* w, int type, const float* x, float* y, int n_out, int n_in,
               cudaStream_t s = 0);

// Multi-row GEMV: Y[m][n_out] = X[m][n_in] * W[n_out][n_in]^T, x row stride n_in, y row stride
// n_out. Weights are read once per chunk of up to 8 input rows and reused for all rows in the
// chunk; each output row matches ggml_gemv bit-for-bit. m >= 1, n_out >= 1, n_in > 0.
bool ggml_gemv_rows(const void* w, int type, const float* x, int m, int n_in, float* y, int n_out,
                    cudaStream_t s = 0);

// Convert n fp32 values to IEEE half bit patterns (round-to-nearest-even).
void f32_to_f16_bits(const float* src, uint16_t* dst, int64_t n_elems, cudaStream_t s = 0);

// Grouped decode MoE helpers (K <= 16 experts): fuse gate/up GEMV + SiLU multiply and batch the
// expert down GEMV into one launch per projection. Each per-expert result is bit-identical to
// ggml_gemv() on that expert, and act[e][r] matches silu_mul_f32(gate, up) on fp32 arrays.
struct GgmlGroupedGateUp {
    const void* gate[16];
    const void* up[16];
    float* act[16];  // [n_out] per expert
    const float* x[16];
    int n_in;
    int n_out;
};
struct GgmlGroupedDown {
    const void* down[16];
    const float* x[16];  // [n_in] per expert
    float* y[16];        // [n_out] per expert
    int n_in;
    int n_out;
};
bool ggml_moe_gate_up_silu_grouped( const GgmlGroupedGateUp& p, int n_expert, int type,
                                   cudaStream_t s = 0);
bool ggml_moe_down_grouped(const GgmlGroupedDown& p, int n_expert, int type,
                           cudaStream_t s = 0);
// Fused GGUF hyper-connection decode helpers. down+inject share the normed input and write the
// SiLU-scaled down output and (optionally) post=2*sigmoid(inject/H) in one launch; up+mixed
// computes the H*D up rows and reduces them into the D mixed output in one launch. Both preserve
// the single-row ggml_gemv accumulation order (bit-identical per row).
bool ggml_hc_down_inject(const void* w_down, int n_down, const void* w_inject, int n_inject,
                         const float* x, int n_in, int type, float* dm, float* post, bool do_silu,
                         float silu_div, bool do_post, float post_div, cudaStream_t s = 0);
bool ggml_hc_up_mixed(const void* w_up, int type, const float* dm, const float* normed,
                      float* mixed, int H, int D, int rank, cudaStream_t s = 0);

}  // namespace xxq::cuda
