// Chunked-prefill helpers: batched raw F16/BF16 GEMM and batch elementwise/GDN-state kernels.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace xxq::cuda {

// y[m][n_out] = sum_i x[m][i] * W[n_out][i] with fp32 accumulation (W is raw F16 or BF16 row-major).
// Requires n_in % 32 == 0. x row stride = n_in, y row stride = n_out.
void raw_gemm(const uint16_t* w, bool bf16, const float* x, int m, int n_in, float* y, int n_out,
              cudaStream_t s = 0);

void expand_streams_batch(const float* emb, int m, float* streams, int H, int D, cudaStream_t s = 0);
void hc_mixed_batch(const float* normed, const float* g, float* mixed, int m, int H, int D,
                    cudaStream_t s = 0);
void hc_post_batch(const float* dinj, float* post, int m, int H, cudaStream_t s = 0);
void apply_streams_batch(float* streams, const float* post, const float* y, int m, int H, int D,
                         cudaStream_t s = 0);

void gdn_beta_g_batch(const float* b, const float* a, const uint16_t* dt_bias,
                      const uint16_t* a_log, float* beta, float* g, int m, int nv,
                      cudaStream_t s = 0);
// Sequential conv-state update over m tokens in one launch (exact per-token bf16 state updates).
void gdn_conv_chunk(const float* qkv, const uint16_t* conv_w, uint16_t* state, float* conv_out,
                    int m, int channels, int K, cudaStream_t s = 0);
// Sequential recurrence over m tokens with the fp16 state block resident in shared memory (exact
// per-token fp16 load/store and bf16 RZ output). Requires kd == 128.
void gdn_recurrence_chunk(const float* conv_out, const float* g, const float* beta, uint16_t* state,
                          float* core_out, int m, int nk, int nv, int kd, int vd,
                          cudaStream_t s = 0);

// MoE chunk routing: one thread per token; same top-K/tie/softmax-hval logic as moe_route_kernel.
void moe_route_batch(const float* logits, int m, int E, int K, int32_t* sel, float* rw,
                     cudaStream_t s = 0);
// Chunk finalize: routed sum in selection order via assignment-row map, plus shared*gate sigmoid.
void moe_weighted_finalize_chunk(const float* dy_all, const int32_t* sel_assign, const float* rw,
                                 const float* shared_down, const float* shared_logit, float* out,
                                 int m, int H, int K, cudaStream_t s = 0);

}  // namespace xxq::cuda
