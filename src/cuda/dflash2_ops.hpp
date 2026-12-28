// CUDA ops for DFlash2 block-diffusion speculative drafting (BF16 weights, FP32 residual/accum).
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace xxq::dflash2 {

// Convert between FP32 and raw BF16 bits.
void f32_to_bf16(const float* src, uint16_t* dst, int64_t n, cudaStream_t s = 0);
void bf16_to_f32(const uint16_t* src, float* dst, int64_t n, cudaStream_t s = 0);

// BF16 linear: Y[M, N] = X[M, K] * W[N, K]^T (FP32 accumulation).
// Uses warp-coalesced BF16 GEMM for small M (<= 16) and xxq::vision::bf16_gemm_tc for larger M.
void bf16_linear(const uint16_t* x_bf16, const uint16_t* w_bf16, float* y_f32,
                 int M, int N, int K, cudaStream_t s = 0);

// RMSNorm: y = (x * rsqrt(mean(x^2) + eps)) * w (BF16 weight, optional FP32 and/or BF16 outputs).
void rms_norm(const float* x, const uint16_t* w_bf16, float* y_f32, uint16_t* y_bf16,
              int rows, int dim, float eps, cudaStream_t s = 0);

// Two-tap causal grouped dynamic convolution along a single block's rows [0..rows-1].
// out[t,c] = (base[c] + dyn[t,c/g]) * x[t,c] + (t>0 ? (base[H+c] + dyn[t,G+c/g]) * x[t-1,c] : 0)
// dyn_row_off lets post-sublayer conv pass 2*G and base_off pass 2*H.
// If add_to_out is true, accumulates into out_f32 (ignores out_bf16); otherwise overwrites out_f32 / out_bf16.
void dyn_conv2(const float* x_f32, const float* dyn_f32, int ld_dyn, int dyn_col_off,
               const uint16_t* base_bf16, int base_off,
               float* out_f32, uint16_t* out_bf16, bool add_to_out,
               int rows, int H, int group, cudaStream_t s = 0);

// SiLU(gate) * up -> BF16 (and optional FP32) for DFlash2 SwiGLU MLP.
void silu_mul_bf16(const float* gate_f32, const float* up_f32, uint16_t* out_bf16, int64_t n,
                   cudaStream_t s = 0);

// QK RMSNorm + NeoX RoPE (full head_dim, theta) + ring KV store (BF16).
// q_in may be null (context KV write mode). K/V written at (pos0 + t) % ring_cap.
void qk_norm_rope_store(const float* q_in, const float* k_in, const float* v_in,
                        const uint16_t* q_norm_bf16, const uint16_t* k_norm_bf16,
                        float* q_out, uint16_t* k_ring_bf16, uint16_t* v_ring_bf16,
                        int64_t pos0, int rows, int n_head, int n_kv, int head_dim,
                        int ring_cap, float eps, float rope_theta, cudaStream_t s = 0);

// Non-causal sliding-window GQA attention over BF16 ring KV cache.
// Every query t in [0, B) attends to p in [max(min_pos, pos0 + t - window + 1), pos0 + B - 1].
void gqa_window_attn_bf16(const float* q_f32, const uint16_t* k_ring_bf16, const uint16_t* v_ring_bf16,
                          uint16_t* out_bf16, int64_t pos0, int B, int n_head, int n_kv,
                          int head_dim, int ring_cap, int window, int64_t min_pos,
                          cudaStream_t s = 0);

// Per-row exact log-softmax + top-K selection over vocab logits [n_rows, vocab].
// Outputs cand_ids[n_rows, top_k] and cand_lp[n_rows, top_k] (log probabilities).
void row_topk_logprobs(const float* logits_f32, int n_rows, int vocab, int top_k,
                       int32_t* cand_ids, float* cand_lp, cudaStream_t s = 0);

// Greedy DFlash2 candidate-path selector walk on GPU (pred/succ may be pinned host-mapped BF16).
// For pos = 0..n_pos-1: score(j) = cand_lp[pos,j] + dot(pred[prev] * h_sel[pos], succ[cand_ids[pos,j]]).
void candidate_path_argmax(const int32_t* cand_ids, const float* cand_lp, const float* h_sel_f32,
                           const uint16_t* pred_bf16, const uint16_t* succ_bf16,
                           int32_t anchor_id, int n_pos, int top_k, int rank,
                           int32_t* out_ids, cudaStream_t s = 0);

}  // namespace xxq::dflash2
