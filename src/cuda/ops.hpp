// Original CUDA ops for the xxq engine (non-GEMM elementwise/reduction kernels).
// All activations are fp32 buffers whose values are rounded to the model's half/bf16 boundary
// where the checkpoint path does so; weights stay raw in their packed dtype in device memory.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace xxq::cuda {

void check_cuda(cudaError_t e, const char* what);

void copy_f32(float* dst, const float* src, int n, cudaStream_t s = 0);
void round_half_f32(float* dst, const float* src, int n, cudaStream_t s = 0);  // dst may alias src

// Raw F16/BF16 row-major weight matrix [n_out, n_in] times fp32 vector x.
void matvec_raw(const uint16_t* w, bool bf16, const float* x, float* y, int n_out, int n_in,
                cudaStream_t s = 0);

// RMSNorm rows (weight rows cycled by row % groups), raw F16/BF16 weight.
// order 0: (x * (w + bias)) * rsqrt(mean+eps); order 1: (x * rsqrt) * (w + bias).
void rms_norm(const float* x, const uint16_t* w, bool w_bf16, float* y, int rows, int dim, int groups,
              float bias, float eps, int order, bool round_half, cudaStream_t s = 0);

// Sigmoid-gated RMSNorm over rows: y = half(((x * w) * rmf) * sigmoid(gate)).
void gated_rms_norm_sigmoid(const float* x, const uint16_t* w_bf16, const float* gate, float* y,
                            int rows, int dim, float eps, cudaStream_t s = 0);
void gated_rms_norm_sigmoid_f16(const float* x, const uint16_t* w_bf16, const float* gate,
                                uint16_t* y, int rows, int dim, float eps, cudaStream_t s = 0);

// Partial NEOX rope on half-rounded fp32 values (rounds outputs to half values).
void rope_apply(const float* in, float* out, int n_heads, int head_dim, int rotary_dim, int64_t pos,
                const float* inv_freq, const int32_t* mrope = nullptr, cudaStream_t s = 0);

// Fused RMSNorm(+bias) + partial NEOX rope (rope.cu ordering x*rmf*(w+bias)).
void norm_rope_fused(const float* raw, float* out, int n_heads, int head_dim, int rotary_dim,
                     const uint16_t* norm_w_bf16, float bias, float eps, int64_t pos,
                     const float* inv_freq, const int32_t* mrope = nullptr, cudaStream_t s = 0);

void deinterleave_qg(const float* qg, float* q, float* g, int heads, int head_dim, cudaStream_t s = 0);

// PLE fast-path ops.
void ple_gate(const float* key_n, const float* query_n, const float* value, float* gated, int H,
              int D, float gate_scale, cudaStream_t s = 0);
void ple_conv_step(const uint16_t* conv_w_f16, uint16_t* state_bits, const float* normed,
                   const float* gated, float* streams, int channels, int win, int dilation,
                   cudaStream_t s = 0);

// GDN decode ops.
void gdn_conv_step(const float* qkv, const uint16_t* conv_w_bf16, uint16_t* state_bits,
                   float* conv_out, int channels, int K, cudaStream_t s = 0);
void gdn_beta_g(const float* b, const float* a, const uint16_t* dt_bias_bf16,
                const uint16_t* a_log_bf16, float* beta, float* g, int nv, cudaStream_t s = 0);
void gdn_recurrence(const float* conv_out, const float* g, const float* beta, uint16_t* state_fp16,
                    float* core_out, int nk, int nv, int kd, int vd,
                    bool vhead_interleaved = false, cudaStream_t s = 0);
void silu_mul_half(const float* gate, const float* up, float* act, int n, cudaStream_t s = 0);
void silu_mul_f32(const float* gate, const float* up, float* act, int n, cudaStream_t s = 0);
// Gate/up/act stored as FP16-exact values (gate/up outputs were half-rounded and act is half-rounded),
// so the compact half variant is bit-identical to silu_mul_half on the corresponding float buffers.
void silu_mul_half_h2h(const uint16_t* gate, const uint16_t* up, uint16_t* act, int n,
                       cudaStream_t s = 0);

// GatedResidual helpers.
void hc_mixed(const float* normed, const float* g, float* mixed, int H, int D, cudaStream_t s = 0);
void hc_post(const float* dinj, float* post, int H, cudaStream_t s = 0);
void silu_div(const float* in, float* out, int n, float div, cudaStream_t s = 0);
void apply_streams(float* streams, const float* post, const float* y, int H, int D,
                   cudaStream_t s = 0);
void expand_streams(const float* emb, float* streams, int H, int D, cudaStream_t s = 0);

// MoE helpers.
void moe_route(const float* logits, int E, int K, int32_t* sel, float* weights, cudaStream_t s = 0);
// Same routing, but after all outputs are issued to (mapped host) memory writes done_flag=1 with a
// system-scope fence so a polling host thread can consume sel/weights without a stream sync.
void moe_route_mapped(const float* logits, int E, int K, int32_t* sel, float* weights,
                      int* done_flag, cudaStream_t s = 0);
void weighted_add(float* acc, const float* src, float weight, int n, cudaStream_t s = 0);
void moe_finalize(const float* routed, const float* shared, const float* shared_logit, float* out,
                  int H, cudaStream_t s = 0);
// Fused grouped-MoE finalize: routed = sum_k rw[k] * dy[k] in selection order, then + shared*sigmoid.
void moe_weighted_finalize_grouped_multi(const float* dy_all, const float* rw,
                                          const float* shared, const float* shared_logit,
                                          float* out, int m, int H, int K, cudaStream_t s = 0);
void moe_weighted_finalize_grouped(const float* dy_all, const float* rw, const float* shared,
                                   const float* shared_logit, float* out, int H, int K,
                                   cudaStream_t s = 0);

// QSA attention/indexer helpers.
void qsa_attend_single_v(const float* v, float* o_pre, int q_heads, int kv_heads, int head_dim,
                         cudaStream_t s = 0);
// Greedy argmax over float logits (lowest index on exact ties, matching sequential CPU argmax).
// Requires scratch >= m * 256 * (sizeof(float) + sizeof(int32_t)); out_dev gets m indices.
constexpr int kArgmaxBlocks = 256;
void argmax_rows(const float* logits, int m, int n, int32_t* out_dev, float* scratch, cudaStream_t s = 0);
void sigmoid_gate_mul_half(float* o, const float* g, int n, cudaStream_t s = 0);
void sigmoid_gate_mul_f16(const float* o, const float* g, uint16_t* dst, int n,
                          cudaStream_t s = 0);
void store_half_bits(const float* src, uint16_t* dst, int n, cudaStream_t s = 0);
// Direct host-mapped planar KV helpers (fp16 K/V block layout: [block][4xK][4xV]).
void store_half_planar_kv(const float* k_src, const float* v_src, uint16_t* k_dst,
                          uint16_t* v_dst, int kv_dim, cudaStream_t s = 0);
void kv_gather_planar(const uint16_t* kv_map, int64_t slot_block_base, const int32_t* indices,
                      int n_tokens, uint16_t* k_out, uint16_t* v_out, int kv_dim, cudaStream_t s = 0);
// Opt-in int8 KV helpers (per token, per kv-head: symmetric absmax scale, K/V round from half).
// kv_dim must be kv_heads * 256; token-major rows are kv_dim bytes for K/V and kv_heads floats
// for scales. Planar blocks are [4xK int8][4xV int8][4x(K f32 scales, V f32 scales)].
void quantize_kv_half_to_q8(const uint16_t* k_rows, const uint16_t* v_rows, int8_t* kq,
                            int8_t* vq, uint16_t* k_scale, uint16_t* v_scale, int m, int kv_dim,
                            int kv_heads, cudaStream_t s = 0);
void quantize_kv_f32_to_q8(const float* k_rows, const float* v_rows, int8_t* kq, int8_t* vq,
                           uint16_t* k_scale, uint16_t* v_scale, int m, int kv_dim, int kv_heads,
                           cudaStream_t s = 0);
void store_q8_planar_token(const int8_t* k_row, const int8_t* v_row, const uint16_t* k_scale,
                           const uint16_t* v_scale, void* kv_block, int loc, int kv_dim,
                           int kv_heads, cudaStream_t s = 0);
void kv_gather_planar_q8(const void* kv_map, int64_t slot_block_base, const int32_t* indices,
                         int n_tokens, int8_t* k_out, int8_t* v_out, uint16_t* k_scale_out,
                         uint16_t* v_scale_out, int kv_dim, int kv_heads, cudaStream_t s = 0);
// Reuse rows from two previous selections' VRAM slabs, fetching only new tokens from host-mapped KV.
void kv_gather_planar_q8_cached(const void* kv_map, int64_t slot_block_base,
                                const int32_t* indices, int n_tokens,
                                const int32_t* prev0_idx, int prev0_n,
                                const int8_t* prev0_k, const int8_t* prev0_v,
                                const uint16_t* prev0_ks, const uint16_t* prev0_vs,
                                const int32_t* prev1_idx, int prev1_n,
                                const int8_t* prev1_k, const int8_t* prev1_v,
                                const uint16_t* prev1_ks, const uint16_t* prev1_vs,
                                int8_t* k_out, int8_t* v_out, uint16_t* k_scale_out,
                                uint16_t* v_scale_out, int32_t* out_idx, int kv_dim,
                                int kv_heads, cudaStream_t s = 0);
void kv_gather_planar_q8_indirect(const void* kv_map, int64_t slot_block_base,
                                  const int32_t* indices, const int32_t* n_tokens_dev,
                                  int max_tokens, int8_t* k_out, int8_t* v_out,
                                  uint16_t* k_scale_out, uint16_t* v_scale_out,
                                  int kv_dim, int kv_heads, cudaStream_t s = 0);
void qsa_plan_gather_m2(const int32_t* sel0, const int32_t* sel1, int ksel,
                        int nb0, int tail0, int nb1, int tail1, int cr,
                        int32_t* new_toks_out, int32_t* new_cnt_out, int32_t* r1_remap_out,
                        cudaStream_t s = 0);
void attn_scores_q8(const float* q, const int8_t* kq_cache, const uint16_t* k_scale,
                    const int32_t* indices, int n_tokens, int kv_dim, int n_q_heads,
                    int n_kv_heads, int head_dim, float scale, float* scores, cudaStream_t s = 0);
void attn_pv_q8(const float* probs, const int8_t* vq_cache, const uint16_t* v_scale,
                const int32_t* indices, int n_tokens, int kv_dim, int n_q_heads, int n_kv_heads,
                int head_dim, float* out_pre_half, cudaStream_t s = 0);
void pool_mean4(const uint16_t* raw_block, float* mean_rounded, int dim, cudaStream_t s = 0);
void qsa_block_scores(const float* q_idx, const uint16_t* pooled, int nb, int ih, int id, float scale,
                      float* scores, cudaStream_t s = 0);
// Shared-pooled 2-row variant for MTP verify (reads pooled[] once for both rows; nb1 in {nb0, nb0+1}).
void qsa_block_scores_m2(const float* q_idx0, const float* q_idx1, const uint16_t* pooled,
                         int nb0, int nb1, int ih, int id, float scale,
                         float* scores0, float* scores1, cudaStream_t s = 0);
// Batched prefill variants: process a contiguous range of query tokens (row -> pos_base+row).
void qsa_block_scores_batch(const float* q_idx_base, int q_stride, const uint16_t* pooled,
                            float* scores, int64_t pos_base, int rows, int score_stride, int ih,
                            int id, float scale, int cr, cudaStream_t s = 0);
void qsa_topk_blocks_batch(const float* scores, int32_t* sel_out, int64_t pos_base, int rows,
                           int score_stride, int K, int cr, cudaStream_t s = 0);
void qsa_expand_indices_batch(const int32_t* sel_blocks, int32_t* indices_out, int64_t pos_base,
                              int rows, int cr, int K, int nmax, cudaStream_t s = 0);
void qsa_topk_blocks(const float* scores, int nb, int K, int32_t* sel_out, cudaStream_t s = 0);
void qsa_expand_indices(const int32_t* sel_blocks, int k, int nb, int visible, int cr,
                        int32_t* indices_out, int nsel, cudaStream_t s = 0);
void attn_scores(const float* q, const uint16_t* k_cache, const int32_t* indices, int n_tokens,
                 int kv_dim, int n_q_heads, int n_kv_heads, int head_dim, float scale, float* scores,
                 cudaStream_t s = 0);
void attn_softmax(const float* scores, float* probs, int n_tokens, int n_heads, cudaStream_t s = 0);
void attn_pv(const float* probs, const uint16_t* v_cache, const int32_t* indices, int n_tokens,
             int kv_dim, int n_q_heads, int n_kv_heads, int head_dim, float* out_pre_half,
             cudaStream_t s = 0);

}  // namespace xxq::cuda
