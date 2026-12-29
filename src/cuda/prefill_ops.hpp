// Chunked-prefill helpers: batched raw F16/BF16 GEMM and batch elementwise/GDN-state kernels.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace xxq::cuda {

// y[m][n_out] = sum_i x[m][i] * W[n_out][i] with fp32 accumulation (W is raw F16 or BF16 row-major).
// Requires n_in % 32 == 0. x row stride = n_in, y row stride = n_out.
void raw_gemm(const uint16_t* w, bool bf16, const float* x, int m, int n_in, float* y, int n_out,
              cudaStream_t s = 0);
// Fused HC up-GEMM + hc_mixed_batch epilogue (H=4, D=2048, n_in multiple of 8, m>=64).
void raw_gemm_up_mixed(const uint16_t* w, bool bf16, const float* x, const float* normed,
                       float* mixed, int m, int n_in, int H, int D, cudaStream_t s = 0);
// Fused HC RMSNorm + inject projection (H=4, D=2048) with bit-exact reductions.
void hc_rmsnorm_inject_fused(const float* streams, const void* wnorm, bool wn_bf16,
                             const void* winj, bool wi_bf16, float* normed, float* dinj,
                             int m, float eps, cudaStream_t s = 0);
// Tensor-core HC path helpers (fixed H=4, D=2048, rank=256). Weight conversion BF16->F16
// into caller scratch, RMSNorm+inject writing half normed scratch, down+silu, fused up+mixed.
void hc_tc_convert_weight(const void* src, bool src_bf16, void* dst, int num_elems,
                          cudaStream_t s = 0);
void hc_tc_rmsnorm_inject_half(const float* streams, int m, const void* wnorm, bool wn_bf16,
                               const void* winj, bool wi_bf16, void* normed16, float* dinj,
                               float eps, cudaStream_t s = 0);
void hc_tc_apply_rmsnorm_inject_half(float* streams, const float* post, const float* y, int m,
                                     const void* wnorm, bool wn_bf16, const void* winj,
                                     bool wi_bf16, void* normed16, float* dinj, float eps,
                                     cudaStream_t s = 0);
void hc_tc_down_silu(const void* normed16, const void* down16, void* dm16, int m,
                     bool fp16_accum, cudaStream_t s = 0);
void hc_tc_up_mixed(const void* dm16, const void* up16, const void* normed16, float* mixed,
                    int m, bool fp16_accum, cudaStream_t s = 0);

// Single-row raw F16/BF16 row-major matvec (decode path): one warp per output row, vectorized
// 8-element uint4 weight loads, fp32 accumulation. Requires n_in % 8 == 0 and 16B-aligned w/x.
void matvec_raw_fast(const uint16_t* w, bool bf16, const float* x, float* y, int n_out, int n_in,
                     cudaStream_t s = 0);
// Fused HC decode kernels (exact per-row FMA order matching matvec_raw_fast_epi / hc_mixed).
// hc_down_inject_decode computes dm[0..rank-1] = silu(dot(w_down, x)/H) and optionally
// post[0..H-1] = 2*sigmoid(dot(w_inj, x)/H) in a single launch.
void hc_down_inject_decode(const uint16_t* w_down, bool down_bf16,
                           const uint16_t* w_inj, bool inj_bf16,
                           const float* normed, float* dm, float* post,
                           int rank, int H, int n_in, cudaStream_t s = 0);
// hc_up_mixed_decode computes mixed[d] = hval(sum_h sigmoid(dot(w_up[h*D+d], dm)) * normed[h*D+d] / H)
// in a single launch with dm staged in shared memory (no intermediate g buffer).
void hc_up_mixed_decode(const uint16_t* w_up, bool up_bf16,
                        const float* dm, const float* normed, float* mixed,
                        int rank, int H, int D, cudaStream_t s = 0);
// Multi-row (m <= 8) fused HC verify kernels (exact per-row FMA order matching matvec_raw_rows).
void hc_down_inject_multi(const uint16_t* w_down, bool down_bf16,
                          const uint16_t* w_inj, bool inj_bf16,
                          const float* normed, float* dm, float* post,
                          int m, int rank, int H, int n_in, cudaStream_t s = 0);
void hc_up_mixed_multi(const uint16_t* w_up, bool up_bf16,
                       const float* dm, const float* normed, float* mixed,
                       int m, int rank, int H, int D, cudaStream_t s = 0);
// Fused MoE router + shared-expert gate matvec (exact per-row FMA order matching matvec_raw_fast).
void moe_gate_shared_gate_decode(const uint16_t* w_gate, bool gate_bf16,
                                 const uint16_t* w_sgate, bool sgate_bf16,
                                 const float* x, float* logits, float* sgate_out,
                                 int E, int n_in, cudaStream_t s = 0);
// Exact-order multi-row variant of matvec_raw_fast (per-row FMA order identical to single-row kernel).
void matvec_raw_rows(const uint16_t* w, bool bf16, const float* x, int m, int n_in, float* y,
                     int n_out, int epilogue = 0, float param = 0.0f, cudaStream_t s = 0);
// epilogue: 0 plain, 1 silu(acc/param), 2 2*sigmoid(acc/param).
void matvec_raw_fast_epi(const uint16_t* w, bool bf16, const float* x, float* y, int n_out,
                         int n_in, int epilogue, float param, cudaStream_t s = 0);
// Fused GDN in_proj_b + in_proj_a matvecs and beta/g activation in one kernel.
void gdn_ba_fused(const uint16_t* wb, const uint16_t* wa, bool bf16, const uint16_t* dt_bias,
                  const uint16_t* a_log, const float* x, float* beta, float* gv, int n_out,
                  int n_in, cudaStream_t s = 0);
// Variant for GGUF checkpoints: ssm_a is F32 and already stores -exp(A_log).
void gdn_ba_fused_f32a(const uint16_t* wb, const uint16_t* wa, bool bf16,
                       const uint16_t* dt_bias, const float* a_neg, const float* x, float* beta,
                       float* gv, int n_out, int n_in, cudaStream_t s = 0);

void expand_streams_batch(const float* emb, int m, float* streams, int H, int D, cudaStream_t s = 0);
void hc_mixed_batch(const float* normed, const float* g, float* mixed, int m, int H, int D,
                    cudaStream_t s = 0);
void hc_post_batch(const float* dinj, float* post, int m, int H, cudaStream_t s = 0);
void apply_streams_batch(float* streams, const float* post, const float* y, int m, int H, int D,
                         cudaStream_t s = 0);

void gdn_beta_g_batch(const float* b, const float* a, const uint16_t* dt_bias,
                      const uint16_t* a_log, float* beta, float* g, int m, int nv,
                      cudaStream_t s = 0);
void gdn_beta_g_batch_f32a(const float* b, const float* a, const uint16_t* dt_bias,
                           const float* a_neg, float* beta, float* g, int m, int nv,
                           cudaStream_t s = 0);
// Sequential conv-state update over m tokens in one launch (exact per-token bf16 state updates).
void gdn_conv_chunk(const float* qkv, const uint16_t* conv_w, uint16_t* state, float* conv_out,
                    int m, int channels, int K, cudaStream_t s = 0);
void gdn_conv_chunk_bf16(const float* qkv, const uint16_t* conv_w, uint16_t* state,
                         uint16_t* conv_out, int m, int channels, int K, cudaStream_t s = 0);
void gdn_norm_qk_inv_bf16(const uint16_t* conv_out, float* qinv, float* kinv, int m, int nk,
                          int nv, int kd, cudaStream_t s = 0);
// Exact per-token gdn_ba_fused over m tokens (same per-row FMA order, shared weight reads).
void gather_rows_f32(const float* src, int dim, const int32_t* idx, float* dst, int n_rows,
                     cudaStream_t s = 0);
void gdn_ba_fused_batch(const uint16_t* wb, const uint16_t* wa, bool bf16,
                        const uint16_t* dt_bias, const uint16_t* a_log, const float* x, int m,
                        float* beta, float* gv, int n_out, int n_in, cudaStream_t s = 0);
void gdn_ba_fused_batch_f32a(const uint16_t* wb, const uint16_t* wa, bool bf16,
                             const uint16_t* dt_bias, const float* a_neg, const float* x, int m,
                             float* beta, float* gv, int n_out, int n_in, cudaStream_t s = 0);
// Exact single-token-order recurrence over m rows (128-thread block per value head).
void gdn_recurrence_chunk_exact(const float* conv_out, const float* g, const float* beta,
                                uint16_t* state, float* core_out, int m, int nk, int nv, int kd,
                                int vd, bool vhead_interleaved = false, cudaStream_t s = 0);
// Sequential recurrence over m tokens with the fp16 state block resident in shared memory (exact
// per-token fp16 load/store and bf16 RZ output). Requires kd == 128.
void gdn_recurrence_chunk(const float* conv_out, const float* g, const float* beta, uint16_t* state,
                          float* core_out, int m, int nk, int nv, int kd, int vd,
                          bool vhead_interleaved = false, cudaStream_t s = 0);
void gdn_recurrence_chunk_wy(const float* conv_out, const float* g, const float* beta,
                             uint16_t* state, float* core_out, int m, int nk, int nv, int kd,
                             int vd, bool vhead_interleaved = false, cudaStream_t s = 0);
void gdn_recurrence_chunk_wy_bf16(const uint16_t* conv_out, const float* qinv, const float* kinv,
                                  const float* g, const float* beta, uint16_t* state,
                                  float* core_out, int m, int nk, int nv, int kd, int vd,
                                  bool core_packed, bool vhead_interleaved = false,
                                  cudaStream_t s = 0);

// MTP probe helpers: flattened RMSNorm (optional early half-round of normalized x) and broadcast add.
void mtp_norm_flat(const float* x, const void* w, bool w_bf16, float* y, int dim, float eps,
                   bool early_round, bool w_add_one, cudaStream_t s = 0);
void mtp_norm_flat_batch(const float* x, const void* w, bool w_bf16, float* y, int rows, int dim,
                         float eps, bool early_round, bool w_add_one, cudaStream_t s = 0);
// h layout [m][H][D]; out[t][h][d] = h[t][h][d] + emb[t][d]
void mtp_add_broadcast_batch(const float* h, const float* emb, float* out, int m, int H, int D,
                             cudaStream_t s = 0);
// Store m fp16 K/V rows (row-major [m][kv_dim]) into a planar host-mapped block KV map at pos0.
void store_kv_planar_batch(const void* k_rows, const void* v_rows, void* kv_map, int64_t pos0,
                           int m, int kv_dim, cudaStream_t s = 0);
// Store m int8 K/V rows + per-(token,kv-head) f32 scales into a planar q8 block KV map at pos0.
void store_kv_planar_batch_q8(const int8_t* k_rows, const int8_t* v_rows,
                              const uint16_t* k_scales, const uint16_t* v_scales, void* kv_map,
                              int64_t pos0, int m, int kv_dim, int kv_heads,
                              cudaStream_t s = 0);
// Advance PLE conv state only (no stream/gated output) using a token's normed vector.
void ple_conv_push(uint16_t* state, const float* normed, int channels, int win, cudaStream_t s = 0);
// Capture half-rounded raw indexer rows from qk_all (stride qk_stride, offset ih*id) for verify replay.
void capture_index_raw_rows(const float* qk_all, int m, int qk_stride, int ih, int id,
                            uint16_t* out_rows, cudaStream_t s = 0);
// Restore raw_block slots for accepted tokens positions pos0..pos0+k-1 from captured half rows.
void restore_index_raw_slots(const uint16_t* rows, int k, int64_t pos0, int cr, int id,
                             uint16_t* raw_block, cudaStream_t s = 0);
void mtp_add_broadcast(const float* h, const float* emb, float* out, int rows, int dim,
                       cudaStream_t s = 0);

// Batched QSA prefill preparation: q/k/v norm+rope and pooled block mean/norm/rope.
void qsa_q_prep_batch(const float* qg_all, float* qrope_all, float* gg_all,
                      const void* q_norm, bool norm_bf16, int64_t pos0, int m, int qh,
                      float eps, const float* inv_freq, const int32_t* mrope = nullptr,
                      cudaStream_t s = 0);
void qsa_kv_prep_batch(const float* kp_all, const float* vp_all, const void* k_norm,
                       bool norm_bf16, void* k_dst, void* v_dst, int64_t pos0, int m, int kvh,
                       int kv_dim, float eps, const float* inv_freq,
                       const int32_t* mrope = nullptr, cudaStream_t s = 0);
void qsa_pool_batch(const float* qk_all, const void* raw_old, const void* k_layernorm,
                    bool norm_bf16, void* pooled, int64_t pos0, int64_t bi_first, int64_t nb_done,
                    int qk_stride, int ih, float eps, const float* inv_freq,
                    const int32_t* mrope = nullptr, cudaStream_t s = 0);
void qsa_raw_tail(const float* qk_all, void* raw_block, int64_t pos0, int m, int cr,
                  int qk_stride, int ih, cudaStream_t s = 0);
void qsa_index_q_prep(const float* qk_all, const void* q_layernorm, bool norm_bf16,
                      float* qidx_base, int64_t pos0, int t0, int rows, int qk_stride, int ih,
                      int id, float eps, const float* inv_freq, const int32_t* mrope = nullptr,
                      cudaStream_t s = 0);

// Batched sparse QSA attention for long-context prefill: per-query selected-token index lists in
// device memory, K/V stored in a full-context device buffer (token-major). Fixed model layout:
// q_heads=16, kv_heads=2 (8 q heads per kv head), head_dim=256. Scores/softmax/probs use a scratch
// buffer [m][q_heads][nmax] floats (overwritten in place by softmax probabilities).
void ple_decode_rows(const uint16_t* raw_rows, const int32_t* row_to_uniq,
                     const uint16_t* mul1_table, const uint16_t* head_bias, float* emb,
                     int total_rows, int row_bytes, int num_heads, cudaStream_t s = 0);
void ple_gate_batch(const float* key_n, const float* query_n, const float* value, float* gated,
                    int m, int H, int D, float gate_scale, cudaStream_t s = 0);
void ple_conv_chunk(const uint16_t* conv_w, uint16_t* state, const float* normed,
                    const float* gated, float* streams, int m, int channels, int win, int dil,
                    cudaStream_t s = 0);
void qsa_batch_attention(const float* qrope, const uint16_t* k_buf, const uint16_t* v_buf,
                         const int32_t* indices, const int32_t* ntok, int m, int nmax,
                         float* o_pre, float* tmp_probs, int kv_dim, cudaStream_t s = 0);
// Opt-in int8 KV variant: token-major int8 K/V buffers + f16 per-(token,kv-head,32-dim-block) scales.
void qsa_batch_attention_q8(const float* qrope, const int8_t* kq_buf, const uint16_t* k_scale,
                            const int8_t* vq_buf, const uint16_t* v_scale, const int32_t* indices,
                            const int32_t* ntok, int m, int nmax, float* o_pre, float* tmp_probs,
                            void* tmp_probs_half, int kv_dim, int kv_heads, cudaStream_t s = 0);
// Tensor-core q8 QK^T score kernel (transposed m16n8k16: 16 keys x 8 q heads per warp tile).
void qsa_batch_scores_q8_tc(const float* qrope, const int8_t* kq_buf, const float* k_scale,
                            const int32_t* indices, const int32_t* ntok, int m, int nmax,
                            float* scores, int kv_dim, float scale, int split, int kv_heads,
                            cudaStream_t s = 0);
void qsa_batch_scores_q8_tc(const float* qrope, const int8_t* kq_buf, const uint16_t* k_scale_bits,
                            const int32_t* indices, const int32_t* ntok, int m, int nmax,
                            float* scores, int kv_dim, float scale, int split, int kv_heads,
                            cudaStream_t s = 0);

// Single-query (decode) variant of qsa_batch_attention; indices may be null (token index = ti), and
// n_tokens is a host scalar written to a device scratch int so kernels can read it. tmp_probs must
// hold 16*2060 floats. ntok_dev is a 1-int device scratch buffer owned by the caller.
void qsa_batch_attention_decode(const float* qrope, const uint16_t* k_buf, const uint16_t* v_buf,
                                const int32_t* indices, int n_tokens, float* o_pre,
                                float* tmp_probs, int kv_dim, int32_t* ntok_dev,
                                cudaStream_t s = 0);

// MoE chunk routing: one thread per token; same top-K/tie/softmax-hval logic as moe_route_kernel.
void moe_route_batch(const float* logits, int m, int E, int K, int32_t* sel, float* rw,
                     cudaStream_t s = 0);
// Chunk finalize: routed sum in selection order via assignment-row map, plus shared*gate sigmoid.
void moe_weighted_finalize_chunk(const float* dy_all, const int32_t* sel_assign, const float* rw,
                                 const float* shared_down, const float* shared_logit, float* out,
                                 int m, int H, int K, cudaStream_t s = 0);
void moe_weighted_finalize_chunk_half(const void* dy_all_half, const int32_t* sel_assign,
                                      const float* rw, const float* shared_down,
                                      const float* shared_logit, float* out, int m, int H, int K,
                                      cudaStream_t s = 0);
void moe_weighted_finalize_apply(const void* dy_all, bool dy_half, const int32_t* sel_assign,
                                 const float* rw, const float* shared_down,
                                 const float* shared_logit, float* out, float* streams,
                                 const float* post, int m, int H, int K, int nstreams,
                                 cudaStream_t s = 0);
// Streaming MoE finalize: initialize out with shared*gate, add per-expert-group weighted routed
// outputs as groups complete (no m*K*H activation buffer), then apply the stream update.
void moe_init_shared_output(const float* shared_down, const float* shared_logit, float* out,
                            int m, int H, cudaStream_t s = 0);
void moe_scatter_add_group(const float* dy, const int32_t* tok_ids, const int32_t* tok_ptr,
                           const int32_t* ent_row, const float* ent_w, float* out, int H,
                           int ntok, cudaStream_t s = 0);
void moe_apply_streams(const float* y, float* streams, const float* post, int m, int H,
                       int nstreams, cudaStream_t s = 0);
// Fused silu(gate)*up -> FP16 activation (bit-identical to silu_mul_f32 + f32_to_f16).
void silu_mul_f32_to_f16(const float* gate, const float* up, uint16_t* dst16, int64_t n,
                         cudaStream_t s = 0);

}  // namespace xxq::cuda
