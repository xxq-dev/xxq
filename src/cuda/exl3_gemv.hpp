// Original EXL3 trellis-dequantizing GEMV for the xxq engine.
// Computes y = x * W without materialising fp16 weights:
//   W = diag(suh) H_k inner H_n diag(svh)   (stored PyTorch-linear orientation [n_out, n_in])
// with exact fp16 mul1 codebook values and half-rounded rotated activations matching the CPU oracle.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace xxq::cuda {

// Workspace bytes required for one call with up to m rows, n_in inputs, n_out outputs.
size_t exl3_gemv_workspace_bytes(int n_in, int n_out, int m);

// Workspace must be zero-initialised once before its first use (for split-K counters); every call
// resets any counters it used, so the same zeroed workspace can be reused across calls. Split-K
// partial storage is sized for up to 16384 output-column fragments per row and n_out a multiple of
// 128; callers needing more should keep n_out/ksplit within that bound (handled internally).
void exl3_gemv(const uint16_t* trellis, const void* suh_half, const void* svh_half,
               int kt, int nt, int words16,
               const float* x, int ldx, float* y, int ldy, int m,
               void* workspace, cudaStream_t stream);

// Batched (shared-weight) EXL3 GEMM for m rows; exact same rotated-domain math and half rounding.
// If round_out, outputs are rounded to half (hval) like gemv_exl3_dense(...,1). m < 8 falls back
// to per-row exl3_gemv (round_out fallback unsupported -> callers should use m>=8 or round separately).
void exl3_gemv_rows(const uint16_t* trellis, const void* suh_half, const void* svh_half,
                    int kt, int nt, int words16, const float* x, int ldx, float* y, int ldy, int m,
                    bool round_out, void* workspace, cudaStream_t stream);
// Precomputed-H128 variant for m in [16,4096]; preh_scratch must hold m*n_in halfs. Returns false
// if the shape is unsupported (caller falls back to exl3_gemv_rows). Bit-identical math.
bool exl3_gemv_rows_preh(const uint16_t* trellis, const void* suh_half, const void* svh_half,
                         int kt, int nt, int words16, const float* x, int ldx, float* y, int ldy,
                         int m, bool round_out, void* workspace, void* preh_scratch,
                         cudaStream_t stream);
// Fused gated-RMSNorm precompute + preh dense GEMM (Q8 GDN out_proj path).
bool exl3_gemv_rows_preh_gated_norm(const uint16_t* trellis, const void* suh_half,
                                    const void* svh_half, int kt, int nt, int words16,
                                    const float* core, const float* gate, const void* norm_w,
                                    bool norm_bf16, float* y, int m, float eps, bool round_out,
                                    void* workspace, void* preh_scratch, cudaStream_t stream,
                                    bool core_bf16 = false);

// Exact multi-row EXL3 GEMV for small m (2..8): decodes each weight tile once and applies it to
// all rows, preserving the single-row accumulation order per row (bit-identical to per-row
// exl3_gemv). Supports split-K; workspace must be sized for up to m rows via
// exl3_gemv_workspace_bytes(8192, 8192, m). Returns false if the shape cannot use the fast path
// (caller should fall back to per-row calls).
bool exl3_gemv_multi_exact(const uint16_t* trellis, const void* suh_half, const void* svh_half,
                           int kt, int nt, int words16, const float* x, int ldx, float* y,
                           int ldy, int m, void* workspace, cudaStream_t stream);

// Exact single-row K=5 EXL3 decode helpers (fused H128 prep_x, exact ksplit slice order,
// optional output half rounding and fused silu_mul_half for gate+up pairs). Bit-identical to
// separate exl3_gemv + round_half_f32 (+ silu_mul_half). Returns false if shape unsupported.
bool exl3_k5_single_decode_exact(const uint16_t* trellis, const void* suh_half,
                                 const void* svh_half, int kt, int nt, int words16,
                                 const float* x, float* y, bool round_out,
                                 void* workspace, cudaStream_t stream);
bool exl3_k5_pair_decode_exact(const uint16_t* tr_a, const void* suh_a, const void* svh_a,
                               const uint16_t* tr_b, const void* suh_b, const void* svh_b,
                               int kt, int nt, int words16,
                               const float* x, float* y_a, float* y_b,
                               bool round_out, bool fuse_silu,
                               void* workspace, cudaStream_t stream);

// Grouped batched K=4 expert GEMM tasks: each task is one expert/projection tile of <=8 assignment
// rows; row_src maps assignment rows to token rows in x (null => identity, for down projections).
struct MoeGemmTask {
    const void* trellis;
    const void* suh;
    const void* svh;
    float* out;
    int row_start;
    int rows;
};
struct MoePrehTask {
    int32_t a_row_start;
    int32_t out_row_start;
    int16_t row_count;
    int16_t n_block;
    int32_t expert_slot;
};
void moe_preh_precompute_dual(const float* x, int ldx, const int32_t* wave_tok,
                              const uint8_t* exp_base, size_t exp_stride,
                              size_t gate_suh_off, size_t up_suh_off,
                              const int16_t* row_slot, void* A_gate, void* A_up,
                              int n_wave, int K, cudaStream_t stream);
void moe_preh_precompute_dual_grouped(const float* x, int ldx,
                                      const int32_t* sel_assign, const int16_t* row_slot,
                                      const uint8_t* exp_base, size_t exp_stride,
                                      size_t gate_suh_off, size_t up_suh_off,
                                      void* A_gate, void* A_up, int m, int K, int k_exp,
                                      cudaStream_t stream);
void moe_preh_precompute_down(const float* x, int ldx, int x_row_base,
                              const uint8_t* exp_base, size_t exp_stride, size_t suh_off,
                              const int16_t* row_slot, void* A_down, int n_wave, int K,
                              cudaStream_t stream);
void moe_preh_precompute_down_half(const void* x_half, int ldx, int x_row_base,
                                   const uint8_t* exp_base, size_t exp_stride, size_t suh_off,
                                   const int16_t* row_slot, void* A_down, int n_wave, int K,
                                   cudaStream_t stream);
void moe_preh_precompute_down_silu_half(const void* gate_half, const void* up_half, int ldx,
                                         int x_row_base, const uint8_t* exp_base, size_t exp_stride,
                                         size_t suh_off, const int16_t* row_slot, void* A_down,
                                         int n_wave, int K, cudaStream_t stream);
void moe_preh_gemm_tasks(const MoePrehTask* task_dev, int n_tasks, int kbits, int K, int N,
                         const uint8_t* exp_base, size_t exp_stride,
                         size_t trellis_off, size_t svh_off, const void* A_h128,
                         void* Y_out, bool round_out, bool out_half, cudaStream_t stream);
void moe_preh_gemm_tasks_dual(const MoePrehTask* task_dev, int n_tasks, int kbits, int K, int N,
                              size_t gate_trellis_off, size_t gate_svh_off,
                              size_t up_trellis_off, size_t up_svh_off,
                              const void* A_gate, const void* A_up,
                              const uint8_t* exp_base, size_t exp_stride,
                              void* Y_gate, void* Y_up, bool round_out, bool out_half,
                              cudaStream_t stream);
void moe_expert_gemm_tasks(const MoeGemmTask* tasks, int n_tasks, int kt, int nt, int ldx,
                           int out_stride, const float* x, const int32_t* row_src, bool round_out,
                           void* task_dev, cudaStream_t stream);

// Grouped K=4 MoE decode kernels (single launch over selected experts, 512-col blocks, 256 threads).
// Fused activation transform (x*suh -> H128 -> half) and split-K reduction inside the launch.
struct MoeGateUpExpert {
    const uint16_t* gate_trellis;
    const void* gate_suh;
    const void* gate_svh;
    const uint16_t* up_trellis;
    const void* up_suh;
    const void* up_svh;
};
struct MoeDownExpert {
    const uint16_t* down_trellis;
    const void* down_suh;
    const void* down_svh;
    const float* x;
    float* y;
};
// n_experts <= 16; kt/8 and ksplit: ksplit must divide kt/8. Output gate/up rounded to half (hval).
void moe_gate_up_grouped(const MoeGateUpExpert* experts, int n_experts, int kt, int nt, int ksplit,
                         const float* x, float* gate_out, float* up_out, int out_stride,
                         void* workspace, cudaStream_t stream);
// Same as moe_gate_up_grouped but each expert has its own input row pointer (x_ptrs[e]).
void moe_gate_up_grouped_multi(const MoeGateUpExpert* experts, const float* const* x_ptrs,
                               int n_experts, int kt, int nt, int ksplit, float* gate_out,
                               float* up_out, int out_stride, void* workspace,
                               cudaStream_t stream);
// n_experts <= 16; ksplit must divide kt/8. Writes per-expert down outputs (fp32, unrounded).
void moe_down_grouped(const MoeDownExpert* experts, int n_experts, int kt, int nt, int ksplit,
                      void* workspace, cudaStream_t stream);

// Deduplicated grouped K=4 MoE verify kernels: read each unique expert's weights once for all
// assigned rows (1..8 per unique expert), preserving exact per-row accumulation order.
struct MoeDedupGuItem {
    const uint16_t* gate_trellis;
    const void* gate_suh;
    const void* gate_svh;
    const uint16_t* up_trellis;
    const void* up_suh;
    const void* up_svh;
    int n_rows;
    int tok_rows[8];   // index into x_base (stride x_stride)
    int out_slots[8];  // index into gate_out/up_out (stride out_stride)
};
struct MoeDedupDownItem {
    const uint16_t* down_trellis;
    const void* down_suh;
    const void* down_svh;
    int n_rows;
    int in_slots[8];   // index into x_base (stride x_stride)
    int out_slots[8];  // index into y_base (stride y_stride)
};
void moe_gate_up_dedup(const MoeDedupGuItem* items, int n_unique, const float* x_base,
                       int x_stride, float* gate_out, float* up_out, int out_stride,
                       int kt, int nt, void* workspace, cudaStream_t stream);
void moe_down_dedup(const MoeDedupDownItem* items, int n_unique, const float* x_base,
                    int x_stride, float* y_base, int y_stride, int kt, int nt,
                    void* workspace, cudaStream_t stream);

}  // namespace xxq::cuda
