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
// n_experts <= 16; ksplit must divide kt/8. Writes per-expert down outputs (fp32, unrounded).
void moe_down_grouped(const MoeDownExpert* experts, int n_experts, int kt, int nt, int ksplit,
                      void* workspace, cudaStream_t stream);

}  // namespace xxq::cuda
