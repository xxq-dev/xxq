// Original EXL3 trellis-dequantizing GEMV for the xxq engine.
// Computes y[o] = sum_i x[i] * W[o,i] without materialising the fp16 weights:
//   W = diag(suh) H_k inner H_n diag(svh)   (W stored PyTorch-linear orientation [n_out, n_in])
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace xxq::cuda {

// Upload/cache the shared 128 KiB mul1 fp16 codebook on the current device (no-op once done).
const uint16_t* mul1_table_device();

// Workspace size (bytes) for one GEMV with up to max_m rows: max_m * n_in * sizeof(half).
// (We materialise the transformed inputs xh in workspace.)
void exl3_gemv(const uint16_t* trellis, const void* suh_half, const void* svh_half,
               int kt, int nt, int words16,
               const float* x, int ldx, float* y, int ldy, int m,
               void* workspace, cudaStream_t stream);

} // namespace xxq::cuda
