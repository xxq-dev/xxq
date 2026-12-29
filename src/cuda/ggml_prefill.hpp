// Tensor-core prefill GEMM for dequantized GGML weights (FP16 operands, FP32 accumulation).
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace xxq::cuda {

// Y[M][N] = A[M][K] * B[N][K]^T, with A/B row-major IEEE half bit patterns and FP32 Y.
// Requires K % 32 == 0 && N % 2 == 0 (all engine projection shapes satisfy this).
void f16_gemm_tc(const void* a_half, const void* b_half, float* y, int m, int n, int k,
                 cudaStream_t s = 0);
// Narrow-M variant (16x64 output tile, 16-row M tiles) for small batches / expert chunks.
void f16_gemm_tc_small(const void* a_half, const void* b_half, float* y, int m, int n, int k,
                       cudaStream_t s = 0);
// Convert n BF16 values to IEEE half bit patterns (exact for values in FP16 normal range).
void bf16_to_f16(const void* src, void* dst, int64_t n_elems, cudaStream_t s = 0);

// Batched FP16 GEMM tasks (one launch computes many small expert matrices). Each task has its own
// A[M][K], B[N][K], Y[M][N] with K % 32 == 0, N % 2 == 0; grid is flattened across task tiles.
struct F16GemmTask {
    const void* a;
    const void* b;
    void* y;
    int m, n, k;
    int m_tiles, n_tiles;
    int block_start;
};
void f16_gemm_tc_tasks(const F16GemmTask* tasks_dev, int n_tasks, int total_blocks,
                       cudaStream_t s = 0);
// Gather rows idx[r] from src (float [rows][dim]) and convert to FP16 bits dst [n_rows][dim].
void gather_rows_f32_to_f16(const float* src, int dim, const int32_t* idx, void* dst16,
                            int n_rows, cudaStream_t s = 0);
// Batched grouped-MoE row gather: one launch handles all experts in a group whose rows live
// sequentially in dst16; token ids are indexed by each entry's row_start in token_ids.
struct GatherGroupEntry {
    int row_start;
    int local;
    int rows;
};
struct GatherGroup {
    int ne;
    GatherGroupEntry e[10];
};
void gather_group_f32_to_f16(const float* src, int dim, const int32_t* token_ids, void* dst16,
                             const GatherGroup& g, cudaStream_t s = 0);

// Fused quantized-weight prefill GEMM: Y[M][N] = A(F16)[M][K] * W(quantized)[N][K]^T.
// W is read directly in its GGML IQ block layout (256-element blocks, contiguous 8 values per
// lane) and dequantized into shared memory per tile, so expert weights are never materialized as
// F16 in VRAM. Supported for the 256-element IQ types used by routed experts (IQ2/IQ3/IQ4).
struct F16QuantGemmTask {
    const void* a;  // F16 A [M][K], row-major
    const void* b;  // quantized W [N][K], row-major blocks along K
    void* y;        // F32 Y [M][N], row-major
    int m, n, k;
    int m_tiles, n_tiles;
    int block_start;
};
bool quant_gemm_type_supported(int ggml_type);
void f16_quant_gemm_tasks(const F16QuantGemmTask* tasks_dev, int n_tasks, int total_blocks,
                          int ggml_type, int bm = 128, cudaStream_t s = 0);
// Mixed BM=128/256 task list in one launch (BM inferred per task from m_tiles/m; requires
// N % 64 == 0 and K % 256 == 0). Tasks should be ordered with BM256 first for best tail fill.
void f16_quant_gemm_tasks_dyn(const F16QuantGemmTask* tasks_dev, int n_tasks, int total_blocks,
                              int ggml_type, cudaStream_t s = 0);

}  // namespace xxq::cuda
