// Tensor-core QSA sparse-indexer block scoring with certified exact top-K selection.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace xxq::cuda {

// One-time kernel attribute setup (call before first launch).
void qsa_indexer_init();

// Score blocks for `m` query rows starting at `pos_base` and emit exact top-512 block
// indices sorted ascending for each row. `pooled` is [nb_max][128] FP16 bits; `q_idx` is
// [m][4][128] FP32 (row stride q_stride floats). `d_layer_maxnorm` is a per-QSA-slot running
// max of pooled key norms, and `tracked_nb_host` counts blocks already folded into it.
// Host scratch pointers must provide:
//   q_half       m * 4 * 128 * 2 bytes
//   scores_f16   m * score_stride * 2 bytes (score_stride = (nb_max + 7) & ~7)
//   cand_idx     m * 2048 * 4 bytes
//   cand_count   m * 4 bytes
//   row_eps      m * 4 bytes
//   row_overflow m * 4 bytes
void qsa_indexer_select_prefill_tc(
    int qsa_slot, int n_qsa_slots,
    const float* q_idx, int q_stride,
    const uint16_t* pooled,
    float* d_layer_maxnorm, int* tracked_nb_host,
    void* q_half, void* scores_f16, int32_t* cand_idx, int32_t* cand_count,
    float* row_eps, int* row_overflow,
    int32_t* sel_out,
    int m, int64_t pos_base, int cr, cudaStream_t stream);

// Zero the per-layer running pooled-norm trackers (call on sequence/checkpoint reset).
void qsa_indexer_reset_norms(float* d_layer_maxnorm, int n_qsa_slots, cudaStream_t stream);

}  // namespace xxq::cuda
