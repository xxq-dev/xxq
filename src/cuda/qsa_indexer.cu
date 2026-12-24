// QSA sparse indexer: FP16-in/FP32-accum tensor-core block scores + certified exact top-512.
//
// The exact reference score for query row r and pooled block b is
//   s[b] = (sum_{h=0..3} max(dot_h, 0)) * (1/sqrt(128))
// with dot_h accumulated sequentially over d=0..127 in FP32. The tensor-core pass uses the exact
// same FP16 query/key values (the indexer's q/k prep already rounds to FP16), admits a certified
// per-row error bound for the different FP32 accumulation order, and guarantees that every block
// outside the returned candidate set has exact score strictly below the true 512th-highest score.
// Candidates are reranked in the reference sequential order with exact tie-breaking, and any row
// whose candidate set overflows falls back to a zero-CPU-sync streaming exact FP32 selection.
#include "qsa_indexer.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <cuda_fp16.h>
#include <stdexcept>
#include <string>

namespace xxq::cuda {
namespace {

constexpr int kTopK = 512;
constexpr int kMaxCandidates = 1024;
constexpr float kInvSqrt128 = 0.08838834764831844f;

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr,
                                               int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ void cp_async_commit_group() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2,
                                            uint32_t& r3, uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_addr));
}

__device__ __forceinline__ void mma_m16n8k16_f32(float (&d)[4], const uint32_t (&a)[4],
                                                 const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ int swizzle_chunk(int row, int chunk8) {
    return chunk8 ^ (row & 7);
}

__device__ __forceinline__ void cp_async_tile_64x64(half (&smem_tile)[64][64],
                                                    const half* __restrict__ src, int rows_limit,
                                                    int stride, int row_base, int col_base,
                                                    int tid) {
    const int c = tid & 7;
    const int r_lane = tid >> 3;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int lr = it * 16 + r_lane;
        const int gr = row_base + lr;
        const bool valid = (gr < rows_limit);
        const int sc = swizzle_chunk(lr, c);
        const half* gptr = valid ? (src + (size_t)gr * stride + col_base + c * 8) : src;
        cp_async_cg_16(smem_u32(&smem_tile[lr][sc * 8]), gptr, valid ? 16 : 0);
    }
}

__device__ __forceinline__ uint64_t pack_score_key(float score, int block_idx) {
    // Nonnegative IEEE-754 score in the high word (descending), lower block index wins ties.
    uint32_t sbits = (score == 0.0f) ? 0u : __float_as_uint(score);
    return ((uint64_t)sbits << 32) | (uint64_t)(0xFFFFFFFFu - (uint32_t)block_idx);
}

__device__ __forceinline__ int unpack_block_idx(uint64_t key) {
    return (int)(0xFFFFFFFFu - (uint32_t)(key & 0xFFFFFFFFull));
}

template <bool DESCENDING, typename T>
__device__ void bitonic_sort_smem(T* data, int n_pow2) {
    const int tid = threadIdx.x;
    const int half_n = n_pow2 >> 1;
    for (int k = 2; k <= n_pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int pair = tid; pair < half_n; pair += 256) {
                const int lo_mask = j - 1;
                const int i = ((pair & ~lo_mask) << 1) | (pair & lo_mask);
                const int ixj = i | j;
                const bool dir_asc = ((i & k) == 0) ? !DESCENDING : DESCENDING;
                T a = data[i];
                T b = data[ixj];
                if (dir_asc ? (a > b) : (a < b)) {
                    data[i] = b;
                    data[ixj] = a;
                }
            }
            __syncthreads();
        }
    }
}

__global__ void qsa_update_pooled_max_norm_kernel(const half* __restrict__ pooled, int nb_start,
                                                  int nb_end, float* __restrict__ d_max_norm) {
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int b = nb_start + warp_global;
    if (b >= nb_end) return;
    const half* row = pooled + (size_t)b * 128;
    float sum2 = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float v = __half2float(row[lane + i * 32]);
        sum2 = fmaf(v, v, sum2);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum2 += __shfl_down_sync(0xFFFFFFFFu, sum2, off);
    if (lane == 0) {
        const float norm = sqrtf(sum2);
        atomicMax(reinterpret_cast<unsigned int*>(d_max_norm), __float_as_uint(norm));
    }
}

__global__ void qsa_prep_q_half_and_eps_kernel(const float* __restrict__ q_idx_base, half* q_half,
                                               float* __restrict__ row_eps,
                                               int* __restrict__ row_overflow,
                                               const float* __restrict__ d_max_norm, int m) {
    const int r = blockIdx.x;
    if (r >= m) return;
    const int h = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    __shared__ float sh_head_err[4];
    __shared__ int sh_ovf;
    if (threadIdx.x == 0) sh_ovf = 0;
    __syncthreads();
    const float* q_src = q_idx_base + (size_t)r * 512 + h * 128;
    half* q_dst = q_half + ((size_t)h * m + r) * 128;
    float sum_dq2 = 0.0f;
    float sum_q2 = 0.0f;
    int ovf = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane + i * 32;
        const float qf = q_src[d];
        const half qh = __float2half_rn(qf);
        q_dst[d] = qh;
        if (!(fabsf(qf) <= 65504.0f)) ovf = 1;
        const float dq = qf - __half2float(qh);
        sum_dq2 = fmaf(dq, dq, sum_dq2);
        sum_q2 = fmaf(qf, qf, sum_q2);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_dq2 += __shfl_down_sync(0xFFFFFFFFu, sum_dq2, off);
        sum_q2 += __shfl_down_sync(0xFFFFFFFFu, sum_q2, off);
        ovf |= __shfl_down_sync(0xFFFFFFFFu, ovf, off);
    }
    if (lane == 0) {
        sh_head_err[h] = sqrtf(sum_dq2) + 3.0e-5f * sqrtf(sum_q2);
        if (ovf) atomicOr(&sh_ovf, 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const float k_max = *d_max_norm;
        const bool bad = (sh_ovf != 0) || !isfinite(k_max);
        row_overflow[r] = bad ? 1 : 0;
        if (bad) {
            row_eps[r] = INFINITY;
        } else {
            const float sum_h =
                sh_head_err[0] + sh_head_err[1] + sh_head_err[2] + sh_head_err[3];
            row_eps[r] = sum_h * k_max * kInvSqrt128 * 1.01f;
        }
    }
}

__global__ __launch_bounds__(128, 3)
void qsa_block_scores_tc_kernel(const half* __restrict__ q_half, const half* __restrict__ pooled,
                                half* __restrict__ scores_f16, int* __restrict__ row_overflow,
                                int m, int nb_max, int score_stride, int pos_base, int cr) {
    const int row_base = blockIdx.x * 64;
    const int b_base = blockIdx.y * 64;
    const int last_row = (row_base + 63 < m) ? (row_base + 63) : (m - 1);
    const int nb_cta_max = (pos_base + last_row + 1) / cr;
    if (b_base >= nb_cta_max) return;

    __shared__ alignas(16) half smem_B[2][64][64];
    __shared__ alignas(16) half smem_A[2][64][64];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const size_t q_head_stride = (size_t)m * 128;

    cp_async_tile_64x64(smem_B[0], pooled, nb_max, 128, b_base, 0, tid);
    cp_async_tile_64x64(smem_B[1], pooled, nb_max, 128, b_base, 64, tid);
    cp_async_tile_64x64(smem_A[0], q_half, m, 128, row_base, 0, tid);
    cp_async_commit_group();
    cp_async_wait_group<0>();
    __syncthreads();

    const int a_lane_row = lane & 15;
    const int a_lane_c = lane >> 4;
    const int b_lane_row = ((lane >> 4) << 3) + (lane & 7);
    const int b_lane_c = (lane >> 3) & 1;

    float score_acc[2][4][4] = {};
    float dot_h[2][4][4];

#pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int ks = step & 1;
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < 8) {
            const int nh = (step + 1) >> 1;
            const int nks = (step + 1) & 1;
            cp_async_tile_64x64(smem_A[nxt], q_half + (size_t)nh * q_head_stride, m, 128, row_base,
                                nks * 64, tid);
            cp_async_commit_group();
        }
        if (ks == 0) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int ni = 0; ni < 4; ++ni)
#pragma unroll
                    for (int v = 0; v < 4; ++v) dot_h[mi][ni][v] = 0.0f;
        }
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int c0 = kk * 2;
            uint32_t a_frag[2][4];
            uint32_t b_frag[4][2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int ar = warp_m * 32 + mi * 16 + a_lane_row;
                const int ac = swizzle_chunk(ar, c0 + a_lane_c);
                ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                            smem_u32(&smem_A[cur][ar][ac * 8]));
            }
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int br = warp_n * 32 + np * 16 + b_lane_row;
                const int bc = swizzle_chunk(br, c0 + b_lane_c);
                ldmatrix_x4(b_frag[np * 2 + 0][0], b_frag[np * 2 + 0][1],
                            b_frag[np * 2 + 1][0], b_frag[np * 2 + 1][1],
                            smem_u32(&smem_B[ks][br][bc * 8]));
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) mma_m16n8k16_f32(dot_h[mi][ni], a_frag[mi], b_frag[ni]);
            }
        }
        if (ks == 1) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int ni = 0; ni < 4; ++ni)
#pragma unroll
                    for (int v = 0; v < 4; ++v)
                        score_acc[mi][ni][v] += (dot_h[mi][ni][v] > 0.0f) ? dot_h[mi][ni][v] : 0.0f;
        }
        if (step + 1 < 8) {
            cp_async_wait_group<0>();
            __syncthreads();
        }
    }

    const int gid = lane >> 2;
    const int tid4 = lane & 3;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = row_base + warp_m * 32 + mi * 16 + gid;
        const int r1 = r0 + 8;
        const int nb_r0 = (r0 < m) ? ((pos_base + r0 + 1) / cr) : 0;
        const int nb_r1 = (r1 < m) ? ((pos_base + r1 + 1) / cr) : 0;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col0 = b_base + warp_n * 32 + ni * 8 + tid4 * 2;
            if (col0 >= score_stride) continue;
            if (r0 < m) {
                const float s0 = (col0 < nb_r0) ? (score_acc[mi][ni][0] * kInvSqrt128) : 0.0f;
                const float s1 =
                    (col0 + 1 < nb_r0) ? (score_acc[mi][ni][1] * kInvSqrt128) : 0.0f;
                if (!(s0 <= 60000.0f) || !(s1 <= 60000.0f)) atomicOr(&row_overflow[r0], 1);
                *reinterpret_cast<half2*>(scores_f16 + (size_t)r0 * score_stride + col0) =
                    __floats2half2_rn(s0, s1);
            }
            if (r1 < m) {
                const float s2 = (col0 < nb_r1) ? (score_acc[mi][ni][2] * kInvSqrt128) : 0.0f;
                const float s3 =
                    (col0 + 1 < nb_r1) ? (score_acc[mi][ni][3] * kInvSqrt128) : 0.0f;
                if (!(s2 <= 60000.0f) || !(s3 <= 60000.0f)) atomicOr(&row_overflow[r1], 1);
                *reinterpret_cast<half2*>(scores_f16 + (size_t)r1 * score_stride + col0) =
                    __floats2half2_rn(s2, s3);
            }
        }
    }
}

__global__ __launch_bounds__(256, 2)
void qsa_cert_select_prefill_kernel(const half* __restrict__ scores_f16,
                                    const float* __restrict__ row_eps,
                                    const int* __restrict__ row_overflow,
                                    int32_t* __restrict__ cand_idx_out,
                                    int32_t* __restrict__ cand_count_out, int m, int score_stride,
                                    int pos_base, int cr) {
    const int r = blockIdx.x;
    if (r >= m) return;
    const int tid = threadIdx.x;
    const int nb_row = (pos_base + r + 1) / cr;
    if (nb_row <= kTopK) {
        if (tid == 0) cand_count_out[r] = 0;
        return;
    }
    if (row_overflow[r] != 0) {
        if (tid == 0) cand_count_out[r] = -1;
        return;
    }
    constexpr int kNumBins = 7936;
    __shared__ uint32_t hist[kNumBins];
    __shared__ uint32_t warp_sums[8];
    __shared__ int sh_found_bin;
    __shared__ uint16_t sh_thresh_bits;
    __shared__ int sh_fallback;
    __shared__ uint32_t sh_cand_count;
#pragma unroll
    for (int i = tid; i < kNumBins; i += 256) hist[i] = 0u;
    if (tid == 0) {
        sh_found_bin = -1;
        sh_fallback = 0;
        sh_cand_count = 0u;
    }
    __syncthreads();
    const half* row_scores = scores_f16 + (size_t)r * score_stride;
    const uint4* row_vec8 = reinterpret_cast<const uint4*>(row_scores);
    for (int base = 0; base < nb_row; base += 256 * 8) {
        const int b0 = base + tid * 8;
        if (b0 < nb_row) {
            const uint4 v = row_vec8[b0 >> 3];
            uint16_t h8[8];
            memcpy(h8, &v, 16);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (b0 + k < nb_row) {
                    uint16_t bits = h8[k];
                    if (bits & 0x8000u) bits = 0u;
                    if (bits != 0u) {
                        const uint32_t bin = bits >> 2;
                        if (bin < kNumBins) atomicAdd(&hist[bin], 1u);
                    }
                }
            }
        }
    }
    __syncthreads();
    const int bin_hi = (kNumBins - 1) - tid * 31;
    const int bin_lo = bin_hi - 30;
    uint32_t my_sum = 0u;
#pragma unroll
    for (int b = bin_hi; b >= bin_lo; --b) my_sum += hist[b];
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    uint32_t w_incl = my_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
        if (lane >= off) w_incl += n;
    }
    if (lane == 31) warp_sums[warp_id] = w_incl;
    __syncthreads();
    uint32_t warp_off = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w)
        if (w < warp_id) warp_off += warp_sums[w];
    const uint32_t incl = warp_off + w_incl;
    const uint32_t excl = incl - my_sum;
    if (excl < (uint32_t)kTopK && incl >= (uint32_t)kTopK) {
        uint32_t acc = excl;
        for (int b = bin_hi; b >= bin_lo; --b) {
            acc += hist[b];
            if (acc >= (uint32_t)kTopK) {
                sh_found_bin = b;
                break;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        if (sh_found_bin <= 0) {
            sh_fallback = 1;
        } else {
            const float tau_lo =
                __half2float(__ushort_as_half((uint16_t)(sh_found_bin << 2)));
            const float eps_r = row_eps[r];
            constexpr float kU = 1.0f / 2048.0f;
            const float theta =
                ((1.0f - kU) * tau_lo - 2.0f * eps_r - 1.0e-6f) / (1.0f + kU);
            if (!(theta > 0.0f)) {
                sh_fallback = 1;
            } else {
                const uint16_t tbits = __half_as_ushort(__float2half_rd(theta));
                if (tbits == 0u) sh_fallback = 1;
                else sh_thresh_bits = tbits;
            }
        }
    }
    __syncthreads();
    if (sh_fallback) {
        if (tid == 0) cand_count_out[r] = -1;
        return;
    }
    const int min_bin = (int)(sh_thresh_bits >> 2);
    uint32_t local_est = 0u;
    if (bin_hi >= min_bin) {
        const int lo = (bin_lo > min_bin) ? bin_lo : min_bin;
        for (int b = bin_hi; b >= lo; --b) local_est += hist[b];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        local_est += __shfl_down_sync(0xFFFFFFFFu, local_est, off);
    if (lane == 0) warp_sums[warp_id] = local_est;
    __syncthreads();
    if (tid == 0) {
        uint32_t total_est = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) total_est += warp_sums[w];
        if (total_est > (uint32_t)kMaxCandidates) sh_fallback = 1;
    }
    __syncthreads();
    if (sh_fallback) {
        if (tid == 0) cand_count_out[r] = -1;
        return;
    }
    const uint16_t thresh_bits = sh_thresh_bits;
    int32_t* dst_row = cand_idx_out + (size_t)r * kMaxCandidates;
    const uint32_t lane_lt_mask = (1u << lane) - 1u;
    for (int base = 0; base < nb_row; base += 256 * 8) {
        const int b0 = base + tid * 8;
        uint16_t h8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (b0 < nb_row) {
            const uint4 v = row_vec8[b0 >> 3];
            memcpy(h8, &v, 16);
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int b = b0 + k;
            uint16_t bits = h8[k];
            if (bits & 0x8000u) bits = 0u;
            const bool hit = (b < nb_row) && (bits >= thresh_bits);
            const uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit);
            if (mask) {
                uint32_t wbase = 0u;
                if (lane == 0)
                    wbase = atomicAdd(&sh_cand_count, (uint32_t)__popc(mask));
                wbase = __shfl_sync(0xFFFFFFFFu, wbase, 0);
                if (hit) {
                    const uint32_t pos = wbase + (uint32_t)__popc(mask & lane_lt_mask);
                    if (pos < (uint32_t)kMaxCandidates) dst_row[pos] = b;
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        const uint32_t cnt = sh_cand_count;
        cand_count_out[r] = (cnt >= (uint32_t)kTopK && cnt <= (uint32_t)kMaxCandidates)
                                ? (int32_t)cnt
                                : -1;
    }
}

__global__ __launch_bounds__(256, 3)
void qsa_rerank_topk512_kernel(const float* __restrict__ q_idx_base,
                               const half* __restrict__ pooled,
                               const int32_t* __restrict__ cand_idx,
                               const int32_t* __restrict__ cand_count,
                               int32_t* __restrict__ sel_out, int m, int pos_base, int cr) {
    const int r = blockIdx.x;
    if (r >= m) return;
    const int tid = threadIdx.x;
    const int nb_row = (pos_base + r + 1) / cr;
    int32_t* out_row = sel_out + (size_t)r * kTopK;
    if (nb_row <= kTopK) {
        for (int i = tid; i < nb_row; i += 256) out_row[i] = i;
        return;
    }
    const int n_cand = cand_count[r];
    if (n_cand < kTopK) return;
    __shared__ alignas(16) float smem_Q[4][136];
    __shared__ alignas(16) half smem_K[64][136];
    __shared__ alignas(16) uint64_t smem_keys[kMaxCandidates];
    __shared__ alignas(16) uint32_t smem_hist[256];
    __shared__ uint32_t smem_cnt;
    const float* q_row = q_idx_base + (size_t)r * 512;
    for (int i = tid; i < 512; i += 256) {
        const int h = i >> 7, d = i & 127;
        smem_Q[h][d] = q_row[i];
    }
    __syncthreads();
    const int32_t* c_row = cand_idx + (size_t)r * kMaxCandidates;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    for (int base = 0; base < n_cand; base += 64) {
        const int batch = (n_cand - base < 64) ? (n_cand - base) : 64;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int ci = warp_id * 8 + s;
            if (ci < batch && lane < 16) {
                const int b = c_row[base + ci];
                const uint4 v =
                    reinterpret_cast<const uint4*>(pooled + (size_t)b * 128)[lane];
                reinterpret_cast<uint4*>(smem_K[ci])[lane] = v;
            }
        }
        __syncthreads();
        const int ci = tid >> 2;
        const int h = tid & 3;
        float dot = 0.0f;
        if (ci < batch) {
            const half2* k2 = reinterpret_cast<const half2*>(smem_K[ci]);
#pragma unroll 8
            for (int d = 0; d < 64; ++d) {
                const float2 kf = __half22float2(k2[d]);
                dot = fmaf(smem_Q[h][2 * d], kf.x, dot);
                dot = fmaf(smem_Q[h][2 * d + 1], kf.y, dot);
            }
        }
        const float rdot = (dot > 0.0f) ? dot : 0.0f;
        const float s1 = __shfl_down_sync(0xFFFFFFFFu, rdot, 1, 4);
        const float s2 = __shfl_down_sync(0xFFFFFFFFu, rdot, 2, 4);
        const float s3 = __shfl_down_sync(0xFFFFFFFFu, rdot, 3, 4);
        if (h == 0 && ci < batch) {
            const float score = (((rdot + s1) + s2) + s3) * kInvSqrt128;
            smem_keys[base + ci] = pack_score_key(score, c_row[base + ci]);
        }
        __syncthreads();
    }
    // Select the 512th-highest unique 64-bit key by 8-pass 8-bit MSD radix select.
    uint64_t prefix = 0;
    int rank = kTopK;
#pragma unroll
    for (int pass = 7; pass >= 0; --pass) {
        const int shift = pass * 8;
        if (tid < 256) smem_hist[tid] = 0u;
        __syncthreads();
        for (int i = tid; i < n_cand; i += 256) {
            const uint64_t key = smem_keys[i];
            bool active = true;
            if (pass < 7) active = ((key >> (shift + 8)) == (prefix >> (shift + 8)));
            if (active) {
                const uint32_t dg = (uint32_t)((key >> shift) & 255ull);
                atomicAdd(&smem_hist[dg], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int rem = rank;
            uint32_t chosen = 0;
            for (int dg = 255; dg >= 0; --dg) {
                const int c = (int)smem_hist[dg];
                if (rem > c) rem -= c;
                else { chosen = (uint32_t)dg; break; }
            }
            smem_cnt = chosen;  // temporarily hold chosen digit
            smem_hist[0] = (uint32_t)rem;  // temporarily hold new rank
        }
        __syncthreads();
        prefix |= (uint64_t)smem_cnt << shift;
        rank = (int)smem_hist[0];
        __syncthreads();
    }
    const uint64_t T = prefix;
    if (tid == 0) smem_cnt = 0u;
    __syncthreads();
    int32_t* smem_top512 = reinterpret_cast<int32_t*>(smem_K);
    for (int i = tid; i < n_cand; i += 256) {
        const uint64_t key = smem_keys[i];
        if (key >= T) {
            const uint32_t pos = atomicAdd(&smem_cnt, 1u);
            if (pos < (uint32_t)kTopK) smem_top512[pos] = unpack_block_idx(key);
        }
    }
    __syncthreads();
    bitonic_sort_smem<false>(smem_top512, kTopK);
    out_row[tid] = smem_top512[tid];
    out_row[tid + 256] = smem_top512[tid + 256];
}

__global__ __launch_bounds__(256, 2)
void qsa_exact_fallback_kernel(const float* __restrict__ q_idx_base,
                               const half* __restrict__ pooled,
                               const int32_t* __restrict__ cand_count,
                               int32_t* __restrict__ sel_out, int m, int pos_base, int cr) {
    const int r = blockIdx.x;
    if (r >= m) return;
    if (cand_count[r] >= 0) return;
    const int tid = threadIdx.x;
    const int nb_row = (pos_base + r + 1) / cr;
    int32_t* out_row = sel_out + (size_t)r * kTopK;
    __shared__ float smem_Q[4][128];
    __shared__ half smem_K[64][136];
    __shared__ uint64_t smem_keys[1024];
    const float* q_row = q_idx_base + (size_t)r * 512;
    for (int i = tid; i < 512; i += 256) smem_Q[i >> 7][i & 127] = q_row[i];
    for (int i = tid; i < 512; i += 256) smem_keys[i] = 0ull;
    __syncthreads();
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    for (int tile = 0; tile < nb_row; tile += 512) {
        const int tile_n = (nb_row - tile < 512) ? (nb_row - tile) : 512;
        for (int sub = 0; sub < tile_n; sub += 64) {
            const int batch = (tile_n - sub < 64) ? (tile_n - sub) : 64;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int ci = warp_id * 8 + s;
                if (ci < batch && lane < 16) {
                    const int b = tile + sub + ci;
                    reinterpret_cast<uint4*>(smem_K[ci])[lane] =
                        reinterpret_cast<const uint4*>(pooled + (size_t)b * 128)[lane];
                }
            }
            __syncthreads();
            const int ci = tid >> 2;
            const int h = tid & 3;
            float dot = 0.0f;
            if (ci < batch) {
#pragma unroll 8
                for (int d = 0; d < 128; ++d)
                    dot = fmaf(smem_Q[h][d], __half2float(smem_K[ci][d]), dot);
            }
            const float rdot = (dot > 0.0f) ? dot : 0.0f;
            const float s1 = __shfl_down_sync(0xFFFFFFFFu, rdot, 1, 4);
            const float s2 = __shfl_down_sync(0xFFFFFFFFu, rdot, 2, 4);
            const float s3 = __shfl_down_sync(0xFFFFFFFFu, rdot, 3, 4);
            if (h == 0 && ci < batch) {
                const float score = (((rdot + s1) + s2) + s3) * kInvSqrt128;
                smem_keys[512 + sub + ci] = pack_score_key(score, tile + sub + ci);
            }
            __syncthreads();
        }
        for (int i = tile_n + tid; i < 512; i += 256) smem_keys[512 + i] = 0ull;
        __syncthreads();
        bitonic_sort_smem<true>(smem_keys, 1024);
    }
    int32_t* smem_top512 = reinterpret_cast<int32_t*>(smem_K);
    smem_top512[tid] = unpack_block_idx(smem_keys[tid]);
    smem_top512[tid + 256] = unpack_block_idx(smem_keys[tid + 256]);
    __syncthreads();
    bitonic_sort_smem<false>(smem_top512, kTopK);
    out_row[tid] = smem_top512[tid];
    out_row[tid + 256] = smem_top512[tid + 256];
}

void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

void qsa_indexer_init() {
    static const bool once = []() {
        auto set_pref = [](const void* fn, int pct) {
            cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
        };
        set_pref(reinterpret_cast<const void*>(qsa_block_scores_tc_kernel), 100);
        set_pref(reinterpret_cast<const void*>(qsa_cert_select_prefill_kernel), 100);
        set_pref(reinterpret_cast<const void*>(qsa_rerank_topk512_kernel), 100);
        set_pref(reinterpret_cast<const void*>(qsa_exact_fallback_kernel), 100);
        cudaGetLastError();
        return true;
    }();
    (void)once;
}

void qsa_indexer_reset_norms(float* d_layer_maxnorm, int n_qsa_slots, cudaStream_t stream) {
    if (!d_layer_maxnorm || n_qsa_slots <= 0) return;
    check_cuda(cudaMemsetAsync(d_layer_maxnorm, 0, (size_t)n_qsa_slots * sizeof(float), stream),
               "qsa indexer reset norms");
}

void qsa_indexer_select_prefill_tc(int qsa_slot, int n_qsa_slots, const float* q_idx, int q_stride,
                                   const uint16_t* pooled, float* d_layer_maxnorm,
                                   int* tracked_nb_host, void* q_half, void* scores_f16,
                                   int32_t* cand_idx, int32_t* cand_count, float* row_eps,
                                   int* row_overflow, int32_t* sel_out, int m, int64_t pos_base,
                                   int cr, cudaStream_t stream) {
    (void)q_stride;  // kernels assume contiguous 4x128 query heads per row (stride 512)
    if (m <= 0) return;
    if (qsa_slot < 0 || qsa_slot >= n_qsa_slots)
        throw std::runtime_error("qsa_indexer_select_prefill_tc: bad slot");
    qsa_indexer_init();
    const int nb_max = (int)((pos_base + m) / cr);
    const int score_stride = (nb_max + 7) & ~7;
    const half* pooled_h = reinterpret_cast<const half*>(pooled);
    float* maxnorm = d_layer_maxnorm + qsa_slot;

    if (nb_max > *tracked_nb_host) {
        const int delta = nb_max - *tracked_nb_host;
        const int blocks = (delta + 3) / 4;
        qsa_update_pooled_max_norm_kernel<<<blocks, 128, 0, stream>>>(
            pooled_h, *tracked_nb_host, nb_max, maxnorm);
        check_cuda(cudaGetLastError(), "qsa update pooled max norm");
        *tracked_nb_host = nb_max;
    }

    half* qh = reinterpret_cast<half*>(q_half);
    half* sc = reinterpret_cast<half*>(scores_f16);
    if (nb_max <= kTopK) {
        qsa_rerank_topk512_kernel<<<m, 256, 0, stream>>>(q_idx, pooled_h, cand_idx, cand_count,
                                                         sel_out, m, (int)pos_base, cr);
        check_cuda(cudaGetLastError(), "qsa rerank dense");
        return;
    }

    qsa_prep_q_half_and_eps_kernel<<<m, 128, 0, stream>>>(
        q_idx, qh, row_eps, row_overflow, maxnorm, m);
    check_cuda(cudaGetLastError(), "qsa prep q half eps");

    dim3 grid_tc((unsigned)((m + 63) / 64), (unsigned)((nb_max + 63) / 64));
    qsa_block_scores_tc_kernel<<<grid_tc, 128, 0, stream>>>(
        qh, pooled_h, sc, row_overflow, m, nb_max, score_stride, (int)pos_base, cr);
    check_cuda(cudaGetLastError(), "qsa block scores tc");
    qsa_cert_select_prefill_kernel<<<m, 256, 0, stream>>>(
        sc, row_eps, row_overflow, cand_idx, cand_count, m, score_stride, (int)pos_base, cr);
    check_cuda(cudaGetLastError(), "qsa cert select");
    qsa_rerank_topk512_kernel<<<m, 256, 0, stream>>>(q_idx, pooled_h, cand_idx, cand_count,
                                                     sel_out, m, (int)pos_base, cr);
    check_cuda(cudaGetLastError(), "qsa rerank");
    qsa_exact_fallback_kernel<<<m, 256, 0, stream>>>(q_idx, pooled_h, cand_count, sel_out, m,
                                                     (int)pos_base, cr);
    check_cuda(cudaGetLastError(), "qsa exact fallback");}

}  // namespace xxq::cuda
