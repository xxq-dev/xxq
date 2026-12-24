// Original EXL3 trellis-dequantizing GEMV (exact fp16 codebook semantics, no weight materialisation).
//
// Math: W[out,in] = diag(svh) * H_n * inner * H_k * diag(suh); we consume the inner trellis in the
// rotated domain:
//   xh = half(H_128(x * suh) / sqrt(128))            (prep_x_kernel, stored in tile-lane order)
//   acc[out] = sum_in xh[in] * inner[in,out]         (trellis state -> exact fp16 codebook value)
//   y[out] = (H_128(acc) / sqrt(128)) * svh[out]     (warp-shuffle Hadamard over 128 columns)
//
// Lane mapping: each 16x16 tile packs its 256 K-bit states in a known bitstream order. Every group
// of 8 lanes owns one 16-output tile: lane c (0..7) reads the contiguous K-word bit slice holding
// states t=32c..32c+31, which map to output columns c and c+8 (all 16 input rows each):
//   state d (0..31) -> colsel = (d>>2)&1, row = (d&1) + 8*((d>>1)&1) + 2*((d>>3)&1) + 4*((d>>4)&1).
// The activation row order within each 16-row chunk is therefore permuted as
//   P = [0,1,8,9, 2,3,10,11, 4,5,12,13, 6,7,14,15]
// (prep_x_kernel writes xh in this order, so every state pair d, d+4 shares one activation value).
//
// Blocks cover 128 or 256 output columns and optionally split the K dimension across grid.y slices,
// with the last finishing slice summing partials via an atomic counter (per-row workspace).
#include "exl3_gemv.hpp"
#include "../quant/exl3.hpp"
#include <algorithm>
#include <cstdlib>
#include <cuda_fp16.h>
#include <stdexcept>
#include <string>

namespace xxq::cuda {

namespace {

constexpr float kInvSqrt128 = 0.08838834764831845f;
constexpr size_t kGemmMaxPartialFloats = 65536;
constexpr size_t kGemmMaxCounters = 8192;
constexpr size_t kGemmMaxInputsPerRow = 8192;
constexpr int kLanesPerTile = 8;
constexpr int kTilesPerGroup = 8;   // 8 tiles * 16 cols = 128 columns (one Hadamard n-block)
constexpr int kThreadsPerGroup = kLanesPerTile * kTilesPerGroup;  // 64
constexpr int kStagingKt = 4;       // kt rows staged into shared for K >= 5

__device__ __forceinline__ __half2 half2_bits(uint16_t lo, uint16_t hi) {
    uint32_t u = (uint32_t)lo | ((uint32_t)hi << 16);
    return *reinterpret_cast<__half2*>(&u);
}

// Exact mul1 codebook value for two states: byte-sum via dp4a builds the fp16 bit pattern
// 0x6400+bsum = (1024+bsum), then a fused fp16 multiply-add with the checkpoint's two fp16 scale
// constants gives the same bits as the reference half codebook table (checked over all 65536 states).
__device__ __forceinline__ float2 mul1_weights2(uint32_t s0, uint32_t s1) {
    uint32_t p0 = s0 * exl3::kMul1;
    uint32_t p1 = s1 * exl3::kMul1;
    uint32_t a0, a1;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(a0) : "r"(p0), "r"(0x01010101u), "r"(0x6400u));
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(a1) : "r"(p1), "r"(0x01010101u), "r"(0x6400u));
    const __half2 kinv2 = half2_bits(exl3::kKInvBits, exl3::kKInvBits);
    const __half2 kbias2 = half2_bits(exl3::kKBiasBits, exl3::kKBiasBits);
    const __half2 h = half2_bits((uint16_t)a0, (uint16_t)a1);
    const __half2 w = __hfma2(h, kinv2, kbias2);
    return make_float2(__low2float(w), __high2float(w));
}

// Raw half2 bits of the exact mul1 codebook values for two 16-bit trellis states.
__device__ __forceinline__ uint32_t mul1_half2_bits(uint32_t s0, uint32_t s1) {
    uint32_t p0 = s0 * exl3::kMul1;
    uint32_t p1 = s1 * exl3::kMul1;
    uint32_t a0, a1;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(a0) : "r"(p0), "r"(0x01010101u), "r"(0x6400u));
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(a1) : "r"(p1), "r"(0x01010101u), "r"(0x6400u));
    const __half2 kinv2 = half2_bits(exl3::kKInvBits, exl3::kKInvBits);
    const __half2 kbias2 = half2_bits(exl3::kKBiasBits, exl3::kKBiasBits);
    const __half2 h = half2_bits((uint16_t)a0, (uint16_t)a1);
    const __half2 w = __hfma2(h, kinv2, kbias2);
    return *reinterpret_cast<const uint32_t*>(&w);
}

// The trellis states are overlapping 16-bit windows of a big-endian bitstream: each word's bits
// are read MSB->LSB in memory order, and state t is the 16-bit window ending at stream bit (t+1)*K.
// State D of this lane chunk ends at chunk-relative position e=(D+1)*K; its low bit lies in word
// hi=(e-1)/32 at bit offset sh=(hi+1)*32-e, and older catch-up bits come from word hi-1 (or the
// previous lane chunk's last word when hi==0, tail-biting across tile boundaries).
template <int K, int D>
__device__ __forceinline__ uint32_t extract_state(const uint32_t* w, uint32_t prev_word) {
    constexpr int e = (D + 1) * K;
    constexpr int hi = (e - 1) >> 5;
    constexpr int sh = (hi + 1) * 32 - e;
    uint32_t prev = (hi > 0) ? w[hi - 1] : prev_word;
    uint64_t v = ((uint64_t)prev << 32) | (uint64_t)w[hi];
    return (uint32_t)((v >> sh) & 0xffffu);
}

template <int K, int G, int J>
__device__ __forceinline__ void accum_pair(const uint32_t* w, uint32_t prevw, float x, float& a0, float& a1) {
    constexpr int d0 = 8 * G + J;
    constexpr int d1 = 8 * G + 4 + J;
    uint32_t s0 = extract_state<K, d0>(w, prevw);
    uint32_t s1 = extract_state<K, d1>(w, prevw);
    float2 ww = mul1_weights2(s0, s1);
    a0 = __fmaf_rn(ww.x, x, a0);
    a1 = __fmaf_rn(ww.y, x, a1);
}

template <int K, int G>
__device__ __forceinline__ void accum_group4(const uint32_t* w, uint32_t prevw, const float* xv, float& a0, float& a1) {
    accum_pair<K, G, 0>(w, prevw, xv[4 * G + 0], a0, a1);
    accum_pair<K, G, 1>(w, prevw, xv[4 * G + 1], a0, a1);
    accum_pair<K, G, 2>(w, prevw, xv[4 * G + 2], a0, a1);
    accum_pair<K, G, 3>(w, prevw, xv[4 * G + 3], a0, a1);
}

template <int K>
__device__ __forceinline__ void accum_kt(const uint32_t* w, uint32_t prevw, const float* xv, float& a0, float& a1) {
    accum_group4<K, 0>(w, prevw, xv, a0, a1);
    accum_group4<K, 1>(w, prevw, xv, a0, a1);
    accum_group4<K, 2>(w, prevw, xv, a0, a1);
    accum_group4<K, 3>(w, prevw, xv, a0, a1);
}

// x (float rows) * suh (fp16) -> normalized H128 -> half, written in per-16 tile-lane order P.
__global__ __launch_bounds__(128)
void prep_x_kernel(const float* __restrict__ x, int ldx, const __half* __restrict__ suh,
                   int n_in, __half* __restrict__ xh, int m) {
    const int blk = blockIdx.x;
    const int row = blockIdx.y;
    if (row >= m) return;
    const int t = threadIdx.x;
    const int i = blk * 128 + t;
    __shared__ float sh[128];
    float v = x[(size_t)row * ldx + i] * __half2float(suh[i]);
    sh[t] = v;
    __syncthreads();
#pragma unroll
    for (int len = 1; len < 128; len <<= 1) {
        if ((t & len) == 0) {
            float a = sh[t], b = sh[t + len];
            sh[t] = a + b;
            sh[t + len] = a - b;
        }
        __syncthreads();
    }
    const int r = t & 15;
    const int p = ((r >> 1) & 3) * 4 + (r & 1) + 2 * ((r >> 3) & 1);
    xh[(size_t)row * n_in + blk * 128 + (t & ~15) + p] = __float2half(sh[t] * kInvSqrt128);
}

__device__ __forceinline__ void hadamard128_warp(float& v0, float& v1, float& v2, float& v3, int lane) {
    float s0 = v0 + v1, d0 = v0 - v1;
    float s1 = v2 + v3, d1 = v2 - v3;
    float h0 = s0 + s1, h1 = d0 + d1;
    float h2 = s0 - s1, h3 = d0 - d1;
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        float o0 = __shfl_xor_sync(0xffffffffu, h0, mask);
        float o1 = __shfl_xor_sync(0xffffffffu, h1, mask);
        float o2 = __shfl_xor_sync(0xffffffffu, h2, mask);
        float o3 = __shfl_xor_sync(0xffffffffu, h3, mask);
        bool neg = (lane & mask) != 0;
        h0 = neg ? (o0 - h0) : (h0 + o0);
        h1 = neg ? (o1 - h1) : (h1 + o1);
        h2 = neg ? (o2 - h2) : (h2 + o2);
        h3 = neg ? (o3 - h3) : (h3 + o3);
    }
    v0 = h0 * kInvSqrt128;
    v1 = h1 * kInvSqrt128;
    v2 = h2 * kInvSqrt128;
    v3 = h3 * kInvSqrt128;
}

template <int K, int GROUPS, bool SPLIT>
__global__ __launch_bounds__(kThreadsPerGroup * GROUPS)
void exl3_gemv_kernel(const uint32_t* __restrict__ trellis,
                      const __half* __restrict__ svh,
                      int kt, int nt, int ksplit,
                      const __half* __restrict__ xh,
                      float* __restrict__ y, int ldy, int m,
                      float* __restrict__ partials, int* __restrict__ counters) {
    constexpr int THREADS = kThreadsPerGroup * GROUPS;
    constexpr int TILES = kTilesPerGroup * GROUPS;
    constexpr int TILE_WORDS = 8 * K;  // uint32 words per 16x16 trellis tile

    const int tid = threadIdx.x;
    const int tile_local = tid >> 3;
    const int lane8 = tid & 7;
    const int group = tile_local >> 3;
    const int tile_in_group = tile_local & 7;
    const int nb = blockIdx.x;
    const int slice = blockIdx.y;
    const int row = blockIdx.z;
    const int tile_global = nb * TILES + tile_local;
    const int n_out = nt * 16;
    const int col_base = nb * (128 * GROUPS);

    const int kt0 = (kt * slice) / ksplit;
    const int kt1 = (kt * (slice + 1)) / ksplit;
    const int nk = kt1 - kt0;

    extern __shared__ __align__(16) uint8_t smem[];
    float* sact = reinterpret_cast<float*>(smem);
    float* sh_pre = sact + nk * 16;
    uint32_t* sw = reinterpret_cast<uint32_t*>(sh_pre + 128 * GROUPS);

    // Load this slice's transformed activations into shared (all lanes of all warps broadcast-read).
    const __half* xrow = xh + (size_t)row * (kt * 16);
    const int nact = nk * 16;
    for (int i = tid; i < nact; i += THREADS)
        sact[i] = __half2float(xrow[kt0 * 16 + i]);
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f;
    if constexpr (K == 4) {
        const int lane = tid & 31;
        const int prev_lane = (lane & ~7) | ((lane + 7) & 7);
        const uint32_t* p = trellis + ((size_t)kt0 * nt + tile_global) * TILE_WORDS + lane8 * K;
        const size_t kt_stride = (size_t)nt * TILE_WORDS;
        uint4 v_next = (nk > 0) ? __ldg(reinterpret_cast<const uint4*>(p)) : make_uint4(0, 0, 0, 0);
        for (int kl = 0; kl < nk; ++kl) {
            const uint4 v = v_next;
            if (kl + 1 < nk)
                v_next = __ldg(reinterpret_cast<const uint4*>(p + (size_t)(kl + 1) * kt_stride));
            uint32_t w[K] = {v.x, v.y, v.z, v.w};
            uint32_t prevw = __shfl_sync(0xffffffffu, v.w, prev_lane);
            accum_kt<K>(w, prevw, sact + kl * 16, a0, a1);
        }
    } else {
        constexpr int words_per_kt = TILES * TILE_WORDS;
        constexpr int vec_per_kt = words_per_kt / 4;
        const uint32_t* trellis_row = trellis + (size_t)nb * (TILES * TILE_WORDS);
        const size_t kt_stride = (size_t)nt * TILE_WORDS;
        for (int kb = 0; kb < nk; kb += kStagingKt) {
            const int nkt_b = (nk - kb < kStagingKt) ? (nk - kb) : kStagingKt;
            const int nvec = nkt_b * vec_per_kt;
            for (int idx = tid; idx < nvec; idx += THREADS) {
                const int kl = idx / vec_per_kt;
                const int within = idx - kl * vec_per_kt;
                const uint32_t* src = trellis_row + (size_t)(kt0 + kb + kl) * kt_stride + within * 4;
                *reinterpret_cast<uint4*>(sw + kl * words_per_kt + within * 4) =
                    *reinterpret_cast<const uint4*>(src);
            }
            __syncthreads();
            for (int kl = 0; kl < nkt_b; ++kl) {
                const uint32_t* p = sw + kl * words_per_kt + tile_local * TILE_WORDS + lane8 * K;
                uint32_t w[K];
#pragma unroll
                for (int i = 0; i < K; ++i) w[i] = p[i];
                uint32_t prevw = (lane8 > 0) ? p[-1] : p[TILE_WORDS - 1];
                accum_kt<K>(w, prevw, sact + (kb + kl) * 16, a0, a1);
            }
            __syncthreads();
        }
    }

    const int local_col0 = group * 128 + tile_in_group * 16 + lane8;
    if constexpr (!SPLIT) {
        sh_pre[local_col0] = a0;
        sh_pre[local_col0 + 8] = a1;
        __syncthreads();
    } else {
        const int grid_nb = gridDim.x;
        float* prow = partials + (size_t)row * (size_t)ksplit * (size_t)n_out;
        const int gcol0 = col_base + local_col0;
        prow[(size_t)slice * n_out + gcol0] = a0;
        prow[(size_t)slice * n_out + gcol0 + 8] = a1;
        __threadfence();
        __syncthreads();
        int* sflag = reinterpret_cast<int*>(smem);
        int* ctr = counters + (size_t)row * (size_t)grid_nb + nb;
        if (tid == 0) {
            int old = atomicAdd(ctr, 1);
            if (old == ksplit - 1) {
                *ctr = 0;
                *sflag = 1;
            } else {
                *sflag = 0;
            }
        }
        __syncthreads();
        if (*sflag == 0) return;
        for (int c = tid; c < 128 * GROUPS; c += THREADS) {
            float s = 0.0f;
            for (int sl = 0; sl < ksplit; ++sl)
                s += __ldcg(prow + (size_t)sl * n_out + col_base + c);
            sh_pre[c] = s;
        }
        __syncthreads();
    }

    const int warp = tid >> 5;
    if (warp < GROUPS) {
        const int lane = tid & 31;
        const int c0 = col_base + warp * 128 + lane * 4;
        float4 v = *reinterpret_cast<const float4*>(sh_pre + warp * 128 + lane * 4);
        hadamard128_warp(v.x, v.y, v.z, v.w, lane);
        // svh entries can be 4-byte (not 8-byte) aligned inside expert records.
        const uint32_t lo = *reinterpret_cast<const uint32_t*>(svh + c0);
        const uint32_t hi = *reinterpret_cast<const uint32_t*>(svh + c0 + 2);
        const __half2 sh0 = *reinterpret_cast<const __half2*>(&lo);
        const __half2 sh1 = *reinterpret_cast<const __half2*>(&hi);
        float s0 = __low2float(sh0), s1 = __high2float(sh0);
        float s2 = __low2float(sh1), s3 = __high2float(sh1);
        float* dst = y + (size_t)row * ldy + c0;
        dst[0] = v.x * s0;
        dst[1] = v.y * s1;
        dst[2] = v.z * s2;
        dst[3] = v.w * s3;
    }
}

template <int K, int GROUPS>
void launch_impl(const uint16_t* trellis, const void* suh, const void* svh_half, int kt, int nt,
                 int n_in, const float* x, int ldx, float* y, int ldy, int m, void* workspace,
                 cudaStream_t stream) {
    const int n_out = nt * 16;
    const int blocks_n = nt / (kTilesPerGroup * GROUPS);
    // Workspace layout is independent of the current shape (fixed capacities) so split-K counters
    // stay zeroed across calls with different n_in/n_out:
    //   [xh: m*8192 half] [partials: m*16384 f32] [counters: 8192 int].
    const size_t xh_cap_bytes = (size_t)m * kGemmMaxInputsPerRow * sizeof(uint16_t);
    const size_t partial_off = (xh_cap_bytes + 255) & ~(size_t)255;
    const size_t counters_off = partial_off + (size_t)m * kGemmMaxPartialFloats * sizeof(float);
    uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
    __half* xh = reinterpret_cast<__half*>(ws);
    float* partials = reinterpret_cast<float*>(ws + partial_off);
    int* counters = reinterpret_cast<int*>(ws + counters_off);

    prep_x_kernel<<<dim3(n_in / 128, m, 1), 128, 0, stream>>>(
        x, ldx, reinterpret_cast<const __half*>(suh), n_in, xh, m);

    int ksplit = 1;
    if (blocks_n < 64) ksplit = (64 + blocks_n - 1) / blocks_n;
    ksplit = std::max(1, std::min(ksplit, std::min(kt, 32)));
    ksplit = std::min(ksplit, std::max(1, (int)(kGemmMaxPartialFloats / (size_t)n_out)));

    const int max_nk = (kt + ksplit - 1) / ksplit;
    const size_t act_bytes = (size_t)max_nk * 16 * sizeof(float);
    const size_t pre_bytes = (size_t)128 * GROUPS * sizeof(float);
    const size_t w_bytes = (K == 4) ? 0
        : (size_t)kStagingKt * (kTilesPerGroup * GROUPS) * (8 * K) * sizeof(uint32_t);
    const size_t smem = act_bytes + pre_bytes + w_bytes + 16;

    dim3 grid(blocks_n, ksplit, m);
    if (ksplit == 1) {
        exl3_gemv_kernel<K, GROUPS, false><<<grid, kThreadsPerGroup * GROUPS, smem, stream>>>(
            reinterpret_cast<const uint32_t*>(trellis), reinterpret_cast<const __half*>(svh_half),
            kt, nt, ksplit, xh, y, ldy, m, partials, counters);
    } else {
        exl3_gemv_kernel<K, GROUPS, true><<<grid, kThreadsPerGroup * GROUPS, smem, stream>>>(
            reinterpret_cast<const uint32_t*>(trellis), reinterpret_cast<const __half*>(svh_half),
            kt, nt, ksplit, xh, y, ldy, m, partials, counters);
    }
}


struct MoeGateUpArgs {
    const uint32_t* tr[16];
    const __half* suh[16];
    const __half* svh[16];
    float* out[16];
    int kt, nt, ksplit, blocks_n;
};

struct MoeDownArgs {
    const uint32_t* tr[16];
    const __half* suh[16];
    const __half* svh[16];
    const float* x[16];
    float* y[16];
    int kt, nt, ksplit, blocks_n;
};

// Shared helper: transform this block's k-slice of x*suh with H128 and store half-rounded values in
// the per-16 tile-lane activation order sact[(kt local)*16 + P]. One warp per 128-input block.
template <int NUM_WARPS>
__device__ __forceinline__ void stage_activations_fused(const float* x, const __half* suh,
                                                        int kt0, int nk, int warp, int lane,
                                                        float* sact) {
    const int hb_count = nk >> 3;
    for (int hb = warp; hb < hb_count; hb += NUM_WARPS) {
        const int base = (kt0 + hb * 8) * 16 + lane * 4;
        float v0 = x[base + 0] * __half2float(suh[base + 0]);
        float v1 = x[base + 1] * __half2float(suh[base + 1]);
        float v2 = x[base + 2] * __half2float(suh[base + 2]);
        float v3 = x[base + 3] * __half2float(suh[base + 3]);
        hadamard128_warp(v0, v1, v2, v3, lane);
        const float vv[4] = {v0, v1, v2, v3};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = lane * 4 + j;
            const int r = i & 15;
            const int p = ((r >> 1) & 3) * 4 + (r & 1) + 2 * ((r >> 3) & 1);
            sact[(hb * 8 + (i >> 4)) * 16 + p] = __half2float(__float2half_rn(vv[j]));
        }
    }
}

template <bool ROUND_OUT>
__device__ __forceinline__ void finish_h128_block(const float* sh_pre, const __half* svh,
                                                  float* y, int col0, int lane) {
    float4 v = *reinterpret_cast<const float4*>(sh_pre + lane * 4);
    hadamard128_warp(v.x, v.y, v.z, v.w, lane);
    const uint32_t lo = *reinterpret_cast<const uint32_t*>(svh + col0 + lane * 4);
    const uint32_t hi = *reinterpret_cast<const uint32_t*>(svh + col0 + lane * 4 + 2);
    const __half2 h0 = *reinterpret_cast<const __half2*>(&lo);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&hi);
    const float s0 = __low2float(h0), s1 = __high2float(h0);
    const float s2 = __low2float(h1), s3 = __high2float(h1);
    float* dst = y + col0 + lane * 4;
    float o0 = v.x * s0, o1 = v.y * s1, o2 = v.z * s2, o3 = v.w * s3;
    if constexpr (ROUND_OUT) {
        o0 = __half2float(__float2half_rn(o0));
        o1 = __half2float(__float2half_rn(o1));
        o2 = __half2float(__float2half_rn(o2));
        o3 = __half2float(__float2half_rn(o3));
    }
    dst[0] = o0; dst[1] = o1; dst[2] = o2; dst[3] = o3;
}

template <bool ROUND_OUT>
__device__ __forceinline__ void grouped_k4_body(const uint32_t* const* tr,
                                                const __half* const* suh,
                                                const __half* const* svh,
                                                float* const* out, const float* x_for_suh,
                                                int kt, int nt, int ksplit, int blocks_n,
                                                int matrix, int cb, int slice,
                                                float* partials, int* counters, uint8_t* smem) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tile_local = tid >> 3;       // 0..31
    const int lane8 = tid & 7;
    const int group = tile_local >> 3;     // 0..3
    const int tile_in_group = tile_local & 7;
    const int tile_global = cb * 32 + tile_local;
    const int kt0 = (kt * slice) / ksplit;
    const int kt1 = (kt * (slice + 1)) / ksplit;
    const int nk = kt1 - kt0;
    const int n_out = nt * 16;
    const int col_base = cb * 512;

    float* sact = reinterpret_cast<float*>(smem);
    float* sh_pre = sact + nk * 16;

    stage_activations_fused<8>(x_for_suh, suh[matrix], kt0, nk, warp, lane, sact);
    __syncthreads();

    const uint32_t* trellis = tr[matrix];
    const int lane32 = tid & 31;
    const int prev_lane = (lane32 & ~7) | ((lane32 + 7) & 7);
    float a0 = 0.0f, a1 = 0.0f;
    const uint32_t* p = trellis + ((size_t)kt0 * nt + tile_global) * 32 + lane8 * 4;
    const size_t kt_stride = (size_t)nt * 32;
    uint4 v_next = (nk > 0) ? __ldg(reinterpret_cast<const uint4*>(p)) : make_uint4(0, 0, 0, 0);
    for (int kl = 0; kl < nk; ++kl) {
        const uint4 v = v_next;
        if (kl + 1 < nk)
            v_next = __ldg(reinterpret_cast<const uint4*>(p + (size_t)(kl + 1) * kt_stride));
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        uint32_t prevw = __shfl_sync(0xffffffffu, v.w, prev_lane);
        accum_kt<4>(w, prevw, sact + kl * 16, a0, a1);
    }

    const int local_col0 = group * 128 + tile_in_group * 16 + lane8;
    if (ksplit == 1) {
        sh_pre[local_col0] = a0;
        sh_pre[local_col0 + 8] = a1;
        __syncthreads();
    } else {
        float* prow = partials + (size_t)matrix * (size_t)ksplit * (size_t)n_out;
        const int gcol = col_base + local_col0;
        prow[(size_t)slice * n_out + gcol] = a0;
        prow[(size_t)slice * n_out + gcol + 8] = a1;
        __threadfence();
        __syncthreads();
        int* sflag = reinterpret_cast<int*>(smem);
        int* ctr = counters + blockIdx.x;
        if (tid == 0) {
            int old = atomicAdd(ctr, 1);
            if (old == ksplit - 1) {
                *ctr = 0;
                *sflag = 1;
            } else {
                *sflag = 0;
            }
        }
        __syncthreads();
        if (*sflag == 0) return;
        for (int c = tid; c < 512; c += 256) {
            float s = 0.0f;
            for (int sl = 0; sl < ksplit; ++sl)
                s += __ldcg(prow + (size_t)sl * n_out + col_base + c);
            sh_pre[c] = s;
        }
        __syncthreads();
    }

    if (warp < 4)
        finish_h128_block<ROUND_OUT>(sh_pre + warp * 128, svh[matrix] + col_base,
                                     out[matrix] + col_base, warp * 128, lane);
}

// Gate/up grouped kernel: matrix = expert*2 + proj (proj 0 gate, 1 up); round output to half.
__global__ __launch_bounds__(256)
void moe_gate_up_kernel(MoeGateUpArgs a, const float* x, float* partials, int* counters) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int blocks_n = a.blocks_n;
    const int matrix = blockIdx.x / blocks_n;
    const int cb = blockIdx.x % blocks_n;
    grouped_k4_body<true>(a.tr, a.suh, a.svh, a.out, x, a.kt, a.nt, a.ksplit, blocks_n,
                          matrix, cb, blockIdx.y, partials, counters, smem);
}

struct MoeGateUpArgsMulti {
    const uint32_t* tr[32];
    const __half* suh[32];
    const __half* svh[32];
    float* out[32];
    const float* x[32];
    int kt, nt, ksplit, blocks_n;
};
__global__ __launch_bounds__(256)
void moe_gate_up_multi_kernel(MoeGateUpArgsMulti a, float* partials, int* counters) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int blocks_n = a.blocks_n;
    const int matrix = blockIdx.x / blocks_n;
    const int cb = blockIdx.x % blocks_n;
    grouped_k4_body<true>(a.tr, a.suh, a.svh, a.out, a.x[matrix], a.kt, a.nt, a.ksplit, blocks_n,
                          matrix, cb, blockIdx.y, partials, counters, smem);
}

// Down projected grouped kernel: matrix = expert; writes fp32 per-expert output buffers.
__global__ __launch_bounds__(256)
void moe_down_kernel(MoeDownArgs a, float* partials, int* counters) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int blocks_n = a.blocks_n;
    const int matrix = blockIdx.x / blocks_n;
    const int cb = blockIdx.x % blocks_n;
    grouped_k4_body<false>(a.tr, a.suh, a.svh, a.y, a.x[matrix], a.kt, a.nt, a.ksplit, blocks_n,
                           matrix, cb, blockIdx.y, partials, counters, smem);
}



// ---------------------------------------------------------------------------------------------
// Tensor-core batched EXL3 GEMM v2 (sm_80+): register-decoded B fragments (per-lane 8-state
// windows), m16n8k16 fp32 accumulation, no per-k shared B staging or block barriers.
constexpr int kTc2BM = 32;
constexpr int kTc2BN = 128;
// Padded shared-A row stride (halfs): 136*2B = 68 words; gid*68 mod 32 = gid*4 breaks the
// 8-way bank conflict of the mma A-fragment loads (lanes with same tlane, different gid).
constexpr int kTcAStride = 136;

template <int K>
__device__ __forceinline__ void tc_extract8(const uint32_t* __restrict__ blk, int lane, uint32_t s[8]) {
    constexpr int W = 8 * K;  // words per 16x16 trellis block
    if constexpr (K == 4) {
        const uint32_t cur = __ldg(blk + lane);
        const uint32_t prev = __shfl_sync(0xffffffffu, cur, (lane + 31) & 31);
        const uint64_t v = ((uint64_t)prev << 32) | (uint64_t)cur;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int sh = 32 - 4 * (j + 1);
            s[j] = (uint32_t)((v >> sh) & 0xffffull);
        }
    } else {
        const int l8 = lane * 8;
        const int e0 = (l8 + 1) * K;
        const int base_hi = (e0 - 1) >> 5;
        auto wrap = [W](int i) { if (i < 0) i += W; else if (i >= W) i -= W; return i; };
        int i = wrap(base_hi - 1);
        uint32_t u0 = __ldg(blk + i);
        i = wrap(i + 1); uint32_t u1 = __ldg(blk + i);
        i = wrap(i + 1); uint32_t u2 = __ldg(blk + i);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int e = e0 + j * K;
            const int hi = (e - 1) >> 5;
            const int delta = hi - base_hi;
            const int sh = (hi + 1) * 32 - e;
            const uint32_t prev = (delta == 0) ? u0 : u1;
            const uint32_t cur = (delta == 0) ? u1 : u2;
            s[j] = __funnelshift_r(cur, prev, (uint32_t)sh) & 0xffffu;
        }
    }
}

template <int K, bool ROUND_OUT>
__global__ __launch_bounds__(128)
void exl3_gemm_tc_w4_kernel(const uint32_t* __restrict__ trellis,
                            const __half* __restrict__ suh,
                            const __half* __restrict__ svh,
                            int kt, int nt, const float* __restrict__ x, int ldx,
                            float* __restrict__ y, int ldy, int m) {
    constexpr int W = 8 * K;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tlane = lane & 3;
    const int nb = blockIdx.x, mblk = blockIdx.y;
    const int row_base = mblk * kTc2BM;
    const int col_base = nb * kTc2BN;
    const int tile_col_base = nb * 8 + warp * 2;

    extern __shared__ __align__(16) uint8_t smem[];
    __half* sh_a = reinterpret_cast<__half*>(smem);
    float* sh_out = reinterpret_cast<float*>(smem);

    float c[2][4][4];
#pragma unroll
    for (int mm = 0; mm < 2; ++mm)
#pragma unroll
        for (int nn = 0; nn < 4; ++nn)
#pragma unroll
            for (int q = 0; q < 4; ++q) c[mm][nn][q] = 0.0f;

    const int chunks = kt / 8;
    for (int ch = 0; ch < chunks; ++ch) {
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int r = warp * 8 + it;
            const int tok = row_base + r;
            uint2 out{0u, 0u};
            if (tok < m) {
                const int base_i = lane * 4;
                const float* xr = x + (size_t)tok * ldx + ch * 128 + base_i;
                const __half* sr = suh + ch * 128 + base_i;
                float v0 = xr[0] * __half2float(sr[0]);
                float v1 = xr[1] * __half2float(sr[1]);
                float v2 = xr[2] * __half2float(sr[2]);
                float v3 = xr[3] * __half2float(sr[3]);
                hadamard128_warp(v0, v1, v2, v3, lane);
                const uint16_t h0 = __half_as_ushort(__float2half_rn(v0));
                const uint16_t h1 = __half_as_ushort(__float2half_rn(v1));
                const uint16_t h2 = __half_as_ushort(__float2half_rn(v2));
                const uint16_t h3 = __half_as_ushort(__float2half_rn(v3));
                out.x = (uint32_t)h0 | ((uint32_t)h1 << 16);
                out.y = (uint32_t)h2 | ((uint32_t)h3 << 16);
            }
            *reinterpret_cast<uint2*>(sh_a + r * kTcAStride + lane * 4) = out;
        }
        __syncthreads();

        for (int kl = 0; kl < 8; ++kl) {
            const int kg = ch * 8 + kl;
            const int kin = kl * 16;
            const uint32_t* base = trellis + ((size_t)kg * nt + tile_col_base) * W;
            uint32_t st0[8], st1[8];
            tc_extract8<K>(base, lane, st0);
            tc_extract8<K>(base + W, lane, st1);
            uint32_t bb[4][2];
            bb[0][0] = mul1_half2_bits(st0[0], st0[1]);
            bb[0][1] = mul1_half2_bits(st0[2], st0[3]);
            bb[1][0] = mul1_half2_bits(st0[4], st0[5]);
            bb[1][1] = mul1_half2_bits(st0[6], st0[7]);
            bb[2][0] = mul1_half2_bits(st1[0], st1[1]);
            bb[2][1] = mul1_half2_bits(st1[2], st1[3]);
            bb[3][0] = mul1_half2_bits(st1[4], st1[5]);
            bb[3][1] = mul1_half2_bits(st1[6], st1[7]);
#pragma unroll
            for (int mm = 0; mm < 2; ++mm) {
                const int r0 = mm * 16 + gid;
                const int r1 = r0 + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sh_a + r0 * kTcAStride + kin + 2 * tlane);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sh_a + r1 * kTcAStride + kin + 2 * tlane);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sh_a + r0 * kTcAStride + kin + 8 + 2 * tlane);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sh_a + r1 * kTcAStride + kin + 8 + 2 * tlane);
#pragma unroll
                for (int nn = 0; nn < 4; ++nn) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(c[mm][nn][0]), "+f"(c[mm][nn][1]), "+f"(c[mm][nn][2]), "+f"(c[mm][nn][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bb[nn][0]), "r"(bb[nn][1]));
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mm = 0; mm < 2; ++mm) {
        const int r0 = mm * 16 + gid;
        const int r1 = r0 + 8;
        const int cbase = warp * 32;
#pragma unroll
        for (int nn = 0; nn < 4; ++nn) {
            const int c0 = cbase + nn * 8 + 2 * tlane;
            sh_out[r0 * 128 + c0] = c[mm][nn][0];
            sh_out[r0 * 128 + c0 + 1] = c[mm][nn][1];
            sh_out[r1 * 128 + c0] = c[mm][nn][2];
            sh_out[r1 * 128 + c0 + 1] = c[mm][nn][3];
        }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int r = warp * 8 + it;
        const int tok = row_base + r;
        if (tok >= m) continue;
        float4 v = *reinterpret_cast<const float4*>(sh_out + r * 128 + lane * 4);
        hadamard128_warp(v.x, v.y, v.z, v.w, lane);
        const int cglob = col_base + lane * 4;
        const uint32_t lo = *reinterpret_cast<const uint32_t*>(svh + cglob);
        const uint32_t hi = *reinterpret_cast<const uint32_t*>(svh + cglob + 2);
        const __half2 sh0 = *reinterpret_cast<const __half2*>(&lo);
        const __half2 sh1 = *reinterpret_cast<const __half2*>(&hi);
        float o0 = v.x * __low2float(sh0);
        float o1 = v.y * __high2float(sh0);
        float o2 = v.z * __low2float(sh1);
        float o3 = v.w * __high2float(sh1);
        if constexpr (ROUND_OUT) {
            o0 = __half2float(__float2half_rn(o0));
            o1 = __half2float(__float2half_rn(o1));
            o2 = __half2float(__float2half_rn(o2));
            o3 = __half2float(__float2half_rn(o3));
        }
        float* dst = y + (size_t)tok * ldy + cglob;
        dst[0] = o0; dst[1] = o1; dst[2] = o2; dst[3] = o3;
    }
}

template <int K, bool ROUND_OUT>
__global__ __launch_bounds__(256)
void exl3_gemm_tc_kernel(const uint32_t* __restrict__ trellis,
                             const __half* __restrict__ suh,
                             const __half* __restrict__ svh,
                             int kt, int nt, const float* __restrict__ x, int ldx,
                             float* __restrict__ y, int ldy, int m) {
    constexpr int W = 8 * K;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tlane = lane & 3;
    const int nb = blockIdx.x, mblk = blockIdx.y;
    const int row_base = mblk * kTc2BM;
    const int col_base = nb * kTc2BN;
    const int tile_col_base = nb * 8;
    const int tile_n = tile_col_base + warp;

    extern __shared__ __align__(16) uint8_t smem[];
    __half* sh_a = reinterpret_cast<__half*>(smem);   // [32][128] half
    float* sh_out = reinterpret_cast<float*>(smem);   // [32][128] f32 (post-loop overlay)

    float c[2][2][4];  // [m16][n8][4]
#pragma unroll
    for (int mm = 0; mm < 2; ++mm)
#pragma unroll
        for (int nn = 0; nn < 2; ++nn)
#pragma unroll
            for (int q = 0; q < 4; ++q) c[mm][nn][q] = 0.0f;

    const int chunks = kt / 8;
    for (int ch = 0; ch < chunks; ++ch) {
        // Stage half-rounded H128(x * suh) for this 128-input chunk (4 rows per warp).
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int r = warp * 4 + it;
            const int tok = row_base + r;
            uint2 out{0u, 0u};
            if (tok < m) {
                const int base_i = lane * 4;
                const float* xr = x + (size_t)tok * ldx + ch * 128 + base_i;
                const __half* sr = suh + ch * 128 + base_i;
                float v0 = xr[0] * __half2float(sr[0]);
                float v1 = xr[1] * __half2float(sr[1]);
                float v2 = xr[2] * __half2float(sr[2]);
                float v3 = xr[3] * __half2float(sr[3]);
                hadamard128_warp(v0, v1, v2, v3, lane);
                const uint16_t h0 = __half_as_ushort(__float2half_rn(v0));
                const uint16_t h1 = __half_as_ushort(__float2half_rn(v1));
                const uint16_t h2 = __half_as_ushort(__float2half_rn(v2));
                const uint16_t h3 = __half_as_ushort(__float2half_rn(v3));
                out.x = (uint32_t)h0 | ((uint32_t)h1 << 16);
                out.y = (uint32_t)h2 | ((uint32_t)h3 << 16);
            }
            *reinterpret_cast<uint2*>(sh_a + r * kTcAStride + lane * 4) = out;
        }
        __syncthreads();

        for (int kl = 0; kl < 8; ++kl) {
            const int kg = ch * 8 + kl;
            const int kin = kl * 16;
            const uint32_t* blk = trellis + ((size_t)kg * nt + tile_n) * W;
            uint32_t st[8];
            tc_extract8<K>(blk, lane, st);
            const uint32_t b0 = mul1_half2_bits(st[0], st[1]);
            const uint32_t b1 = mul1_half2_bits(st[2], st[3]);
            const uint32_t b2 = mul1_half2_bits(st[4], st[5]);
            const uint32_t b3 = mul1_half2_bits(st[6], st[7]);
#pragma unroll
            for (int mm = 0; mm < 2; ++mm) {
                const int r0 = mm * 16 + gid;
                const int r1 = r0 + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sh_a + r0 * kTcAStride + kin + 2 * tlane);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sh_a + r1 * kTcAStride + kin + 2 * tlane);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sh_a + r0 * kTcAStride + kin + 8 + 2 * tlane);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sh_a + r1 * kTcAStride + kin + 8 + 2 * tlane);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(c[mm][0][0]), "+f"(c[mm][0][1]), "+f"(c[mm][0][2]), "+f"(c[mm][0][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(c[mm][1][0]), "+f"(c[mm][1][1]), "+f"(c[mm][1][2]), "+f"(c[mm][1][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
            }
        }
        __syncthreads();
    }

    // Output: dump C [32 rows x 128 cols] to shared, then each warp applies H128 * svh to 4 rows.
#pragma unroll
    for (int mm = 0; mm < 2; ++mm) {
        const int r0 = mm * 16 + gid;
        const int r1 = r0 + 8;
        const int cbase = warp * 16;
#pragma unroll
        for (int nn = 0; nn < 2; ++nn) {
            const int c0 = cbase + nn * 8 + 2 * tlane;
            sh_out[r0 * 128 + c0] = c[mm][nn][0];
            sh_out[r0 * 128 + c0 + 1] = c[mm][nn][1];
            sh_out[r1 * 128 + c0] = c[mm][nn][2];
            sh_out[r1 * 128 + c0 + 1] = c[mm][nn][3];
        }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int r = warp * 4 + it;
        const int tok = row_base + r;
        if (tok >= m) continue;
        float4 v = *reinterpret_cast<const float4*>(sh_out + r * 128 + lane * 4);
        hadamard128_warp(v.x, v.y, v.z, v.w, lane);
        const int cglob = col_base + lane * 4;
        const uint32_t lo = *reinterpret_cast<const uint32_t*>(svh + cglob);
        const uint32_t hi = *reinterpret_cast<const uint32_t*>(svh + cglob + 2);
        const __half2 sh0 = *reinterpret_cast<const __half2*>(&lo);
        const __half2 sh1 = *reinterpret_cast<const __half2*>(&hi);
        float o0 = v.x * __low2float(sh0);
        float o1 = v.y * __high2float(sh0);
        float o2 = v.z * __low2float(sh1);
        float o3 = v.w * __high2float(sh1);
        if constexpr (ROUND_OUT) {
            o0 = __half2float(__float2half_rn(o0));
            o1 = __half2float(__float2half_rn(o1));
            o2 = __half2float(__float2half_rn(o2));
            o3 = __half2float(__float2half_rn(o3));
        }
        float* dst = y + (size_t)tok * ldy + cglob;
        dst[0] = o0; dst[1] = o1; dst[2] = o2; dst[3] = o3;
    }
}

constexpr int kBatchRows = 8;

template <int K, int M_T, int G, int J>
__device__ __forceinline__ void accum_pair_batched(const uint32_t* w, uint32_t prevw,
                                                   const float* xv, float* a0, float* a1) {
    constexpr int d0 = 8 * G + J;
    constexpr int d1 = 8 * G + 4 + J;
    uint32_t s0 = extract_state<K, d0>(w, prevw);
    uint32_t s1 = extract_state<K, d1>(w, prevw);
    float2 ww = mul1_weights2(s0, s1);
    const float4* xf = reinterpret_cast<const float4*>(xv + (4 * G + J) * M_T);
    float xv0[M_T];
#pragma unroll
    for (int q = 0; q < M_T / 4; ++q) {
        float4 t = xf[q];
        xv0[4 * q + 0] = t.x;
        xv0[4 * q + 1] = t.y;
        xv0[4 * q + 2] = t.z;
        xv0[4 * q + 3] = t.w;
    }
#pragma unroll
    for (int r = 0; r < M_T; ++r) {
        a0[r] = __fmaf_rn(ww.x, xv0[r], a0[r]);
        a1[r] = __fmaf_rn(ww.y, xv0[r], a1[r]);
    }
}

template <int K, int M_T, int G>
__device__ __forceinline__ void accum_group_batched(const uint32_t* w, uint32_t prevw,
                                                    const float* xv, float* a0, float* a1) {
    accum_pair_batched<K, M_T, G, 0>(w, prevw, xv, a0, a1);
    accum_pair_batched<K, M_T, G, 1>(w, prevw, xv, a0, a1);
    accum_pair_batched<K, M_T, G, 2>(w, prevw, xv, a0, a1);
    accum_pair_batched<K, M_T, G, 3>(w, prevw, xv, a0, a1);
}

template <int K, int M_T>
__device__ __forceinline__ void accum_kt_batched(const uint32_t* w, uint32_t prevw,
                                                 const float* xv, float* a0, float* a1) {
    accum_group_batched<K, M_T, 0>(w, prevw, xv, a0, a1);
    accum_group_batched<K, M_T, 1>(w, prevw, xv, a0, a1);
    accum_group_batched<K, M_T, 2>(w, prevw, xv, a0, a1);
    accum_group_batched<K, M_T, 3>(w, prevw, xv, a0, a1);
}

// Batched EXL3 GEMM: each block covers 128*GROUPS output columns and kBatchRows token rows,
// decoding every weight tile once and applying it to all rows (fused per-block activation H128).
template <int K, int GROUPS, bool ROUND_OUT>
__global__ __launch_bounds__(kThreadsPerGroup * GROUPS)
void exl3_gemm_batched_kernel(const uint32_t* __restrict__ trellis,
                              const __half* __restrict__ suh,
                              const __half* __restrict__ svh,
                              int kt, int nt, const float* __restrict__ x, int ldx,
                              float* __restrict__ y, int ldy, int m) {
    constexpr int THREADS = kThreadsPerGroup * GROUPS;
    constexpr int NWARPS = THREADS / 32;
    constexpr int TILES = kTilesPerGroup * GROUPS;
    constexpr int TILE_WORDS = 8 * K;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tile_local = tid >> 3;
    const int lane8 = tid & 7;
    const int group = tile_local >> 3;
    const int tile_in_group = tile_local & 7;
    const int nb = blockIdx.x;
    const int row_base = blockIdx.y * kBatchRows;
    const int rows_valid = min(kBatchRows, m - row_base);
    const int tile_global = nb * TILES + tile_local;
    const int col_block = nb * (128 * GROUPS);

    extern __shared__ __align__(16) uint8_t smem[];
    float* sact = reinterpret_cast<float*>(smem);           // 128 * M_T floats
    uint32_t* sw = reinterpret_cast<uint32_t*>(sact + 128 * kBatchRows);
    float* sh_out = reinterpret_cast<float*>(smem);         // overlaid after accumulation

    float a0[kBatchRows], a1[kBatchRows];
#pragma unroll
    for (int r = 0; r < kBatchRows; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; }

    const int chunks = kt / 8;
    const int lane32 = tid & 31;
    const int prev_lane = (lane32 & ~7) | ((lane32 + 7) & 7);
    for (int ch = 0; ch < chunks; ++ch) {
        if (rows_valid < kBatchRows) {
            for (int i = tid; i < 128 * kBatchRows; i += THREADS) sact[i] = 0.0f;
            __syncthreads();
        }
        // Stage activations: each warp transforms 128 inputs for one row.
        for (int r = warp; r < rows_valid; r += NWARPS) {
            const int base_i = ch * 128 + lane * 4;
            const float* xr = x + (size_t)(row_base + r) * ldx;
            float v0 = xr[base_i + 0] * __half2float(suh[base_i + 0]);
            float v1 = xr[base_i + 1] * __half2float(suh[base_i + 1]);
            float v2 = xr[base_i + 2] * __half2float(suh[base_i + 2]);
            float v3 = xr[base_i + 3] * __half2float(suh[base_i + 3]);
            hadamard128_warp(v0, v1, v2, v3, lane);
            const float vv[4] = {v0, v1, v2, v3};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i = lane * 4 + j;
                const int rr = i & 15;
                const int p = ((rr >> 1) & 3) * 4 + (rr & 1) + 2 * ((rr >> 3) & 1);
                const int idx = ((i >> 4) * 16 + p) * kBatchRows + r;
                sact[idx] = __half2float(__float2half_rn(vv[j]));
            }
        }
        if constexpr (K >= 5) {
            constexpr int words_per_kt = TILES * TILE_WORDS;
            constexpr int vec_per_kt = words_per_kt / 4;
            constexpr int total_vec = 8 * vec_per_kt;
            const uint32_t* trellis_row = trellis + (size_t)nb * (TILES * TILE_WORDS);
            const size_t kt_stride = (size_t)nt * TILE_WORDS;
            for (int idx = tid; idx < total_vec; idx += THREADS) {
                const int kl = idx / vec_per_kt;
                const int within = idx - kl * vec_per_kt;
                const uint32_t* src =
                    trellis_row + (size_t)(ch * 8 + kl) * kt_stride + within * 4;
                *reinterpret_cast<uint4*>(sw + kl * words_per_kt + within * 4) =
                    *reinterpret_cast<const uint4*>(src);
            }
        }
        __syncthreads();
        for (int kl = 0; kl < 8; ++kl) {
            const float* xv = sact + kl * 16 * kBatchRows;
            if constexpr (K == 4) {
                const uint32_t* p = trellis +
                    ((size_t)(ch * 8 + kl) * nt + tile_global) * TILE_WORDS + lane8 * 4;
                uint4 v = *reinterpret_cast<const uint4*>(p);
                uint32_t w[4] = {v.x, v.y, v.z, v.w};
                uint32_t prevw = __shfl_sync(0xffffffffu, v.w, prev_lane);
                accum_kt_batched<4, kBatchRows>(w, prevw, xv, a0, a1);
            } else {
                const uint32_t* p = sw + kl * (TILES * TILE_WORDS) +
                    tile_local * TILE_WORDS + lane8 * K;
                uint32_t w[K];
#pragma unroll
                for (int i = 0; i < K; ++i) w[i] = p[i];
                uint32_t prevw = (lane8 > 0) ? p[-1] : p[TILE_WORDS - 1];
                accum_kt_batched<K, kBatchRows>(w, prevw, xv, a0, a1);
            }
        }
        __syncthreads();
    }

    const int local_col0 = group * 128 + tile_in_group * 16 + lane8;
    for (int r = 0; r < rows_valid; ++r) {
        sh_out[r * (GROUPS * 128) + local_col0] = a0[r];
        sh_out[r * (GROUPS * 128) + local_col0 + 8] = a1[r];
    }
    __syncthreads();
    const int tasks = rows_valid * GROUPS;
    for (int t = warp; t < tasks; t += NWARPS) {
        const int r = t / GROUPS;
        const int g = t - r * GROUPS;
        const int local_col = g * 128 + lane * 4;
        float4 v = *reinterpret_cast<const float4*>(sh_out + r * (GROUPS * 128) + local_col);
        hadamard128_warp(v.x, v.y, v.z, v.w, lane);
        const int c0 = col_block + local_col;
        const uint32_t lo = *reinterpret_cast<const uint32_t*>(svh + c0);
        const uint32_t hi = *reinterpret_cast<const uint32_t*>(svh + c0 + 2);
        const __half2 h0 = *reinterpret_cast<const __half2*>(&lo);
        const __half2 h1 = *reinterpret_cast<const __half2*>(&hi);
        float o0 = v.x * __low2float(h0);
        float o1 = v.y * __high2float(h0);
        float o2 = v.z * __low2float(h1);
        float o3 = v.w * __high2float(h1);
        if constexpr (ROUND_OUT) {
            o0 = __half2float(__float2half_rn(o0));
            o1 = __half2float(__float2half_rn(o1));
            o2 = __half2float(__float2half_rn(o2));
            o3 = __half2float(__float2half_rn(o3));
        }
        float* dst = y + (size_t)(row_base + r) * ldy + c0;
        dst[0] = o0; dst[1] = o1; dst[2] = o2; dst[3] = o3;
    }
}




// Exact multi-row EXL3 GEMV: same math/reduction order as exl3_gemv_kernel per row, but each
// weight trellis tile is decoded once and applied to all rows. Uses prep_x_kernel (identical
// activation transform to single-row) for exactness.
template <int K, int GROUPS, bool SPLIT>
__global__ __launch_bounds__(kThreadsPerGroup * GROUPS)
void exl3_gemv_multi_kernel(const uint32_t* __restrict__ trellis,
                            const __half* __restrict__ svh,
                            int kt, int nt, int ksplit,
                            const __half* __restrict__ xh,
                            float* __restrict__ y, int ldy, int m,
                            float* __restrict__ partials, int* __restrict__ counters) {
    constexpr int THREADS = kThreadsPerGroup * GROUPS;
    constexpr int TILES = kTilesPerGroup * GROUPS;
    constexpr int TILE_WORDS = 8 * K;
    const int tid = threadIdx.x;
    const int tile_local = tid >> 3;
    const int lane8 = tid & 7;
    const int group = tile_local >> 3;
    const int tile_in_group = tile_local & 7;
    const int nb = blockIdx.x;
    const int slice = blockIdx.y;
    const int tile_global = nb * TILES + tile_local;
    const int n_out = nt * 16;
    const int col_base = nb * (128 * GROUPS);
    const int kt0 = (kt * slice) / ksplit;
    const int kt1 = (kt * (slice + 1)) / ksplit;
    const int nk = kt1 - kt0;
    const int nact = nk * 16;

    extern __shared__ __align__(16) uint8_t smem[];
    float* sact = reinterpret_cast<float*>(smem);            // [m][nk*16]
    float* sh_pre = sact + (size_t)m * nact;                 // [128*GROUPS]
    uint32_t* sw = reinterpret_cast<uint32_t*>(sh_pre + 128 * GROUPS);
    for (int idx = tid; idx < m * nact; idx += THREADS) {
        const int r = idx / nact;
        const int ii = idx - r * nact;
        sact[idx] = __half2float(xh[(size_t)r * (kt * 16) + (size_t)kt0 * 16 + ii]);
    }
    __syncthreads();

    float a0[8], a1[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; }
    if constexpr (K == 4) {
        const int lane = tid & 31;
        const int prev_lane = (lane & ~7) | ((lane + 7) & 7);
        const uint32_t* p = trellis + ((size_t)kt0 * nt + tile_global) * TILE_WORDS + lane8 * K;
        const size_t kt_stride = (size_t)nt * TILE_WORDS;
        uint4 v_next = (nk > 0) ? __ldg(reinterpret_cast<const uint4*>(p)) : make_uint4(0, 0, 0, 0);
        for (int kl = 0; kl < nk; ++kl) {
            const uint4 v = v_next;
            if (kl + 1 < nk)
                v_next = __ldg(reinterpret_cast<const uint4*>(p + (size_t)(kl + 1) * kt_stride));
            uint32_t w[4] = {v.x, v.y, v.z, v.w};
            uint32_t prevw = __shfl_sync(0xffffffffu, v.w, prev_lane);
            for (int r = 0; r < m; ++r)
                accum_kt<K>(w, prevw, sact + (size_t)r * nact + kl * 16, a0[r], a1[r]);
        }
    } else {
        constexpr int words_per_kt = TILES * TILE_WORDS;
        constexpr int vec_per_kt = words_per_kt / 4;
        const uint32_t* trellis_row = trellis + (size_t)nb * (TILES * TILE_WORDS);
        const size_t kt_stride = (size_t)nt * TILE_WORDS;
        for (int kb = 0; kb < nk; kb += kStagingKt) {
            const int nkt_b = (nk - kb < kStagingKt) ? (nk - kb) : kStagingKt;
            const int nvec = nkt_b * vec_per_kt;
            for (int idx = tid; idx < nvec; idx += THREADS) {
                const int kl = idx / vec_per_kt;
                const int within = idx - kl * vec_per_kt;
                const uint32_t* src = trellis_row + (size_t)(kt0 + kb + kl) * kt_stride + within * 4;
                *reinterpret_cast<uint4*>(sw + kl * words_per_kt + within * 4) =
                    *reinterpret_cast<const uint4*>(src);
            }
            __syncthreads();
            for (int kl = 0; kl < nkt_b; ++kl) {
                const uint32_t* p = sw + kl * words_per_kt + tile_local * TILE_WORDS + lane8 * K;
                uint32_t w[K];
#pragma unroll
                for (int i = 0; i < K; ++i) w[i] = p[i];
                uint32_t prevw = (lane8 > 0) ? p[-1] : p[TILE_WORDS - 1];
                for (int r = 0; r < m; ++r)
                    accum_kt<K>(w, prevw, sact + (size_t)r * nact + (kb + kl) * 16, a0[r], a1[r]);
            }
            __syncthreads();
        }
    }

    const int local_col0 = group * 128 + tile_in_group * 16 + lane8;
    const int warp = tid >> 5;
    if constexpr (!SPLIT) {
        for (int r = 0; r < m; ++r) {
            sh_pre[local_col0] = a0[r];
            sh_pre[local_col0 + 8] = a1[r];
            __syncthreads();
            if (warp < GROUPS) {
                const int lane = tid & 31;
                const int c0 = col_base + warp * 128 + lane * 4;
                float4 v = *reinterpret_cast<const float4*>(sh_pre + warp * 128 + lane * 4);
                hadamard128_warp(v.x, v.y, v.z, v.w, lane);
                const uint32_t lo = *reinterpret_cast<const uint32_t*>(svh + c0);
                const uint32_t hi = *reinterpret_cast<const uint32_t*>(svh + c0 + 2);
                const __half2 sh0 = *reinterpret_cast<const __half2*>(&lo);
                const __half2 sh1 = *reinterpret_cast<const __half2*>(&hi);
                float* dst = y + (size_t)r * ldy + c0;
                dst[0] = v.x * __low2float(sh0);
                dst[1] = v.y * __high2float(sh0);
                dst[2] = v.z * __low2float(sh1);
                dst[3] = v.w * __high2float(sh1);
            }
            __syncthreads();
        }
    } else {
        const int grid_nb = gridDim.x;
        for (int r = 0; r < m; ++r) {
            float* prow = partials + (size_t)r * (size_t)ksplit * (size_t)n_out;
            const int gcol0 = col_base + local_col0;
            prow[(size_t)slice * n_out + gcol0] = a0[r];
            prow[(size_t)slice * n_out + gcol0 + 8] = a1[r];
        }
        __threadfence();
        __syncthreads();
        __shared__ int sflag[8];
        if (tid == 0) {
            for (int r = 0; r < m; ++r) {
                int* ctr = counters + (size_t)r * (size_t)grid_nb + nb;
                int old = atomicAdd(ctr, 1);
                if (old == ksplit - 1) { *ctr = 0; sflag[r] = 1; }
                else sflag[r] = 0;
            }
        }
        __syncthreads();
        for (int r = 0; r < m; ++r) {
            if (!sflag[r]) continue;
            float* prow = partials + (size_t)r * (size_t)ksplit * (size_t)n_out;
            for (int c = tid; c < 128 * GROUPS; c += THREADS) {
                float s = 0.0f;
                for (int sl = 0; sl < ksplit; ++sl)
                    s += __ldcg(prow + (size_t)sl * n_out + col_base + c);
                sh_pre[c] = s;
            }
            __syncthreads();
            if (warp < GROUPS) {
                const int lane = tid & 31;
                const int c0 = col_base + warp * 128 + lane * 4;
                float4 v = *reinterpret_cast<const float4*>(sh_pre + warp * 128 + lane * 4);
                hadamard128_warp(v.x, v.y, v.z, v.w, lane);
                const uint32_t lo = *reinterpret_cast<const uint32_t*>(svh + c0);
                const uint32_t hi = *reinterpret_cast<const uint32_t*>(svh + c0 + 2);
                const __half2 sh0 = *reinterpret_cast<const __half2*>(&lo);
                const __half2 sh1 = *reinterpret_cast<const __half2*>(&hi);
                float* dst = y + (size_t)r * ldy + c0;
                dst[0] = v.x * __low2float(sh0);
                dst[1] = v.y * __high2float(sh0);
                dst[2] = v.z * __low2float(sh1);
                dst[3] = v.w * __high2float(sh1);
            }
            __syncthreads();
        }
    }
}

template <int K, int GROUPS>
bool launch_multi_impl(const uint16_t* trellis, const void* suh, const void* svh_half, int kt,
                       int nt, int n_in, const float* x, int ldx, float* y, int ldy, int m,
                       void* workspace, cudaStream_t stream) {
    const int n_out = nt * 16;
    const int blocks_n = nt / (kTilesPerGroup * GROUPS);
    if (blocks_n <= 0 || n_in % 128 != 0 || m < 2 || m > 8) return false;
    // Fixed layout for up to 8 rows so calls with different m never overlap counters/partials.
    constexpr int kMultiMaxRows = 8;
    const size_t xh_cap_bytes =
        (size_t)kMultiMaxRows * kGemmMaxInputsPerRow * sizeof(uint16_t);
    const size_t partial_off = (xh_cap_bytes + 255) & ~(size_t)255;
    const size_t counters_off =
        partial_off + (size_t)kMultiMaxRows * kGemmMaxPartialFloats * sizeof(float);
    uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
    __half* xh = reinterpret_cast<__half*>(ws);
    float* partials = reinterpret_cast<float*>(ws + partial_off);
    int* counters = reinterpret_cast<int*>(ws + counters_off);
    int ksplit = 1;
    if (blocks_n < 64) ksplit = (64 + blocks_n - 1) / blocks_n;
    ksplit = std::max(1, std::min(ksplit, std::min(kt, 32)));
    ksplit = std::min(ksplit, std::max(1, (int)(kGemmMaxPartialFloats / (size_t)n_out)));
    if ((size_t)m * (size_t)blocks_n > kGemmMaxCounters) return false;
    const int max_nk = (kt + ksplit - 1) / ksplit;
    const size_t act_bytes = (size_t)m * max_nk * 16 * sizeof(float);
    const size_t pre_bytes = (size_t)128 * GROUPS * sizeof(float);
    const size_t w_bytes = (K == 4) ? 0
        : (size_t)kStagingKt * (kTilesPerGroup * GROUPS) * (8 * K) * sizeof(uint32_t);
    const size_t smem = act_bytes + pre_bytes + w_bytes + 16;
    if (smem > 48 * 1024) return false;
    prep_x_kernel<<<dim3(n_in / 128, m, 1), 128, 0, stream>>>(
        x, ldx, reinterpret_cast<const __half*>(suh), n_in, xh, m);
    dim3 grid(blocks_n, ksplit, 1);
    if (ksplit == 1) {
        exl3_gemv_multi_kernel<K, GROUPS, false><<<grid, kThreadsPerGroup * GROUPS, smem, stream>>>(
            reinterpret_cast<const uint32_t*>(trellis), reinterpret_cast<const __half*>(svh_half),
            kt, nt, ksplit, xh, y, ldy, m, partials, counters);
    } else {
        exl3_gemv_multi_kernel<K, GROUPS, true><<<grid, kThreadsPerGroup * GROUPS, smem, stream>>>(
            reinterpret_cast<const uint32_t*>(trellis), reinterpret_cast<const __half*>(svh_half),
            kt, nt, ksplit, xh, y, ldy, m, partials, counters);
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("exl3_gemv_multi launch: ") + cudaGetErrorString(e));
    return true;
}

struct MoeGemmTaskDev {
    const uint32_t* tr;
    const __half* suh;
    const __half* svh;
    float* out;
    int row_start;
    int rows;
};

// Tensor-core grouped MoE prefill task kernel (K=4 experts): one block handles one
// expert/projection task chunk of up to 32 assignment rows and 128 output columns.
constexpr int kMoeTcBM = 32;
constexpr int kMoeTcBN = 128;

// 4-warp / 32-col tensor-core variant of the grouped MoE task kernel (shares the padded
// shared-A stride and register-decoded fragments with the dense w4 GEMM).
template <bool ROUND_OUT, bool INDIRECT>
__global__ __launch_bounds__(128)
void moe_expert_gemm_tc_w4_kernel(const MoeGemmTaskDev* __restrict__ tasks,
                                  const float* __restrict__ x, int ldx,
                                  const int32_t* __restrict__ row_src, int kt, int nt,
                                  int out_stride) {
    constexpr int K = 4;
    constexpr int W = 32;
    constexpr int S = kTcAStride;
    const MoeGemmTaskDev task = tasks[blockIdx.y];
    if (task.rows <= 0) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tlane = lane & 3;
    const int nb = blockIdx.x;
    const int row_base = task.row_start;
    const int col_base = nb * kMoeTcBN;
    const int tile_col_base = nb * 8 + warp * 2;
    const int rows_valid = min(kMoeTcBM, task.rows);

    extern __shared__ __align__(16) uint8_t smem[];
    __half* sh_a = reinterpret_cast<__half*>(smem);
    float* sh_out = reinterpret_cast<float*>(smem);

    float c[2][4][4];
#pragma unroll
    for (int mm = 0; mm < 2; ++mm)
#pragma unroll
        for (int nn = 0; nn < 4; ++nn)
#pragma unroll
            for (int q = 0; q < 4; ++q) c[mm][nn][q] = 0.0f;

    const int chunks = kt / 8;
    for (int ch = 0; ch < chunks; ++ch) {
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int r = warp * 8 + it;
            uint2 out{0u, 0u};
            if (r < rows_valid) {
                const int src_row = INDIRECT ? row_src[row_base + r] : (row_base + r);
                const int base_i = ch * 128 + lane * 4;
                const float* xr = x + (size_t)src_row * ldx + base_i;
                const __half* sr = task.suh + base_i;
                float v0 = xr[0] * __half2float(sr[0]);
                float v1 = xr[1] * __half2float(sr[1]);
                float v2 = xr[2] * __half2float(sr[2]);
                float v3 = xr[3] * __half2float(sr[3]);
                hadamard128_warp(v0, v1, v2, v3, lane);
                const uint16_t h0 = __half_as_ushort(__float2half_rn(v0));
                const uint16_t h1 = __half_as_ushort(__float2half_rn(v1));
                const uint16_t h2 = __half_as_ushort(__float2half_rn(v2));
                const uint16_t h3 = __half_as_ushort(__float2half_rn(v3));
                out.x = (uint32_t)h0 | ((uint32_t)h1 << 16);
                out.y = (uint32_t)h2 | ((uint32_t)h3 << 16);
            }
            *reinterpret_cast<uint2*>(sh_a + r * S + lane * 4) = out;
        }
        __syncthreads();

        for (int kl = 0; kl < 8; ++kl) {
            const int kg = ch * 8 + kl;
            const int kin = kl * 16;
            const uint32_t* base = task.tr + ((size_t)kg * nt + tile_col_base) * W;
            uint32_t st0[8], st1[8];
            tc_extract8<K>(base, lane, st0);
            tc_extract8<K>(base + W, lane, st1);
            uint32_t bb[4][2];
            bb[0][0] = mul1_half2_bits(st0[0], st0[1]);
            bb[0][1] = mul1_half2_bits(st0[2], st0[3]);
            bb[1][0] = mul1_half2_bits(st0[4], st0[5]);
            bb[1][1] = mul1_half2_bits(st0[6], st0[7]);
            bb[2][0] = mul1_half2_bits(st1[0], st1[1]);
            bb[2][1] = mul1_half2_bits(st1[2], st1[3]);
            bb[3][0] = mul1_half2_bits(st1[4], st1[5]);
            bb[3][1] = mul1_half2_bits(st1[6], st1[7]);
#pragma unroll
            for (int mm = 0; mm < 2; ++mm) {
                const int r0 = mm * 16 + gid;
                const int r1 = r0 + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sh_a + r0 * S + kin + 2 * tlane);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sh_a + r1 * S + kin + 2 * tlane);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sh_a + r0 * S + kin + 8 + 2 * tlane);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sh_a + r1 * S + kin + 8 + 2 * tlane);
#pragma unroll
                for (int nn = 0; nn < 4; ++nn) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(c[mm][nn][0]), "+f"(c[mm][nn][1]), "+f"(c[mm][nn][2]), "+f"(c[mm][nn][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bb[nn][0]), "r"(bb[nn][1]));
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mm = 0; mm < 2; ++mm) {
        const int r0 = mm * 16 + gid;
        const int r1 = r0 + 8;
        const int cbase = warp * 32;
#pragma unroll
        for (int nn = 0; nn < 4; ++nn) {
            const int c0 = cbase + nn * 8 + 2 * tlane;
            sh_out[r0 * 128 + c0] = c[mm][nn][0];
            sh_out[r0 * 128 + c0 + 1] = c[mm][nn][1];
            sh_out[r1 * 128 + c0] = c[mm][nn][2];
            sh_out[r1 * 128 + c0 + 1] = c[mm][nn][3];
        }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int r = warp * 8 + it;
        if (r >= rows_valid) continue;
        float4 v = *reinterpret_cast<const float4*>(sh_out + r * 128 + lane * 4);
        hadamard128_warp(v.x, v.y, v.z, v.w, lane);
        const int c0 = col_base + lane * 4;
        const uint32_t lo = *reinterpret_cast<const uint32_t*>(task.svh + c0);
        const uint32_t hi = *reinterpret_cast<const uint32_t*>(task.svh + c0 + 2);
        const __half2 h0 = *reinterpret_cast<const __half2*>(&lo);
        const __half2 h1 = *reinterpret_cast<const __half2*>(&hi);
        float o0 = v.x * __low2float(h0);
        float o1 = v.y * __high2float(h0);
        float o2 = v.z * __low2float(h1);
        float o3 = v.w * __high2float(h1);
        if constexpr (ROUND_OUT) {
            o0 = __half2float(__float2half_rn(o0));
            o1 = __half2float(__float2half_rn(o1));
            o2 = __half2float(__float2half_rn(o2));
            o3 = __half2float(__float2half_rn(o3));
        }
        float* dst = task.out + (size_t)r * out_stride + c0;
        dst[0] = o0; dst[1] = o1; dst[2] = o2; dst[3] = o3;
    }
}


template <bool ROUND_OUT, bool INDIRECT>
__global__ __launch_bounds__(256)
void moe_expert_gemm_tc_kernel(const MoeGemmTaskDev* __restrict__ tasks,
                               const float* __restrict__ x, int ldx,
                               const int32_t* __restrict__ row_src, int kt, int nt,
                               int out_stride) {
    constexpr int K = 4;
    constexpr int W = 8 * K;  // 32 words per 16x16 trellis block
    const MoeGemmTaskDev task = tasks[blockIdx.y];
    if (task.rows <= 0) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tlane = lane & 3;
    const int nb = blockIdx.x;
    const int row_base = task.row_start;
    const int col_base = nb * kMoeTcBN;
    const int tile_col_base = nb * 8;
    const int tile_n = tile_col_base + warp;
    const int rows_valid = min(kMoeTcBM, task.rows);

    extern __shared__ __align__(16) uint8_t smem[];
    __half* sh_a = reinterpret_cast<__half*>(smem);   // [32][128] half = 8 KiB
    float* sh_out = reinterpret_cast<float*>(smem);   // [32][128] f32 = 16 KiB overlay

    float c[2][2][4];
#pragma unroll
    for (int mm = 0; mm < 2; ++mm)
#pragma unroll
        for (int nn = 0; nn < 2; ++nn)
#pragma unroll
            for (int q = 0; q < 4; ++q) c[mm][nn][q] = 0.0f;

    const int chunks = kt / 8;
    for (int ch = 0; ch < chunks; ++ch) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int r = warp * 4 + it;
            uint2 out{0u, 0u};
            if (r < rows_valid) {
                const int src_row = INDIRECT ? row_src[row_base + r] : (row_base + r);
                const int base_i = ch * 128 + lane * 4;
                const float* xr = x + (size_t)src_row * ldx + base_i;
                const __half* sr = task.suh + base_i;
                float v0 = xr[0] * __half2float(sr[0]);
                float v1 = xr[1] * __half2float(sr[1]);
                float v2 = xr[2] * __half2float(sr[2]);
                float v3 = xr[3] * __half2float(sr[3]);
                hadamard128_warp(v0, v1, v2, v3, lane);
                const uint16_t h0 = __half_as_ushort(__float2half_rn(v0));
                const uint16_t h1 = __half_as_ushort(__float2half_rn(v1));
                const uint16_t h2 = __half_as_ushort(__float2half_rn(v2));
                const uint16_t h3 = __half_as_ushort(__float2half_rn(v3));
                out.x = (uint32_t)h0 | ((uint32_t)h1 << 16);
                out.y = (uint32_t)h2 | ((uint32_t)h3 << 16);
            }
            *reinterpret_cast<uint2*>(sh_a + r * kTcAStride + lane * 4) = out;
        }
        __syncthreads();

        for (int kl = 0; kl < 8; ++kl) {
            const int kg = ch * 8 + kl;
            const int kin = kl * 16;
            const uint32_t* blk = task.tr + ((size_t)kg * nt + tile_n) * W;
            uint32_t st[8];
            tc_extract8<K>(blk, lane, st);
            const uint32_t b0 = mul1_half2_bits(st[0], st[1]);
            const uint32_t b1 = mul1_half2_bits(st[2], st[3]);
            const uint32_t b2 = mul1_half2_bits(st[4], st[5]);
            const uint32_t b3 = mul1_half2_bits(st[6], st[7]);
#pragma unroll
            for (int mm = 0; mm < 2; ++mm) {
                const int r0 = mm * 16 + gid;
                const int r1 = r0 + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sh_a + r0 * kTcAStride + kin + 2 * tlane);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sh_a + r1 * kTcAStride + kin + 2 * tlane);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sh_a + r0 * kTcAStride + kin + 8 + 2 * tlane);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sh_a + r1 * kTcAStride + kin + 8 + 2 * tlane);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(c[mm][0][0]), "+f"(c[mm][0][1]), "+f"(c[mm][0][2]), "+f"(c[mm][0][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(c[mm][1][0]), "+f"(c[mm][1][1]), "+f"(c[mm][1][2]), "+f"(c[mm][1][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mm = 0; mm < 2; ++mm) {
        const int r0 = mm * 16 + gid;
        const int r1 = r0 + 8;
        const int cbase = warp * 16;
#pragma unroll
        for (int nn = 0; nn < 2; ++nn) {
            const int c0 = cbase + nn * 8 + 2 * tlane;
            sh_out[r0 * 128 + c0] = c[mm][nn][0];
            sh_out[r0 * 128 + c0 + 1] = c[mm][nn][1];
            sh_out[r1 * 128 + c0] = c[mm][nn][2];
            sh_out[r1 * 128 + c0 + 1] = c[mm][nn][3];
        }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int r = warp * 4 + it;
        if (r >= rows_valid) continue;
        float4 v = *reinterpret_cast<const float4*>(sh_out + r * 128 + lane * 4);
        hadamard128_warp(v.x, v.y, v.z, v.w, lane);
        const int c0 = col_base + lane * 4;
        const uint32_t lo = *reinterpret_cast<const uint32_t*>(task.svh + c0);
        const uint32_t hi = *reinterpret_cast<const uint32_t*>(task.svh + c0 + 2);
        const __half2 h0 = *reinterpret_cast<const __half2*>(&lo);
        const __half2 h1 = *reinterpret_cast<const __half2*>(&hi);
        float o0 = v.x * __low2float(h0);
        float o1 = v.y * __high2float(h0);
        float o2 = v.z * __low2float(h1);
        float o3 = v.w * __high2float(h1);
        if constexpr (ROUND_OUT) {
            o0 = __half2float(__float2half_rn(o0));
            o1 = __half2float(__float2half_rn(o1));
            o2 = __half2float(__float2half_rn(o2));
            o3 = __half2float(__float2half_rn(o3));
        }
        float* dst = task.out + (size_t)r * out_stride + c0;
        dst[0] = o0; dst[1] = o1; dst[2] = o2; dst[3] = o3;
    }
}


template <bool ROUND_OUT, bool INDIRECT>
__global__ __launch_bounds__(128)
void moe_expert_gemm_task_kernel(const MoeGemmTaskDev* __restrict__ tasks,
                                 const float* __restrict__ x, int ldx,
                                 const int32_t* __restrict__ row_src, int kt, int nt,
                                 int out_stride) {
    constexpr int K = 4;
    constexpr int GROUPS = 2;
    constexpr int THREADS = 128;
    constexpr int NWARPS = 4;
    constexpr int TILES = 16;
    constexpr int TILE_WORDS = 32;
    const MoeGemmTaskDev task = tasks[blockIdx.y];
    if (task.rows <= 0) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tile_local = tid >> 3;
    const int lane8 = tid & 7;
    const int group = tile_local >> 3;
    const int tile_in_group = tile_local & 7;
    const int nb = blockIdx.x;
    const int tile_global = nb * TILES + tile_local;
    const int col_block = nb * (128 * GROUPS);
    const int rows_valid = min(kBatchRows, task.rows);
    const int row_base = task.row_start;

    extern __shared__ __align__(16) uint8_t smem[];
    float* sact = reinterpret_cast<float*>(smem);
    float* sh_out = reinterpret_cast<float*>(smem);

    float a0[kBatchRows], a1[kBatchRows];
#pragma unroll
    for (int r = 0; r < kBatchRows; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; }

    const int chunks = kt / 8;
    const int lane32 = tid & 31;
    const int prev_lane = (lane32 & ~7) | ((lane32 + 7) & 7);
    for (int ch = 0; ch < chunks; ++ch) {
        if (rows_valid < kBatchRows) {
            for (int i = tid; i < 128 * kBatchRows; i += THREADS) sact[i] = 0.0f;
            __syncthreads();
        }
        for (int r = warp; r < rows_valid; r += NWARPS) {
            const int src_row = INDIRECT ? row_src[row_base + r] : (row_base + r);
            const int base_i = ch * 128 + lane * 4;
            const float* xr = x + (size_t)src_row * ldx;
            float v0 = xr[base_i + 0] * __half2float(task.suh[base_i + 0]);
            float v1 = xr[base_i + 1] * __half2float(task.suh[base_i + 1]);
            float v2 = xr[base_i + 2] * __half2float(task.suh[base_i + 2]);
            float v3 = xr[base_i + 3] * __half2float(task.suh[base_i + 3]);
            hadamard128_warp(v0, v1, v2, v3, lane);
            const float vv[4] = {v0, v1, v2, v3};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i = lane * 4 + j;
                const int rr = i & 15;
                const int p = ((rr >> 1) & 3) * 4 + (rr & 1) + 2 * ((rr >> 3) & 1);
                sact[((i >> 4) * 16 + p) * kBatchRows + r] =
                    __half2float(__float2half_rn(vv[j]));
            }
        }
        __syncthreads();
        for (int kl = 0; kl < 8; ++kl) {
            const float* xv = sact + kl * 16 * kBatchRows;
            const uint32_t* p = task.tr +
                ((size_t)(ch * 8 + kl) * nt + tile_global) * TILE_WORDS + lane8 * 4;
            uint4 v = *reinterpret_cast<const uint4*>(p);
            uint32_t w[4] = {v.x, v.y, v.z, v.w};
            uint32_t prevw = __shfl_sync(0xffffffffu, v.w, prev_lane);
            accum_kt_batched<4, kBatchRows>(w, prevw, xv, a0, a1);
        }
        __syncthreads();
    }

    const int local_col0 = group * 128 + tile_in_group * 16 + lane8;
    for (int r = 0; r < rows_valid; ++r) {
        sh_out[r * (GROUPS * 128) + local_col0] = a0[r];
        sh_out[r * (GROUPS * 128) + local_col0 + 8] = a1[r];
    }
    __syncthreads();
    const int tasks_n = rows_valid * GROUPS;
    for (int t = warp; t < tasks_n; t += NWARPS) {
        const int r = t / GROUPS;
        const int g = t - r * GROUPS;
        const int local_col = g * 128 + lane * 4;
        float4 v = *reinterpret_cast<const float4*>(sh_out + r * (GROUPS * 128) + local_col);
        hadamard128_warp(v.x, v.y, v.z, v.w, lane);
        const int c0 = col_block + local_col;
        const uint32_t lo = *reinterpret_cast<const uint32_t*>(task.svh + c0);
        const uint32_t hi = *reinterpret_cast<const uint32_t*>(task.svh + c0 + 2);
        const __half2 h0 = *reinterpret_cast<const __half2*>(&lo);
        const __half2 h1 = *reinterpret_cast<const __half2*>(&hi);
        float o0 = v.x * __low2float(h0);
        float o1 = v.y * __high2float(h0);
        float o2 = v.z * __low2float(h1);
        float o3 = v.w * __high2float(h1);
        if constexpr (ROUND_OUT) {
            o0 = __half2float(__float2half_rn(o0));
            o1 = __half2float(__float2half_rn(o1));
            o2 = __half2float(__float2half_rn(o2));
            o3 = __half2float(__float2half_rn(o3));
        }
        float* dst = task.out + (size_t)r * out_stride + c0;
        dst[0] = o0; dst[1] = o1; dst[2] = o2; dst[3] = o3;
    }
}

inline void grouped_workspace(void* workspace, int m_ignored, float*& partials, int*& counters) {
    (void)m_ignored;
    uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
    const size_t xh_cap = (size_t)kGemmMaxInputsPerRow * sizeof(uint16_t);
    const size_t partial_off = (xh_cap + 255) & ~(size_t)255;
    const size_t counters_off = partial_off + kGemmMaxPartialFloats * sizeof(float);
    partials = reinterpret_cast<float*>(ws + partial_off);
    counters = reinterpret_cast<int*>(ws + counters_off);
}

}  // namespace

size_t exl3_gemv_workspace_bytes(int n_in, int n_out, int m) {
    (void)n_out;
    if (n_in > (int)kGemmMaxInputsPerRow) throw std::runtime_error("exl3_gemv: n_in exceeds workspace cap");
    const size_t xh_cap_bytes = (size_t)m * kGemmMaxInputsPerRow * sizeof(uint16_t);
    const size_t partial_off = (xh_cap_bytes + 255) & ~(size_t)255;
    return partial_off + (size_t)m * kGemmMaxPartialFloats * sizeof(float) +
           kGemmMaxCounters * sizeof(int);
}

void moe_gate_up_grouped(const MoeGateUpExpert* experts, int n_experts, int kt, int nt, int ksplit,
                         const float* x, float* gate_out, float* up_out, int out_stride,
                         void* workspace, cudaStream_t stream) {
    if (n_experts < 1 || n_experts > 16) throw std::runtime_error("moe_gate_up_grouped: n_experts");
    if (nt % 32 != 0) throw std::runtime_error("moe_gate_up_grouped: nt must be multiple of 32");
    if (kt % 8 != 0) throw std::runtime_error("moe_gate_up_grouped: kt must be multiple of 8");
    if (ksplit < 1 || (kt / 8) % ksplit != 0)
        throw std::runtime_error("moe_gate_up_grouped: ksplit must divide kt/8");
    if ((size_t)n_experts * 2 * (size_t)(nt / 32) > kGemmMaxCounters)
        throw std::runtime_error("moe_gate_up_grouped: counters overflow");
    MoeGateUpArgs a{};
    a.kt = kt; a.nt = nt; a.ksplit = ksplit; a.blocks_n = nt / 32;
    for (int e = 0; e < n_experts; ++e) {
        a.tr[2 * e] = reinterpret_cast<const uint32_t*>(experts[e].gate_trellis);
        a.suh[2 * e] = reinterpret_cast<const __half*>(experts[e].gate_suh);
        a.svh[2 * e] = reinterpret_cast<const __half*>(experts[e].gate_svh);
        a.out[2 * e] = gate_out + (size_t)e * out_stride;
        a.tr[2 * e + 1] = reinterpret_cast<const uint32_t*>(experts[e].up_trellis);
        a.suh[2 * e + 1] = reinterpret_cast<const __half*>(experts[e].up_suh);
        a.svh[2 * e + 1] = reinterpret_cast<const __half*>(experts[e].up_svh);
        a.out[2 * e + 1] = up_out + (size_t)e * out_stride;
    }
    float* partials = nullptr;
    int* counters = nullptr;
    grouped_workspace(workspace, 1, partials, counters);
    const int n_out = nt * 16;
    if ((size_t)2 * n_experts * (size_t)ksplit * (size_t)n_out > kGemmMaxPartialFloats)
        throw std::runtime_error("moe_gate_up_grouped: partials overflow");
    const int max_nk = kt / ksplit;
    const size_t smem = (size_t)max_nk * 16 * sizeof(float) + 512 * sizeof(float) + 16;
    dim3 grid(n_experts * 2 * a.blocks_n, ksplit, 1);
    moe_gate_up_kernel<<<grid, 256, smem, stream>>>(a, x, partials, counters);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) throw std::runtime_error(std::string("moe_gate_up launch: ") + cudaGetErrorString(err));
}

void moe_gate_up_grouped_multi(const MoeGateUpExpert* experts, const float* const* x_ptrs,
                               int n_experts, int kt, int nt, int ksplit, float* gate_out,
                               float* up_out, int out_stride, void* workspace,
                               cudaStream_t stream) {
    if (n_experts < 1 || n_experts > 16) throw std::runtime_error("moe_gate_up_grouped_multi: n_experts");
    if (nt % 32 != 0) throw std::runtime_error("moe_gate_up_grouped_multi: nt must be multiple of 32");
    if (kt % 8 != 0) throw std::runtime_error("moe_gate_up_grouped_multi: kt must be multiple of 8");
    if (ksplit < 1 || (kt / 8) % ksplit != 0)
        throw std::runtime_error("moe_gate_up_grouped_multi: ksplit must divide kt/8");
    if ((size_t)n_experts * 2 * (size_t)(nt / 32) > kGemmMaxCounters)
        throw std::runtime_error("moe_gate_up_grouped_multi: counters overflow");
    MoeGateUpArgsMulti a{};
    a.kt = kt; a.nt = nt; a.ksplit = ksplit; a.blocks_n = nt / 32;
    for (int e = 0; e < n_experts; ++e) {
        a.tr[2 * e] = reinterpret_cast<const uint32_t*>(experts[e].gate_trellis);
        a.suh[2 * e] = reinterpret_cast<const __half*>(experts[e].gate_suh);
        a.svh[2 * e] = reinterpret_cast<const __half*>(experts[e].gate_svh);
        a.out[2 * e] = gate_out + (size_t)e * out_stride;
        a.tr[2 * e + 1] = reinterpret_cast<const uint32_t*>(experts[e].up_trellis);
        a.suh[2 * e + 1] = reinterpret_cast<const __half*>(experts[e].up_suh);
        a.svh[2 * e + 1] = reinterpret_cast<const __half*>(experts[e].up_svh);
        a.out[2 * e + 1] = up_out + (size_t)e * out_stride;
        a.x[2 * e] = x_ptrs[e];
        a.x[2 * e + 1] = x_ptrs[e];
    }
    float* partials = nullptr;
    int* counters = nullptr;
    grouped_workspace(workspace, 1, partials, counters);
    const int n_out = nt * 16;
    if ((size_t)2 * n_experts * (size_t)ksplit * (size_t)n_out > kGemmMaxPartialFloats)
        throw std::runtime_error("moe_gate_up_grouped_multi: partials overflow");
    const int max_nk = kt / ksplit;
    const size_t smem = (size_t)max_nk * 16 * sizeof(float) + 512 * sizeof(float) + 16;
    dim3 grid(n_experts * 2 * a.blocks_n, ksplit, 1);
    moe_gate_up_multi_kernel<<<grid, 256, smem, stream>>>(a, partials, counters);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) throw std::runtime_error(std::string("moe_gate_up_multi launch: ") + cudaGetErrorString(err));
}

void moe_down_grouped(const MoeDownExpert* experts, int n_experts, int kt, int nt, int ksplit,
                      void* workspace, cudaStream_t stream) {
    if (n_experts < 1 || n_experts > 16) throw std::runtime_error("moe_down_grouped: n_experts");
    if (nt % 32 != 0) throw std::runtime_error("moe_down_grouped: nt must be multiple of 32");
    if (kt % 8 != 0) throw std::runtime_error("moe_down_grouped: kt must be multiple of 8");
    if (ksplit < 1 || (kt / 8) % ksplit != 0)
        throw std::runtime_error("moe_down_grouped: ksplit must divide kt/8");
    MoeDownArgs a{};
    a.kt = kt; a.nt = nt; a.ksplit = ksplit; a.blocks_n = nt / 32;
    for (int e = 0; e < n_experts; ++e) {
        a.tr[e] = reinterpret_cast<const uint32_t*>(experts[e].down_trellis);
        a.suh[e] = reinterpret_cast<const __half*>(experts[e].down_suh);
        a.svh[e] = reinterpret_cast<const __half*>(experts[e].down_svh);
        a.x[e] = experts[e].x;
        a.y[e] = experts[e].y;
    }
    float* partials = nullptr;
    int* counters = nullptr;
    grouped_workspace(workspace, 1, partials, counters);
    const int n_out = nt * 16;
    if ((size_t)n_experts * (size_t)ksplit * (size_t)n_out > kGemmMaxPartialFloats)
        throw std::runtime_error("moe_down_grouped: partials overflow");
    const int max_nk = kt / ksplit;
    const size_t smem = (size_t)max_nk * 16 * sizeof(float) + 512 * sizeof(float) + 16;
    dim3 grid(n_experts * a.blocks_n, ksplit, 1);
    moe_down_kernel<<<grid, 256, smem, stream>>>(a, partials, counters);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) throw std::runtime_error(std::string("moe_down launch: ") + cudaGetErrorString(err));
}

void exl3_gemv_rows(const uint16_t* trellis, const void* suh_half, const void* svh_half,
                    int kt, int nt, int words16, const float* x, int ldx, float* y, int ldy, int m,
                    bool round_out, void* workspace, cudaStream_t stream) {
    if (m <= 0) return;
    int k2 = exl3::k2_from_words(words16);
    if (k2 != 8 && k2 != 10 && k2 != 12)
        throw std::runtime_error("exl3_gemv_rows: unsupported K");
    if (nt % 8 != 0) throw std::runtime_error("exl3_gemv_rows: n_out must be multiple of 128");
    if (kt % 8 != 0) throw std::runtime_error("exl3_gemv_rows: n_in must be multiple of 128");
    if (m < kBatchRows) {
        for (int r = 0; r < m; ++r) {
            exl3_gemv(trellis, suh_half, svh_half, kt, nt, words16, x + (size_t)r * ldx, ldx,
                      y + (size_t)r * ldy, ldy, 1, workspace, stream);
            if (round_out) {
                // round row in-place to match gemv_exl3_dense(round_half_out=1)
                // (handled by caller when needed; caller uses round_out for batched path only)
            }
        }
        if (round_out) throw std::runtime_error("exl3_gemv_rows: round_out fallback unsupported");
        return;
    }
    static const int tc_mode = []() {
        const char* e = std::getenv("XXQ_EXL3_TC");
        return e ? std::atoi(e) : 1;
    }();
    if (tc_mode && m >= 16 && nt % 8 == 0 && kt % 8 == 0) {
        const int blocks_n = nt / 8;
        const int blocks_m = (m + kTc2BM - 1) / kTc2BM;
        const size_t smem = (size_t)kTc2BM * 128 * sizeof(float);
        dim3 grid(blocks_n, blocks_m, 1);
        const __half* suh = reinterpret_cast<const __half*>(suh_half);
        const __half* svh = reinterpret_cast<const __half*>(svh_half);
    static const bool use_w4 = []() {
        const char* e = std::getenv("XXQ_EXL3_TC_W4");
        return !(e && std::atoi(e) == 0);
    }();
#define XXQ_LAUNCH_TC(KK, RR) \
        do { \
            if (use_w4) \
                exl3_gemm_tc_w4_kernel<KK, RR><<<grid, 128, smem, stream>>>( \
                    reinterpret_cast<const uint32_t*>(trellis), suh, svh, kt, nt, x, ldx, y, ldy, m); \
            else \
                exl3_gemm_tc_kernel<KK, RR><<<grid, 256, smem, stream>>>( \
                    reinterpret_cast<const uint32_t*>(trellis), suh, svh, kt, nt, x, ldx, y, ldy, m); \
        } while (0)
        if (k2 == 8) { if (round_out) XXQ_LAUNCH_TC(4, true); else XXQ_LAUNCH_TC(4, false); }
        else if (k2 == 10) { if (round_out) XXQ_LAUNCH_TC(5, true); else XXQ_LAUNCH_TC(5, false); }
        else { if (round_out) XXQ_LAUNCH_TC(6, true); else XXQ_LAUNCH_TC(6, false); }
#undef XXQ_LAUNCH_TC
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) throw std::runtime_error(std::string("exl3_gemv_rows tc launch: ") + cudaGetErrorString(e));
        return;
    }
    const bool g2 = (nt % 16 == 0);
    const int groups = g2 ? 2 : 1;
    const int threads = kThreadsPerGroup * groups;
    const int blocks_n = nt / (kTilesPerGroup * groups);
    const int rows_tiles = (m + kBatchRows - 1) / kBatchRows;
    const int n_in = kt * 16;
    (void)n_in;
    const int K = k2 / 2;
    const int tiles = kTilesPerGroup * groups;
    const int tile_words = 8 * K;
    size_t act_bytes = (size_t)128 * kBatchRows * sizeof(float);
    size_t w_bytes = (K == 4) ? 0 : (size_t)8 * tiles * tile_words * sizeof(uint32_t);
    size_t out_bytes = (size_t)kBatchRows * groups * 128 * sizeof(float);
    size_t smem = std::max(act_bytes + w_bytes, out_bytes) + 16;
    dim3 grid(blocks_n, rows_tiles, 1);
    const uint16_t* tr16 = trellis;
    auto tr32 = reinterpret_cast<const uint32_t*>(tr16);
    const __half* suh = reinterpret_cast<const __half*>(suh_half);
    const __half* svh = reinterpret_cast<const __half*>(svh_half);
#define XXQ_LAUNCH_BATCH(KK, GG, RR) \
    exl3_gemm_batched_kernel<KK, GG, RR><<<grid, kThreadsPerGroup * (GG), smem, stream>>>( \
        tr32, suh, svh, kt, nt, x, ldx, y, ldy, m)
    if (k2 == 8) {
        if (groups == 2) { if (round_out) XXQ_LAUNCH_BATCH(4, 2, true); else XXQ_LAUNCH_BATCH(4, 2, false); }
        else { if (round_out) XXQ_LAUNCH_BATCH(4, 1, true); else XXQ_LAUNCH_BATCH(4, 1, false); }
    } else if (k2 == 10) {
        if (groups == 2) { if (round_out) XXQ_LAUNCH_BATCH(5, 2, true); else XXQ_LAUNCH_BATCH(5, 2, false); }
        else { if (round_out) XXQ_LAUNCH_BATCH(5, 1, true); else XXQ_LAUNCH_BATCH(5, 1, false); }
    } else {
        if (groups == 2) { if (round_out) XXQ_LAUNCH_BATCH(6, 2, true); else XXQ_LAUNCH_BATCH(6, 2, false); }
        else { if (round_out) XXQ_LAUNCH_BATCH(6, 1, true); else XXQ_LAUNCH_BATCH(6, 1, false); }
    }
#undef XXQ_LAUNCH_BATCH
    (void)threads;
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("exl3_gemv_rows launch: ") + cudaGetErrorString(e));
}

void moe_expert_gemm_tasks(const MoeGemmTask* tasks, int n_tasks, int kt, int nt, int ldx,
                           int out_stride, const float* x, const int32_t* row_src, bool round_out,
                           void* task_dev, cudaStream_t stream) {
    if (n_tasks <= 0) return;
    if (nt % 16 != 0) throw std::runtime_error("moe_expert_gemm_tasks: nt must be multiple of 16");
    if (kt % 8 != 0) throw std::runtime_error("moe_expert_gemm_tasks: kt must be multiple of 8");
    std::vector<MoeGemmTaskDev> dev(n_tasks);
    for (int i = 0; i < n_tasks; ++i) {
        dev[i].tr = reinterpret_cast<const uint32_t*>(tasks[i].trellis);
        dev[i].suh = reinterpret_cast<const __half*>(tasks[i].suh);
        dev[i].svh = reinterpret_cast<const __half*>(tasks[i].svh);
        dev[i].out = tasks[i].out;
        dev[i].row_start = tasks[i].row_start;
        dev[i].rows = tasks[i].rows;
    }
    cudaMemcpy(task_dev, dev.data(), (size_t)n_tasks * sizeof(MoeGemmTaskDev), cudaMemcpyHostToDevice);
    static const bool tc_disable_moe = std::getenv("XXQ_MOE_TC") != nullptr && std::atoi(std::getenv("XXQ_MOE_TC")) == 0;
    if (!tc_disable_moe && nt % 8 == 0 && kt % 8 == 0) {
        const int blocks_n = nt / 8;
        const size_t smem = kMoeTcBM * kMoeTcBN * sizeof(float) + 16;
        dim3 grid(blocks_n, n_tasks, 1);
        static const bool use_w4m = []() {
            const char* e = std::getenv("XXQ_MOE_TC_W4");
            return !(e && std::atoi(e) == 0);
        }();
        if (use_w4m) {
            if (row_src) {
                if (round_out)
                    moe_expert_gemm_tc_w4_kernel<true, true><<<grid, 128, smem, stream>>>(
                        reinterpret_cast<const MoeGemmTaskDev*>(task_dev), x, ldx, row_src, kt, nt, out_stride);
                else
                    moe_expert_gemm_tc_w4_kernel<false, true><<<grid, 128, smem, stream>>>(
                        reinterpret_cast<const MoeGemmTaskDev*>(task_dev), x, ldx, row_src, kt, nt, out_stride);
            } else {
                if (round_out)
                    moe_expert_gemm_tc_w4_kernel<true, false><<<grid, 128, smem, stream>>>(
                        reinterpret_cast<const MoeGemmTaskDev*>(task_dev), x, ldx, nullptr, kt, nt, out_stride);
                else
                    moe_expert_gemm_tc_w4_kernel<false, false><<<grid, 128, smem, stream>>>(
                        reinterpret_cast<const MoeGemmTaskDev*>(task_dev), x, ldx, nullptr, kt, nt, out_stride);
            }
        } else if (row_src) {
            if (round_out)
                moe_expert_gemm_tc_kernel<true, true><<<grid, 256, smem, stream>>>(
                    reinterpret_cast<const MoeGemmTaskDev*>(task_dev), x, ldx, row_src, kt, nt, out_stride);
            else
                moe_expert_gemm_tc_kernel<false, true><<<grid, 256, smem, stream>>>(
                    reinterpret_cast<const MoeGemmTaskDev*>(task_dev), x, ldx, row_src, kt, nt, out_stride);
        } else {
            if (round_out)
                moe_expert_gemm_tc_kernel<true, false><<<grid, 256, smem, stream>>>(
                    reinterpret_cast<const MoeGemmTaskDev*>(task_dev), x, ldx, nullptr, kt, nt, out_stride);
            else
                moe_expert_gemm_tc_kernel<false, false><<<grid, 256, smem, stream>>>(
                    reinterpret_cast<const MoeGemmTaskDev*>(task_dev), x, ldx, nullptr, kt, nt, out_stride);
        }
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess)
            throw std::runtime_error(std::string("moe_expert_gemm_tasks tc launch: ") + cudaGetErrorString(e));
        return;
    }
    const int blocks_n = nt / 16;
    const size_t smem = 8 * 2 * 128 * sizeof(float) + 16;  // max(sact 4K, sh_out 8K)
    dim3 grid(blocks_n, n_tasks, 1);
    if (row_src) {
        if (round_out)
            moe_expert_gemm_task_kernel<true, true><<<grid, 128, smem, stream>>>(
                reinterpret_cast<const MoeGemmTaskDev*>(task_dev), x, ldx, row_src, kt, nt, out_stride);
        else
            moe_expert_gemm_task_kernel<false, true><<<grid, 128, smem, stream>>>(
                reinterpret_cast<const MoeGemmTaskDev*>(task_dev), x, ldx, row_src, kt, nt, out_stride);
    } else {
        if (round_out)
            moe_expert_gemm_task_kernel<true, false><<<grid, 128, smem, stream>>>(
                reinterpret_cast<const MoeGemmTaskDev*>(task_dev), x, ldx, nullptr, kt, nt, out_stride);
        else
            moe_expert_gemm_task_kernel<false, false><<<grid, 128, smem, stream>>>(
                reinterpret_cast<const MoeGemmTaskDev*>(task_dev), x, ldx, nullptr, kt, nt, out_stride);
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("moe_expert_gemm_tasks launch: ") + cudaGetErrorString(e));
}

void exl3_gemv(const uint16_t* trellis, const void* suh_half, const void* svh_half,
               int kt, int nt, int words16,
               const float* x, int ldx, float* y, int ldy, int m,
               void* workspace, cudaStream_t stream) {
    int k2 = exl3::k2_from_words(words16);
    int n_in = kt * 16;
    if (nt % 8 != 0) throw std::runtime_error("exl3_gemv: n_out must be a multiple of 128");
    const bool g2 = (nt % 16 == 0);
    if (k2 == 8) {
        if (g2) launch_impl<4, 2>(trellis, suh_half, svh_half, kt, nt, n_in, x, ldx, y, ldy, m, workspace, stream);
        else launch_impl<4, 1>(trellis, suh_half, svh_half, kt, nt, n_in, x, ldx, y, ldy, m, workspace, stream);
    } else if (k2 == 10) {
        if (g2) launch_impl<5, 2>(trellis, suh_half, svh_half, kt, nt, n_in, x, ldx, y, ldy, m, workspace, stream);
        else launch_impl<5, 1>(trellis, suh_half, svh_half, kt, nt, n_in, x, ldx, y, ldy, m, workspace, stream);
    } else if (k2 == 12) {
        if (g2) launch_impl<6, 2>(trellis, suh_half, svh_half, kt, nt, n_in, x, ldx, y, ldy, m, workspace, stream);
        else launch_impl<6, 1>(trellis, suh_half, svh_half, kt, nt, n_in, x, ldx, y, ldy, m, workspace, stream);
    } else {
        throw std::runtime_error("exl3_gemv: unsupported K (only integer K=4,5,6 implemented)");
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("exl3_gemv launch: ") + cudaGetErrorString(e));
}

bool exl3_gemv_multi_exact(const uint16_t* trellis, const void* suh_half, const void* svh_half,
                           int kt, int nt, int words16, const float* x, int ldx, float* y,
                           int ldy, int m, void* workspace, cudaStream_t stream) {
    if (m < 2 || m > 8) return false;
    const int k2 = exl3::k2_from_words(words16);
    if (k2 != 8 && k2 != 10 && k2 != 12) return false;
    if (nt % 8 != 0) return false;
    const bool g2 = (nt % 16 == 0);
    const int n_in = kt * 16;
    if (k2 == 8) {
        if (g2) return launch_multi_impl<4, 2>(trellis, suh_half, svh_half, kt, nt, n_in, x, ldx, y, ldy, m, workspace, stream);
        return launch_multi_impl<4, 1>(trellis, suh_half, svh_half, kt, nt, n_in, x, ldx, y, ldy, m, workspace, stream);
    } else if (k2 == 10) {
        if (g2) return launch_multi_impl<5, 2>(trellis, suh_half, svh_half, kt, nt, n_in, x, ldx, y, ldy, m, workspace, stream);
        return launch_multi_impl<5, 1>(trellis, suh_half, svh_half, kt, nt, n_in, x, ldx, y, ldy, m, workspace, stream);
    } else {
        if (g2) return launch_multi_impl<6, 2>(trellis, suh_half, svh_half, kt, nt, n_in, x, ldx, y, ldy, m, workspace, stream);
        return launch_multi_impl<6, 1>(trellis, suh_half, svh_half, kt, nt, n_in, x, ldx, y, ldy, m, workspace, stream);
    }
}

}  // namespace xxq::cuda
