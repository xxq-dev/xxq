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
constexpr size_t kGemmMaxPartialFloats = 262144;
constexpr size_t kGemmMaxCounters = 8192;
constexpr size_t kGemmMaxInputsPerRow = 8192;
constexpr int kLanesPerTile = 8;
constexpr int kTilesPerGroup = 8;   // 8 tiles * 16 cols = 128 columns (one Hadamard n-block)
constexpr int kThreadsPerGroup = kLanesPerTile * kTilesPerGroup;  // 64
constexpr int kStagingKt = 4;       // kt rows staged into shared for K >= 5

// Load 4 contiguous uint32 trellis words: uses LDG.E.128 when 16B-aligned (all dense weights),
// falling back to 4 coalesced uint32 loads when 4B-aligned (direct raw-shard expert records).
__device__ __forceinline__ uint4 load_u4_tr(const uint32_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u)
        return __ldg(reinterpret_cast<const uint4*>(p));
    return make_uint4(__ldg(p + 0), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3));
}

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
        uint4 v_next = (nk > 0) ? load_u4_tr(p) : make_uint4(0, 0, 0, 0);
        for (int kl = 0; kl < nk; ++kl) {
            const uint4 v = v_next;
            if (kl + 1 < nk)
                v_next = load_u4_tr(p + (size_t)(kl + 1) * kt_stride);
            uint32_t w[K] = {v.x, v.y, v.z, v.w};
            uint32_t prevw = __shfl_sync(0xffffffffu, v.w, prev_lane);
            accum_kt<K>(w, prevw, sact + kl * 16, a0, a1);
        }
    } else if constexpr (K == 5 || K == 6) {
        const int lane = tid & 31;
        const int prev_lane = (lane & ~7) | ((lane + 7) & 7);
        const uint32_t* p = trellis + ((size_t)kt0 * nt + tile_global) * TILE_WORDS + lane8 * K;
        const size_t kt_stride = (size_t)nt * TILE_WORDS;
        uint32_t w_next[K];
        if (nk > 0) {
#pragma unroll
            for (int i = 0; i < K; ++i) w_next[i] = __ldg(p + i);
        } else {
#pragma unroll
            for (int i = 0; i < K; ++i) w_next[i] = 0u;
        }
        for (int kl = 0; kl < nk; ++kl) {
            uint32_t w[K];
#pragma unroll
            for (int i = 0; i < K; ++i) w[i] = w_next[i];
            if (kl + 1 < nk) {
                const uint32_t* pn = p + (size_t)(kl + 1) * kt_stride;
#pragma unroll
                for (int i = 0; i < K; ++i) w_next[i] = __ldg(pn + i);
            }
            uint32_t prevw = __shfl_sync(0xffffffffu, w[K - 1], prev_lane);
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
                    load_u4_tr(src);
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
    const size_t w_bytes = (K == 4 || K == 5 || K == 6) ? 0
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
    const uint32_t* tr[32];
    const __half* suh[32];
    const __half* svh[32];
    float* out[32];
    int kt, nt, ksplit, blocks_n;
};

struct MoeDownArgs {
    const uint32_t* tr[32];
    const __half* suh[32];
    const __half* svh[32];
    const float* x[32];
    float* y[32];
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
    uint4 v_next = (nk > 0) ? load_u4_tr(p) : make_uint4(0, 0, 0, 0);
    for (int kl = 0; kl < nk; ++kl) {
        const uint4 v = v_next;
        if (kl + 1 < nk)
            v_next = load_u4_tr(p + (size_t)(kl + 1) * kt_stride);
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
    const uint32_t* tr[64];
    const __half* suh[64];
    const __half* svh[64];
    float* out[64];
    const float* x[64];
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

// Deduplicated K=4 expert body: reads each unique expert's trellis once and applies it to rc <= 8
// assigned rows, preserving the exact per-row kl accumulation order.
struct MoeDedupGuArgs {
    const uint32_t* tr[32];
    const __half* suh[32];
    const __half* svh[32];
    uint8_t row_off[16];
    uint8_t row_cnt[16];
    uint8_t tok_row[64];
    uint8_t out_slot[64];
    const float* x_base;
    float* gate_out;
    float* up_out;
    int kt, nt, ksplit, blocks_n, x_stride, out_stride;
};

struct MoeDedupDownArgs {
    const uint32_t* tr[32];
    const __half* suh[32];
    const __half* svh[32];
    uint8_t row_off[32];
    uint8_t row_cnt[32];
    uint8_t in_slot[64];
    uint8_t out_slot[64];
    const float* x_base;
    float* y_base;
    int kt, nt, ksplit, blocks_n, x_stride, y_stride;
};

template <bool ROUND_OUT, bool STREAM_W = false>
__device__ __forceinline__ void grouped_k4_dedup_body(
    const uint32_t* trellis, const __half* suh, const __half* svh,
    const float* x_base, int x_stride, float* y_base, int y_stride,
    const uint8_t* in_idx, const uint8_t* out_idx, int ro, int rc, int p_base,
    int kt, int nt, int ksplit, int cb, int slice,
    float* partials, int* counters, uint8_t* smem) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tile_local = tid >> 3;
    const int lane8 = tid & 7;
    const int group = tile_local >> 3;
    const int tile_in_group = tile_local & 7;
    const int tile_global = cb * 32 + tile_local;
    const int kt0 = (kt * slice) / ksplit;
    const int kt1 = (kt * (slice + 1)) / ksplit;
    const int nk = kt1 - kt0;
    const int n_out = nt * 16;
    const int col_base = cb * 512;

    float* sact = reinterpret_cast<float*>(smem);
    float* sh_pre = sact + rc * nk * 16;
    for (int r = 0; r < rc; ++r) {
        stage_activations_fused<8>(x_base + (size_t)in_idx[ro + r] * x_stride, suh,
                                   kt0, nk, warp, lane, sact + r * nk * 16);
    }
    __syncthreads();

    const int lane32 = tid & 31;
    const int prev_lane = (lane32 & ~7) | ((lane32 + 7) & 7);
    float a0[8], a1[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; }

    auto ld_tr = [](const uint32_t* ptr) -> uint4 {
        if constexpr (STREAM_W) {
            if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u)
                return __ldcs(reinterpret_cast<const uint4*>(ptr));
            return make_uint4(__ldcs(ptr + 0), __ldcs(ptr + 1), __ldcs(ptr + 2), __ldcs(ptr + 3));
        }
        return load_u4_tr(ptr);
    };
    const uint32_t* p = trellis + ((size_t)kt0 * nt + tile_global) * 32 + lane8 * 4;
    const size_t kt_stride = (size_t)nt * 32;
    uint4 v_next = (nk > 0) ? ld_tr(p) : make_uint4(0, 0, 0, 0);
    for (int kl = 0; kl < nk; ++kl) {
        const uint4 v = v_next;
        if (kl + 1 < nk)
            v_next = ld_tr(p + (size_t)(kl + 1) * kt_stride);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        uint32_t prevw = __shfl_sync(0xffffffffu, v.w, prev_lane);
        for (int r = 0; r < rc; ++r)
            accum_kt<4>(w, prevw, sact + (r * nk + kl) * 16, a0[r], a1[r]);
    }

    const int local_col0 = group * 128 + tile_in_group * 16 + lane8;
    if (ksplit == 1) {
        for (int r = 0; r < rc; ++r) {
            sh_pre[local_col0] = a0[r];
            sh_pre[local_col0 + 8] = a1[r];
            __syncthreads();
            if (warp < 4)
                finish_h128_block<ROUND_OUT>(sh_pre + warp * 128, svh + col_base,
                                             y_base + (size_t)out_idx[ro + r] * y_stride + col_base,
                                             warp * 128, lane);
            if (r + 1 < rc) __syncthreads();
        }
        return;
    }
    const int gcol = col_base + local_col0;
    for (int r = 0; r < rc; ++r) {
        float* prow = partials + (size_t)(p_base + r) * (size_t)ksplit * (size_t)n_out;
        prow[(size_t)slice * n_out + gcol] = a0[r];
        prow[(size_t)slice * n_out + gcol + 8] = a1[r];
    }
    __threadfence();
    __syncthreads();
    int* sflag = reinterpret_cast<int*>(smem);
    int* ctr = counters + blockIdx.x;
    if (tid == 0) {
        int old = atomicAdd(ctr, 1);
        if (old == ksplit - 1) { *ctr = 0; *sflag = 1; }
        else *sflag = 0;
    }
    __syncthreads();
    if (*sflag == 0) return;
    for (int r = 0; r < rc; ++r) {
        float* prow = partials + (size_t)(p_base + r) * (size_t)ksplit * (size_t)n_out;
        for (int c = tid; c < 512; c += 256) {
            float s = 0.0f;
            for (int sl = 0; sl < ksplit; ++sl)
                s += __ldcg(prow + (size_t)sl * n_out + col_base + c);
            sh_pre[c] = s;
        }
        __syncthreads();
        if (warp < 4)
            finish_h128_block<ROUND_OUT>(sh_pre + warp * 128, svh + col_base,
                                         y_base + (size_t)out_idx[ro + r] * y_stride + col_base,
                                         warp * 128, lane);
        if (r + 1 < rc) __syncthreads();
    }
}

template <bool STREAM_W = false>
__global__ __launch_bounds__(256)
void moe_gate_up_dedup_kernel(MoeDedupGuArgs a, float* partials, int* counters) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int matrix = blockIdx.x / a.blocks_n;
    const int cb = blockIdx.x % a.blocks_n;
    const int u = matrix >> 1;
    const int proj = matrix & 1;
    const int ro = a.row_off[u];
    const int rc = a.row_cnt[u];
    grouped_k4_dedup_body<true, STREAM_W>(
        a.tr[matrix], a.suh[matrix], a.svh[matrix],
        a.x_base, a.x_stride, proj ? a.up_out : a.gate_out, a.out_stride,
        a.tok_row, a.out_slot, ro, rc, 2 * ro + proj * rc,
        a.kt, a.nt, a.ksplit, cb, blockIdx.y, partials, counters, smem);
}

template <bool STREAM_W = false>
__global__ __launch_bounds__(256)
void moe_down_dedup_kernel(MoeDedupDownArgs a, float* partials, int* counters) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int u = blockIdx.x / a.blocks_n;
    const int cb = blockIdx.x % a.blocks_n;
    const int ro = a.row_off[u];
    const int rc = a.row_cnt[u];
    grouped_k4_dedup_body<false, STREAM_W>(
        a.tr[u], a.suh[u], a.svh[u],
        a.x_base, a.x_stride, a.y_base, a.y_stride,
        a.in_slot, a.out_slot, ro, rc, ro,
        a.kt, a.nt, a.ksplit, cb, blockIdx.y, partials, counters, smem);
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
                    load_u4_tr(src);
            }
        }
        __syncthreads();
        for (int kl = 0; kl < 8; ++kl) {
            const float* xv = sact + kl * 16 * kBatchRows;
            if constexpr (K == 4) {
                const uint32_t* p = trellis +
                    ((size_t)(ch * 8 + kl) * nt + tile_global) * TILE_WORDS + lane8 * 4;
                uint4 v = load_u4_tr(p);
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




template <int K, int G, int J, int M>
__device__ __forceinline__ void accum_pair_m(const uint32_t* w, uint32_t prevw,
                                             const float* sact_base, int nact, int kl,
                                             float (&a0)[M], float (&a1)[M]) {
    constexpr int d0 = 8 * G + J;
    constexpr int d1 = 8 * G + 4 + J;
    const uint32_t s0 = extract_state<K, d0>(w, prevw);
    const uint32_t s1 = extract_state<K, d1>(w, prevw);
    const float2 ww = mul1_weights2(s0, s1);
    const int xi = kl * 16 + 4 * G + J;
#pragma unroll
    for (int r = 0; r < M; ++r) {
        const float x = sact_base[(size_t)r * nact + xi];
        a0[r] = __fmaf_rn(ww.x, x, a0[r]);
        a1[r] = __fmaf_rn(ww.y, x, a1[r]);
    }
}

template <int K, int G, int M>
__device__ __forceinline__ void accum_group4_m(const uint32_t* w, uint32_t prevw,
                                               const float* sact_base, int nact, int kl,
                                               float (&a0)[M], float (&a1)[M]) {
    accum_pair_m<K, G, 0, M>(w, prevw, sact_base, nact, kl, a0, a1);
    accum_pair_m<K, G, 1, M>(w, prevw, sact_base, nact, kl, a0, a1);
    accum_pair_m<K, G, 2, M>(w, prevw, sact_base, nact, kl, a0, a1);
    accum_pair_m<K, G, 3, M>(w, prevw, sact_base, nact, kl, a0, a1);
}

template <int K, int M>
__device__ __forceinline__ void accum_kt_m(const uint32_t* w, uint32_t prevw,
                                           const float* sact_base, int nact, int kl,
                                           float (&a0)[M], float (&a1)[M]) {
    accum_group4_m<K, 0, M>(w, prevw, sact_base, nact, kl, a0, a1);
    accum_group4_m<K, 1, M>(w, prevw, sact_base, nact, kl, a0, a1);
    accum_group4_m<K, 2, M>(w, prevw, sact_base, nact, kl, a0, a1);
    accum_group4_m<K, 3, M>(w, prevw, sact_base, nact, kl, a0, a1);
}

// Fast exact 2-row EXL3 GEMV (MTP verify hot path): keeps a0[2]/a1[2] in registers (0-byte stack),
// decodes each trellis weight once for both rows, and uses direct __ldg + __shfl_sync for K=4,5,6.
template <int K, int GROUPS, bool SPLIT>
__global__ __launch_bounds__(kThreadsPerGroup * GROUPS)
void exl3_gemv_m2_kernel(const uint32_t* __restrict__ trellis,
                         const __half* __restrict__ svh,
                         int kt, int nt, int ksplit,
                         const __half* __restrict__ xh,
                         float* __restrict__ y, int ldy,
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
    float* sact = reinterpret_cast<float*>(smem);            // [2][nact]
    float* sh_pre = sact + 2 * nact;                         // [128*GROUPS]
    for (int idx = tid; idx < 2 * nact; idx += THREADS) {
        const int r = (idx >= nact) ? 1 : 0;
        const int ii = r ? (idx - nact) : idx;
        sact[idx] = __half2float(xh[(size_t)r * (kt * 16) + (size_t)kt0 * 16 + ii]);
    }
    __syncthreads();

    float a0[2] = {0.0f, 0.0f}, a1[2] = {0.0f, 0.0f};
    const int lane = tid & 31;
    const int prev_lane = (lane & ~7) | ((lane + 7) & 7);
    const uint32_t* p = trellis + ((size_t)kt0 * nt + tile_global) * TILE_WORDS + lane8 * K;
    const size_t kt_stride = (size_t)nt * TILE_WORDS;
    if constexpr (K == 4) {
        uint4 v_next = (nk > 0) ? load_u4_tr(p) : make_uint4(0, 0, 0, 0);
        for (int kl = 0; kl < nk; ++kl) {
            const uint4 v = v_next;
            if (kl + 1 < nk)
                v_next = load_u4_tr(p + (size_t)(kl + 1) * kt_stride);
            uint32_t w[4] = {v.x, v.y, v.z, v.w};
            uint32_t prevw = __shfl_sync(0xffffffffu, v.w, prev_lane);
            accum_kt_m<K, 2>(w, prevw, sact, nact, kl, a0, a1);
        }
    } else {
        uint32_t w_next[K];
        if (nk > 0) {
#pragma unroll
            for (int i = 0; i < K; ++i) w_next[i] = __ldg(p + i);
        } else {
#pragma unroll
            for (int i = 0; i < K; ++i) w_next[i] = 0u;
        }
        for (int kl = 0; kl < nk; ++kl) {
            uint32_t w[K];
#pragma unroll
            for (int i = 0; i < K; ++i) w[i] = w_next[i];
            if (kl + 1 < nk) {
                const uint32_t* pn = p + (size_t)(kl + 1) * kt_stride;
#pragma unroll
                for (int i = 0; i < K; ++i) w_next[i] = __ldg(pn + i);
            }
            uint32_t prevw = __shfl_sync(0xffffffffu, w[K - 1], prev_lane);
            accum_kt_m<K, 2>(w, prevw, sact, nact, kl, a0, a1);
        }
    }

    const int local_col0 = group * 128 + tile_in_group * 16 + lane8;
    const int warp = tid >> 5;
    if constexpr (!SPLIT) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            sh_pre[local_col0] = a0[r];
            sh_pre[local_col0 + 8] = a1[r];
            __syncthreads();
            if (warp < GROUPS) {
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
            if (r == 0) __syncthreads();
        }
    } else {
        const int grid_nb = gridDim.x;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float* prow = partials + (size_t)r * (size_t)ksplit * (size_t)n_out;
            const int gcol0 = col_base + local_col0;
            prow[(size_t)slice * n_out + gcol0] = a0[r];
            prow[(size_t)slice * n_out + gcol0 + 8] = a1[r];
        }
        __threadfence();
        __syncthreads();
        __shared__ int sflag[2];
        if (tid == 0) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int* ctr = counters + (size_t)r * (size_t)grid_nb + nb;
                int old = atomicAdd(ctr, 1);
                if (old == ksplit - 1) { *ctr = 0; sflag[r] = 1; }
                else sflag[r] = 0;
            }
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 2; ++r) {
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
            if (r == 0) __syncthreads();
        }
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
        uint4 v_next = (nk > 0) ? load_u4_tr(p) : make_uint4(0, 0, 0, 0);
        for (int kl = 0; kl < nk; ++kl) {
            const uint4 v = v_next;
            if (kl + 1 < nk)
                v_next = load_u4_tr(p + (size_t)(kl + 1) * kt_stride);
            uint32_t w[4] = {v.x, v.y, v.z, v.w};
            uint32_t prevw = __shfl_sync(0xffffffffu, v.w, prev_lane);
            for (int r = 0; r < m; ++r)
                accum_kt<K>(w, prevw, sact + (size_t)r * nact + kl * 16, a0[r], a1[r]);
        }
    } else if constexpr (K == 5 || K == 6) {
        const int lane = tid & 31;
        const int prev_lane = (lane & ~7) | ((lane + 7) & 7);
        const uint32_t* p = trellis + ((size_t)kt0 * nt + tile_global) * TILE_WORDS + lane8 * K;
        const size_t kt_stride = (size_t)nt * TILE_WORDS;
        uint32_t w_next[K];
        if (nk > 0) {
#pragma unroll
            for (int i = 0; i < K; ++i) w_next[i] = __ldg(p + i);
        } else {
#pragma unroll
            for (int i = 0; i < K; ++i) w_next[i] = 0u;
        }
        for (int kl = 0; kl < nk; ++kl) {
            uint32_t w[K];
#pragma unroll
            for (int i = 0; i < K; ++i) w[i] = w_next[i];
            if (kl + 1 < nk) {
                const uint32_t* pn = p + (size_t)(kl + 1) * kt_stride;
#pragma unroll
                for (int i = 0; i < K; ++i) w_next[i] = __ldg(pn + i);
            }
            uint32_t prevw = __shfl_sync(0xffffffffu, w[K - 1], prev_lane);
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
                    load_u4_tr(src);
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
    const size_t w_bytes = (K == 4 || K == 5 || K == 6) ? 0
        : (size_t)kStagingKt * (kTilesPerGroup * GROUPS) * (8 * K) * sizeof(uint32_t);
    const size_t smem = act_bytes + pre_bytes + w_bytes + 16;
    auto maybe_optin = [](const void* fn, size_t need) -> bool {
        if (need <= 48 * 1024) return true;
        static size_t max_optin = []() -> size_t {
            int dev = 0, val = 0;
            if (cudaGetDevice(&dev) != cudaSuccess) return 48 * 1024;
            if (cudaDeviceGetAttribute(&val, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess)
                return 48 * 1024;
            return (size_t)val;
        }();
        if (need > max_optin) return false;
        return cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)need) == cudaSuccess;
    };
    prep_x_kernel<<<dim3(n_in / 128, m, 1), 128, 0, stream>>>(
        x, ldx, reinterpret_cast<const __half*>(suh), n_in, xh, m);
    dim3 grid(blocks_n, ksplit, 1);
    if (m == 2) {
        if (ksplit == 1) {
            if (!maybe_optin((const void*)exl3_gemv_m2_kernel<K, GROUPS, false>, smem)) return false;
            exl3_gemv_m2_kernel<K, GROUPS, false><<<grid, kThreadsPerGroup * GROUPS, smem, stream>>>(
                reinterpret_cast<const uint32_t*>(trellis), reinterpret_cast<const __half*>(svh_half),
                kt, nt, ksplit, xh, y, ldy, partials, counters);
        } else {
            if (!maybe_optin((const void*)exl3_gemv_m2_kernel<K, GROUPS, true>, smem)) return false;
            exl3_gemv_m2_kernel<K, GROUPS, true><<<grid, kThreadsPerGroup * GROUPS, smem, stream>>>(
                reinterpret_cast<const uint32_t*>(trellis), reinterpret_cast<const __half*>(svh_half),
                kt, nt, ksplit, xh, y, ldy, partials, counters);
        }
    } else if (ksplit == 1) {
        if (!maybe_optin((const void*)exl3_gemv_multi_kernel<K, GROUPS, false>, smem)) return false;
        exl3_gemv_multi_kernel<K, GROUPS, false><<<grid, kThreadsPerGroup * GROUPS, smem, stream>>>(
            reinterpret_cast<const uint32_t*>(trellis), reinterpret_cast<const __half*>(svh_half),
            kt, nt, ksplit, xh, y, ldy, m, partials, counters);
    } else {
        if (!maybe_optin((const void*)exl3_gemv_multi_kernel<K, GROUPS, true>, smem)) return false;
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


// Large-tile (BM=128, BN=128) K=4 MoE prefill kernel with cooperative trellis decode into shared
// B-fragment storage. 512 threads = 16 warps arranged 4x4 (warp_m x warp_n); each warp computes
// 32 rows x 32 cols with 32 FP32 accumulators/thread (same mma.m16n8k16 k-order and per-output
// FMA sequence as the 32x128 kernel -> bit-identical results).  Per 128-input chunk each warp
// decodes only 4 trellis blocks (vs 16 in the 32x128 kernel), amortized over 128 rows.
constexpr int kMoeW16BM = 128;
constexpr int kMoeW16BN = 128;
constexpr int kMoeW16AStride = 136;  // padded A row stride in halfs (same bank pattern as kTcAStride)
constexpr int kMoeW16Smem = kMoeW16BM * kMoeW16AStride * 2 + 8 * 16 * 2 * 32 * 4;

template <bool ROUND_OUT, bool INDIRECT>
__global__ __launch_bounds__(512)
void moe_expert_gemm_tc_w16_kernel(const MoeGemmTaskDev* __restrict__ tasks,
                                   const float* __restrict__ x, int ldx,
                                   const int32_t* __restrict__ row_src, int kt, int nt,
                                   int out_stride) {
    constexpr int K = 4;
    constexpr int W = 32;
    constexpr int BM = kMoeW16BM;
    constexpr int BN = kMoeW16BN;
    constexpr int S = kMoeW16AStride;
    const MoeGemmTaskDev task = tasks[blockIdx.y];
    if (task.rows <= 0) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tlane = lane & 3;
    const int wm = warp >> 2, wn = warp & 3;
    const int nb = blockIdx.x;
    const int row_base = task.row_start;
    const int col_base = nb * BN;
    const int rows_valid = min(BM, task.rows);

    extern __shared__ __align__(16) uint8_t smem[];
    __half* sh_a = reinterpret_cast<__half*>(smem);
    uint32_t* sh_b = reinterpret_cast<uint32_t*>(smem + (size_t)BM * S * sizeof(__half));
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
        // 16 warps x 8 rows = 128 rows: x*suh -> H128 -> half into shared A.
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int r = warp * 8 + it;
            uint2 out{0u, 0u};
            if (r < rows_valid) {
                const int src_row = INDIRECT ? row_src[row_base + r] : (row_base + r);
                const int base_i = lane * 4;
                const float* xr = x + (size_t)src_row * ldx + ch * 128 + base_i;
                const __half* sr = task.suh + ch * 128 + base_i;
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
        // Cooperative decode: 16 warps cover 8 trellis tiles x 8 k-blocks; each warp owns one
        // trellis tile (t16 = warp & 7) and 4 k-blocks (kl = (warp>>3)*4 + j).
        {
            const int t16 = warp & 7;
            const int kl0 = (warp >> 3) * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kl = kl0 + j;
                const int kg = ch * 8 + kl;
                const uint32_t* base = task.tr + ((size_t)kg * nt + (nb * 8 + t16)) * W;
                uint32_t st[8];
                tc_extract8<K>(base, lane, st);
                const uint32_t b0 = mul1_half2_bits(st[0], st[1]);
                const uint32_t b1 = mul1_half2_bits(st[2], st[3]);
                const uint32_t b2 = mul1_half2_bits(st[4], st[5]);
                const uint32_t b3 = mul1_half2_bits(st[6], st[7]);
                uint32_t* dst0 = sh_b + (size_t)(kl * 16 + 2 * t16) * 64;
                uint32_t* dst1 = sh_b + (size_t)(kl * 16 + 2 * t16 + 1) * 64;
                dst0[lane] = b0;
                dst0[32 + lane] = b1;
                dst1[lane] = b2;
                dst1[32 + lane] = b3;
            }
        }
        __syncthreads();
        for (int kl = 0; kl < 8; ++kl) {
            const int kin = kl * 16;
            uint32_t a[2][4];
#pragma unroll
            for (int mm = 0; mm < 2; ++mm) {
                const int r0 = wm * 32 + mm * 16 + gid;
                const int r1 = r0 + 8;
                a[mm][0] = *reinterpret_cast<const uint32_t*>(sh_a + r0 * S + kin + 2 * tlane);
                a[mm][1] = *reinterpret_cast<const uint32_t*>(sh_a + r1 * S + kin + 2 * tlane);
                a[mm][2] = *reinterpret_cast<const uint32_t*>(sh_a + r0 * S + kin + 8 + 2 * tlane);
                a[mm][3] = *reinterpret_cast<const uint32_t*>(sh_a + r1 * S + kin + 8 + 2 * tlane);
            }
#pragma unroll
            for (int nn = 0; nn < 4; ++nn) {
                const uint32_t* bf = sh_b + (size_t)(kl * 16 + wn * 4 + nn) * 64;
                const uint32_t b0 = bf[lane], b1 = bf[32 + lane];
#pragma unroll
                for (int mm = 0; mm < 2; ++mm) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(c[mm][nn][0]), "+f"(c[mm][nn][1]), "+f"(c[mm][nn][2]), "+f"(c[mm][nn][3])
                        : "r"(a[mm][0]), "r"(a[mm][1]), "r"(a[mm][2]), "r"(a[mm][3]),
                          "r"(b0), "r"(b1));
                }
            }
        }
        __syncthreads();
    }

    // Epilogue: scatter accumulators to shared [128][128] f32, then H128 over columns per row.
#pragma unroll
    for (int mm = 0; mm < 2; ++mm) {
        const int r0 = wm * 32 + mm * 16 + gid;
        const int r1 = r0 + 8;
        const int cbase = wn * 32;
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
        const int cglob = col_base + lane * 4;
        const uint32_t lo = *reinterpret_cast<const uint32_t*>(task.svh + cglob);
        const uint32_t hi = *reinterpret_cast<const uint32_t*>(task.svh + cglob + 2);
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
        float* dst = task.out + (size_t)r * out_stride + cglob;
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
            uint4 v = load_u4_tr(p);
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
    if (n_experts < 1 || n_experts > 32) throw std::runtime_error("moe_gate_up_grouped_multi: n_experts");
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
    if (n_experts < 1 || n_experts > 32) throw std::runtime_error("moe_down_grouped: n_experts");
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

void moe_gate_up_dedup(const MoeDedupGuItem* items, int n_unique, const float* x_base,
                       int x_stride, float* gate_out, float* up_out, int out_stride,
                       int kt, int nt, void* workspace, cudaStream_t stream) {
    if (n_unique <= 0) return;
    if (nt % 32 != 0 || kt % 8 != 0) throw std::runtime_error("moe_gate_up_dedup: shape");
    float* partials = nullptr;
    int* counters = nullptr;
    grouped_workspace(workspace, 1, partials, counters);
    const int n_out = nt * 16;
    const int blocks_n = nt / 32;
    int idx = 0;
    while (idx < n_unique) {
        MoeDedupGuArgs a{};
        a.x_base = x_base;
        a.gate_out = gate_out;
        a.up_out = up_out;
        a.kt = kt; a.nt = nt; a.blocks_n = blocks_n;
        a.x_stride = x_stride; a.out_stride = out_stride;
        int nu = 0, nr = 0, max_rc = 1;
        while (idx < n_unique && nu < 16) {
            const auto& it = items[idx];
            if (it.n_rows < 1 || it.n_rows > 8) throw std::runtime_error("moe_gate_up_dedup: n_rows");
            if (nr + it.n_rows > 64) break;
            a.tr[2 * nu] = reinterpret_cast<const uint32_t*>(it.gate_trellis);
            a.suh[2 * nu] = reinterpret_cast<const __half*>(it.gate_suh);
            a.svh[2 * nu] = reinterpret_cast<const __half*>(it.gate_svh);
            a.tr[2 * nu + 1] = reinterpret_cast<const uint32_t*>(it.up_trellis);
            a.suh[2 * nu + 1] = reinterpret_cast<const __half*>(it.up_suh);
            a.svh[2 * nu + 1] = reinterpret_cast<const __half*>(it.up_svh);
            a.row_off[nu] = (uint8_t)nr;
            a.row_cnt[nu] = (uint8_t)it.n_rows;
            if (it.n_rows > max_rc) max_rc = it.n_rows;
            for (int r = 0; r < it.n_rows; ++r) {
                a.tok_row[nr + r] = (uint8_t)it.tok_rows[r];
                a.out_slot[nr + r] = (uint8_t)it.out_slots[r];
            }
            nr += it.n_rows;
            nu++;
            idx++;
        }
        static const int ksplit_gu_pref = []() {
            const char* e = std::getenv("XXQ_MOE_KSPLIT_GU");
            int v = (e && *e) ? std::atoi(e) : 8;
            return (v == 1 || v == 2 || v == 4 || v == 8) ? v : 8;
        }();
        static const bool use_ldcs = []() {
            const char* e = std::getenv("XXQ_MOE_LDCS");
            return e && std::atoi(e) != 0;
        }();
        int ksplit = 8;
        const int cand_gu[4] = {ksplit_gu_pref, 8, 4, 2};
        for (int ks : cand_gu) {
            const int nk_try = kt / ks;
            const size_t smem_try = (size_t)max_rc * nk_try * 16 * sizeof(float) + 512 * sizeof(float) + 16;
            if ((kt / 8) % ks == 0 && smem_try <= 48u * 1024u &&
                (size_t)2 * nr * ks * n_out <= kGemmMaxPartialFloats) {
                ksplit = ks;
                break;
            }
        }
        a.ksplit = ksplit;
        const int nk = kt / ksplit;
        const size_t smem = (size_t)max_rc * nk * 16 * sizeof(float) + 512 * sizeof(float) + 16;
        dim3 grid(nu * 2 * blocks_n, ksplit, 1);
        if (use_ldcs)
            moe_gate_up_dedup_kernel<true><<<grid, 256, smem, stream>>>(a, partials, counters);
        else
            moe_gate_up_dedup_kernel<false><<<grid, 256, smem, stream>>>(a, partials, counters);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) throw std::runtime_error(std::string("moe_gate_up_dedup: ") + cudaGetErrorString(err));
    }
}

void moe_down_dedup(const MoeDedupDownItem* items, int n_unique, const float* x_base,
                    int x_stride, float* y_base, int y_stride, int kt, int nt,
                    void* workspace, cudaStream_t stream) {
    if (n_unique <= 0) return;
    if (nt % 32 != 0 || kt % 8 != 0) throw std::runtime_error("moe_down_dedup: shape");
    float* partials = nullptr;
    int* counters = nullptr;
    grouped_workspace(workspace, 1, partials, counters);
    const int n_out = nt * 16;
    const int blocks_n = nt / 32;
    int idx = 0;
    while (idx < n_unique) {
        MoeDedupDownArgs a{};
        a.x_base = x_base;
        a.y_base = y_base;
        a.kt = kt; a.nt = nt; a.blocks_n = blocks_n;
        a.x_stride = x_stride; a.y_stride = y_stride;
        int nu = 0, nr = 0, max_rc = 1;
        while (idx < n_unique && nu < 32) {
            const auto& it = items[idx];
            if (it.n_rows < 1 || it.n_rows > 8) throw std::runtime_error("moe_down_dedup: n_rows");
            if (nr + it.n_rows > 64) break;
            a.tr[nu] = reinterpret_cast<const uint32_t*>(it.down_trellis);
            a.suh[nu] = reinterpret_cast<const __half*>(it.down_suh);
            a.svh[nu] = reinterpret_cast<const __half*>(it.down_svh);
            a.row_off[nu] = (uint8_t)nr;
            a.row_cnt[nu] = (uint8_t)it.n_rows;
            if (it.n_rows > max_rc) max_rc = it.n_rows;
            for (int r = 0; r < it.n_rows; ++r) {
                a.in_slot[nr + r] = (uint8_t)it.in_slots[r];
                a.out_slot[nr + r] = (uint8_t)it.out_slots[r];
            }
            nr += it.n_rows;
            nu++;
            idx++;
        }
        static const int ksplit_dn_pref = []() {
            const char* e = std::getenv("XXQ_MOE_KSPLIT_DN");
            int v = (e && *e) ? std::atoi(e) : 4;
            return (v == 1 || v == 2 || v == 4) ? v : 4;
        }();
        static const bool use_ldcs_dn = []() {
            const char* e = std::getenv("XXQ_MOE_LDCS");
            return e && std::atoi(e) != 0;
        }();
        int ksplit = 4;
        const int cand_dn[4] = {ksplit_dn_pref, 4, 2, 1};
        for (int ks : cand_dn) {
            const int nk_try = kt / ks;
            const size_t smem_try = (size_t)max_rc * nk_try * 16 * sizeof(float) + 512 * sizeof(float) + 16;
            if ((kt / 8) % ks == 0 && smem_try <= 48u * 1024u &&
                (size_t)nr * ks * n_out <= kGemmMaxPartialFloats) {
                ksplit = ks;
                break;
            }
        }
        a.ksplit = ksplit;
        const int nk = kt / ksplit;
        const size_t smem = (size_t)max_rc * nk * 16 * sizeof(float) + 512 * sizeof(float) + 16;
        dim3 grid(nu * blocks_n, ksplit, 1);
        if (use_ldcs_dn)
            moe_down_dedup_kernel<true><<<grid, 256, smem, stream>>>(a, partials, counters);
        else
            moe_down_dedup_kernel<false><<<grid, 256, smem, stream>>>(a, partials, counters);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) throw std::runtime_error(std::string("moe_down_dedup: ") + cudaGetErrorString(err));
    }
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

// ---------------------------------------------------------------------------------------------
// Precomputed-H128 EXL3 TC path (dense): transform x*suh -> H128 once into L2-hot half scratch,
// then run a low-shared-memory BM=64 x BN=128 BK=32 double-buffered GEMM.
__device__ __forceinline__ int preh_swz32(int r, int c) {
    return (((c >> 3) ^ ((r >> 1) & 3)) << 3) | (c & 7);
}
__device__ __forceinline__ uint32_t preh_smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void preh_cp_async16z(void* dst, const void* src, int bytes) {
    uint32_t a = preh_smem_u32(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(a), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void preh_ldmatrix_x4(uint32_t r[4], const void* p) {
    uint32_t a = preh_smem_u32(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void preh_mma(float d[4], const uint32_t a[4], uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
}
__device__ __forceinline__ void preh_mma_f16(uint32_t d[2], const uint32_t a[4], uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
}

__device__ __forceinline__ void load_half4(const __half* p, float& a, float& b, float& c, float& d) {
    a = __half2float(p[0]);
    b = __half2float(p[1]);
    c = __half2float(p[2]);
    d = __half2float(p[3]);
}
__global__ __launch_bounds__(128)
void exl3_precompute_h128_f32_kernel(const float* __restrict__ x, int ldx,
                                     const __half* __restrict__ suh,
                                     __half* __restrict__ A_h128, int M, int K) {
    const int kb_per_row = K >> 7;
    const int wid = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (wid >= M * kb_per_row) return;
    const int row = wid / kb_per_row;
    const int k0 = (wid - row * kb_per_row) << 7;
    const int lane = (int)threadIdx.x & 31;
    const float* xp = x + (size_t)row * ldx + k0 + lane * 4;
    const __half* sp = suh + k0 + lane * 4;
    const float4 xv = *reinterpret_cast<const float4*>(xp);
    float s0x, s0y, s1x, s1y;
    load_half4(sp, s0x, s0y, s1x, s1y);
    float v0 = xv.x * s0x, v1 = xv.y * s0y, v2 = xv.z * s1x, v3 = xv.w * s1y;
    hadamard128_warp(v0, v1, v2, v3, lane);
    const uint16_t h0 = __half_as_ushort(__float2half_rn(v0));
    const uint16_t h1 = __half_as_ushort(__float2half_rn(v1));
    const uint16_t h2 = __half_as_ushort(__float2half_rn(v2));
    const uint16_t h3 = __half_as_ushort(__float2half_rn(v3));
    uint2 o;
    o.x = (uint32_t)h0 | ((uint32_t)h1 << 16);
    o.y = (uint32_t)h2 | ((uint32_t)h3 << 16);
    *reinterpret_cast<uint2*>(A_h128 + (size_t)row * K + k0 + lane * 4) = o;
}

// Fused gated RMSNorm (gemv core/z -> norm_half) + EXL3 H128 precompute.  One warp per
// (token, value-head) chunk of 128 dims; duplicates the reduction/tree order and elementwise
// rounding of gated_rms_norm_kernel/gemv_exl3_precompute_h128_f32_kernel bit-exactly.
__device__ __forceinline__ float preh_half_round(float x) {
    return __half2float(__float2half_rn(x));
}
__device__ __forceinline__ float preh_b8_to_float(uint16_t bits, bool bf16) {
    if (bf16) return __uint_as_float((uint32_t)bits << 16);
    return __half2float(__ushort_as_half(bits));
}

template <bool NORM_BF16, bool CORE_BF16 = false>
__global__ __launch_bounds__(128)
void exl3_precompute_h128_f32_gated_norm_kernel(
    const float* __restrict__ core, const float* __restrict__ gate,
    const uint16_t* __restrict__ norm_w, float eps, const __half* __restrict__ suh,
    __half* __restrict__ A_h128, int M, int K) {
    const int kb_per_row = K >> 7;
    const int wid = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (wid >= M * kb_per_row) return;
    const int row = wid / kb_per_row;
    const int k0 = (wid - row * kb_per_row) << 7;
    const int lane = (int)threadIdx.x & 31;
    const int off = lane * 4;
    float4 xv;
    if constexpr (CORE_BF16) {
        const uint2 cr = *reinterpret_cast<const uint2*>(
            reinterpret_cast<const uint16_t*>(core) + (size_t)row * K + k0 + off);
        xv.x = __uint_as_float((uint32_t)(uint16_t)(cr.x & 0xffffu) << 16);
        xv.y = __uint_as_float((uint32_t)(uint16_t)(cr.x >> 16) << 16);
        xv.z = __uint_as_float((uint32_t)(uint16_t)(cr.y & 0xffffu) << 16);
        xv.w = __uint_as_float((uint32_t)(uint16_t)(cr.y >> 16) << 16);
    } else {
        xv = *reinterpret_cast<const float4*>(core + (size_t)row * K + k0 + off);
    }
    const float4 gv = *reinterpret_cast<const float4*>(gate + (size_t)row * K + k0 + off);
    const uint2 wq = *reinterpret_cast<const uint2*>(norm_w + off);
    const uint16_t wbits[4] = {(uint16_t)(wq.x & 0xffffu), (uint16_t)(wq.x >> 16),
                               (uint16_t)(wq.y & 0xffffu), (uint16_t)(wq.y >> 16)};
    const float w0 = preh_b8_to_float(wbits[0], NORM_BF16);
    const float w1 = preh_b8_to_float(wbits[1], NORM_BF16);
    const float w2 = preh_b8_to_float(wbits[2], NORM_BF16);
    const float w3 = preh_b8_to_float(wbits[3], NORM_BF16);
    // Exact reduction order of gated_rms_norm_kernel: 32-lane warp tree per 32-dim chunk
    // (shfl_down deltas 16,8,4,2,1 for lanes, then chunk sums C0+C1+C2+C3 left-associative).
    float a0 = fmaf(xv.x, xv.x, 0.0f);
    float a1 = fmaf(xv.y, xv.y, 0.0f);
    float a2 = fmaf(xv.z, xv.z, 0.0f);
    float a3 = fmaf(xv.w, xv.w, 0.0f);
    float t0 = __shfl_down_sync(0xffffffffu, a0, 4);
    float t1 = __shfl_down_sync(0xffffffffu, a1, 4);
    float t2 = __shfl_down_sync(0xffffffffu, a2, 4);
    float t3 = __shfl_down_sync(0xffffffffu, a3, 4);
    a0 += t0; a1 += t1; a2 += t2; a3 += t3;
    t0 = __shfl_down_sync(0xffffffffu, a0, 2);
    t1 = __shfl_down_sync(0xffffffffu, a1, 2);
    t2 = __shfl_down_sync(0xffffffffu, a2, 2);
    t3 = __shfl_down_sync(0xffffffffu, a3, 2);
    a0 += t0; a1 += t1; a2 += t2; a3 += t3;
    t0 = __shfl_down_sync(0xffffffffu, a0, 1);
    t1 = __shfl_down_sync(0xffffffffu, a1, 1);
    t2 = __shfl_down_sync(0xffffffffu, a2, 1);
    t3 = __shfl_down_sync(0xffffffffu, a3, 1);
    a0 += t0; a1 += t1; a2 += t2; a3 += t3;
    const float c = (a0 + a2) + (a1 + a3);
    const float c0 = __shfl_sync(0xffffffffu, c, 0);
    const float c1 = __shfl_sync(0xffffffffu, c, 8);
    const float c2 = __shfl_sync(0xffffffffu, c, 16);
    const float c3 = __shfl_sync(0xffffffffu, c, 24);
    float s = 0.0f;
    s += c0; s += c1; s += c2; s += c3;
    const float rmf = 1.0f / sqrtf(s / 128.0f + eps);
    const float g0 = 1.0f / (1.0f + expf(-gv.x));
    const float g1 = 1.0f / (1.0f + expf(-gv.y));
    const float g2 = 1.0f / (1.0f + expf(-gv.z));
    const float g3 = 1.0f / (1.0f + expf(-gv.w));
    const float y0 = preh_half_round(((xv.x * w0) * rmf) * g0);
    const float y1 = preh_half_round(((xv.y * w1) * rmf) * g1);
    const float y2 = preh_half_round(((xv.z * w2) * rmf) * g2);
    const float y3 = preh_half_round(((xv.w * w3) * rmf) * g3);
    const __half* sp = suh + k0 + off;
    float s0x, s0y, s1x, s1y;
    load_half4(sp, s0x, s0y, s1x, s1y);
    float v0 = y0 * s0x, v1 = y1 * s0y, v2 = y2 * s1x, v3 = y3 * s1y;
    hadamard128_warp(v0, v1, v2, v3, lane);
    const uint16_t h0 = __half_as_ushort(__float2half_rn(v0));
    const uint16_t h1 = __half_as_ushort(__float2half_rn(v1));
    const uint16_t h2 = __half_as_ushort(__float2half_rn(v2));
    const uint16_t h3 = __half_as_ushort(__float2half_rn(v3));
    uint2 o;
    o.x = (uint32_t)h0 | ((uint32_t)h1 << 16);
    o.y = (uint32_t)h2 | ((uint32_t)h3 << 16);
    *reinterpret_cast<uint2*>(A_h128 + (size_t)row * K + k0 + off) = o;
}

template <int KBits, bool ROUND_OUT, bool FP16_ACC = false>
__global__ __launch_bounds__(256, 2)
void exl3_gemm_tc_preh_dense_kernel(const __half* __restrict__ A_h128,
                                    const uint32_t* __restrict__ trellis,
                                    const __half* __restrict__ svh,
                                    float* __restrict__ Y_out, int M, int K, int N) {
    union SmemUnion {
        struct {
            __half shA[2][128][32];      // 16384 B
            uint2  shB[2][2][16][32];    // 16384 B
        } loop;
        float shOut[64][128];            // 32768 B overlay
    };
    extern __shared__ __align__(16) uint8_t smem_raw[];
    SmemUnion& sm = *reinterpret_cast<SmemUnion*>(smem_raw);
    const int m_base = (int)blockIdx.y * 128;
    const int n_base = (int)blockIdx.x * 128;
    const int m_cnt = min(128, M - m_base);
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const int nt = N >> 4;
    constexpr int kTileU32 = 8 * KBits;

    auto load_A = [&](int buf, int kb) {
        const int r0 = tid >> 2, c8 = (tid & 3) << 3;
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int r = r0 + rh * 64;
            const bool ok = (r < m_cnt);
            const void* src = ok ? (const void*)(A_h128 + (size_t)(m_base + r) * K + kb + c8)
                                 : (const void*)A_h128;
            preh_cp_async16z(&sm.loop.shA[buf][r][preh_swz32(r, c8)], src, ok ? 16 : 0);
        }
        asm volatile("cp.async.commit_group;\n");
    };
    auto decode_B = [&](int buf, int kb) {
        const int n16 = (n_base >> 4) + warp;
        const int k16_0 = kb >> 4;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t st[8];
            tc_extract8<KBits>(trellis + (size_t)((k16_0 + kk) * nt + n16) * kTileU32, lane, st);
            const uint32_t b0 = mul1_half2_bits(st[0], st[1]);
            const uint32_t b1 = mul1_half2_bits(st[2], st[3]);
            const uint32_t b2 = mul1_half2_bits(st[4], st[5]);
            const uint32_t b3 = mul1_half2_bits(st[6], st[7]);
            sm.loop.shB[buf][kk][warp * 2 + 0][lane] = make_uint2(b0, b1);
            sm.loop.shB[buf][kk][warp * 2 + 1][lane] = make_uint2(b2, b3);
        }
    };

    float acc[4][4][4] = {};
    uint32_t acc16[4][4][2] = {};
    load_A(0, 0);
    decode_B(0, 0);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();
    const int n_ksteps = K >> 5;
    for (int ks = 0; ks < n_ksteps; ++ks) {
        const int buf = ks & 1, nxt = buf ^ 1;
        if (ks + 1 < n_ksteps) {
            load_A(nxt, (ks + 1) << 5);
            decode_B(nxt, (ks + 1) << 5);
        }
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                uint32_t a[4];
                int ar = warp_m * 64 + mi * 16 + (lane & 15);
                int ac = kk * 16 + ((lane >> 4) << 3);
                preh_ldmatrix_x4(a, &sm.loop.shA[buf][ar][preh_swz32(ar, ac)]);
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    uint2 b = sm.loop.shB[buf][kk][warp_n * 4 + ni][lane];
                    if constexpr (FP16_ACC) preh_mma_f16(acc16[mi][ni], a, b);
                    else preh_mma(acc[mi][ni], a, b);
                }
            }
        }
        if constexpr (FP16_ACC) {
            if (((ks & 7) == 7) || (ks == n_ksteps - 1)) {
#pragma unroll
                for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const __half2 h01 = *reinterpret_cast<const __half2*>(&acc16[mi][ni][0]);
                        const __half2 h23 = *reinterpret_cast<const __half2*>(&acc16[mi][ni][1]);
                        const float2 f01 = __half22float2(h01);
                        const float2 f23 = __half22float2(h23);
                        acc[mi][ni][0] += f01.x;
                        acc[mi][ni][1] += f01.y;
                        acc[mi][ni][2] += f23.x;
                        acc[mi][ni][3] += f23.y;
                        acc16[mi][ni][0] = 0u;
                        acc16[mi][ni][1] = 0u;
                    }
            }
        }
        if (ks + 1 < n_ksteps) asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
    }

    const int g = lane >> 2, c0 = (lane & 3) * 2;
    float sv0x, sv0y, sv1x, sv1y;
    load_half4(svh + n_base + lane * 4, sv0x, sv0y, sv1x, sv1y);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (warp_m == half) {
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int col = warp_n * 32 + ni * 8 + c0;
                    sm.shOut[r0][col + 0] = acc[mi][ni][0];
                    sm.shOut[r0][col + 1] = acc[mi][ni][1];
                    sm.shOut[r1][col + 0] = acc[mi][ni][2];
                    sm.shOut[r1][col + 1] = acc[mi][ni][3];
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            int r_loc = ri * 8 + warp, r_tot = half * 64 + r_loc;
            if (r_tot >= m_cnt) continue;
            float4 f = *reinterpret_cast<const float4*>(&sm.shOut[r_loc][lane * 4]);
            float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
            hadamard128_warp(v0, v1, v2, v3, lane);
            float o0 = v0 * sv0x, o1 = v1 * sv0y, o2 = v2 * sv1x, o3 = v3 * sv1y;
            if constexpr (ROUND_OUT) {
                o0 = __half2float(__float2half_rn(o0));
                o1 = __half2float(__float2half_rn(o1));
                o2 = __half2float(__float2half_rn(o2));
                o3 = __half2float(__float2half_rn(o3));
            }
            float4* dst = reinterpret_cast<float4*>(
                Y_out + (size_t)(m_base + r_tot) * N + n_base + lane * 4);
            *dst = make_float4(o0, o1, o2, o3);
        }
        __syncthreads();
    }
}

// MoE preH helpers: float x -> per-expert H128 half scratch and 64x128 task GEMM.
template <bool GATHER_X, bool X_HALF = false>
__global__ __launch_bounds__(128)
void exl3_precompute_h128_moe_kernel(const float* __restrict__ X_src_f, int ldx, int x_row_base,
                                     const int32_t* __restrict__ wave_tok,
                                     const uint8_t* __restrict__ exp_base,
                                     size_t exp_stride, size_t suh_off,
                                     const int16_t* __restrict__ row_slot,
                                     __half* __restrict__ A_h128, int n_wave, int K) {
    const int kb_per_row = K >> 7;
    const int wid = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (wid >= n_wave * kb_per_row) return;
    const int row = wid / kb_per_row;
    const int k0 = (wid - row * kb_per_row) << 7;
    const int lane = (int)threadIdx.x & 31;
    const int src_row = GATHER_X ? wave_tok[row] : (x_row_base + row);
    const uint8_t* ep = exp_base + (size_t)(uint16_t)row_slot[row] * exp_stride;
    const __half* suh = reinterpret_cast<const __half*>(ep + suh_off);
    float4 xv;
    if constexpr (X_HALF) {
        const __half* X_src_h = reinterpret_cast<const __half*>(X_src_f);
        const uint2 hv = *reinterpret_cast<const uint2*>(
            X_src_h + (size_t)src_row * ldx + k0 + lane * 4);
        const __half2 h01 = *reinterpret_cast<const __half2*>(&hv.x);
        const __half2 h23 = *reinterpret_cast<const __half2*>(&hv.y);
        const float2 f01 = __half22float2(h01);
        const float2 f23 = __half22float2(h23);
        xv = make_float4(f01.x, f01.y, f23.x, f23.y);
    } else {
        xv = *reinterpret_cast<const float4*>(
            X_src_f + (size_t)src_row * ldx + k0 + lane * 4);
    }
    float s0x, s0y, s1x, s1y;
    load_half4(suh + k0 + lane * 4, s0x, s0y, s1x, s1y);
    float v0 = xv.x * s0x, v1 = xv.y * s0y, v2 = xv.z * s1x, v3 = xv.w * s1y;
    hadamard128_warp(v0, v1, v2, v3, lane);
    const uint16_t h0 = __half_as_ushort(__float2half_rn(v0));
    const uint16_t h1 = __half_as_ushort(__float2half_rn(v1));
    const uint16_t h2 = __half_as_ushort(__float2half_rn(v2));
    const uint16_t h3 = __half_as_ushort(__float2half_rn(v3));
    uint2 o;
    o.x = (uint32_t)h0 | ((uint32_t)h1 << 16);
    o.y = (uint32_t)h2 | ((uint32_t)h3 << 16);
    *reinterpret_cast<uint2*>(A_h128 + (size_t)row * K + k0 + lane * 4) = o;
}

__device__ __forceinline__ float hval_f32(float x) {
    return __half2float(__float2half_rn(x));
}

// Down-projection H128 precompute fused with the exact half silu(gate)*up activation. Reading
// gate+up once here avoids writing the silu result back to gate_rows and re-reading it.
__global__ __launch_bounds__(128)
void exl3_precompute_h128_moe_silu_kernel(
    const uint16_t* __restrict__ gate, const uint16_t* __restrict__ up, int ldx, int x_row_base,
    const uint8_t* __restrict__ exp_base, size_t exp_stride, size_t suh_off,
    const int16_t* __restrict__ row_slot, __half* __restrict__ A_h128, int n_wave, int K) {
    const int kb_per_row = K >> 7;
    const int wid = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (wid >= n_wave * kb_per_row) return;
    const int row = wid / kb_per_row;
    const int k0 = (wid - row * kb_per_row) << 7;
    const int lane = (int)threadIdx.x & 31;
    const int src_row = x_row_base + row;
    const int off = k0 + lane * 4;
    const uint2 gv = *reinterpret_cast<const uint2*>(gate + (size_t)src_row * ldx + off);
    const uint2 uv = *reinterpret_cast<const uint2*>(up + (size_t)src_row * ldx + off);
    const uint16_t gb[4] = {(uint16_t)(gv.x & 0xffffu), (uint16_t)(gv.x >> 16),
                            (uint16_t)(gv.y & 0xffffu), (uint16_t)(gv.y >> 16)};
    const uint16_t ub[4] = {(uint16_t)(uv.x & 0xffffu), (uint16_t)(uv.x >> 16),
                            (uint16_t)(uv.y & 0xffffu), (uint16_t)(uv.y >> 16)};
    float xf[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float g = __half2float(__ushort_as_half(gb[j]));
        const float u = __half2float(__ushort_as_half(ub[j]));
        const float e = hval_f32(expf(-g));
        const float s = hval_f32(1.0f + e);
        const float r = hval_f32(1.0f / s);
        const float silu = hval_f32(g * r);
        const uint16_t act = __half_as_ushort(__float2half_rn(hval_f32(silu * u)));
        xf[j] = __half2float(__ushort_as_half(act));
    }
    const uint8_t* ep = exp_base + (size_t)(uint16_t)row_slot[row] * exp_stride;
    const __half* suh = reinterpret_cast<const __half*>(ep + suh_off);
    float s0x, s0y, s1x, s1y;
    load_half4(suh + off, s0x, s0y, s1x, s1y);
    float v0 = xf[0] * s0x, v1 = xf[1] * s0y, v2 = xf[2] * s1x, v3 = xf[3] * s1y;
    hadamard128_warp(v0, v1, v2, v3, lane);
    const uint16_t h0 = __half_as_ushort(__float2half_rn(v0));
    const uint16_t h1 = __half_as_ushort(__float2half_rn(v1));
    const uint16_t h2 = __half_as_ushort(__float2half_rn(v2));
    const uint16_t h3 = __half_as_ushort(__float2half_rn(v3));
    uint2 o;
    o.x = (uint32_t)h0 | ((uint32_t)h1 << 16);
    o.y = (uint32_t)h2 | ((uint32_t)h3 << 16);
    *reinterpret_cast<uint2*>(A_h128 + (size_t)row * K + off) = o;
}

// Row-block dual precompute: each warp owns one 128-dim K chunk and loops over a 32-row
// assignment block, reusing the expert's suh transform for consecutive rows of the same expert
// (rows are grouped by expert within a wave).  Cuts suh traffic from per-row to per-block.
__global__ __launch_bounds__(256, 4)
void exl3_precompute_h128_moe_dual_kernel(const float* __restrict__ X_src, int ldx,
                                          const int32_t* __restrict__ wave_tok,
                                          const uint8_t* __restrict__ exp_base,
                                          size_t exp_stride,
                                          size_t gate_suh_off, size_t up_suh_off,
                                          const int16_t* __restrict__ row_slot,
                                          __half* __restrict__ A_gate,
                                          __half* __restrict__ A_up, int n_wave, int K) {
    constexpr int kRowBlock = 16;
    const int chunk = (int)blockIdx.x * 8 + ((int)threadIdx.x >> 5);
    const int n_chunks = K >> 7;
    if (chunk >= n_chunks) return;
    const int k0 = chunk << 7;
    const int r0 = (int)blockIdx.y * kRowBlock;
    const int r1 = min(r0 + kRowBlock, n_wave);
    const int lane = (int)threadIdx.x & 31;
    int cached_slot = -1;
    float g0x = 0.f, g0y = 0.f, g1x = 0.f, g1y = 0.f;
    float u0x = 0.f, u0y = 0.f, u1x = 0.f, u1y = 0.f;
    for (int row = r0; row < r1; ++row) {
        const int slot = (int)(uint16_t)row_slot[row];
        if (slot != cached_slot) {
            const uint8_t* ep = exp_base + (size_t)slot * exp_stride;
            load_half4(reinterpret_cast<const __half*>(ep + gate_suh_off) + k0 + lane * 4,
                       g0x, g0y, g1x, g1y);
            load_half4(reinterpret_cast<const __half*>(ep + up_suh_off) + k0 + lane * 4,
                       u0x, u0y, u1x, u1y);
            cached_slot = slot;
        }
        const float4 xv = *reinterpret_cast<const float4*>(
            X_src + (size_t)wave_tok[row] * ldx + k0 + lane * 4);
        {
            float v0 = xv.x * g0x, v1 = xv.y * g0y, v2 = xv.z * g1x, v3 = xv.w * g1y;
            hadamard128_warp(v0, v1, v2, v3, lane);
            const uint16_t h0 = __half_as_ushort(__float2half_rn(v0));
            const uint16_t h1 = __half_as_ushort(__float2half_rn(v1));
            const uint16_t h2 = __half_as_ushort(__float2half_rn(v2));
            const uint16_t h3 = __half_as_ushort(__float2half_rn(v3));
            uint2 o;
            o.x = (uint32_t)h0 | ((uint32_t)h1 << 16);
            o.y = (uint32_t)h2 | ((uint32_t)h3 << 16);
            *reinterpret_cast<uint2*>(A_gate + (size_t)row * K + k0 + lane * 4) = o;
        }
        {
            float v0 = xv.x * u0x, v1 = xv.y * u0y, v2 = xv.z * u1x, v3 = xv.w * u1y;
            hadamard128_warp(v0, v1, v2, v3, lane);
            const uint16_t h0 = __half_as_ushort(__float2half_rn(v0));
            const uint16_t h1 = __half_as_ushort(__float2half_rn(v1));
            const uint16_t h2 = __half_as_ushort(__float2half_rn(v2));
            const uint16_t h3 = __half_as_ushort(__float2half_rn(v3));
            uint2 o;
            o.x = (uint32_t)h0 | ((uint32_t)h1 << 16);
            o.y = (uint32_t)h2 | ((uint32_t)h3 << 16);
            *reinterpret_cast<uint2*>(A_up + (size_t)row * K + k0 + lane * 4) = o;
        }
    }
}

// Token-grouped dual precompute: one warp per (token, 128-dim K chunk); x is loaded once
// and transformed for all K selected experts of the token (suh tables stay L2-resident).
__global__ __launch_bounds__(256, 4)
void exl3_precompute_h128_moe_grouped_kernel(
    const float* __restrict__ X_src, int ldx, const int32_t* __restrict__ sel_assign,
    const int16_t* __restrict__ row_slot, const uint8_t* __restrict__ exp_base,
    size_t exp_stride, size_t gate_suh_off, size_t up_suh_off,
    __half* __restrict__ A_gate, __half* __restrict__ A_up,
    int m, int n_chunks, int k_exp, int k_step) {
    const int wid = (int)blockIdx.x * 8 + ((int)threadIdx.x >> 5);
    const int total = m * n_chunks;
    if (wid >= total) return;
    const int row = wid / n_chunks;
    const int kc = wid - row * n_chunks;
    const int k0 = kc << 7;
    const int lane = (int)threadIdx.x & 31;
    const int off = k0 + lane * 4;
    const float4 xv = *reinterpret_cast<const float4*>(X_src + (size_t)row * ldx + off);
    for (int kk = 0; kk < k_exp; ++kk) {
        const int arow = sel_assign[(size_t)row * (size_t)k_exp + kk];
        const int slot = (int)(uint16_t)row_slot[arow];
        const uint8_t* ep = exp_base + (size_t)slot * exp_stride;
        {
            float g0, g1, g2, g3;
            load_half4(reinterpret_cast<const __half*>(ep + gate_suh_off) + off, g0, g1, g2, g3);
            float v0 = xv.x * g0, v1 = xv.y * g1, v2 = xv.z * g2, v3 = xv.w * g3;
            hadamard128_warp(v0, v1, v2, v3, lane);
            const uint16_t h0 = __half_as_ushort(__float2half_rn(v0));
            const uint16_t h1 = __half_as_ushort(__float2half_rn(v1));
            const uint16_t h2 = __half_as_ushort(__float2half_rn(v2));
            const uint16_t h3 = __half_as_ushort(__float2half_rn(v3));
            uint2 o;
            o.x = (uint32_t)h0 | ((uint32_t)h1 << 16);
            o.y = (uint32_t)h2 | ((uint32_t)h3 << 16);
            *reinterpret_cast<uint2*>(A_gate + (size_t)arow * (size_t)(n_chunks << 7) + off) = o;
        }
        {
            float u0, u1, u2, u3;
            load_half4(reinterpret_cast<const __half*>(ep + up_suh_off) + off, u0, u1, u2, u3);
            float v0 = xv.x * u0, v1 = xv.y * u1, v2 = xv.z * u2, v3 = xv.w * u3;
            hadamard128_warp(v0, v1, v2, v3, lane);
            const uint16_t h0 = __half_as_ushort(__float2half_rn(v0));
            const uint16_t h1 = __half_as_ushort(__float2half_rn(v1));
            const uint16_t h2 = __half_as_ushort(__float2half_rn(v2));
            const uint16_t h3 = __half_as_ushort(__float2half_rn(v3));
            uint2 o;
            o.x = (uint32_t)h0 | ((uint32_t)h1 << 16);
            o.y = (uint32_t)h2 | ((uint32_t)h3 << 16);
            *reinterpret_cast<uint2*>(A_up + (size_t)arow * (size_t)(n_chunks << 7) + off) = o;
        }
    }
}

template <int KBits, bool ROUND_OUT, bool FP16_ACC = false>
__global__ __launch_bounds__(256, FP16_ACC ? 2 : 4)
void exl3_gemm_tc_preh_moe_kernel(const MoePrehTask* __restrict__ tasks, int num_tasks,
                                  const __half* __restrict__ A_h128,
                                  const uint8_t* __restrict__ exp_base, size_t exp_stride,
                                  size_t trellis_off, size_t svh_off,
                                  float* __restrict__ Y_out, int K, int N, int out_half) {
    if ((int)blockIdx.x >= num_tasks) return;
    const MoePrehTask tk = tasks[blockIdx.x];
    const int a_base = tk.a_row_start;
    const int out_base = tk.out_row_start;
    const int m_cnt = tk.row_count;
    const int n_base = (int)tk.n_block * 128;
    const uint8_t* ep = exp_base + (size_t)tk.expert_slot * exp_stride;
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(ep + trellis_off);
    const __half* svh = reinterpret_cast<const __half*>(ep + svh_off);

    union SmemUnion {
        struct {
            __half shA[2][64][32];
            uint2  shB[2][2][16][32];
        } loop;
        float shOut[32][128];
    };
    extern __shared__ __align__(16) uint8_t smem_raw[];
    SmemUnion& sm = *reinterpret_cast<SmemUnion*>(smem_raw);
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const int nt = N >> 4;
    constexpr int kTileU32 = 8 * KBits;

    auto load_A = [&](int buf, int kb) {
        int r = tid >> 2, c8 = (tid & 3) << 3;
        bool ok = (r < m_cnt);
        const void* src = ok ? (const void*)(A_h128 + (size_t)(a_base + r) * K + kb + c8)
                             : (const void*)A_h128;
        preh_cp_async16z(&sm.loop.shA[buf][r][preh_swz32(r, c8)], src, ok ? 16 : 0);
        asm volatile("cp.async.commit_group;\n");
    };
    auto decode_B = [&](int buf, int kb) {
        const int n16 = (n_base >> 4) + warp;
        const int k16_0 = kb >> 4;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t st[8];
            tc_extract8<KBits>(trellis + (size_t)((k16_0 + kk) * nt + n16) * kTileU32, lane, st);
            const uint32_t b0 = mul1_half2_bits(st[0], st[1]);
            const uint32_t b1 = mul1_half2_bits(st[2], st[3]);
            const uint32_t b2 = mul1_half2_bits(st[4], st[5]);
            const uint32_t b3 = mul1_half2_bits(st[6], st[7]);
            sm.loop.shB[buf][kk][warp * 2 + 0][lane] = make_uint2(b0, b1);
            sm.loop.shB[buf][kk][warp * 2 + 1][lane] = make_uint2(b2, b3);
        }
    };

    float acc[2][4][4] = {};
    uint32_t acc16[2][4][2] = {};
    load_A(0, 0);
    decode_B(0, 0);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();
    const int n_ksteps = K >> 5;
    for (int ks = 0; ks < n_ksteps; ++ks) {
        const int buf = ks & 1, nxt = buf ^ 1;
        if (ks + 1 < n_ksteps) {
            load_A(nxt, (ks + 1) << 5);
            decode_B(nxt, (ks + 1) << 5);
        }
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                uint32_t a[4];
                int ar = warp_m * 32 + mi * 16 + (lane & 15);
                int ac = kk * 16 + ((lane >> 4) << 3);
                preh_ldmatrix_x4(a, &sm.loop.shA[buf][ar][preh_swz32(ar, ac)]);
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    uint2 b = sm.loop.shB[buf][kk][warp_n * 4 + ni][lane];
                    if constexpr (FP16_ACC) preh_mma_f16(acc16[mi][ni], a, b);
                    else preh_mma(acc[mi][ni], a, b);
                }
            }
        }
        if constexpr (FP16_ACC) {
            if (((ks & 7) == 7) || (ks == n_ksteps - 1)) {
#pragma unroll
                for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const __half2 h01 = *reinterpret_cast<const __half2*>(&acc16[mi][ni][0]);
                        const __half2 h23 = *reinterpret_cast<const __half2*>(&acc16[mi][ni][1]);
                        const float2 f01 = __half22float2(h01);
                        const float2 f23 = __half22float2(h23);
                        acc[mi][ni][0] += f01.x;
                        acc[mi][ni][1] += f01.y;
                        acc[mi][ni][2] += f23.x;
                        acc[mi][ni][3] += f23.y;
                        acc16[mi][ni][0] = 0u;
                        acc16[mi][ni][1] = 0u;
                    }
            }
        }
        if (ks + 1 < n_ksteps) asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
    }

    const int g = lane >> 2, c0 = (lane & 3) * 2;
    float sv0x, sv0y, sv1x, sv1y;
    load_half4(svh + n_base + lane * 4, sv0x, sv0y, sv1x, sv1y);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (warp_m == half) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int col = warp_n * 32 + ni * 8 + c0;
                    sm.shOut[r0][col + 0] = acc[mi][ni][0];
                    sm.shOut[r0][col + 1] = acc[mi][ni][1];
                    sm.shOut[r1][col + 0] = acc[mi][ni][2];
                    sm.shOut[r1][col + 1] = acc[mi][ni][3];
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int r_loc = ri * 8 + warp, r_tot = half * 32 + r_loc;
            if (r_tot >= m_cnt) continue;
            float4 f = *reinterpret_cast<const float4*>(&sm.shOut[r_loc][lane * 4]);
            float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
            hadamard128_warp(v0, v1, v2, v3, lane);
            float o0 = v0 * sv0x, o1 = v1 * sv0y, o2 = v2 * sv1x, o3 = v3 * sv1y;
            if (out_half) {
                uint16_t* dh = reinterpret_cast<uint16_t*>(Y_out) +
                               (size_t)(out_base + r_tot) * N + n_base + lane * 4;
                uint2 ov;
                const __half2 h01 = __floats2half2_rn(o0, o1);
                const __half2 h23 = __floats2half2_rn(o2, o3);
                ov.x = *reinterpret_cast<const uint32_t*>(&h01);
                ov.y = *reinterpret_cast<const uint32_t*>(&h23);
                *reinterpret_cast<uint2*>(dh) = ov;
            } else {
                if constexpr (ROUND_OUT) {
                    o0 = __half2float(__float2half_rn(o0));
                    o1 = __half2float(__float2half_rn(o1));
                    o2 = __half2float(__float2half_rn(o2));
                    o3 = __half2float(__float2half_rn(o3));
                }
                float4* dst = reinterpret_cast<float4*>(
                    Y_out + (size_t)(out_base + r_tot) * N + n_base + lane * 4);
                *dst = make_float4(o0, o1, o2, o3);
            }
        }
        __syncthreads();
    }
}

template <int KBits, bool ROUND_OUT, bool FP16_ACC = false>
__global__ __launch_bounds__(256, FP16_ACC ? 2 : 4)
void exl3_gemm_tc_preh_moe_dual_kernel(
    const MoePrehTask* __restrict__ tasks, int num_tasks,
    const __half* __restrict__ A_gate, const __half* __restrict__ A_up,
    const uint8_t* __restrict__ exp_base, size_t exp_stride,
    size_t gate_trellis_off, size_t gate_svh_off,
    size_t up_trellis_off, size_t up_svh_off,
    float* __restrict__ Y_gate, float* __restrict__ Y_up, int K, int N, int out_half) {
    if ((int)blockIdx.x >= num_tasks) return;
    const bool is_up = blockIdx.y != 0;
    const MoePrehTask tk = tasks[blockIdx.x];
    const __half* A_h128 = is_up ? A_up : A_gate;
    float* Y_out = is_up ? Y_up : Y_gate;
    const int a_base = tk.a_row_start;
    const int out_base = tk.out_row_start;
    const int m_cnt = tk.row_count;
    const int n_base = (int)tk.n_block * 128;
    const uint8_t* ep = exp_base + (size_t)tk.expert_slot * exp_stride;
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(
        ep + (is_up ? up_trellis_off : gate_trellis_off));
    const __half* svh = reinterpret_cast<const __half*>(
        ep + (is_up ? up_svh_off : gate_svh_off));

    union SmemUnion {
        struct {
            __half shA[2][64][32];
            uint2  shB[2][2][16][32];
        } loop;
        float shOut[32][128];
    };
    extern __shared__ __align__(16) uint8_t smem_raw[];
    SmemUnion& sm = *reinterpret_cast<SmemUnion*>(smem_raw);
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const int nt = N >> 4;
    constexpr int kTileU32 = 8 * KBits;

    auto load_A = [&](int buf, int kb) {
        int r = tid >> 2, c8 = (tid & 3) << 3;
        bool ok = (r < m_cnt);
        const void* src = ok ? (const void*)(A_h128 + (size_t)(a_base + r) * K + kb + c8)
                             : (const void*)A_h128;
        preh_cp_async16z(&sm.loop.shA[buf][r][preh_swz32(r, c8)], src, ok ? 16 : 0);
        asm volatile("cp.async.commit_group;\n");
    };
    auto decode_B = [&](int buf, int kb) {
        const int n16 = (n_base >> 4) + warp;
        const int k16_0 = kb >> 4;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t st[8];
            tc_extract8<KBits>(trellis + (size_t)((k16_0 + kk) * nt + n16) * kTileU32, lane, st);
            const uint32_t b0 = mul1_half2_bits(st[0], st[1]);
            const uint32_t b1 = mul1_half2_bits(st[2], st[3]);
            const uint32_t b2 = mul1_half2_bits(st[4], st[5]);
            const uint32_t b3 = mul1_half2_bits(st[6], st[7]);
            sm.loop.shB[buf][kk][warp * 2 + 0][lane] = make_uint2(b0, b1);
            sm.loop.shB[buf][kk][warp * 2 + 1][lane] = make_uint2(b2, b3);
        }
    };

    float acc[2][4][4] = {};
    uint32_t acc16[2][4][2] = {};
    load_A(0, 0);
    decode_B(0, 0);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();
    const int n_ksteps = K >> 5;
    for (int ks = 0; ks < n_ksteps; ++ks) {
        const int buf = ks & 1, nxt = buf ^ 1;
        if (ks + 1 < n_ksteps) {
            load_A(nxt, (ks + 1) << 5);
            decode_B(nxt, (ks + 1) << 5);
        }
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                uint32_t a[4];
                int ar = warp_m * 32 + mi * 16 + (lane & 15);
                int ac = kk * 16 + ((lane >> 4) << 3);
                preh_ldmatrix_x4(a, &sm.loop.shA[buf][ar][preh_swz32(ar, ac)]);
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    uint2 b = sm.loop.shB[buf][kk][warp_n * 4 + ni][lane];
                    if constexpr (FP16_ACC) preh_mma_f16(acc16[mi][ni], a, b);
                    else preh_mma(acc[mi][ni], a, b);
                }
            }
        }
        if constexpr (FP16_ACC) {
            if (((ks & 7) == 7) || (ks == n_ksteps - 1)) {
#pragma unroll
                for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const __half2 h01 = *reinterpret_cast<const __half2*>(&acc16[mi][ni][0]);
                        const __half2 h23 = *reinterpret_cast<const __half2*>(&acc16[mi][ni][1]);
                        const float2 f01 = __half22float2(h01);
                        const float2 f23 = __half22float2(h23);
                        acc[mi][ni][0] += f01.x;
                        acc[mi][ni][1] += f01.y;
                        acc[mi][ni][2] += f23.x;
                        acc[mi][ni][3] += f23.y;
                        acc16[mi][ni][0] = 0u;
                        acc16[mi][ni][1] = 0u;
                    }
            }
        }
        if (ks + 1 < n_ksteps) asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
    }

    const int g = lane >> 2, c0 = (lane & 3) * 2;
    float sv0x, sv0y, sv1x, sv1y;
    load_half4(svh + n_base + lane * 4, sv0x, sv0y, sv1x, sv1y);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (warp_m == half) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int col = warp_n * 32 + ni * 8 + c0;
                    sm.shOut[r0][col + 0] = acc[mi][ni][0];
                    sm.shOut[r0][col + 1] = acc[mi][ni][1];
                    sm.shOut[r1][col + 0] = acc[mi][ni][2];
                    sm.shOut[r1][col + 1] = acc[mi][ni][3];
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int r_loc = ri * 8 + warp, r_tot = half * 32 + r_loc;
            if (r_tot >= m_cnt) continue;
            float4 f = *reinterpret_cast<const float4*>(&sm.shOut[r_loc][lane * 4]);
            float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
            hadamard128_warp(v0, v1, v2, v3, lane);
            float o0 = v0 * sv0x, o1 = v1 * sv0y, o2 = v2 * sv1x, o3 = v3 * sv1y;
            if (out_half) {
                uint16_t* dh = reinterpret_cast<uint16_t*>(Y_out) +
                               (size_t)(out_base + r_tot) * N + n_base + lane * 4;
                uint2 ov;
                const __half2 h01 = __floats2half2_rn(o0, o1);
                const __half2 h23 = __floats2half2_rn(o2, o3);
                ov.x = *reinterpret_cast<const uint32_t*>(&h01);
                ov.y = *reinterpret_cast<const uint32_t*>(&h23);
                *reinterpret_cast<uint2*>(dh) = ov;
            } else {
                if constexpr (ROUND_OUT) {
                    o0 = __half2float(__float2half_rn(o0));
                    o1 = __half2float(__float2half_rn(o1));
                    o2 = __half2float(__float2half_rn(o2));
                    o3 = __half2float(__float2half_rn(o3));
                }
                float4* dst = reinterpret_cast<float4*>(
                    Y_out + (size_t)(out_base + r_tot) * N + n_base + lane * 4);
                *dst = make_float4(o0, o1, o2, o3);
            }
        }
        __syncthreads();
    }
}

void moe_preh_precompute_dual(const float* x, int ldx, const int32_t* wave_tok,
                              const uint8_t* exp_base, size_t exp_stride,
                              size_t gate_suh_off, size_t up_suh_off,
                              const int16_t* row_slot, void* A_gate, void* A_up,
                              int n_wave, int K, cudaStream_t stream) {
    if (n_wave <= 0) return;
    const int chunk_groups = ((K >> 7) + 7) / 8;
    const int row_blocks = (n_wave + 15) / 16;
    dim3 grid((unsigned)chunk_groups, (unsigned)row_blocks, 1);
    exl3_precompute_h128_moe_dual_kernel<<<grid, 256, 0, stream>>>(
        x, ldx, wave_tok, exp_base, exp_stride, gate_suh_off, up_suh_off,
        row_slot, reinterpret_cast<__half*>(A_gate), reinterpret_cast<__half*>(A_up),
        n_wave, K);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("moe precompute dual launch: ") + cudaGetErrorString(e));
}

void moe_preh_precompute_dual_grouped(const float* x, int ldx,
                                        const int32_t* sel_assign, const int16_t* row_slot,
                                        const uint8_t* exp_base, size_t exp_stride,
                                        size_t gate_suh_off, size_t up_suh_off,
                                        void* A_gate, void* A_up, int m, int K, int k_exp,
                                        cudaStream_t stream) {
    if (m <= 0) return;
    const int n_chunks = K >> 7;
    const int warps = m * n_chunks;
    const int blocks = (warps + 7) / 8;
    exl3_precompute_h128_moe_grouped_kernel<<<blocks, 256, 0, stream>>>(
        x, ldx, sel_assign, row_slot, exp_base, exp_stride, gate_suh_off, up_suh_off,
        reinterpret_cast<__half*>(A_gate), reinterpret_cast<__half*>(A_up), m, n_chunks,
        k_exp, k_exp);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("moe precompute grouped launch: ") +
                                 cudaGetErrorString(e));
}

void moe_preh_precompute_down(const float* x, int ldx, int x_row_base,
                              const uint8_t* exp_base, size_t exp_stride, size_t suh_off,
                              const int16_t* row_slot, void* A_down, int n_wave, int K,
                              cudaStream_t stream) {
    const int chunks = n_wave * (K >> 7);
    const int blocks = (chunks + 3) / 4;
    if (blocks <= 0) return;
    exl3_precompute_h128_moe_kernel<false, false><<<blocks, 128, 0, stream>>>(
        x, ldx, x_row_base, nullptr, exp_base, exp_stride, suh_off, row_slot,
        reinterpret_cast<__half*>(A_down), n_wave, K);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("moe precompute down launch: ") + cudaGetErrorString(e));
}

void moe_preh_precompute_down_half(const void* x_half, int ldx, int x_row_base,
                                   const uint8_t* exp_base, size_t exp_stride, size_t suh_off,
                                   const int16_t* row_slot, void* A_down, int n_wave, int K,
                                   cudaStream_t stream) {
    const int chunks = n_wave * (K >> 7);
    const int blocks = (chunks + 3) / 4;
    if (blocks <= 0) return;
    exl3_precompute_h128_moe_kernel<false, true><<<blocks, 128, 0, stream>>>(
        reinterpret_cast<const float*>(x_half), ldx, x_row_base, nullptr, exp_base, exp_stride,
        suh_off, row_slot, reinterpret_cast<__half*>(A_down), n_wave, K);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("moe precompute down half launch: ") +
                                 cudaGetErrorString(e));
}

void moe_preh_precompute_down_silu_half(const void* gate_half, const void* up_half, int ldx,
                                         int x_row_base, const uint8_t* exp_base, size_t exp_stride,
                                         size_t suh_off, const int16_t* row_slot, void* A_down,
                                         int n_wave, int K, cudaStream_t stream) {
    const int chunks = n_wave * (K >> 7);
    const int blocks = (chunks + 3) / 4;
    if (blocks <= 0) return;
    exl3_precompute_h128_moe_silu_kernel<<<blocks, 128, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(gate_half),
        reinterpret_cast<const uint16_t*>(up_half), ldx, x_row_base, exp_base, exp_stride, suh_off,
        row_slot, reinterpret_cast<__half*>(A_down), n_wave, K);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("moe precompute down silu launch: ") +
                                 cudaGetErrorString(e));
}

void moe_preh_gemm_tasks(const MoePrehTask* task_dev, int n_tasks, int kbits, int K, int N,
                         const uint8_t* exp_base, size_t exp_stride,
                         size_t trellis_off, size_t svh_off, const void* A_h128,
                         void* Y_out, bool round_out, bool out_half, cudaStream_t stream) {
    if (n_tasks <= 0) return;
    static const bool mpreh_attr = []() {
        auto setc = [](const void* fn) {
            (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        };
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_moe_kernel<4, true, false>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_moe_kernel<4, false, false>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_moe_kernel<5, true, false>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_moe_kernel<5, false, false>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_moe_kernel<6, true, false>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_moe_kernel<6, false, false>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_moe_kernel<4, true, true>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_moe_kernel<4, false, true>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_moe_kernel<5, true, true>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_moe_kernel<5, false, true>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_moe_kernel<6, true, true>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_moe_kernel<6, false, true>));
        (void)cudaGetLastError();
        return true;
    }();
    (void)mpreh_attr;
    static const bool f16acc = []() {
        const char* e = std::getenv("XXQ_EXL3_FP16_ACC");
        return e && std::atoi(e) != 0;
    }();
    dim3 grid((unsigned)n_tasks);
    const __half* A = reinterpret_cast<const __half*>(A_h128);
    constexpr int kSmem = 24576;
#define XXQ_LAUNCH_MPREH(KB, RR, ACC) \
    exl3_gemm_tc_preh_moe_kernel<KB, RR, ACC><<<grid, 256, kSmem, stream>>>( \
        task_dev, n_tasks, A, exp_base, exp_stride, trellis_off, svh_off, \
        reinterpret_cast<float*>(Y_out), K, N, out_half ? 1 : 0)
    if (kbits == 4) {
        if (f16acc) { if (round_out) XXQ_LAUNCH_MPREH(4, true, true); else XXQ_LAUNCH_MPREH(4, false, true); }
        else { if (round_out) XXQ_LAUNCH_MPREH(4, true, false); else XXQ_LAUNCH_MPREH(4, false, false); }
    } else if (kbits == 5) {
        if (f16acc) { if (round_out) XXQ_LAUNCH_MPREH(5, true, true); else XXQ_LAUNCH_MPREH(5, false, true); }
        else { if (round_out) XXQ_LAUNCH_MPREH(5, true, false); else XXQ_LAUNCH_MPREH(5, false, false); }
    } else if (kbits == 6) {
        if (f16acc) { if (round_out) XXQ_LAUNCH_MPREH(6, true, true); else XXQ_LAUNCH_MPREH(6, false, true); }
        else { if (round_out) XXQ_LAUNCH_MPREH(6, true, false); else XXQ_LAUNCH_MPREH(6, false, false); }
    } else throw std::runtime_error("moe_preh_gemm_tasks: bad kbits");
#undef XXQ_LAUNCH_MPREH
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("moe preh gemm launch: ") + cudaGetErrorString(e));
}

void moe_preh_gemm_tasks_dual(const MoePrehTask* task_dev, int n_tasks, int kbits, int K, int N,
                              size_t gate_trellis_off, size_t gate_svh_off,
                              size_t up_trellis_off, size_t up_svh_off,
                              const void* A_gate, const void* A_up,
                              const uint8_t* exp_base, size_t exp_stride,
                              void* Y_gate, void* Y_up, bool round_out, bool out_half,
                              cudaStream_t stream) {
    if (n_tasks <= 0) return;
    static const bool dpreh_attr = []() {
        auto setc = [](const void* fn) {
            (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        };
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_moe_dual_kernel<4, true, false>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_moe_dual_kernel<4, false, false>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_moe_dual_kernel<5, true, false>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_moe_dual_kernel<5, false, false>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_moe_dual_kernel<6, true, false>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_moe_dual_kernel<6, false, false>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_moe_dual_kernel<4, true, true>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_moe_dual_kernel<4, false, true>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_moe_dual_kernel<5, true, true>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_moe_dual_kernel<5, false, true>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_moe_dual_kernel<6, true, true>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_moe_dual_kernel<6, false, true>));
        (void)cudaGetLastError();
        return true;
    }();
    (void)dpreh_attr;
    static const bool f16acc = []() {
        const char* e = std::getenv("XXQ_EXL3_FP16_ACC");
        return e && std::atoi(e) != 0;
    }();
    dim3 grid((unsigned)n_tasks, 2);
    const __half* Ag = reinterpret_cast<const __half*>(A_gate);
    const __half* Au = reinterpret_cast<const __half*>(A_up);
    constexpr int kSmem = 24576;
#define XXQ_LAUNCH_MPREH_D(KB, RR, ACC) \
    exl3_gemm_tc_preh_moe_dual_kernel<KB, RR, ACC><<<grid, 256, kSmem, stream>>>( \
        task_dev, n_tasks, Ag, Au, exp_base, exp_stride, gate_trellis_off, gate_svh_off, \
        up_trellis_off, up_svh_off, reinterpret_cast<float*>(Y_gate), \
        reinterpret_cast<float*>(Y_up), K, N, out_half ? 1 : 0)
    if (kbits == 4) {
        if (f16acc) { if (round_out) XXQ_LAUNCH_MPREH_D(4, true, true); else XXQ_LAUNCH_MPREH_D(4, false, true); }
        else { if (round_out) XXQ_LAUNCH_MPREH_D(4, true, false); else XXQ_LAUNCH_MPREH_D(4, false, false); }
    } else if (kbits == 5) {
        if (f16acc) { if (round_out) XXQ_LAUNCH_MPREH_D(5, true, true); else XXQ_LAUNCH_MPREH_D(5, false, true); }
        else { if (round_out) XXQ_LAUNCH_MPREH_D(5, true, false); else XXQ_LAUNCH_MPREH_D(5, false, false); }
    } else if (kbits == 6) {
        if (f16acc) { if (round_out) XXQ_LAUNCH_MPREH_D(6, true, true); else XXQ_LAUNCH_MPREH_D(6, false, true); }
        else { if (round_out) XXQ_LAUNCH_MPREH_D(6, true, false); else XXQ_LAUNCH_MPREH_D(6, false, false); }
    } else throw std::runtime_error("moe_preh_gemm_tasks_dual: bad kbits");
#undef XXQ_LAUNCH_MPREH_D
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("moe preh gemm dual launch: ") +
                                 cudaGetErrorString(e));
}

bool exl3_gemv_rows_preh(const uint16_t* trellis, const void* suh_half, const void* svh_half,
                           int kt, int nt, int words16, const float* x, int ldx, float* y, int ldy,
                           int m, bool round_out, void* workspace, void* preh_scratch,
                           cudaStream_t stream) {
    (void)workspace;
    if (!preh_scratch || m < 16 || m > 4096) return false;
    const int k2 = exl3::k2_from_words(words16);
    if (k2 != 8 && k2 != 10 && k2 != 12) return false;
    if (nt % 8 != 0 || kt % 8 != 0) return false;
    const int K = kt * 16, N = nt * 16;
    if (K <= 0 || (K & 127) != 0 || N <= 0) return false;
    const __half* suh = reinterpret_cast<const __half*>(suh_half);
    const __half* svh = reinterpret_cast<const __half*>(svh_half);
    __half* A = reinterpret_cast<__half*>(preh_scratch);
    const int chunks = m * (K >> 7);
    const int pblocks = (chunks + 3) / 4;
    exl3_precompute_h128_f32_kernel<<<pblocks, 128, 0, stream>>>(x, ldx, suh, A, m, K);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("exl3 precompute h128 launch: ") + cudaGetErrorString(e));
    static const bool preh_attr = []() {
        auto setc = [](const void* fn) {
            (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        };
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_dense_kernel<4, true, false>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_dense_kernel<4, false, false>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_dense_kernel<5, true, false>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_dense_kernel<5, false, false>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_dense_kernel<6, true, false>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_dense_kernel<6, false, false>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_dense_kernel<4, true, true>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_dense_kernel<4, false, true>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_dense_kernel<5, true, true>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_dense_kernel<5, false, true>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_dense_kernel<6, true, true>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_dense_kernel<6, false, true>));
        (void)cudaGetLastError();
        return true;
    }();
    (void)preh_attr;
    static const bool f16acc = []() {
        const char* e = std::getenv("XXQ_EXL3_FP16_ACC");
        return e && std::atoi(e) != 0;
    }();
    dim3 grid(N / 128, (m + 127) / 128, 1);
    constexpr int kSmem = 32768;
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(trellis);
#define XXQ_LAUNCH_PREH(KB, RR, ACC) \
    exl3_gemm_tc_preh_dense_kernel<KB, RR, ACC><<<grid, 256, kSmem, stream>>>(A, tr, svh, y, m, K, N)
    if (k2 == 8) {
        if (f16acc) { if (round_out) XXQ_LAUNCH_PREH(4, true, true); else XXQ_LAUNCH_PREH(4, false, true); }
        else { if (round_out) XXQ_LAUNCH_PREH(4, true, false); else XXQ_LAUNCH_PREH(4, false, false); }
    } else if (k2 == 10) {
        if (f16acc) { if (round_out) XXQ_LAUNCH_PREH(5, true, true); else XXQ_LAUNCH_PREH(5, false, true); }
        else { if (round_out) XXQ_LAUNCH_PREH(5, true, false); else XXQ_LAUNCH_PREH(5, false, false); }
    } else {
        if (f16acc) { if (round_out) XXQ_LAUNCH_PREH(6, true, true); else XXQ_LAUNCH_PREH(6, false, true); }
        else { if (round_out) XXQ_LAUNCH_PREH(6, true, false); else XXQ_LAUNCH_PREH(6, false, false); }
    }
#undef XXQ_LAUNCH_PREH
    e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("exl3 preh gemm launch: ") + cudaGetErrorString(e));
    return true;
}

bool exl3_gemv_rows_preh_gated_norm(const uint16_t* trellis, const void* suh_half,
                                     const void* svh_half, int kt, int nt, int words16,
                                     const float* core, const float* gate, const void* norm_w,
                                     bool norm_bf16, float* y, int m, float eps, bool round_out,
                                     void* workspace, void* preh_scratch, cudaStream_t stream,
                                     bool core_bf16) {
    (void)workspace;
    if (!preh_scratch || m < 16 || m > 4096) return false;
    const int k2 = exl3::k2_from_words(words16);
    if (k2 != 8 && k2 != 10 && k2 != 12) return false;
    if (nt % 8 != 0 || kt % 8 != 0) return false;
    const int K = kt * 16, N = nt * 16;
    if (K <= 0 || (K & 127) != 0 || N <= 0) return false;
    const __half* suh = reinterpret_cast<const __half*>(suh_half);
    const __half* svh = reinterpret_cast<const __half*>(svh_half);
    __half* A = reinterpret_cast<__half*>(preh_scratch);
    const int chunks = m * (K >> 7);
    const int pblocks = (chunks + 3) / 4;
    if (norm_bf16) {
        if (core_bf16)
            exl3_precompute_h128_f32_gated_norm_kernel<true, true><<<pblocks, 128, 0, stream>>>(
                core, gate, reinterpret_cast<const uint16_t*>(norm_w), eps, suh, A, m, K);
        else
            exl3_precompute_h128_f32_gated_norm_kernel<true, false><<<pblocks, 128, 0, stream>>>(
                core, gate, reinterpret_cast<const uint16_t*>(norm_w), eps, suh, A, m, K);
    } else {
        if (core_bf16)
            exl3_precompute_h128_f32_gated_norm_kernel<false, true><<<pblocks, 128, 0, stream>>>(
                core, gate, reinterpret_cast<const uint16_t*>(norm_w), eps, suh, A, m, K);
        else
            exl3_precompute_h128_f32_gated_norm_kernel<false, false><<<pblocks, 128, 0, stream>>>(
                core, gate, reinterpret_cast<const uint16_t*>(norm_w), eps, suh, A, m, K);
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("exl3 precompute h128 gated norm launch: ") +
                                 cudaGetErrorString(e));
    static const bool preh_attr = []() {
        auto setc = [](const void* fn) {
            (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        };
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_dense_kernel<4, true, false>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_dense_kernel<4, false, false>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_dense_kernel<5, true, false>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_dense_kernel<5, false, false>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_dense_kernel<6, true, false>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_dense_kernel<6, false, false>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_dense_kernel<4, true, true>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_dense_kernel<4, false, true>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_dense_kernel<5, true, true>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_dense_kernel<5, false, true>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_dense_kernel<6, true, true>));
        setc(reinterpret_cast<const void*>(exl3_gemm_tc_preh_dense_kernel<6, false, true>));
        (void)cudaGetLastError();
        return true;
    }();
    (void)preh_attr;
    static const bool f16acc = []() {
        const char* e = std::getenv("XXQ_EXL3_FP16_ACC");
        return e && std::atoi(e) != 0;
    }();
    dim3 grid(N / 128, (m + 127) / 128, 1);
    constexpr int kSmem = 32768;
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(trellis);
#define XXQ_LAUNCH_PREH_G(KB, RR, ACC) \
    exl3_gemm_tc_preh_dense_kernel<KB, RR, ACC><<<grid, 256, kSmem, stream>>>(A, tr, svh, y, m, K, N)
    if (k2 == 8) {
        if (f16acc) { if (round_out) XXQ_LAUNCH_PREH_G(4, true, true); else XXQ_LAUNCH_PREH_G(4, false, true); }
        else { if (round_out) XXQ_LAUNCH_PREH_G(4, true, false); else XXQ_LAUNCH_PREH_G(4, false, false); }
    } else if (k2 == 10) {
        if (f16acc) { if (round_out) XXQ_LAUNCH_PREH_G(5, true, true); else XXQ_LAUNCH_PREH_G(5, false, true); }
        else { if (round_out) XXQ_LAUNCH_PREH_G(5, true, false); else XXQ_LAUNCH_PREH_G(5, false, false); }
    } else {
        if (f16acc) { if (round_out) XXQ_LAUNCH_PREH_G(6, true, true); else XXQ_LAUNCH_PREH_G(6, false, true); }
        else { if (round_out) XXQ_LAUNCH_PREH_G(6, true, false); else XXQ_LAUNCH_PREH_G(6, false, false); }
    }
#undef XXQ_LAUNCH_PREH_G
    e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("exl3 preh gemm gated norm launch: ") +
                                 cudaGetErrorString(e));
    return true;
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
        dim3 grid(blocks_n, n_tasks, 1);
        static const bool use_w16 = []() {
            const char* e = std::getenv("XXQ_MOE_TC_W16");
            return e && std::atoi(e) == 1;
        }();
        if (use_w16) {
            static const bool w16_init = []() {
                (void)cudaFuncSetAttribute(moe_expert_gemm_tc_w16_kernel<true, true>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, kMoeW16Smem);
                (void)cudaFuncSetAttribute(moe_expert_gemm_tc_w16_kernel<false, true>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, kMoeW16Smem);
                (void)cudaFuncSetAttribute(moe_expert_gemm_tc_w16_kernel<true, false>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, kMoeW16Smem);
                (void)cudaFuncSetAttribute(moe_expert_gemm_tc_w16_kernel<false, false>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, kMoeW16Smem);
                (void)cudaGetLastError();
                return true;
            }();
            (void)w16_init;
            if (row_src) {
                if (round_out)
                    moe_expert_gemm_tc_w16_kernel<true, true><<<grid, 512, kMoeW16Smem, stream>>>(
                        reinterpret_cast<const MoeGemmTaskDev*>(task_dev), x, ldx, row_src, kt, nt, out_stride);
                else
                    moe_expert_gemm_tc_w16_kernel<false, true><<<grid, 512, kMoeW16Smem, stream>>>(
                        reinterpret_cast<const MoeGemmTaskDev*>(task_dev), x, ldx, row_src, kt, nt, out_stride);
            } else {
                if (round_out)
                    moe_expert_gemm_tc_w16_kernel<true, false><<<grid, 512, kMoeW16Smem, stream>>>(
                        reinterpret_cast<const MoeGemmTaskDev*>(task_dev), x, ldx, nullptr, kt, nt, out_stride);
                else
                    moe_expert_gemm_tc_w16_kernel<false, false><<<grid, 512, kMoeW16Smem, stream>>>(
                        reinterpret_cast<const MoeGemmTaskDev*>(task_dev), x, ldx, nullptr, kt, nt, out_stride);
            }
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess)
                throw std::runtime_error(std::string("moe_expert_gemm_tasks w16 launch: ") + cudaGetErrorString(e));
            return;
        }
        const size_t smem = kMoeTcBM * kMoeTcBN * sizeof(float) + 16;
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

// Exact K=5 fused-prep_x decode kernel for nk=4 (half of one 128-element H128 block per slice).
// Supports single matrix (grid.z=1) or paired shared-input matrices (grid.z=2, e.g. shared.gate+up
// or QSA k_proj+v_proj), with optional exact round_half and fused silu_mul_half (into y_a).
// Preserves exact ksplit slice summation order and Hadamard/rounding semantics (bit-exact 0.0).
__device__ __forceinline__ float silu_hval(float x) {
    return __half2float(__float2half_rn(x));
}

template <bool PAIR, bool ROUND_OUT, bool FUSE_SILU>
__global__ __launch_bounds__(128)
void exl3_k5_decode_nk4_kernel(const uint32_t* __restrict__ tr_a,
                               const __half* __restrict__ suh_a,
                               const __half* __restrict__ svh_a,
                               const uint32_t* __restrict__ tr_b,
                               const __half* __restrict__ suh_b,
                               const __half* __restrict__ svh_b,
                               int kt, int nt, int ksplit,
                               const float* __restrict__ x,
                               float* __restrict__ y_a, float* __restrict__ y_b,
                               float* __restrict__ partials, int* __restrict__ counters) {
    constexpr int K = 5;
    constexpr int GROUPS = 2;
    constexpr int THREADS = 128;
    constexpr int TILES = 16;
    constexpr int TILE_WORDS = 8 * K;  // 40
    constexpr int NK = 4;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tile_local = tid >> 3;
    const int lane8 = tid & 7;
    const int group = tile_local >> 3;
    const int tile_in_group = tile_local & 7;
    const int nb = blockIdx.x;
    const int slice = blockIdx.y;
    const int mat = PAIR ? (int)blockIdx.z : 0;
    const int grid_nb = gridDim.x;
    const int tile_global = nb * TILES + tile_local;
    const int n_out = nt * 16;
    const int col_base = nb * 256;
    const int kt0 = slice * NK;

    const uint32_t* trellis = mat ? tr_b : tr_a;
    const __half* suh = mat ? suh_b : suh_a;
    const __half* svh = mat ? svh_b : svh_a;
    float* y = mat ? y_b : y_a;

    __shared__ __align__(16) float sact[64];
    __shared__ __align__(16) float sh_pre[256];
    __shared__ int sflag;

    // Fused H128 prep_x for the single 128-input block containing [kt0, kt0+4).
    if (warp == 0) {
        const int hblock = kt0 >> 3;
        const int half_sel = (kt0 >> 2) & 1;
        const int base = hblock * 128 + lane * 4;
        float v0 = __ldg(x + base + 0) * __half2float(__ldg(suh + base + 0));
        float v1 = __ldg(x + base + 1) * __half2float(__ldg(suh + base + 1));
        float v2 = __ldg(x + base + 2) * __half2float(__ldg(suh + base + 2));
        float v3 = __ldg(x + base + 3) * __half2float(__ldg(suh + base + 3));
        hadamard128_warp(v0, v1, v2, v3, lane);
        const int in_half = lane >> 4;
        if (in_half == half_sel) {
            const float vv[4] = {v0, v1, v2, v3};
            const int dst_blk = ((lane & 15) * 4) & ~15;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = ((lane * 4 + j) & 15);
                const int p = ((r >> 1) & 3) * 4 + (r & 1) + 2 * ((r >> 3) & 1);
                sact[dst_blk + p] = __half2float(__float2half_rn(vv[j]));
            }
        }
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f;
    const int prev_lane = (lane & ~7) | ((lane + 7) & 7);
    const uint32_t* p = trellis + ((size_t)kt0 * nt + tile_global) * TILE_WORDS + lane8 * K;
    const size_t kt_stride = (size_t)nt * TILE_WORDS;
    uint32_t w_next[K];
#pragma unroll
    for (int i = 0; i < K; ++i) w_next[i] = __ldg(p + i);
#pragma unroll
    for (int kl = 0; kl < NK; ++kl) {
        uint32_t w[K];
#pragma unroll
        for (int i = 0; i < K; ++i) w[i] = w_next[i];
        if (kl + 1 < NK) {
            const uint32_t* pn = p + (size_t)(kl + 1) * kt_stride;
#pragma unroll
            for (int i = 0; i < K; ++i) w_next[i] = __ldg(pn + i);
        }
        const uint32_t prevw = __shfl_sync(0xffffffffu, w[K - 1], prev_lane);
        accum_kt<K>(w, prevw, sact + kl * 16, a0, a1);
    }

    const int local_col0 = group * 128 + tile_in_group * 16 + lane8;
    float* prow = partials + (size_t)mat * (size_t)ksplit * (size_t)n_out;
    const int gcol0 = col_base + local_col0;
    prow[(size_t)slice * n_out + gcol0] = a0;
    prow[(size_t)slice * n_out + gcol0 + 8] = a1;
    __threadfence();
    __syncthreads();
    int* ctr = counters + (size_t)mat * (size_t)grid_nb + nb;
    if (tid == 0) {
        const int old = atomicAdd(ctr, 1);
        if (old == ksplit - 1) { *ctr = 0; sflag = 1; }
        else sflag = 0;
    }
    __syncthreads();
    if (sflag == 0) return;

    for (int c = tid; c < 256; c += THREADS) {
        float s = 0.0f;
        for (int sl = 0; sl < ksplit; ++sl)
            s += __ldcg(prow + (size_t)sl * n_out + col_base + c);
        sh_pre[c] = s;
    }
    __syncthreads();
    if (warp < GROUPS) {
        const int c0 = col_base + warp * 128 + lane * 4;
        float4 v = *reinterpret_cast<const float4*>(sh_pre + warp * 128 + lane * 4);
        hadamard128_warp(v.x, v.y, v.z, v.w, lane);
        const uint32_t lo = *reinterpret_cast<const uint32_t*>(svh + c0);
        const uint32_t hi = *reinterpret_cast<const uint32_t*>(svh + c0 + 2);
        const __half2 sh0 = *reinterpret_cast<const __half2*>(&lo);
        const __half2 sh1 = *reinterpret_cast<const __half2*>(&hi);
        float o0 = v.x * __low2float(sh0);
        float o1 = v.y * __high2float(sh0);
        float o2 = v.z * __low2float(sh1);
        float o3 = v.w * __high2float(sh1);
        if constexpr (ROUND_OUT) {
            o0 = silu_hval(o0); o1 = silu_hval(o1); o2 = silu_hval(o2); o3 = silu_hval(o3);
        }
        float* dst = y + c0;
        dst[0] = o0; dst[1] = o1; dst[2] = o2; dst[3] = o3;
    }
    if constexpr (PAIR && FUSE_SILU) {
        __threadfence();
        __syncthreads();
        int* pctr = counters + (size_t)2 * (size_t)grid_nb + nb;
        if (tid == 0) {
            const int old = atomicAdd(pctr, 1);
            if (old == 1) { *pctr = 0; sflag = 1; }
            else sflag = 0;
        }
        __syncthreads();
        if (sflag == 0) return;
        for (int c = tid; c < 256; c += THREADS) {
            const int gc = col_base + c;
            const float g = __ldcg(y_a + gc);
            const float u = __ldcg(y_b + gc);
            const float e = silu_hval(expf(-g));
            const float s = silu_hval(1.0f + e);
            const float r = silu_hval(1.0f / s);
            const float silu = silu_hval(g * r);
            y_a[gc] = silu_hval(silu * u);
        }
    }
}

bool exl3_k5_single_decode_exact(const uint16_t* trellis, const void* suh_half,
                                 const void* svh_half, int kt, int nt, int words16,
                                 const float* x, float* y, bool round_out,
                                 void* workspace, cudaStream_t stream) {
    if (exl3::k2_from_words(words16) != 10) return false;
    if (nt % 16 != 0 || (kt & 7) != 0) return false;
    const int blocks_n = nt / 16;
    const int n_out = nt * 16;
    int ksplit = 1;
    if (blocks_n < 64) ksplit = (64 + blocks_n - 1) / blocks_n;
    ksplit = std::max(1, std::min(ksplit, std::min(kt, 32)));
    ksplit = std::min(ksplit, std::max(1, (int)(kGemmMaxPartialFloats / (size_t)n_out)));
    if (ksplit <= 1 || kt != ksplit * 4) return false;
    const size_t xh_cap_bytes = (size_t)kGemmMaxInputsPerRow * sizeof(uint16_t);
    const size_t partial_off = (xh_cap_bytes + 255) & ~(size_t)255;
    const size_t counters_off = partial_off + kGemmMaxPartialFloats * sizeof(float);
    uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
    float* partials = reinterpret_cast<float*>(ws + partial_off);
    int* counters = reinterpret_cast<int*>(ws + counters_off);
    dim3 grid(blocks_n, ksplit, 1);
    if (round_out)
        exl3_k5_decode_nk4_kernel<false, true, false><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(trellis), reinterpret_cast<const __half*>(suh_half),
            reinterpret_cast<const __half*>(svh_half), nullptr, nullptr, nullptr,
            kt, nt, ksplit, x, y, nullptr, partials, counters);
    else
        exl3_k5_decode_nk4_kernel<false, false, false><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(trellis), reinterpret_cast<const __half*>(suh_half),
            reinterpret_cast<const __half*>(svh_half), nullptr, nullptr, nullptr,
            kt, nt, ksplit, x, y, nullptr, partials, counters);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("exl3_k5_single_decode_exact: ") + cudaGetErrorString(e));
    return true;
}

bool exl3_k5_pair_decode_exact(const uint16_t* tr_a, const void* suh_a, const void* svh_a,
                               const uint16_t* tr_b, const void* suh_b, const void* svh_b,
                               int kt, int nt, int words16,
                               const float* x, float* y_a, float* y_b,
                               bool round_out, bool fuse_silu,
                               void* workspace, cudaStream_t stream) {
    if (exl3::k2_from_words(words16) != 10) return false;
    if (nt % 16 != 0 || (kt & 7) != 0) return false;
    if (fuse_silu && !round_out) return false;
    const int blocks_n = nt / 16;
    const int n_out = nt * 16;
    int ksplit = 1;
    if (blocks_n < 64) ksplit = (64 + blocks_n - 1) / blocks_n;
    ksplit = std::max(1, std::min(ksplit, std::min(kt, 32)));
    ksplit = std::min(ksplit, std::max(1, (int)(kGemmMaxPartialFloats / (size_t)n_out)));
    if (ksplit <= 1 || kt != ksplit * 4) return false;
    if ((size_t)2 * (size_t)ksplit * (size_t)n_out > kGemmMaxPartialFloats) return false;
    if ((size_t)3 * (size_t)blocks_n > kGemmMaxCounters) return false;
    const size_t xh_cap_bytes = (size_t)kGemmMaxInputsPerRow * sizeof(uint16_t);
    const size_t partial_off = (xh_cap_bytes + 255) & ~(size_t)255;
    const size_t counters_off = partial_off + kGemmMaxPartialFloats * sizeof(float);
    uint8_t* ws = reinterpret_cast<uint8_t*>(workspace);
    float* partials = reinterpret_cast<float*>(ws + partial_off);
    int* counters = reinterpret_cast<int*>(ws + counters_off);
    dim3 grid(blocks_n, ksplit, 2);
    if (fuse_silu)
        exl3_k5_decode_nk4_kernel<true, true, true><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(tr_a), reinterpret_cast<const __half*>(suh_a),
            reinterpret_cast<const __half*>(svh_a), reinterpret_cast<const uint32_t*>(tr_b),
            reinterpret_cast<const __half*>(suh_b), reinterpret_cast<const __half*>(svh_b),
            kt, nt, ksplit, x, y_a, y_b, partials, counters);
    else if (round_out)
        exl3_k5_decode_nk4_kernel<true, true, false><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(tr_a), reinterpret_cast<const __half*>(suh_a),
            reinterpret_cast<const __half*>(svh_a), reinterpret_cast<const uint32_t*>(tr_b),
            reinterpret_cast<const __half*>(suh_b), reinterpret_cast<const __half*>(svh_b),
            kt, nt, ksplit, x, y_a, y_b, partials, counters);
    else
        exl3_k5_decode_nk4_kernel<true, false, false><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(tr_a), reinterpret_cast<const __half*>(suh_a),
            reinterpret_cast<const __half*>(svh_a), reinterpret_cast<const uint32_t*>(tr_b),
            reinterpret_cast<const __half*>(suh_b), reinterpret_cast<const __half*>(svh_b),
            kt, nt, ksplit, x, y_a, y_b, partials, counters);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("exl3_k5_pair_decode_exact: ") + cudaGetErrorString(e));
    return true;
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
