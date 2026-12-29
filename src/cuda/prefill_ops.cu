#include "prefill_ops.hpp"

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstring>
#include <cmath>
#include <stdexcept>
#include <cstdlib>
#include <string>
#include <chrono>
#include <cstdio>

namespace xxq::cuda {

namespace {

__device__ __forceinline__ float f16v(uint16_t b) { return __half2float(__ushort_as_half(b)); }
__device__ __forceinline__ float bf16v(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}
__device__ __forceinline__ uint16_t bf16b(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}
__device__ __forceinline__ uint16_t f16b(float x) { return __half_as_ushort(__float2half_rn(x)); }
__device__ __forceinline__ float hval(float x) { return __half2float(__float2half_rn(x)); }
__device__ __forceinline__ float sigmoid_d(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu_d(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float rsqrt_mean(float sum, float dim, float eps) {
    return 1.0f / sqrtf(sum / dim + eps);
}
__device__ __forceinline__ float rope_sin_q(int i, const float* inv_freq, int64_t pos,
                                            const int32_t* mrope = nullptr) {
    int64_t ep = mrope ? (int64_t)__ldg(mrope + pos * 3 + (i % 3)) : pos;
    float x = inv_freq[i] * (float)ep;
    float k = rintf(x * 0.15915494309189535f);
    float r = fmaf(-k, 6.28318548202514648f, x);
    r = fmaf(-k, -1.74845553e-7f, r);
    float s, c;
    sincosf(r, &s, &c);
    return s;
}
__device__ __forceinline__ float rope_cos_q(int i, const float* inv_freq, int64_t pos,
                                            const int32_t* mrope = nullptr) {
    int64_t ep = mrope ? (int64_t)__ldg(mrope + pos * 3 + (i % 3)) : pos;
    float x = inv_freq[i] * (float)ep;
    float k = rintf(x * 0.15915494309189535f);
    float r = fmaf(-k, 6.28318548202514648f, x);
    r = fmaf(-k, -1.74845553e-7f, r);
    float s, c;
    sincosf(r, &s, &c);
    return c;
}

// ---------------------------------------------------------------------------------------------
// Batched QSA prefill preparation kernels (bit-identical math to the per-token ops kernels).
template <bool WBF16>
__device__ __forceinline__ float normrope_wv(uint16_t w) {
    return WBF16 ? bf16v(w) : f16v(w);
}

template <bool WBF16>
__global__ __launch_bounds__(128)
void qsa_q_prep_batch_kernel(const float* __restrict__ qg_all, float* __restrict__ qrope_all,
                             float* __restrict__ gg_all, const uint16_t* __restrict__ q_norm,
                             int64_t pos0, float eps, const float* __restrict__ inv_freq,
                             const int32_t* __restrict__ mrope) {
    const int t = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    const int tid = threadIdx.x;
    constexpr int HD = 256;
    const int qh = (int)gridDim.y;
    const float* qg = qg_all + (size_t)t * qh * 2 * HD + (size_t)h * 2 * HD;
    float* dst = qrope_all + (size_t)t * qh * HD + (size_t)h * HD;
    float* gg = gg_all + (size_t)t * qh * HD + (size_t)h * HD;
    __shared__ float sh[HD];
    __shared__ float red[4];
    __shared__ float sh_rmf;
    float ss = 0.0f;
    for (int d = tid; d < HD; d += 128) ss = __fmaf_rn(qg[d], qg[d], ss);
    int warp = tid >> 5, lane = tid & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < 4; ++w) s += red[w];
        sh_rmf = rsqrt_mean(s, (float)HD, eps);
    }
    __syncthreads();
    const float rmf = sh_rmf;
    for (int d = tid; d < HD; d += 128) {
        const float src = qg[d];
        gg[d] = qg[HD + d];
        const float v = (src * rmf) * (normrope_wv<WBF16>(q_norm[d]) + 1.0f);
        sh[d] = hval(v);
        dst[d] = sh[d];
    }
    __syncthreads();
    const int half = 32;
    const int64_t pos = pos0 + t;
    for (int i = tid; i < half; i += 128) {
        const float v1 = sh[i], v2 = sh[i + half];
        const float s = rope_sin_q(i, inv_freq, pos, mrope), c = rope_cos_q(i, inv_freq, pos, mrope);
        dst[i] = hval(v1 * c - v2 * s);
        dst[i + half] = hval(v2 * c + v1 * s);
    }
}

template <bool WBF16>
__global__ __launch_bounds__(128)
void qsa_kv_prep_batch_kernel(const float* __restrict__ kp_all, const float* __restrict__ vp_all,
                              const uint16_t* __restrict__ k_norm, uint16_t* __restrict__ k_dst,
                              uint16_t* __restrict__ v_dst, int64_t pos0, int kv_dim, float eps,
                              const float* __restrict__ inv_freq, const int32_t* __restrict__ mrope) {
    const int t = (int)blockIdx.x;
    const int kvh = (int)blockIdx.y;
    const int tid = threadIdx.x;
    constexpr int HD = 256;
    const float* src = kp_all + (size_t)t * kv_dim + (size_t)kvh * HD;
    const float* vsrc = vp_all + (size_t)t * kv_dim + (size_t)kvh * HD;
    uint16_t* kout = k_dst + (size_t)t * kv_dim + (size_t)kvh * HD;
    uint16_t* vout = v_dst + (size_t)t * kv_dim + (size_t)kvh * HD;
    __shared__ float sh[HD];
    __shared__ float red[4];
    __shared__ float sh_rmf;
    float ss = 0.0f;
    for (int d = tid; d < HD; d += 128) ss = __fmaf_rn(src[d], src[d], ss);
    int warp = tid >> 5, lane = tid & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < 4; ++w) s += red[w];
        sh_rmf = rsqrt_mean(s, (float)HD, eps);
    }
    __syncthreads();
    const float rmf = sh_rmf;
    for (int d = tid; d < HD; d += 128) {
        const float v = (src[d] * rmf) * (normrope_wv<WBF16>(k_norm[d]) + 1.0f);
        sh[d] = hval(v);
        vout[d] = f16b(vsrc[d]);
    }
    __syncthreads();
    const int half = 32;
    const int64_t pos = pos0 + t;
    for (int d = tid; d < HD; d += 128) {
        uint16_t outb;
        if (d < half) {
            const float v1 = sh[d], v2 = sh[d + half];
            const float s = rope_sin_q(d, inv_freq, pos, mrope), c = rope_cos_q(d, inv_freq, pos, mrope);
            outb = f16b(hval(v1 * c - v2 * s));
        } else if (d < 64) {
            const int i = d - half;
            const float v1 = sh[i], v2 = sh[i + half];
            const float s = rope_sin_q(i, inv_freq, pos, mrope), c = rope_cos_q(i, inv_freq, pos, mrope);
            outb = f16b(hval(v2 * c + v1 * s));
        } else {
            outb = f16b(sh[d]);
        }
        kout[d] = outb;
    }
}

template <bool WBF16>
__global__ __launch_bounds__(128)
void qsa_pool_batch_kernel(const float* __restrict__ qk_all, const uint16_t* __restrict__ raw_old,
                           const uint16_t* __restrict__ k_layernorm,
                           uint16_t* __restrict__ pooled, int64_t pos0, int64_t bi_first,
                           int qk_stride, int ih, float eps,
                           const float* __restrict__ inv_freq,
                           const int32_t* __restrict__ mrope) {
    constexpr int ID = 128;
    constexpr int CR = 4;
    const int tid = threadIdx.x;
    const int64_t blk = bi_first + blockIdx.x;
    const int64_t p0 = blk * CR;
    const float d = (float)tid;
    (void)d;
    const int dm = tid;
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int64_t p = p0 + j;
        float x;
        if (p < pos0) x = f16v(raw_old[(size_t)j * ID + dm]);
        else x = qk_all[(size_t)(p - pos0) * qk_stride + (size_t)ih * ID + dm];
        sum += x;
    }
    const float x = hval(sum / 4.0f);
    float ss = x * x;
    const int warp = tid >> 5, lane = tid & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    __shared__ float red[4];
    __shared__ float sh_rmf;
    __shared__ float sh_p[ID];
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < 4; ++w) s += red[w];
        sh_rmf = rsqrt_mean(s, (float)ID, eps);
    }
    __syncthreads();
    const float rmf = sh_rmf;
    const float v = (x * (normrope_wv<WBF16>(k_layernorm[dm]) + 1.0f)) * rmf;
    sh_p[dm] = hval(v);
    __syncthreads();
    const int half = 32;
    uint16_t outb;
    if (dm < half) {
        const float v1 = sh_p[dm], v2 = sh_p[dm + half];
        const float s = rope_sin_q(dm, inv_freq, p0, mrope), c = rope_cos_q(dm, inv_freq, p0, mrope);
        outb = f16b(hval(v1 * c - v2 * s));
    } else if (dm < 64) {
        const int i = dm - half;
        const float v1 = sh_p[i], v2 = sh_p[i + half];
        const float s = rope_sin_q(i, inv_freq, p0, mrope), c = rope_cos_q(i, inv_freq, p0, mrope);
        outb = f16b(hval(v2 * c + v1 * s));
    } else {
        outb = f16b(sh_p[dm]);
    }
    pooled[(size_t)blk * ID + dm] = outb;
}

__global__ void qsa_raw_tail_kernel(const float* __restrict__ qk_all,
                                    uint16_t* __restrict__ raw_block, int64_t pos0, int m,
                                    int cr, int qk_stride, int ih) {
    const int ntail = m < cr ? m : cr;
    const int ti = m - ntail + (int)blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t pos = pos0 + ti;
    const int slot = (int)(pos % cr);
    raw_block[(size_t)slot * 128 + tid] =
        f16b(qk_all[(size_t)ti * qk_stride + (size_t)ih * 128 + tid]);
}

template <bool WBF16>
__global__ __launch_bounds__(128)
void qsa_index_q_prep_kernel(const float* __restrict__ qk_all,
                             const uint16_t* __restrict__ q_layernorm,
                             float* __restrict__ qidx_base, int64_t pos0, int t0, int qk_stride,
                             int ih, int id, float eps, const float* __restrict__ inv_freq,
                             const int32_t* __restrict__ mrope) {
    const int row = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    const int t = t0 + row;
    const int tid = threadIdx.x;
    const float* src = qk_all + (size_t)t * qk_stride + (size_t)h * id;
    float* dst = qidx_base + (size_t)t * ih * id + (size_t)h * id;
    __shared__ float sh[128];
    __shared__ float red[4];
    __shared__ float sh_rmf;
    float ss = __fmaf_rn(src[tid], src[tid], 0.0f);
    int warp = tid >> 5, lane = tid & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < 4; ++w) s += red[w];
        sh_rmf = rsqrt_mean(s, (float)id, eps);
    }
    __syncthreads();
    const float rmf = sh_rmf;
    sh[tid] = hval((src[tid] * (normrope_wv<WBF16>(q_layernorm[tid]) + 1.0f)) * rmf);
    __syncthreads();
    const int half = 32;
    const int64_t pos = pos0 + t;
    const int d = tid;
    if (d < half) {
        const float v1 = sh[d], v2 = sh[d + half];
        const float s = rope_sin_q(d, inv_freq, pos, mrope), c = rope_cos_q(d, inv_freq, pos, mrope);
        dst[d] = hval(v1 * c - v2 * s);
    } else if (d < 64) {
        const int i = d - half;
        const float v1 = sh[i], v2 = sh[i + half];
        const float s = rope_sin_q(i, inv_freq, pos, mrope), c = rope_cos_q(i, inv_freq, pos, mrope);
        dst[d] = hval(v2 * c + v1 * s);
    } else {
        dst[d] = sh[d];
    }
}


template <bool BF16>
__global__ __launch_bounds__(128)
void raw_gemm_kernel(const uint16_t* __restrict__ w, const float* __restrict__ x,
                     float* __restrict__ y, int m, int n_in, int n_out) {
    // Bit-exact FP32 micro-kernel: 64x128 output tile, BK=8, 128 threads (8x16 groups of 8x8).
    // Each output accumulates k=0..n_in-1 in the same sequential __fmaf_rn order.
    constexpr int BM = 64, BN = 128, BK = 8;
    __shared__ float shA[2][BK][BM + 4];
    __shared__ float shB[2][BK][BN + 4];
    const int tid = threadIdx.x;  // 0..127
    const int tx = tid & 15, ty = tid >> 4;
    const int row_base = (int)blockIdx.y * BM;
    const int col_base = (int)blockIdx.x * BN;
    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;
    auto load_tile = [&](int buf, int k0) {
        const int row = row_base + (tid >> 1);
        const int half = tid & 1;
        float v[8];
        if (row < m) {
            const float* xr = x + (size_t)row * n_in + k0 + half * 4;
            const float4 a = *reinterpret_cast<const float4*>(xr);
            v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) shA[buf][half * 4 + i][tid >> 1] = v[i];
        const int col = col_base + tid;
        if (col < n_out) {
            const uint4 q = *reinterpret_cast<const uint4*>(w + (size_t)col * n_in + k0);
            const uint32_t bits[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint16_t lo = (uint16_t)(bits[i] & 0xffffu);
                const uint16_t hi = (uint16_t)(bits[i] >> 16);
                v[2 * i] = BF16 ? bf16v(lo) : f16v(lo);
                v[2 * i + 1] = BF16 ? bf16v(hi) : f16v(hi);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = 0.0f;
        }
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) shB[buf][kk][tid] = v[kk];
    };
    load_tile(0, 0);
    __syncthreads();
    int buf = 0;
    for (int k0 = 0; k0 < n_in; k0 += BK) {
        if (k0 + BK < n_in) load_tile(buf ^ 1, k0 + BK);
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const float4 a0 = *reinterpret_cast<const float4*>(&shA[buf][kk][ty * 4]);
            const float4 a1 = *reinterpret_cast<const float4*>(&shA[buf][kk][ty * 4 + 32]);
            const float4 b0 = *reinterpret_cast<const float4*>(&shB[buf][kk][tx * 4]);
            const float4 b1 = *reinterpret_cast<const float4*>(&shB[buf][kk][tx * 4 + 64]);
            const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[i][j] = __fmaf_rn(av[i], bv[j], acc[i][j]);
        }
        __syncthreads();
        buf ^= 1;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = row_base + ty * 4 + i;
        if (row < m) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = col_base + tx * 4 + j;
                if (col < n_out) y[(size_t)row * n_out + col] = acc[i][j];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = col_base + tx * 4 + 64 + j;
                if (col < n_out) y[(size_t)row * n_out + col] = acc[i][j + 4];
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = row_base + ty * 4 + 32 + i;
        if (row < m) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = col_base + tx * 4 + j;
                if (col < n_out) y[(size_t)row * n_out + col] = acc[i + 4][j];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = col_base + tx * 4 + 64 + j;
                if (col < n_out) y[(size_t)row * n_out + col] = acc[i + 4][j + 4];
            }
        }
    }
}

// Fused HC up-GEMM (rank -> 4*D) and hc_mixed_batch epilogue. Each CTA computes 64 rows x
// 4 streams x 64 d-columns; four 64-thread groups own the four HC streams and share the A tile.
// Outputs g stay in shared/registers (never written to HBM); the epilogue reduces the four
// sigmoid-weighted streams exactly like hc_mixed_batch_kernel (same FMA sequence and hval).
template <bool BF16>
__global__ __launch_bounds__(256)
void raw_gemm_up_mixed_kernel(const uint16_t* __restrict__ w, const float* __restrict__ x,
                              const float* __restrict__ normed, float* __restrict__ mixed,
                              int m, int n_in) {
    constexpr int H = 4, D = 2048;
    constexpr int BM = 64, BD = 64, BK = 8;
    __shared__ float shA[2][BK][BM + 4];
    __shared__ float shB[4][2][BK][BD + 4];
    const int tid = (int)threadIdx.x;
    const int h = tid >> 6;
    const int l = tid & 63;
    const int tx = l & 7, ty = l >> 3;
    const int row_base = (int)blockIdx.y * BM;
    const int d_base = (int)blockIdx.x * BD;
    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;
    auto load_tile = [&](int buf, int k0) {
        if (tid < BM) {
            const int row = row_base + tid;
            float v[8];
            if (row < m) {
                const float* xr = x + (size_t)row * n_in + k0;
                const float4 a = *reinterpret_cast<const float4*>(xr);
                const float4 b = *reinterpret_cast<const float4*>(xr + 4);
                v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
                v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = 0.0f;
            }
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) shA[buf][kk][tid] = v[kk];
        }
        const int col = h * D + d_base + l;
        const uint4 q = *reinterpret_cast<const uint4*>(w + (size_t)col * n_in + k0);
        const uint32_t bits[4] = {q.x, q.y, q.z, q.w};
        float bv[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint16_t lo = (uint16_t)(bits[i] & 0xffffu);
            const uint16_t hi = (uint16_t)(bits[i] >> 16);
            bv[2 * i] = BF16 ? bf16v(lo) : f16v(lo);
            bv[2 * i + 1] = BF16 ? bf16v(hi) : f16v(hi);
        }
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) shB[h][buf][kk][l] = bv[kk];
    };
    load_tile(0, 0);
    __syncthreads();
    int buf = 0;
    for (int k0 = 0; k0 < n_in; k0 += BK) {
        if (k0 + BK < n_in) load_tile(buf ^ 1, k0 + BK);
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const float4 a0 = *reinterpret_cast<const float4*>(&shA[buf][kk][ty * 4]);
            const float4 a1 = *reinterpret_cast<const float4*>(&shA[buf][kk][ty * 4 + 32]);
            const float4 b0 = *reinterpret_cast<const float4*>(&shB[h][buf][kk][tx * 4]);
            const float4 b1 = *reinterpret_cast<const float4*>(&shB[h][buf][kk][tx * 4 + 32]);
            const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[i][j] = __fmaf_rn(av[i], bv[j], acc[i][j]);
        }
        __syncthreads();
        buf ^= 1;
    }
    __syncthreads();
    float* sh_g = reinterpret_cast<float*>(&shB[0][0][0][0]);  // [H][BM][16] overlay
    for (int d0 = 0; d0 < BD; d0 += 16) {
        for (int rh = 0; rh < 2; ++rh) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int rloc = rh * 32 + ty * 4 + r;
                if (row_base + rloc >= m) continue;
                const int gr = rh * 4 + r;
                for (int ch = 0; ch < 2; ++ch) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int cloc = ch * 32 + tx * 4 + j;
                        const int dloc = cloc - d0;
                        if (dloc >= 0 && dloc < 16)
                            sh_g[(h * BM + rloc) * 16 + dloc] = acc[gr][ch * 4 + j];
                    }
                }
            }
        }
        __syncthreads();
        for (int idx = tid; idx < BM * 16; idx += 256) {
            const int rloc = idx >> 4, dloc = idx & 15;
            const int row = row_base + rloc;
            if (row >= m) continue;
            const int d = d_base + d0 + dloc;
            float sum = 0.0f;
#pragma unroll
            for (int hh = 0; hh < H; ++hh) {
                const float gv = sh_g[(hh * BM + rloc) * 16 + dloc];
                const float wgt = sigmoid_d(gv);
                const float nb = normed[(size_t)row * (H * D) + (size_t)hh * D + d];
                sum = __fmaf_rn(wgt, nb, sum);
            }
            mixed[(size_t)row * D + d] = hval(sum / (float)H);
        }
        __syncthreads();
    }
}

template <bool BF16>
__global__ __launch_bounds__(128)
void raw_gemm_scalar_kernel(const uint16_t* __restrict__ w, const float* __restrict__ x,
                     float* __restrict__ y, int m, int n_in, int n_out) {
    constexpr int BM = 32, BN = 32, BK = 32;
    __shared__ float sx[BM][BK + 1];
    __shared__ float sw[BN][BK + 1];
    const int tid = threadIdx.x;
    const int row_base = (int)blockIdx.y * BM;
    const int col_base = (int)blockIdx.x * BN;
    const int tr = tid & 15;       // 16 groups * 2 rows = 32 rows
    const int tc = tid >> 4;       // 8 groups * 4 cols = 32 cols
    float acc[2][4];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[r][c] = 0.0f;
    for (int k0 = 0; k0 < n_in; k0 += BK) {
        // x tile: 32 rows x 32 floats, coalesced row segments.
        for (int idx = tid; idx < BM * BK; idx += 128) {
            const int r = idx >> 5, kk = idx & 31;
            const int row = row_base + r;
            sx[r][kk] = (row < m) ? x[(size_t)row * n_in + k0 + kk] : 0.0f;
        }
        // w tile: 32 rows x 32 halfs (each thread copies one uint4 = 8 values).
        {
            const int wrow = tid >> 2;
            const int ksub = (tid & 3) * 8;
            const int col = col_base + wrow;
            if (col < n_out) {
                const uint4 v = *reinterpret_cast<const uint4*>(
                    w + (size_t)col * n_in + k0 + ksub);
                const uint32_t bits[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint16_t lo = (uint16_t)(bits[i] & 0xffffu);
                    const uint16_t hi = (uint16_t)(bits[i] >> 16);
                    sw[wrow][ksub + 2 * i] = BF16 ? bf16v(lo) : f16v(lo);
                    sw[wrow][ksub + 2 * i + 1] = BF16 ? bf16v(hi) : f16v(hi);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) sw[wrow][ksub + i] = 0.0f;
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            const float x0 = sx[2 * tr][kk];
            const float x1 = sx[2 * tr + 1][kk];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float wv = sw[4 * tc + j][kk];
                acc[0][j] = __fmaf_rn(x0, wv, acc[0][j]);
                acc[1][j] = __fmaf_rn(x1, wv, acc[1][j]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = row_base + 2 * tr + r;
        if (row >= m) continue;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int col = col_base + 4 * tc + c;
            if (col < n_out) y[(size_t)row * n_out + col] = acc[r][c];
        }
    }
}

template <bool BF16>
__global__ __launch_bounds__(128)
void raw_gemm_out4_kernel(const uint16_t* __restrict__ w, const float* __restrict__ x,
                          float* __restrict__ y, int m, int n_in) {
    const int row = (int)blockIdx.x;
    if (row >= m) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const uint16_t* w0 = w;
    const uint16_t* w1 = w + n_in;
    const uint16_t* w2 = w + 2 * n_in;
    const uint16_t* w3 = w + 3 * n_in;
    const float* xr = x + (size_t)row * n_in;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int k = tid; k < n_in; k += 128) {
        const float xv = xr[k];
        a0 = __fmaf_rn(BF16 ? bf16v(w0[k]) : f16v(w0[k]), xv, a0);
        a1 = __fmaf_rn(BF16 ? bf16v(w1[k]) : f16v(w1[k]), xv, a1);
        a2 = __fmaf_rn(BF16 ? bf16v(w2[k]) : f16v(w2[k]), xv, a2);
        a3 = __fmaf_rn(BF16 ? bf16v(w3[k]) : f16v(w3[k]), xv, a3);
    }
    __shared__ float red[4][4];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xffffffffu, a0, off);
        a1 += __shfl_down_sync(0xffffffffu, a1, off);
        a2 += __shfl_down_sync(0xffffffffu, a2, off);
        a3 += __shfl_down_sync(0xffffffffu, a3, off);
    }
    if (lane == 0) {
        red[warp][0] = a0; red[warp][1] = a1; red[warp][2] = a2; red[warp][3] = a3;
    }
    __syncthreads();
    if (tid < 4) {
        const int c = tid;
        float s = 0.0f;
        for (int ww = 0; ww < 4; ++ww) s += red[ww][c];
        y[(size_t)row * 4 + c] = s;
    }
}

template <bool BF16>
__global__ __launch_bounds__(128)
void matvec_raw_warp_kernel(const uint16_t* __restrict__ w, const float* __restrict__ x,
                            float* __restrict__ y, int n_out, int n_in, int epilogue,
                            float param) {
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int gwarp = blockIdx.x * nwarps + warp_in_block;
    const int total_warps = gridDim.x * nwarps;
    for (int row = gwarp; row < n_out; row += total_warps) {
        const uint16_t* wr = w + (size_t)row * n_in;
        float acc = 0.0f;
        if ((n_in & 7) == 0) {
            const int vecs = n_in >> 3;
            const uint4* wv = reinterpret_cast<const uint4*>(wr);
            for (int v = lane; v < vecs; v += 32) {
                const uint4 q = wv[v];
                const float4 xa = *reinterpret_cast<const float4*>(x + (size_t)v * 8);
                const float4 xb = *reinterpret_cast<const float4*>(x + (size_t)v * 8 + 4);
                const uint32_t bits[4] = {q.x, q.y, q.z, q.w};
                const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint16_t lo = (uint16_t)(bits[i] & 0xffffu);
                    const uint16_t hi = (uint16_t)(bits[i] >> 16);
                    const float w0 = BF16 ? bf16v(lo) : f16v(lo);
                    const float w1 = BF16 ? bf16v(hi) : f16v(hi);
                    acc = __fmaf_rn(w0, xs[2 * i], acc);
                    acc = __fmaf_rn(w1, xs[2 * i + 1], acc);
                }
            }
        } else {
            for (int i = lane; i < n_in; i += 32) {
                const float wv = BF16 ? bf16v(wr[i]) : f16v(wr[i]);
                acc = __fmaf_rn(wv, x[i], acc);
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) {
            if (epilogue == 1) y[row] = silu_d(acc / param);
            else if (epilogue == 2) y[row] = 2.0f * sigmoid_d(acc / param);
            else y[row] = acc;
        }
    }
}


template <bool BF16>
__global__ __launch_bounds__(128)
void matvec_raw_rows_kernel(const uint16_t* __restrict__ w, const float* __restrict__ x,
                            float* __restrict__ y, int m, int n_out, int n_in, int epilogue,
                            float param) {
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int gwarp = blockIdx.x * nwarps + warp_in_block;
    const int total_warps = gridDim.x * nwarps;
    const bool vec = ((n_in & 7) == 0);
    const int vecs = n_in >> 3;
    for (int row = gwarp; row < n_out; row += total_warps) {
        const uint16_t* wr = w + (size_t)row * n_in;
        float acc[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
        if (vec) {
            const uint4* wv = reinterpret_cast<const uint4*>(wr);
            for (int v = lane; v < vecs; v += 32) {
                const uint4 q = wv[v];
                const uint32_t bits[4] = {q.x, q.y, q.z, q.w};
                float wf[8];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint16_t lo = (uint16_t)(bits[i] & 0xffffu);
                    const uint16_t hi = (uint16_t)(bits[i] >> 16);
                    wf[2 * i] = BF16 ? bf16v(lo) : f16v(lo);
                    wf[2 * i + 1] = BF16 ? bf16v(hi) : f16v(hi);
                }
                for (int r = 0; r < m; ++r) {
                    const float* xr = x + (size_t)r * n_in + (size_t)v * 8;
                    const float4 xa = *reinterpret_cast<const float4*>(xr);
                    const float4 xb = *reinterpret_cast<const float4*>(xr + 4);
                    const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[r] = __fmaf_rn(wf[i], xs[i], acc[r]);
                }
            }
        } else {
            for (int i = lane; i < n_in; i += 32) {
                const float wv = BF16 ? bf16v(wr[i]) : f16v(wr[i]);
                for (int r = 0; r < m; ++r)
                    acc[r] = __fmaf_rn(wv, x[(size_t)r * n_in + i], acc[r]);
            }
        }
        for (int r = 0; r < m; ++r) {
            float a = acc[r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
            if (lane == 0) {
                float o;
                if (epilogue == 1) o = silu_d(a / param);
                else if (epilogue == 2) o = 2.0f * sigmoid_d(a / param);
                else o = a;
                y[(size_t)r * n_out + row] = o;
            }
        }
    }
}

__global__ void expand_streams_batch_kernel(const float* __restrict__ emb,
                                            float* __restrict__ streams, int total, int H, int D) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int per_tok = H * D;
    const int m = i / per_tok;
    const int rem = i - m * per_tok;
    streams[i] = emb[(size_t)m * D + (rem % D)];
}

__global__ void hc_mixed_batch_kernel(const float* __restrict__ normed, const float* __restrict__ g,
                                      float* __restrict__ mixed, int m, int H, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = m * D;
    if (idx >= total) return;
    const int tok = idx / D;
    const int d = idx - tok * D;
    float sum = 0.0f;
    const float* nb = normed + (size_t)tok * H * D + d;
    const float* gb = g + (size_t)tok * H * D + d;
    for (int h = 0; h < H; ++h) {
        const float w = sigmoid_d(gb[(size_t)h * D]);
        sum = __fmaf_rn(w, nb[(size_t)h * D], sum);
    }
    mixed[idx] = hval(sum / (float)H);
}

__global__ void hc_post_batch_kernel(const float* __restrict__ dinj, float* __restrict__ post,
                                     int m, int H) {
    const int tok = blockIdx.x;
    const int h = threadIdx.x;
    if (tok >= m || h >= H) return;
    post[tok * H + h] = 2.0f * sigmoid_d(dinj[tok * H + h] / (float)H);
}

__global__ void apply_streams_batch_kernel(float* __restrict__ streams,
                                           const float* __restrict__ post,
                                           const float* __restrict__ y, int total, int H, int D) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int per_tok = H * D;
    const int m = i / per_tok;
    const int rem = i - m * per_tok;
    const int h = rem / D;
    const int d = rem - h * D;
    streams[i] = __fmaf_rn(post[m * H + h], y[(size_t)m * D + d], streams[i]);
}

__global__ __launch_bounds__(256)
void apply_streams_batch_fast_kernel(float* __restrict__ streams, const float* __restrict__ post,
                                     const float* __restrict__ y, int H, int D) {
    const int tok = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const float* yr = y + (size_t)tok * D;
    float* sr = streams + (size_t)tok * H * D;
    const float* pr = post + (size_t)tok * H;
    for (int d = tid * 4; d < D; d += 256 * 4) {
        const float4 yv = *reinterpret_cast<const float4*>(yr + d);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float p = pr[h];
            float* sp = sr + (size_t)h * D + d;
            const float4 sv = *reinterpret_cast<const float4*>(sp);
            *reinterpret_cast<float4*>(sp) = make_float4(
                __fmaf_rn(p, yv.x, sv.x), __fmaf_rn(p, yv.y, sv.y),
                __fmaf_rn(p, yv.z, sv.z), __fmaf_rn(p, yv.w, sv.w));
        }
    }
}

// Fused HC RMSNorm (4 streams x 2048) + inject projection [8192 -> 4] for one token per block.
// Keeps x in shared memory; normed is written once, and inject uses the exact raw_gemm_out4
// per-thread k-order, warp reduction, and 4-warp sum so outputs are bit-identical.
__global__ __launch_bounds__(256)
void hc_rmsnorm_inject_kernel(const float* __restrict__ streams,
                              const uint16_t* __restrict__ wnorm, int wn_bf16,
                              const uint16_t* __restrict__ winj, int wi_bf16,
                              float* __restrict__ normed, float* __restrict__ dinj,
                              int m, float eps) {
    constexpr int H = 4, D = 2048, HD = H * D;
    const int tok = (int)blockIdx.x;
    if (tok >= m) return;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float sx[HD];
    __shared__ float red[8][H];
    __shared__ float sh_rmf[H];
    __shared__ float injred[4][4];
    const float* xr = streams + (size_t)tok * HD;
    for (int i = tid * 4; i < HD; i += 256 * 4) {
        const float4 v = *reinterpret_cast<const float4*>(xr + i);
        *reinterpret_cast<float4*>(&sx[i]) = v;
    }
    __syncthreads();
    float ss[H];
#pragma unroll
    for (int h = 0; h < H; ++h) ss[h] = 0.0f;
    for (int d = tid; d < D; d += 256) {
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const float xv = sx[h * D + d];
            ss[h] = fmaf(xv, xv, ss[h]);
        }
    }
#pragma unroll
    for (int h = 0; h < H; ++h) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            ss[h] += __shfl_down_sync(0xffffffffu, ss[h], off);
    }
    if (lane == 0) {
#pragma unroll
        for (int h = 0; h < H; ++h) red[warp][h] = ss[h];
    }
    __syncthreads();
    if (tid == 0) {
#pragma unroll
        for (int h = 0; h < H; ++h) {
            float s = 0.0f;
            for (int w = 0; w < 8; ++w) s += red[w][h];
            sh_rmf[h] = rsqrt_mean(s, (float)D, eps);
        }
    }
    __syncthreads();
    float* nr = normed + (size_t)tok * HD;
    for (int d = tid; d < D; d += 256) {
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const int k = h * D + d;
            const float wv = (wn_bf16 ? bf16v(wnorm[k]) : f16v(wnorm[k])) + 1.0f;
            const float v = (sx[k] * sh_rmf[h]) * wv;
            nr[k] = v;
        }
    }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (tid < 128) {
        const uint16_t* w0 = winj;
        const uint16_t* w1 = winj + HD;
        const uint16_t* w2 = winj + 2 * HD;
        const uint16_t* w3 = winj + 3 * HD;
        for (int j = 0; j < 64; ++j) {
            const int k = tid + 128 * j;
            const int h = k >> 11;
            const float wv = (wn_bf16 ? bf16v(wnorm[k]) : f16v(wnorm[k])) + 1.0f;
            const float xv = (sx[k] * sh_rmf[h]) * wv;
            a0 = __fmaf_rn(wi_bf16 ? bf16v(w0[k]) : f16v(w0[k]), xv, a0);
            a1 = __fmaf_rn(wi_bf16 ? bf16v(w1[k]) : f16v(w1[k]), xv, a1);
            a2 = __fmaf_rn(wi_bf16 ? bf16v(w2[k]) : f16v(w2[k]), xv, a2);
            a3 = __fmaf_rn(wi_bf16 ? bf16v(w3[k]) : f16v(w3[k]), xv, a3);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a0 += __shfl_down_sync(0xffffffffu, a0, off);
            a1 += __shfl_down_sync(0xffffffffu, a1, off);
            a2 += __shfl_down_sync(0xffffffffu, a2, off);
            a3 += __shfl_down_sync(0xffffffffu, a3, off);
        }
        if (lane == 0) {
            injred[warp][0] = a0; injred[warp][1] = a1;
            injred[warp][2] = a2; injred[warp][3] = a3;
        }
    }
    __syncthreads();
    if (tid < 4) {
        float s = 0.0f;
        for (int w = 0; w < 4; ++w) s += injred[w][tid];
        dinj[(size_t)tok * 4 + tid] = s;
    }
}

template <bool A_F32>
__global__ void gdn_beta_g_batch_kernel(const float* __restrict__ b, const float* __restrict__ a,
                                        const uint16_t* __restrict__ dt_bias,
                                        const uint16_t* __restrict__ a_log,
                                        const float* __restrict__ a_neg,
                                        float* __restrict__ beta, float* __restrict__ g, int m,
                                        int nv) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m * nv) return;
    const int h = i % nv;
    const float sigv = 1.0f / (1.0f + expf(-b[i]));
    beta[i] = bf16v(bf16b(sigv));
    const float x = a[i] + bf16v(dt_bias[h]);
    const float sp = x > 20.0f ? x : log1pf(expf(x));
    if constexpr (A_F32) g[i] = sp * a_neg[h];
    else g[i] = -sp * expf(bf16v(a_log[h]));
}

__global__ __launch_bounds__(256)
void gdn_conv_chunk_kernel(const float* __restrict__ qkv, const uint16_t* __restrict__ conv_w,
                           uint16_t* __restrict__ state, float* __restrict__ conv_out, int m,
                           int channels, int K) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    uint16_t* st = state + (size_t)c * K;
    uint16_t s0 = st[0], s1 = st[1], s2 = st[2], s3 = st[3];
    const uint16_t w0 = conv_w[(size_t)c * 4 + 0];
    const uint16_t w1 = conv_w[(size_t)c * 4 + 1];
    const uint16_t w2 = conv_w[(size_t)c * 4 + 2];
    const uint16_t w3 = conv_w[(size_t)c * 4 + 3];
    for (int t = 0; t < m; ++t) {
        const float q = qkv[(size_t)t * channels + c];
        float win[4];
        win[0] = bf16v(s1);
        win[1] = bf16v(s2);
        win[2] = bf16v(s3);
        win[3] = q;
        uint16_t o1 = s1, o2 = s2, o3 = s3;
        float acc = 0.0f;
        acc = __fmaf_rn(bf16v(w0), win[0], acc);
        acc = __fmaf_rn(bf16v(w1), win[1], acc);
        acc = __fmaf_rn(bf16v(w2), win[2], acc);
        acc = __fmaf_rn(bf16v(w3), win[3], acc);
        acc *= sigmoid_d(acc);
        conv_out[(size_t)t * channels + c] = bf16v(bf16b(acc));
        s0 = o1; s1 = o2; s2 = o3; s3 = bf16b(q);
    }
    st[0] = s0; st[1] = s1; st[2] = s2; st[3] = s3;
}

__global__ __launch_bounds__(256)
void gdn_conv_chunk_bf16_kernel(const float* __restrict__ qkv, const uint16_t* __restrict__ conv_w,
                                uint16_t* __restrict__ state, uint16_t* __restrict__ conv_out,
                                int m, int channels, int K) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    uint16_t* st = state + (size_t)c * K;
    uint16_t s0 = st[0], s1 = st[1], s2 = st[2], s3 = st[3];
    const uint16_t w0 = conv_w[(size_t)c * 4 + 0];
    const uint16_t w1 = conv_w[(size_t)c * 4 + 1];
    const uint16_t w2 = conv_w[(size_t)c * 4 + 2];
    const uint16_t w3 = conv_w[(size_t)c * 4 + 3];
    for (int t = 0; t < m; ++t) {
        const float q = qkv[(size_t)t * channels + c];
        float win[4];
        win[0] = bf16v(s1);
        win[1] = bf16v(s2);
        win[2] = bf16v(s3);
        win[3] = q;
        uint16_t o1 = s1, o2 = s2, o3 = s3;
        float acc = 0.0f;
        acc = __fmaf_rn(bf16v(w0), win[0], acc);
        acc = __fmaf_rn(bf16v(w1), win[1], acc);
        acc = __fmaf_rn(bf16v(w2), win[2], acc);
        acc = __fmaf_rn(bf16v(w3), win[3], acc);
        acc *= sigmoid_d(acc);
        conv_out[(size_t)t * channels + c] = bf16b(acc);
        s0 = o1; s1 = o2; s2 = o3; s3 = bf16b(q);
    }
    st[0] = s0; st[1] = s1; st[2] = s2; st[3] = s3;
}

// Token-tiled GDN depthwise causal conv (K=4). The scalar-per-channel kernel serializes all m
// tokens in one thread (32 blocks total, low occupancy, ~half of HBM bandwidth). Convolution
// needs only the previous 3 raw qkv inputs, so segments of 64 tokens are independent: the
// steady-state window comes from qkv[t-3..t-1], and only segment 0 reads the carried state.
// Persistent state is the last four raw qkv inputs (bf16-rounded), written once by the segment
// that finishes the chunk. Per-element FMA/conversion order is unchanged (bit-exact).
__global__ __launch_bounds__(256)
void gdn_conv_chunk_parallel_kernel(const float* __restrict__ qkv,
                                    const uint16_t* __restrict__ conv_w,
                                    uint16_t* __restrict__ state, float* __restrict__ conv_out,
                                    int m, int channels, int K) {
    constexpr int T = 64;
    const int c = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (c >= channels) return;
    const int t0 = (int)blockIdx.y * T;
    if (t0 >= m) return;
    const int t1 = min(m, t0 + T);
    uint16_t* st = state + (size_t)c * K;
    uint16_t w1, w2, w3;
    if (t0 == 0) {
        w1 = st[1];
        w2 = st[2];
        w3 = st[3];
    } else {
        w1 = bf16b(qkv[(size_t)(t0 - 3) * channels + c]);
        w2 = bf16b(qkv[(size_t)(t0 - 2) * channels + c]);
        w3 = bf16b(qkv[(size_t)(t0 - 1) * channels + c]);
    }
    const float fw0 = bf16v(conv_w[(size_t)c * 4 + 0]);
    const float fw1 = bf16v(conv_w[(size_t)c * 4 + 1]);
    const float fw2 = bf16v(conv_w[(size_t)c * 4 + 2]);
    const float fw3 = bf16v(conv_w[(size_t)c * 4 + 3]);
    for (int t = t0; t < t1; ++t) {
        const float q = qkv[(size_t)t * channels + c];
        float acc = 0.0f;
        acc = __fmaf_rn(fw0, bf16v(w1), acc);
        acc = __fmaf_rn(fw1, bf16v(w2), acc);
        acc = __fmaf_rn(fw2, bf16v(w3), acc);
        acc = __fmaf_rn(fw3, q, acc);
        acc *= sigmoid_d(acc);
        conv_out[(size_t)t * channels + c] = bf16v(bf16b(acc));
        w1 = w2;
        w2 = w3;
        w3 = bf16b(q);
    }
    if (t1 == m) {
        // m >= 4 guaranteed by the dispatcher: four shifts replace the whole initial state.
        for (int k = 0; k < 4; ++k)
            st[k] = bf16b(qkv[(size_t)(m - 4 + k) * channels + c]);
    }
}

// Packed-column GDN chunk recurrence: 64 threads/block, each owns 2 adjacent v columns stored as a
// packed half2 uint32 word. Shared state is [kd][64] uint32 (conflict-free consecutive words per
// warp), unrolled 4x for independent accumulator chains. math order per cell preserved exactly.
__global__ __launch_bounds__(64)
void gdn_recurrence_chunk_v2_kernel(const float* __restrict__ conv_out,
                                    const float* __restrict__ g, const float* __restrict__ beta,
                                    uint16_t* __restrict__ state, float* __restrict__ core_out,
                                    int m, int nk, int nv, int kd, int vd, int interleaved) {
    if (kd != 128 || vd != 128) return;
    const int vh = blockIdx.x;
    const int tid = threadIdx.x;  // 0..63 -> v pair (2*tid, 2*tid+1)
    const int group = nv / nk;
    const int kh = interleaved ? (vh % nk) : (vh / group);
    const int kdim = nk * 128;
    const int channels = 2 * kdim + nv * 128;
    const int zn = nv * 128;
    __shared__ uint32_t sh_st[128 * 64];
    __shared__ float sh_q[128], sh_k[128];
    __shared__ float sh_rq[4], sh_rk[4], sh_inv[2];
    const int v0 = 2 * tid;
    const int sw = tid;  // word column 0..63
    uint16_t* stg = state + (size_t)vh * 128 * 128;
    // Load global state [k][v] into packed shared [k][64 words].
    for (int kk = 0; kk < 128; kk += 2) {
        const uint32_t a = *reinterpret_cast<const uint32_t*>(stg + (size_t)kk * 128 + v0);
        const uint32_t b = *reinterpret_cast<const uint32_t*>(stg + (size_t)(kk + 1) * 128 + v0);
        sh_st[kk * 64 + sw] = a;
        sh_st[(kk + 1) * 64 + sw] = b;
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    for (int t = 0; t < m; ++t) {
        const float* cbase = conv_out + (size_t)t * channels;
        const float* qsrc = cbase + (size_t)kh * 128;
        const float* ksrc = cbase + kdim + (size_t)kh * 128;
        const float q0 = qsrc[tid], q1 = qsrc[tid + 64];
        const float k0 = ksrc[tid], k1 = ksrc[tid + 64];
        float sq0 = q0 * q0, sq1 = q1 * q1;
        float sk0 = k0 * k0, sk1 = k1 * k1;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq0 += __shfl_down_sync(0xffffffffu, sq0, off);
            sq1 += __shfl_down_sync(0xffffffffu, sq1, off);
            sk0 += __shfl_down_sync(0xffffffffu, sk0, off);
            sk1 += __shfl_down_sync(0xffffffffu, sk1, off);
        }
        if (lane == 0) {
            sh_rq[warp] = sq0;
            sh_rq[2 + warp] = sq1;
            sh_rk[warp] = sk0;
            sh_rk[2 + warp] = sk1;
        }
        __syncthreads();
        if (tid == 0) {
            float tq = 0.0f, tk = 0.0f;
            for (int w = 0; w < 4; ++w) { tq += sh_rq[w]; tk += sh_rk[w]; }
            sh_inv[0] = 1.0f / sqrtf(tq + 1e-6f);
            sh_inv[1] = 1.0f / sqrtf(tk + 1e-6f);
        }
        __syncthreads();
        sh_q[tid] = q0 * sh_inv[0];
        sh_q[tid + 64] = q1 * sh_inv[0];
        sh_k[tid] = k0 * sh_inv[1];
        sh_k[tid + 64] = k1 * sh_inv[1];
        __syncthreads();
        const float gh = expf(g[(size_t)t * nv + vh]);
        const float bh = beta[(size_t)t * nv + vh];
        const float* vsrc = cbase + 2 * kdim + (size_t)vh * 128 + v0;
        const float vv0 = vsrc[0], vv1 = vsrc[1];
        float dot0 = 0.0f, dot1 = 0.0f;
#pragma unroll 4
        for (int kk = 0; kk < 128; kk += 4) {
            const float kk0 = sh_k[kk], kk1 = sh_k[kk + 1], kk2 = sh_k[kk + 2], kk3 = sh_k[kk + 3];
            const uint32_t w0 = sh_st[(kk + 0) * 64 + sw], w1 = sh_st[(kk + 1) * 64 + sw];
            const uint32_t w2 = sh_st[(kk + 2) * 64 + sw], w3 = sh_st[(kk + 3) * 64 + sw];
            dot0 = __fmaf_rn(kk0, f16v((uint16_t)(w0 & 0xffffu)), dot0);
            dot0 = __fmaf_rn(kk1, f16v((uint16_t)(w1 & 0xffffu)), dot0);
            dot0 = __fmaf_rn(kk2, f16v((uint16_t)(w2 & 0xffffu)), dot0);
            dot0 = __fmaf_rn(kk3, f16v((uint16_t)(w3 & 0xffffu)), dot0);
            dot1 = __fmaf_rn(kk0, f16v((uint16_t)(w0 >> 16)), dot1);
            dot1 = __fmaf_rn(kk1, f16v((uint16_t)(w1 >> 16)), dot1);
            dot1 = __fmaf_rn(kk2, f16v((uint16_t)(w2 >> 16)), dot1);
            dot1 = __fmaf_rn(kk3, f16v((uint16_t)(w3 >> 16)), dot1);
        }
        const float ve0 = vv0 - dot0 * gh;
        const float ve1 = vv1 - dot1 * gh;
        float ov0 = 0.0f, ov1 = 0.0f;
#pragma unroll 4
        for (int kk = 0; kk < 128; kk += 4) {
            const float kk0 = sh_k[kk], kk1 = sh_k[kk + 1], kk2 = sh_k[kk + 2], kk3 = sh_k[kk + 3];
            const float qq0 = sh_q[kk], qq1 = sh_q[kk + 1], qq2 = sh_q[kk + 2], qq3 = sh_q[kk + 3];
            uint32_t w[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) w[j] = sh_st[(kk + j) * 64 + sw];
            float ns0[4], ns1[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float kv = j == 0 ? kk0 : (j == 1 ? kk1 : (j == 2 ? kk2 : kk3));
                const float old0 = f16v((uint16_t)(w[j] & 0xffffu));
                const float old1 = f16v((uint16_t)(w[j] >> 16));
                ns0[j] = __fmaf_rn(old0, gh, (kv * ve0) * bh);
                ns1[j] = __fmaf_rn(old1, gh, (kv * ve1) * bh);
                sh_st[(kk + j) * 64 + sw] = (uint32_t)f16b(ns0[j]) | ((uint32_t)f16b(ns1[j]) << 16);
            }
            ov0 = __fmaf_rn(qq0, ns0[0], ov0);
            ov0 = __fmaf_rn(qq1, ns0[1], ov0);
            ov0 = __fmaf_rn(qq2, ns0[2], ov0);
            ov0 = __fmaf_rn(qq3, ns0[3], ov0);
            ov1 = __fmaf_rn(qq0, ns1[0], ov1);
            ov1 = __fmaf_rn(qq1, ns1[1], ov1);
            ov1 = __fmaf_rn(qq2, ns1[2], ov1);
            ov1 = __fmaf_rn(qq3, ns1[3], ov1);
        }
        const float scale = 1.0f / sqrtf(128.0f);
        const float o0 = ov0 * scale;
        const float o1 = ov1 * scale;
        float* dst = core_out + (size_t)t * zn + (size_t)vh * 128 + v0;
        dst[0] = bf16v((uint16_t)(__float_as_uint(o0) >> 16));
        dst[1] = bf16v((uint16_t)(__float_as_uint(o1) >> 16));
        __syncthreads();
    }
    // Write back state transposed to global [k][v] layout.
    for (int kk = 0; kk < 128; kk += 2) {
        const uint32_t a = sh_st[kk * 64 + sw];
        const uint32_t b = sh_st[(kk + 1) * 64 + sw];
        *reinterpret_cast<uint32_t*>(stg + (size_t)kk * 128 + v0) = a;
        *reinterpret_cast<uint32_t*>(stg + (size_t)(kk + 1) * 128 + v0) = b;
    }
}

// Q/K normalization for GDN, one 64-thread block per (token, key head), matching the exact
// 2-warp tree + 4-chunk sum order of the v2 recurrence kernel. Operates in-place on conv_out.
__global__ __launch_bounds__(64)
void gdn_norm_qk_kernel(float* __restrict__ conv_out, int m, int nk, int nv, int kd) {
    const int t = blockIdx.x, kh = blockIdx.y;
    if (t >= m) return;
    const int tid = threadIdx.x;  // 0..63
    const int kdim = nk * kd;
    const int channels = 2 * kdim + nv * kd;
    const size_t base = (size_t)t * channels + (size_t)kh * kd;
    const size_t kbase = base + (size_t)kdim;
    const float q0 = conv_out[base + tid];
    const float q1 = conv_out[base + tid + 64];
    const float k0 = conv_out[kbase + tid];
    const float k1 = conv_out[kbase + tid + 64];
    float sq0 = q0 * q0, sq1 = q1 * q1, sk0 = k0 * k0, sk1 = k1 * k1;
    const int warp = tid >> 5, lane = tid & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq0 += __shfl_down_sync(0xffffffffu, sq0, off);
        sq1 += __shfl_down_sync(0xffffffffu, sq1, off);
        sk0 += __shfl_down_sync(0xffffffffu, sk0, off);
        sk1 += __shfl_down_sync(0xffffffffu, sk1, off);
    }
    __shared__ float sh_rq[4], sh_rk[4], sh_inv[2];
    if (lane == 0) {
        sh_rq[warp] = sq0;
        sh_rq[2 + warp] = sq1;
        sh_rk[warp] = sk0;
        sh_rk[2 + warp] = sk1;
    }
    __syncthreads();
    if (tid == 0) {
        float tq = 0.0f, tk = 0.0f;
        for (int w = 0; w < 4; ++w) { tq += sh_rq[w]; tk += sh_rk[w]; }
        sh_inv[0] = 1.0f / sqrtf(tq + 1e-6f);
        sh_inv[1] = 1.0f / sqrtf(tk + 1e-6f);
    }
    __syncthreads();
    conv_out[base + tid] = q0 * sh_inv[0];
    conv_out[base + tid + 64] = q1 * sh_inv[0];
    conv_out[kbase + tid] = k0 * sh_inv[1];
    conv_out[kbase + tid + 64] = k1 * sh_inv[1];
}

// Q/K inverse-RMS extraction from packed BF16 conv output, matching gdn_norm_qk_kernel's
// 2-warp tree + 4-chunk sum order exactly. WY applies the scale while loading Q/K.
__global__ __launch_bounds__(64)
void gdn_norm_qk_inv_bf16_kernel(const uint16_t* __restrict__ conv_out,
                                 float* __restrict__ qinv, float* __restrict__ kinv, int m,
                                 int nk, int nv, int kd) {
    const int t = blockIdx.x, kh = blockIdx.y;
    if (t >= m) return;
    const int tid = threadIdx.x;
    const int kdim = nk * kd;
    const int channels = 2 * kdim + nv * kd;
    const size_t base = (size_t)t * channels + (size_t)kh * kd;
    const size_t kbase = base + (size_t)kdim;
    const float q0 = bf16v(conv_out[base + tid]);
    const float q1 = bf16v(conv_out[base + tid + 64]);
    const float k0 = bf16v(conv_out[kbase + tid]);
    const float k1 = bf16v(conv_out[kbase + tid + 64]);
    float sq0 = q0 * q0, sq1 = q1 * q1, sk0 = k0 * k0, sk1 = k1 * k1;
    const int warp = tid >> 5, lane = tid & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq0 += __shfl_down_sync(0xffffffffu, sq0, off);
        sq1 += __shfl_down_sync(0xffffffffu, sq1, off);
        sk0 += __shfl_down_sync(0xffffffffu, sk0, off);
        sk1 += __shfl_down_sync(0xffffffffu, sk1, off);
    }
    __shared__ float sh_rq[4], sh_rk[4];
    if (lane == 0) {
        sh_rq[warp] = sq0;
        sh_rq[2 + warp] = sq1;
        sh_rk[warp] = sk0;
        sh_rk[2 + warp] = sk1;
    }
    __syncthreads();
    if (tid == 0) {
        float tq = 0.0f, tk = 0.0f;
        for (int w = 0; w < 4; ++w) { tq += sh_rq[w]; tk += sh_rk[w]; }
        const int idx = t * nk + kh;
        qinv[idx] = 1.0f / sqrtf(tq + 1e-6f);
        kinv[idx] = 1.0f / sqrtf(tk + 1e-6f);
    }
}

// Bit-exact fp16-state variant: each thread stores its 128 K states as 64 packed half2 words
// (exact fp16 values) and converts to float on the fly in the same FMA order as v3, avoiding the
// register spills of the 128-float state array.
__device__ __forceinline__ float2 gdn_h2_bits_to_f2(uint32_t b) {
    union { uint32_t u; __half2 h; } v;
    v.u = b;
    return __half22float2(v.h);
}
__device__ __forceinline__ uint32_t gdn_f2_to_h2_bits(float a, float b) {
    union { uint32_t u; __half2 h; } v;
    v.h = __floats2half2_rn(a, b);
    return v.u;
}

__global__ __launch_bounds__(128, 2)
void gdn_recurrence_chunk_v4_kernel(const float* __restrict__ conv_out,
                                    const float* __restrict__ g, const float* __restrict__ beta,
                                    uint16_t* __restrict__ state, float* __restrict__ core_out,
                                    int m, int nk, int nv, int kd, int vd, int interleaved) {
    const int vh = blockIdx.x;
    const int tid = threadIdx.x;
    const int group = nv / nk;
    const int kh = interleaved ? (vh % nk) : (vh / group);
    const int kdim = nk * kd;
    const int channels = 2 * kdim + nv * vd;
    const int zn = nv * vd;
    __shared__ alignas(16) float sh_q[8][128];
    __shared__ alignas(16) float sh_k[8][128];
    __shared__ alignas(16) float sh_v[8][128];
    __shared__ float sh_gh[8], sh_b[8];
    uint16_t* stg = state + (size_t)vh * 128 * 128;
    uint32_t st[64];
#pragma unroll
    for (int p = 0; p < 64; ++p) {
        const uint32_t lo = stg[(size_t)(2 * p) * 128 + tid];
        const uint32_t hi = stg[(size_t)(2 * p + 1) * 128 + tid];
        st[p] = lo | (hi << 16);
    }
    const float scale = 1.0f / sqrtf(128.0f);
    for (int t0 = 0; t0 < m; t0 += 8) {
        const int nt = min(8, m - t0);
        for (int t = 0; t < nt; ++t) {
            const int tg = t0 + t;
            const float* cbase = conv_out + (size_t)tg * channels;
            sh_q[t][tid] = cbase[(size_t)kh * 128 + tid];
            sh_k[t][tid] = cbase[(size_t)kdim + (size_t)kh * 128 + tid];
            sh_v[t][tid] = cbase[(size_t)2 * kdim + (size_t)vh * 128 + tid];
        }
        if (tid < nt) {
            sh_gh[tid] = expf(g[(size_t)(t0 + tid) * nv + vh]);
            sh_b[tid] = beta[(size_t)(t0 + tid) * nv + vh];
        }
        __syncthreads();
        for (int t = 0; t < nt; ++t) {
            const int tg = t0 + t;
            const float gh = sh_gh[t];
            const float bh = sh_b[t];
            const float v_val = sh_v[t][tid];
            const float* kp = sh_k[t];
            const float* qp = sh_q[t];
            float dot = 0.0f;
#pragma unroll
            for (int k = 0; k < 128; k += 4) {
                const float4 kv = *reinterpret_cast<const float4*>(kp + k);
                const uint32_t b0 = st[(k >> 1)];
                const uint32_t b1 = st[(k >> 1) + 1];
                const float2 s0 = gdn_h2_bits_to_f2(b0);
                const float2 s1 = gdn_h2_bits_to_f2(b1);
                dot = __fmaf_rn(kv.x, s0.x, dot);
                dot = __fmaf_rn(kv.y, s0.y, dot);
                dot = __fmaf_rn(kv.z, s1.x, dot);
                dot = __fmaf_rn(kv.w, s1.y, dot);
            }
            const float veff = v_val - dot * gh;
            float y = 0.0f;
#pragma unroll
            for (int k = 0; k < 128; k += 4) {
                const float4 kv = *reinterpret_cast<const float4*>(kp + k);
                const float4 qv = *reinterpret_cast<const float4*>(qp + k);
                const uint32_t b0 = st[(k >> 1)];
                const uint32_t b1 = st[(k >> 1) + 1];
                const float2 s0 = gdn_h2_bits_to_f2(b0);
                const float2 s1 = gdn_h2_bits_to_f2(b1);
                const float n0 = __fmaf_rn(s0.x, gh, (kv.x * veff) * bh);
                const float n1 = __fmaf_rn(s0.y, gh, (kv.y * veff) * bh);
                const float n2 = __fmaf_rn(s1.x, gh, (kv.z * veff) * bh);
                const float n3 = __fmaf_rn(s1.y, gh, (kv.w * veff) * bh);
                y = __fmaf_rn(qv.x, n0, y);
                y = __fmaf_rn(qv.y, n1, y);
                y = __fmaf_rn(qv.z, n2, y);
                y = __fmaf_rn(qv.w, n3, y);
                st[(k >> 1)] = gdn_f2_to_h2_bits(n0, n1);
                st[(k >> 1) + 1] = gdn_f2_to_h2_bits(n2, n3);
            }
            const float o = y * scale;
            core_out[(size_t)tg * zn + (size_t)vh * 128 + tid] =
                bf16v((uint16_t)(__float_as_uint(o) >> 16));
        }
        __syncthreads();
    }
#pragma unroll
    for (int p = 0; p < 64; ++p) {
        stg[(size_t)(2 * p) * 128 + tid] = (uint16_t)(st[p] & 0xffffu);
        stg[(size_t)(2 * p + 1) * 128 + tid] = (uint16_t)(st[p] >> 16);
    }
}

// Register-resident GDN recurrence: one 128-thread block per value head (4 warps x 32 value
// columns), each thread keeps s[0..127] (exact fp16 values held as float) in registers.
// conv_out q/k must already be normalized by gdn_norm_qk_kernel. State is rounded to fp16 after
// every token, while the output uses the unrounded update value, then bf16-truncated to match v2.
__global__ __launch_bounds__(128)
void gdn_recurrence_chunk_v3_kernel(const float* __restrict__ conv_out,
                                    const float* __restrict__ g, const float* __restrict__ beta,
                                    uint16_t* __restrict__ state, float* __restrict__ core_out,
                                    int m, int nk, int nv, int kd, int vd, int interleaved) {
    const int vh = blockIdx.x;
    const int tid = threadIdx.x;      // 0..127: value column
    const int group = nv / nk;
    const int kh = interleaved ? (vh % nk) : (vh / group);
    const int kdim = nk * kd;
    const int channels = 2 * kdim + nv * vd;
    const int zn = nv * vd;
    __shared__ alignas(16) float sh_q[8][128];
    __shared__ alignas(16) float sh_k[8][128];
    __shared__ alignas(16) float sh_v[8][128];
    __shared__ float sh_gh[8], sh_b[8];
    uint16_t* stg = state + (size_t)vh * 128 * 128;
    float s[128];
#pragma unroll
    for (int k = 0; k < 128; ++k) s[k] = f16v(stg[(size_t)k * 128 + tid]);
    const float scale = 1.0f / sqrtf(128.0f);
    for (int t0 = 0; t0 < m; t0 += 8) {
        const int nt = min(8, m - t0);
        for (int t = 0; t < nt; ++t) {
            const int tg = t0 + t;
            const float* cbase = conv_out + (size_t)tg * channels;
            sh_q[t][tid] = cbase[(size_t)kh * 128 + tid];
            sh_k[t][tid] = cbase[(size_t)kdim + (size_t)kh * 128 + tid];
            sh_v[t][tid] = cbase[(size_t)2 * kdim + (size_t)vh * 128 + tid];
        }
        if (tid < nt) {
            sh_gh[tid] = expf(g[(size_t)(t0 + tid) * nv + vh]);
            sh_b[tid] = beta[(size_t)(t0 + tid) * nv + vh];
        }
        __syncthreads();
        for (int t = 0; t < nt; ++t) {
            const int tg = t0 + t;
            const float gh = sh_gh[t];
            const float bh = sh_b[t];
            const float v_val = sh_v[t][tid];
            const float* kp = sh_k[t];
            const float* qp = sh_q[t];
            float dot = 0.0f;
#pragma unroll
            for (int k = 0; k < 128; k += 4) {
                const float4 kv = *reinterpret_cast<const float4*>(kp + k);
                dot = __fmaf_rn(kv.x, s[k], dot);
                dot = __fmaf_rn(kv.y, s[k + 1], dot);
                dot = __fmaf_rn(kv.z, s[k + 2], dot);
                dot = __fmaf_rn(kv.w, s[k + 3], dot);
            }
            const float veff = v_val - dot * gh;
            float y = 0.0f;
#pragma unroll
            for (int k = 0; k < 128; k += 4) {
                const float4 kv = *reinterpret_cast<const float4*>(kp + k);
                const float4 qv = *reinterpret_cast<const float4*>(qp + k);
                const float n0 = __fmaf_rn(s[k], gh, (kv.x * veff) * bh);
                const float n1 = __fmaf_rn(s[k + 1], gh, (kv.y * veff) * bh);
                const float n2 = __fmaf_rn(s[k + 2], gh, (kv.z * veff) * bh);
                const float n3 = __fmaf_rn(s[k + 3], gh, (kv.w * veff) * bh);
                y = __fmaf_rn(qv.x, n0, y);
                y = __fmaf_rn(qv.y, n1, y);
                y = __fmaf_rn(qv.z, n2, y);
                y = __fmaf_rn(qv.w, n3, y);
                const __half2 h01 = __floats2half2_rn(n0, n1);
                const __half2 h23 = __floats2half2_rn(n2, n3);
                const float2 f01 = __half22float2(h01);
                const float2 f23 = __half22float2(h23);
                s[k] = f01.x; s[k + 1] = f01.y; s[k + 2] = f23.x; s[k + 3] = f23.y;
            }
            const float o = y * scale;
            core_out[(size_t)tg * zn + (size_t)vh * 128 + tid] =
                bf16v((uint16_t)(__float_as_uint(o) >> 16));
        }
        __syncthreads();
    }
#pragma unroll
    for (int k = 0; k < 128; ++k) stg[(size_t)k * 128 + tid] = f16b(s[k]);
}

__global__ __launch_bounds__(128)
void gdn_recurrence_chunk_kernel(const float* __restrict__ conv_out, const float* __restrict__ g,
                                 const float* __restrict__ beta, uint16_t* __restrict__ state,
                                 float* __restrict__ core_out, int m, int nk, int nv, int kd,
                                 int vd, int interleaved) {
    const int vh = blockIdx.x;
    const int tid = threadIdx.x;
    if (tid >= kd) return;
    const int group = nv / nk;
    const int kh = interleaved ? (vh % nk) : (vh / group);
    const int kdim = nk * kd;
    const int channels = 2 * nk * kd + nv * vd;
    const int zn = nv * vd;
    __shared__ uint16_t sh_st[128 * 128];
    __shared__ float sh_q[128], sh_k[128], sh_sq[4], sh_sk[4];
    uint16_t* stg = state + (size_t)vh * kd * vd;
    for (int i = tid; i < kd * vd; i += blockDim.x) sh_st[i] = stg[i];
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    for (int t = 0; t < m; ++t) {
        const float* cbase = conv_out + (size_t)t * channels;
        const float* qsrc = cbase + (size_t)kh * kd;
        const float* ksrc = cbase + (size_t)kdim + (size_t)kh * kd;
        const float q = qsrc[tid];
        const float k = ksrc[tid];
        float sq = q * q, sk = k * k;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq += __shfl_down_sync(0xffffffffu, sq, off);
            sk += __shfl_down_sync(0xffffffffu, sk, off);
        }
        if (lane == 0) { sh_sq[warp] = sq; sh_sk[warp] = sk; }
        __syncthreads();
        if (tid == 0) {
            float tq = 0.0f, tk = 0.0f;
            for (int w = 0; w < 4; ++w) { tq += sh_sq[w]; tk += sh_sk[w]; }
            sh_sq[0] = 1.0f / sqrtf(tq + 1e-6f);
            sh_sk[0] = 1.0f / sqrtf(tk + 1e-6f);
        }
        __syncthreads();
        sh_q[tid] = q * sh_sq[0];
        sh_k[tid] = k * sh_sk[0];
        __syncthreads();
        const float gh = expf(g[(size_t)t * nv + vh]);
        const float bh = beta[(size_t)t * nv + vh];
        const float* vsrc = cbase + (size_t)2 * kdim + (size_t)vh * vd;
        float dot1 = 0.0f;
        for (int kk = 0; kk < kd; ++kk)
            dot1 = __fmaf_rn(sh_k[kk], f16v(sh_st[(size_t)kk * vd + tid]), dot1);
        const float veff = vsrc[tid] - dot1 * gh;
        float outv = 0.0f;
        for (int kk = 0; kk < kd; ++kk) {
            uint16_t& cell = sh_st[(size_t)kk * vd + tid];
            const float old = f16v(cell);
            const float ns = old * gh + (sh_k[kk] * veff) * bh;
            cell = f16b(ns);
            outv = __fmaf_rn(sh_q[kk], ns, outv);
        }
        const float scale = 1.0f / sqrtf((float)kd);
        const float ov = outv * scale;
        const uint16_t brz = (uint16_t)(__float_as_uint(ov) >> 16);
        core_out[(size_t)t * zn + (size_t)vh * vd + tid] = bf16v(brz);
        __syncthreads();
    }
    for (int i = tid; i < kd * vd; i += blockDim.x) stg[i] = sh_st[i];
}

__global__ __launch_bounds__(128)
void ple_decode_rows_kernel(const uint16_t* __restrict__ raw_rows,
                            const int32_t* __restrict__ row_to_uniq,
                            const uint16_t* __restrict__ mul1_table,
                            const uint16_t* __restrict__ head_bias, float* __restrict__ emb,
                            int total_rows, int row_words, int head_dim, int num_heads) {
    const int idx = blockIdx.x;
    if (idx >= total_rows) return;
    const int d = threadIdx.x;
    if (d >= head_dim) return;
    const int u = row_to_uniq[idx];
    const int h = idx % num_heads;
    const uint16_t* words = raw_rows + (size_t)u * (size_t)row_words;
    const float scale = f16v(words[0]);
    uint32_t state = 0;
#pragma unroll
    for (int m = 0; m < 16; ++m) {
        int pos = d - m / 4;
        if (pos < 0) pos += head_dim;
        const int sb = pos * 4 + (m % 4);
        const uint32_t bit = (uint32_t)((words[1 + (sb >> 4)] >> (sb & 15)) & 1u);
        state |= bit << m;
    }
    const float v = f16v(mul1_table[state]) * scale;
    const float b = f16v(head_bias[(size_t)h * head_dim + d]);
    const uint16_t out_bits = f16b(v + b);
    emb[(size_t)idx * (size_t)head_dim + d] = f16v(out_bits);
}

__global__ __launch_bounds__(256)
void ple_gate_batch_kernel(const float* __restrict__ key_n, const float* __restrict__ query_n,
                           const float* __restrict__ value, float* __restrict__ gated, int m, int H,
                           int D, float gate_scale) {
    const int bh = blockIdx.x;
    const int t = bh / H;
    const int h = bh - t * H;
    if (t >= m) return;
    const float* kr = key_n + ((size_t)t * H + h) * D;
    const float* qr = query_n + ((size_t)t * H + h) * D;
    const float* vr = value + (size_t)t * D;
    float dot = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) dot = fmaf(kr[d], qr[d], dot);
    __shared__ float red[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    if (lane == 0) red[warp] = dot;
    __syncthreads();
    __shared__ float sh_s;
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int i = 0; i < 8; ++i) sum += red[i];
        const float g = sum * gate_scale;
        const float a = sqrtf(fmaxf(fabsf(g), 1e-6f));
        const float ss = g > 0.0f ? a : (g < 0.0f ? -a : 0.0f);
        sh_s = sigmoid_d(ss);
    }
    __syncthreads();
    const float s = sh_s;
    float* gr = gated + ((size_t)t * H + h) * D;
    for (int d = threadIdx.x; d < D; d += 256) gr[d] = s * vr[d];
}

__global__ __launch_bounds__(256)
void ple_conv_chunk_kernel(const uint16_t* __restrict__ conv_w, uint16_t* __restrict__ state,
                           const float* __restrict__ normed, const float* __restrict__ gated,
                           float* __restrict__ streams, int m, int channels, int win, int dil) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    uint16_t* st = state + (size_t)c * win;
    uint16_t loc[32];
    if (win > 32) return;
    for (int j = 0; j < win; ++j) loc[j] = st[j];
    const float w0 = f16v(conv_w[(size_t)c * 4 + 0]);
    const float w1 = f16v(conv_w[(size_t)c * 4 + 1]);
    const float w2 = f16v(conv_w[(size_t)c * 4 + 2]);
    const float w3 = f16v(conv_w[(size_t)c * 4 + 3]);
    for (int t = 0; t < m; ++t) {
        float acc = 0.0f;
        acc = fmaf(f16v(loc[0]), w0, acc);
        acc = fmaf(f16v(loc[dil]), w1, acc);
        acc = fmaf(f16v(loc[2 * dil]), w2, acc);
        for (int j = 0; j < win - 1; ++j) loc[j] = loc[j + 1];
        const uint16_t nb = f16b(normed[(size_t)t * channels + c]);
        loc[win - 1] = nb;
        acc = fmaf(f16v(nb), w3, acc);
        const float conv_out = silu_d(acc);
        streams[(size_t)t * channels + c] += gated[(size_t)t * channels + c] + conv_out;
    }
    for (int j = 0; j < win; ++j) st[j] = loc[j];
}

__global__ __launch_bounds__(64)
void qsa_batch_scores_kernel(const float* __restrict__ qrope, const uint16_t* __restrict__ k_buf,
                             const int32_t* __restrict__ indices, const int32_t* __restrict__ ntok,
                             int m, int nmax, float* __restrict__ scores, int kv_dim, float scale,
                             int split) {
    // One warp handles all 8 query heads of one KV head for one query token. The K row is
    // loaded once per key per KV head and reused across those 8 heads (8x less K traffic than
    // one warp per head). A token-range split across blocks restores parallelism when queries
    // are processed in L2-resident 64-row chunks; arithmetic per score is unchanged.
    const int qi = blockIdx.x;
    const int sp = blockIdx.y;
    if (qi >= m) return;
    const int kvh = threadIdx.x >> 5;       // 0..1 (64 threads = 2 warps)
    const int lane = threadIdx.x & 31;
    const int n = ntok[qi];
    const int t0 = (int)((int64_t)n * sp / split);
    const int t1 = (int)((int64_t)n * (sp + 1) / split);
    const int32_t* ind = indices ? (indices + (size_t)qi * nmax) : nullptr;
    const float* qbase = qrope + (size_t)qi * 4096;
    float qv[8][8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float* qr = qbase + (size_t)(kvh * 8 + j) * 256 + lane * 8;
#pragma unroll
        for (int d = 0; d < 8; ++d) qv[j][d] = qr[d];
    }
    float* out_base = scores + ((size_t)qi * 16 + (size_t)kvh * 8) * nmax;
    for (int ti = t0; ti < t1; ++ti) {
        const int t = ind ? ind[ti] : ti;
        const uint16_t* kr = k_buf + (size_t)t * kv_dim + (size_t)kvh * 256 + lane * 8;
        const uint4 v = *reinterpret_cast<const uint4*>(kr);
        const uint32_t bits[4] = {v.x, v.y, v.z, v.w};
        float kv[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint16_t lo = (uint16_t)(bits[i] & 0xffffu);
            const uint16_t hi = (uint16_t)(bits[i] >> 16);
            kv[2 * i] = f16v(lo);
            kv[2 * i + 1] = f16v(hi);
        }
        float dot[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float d = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) d = __fmaf_rn(qv[j][i], kv[i], d);
            dot[j] = d;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
                dot[j] += __shfl_down_sync(0xffffffffu, dot[j], off);
        }
        if (lane == 0) {
#pragma unroll
            for (int j = 0; j < 8; ++j) out_base[(size_t)j * nmax + ti] = dot[j] * scale;
        }
    }
}

__device__ __forceinline__ float block_reduce_max(float v, float* red) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float r = -1e30f;
    if (warp == 0) {
        r = (lane < 8) ? red[lane] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) r = fmaxf(r, __shfl_down_sync(0xffffffffu, r, off));
        if (lane == 0) red[0] = r;
    }
    __syncthreads();
    return red[0];
}

__device__ __forceinline__ float block_reduce_sum(float v, float* red) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float r = 0.0f;
    if (warp == 0) {
        r = (lane < 8) ? red[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) r += __shfl_down_sync(0xffffffffu, r, off);
        if (lane == 0) red[0] = r;
    }
    __syncthreads();
    return red[0];
}

// Register-buffered softmax: reads each score once and writes normalized probs once.
// nmax<=2060, 256 threads -> at most 9 elements per thread.
template <bool HALF_OUT, bool HALF_IN = false>
__global__ __launch_bounds__(256)
void qsa_batch_softmax_kernel(float* __restrict__ probs, void* __restrict__ probs_half,
                              const int32_t* __restrict__ ntok, int m, int nmax) {
    const int qi = blockIdx.x;
    const int h = blockIdx.y;
    if (qi >= m) return;
    const int n = ntok[qi];
    const size_t row_off = ((size_t)qi * 16 + h) * nmax;
    const __half* row_h = reinterpret_cast<const __half*>(probs_half) + row_off;
    const float* row = probs + row_off;
    __shared__ float red[8];
    const int tid = threadIdx.x;
    float v[9];
    float mx = -1e30f;
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        const int i = tid + j * 256;
        float x = -1e30f;
        if (i < n) x = HALF_IN ? __half2float(row_h[i]) : row[i];
        v[j] = x;
        mx = fmaxf(mx, x);
    }
    mx = block_reduce_max(mx, red);
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        const float e = (v[j] > -1e29f) ? expf(v[j] - mx) : 0.0f;
        v[j] = e;
        sum += e;
    }
    sum = block_reduce_sum(sum, red);
    const float inv = 1.0f / sum;
    if constexpr (HALF_OUT) {
        __half* out = reinterpret_cast<__half*>(probs_half) + row_off;
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            const int i = tid + j * 256;
            if (i < n) out[i] = __float2half(v[j] * inv);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            const int i = tid + j * 256;
            if (i < n) probs[row_off + i] = v[j] * inv;
        }
    }
}

__global__ __launch_bounds__(256)
void qsa_batch_pv_kernel(const float* __restrict__ probs, const uint16_t* __restrict__ v_buf,
                         const int32_t* __restrict__ indices, const int32_t* __restrict__ ntok,
                         int m, int nmax, float* __restrict__ o_pre, int kv_dim) {
    constexpr int T = 64;
    __shared__ __align__(16) float sh_p[T][8];
    const int qi = blockIdx.x;
    const int kvh = blockIdx.y;
    if (qi >= m) return;
    const int n = ntok[qi];
    const int32_t* ind = indices ? (indices + (size_t)qi * nmax) : nullptr;
    const int d = threadIdx.x;  // 0..255
    const float* pb = probs + (size_t)qi * 16 * nmax + (size_t)kvh * 8 * nmax;
    float acc[8];
#pragma unroll
    for (int h = 0; h < 8; ++h) acc[h] = 0.0f;
    for (int base = 0; base < n; base += T) {
        const int cnt = min(T, n - base);
        for (int idx = d; idx < 8 * T; idx += 256) {
            const int h = idx / T;
            const int tt = idx - h * T;
            sh_p[tt][h] = (tt < cnt) ? pb[(size_t)h * nmax + base + tt] : 0.0f;
        }
        __syncthreads();
        for (int tt = 0; tt < cnt; ++tt) {
            const int t = ind ? ind[base + tt] : (base + tt);
            const float vv = f16v(v_buf[(size_t)t * kv_dim + (size_t)kvh * 256 + d]);
            const float4 p0 = *reinterpret_cast<const float4*>(&sh_p[tt][0]);
            const float4 p1 = *reinterpret_cast<const float4*>(&sh_p[tt][4]);
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                const float pv = (h < 4) ? ((h == 0) ? p0.x : (h == 1 ? p0.y : (h == 2 ? p0.z : p0.w)))
                                         : ((h == 4) ? p1.x : (h == 5 ? p1.y : (h == 6 ? p1.z : p1.w)));
                acc[h] = __fmaf_rn(pv, vv, acc[h]);
            }
        }
        __syncthreads();
    }
    float* ob = o_pre + (size_t)qi * 4096 + (size_t)kvh * 8 * 256 + d;
#pragma unroll
    for (int h = 0; h < 8; ++h) ob[(size_t)h * 256] = acc[h];
}

__global__ __launch_bounds__(128)
void qsa_batch_pv_q8_kernel(const float* __restrict__ probs,
                                   const int8_t* __restrict__ vq_buf,
                                   const uint16_t* __restrict__ v_scale,
                                   const int32_t* __restrict__ indices,
                                   const int32_t* __restrict__ ntok, int m, int nmax,
                                   float* __restrict__ o_pre, int kv_dim, int kv_heads) {
    constexpr int T = 64;
    __shared__ __align__(16) float sh_p[T][8];
    __shared__ float sh_vs[T][8];
    const int qi = (int)blockIdx.x;
    const int kvh = (int)blockIdx.y;
    if (qi >= m) return;
    const int n = ntok[qi];
    const int32_t* ind = indices ? (indices + (size_t)qi * nmax) : nullptr;
    const int tid = (int)threadIdx.x;
    const int d0 = tid * 2;
    const int bidx = d0 >> 5;
    const float* pb = probs + (size_t)qi * 16 * nmax + (size_t)kvh * 8 * nmax;
    float acc[8][2];
#pragma unroll
    for (int h = 0; h < 8; ++h) { acc[h][0] = 0.0f; acc[h][1] = 0.0f; }
    for (int base = 0; base < n; base += T) {
        const int cnt = min(T, n - base);
        for (int idx = tid; idx < 8 * T; idx += 128) {
            const int h = idx / T;
            const int tt = idx - h * T;
            sh_p[tt][h] = (tt < cnt) ? pb[(size_t)h * nmax + base + tt] : 0.0f;
        }
        for (int idx = tid; idx < cnt * 8; idx += 128) {
            const int tt = idx / 8;
            const int bb = idx - tt * 8;
            const int t = ind ? ind[base + tt] : (base + tt);
            sh_vs[tt][bb] = f16v(v_scale[((size_t)t * kv_heads + kvh) * 8 + bb]);
        }
        __syncthreads();
        for (int tt = 0; tt < cnt; ++tt) {
            const int t = ind ? ind[base + tt] : (base + tt);
            const float vs = sh_vs[tt][bidx];
            const uint16_t w = *reinterpret_cast<const uint16_t*>(
                vq_buf + (size_t)t * kv_dim + (size_t)kvh * 256 + d0);
            const float vv0 = (float)(int8_t)(w & 0xffu) * vs;
            const float vv1 = (float)(int8_t)(w >> 8) * vs;
            const float4 p0 = *reinterpret_cast<const float4*>(&sh_p[tt][0]);
            const float4 p1 = *reinterpret_cast<const float4*>(&sh_p[tt][4]);
            const float pv[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                acc[h][0] = __fmaf_rn(pv[h], vv0, acc[h][0]);
                acc[h][1] = __fmaf_rn(pv[h], vv1, acc[h][1]);
            }
        }
        __syncthreads();
    }
    float* ob = o_pre + (size_t)qi * 4096 + (size_t)kvh * 8 * 256 + d0;
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        ob[(size_t)h * 256] = acc[h][0];
        ob[(size_t)h * 256 + 1] = acc[h][1];
    }
}

// --- Tensor-core q8 QK^T (transposed K x Q^T, m16n8k16) ---
__device__ __forceinline__ void q8_unpack_s8x4_to_h2x2(uint32_t q4, uint32_t& h01,
                                                       uint32_t& h23) {
    uint32_t u4 = q4 ^ 0x80808080u;
    uint32_t lo = __byte_perm(u4, 0x00006464u, 0x5140u);
    uint32_t hi = __byte_perm(u4, 0x00006464u, 0x5342u);
    constexpr uint32_t NEG_1152_H2 = 0xE480E480u;
    asm("add.f16x2 %0, %1, %2;" : "=r"(h01) : "r"(lo), "r"(NEG_1152_H2));
    asm("add.f16x2 %0, %1, %2;" : "=r"(h23) : "r"(hi), "r"(NEG_1152_H2));
}

__device__ __forceinline__ void q8_mma_m16n8k16_f32(float d[4], const uint32_t a[4],
                                                   const uint32_t b[2], const float c[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]),
          "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ uint32_t q8_hmul2_bits(uint32_t a, uint32_t b) {
    __half2 x = *reinterpret_cast<const __half2*>(&a);
    __half2 y = *reinterpret_cast<const __half2*>(&b);
    __half2 z = __hmul2(x, y);
    return *reinterpret_cast<const uint32_t*>(&z);
}

// Q8 PV on tensor cores (Q8 mode only): output[d=256, h=8] = V^T[d, k] * P^T[k, h].
// M=16 dims x N=8 heads fills the full mma.m16n8k16 tile.  V int8 -> fp16 dequantized
// into swizzled shared memory, P cast fp16 into padded shared memory.
__global__ __launch_bounds__(256, 4)
void qsa_batch_pv_q8_tc_kernel(const __half* __restrict__ probs,
                               const int8_t* __restrict__ vq_buf,
                               const uint16_t* __restrict__ v_scale,
                               const int32_t* __restrict__ indices,
                               const int32_t* __restrict__ ntok, int m, int nmax,
                               float* __restrict__ o_pre, int kv_dim, int kv_heads) {
    const int qi = (int)blockIdx.x;
    const int kvh = (int)blockIdx.y;
    if (qi >= m) return;
    const int n = ntok[qi];
    const int32_t* ind = indices ? (indices + (size_t)qi * nmax) : nullptr;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) __half shV[32][256];
    __shared__ __align__(16) __half shP[8][72];
    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const __half* pb = probs + (size_t)qi * 16 * nmax + (size_t)kvh * 8 * nmax;
    const int v_key = tid >> 3;   // 0..31 key row in tile
    const int v_bb = tid & 7;     // 0..7 32-dim scale block
    const int n_tiles = (n + 31) >> 5;
    for (int tile = 0; tile < n_tiles; ++tile) {
        const int base = tile << 5;
        // P tile: 8 heads x 32 keys as fp16 into shP[head][key] (stride 72).
        if (tid < 128) {
            const int h = tid >> 4;
            const int k2 = (tid & 15) << 1;
            const int pos = base + k2;
            const __half* prow = pb + (size_t)h * nmax;
            const __half h0 = (pos < n) ? prow[pos] : __float2half(0.0f);
            const __half h1 = (pos + 1 < n) ? prow[pos + 1] : __float2half(0.0f);
            *reinterpret_cast<__half2*>(&shP[h][k2]) = __halves2half2(h0, h1);
        }
        // V tile: gather 32 sparse key rows, dequant int8*scale to fp16 in shared.
        {
            const int pos = base + v_key;
            const bool valid = (pos < n);
            const int t_id = valid ? (ind ? ind[pos] : pos) : 0;
            const bool sv = valid;
            uint4 i0 = make_uint4(0, 0, 0, 0), i1 = make_uint4(0, 0, 0, 0);
            uint16_t vs = 0;
            if (sv) {
                const int8_t* vp = vq_buf + (size_t)t_id * kv_dim + (size_t)kvh * 256 +
                                   v_bb * 32;
                i0 = *reinterpret_cast<const uint4*>(vp);
                i1 = *reinterpret_cast<const uint4*>(vp + 16);
                vs = v_scale[((size_t)t_id * kv_heads + kvh) * 8 + v_bb];
            }
            uint32_t sc = (uint32_t)vs | ((uint32_t)vs << 16);
            uint32_t hc[4][4];
            const uint32_t iw[8] = {i0.x, i0.y, i0.z, i0.w, i1.x, i1.y, i1.z, i1.w};
#pragma unroll
            for (int cj = 0; cj < 4; ++cj) {
                uint32_t a0, a1, a2, a3;
                q8_unpack_s8x4_to_h2x2(iw[cj * 2 + 0], a0, a1);
                q8_unpack_s8x4_to_h2x2(iw[cj * 2 + 1], a2, a3);
                hc[cj][0] = q8_hmul2_bits(a0, sc);
                hc[cj][1] = q8_hmul2_bits(a1, sc);
                hc[cj][2] = q8_hmul2_bits(a2, sc);
                hc[cj][3] = q8_hmul2_bits(a3, sc);
            }
            const int crow = v_key & 7;
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                const int j = ((v_bb >> 1) + st) & 3;
                const int c8 = v_bb * 4 + j;
                const int pchunk = c8 ^ crow;
                *reinterpret_cast<uint4*>(&shV[v_key][pchunk * 8]) =
                    make_uint4(hc[j][0], hc[j][1], hc[j][2], hc[j][3]);
            }
        }
        __syncthreads();
        const int g = lane >> 2, tl = lane & 3;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int ko = ks * 16;
            uint32_t b[2];
            b[0] = *reinterpret_cast<const uint32_t*>(&shP[g][ko + 2 * tl]);
            b[1] = *reinterpret_cast<const uint32_t*>(&shP[g][ko + 8 + 2 * tl]);
            const int key_l = ko + (lane & 7) + ((lane & 16) ? 8 : 0);
            const int row = key_l & 7;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int dim_base = warp * 32 + mi * 16;
                const int c8 = (dim_base >> 3) + ((lane & 8) ? 1 : 0);
                const int pchunk = c8 ^ row;
                uint32_t a[4];
                uint32_t addr =
                    (uint32_t)__cvta_generic_to_shared(&shV[key_l][pchunk * 8]);
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                    : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                    : "r"(addr));
                q8_mma_m16n8k16_f32(acc[mi], a, b, acc[mi]);

            }
        }
        __syncthreads();
    }
    const int g = lane >> 2, tl = lane & 3;
    float* obase = o_pre + (size_t)qi * 4096 + (size_t)kvh * 8 * 256;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int d0 = warp * 32 + mi * 16 + g;
        obase[(size_t)(2 * tl) * 256 + d0] = acc[mi][0];
        obase[(size_t)(2 * tl + 1) * 256 + d0] = acc[mi][1];
        obase[(size_t)(2 * tl) * 256 + d0 + 8] = acc[mi][2];
        obase[(size_t)(2 * tl + 1) * 256 + d0 + 8] = acc[mi][3];
    }
}

__device__ __forceinline__ void q8_cp_async_cg_16(void* dst_shared, const void* src_global,
                                                  int src_bytes) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_shared));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr),
                 "l"(src_global), "r"(src_bytes));
}

__device__ __forceinline__ void q8_cp_async_ca_16(void* dst_shared, const void* src_global,
                                                  int src_bytes) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_shared));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr),
                 "l"(src_global), "r"(src_bytes));
}

__device__ __forceinline__ void q8_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void q8_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ float q8_to_f32(float x) { return x; }
__device__ __forceinline__ float q8_to_f32(__half x) { return __half2float(x); }

template <typename ScaleT>
__device__ __forceinline__ void q8_tc_issue_tile_load(
    int8_t (*smem_K)[256], ScaleT (*smem_ks)[8], const int8_t* __restrict__ kq_buf,
    const ScaleT* __restrict__ k_scale, const int32_t* __restrict__ idx_row, int t1,
    int tile_start, int kv_dim, int kvh, int kv_heads, int row0, int row1, int c16,
    int phys_c16) {
    const int ti0 = tile_start + row0;
    const int ti1 = tile_start + row1;
    const bool v0 = (ti0 < t1);
    const bool v1 = (ti1 < t1);
    const int t_id0 = v0 ? (idx_row ? idx_row[ti0] : ti0) : 0;
    const int t_id1 = v1 ? (idx_row ? idx_row[ti1] : ti1) : 0;
    const int8_t* kp0 = kq_buf + static_cast<size_t>(t_id0) * kv_dim + kvh * 256 + c16 * 16;
    const int8_t* kp1 = kq_buf + static_cast<size_t>(t_id1) * kv_dim + kvh * 256 + c16 * 16;
    q8_cp_async_cg_16(&smem_K[row0][phys_c16 * 16], kp0, v0 ? 16 : 0);
    q8_cp_async_cg_16(&smem_K[row1][phys_c16 * 16], kp1, v1 ? 16 : 0);
    if constexpr (sizeof(ScaleT) == 4) {
        if (c16 < 2) {
            const ScaleT* sp0 =
                k_scale + (static_cast<size_t>(t_id0) * kv_heads + kvh) * 8 + c16 * 4;
            const ScaleT* sp1 =
                k_scale + (static_cast<size_t>(t_id1) * kv_heads + kvh) * 8 + c16 * 4;
            q8_cp_async_ca_16(&smem_ks[row0][c16 * 4], sp0, v0 ? 16 : 0);
            q8_cp_async_ca_16(&smem_ks[row1][c16 * 4], sp1, v1 ? 16 : 0);
        }
    } else {
        if (c16 == 0) {
            const ScaleT* sp0 =
                k_scale + (static_cast<size_t>(t_id0) * kv_heads + kvh) * 8;
            const ScaleT* sp1 =
                k_scale + (static_cast<size_t>(t_id1) * kv_heads + kvh) * 8;
            q8_cp_async_ca_16(&smem_ks[row0][0], sp0, v0 ? 16 : 0);
            q8_cp_async_ca_16(&smem_ks[row1][0], sp1, v1 ? 16 : 0);
        }
    }
}

template <typename ScaleT, int NUM_STAGES = 3, bool HALF_OUT = false>
__global__ void __launch_bounds__(128, NUM_STAGES == 3 ? 6 : 8)
qsa_batch_scores_q8_tc_kernel(const float* __restrict__ qrope,
                              const int8_t* __restrict__ kq_buf,
                              const ScaleT* __restrict__ k_scale,
                              const int32_t* __restrict__ indices,
                              const int32_t* __restrict__ ntok, int m, int nmax,
                              float* __restrict__ scores, int kv_dim, float scale, int split,
                              int kv_heads) {
    const int qi = (int)blockIdx.x;
    const int sp = (int)blockIdx.y;
    const int kvh = (int)blockIdx.z;
    const int n = ntok[qi];
    const int t0 = (sp == 0) ? 0 : (int)((((int64_t)n * sp) / split) & ~(int64_t)15);
    const int t1 = (sp + 1 == split) ? n : (int)((((int64_t)n * (sp + 1)) / split) & ~(int64_t)15);
    if (t0 >= t1) return;
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    uint32_t q_frag[2][2][2];
    const float* q_head_ptr = qrope + ((size_t)qi * 16 + kvh * 8 + group) * 256;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const float* qp = q_head_ptr + warp_id * 64 + b * 32 + tid4 * 8;
        const float4 q03 = *reinterpret_cast<const float4*>(qp);
        const float4 q47 = *reinterpret_cast<const float4*>(qp + 4);
        const __half2 h01 = __floats2half2_rn(q03.x, q03.y);
        const __half2 h23 = __floats2half2_rn(q03.z, q03.w);
        const __half2 h45 = __floats2half2_rn(q47.x, q47.y);
        const __half2 h67 = __floats2half2_rn(q47.z, q47.w);
        q_frag[b][0][0] = *reinterpret_cast<const uint32_t*>(&h01);
        q_frag[b][0][1] = *reinterpret_cast<const uint32_t*>(&h45);
        q_frag[b][1][0] = *reinterpret_cast<const uint32_t*>(&h23);
        q_frag[b][1][1] = *reinterpret_cast<const uint32_t*>(&h67);
    }
    __shared__ __align__(16) int8_t smem_K[NUM_STAGES][16][256];
    __shared__ __align__(16) ScaleT smem_ks[NUM_STAGES][16][8];
    __shared__ float smem_S[4][8][20];
    const int32_t* idx_row = indices ? (indices + (size_t)qi * nmax) : nullptr;
    const int row0 = tid >> 4;
    const int row1 = row0 + 8;
    const int c16 = tid & 15;
    const int phys_c16 = c16 ^ ((row0 & 3) << 1);
    const int num_tiles = (t1 - t0 + 15) >> 4;
    const int out_j = tid >> 4;
    const int out_k = tid & 15;
    float* out_head_ptr = scores + ((size_t)qi * 16 + kvh * 8 + out_j) * nmax;
#pragma unroll
    for (int s = 0; s < NUM_STAGES - 1; ++s) {
        if (s < num_tiles)
            q8_tc_issue_tile_load<ScaleT>(smem_K[s], smem_ks[s], kq_buf, k_scale, idx_row, t1,
                                          t0 + s * 16, kv_dim, kvh, kv_heads, row0, row1, c16,
                                          phys_c16);
        q8_cp_async_commit();
    }
    for (int tile = 0; tile < num_tiles; ++tile) {
        const int stage = tile % NUM_STAGES;
        const int next_tile = tile + (NUM_STAGES - 1);
        const int next_stage = next_tile % NUM_STAGES;
        if (next_tile < num_tiles)
            q8_tc_issue_tile_load<ScaleT>(smem_K[next_stage], smem_ks[next_stage], kq_buf, k_scale,
                                          idx_row, t1, t0 + next_tile * 16, kv_dim, kvh,
                                          kv_heads, row0, row1, c16, phys_c16);
        q8_cp_async_commit();
        q8_cp_async_wait<NUM_STAGES - 1>();
        __syncthreads();
        float s_acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int blk32 = warp_id * 2 + b;
            const int phys_off = ((blk32 ^ (group & 3)) << 5) + (tid4 << 3);
            const uint2 k_r0 = *reinterpret_cast<const uint2*>(&smem_K[stage][group][phys_off]);
            const uint2 k_r1 =
                *reinterpret_cast<const uint2*>(&smem_K[stage][group + 8][phys_off]);
            uint32_t a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi;
            q8_unpack_s8x4_to_h2x2(k_r0.x, a0_lo, a0_hi);
            q8_unpack_s8x4_to_h2x2(k_r0.y, a2_lo, a2_hi);
            q8_unpack_s8x4_to_h2x2(k_r1.x, a1_lo, a1_hi);
            q8_unpack_s8x4_to_h2x2(k_r1.y, a3_lo, a3_hi);
            float blk[4] = {0.f, 0.f, 0.f, 0.f};
            const uint32_t A0[4] = {a0_lo, a1_lo, a2_lo, a3_lo};
            const uint32_t A1[4] = {a0_hi, a1_hi, a2_hi, a3_hi};
            q8_mma_m16n8k16_f32(blk, A0, q_frag[b][0], blk);
            q8_mma_m16n8k16_f32(blk, A1, q_frag[b][1], blk);
            const float sk0 = q8_to_f32(smem_ks[stage][group][blk32]);
            const float sk1 = q8_to_f32(smem_ks[stage][group + 8][blk32]);
            s_acc[0] = fmaf(blk[0], sk0, s_acc[0]);
            s_acc[1] = fmaf(blk[1], sk0, s_acc[1]);
            s_acc[2] = fmaf(blk[2], sk1, s_acc[2]);
            s_acc[3] = fmaf(blk[3], sk1, s_acc[3]);
        }
        smem_S[warp_id][2 * tid4][group] = s_acc[0];
        smem_S[warp_id][2 * tid4 + 1][group] = s_acc[1];
        smem_S[warp_id][2 * tid4][group + 8] = s_acc[2];
        smem_S[warp_id][2 * tid4 + 1][group + 8] = s_acc[3];
        __syncthreads();
        const int ti = t0 + tile * 16 + out_k;
        if (ti < t1) {
            const float total = smem_S[0][out_j][out_k] + smem_S[1][out_j][out_k] +
                                smem_S[2][out_j][out_k] + smem_S[3][out_j][out_k];
            const float sc = total * scale;
            if constexpr (HALF_OUT)
                reinterpret_cast<uint16_t*>(scores)[((size_t)qi * 16 + kvh * 8 + out_j) * nmax + ti] =
                    __half_as_ushort(__float2half_rn(sc));
            else
                out_head_ptr[ti] = sc;
        }
    }
}

__global__ void moe_route_batch_kernel(const float* __restrict__ logits, int m, int E, int K,
                                       int32_t* __restrict__ sel, float* __restrict__ rw) {
    const int tok = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (tok >= m) return;
    const float* row = logits + (size_t)tok * E;
    unsigned char chosen[256];
    for (int e = 0; e < E; ++e) chosen[e] = 0;
    int32_t* srow = sel + (size_t)tok * K;
    for (int k = 0; k < K; ++k) {
        float best = -1e30f;
        int bi = -1;
        for (int e = 0; e < E; ++e) {
            if (!chosen[e] && row[e] > best) { best = row[e]; bi = e; }
        }
        chosen[bi] = 1;
        srow[k] = bi;
    }
    float maxlog = row[0];
    for (int e = 1; e < E; ++e) if (row[e] > maxlog) maxlog = row[e];
    float wtmp[64];
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        wtmp[k] = expf(row[srow[k]] - maxlog);
        sum += wtmp[k];
    }
    sum += 1e-20f;
    float* wrow = rw + (size_t)tok * K;
    for (int k = 0; k < K; ++k) wrow[k] = hval(wtmp[k] / sum);
}

__global__ void moe_weighted_finalize_chunk_kernel(const float* __restrict__ dy_all,
                                                   const int32_t* __restrict__ sel_assign,
                                                   const float* __restrict__ rw,
                                                   const float* __restrict__ shared_down,
                                                   const float* __restrict__ shared_logit,
                                                   float* __restrict__ out, int m, int H, int K) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m * H) return;
    const int t = idx / H;
    const int h = idx - t * H;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        const int ar = sel_assign[(size_t)t * K + k];
        acc = __fmaf_rn(rw[(size_t)t * K + k], dy_all[(size_t)ar * H + h], acc);
    }
    const float sg = sigmoid_d(shared_logit[t]);
    out[idx] = acc + shared_down[idx] * sg;
}

__global__ void moe_weighted_finalize_half_kernel(const __half* __restrict__ dy_all,
                                                  const int32_t* __restrict__ sel_assign,
                                                  const float* __restrict__ rw,
                                                  const float* __restrict__ shared_down,
                                                  const float* __restrict__ shared_logit,
                                                  float* __restrict__ out, int m, int H, int K) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m * H) return;
    const int t = idx / H;
    const int h = idx - t * H;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        const int ar = sel_assign[(size_t)t * K + k];
        acc = __fmaf_rn(rw[(size_t)t * K + k], __half2float(dy_all[(size_t)ar * H + h]), acc);
    }
    const float sg = sigmoid_d(shared_logit[t]);
    out[idx] = acc + shared_down[idx] * sg;
}

template <bool DY_HALF>
__global__ void moe_finalize_apply_kernel(const void* __restrict__ dy_all,
                                          const int32_t* __restrict__ sel_assign,
                                          const float* __restrict__ rw,
                                          const float* __restrict__ shared_down,
                                          const float* __restrict__ shared_logit,
                                          float* __restrict__ out,
                                          float* __restrict__ streams,
                                          const float* __restrict__ post, int m, int H, int K,
                                          int nstreams) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m * H) return;
    const int t = idx / H;
    const int h = idx - t * H;
    float acc = 0.0f;
    if constexpr (DY_HALF) {
        const __half* dy = reinterpret_cast<const __half*>(dy_all);
        for (int k = 0; k < K; ++k) {
            const int ar = sel_assign[(size_t)t * K + k];
            acc = __fmaf_rn(rw[(size_t)t * K + k], __half2float(dy[(size_t)ar * H + h]), acc);
        }
    } else {
        const float* dy = reinterpret_cast<const float*>(dy_all);
        for (int k = 0; k < K; ++k) {
            const int ar = sel_assign[(size_t)t * K + k];
            acc = __fmaf_rn(rw[(size_t)t * K + k], dy[(size_t)ar * H + h], acc);
        }
    }
    const float sg = sigmoid_d(shared_logit[t]);
    const float y = acc + shared_down[idx] * sg;
    if (out) out[idx] = y;
    const float* pr = post + (size_t)t * nstreams;
    float* sr = streams + (size_t)t * H * nstreams + h;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        if (s < nstreams) {
            float* sp = sr + (size_t)s * H;
            *sp = __fmaf_rn(pr[s], y, *sp);
        }
    }
}

__global__ void silu_mul_f32_to_f16_kernel(const float* __restrict__ gate,
                                           const float* __restrict__ up,
                                           uint16_t* __restrict__ dst, int64_t n) {
    const int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    const int64_t pairs = n / 2;
    for (int64_t q = p; q < pairs; q += stride) {
        const int64_t j = 2 * q;
        const float g0 = gate[j], g1 = gate[j + 1];
        const float a0 = (g0 / (1.0f + expf(-g0))) * up[j];
        const float a1 = (g1 / (1.0f + expf(-g1))) * up[j + 1];
        const __half2 h = __floats2half2_rn(a0, a1);
        uint32_t w;
        std::memcpy(&w, &h, 4);
        reinterpret_cast<uint32_t*>(dst)[q] = w;
    }
    if ((n & 1) != 0 && p == 0) {
        const int64_t j = n - 1;
        const float g = gate[j];
        const float a = (g / (1.0f + expf(-g))) * up[j];
        dst[j] = __half_as_ushort(__float2half_rn(a));
    }
}

__global__ void moe_init_shared_kernel(const float* __restrict__ shared_down,
                                       const float* __restrict__ shared_logit,
                                       float* __restrict__ out, int m, int H) {
    const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (idx >= m * H) return;
    const int t = idx / H;
    const float sg = sigmoid_d(shared_logit[t]);
    out[idx] = shared_down[idx] * sg;
}

__global__ void moe_scatter_add_group_kernel(const float* __restrict__ dy,
                                             const int32_t* __restrict__ tok_ids,
                                             const int32_t* __restrict__ tok_ptr,
                                             const int32_t* __restrict__ ent_row,
                                             const float* __restrict__ ent_w,
                                             float* __restrict__ out, int H, int ntok) {
    const int b = (int)blockIdx.x;
    if (b >= ntok) return;
    const int t = tok_ids[b];
    const int e0 = tok_ptr[b], e1 = tok_ptr[b + 1];
    float* dst = out + (size_t)t * H;
    for (int h = (int)threadIdx.x; h < H; h += (int)blockDim.x) {
        float acc = 0.0f;
        for (int e = e0; e < e1; ++e)
            acc = __fmaf_rn(ent_w[e], dy[(size_t)ent_row[e] * H + h], acc);
        dst[h] = dst[h] + acc;
    }
}

__global__ void moe_apply_streams_kernel(const float* __restrict__ y,
                                         float* __restrict__ streams,
                                         const float* __restrict__ post, int m, int H,
                                         int nstreams) {
    const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (idx >= m * H) return;
    const int t = idx / H;
    const int h = idx - t * H;
    const float* pr = post + (size_t)t * nstreams;
    float* sr = streams + (size_t)t * H * nstreams + h;
    const float yv = y[idx];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        if (s < nstreams) {
            float* sp = sr + (size_t)s * H;
            *sp = __fmaf_rn(pr[s], yv, *sp);
        }
    }
}

inline void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

void matvec_raw_rows(const uint16_t* w, bool bf16, const float* x, int m, int n_in, float* y,
                     int n_out, int epilogue, float param, cudaStream_t s) {
    if (m <= 0 || n_out <= 0) return;
    int warps = (n_out < 2048) ? n_out : 2048;
    int blocks = (warps + 3) / 4;
    if (blocks > 512) blocks = 512;
    if (bf16)
        matvec_raw_rows_kernel<true><<<blocks, 128, 0, s>>>(w, x, y, m, n_out, n_in, epilogue, param);
    else
        matvec_raw_rows_kernel<false><<<blocks, 128, 0, s>>>(w, x, y, m, n_out, n_in, epilogue, param);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("matvec_raw_rows: ") + cudaGetErrorString(e));
}


void raw_gemm(const uint16_t* w, bool bf16, const float* x, int m, int n_in, float* y, int n_out,
              cudaStream_t s) {
    if (m <= 0 || n_out <= 0) return;
    if (n_in % 8 != 0) throw std::runtime_error("raw_gemm: n_in must be multiple of 8");
    if (n_out == 4) {
        if (bf16) raw_gemm_out4_kernel<true><<<m, 128, 0, s>>>(w, x, y, m, n_in);
        else raw_gemm_out4_kernel<false><<<m, 128, 0, s>>>(w, x, y, m, n_in);
    } else if (m >= 64 && n_out >= 64 && !(m < 512 && n_out <= 512) &&
               ((reinterpret_cast<uintptr_t>(x) & 15u) == 0)) {
        dim3 grid((n_out + 127) / 128, (m + 63) / 64, 1);
        if (bf16) raw_gemm_kernel<true><<<grid, 128, 0, s>>>(w, x, y, m, n_in, n_out);
        else raw_gemm_kernel<false><<<grid, 128, 0, s>>>(w, x, y, m, n_in, n_out);
    } else {
        dim3 grid((n_out + 31) / 32, (m + 31) / 32, 1);
        if (bf16) raw_gemm_scalar_kernel<true><<<grid, 128, 0, s>>>(w, x, y, m, n_in, n_out);
        else raw_gemm_scalar_kernel<false><<<grid, 128, 0, s>>>(w, x, y, m, n_in, n_out);
    }
    ck(cudaGetLastError(), "raw_gemm");
}

void raw_gemm_up_mixed(const uint16_t* w, bool bf16, const float* x, const float* normed,
                       float* mixed, int m, int n_in, int H, int D, cudaStream_t s) {
    if (H != 4 || D != 2048 || (n_in % 8) != 0 || m < 64) {
        throw std::runtime_error("raw_gemm_up_mixed: unsupported shape");
    }
    dim3 grid(D / 64, (m + 63) / 64, 1);
    if (bf16)
        raw_gemm_up_mixed_kernel<true><<<grid, 256, 0, s>>>(w, x, normed, mixed, m, n_in);
    else
        raw_gemm_up_mixed_kernel<false><<<grid, 256, 0, s>>>(w, x, normed, mixed, m, n_in);
    ck(cudaGetLastError(), "raw_gemm_up_mixed");
}

void hc_rmsnorm_inject_fused(const float* streams, const void* wnorm, bool wn_bf16,
                             const void* winj, bool wi_bf16, float* normed, float* dinj,
                             int m, float eps, cudaStream_t s) {
    if (m <= 0) return;
    hc_rmsnorm_inject_kernel<<<m, 256, 0, s>>>(
        streams, reinterpret_cast<const uint16_t*>(wnorm), wn_bf16 ? 1 : 0,
        reinterpret_cast<const uint16_t*>(winj), wi_bf16 ? 1 : 0, normed, dinj, m, eps);
    ck(cudaGetLastError(), "hc_rmsnorm_inject_fused");
}

void matvec_raw_fast(const uint16_t* w, bool bf16, const float* x, float* y, int n_out, int n_in,
                     cudaStream_t s) {
    if (n_out <= 0) return;
    int warps = (n_out < 2048) ? n_out : 2048;
    if (n_out <= 256) warps = n_out;
    int blocks = (warps + 3) / 4;
    if (blocks > 512) blocks = 512;
    if (bf16) matvec_raw_warp_kernel<true><<<blocks, 128, 0, s>>>(w, x, y, n_out, n_in, 0, 0.0f);
    else matvec_raw_warp_kernel<false><<<blocks, 128, 0, s>>>(w, x, y, n_out, n_in, 0, 0.0f);
    ck(cudaGetLastError(), "matvec_raw_fast");
}

void matvec_raw_fast_epi(const uint16_t* w, bool bf16, const float* x, float* y, int n_out,
                         int n_in, int epilogue, float param, cudaStream_t s) {
    if (n_out <= 0) return;
    int warps = (n_out < 2048) ? n_out : 2048;
    if (n_out <= 256) warps = n_out;
    int blocks = (warps + 3) / 4;
    if (blocks > 512) blocks = 512;
    if (bf16)
        matvec_raw_warp_kernel<true><<<blocks, 128, 0, s>>>(w, x, y, n_out, n_in, epilogue, param);
    else
        matvec_raw_warp_kernel<false><<<blocks, 128, 0, s>>>(w, x, y, n_out, n_in, epilogue, param);
    ck(cudaGetLastError(), "matvec_raw_fast_epi");
}

template <bool DOWN_BF16, bool INJ_BF16>
__global__ __launch_bounds__(128)
void hc_down_inject_decode_kernel(const uint16_t* __restrict__ w_down,
                                  const uint16_t* __restrict__ w_inj,
                                  const float* __restrict__ x,
                                  float* __restrict__ dm, float* __restrict__ post,
                                  int rank, int H, int n_in) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int total = w_inj ? (rank + H) : rank;
    if (warp >= total) return;
    const bool is_inj = (warp >= rank);
    const int row = is_inj ? (warp - rank) : warp;
    const uint16_t* wr = (is_inj ? w_inj : w_down) + (size_t)row * n_in;
    const int vecs = n_in >> 3;
    const uint4* wv = reinterpret_cast<const uint4*>(wr);
    float acc = 0.0f;
    for (int v = lane; v < vecs; v += 32) {
        const uint4 q = __ldg(wv + v);
        const float4 xa = *reinterpret_cast<const float4*>(x + (size_t)v * 8);
        const float4 xb = *reinterpret_cast<const float4*>(x + (size_t)v * 8 + 4);
        const uint32_t bits[4] = {q.x, q.y, q.z, q.w};
        const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        const bool use_bf16 = is_inj ? INJ_BF16 : DOWN_BF16;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (use_bf16) {
                const float w0 = bf16v((uint16_t)(bits[i] & 0xffffu));
                const float w1 = bf16v((uint16_t)(bits[i] >> 16));
                acc = __fmaf_rn(w0, xs[2 * i], acc);
                acc = __fmaf_rn(w1, xs[2 * i + 1], acc);
            } else {
                const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&bits[i]));
                acc = __fmaf_rn(wf.x, xs[2 * i], acc);
                acc = __fmaf_rn(wf.y, xs[2 * i + 1], acc);
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) {
        if (is_inj) post[row] = 2.0f * sigmoid_d(acc / (float)H);
        else dm[row] = silu_d(acc / (float)H);
    }
}

void hc_down_inject_decode(const uint16_t* w_down, bool down_bf16,
                           const uint16_t* w_inj, bool inj_bf16,
                           const float* normed, float* dm, float* post,
                           int rank, int H, int n_in, cudaStream_t s) {
    if (rank <= 0 || (n_in & 7) != 0) {
        matvec_raw_fast_epi(w_down, down_bf16, normed, dm, rank, n_in, 1, (float)H, s);
        if (w_inj) matvec_raw_fast_epi(w_inj, inj_bf16, normed, post, H, n_in, 2, (float)H, s);
        return;
    }
    const int total = w_inj ? (rank + H) : rank;
    const int blocks = (total + 3) / 4;
    if (!down_bf16 && !inj_bf16)
        hc_down_inject_decode_kernel<false, false><<<blocks, 128, 0, s>>>(
            w_down, w_inj, normed, dm, post, rank, H, n_in);
    else if (down_bf16 && inj_bf16)
        hc_down_inject_decode_kernel<true, true><<<blocks, 128, 0, s>>>(
            w_down, w_inj, normed, dm, post, rank, H, n_in);
    else if (down_bf16)
        hc_down_inject_decode_kernel<true, false><<<blocks, 128, 0, s>>>(
            w_down, w_inj, normed, dm, post, rank, H, n_in);
    else
        hc_down_inject_decode_kernel<false, true><<<blocks, 128, 0, s>>>(
            w_down, w_inj, normed, dm, post, rank, H, n_in);
    ck(cudaGetLastError(), "hc_down_inject_decode");
}

template <bool BF16, int HVAL>
__global__ __launch_bounds__(128)
void hc_up_mixed_decode_kernel(const uint16_t* __restrict__ w_up,
                               const float* __restrict__ dm,
                               const float* __restrict__ normed,
                               float* __restrict__ mixed,
                               int rank, int D) {
    extern __shared__ float sh_dm[];
    const int tid = threadIdx.x;
    for (int i = tid; i < rank; i += blockDim.x) sh_dm[i] = dm[i];
    __syncthreads();
    const int lane = tid & 31;
    const int warp = blockIdx.x * (blockDim.x >> 5) + (tid >> 5);
    const int d = warp;
    if (d >= D) return;
    const int vecs = rank >> 3;
    float acc[HVAL];
#pragma unroll
    for (int h = 0; h < HVAL; ++h) acc[h] = 0.0f;
    for (int v = lane; v < vecs; v += 32) {
        const float4 xa = *reinterpret_cast<const float4*>(sh_dm + v * 8);
        const float4 xb = *reinterpret_cast<const float4*>(sh_dm + v * 8 + 4);
        const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
        for (int h = 0; h < HVAL; ++h) {
            const uint4* wv = reinterpret_cast<const uint4*>(
                w_up + (size_t)(h * D + d) * rank);
            const uint4 q = __ldg(wv + v);
            const uint32_t bits[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if constexpr (BF16) {
                    const float w0 = bf16v((uint16_t)(bits[i] & 0xffffu));
                    const float w1 = bf16v((uint16_t)(bits[i] >> 16));
                    acc[h] = __fmaf_rn(w0, xs[2 * i], acc[h]);
                    acc[h] = __fmaf_rn(w1, xs[2 * i + 1], acc[h]);
                } else {
                    const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&bits[i]));
                    acc[h] = __fmaf_rn(wf.x, xs[2 * i], acc[h]);
                    acc[h] = __fmaf_rn(wf.y, xs[2 * i + 1], acc[h]);
                }
            }
        }
    }
#pragma unroll
    for (int h = 0; h < HVAL; ++h) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            acc[h] += __shfl_down_sync(0xffffffffu, acc[h], off);
    }
    if (lane == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int h = 0; h < HVAL; ++h)
            sum = fmaf(sigmoid_d(acc[h]), normed[(size_t)h * D + d], sum);
        mixed[d] = __half2float(__float2half_rn(sum / (float)HVAL));
    }
}

void hc_up_mixed_decode(const uint16_t* w_up, bool up_bf16,
                        const float* dm, const float* normed, float* mixed,
                        int rank, int H, int D, cudaStream_t s) {
    if (H != 4 || (rank & 7) != 0 || rank > 1024) {
        throw std::runtime_error("hc_up_mixed_decode: unsupported shape");
    }
    const int blocks = (D + 3) / 4;
    const size_t smem = (size_t)rank * sizeof(float);
    if (up_bf16)
        hc_up_mixed_decode_kernel<true, 4><<<blocks, 128, smem, s>>>(w_up, dm, normed, mixed, rank, D);
    else
        hc_up_mixed_decode_kernel<false, 4><<<blocks, 128, smem, s>>>(w_up, dm, normed, mixed, rank, D);
    ck(cudaGetLastError(), "hc_up_mixed_decode");
}

template <bool DOWN_BF16, bool INJ_BF16>
__global__ __launch_bounds__(128)
void hc_down_inject_multi_kernel(const uint16_t* __restrict__ w_down,
                                 const uint16_t* __restrict__ w_inj,
                                 const float* __restrict__ x,
                                 float* __restrict__ dm, float* __restrict__ post,
                                 int m, int rank, int H, int n_in) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int total = w_inj ? (rank + H) : rank;
    if (warp >= total) return;
    const bool is_inj = (warp >= rank);
    const int row = is_inj ? (warp - rank) : warp;
    const uint16_t* wr = (is_inj ? w_inj : w_down) + (size_t)row * n_in;
    const int vecs = n_in >> 3;
    const uint4* wv = reinterpret_cast<const uint4*>(wr);
    const bool use_bf16 = is_inj ? INJ_BF16 : DOWN_BF16;
    float acc[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
    for (int v = lane; v < vecs; v += 32) {
        const uint4 q = __ldg(wv + v);
        const uint32_t bits[4] = {q.x, q.y, q.z, q.w};
        float wf[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (use_bf16) {
                wf[2 * i] = bf16v((uint16_t)(bits[i] & 0xffffu));
                wf[2 * i + 1] = bf16v((uint16_t)(bits[i] >> 16));
            } else {
                const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&bits[i]));
                wf[2 * i] = f.x;
                wf[2 * i + 1] = f.y;
            }
        }
        for (int r = 0; r < m; ++r) {
            const float* xr = x + (size_t)r * n_in + (size_t)v * 8;
            const float4 xa = *reinterpret_cast<const float4*>(xr);
            const float4 xb = *reinterpret_cast<const float4*>(xr + 4);
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[r] = __fmaf_rn(wf[i], xs[i], acc[r]);
        }
    }
    for (int r = 0; r < m; ++r) {
        float a = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
        if (lane == 0) {
            if (is_inj) post[(size_t)r * H + row] = 2.0f * sigmoid_d(a / (float)H);
            else dm[(size_t)r * rank + row] = silu_d(a / (float)H);
        }
    }
}

void hc_down_inject_multi(const uint16_t* w_down, bool down_bf16,
                          const uint16_t* w_inj, bool inj_bf16,
                          const float* normed, float* dm, float* post,
                          int m, int rank, int H, int n_in, cudaStream_t s) {
    if (m <= 0 || m > 8 || (n_in & 7) != 0)
        throw std::runtime_error("hc_down_inject_multi: unsupported shape");
    if (m == 1) {
        hc_down_inject_decode(w_down, down_bf16, w_inj, inj_bf16, normed, dm, post, rank, H, n_in, s);
        return;
    }
    const int total = w_inj ? (rank + H) : rank;
    const int blocks = (total + 3) / 4;
    if (!down_bf16 && !inj_bf16)
        hc_down_inject_multi_kernel<false, false><<<blocks, 128, 0, s>>>(
            w_down, w_inj, normed, dm, post, m, rank, H, n_in);
    else if (down_bf16 && inj_bf16)
        hc_down_inject_multi_kernel<true, true><<<blocks, 128, 0, s>>>(
            w_down, w_inj, normed, dm, post, m, rank, H, n_in);
    else if (down_bf16)
        hc_down_inject_multi_kernel<true, false><<<blocks, 128, 0, s>>>(
            w_down, w_inj, normed, dm, post, m, rank, H, n_in);
    else
        hc_down_inject_multi_kernel<false, true><<<blocks, 128, 0, s>>>(
            w_down, w_inj, normed, dm, post, m, rank, H, n_in);
    ck(cudaGetLastError(), "hc_down_inject_multi");
}

template <bool BF16, int HVAL>
__global__ __launch_bounds__(128)
void hc_up_mixed_multi_kernel(const uint16_t* __restrict__ w_up,
                              const float* __restrict__ dm,
                              const float* __restrict__ normed,
                              float* __restrict__ mixed,
                              int m, int rank, int D) {
    extern __shared__ float sh_dm[];
    const int tid = threadIdx.x;
    const int ndm = m * rank;
    for (int i = tid; i < ndm; i += blockDim.x) sh_dm[i] = dm[i];
    __syncthreads();
    const int lane = tid & 31;
    const int d = blockIdx.x * (blockDim.x >> 5) + (tid >> 5);
    if (d >= D) return;
    const int vecs = rank >> 3;
    // Handle up to 8 rows per warp in chunks of 2 to keep register pressure low.
    for (int r0 = 0; r0 < m; r0 += 2) {
        const int nr = (m - r0 < 2) ? (m - r0) : 2;
        float acc[2][HVAL];
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int h = 0; h < HVAL; ++h) acc[r][h] = 0.0f;
        for (int v = lane; v < vecs; v += 32) {
            float xs[2][8];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                if (r < nr) {
                    const float4 xa = *reinterpret_cast<const float4*>(sh_dm + (r0 + r) * rank + v * 8);
                    const float4 xb = *reinterpret_cast<const float4*>(sh_dm + (r0 + r) * rank + v * 8 + 4);
                    xs[r][0] = xa.x; xs[r][1] = xa.y; xs[r][2] = xa.z; xs[r][3] = xa.w;
                    xs[r][4] = xb.x; xs[r][5] = xb.y; xs[r][6] = xb.z; xs[r][7] = xb.w;
                }
            }
#pragma unroll
            for (int h = 0; h < HVAL; ++h) {
                const uint4* wv = reinterpret_cast<const uint4*>(
                    w_up + (size_t)(h * D + d) * rank);
                const uint4 q = __ldg(wv + v);
                const uint32_t bits[4] = {q.x, q.y, q.z, q.w};
                float wf[8];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if constexpr (BF16) {
                        wf[2 * i] = bf16v((uint16_t)(bits[i] & 0xffffu));
                        wf[2 * i + 1] = bf16v((uint16_t)(bits[i] >> 16));
                    } else {
                        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&bits[i]));
                        wf[2 * i] = f.x;
                        wf[2 * i + 1] = f.y;
                    }
                }
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    if (r < nr) {
#pragma unroll
                        for (int i = 0; i < 8; ++i)
                            acc[r][h] = __fmaf_rn(wf[i], xs[r][i], acc[r][h]);
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (r >= nr) continue;
#pragma unroll
            for (int h = 0; h < HVAL; ++h) {
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    acc[r][h] += __shfl_down_sync(0xffffffffu, acc[r][h], off);
            }
            if (lane == 0) {
                float sum = 0.0f;
                const float* nr_base = normed + (size_t)(r0 + r) * (size_t)HVAL * D + d;
#pragma unroll
                for (int h = 0; h < HVAL; ++h)
                    sum = fmaf(sigmoid_d(acc[r][h]), nr_base[(size_t)h * D], sum);
                mixed[(size_t)(r0 + r) * D + d] = __half2float(__float2half_rn(sum / (float)HVAL));
            }
        }
    }
}

void hc_up_mixed_multi(const uint16_t* w_up, bool up_bf16,
                       const float* dm, const float* normed, float* mixed,
                       int m, int rank, int H, int D, cudaStream_t s) {
    if (m <= 0 || m > 8 || H != 4 || (rank & 7) != 0 || (size_t)m * rank > 4096)
        throw std::runtime_error("hc_up_mixed_multi: unsupported shape");
    if (m == 1) {
        hc_up_mixed_decode(w_up, up_bf16, dm, normed, mixed, rank, H, D, s);
        return;
    }
    const int blocks = (D + 3) / 4;
    const size_t smem = (size_t)m * rank * sizeof(float);
    if (up_bf16)
        hc_up_mixed_multi_kernel<true, 4><<<blocks, 128, smem, s>>>(w_up, dm, normed, mixed, m, rank, D);
    else
        hc_up_mixed_multi_kernel<false, 4><<<blocks, 128, smem, s>>>(w_up, dm, normed, mixed, m, rank, D);
    ck(cudaGetLastError(), "hc_up_mixed_multi");
}

template <bool GATE_BF16, bool SGATE_BF16>
__global__ __launch_bounds__(128)
void moe_gate_shared_gate_decode_kernel(const uint16_t* __restrict__ w_gate,
                                        const uint16_t* __restrict__ w_sgate,
                                        const float* __restrict__ x,
                                        float* __restrict__ logits,
                                        float* __restrict__ sgate_out,
                                        int E, int n_in) {
    const int lane = threadIdx.x & 31;
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int total = w_sgate ? (E + 1) : E;
    if (warp >= total) return;
    const bool is_sg = (warp == E);
    const int row = is_sg ? 0 : warp;
    const uint16_t* wr = is_sg ? w_sgate : (w_gate + (size_t)row * n_in);
    const int vecs = n_in >> 3;
    const uint4* wv = reinterpret_cast<const uint4*>(wr);
    const bool use_bf16 = is_sg ? SGATE_BF16 : GATE_BF16;
    float acc = 0.0f;
    for (int v = lane; v < vecs; v += 32) {
        const uint4 q = __ldg(wv + v);
        const float4 xa = *reinterpret_cast<const float4*>(x + (size_t)v * 8);
        const float4 xb = *reinterpret_cast<const float4*>(x + (size_t)v * 8 + 4);
        const uint32_t bits[4] = {q.x, q.y, q.z, q.w};
        const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (use_bf16) {
                const float w0 = bf16v((uint16_t)(bits[i] & 0xffffu));
                const float w1 = bf16v((uint16_t)(bits[i] >> 16));
                acc = __fmaf_rn(w0, xs[2 * i], acc);
                acc = __fmaf_rn(w1, xs[2 * i + 1], acc);
            } else {
                const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&bits[i]));
                acc = __fmaf_rn(wf.x, xs[2 * i], acc);
                acc = __fmaf_rn(wf.y, xs[2 * i + 1], acc);
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) {
        if (is_sg) sgate_out[0] = acc;
        else logits[row] = acc;
    }
}

void moe_gate_shared_gate_decode(const uint16_t* w_gate, bool gate_bf16,
                                 const uint16_t* w_sgate, bool sgate_bf16,
                                 const float* x, float* logits, float* sgate_out,
                                 int E, int n_in, cudaStream_t s) {
    if (E <= 0 || (n_in & 7) != 0) {
        matvec_raw_fast(w_gate, gate_bf16, x, logits, E, n_in, s);
        if (w_sgate) matvec_raw_fast(w_sgate, sgate_bf16, x, sgate_out, 1, n_in, s);
        return;
    }
    const int total = w_sgate ? (E + 1) : E;
    const int blocks = (total + 3) / 4;
    if (!gate_bf16 && !sgate_bf16)
        moe_gate_shared_gate_decode_kernel<false, false><<<blocks, 128, 0, s>>>(
            w_gate, w_sgate, x, logits, sgate_out, E, n_in);
    else if (gate_bf16 && sgate_bf16)
        moe_gate_shared_gate_decode_kernel<true, true><<<blocks, 128, 0, s>>>(
            w_gate, w_sgate, x, logits, sgate_out, E, n_in);
    else if (gate_bf16)
        moe_gate_shared_gate_decode_kernel<true, false><<<blocks, 128, 0, s>>>(
            w_gate, w_sgate, x, logits, sgate_out, E, n_in);
    else
        moe_gate_shared_gate_decode_kernel<false, true><<<blocks, 128, 0, s>>>(
            w_gate, w_sgate, x, logits, sgate_out, E, n_in);
    ck(cudaGetLastError(), "moe_gate_shared_gate_decode");
}

template <bool BF16, bool A_F32>
__global__ __launch_bounds__(128)
void gdn_ba_fused_kernel(const uint16_t* __restrict__ wb, const uint16_t* __restrict__ wa,
                         const uint16_t* __restrict__ dt_bias, const uint16_t* __restrict__ a_log,
                         const float* __restrict__ a_neg, const float* __restrict__ x,
                         float* __restrict__ beta, float* __restrict__ gv, int n_out, int n_in) {
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int gwarp = blockIdx.x * nwarps + warp_in_block;
    const int total_warps = gridDim.x * nwarps;
    for (int row = gwarp; row < n_out; row += total_warps) {
        const uint16_t* wrb = wb + (size_t)row * n_in;
        const uint16_t* wra = wa + (size_t)row * n_in;
        float ab = 0.0f, aa = 0.0f;
        if ((n_in & 7) == 0) {
            const int vecs = n_in >> 3;
            const uint4* wvb = reinterpret_cast<const uint4*>(wrb);
            const uint4* wva = reinterpret_cast<const uint4*>(wra);
            for (int v = lane; v < vecs; v += 32) {
                const uint4 qb = wvb[v];
                const uint4 qa = wva[v];
                const float4 xa = *reinterpret_cast<const float4*>(x + (size_t)v * 8);
                const float4 xb = *reinterpret_cast<const float4*>(x + (size_t)v * 8 + 4);
                const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                const uint32_t bb[4] = {qb.x, qb.y, qb.z, qb.w};
                const uint32_t ba[4] = {qa.x, qa.y, qa.z, qa.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float b0 = BF16 ? bf16v((uint16_t)(bb[i] & 0xffffu)) : f16v((uint16_t)(bb[i] & 0xffffu));
                    const float b1 = BF16 ? bf16v((uint16_t)(bb[i] >> 16)) : f16v((uint16_t)(bb[i] >> 16));
                    const float a0 = BF16 ? bf16v((uint16_t)(ba[i] & 0xffffu)) : f16v((uint16_t)(ba[i] & 0xffffu));
                    const float a1 = BF16 ? bf16v((uint16_t)(ba[i] >> 16)) : f16v((uint16_t)(ba[i] >> 16));
                    ab = __fmaf_rn(b0, xs[2 * i], ab);
                    ab = __fmaf_rn(b1, xs[2 * i + 1], ab);
                    aa = __fmaf_rn(a0, xs[2 * i], aa);
                    aa = __fmaf_rn(a1, xs[2 * i + 1], aa);
                }
            }
        } else {
            for (int i = lane; i < n_in; i += 32) {
                const float xv = x[i];
                const float b0 = BF16 ? bf16v(wrb[i]) : f16v(wrb[i]);
                const float a0 = BF16 ? bf16v(wra[i]) : f16v(wra[i]);
                ab = __fmaf_rn(b0, xv, ab);
                aa = __fmaf_rn(a0, xv, aa);
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ab += __shfl_down_sync(0xffffffffu, ab, off);
            aa += __shfl_down_sync(0xffffffffu, aa, off);
        }
        if (lane == 0) {
            const float sigv = 1.0f / (1.0f + expf(-ab));
            beta[row] = bf16v(bf16b(sigv));
            const float xx = aa + bf16v(dt_bias[row]);
            const float sp = xx > 20.0f ? xx : log1pf(expf(xx));
            if constexpr (A_F32) gv[row] = sp * a_neg[row];
            else gv[row] = -sp * expf(bf16v(a_log[row]));
        }
    }
}

void gdn_ba_fused(const uint16_t* wb, const uint16_t* wa, bool bf16, const uint16_t* dt_bias,
                  const uint16_t* a_log, const float* x, float* beta, float* gv, int n_out,
                  int n_in, cudaStream_t s) {
    if (n_out <= 0) return;
    int warps = (n_out < 256) ? n_out : 256;
    int blocks = (warps + 3) / 4;
    if (blocks > 64) blocks = 64;
    if (bf16)
        gdn_ba_fused_kernel<true, false><<<blocks, 128, 0, s>>>(wb, wa, dt_bias, a_log, nullptr, x, beta, gv, n_out, n_in);
    else
        gdn_ba_fused_kernel<false, false><<<blocks, 128, 0, s>>>(wb, wa, dt_bias, a_log, nullptr, x, beta, gv, n_out, n_in);
    ck(cudaGetLastError(), "gdn_ba_fused");
}
void gdn_ba_fused_f32a(const uint16_t* wb, const uint16_t* wa, bool bf16,
                       const uint16_t* dt_bias, const float* a_neg, const float* x, float* beta,
                       float* gv, int n_out, int n_in, cudaStream_t s) {
    if (n_out <= 0) return;
    int warps = (n_out < 256) ? n_out : 256;
    int blocks = (warps + 3) / 4;
    if (blocks > 64) blocks = 64;
    if (bf16)
        gdn_ba_fused_kernel<true, true><<<blocks, 128, 0, s>>>(wb, wa, dt_bias, nullptr, a_neg, x, beta, gv, n_out, n_in);
    else
        gdn_ba_fused_kernel<false, true><<<blocks, 128, 0, s>>>(wb, wa, dt_bias, nullptr, a_neg, x, beta, gv, n_out, n_in);
    ck(cudaGetLastError(), "gdn_ba_fused_f32a");
}

template <bool BF16, bool A_F32>
__global__ void gdn_ba_fused_batch_kernel(const uint16_t* __restrict__ wb,
                                          const uint16_t* __restrict__ wa,
                                          const uint16_t* __restrict__ dt_bias,
                                          const uint16_t* __restrict__ a_log,
                                          const float* __restrict__ a_neg,
                                          const float* __restrict__ x, int m,
                                          float* __restrict__ beta, float* __restrict__ gv,
                                          int n_out, int n_in) {
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int gwarp = blockIdx.x * nwarps + warp_in_block;
    const int total_warps = gridDim.x * nwarps;
    for (int row = gwarp; row < n_out; row += total_warps) {
        const uint16_t* wrb = wb + (size_t)row * n_in;
        const uint16_t* wra = wa + (size_t)row * n_in;
        for (int t = 0; t < m; ++t) {
            const float* xr = x + (size_t)t * n_in;
            float ab = 0.0f, aa = 0.0f;
            if ((n_in & 7) == 0) {
                const int vecs = n_in >> 3;
                const uint4* wvb = reinterpret_cast<const uint4*>(wrb);
                const uint4* wva = reinterpret_cast<const uint4*>(wra);
                for (int v = lane; v < vecs; v += 32) {
                    const uint4 qb = wvb[v];
                    const uint4 qa = wva[v];
                    const float4 xa = *reinterpret_cast<const float4*>(xr + (size_t)v * 8);
                    const float4 xb = *reinterpret_cast<const float4*>(xr + (size_t)v * 8 + 4);
                    const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                    const uint32_t bb[4] = {qb.x, qb.y, qb.z, qb.w};
                    const uint32_t ba[4] = {qa.x, qa.y, qa.z, qa.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float b0 = BF16 ? bf16v((uint16_t)(bb[i] & 0xffffu)) : f16v((uint16_t)(bb[i] & 0xffffu));
                        const float b1 = BF16 ? bf16v((uint16_t)(bb[i] >> 16)) : f16v((uint16_t)(bb[i] >> 16));
                        const float a0 = BF16 ? bf16v((uint16_t)(ba[i] & 0xffffu)) : f16v((uint16_t)(ba[i] & 0xffffu));
                        const float a1 = BF16 ? bf16v((uint16_t)(ba[i] >> 16)) : f16v((uint16_t)(ba[i] >> 16));
                        ab = __fmaf_rn(b0, xs[2 * i], ab);
                        ab = __fmaf_rn(b1, xs[2 * i + 1], ab);
                        aa = __fmaf_rn(a0, xs[2 * i], aa);
                        aa = __fmaf_rn(a1, xs[2 * i + 1], aa);
                    }
                }
            } else {
                for (int i = lane; i < n_in; i += 32) {
                    const float xv = xr[i];
                    const float b0 = BF16 ? bf16v(wrb[i]) : f16v(wrb[i]);
                    const float a0 = BF16 ? bf16v(wra[i]) : f16v(wra[i]);
                    ab = __fmaf_rn(b0, xv, ab);
                    aa = __fmaf_rn(a0, xv, aa);
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                ab += __shfl_down_sync(0xffffffffu, ab, off);
                aa += __shfl_down_sync(0xffffffffu, aa, off);
            }
            if (lane == 0) {
                const int idx = t * n_out + row;
                const float sigv = 1.0f / (1.0f + expf(-ab));
                beta[idx] = bf16v(bf16b(sigv));
                const float xx = aa + bf16v(dt_bias[row]);
                const float sp = xx > 20.0f ? xx : log1pf(expf(xx));
                if constexpr (A_F32) gv[idx] = sp * a_neg[row];
                else gv[idx] = -sp * expf(bf16v(a_log[row]));
            }
        }
    }
}

void gdn_ba_fused_batch(const uint16_t* wb, const uint16_t* wa, bool bf16,
                        const uint16_t* dt_bias, const uint16_t* a_log, const float* x, int m,
                        float* beta, float* gv, int n_out, int n_in, cudaStream_t s) {
    if (n_out <= 0 || m <= 0) return;
    int warps = (n_out < 256) ? n_out : 256;
    int blocks = (warps + 3) / 4;
    if (blocks > 64) blocks = 64;
    if (bf16)
        gdn_ba_fused_batch_kernel<true, false><<<blocks, 128, 0, s>>>(wb, wa, dt_bias, a_log, nullptr, x, m, beta, gv, n_out, n_in);
    else
        gdn_ba_fused_batch_kernel<false, false><<<blocks, 128, 0, s>>>(wb, wa, dt_bias, a_log, nullptr, x, m, beta, gv, n_out, n_in);
    ck(cudaGetLastError(), "gdn_ba_fused_batch");
}
void gdn_ba_fused_batch_f32a(const uint16_t* wb, const uint16_t* wa, bool bf16,
                             const uint16_t* dt_bias, const float* a_neg, const float* x, int m,
                             float* beta, float* gv, int n_out, int n_in, cudaStream_t s) {
    if (n_out <= 0 || m <= 0) return;
    int warps = (n_out < 256) ? n_out : 256;
    int blocks = (warps + 3) / 4;
    if (blocks > 64) blocks = 64;
    if (bf16)
        gdn_ba_fused_batch_kernel<true, true><<<blocks, 128, 0, s>>>(wb, wa, dt_bias, nullptr, a_neg, x, m, beta, gv, n_out, n_in);
    else
        gdn_ba_fused_batch_kernel<false, true><<<blocks, 128, 0, s>>>(wb, wa, dt_bias, nullptr, a_neg, x, m, beta, gv, n_out, n_in);
    ck(cudaGetLastError(), "gdn_ba_fused_batch_f32a");
}

void expand_streams_batch(const float* emb, int m, float* streams, int H, int D, cudaStream_t s) {
    const int total = m * H * D;
    expand_streams_batch_kernel<<<(total + 255) / 256, 256, 0, s>>>(emb, streams, total, H, D);
    ck(cudaGetLastError(), "expand_streams_batch");
}

void hc_mixed_batch(const float* normed, const float* g, float* mixed, int m, int H, int D,
                    cudaStream_t s) {
    const int total = m * D;
    hc_mixed_batch_kernel<<<(total + 255) / 256, 256, 0, s>>>(normed, g, mixed, m, H, D);
    ck(cudaGetLastError(), "hc_mixed_batch");
}

__global__ void gather_rows_f32_kernel(const float* __restrict__ src, int dim,
                                       const int32_t* __restrict__ idx, float* __restrict__ dst,
                                       int n_rows) {
    const int r = blockIdx.y;
    if (r >= n_rows) return;
    const int row = idx[r];
    const float* s = src + (size_t)row * (size_t)dim;
    float* d = dst + (size_t)r * (size_t)dim;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < dim;
         i += blockDim.x * gridDim.x)
        d[i] = s[i];
}
void gather_rows_f32(const float* src, int dim, const int32_t* idx, float* dst, int n_rows,
                     cudaStream_t s) {
    if (n_rows <= 0 || dim <= 0) return;
    dim3 grid((dim + 255) / 256, n_rows, 1);
    gather_rows_f32_kernel<<<grid, 256, 0, s>>>(src, dim, idx, dst, n_rows);
    ck(cudaGetLastError(), "gather_rows_f32");
}

void hc_post_batch(const float* dinj, float* post, int m, int H, cudaStream_t s) {
    hc_post_batch_kernel<<<m, 32, 0, s>>>(dinj, post, m, H);
    ck(cudaGetLastError(), "hc_post_batch");
}

void apply_streams_batch(float* streams, const float* post, const float* y, int m, int H, int D,
                         cudaStream_t s) {
    if (m <= 0) return;
    if (H == 4 && (D % 4) == 0 && (((uintptr_t)streams | (uintptr_t)y) & 15u) == 0) {
        apply_streams_batch_fast_kernel<<<m, 256, 0, s>>>(streams, post, y, H, D);
    } else {
        const int total = m * H * D;
        apply_streams_batch_kernel<<<(total + 255) / 256, 256, 0, s>>>(streams, post, y, total, H, D);
    }
    ck(cudaGetLastError(), "apply_streams_batch");
}

void gdn_beta_g_batch(const float* b, const float* a, const uint16_t* dt_bias,
                      const uint16_t* a_log, float* beta, float* g, int m, int nv,
                      cudaStream_t s) {
    const int total = m * nv;
    gdn_beta_g_batch_kernel<false><<<(total + 127) / 128, 128, 0, s>>>(
        b, a, dt_bias, a_log, nullptr, beta, g, m, nv);
    ck(cudaGetLastError(), "gdn_beta_g_batch");
}
void gdn_beta_g_batch_f32a(const float* b, const float* a, const uint16_t* dt_bias,
                           const float* a_neg, float* beta, float* g, int m, int nv,
                           cudaStream_t s) {
    const int total = m * nv;
    gdn_beta_g_batch_kernel<true><<<(total + 127) / 128, 128, 0, s>>>(
        b, a, dt_bias, nullptr, a_neg, beta, g, m, nv);
    ck(cudaGetLastError(), "gdn_beta_g_batch_f32a");
}

void gdn_conv_chunk(const float* qkv, const uint16_t* conv_w, uint16_t* state, float* conv_out,
                    int m, int channels, int K, cudaStream_t s) {
    if (K != 4) throw std::runtime_error("gdn_conv_chunk: K must be 4");
    if (m >= 4) {
        dim3 grid((unsigned)((channels + 255) / 256), (unsigned)((m + 63) / 64), 1);
        gdn_conv_chunk_parallel_kernel<<<grid, 256, 0, s>>>(qkv, conv_w, state, conv_out, m,
                                                            channels, K);
    } else {
        gdn_conv_chunk_kernel<<<(channels + 255) / 256, 256, 0, s>>>(
            qkv, conv_w, state, conv_out, m, channels, K);
    }
    ck(cudaGetLastError(), "gdn_conv_chunk");
}

void gdn_conv_chunk_bf16(const float* qkv, const uint16_t* conv_w, uint16_t* state,
                         uint16_t* conv_out, int m, int channels, int K, cudaStream_t s) {
    if (K != 4) throw std::runtime_error("gdn_conv_chunk_bf16: K must be 4");
    gdn_conv_chunk_bf16_kernel<<<(channels + 255) / 256, 256, 0, s>>>(qkv, conv_w, state, conv_out,
                                                                       m, channels, K);
    ck(cudaGetLastError(), "gdn_conv_chunk_bf16");
}

void gdn_norm_qk_inv_bf16(const uint16_t* conv_out, float* qinv, float* kinv, int m, int nk,
                          int nv, int kd, cudaStream_t s) {
    if (m <= 0) return;
    gdn_norm_qk_inv_bf16_kernel<<<dim3(m, nk, 1), 64, 0, s>>>(conv_out, qinv, kinv, m, nk, nv, kd);
    ck(cudaGetLastError(), "gdn_norm_qk_inv_bf16");
}

void gdn_recurrence_chunk(const float* conv_out, const float* g, const float* beta, uint16_t* state,
                          float* core_out, int m, int nk, int nv, int kd, int vd,
                          bool vhead_interleaved, cudaStream_t s) {
    if (kd != 128) throw std::runtime_error("gdn_recurrence_chunk: kd must be 128");
    const int il = vhead_interleaved ? 1 : 0;
    constexpr bool v3_on = true, v2_off = false, v4_on = true;
    if (v3_on && vd == 128) {
        gdn_norm_qk_kernel<<<dim3(m, nk, 1), 64, 0, s>>>(
            const_cast<float*>(conv_out), m, nk, nv, kd);
        if (v4_on)
            gdn_recurrence_chunk_v4_kernel<<<nv, 128, 0, s>>>(conv_out, g, beta, state, core_out,
                                                             m, nk, nv, kd, vd, il);
        else
            gdn_recurrence_chunk_v3_kernel<<<nv, 128, 0, s>>>(conv_out, g, beta, state, core_out,
                                                             m, nk, nv, kd, vd, il);
    } else if (!v2_off && vd == 128) {
        gdn_recurrence_chunk_v2_kernel<<<nv, 64, 0, s>>>(conv_out, g, beta, state, core_out, m, nk,
                                                         nv, kd, vd, il);
    } else {
        gdn_recurrence_chunk_kernel<<<nv, 128, 0, s>>>(conv_out, g, beta, state, core_out, m, nk, nv,
                                                        kd, vd, il);
    }
    ck(cudaGetLastError(), "gdn_recurrence_chunk");
}

void gdn_recurrence_chunk_exact(const float* conv_out, const float* g, const float* beta,
                                uint16_t* state, float* core_out, int m, int nk, int nv, int kd,
                                int vd, bool vhead_interleaved, cudaStream_t s) {
    if (m <= 0) return;
    if (kd != 128) throw std::runtime_error("gdn_recurrence_chunk_exact: kd must be 128");
    gdn_recurrence_chunk_kernel<<<nv, 128, 0, s>>>(conv_out, g, beta, state, core_out, m, nk, nv,
                                                    kd, vd, vhead_interleaved ? 1 : 0);
    ck(cudaGetLastError(), "gdn_recurrence_chunk_exact");
}

__global__ void mtp_norm_flat_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                    int w_bf16, float* __restrict__ y, int dim, float eps,
                                    int early_round, int w_add_one) {
    __shared__ float red[8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float ss = 0.0f;
    for (int d = tid; d < dim; d += blockDim.x) ss = __fmaf_rn(x[d], x[d], ss);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int ww = 0; ww < (int)(blockDim.x >> 5); ++ww) s += red[ww];
        red[0] = rsqrt_mean(s, (float)dim, eps);
    }
    __syncthreads();
    const float rmf = red[0];
    for (int d = tid; d < dim; d += blockDim.x) {
        float xv = x[d] * rmf;
        if (early_round) xv = hval(xv);
        const float wv = (w_bf16 ? bf16v(w[d]) : f16v(w[d])) + (w_add_one ? 1.0f : 0.0f);
        y[d] = hval(xv * wv);
    }
}

void mtp_norm_flat(const float* x, const void* w, bool w_bf16, float* y, int dim, float eps,
                   bool early_round, bool w_add_one, cudaStream_t s) {
    mtp_norm_flat_kernel<<<1, 256, 0, s>>>(x, reinterpret_cast<const uint16_t*>(w), w_bf16 ? 1 : 0, y,
                                          dim, eps, early_round ? 1 : 0, w_add_one ? 1 : 0);
    ck(cudaGetLastError(), "mtp_norm_flat");
}

__global__ void mtp_norm_flat_batch_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                           int w_bf16, float* __restrict__ y, int rows, int dim,
                                           float eps, int early_round, int w_add_one) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float red[8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* xr = x + (size_t)row * dim;
    float* yr = y + (size_t)row * dim;
    float ss = 0.0f;
    for (int d = tid; d < dim; d += blockDim.x) ss = __fmaf_rn(xr[d], xr[d], ss);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int ww = 0; ww < (int)(blockDim.x >> 5); ++ww) s += red[ww];
        red[0] = rsqrt_mean(s, (float)dim, eps);
    }
    __syncthreads();
    const float rmf = red[0];
    for (int d = tid; d < dim; d += blockDim.x) {
        float xv = xr[d] * rmf;
        if (early_round) xv = hval(xv);
        const float wv = (w_bf16 ? bf16v(w[d]) : f16v(w[d])) + (w_add_one ? 1.0f : 0.0f);
        yr[d] = hval(xv * wv);
    }
}

void mtp_norm_flat_batch(const float* x, const void* w, bool w_bf16, float* y, int rows, int dim,
                         float eps, bool early_round, bool w_add_one, cudaStream_t s) {
    if (rows <= 0) return;
    mtp_norm_flat_batch_kernel<<<rows, 256, 0, s>>>(x, reinterpret_cast<const uint16_t*>(w),
        w_bf16 ? 1 : 0, y, rows, dim, eps, early_round ? 1 : 0, w_add_one ? 1 : 0);
    ck(cudaGetLastError(), "mtp_norm_flat_batch");
}

__global__ __launch_bounds__(128)
void store_kv_planar_batch_kernel(const uint16_t* __restrict__ k_rows,
                                  const uint16_t* __restrict__ v_rows,
                                  uint16_t* __restrict__ kv_map, int64_t pos0, int m, int kv_dim) {
    const int r = blockIdx.x;
    if (r >= m) return;
    const int64_t pos = pos0 + r;
    const int block = (int)(pos >> 2), loc = (int)(pos & 3);
    const size_t blk_u16 = (size_t)block * (size_t)(8 * kv_dim);
    const int nvec = kv_dim / 8;
    const int tid = threadIdx.x;
    if (tid < nvec) {
        reinterpret_cast<uint4*>(kv_map + blk_u16 + (size_t)loc * kv_dim)[tid] =
            reinterpret_cast<const uint4*>(k_rows + (size_t)r * kv_dim)[tid];
    } else if (tid < 2 * nvec) {
        reinterpret_cast<uint4*>(kv_map + blk_u16 + (size_t)(4 * kv_dim + loc * kv_dim))[tid - nvec] =
            reinterpret_cast<const uint4*>(v_rows + (size_t)r * kv_dim)[tid - nvec];
    }
    __threadfence_system();
}

void store_kv_planar_batch(const void* k_rows, const void* v_rows, void* kv_map, int64_t pos0,
                           int m, int kv_dim, cudaStream_t s) {
    if (m <= 0) return;
    if (kv_dim != 512) throw std::runtime_error("store_kv_planar_batch expects kv_dim 512");
    store_kv_planar_batch_kernel<<<m, 128, 0, s>>>(
        reinterpret_cast<const uint16_t*>(k_rows), reinterpret_cast<const uint16_t*>(v_rows),
        reinterpret_cast<uint16_t*>(kv_map), pos0, m, kv_dim);
    ck(cudaGetLastError(), "store_kv_planar_batch");
}

__global__ __launch_bounds__(128)
void store_kv_planar_batch_q8_kernel(const int8_t* __restrict__ k_rows,
                                     const int8_t* __restrict__ v_rows,
                                     const uint16_t* __restrict__ k_scales,
                                     const uint16_t* __restrict__ v_scales,
                                     uint8_t* __restrict__ kv_map, int64_t pos0, int m,
                                     int kv_dim, int kv_heads) {
    const int r = (int)blockIdx.x;
    if (r >= m) return;
    const int64_t pos = pos0 + r;
    const int block = (int)(pos >> 2), loc = (int)(pos & 3);
    const int sc = kv_heads * 8;
    const size_t block_bytes = (size_t)8 * kv_dim + (size_t)16 * sc;
    uint8_t* blk = kv_map + (size_t)block * block_bytes;
    const int nvec = kv_dim / 4;
    const int tid = (int)threadIdx.x;
    const uint32_t* ks32 = reinterpret_cast<const uint32_t*>(k_rows + (size_t)r * kv_dim);
    const uint32_t* vs32 = reinterpret_cast<const uint32_t*>(v_rows + (size_t)r * kv_dim);
    uint32_t* kd = reinterpret_cast<uint32_t*>(blk + (size_t)loc * kv_dim);
    uint32_t* vd = reinterpret_cast<uint32_t*>(blk + (size_t)4 * kv_dim + (size_t)loc * kv_dim);
    if (tid < nvec) kd[tid] = ks32[tid];
    if (tid < nvec) vd[tid] = vs32[tid];
    const size_t sbase = (size_t)8 * kv_dim + (size_t)loc * (size_t)sc * 4;
    if (tid < sc) {
        reinterpret_cast<uint16_t*>(blk + sbase)[tid] = k_scales[(size_t)r * sc + tid];
        reinterpret_cast<uint16_t*>(blk + sbase + (size_t)sc * 2)[tid] =
            v_scales[(size_t)r * sc + tid];
    }
    __threadfence_system();
}

void store_kv_planar_batch_q8(const int8_t* k_rows, const int8_t* v_rows,
                              const uint16_t* k_scales, const uint16_t* v_scales, void* kv_map,
                              int64_t pos0, int m, int kv_dim, int kv_heads, cudaStream_t s) {
    if (m <= 0) return;
    if (kv_dim != kv_heads * 256)
        throw std::runtime_error("store_kv_planar_batch_q8: bad kv shape");
    store_kv_planar_batch_q8_kernel<<<m, 128, 0, s>>>(
        k_rows, v_rows, k_scales, v_scales, reinterpret_cast<uint8_t*>(kv_map), pos0, m, kv_dim,
        kv_heads);
    ck(cudaGetLastError(), "store_kv_planar_batch_q8");
}

__global__ void ple_conv_push_kernel(uint16_t* __restrict__ state, const float* __restrict__ normed,
                                     int channels, int win) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    uint16_t* st = state + (size_t)c * win;
    for (int j = 0; j < win - 1; ++j) st[j] = st[j + 1];
    st[win - 1] = f16b(normed[c]);
}

void ple_conv_push(uint16_t* state, const float* normed, int channels, int win, cudaStream_t s) {
    ple_conv_push_kernel<<<(channels + 255) / 256, 256, 0, s>>>(state, normed, channels, win);
    ck(cudaGetLastError(), "ple_conv_push");
}

__global__ void mtp_add_broadcast_batch_kernel(const float* __restrict__ h,
                                               const float* __restrict__ emb,
                                               float* __restrict__ out, int m, int H, int D) {
    const size_t hd = (size_t)H * D;
    const size_t total = (size_t)m * hd;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        const size_t t = i / hd;
        const size_t rem = i - t * hd;
        const size_t d = rem % (size_t)D;
        out[i] = h[i] + emb[t * (size_t)D + d];
    }
}

void mtp_add_broadcast_batch(const float* h, const float* emb, float* out, int m, int H, int D,
                             cudaStream_t s) {
    if (m <= 0) return;
    const size_t total = (size_t)m * (size_t)H * (size_t)D;
    const int blocks = (int)std::min<size_t>(65535, (total + 255) / 256);
    mtp_add_broadcast_batch_kernel<<<blocks, 256, 0, s>>>(h, emb, out, m, H, D);
    ck(cudaGetLastError(), "mtp_add_broadcast_batch");
}

__global__ void capture_index_raw_rows_kernel(const float* __restrict__ qk_all, int m,
                                              int qk_stride, int ih, int id,
                                              uint16_t* __restrict__ out_rows) {
    const int r = blockIdx.x, d = threadIdx.x;
    if (r >= m || d >= id) return;
    out_rows[(size_t)r * id + d] =
        f16b(qk_all[(size_t)r * qk_stride + (size_t)ih * id + d]);
}

void capture_index_raw_rows(const float* qk_all, int m, int qk_stride, int ih, int id,
                            uint16_t* out_rows, cudaStream_t s) {
    if (m <= 0) return;
    capture_index_raw_rows_kernel<<<m, 128, 0, s>>>(qk_all, m, qk_stride, ih, id, out_rows);
    ck(cudaGetLastError(), "capture_index_raw_rows");
}

__global__ void restore_index_raw_slots_kernel(const uint16_t* __restrict__ rows, int k,
                                               int64_t pos0, int cr, int id,
                                               uint16_t* __restrict__ raw_block) {
    const int t = blockIdx.x, d = threadIdx.x;
    if (t >= k || d >= id) return;
    const int slot = (int)((pos0 + t) % cr);
    raw_block[(size_t)slot * id + d] = rows[(size_t)t * id + d];
}

void restore_index_raw_slots(const uint16_t* rows, int k, int64_t pos0, int cr, int id,
                             uint16_t* raw_block, cudaStream_t s) {
    if (k <= 0) return;
    restore_index_raw_slots_kernel<<<k, 128, 0, s>>>(rows, k, pos0, cr, id, raw_block);
    ck(cudaGetLastError(), "restore_index_raw_slots");
}

__global__ void mtp_add_broadcast_kernel(const float* __restrict__ h, const float* __restrict__ emb,
                                         float* __restrict__ out, int rows, int dim) {
    const int total = rows * dim;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int)gridDim.x * blockDim.x) {
        const int r = i / dim, d = i - r * dim;
        out[i] = h[i] + emb[d];
    }
}

void mtp_add_broadcast(const float* h, const float* emb, float* out, int rows, int dim,
                       cudaStream_t s) {
    const int total = rows * dim;
    const int blocks = (total + 255) / 256;
    mtp_add_broadcast_kernel<<<blocks, 256, 0, s>>>(h, emb, out, rows, dim);
    ck(cudaGetLastError(), "mtp_add_broadcast");
}

void qsa_q_prep_batch(const float* qg_all, float* qrope_all, float* gg_all,
                      const void* q_norm, bool norm_bf16, int64_t pos0, int m, int qh,
                      float eps, const float* inv_freq, const int32_t* mrope, cudaStream_t s) {
    if (m <= 0) return;
    dim3 grid((unsigned)m, (unsigned)qh, 1);
    if (norm_bf16)
        qsa_q_prep_batch_kernel<true><<<grid, 128, 0, s>>>(qg_all, qrope_all, gg_all,
            reinterpret_cast<const uint16_t*>(q_norm), pos0, eps, inv_freq, mrope);
    else
        qsa_q_prep_batch_kernel<false><<<grid, 128, 0, s>>>(qg_all, qrope_all, gg_all,
            reinterpret_cast<const uint16_t*>(q_norm), pos0, eps, inv_freq, mrope);
    ck(cudaGetLastError(), "qsa_q_prep_batch");
}

void qsa_kv_prep_batch(const float* kp_all, const float* vp_all, const void* k_norm,
                       bool norm_bf16, void* k_dst, void* v_dst, int64_t pos0, int m, int kvh,
                       int kv_dim, float eps, const float* inv_freq, const int32_t* mrope,
                       cudaStream_t s) {
    if (m <= 0) return;
    dim3 grid((unsigned)m, (unsigned)kvh, 1);
    if (norm_bf16)
        qsa_kv_prep_batch_kernel<true><<<grid, 128, 0, s>>>(kp_all, vp_all,
            reinterpret_cast<const uint16_t*>(k_norm), reinterpret_cast<uint16_t*>(k_dst),
            reinterpret_cast<uint16_t*>(v_dst), pos0, kv_dim, eps, inv_freq, mrope);
    else
        qsa_kv_prep_batch_kernel<false><<<grid, 128, 0, s>>>(kp_all, vp_all,
            reinterpret_cast<const uint16_t*>(k_norm), reinterpret_cast<uint16_t*>(k_dst),
            reinterpret_cast<uint16_t*>(v_dst), pos0, kv_dim, eps, inv_freq, mrope);
    ck(cudaGetLastError(), "qsa_kv_prep_batch");
}

void qsa_pool_batch(const float* qk_all, const void* raw_old, const void* k_layernorm,
                    bool norm_bf16, void* pooled, int64_t pos0, int64_t bi_first, int64_t nb_done,
                    int qk_stride, int ih, float eps, const float* inv_freq,
                    const int32_t* mrope, cudaStream_t s) {
    if (nb_done <= 0) return;
    if (norm_bf16)
        qsa_pool_batch_kernel<true><<<(unsigned)nb_done, 128, 0, s>>>(qk_all,
            reinterpret_cast<const uint16_t*>(raw_old),
            reinterpret_cast<const uint16_t*>(k_layernorm), reinterpret_cast<uint16_t*>(pooled),
            pos0, bi_first, qk_stride, ih, eps, inv_freq, mrope);
    else
        qsa_pool_batch_kernel<false><<<(unsigned)nb_done, 128, 0, s>>>(qk_all,
            reinterpret_cast<const uint16_t*>(raw_old),
            reinterpret_cast<const uint16_t*>(k_layernorm), reinterpret_cast<uint16_t*>(pooled),
            pos0, bi_first, qk_stride, ih, eps, inv_freq, mrope);
    ck(cudaGetLastError(), "qsa_pool_batch");
}

void qsa_raw_tail(const float* qk_all, void* raw_block, int64_t pos0, int m, int cr,
                  int qk_stride, int ih, cudaStream_t s) {
    if (m <= 0) return;
    const int ntail = m < cr ? m : cr;
    qsa_raw_tail_kernel<<<ntail, 128, 0, s>>>(qk_all, reinterpret_cast<uint16_t*>(raw_block),
                                             pos0, m, cr, qk_stride, ih);
    ck(cudaGetLastError(), "qsa_raw_tail");
}

void qsa_index_q_prep(const float* qk_all, const void* q_layernorm, bool norm_bf16,
                      float* qidx_base, int64_t pos0, int t0, int rows, int qk_stride, int ih,
                      int id, float eps, const float* inv_freq, const int32_t* mrope,
                      cudaStream_t s) {
    if (rows <= 0) return;
    dim3 grid((unsigned)rows, (unsigned)ih, 1);
    if (norm_bf16)
        qsa_index_q_prep_kernel<true><<<grid, 128, 0, s>>>(qk_all,
            reinterpret_cast<const uint16_t*>(q_layernorm), qidx_base, pos0, t0, qk_stride, ih,
            id, eps, inv_freq, mrope);
    else
        qsa_index_q_prep_kernel<false><<<grid, 128, 0, s>>>(qk_all,
            reinterpret_cast<const uint16_t*>(q_layernorm), qidx_base, pos0, t0, qk_stride, ih,
            id, eps, inv_freq, mrope);
    ck(cudaGetLastError(), "qsa_index_q_prep");
}

void qsa_batch_attention(const float* qrope, const uint16_t* k_buf, const uint16_t* v_buf,
                         const int32_t* indices, const int32_t* ntok, int m, int nmax,
                         float* o_pre, float* tmp_probs, int kv_dim, cudaStream_t s) {
    if (kv_dim != 512) throw std::runtime_error("qsa_batch_attention: expected kv_dim 512");
    constexpr bool aprof = false;
    const float scale = 1.0f / sqrtf(256.0f);
    auto apnow = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    if (aprof) { cudaStreamSynchronize(s); a0 = apnow(); }
    const int split = (m <= 64) ? 8 : ((m <= 128) ? 4 : 2);
    qsa_batch_scores_kernel<<<dim3(m, split, 1), 64, 0, s>>>(qrope, k_buf, indices, ntok, m, nmax,
                                                              tmp_probs, kv_dim, scale, split);
    ck(cudaGetLastError(), "qsa_batch_scores");
    if (aprof) { cudaStreamSynchronize(s); a1 = apnow(); }
    qsa_batch_softmax_kernel<false><<<dim3(m, 16, 1), 256, 0, s>>>(
        tmp_probs, nullptr, ntok, m, nmax);
    ck(cudaGetLastError(), "qsa_batch_softmax");
    if (aprof) { cudaStreamSynchronize(s); a2 = apnow(); }
    qsa_batch_pv_kernel<<<dim3(m, 2, 1), 256, 0, s>>>(tmp_probs, v_buf, indices, ntok, m, nmax,
                                                      o_pre, kv_dim);
    ck(cudaGetLastError(), "qsa_batch_pv");
    if (aprof) {
        cudaStreamSynchronize(s); a3 = apnow();
        std::fprintf(stderr, "qsa_attn[m=%d]: scores=%.4f softmax=%.4f pv=%.4f total=%.4f\n",
                     m, a1 - a0, a2 - a1, a3 - a2, a3 - a0);
    }
}

static void qsa_batch_scores_q8_tc_halfout(const float* qrope, const int8_t* kq_buf,
                                           const uint16_t* k_scale_bits, const int32_t* indices,
                                           const int32_t* ntok, int m, int nmax, void* scores_half,
                                           int kv_dim, float scale, int split, int kv_heads,
                                           cudaStream_t s);
void qsa_batch_attention_q8(const float* qrope, const int8_t* kq_buf, const uint16_t* k_scale,
                            const int8_t* vq_buf, const uint16_t* v_scale, const int32_t* indices,
                            const int32_t* ntok, int m, int nmax, float* o_pre, float* tmp_probs,
                            void* tmp_probs_half, int kv_dim, int kv_heads, cudaStream_t s) {
    if (kv_dim != 512 || kv_heads != 2)
        throw std::runtime_error("qsa_batch_attention_q8: expected kv_dim 512, kv_heads 2");
    constexpr bool aprof = false;
    const float scale = 1.0f / sqrtf(256.0f);
    const int split = (m <= 64) ? 8 : ((m <= 128) ? 4 : 2);
    auto apnow = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    constexpr bool pv_scalar = false, pv_dense_tc = false;
    const bool use_tc = !pv_scalar && tmp_probs_half != nullptr &&
                        (indices != nullptr || pv_dense_tc);
    const bool half_scores = use_tc && indices != nullptr;
    if (aprof) { cudaStreamSynchronize(s); a0 = apnow(); }
    if (half_scores) {
        qsa_batch_scores_q8_tc_halfout(qrope, kq_buf, k_scale, indices, ntok, m, nmax,
                                       tmp_probs_half, kv_dim, scale, split, kv_heads, s);
    } else {
        qsa_batch_scores_q8_tc(qrope, kq_buf, k_scale, indices, ntok, m, nmax, tmp_probs, kv_dim,
                               scale, split, kv_heads, s);
    }
    ck(cudaGetLastError(), "qsa_batch_scores_q8_tc_call");
    if (aprof) { cudaStreamSynchronize(s); a1 = apnow(); }
    if (half_scores) {
        qsa_batch_softmax_kernel<true, true><<<dim3(m, 16, 1), 256, 0, s>>>(
            nullptr, tmp_probs_half, ntok, m, nmax);
        ck(cudaGetLastError(), "qsa_batch_softmax");
        if (aprof) { cudaStreamSynchronize(s); a2 = apnow(); }
        qsa_batch_pv_q8_tc_kernel<<<dim3(m, 2, 1), 256, 0, s>>>(
            reinterpret_cast<const __half*>(tmp_probs_half), vq_buf, v_scale, indices, ntok, m,
            nmax, o_pre, kv_dim, kv_heads);
    } else if (use_tc) {
        qsa_batch_softmax_kernel<true><<<dim3(m, 16, 1), 256, 0, s>>>(
            tmp_probs, tmp_probs_half, ntok, m, nmax);
        ck(cudaGetLastError(), "qsa_batch_softmax");
        if (aprof) { cudaStreamSynchronize(s); a2 = apnow(); }
        qsa_batch_pv_q8_tc_kernel<<<dim3(m, 2, 1), 256, 0, s>>>(
            reinterpret_cast<const __half*>(tmp_probs_half), vq_buf, v_scale, indices, ntok, m,
            nmax, o_pre, kv_dim, kv_heads);
    } else {
        qsa_batch_softmax_kernel<false><<<dim3(m, 16, 1), 256, 0, s>>>(
            tmp_probs, nullptr, ntok, m, nmax);
        ck(cudaGetLastError(), "qsa_batch_softmax");
        if (aprof) { cudaStreamSynchronize(s); a2 = apnow(); }
        qsa_batch_pv_q8_kernel<<<dim3(m, 2, 1), 128, 0, s>>>(
            tmp_probs, vq_buf, v_scale, indices, ntok, m, nmax, o_pre, kv_dim, kv_heads);
    }
    ck(cudaGetLastError(), "qsa_batch_pv_q8");
    if (aprof) {
        cudaStreamSynchronize(s); a3 = apnow();
        std::fprintf(stderr, "qsa_attn_q8[m=%d]: scores=%.4f softmax=%.4f pv=%.4f total=%.4f\n",
                     m, a1 - a0, a2 - a1, a3 - a2, a3 - a0);
    }
}

void qsa_batch_scores_q8_tc(const float* qrope, const int8_t* kq_buf, const float* k_scale,
                            const int32_t* indices, const int32_t* ntok, int m, int nmax,
                            float* scores, int kv_dim, float scale, int split, int kv_heads,
                            cudaStream_t s) {
    if (m <= 0) return;
    if (kv_dim != 512 || kv_heads != 2)
        throw std::runtime_error("qsa_batch_scores_q8_tc: expected kv_dim 512, kv_heads 2");
    static bool carveout_set = false;
    if (!carveout_set) {
        cudaFuncSetAttribute(qsa_batch_scores_q8_tc_kernel<float, 3, false>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(qsa_batch_scores_q8_tc_kernel<float, 3, true>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        ck(cudaGetLastError(), "qsa_batch_scores_q8_tc carveout");
        carveout_set = true;
    }
    dim3 grid((unsigned)m, (unsigned)split, (unsigned)kv_heads);
    dim3 block(128, 1, 1);
    if (scores && false) {}
    qsa_batch_scores_q8_tc_kernel<float, 3, false><<<grid, block, 0, s>>>(
        qrope, kq_buf, k_scale, indices, ntok, m, nmax, scores, kv_dim, scale, split, kv_heads);
    ck(cudaGetLastError(), "qsa_batch_scores_q8_tc");
}

void qsa_batch_scores_q8_tc(const float* qrope, const int8_t* kq_buf, const uint16_t* k_scale_bits,
                            const int32_t* indices, const int32_t* ntok, int m, int nmax,
                            float* scores, int kv_dim, float scale, int split, int kv_heads,
                            cudaStream_t s) {
    if (m <= 0) return;
    if (kv_dim != 512 || kv_heads != 2)
        throw std::runtime_error("qsa_batch_scores_q8_tc: expected kv_dim 512, kv_heads 2");
    static bool carveout_set = false;
    if (!carveout_set) {
        cudaFuncSetAttribute(qsa_batch_scores_q8_tc_kernel<__half, 3, false>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(qsa_batch_scores_q8_tc_kernel<__half, 3, true>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        ck(cudaGetLastError(), "qsa_batch_scores_q8_tc half carveout");
        carveout_set = true;
    }
    dim3 grid((unsigned)m, (unsigned)split, (unsigned)kv_heads);
    dim3 block(128, 1, 1);
    qsa_batch_scores_q8_tc_kernel<__half, 3, false><<<grid, block, 0, s>>>(
        qrope, kq_buf, reinterpret_cast<const __half*>(k_scale_bits), indices, ntok, m, nmax,
        scores, kv_dim, scale, split, kv_heads);
    ck(cudaGetLastError(), "qsa_batch_scores_q8_tc half");
}

static void qsa_batch_scores_q8_tc_halfout(const float* qrope, const int8_t* kq_buf,
                                           const uint16_t* k_scale_bits, const int32_t* indices,
                                           const int32_t* ntok, int m, int nmax, void* scores_half,
                                           int kv_dim, float scale, int split, int kv_heads,
                                           cudaStream_t s) {
    if (m <= 0) return;
    if (kv_dim != 512 || kv_heads != 2)
        throw std::runtime_error("qsa_batch_scores_q8_tc_halfout: expected kv_dim 512, kv_heads 2");
    static bool carveout_set = false;
    if (!carveout_set) {
        cudaFuncSetAttribute(qsa_batch_scores_q8_tc_kernel<__half, 3, true>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(qsa_batch_scores_q8_tc_kernel<__half, 3, false>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        ck(cudaGetLastError(), "qsa_batch_scores_q8_tc_halfout half carveout");
        carveout_set = true;
    }
    dim3 grid((unsigned)m, (unsigned)split, (unsigned)kv_heads);
    dim3 block(128, 1, 1);
    qsa_batch_scores_q8_tc_kernel<__half, 3, true><<<grid, block, 0, s>>>(
        qrope, kq_buf, reinterpret_cast<const __half*>(k_scale_bits), indices, ntok, m, nmax,
        reinterpret_cast<float*>(scores_half), kv_dim, scale, split, kv_heads);
    ck(cudaGetLastError(), "qsa_batch_scores_q8_tc_halfout half");
}

__global__ void set_int_kernel(int32_t* p, int v) { if (blockIdx.x == 0 && threadIdx.x == 0) *p = v; }

void qsa_batch_attention_decode(const float* qrope, const uint16_t* k_buf, const uint16_t* v_buf,
                                const int32_t* indices, int n_tokens, float* o_pre,
                                float* tmp_probs, int kv_dim, int32_t* ntok_dev,
                                cudaStream_t s) {
    if (kv_dim != 512) throw std::runtime_error("qsa_batch_attention_decode: expected kv_dim 512");
    constexpr int nmax = 2060;
    set_int_kernel<<<1, 1, 0, s>>>(ntok_dev, n_tokens);
    const float scale = 1.0f / sqrtf(256.0f);
    qsa_batch_scores_kernel<<<dim3(1, 1, 1), 64, 0, s>>>(qrope, k_buf, indices, ntok_dev, 1, nmax,
                                                          tmp_probs, kv_dim, scale, 1);
    ck(cudaGetLastError(), "qsa_decode_scores");
    qsa_batch_softmax_kernel<false><<<dim3(1, 16, 1), 256, 0, s>>>(
        tmp_probs, nullptr, ntok_dev, 1, nmax);
    ck(cudaGetLastError(), "qsa_decode_softmax");
    qsa_batch_pv_kernel<<<dim3(1, 2, 1), 256, 0, s>>>(tmp_probs, v_buf, indices, ntok_dev, 1, nmax,
                                                      o_pre, kv_dim);
    ck(cudaGetLastError(), "qsa_decode_pv");
}

void ple_decode_rows(const uint16_t* raw_rows, const int32_t* row_to_uniq,
                     const uint16_t* mul1_table, const uint16_t* head_bias, float* emb,
                     int total_rows, int row_bytes, int num_heads, cudaStream_t s) {
    if (total_rows <= 0) return;
    if (row_bytes % 2 != 0) throw std::runtime_error("ple_decode_rows: bad row_bytes");
    ple_decode_rows_kernel<<<total_rows, 128, 0, s>>>(raw_rows, row_to_uniq, mul1_table, head_bias,
                                                     emb, total_rows, row_bytes / 2, 128, num_heads);
    ck(cudaGetLastError(), "ple_decode_rows");
}

void ple_gate_batch(const float* key_n, const float* query_n, const float* value, float* gated,
                    int m, int H, int D, float gate_scale, cudaStream_t s) {
    if (m <= 0) return;
    ple_gate_batch_kernel<<<m * H, 256, 0, s>>>(key_n, query_n, value, gated, m, H, D, gate_scale);
    ck(cudaGetLastError(), "ple_gate_batch");
}

void ple_conv_chunk(const uint16_t* conv_w, uint16_t* state, const float* normed,
                    const float* gated, float* streams, int m, int channels, int win, int dil,
                    cudaStream_t s) {
    if (m <= 0) return;
    ple_conv_chunk_kernel<<<(channels + 255) / 256, 256, 0, s>>>(conv_w, state, normed, gated,
                                                               streams, m, channels, win, dil);
    ck(cudaGetLastError(), "ple_conv_chunk");
}

void moe_route_batch(const float* logits, int m, int E, int K, int32_t* sel, float* rw,
                     cudaStream_t s) {
    if (E > 256 || K > 64) throw std::runtime_error("moe_route_batch: E/K out of range");
    moe_route_batch_kernel<<<(m + 127) / 128, 128, 0, s>>>(logits, m, E, K, sel, rw);
    ck(cudaGetLastError(), "moe_route_batch");
}

void silu_mul_f32_to_f16(const float* gate, const float* up, uint16_t* dst16, int64_t n,
                         cudaStream_t s) {
    if (n <= 0) return;
    const int64_t pairs = (n + 1) / 2;
    const int64_t blocks = (pairs + 255) / 256;
    const int grid = (int)(blocks > 65535 ? 65535 : blocks);
    silu_mul_f32_to_f16_kernel<<<grid, 256, 0, s>>>(gate, up, dst16, n);
    ck(cudaGetLastError(), "silu_mul_f32_to_f16");
}

void moe_init_shared_output(const float* shared_down, const float* shared_logit, float* out,
                            int m, int H, cudaStream_t s) {
    if (m <= 0 || H <= 0) return;
    const int total = m * H;
    moe_init_shared_kernel<<<(total + 255) / 256, 256, 0, s>>>(shared_down, shared_logit, out, m,
                                                               H);
    ck(cudaGetLastError(), "moe_init_shared_output");
}

void moe_scatter_add_group(const float* dy, const int32_t* tok_ids, const int32_t* tok_ptr,
                           const int32_t* ent_row, const float* ent_w, float* out, int H,
                           int ntok, cudaStream_t s) {
    if (ntok <= 0) return;
    moe_scatter_add_group_kernel<<<ntok, 256, 0, s>>>(dy, tok_ids, tok_ptr, ent_row, ent_w, out,
                                                      H, ntok);
    ck(cudaGetLastError(), "moe_scatter_add_group");
}

void moe_apply_streams(const float* y, float* streams, const float* post, int m, int H,
                       int nstreams, cudaStream_t s) {
    if (m <= 0 || H <= 0) return;
    const int total = m * H;
    moe_apply_streams_kernel<<<(total + 255) / 256, 256, 0, s>>>(y, streams, post, m, H, nstreams);
    ck(cudaGetLastError(), "moe_apply_streams");
}

void moe_weighted_finalize_chunk(const float* dy_all, const int32_t* sel_assign, const float* rw,
                                 const float* shared_down, const float* shared_logit, float* out,
                                 int m, int H, int K, cudaStream_t s) {
    const int total = m * H;
    moe_weighted_finalize_chunk_kernel<<<(total + 255) / 256, 256, 0, s>>>(
        dy_all, sel_assign, rw, shared_down, shared_logit, out, m, H, K);
    ck(cudaGetLastError(), "moe_weighted_finalize_chunk");
}

void moe_weighted_finalize_chunk_half(const void* dy_all_half, const int32_t* sel_assign,
                                      const float* rw, const float* shared_down,
                                      const float* shared_logit, float* out, int m, int H, int K,
                                      cudaStream_t s) {
    const int total = m * H;
    moe_weighted_finalize_half_kernel<<<(total + 255) / 256, 256, 0, s>>>(
        reinterpret_cast<const __half*>(dy_all_half), sel_assign, rw, shared_down, shared_logit,
        out, m, H, K);
    ck(cudaGetLastError(), "moe_weighted_finalize_chunk_half");
}

void moe_weighted_finalize_apply(const void* dy_all, bool dy_half, const int32_t* sel_assign,
                                 const float* rw, const float* shared_down,
                                 const float* shared_logit, float* out, float* streams,
                                 const float* post, int m, int H, int K, int nstreams,
                                 cudaStream_t s) {
    const int total = m * H;
    if (dy_half)
        moe_finalize_apply_kernel<true><<<(total + 255) / 256, 256, 0, s>>>(
            dy_all, sel_assign, rw, shared_down, shared_logit, out, streams, post, m, H, K,
            nstreams);
    else
        moe_finalize_apply_kernel<false><<<(total + 255) / 256, 256, 0, s>>>(
            dy_all, sel_assign, rw, shared_down, shared_logit, out, streams, post, m, H, K,
            nstreams);
    ck(cudaGetLastError(), "moe_weighted_finalize_apply");
}


// ============================================================================
// HC tensor-core kernels (sm_89): fixed H=4, D=2048, rank=256.
// ============================================================================
namespace hc_tc_impl {

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr,
                                               int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr),
                 "l"(gmem_ptr), "r"(src_bytes)
                 : "memory");
}
__device__ __forceinline__ void cp_async_commit_group() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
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
__device__ __forceinline__ void mma_m16n8k16_f16(uint32_t (&d)[2], const uint32_t (&a)[4],
                                                 const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void stcs_f32x2(float* ptr, float x, float y) {
    asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};\n" ::"l"(ptr), "f"(x), "f"(y)
                 : "memory");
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
__device__ __forceinline__ float hc_hval(float v) {
    return __half2float(__float2half_rn(v));
}
__global__ void bf16_to_fp16_vec8_kernel(half* __restrict__ dst,
                                         const __nv_bfloat16* __restrict__ src, int num_elems) {
    const int idx8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int n8 = num_elems >> 3;
    if (idx8 >= n8) return;
    const uint4 v = __ldcs(reinterpret_cast<const uint4*>(src) + idx8);
    const uint32_t words[4] = {v.x, v.y, v.z, v.w};
    uint32_t out[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 b2;
        std::memcpy(&b2, &words[i], sizeof(b2));
        const float2 f2 = __bfloat1622float2(b2);
        const __half2 h2 = __float22half2_rn(f2);
        std::memcpy(&out[i], &h2, sizeof(h2));
    }
    reinterpret_cast<uint4*>(dst)[idx8] = make_uint4(out[0], out[1], out[2], out[3]);
}

template <bool FAST_SIG = false>
struct EpilogueSiluDivHalf {
    half* __restrict__ out;
    float inv_h;
    __device__ __forceinline__ void store_pair(int row, int col0, int N, float x0, float x1) const {
        const float t0 = x0 * inv_h, t1 = x1 * inv_h;
        float y0, y1;
        if constexpr (FAST_SIG) {
            y0 = __fdividef(t0, 1.0f + __expf(-t0));
            y1 = __fdividef(t1, 1.0f + __expf(-t1));
        } else {
            y0 = t0 / (1.0f + expf(-t0));
            y1 = t1 / (1.0f + expf(-t1));
        }
        *reinterpret_cast<half2*>(out + (size_t)row * N + col0) = __floats2half2_rn(y0, y1);
    }
};

template <bool USE_FP16_ACCUM, typename Epilogue>
__global__ __launch_bounds__(128, 2)
void gemm_f16_tc_64x64x64_kernel(const half* __restrict__ A, const half* __restrict__ B,
                                 Epilogue epilogue, int M, int N, int K) {
    extern __shared__ __align__(16) unsigned char smem_dyn[];
    half (&smem_A)[3][64][64] = *reinterpret_cast<half (*)[3][64][64]>(smem_dyn);
    half (&smem_B)[3][64][64] = *reinterpret_cast<half (*)[3][64][64]>(smem_dyn +
                                                                      3 * 64 * 64 * 2);
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int row_base = (int)blockIdx.y * 64;
    const int n_base = (int)blockIdx.x * 64;
    const int k_tiles = K >> 6;
    float acc_f32[2][4][4] = {};
    uint32_t acc_f16[2][4][2] = {};
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        if (s < k_tiles) {
            cp_async_tile_64x64(smem_A[s], A, M, K, row_base, s * 64, tid);
            cp_async_tile_64x64(smem_B[s], B, N, K, n_base, s * 64, tid);
        }
        cp_async_commit_group();
    }
    const int a_lane_row = (lane & 15);
    const int a_lane_c = (lane >> 4);
    const int b_lane_row = ((lane >> 4) << 3) + (lane & 7);
    const int b_lane_c = (lane >> 3) & 1;
    for (int kt = 0; kt < k_tiles; ++kt) {
        cp_async_wait_group<1>();
        __syncthreads();
        const int stage = kt % 3;
        const int next_kt = kt + 2;
        if (kt + 1 < k_tiles) {
            if (next_kt < k_tiles) {
                const int nxt_stage = next_kt % 3;
                cp_async_tile_64x64(smem_A[nxt_stage], A, M, K, row_base, next_kt * 64, tid);
                cp_async_tile_64x64(smem_B[nxt_stage], B, N, K, n_base, next_kt * 64, tid);
            }
            cp_async_commit_group();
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
                            smem_u32(&smem_A[stage][ar][ac * 8]));
            }
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int br = warp_n * 32 + np * 16 + b_lane_row;
                const int bc = swizzle_chunk(br, c0 + b_lane_c);
                ldmatrix_x4(b_frag[np * 2 + 0][0], b_frag[np * 2 + 0][1], b_frag[np * 2 + 1][0],
                            b_frag[np * 2 + 1][1], smem_u32(&smem_B[stage][br][bc * 8]));
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    if constexpr (USE_FP16_ACCUM) {
                        mma_m16n8k16_f16(acc_f16[mi][ni], a_frag[mi], b_frag[ni]);
                    } else {
                        mma_m16n8k16_f32(acc_f32[mi][ni], a_frag[mi], b_frag[ni]);
                    }
                }
            }
        }
        if constexpr (USE_FP16_ACCUM) {
            if (((kt & 7) == 7) || (kt == k_tiles - 1)) {
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const __half2 h01 = *reinterpret_cast<const __half2*>(&acc_f16[mi][ni][0]);
                        const __half2 h23 = *reinterpret_cast<const __half2*>(&acc_f16[mi][ni][1]);
                        const float2 f01 = __half22float2(h01);
                        const float2 f23 = __half22float2(h23);
                        acc_f32[mi][ni][0] += f01.x;
                        acc_f32[mi][ni][1] += f01.y;
                        acc_f32[mi][ni][2] += f23.x;
                        acc_f32[mi][ni][3] += f23.y;
                        acc_f16[mi][ni][0] = 0u;
                        acc_f16[mi][ni][1] = 0u;
                    }
                }
            }
        }
    }
    cp_async_wait_group<0>();
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = row_base + warp_m * 32 + mi * 16 + gid;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col0 = n_base + warp_n * 32 + ni * 8 + tid4 * 2;
            if (col0 < N) {
                if (r0 < M) epilogue.store_pair(r0, col0, N, acc_f32[mi][ni][0], acc_f32[mi][ni][1]);
                if (r1 < M) epilogue.store_pair(r1, col0, N, acc_f32[mi][ni][2], acc_f32[mi][ni][3]);
            }
        }
    }
}

template <int ROWS>
__device__ __forceinline__ void cp_async_tile_rows_256(half (*smem_tile)[64],
                                                       const half* __restrict__ src, int rows_limit,
                                                       int stride, int row_base, int col_base,
                                                       int tid) {
    constexpr int kIters = ROWS / 32;
    const int c = tid & 7;
    const int r_lane = tid >> 3;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int lr = it * 32 + r_lane;
        const int gr = row_base + lr;
        const bool valid = (gr < rows_limit);
        const int sc = swizzle_chunk(lr, c);
        const half* gptr = valid ? (src + (size_t)gr * stride + col_base + c * 8) : src;
        cp_async_cg_16(smem_u32(&smem_tile[lr][sc * 8]), gptr, valid ? 16 : 0);
    }
}

// 64x128x64 HC down projection (256 threads, double-buffered cp.async): halves the repeated
// normed A reads compared with the 64x64 tile while keeping the same per-output K accumulation
// order. The smaller 48 KiB shared footprint allows two resident blocks per SM.
template <bool USE_FP16_ACCUM, typename Epilogue>
__global__ __launch_bounds__(256, 2)
void gemm_f16_tc_64x128x64_kernel(const half* __restrict__ A, const half* __restrict__ B,
                                  Epilogue epilogue, int M, int N, int K) {
    extern __shared__ __align__(16) unsigned char smem_dyn[];
    half (&smem_A)[2][64][64] = *reinterpret_cast<half (*)[2][64][64]>(smem_dyn);
    half (&smem_B)[2][128][64] = *reinterpret_cast<half (*)[2][128][64]>(smem_dyn +
                                                                        2 * 64 * 64 * 2);
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 2;
    const int warp_n = warp_id & 3;
    const int row_base = (int)blockIdx.y * 64;
    const int n_base = (int)blockIdx.x * 128;
    const int k_tiles = K >> 6;
    float acc_f32[2][4][4] = {};
    uint32_t acc_f16[2][4][2] = {};
    if (k_tiles > 0) {
        cp_async_tile_rows_256<64>(&smem_A[0][0], A, M, K, row_base, 0, tid);
        cp_async_tile_rows_256<128>(&smem_B[0][0], B, N, K, n_base, 0, tid);
    }
    cp_async_commit_group();
    const int a_lane_row = (lane & 15);
    const int a_lane_c = (lane >> 4);
    const int b_lane_row = ((lane >> 4) << 3) + (lane & 7);
    const int b_lane_c = (lane >> 3) & 1;
    for (int kt = 0; kt < k_tiles; ++kt) {
        cp_async_wait_group<0>();
        __syncthreads();
        const int stage = kt & 1;
        if (kt + 1 < k_tiles) {
            const int nxt_stage = stage ^ 1;
            cp_async_tile_rows_256<64>(&smem_A[nxt_stage][0], A, M, K, row_base,
                                       (kt + 1) * 64, tid);
            cp_async_tile_rows_256<128>(&smem_B[nxt_stage][0], B, N, K, n_base,
                                        (kt + 1) * 64, tid);
            cp_async_commit_group();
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
                            smem_u32(&smem_A[stage][ar][ac * 8]));
            }
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int br = warp_n * 32 + np * 16 + b_lane_row;
                const int bc = swizzle_chunk(br, c0 + b_lane_c);
                ldmatrix_x4(b_frag[np * 2 + 0][0], b_frag[np * 2 + 0][1], b_frag[np * 2 + 1][0],
                            b_frag[np * 2 + 1][1], smem_u32(&smem_B[stage][br][bc * 8]));
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    if constexpr (USE_FP16_ACCUM) {
                        mma_m16n8k16_f16(acc_f16[mi][ni], a_frag[mi], b_frag[ni]);
                    } else {
                        mma_m16n8k16_f32(acc_f32[mi][ni], a_frag[mi], b_frag[ni]);
                    }
                }
            }
        }
        if constexpr (USE_FP16_ACCUM) {
            if (((kt & 7) == 7) || (kt == k_tiles - 1)) {
#pragma unroll
                for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const __half2 h01 = *reinterpret_cast<const __half2*>(&acc_f16[mi][ni][0]);
                        const __half2 h23 = *reinterpret_cast<const __half2*>(&acc_f16[mi][ni][1]);
                        const float2 f01 = __half22float2(h01);
                        const float2 f23 = __half22float2(h23);
                        acc_f32[mi][ni][0] += f01.x;
                        acc_f32[mi][ni][1] += f01.y;
                        acc_f32[mi][ni][2] += f23.x;
                        acc_f32[mi][ni][3] += f23.y;
                        acc_f16[mi][ni][0] = 0u;
                        acc_f16[mi][ni][1] = 0u;
                    }
            }
        }
    }
    cp_async_wait_group<0>();
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = row_base + warp_m * 32 + mi * 16 + gid;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col0 = n_base + warp_n * 32 + ni * 8 + tid4 * 2;
            if (col0 < N) {
                if (r0 < M) epilogue.store_pair(r0, col0, N, acc_f32[mi][ni][0], acc_f32[mi][ni][1]);
                if (r1 < M) epilogue.store_pair(r1, col0, N, acc_f32[mi][ni][2], acc_f32[mi][ni][3]);
            }
        }
    }
}

template <bool USE_FP16_ACCUM, bool ROUND_HVAL_FP16 = true, bool FAST_SIG = false>
__global__ __launch_bounds__(128, 2)
void hc_up_mixed_tc_kernel(const half* __restrict__ dm_16, const half* __restrict__ up_16,
                           const half* __restrict__ normed_16, float* __restrict__ mixed_out,
                           int m_sub, int D) {
    constexpr int K = 256;
    constexpr int H = 4;
    extern __shared__ __align__(16) unsigned char smem_dyn[];
    half (&smem_A)[4][64][64] = *reinterpret_cast<half (*)[4][64][64]>(smem_dyn);
    half (&smem_B)[2][64][64] = *reinterpret_cast<half (*)[2][64][64]>(smem_dyn +
                                                                      4 * 64 * 64 * 2);
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int row_base = (int)blockIdx.y * 64;
    const int d_base = (int)blockIdx.x * 64;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks)
        cp_async_tile_64x64(smem_A[ks], dm_16, m_sub, K, row_base, ks * 64, tid);
    cp_async_tile_64x64(smem_B[0], up_16, H * D, K, 0 * D + d_base, 0, tid);
    cp_async_commit_group();
    cp_async_wait_group<0>();
    __syncthreads();
    const int a_lane_row = (lane & 15);
    const int a_lane_c = (lane >> 4);
    const int b_lane_row = ((lane >> 4) << 3) + (lane & 7);
    const int b_lane_c = (lane >> 3) & 1;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    float mixed_acc[2][4][4] = {};
#pragma unroll
    for (int h = 0; h < H; ++h) {
        float g_f32[2][4][4] = {};
        uint32_t g_f16[2][4][2] = {};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int step = h * 4 + ks;
            const int cur = step & 1;
            const int nxt = cur ^ 1;
            if (step + 1 < H * 4) {
                const int nh = (step + 1) >> 2;
                const int nks = (step + 1) & 3;
                cp_async_tile_64x64(smem_B[nxt], up_16, H * D, K, nh * D + d_base, nks * 64, tid);
                cp_async_commit_group();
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
                                smem_u32(&smem_A[ks][ar][ac * 8]));
                }
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    const int br = warp_n * 32 + np * 16 + b_lane_row;
                    const int bc = swizzle_chunk(br, c0 + b_lane_c);
                    ldmatrix_x4(b_frag[np * 2 + 0][0], b_frag[np * 2 + 0][1],
                                b_frag[np * 2 + 1][0], b_frag[np * 2 + 1][1],
                                smem_u32(&smem_B[cur][br][bc * 8]));
                }
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        if constexpr (USE_FP16_ACCUM) {
                            mma_m16n8k16_f16(g_f16[mi][ni], a_frag[mi], b_frag[ni]);
                        } else {
                            mma_m16n8k16_f32(g_f32[mi][ni], a_frag[mi], b_frag[ni]);
                        }
                    }
                }
            }
            if (ks < 3) {
                cp_async_wait_group<0>();
                __syncthreads();
            }
        }
        const size_t hc_stride = (size_t)H * D;
        const size_t h_off = (size_t)h * D;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = row_base + warp_m * 32 + mi * 16 + gid;
            const int r1 = r0 + 8;
            const bool v0 = (r0 < m_sub);
            const bool v1 = (r1 < m_sub);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int d0 = d_base + warp_n * 32 + ni * 8 + tid4 * 2;
                float g0, g1, g2, g3;
                if constexpr (USE_FP16_ACCUM) {
                    const __half2 h01 = *reinterpret_cast<const __half2*>(&g_f16[mi][ni][0]);
                    const __half2 h23 = *reinterpret_cast<const __half2*>(&g_f16[mi][ni][1]);
                    const float2 f01 = __half22float2(h01);
                    const float2 f23 = __half22float2(h23);
                    g0 = f01.x; g1 = f01.y; g2 = f23.x; g3 = f23.y;
                } else {
                    g0 = g_f32[mi][ni][0]; g1 = g_f32[mi][ni][1];
                    g2 = g_f32[mi][ni][2]; g3 = g_f32[mi][ni][3];
                }
                if (v0) {
                    const float2 n01 = __half22float2(*reinterpret_cast<const __half2*>(
                        normed_16 + (size_t)r0 * hc_stride + h_off + d0));
                    mixed_acc[mi][ni][0] += (FAST_SIG ? __fdividef(1.0f, 1.0f + __expf(-g0)) : (1.0f / (1.0f + expf(-g0)))) * n01.x;
                    mixed_acc[mi][ni][1] += (FAST_SIG ? __fdividef(1.0f, 1.0f + __expf(-g1)) : (1.0f / (1.0f + expf(-g1)))) * n01.y;
                }
                if (v1) {
                    const float2 n23 = __half22float2(*reinterpret_cast<const __half2*>(
                        normed_16 + (size_t)r1 * hc_stride + h_off + d0));
                    mixed_acc[mi][ni][2] += (FAST_SIG ? __fdividef(1.0f, 1.0f + __expf(-g2)) : (1.0f / (1.0f + expf(-g2)))) * n23.x;
                    mixed_acc[mi][ni][3] += (FAST_SIG ? __fdividef(1.0f, 1.0f + __expf(-g3)) : (1.0f / (1.0f + expf(-g3)))) * n23.y;
                }
            }
        }
        if (h < H - 1) {
            cp_async_wait_group<0>();
            __syncthreads();
        }
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = row_base + warp_m * 32 + mi * 16 + gid;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int d0 = d_base + warp_n * 32 + ni * 8 + tid4 * 2;
            if (r0 < m_sub) {
                float v0 = mixed_acc[mi][ni][0] * 0.25f;
                float v1 = mixed_acc[mi][ni][1] * 0.25f;
                if constexpr (ROUND_HVAL_FP16) { v0 = hc_hval(v0); v1 = hc_hval(v1); }
                stcs_f32x2(mixed_out + (size_t)r0 * D + d0, v0, v1);
            }
            if (r1 < m_sub) {
                float v2 = mixed_acc[mi][ni][2] * 0.25f;
                float v3 = mixed_acc[mi][ni][3] * 0.25f;
                if constexpr (ROUND_HVAL_FP16) { v2 = hc_hval(v2); v3 = hc_hval(v3); }
                stcs_f32x2(mixed_out + (size_t)r1 * D + d0, v2, v3);
            }
        }
    }
}

// RMSNorm over streams [m][4][2048] writing half normed16 [m][8192], optionally fused with
// inject projection [4][8192] -> dinj [m][4] (same FMA/reduction order as hc_rmsnorm_inject_kernel).
__global__ __launch_bounds__(256)
void hc_rmsnorm_inject_half_kernel(const float* __restrict__ streams,
                                   const uint16_t* __restrict__ wnorm, int wn_bf16,
                                   const uint16_t* __restrict__ winj, int wi_bf16,
                                   half* __restrict__ normed16, float* __restrict__ dinj,
                                   int m, float eps) {
    constexpr int H = 4, D = 2048, HD = H * D;
    const int tok = (int)blockIdx.x;
    if (tok >= m) return;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float sx[HD];
    __shared__ float red[8][H];
    __shared__ float sh_rmf[H];
    __shared__ float injred[4][4];
    const float* xr = streams + (size_t)tok * HD;
    for (int i = tid * 4; i < HD; i += 256 * 4) {
        const float4 v = *reinterpret_cast<const float4*>(xr + i);
        *reinterpret_cast<float4*>(&sx[i]) = v;
    }
    __syncthreads();
    float ss[H];
#pragma unroll
    for (int h = 0; h < H; ++h) ss[h] = 0.0f;
    for (int d = tid; d < D; d += 256) {
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const float xv = sx[h * D + d];
            ss[h] = fmaf(xv, xv, ss[h]);
        }
    }
#pragma unroll
    for (int h = 0; h < H; ++h) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            ss[h] += __shfl_down_sync(0xffffffffu, ss[h], off);
    }
    if (lane == 0) {
#pragma unroll
        for (int h = 0; h < H; ++h) red[warp][h] = ss[h];
    }
    __syncthreads();
    if (tid == 0) {
#pragma unroll
        for (int h = 0; h < H; ++h) {
            float s = 0.0f;
            for (int w = 0; w < 8; ++w) s += red[w][h];
            sh_rmf[h] = rsqrt_mean(s, (float)D, eps);
        }
    }
    __syncthreads();
    uint16_t* nr = reinterpret_cast<uint16_t*>(normed16) + (size_t)tok * HD;
    for (int d = tid; d < D; d += 256) {
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const int k = h * D + d;
            const float wv = (wn_bf16 ? bf16v(wnorm[k]) : f16v(wnorm[k])) + 1.0f;
            const float v = (sx[k] * sh_rmf[h]) * wv;
            nr[k] = f16b(v);
        }
    }
    if (winj != nullptr) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (tid < 128) {
            const uint16_t* w0 = winj;
            const uint16_t* w1 = winj + HD;
            const uint16_t* w2 = winj + 2 * HD;
            const uint16_t* w3 = winj + 3 * HD;
            for (int j = 0; j < 64; ++j) {
                const int k = tid + 128 * j;
                const int h = k >> 11;
                const float wv = (wn_bf16 ? bf16v(wnorm[k]) : f16v(wnorm[k])) + 1.0f;
                const float xv = (sx[k] * sh_rmf[h]) * wv;
                a0 = __fmaf_rn(wi_bf16 ? bf16v(w0[k]) : f16v(w0[k]), xv, a0);
                a1 = __fmaf_rn(wi_bf16 ? bf16v(w1[k]) : f16v(w1[k]), xv, a1);
                a2 = __fmaf_rn(wi_bf16 ? bf16v(w2[k]) : f16v(w2[k]), xv, a2);
                a3 = __fmaf_rn(wi_bf16 ? bf16v(w3[k]) : f16v(w3[k]), xv, a3);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                a0 += __shfl_down_sync(0xffffffffu, a0, off);
                a1 += __shfl_down_sync(0xffffffffu, a1, off);
                a2 += __shfl_down_sync(0xffffffffu, a2, off);
                a3 += __shfl_down_sync(0xffffffffu, a3, off);
            }
            if (lane == 0) {
                injred[warp][0] = a0; injred[warp][1] = a1;
                injred[warp][2] = a2; injred[warp][3] = a3;
            }
        }
        __syncthreads();
        if (tid < 4) {
            float s = 0.0f;
            for (int w = 0; w < 4; ++w) s += injred[w][tid];
            dinj[(size_t)tok * 4 + tid] = s;
        }
    }
}

__global__ __launch_bounds__(256)
void hc_apply_rmsnorm_inject_half_kernel(float* __restrict__ streams,
                                         const float* __restrict__ post,
                                         const float* __restrict__ y,
                                         const uint16_t* __restrict__ wnorm, int wn_bf16,
                                         const uint16_t* __restrict__ winj, int wi_bf16,
                                         half* __restrict__ normed16, float* __restrict__ dinj,
                                         int m, float eps) {
    constexpr int H = 4, D = 2048, HD = H * D;
    const int tok = (int)blockIdx.x;
    if (tok >= m) return;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float sx[HD];
    __shared__ float red[8][H];
    __shared__ float sh_rmf[H];
    __shared__ float injred[4][4];
    float* srow = streams + (size_t)tok * HD;
    const float* yr = y + (size_t)tok * D;
    const float* pr = post + (size_t)tok * H;
    for (int i = tid * 4; i < HD; i += 256 * 4) {
        const int h = i / D;
        const int d = i - h * D;
        const float4 yv = *reinterpret_cast<const float4*>(yr + d);
        const float4 sv = *reinterpret_cast<const float4*>(srow + i);
        const float p = pr[h];
        const float4 out = make_float4(__fmaf_rn(p, yv.x, sv.x), __fmaf_rn(p, yv.y, sv.y),
                                       __fmaf_rn(p, yv.z, sv.z), __fmaf_rn(p, yv.w, sv.w));
        *reinterpret_cast<float4*>(srow + i) = out;
        *reinterpret_cast<float4*>(&sx[i]) = out;
    }
    __syncthreads();
    float ss[H];
#pragma unroll
    for (int h = 0; h < H; ++h) ss[h] = 0.0f;
    for (int d = tid; d < D; d += 256) {
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const float xv = sx[h * D + d];
            ss[h] = fmaf(xv, xv, ss[h]);
        }
    }
#pragma unroll
    for (int h = 0; h < H; ++h) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            ss[h] += __shfl_down_sync(0xffffffffu, ss[h], off);
    }
    if (lane == 0) {
#pragma unroll
        for (int h = 0; h < H; ++h) red[warp][h] = ss[h];
    }
    __syncthreads();
    if (tid == 0) {
#pragma unroll
        for (int h = 0; h < H; ++h) {
            float s = 0.0f;
            for (int w = 0; w < 8; ++w) s += red[w][h];
            sh_rmf[h] = rsqrt_mean(s, (float)D, eps);
        }
    }
    __syncthreads();
    uint16_t* nr = reinterpret_cast<uint16_t*>(normed16) + (size_t)tok * HD;
    for (int d = tid; d < D; d += 256) {
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const int k = h * D + d;
            const float wv = (wn_bf16 ? bf16v(wnorm[k]) : f16v(wnorm[k])) + 1.0f;
            const float v = (sx[k] * sh_rmf[h]) * wv;
            nr[k] = f16b(v);
        }
    }
    if (winj != nullptr) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (tid < 128) {
            const uint16_t* w0 = winj;
            const uint16_t* w1 = winj + HD;
            const uint16_t* w2 = winj + 2 * HD;
            const uint16_t* w3 = winj + 3 * HD;
            for (int j = 0; j < 64; ++j) {
                const int k = tid + 128 * j;
                const int h = k >> 11;
                const float wv = (wn_bf16 ? bf16v(wnorm[k]) : f16v(wnorm[k])) + 1.0f;
                const float xv = (sx[k] * sh_rmf[h]) * wv;
                a0 = __fmaf_rn(wi_bf16 ? bf16v(w0[k]) : f16v(w0[k]), xv, a0);
                a1 = __fmaf_rn(wi_bf16 ? bf16v(w1[k]) : f16v(w1[k]), xv, a1);
                a2 = __fmaf_rn(wi_bf16 ? bf16v(w2[k]) : f16v(w2[k]), xv, a2);
                a3 = __fmaf_rn(wi_bf16 ? bf16v(w3[k]) : f16v(w3[k]), xv, a3);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                a0 += __shfl_down_sync(0xffffffffu, a0, off);
                a1 += __shfl_down_sync(0xffffffffu, a1, off);
                a2 += __shfl_down_sync(0xffffffffu, a2, off);
                a3 += __shfl_down_sync(0xffffffffu, a3, off);
            }
            if (lane == 0) {
                injred[warp][0] = a0; injred[warp][1] = a1;
                injred[warp][2] = a2; injred[warp][3] = a3;
            }
        }
        __syncthreads();
        if (tid < 4) {
            float s = 0.0f;
            for (int w = 0; w < 4; ++w) s += injred[w][tid];
            dinj[(size_t)tok * 4 + tid] = s;
        }
    }
}

inline void set_attr(const void* fn, int dyn_smem) {
    ck(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100),
       "hc carveout");
    ck(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_smem),
       "hc max dyn smem");
}
inline void set_hc_carveout_once() {
    static bool done = false;
    if (done) return;
    set_attr(reinterpret_cast<const void*>(gemm_f16_tc_64x64x64_kernel<false, EpilogueSiluDivHalf<false>>),
             49152);
    set_attr(reinterpret_cast<const void*>(gemm_f16_tc_64x64x64_kernel<true, EpilogueSiluDivHalf<false>>),
             49152);
    set_attr(reinterpret_cast<const void*>(gemm_f16_tc_64x64x64_kernel<false, EpilogueSiluDivHalf<true>>),
             49152);
    set_attr(reinterpret_cast<const void*>(gemm_f16_tc_64x64x64_kernel<true, EpilogueSiluDivHalf<true>>),
             49152);
    set_attr(reinterpret_cast<const void*>(
                 gemm_f16_tc_64x128x64_kernel<false, EpilogueSiluDivHalf<false>>), 49152);
    set_attr(reinterpret_cast<const void*>(
                 gemm_f16_tc_64x128x64_kernel<true, EpilogueSiluDivHalf<false>>), 49152);
    set_attr(reinterpret_cast<const void*>(
                 gemm_f16_tc_64x128x64_kernel<false, EpilogueSiluDivHalf<true>>), 49152);
    set_attr(reinterpret_cast<const void*>(
                 gemm_f16_tc_64x128x64_kernel<true, EpilogueSiluDivHalf<true>>), 49152);
    set_attr(reinterpret_cast<const void*>(hc_up_mixed_tc_kernel<false, true, false>), 49152);
    set_attr(reinterpret_cast<const void*>(hc_up_mixed_tc_kernel<true, true, false>), 49152);
    set_attr(reinterpret_cast<const void*>(hc_up_mixed_tc_kernel<false, true, true>), 49152);
    set_attr(reinterpret_cast<const void*>(hc_up_mixed_tc_kernel<true, true, true>), 49152);
    done = true;
}

}  // namespace hc_tc_impl

void hc_tc_convert_weight(const void* src, bool src_bf16, void* dst, int num_elems,
                          cudaStream_t s) {
    if (!src_bf16) {
        if (src != dst)
            ck(cudaMemcpyAsync(dst, src, (size_t)num_elems * sizeof(uint16_t),
                               cudaMemcpyDeviceToDevice, s), "hc weight copy");
        return;
    }
    if ((num_elems & 7) != 0) throw std::runtime_error("hc_tc_convert_weight: num_elems % 8");
    constexpr int kThreads = 256;
    const int blocks = ((num_elems >> 3) + kThreads - 1) / kThreads;
    hc_tc_impl::bf16_to_fp16_vec8_kernel<<<blocks, kThreads, 0, s>>>(
        reinterpret_cast<half*>(dst), reinterpret_cast<const __nv_bfloat16*>(src), num_elems);
    ck(cudaGetLastError(), "hc_tc_convert_weight");
}

void hc_tc_rmsnorm_inject_half(const float* streams, int m, const void* wnorm, bool wn_bf16,
                               const void* winj, bool wi_bf16, void* normed16, float* dinj,
                               float eps, cudaStream_t s) {
    if (m <= 0) return;
    hc_tc_impl::hc_rmsnorm_inject_half_kernel<<<m, 256, 0, s>>>(
        streams, reinterpret_cast<const uint16_t*>(wnorm), wn_bf16 ? 1 : 0,
        reinterpret_cast<const uint16_t*>(winj), wi_bf16 ? 1 : 0,
        reinterpret_cast<half*>(normed16), dinj, m, eps);
    ck(cudaGetLastError(), "hc_tc_rmsnorm_inject_half");
}

void hc_tc_apply_rmsnorm_inject_half(float* streams, const float* post, const float* y, int m,
                                     const void* wnorm, bool wn_bf16, const void* winj,
                                     bool wi_bf16, void* normed16, float* dinj, float eps,
                                     cudaStream_t s) {
    if (m <= 0) return;
    hc_tc_impl::hc_apply_rmsnorm_inject_half_kernel<<<m, 256, 0, s>>>(
        streams, post, y, reinterpret_cast<const uint16_t*>(wnorm), wn_bf16 ? 1 : 0,
        reinterpret_cast<const uint16_t*>(winj), wi_bf16 ? 1 : 0,
        reinterpret_cast<half*>(normed16), dinj, m, eps);
    ck(cudaGetLastError(), "hc_tc_apply_rmsnorm_inject_half");
}


void hc_tc_down_silu(const void* normed16, const void* down16, void* dm16, int m,
                     bool fp16_accum, cudaStream_t s) {
    if (m <= 0) return;
    hc_tc_impl::set_hc_carveout_once();
    const int grid_m = (m + 63) / 64;
    if (m >= 64) {
        hc_tc_impl::EpilogueSiluDivHalf<true> epi{reinterpret_cast<half*>(dm16), 0.25f};
        if (fp16_accum)
            hc_tc_impl::gemm_f16_tc_64x128x64_kernel<true, hc_tc_impl::EpilogueSiluDivHalf<true>><<<dim3(256 / 128, grid_m), 256, 49152, s>>>(
                reinterpret_cast<const half*>(normed16), reinterpret_cast<const half*>(down16), epi,
                m, 256, 8192);
        else
            hc_tc_impl::gemm_f16_tc_64x128x64_kernel<false, hc_tc_impl::EpilogueSiluDivHalf<true>><<<dim3(256 / 128, grid_m), 256, 49152, s>>>(
                reinterpret_cast<const half*>(normed16), reinterpret_cast<const half*>(down16), epi,
                m, 256, 8192);
    } else {
        hc_tc_impl::EpilogueSiluDivHalf<false> epi{reinterpret_cast<half*>(dm16), 0.25f};
        if (fp16_accum)
            hc_tc_impl::gemm_f16_tc_64x128x64_kernel<true, hc_tc_impl::EpilogueSiluDivHalf<false>><<<dim3(256 / 128, grid_m), 256, 49152, s>>>(
                reinterpret_cast<const half*>(normed16), reinterpret_cast<const half*>(down16), epi,
                m, 256, 8192);
        else
            hc_tc_impl::gemm_f16_tc_64x128x64_kernel<false, hc_tc_impl::EpilogueSiluDivHalf<false>><<<dim3(256 / 128, grid_m), 256, 49152, s>>>(
                reinterpret_cast<const half*>(normed16), reinterpret_cast<const half*>(down16), epi,
                m, 256, 8192);
    }
    ck(cudaGetLastError(), "hc_tc_down_silu");
}

void hc_tc_up_mixed(const void* dm16, const void* up16, const void* normed16, float* mixed, int m,
                    bool fp16_accum, cudaStream_t s) {
    if (m <= 0) return;
    hc_tc_impl::set_hc_carveout_once();
    const int grid_m = (m + 63) / 64;
    if (m >= 64) {
        if (fp16_accum)
            hc_tc_impl::hc_up_mixed_tc_kernel<true, true, true><<<dim3(2048 / 64, grid_m), 128, 49152, s>>>(
                reinterpret_cast<const half*>(dm16), reinterpret_cast<const half*>(up16),
                reinterpret_cast<const half*>(normed16), mixed, m, 2048);
        else
            hc_tc_impl::hc_up_mixed_tc_kernel<false, true, true><<<dim3(2048 / 64, grid_m), 128, 49152, s>>>(
                reinterpret_cast<const half*>(dm16), reinterpret_cast<const half*>(up16),
                reinterpret_cast<const half*>(normed16), mixed, m, 2048);
    } else {
        if (fp16_accum)
            hc_tc_impl::hc_up_mixed_tc_kernel<true, true, false><<<dim3(2048 / 64, grid_m), 128, 49152, s>>>(
                reinterpret_cast<const half*>(dm16), reinterpret_cast<const half*>(up16),
                reinterpret_cast<const half*>(normed16), mixed, m, 2048);
        else
            hc_tc_impl::hc_up_mixed_tc_kernel<false, true, false><<<dim3(2048 / 64, grid_m), 128, 49152, s>>>(
                reinterpret_cast<const half*>(dm16), reinterpret_cast<const half*>(up16),
                reinterpret_cast<const half*>(normed16), mixed, m, 2048);
    }
    ck(cudaGetLastError(), "hc_tc_up_mixed");
}

// -----------------------------------------------------------------------------
// Chunkwise WY GDN recurrence (default Q8 path; exact v4 remains for FP16 parity).
// One block per value head processes 64-token chunks sequentially, keeping the transposed
// state S_T[V=128][K=128] in shared FP16 and using mma.m16n8k16 for all matrix products.
// -----------------------------------------------------------------------------
namespace wy_impl {

__device__ __forceinline__ int swz(int row, int col, int width) {
    const int c8 = (col >> 3) ^ (row & 7);
    return row * width + (c8 << 3) + (col & 7);
}

// acc[NT][4] += A[M16,K] * B[N=NT*8,K]^T (row-major A and B, FP16, FP32 accum).
template <int NT>
__device__ __forceinline__ void gemm_m16(const half* __restrict__ A, int lda,
                                         const half* __restrict__ B, int ldb, int K,
                                         int mrow_base, int n_base, float acc[NT][4]) {
    const int lane = (int)threadIdx.x & 31;
    const int ksteps = K >> 4;
#pragma unroll
    for (int ks = 0; ks < ksteps; ++ks) {
        uint32_t a[4];
        const int ar = mrow_base + (lane & 15);
        const int ac = ((ks << 1) + (lane >> 4)) ^ (ar & 7);
        hc_tc_impl::ldmatrix_x4(a[0], a[1], a[2], a[3],
                                hc_tc_impl::smem_u32(&A[ar * lda + (ac << 3)]));
#pragma unroll
        for (int p = 0; p < NT / 2; ++p) {
            uint32_t r0, r1, r2, r3;
            const int nr = n_base + p * 16 + ((lane >> 4) << 3) + (lane & 7);
            const int nc = ((ks << 1) + ((lane >> 3) & 1)) ^ (nr & 7);
            hc_tc_impl::ldmatrix_x4(r0, r1, r2, r3,
                                    hc_tc_impl::smem_u32(&B[nr * ldb + (nc << 3)]));
            uint32_t b0[2] = {r0, r1};
            uint32_t b1[2] = {r2, r3};
            hc_tc_impl::mma_m16n8k16_f32(acc[p * 2 + 0], a, b0);
            hc_tc_impl::mma_m16n8k16_f32(acc[p * 2 + 1], a, b1);
        }
    }
}

// 16x16 block product C = A * B on row-major float matrices with row stride 64.
__device__ __forceinline__ float dot16_ff(const float* __restrict__ A, int a_row, int a_col,
                                          const float* __restrict__ B, int b_row, int b_col) {
    const float* ar = A + a_row * 64 + a_col;
    const float* bc = B + b_row * 64 + b_col;
    const float4* a4 = reinterpret_cast<const float4*>(ar);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float4 av = a4[k];
        const int kk = k * 4;
        a0 = fmaf(av.x, bc[(kk + 0) * 64], a0);
        a1 = fmaf(av.y, bc[(kk + 1) * 64], a1);
        a2 = fmaf(av.z, bc[(kk + 2) * 64], a2);
        a3 = fmaf(av.w, bc[(kk + 3) * 64], a3);
    }
    return (a0 + a1) + (a2 + a3);
}

// 16x16 block product where B is a contiguous row-major 16x16 float block.
__device__ __forceinline__ float dot16_fb(const float* __restrict__ A, int a_row, int a_col,
                                          const float* __restrict__ Bblk, int m, int n) {
    const float* ar = A + (a_row + m) * 64 + a_col;
    const float4* a4 = reinterpret_cast<const float4*>(ar);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float4 av = a4[k];
        const int kk = k * 4;
        a0 = fmaf(av.x, Bblk[(kk + 0) * 16 + n], a0);
        a1 = fmaf(av.y, Bblk[(kk + 1) * 16 + n], a1);
        a2 = fmaf(av.z, Bblk[(kk + 2) * 16 + n], a2);
        a3 = fmaf(av.w, Bblk[(kk + 3) * 16 + n], a3);
    }
    return (a0 + a1) + (a2 + a3);
}

// Coalesced float4 load of a [64][128] tile from conv_out into half swizzled-width-128.
// One warp per 8 rows; each lane loads 4 consecutive channels.
__device__ __forceinline__ void load_tile_sw128(const float* __restrict__ src, int row_stride,
                                                int col_off, int nreal,
                                                half* __restrict__ dst) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    float4 v[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int row = warp * 8 + u;
        if (row < nreal) {
            v[u] = *reinterpret_cast<const float4*>(src + (size_t)row * row_stride + col_off +
                                                    lane * 4);
        } else {
            v[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int row = warp * 8 + u;
        half2* p = reinterpret_cast<half2*>(&dst[swz(row, lane * 4, 128)]);
        p[0] = __float22half2_rn(make_float2(v[u].x, v[u].y));
        p[1] = __float22half2_rn(make_float2(v[u].z, v[u].w));
    }
}

__device__ __forceinline__ void load_v_bv(const float* __restrict__ src, int row_stride,
                                          int col_off, const float* __restrict__ shB, int nreal,
                                          half* __restrict__ dst) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int v_sub = lane & 7;
    const int jp = (lane >> 3) & 3;
    for (int tb = 0; tb < 16; tb += 4) {
        float f0[4], f1[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int t = tb + u;
            const int jc = t & 7;
            const int vh = warp + 8 * (t >> 3);
            const int v = vh * 8 + v_sub;
            const int j0 = jc * 8 + jp * 2;
            f0[u] = (j0 < nreal)
                ? src[(size_t)j0 * row_stride + col_off + v] : 0.0f;
            f1[u] = (j0 + 1 < nreal)
                ? src[(size_t)(j0 + 1) * row_stride + col_off + v] : 0.0f;
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int t = tb + u;
            const int jc = t & 7;
            const int vh = warp + 8 * (t >> 3);
            const int v = vh * 8 + v_sub;
            const int j0 = jc * 8 + jp * 2;
            const half2 h = __floats2half2_rn(shB[j0] * f0[u], shB[j0 + 1] * f1[u]);
            *reinterpret_cast<half2*>(&dst[swz(v, j0, 64)]) = h;
        }
    }
}

// Packed-BF16 variants: apply per-row Q/K inverse RMS while converting to half.
__device__ __forceinline__ void load_tile_sw128_bf16(const uint16_t* __restrict__ src,
                                                     int row_stride, int col_off, int nreal,
                                                     const float* __restrict__ inv_head,
                                                     int inv_stride, int t0, half* __restrict__ dst) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    uint2 raw[8];
    float f[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int row = warp * 8 + u;
        if (row < nreal) {
            raw[u] = *reinterpret_cast<const uint2*>(src + (size_t)row * row_stride + col_off +
                                                     lane * 4);
            f[u] = inv_head[(size_t)(t0 + row) * inv_stride];
        } else {
            raw[u] = make_uint2(0u, 0u);
            f[u] = 0.0f;
        }
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int row = warp * 8 + u;
        const float x0 = bf16v((uint16_t)(raw[u].x & 0xffffu)) * f[u];
        const float x1 = bf16v((uint16_t)(raw[u].x >> 16)) * f[u];
        const float x2 = bf16v((uint16_t)(raw[u].y & 0xffffu)) * f[u];
        const float x3 = bf16v((uint16_t)(raw[u].y >> 16)) * f[u];
        half2* p = reinterpret_cast<half2*>(&dst[swz(row, lane * 4, 128)]);
        p[0] = __float22half2_rn(make_float2(x0, x1));
        p[1] = __float22half2_rn(make_float2(x2, x3));
    }
}

__device__ __forceinline__ void load_v_bv_bf16(const uint16_t* __restrict__ src, int row_stride,
                                               int col_off, const float* __restrict__ shB,
                                               int nreal, half* __restrict__ dst) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int v_sub = lane & 7;
    const int jp = (lane >> 3) & 3;
    for (int tb = 0; tb < 16; tb += 4) {
        float f0[4], f1[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int t = tb + u;
            const int jc = t & 7;
            const int vh = warp + 8 * (t >> 3);
            const int v = vh * 8 + v_sub;
            const int j0 = jc * 8 + jp * 2;
            f0[u] = (j0 < nreal)
                ? bf16v(src[(size_t)j0 * row_stride + col_off + v]) : 0.0f;
            f1[u] = (j0 + 1 < nreal)
                ? bf16v(src[(size_t)(j0 + 1) * row_stride + col_off + v]) : 0.0f;
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int t = tb + u;
            const int jc = t & 7;
            const int vh = warp + 8 * (t >> 3);
            const int v = vh * 8 + v_sub;
            const int j0 = jc * 8 + jp * 2;
            const half2 h = __floats2half2_rn(shB[j0] * f0[u], shB[j0 + 1] * f1[u]);
            *reinterpret_cast<half2*>(&dst[swz(v, j0, 64)]) = h;
        }
    }
}

// Chunkwise WY GDN recurrence, C=64, 256 threads (8 warps).
// Shared layout (97 KB):
//   S      [128][128] half sw128 (transposed state S_T[v][k])             32 KB
//   regionK [64][128] half sw128 (K)                                      16 KB
//   regionA float L/A' -> half B_K -> half B_V -> half Vnew [128][64] sw64 16 KB
//   regionB float T    -> half W   -> half Q   [64][128] sw128             16 KB
//   regionC float blk  -> half T (8KB) / Lh (8KB) -> half KT [128][64] sw64 16 KB
//   scalars cum[64], D[64], beta[64], g[64]                                 1 KB
// Buffer lifecycle per chunk:
//   regionK: K (kept for the entire chunk)
//   regionA: A'(float, diag set to 1) -> B_K -> B_V -> Vnew
//   regionB: T(float) -> W -> Q
//   regionC: inversion scratch -> T(half, lower 8KB) -> Lh(half, overwrites T) -> KT
template <bool BF16_CONV, bool CORE_BF16>
__global__ __launch_bounds__(256, 1)
void gdn_recurrence_chunk_wy_kernel(const void* __restrict__ conv_out_raw,
                                    const float* __restrict__ qinv,
                                    const float* __restrict__ kinv,
                                    const float* __restrict__ g,
                                    const float* __restrict__ beta,
                                    uint16_t* __restrict__ state,
                                    float* __restrict__ core_out, int m, int nk, int nv,
                                    int kd, int vd, int interleaved) {
    const float* __restrict__ conv_out = reinterpret_cast<const float*>(conv_out_raw);
    const uint16_t* __restrict__ conv_h = reinterpret_cast<const uint16_t*>(conv_out_raw);
    extern __shared__ __align__(16) unsigned char smem_raw[];
    half* S = reinterpret_cast<half*>(smem_raw);
    half* regionK = S + 16384;
    half* regionA = regionK + 8192;
    half* regionB = regionA + 8192;
    half* regionC = regionB + 8192;
    float* shCum = reinterpret_cast<float*>(regionC + 8192);
    float* shD = shCum + 64;
    float* shB = shD + 64;
    float* shG = shB + 64;
    float* shBD = shG + 64;
    float* shKS = shBD + 64;

    const int vh = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp >> 1;   // 0..3
    const int warp_n = warp & 1;    // 0..1
    const int g_lane = lane >> 2, t_lane = lane & 3;
    const int group = nv / nk;
    const int kh = interleaved ? (vh % nk) : (vh / group);
    const int kdim = nk * kd;
    const int channels = 2 * kdim + nv * vd;
    const int zn = nv * vd;
    const int qoff = kh * kd;
    const int koff = kdim + kh * kd;
    const int voff = 2 * kdim + vh * vd;
    const float scale = 1.0f / sqrtf(128.0f);

    // load transposed state [vh][k][v] -> S[v][k] swizzled width 128
    for (int idx = tid; idx < 128 * 128; idx += 256) {
        const int v = idx >> 7, k = idx & 127;
        S[swz(v, k, 128)] = __ushort_as_half(state[(size_t)vh * 16384 + (size_t)k * 128 + v]);
    }
    __syncthreads();

    for (int t0 = 0; t0 < m; t0 += 64) {
        const int nreal = min(64, m - t0);
        // load K [64][128] sw128 into regionK (coalesced float4)
        if constexpr (BF16_CONV) {
            load_tile_sw128_bf16(conv_h + (size_t)t0 * channels, channels, koff, nreal,
                                 kinv + kh, nk, t0, regionK);
        } else {
            load_tile_sw128(conv_out + (size_t)t0 * channels, channels, koff, nreal, regionK);
        }
        if (tid < 64) {
            const bool ok = tid < nreal;
            shG[tid] = ok ? g[(size_t)(t0 + tid) * nv + vh] : 0.0f;
            shB[tid] = ok ? beta[(size_t)(t0 + tid) * nv + vh] : 0.0f;
        }
        __syncthreads();
        if (tid < 32) {
            const int l = tid;
            float a = shG[2 * l];
            float b = shG[2 * l + 1];
            // inclusive scan of pair sums using warp shuffle (lane l holds sum of 2l,2l+1)
            float pair = a + b;
            float incl = pair;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float y = __shfl_up_sync(0xffffffffu, incl, off);
                if (l >= off) incl += y;
            }
            const float base = incl - pair;  // sum of all pairs before lane l
            const float ca = base + a;
            const float cb = base + pair;
            shCum[2 * l] = ca;
            shCum[2 * l + 1] = cb;
            shD[2 * l] = __expf(ca);
            shD[2 * l + 1] = __expf(cb);
        }
        __syncthreads();
        if (tid < 64) shBD[tid] = shB[tid] * shD[tid];

        // A'_{ij} = b_i (k_i . k_j) exp(cum_i - cum_j) for j<i -> float regionA [64][64]
        {
            float acc[4][4] = {};
            gemm_m16<4>(regionK, 128, regionK, 128, 128, warp_m * 16, warp_n * 32, acc);
            const int r0 = warp_m * 16 + g_lane, r1 = r0 + 8;
            float* Ap = reinterpret_cast<float*>(regionA);
            for (int ni = 0; ni < 4; ++ni) {
                const int c0 = warp_n * 32 + ni * 8 + t_lane * 2;
                for (int e = 0; e < 4; ++e) {
                    const int row = (e < 2) ? r0 : r1;
                    const int col = c0 + (e & 1);
                    float v = acc[ni][e];
                    if (col < row) v *= shB[row] * __expf(shCum[row] - shCum[col]);
                    else v = 0.0f;
                    Ap[row * 64 + col] = v;
                }
            }
        }
        __syncthreads();
        float* Lf = reinterpret_cast<float*>(regionA);
        float* Tf = reinterpret_cast<float*>(regionB);
        float* Sf = reinterpret_cast<float*>(regionC);
        // L = I + A' (diagonal identity) and zero T buffer.
        for (int idx = tid; idx < 64 * 64; idx += 256) {
            const int r = idx >> 6, c = idx & 63;
            if (r == c) Lf[idx] = 1.0f;
            Tf[idx] = 0.0f;
        }
        if (tid < 64) shKS[tid] = __expf(shCum[63] - shCum[tid]);
        __syncthreads();

        // Blocked inversion of unit lower triangular L (4x4 blocks of 16x16), float.
        // Diagonal 16x16 inverse blocks: threads 0..63 (2 full warps), one column each.
        // Branchless formulation: tc[j]=0 for j<col automatically contributes zero.
        if (tid < 64) {
            const int blk = tid >> 4;
            const int col = tid & 15;
            const float* arow0 = Lf + blk * 16 * 64 + blk * 16;
            float tc[16];
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
                for (int j = 0; j < 16; j += 4) {
                    if (j + 0 < r) a0 = fmaf(arow0[r * 64 + j + 0], tc[j + 0], a0);
                    if (j + 1 < r) a1 = fmaf(arow0[r * 64 + j + 1], tc[j + 1], a1);
                    if (j + 2 < r) a2 = fmaf(arow0[r * 64 + j + 2], tc[j + 2], a2);
                    if (j + 3 < r) a3 = fmaf(arow0[r * 64 + j + 3], tc[j + 3], a3);
                }
                const float sum = -((a0 + a1) + (a2 + a3));
                tc[r] = (r == col) ? 1.0f : ((r < col) ? 0.0f : sum);
            }
#pragma unroll
            for (int r = 0; r < 16; ++r)
                Tf[(blk * 16 + r) * 64 + blk * 16 + col] = tc[r];
        }
        __syncthreads();

        // Off-diagonal blocks: 256 threads, each computes one (m,n) element of each 16x16 block.
        const int bm = tid >> 4, bn = tid & 15;
        {
            // Stage 1: X10=L10*T00, X21=L21*T11, X32=L32*T22 -> Sf blocks 0,1,2
            Sf[0 * 256 + bm * 16 + bn] = dot16_ff(Lf, 16 + bm, 0, Tf, 0, bn);
            Sf[1 * 256 + bm * 16 + bn] = dot16_ff(Lf, 32 + bm, 16, Tf, 16, 16 + bn);
            Sf[2 * 256 + bm * 16 + bn] = dot16_ff(Lf, 48 + bm, 32, Tf, 32, 32 + bn);
        }
        __syncthreads();
        {
            // Stage 2: T10=-T11*X10, T21=-T22*X21, T32=-T33*X32
            Tf[(16 + bm) * 64 + 0 + bn] =
                -dot16_fb(Tf, 16 + bm, 16, Sf + 0 * 256, 0, bn);
            Tf[(32 + bm) * 64 + 16 + bn] =
                -dot16_fb(Tf, 32 + bm, 32, Sf + 1 * 256, 0, bn);
            Tf[(48 + bm) * 64 + 32 + bn] =
                -dot16_fb(Tf, 48 + bm, 48, Sf + 2 * 256, 0, bn);
        }
        __syncthreads();
        {
            // Stage 3: Y20 = L20*T00 + L21*T10
            const float y = dot16_ff(Lf, 32 + bm, 0, Tf, 0, bn) +
                            dot16_ff(Lf, 32 + bm, 16, Tf, 16, bn);
            Sf[0 * 256 + bm * 16 + bn] = y;
        }
        __syncthreads();
        {
            // Stage 4: T20 = -T22 * Y20
            Tf[(32 + bm) * 64 + 0 + bn] =
                -dot16_fb(Tf, 32 + bm, 32, Sf + 0 * 256, 0, bn);
        }
        __syncthreads();
        {
            // Stage 5: Y30 = L30*T00 + L31*T10 + L32*T20
            //          Y31 = L31*T11 + L32*T21
            const float y30 = dot16_ff(Lf, 48 + bm, 0, Tf, 0, bn) +
                              dot16_ff(Lf, 48 + bm, 16, Tf, 16, bn) +
                              dot16_ff(Lf, 48 + bm, 32, Tf, 32, bn);
            const float y31 = dot16_ff(Lf, 48 + bm, 16, Tf, 16, 16 + bn) +
                              dot16_ff(Lf, 48 + bm, 32, Tf, 32, 16 + bn);
            Sf[0 * 256 + bm * 16 + bn] = y30;
            Sf[1 * 256 + bm * 16 + bn] = y31;
        }
        __syncthreads();
        {
            // Stage 6: T30 = -T33*Y30, T31 = -T33*Y31
            Tf[(48 + bm) * 64 + 0 + bn] =
                -dot16_fb(Tf, 48 + bm, 48, Sf + 0 * 256, 0, bn);
            Tf[(48 + bm) * 64 + 16 + bn] =
                -dot16_fb(Tf, 48 + bm, 48, Sf + 1 * 256, 0, bn);
        }
        __syncthreads();

        // Convert T float -> half sw64 into regionC (lower 8 KB). regionC scratch no longer needed.
        {
            half* Th = regionC;
            for (int idx = tid; idx < 64 * 64; idx += 256) {
                const int r = idx >> 6, c = idx & 63;
                Th[swz(r, c, 64)] = __float2half_rn(Tf[r * 64 + c]);
            }
        }
        __syncthreads();

        // Build B_K [128][64] sw64 into regionA (overwrites L): Bk[k][j] = b_j D_j K[j][k]
        {
            const int k = tid >> 1;
            const int jbase = (tid & 1) * 32;
            for (int p = 0; p < 16; ++p) {
                const int j = jbase + 2 * p;
                const float k0 = __half2float(regionK[swz(j, k, 128)]);
                const float k1 = __half2float(regionK[swz(j + 1, k, 128)]);
                const half2 h = __floats2half2_rn(shBD[j] * k0, shBD[j + 1] * k1);
                *reinterpret_cast<half2*>(&regionA[swz(k, j, 64)]) = h;
            }
        }
        __syncthreads();

        const half* Th = regionC;
        // W = T * B_K -> regionB [64][128] sw128
        {
            float acc[8][4] = {};
            gemm_m16<8>(Th, 64, regionA, 64, 64, warp_m * 16, warp_n * 64, acc);
            const int r0 = warp_m * 16 + g_lane, r1 = r0 + 8;
            for (int ni = 0; ni < 8; ++ni) {
                const int c0 = warp_n * 64 + ni * 8 + t_lane * 2;
                for (int e = 0; e < 4; ++e) {
                    const int row = (e < 2) ? r0 : r1;
                    const int col = c0 + (e & 1);
                    regionB[swz(row, col, 128)] = __float2half_rn(acc[ni][e]);
                }
            }
        }
        __syncthreads();

        // Build B_V [128][64] sw64 into regionA (overwrites B_K), coalesced global reads.
        if constexpr (BF16_CONV) {
            load_v_bv_bf16(conv_h + (size_t)t0 * channels, channels, voff, shB, nreal, regionA);
        } else {
            load_v_bv(conv_out + (size_t)t0 * channels, channels, voff, shB, nreal, regionA);
        }
        __syncthreads();

        // Vnew_T[v][i] = -S_T W^T + B_V T^T (fused) -> regionA (overwrites B_V after barrier)
        {
            float tmp[2][4][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int mt = warp_m * 2 + mi;
                float acc[4][4] = {};
                gemm_m16<4>(S, 128, regionB, 128, 128, mt * 16, warp_n * 32, acc);
                float acc2[4][4] = {};
                gemm_m16<4>(regionA, 64, Th, 64, 64, mt * 16, warp_n * 32, acc2);
#pragma unroll
                for (int ni = 0; ni < 4; ++ni)
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        tmp[mi][ni][e] = acc2[ni][e] - acc[ni][e];
            }
            __syncthreads();
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int mt = warp_m * 2 + mi;
                const int rr0 = mt * 16 + g_lane, rr1 = rr0 + 8;
                for (int ni = 0; ni < 4; ++ni) {
                    const int c0 = warp_n * 32 + ni * 8 + t_lane * 2;
                    for (int e = 0; e < 4; ++e) {
                        const int row = (e < 2) ? rr0 : rr1;
                        const int col = c0 + (e & 1);
                        regionA[swz(row, col, 64)] = __float2half_rn(tmp[mi][ni][e]);
                    }
                }
            }
        }
        __syncthreads();

        // Reload Q into regionB [64][128] sw128; regionK still holds K.
        if constexpr (BF16_CONV) {
            load_tile_sw128_bf16(conv_h + (size_t)t0 * channels, channels, qoff, nreal,
                                 qinv + kh, nk, t0, regionB);
        } else {
            load_tile_sw128(conv_out + (size_t)t0 * channels, channels, qoff, nreal, regionB);
        }
        __syncthreads();

        // L_{ij} = exp(cum_i-cum_j) * (q_i . k_j) for j <= i -> half regionC [64][64] sw64
        {
            float acc[4][4] = {};
            gemm_m16<4>(regionB, 128, regionK, 128, 128, warp_m * 16, warp_n * 32, acc);
            const int r0 = warp_m * 16 + g_lane, r1 = r0 + 8;
            for (int ni = 0; ni < 4; ++ni) {
                const int c0 = warp_n * 32 + ni * 8 + t_lane * 2;
                for (int e = 0; e < 4; ++e) {
                    const int row = (e < 2) ? r0 : r1;
                    const int col = c0 + (e & 1);
                    float v = acc[ni][e];
                    if (col <= row) v *= __expf(shCum[row] - shCum[col]);
                    else v = 0.0f;
                    regionC[swz(row, col, 64)] = __float2half_rn(v);
                }
            }
        }
        __syncthreads();

        // Output y = D_i*(Q * S) + L * Vnew -> bf16-truncated core_out * scale
        {
            float acc[8][4] = {};
            gemm_m16<8>(regionB, 128, S, 128, 128, warp_m * 16, warp_n * 64, acc);
            const int r0 = warp_m * 16 + g_lane, r1 = r0 + 8;
            const float d0 = shD[r0], d1 = shD[r1];
            for (int ni = 0; ni < 8; ++ni) {
                acc[ni][0] *= d0; acc[ni][1] *= d0;
                acc[ni][2] *= d1; acc[ni][3] *= d1;
            }
            gemm_m16<8>(regionC, 64, regionA, 64, 64, warp_m * 16, warp_n * 64, acc);
            for (int ni = 0; ni < 8; ++ni) {
                const int c0 = warp_n * 64 + ni * 8 + t_lane * 2;
                for (int e = 0; e < 4; ++e) {
                    const int row = (e < 2) ? r0 : r1;
                    if (row >= nreal) continue;
                    const int col = c0 + (e & 1);
                    const float o = acc[ni][e] * scale;
                    const uint32_t obits = __float_as_uint(o);
                    if constexpr (CORE_BF16) {
                        reinterpret_cast<uint16_t*>(core_out)[(size_t)(t0 + row) * zn +
                                                               (size_t)vh * 128 + col] =
                            (uint16_t)(obits >> 16);
                    } else {
                        core_out[(size_t)(t0 + row) * zn + (size_t)vh * 128 + col] =
                            __uint_as_float(obits & 0xffff0000u);
                    }
                }
            }
        }
        __syncthreads();

        // Build KT [128][64] sw64 into regionC (overwrites Lh): KT[k][j] = Kscale_j*K[j][k]
        {
            const int k = tid >> 1;
            const int jbase = (tid & 1) * 32;
            for (int p = 0; p < 16; ++p) {
                const int j = jbase + 2 * p;
                const float k0 = __half2float(regionK[swz(j, k, 128)]);
                const float k1 = __half2float(regionK[swz(j + 1, k, 128)]);
                const half2 h = __floats2half2_rn(shKS[j] * k0, shKS[j + 1] * k1);
                *reinterpret_cast<half2*>(&regionC[swz(k, j, 64)]) = h;
            }
        }
        __syncthreads();

        // S_T_new = D_last * S_T + Vnew_T * KT (M=V128,N=K128,K=C64)
        const float dlast = shD[63];
        for (int mi = 0; mi < 2; ++mi) {
            const int mt = warp_m * 2 + mi;
            float acc[8][4] = {};
            gemm_m16<8>(regionA, 64, regionC, 64, 64, mt * 16, warp_n * 64, acc);
            const int r0 = mt * 16 + g_lane, r1 = r0 + 8;
            for (int ni = 0; ni < 8; ++ni) {
                const int c0 = warp_n * 64 + ni * 8 + t_lane * 2;
                for (int e = 0; e < 4; ++e) {
                    const int row = (e < 2) ? r0 : r1;
                    const int col = c0 + (e & 1);
                    const int off = swz(row, col, 128);
                    const float old = __half2float(S[off]);
                    S[off] = __float2half_rn(dlast * old + acc[ni][e]);
                }
            }
        }
        __syncthreads();
    }
    // store transposed state back [k][v] per value head
    for (int idx = tid; idx < 128 * 128; idx += 256) {
        const int v = idx >> 7, k = idx & 127;
        state[(size_t)vh * 16384 + (size_t)k * 128 + v] = __half_as_ushort(S[swz(v, k, 128)]);
    }
}

}  // namespace wy_impl

static void set_wy_kernel_attrs_once() {
    static bool attr_set = false;
    if (attr_set) return;
    auto set_one = [](const void* fn, const char* what) {
        ck(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100), what);
        ck(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, 101376), what);
    };
    set_one(reinterpret_cast<const void*>(wy_impl::gdn_recurrence_chunk_wy_kernel<false, false>),
            "wy carveout");
    set_one(reinterpret_cast<const void*>(wy_impl::gdn_recurrence_chunk_wy_kernel<true, false>),
            "wy bf16 carveout");
    set_one(reinterpret_cast<const void*>(wy_impl::gdn_recurrence_chunk_wy_kernel<true, true>),
            "wy bf16 core carveout");
    attr_set = true;
}

void gdn_recurrence_chunk_wy(const float* conv_out, const float* g, const float* beta,
                             uint16_t* state, float* core_out, int m, int nk, int nv, int kd,
                             int vd, bool vhead_interleaved, cudaStream_t s) {
    if (m <= 0) return;
    if (kd != 128 || vd != 128) {
        gdn_recurrence_chunk(conv_out, g, beta, state, core_out, m, nk, nv, kd, vd,
                             vhead_interleaved, s);
        return;
    }
    set_wy_kernel_attrs_once();
    constexpr int kSmem = 128 * 128 * 2 + 4 * 128 * 64 * 2 + (6 * 64 + 2) * 4;
    gdn_norm_qk_kernel<<<dim3(m, nk, 1), 64, 0, s>>>(
        const_cast<float*>(conv_out), m, nk, nv, kd);
    wy_impl::gdn_recurrence_chunk_wy_kernel<false, false><<<nv, 256, kSmem, s>>>(
        conv_out, nullptr, nullptr, g, beta, state, core_out, m, nk, nv, kd, vd,
        vhead_interleaved ? 1 : 0);
    ck(cudaGetLastError(), "gdn_recurrence_chunk_wy");
}

void gdn_recurrence_chunk_wy_bf16(const uint16_t* conv_out, const float* qinv, const float* kinv,
                                  const float* g, const float* beta, uint16_t* state,
                                  float* core_out, int m, int nk, int nv, int kd, int vd,
                                  bool core_packed, bool vhead_interleaved, cudaStream_t s) {
    if (m <= 0) return;
    if (kd != 128 || vd != 128) throw std::runtime_error("wy_bf16: unsupported head dims");
    set_wy_kernel_attrs_once();
    constexpr int kSmem = 128 * 128 * 2 + 4 * 128 * 64 * 2 + (6 * 64 + 2) * 4;
    const int il = vhead_interleaved ? 1 : 0;
    if (core_packed) {
        wy_impl::gdn_recurrence_chunk_wy_kernel<true, true><<<nv, 256, kSmem, s>>>(
            conv_out, qinv, kinv, g, beta, state, core_out, m, nk, nv, kd, vd, il);
    } else {
        wy_impl::gdn_recurrence_chunk_wy_kernel<true, false><<<nv, 256, kSmem, s>>>(
            conv_out, qinv, kinv, g, beta, state, core_out, m, nk, nv, kd, vd, il);
    }
    ck(cudaGetLastError(), "gdn_recurrence_chunk_wy_bf16");
}

}  // namespace xxq::cuda
