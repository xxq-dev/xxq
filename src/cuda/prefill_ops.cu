#include "prefill_ops.hpp"

#include <cuda_fp16.h>
#include <cmath>
#include <stdexcept>
#include <cstdlib>
#include <string>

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

template <bool BF16>
__global__ __launch_bounds__(128)
void raw_gemm_kernel(const uint16_t* __restrict__ w, const float* __restrict__ x,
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

__global__ void gdn_beta_g_batch_kernel(const float* __restrict__ b, const float* __restrict__ a,
                                        const uint16_t* __restrict__ dt_bias,
                                        const uint16_t* __restrict__ a_log,
                                        float* __restrict__ beta, float* __restrict__ g, int m,
                                        int nv) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m * nv) return;
    const int h = i % nv;
    const float sigv = 1.0f / (1.0f + expf(-b[i]));
    beta[i] = bf16v(bf16b(sigv));
    const float x = a[i] + bf16v(dt_bias[h]);
    const float sp = x > 20.0f ? x : log1pf(expf(x));
    g[i] = -sp * expf(bf16v(a_log[h]));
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

// Packed-column GDN chunk recurrence: 64 threads/block, each owns 2 adjacent v columns stored as a
// packed half2 uint32 word. Shared state is [kd][64] uint32 (conflict-free consecutive words per
// warp), unrolled 4x for independent accumulator chains. math order per cell preserved exactly.
__global__ __launch_bounds__(64)
void gdn_recurrence_chunk_v2_kernel(const float* __restrict__ conv_out,
                                    const float* __restrict__ g, const float* __restrict__ beta,
                                    uint16_t* __restrict__ state, float* __restrict__ core_out,
                                    int m, int nk, int nv, int kd, int vd) {
    if (kd != 128 || vd != 128) return;
    const int vh = blockIdx.x;
    const int tid = threadIdx.x;  // 0..63 -> v pair (2*tid, 2*tid+1)
    const int group = nv / nk;
    const int kh = vh / group;
    const int kdim = nk * 128;
    const int channels = 2 * kdim + nv * 128;
    const int zn = nv * 128;
    __shared__ uint32_t sh_st[128 * 64];
    __shared__ float sh_q[128], sh_k[128];
    __shared__ float sh_rq[4], sh_rk[4], sh_inv[2];
    const int v0 = 2 * tid, v1 = v0 + 1;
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

__global__ __launch_bounds__(128)
void gdn_recurrence_chunk_kernel(const float* __restrict__ conv_out, const float* __restrict__ g,
                                 const float* __restrict__ beta, uint16_t* __restrict__ state,
                                 float* __restrict__ core_out, int m, int nk, int nv, int kd,
                                 int vd) {
    const int vh = blockIdx.x;
    const int tid = threadIdx.x;
    if (tid >= kd) return;
    const int group = nv / nk;
    const int kh = vh / group;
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

__global__ __launch_bounds__(256)
void qsa_batch_scores_kernel(const float* __restrict__ qrope, const uint16_t* __restrict__ k_buf,
                             const int32_t* __restrict__ indices, const int32_t* __restrict__ ntok,
                             int m, int nmax, float* __restrict__ scores, int kv_dim, float scale) {
    const int qi = blockIdx.x;
    const int kvh = blockIdx.y;
    if (qi >= m) return;
    const int n = ntok[qi];
    const int32_t* ind = indices ? (indices + (size_t)qi * nmax) : nullptr;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = kvh * 8 + warp;  // qh=16, kvh=2
    const float* qr = qrope + (size_t)qi * 4096 + (size_t)h * 256;
    float qv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) qv[j] = qr[lane * 8 + j];
    float* out = scores + ((size_t)qi * 16 + h) * nmax;
    for (int ti = 0; ti < n; ++ti) {
        const int t = ind ? ind[ti] : ti;
        const uint16_t* kr = k_buf + (size_t)t * kv_dim + (size_t)kvh * 256 + lane * 8;
        const uint4 v = *reinterpret_cast<const uint4*>(kr);
        const uint32_t bits[4] = {v.x, v.y, v.z, v.w};
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint16_t lo = (uint16_t)(bits[i] & 0xffffu);
            const uint16_t hi = (uint16_t)(bits[i] >> 16);
            dot = __fmaf_rn(qv[2 * i], f16v(lo), dot);
            dot = __fmaf_rn(qv[2 * i + 1], f16v(hi), dot);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
        if (lane == 0) out[ti] = dot * scale;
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

__global__ __launch_bounds__(256)
void qsa_batch_softmax_kernel(float* __restrict__ probs, const int32_t* __restrict__ ntok,
                              int m, int nmax) {
    const int qi = blockIdx.x;
    const int h = blockIdx.y;
    if (qi >= m) return;
    const int n = ntok[qi];
    float* row = probs + ((size_t)qi * 16 + h) * nmax;
    __shared__ float red[8];
    const int tid = threadIdx.x;
    float mx = -1e30f;
    for (int i = tid; i < n; i += 256) mx = fmaxf(mx, row[i]);
    mx = block_reduce_max(mx, red);
    float sum = 0.0f;
    for (int i = tid; i < n; i += 256) {
        const float e = expf(row[i] - mx);
        row[i] = e;
        sum += e;
    }
    sum = block_reduce_sum(sum, red);
    const float inv = 1.0f / sum;
    for (int i = tid; i < n; i += 256) row[i] *= inv;
}

__global__ __launch_bounds__(256)
void qsa_batch_pv_kernel(const float* __restrict__ probs, const uint16_t* __restrict__ v_buf,
                         const int32_t* __restrict__ indices, const int32_t* __restrict__ ntok,
                         int m, int nmax, float* __restrict__ o_pre, int kv_dim) {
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
    for (int ti = 0; ti < n; ++ti) {
        const int t = ind ? ind[ti] : ti;
        const float vv = f16v(v_buf[(size_t)t * kv_dim + (size_t)kvh * 256 + d]);
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            acc[h] = __fmaf_rn(pb[(size_t)h * nmax + ti], vv, acc[h]);
        }
    }
    float* ob = o_pre + (size_t)qi * 4096 + (size_t)kvh * 8 * 256 + d;
#pragma unroll
    for (int h = 0; h < 8; ++h) ob[(size_t)h * 256] = acc[h];
}

__global__ void moe_route_batch_kernel(const float* __restrict__ logits, int m, int E, int K,
                                       int32_t* __restrict__ sel, float* __restrict__ rw) {
    const int tok = blockIdx.x;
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

inline void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

void raw_gemm(const uint16_t* w, bool bf16, const float* x, int m, int n_in, float* y, int n_out,
              cudaStream_t s) {
    if (m <= 0 || n_out <= 0) return;
    if (n_in % 32 != 0) throw std::runtime_error("raw_gemm: n_in must be multiple of 32");
    if (n_out == 4) {
        if (bf16) raw_gemm_out4_kernel<true><<<m, 128, 0, s>>>(w, x, y, m, n_in);
        else raw_gemm_out4_kernel<false><<<m, 128, 0, s>>>(w, x, y, m, n_in);
    } else {
        dim3 grid((n_out + 31) / 32, (m + 31) / 32, 1);
        if (bf16) raw_gemm_kernel<true><<<grid, 128, 0, s>>>(w, x, y, m, n_in, n_out);
        else raw_gemm_kernel<false><<<grid, 128, 0, s>>>(w, x, y, m, n_in, n_out);
    }
    ck(cudaGetLastError(), "raw_gemm");
}

void matvec_raw_fast(const uint16_t* w, bool bf16, const float* x, float* y, int n_out, int n_in,
                     cudaStream_t s) {
    if (n_out <= 0) return;
    int warps = (n_out < 256) ? n_out : 256;
    int blocks = (warps + 3) / 4;
    if (blocks > 64) blocks = 64;
    if (bf16) matvec_raw_warp_kernel<true><<<blocks, 128, 0, s>>>(w, x, y, n_out, n_in, 0, 0.0f);
    else matvec_raw_warp_kernel<false><<<blocks, 128, 0, s>>>(w, x, y, n_out, n_in, 0, 0.0f);
    ck(cudaGetLastError(), "matvec_raw_fast");
}

void matvec_raw_fast_epi(const uint16_t* w, bool bf16, const float* x, float* y, int n_out,
                         int n_in, int epilogue, float param, cudaStream_t s) {
    if (n_out <= 0) return;
    int warps = (n_out < 256) ? n_out : 256;
    int blocks = (warps + 3) / 4;
    if (blocks > 64) blocks = 64;
    if (bf16)
        matvec_raw_warp_kernel<true><<<blocks, 128, 0, s>>>(w, x, y, n_out, n_in, epilogue, param);
    else
        matvec_raw_warp_kernel<false><<<blocks, 128, 0, s>>>(w, x, y, n_out, n_in, epilogue, param);
    ck(cudaGetLastError(), "matvec_raw_fast_epi");
}

template <bool BF16>
__global__ __launch_bounds__(128)
void gdn_ba_fused_kernel(const uint16_t* __restrict__ wb, const uint16_t* __restrict__ wa,
                         const uint16_t* __restrict__ dt_bias, const uint16_t* __restrict__ a_log,
                         const float* __restrict__ x, float* __restrict__ beta,
                         float* __restrict__ gv, int n_out, int n_in) {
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
            gv[row] = -sp * expf(bf16v(a_log[row]));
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
        gdn_ba_fused_kernel<true><<<blocks, 128, 0, s>>>(wb, wa, dt_bias, a_log, x, beta, gv, n_out, n_in);
    else
        gdn_ba_fused_kernel<false><<<blocks, 128, 0, s>>>(wb, wa, dt_bias, a_log, x, beta, gv, n_out, n_in);
    ck(cudaGetLastError(), "gdn_ba_fused");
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

void hc_post_batch(const float* dinj, float* post, int m, int H, cudaStream_t s) {
    hc_post_batch_kernel<<<m, 32, 0, s>>>(dinj, post, m, H);
    ck(cudaGetLastError(), "hc_post_batch");
}

void apply_streams_batch(float* streams, const float* post, const float* y, int m, int H, int D,
                         cudaStream_t s) {
    const int total = m * H * D;
    apply_streams_batch_kernel<<<(total + 255) / 256, 256, 0, s>>>(streams, post, y, total, H, D);
    ck(cudaGetLastError(), "apply_streams_batch");
}

void gdn_beta_g_batch(const float* b, const float* a, const uint16_t* dt_bias,
                      const uint16_t* a_log, float* beta, float* g, int m, int nv,
                      cudaStream_t s) {
    const int total = m * nv;
    gdn_beta_g_batch_kernel<<<(total + 127) / 128, 128, 0, s>>>(b, a, dt_bias, a_log, beta, g, m, nv);
    ck(cudaGetLastError(), "gdn_beta_g_batch");
}

void gdn_conv_chunk(const float* qkv, const uint16_t* conv_w, uint16_t* state, float* conv_out,
                    int m, int channels, int K, cudaStream_t s) {
    if (K != 4) throw std::runtime_error("gdn_conv_chunk: K must be 4");
    gdn_conv_chunk_kernel<<<(channels + 255) / 256, 256, 0, s>>>(qkv, conv_w, state, conv_out, m,
                                                                 channels, K);
    ck(cudaGetLastError(), "gdn_conv_chunk");
}

void gdn_recurrence_chunk(const float* conv_out, const float* g, const float* beta, uint16_t* state,
                          float* core_out, int m, int nk, int nv, int kd, int vd,
                          cudaStream_t s) {
    if (kd != 128) throw std::runtime_error("gdn_recurrence_chunk: kd must be 128");
    static const bool v2_off = std::getenv("XXQ_GDN_REC_V2") && std::atoi(std::getenv("XXQ_GDN_REC_V2")) == 0;
    if (!v2_off && vd == 128) {
        gdn_recurrence_chunk_v2_kernel<<<nv, 64, 0, s>>>(conv_out, g, beta, state, core_out, m, nk,
                                                         nv, kd, vd);
    } else {
        gdn_recurrence_chunk_kernel<<<nv, 128, 0, s>>>(conv_out, g, beta, state, core_out, m, nk, nv,
                                                        kd, vd);
    }
    ck(cudaGetLastError(), "gdn_recurrence_chunk");
}

void qsa_batch_attention(const float* qrope, const uint16_t* k_buf, const uint16_t* v_buf,
                         const int32_t* indices, const int32_t* ntok, int m, int nmax,
                         float* o_pre, float* tmp_probs, int kv_dim, cudaStream_t s) {
    if (kv_dim != 512) throw std::runtime_error("qsa_batch_attention: expected kv_dim 512");
    const float scale = 1.0f / sqrtf(256.0f);
    qsa_batch_scores_kernel<<<dim3(m, 2, 1), 256, 0, s>>>(qrope, k_buf, indices, ntok, m, nmax,
                                                           tmp_probs, kv_dim, scale);
    ck(cudaGetLastError(), "qsa_batch_scores");
    qsa_batch_softmax_kernel<<<dim3(m, 16, 1), 256, 0, s>>>(tmp_probs, ntok, m, nmax);
    ck(cudaGetLastError(), "qsa_batch_softmax");
    qsa_batch_pv_kernel<<<dim3(m, 2, 1), 256, 0, s>>>(tmp_probs, v_buf, indices, ntok, m, nmax,
                                                      o_pre, kv_dim);
    ck(cudaGetLastError(), "qsa_batch_pv");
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
    qsa_batch_scores_kernel<<<dim3(1, 2, 1), 256, 0, s>>>(qrope, k_buf, indices, ntok_dev, 1, nmax,
                                                           tmp_probs, kv_dim, scale);
    ck(cudaGetLastError(), "qsa_decode_scores");
    qsa_batch_softmax_kernel<<<dim3(1, 16, 1), 256, 0, s>>>(tmp_probs, ntok_dev, 1, nmax);
    ck(cudaGetLastError(), "qsa_decode_softmax");
    qsa_batch_pv_kernel<<<dim3(1, 2, 1), 256, 0, s>>>(tmp_probs, v_buf, indices, ntok_dev, 1, nmax,
                                                      o_pre, kv_dim);
    ck(cudaGetLastError(), "qsa_decode_pv");
}

void moe_route_batch(const float* logits, int m, int E, int K, int32_t* sel, float* rw,
                     cudaStream_t s) {
    if (E > 256 || K > 64) throw std::runtime_error("moe_route_batch: E/K out of range");
    moe_route_batch_kernel<<<m, 1, 0, s>>>(logits, m, E, K, sel, rw);
    ck(cudaGetLastError(), "moe_route_batch");
}

void moe_weighted_finalize_chunk(const float* dy_all, const int32_t* sel_assign, const float* rw,
                                 const float* shared_down, const float* shared_logit, float* out,
                                 int m, int H, int K, cudaStream_t s) {
    const int total = m * H;
    moe_weighted_finalize_chunk_kernel<<<(total + 255) / 256, 256, 0, s>>>(
        dy_all, sel_assign, rw, shared_down, shared_logit, out, m, H, K);
    ck(cudaGetLastError(), "moe_weighted_finalize_chunk");
}

}  // namespace xxq::cuda
