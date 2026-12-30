#include "ops.hpp"

#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <cstdlib>
#include <string>

namespace xxq::cuda {

void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

namespace {

__device__ __forceinline__ float f16v(uint16_t b) { return __half2float(__ushort_as_half(b)); }
__device__ __forceinline__ uint16_t f16b(float x) { return __half_as_ushort(__float2half_rn(x)); }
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
__device__ __forceinline__ float hval(float x) { return __half2float(__float2half_rn(x)); }
__device__ __forceinline__ float sigmoid_d(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu_d(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float rsqrt_mean(float sum, float dim, float eps) {
    return 1.0f / sqrtf(sum / dim + eps);
}

__device__ __forceinline__ int64_t mrope_pos_dev(const int32_t* tab, int64_t pos, int pair) {
    return tab ? (int64_t)__ldg(tab + pos * 3 + (pair % 3)) : pos;
}
__device__ __forceinline__ float rope_sin(int i, const float* inv_freq, int64_t pos,
                                          const int32_t* mrope = nullptr) {
    float x = inv_freq[i] * (float)mrope_pos_dev(mrope, pos, i);
    float k = rintf(x * 0.15915494309189535f);
    float r = fmaf(-k, 6.28318548202514648f, x);
    r = fmaf(-k, -1.74845553e-7f, r);
    float s, c;
    sincosf(r, &s, &c);
    return s;
}
__device__ __forceinline__ float rope_cos(int i, const float* inv_freq, int64_t pos,
                                          const int32_t* mrope = nullptr) {
    float x = inv_freq[i] * (float)mrope_pos_dev(mrope, pos, i);
    float k = rintf(x * 0.15915494309189535f);
    float r = fmaf(-k, 6.28318548202514648f, x);
    r = fmaf(-k, -1.74845553e-7f, r);
    float s, c;
    sincosf(r, &s, &c);
    return c;
}

__global__ void copy_kernel(float* dst, const float* src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}
__global__ void round_half_kernel(float* dst, const float* src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = hval(src[i]);
}

__global__ void matvec_raw_kernel(const uint16_t* __restrict__ w, int bf16, const float* __restrict__ x,
                                  float* __restrict__ y, int n_out, int n_in) {
    int row = blockIdx.x;
    if (row >= n_out) return;
    const uint16_t* wr = w + (size_t)row * n_in;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n_in; i += blockDim.x)
        acc = fmaf(bf16 ? bf16v(wr[i]) : f16v(wr[i]), x[i], acc);
    // block reduction (blockDim <= 256)
    __shared__ float red[32];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        int nw = (blockDim.x + 31) >> 5;
        float s = 0.0f;
        for (int i = 0; i < nw; ++i) s += red[i];
        y[row] = s;
    }
}

__global__ void rms_norm_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                int w_bf16, float* __restrict__ y, int rows, int dim, int groups,
                                float bias, float eps, int order, int round_half) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + (size_t)row * dim;
    const uint16_t* wr = w + (size_t)(row % groups) * dim;
    const bool vec4 = ((dim & 3) == 0) &&
                      ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0) &&
                      ((reinterpret_cast<uintptr_t>(wr) & 7u) == 0);
    // Keep exact stride-blockDim.x sum-of-squares order for bit-exact rmf.
    float ss = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) ss = fmaf(xr[d], xr[d], ss);
    __shared__ float red[32];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    __shared__ float sh_rmf;
    if (threadIdx.x == 0) {
        int nw = (blockDim.x + 31) >> 5;
        float s = 0.0f;
        for (int i = 0; i < nw; ++i) s += red[i];
        sh_rmf = rsqrt_mean(s, (float)dim, eps);
    }
    __syncthreads();
    float rmf = sh_rmf;
    float* yr = y + (size_t)row * dim;
    if (vec4 && ((reinterpret_cast<uintptr_t>(yr) & 15u) == 0)) {
        const int n4 = dim >> 2;
        const float4* xv = reinterpret_cast<const float4*>(xr);
        const uint2* wv = reinterpret_cast<const uint2*>(wr);
        float4* yv = reinterpret_cast<float4*>(yr);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 xi = xv[i];
            const uint2 wi = wv[i];
            const uint16_t w0 = (uint16_t)(wi.x & 0xffffu);
            const uint16_t w1 = (uint16_t)(wi.x >> 16);
            const uint16_t w2 = (uint16_t)(wi.y & 0xffffu);
            const uint16_t w3 = (uint16_t)(wi.y >> 16);
            float f0 = (w_bf16 ? bf16v(w0) : f16v(w0)) + bias;
            float f1 = (w_bf16 ? bf16v(w1) : f16v(w1)) + bias;
            float f2 = (w_bf16 ? bf16v(w2) : f16v(w2)) + bias;
            float f3 = (w_bf16 ? bf16v(w3) : f16v(w3)) + bias;
            float o0 = order == 0 ? (xi.x * f0) * rmf : (xi.x * rmf) * f0;
            float o1 = order == 0 ? (xi.y * f1) * rmf : (xi.y * rmf) * f1;
            float o2 = order == 0 ? (xi.z * f2) * rmf : (xi.z * rmf) * f2;
            float o3 = order == 0 ? (xi.w * f3) * rmf : (xi.w * rmf) * f3;
            if (round_half) { o0 = hval(o0); o1 = hval(o1); o2 = hval(o2); o3 = hval(o3); }
            yv[i] = make_float4(o0, o1, o2, o3);
        }
    } else {
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            float wv = (w_bf16 ? bf16v(wr[d]) : f16v(wr[d])) + bias;
            float v = order == 0 ? (xr[d] * wv) * rmf : (xr[d] * rmf) * wv;
            if (round_half) v = hval(v);
            yr[d] = v;
        }
    }
}

__global__ void gated_rms_norm_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                      const float* __restrict__ gate, float* __restrict__ y, int rows,
                                      int dim, float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + (size_t)row * dim;
    const float* gr = gate + (size_t)row * dim;
    const uint16_t* wr = w;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) ss = fmaf(xr[d], xr[d], ss);
    __shared__ float red[32];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    __shared__ float sh_rmf;
    if (threadIdx.x == 0) {
        int nw = (blockDim.x + 31) >> 5;
        float s = 0.0f;
        for (int i = 0; i < nw; ++i) s += red[i];
        sh_rmf = rsqrt_mean(s, (float)dim, eps);
    }
    __syncthreads();
    float rmf = sh_rmf;
    float* yr = y + (size_t)row * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float v = ((xr[d] * bf16v(wr[d])) * rmf) * sigmoid_d(gr[d]);
        yr[d] = hval(v);
    }
}

__global__ void gated_rms_norm_f16_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                          const float* __restrict__ gate, uint16_t* __restrict__ y,
                                          int rows, int dim, float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + (size_t)row * dim;
    const float* gr = gate + (size_t)row * dim;
    const uint16_t* wr = w;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) ss = fmaf(xr[d], xr[d], ss);
    __shared__ float red[32];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    __shared__ float sh_rmf;
    if (threadIdx.x == 0) {
        int nw = (blockDim.x + 31) >> 5;
        float s = 0.0f;
        for (int i = 0; i < nw; ++i) s += red[i];
        sh_rmf = rsqrt_mean(s, (float)dim, eps);
    }
    __syncthreads();
    float rmf = sh_rmf;
    uint16_t* yr = y + (size_t)row * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float v = ((xr[d] * bf16v(wr[d])) * rmf) * sigmoid_d(gr[d]);
        yr[d] = f16b(hval(v));
    }
}

__global__ void rope_apply_kernel(const float* __restrict__ in, float* __restrict__ out, int head_dim,
                                  int rotary_dim, int64_t pos, const float* __restrict__ inv_freq,
                                  const int32_t* __restrict__ mrope) {
    int head = blockIdx.x;
    const float* src = in + (size_t)head * head_dim;
    float* dst = out + (size_t)head * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) dst[d] = src[d];
    __syncthreads();
    int half = rotary_dim / 2;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float v1 = src[i], v2 = src[i + half];
        float s = rope_sin(i, inv_freq, pos, mrope), c = rope_cos(i, inv_freq, pos, mrope);
        dst[i] = hval(v1 * c - v2 * s);
        dst[i + half] = hval(v2 * c + v1 * s);
    }
}

__global__ void norm_rope_fused_kernel(const float* __restrict__ raw, float* __restrict__ out,
                                       int head_dim, int rotary_dim,
                                       const uint16_t* __restrict__ w_bf16, float bias, float eps,
                                       int64_t pos, const float* __restrict__ inv_freq,
                                       const int32_t* __restrict__ mrope) {
    int head = blockIdx.x;
    const float* src = raw + (size_t)head * head_dim;
    float* dst = out + (size_t)head * head_dim;
    extern __shared__ float sh[];
    float ss = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) ss = fmaf(src[d], src[d], ss);
    __shared__ float red[32];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    __shared__ float sh_rmf;
    if (threadIdx.x == 0) {
        int nw = (blockDim.x + 31) >> 5;
        float s = 0.0f;
        for (int i = 0; i < nw; ++i) s += red[i];
        sh_rmf = rsqrt_mean(s, (float)head_dim, eps);
    }
    __syncthreads();
    float rmf = sh_rmf;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = (src[d] * rmf) * (bf16v(w_bf16[d]) + bias);
        sh[d] = hval(v);
    }
    __syncthreads();
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) dst[d] = sh[d];
    __syncthreads();
    int half = rotary_dim / 2;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float v1 = sh[i], v2 = sh[i + half];
        float s = rope_sin(i, inv_freq, pos, mrope), c = rope_cos(i, inv_freq, pos, mrope);
        dst[i] = hval(v1 * c - v2 * s);
        dst[i + half] = hval(v2 * c + v1 * s);
    }
}

__global__ void deinterleave_qg_kernel(const float* __restrict__ qg, float* __restrict__ q,
                                       float* __restrict__ g, int total, int head_dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int h = i / head_dim;
    int d = i - h * head_dim;
    int src = h * 2 * head_dim + d;
    q[i] = qg[src];
    g[i] = qg[src + head_dim];
}

__global__ void ple_gate_kernel(const float* __restrict__ key_n, const float* __restrict__ query_n,
                                const float* __restrict__ value, float* __restrict__ gated, int D,
                                float gate_scale) {
    int h = blockIdx.x;
    const float* kr = key_n + (size_t)h * D;
    const float* qr = query_n + (size_t)h * D;
    float dot = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dot = fmaf(kr[d], qr[d], dot);
    __shared__ float red[32];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    if (lane == 0) red[warp] = dot;
    __syncthreads();
    __shared__ float sh_s;
    if (threadIdx.x == 0) {
        int nw = (blockDim.x + 31) >> 5;
        float sum = 0.0f;
        for (int i = 0; i < nw; ++i) sum += red[i];
        float g = sum * gate_scale;
        float a = sqrtf(fmaxf(fabsf(g), 1e-6f));
        float ss = g > 0.0f ? a : (g < 0.0f ? -a : 0.0f);
        sh_s = sigmoid_d(ss);
    }
    __syncthreads();
    float s = sh_s;
    float* gr = gated + (size_t)h * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) gr[d] = s * value[d];
}

__global__ void ple_conv_step_kernel(const uint16_t* __restrict__ conv_w, uint16_t* __restrict__ state,
                                     const float* __restrict__ normed, const float* __restrict__ gated,
                                     float* __restrict__ streams, int channels, int win, int dil) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    uint16_t* st = state + (size_t)c * win;
    float acc = 0.0f;
    for (int k = 0; k < 3; ++k) {
        // k = 0,1,2 -> taps state[0], state[3], state[6]
        acc = fmaf(f16v(st[k * dil]), f16v(conv_w[(size_t)c * 4 + k]), acc);
    }
    for (int j = 0; j < win - 1; ++j) st[j] = st[j + 1];
    uint16_t nb = f16b(normed[c]);
    st[win - 1] = nb;
    acc = fmaf(f16v(nb), f16v(conv_w[(size_t)c * 4 + 3]), acc);
    float conv_out = silu_d(acc);
    streams[c] += gated[c] + conv_out;
}

__global__ void gdn_conv_step_kernel(const float* __restrict__ qkv, const uint16_t* __restrict__ conv_w,
                                     uint16_t* __restrict__ state, float* __restrict__ conv_out,
                                     int channels, int K) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    uint16_t* st = state + (size_t)c * K;
    float win[4];
    win[0] = bf16v(st[1]);
    win[1] = bf16v(st[2]);
    win[2] = bf16v(st[3]);
    win[3] = qkv[c];
    uint16_t o1 = st[1], o2 = st[2], o3 = st[3];
    float acc = 0.0f;
    for (int k = 0; k < 4; ++k) acc = fmaf(bf16v(conv_w[(size_t)c * 4 + k]), win[k], acc);
    acc *= sigmoid_d(acc);
    conv_out[c] = bf16v(bf16b(acc));
    st[0] = o1;
    st[1] = o2;
    st[2] = o3;
    st[3] = bf16b(qkv[c]);
}

__global__ void gdn_beta_g_kernel(const float* __restrict__ b, const float* __restrict__ a,
                                  const uint16_t* __restrict__ dt_bias,
                                  const uint16_t* __restrict__ a_log, float* __restrict__ beta,
                                  float* __restrict__ g, int nv) {
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= nv) return;
    float sigv = 1.0f / (1.0f + expf(-b[h]));
    beta[h] = bf16v(bf16b(sigv));
    float x = a[h] + bf16v(dt_bias[h]);
    float sp = x > 20.0f ? x : log1pf(expf(x));
    g[h] = -sp * expf(bf16v(a_log[h]));
}

__global__ void gdn_recurrence_kernel(const float* __restrict__ conv_out, const float* __restrict__ g,
                                      const float* __restrict__ beta, uint16_t* __restrict__ state,
                                      float* __restrict__ core_out, int nk, int nv, int kd, int vd,
                                      int interleaved) {
    int vh = blockIdx.x;
    int tid = threadIdx.x;
    if (tid >= kd) return;
    int group = nv / nk;
    int kh = interleaved ? (vh % nk) : (vh / group);
    int kdim = nk * kd;
    const float* qsrc = conv_out + (size_t)kh * kd;
    const float* ksrc = conv_out + (size_t)kdim + (size_t)kh * kd;
    float q = qsrc[tid];
    float k = ksrc[tid];
    float sq = q * q, sk = k * k;
    int warp = tid >> 5, lane = tid & 31;
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_down_sync(0xffffffffu, sq, off);
        sk += __shfl_down_sync(0xffffffffu, sk, off);
    }
    __shared__ float sh_q[128], sh_k[128], sh_sq[4], sh_sk[4];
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
    float gh = expf(g[vh]);
    float bh = beta[vh];
    const float* vsrc = conv_out + (size_t)2 * kdim + (size_t)vh * vd;
    uint16_t* st = state + (size_t)vh * kd * vd;
    float outv = 0.0f;
    if (kd <= 128 && (kd & 1) == 0) {
        const int npairs = kd >> 1;
        uint32_t s_pair[64];
        float dot1 = 0.0f;
        for (int p = 0; p < npairs; ++p) {
            const int k0 = p << 1;
            const uint16_t u0 = __ldg(st + (size_t)k0 * vd + tid);
            const uint16_t u1 = __ldg(st + (size_t)(k0 + 1) * vd + tid);
            s_pair[p] = (uint32_t)u0 | ((uint32_t)u1 << 16);
            dot1 = fmaf(sh_k[k0], f16v(u0), dot1);
            dot1 = fmaf(sh_k[k0 + 1], f16v(u1), dot1);
        }
        const float veff = vsrc[tid] - dot1 * gh;
        for (int p = 0; p < npairs; ++p) {
            const int k0 = p << 1;
            const uint32_t pk = s_pair[p];
            const float old0 = f16v((uint16_t)(pk & 0xffffu));
            const float old1 = f16v((uint16_t)(pk >> 16));
            const float ns0 = old0 * gh + (sh_k[k0] * veff) * bh;
            const float ns1 = old1 * gh + (sh_k[k0 + 1] * veff) * bh;
            st[(size_t)k0 * vd + tid] = f16b(ns0);
            st[(size_t)(k0 + 1) * vd + tid] = f16b(ns1);
            outv = fmaf(sh_q[k0], ns0, outv);
            outv = fmaf(sh_q[k0 + 1], ns1, outv);
        }
    } else {
        float dot1 = 0.0f;
        for (int kk = 0; kk < kd; ++kk)
            dot1 = fmaf(sh_k[kk], f16v(st[(size_t)kk * vd + tid]), dot1);
        float veff = vsrc[tid] - dot1 * gh;
        for (int kk = 0; kk < kd; ++kk) {
            uint16_t* cell = st + (size_t)kk * vd + tid;
            float old = f16v(*cell);
            float ns = old * gh + (sh_k[kk] * veff) * bh;
            *cell = f16b(ns);
            outv = fmaf(sh_q[kk], ns, outv);
        }
    }
    float scale = 1.0f / sqrtf((float)kd);
    float ov = outv * scale;
    uint16_t brz = (uint16_t)(__float_as_uint(ov) >> 16);
    core_out[(size_t)vh * vd + tid] = bf16v(brz);
}

__global__ void silu_mul_half_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                     float* __restrict__ act, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i], u = up[i];
    float e = hval(expf(-g));
    float s = hval(1.0f + e);
    float r = hval(1.0f / s);
    float silu = hval(g * r);
    act[i] = hval(silu * u);
}
__global__ void silu_mul_f32_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                   float* __restrict__ act, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    act[i] = (g / (1.0f + expf(-g))) * up[i];
}
__global__ void silu_mul_half_h2h_kernel(const uint16_t* __restrict__ gate,
                                        const uint16_t* __restrict__ up,
                                        uint16_t* __restrict__ act, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = f16v(gate[i]), u = f16v(up[i]);
    float e = hval(expf(-g));
    float s = hval(1.0f + e);
    float r = hval(1.0f / s);
    float silu = hval(g * r);
    act[i] = f16b(hval(silu * u));
}

__global__ void hc_mixed_kernel(const float* __restrict__ normed, const float* __restrict__ g,
                                float* __restrict__ mixed, int H, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float sum = 0.0f;
    for (int h = 0; h < H; ++h) {
        float w = sigmoid_d(g[(size_t)h * D + d]);
        sum = fmaf(w, normed[(size_t)h * D + d], sum);
    }
    mixed[d] = hval(sum / (float)H);
}

__global__ void hc_post_kernel(const float* __restrict__ dinj, float* __restrict__ post, int H) {
    int h = threadIdx.x;
    if (h < H) post[h] = 2.0f * sigmoid_d(dinj[h] / (float)H);
}

__global__ void silu_div_kernel(const float* __restrict__ in, float* __restrict__ out, int n,
                                float div) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = silu_d(in[i] / div);
}

__global__ void apply_streams_kernel(float* __restrict__ streams, const float* __restrict__ post,
                                     const float* __restrict__ y, int H, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = H * D;
    if (i >= total) return;
    int h = i / D;
    int d = i - h * D;
    streams[i] = fmaf(post[h], y[d], streams[i]);
}

__global__ void expand_streams_kernel(const float* __restrict__ emb, float* __restrict__ streams,
                                      int H, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = H * D;
    if (i >= total) return;
    streams[i] = emb[i % D];
}

__global__ void argmax_block_kernel(const float* __restrict__ x, int n,
                                    float* __restrict__ bval, int32_t* __restrict__ bidx) {
    const int tid = threadIdx.x;
    const int blk = blockIdx.x;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = blk * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
        const float v = x[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sv[lane] : -INFINITY;
        int ii = (lane < 8) ? si[lane] : 0x7fffffff;
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, v, off);
            const int oi = __shfl_down_sync(0xffffffffu, ii, off);
            if (ov > v || (ov == v && oi < ii)) { v = ov; ii = oi; }
        }
        if (lane == 0) { bval[blk] = v; bidx[blk] = ii; }
    }
}

__global__ void argmax_final_kernel(const float* __restrict__ bval,
                                    const int32_t* __restrict__ bidx, int nb, int32_t* out) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int k = 0; k < nb; ++k) {
        const float v = bval[k];
        const int i = bidx[k];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    *out = bi;
}

// Warp-parallel exact top-K routing: selection order and weight arithmetic are identical to the
// original single-thread scan (ties keep the lower expert index; softmax expf/sum runs in the same
// k order on lane 0), while maxlog and expf run in parallel across the warp.
__global__ void moe_route_kernel(const float* __restrict__ logits, int E, int K,
                                 int32_t* __restrict__ sel, float* __restrict__ weights,
                                 int* __restrict__ done_flag) {
    if (blockIdx.x != 0) return;
    const int lane = threadIdx.x & 31;
    float lv[8];
    int li[8];
    int nc = 0;
    float my_max = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int e = lane + j * 32;
        if (e < E) {
            const float v = logits[e];
            lv[nc] = v;
            li[nc] = e;
            if (v > my_max) my_max = v;
            ++nc;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        my_max = fmaxf(my_max, __shfl_xor_sync(0xffffffffu, my_max, off));
    unsigned int used = 0;
    int sel_local = 0;
    float sel_log = 0.0f;
    for (int k = 0; k < K; ++k) {
        float bv = -1e30f;
        int bi = 0x7fffffff;
        for (int j = 0; j < nc; ++j) {
            if ((used >> j) & 1u) continue;
            const float v = lv[j];
            if (v > bv || (v == bv && li[j] < bi)) { bv = v; bi = li[j]; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        for (int j = 0; j < nc; ++j) {
            if (li[j] == bi) used |= (1u << j);
        }
        if (K <= 32) {
            if (lane == k) {
                sel_local = bi;
                sel_log = bv;
            }
        } else if (lane == 0) {
            sel[k] = bi;
        }
    }
    if (K <= 32) {
        const float wt = (lane < K) ? expf(sel_log - my_max) : 0.0f;
        if (lane < K) sel[lane] = sel_local;
        // Sum in exact k = 0..K-1 order on lane 0 (identical to original serial loop).
        float wtmp[32];
        for (int k = 0; k < K; ++k)
            wtmp[k] = __shfl_sync(0xffffffffu, wt, k);
        if (lane == 0) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) sum += wtmp[k];
            sum += 1e-20f;
            for (int k = 0; k < K; ++k) weights[k] = hval(wtmp[k] / sum);
            if (done_flag) {
                __threadfence_system();
                *reinterpret_cast<volatile int*>(done_flag) = 1;
            }
        }
    } else if (lane == 0) {
        float sum = 0.0f;
        float wtmp[64];
        for (int k = 0; k < K; ++k) {
            const int s = sel[k];
            wtmp[k] = expf(logits[s] - my_max);
            sum += wtmp[k];
        }
        sum += 1e-20f;
        for (int k = 0; k < K; ++k) weights[k] = hval(wtmp[k] / sum);
        if (done_flag) {
            __threadfence_system();
            *reinterpret_cast<volatile int*>(done_flag) = 1;
        }
    }
}

__global__ void weighted_add_kernel(float* __restrict__ acc, const float* __restrict__ src,
                                    float weight, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) acc[i] = fmaf(weight, src[i], acc[i]);
}

__global__ void moe_finalize_kernel(const float* __restrict__ routed, const float* __restrict__ shared,
                                    const float* __restrict__ shared_logit, float* __restrict__ out,
                                    int H) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    float sg = sigmoid_d(shared_logit[0]);
    out[i] = routed[i] + shared[i] * sg;
}

__global__ void moe_weighted_finalize_grouped_kernel(const float* __restrict__ dy_all,
                                                     const float* __restrict__ rw,
                                                     const float* __restrict__ shared,
                                                     const float* __restrict__ shared_logit,
                                                     float* __restrict__ out, int H, int K) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) acc = fmaf(rw[k], dy_all[(size_t)k * H + i], acc);
    float sg = sigmoid_d(shared_logit[0]);
    out[i] = acc + shared[i] * sg;
}

__global__ void moe_weighted_finalize_grouped_multi_kernel(const float* __restrict__ dy_all,
                                                          const float* __restrict__ rw,
                                                          const float* __restrict__ shared,
                                                          const float* __restrict__ shared_logit,
                                                          float* __restrict__ out, int m, int H,
                                                          int K) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m * H) return;
    const int t = idx / H;
    const int h = idx - t * H;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k)
        acc = fmaf(rw[t * K + k], dy_all[((size_t)t * K + k) * H + h], acc);
    const float sg = sigmoid_d(shared_logit[t]);
    out[idx] = acc + shared[t * H + h] * sg;
}

__global__ void qsa_attend_single_v_kernel(const float* __restrict__ v, float* __restrict__ o_pre,
                                           int q_heads, int kv_heads, int head_dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = q_heads * head_dim;
    if (i >= total) return;
    int h = i / head_dim;
    int d = i - h * head_dim;
    int group = q_heads / kv_heads;
    int kvh = h / group;
    o_pre[i] = v[(size_t)kvh * head_dim + d];
}

__global__ void gate_mul_kernel(float* __restrict__ o, const float* __restrict__ g, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    o[i] = hval(o[i] * sigmoid_d(g[i]));
}
__global__ void gate_mul_f16_kernel(const float* __restrict__ o, const float* __restrict__ g,
                                    uint16_t* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = f16b(hval(o[i] * sigmoid_d(g[i])));
}

__global__ void store_half_bits_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst,
                                       int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f16b(src[i]);
}

__global__ __launch_bounds__(256)
void store_half_planar_kv_kernel(const float* __restrict__ ksrc, const float* __restrict__ vsrc,
                                 uint16_t* __restrict__ kdst, uint16_t* __restrict__ vdst,
                                 int kv_dim) {
    for (int i = threadIdx.x; i < kv_dim; i += blockDim.x) {
        kdst[i] = f16b(ksrc[i]);
        vdst[i] = f16b(vsrc[i]);
    }
    __threadfence_system();
}

// --- opt-in int8 KV helpers ---
template <bool SRC_HALF>
__global__ __launch_bounds__(128)
void quantize_kv_head_kernel(const void* __restrict__ k_src, const void* __restrict__ v_src,
                             int8_t* __restrict__ kq, int8_t* __restrict__ vq,
                             uint16_t* __restrict__ k_scale, uint16_t* __restrict__ v_scale,
                             int m, int kv_dim, int kv_heads) {
    const int t = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    if (t >= m || h >= kv_heads) return;
    const int tid = (int)threadIdx.x;
    const size_t base = (size_t)t * (size_t)kv_dim + (size_t)h * 256;
    float kv[2], vv[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int d = tid + j * 128;
        float k, v;
        if constexpr (SRC_HALF) {
            k = f16v(reinterpret_cast<const uint16_t*>(k_src)[base + (size_t)d]);
            v = f16v(reinterpret_cast<const uint16_t*>(v_src)[base + (size_t)d]);
        } else {
            k = hval(reinterpret_cast<const float*>(k_src)[base + (size_t)d]);
            v = hval(reinterpret_cast<const float*>(v_src)[base + (size_t)d]);
        }
        kv[j] = k;
        vv[j] = v;
    }
    const int warp = tid >> 5, lane = tid & 31;
    float mk0 = fabsf(kv[0]), mk1 = fabsf(kv[1]);
    float mv0 = fabsf(vv[0]), mv1 = fabsf(vv[1]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mk0 = fmaxf(mk0, __shfl_down_sync(0xffffffffu, mk0, off));
        mk1 = fmaxf(mk1, __shfl_down_sync(0xffffffffu, mk1, off));
        mv0 = fmaxf(mv0, __shfl_down_sync(0xffffffffu, mv0, off));
        mv1 = fmaxf(mv1, __shfl_down_sync(0xffffffffu, mv1, off));
    }
    __shared__ float redk[8], redv[8];
    __shared__ uint16_t sh_sk[8], sh_sv[8];
    if (lane == 0) {
        redk[warp] = mk0;
        redk[warp + 4] = mk1;
        redv[warp] = mv0;
        redv[warp + 4] = mv1;
    }
    __syncthreads();
    if (tid < 8) {
        const float ak = redk[tid], av = redv[tid];
        sh_sk[tid] = f16b((ak > 0.0f) ? (ak / 127.0f) : 0.0f);
        sh_sv[tid] = f16b((av > 0.0f) ? (av / 127.0f) : 0.0f);
        const size_t sbase = ((size_t)t * (size_t)kv_heads + (size_t)h) * 8;
        k_scale[sbase + (size_t)tid] = sh_sk[tid];
        v_scale[sbase + (size_t)tid] = sh_sv[tid];
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int d = tid + j * 128;
        const int bidx = warp + j * 4;
        const float sk = f16v(sh_sk[bidx]), sv = f16v(sh_sv[bidx]);
        int qk = 0, qv = 0;
        if (sk > 0.0f) {
            qk = (int)rintf(kv[j] * (1.0f / sk));
            qk = max(-127, min(127, qk));
        }
        if (sv > 0.0f) {
            qv = (int)rintf(vv[j] * (1.0f / sv));
            qv = max(-127, min(127, qv));
        }
        kq[base + (size_t)d] = (int8_t)qk;
        vq[base + (size_t)d] = (int8_t)qv;
    }
}

__global__ __launch_bounds__(128)
void store_q8_planar_token_kernel(const int8_t* __restrict__ k_row,
                                  const int8_t* __restrict__ v_row,
                                  const uint16_t* __restrict__ k_scale,
                                  const uint16_t* __restrict__ v_scale,
                                  uint8_t* __restrict__ blk, int loc, int kv_dim,
                                  int kv_heads) {
    const int tid = (int)threadIdx.x;
    const int nvec = kv_dim / 4;
    const uint32_t* ks32 = reinterpret_cast<const uint32_t*>(k_row);
    const uint32_t* vs32 = reinterpret_cast<const uint32_t*>(v_row);
    uint32_t* kd = reinterpret_cast<uint32_t*>(blk + (size_t)loc * kv_dim);
    uint32_t* vd = reinterpret_cast<uint32_t*>(blk + (size_t)4 * kv_dim + (size_t)loc * kv_dim);
    if (tid < nvec) kd[tid] = ks32[tid];
    if (tid < nvec) vd[tid] = vs32[tid];
    const int sc = kv_heads * 8;
    const size_t sbase = (size_t)8 * kv_dim + (size_t)loc * (size_t)sc * 4;
    if (tid < sc) {
        reinterpret_cast<uint16_t*>(blk + sbase)[tid] = k_scale[tid];
        reinterpret_cast<uint16_t*>(blk + sbase + (size_t)sc * 2)[tid] = v_scale[tid];
    }
    __threadfence_system();
}

__global__ __launch_bounds__(64)
void kv_gather_planar_q8_kernel(const uint8_t* __restrict__ kv_map, int64_t slot_block_base,
                                const int32_t* __restrict__ indices, int n_tokens,
                                int8_t* __restrict__ k_out, int8_t* __restrict__ v_out,
                                uint16_t* __restrict__ k_scale_out,
                                uint16_t* __restrict__ v_scale_out, int kv_dim, int kv_heads) {
    const int ti = (int)blockIdx.x;
    if (ti >= n_tokens) return;
    const int t = indices ? indices[ti] : ti;
    const int block = t >> 2;
    const int loc = t & 3;
    const int sc = kv_heads * 8;
    const size_t block_bytes = (size_t)8 * kv_dim + (size_t)16 * sc;
    const uint8_t* blk = kv_map + (size_t)(slot_block_base + (int64_t)block) * block_bytes;
    const uint4* ksrc = reinterpret_cast<const uint4*>(blk + (size_t)loc * kv_dim);
    const uint4* vsrc = reinterpret_cast<const uint4*>(blk + (size_t)4 * kv_dim + (size_t)loc * kv_dim);
    uint4* kdst = reinterpret_cast<uint4*>(k_out + (size_t)ti * kv_dim);
    uint4* vdst = reinterpret_cast<uint4*>(v_out + (size_t)ti * kv_dim);
    const int nvec = kv_dim / 16;
    const int tid = (int)threadIdx.x;
    if (tid < nvec) kdst[tid] = ksrc[tid];
    else if (tid < 2 * nvec) vdst[tid - nvec] = vsrc[tid - nvec];
    const size_t sbase = (size_t)8 * kv_dim + (size_t)loc * (size_t)sc * 4;
    if (tid < sc) {
        k_scale_out[(size_t)ti * sc + tid] = reinterpret_cast<const uint16_t*>(blk + sbase)[tid];
        v_scale_out[(size_t)ti * sc + tid] =
            reinterpret_cast<const uint16_t*>(blk + sbase + (size_t)sc * 2)[tid];
    }
}

__global__ __launch_bounds__(256)
void kv_gather_planar_q8_cached_kernel(const uint8_t* __restrict__ kv_map,
                                       int64_t slot_block_base,
                                       const int32_t* __restrict__ indices, int n_tokens,
                                       const int32_t* __restrict__ prev0_idx, int prev0_n,
                                       const int8_t* __restrict__ prev0_k,
                                       const int8_t* __restrict__ prev0_v,
                                       const uint16_t* __restrict__ prev0_ks,
                                       const uint16_t* __restrict__ prev0_vs,
                                       const int32_t* __restrict__ prev1_idx, int prev1_n,
                                       const int8_t* __restrict__ prev1_k,
                                       const int8_t* __restrict__ prev1_v,
                                       const uint16_t* __restrict__ prev1_ks,
                                       const uint16_t* __restrict__ prev1_vs,
                                       int8_t* __restrict__ k_out, int8_t* __restrict__ v_out,
                                       uint16_t* __restrict__ k_scale_out,
                                       uint16_t* __restrict__ v_scale_out,
                                       int32_t* __restrict__ out_idx, int kv_dim, int kv_heads) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int ti = (int)blockIdx.x * 8 + warp;
    if (ti >= n_tokens) return;
    const int sc = kv_heads * 8;
    const int nvec = kv_dim / 16;
    const int t = indices ? __ldg(indices + ti) : ti;
    int pos = -1, from = -1;
    if (lane == 0) {
        if (out_idx) out_idx[ti] = t;
        int lo = 0, hi = prev0_n - 1;
        while (lo <= hi) {
            const int mid = (lo + hi) >> 1;
            const int pv = prev0_idx[mid];
            if (pv == t) { pos = mid; from = 0; break; }
            if (pv < t) lo = mid + 1; else hi = mid - 1;
        }
        if (pos < 0) {
            lo = 0; hi = prev1_n - 1;
            while (lo <= hi) {
                const int mid = (lo + hi) >> 1;
                const int pv = prev1_idx[mid];
                if (pv == t) { pos = mid; from = 1; break; }
                if (pv < t) lo = mid + 1; else hi = mid - 1;
            }
        }
    }
    pos = __shfl_sync(0xffffffffu, pos, 0);
    from = __shfl_sync(0xffffffffu, from, 0);
    uint4* kdst = reinterpret_cast<uint4*>(k_out + (size_t)ti * kv_dim);
    uint4* vdst = reinterpret_cast<uint4*>(v_out + (size_t)ti * kv_dim);
    uint16_t* ksd = k_scale_out + (size_t)ti * sc;
    uint16_t* vsd = v_scale_out + (size_t)ti * sc;
    if (pos >= 0) {
        const int8_t* pk = from == 0 ? prev0_k : prev1_k;
        const int8_t* pv = from == 0 ? prev0_v : prev1_v;
        const uint16_t* pks = from == 0 ? prev0_ks : prev1_ks;
        const uint16_t* pvs = from == 0 ? prev0_vs : prev1_vs;
        const uint4* ksrc = reinterpret_cast<const uint4*>(pk + (size_t)pos * kv_dim);
        const uint4* vsrc = reinterpret_cast<const uint4*>(pv + (size_t)pos * kv_dim);
        for (int i = lane; i < nvec; i += 32) {
            kdst[i] = ksrc[i];
            vdst[i] = vsrc[i];
        }
        for (int i = lane; i < sc; i += 32) {
            ksd[i] = pks[(size_t)pos * sc + i];
            vsd[i] = pvs[(size_t)pos * sc + i];
        }
    } else {
        const int block = t >> 2;
        const int loc = t & 3;
        const size_t block_bytes = (size_t)8 * kv_dim + (size_t)16 * sc;
        const uint8_t* blk = kv_map + (size_t)(slot_block_base + (int64_t)block) * block_bytes;
        const uint4* ksrc = reinterpret_cast<const uint4*>(blk + (size_t)loc * kv_dim);
        const uint4* vsrc =
            reinterpret_cast<const uint4*>(blk + (size_t)4 * kv_dim + (size_t)loc * kv_dim);
        for (int i = lane; i < nvec; i += 32) {
            kdst[i] = ksrc[i];
            vdst[i] = vsrc[i];
        }
        const size_t sbase = (size_t)8 * kv_dim + (size_t)loc * (size_t)sc * 4;
        for (int i = lane; i < sc; i += 32) {
            ksd[i] = reinterpret_cast<const uint16_t*>(blk + sbase)[i];
            vsd[i] = reinterpret_cast<const uint16_t*>(blk + sbase + (size_t)sc * 2)[i];
        }
    }
}

__global__ __launch_bounds__(64)
void kv_gather_planar_q8_indirect_kernel(const uint8_t* __restrict__ kv_map,
                                         int64_t slot_block_base,
                                         const int32_t* __restrict__ indices,
                                         const int32_t* __restrict__ n_tokens_dev,
                                         int8_t* __restrict__ k_out, int8_t* __restrict__ v_out,
                                         uint16_t* __restrict__ k_scale_out,
                                         uint16_t* __restrict__ v_scale_out, int kv_dim,
                                         int kv_heads) {
    const int n_tok = __ldg(n_tokens_dev);
    const int sc = kv_heads * 8;
    const size_t block_bytes = (size_t)8 * kv_dim + (size_t)16 * sc;
    const int nvec = kv_dim / 16;
    const int tid = (int)threadIdx.x;
    for (int ti = (int)blockIdx.x; ti < n_tok; ti += (int)gridDim.x) {
        const int t = indices[ti];
        const int block = t >> 2;
        const int loc = t & 3;
        const uint8_t* blk = kv_map + (size_t)(slot_block_base + (int64_t)block) * block_bytes;
        const uint4* ksrc = reinterpret_cast<const uint4*>(blk + (size_t)loc * kv_dim);
        const uint4* vsrc = reinterpret_cast<const uint4*>(blk + (size_t)4 * kv_dim + (size_t)loc * kv_dim);
        uint4* kdst = reinterpret_cast<uint4*>(k_out + (size_t)ti * kv_dim);
        uint4* vdst = reinterpret_cast<uint4*>(v_out + (size_t)ti * kv_dim);
        if (tid < nvec) kdst[tid] = ksrc[tid];
        else if (tid < 2 * nvec) vdst[tid - nvec] = vsrc[tid - nvec];
        const size_t sbase = (size_t)8 * kv_dim + (size_t)loc * (size_t)sc * 4;
        if (tid < sc) {
            k_scale_out[(size_t)ti * sc + tid] = reinterpret_cast<const uint16_t*>(blk + sbase)[tid];
            v_scale_out[(size_t)ti * sc + tid] =
                reinterpret_cast<const uint16_t*>(blk + sbase + (size_t)sc * 2)[tid];
        }
    }
}

// Plan deduplicated gather for m=2 MTP verify: sel0 and sel1 are sorted ascending (length <= 512).
// Row 0's tokens sit at union offsets [0 .. n0-1] where n0 = ksel*cr + tail0.
// Emits only row-1 tokens absent from row 0 into new_toks_out[0 .. *new_cnt_out - 1], and writes
// r1_remap_out[0 .. ksel*cr + tail1 - 1] mapping row-1 attention positions into the union buffer.
__global__ __launch_bounds__(512)
void qsa_plan_gather_m2_kernel(const int32_t* __restrict__ sel0,
                               const int32_t* __restrict__ sel1, int ksel,
                               int nb0, int tail0, int nb1, int tail1, int cr,
                               int32_t* __restrict__ new_toks_out,
                               int32_t* __restrict__ new_cnt_out,
                               int32_t* __restrict__ r1_remap_out) {
    __shared__ int32_t sh_sel0[512];
    __shared__ uint32_t sh_new;
    const int tid = (int)threadIdx.x;
    if (tid < ksel) sh_sel0[tid] = sel0[tid];
    if (tid == 0) sh_new = 0u;
    __syncthreads();

    const int n0 = ksel * cr + tail0;
    if (tid < ksel) {
        const int32_t b = sel1[tid];
        // Binary search b in sorted sh_sel0[0..ksel-1].
        int lo = 0, hi = ksel - 1, found = -1;
        while (lo <= hi) {
            const int mid = (lo + hi) >> 1;
            const int32_t mv = sh_sel0[mid];
            if (mv == b) { found = mid; break; }
            if (mv < b) lo = mid + 1;
            else hi = mid - 1;
        }
        const int dst_base = tid * cr;
        if (found >= 0) {
            const int ubase = found * cr;
            for (int c = 0; c < cr; ++c) r1_remap_out[dst_base + c] = ubase + c;
        } else if (b == nb0 && tail0 > 0) {
            for (int c = 0; c < tail0 && c < cr; ++c)
                r1_remap_out[dst_base + c] = ksel * cr + c;
            const int miss = cr - tail0;
            if (miss > 0) {
                const uint32_t pos = atomicAdd(&sh_new, (uint32_t)miss);
                for (int c = tail0; c < cr; ++c) {
                    const int off = (int)pos + (c - tail0);
                    new_toks_out[off] = b * cr + c;
                    r1_remap_out[dst_base + c] = n0 + off;
                }
            }
        } else {
            const uint32_t pos = atomicAdd(&sh_new, (uint32_t)cr);
            for (int c = 0; c < cr; ++c) {
                const int off = (int)pos + c;
                new_toks_out[off] = b * cr + c;
                r1_remap_out[dst_base + c] = n0 + off;
            }
        }
    }
    if (tid == 0 && tail1 > 0) {
        const int dst_base = ksel * cr;
        for (int j = 0; j < tail1; ++j) {
            const int t = nb1 * cr + j;
            if (nb1 == nb0 && j < tail0) {
                r1_remap_out[dst_base + j] = ksel * cr + j;
            } else {
                const uint32_t pos = atomicAdd(&sh_new, 1u);
                new_toks_out[pos] = t;
                r1_remap_out[dst_base + j] = n0 + (int)pos;
            }
        }
    }
    __syncthreads();
    if (tid == 0) *new_cnt_out = (int32_t)sh_new;
}

// Fast multi-token GQA Q8 attention scores (qwen4 QSA shape: 16 q heads, 2 kv heads, head_dim 256).
// Each CTA processes TPB=16 tokens for one kv-head; 8 warps own the 8 q-heads and keep q[8] in
// registers across all TPB tokens, with zero shared memory and zero __syncthreads().
// Exact same lane-strided FMA and shfl_down_sync reduction order as the original kernel.
__global__ __launch_bounds__(256)
void attn_scores_q8_gqa_kernel(const float* __restrict__ q, const int8_t* __restrict__ kq_cache,
                               const uint16_t* __restrict__ k_scale,
                               const int32_t* __restrict__ indices, int n_tokens, int kv_dim,
                               int n_q_heads, int n_kv_heads, int head_dim, float scale,
                               float* __restrict__ scores) {
    constexpr int TPB = 16;
    const int ti0 = (int)blockIdx.x * TPB;
    const int kvh = (int)blockIdx.y;
    if (ti0 >= n_tokens) return;
    const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
    const int h = kvh * 8 + warp;
    const float* qr = q + (size_t)h * 256;
    float qv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = __ldg(qr + lane + i * 32);
    const int nt = (n_tokens - ti0 < TPB) ? (n_tokens - ti0) : TPB;
    float* srow = scores + (size_t)h * n_tokens + ti0;
    for (int k = 0; k < nt; ++k) {
        const int t = indices ? __ldg(indices + ti0 + k) : (ti0 + k);
        const int8_t* kr = kq_cache + (size_t)t * kv_dim + (size_t)kvh * 256;
        const uint16_t* ks = k_scale + ((size_t)t * n_kv_heads + kvh) * 8;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float kv = (float)__ldg(kr + lane + i * 32);
            const float sk = f16v(__ldg(ks + i));
            dot = fmaf(kv * qv[i], sk, dot);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            dot += __shfl_down_sync(0xffffffffu, dot, off);
        if (lane == 0) srow[k] = dot * scale;
    }
}

__global__ void attn_scores_q8_kernel(const float* __restrict__ q,
                                      const int8_t* __restrict__ kq_cache,
                                      const uint16_t* __restrict__ k_scale,
                                      const int32_t* __restrict__ indices, int n_tokens,
                                      int kv_dim, int n_q_heads, int n_kv_heads, int head_dim,
                                      float scale, float* __restrict__ scores) {
    int ti = (int)blockIdx.x;
    int h = (int)blockIdx.y;
    if (ti >= n_tokens) return;
    int t = indices ? indices[ti] : ti;
    int group = n_q_heads / n_kv_heads;
    int kvh = h / group;
    const float* qr = q + (size_t)h * head_dim;
    const int8_t* kr = kq_cache + (size_t)t * kv_dim + (size_t)kvh * head_dim;
    const uint16_t* ks = k_scale + ((size_t)t * n_kv_heads + kvh) * 8;
    float dot = 0.0f;
    for (int d = (int)threadIdx.x; d < head_dim; d += (int)blockDim.x)
        dot = fmaf(qr[d] * (float)kr[d], f16v(ks[d >> 5]), dot);
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    if (threadIdx.x == 0) scores[(size_t)h * n_tokens + ti] = dot * scale;
}

// GQA-shared tiled Q8 PV kernel (qwen4 QSA shape: 16 q heads, 2 kv heads, head_dim=256):
// grid=(2 kv_heads, 8 dim_blocks of 32 dims), 256 threads (8 warps = 8 q-heads).
// Each 32-byte V slice and its single v_scale are loaded once per TILE=256 tokens and reused
// across all 8 q-heads. Exact sequential i = 0..n_tokens-1 FMA order (bit-exact 0.0).
template <bool HAS_IDX>
__global__ __launch_bounds__(256)
void attn_pv_q8_gqa_shared_kernel(const float* __restrict__ probs,
                                  const int8_t* __restrict__ vq_cache,
                                  const uint16_t* __restrict__ v_scale,
                                  const int32_t* __restrict__ indices, int n_tokens,
                                  int kv_dim, int n_kv_heads, float* __restrict__ out_pre) {
    constexpr int TILE = 256;
    const int kvh = (int)blockIdx.x;
    const int bidx = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d_off = bidx * 32 + lane;
    const int h = kvh * 8 + warp;
    const float* pr = probs + (size_t)h * n_tokens;

    __shared__ int32_t sh_t[TILE];
    __shared__ float sh_vs[TILE];
    __shared__ float sh_pr[8][TILE];
    __shared__ int8_t sh_v[TILE][32];

    float sum = 0.0f;
    for (int i0 = 0; i0 < n_tokens; i0 += TILE) {
        const int nt = (n_tokens - i0 < TILE) ? (n_tokens - i0) : TILE;
        if constexpr (HAS_IDX) {
            if (tid < nt) sh_t[tid] = __ldg(indices + i0 + tid);
            for (int j = lane; j < nt; j += 32) sh_pr[warp][j] = __ldg(pr + i0 + j);
            __syncthreads();
            if (tid < nt)
                sh_vs[tid] = f16v(__ldg(v_scale + ((size_t)sh_t[tid] * n_kv_heads + kvh) * 8 + bidx));
            const int nvec = nt * 2;
            for (int vi = tid; vi < nvec; vi += 256) {
                const int j = vi >> 1;
                const int c16 = (vi & 1) * 16;
                const int8_t* src = vq_cache + (size_t)sh_t[j] * kv_dim + (size_t)kvh * 256 + bidx * 32 + c16;
                *reinterpret_cast<uint4*>(&sh_v[j][c16]) = __ldg(reinterpret_cast<const uint4*>(src));
            }
        } else {
            for (int j = lane; j < nt; j += 32) sh_pr[warp][j] = __ldg(pr + i0 + j);
            if (tid < nt)
                sh_vs[tid] = f16v(__ldg(v_scale + ((size_t)(i0 + tid) * n_kv_heads + kvh) * 8 + bidx));
            const int nvec = nt * 2;
            for (int vi = tid; vi < nvec; vi += 256) {
                const int j = vi >> 1;
                const int c16 = (vi & 1) * 16;
                const int8_t* src = vq_cache + (size_t)(i0 + j) * kv_dim + (size_t)kvh * 256 + bidx * 32 + c16;
                *reinterpret_cast<uint4*>(&sh_v[j][c16]) = __ldg(reinterpret_cast<const uint4*>(src));
            }
        }
        __syncthreads();
        int j = 0;
        for (; j + 7 < nt; j += 8) {
#pragma unroll
            for (int u = 0; u < 8; ++u)
                sum = fmaf(sh_pr[warp][j + u], (float)sh_v[j + u][lane] * sh_vs[j + u], sum);
        }
        for (; j < nt; ++j)
            sum = fmaf(sh_pr[warp][j], (float)sh_v[j][lane] * sh_vs[j], sum);
        __syncthreads();
    }
    out_pre[(size_t)h * 256 + d_off] = hval(sum);
}

__global__ void attn_pv_q8_kernel(const float* __restrict__ probs,
                                  const int8_t* __restrict__ vq_cache,
                                  const uint16_t* __restrict__ v_scale,
                                  const int32_t* __restrict__ indices, int n_tokens,
                                  int kv_dim, int n_q_heads, int n_kv_heads, int head_dim,
                                  float* __restrict__ out_pre) {
    int h = (int)blockIdx.x;
    int d = (int)blockIdx.y * (int)blockDim.x + (int)threadIdx.x;
    if (h >= n_q_heads || d >= head_dim) return;
    int group = n_q_heads / n_kv_heads;
    int kvh = h / group;
    const int bidx = d >> 5;
    const float* pr = probs + (size_t)h * n_tokens;
    float sum = 0.0f;
    for (int i = 0; i < n_tokens; ++i) {
        int t = indices ? indices[i] : i;
        const int8_t* vr = vq_cache + (size_t)t * kv_dim + (size_t)kvh * head_dim;
        const float vs = f16v(v_scale[((size_t)t * n_kv_heads + kvh) * 8 + bidx]);
        sum = fmaf(pr[i], (float)vr[d] * vs, sum);
    }
    out_pre[(size_t)h * head_dim + d] = hval(sum);
}

// Copy selected KV rows straight from a host-mapped planar KV store into contiguous device
// gather buffers. One CTA per selected token; threads 0..63 move each 1 KiB half-row as uint4.
__global__ __launch_bounds__(128)
void kv_gather_planar_kernel(const uint16_t* __restrict__ kv_map, int64_t slot_block_base,
                             const int32_t* __restrict__ indices, int n_tokens,
                             uint16_t* __restrict__ k_out, uint16_t* __restrict__ v_out,
                             int kv_dim) {
    const int ti = blockIdx.x;
    if (ti >= n_tokens) return;
    const int t = indices ? indices[ti] : ti;
    const int block = t >> 2;
    const int loc = t & 3;
    const size_t blk_u16 = (size_t)(slot_block_base + (int64_t)block) * (size_t)(8 * kv_dim);
    const uint4* ksrc = reinterpret_cast<const uint4*>(kv_map + blk_u16 + (size_t)loc * kv_dim);
    const uint4* vsrc = reinterpret_cast<const uint4*>(kv_map + blk_u16 +
                                                       (size_t)(4 * kv_dim + loc * kv_dim));
    uint4* kdst = reinterpret_cast<uint4*>(k_out + (size_t)ti * kv_dim);
    uint4* vdst = reinterpret_cast<uint4*>(v_out + (size_t)ti * kv_dim);
    const int nvec = kv_dim / 8;  // 64 uint4 per 512-half row
    const int tid = threadIdx.x;
    if (tid < nvec) kdst[tid] = ksrc[tid];
    else if (tid < 2 * nvec) vdst[tid - nvec] = vsrc[tid - nvec];
}

__global__ void pool_mean4_kernel(const uint16_t* __restrict__ raw_block,
                                  float* __restrict__ mean_rounded, int dim) {
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float sum = 0.0f;
        for (int j = 0; j < 4; ++j) sum += f16v(raw_block[(size_t)j * dim + d]);
        mean_rounded[d] = hval(sum / 4.0f);
    }
}

// Block indexer scores: zero shared memory, zero barriers. Each lane caches its 4 dims across
// up to 4 query heads in registers and streams coalesced uint2 pooled keys via __ldg across
// 256 keys per CTA (8x fewer q_idx loads and CTA schedules than KPB=32).
// Exact same FMA order and warp reduction as the original shared-memory kernel.
__global__ __launch_bounds__(256)
void qsa_block_scores_kernel(const float* __restrict__ q_idx, const uint16_t* __restrict__ pooled,
                             int nb, int ih, int id, float scale, float* __restrict__ scores) {
    constexpr int KPB = 256;
    const int base = (int)blockIdx.x * KPB;
    if (base >= nb) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int d0 = lane * 4;
    float q0[4], q1[4], q2[4], q3[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        q0[i] = (0 < ih) ? __ldg(q_idx + 0 * 128 + d0 + i) : 0.0f;
        q1[i] = (1 < ih) ? __ldg(q_idx + 1 * 128 + d0 + i) : 0.0f;
        q2[i] = (2 < ih) ? __ldg(q_idx + 2 * 128 + d0 + i) : 0.0f;
        q3[i] = (3 < ih) ? __ldg(q_idx + 3 * 128 + d0 + i) : 0.0f;
    }
    const int nk = (nb - base < KPB) ? (nb - base) : KPB;
    if (warp >= nk) return;
    uint2 pv_next = __ldg(reinterpret_cast<const uint2*>(
        pooled + (size_t)(base + warp) * 128 + d0));
    for (int k = warp; k < nk; k += 8) {
        const uint2 pv = pv_next;
        if (k + 8 < nk)
            pv_next = __ldg(reinterpret_cast<const uint2*>(
                pooled + (size_t)(base + k + 8) * 128 + d0));
        const __half2 h0 = *reinterpret_cast<const __half2*>(&pv.x);
        const __half2 h1 = *reinterpret_cast<const __half2*>(&pv.y);
        const float p0 = __low2float(h0), p1 = __high2float(h0);
        const float p2 = __low2float(h1), p3 = __high2float(h1);
        float loc0 = (0 < ih) ? fmaf(q0[0], p0, fmaf(q0[1], p1, fmaf(q0[2], p2, q0[3] * p3))) : 0.0f;
        float loc1 = (1 < ih) ? fmaf(q1[0], p0, fmaf(q1[1], p1, fmaf(q1[2], p2, q1[3] * p3))) : 0.0f;
        float loc2 = (2 < ih) ? fmaf(q2[0], p0, fmaf(q2[1], p1, fmaf(q2[2], p2, q2[3] * p3))) : 0.0f;
        float loc3 = (3 < ih) ? fmaf(q3[0], p0, fmaf(q3[1], p1, fmaf(q3[2], p2, q3[3] * p3))) : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            loc0 += __shfl_down_sync(0xffffffffu, loc0, off);
            loc1 += __shfl_down_sync(0xffffffffu, loc1, off);
            loc2 += __shfl_down_sync(0xffffffffu, loc2, off);
            loc3 += __shfl_down_sync(0xffffffffu, loc3, off);
        }
        if (lane == 0) {
            float s = 0.0f;
            if (0 < ih) s += fmaxf(loc0, 0.0f);
            if (1 < ih) s += fmaxf(loc1, 0.0f);
            if (2 < ih) s += fmaxf(loc2, 0.0f);
            if (3 < ih) s += fmaxf(loc3, 0.0f);
            scores[base + k] = s * scale;
        }
    }
}


// Shared-pooled 2-row block indexer scores (MTP verify): reads pooled[] ONCE for both query rows.
// Exact same FMA and warp-reduction order as qsa_block_scores_kernel (bit-exact 0.0).
// Handles nb1 == nb0 or nb1 == nb0 + 1.
__global__ __launch_bounds__(256)
void qsa_block_scores_m2_kernel(const float* __restrict__ q_idx0, const float* __restrict__ q_idx1,
                                const uint16_t* __restrict__ pooled, int nb0, int nb1,
                                int ih, int id, float scale,
                                float* __restrict__ scores0, float* __restrict__ scores1) {
    constexpr int KPB = 256;
    const int base = (int)blockIdx.x * KPB;
    const int max_nb = (nb1 > nb0) ? nb1 : nb0;
    if (base >= max_nb) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int d0 = lane * 4;
    float qa0[4], qa1[4], qa2[4], qa3[4];
    float qb0[4], qb1[4], qb2[4], qb3[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        qa0[i] = (0 < ih) ? __ldg(q_idx0 + 0 * 128 + d0 + i) : 0.0f;
        qa1[i] = (1 < ih) ? __ldg(q_idx0 + 1 * 128 + d0 + i) : 0.0f;
        qa2[i] = (2 < ih) ? __ldg(q_idx0 + 2 * 128 + d0 + i) : 0.0f;
        qa3[i] = (3 < ih) ? __ldg(q_idx0 + 3 * 128 + d0 + i) : 0.0f;
        qb0[i] = (0 < ih) ? __ldg(q_idx1 + 0 * 128 + d0 + i) : 0.0f;
        qb1[i] = (1 < ih) ? __ldg(q_idx1 + 1 * 128 + d0 + i) : 0.0f;
        qb2[i] = (2 < ih) ? __ldg(q_idx1 + 2 * 128 + d0 + i) : 0.0f;
        qb3[i] = (3 < ih) ? __ldg(q_idx1 + 3 * 128 + d0 + i) : 0.0f;
    }
    const int nk = (max_nb - base < KPB) ? (max_nb - base) : KPB;
    if (warp >= nk) return;
    uint2 pv_next = __ldg(reinterpret_cast<const uint2*>(
        pooled + (size_t)(base + warp) * 128 + d0));
    for (int k = warp; k < nk; k += 8) {
        const uint2 pv = pv_next;
        if (k + 8 < nk)
            pv_next = __ldg(reinterpret_cast<const uint2*>(
                pooled + (size_t)(base + k + 8) * 128 + d0));
        const int idx = base + k;
        const __half2 h0 = *reinterpret_cast<const __half2*>(&pv.x);
        const __half2 h1 = *reinterpret_cast<const __half2*>(&pv.y);
        const float p0 = __low2float(h0), p1 = __high2float(h0);
        const float p2 = __low2float(h1), p3 = __high2float(h1);
        float a0 = (0 < ih) ? fmaf(qa0[0], p0, fmaf(qa0[1], p1, fmaf(qa0[2], p2, qa0[3] * p3))) : 0.0f;
        float a1 = (1 < ih) ? fmaf(qa1[0], p0, fmaf(qa1[1], p1, fmaf(qa1[2], p2, qa1[3] * p3))) : 0.0f;
        float a2 = (2 < ih) ? fmaf(qa2[0], p0, fmaf(qa2[1], p1, fmaf(qa2[2], p2, qa2[3] * p3))) : 0.0f;
        float a3 = (3 < ih) ? fmaf(qa3[0], p0, fmaf(qa3[1], p1, fmaf(qa3[2], p2, qa3[3] * p3))) : 0.0f;
        float b0 = (0 < ih) ? fmaf(qb0[0], p0, fmaf(qb0[1], p1, fmaf(qb0[2], p2, qb0[3] * p3))) : 0.0f;
        float b1 = (1 < ih) ? fmaf(qb1[0], p0, fmaf(qb1[1], p1, fmaf(qb1[2], p2, qb1[3] * p3))) : 0.0f;
        float b2 = (2 < ih) ? fmaf(qb2[0], p0, fmaf(qb2[1], p1, fmaf(qb2[2], p2, qb2[3] * p3))) : 0.0f;
        float b3 = (3 < ih) ? fmaf(qb3[0], p0, fmaf(qb3[1], p1, fmaf(qb3[2], p2, qb3[3] * p3))) : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a0 += __shfl_down_sync(0xffffffffu, a0, off);
            a1 += __shfl_down_sync(0xffffffffu, a1, off);
            a2 += __shfl_down_sync(0xffffffffu, a2, off);
            a3 += __shfl_down_sync(0xffffffffu, a3, off);
            b0 += __shfl_down_sync(0xffffffffu, b0, off);
            b1 += __shfl_down_sync(0xffffffffu, b1, off);
            b2 += __shfl_down_sync(0xffffffffu, b2, off);
            b3 += __shfl_down_sync(0xffffffffu, b3, off);
        }
        if (lane == 0) {
            if (idx < nb0) {
                float s = 0.0f;
                if (0 < ih) s += fmaxf(a0, 0.0f);
                if (1 < ih) s += fmaxf(a1, 0.0f);
                if (2 < ih) s += fmaxf(a2, 0.0f);
                if (3 < ih) s += fmaxf(a3, 0.0f);
                scores0[idx] = s * scale;
            }
            if (idx < nb1) {
                float s = 0.0f;
                if (0 < ih) s += fmaxf(b0, 0.0f);
                if (1 < ih) s += fmaxf(b1, 0.0f);
                if (2 < ih) s += fmaxf(b2, 0.0f);
                if (3 < ih) s += fmaxf(b3, 0.0f);
                scores1[idx] = s * scale;
            }
        }
    }
}

__global__ __launch_bounds__(256)
void qsa_block_scores_batch_kernel(const float* __restrict__ q_idx_base, int q_stride,
                                   const uint16_t* __restrict__ pooled, float* __restrict__ scores,
                                   int64_t pos_base, int score_stride, int ih, int id, int cr,
                                   float scale) {
    constexpr int KPB = 32;
    const int row = (int)blockIdx.y;
    const int nb = (int)((pos_base + row + 1) / cr);
    const int base = (int)blockIdx.x * KPB;
    if (base >= nb) return;
    const float* q_idx = q_idx_base + (size_t)row * q_stride;
    float* score_row = scores + (size_t)row * score_stride;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    __shared__ float sh_q[4 * 128];
    __shared__ uint16_t sh_pt[KPB * 128];
    const int qn = ih * id;
    for (int i = tid; i < qn; i += 256) sh_q[i] = q_idx[i];
    const int nk = (nb - base < KPB) ? (nb - base) : KPB;
    const int nvec = (nk * id) / 8;
    const uint4* src = reinterpret_cast<const uint4*>(pooled + (size_t)base * id);
    uint4* dst = reinterpret_cast<uint4*>(sh_pt);
    for (int i = tid; i < nvec; i += 256) dst[i] = src[i];
    __syncthreads();
    const int d0 = lane * 4;
    for (int k = warp; k < nk; k += 8) {
        const uint2 pv = *reinterpret_cast<const uint2*>(sh_pt + k * 128 + d0);
        const __half2 h0 = *reinterpret_cast<const __half2*>(&pv.x);
        const __half2 h1 = *reinterpret_cast<const __half2*>(&pv.y);
        const float p0 = __low2float(h0), p1 = __high2float(h0);
        const float p2 = __low2float(h1), p3 = __high2float(h1);
        float loc[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) loc[h] = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            if (h < ih) {
                const float* qr = sh_q + h * 128 + d0;
                loc[h] = fmaf(qr[0], p0, fmaf(qr[1], p1, fmaf(qr[2], p2, qr[3] * p3)));
            }
        }
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float v = loc[h];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            loc[h] = v;
        }
        if (lane == 0) {
            float s = 0.0f;
#pragma unroll
            for (int h = 0; h < 4; ++h)
                if (h < ih) s += fmaxf(loc[h], 0.0f);
            score_row[base + k] = s * scale;
        }
    }
}

__global__ void qsa_block_scores_generic_kernel(const float* __restrict__ q_idx,
                                               const uint16_t* __restrict__ pooled, int nb, int ih,
                                               int id, float scale, float* __restrict__ scores) {
    int j = blockIdx.x;
    if (j >= nb) return;
    const uint16_t* pb = pooled + (size_t)j * id;
    float loc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int d = threadIdx.x; d < id; d += blockDim.x) {
        float p = f16v(pb[d]);
        for (int h = 0; h < ih; ++h) loc[h] = fmaf(q_idx[(size_t)h * id + d], p, loc[h]);
    }
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ float sh[4][32];
    for (int h = 0; h < ih; ++h) {
        for (int off = 16; off > 0; off >>= 1) loc[h] += __shfl_down_sync(0xffffffffu, loc[h], off);
        if (lane == 0) sh[h][warp] = loc[h];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int nw = (blockDim.x + 31) >> 5;
        float s = 0.0f;
        for (int h = 0; h < ih; ++h) {
            float dot = 0.0f;
            for (int w = 0; w < nw; ++w) dot += sh[h][w];
            s += fmaxf(dot, 0.0f);
        }
        scores[j] = s * scale;
    }
}

// Top-K block index selection (exact ties: lower index wins) followed by an ascending sort of the
// selected block indices. Uses a single-block 4-pass 8-bit MSD radix select on non-negative float
// scores (O(4*nb + nb) reads instead of O(K*nb)), then index-ordered tie collection and bitonic sort.
__global__ __launch_bounds__(512)
void qsa_topk_blocks_kernel(const float* __restrict__ scores, int nb, int K,
                            int32_t* __restrict__ sel_out) {
    constexpr int NT = 512;
    constexpr int NW = NT / 32;
    __shared__ uint32_t whist[NW * 256];
    __shared__ uint32_t whtot[256];
    __shared__ uint32_t sh_warp_off[NW + 1];
    __shared__ uint32_t sh_digit, sh_rank, sh_cnt;
    __shared__ int32_t sh_sel[512];
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;

    auto ukey = [&](int i) -> uint32_t {
        const float v = scores[i];
        if (v <= 0.0f) return 0u;
        return __float_as_uint(v);
    };

    uint32_t prefix = 0;
    int rank = K;
    for (int pass = 3; pass >= 0; --pass) {
        const int shift = pass * 8;
        for (int i = tid; i < NW * 256; i += NT) whist[i] = 0;
        for (int i = tid; i < 256; i += NT) whtot[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = (shift == 24) ? 0u : ~((1u << (shift + 8)) - 1u);
        uint32_t* myhist = whist + warp * 256;
        for (int i = tid; i < nb; i += NT) {
            const uint32_t u = ukey(i);
            if ((u & hi_mask) == prefix) {
                const uint32_t dg = (u >> shift) & 255u;
                atomicAdd(&myhist[dg], 1u);
            }
        }
        __syncthreads();
        if (tid < 256) {
            uint32_t s = 0;
            for (int w = 0; w < NW; ++w) s += whist[w * 256 + tid];
            whtot[tid] = s;
        }
        __syncthreads();
        if (tid == 0) {
            int rem = rank;
            int chosen = 0;
            for (int dg = 255; dg >= 0; --dg) {
                const int c = (int)whtot[dg];
                if (rem > c) rem -= c;
                else { chosen = dg; break; }
            }
            sh_digit = (uint32_t)chosen;
            sh_rank = (uint32_t)rem;
        }
        __syncthreads();
        prefix |= sh_digit << shift;
        rank = (int)sh_rank;
    }
    const uint32_t T = prefix;

    // Collect strictly-greater indices (count < K), in arbitrary order.
    if (tid == 0) sh_cnt = 0;
    __syncthreads();
    for (int i = tid; i < nb; i += NT) {
        if (ukey(i) > T) {
            const uint32_t pos = atomicAdd(&sh_cnt, 1u);
            sh_sel[pos] = i;
        }
    }
    __syncthreads();
    int filled = (int)sh_cnt;
    int remaining = K - filled;

    // Collect the lowest-index ties at T to fill the remaining slots.
    for (int base = 0; base < nb && remaining > 0; base += NT) {
        const int idx = base + tid;
        const bool take = (idx < nb) && (ukey(idx) == T);
        const unsigned ballot = __ballot_sync(0xffffffffu, take);
        const int rank_w = __popc(ballot & ((lane == 0) ? 0u : ((1u << lane) - 1u)));
        if (lane == 0) sh_warp_off[warp] = __popc(ballot);
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = 0;
            for (int w = 0; w < NW; ++w) {
                const uint32_t c = sh_warp_off[w];
                sh_warp_off[w] = acc;
                acc += c;
            }
            sh_warp_off[NW] = acc;
        }
        __syncthreads();
        if (take) {
            const int pos = (int)(sh_warp_off[warp] + (uint32_t)rank_w);
            if (pos < remaining) sh_sel[filled + pos] = idx;
        }
        const int total = (int)sh_warp_off[NW];
        const int add = (total < remaining) ? total : remaining;
        filled += add;
        remaining -= add;
        __syncthreads();
    }

    // Bitonic sort selected block indices ascending (pad to 512 with INT_MAX).
    for (int i = K + tid; i < 512; i += NT) sh_sel[i] = 0x7fffffff;
    __syncthreads();
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            if ((tid & j) == 0) {
                const int i = tid, ixj = tid | j;
                const bool asc = ((tid & k) == 0);
                const int32_t a = sh_sel[i], b = sh_sel[ixj];
                if ((a > b) == asc) { sh_sel[i] = b; sh_sel[ixj] = a; }
            }
            __syncthreads();
        }
    }
    if (tid < K) sel_out[tid] = sh_sel[tid];
}


// Tiled batched block scores: each CTA handles QT query rows and 32 pooled blocks, reusing each
// pooled tile in shared memory across QT queries. Arithmetic order per dot is identical to the
// single-query kernel.
template <int QT>
__global__ __launch_bounds__(256)
void qsa_block_scores_batch_tiled_kernel(const float* __restrict__ q_idx_base, int q_stride,
                                         const uint16_t* __restrict__ pooled,
                                         float* __restrict__ scores, int64_t pos_base,
                                         int score_stride, int rows, int ih, int id, int cr,
                                         float scale) {
    constexpr int KPB = 128;
    const int row0 = (int)blockIdx.y * QT;
    const int nr = (rows - row0 < QT) ? (rows - row0) : QT;
    const int nb_tile = (int)((pos_base + row0 + nr) / cr);
    const int base = (int)blockIdx.x * KPB;
    if (base >= nb_tile) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    __shared__ uint16_t sh_pt[KPB * 128];
    const int nk = (nb_tile - base < KPB) ? (nb_tile - base) : KPB;
    const int nvec = (nk * id) / 8;
    const uint4* src = reinterpret_cast<const uint4*>(pooled + (size_t)base * id);
    uint4* dst = reinterpret_cast<uint4*>(sh_pt);
    for (int i = tid; i < nvec; i += 256) dst[i] = src[i];
    __syncthreads();
    const int d0 = lane * 4;
    for (int qt = 0; qt < nr; ++qt) {
        const int row = row0 + qt;
        // Recompute this row's nb (varies only by row's visible count; CTA rows differ slightly).
        int nb_row = (int)((pos_base + row + 1) / cr);
        if (base >= nb_row) continue;
        const float* q_idx = q_idx_base + (size_t)row * q_stride;
        float qv[4][4];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            if (h < ih) {
                const float4 q = *reinterpret_cast<const float4*>(q_idx + h * 128 + d0);
                qv[h][0] = q.x; qv[h][1] = q.y; qv[h][2] = q.z; qv[h][3] = q.w;
            } else {
                qv[h][0] = qv[h][1] = qv[h][2] = qv[h][3] = 0.0f;
            }
        }
        const int nk_row = (nb_row - base < KPB) ? (nb_row - base) : KPB;
        float* score_row = scores + (size_t)row * score_stride;
        for (int k = warp; k < nk_row; k += 8) {
            const uint2 pv = *reinterpret_cast<const uint2*>(sh_pt + k * 128 + d0);
            const __half2 h0b = *reinterpret_cast<const __half2*>(&pv.x);
            const __half2 h1b = *reinterpret_cast<const __half2*>(&pv.y);
            const float p0 = __low2float(h0b), p1 = __high2float(h0b);
            const float p2 = __low2float(h1b), p3 = __high2float(h1b);
            float loc[4];
#pragma unroll
            for (int h = 0; h < 4; ++h)
                loc[h] = fmaf(qv[h][0], p0, fmaf(qv[h][1], p1, fmaf(qv[h][2], p2, qv[h][3] * p3)));
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float v = loc[h];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
                loc[h] = v;
            }
            if (lane == 0) {
                float sm = 0.0f;
#pragma unroll
                for (int h = 0; h < 4; ++h)
                    if (h < ih) sm += fmaxf(loc[h], 0.0f);
                score_row[base + k] = sm * scale;
            }
        }
    }
}

// Fast FP32 outer-product indexer block-score kernel. 8 queries x 64 keys x 128 dims,
// 128 threads (16 threads/query, 4 keys/thread), double-buffered FP32 key tile in shared.
// 24 KiB shared -> 4 blocks/SM; bit-identical sequential d=0..127 accumulation to the
// previous 16-query version (each thread independently accumulates d in order).
template <int K_ITERS = 8>
__global__ __launch_bounds__(128)
void qsa_block_scores_fast_kernel(const float* __restrict__ q_idx, int q_stride,
                                  const uint16_t* __restrict__ pooled, float* __restrict__ scores,
                                  int64_t pos_base, int max_nb, int rows, int score_stride,
                                  float scale) {
    constexpr int BMQ = 8, BN = 64, BK = 16;
    __shared__ __align__(16) float sh_q[128][BMQ * 4];
    __shared__ __align__(16) float sh_p[2][BK][BN];
    const int tid = threadIdx.x;  // 128
    const int q_base = (int)blockIdx.y * BMQ;
    // Load 8 queries x 4 heads x 128 dims into transposed shared [d][q*4+h].
    for (int f4 = tid; f4 < BMQ * 4 * 32; f4 += 128) {
        const int rh = f4 >> 5;             // q_local*4 + h
        const int q_local = rh >> 2;
        const int h = rh & 3;
        const int d4 = (f4 & 31) * 4;
        const int q_glb = q_base + q_local;
        float4 v = (q_glb < rows)
            ? *reinterpret_cast<const float4*>(q_idx + (size_t)q_glb * q_stride + (size_t)h * 128 + d4)
            : make_float4(0.f, 0.f, 0.f, 0.f);
        const int col = q_local * 4 + h;
        sh_q[d4 + 0][col] = v.x;
        sh_q[d4 + 1][col] = v.y;
        sh_q[d4 + 2][col] = v.z;
        sh_q[d4 + 3][col] = v.w;
    }
    __syncthreads();
    const int q_local = tid >> 4;           // 0..7
    const int kg = tid & 15;                // 16 threads/query, 4 keys each
    const int q_glb = q_base + q_local;
    const int k_start = (int)blockIdx.x * (BN * K_ITERS);
    const int k_limit = (max_nb < k_start + BN * K_ITERS) ? max_nb : (k_start + BN * K_ITERS);
    auto load_p = [&](int buf, int k_base, int dim0) {
        const int r = tid >> 1;
        const int ksub = (tid & 1) * 8;
        const int kg_row = k_base + r;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (kg_row < max_nb) {
            v = *reinterpret_cast<const uint4*>(pooled + (size_t)kg_row * 128 + dim0 + ksub);
        }
        const uint32_t bits[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const __half2 hh = *reinterpret_cast<const __half2*>(&bits[t]);
            const float2 f = __half22float2(hh);
            sh_p[buf][ksub + 2 * t][r] = f.x;
            sh_p[buf][ksub + 2 * t + 1][r] = f.y;
        }
    };
    for (int k_base = k_start; k_base < k_limit; k_base += BN) {
        float acc[4][4];
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int h = 0; h < 4; ++h) acc[k][h] = 0.0f;
        load_p(0, k_base, 0);
        __syncthreads();
        int buf = 0;
        for (int d0 = 0; d0 < 128; d0 += BK) {
            if (d0 + BK < 128) load_p(buf ^ 1, k_base, d0 + BK);
#pragma unroll
            for (int kk = 0; kk < BK; ++kk) {
                const float4 qv = *reinterpret_cast<const float4*>(&sh_q[d0 + kk][q_local * 4]);
                const int kcol = kg * 4;
                const float4 p0 = *reinterpret_cast<const float4*>(&sh_p[buf][kk][kcol]);
                const float pv[4] = {p0.x, p0.y, p0.z, p0.w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    acc[k][0] = __fmaf_rn(qv.x, pv[k], acc[k][0]);
                    acc[k][1] = __fmaf_rn(qv.y, pv[k], acc[k][1]);
                    acc[k][2] = __fmaf_rn(qv.z, pv[k], acc[k][2]);
                    acc[k][3] = __fmaf_rn(qv.w, pv[k], acc[k][3]);
                }
            }
            __syncthreads();
            buf ^= 1;
        }
        if (q_glb < rows) {
            float* srow = scores + (size_t)q_glb * score_stride + k_base + kg * 4;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k_base + kg * 4 + k < max_nb) {
                    float sm = fmaxf(acc[k][0], 0.f) + fmaxf(acc[k][1], 0.f) +
                               fmaxf(acc[k][2], 0.f) + fmaxf(acc[k][3], 0.f);
                    srow[k] = sm * scale;
                }
            }
        }
    }
}

__global__ __launch_bounds__(512)
void qsa_topk_blocks_batch_kernel(const float* __restrict__ scores_base, int score_stride,
                                  int64_t pos_base, int K, int cr,
                                  int32_t* __restrict__ sel_base) {
    constexpr int NT = 512;
    constexpr int NW = NT / 32;
    __shared__ uint32_t whist[NW * 256];
    __shared__ uint32_t whtot[256];
    __shared__ uint32_t sh_warp_off[NW + 1];
    __shared__ uint32_t sh_digit, sh_rank, sh_cnt;
    __shared__ int32_t sh_sel[512];
    const int row = (int)blockIdx.x;
    const int nb = (int)((pos_base + row + 1) / cr);
    const float* scores = scores_base + (size_t)row * score_stride;
    int32_t* sel_out = sel_base + (size_t)row * K;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    auto ukey = [&](int i) -> uint32_t {
        const float v = scores[i];
        if (v <= 0.0f) return 0u;
        return __float_as_uint(v);
    };
    uint32_t prefix = 0;
    int rank = K;
    for (int pass = 3; pass >= 0; --pass) {
        const int shift = pass * 8;
        for (int i = tid; i < NW * 256; i += NT) whist[i] = 0;
        for (int i = tid; i < 256; i += NT) whtot[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = (shift == 24) ? 0u : ~((1u << (shift + 8)) - 1u);
        uint32_t* myhist = whist + warp * 256;
        for (int i = tid; i < nb; i += NT) {
            const uint32_t u = ukey(i);
            if ((u & hi_mask) == prefix) {
                const uint32_t dg = (u >> shift) & 255u;
                atomicAdd(&myhist[dg], 1u);
            }
        }
        __syncthreads();
        if (tid < 256) {
            uint32_t s = 0;
            for (int w = 0; w < NW; ++w) s += whist[w * 256 + tid];
            whtot[tid] = s;
        }
        __syncthreads();
        if (tid == 0) {
            int rem = rank;
            int chosen = 0;
            for (int dg = 255; dg >= 0; --dg) {
                const int c = (int)whtot[dg];
                if (rem > c) rem -= c;
                else { chosen = dg; break; }
            }
            sh_digit = (uint32_t)chosen;
            sh_rank = (uint32_t)rem;
        }
        __syncthreads();
        prefix |= sh_digit << shift;
        rank = (int)sh_rank;
    }
    const uint32_t T = prefix;
    if (tid == 0) sh_cnt = 0;
    __syncthreads();
    for (int i = tid; i < nb; i += NT) {
        if (ukey(i) > T) {
            const uint32_t pos = atomicAdd(&sh_cnt, 1u);
            sh_sel[pos] = i;
        }
    }
    __syncthreads();
    int filled = (int)sh_cnt;
    int remaining = K - filled;
    for (int base = 0; base < nb && remaining > 0; base += NT) {
        const int idx = base + tid;
        const bool take = (idx < nb) && (ukey(idx) == T);
        const unsigned ballot = __ballot_sync(0xffffffffu, take);
        const int rank_w = __popc(ballot & ((lane == 0) ? 0u : ((1u << lane) - 1u)));
        if (lane == 0) sh_warp_off[warp] = __popc(ballot);
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = 0;
            for (int w = 0; w < NW; ++w) {
                const uint32_t c = sh_warp_off[w];
                sh_warp_off[w] = acc;
                acc += c;
            }
            sh_warp_off[NW] = acc;
        }
        __syncthreads();
        if (take) {
            const int pos = (int)(sh_warp_off[warp] + (uint32_t)rank_w);
            if (pos < remaining) sh_sel[filled + pos] = idx;
        }
        const int total = (int)sh_warp_off[NW];
        const int add = (total < remaining) ? total : remaining;
        filled += add;
        remaining -= add;
        __syncthreads();
    }
    for (int i = K + tid; i < 512; i += NT) sh_sel[i] = 0x7fffffff;
    __syncthreads();
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            if ((tid & j) == 0) {
                const int i = tid, ixj = tid | j;
                const bool asc = ((tid & k) == 0);
                const int32_t a = sh_sel[i], b = sh_sel[ixj];
                if ((a > b) == asc) { sh_sel[i] = b; sh_sel[ixj] = a; }
            }
            __syncthreads();
        }
    }
    if (tid < K) sel_out[tid] = sh_sel[tid];
}

__global__ void qsa_expand_indices_batch_kernel(const int32_t* __restrict__ sel_base, int K,
                                                int32_t* __restrict__ idx_base, int64_t pos_base,
                                                int cr, int nmax) {
    const int row = (int)blockIdx.x;
    const int visible = (int)(pos_base + row + 1);
    const int nb = visible / cr;
    const int tail = visible - nb * cr;
    const int kt = K * cr;
    const int nsel = kt + tail;
    const int32_t* sel = sel_base + (size_t)row * K;
    int32_t* out = idx_base + (size_t)row * nmax;
    for (int i = threadIdx.x; i < nsel; i += blockDim.x) {
        if (i < kt) {
            const int b = sel[i / cr];
            out[i] = b * cr + (i % cr);
        } else {
            out[i] = nb * cr + (i - kt);
        }
    }
}

__global__ void qsa_expand_indices_kernel(const int32_t* __restrict__ sel_blocks, int k, int nb,
                                          int visible, int cr, int32_t* __restrict__ indices_out,
                                          int nsel) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nsel) return;
    int kt = k * cr;
    if (i < kt) {
        int b = sel_blocks[i / cr];
        indices_out[i] = b * cr + (i % cr);
    } else {
        indices_out[i] = nb * cr + (i - kt);
    }
    (void)visible;
}

__global__ void attn_scores_kernel(const float* __restrict__ q, const uint16_t* __restrict__ k_cache,
                                   const int32_t* __restrict__ indices, int n_tokens, int kv_dim,
                                   int n_q_heads, int n_kv_heads, int head_dim, float scale,
                                   float* __restrict__ scores) {
    int ti = blockIdx.x;
    int h = blockIdx.y;
    if (ti >= n_tokens) return;
    int t = indices ? indices[ti] : ti;
    int group = n_q_heads / n_kv_heads;
    int kvh = h / group;
    const float* qr = q + (size_t)h * head_dim;
    const uint16_t* kr = k_cache + (size_t)t * kv_dim + (size_t)kvh * head_dim;
    float dot = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x)
        dot = fmaf(qr[d], f16v(kr[d]), dot);
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    if (threadIdx.x == 0) scores[(size_t)h * n_tokens + ti] = dot * scale;
}

__global__ void attn_softmax_kernel(const float* __restrict__ scores, float* __restrict__ probs,
                                    int n_tokens, int n_heads) {
    int h = blockIdx.x;
    if (h >= n_heads) return;
    const float* sr = scores + (size_t)h * n_tokens;
    float* pr = probs + (size_t)h * n_tokens;
    float mx = -1e30f;
    for (int i = threadIdx.x; i < n_tokens; i += blockDim.x) mx = fmaxf(mx, sr[i]);
    __shared__ float red[8];
    __shared__ float sh_mx, sh_inv;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        int nw = (blockDim.x + 31) >> 5;
        float m = -1e30f;
        for (int w = 0; w < nw; ++w) m = fmaxf(m, red[w]);
        sh_mx = m;
    }
    __syncthreads();
    mx = sh_mx;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n_tokens; i += blockDim.x) {
        float e = expf(sr[i] - mx);
        pr[i] = e;
        sum += e;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        int nw = (blockDim.x + 31) >> 5;
        float s = 0.0f;
        for (int w = 0; w < nw; ++w) s += red[w];
        sh_inv = 1.0f / s;
    }
    __syncthreads();
    float inv = sh_inv;
    for (int i = threadIdx.x; i < n_tokens; i += blockDim.x) pr[i] *= inv;
}

__global__ void attn_pv_kernel(const float* __restrict__ probs, const uint16_t* __restrict__ v_cache,
                               const int32_t* __restrict__ indices, int n_tokens, int kv_dim,
                               int n_q_heads, int n_kv_heads, int head_dim, float* __restrict__ out_pre) {
    int h = blockIdx.x;
    int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (h >= n_q_heads || d >= head_dim) return;
    int group = n_q_heads / n_kv_heads;
    int kvh = h / group;
    const float* pr = probs + (size_t)h * n_tokens;
    float sum = 0.0f;
    for (int i = 0; i < n_tokens; ++i) {
        int t = indices ? indices[i] : i;
        const uint16_t* vr = v_cache + (size_t)t * kv_dim + (size_t)kvh * head_dim;
        sum = fmaf(pr[i], f16v(vr[d]), sum);
    }
    out_pre[(size_t)h * head_dim + d] = hval(sum);
}

inline int grid1(int n, int block) { return (n + block - 1) / block; }

}  // namespace

void argmax_rows(const float* logits, int m, int n, int32_t* out_dev, float* scratch, cudaStream_t s) {
    if (m <= 0 || n <= 0) return;
    const int nb = kArgmaxBlocks;
    float* bval = scratch;
    int32_t* bidx = reinterpret_cast<int32_t*>(scratch + (size_t)m * nb);
    for (int r = 0; r < m; ++r) {
        const float* row = logits + (size_t)r * n;
        argmax_block_kernel<<<nb, 256, 0, s>>>(row, n, bval + (size_t)r * nb,
                                               bidx + (size_t)r * nb);
        argmax_final_kernel<<<1, 1, 0, s>>>(bval + (size_t)r * nb, bidx + (size_t)r * nb, nb,
                                            out_dev + r);
    }
    check_cuda(cudaGetLastError(), "argmax_rows");
}


void copy_f32(float* dst, const float* src, int n, cudaStream_t s) {
    if (n <= 0) return;
    copy_kernel<<<grid1(n, 256), 256, 0, s>>>(dst, src, n);
    check_cuda(cudaGetLastError(), "copy_f32");
}
void round_half_f32(float* dst, const float* src, int n, cudaStream_t s) {
    if (n <= 0) return;
    round_half_kernel<<<grid1(n, 256), 256, 0, s>>>(dst, src, n);
    check_cuda(cudaGetLastError(), "round_half_f32");
}
void matvec_raw(const uint16_t* w, bool bf16, const float* x, float* y, int n_out, int n_in,
                cudaStream_t s) {
    matvec_raw_kernel<<<n_out, 128, 0, s>>>(w, bf16 ? 1 : 0, x, y, n_out, n_in);
    check_cuda(cudaGetLastError(), "matvec_raw");
}
void rms_norm(const float* x, const uint16_t* w, bool w_bf16, float* y, int rows, int dim, int groups,
              float bias, float eps, int order, bool round_half, cudaStream_t s) {
    rms_norm_kernel<<<rows, 256, 0, s>>>(x, w, w_bf16 ? 1 : 0, y, rows, dim, groups, bias, eps, order,
                                         round_half ? 1 : 0);
    check_cuda(cudaGetLastError(), "rms_norm");
}
void gated_rms_norm_sigmoid(const float* x, const uint16_t* w_bf16, const float* gate, float* y,
                            int rows, int dim, float eps, cudaStream_t s) {
    gated_rms_norm_kernel<<<rows, 256, 0, s>>>(x, w_bf16, gate, y, rows, dim, eps);
    check_cuda(cudaGetLastError(), "gated_rms_norm_sigmoid");
}
void gated_rms_norm_sigmoid_f16(const float* x, const uint16_t* w_bf16, const float* gate,
                                uint16_t* y, int rows, int dim, float eps, cudaStream_t s) {
    gated_rms_norm_f16_kernel<<<rows, 256, 0, s>>>(x, w_bf16, gate, y, rows, dim, eps);
    check_cuda(cudaGetLastError(), "gated_rms_norm_sigmoid_f16");
}
void rope_apply(const float* in, float* out, int n_heads, int head_dim, int rotary_dim, int64_t pos,
                const float* inv_freq, const int32_t* mrope, cudaStream_t s) {
    rope_apply_kernel<<<n_heads, 128, 0, s>>>(in, out, head_dim, rotary_dim, pos, inv_freq, mrope);
    check_cuda(cudaGetLastError(), "rope_apply");
}
void norm_rope_fused(const float* raw, float* out, int n_heads, int head_dim, int rotary_dim,
                     const uint16_t* norm_w_bf16, float bias, float eps, int64_t pos,
                     const float* inv_freq, const int32_t* mrope, cudaStream_t s) {
    size_t smem = (size_t)head_dim * sizeof(float);
    norm_rope_fused_kernel<<<n_heads, 128, smem, s>>>(raw, out, head_dim, rotary_dim, norm_w_bf16, bias,
                                                      eps, pos, inv_freq, mrope);
    check_cuda(cudaGetLastError(), "norm_rope_fused");
}
void deinterleave_qg(const float* qg, float* q, float* g, int heads, int head_dim, cudaStream_t s) {
    int total = heads * head_dim;
    deinterleave_qg_kernel<<<grid1(total, 256), 256, 0, s>>>(qg, q, g, total, head_dim);
    check_cuda(cudaGetLastError(), "deinterleave_qg");
}
void ple_gate(const float* key_n, const float* query_n, const float* value, float* gated, int H,
              int D, float gate_scale, cudaStream_t s) {
    ple_gate_kernel<<<H, 256, 0, s>>>(key_n, query_n, value, gated, D, gate_scale);
    check_cuda(cudaGetLastError(), "ple_gate");
}
void ple_conv_step(const uint16_t* conv_w_f16, uint16_t* state_bits, const float* normed,
                   const float* gated, float* streams, int channels, int win, int dilation,
                   cudaStream_t s) {
    ple_conv_step_kernel<<<grid1(channels, 256), 256, 0, s>>>(conv_w_f16, state_bits, normed, gated,
                                                              streams, channels, win, dilation);
    check_cuda(cudaGetLastError(), "ple_conv_step");
}
void gdn_conv_step(const float* qkv, const uint16_t* conv_w_bf16, uint16_t* state_bits,
                   float* conv_out, int channels, int K, cudaStream_t s) {
    gdn_conv_step_kernel<<<grid1(channels, 256), 256, 0, s>>>(qkv, conv_w_bf16, state_bits, conv_out,
                                                              channels, K);
    check_cuda(cudaGetLastError(), "gdn_conv_step");
}
void gdn_beta_g(const float* b, const float* a, const uint16_t* dt_bias_bf16,
                const uint16_t* a_log_bf16, float* beta, float* g, int nv, cudaStream_t s) {
    gdn_beta_g_kernel<<<grid1(nv, 128), 128, 0, s>>>(b, a, dt_bias_bf16, a_log_bf16, beta, g, nv);
    check_cuda(cudaGetLastError(), "gdn_beta_g");
}
void gdn_recurrence(const float* conv_out, const float* g, const float* beta, uint16_t* state_fp16,
                    float* core_out, int nk, int nv, int kd, int vd, bool vhead_interleaved,
                    cudaStream_t s) {
    gdn_recurrence_kernel<<<nv, 128, 0, s>>>(conv_out, g, beta, state_fp16, core_out, nk, nv, kd,
                                             vd, vhead_interleaved ? 1 : 0);
    check_cuda(cudaGetLastError(), "gdn_recurrence");
}
void silu_mul_half(const float* gate, const float* up, float* act, int n, cudaStream_t s) {
    silu_mul_half_kernel<<<grid1(n, 256), 256, 0, s>>>(gate, up, act, n);
    check_cuda(cudaGetLastError(), "silu_mul_half");
}
void silu_mul_f32(const float* gate, const float* up, float* act, int n, cudaStream_t s) {
    silu_mul_f32_kernel<<<grid1(n, 256), 256, 0, s>>>(gate, up, act, n);
    check_cuda(cudaGetLastError(), "silu_mul_f32");
}
void silu_mul_half_h2h(const uint16_t* gate, const uint16_t* up, uint16_t* act, int n,
                       cudaStream_t s) {
    silu_mul_half_h2h_kernel<<<grid1(n, 256), 256, 0, s>>>(gate, up, act, n);
    check_cuda(cudaGetLastError(), "silu_mul_half_h2h");
}
void hc_mixed(const float* normed, const float* g, float* mixed, int H, int D, cudaStream_t s) {
    hc_mixed_kernel<<<grid1(D, 256), 256, 0, s>>>(normed, g, mixed, H, D);
    check_cuda(cudaGetLastError(), "hc_mixed");
}
void hc_post(const float* dinj, float* post, int H, cudaStream_t s) {
    hc_post_kernel<<<1, 32, 0, s>>>(dinj, post, H);
    check_cuda(cudaGetLastError(), "hc_post");
}
void silu_div(const float* in, float* out, int n, float div, cudaStream_t s) {
    silu_div_kernel<<<grid1(n, 256), 256, 0, s>>>(in, out, n, div);
    check_cuda(cudaGetLastError(), "silu_div");
}
void apply_streams(float* streams, const float* post, const float* y, int H, int D, cudaStream_t s) {
    int total = H * D;
    apply_streams_kernel<<<grid1(total, 256), 256, 0, s>>>(streams, post, y, H, D);
    check_cuda(cudaGetLastError(), "apply_streams");
}
void expand_streams(const float* emb, float* streams, int H, int D, cudaStream_t s) {
    int total = H * D;
    expand_streams_kernel<<<grid1(total, 256), 256, 0, s>>>(emb, streams, H, D);
    check_cuda(cudaGetLastError(), "expand_streams");
}
void moe_route(const float* logits, int E, int K, int32_t* sel, float* weights, cudaStream_t s) {
    moe_route_kernel<<<1, 32, 0, s>>>(logits, E, K, sel, weights, nullptr);
    check_cuda(cudaGetLastError(), "moe_route");
}
void moe_route_mapped(const float* logits, int E, int K, int32_t* sel, float* weights,
                      int* done_flag, cudaStream_t s) {
    moe_route_kernel<<<1, 32, 0, s>>>(logits, E, K, sel, weights, done_flag);
    check_cuda(cudaGetLastError(), "moe_route_mapped");
}
void weighted_add(float* acc, const float* src, float weight, int n, cudaStream_t s) {
    weighted_add_kernel<<<grid1(n, 256), 256, 0, s>>>(acc, src, weight, n);
    check_cuda(cudaGetLastError(), "weighted_add");
}
void moe_finalize(const float* routed, const float* shared, const float* shared_logit, float* out,
                  int H, cudaStream_t s) {
    moe_finalize_kernel<<<grid1(H, 256), 256, 0, s>>>(routed, shared, shared_logit, out, H);
    check_cuda(cudaGetLastError(), "moe_finalize");
}
void moe_weighted_finalize_grouped(const float* dy_all, const float* rw, const float* shared,
                                   const float* shared_logit, float* out, int H, int K,
                                   cudaStream_t s) {
    moe_weighted_finalize_grouped_kernel<<<grid1(H, 256), 256, 0, s>>>(
        dy_all, rw, shared, shared_logit, out, H, K);
    check_cuda(cudaGetLastError(), "moe_weighted_finalize_grouped");
}
void moe_weighted_finalize_grouped_multi(const float* dy_all, const float* rw,
                                          const float* shared, const float* shared_logit,
                                          float* out, int m, int H, int K, cudaStream_t s) {
    const int total = m * H;
    moe_weighted_finalize_grouped_multi_kernel<<<(total + 255) / 256, 256, 0, s>>>(
        dy_all, rw, shared, shared_logit, out, m, H, K);
    check_cuda(cudaGetLastError(), "moe_weighted_finalize_grouped_multi");
}
void qsa_attend_single_v(const float* v, float* o_pre, int q_heads, int kv_heads, int head_dim,
                         cudaStream_t s) {
    int total = q_heads * head_dim;
    qsa_attend_single_v_kernel<<<grid1(total, 256), 256, 0, s>>>(v, o_pre, q_heads, kv_heads, head_dim);
    check_cuda(cudaGetLastError(), "qsa_attend_single_v");
}
void sigmoid_gate_mul_half(float* o, const float* g, int n, cudaStream_t s) {
    gate_mul_kernel<<<grid1(n, 256), 256, 0, s>>>(o, g, n);
    check_cuda(cudaGetLastError(), "sigmoid_gate_mul_half");
}
void sigmoid_gate_mul_f16(const float* o, const float* g, uint16_t* dst, int n, cudaStream_t s) {
    gate_mul_f16_kernel<<<grid1(n, 256), 256, 0, s>>>(o, g, dst, n);
    check_cuda(cudaGetLastError(), "sigmoid_gate_mul_f16");
}
void store_half_bits(const float* src, uint16_t* dst, int n, cudaStream_t s) {
    store_half_bits_kernel<<<grid1(n, 256), 256, 0, s>>>(src, dst, n);
    check_cuda(cudaGetLastError(), "store_half_bits");
}
void store_half_planar_kv(const float* k_src, const float* v_src, uint16_t* k_dst,
                          uint16_t* v_dst, int kv_dim, cudaStream_t s) {
    store_half_planar_kv_kernel<<<1, 256, 0, s>>>(k_src, v_src, k_dst, v_dst, kv_dim);
    check_cuda(cudaGetLastError(), "store_half_planar_kv");
}
void kv_gather_planar(const uint16_t* kv_map, int64_t slot_block_base, const int32_t* indices,
                      int n_tokens, uint16_t* k_out, uint16_t* v_out, int kv_dim, cudaStream_t s) {
    if (n_tokens <= 0) return;
    if (kv_dim != 512) throw std::runtime_error("kv_gather_planar expects kv_dim 512");
    kv_gather_planar_kernel<<<n_tokens, 128, 0, s>>>(kv_map, slot_block_base, indices, n_tokens,
                                                      k_out, v_out, kv_dim);
    check_cuda(cudaGetLastError(), "kv_gather_planar");
}
void quantize_kv_half_to_q8(const uint16_t* k_rows, const uint16_t* v_rows, int8_t* kq,
                            int8_t* vq, uint16_t* k_scale, uint16_t* v_scale, int m, int kv_dim,
                            int kv_heads, cudaStream_t s) {
    if (m <= 0) return;
    if (kv_dim != kv_heads * 256)
        throw std::runtime_error("quantize_kv_half_to_q8: bad kv shape");
    quantize_kv_head_kernel<true><<<dim3((unsigned)m, (unsigned)kv_heads, 1), 128, 0, s>>>(
        k_rows, v_rows, kq, vq, k_scale, v_scale, m, kv_dim, kv_heads);
    check_cuda(cudaGetLastError(), "quantize_kv_half_to_q8");
}

void quantize_kv_f32_to_q8(const float* k_rows, const float* v_rows, int8_t* kq, int8_t* vq,
                           uint16_t* k_scale, uint16_t* v_scale, int m, int kv_dim, int kv_heads,
                           cudaStream_t s) {
    if (m <= 0) return;
    if (kv_dim != kv_heads * 256)
        throw std::runtime_error("quantize_kv_f32_to_q8: bad kv shape");
    quantize_kv_head_kernel<false><<<dim3((unsigned)m, (unsigned)kv_heads, 1), 128, 0, s>>>(
        k_rows, v_rows, kq, vq, k_scale, v_scale, m, kv_dim, kv_heads);
    check_cuda(cudaGetLastError(), "quantize_kv_f32_to_q8");
}

void store_q8_planar_token(const int8_t* k_row, const int8_t* v_row, const uint16_t* k_scale,
                           const uint16_t* v_scale, void* kv_block, int loc, int kv_dim,
                           int kv_heads, cudaStream_t s) {
    if (kv_dim != kv_heads * 256)
        throw std::runtime_error("store_q8_planar_token: bad kv shape");
    store_q8_planar_token_kernel<<<1, 128, 0, s>>>(
        k_row, v_row, k_scale, v_scale, reinterpret_cast<uint8_t*>(kv_block), loc, kv_dim,
        kv_heads);
    check_cuda(cudaGetLastError(), "store_q8_planar_token");
}

void kv_gather_planar_q8(const void* kv_map, int64_t slot_block_base, const int32_t* indices,
                         int n_tokens, int8_t* k_out, int8_t* v_out, uint16_t* k_scale_out,
                         uint16_t* v_scale_out, int kv_dim, int kv_heads, cudaStream_t s) {
    if (n_tokens <= 0) return;
    if (kv_dim != kv_heads * 256)
        throw std::runtime_error("kv_gather_planar_q8: bad kv shape");
    kv_gather_planar_q8_kernel<<<n_tokens, 64, 0, s>>>(
        reinterpret_cast<const uint8_t*>(kv_map), slot_block_base, indices, n_tokens, k_out, v_out,
        k_scale_out, v_scale_out, kv_dim, kv_heads);
    check_cuda(cudaGetLastError(), "kv_gather_planar_q8");
}

void kv_gather_planar_q8_cached(const void* kv_map, int64_t slot_block_base,
                                const int32_t* indices, int n_tokens,
                                const int32_t* prev0_idx, int prev0_n,
                                const int8_t* prev0_k, const int8_t* prev0_v,
                                const uint16_t* prev0_ks, const uint16_t* prev0_vs,
                                const int32_t* prev1_idx, int prev1_n,
                                const int8_t* prev1_k, const int8_t* prev1_v,
                                const uint16_t* prev1_ks, const uint16_t* prev1_vs,
                                int8_t* k_out, int8_t* v_out, uint16_t* k_scale_out,
                                uint16_t* v_scale_out, int32_t* out_idx, int kv_dim,
                                int kv_heads, cudaStream_t s) {
    if (n_tokens <= 0) return;
    if (kv_dim != kv_heads * 256)
        throw std::runtime_error("kv_gather_planar_q8_cached: bad kv shape");
    const int blocks = (n_tokens + 7) / 8;
    kv_gather_planar_q8_cached_kernel<<<blocks, 256, 0, s>>>(
        reinterpret_cast<const uint8_t*>(kv_map), slot_block_base, indices, n_tokens,
        prev0_idx, prev0_n, prev0_k, prev0_v, prev0_ks, prev0_vs,
        prev1_idx, prev1_n, prev1_k, prev1_v, prev1_ks, prev1_vs,
        k_out, v_out, k_scale_out, v_scale_out, out_idx, kv_dim, kv_heads);
    check_cuda(cudaGetLastError(), "kv_gather_planar_q8_cached");
}

void kv_gather_planar_q8_indirect(const void* kv_map, int64_t slot_block_base,
                                  const int32_t* indices, const int32_t* n_tokens_dev,
                                  int max_tokens, int8_t* k_out, int8_t* v_out,
                                  uint16_t* k_scale_out, uint16_t* v_scale_out,
                                  int kv_dim, int kv_heads, cudaStream_t s) {
    if (max_tokens <= 0) return;
    if (kv_dim != kv_heads * 256)
        throw std::runtime_error("kv_gather_planar_q8_indirect: bad kv shape");
    const int blocks = (max_tokens < 64) ? max_tokens : 64;
    kv_gather_planar_q8_indirect_kernel<<<blocks, 64, 0, s>>>(
        reinterpret_cast<const uint8_t*>(kv_map), slot_block_base, indices, n_tokens_dev,
        k_out, v_out, k_scale_out, v_scale_out, kv_dim, kv_heads);
    check_cuda(cudaGetLastError(), "kv_gather_planar_q8_indirect");
}

void qsa_plan_gather_m2(const int32_t* sel0, const int32_t* sel1, int ksel,
                        int nb0, int tail0, int nb1, int tail1, int cr,
                        int32_t* new_toks_out, int32_t* new_cnt_out, int32_t* r1_remap_out,
                        cudaStream_t s) {
    if (ksel < 0 || ksel > 512)
        throw std::runtime_error("qsa_plan_gather_m2: ksel out of range");
    qsa_plan_gather_m2_kernel<<<1, 512, 0, s>>>(
        sel0, sel1, ksel, nb0, tail0, nb1, tail1, cr, new_toks_out, new_cnt_out, r1_remap_out);
    check_cuda(cudaGetLastError(), "qsa_plan_gather_m2");
}

void attn_scores_q8(const float* q, const int8_t* kq_cache, const uint16_t* k_scale,
                    const int32_t* indices, int n_tokens, int kv_dim, int n_q_heads,
                    int n_kv_heads, int head_dim, float scale, float* scores, cudaStream_t s) {
    if (head_dim == 256 && n_q_heads == 16 && n_kv_heads == 2) {
        dim3 grid((unsigned)((n_tokens + 15) / 16), (unsigned)n_kv_heads);
        attn_scores_q8_gqa_kernel<<<grid, 256, 0, s>>>(q, kq_cache, k_scale, indices, n_tokens,
                                                       kv_dim, n_q_heads, n_kv_heads, head_dim,
                                                       scale, scores);
    } else {
        dim3 grid((unsigned)n_tokens, (unsigned)n_q_heads);
        attn_scores_q8_kernel<<<grid, 32, 0, s>>>(q, kq_cache, k_scale, indices, n_tokens, kv_dim,
                                                  n_q_heads, n_kv_heads, head_dim, scale, scores);
    }
    check_cuda(cudaGetLastError(), "attn_scores_q8");
}

void attn_pv_q8(const float* probs, const int8_t* vq_cache, const uint16_t* v_scale,
                const int32_t* indices, int n_tokens, int kv_dim, int n_q_heads, int n_kv_heads,
                int head_dim, float* out_pre_half, cudaStream_t s) {
    if (head_dim == 256 && n_q_heads == 16 && n_kv_heads == 2) {
        dim3 grid((unsigned)n_kv_heads, 8u);
        if (indices)
            attn_pv_q8_gqa_shared_kernel<true><<<grid, 256, 0, s>>>(
                probs, vq_cache, v_scale, indices, n_tokens, kv_dim, n_kv_heads, out_pre_half);
        else
            attn_pv_q8_gqa_shared_kernel<false><<<grid, 256, 0, s>>>(
                probs, vq_cache, v_scale, nullptr, n_tokens, kv_dim, n_kv_heads, out_pre_half);
    } else {
        dim3 grid((unsigned)n_q_heads, (unsigned)((head_dim + 255) / 256));
        attn_pv_q8_kernel<<<grid, 256, 0, s>>>(probs, vq_cache, v_scale, indices, n_tokens, kv_dim,
                                               n_q_heads, n_kv_heads, head_dim, out_pre_half);
    }
    check_cuda(cudaGetLastError(), "attn_pv_q8");
}
void pool_mean4(const uint16_t* raw_block, float* mean_rounded, int dim, cudaStream_t s) {
    pool_mean4_kernel<<<1, 128, 0, s>>>(raw_block, mean_rounded, dim);
    check_cuda(cudaGetLastError(), "pool_mean4");
}
void qsa_block_scores(const float* q_idx, const uint16_t* pooled, int nb, int ih, int id, float scale,
                      float* scores, cudaStream_t s) {
    if (ih <= 4 && id == 128) {
        const int blocks = (nb + 255) / 256;
        qsa_block_scores_kernel<<<blocks, 256, 0, s>>>(q_idx, pooled, nb, ih, id, scale, scores);
    } else {
        qsa_block_scores_generic_kernel<<<nb, 128, 0, s>>>(q_idx, pooled, nb, ih, id, scale, scores);
    }
    check_cuda(cudaGetLastError(), "qsa_block_scores");
}
void qsa_block_scores_m2(const float* q_idx0, const float* q_idx1, const uint16_t* pooled,
                         int nb0, int nb1, int ih, int id, float scale,
                         float* scores0, float* scores1, cudaStream_t s) {
    if (ih <= 4 && id == 128) {
        const int max_nb = (nb1 > nb0) ? nb1 : nb0;
        const int blocks = (max_nb + 255) / 256;
        if (blocks > 0)
            qsa_block_scores_m2_kernel<<<blocks, 256, 0, s>>>(
                q_idx0, q_idx1, pooled, nb0, nb1, ih, id, scale, scores0, scores1);
    } else {
        qsa_block_scores(q_idx0, pooled, nb0, ih, id, scale, scores0, s);
        qsa_block_scores(q_idx1, pooled, nb1, ih, id, scale, scores1, s);
    }
    check_cuda(cudaGetLastError(), "qsa_block_scores_m2");
}
void qsa_block_scores_batch(const float* q_idx_base, int q_stride, const uint16_t* pooled,
                            float* scores, int64_t pos_base, int rows, int score_stride, int ih,
                            int id, float scale, int cr, cudaStream_t s) {
    if (rows <= 0) return;
    if (ih != 4 || id != 128) throw std::runtime_error("qsa_block_scores_batch expects ih=4 id=128");
    const int max_nb = (int)((pos_base + rows) / cr);
    if (max_nb <= 0) return;
    if (ih == 4 && id == 128) {
        constexpr int K_ITERS = 8;
        dim3 grid((max_nb + 64 * K_ITERS - 1) / (64 * K_ITERS), (unsigned)((rows + 7) / 8), 1);
        qsa_block_scores_fast_kernel<K_ITERS><<<grid, 128, 0, s>>>(q_idx_base, q_stride, pooled,
            scores, pos_base, max_nb, rows, score_stride, scale);
    } else if (ih == 4 && id == 128) {
        constexpr int QT = 16;
        dim3 grid((max_nb + 127) / 128, (unsigned)((rows + QT - 1) / QT), 1);
        qsa_block_scores_batch_tiled_kernel<QT><<<grid, 256, 0, s>>>(q_idx_base, q_stride, pooled,
            scores, pos_base, score_stride, rows, ih, id, cr, scale);
    } else {
        dim3 grid((max_nb + 31) / 32, (unsigned)rows, 1);
        qsa_block_scores_batch_kernel<<<grid, 256, 0, s>>>(q_idx_base, q_stride, pooled, scores,
                                                           pos_base, score_stride, ih, id, cr, scale);
    }
    check_cuda(cudaGetLastError(), "qsa_block_scores_batch");
}

// Fast 2-stage exact top-K for large nb (nb > 8192):
//   1. Partition [0, nb) into M=16 contiguous chunks across 16 CTAs (single wave on >=16 SMs).
//      Each CTA computes the exact top-K of its chunk under (ukey DESC, idx ASC) using 4-pass
//      8-bit MSD radix select (register-resident when nb <= 131072, streaming loop otherwise),
//      emits at most K (idx, key) pairs, and updates atomicMax(tmax, T_b) when len > K.
//   2. 1 CTA merges the M*K candidates (pruned by key >= *tmax, then resets *tmax = 0), runs
//      zero-stack-frame register-resident 4-pass 8-bit MSD radix select, exact ascending-index
//      tie selection via radix select on idx when ties overflow remaining slots, and warp-shuffle
//      bitonic sort. Always strictly bit-exact (mism = 0) across all distributions.
constexpr int kTopkM = 16;
constexpr int kTopkCandTotal = kTopkM * 512;

struct TopkScratch {
    int32_t* cand_idx = nullptr;   // kTopkM * 512
    uint32_t* cand_key = nullptr;  // kTopkM * 512
    uint32_t* tmax = nullptr;      // 1 uint32 (reset to 0 by stage 2)
    int dev = -1;
};

static TopkScratch& topk_scratch_for_current_device() {
    static std::mutex mu;
    static TopkScratch cache[8];
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(mu);
    TopkScratch& sc = cache[dev & 7];
    if (sc.dev != dev || !sc.cand_idx) {
        sc.dev = dev;
        check_cuda(cudaMalloc(&sc.cand_idx, kTopkCandTotal * sizeof(int32_t)), "topk cand_idx alloc");
        check_cuda(cudaMalloc(&sc.cand_key, kTopkCandTotal * sizeof(uint32_t)), "topk cand_key alloc");
        check_cuda(cudaMalloc(&sc.tmax, sizeof(uint32_t)), "topk tmax alloc");
        check_cuda(cudaMemset(sc.tmax, 0, sizeof(uint32_t)), "topk tmax zero");
    }
    return sc;
}

__device__ __forceinline__ uint32_t topk_ukey(float v) {
    return (v <= 0.0f) ? 0u : __float_as_uint(v);
}

__device__ __forceinline__ void topk_find_digit_desc_warp(const uint32_t* whtot, int rank,
                                                          uint32_t& out_digit, uint32_t& out_rem,
                                                          uint32_t& out_eq_done) {
    const int lane = threadIdx.x & 31;
    const int hi = 255 - lane * 8;
    uint32_t v[8], lsum = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = whtot[hi - i]; lsum += v[i]; }
    uint32_t inc = lsum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, inc, off);
        if (lane >= off) inc += n;
    }
    const uint32_t exc = inc - lsum;
    const unsigned mask = __ballot_sync(0xffffffffu, inc >= (uint32_t)rank);
    const int win_lane = __ffs(mask) - 1;
    int chosen = 0, rem = 0, eq_one = 0;
    if (lane == win_lane) {
        rem = rank - (int)exc;
        chosen = hi - 7;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int c = (int)v[i];
            if (rem > c) rem -= c;
            else { chosen = hi - i; eq_one = (c == 1 && rem == 1) ? 1 : 0; break; }
        }
    }
    chosen = __shfl_sync(0xffffffffu, chosen, win_lane);
    rem = __shfl_sync(0xffffffffu, rem, win_lane);
    eq_one = __shfl_sync(0xffffffffu, eq_one, win_lane);
    if (lane == 0) {
        out_digit = (uint32_t)chosen;
        out_rem = (uint32_t)rem;
        out_eq_done = (uint32_t)eq_one;
    }
}

__device__ __forceinline__ void topk_find_digit_asc_warp(const uint32_t* whtot, int rank,
                                                         uint32_t& out_digit, uint32_t& out_rem) {
    const int lane = threadIdx.x & 31;
    const int lo = lane * 8;
    uint32_t v[8], lsum = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = whtot[lo + i]; lsum += v[i]; }
    uint32_t inc = lsum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, inc, off);
        if (lane >= off) inc += n;
    }
    const uint32_t exc = inc - lsum;
    const unsigned mask = __ballot_sync(0xffffffffu, inc >= (uint32_t)rank);
    const int win_lane = __ffs(mask) - 1;
    int chosen = 0, rem = 0;
    if (lane == win_lane) {
        rem = rank - (int)exc;
        chosen = lo + 7;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int c = (int)v[i];
            if (rem > c) rem -= c;
            else { chosen = lo + i; break; }
        }
    }
    chosen = __shfl_sync(0xffffffffu, chosen, win_lane);
    rem = __shfl_sync(0xffffffffu, rem, win_lane);
    if (lane == 0) {
        out_digit = (uint32_t)chosen;
        out_rem = (uint32_t)rem;
    }
}

__device__ __forceinline__ void topk_bitonic_sort_512(int32_t* sh_sel, int tid) {
    const int lane = tid & 31;
    int32_t val = sh_sel[tid];
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool asc = ((tid & k) == 0);
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int32_t oth = __shfl_xor_sync(0xffffffffu, val, j);
            const bool take_max = (((lane & j) != 0) == asc);
            val = take_max ? ((val > oth) ? val : oth) : ((val < oth) ? val : oth);
        }
    }
    for (int k = 64; k <= 512; k <<= 1) {
        const bool asc = ((tid & k) == 0);
        for (int j = k >> 1; j >= 32; j >>= 1) {
            sh_sel[tid] = val;
            __syncthreads();
            const int32_t oth = sh_sel[tid ^ j];
            const bool take_max = (((tid & j) != 0) == asc);
            val = take_max ? ((val > oth) ? val : oth) : ((val < oth) ? val : oth);
            __syncthreads();
        }
#pragma unroll
        for (int j = 16; j > 0; j >>= 1) {
            const int32_t oth = __shfl_xor_sync(0xffffffffu, val, j);
            const bool take_max = (((lane & j) != 0) == asc);
            val = take_max ? ((val > oth) ? val : oth) : ((val < oth) ? val : oth);
        }
    }
    sh_sel[tid] = val;
    __syncthreads();
}

template <int NH, int RMAX>
__global__ __launch_bounds__(512)
void qsa_topk_s1_reg_kernel(const float* __restrict__ scores, int nb, int K,
                            int32_t* __restrict__ cand_idx, uint32_t* __restrict__ cand_key,
                            uint32_t* __restrict__ tmax) {
    constexpr int NT = 512, NW = 16;
    __shared__ uint32_t whist[NH * 256];
    __shared__ uint32_t whtot[256];
    __shared__ uint32_t sh_warp_off[NW + 1];
    __shared__ uint32_t sh_digit, sh_rank, sh_cnt, sh_eq_done, sh_exact_key;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, hgrp = warp % NH;
    const int M = gridDim.x;
    const int chunk = (nb + M - 1) / M;
    const int start = (int)blockIdx.x * chunk;
    const int end = (start + chunk < nb) ? (start + chunk) : nb;
    const int len = (end > start) ? (end - start) : 0;
    const int out_base = (int)blockIdx.x * K;
    int32_t* my_ci = cand_idx + out_base;
    uint32_t* my_ck = cand_key + out_base;
    if (tid == 0) sh_exact_key = 0u;
    if (len <= K) {
        for (int i = tid; i < K; i += NT) {
            if (i < len) { my_ci[i] = start + i; my_ck[i] = topk_ukey(__ldg(scores + start + i)); }
            else { my_ci[i] = 0x7fffffff; my_ck[i] = 0u; }
        }
        return;
    }
    uint32_t rk[RMAX];
    bool valid[RMAX];
#pragma unroll
    for (int j = 0; j < RMAX; ++j) {
        const int idx = start + j * NT + tid;
        valid[j] = (idx < end);
        rk[j] = valid[j] ? topk_ukey(__ldg(scores + idx)) : 0u;
    }
    uint32_t prefix = 0u;
    int rank = K;
    for (int pass = 3; pass >= 0; --pass) {
        const int shift = pass * 8;
        for (int i = tid; i < NH * 256; i += NT) whist[i] = 0u;
        __syncthreads();
        const uint32_t hi_mask = (shift == 24) ? 0u : ~((1u << (shift + 8)) - 1u);
        uint32_t* myhist = whist + hgrp * 256;
#pragma unroll
        for (int j = 0; j < RMAX; ++j) {
            if (valid[j] && (rk[j] & hi_mask) == prefix)
                atomicAdd(&myhist[(rk[j] >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid < 256) {
            uint32_t s = 0u;
#pragma unroll
            for (int w = 0; w < NH; ++w) s += whist[w * 256 + tid];
            whtot[tid] = s;
        }
        __syncthreads();
        if (warp == 0)
            topk_find_digit_desc_warp(whtot, rank, sh_digit, sh_rank, sh_eq_done);
        __syncthreads();
        prefix |= sh_digit << shift;
        rank = (int)sh_rank;
        if (sh_eq_done && pass > 0) {
            const uint32_t pmask = ~((1u << shift) - 1u);
#pragma unroll
            for (int j = 0; j < RMAX; ++j)
                if (valid[j] && (rk[j] & pmask) == prefix) sh_exact_key = rk[j];
            __syncthreads();
            prefix = sh_exact_key;
            break;
        }
    }
    const uint32_t T = prefix;
    if (tid == 0) { atomicMax(tmax, T); sh_cnt = 0u; }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < RMAX; ++j) {
        if (valid[j] && rk[j] > T) {
            const uint32_t pos = atomicAdd(&sh_cnt, 1u);
            my_ci[pos] = start + j * NT + tid;
            my_ck[pos] = rk[j];
        }
    }
    __syncthreads();
    int filled = (int)sh_cnt, remaining = K - filled;
    for (int j = 0; j < RMAX && remaining > 0; ++j) {
        const int idx = start + j * NT + tid;
        const bool take = valid[j] && (rk[j] == T);
        const unsigned ballot = __ballot_sync(0xffffffffu, take);
        const int rank_w = __popc(ballot & ((lane == 0) ? 0u : ((1u << lane) - 1u)));
        if (lane == 0) sh_warp_off[warp] = __popc(ballot);
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = 0u;
            for (int w = 0; w < NW; ++w) {
                const uint32_t c = sh_warp_off[w];
                sh_warp_off[w] = acc;
                acc += c;
            }
            sh_warp_off[NW] = acc;
        }
        __syncthreads();
        if (take) {
            const int pos = (int)(sh_warp_off[warp] + (uint32_t)rank_w);
            if (pos < remaining) { my_ci[filled + pos] = idx; my_ck[filled + pos] = T; }
        }
        const int total = (int)sh_warp_off[NW];
        const int add = (total < remaining) ? total : remaining;
        filled += add;
        remaining -= add;
        __syncthreads();
    }
}

template <int NH>
__global__ __launch_bounds__(512)
void qsa_topk_s1_loop_kernel(const float* __restrict__ scores, int nb, int K,
                             int32_t* __restrict__ cand_idx, uint32_t* __restrict__ cand_key,
                             uint32_t* __restrict__ tmax) {
    constexpr int NT = 512, NW = 16;
    __shared__ uint32_t whist[NH * 256];
    __shared__ uint32_t whtot[256];
    __shared__ uint32_t sh_warp_off[NW + 1];
    __shared__ uint32_t sh_digit, sh_rank, sh_cnt, sh_eq_done, sh_exact_key;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, hgrp = warp % NH;
    const int M = gridDim.x;
    const int chunk = (nb + M - 1) / M;
    const int start = (int)blockIdx.x * chunk;
    const int end = (start + chunk < nb) ? (start + chunk) : nb;
    const int len = (end > start) ? (end - start) : 0;
    const int out_base = (int)blockIdx.x * K;
    int32_t* my_ci = cand_idx + out_base;
    uint32_t* my_ck = cand_key + out_base;
    if (tid == 0) sh_exact_key = 0u;
    if (len <= K) {
        for (int i = tid; i < K; i += NT) {
            if (i < len) { my_ci[i] = start + i; my_ck[i] = topk_ukey(__ldg(scores + start + i)); }
            else { my_ci[i] = 0x7fffffff; my_ck[i] = 0u; }
        }
        return;
    }
    uint32_t prefix = 0u;
    int rank = K;
    for (int pass = 3; pass >= 0; --pass) {
        const int shift = pass * 8;
        for (int i = tid; i < NH * 256; i += NT) whist[i] = 0u;
        __syncthreads();
        const uint32_t hi_mask = (shift == 24) ? 0u : ~((1u << (shift + 8)) - 1u);
        uint32_t* myhist = whist + hgrp * 256;
        for (int idx = start + tid; idx < end; idx += NT) {
            const uint32_t u = topk_ukey(__ldg(scores + idx));
            if ((u & hi_mask) == prefix) atomicAdd(&myhist[(u >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid < 256) {
            uint32_t s = 0u;
#pragma unroll
            for (int w = 0; w < NH; ++w) s += whist[w * 256 + tid];
            whtot[tid] = s;
        }
        __syncthreads();
        if (warp == 0)
            topk_find_digit_desc_warp(whtot, rank, sh_digit, sh_rank, sh_eq_done);
        __syncthreads();
        prefix |= sh_digit << shift;
        rank = (int)sh_rank;
        if (sh_eq_done && pass > 0) {
            const uint32_t pmask = ~((1u << shift) - 1u);
            for (int idx = start + tid; idx < end; idx += NT) {
                const uint32_t u = topk_ukey(__ldg(scores + idx));
                if ((u & pmask) == prefix) sh_exact_key = u;
            }
            __syncthreads();
            prefix = sh_exact_key;
            break;
        }
    }
    const uint32_t T = prefix;
    if (tid == 0) { atomicMax(tmax, T); sh_cnt = 0u; }
    __syncthreads();
    for (int idx = start + tid; idx < end; idx += NT) {
        const uint32_t u = topk_ukey(__ldg(scores + idx));
        if (u > T) {
            const uint32_t pos = atomicAdd(&sh_cnt, 1u);
            my_ci[pos] = idx;
            my_ck[pos] = u;
        }
    }
    __syncthreads();
    int filled = (int)sh_cnt, remaining = K - filled;
    for (int base = start; base < end && remaining > 0; base += NT) {
        const int idx = base + tid;
        const bool take = (idx < end) && (topk_ukey(__ldg(scores + idx)) == T);
        const unsigned ballot = __ballot_sync(0xffffffffu, take);
        const int rank_w = __popc(ballot & ((lane == 0) ? 0u : ((1u << lane) - 1u)));
        if (lane == 0) sh_warp_off[warp] = __popc(ballot);
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = 0u;
            for (int w = 0; w < NW; ++w) {
                const uint32_t c = sh_warp_off[w];
                sh_warp_off[w] = acc;
                acc += c;
            }
            sh_warp_off[NW] = acc;
        }
        __syncthreads();
        if (take) {
            const int pos = (int)(sh_warp_off[warp] + (uint32_t)rank_w);
            if (pos < remaining) { my_ci[filled + pos] = idx; my_ck[filled + pos] = T; }
        }
        const int total = (int)sh_warp_off[NW];
        const int add = (total < remaining) ? total : remaining;
        filled += add;
        remaining -= add;
        __syncthreads();
    }
}

template <int NH, int R2>
__global__ __launch_bounds__(512)
void qsa_topk_s2_reg_kernel(const int32_t* __restrict__ cand_idx,
                            const uint32_t* __restrict__ cand_key,
                            int M, int K, uint32_t* __restrict__ tmax,
                            int32_t* __restrict__ sel_out) {
    constexpr int NT = 512;
    __shared__ uint32_t whist[NH * 256];
    __shared__ uint32_t whtot[256];
    __shared__ uint32_t sh_digit, sh_rank, sh_cnt, sh_gt_cnt, sh_eq_cnt, sh_tlo, sh_eq_done, sh_exact_key;
    __shared__ int32_t sh_sel[512];
    const int tid = threadIdx.x, warp = tid >> 5, hgrp = warp % NH;
    if (tid == 0) {
        sh_tlo = *tmax;
        *tmax = 0u;
        sh_gt_cnt = 0u;
        sh_eq_cnt = 0u;
        sh_exact_key = 0u;
    }
    __syncthreads();
    const uint32_t tlo = sh_tlo;
    const int total = M * K;

    uint32_t rk[R2];
    int32_t ri[R2];
#pragma unroll
    for (int j = 0; j < R2; ++j) {
        const int i = j * NT + tid;
        if (i < total) {
            const uint32_t u = __ldg(cand_key + i);
            if (u >= tlo) {
                rk[j] = u;
                ri[j] = __ldg(cand_idx + i);
            } else {
                rk[j] = 0u;
                ri[j] = 0x7fffffff;
            }
        } else {
            rk[j] = 0u;
            ri[j] = 0x7fffffff;
        }
    }

    uint32_t prefix = 0u;
    int rank = K;
    for (int pass = 3; pass >= 0; --pass) {
        const int shift = pass * 8;
        for (int i = tid; i < NH * 256; i += NT) whist[i] = 0u;
        __syncthreads();
        const uint32_t hi_mask = (shift == 24) ? 0u : ~((1u << (shift + 8)) - 1u);
        uint32_t* myhist = whist + hgrp * 256;
#pragma unroll
        for (int j = 0; j < R2; ++j) {
            if (ri[j] != 0x7fffffff && (rk[j] & hi_mask) == prefix)
                atomicAdd(&myhist[(rk[j] >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid < 256) {
            uint32_t s = 0u;
#pragma unroll
            for (int w = 0; w < NH; ++w) s += whist[w * 256 + tid];
            whtot[tid] = s;
        }
        __syncthreads();
        if (warp == 0)
            topk_find_digit_desc_warp(whtot, rank, sh_digit, sh_rank, sh_eq_done);
        __syncthreads();
        prefix |= sh_digit << shift;
        rank = (int)sh_rank;
        if (sh_eq_done && pass > 0) {
            const uint32_t pmask = ~((1u << shift) - 1u);
#pragma unroll
            for (int j = 0; j < R2; ++j)
                if (ri[j] != 0x7fffffff && (rk[j] & pmask) == prefix) sh_exact_key = rk[j];
            __syncthreads();
            prefix = sh_exact_key;
            break;
        }
    }

    const uint32_t T = prefix;
#pragma unroll
    for (int j = 0; j < R2; ++j) {
        if (ri[j] != 0x7fffffff && rk[j] > T) {
            const uint32_t pos = atomicAdd(&sh_gt_cnt, 1u);
            if (pos < 512u) sh_sel[pos] = ri[j];
        }
    }
    __syncthreads();
    const int gt_cnt = (int)sh_gt_cnt;
    const int remaining = K - gt_cnt;
    if (remaining > 0) {
#pragma unroll
        for (int j = 0; j < R2; ++j)
            if (ri[j] != 0x7fffffff && rk[j] == T) atomicAdd(&sh_eq_cnt, 1u);
        __syncthreads();
        const int eq_cnt = (int)sh_eq_cnt;
        if (eq_cnt <= remaining) {
            if (tid == 0) sh_cnt = (uint32_t)gt_cnt;
            __syncthreads();
#pragma unroll
            for (int j = 0; j < R2; ++j) {
                if (ri[j] != 0x7fffffff && rk[j] == T) {
                    const uint32_t pos = atomicAdd(&sh_cnt, 1u);
                    if (pos < 512u) sh_sel[pos] = ri[j];
                }
            }
            __syncthreads();
        } else {
            uint32_t ipref = 0u;
            int irank = remaining;
            for (int pass = 3; pass >= 0; --pass) {
                const int shift = pass * 8;
                for (int i = tid; i < NH * 256; i += NT) whist[i] = 0u;
                __syncthreads();
                const uint32_t hi_mask = (shift == 24) ? 0u : ~((1u << (shift + 8)) - 1u);
                uint32_t* myhist = whist + hgrp * 256;
#pragma unroll
                for (int j = 0; j < R2; ++j) {
                    if (ri[j] != 0x7fffffff && rk[j] == T &&
                        ((uint32_t)ri[j] & hi_mask) == ipref)
                        atomicAdd(&myhist[((uint32_t)ri[j] >> shift) & 255u], 1u);
                }
                __syncthreads();
                if (tid < 256) {
                    uint32_t s = 0u;
#pragma unroll
                    for (int w = 0; w < NH; ++w) s += whist[w * 256 + tid];
                    whtot[tid] = s;
                }
                __syncthreads();
                if (warp == 0) topk_find_digit_asc_warp(whtot, irank, sh_digit, sh_rank);
                __syncthreads();
                ipref |= sh_digit << shift;
                irank = (int)sh_rank;
            }
            const uint32_t idx_cut = ipref;
            if (tid == 0) sh_cnt = (uint32_t)gt_cnt;
            __syncthreads();
#pragma unroll
            for (int j = 0; j < R2; ++j) {
                if (ri[j] != 0x7fffffff && rk[j] == T && (uint32_t)ri[j] <= idx_cut) {
                    const uint32_t pos = atomicAdd(&sh_cnt, 1u);
                    if (pos < 512u) sh_sel[pos] = ri[j];
                }
            }
            __syncthreads();
        }
    }
    if (tid >= K) sh_sel[tid] = 0x7fffffff;
    __syncthreads();
    topk_bitonic_sort_512(sh_sel, tid);
    if (tid < K) sel_out[tid] = sh_sel[tid];
}

void qsa_topk_blocks(const float* scores, int nb, int K, int32_t* sel_out, cudaStream_t s) {
    if (K < 1 || K > 512) throw std::runtime_error("qsa_topk_blocks: K out of range 1..512");
    if (nb > 8192) {
        TopkScratch& sc = topk_scratch_for_current_device();
        if (nb <= kTopkM * 512 * 16)
            qsa_topk_s1_reg_kernel<4, 16><<<kTopkM, 512, 0, s>>>(
                scores, nb, K, sc.cand_idx, sc.cand_key, sc.tmax);
        else
            qsa_topk_s1_loop_kernel<4><<<kTopkM, 512, 0, s>>>(
                scores, nb, K, sc.cand_idx, sc.cand_key, sc.tmax);
        qsa_topk_s2_reg_kernel<4, kTopkM><<<1, 512, 0, s>>>(
            sc.cand_idx, sc.cand_key, kTopkM, K, sc.tmax, sel_out);
        check_cuda(cudaGetLastError(), "qsa_topk_blocks_fast");
        return;
    }
    qsa_topk_blocks_kernel<<<1, 512, 0, s>>>(scores, nb, K, sel_out);
    check_cuda(cudaGetLastError(), "qsa_topk_blocks");
}
void qsa_topk_blocks_batch(const float* scores, int32_t* sel_out, int64_t pos_base, int rows,
                           int score_stride, int K, int cr, cudaStream_t s) {
    if (rows <= 0) return;
    if (K < 1 || K > 512) throw std::runtime_error("qsa_topk_blocks_batch: K out of range");
    qsa_topk_blocks_batch_kernel<<<rows, 512, 0, s>>>(scores, score_stride, pos_base, K, cr, sel_out);
    check_cuda(cudaGetLastError(), "qsa_topk_blocks_batch");
}

void qsa_expand_indices_batch(const int32_t* sel_blocks, int32_t* indices_out, int64_t pos_base,
                              int rows, int cr, int K, int nmax, cudaStream_t s) {
    if (rows <= 0) return;
    qsa_expand_indices_batch_kernel<<<rows, 256, 0, s>>>(sel_blocks, K, indices_out, pos_base, cr,
                                                        nmax);
    check_cuda(cudaGetLastError(), "qsa_expand_indices_batch");
}

void qsa_expand_indices(const int32_t* sel_blocks, int k, int nb, int visible, int cr,
                        int32_t* indices_out, int nsel, cudaStream_t s) {
    qsa_expand_indices_kernel<<<grid1(nsel, 256), 256, 0, s>>>(sel_blocks, k, nb, visible, cr,
                                                               indices_out, nsel);
    check_cuda(cudaGetLastError(), "qsa_expand_indices");
}
// GQA-shared score kernel (qwen4 QSA decode shape: 16 q heads, 2 kv heads, head_dim 256): one
// block per (token, kv-head) stages the K row once in shared memory and 8 warps compute the 8 query
// heads. Per-head arithmetic order is identical to attn_scores_kernel (lane-strided dims + shfl tree).
__global__ __launch_bounds__(256)
void attn_scores_gqa_kernel(const float* __restrict__ q, const uint16_t* __restrict__ k_cache,
                            const int32_t* __restrict__ indices, int n_tokens, int kv_dim,
                            int n_q_heads, int n_kv_heads, int head_dim, float scale,
                            float* __restrict__ scores) {
    const int ti = blockIdx.x;
    const int kvh = blockIdx.y;
    if (ti >= n_tokens) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int group = n_q_heads / n_kv_heads;
    if (warp >= group || head_dim != 256 || group != 8) return;
    const int t = indices ? indices[ti] : ti;
    __shared__ uint16_t sh_k[256];
    const uint16_t* kr = k_cache + (size_t)t * kv_dim + (size_t)kvh * head_dim;
    sh_k[threadIdx.x] = kr[threadIdx.x];
    __syncthreads();
    const int h = kvh * group + warp;
    const float* qr = q + (size_t)h * head_dim;
    float dot = 0.0f;
    for (int d = lane; d < head_dim; d += 32)
        dot = fmaf(qr[d], f16v(sh_k[d]), dot);
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    if (lane == 0) scores[(size_t)h * n_tokens + ti] = dot * scale;
}

void attn_scores(const float* q, const uint16_t* k_cache, const int32_t* indices, int n_tokens,
                 int kv_dim, int n_q_heads, int n_kv_heads, int head_dim, float scale, float* scores,
                 cudaStream_t s) {
    if (head_dim == 256 && n_q_heads == 16 && n_kv_heads == 2) {
        dim3 grid(n_tokens, n_kv_heads);
        attn_scores_gqa_kernel<<<grid, 256, 0, s>>>(q, k_cache, indices, n_tokens, kv_dim, n_q_heads,
                                                    n_kv_heads, head_dim, scale, scores);
    } else {
        dim3 grid(n_tokens, n_q_heads);
        attn_scores_kernel<<<grid, 32, 0, s>>>(q, k_cache, indices, n_tokens, kv_dim, n_q_heads,
                                               n_kv_heads, head_dim, scale, scores);
    }
    check_cuda(cudaGetLastError(), "attn_scores");
}
void attn_softmax(const float* scores, float* probs, int n_tokens, int n_heads, cudaStream_t s) {
    attn_softmax_kernel<<<n_heads, 256, 0, s>>>(scores, probs, n_tokens, n_heads);
    check_cuda(cudaGetLastError(), "attn_softmax");
}
void attn_pv(const float* probs, const uint16_t* v_cache, const int32_t* indices, int n_tokens,
             int kv_dim, int n_q_heads, int n_kv_heads, int head_dim, float* out_pre_half,
             cudaStream_t s) {
    dim3 grid(n_q_heads, (head_dim + 255) / 256);
    attn_pv_kernel<<<grid, 256, 0, s>>>(probs, v_cache, indices, n_tokens, kv_dim, n_q_heads, n_kv_heads,
                                        head_dim, out_pre_half);
    check_cuda(cudaGetLastError(), "attn_pv");
}

}  // namespace xxq::cuda
