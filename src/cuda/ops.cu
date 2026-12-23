#include "ops.hpp"

#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <stdexcept>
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

__device__ __forceinline__ float rope_sin(int i, const float* inv_freq, int64_t pos) {
    float x = inv_freq[i] * (float)pos;
    float k = rintf(x * 0.15915494309189535f);
    float r = fmaf(-k, 6.28318548202514648f, x);
    r = fmaf(-k, -1.74845553e-7f, r);
    float s, c;
    sincosf(r, &s, &c);
    return s;
}
__device__ __forceinline__ float rope_cos(int i, const float* inv_freq, int64_t pos) {
    float x = inv_freq[i] * (float)pos;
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
        float wv = (w_bf16 ? bf16v(wr[d]) : f16v(wr[d])) + bias;
        float v = order == 0 ? (xr[d] * wv) * rmf : (xr[d] * rmf) * wv;
        if (round_half) v = hval(v);
        yr[d] = v;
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

__global__ void rope_apply_kernel(const float* __restrict__ in, float* __restrict__ out, int head_dim,
                                  int rotary_dim, int64_t pos, const float* __restrict__ inv_freq) {
    int head = blockIdx.x;
    const float* src = in + (size_t)head * head_dim;
    float* dst = out + (size_t)head * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) dst[d] = src[d];
    __syncthreads();
    int half = rotary_dim / 2;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float v1 = src[i], v2 = src[i + half];
        float s = rope_sin(i, inv_freq, pos), c = rope_cos(i, inv_freq, pos);
        dst[i] = hval(v1 * c - v2 * s);
        dst[i + half] = hval(v2 * c + v1 * s);
    }
}

__global__ void norm_rope_fused_kernel(const float* __restrict__ raw, float* __restrict__ out,
                                       int head_dim, int rotary_dim,
                                       const uint16_t* __restrict__ w_bf16, float bias, float eps,
                                       int64_t pos, const float* __restrict__ inv_freq) {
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
        float s = rope_sin(i, inv_freq, pos), c = rope_cos(i, inv_freq, pos);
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
                                      float* __restrict__ core_out, int nk, int nv, int kd, int vd) {
    int vh = blockIdx.x;
    int tid = threadIdx.x;
    if (tid >= kd) return;
    int group = nv / nk;
    int kh = vh / group;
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
    float dot1 = 0.0f;
    for (int kk = 0; kk < kd; ++kk)
        dot1 = fmaf(sh_k[kk], f16v(st[(size_t)kk * vd + tid]), dot1);
    float veff = vsrc[tid] - dot1 * gh;
    float outv = 0.0f;
    for (int kk = 0; kk < kd; ++kk) {
        uint16_t* cell = st + (size_t)kk * vd + tid;
        float old = f16v(*cell);
        float ns = old * gh + (sh_k[kk] * veff) * bh;
        *cell = f16b(ns);
        outv = fmaf(sh_q[kk], ns, outv);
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

__global__ void moe_route_kernel(const float* __restrict__ logits, int E, int K,
                                 int32_t* __restrict__ sel, float* __restrict__ weights) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    float maxlog = logits[0];
    for (int e = 1; e < E; ++e) if (logits[e] > maxlog) maxlog = logits[e];
    unsigned char chosen[256];
    for (int e = 0; e < E; ++e) chosen[e] = 0;
    for (int k = 0; k < K; ++k) {
        float best = -1e30f;
        int bi = -1;
        for (int e = 0; e < E; ++e) {
            if (!chosen[e] && logits[e] > best) { best = logits[e]; bi = e; }
        }
        chosen[bi] = 1;
        sel[k] = bi;
    }
    float wtmp[64];
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        wtmp[k] = expf(logits[sel[k]] - maxlog);
        sum += wtmp[k];
    }
    sum += 1e-20f;
    for (int k = 0; k < K; ++k) weights[k] = hval(wtmp[k] / sum);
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

__global__ void store_half_bits_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst,
                                       int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f16b(src[i]);
}

__global__ void pool_mean4_kernel(const uint16_t* __restrict__ raw_block,
                                  float* __restrict__ mean_rounded, int dim) {
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float sum = 0.0f;
        for (int j = 0; j < 4; ++j) sum += f16v(raw_block[(size_t)j * dim + d]);
        mean_rounded[d] = hval(sum / 4.0f);
    }
}

__global__ void qsa_block_scores_kernel(const float* __restrict__ q_idx,
                                        const uint16_t* __restrict__ pooled, int nb, int ih, int id,
                                        float scale, float* __restrict__ scores) {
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

__device__ __forceinline__ void better_pair(float& s, int& idx, float os, int oi) {
    if (os > s || (os == s && oi < idx)) { s = os; idx = oi; }
}

__global__ void qsa_topk_blocks_kernel(float* __restrict__ scores, int nb, int K,
                                       int32_t* __restrict__ sel_out) {
    int tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (blockDim.x + 31) >> 5;
    __shared__ float sh_s[8];
    __shared__ int sh_i[8];
    for (int k = 0; k < K; ++k) {
        float bs = -1e30f;
        int bi = 0x7fffffff;
        for (int i = tid; i < nb; i += blockDim.x) {
            float v = scores[i];
            if (v > bs || (v == bs && i < bi)) { bs = v; bi = i; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float os = __shfl_down_sync(0xffffffffu, bs, off);
            int oi = __shfl_down_sync(0xffffffffu, bi, off);
            better_pair(bs, bi, os, oi);
        }
        if (lane == 0) { sh_s[warp] = bs; sh_i[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float ws = lane < nw ? sh_s[lane] : -1e30f;
            int wi = lane < nw ? sh_i[lane] : 0x7fffffff;
            for (int off = 16; off > 0; off >>= 1) {
                float os = __shfl_down_sync(0xffffffffu, ws, off);
                int oi = __shfl_down_sync(0xffffffffu, wi, off);
                better_pair(ws, wi, os, oi);
            }
            if (lane == 0) {
                sh_s[0] = ws;
                sh_i[0] = wi;
            }
        }
        __syncthreads();
        if (tid == 0) {
            int bi = sh_i[0];
            sel_out[k] = bi;
            scores[bi] = -1e30f;  // retire (all real scores are >= 0)
        }
        __syncthreads();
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
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        int nw = (blockDim.x + 31) >> 5;
        float m = -1e30f;
        for (int w = 0; w < nw; ++w) m = fmaxf(m, red[w]);
        red[0] = m;
    }
    __syncthreads();
    mx = red[0];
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
        red[0] = 1.0f / s;
    }
    __syncthreads();
    float inv = red[0];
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
void rope_apply(const float* in, float* out, int n_heads, int head_dim, int rotary_dim, int64_t pos,
                const float* inv_freq, cudaStream_t s) {
    rope_apply_kernel<<<n_heads, 128, 0, s>>>(in, out, head_dim, rotary_dim, pos, inv_freq);
    check_cuda(cudaGetLastError(), "rope_apply");
}
void norm_rope_fused(const float* raw, float* out, int n_heads, int head_dim, int rotary_dim,
                     const uint16_t* norm_w_bf16, float bias, float eps, int64_t pos,
                     const float* inv_freq, cudaStream_t s) {
    size_t smem = (size_t)head_dim * sizeof(float);
    norm_rope_fused_kernel<<<n_heads, 128, smem, s>>>(raw, out, head_dim, rotary_dim, norm_w_bf16, bias,
                                                      eps, pos, inv_freq);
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
                    float* core_out, int nk, int nv, int kd, int vd, cudaStream_t s) {
    gdn_recurrence_kernel<<<nv, 128, 0, s>>>(conv_out, g, beta, state_fp16, core_out, nk, nv, kd, vd);
    check_cuda(cudaGetLastError(), "gdn_recurrence");
}
void silu_mul_half(const float* gate, const float* up, float* act, int n, cudaStream_t s) {
    silu_mul_half_kernel<<<grid1(n, 256), 256, 0, s>>>(gate, up, act, n);
    check_cuda(cudaGetLastError(), "silu_mul_half");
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
    moe_route_kernel<<<1, 1, 0, s>>>(logits, E, K, sel, weights);
    check_cuda(cudaGetLastError(), "moe_route");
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
void store_half_bits(const float* src, uint16_t* dst, int n, cudaStream_t s) {
    store_half_bits_kernel<<<grid1(n, 256), 256, 0, s>>>(src, dst, n);
    check_cuda(cudaGetLastError(), "store_half_bits");
}
void pool_mean4(const uint16_t* raw_block, float* mean_rounded, int dim, cudaStream_t s) {
    pool_mean4_kernel<<<1, 128, 0, s>>>(raw_block, mean_rounded, dim);
    check_cuda(cudaGetLastError(), "pool_mean4");
}
void qsa_block_scores(const float* q_idx, const uint16_t* pooled, int nb, int ih, int id, float scale,
                      float* scores, cudaStream_t s) {
    qsa_block_scores_kernel<<<nb, 128, 0, s>>>(q_idx, pooled, nb, ih, id, scale, scores);
    check_cuda(cudaGetLastError(), "qsa_block_scores");
}
void qsa_topk_blocks(float* scores, int nb, int K, int32_t* sel_out, cudaStream_t s) {
    qsa_topk_blocks_kernel<<<1, 256, 0, s>>>(scores, nb, K, sel_out);
    check_cuda(cudaGetLastError(), "qsa_topk_blocks");
}
void qsa_expand_indices(const int32_t* sel_blocks, int k, int nb, int visible, int cr,
                        int32_t* indices_out, int nsel, cudaStream_t s) {
    qsa_expand_indices_kernel<<<grid1(nsel, 256), 256, 0, s>>>(sel_blocks, k, nb, visible, cr,
                                                               indices_out, nsel);
    check_cuda(cudaGetLastError(), "qsa_expand_indices");
}
void attn_scores(const float* q, const uint16_t* k_cache, const int32_t* indices, int n_tokens,
                 int kv_dim, int n_q_heads, int n_kv_heads, int head_dim, float scale, float* scores,
                 cudaStream_t s) {
    dim3 grid(n_tokens, n_q_heads);
    attn_scores_kernel<<<grid, 32, 0, s>>>(q, k_cache, indices, n_tokens, kv_dim, n_q_heads, n_kv_heads,
                                           head_dim, scale, scores);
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
