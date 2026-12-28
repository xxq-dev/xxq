#include "cuda/dflash2_ops.hpp"
#include "cuda/vision_ops.hpp"
#include <cuda_bf16.h>
#include <cfloat>
#include <cmath>
#include <stdexcept>
#include <string>

namespace xxq::dflash2 {
namespace {

inline void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("dflash2 cuda error (") + what + "): " + cudaGetErrorString(e));
}

__device__ __forceinline__ float bf16_to_f(uint16_t u) {
    return __uint_as_float((uint32_t)u << 16);
}

__device__ __forceinline__ uint16_t f_to_bf16(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__global__ void f32_to_bf16_k(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f_to_bf16(src[i]);
}

__global__ void bf16_to_f32_k(const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = bf16_to_f(src[i]);
}

// Fast small-M BF16 GEMM: each warp computes 1 output column n across all M <= MAX_M rows,
// using 2x unrolled uint4 (16 bf16) loads per iteration for higher memory-level parallelism.
template <int MAX_M, int WARPS = 4>
__global__ __launch_bounds__(WARPS * 32)
void bf16_linear_small_m_k(const uint16_t* __restrict__ x,
                           const uint16_t* __restrict__ w,
                           float* __restrict__ y,
                           int M, int N, int K) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n = (int)blockIdx.x * WARPS + warp;
    if (n >= N) return;
    const int k_vec = K >> 3;  // 8 bf16 per uint4
    const uint4* wr = reinterpret_cast<const uint4*>(w + (size_t)n * K);
    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;
    int kv = lane;
    for (; kv + 32 < k_vec; kv += 64) {
        const uint4 wva = __ldg(wr + kv);
        const uint4 wvb = __ldg(wr + kv + 32);
        const float2 wa0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wva.x));
        const float2 wa1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wva.y));
        const float2 wa2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wva.z));
        const float2 wa3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wva.w));
        const float2 wb0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wvb.x));
        const float2 wb1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wvb.y));
        const float2 wb2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wvb.z));
        const float2 wb3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wvb.w));
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)m * K);
                const uint4 xva = __ldg(xr + kv);
                const uint4 xvb = __ldg(xr + kv + 32);
                const float2 xa0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xva.x));
                const float2 xa1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xva.y));
                const float2 xa2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xva.z));
                const float2 xa3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xva.w));
                const float2 xb0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xvb.x));
                const float2 xb1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xvb.y));
                const float2 xb2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xvb.z));
                const float2 xb3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xvb.w));
                acc[m] += xa0.x * wa0.x + xa0.y * wa0.y + xa1.x * wa1.x + xa1.y * wa1.y +
                          xa2.x * wa2.x + xa2.y * wa2.y + xa3.x * wa3.x + xa3.y * wa3.y +
                          xb0.x * wb0.x + xb0.y * wb0.y + xb1.x * wb1.x + xb1.y * wb1.y +
                          xb2.x * wb2.x + xb2.y * wb2.y + xb3.x * wb3.x + xb3.y * wb3.y;
            }
        }
    }
    for (; kv < k_vec; kv += 32) {
        const uint4 wv = __ldg(wr + kv);
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * K) + kv);
                const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                acc[m] += x0.x * w0.x + x0.y * w0.y + x1.x * w1.x + x1.y * w1.y +
                          x2.x * w2.x + x2.y * w2.y + x3.x * w3.x + x3.y * w3.y;
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) y[(size_t)m * N + n] = v;
        }
    }
}

__global__ void rms_norm_k(const float* __restrict__ x, const uint16_t* __restrict__ w,
                           float* __restrict__ y_f32, uint16_t* __restrict__ y_bf16,
                           int dim, float eps) {
    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const float* xr = x + (size_t)row * dim;
    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        const float v = xr[i];
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    __shared__ float sm[32];
    const int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
        if (lane == 0) sm[0] = rsqrtf(t / (float)dim + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        const float v = xr[i] * inv * bf16_to_f(w[i]);
        if (y_f32) y_f32[(size_t)row * dim + i] = v;
        if (y_bf16) y_bf16[(size_t)row * dim + i] = f_to_bf16(v);
    }
}

__global__ void dyn_conv2_k(const float* __restrict__ x, const float* __restrict__ dyn,
                            int ld_dyn, int dyn_col_off,
                            const uint16_t* __restrict__ base, int base_off,
                            float* __restrict__ out_f32, uint16_t* __restrict__ out_bf16,
                            bool add_to_out, int64_t total, int H, int group) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int t = (int)(i / H);
    const int c = (int)(i - (int64_t)t * H);
    const int G = H / group;
    const float* dr = dyn + (size_t)t * ld_dyn + dyn_col_off;
    float acc = (bf16_to_f(base[base_off + c]) + dr[c / group]) * x[i];
    if (t > 0) acc += (bf16_to_f(base[base_off + H + c]) + dr[G + c / group]) * x[i - H];
    if (add_to_out) {
        out_f32[i] += acc;
    } else {
        if (out_f32) out_f32[i] = acc;
        if (out_bf16) out_bf16[i] = f_to_bf16(acc);
    }
}

__global__ void silu_mul_bf16_k(const float* __restrict__ gate, const float* __restrict__ up,
                                uint16_t* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    const float s = g / (1.0f + expf(-g));
    out[i] = f_to_bf16(s * up[i]);
}

// One CTA per (row, head) where head in [0..n_head-1] -> Q, [n_head..n_head+n_kv-1] -> K & V store.
__global__ void qk_norm_rope_store_k(const float* __restrict__ q_in,
                                     const float* __restrict__ k_in,
                                     const float* __restrict__ v_in,
                                     const uint16_t* __restrict__ q_norm,
                                     const uint16_t* __restrict__ k_norm,
                                     float* __restrict__ q_out,
                                     uint16_t* __restrict__ k_ring,
                                     uint16_t* __restrict__ v_ring,
                                     int64_t pos0, int n_head, int n_kv, int hd,
                                     int ring_cap, float eps, float rope_theta) {
    const int row = (int)blockIdx.x;
    const int hidx = (int)blockIdx.y;
    const int d = (int)threadIdx.x;
    if (d >= hd) return;
    const bool is_q = (q_in != nullptr) && (hidx < n_head);
    const int h = is_q ? hidx : (hidx - (q_in ? n_head : 0));
    const float* src = is_q
        ? (q_in + ((size_t)row * n_head + h) * hd)
        : (k_in + ((size_t)row * n_kv + h) * hd);
    const uint16_t* nw = is_q ? q_norm : k_norm;
    const float xv = src[d];
    float ss = xv * xv;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    __shared__ float sm[8];
    const int lane = d & 31, warp = d >> 5;
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < (hd >> 5)) ? sm[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
        if (lane == 0) sm[0] = rsqrtf(t / (float)hd + eps);
    }
    __syncthreads();
    __shared__ float sh_n[256];
    sh_n[d] = xv * sm[0] * bf16_to_f(nw[d]);
    __syncthreads();
    const int half = hd >> 1;
    const int pair = (d < half) ? d : (d - half);
    const float inv_f = powf(rope_theta, -(float)(2 * pair) / (float)hd);
    const float ang = (float)(pos0 + row) * inv_f;
    float s_a, c_a;
    sincosf(ang, &s_a, &c_a);
    const float rot = (d < half)
        ? (sh_n[d] * c_a - sh_n[d + half] * s_a)
        : (sh_n[d] * c_a + sh_n[d - half] * s_a);
    if (is_q) {
        q_out[((size_t)row * n_head + h) * hd + d] = rot;
    } else {
        const int64_t slot = (pos0 + row) % ring_cap;
        const size_t off = ((size_t)slot * n_kv + h) * hd + d;
        k_ring[off] = f_to_bf16(rot);
        v_ring[off] = f_to_bf16(v_in[((size_t)row * n_kv + h) * hd + d]);
    }
}

// Cooperative 8-warp FlashDecoding sliding-window GQA attention over BF16 ring KV cache.
// One CTA (256 threads = 8 warps) per (row, q_head); warps split the key window with zero barriers
// inside the loop, then merge (m, l, acc[4]) once at the end in shared memory.
__global__ __launch_bounds__(256)
void gqa_window_attn_bf16_k(const float* __restrict__ q,
                            const uint16_t* __restrict__ k_ring,
                            const uint16_t* __restrict__ v_ring,
                            uint16_t* __restrict__ out_bf16,
                            int64_t pos0, int B, int n_head, int n_kv,
                            int ring_cap, int window, int64_t min_pos) {
    constexpr int HD = 128;
    constexpr int WARPS = 8;
    const int row = (int)blockIdx.x;
    const int qh = (int)blockIdx.y;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int kvh = qh / (n_head / n_kv);
    const int64_t lo = max(min_pos, pos0 + row - (int64_t)window + 1);
    const int64_t hi = pos0 + B;  // non-causal within the draft block
    const int d0 = lane * 4;
    const float4 qv4 = *reinterpret_cast<const float4*>(q + ((size_t)row * n_head + qh) * HD + d0);
    constexpr float kScale = 0.08838834764831845f;  // 1/sqrt(128)
    const float q0 = qv4.x * kScale, q1 = qv4.y * kScale, q2 = qv4.z * kScale, q3 = qv4.w * kScale;

    float m_run = -FLT_MAX;
    float l_run = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int64_t p = lo + warp; p < hi; p += WARPS) {
        const int64_t sl = p % ring_cap;
        const size_t base = ((size_t)sl * n_kv + kvh) * HD + d0;
        const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_ring + base));
        const uint2 vv = __ldg(reinterpret_cast<const uint2*>(v_ring + base));
        const float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
        const float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));
        float sc = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sc += __shfl_xor_sync(0xffffffffu, sc, off);
        const float m_new = fmaxf(m_run, sc);
        const float alpha = (m_run == -FLT_MAX) ? 0.0f : expf(m_run - m_new);
        const float w = expf(sc - m_new);
        m_run = m_new;
        l_run = l_run * alpha + w;
        const float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.x));
        const float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.y));
        a0 = a0 * alpha + w * vf0.x;
        a1 = a1 * alpha + w * vf0.y;
        a2 = a2 * alpha + w * vf1.x;
        a3 = a3 * alpha + w * vf1.y;
    }

    __shared__ float sh_m[WARPS];
    __shared__ float sh_l[WARPS];
    __shared__ float sh_a[WARPS][HD];
    if (lane == 0) { sh_m[warp] = m_run; sh_l[warp] = l_run; }
    sh_a[warp][d0 + 0] = a0;
    sh_a[warp][d0 + 1] = a1;
    sh_a[warp][d0 + 2] = a2;
    sh_a[warp][d0 + 3] = a3;
    __syncthreads();
    if (warp == 0) {
        float mg = -FLT_MAX;
        for (int w = 0; w < WARPS; ++w)
            if (sh_l[w] > 0.0f) mg = fmaxf(mg, sh_m[w]);
        float lg = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        for (int w = 0; w < WARPS; ++w) {
            if (sh_l[w] <= 0.0f) continue;
            const float c = expf(sh_m[w] - mg);
            lg += sh_l[w] * c;
            o0 += sh_a[w][d0 + 0] * c;
            o1 += sh_a[w][d0 + 1] * c;
            o2 += sh_a[w][d0 + 2] * c;
            o3 += sh_a[w][d0 + 3] * c;
        }
        const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        uint2 out_v;
        const __nv_bfloat162 ob0 = __floats2bfloat162_rn(o0 * inv_l, o1 * inv_l);
        const __nv_bfloat162 ob1 = __floats2bfloat162_rn(o2 * inv_l, o3 * inv_l);
        out_v.x = *reinterpret_cast<const uint32_t*>(&ob0);
        out_v.y = *reinterpret_cast<const uint32_t*>(&ob1);
        *reinterpret_cast<uint2*>(out_bf16 + ((size_t)row * n_head + qh) * HD + d0) = out_v;
    }
}

// Per-row exact logsumexp + top-K (K <= 32) over vocab logits. One CTA (256 threads) per row.
__global__ void row_topk_logprobs_k(const float* __restrict__ logits, int vocab, int top_k,
                                    int32_t* __restrict__ cand_ids, float* __restrict__ cand_lp) {
    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const float* lr = logits + (size_t)row * vocab;
    __shared__ float sm_val[8];
    __shared__ int sm_idx[8];
    __shared__ float sm_max;
    __shared__ float sm_lse;

    // 1. Row max.
    float mx = -FLT_MAX;
    for (int i = tid; i < vocab; i += blockDim.x) mx = fmaxf(mx, lr[i]);
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    if (lane == 0) sm_val[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? sm_val[lane] : -FLT_MAX;
        for (int off = 16; off > 0; off >>= 1) t = fmaxf(t, __shfl_down_sync(0xffffffffu, t, off));
        if (lane == 0) sm_max = t;
    }
    __syncthreads();
    const float rmax = sm_max;

    // 2. Sum exp(x - rmax) AND gather near-max candidates (2-pass fast path, exact fallback).
    constexpr int kCandCap = 512;
    __shared__ float sh_cv[kCandCap];
    __shared__ int sh_ci[kCandCap];
    __shared__ int sh_cnt;
    if (tid == 0) sh_cnt = 0;
    __syncthreads();
    const float thresh = rmax - 10.0f;
    float sexp = 0.0f;
    for (int i = tid; i < vocab; i += blockDim.x) {
        const float v = lr[i];
        sexp += expf(v - rmax);
        if (v >= thresh) {
            const int pos = atomicAdd(&sh_cnt, 1);
            if (pos < kCandCap) { sh_cv[pos] = v; sh_ci[pos] = i; }
        }
    }
    for (int off = 16; off > 0; off >>= 1) sexp += __shfl_down_sync(0xffffffffu, sexp, off);
    if (lane == 0) sm_val[warp] = sexp;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? sm_val[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
        if (lane == 0) sm_lse = rmax + logf(t);
    }
    __syncthreads();
    const float lse = sm_lse;
    const int n_cand = sh_cnt;
    if (n_cand >= top_k && n_cand <= kCandCap) {
        if (tid == 0) {
            for (int k = 0; k < top_k; ++k) {
                int best = k;
                for (int j = k + 1; j < n_cand; ++j) {
                    if (sh_cv[j] > sh_cv[best] ||
                        (sh_cv[j] == sh_cv[best] && sh_ci[j] < sh_ci[best]))
                        best = j;
                }
                if (best != k) {
                    const float tv = sh_cv[k]; sh_cv[k] = sh_cv[best]; sh_cv[best] = tv;
                    const int ti = sh_ci[k]; sh_ci[k] = sh_ci[best]; sh_ci[best] = ti;
                }
                cand_ids[(size_t)row * top_k + k] = sh_ci[k];
                cand_lp[(size_t)row * top_k + k] = sh_cv[k] - lse;
            }
        }
        return;
    }

    __shared__ int picked[32];
    for (int k = 0; k < top_k; ++k) {
        float bv = -FLT_MAX;
        int bi = vocab;
        for (int i = tid; i < vocab; i += blockDim.x) {
            const float v = lr[i];
            if (v > bv || (v == bv && i < bi)) {
                bool skip = false;
                for (int p = 0; p < k; ++p) if (picked[p] == i) { skip = true; break; }
                if (!skip) { bv = v; bi = i; }
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sm_val[warp] = bv; sm_idx[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float t = (lane < 8) ? sm_val[lane] : -FLT_MAX;
            int ti = (lane < 8) ? sm_idx[lane] : vocab;
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, t, off);
                const int oi = __shfl_down_sync(0xffffffffu, ti, off);
                if (ov > t || (ov == t && oi < ti)) { t = ov; ti = oi; }
            }
            if (lane == 0) {
                picked[k] = ti;
                cand_ids[(size_t)row * top_k + k] = ti;
                cand_lp[(size_t)row * top_k + k] = t - lse;
            }
        }
        __syncthreads();
    }
}

// Single CTA (256 threads = rank=256; loops if rank > 256).
__global__ void candidate_path_argmax_k(const int32_t* __restrict__ cand_ids,
                                        const float* __restrict__ cand_lp,
                                        const float* __restrict__ h_sel,
                                        const uint16_t* __restrict__ pred,
                                        const uint16_t* __restrict__ succ,
                                        int32_t anchor_id, int n_pos, int top_k, int rank,
                                        int32_t* __restrict__ out_ids) {
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    __shared__ int32_t prev;
    __shared__ float sm[8];
    __shared__ float best_s;
    __shared__ int32_t best_id;
    if (tid == 0) prev = anchor_id;
    __syncthreads();
    for (int pos = 0; pos < n_pos; ++pos) {
        if (tid == 0) { best_s = -FLT_MAX; best_id = cand_ids[(size_t)pos * top_k]; }
        __syncthreads();
        const int32_t p_tok = prev;
        const uint16_t* p_row = pred + (size_t)p_tok * rank;
        const float* h_row = h_sel + (size_t)pos * rank;
        for (int j = 0; j < top_k; ++j) {
            const int32_t c_tok = cand_ids[(size_t)pos * top_k + j];
            const uint16_t* s_row = succ + (size_t)c_tok * rank;
            float dot = 0.0f;
            for (int r = tid; r < rank; r += blockDim.x)
                dot += bf16_to_f(p_row[r]) * h_row[r] * bf16_to_f(s_row[r]);
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
            if (lane == 0) sm[warp] = dot;
            __syncthreads();
            if (warp == 0) {
                float t = (lane < nwarps) ? sm[lane] : 0.0f;
                for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
                if (lane == 0) {
                    const float sc = cand_lp[(size_t)pos * top_k + j] + t;
                    if (sc > best_s) { best_s = sc; best_id = c_tok; }
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            out_ids[pos] = best_id;
            prev = best_id;
        }
        __syncthreads();
    }
}

}  // namespace

void f32_to_bf16(const float* src, uint16_t* dst, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    f32_to_bf16_k<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(src, dst, n);
    ck(cudaGetLastError(), "f32_to_bf16");
}

void bf16_to_f32(const uint16_t* src, float* dst, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    bf16_to_f32_k<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(src, dst, n);
    ck(cudaGetLastError(), "bf16_to_f32");
}

void bf16_linear(const uint16_t* x_bf16, const uint16_t* w_bf16, float* y_f32,
                 int M, int N, int K, cudaStream_t s) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if ((K & 15) != 0) throw std::runtime_error("dflash2::bf16_linear: K must be multiple of 16");
    if (M <= 2) {
        const int blocks = (N + 3) / 4;
        bf16_linear_small_m_k<2, 4><<<blocks, 128, 0, s>>>(x_bf16, w_bf16, y_f32, M, N, K);
        ck(cudaGetLastError(), "bf16_linear_small_m2");
        return;
    }
    if (M <= 4) {
        const int blocks = (N + 3) / 4;
        bf16_linear_small_m_k<4, 4><<<blocks, 128, 0, s>>>(x_bf16, w_bf16, y_f32, M, N, K);
        ck(cudaGetLastError(), "bf16_linear_small_m4");
        return;
    }
    if (M <= 8) {
        const int blocks = (N + 3) / 4;
        bf16_linear_small_m_k<8, 4><<<blocks, 128, 0, s>>>(x_bf16, w_bf16, y_f32, M, N, K);
        ck(cudaGetLastError(), "bf16_linear_small_m8");
        return;
    }
    xxq::vision::bf16_gemm_tc(x_bf16, w_bf16, y_f32, M, N, K, s);
}

void rms_norm(const float* x, const uint16_t* w_bf16, float* y_f32, uint16_t* y_bf16,
              int rows, int dim, float eps, cudaStream_t s) {
    if (rows <= 0) return;
    rms_norm_k<<<rows, 256, 0, s>>>(x, w_bf16, y_f32, y_bf16, dim, eps);
    ck(cudaGetLastError(), "rms_norm");
}

void dyn_conv2(const float* x_f32, const float* dyn_f32, int ld_dyn, int dyn_col_off,
               const uint16_t* base_bf16, int base_off,
               float* out_f32, uint16_t* out_bf16, bool add_to_out,
               int rows, int H, int group, cudaStream_t s) {
    const int64_t total = (int64_t)rows * H;
    if (total <= 0) return;
    dyn_conv2_k<<<(unsigned)((total + 255) / 256), 256, 0, s>>>(
        x_f32, dyn_f32, ld_dyn, dyn_col_off, base_bf16, base_off,
        out_f32, out_bf16, add_to_out, total, H, group);
    ck(cudaGetLastError(), "dyn_conv2");
}

void silu_mul_bf16(const float* gate_f32, const float* up_f32, uint16_t* out_bf16, int64_t n,
                   cudaStream_t s) {
    if (n <= 0) return;
    silu_mul_bf16_k<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(gate_f32, up_f32, out_bf16, n);
    ck(cudaGetLastError(), "silu_mul_bf16");
}

void qk_norm_rope_store(const float* q_in, const float* k_in, const float* v_in,
                        const uint16_t* q_norm_bf16, const uint16_t* k_norm_bf16,
                        float* q_out, uint16_t* k_ring_bf16, uint16_t* v_ring_bf16,
                        int64_t pos0, int rows, int n_head, int n_kv, int head_dim,
                        int ring_cap, float eps, float rope_theta, cudaStream_t s) {
    if (rows <= 0) return;
    if (head_dim > 256 || (head_dim & 31) != 0)
        throw std::runtime_error("dflash2::qk_norm_rope_store: unsupported head_dim");
    const int gy = (q_in ? n_head : 0) + n_kv;
    qk_norm_rope_store_k<<<dim3(rows, gy), head_dim, 0, s>>>(
        q_in, k_in, v_in, q_norm_bf16, k_norm_bf16, q_out, k_ring_bf16, v_ring_bf16,
        pos0, n_head, n_kv, head_dim, ring_cap, eps, rope_theta);
    ck(cudaGetLastError(), "qk_norm_rope_store");
}

void gqa_window_attn_bf16(const float* q_f32, const uint16_t* k_ring_bf16, const uint16_t* v_ring_bf16,
                          uint16_t* out_bf16, int64_t pos0, int B, int n_head, int n_kv,
                          int head_dim, int ring_cap, int window, int64_t min_pos,
                          cudaStream_t s) {
    if (B <= 0) return;
    if (head_dim != 128) throw std::runtime_error("dflash2::gqa_window_attn_bf16: head_dim must be 128");
    gqa_window_attn_bf16_k<<<dim3(B, n_head), 256, 0, s>>>(
        q_f32, k_ring_bf16, v_ring_bf16, out_bf16, pos0, B, n_head, n_kv, ring_cap, window, min_pos);
    ck(cudaGetLastError(), "gqa_window_attn_bf16");
}

void row_topk_logprobs(const float* logits_f32, int n_rows, int vocab, int top_k,
                       int32_t* cand_ids, float* cand_lp, cudaStream_t s) {
    if (n_rows <= 0) return;
    if (top_k < 1 || top_k > 32) throw std::runtime_error("dflash2::row_topk_logprobs: top_k");
    row_topk_logprobs_k<<<n_rows, 256, 0, s>>>(logits_f32, vocab, top_k, cand_ids, cand_lp);
    ck(cudaGetLastError(), "row_topk_logprobs");
}

void candidate_path_argmax(const int32_t* cand_ids, const float* cand_lp, const float* h_sel_f32,
                           const uint16_t* pred_bf16, const uint16_t* succ_bf16,
                           int32_t anchor_id, int n_pos, int top_k, int rank,
                           int32_t* out_ids, cudaStream_t s) {
    if (n_pos <= 0) return;
    candidate_path_argmax_k<<<1, 256, 0, s>>>(
        cand_ids, cand_lp, h_sel_f32, pred_bf16, succ_bf16,
        anchor_id, n_pos, top_k, rank, out_ids);
    ck(cudaGetLastError(), "candidate_path_argmax");
}

}  // namespace xxq::dflash2
