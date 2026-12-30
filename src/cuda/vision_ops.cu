// Qwen4 / Qwen3-VL vision tower (no deepstack): preprocessing patches -> 27 ViT blocks -> 2x2 merger.
// Weights are BF16 from the original safetensors checkpoint; activations stay FP32 rounded to BF16
// where the reference feeds BF16 GEMMs.  Attention uses FP16 tensor cores with FP32 online softmax.
#include "vision_ops.hpp"

#include "../model/weights.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <chrono>
#include <thread>
#include <vector>

namespace xxq::vision {
namespace {

constexpr int VH = 1152;      // vision width
constexpr int VF = 4304;      // MLP width
constexpr int VHEAD = 16;     // heads
constexpr int VD = 72;        // head dim
constexpr int VDP = 80;       // padded head dim (fp16 attention)
constexpr int VPATCH = 16;
constexpr int VDEPTH = 27;
constexpr int VPROJ = 2048;   // language hidden size (out_hidden_size)
constexpr int VROPE_PAIRS = 36;
constexpr int VROPE_THETA = 10000;

constexpr size_t kAlign = 256;
size_t up256(size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

struct LayerOff {
    size_t qkv_w, proj_w, fc1_w, fc2_w;
    size_t ln1w, ln1b, ln2w, ln2b;
    size_t bqkv, bo, bup, bdown;
    size_t bytes;
};

LayerOff layer_offsets() {
    LayerOff o{};
    size_t c = 0;
    auto take = [&](size_t n) { size_t v = c; c += up256(n); return v; };
    o.qkv_w = take((size_t)3 * VH * VH * 2);
    o.proj_w = take((size_t)VH * VH * 2);
    o.fc1_w = take((size_t)VF * VH * 2);
    o.fc2_w = take((size_t)VH * VF * 2);
    o.ln1w = take((size_t)VH * 4);
    o.ln1b = take((size_t)VH * 4);
    o.ln2w = take((size_t)VH * 4);
    o.ln2b = take((size_t)VH * 4);
    o.bqkv = take((size_t)3 * VH * 4);
    o.bo = take((size_t)VH * 4);
    o.bup = take((size_t)VF * 4);
    o.bdown = take((size_t)VH * 4);
    o.bytes = c;
    return o;
}

}  // namespace

VisionLayout make_vision_layout(int cols, int rows) {
    VisionLayout l{};
    if (cols <= 0 || rows <= 0 || (cols * rows) % 4 != 0)
        throw std::runtime_error("bad vision patch grid");
    const size_t n = (size_t)cols * (size_t)rows;
    const size_t m = n / 4;
    l.n_patches = n;
    l.n_merged = (int)m;
    l.gx_patches = cols;
    l.gy_patches = rows;
    size_t c = 0;
    auto take = [&](size_t bytes) { size_t v = c; c += up256(bytes); return v; };
    l.off_patches = take(n * 1536 * 2);
    l.off_x = take(n * VH * 4);
    l.off_g = take(n * VF * 4);
    l.off_act = take(n * VF * 2);
    l.off_rope = take(n * VROPE_PAIRS * 2 * 4);
    l.off_q = take(n * VHEAD * VDP * 2);
    l.off_k = take(n * VHEAD * VDP * 2);
    l.off_v = take(n * VHEAD * VDP * 2);
    l.off_out = take(m * VPROJ * 4);
    l.off_pos = take((size_t)2304 * VH * 4);
    l.off_patch_w = take((size_t)VH * 1536 * 2);
    l.off_patch_b = take((size_t)VH * 4);
    l.off_mnorm_w = take((size_t)VH * 4);
    l.off_mnorm_b = take((size_t)VH * 4);
    l.off_mm1_w = take((size_t)4 * VH * 4 * VH * 2);
    l.off_mm1_b = take((size_t)4 * VH * 4);
    l.off_mm2_w = take((size_t)VPROJ * 4 * VH * 2);
    l.off_mm2_b = take((size_t)VPROJ * 4);
    l.off_layer = c;
    l.layer_bytes = layer_offsets().bytes;
    l.off_layer2 = c + l.layer_bytes;
    l.total = c + 2 * l.layer_bytes;
    return l;
}

namespace {

__device__ __forceinline__ uint16_t bf16b(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__device__ __forceinline__ void patch_pos(int t, int gx, int& py, int& px) {
    const int g = t >> 2, r = t & 3, per = gx >> 1;
    py = (g / per) * 2 + (r >> 1);
    px = (g % per) * 2 + (r & 1);
}

// bilinear taps of the 48x48 position table, align-corners (HuggingFace fast_pos_embed_interpolate)
__device__ __forceinline__ void axis_taps(int out_n, int i, int& i0, int& i1, float& d) {
    constexpr int S = 48;
    float sf = (float)out_n / S;
    if (out_n > 1) sf = (float)(out_n - 1) / (S - 1);
    const float v = (float)i / sf;
    int a = (int)floorf(v), b = a + 1;
    a = max(0, min(a, S - 1));
    b = max(0, min(b, S - 1));
    d = fmaxf(0.0f, fminf(v - (float)a, 1.0f));
    i0 = a;
    i1 = b;
}

__global__ void embed_finish_k(float* x, const float* bias, const float* pos, int gx, int gy) {
    const int t = blockIdx.x;
    int py, px, x0, x1, y0, y1;
    float dx, dy;
    patch_pos(t, gx, py, px);
    axis_taps(gx, px, x0, x1, dx);
    axis_taps(gy, py, y0, y1, dy);
    for (int c = threadIdx.x; c < VH; c += blockDim.x) {
        const float a = pos[((size_t)y0 * 48 + x0) * VH + c];
        const float b = pos[((size_t)y0 * 48 + x1) * VH + c];
        const float cc = pos[((size_t)y1 * 48 + x0) * VH + c];
        const float d = pos[((size_t)y1 * 48 + x1) * VH + c];
        const float pe = a * (1 - dx) * (1 - dy) + b * dx * (1 - dy) + cc * (1 - dx) * dy + d * dx * dy;
        x[(size_t)t * VH + c] += bias[c] + pe;
    }
}

__global__ void rope_table_k(float* tab, int n, int gx) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    int py, px;
    patch_pos(t, gx, py, px);
    const float ts = powf((float)VROPE_THETA, -2.0f / 36.0f);
    float th = (float)py;
    for (int j = 0; j < VROPE_PAIRS; ++j) {
        if (j == 18) th = (float)px;
        float s, c;
        sincosf(th, &s, &c);
        tab[((size_t)t * VROPE_PAIRS + j) * 2] = c;
        tab[((size_t)t * VROPE_PAIRS + j) * 2 + 1] = s;
        th *= ts;
    }
}

// Layernorm (eps 1e-6) from fp32 residual to fp32 values rounded through bf16.
__global__ void layernorm_k(const float* x, const float* w, const float* b, uint16_t* y, int n, int cols, float eps) {
    const int row = blockIdx.x * (blockDim.x / 32) + (int)threadIdx.x / 32;
    const int lane = (int)threadIdx.x & 31;
    if (row >= n) return;
    const float* xr = x + (size_t)row * cols;
    float v[36];
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 36; ++i) {
        if (i * 32 < cols) { v[i] = (i * 32 + lane < cols) ? xr[i * 32 + lane] : 0.0f; s += v[i]; }
        else v[i] = 0.0f;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mean = s / (float)cols;
    float q = 0.0f;
#pragma unroll
    for (int i = 0; i < 36; ++i) {
        if (i * 32 < cols) { const float d = v[i] - mean; q += d * d; }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    const float inv = 1.0f / sqrtf(q / (float)cols + eps);
#pragma unroll
    for (int i = 0; i < 36; ++i) {
        const int c = i * 32 + lane;
        if (c < cols) y[(size_t)row * cols + c] = bf16b((v[i] - mean) * inv * w[c] + b[c]);
    }
}

__global__ void qkv_epilogue_k(const __half* __restrict__ g, const float* __restrict__ rope,
                               __half* __restrict__ q, __half* __restrict__ k,
                               __half* __restrict__ v, int n) {
    const int t = blockIdx.x;
    const __half* r = g + (size_t)t * 3 * VH;
    for (int i = threadIdx.x; i < 2 * VHEAD * 36; i += blockDim.x) {
        const int part = i / (VHEAD * 36), rem = i % (VHEAD * 36), hd = rem / 36, j = rem % 36;
        const int base = part * VH + hd * VD;
        const float a = __half2float(r[base + j]), b = __half2float(r[base + j + 36]);
        const float c = rope[((size_t)t * 36 + j) * 2], s = rope[((size_t)t * 36 + j) * 2 + 1];
        __half* dst = (part == 0 ? q : k) + ((size_t)hd * n + t) * VDP;
        dst[j] = __float2half_rn(a * c - b * s);
        dst[j + 36] = __float2half_rn(a * s + b * c);
    }
    for (int i = threadIdx.x; i < VHEAD * VD; i += blockDim.x) {
        const int hd = i / VD, d = i % VD;
        v[((size_t)hd * n + t) * VDP + d] = r[2 * VH + i];
    }
    // zero the padding columns 72..79
    for (int i = threadIdx.x; i < 3 * VHEAD * (VDP - VD); i += blockDim.x) {
        const int part = i / (VHEAD * (VDP - VD));
        const int rem = i % (VHEAD * (VDP - VD));
        const int hd = rem / (VDP - VD), d = VD + rem % (VDP - VD);
        __half* dst = (part == 0 ? q : part == 1 ? k : v) + ((size_t)hd * n + t) * VDP;
        dst[d] = __float2half_rn(0.0f);
    }
}

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t vis_smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ float vis_fast_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ float vis_fast_tanh(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void vis_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2,
                                                uint32_t& r3, uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_addr));
}
__device__ __forceinline__ void vis_cp_async_16(uint32_t dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src),
                 "r"(src_bytes));
}
__device__ __forceinline__ void vis_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
__device__ __forceinline__ void vis_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

// Flash attention per head: 128 queries/block (8 warps), 64 keys/step, double-buffered cp.async
// for K/V (sK[2]+sV[2] = 44 KiB/CTA x 2 CTAs/SM = 88 KiB < 100 KiB SMEM on sm_89), ldmatrix.x4
// for Q/K and ldmatrix.x2.trans for V, FP32 softmax state, bf16-rounded output.
template <int HD, int HDP>
__global__ void __launch_bounds__(256, 2) attention_k(const __half* __restrict__ Q,
                                                   const __half* __restrict__ K,
                                                   const __half* __restrict__ V,
                                                   uint16_t* __restrict__ O, int n, int q_begin, int q_end,
                                                   float scale_log2) {
    constexpr int BQ = 128, BK = 64;
    constexpr int DS = HDP + 8;
    constexpr int KS = HDP / 16, NT = HD / 8, CH = HDP / 8, OW = 16 * HD;
    __shared__ __align__(16) __half sK[2][BK * DS];
    __shared__ __align__(16) __half sV[2][BK * DS];
    __half* sQ = &sK[0][0];
    const int h = (int)blockIdx.y, q0 = q_begin + (int)blockIdx.x * BQ;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gq = lane >> 2, tg = lane & 3;
    const int b_lr = ((lane >> 4) << 3) + (lane & 7);
    const int b_lc = ((lane >> 3) & 1) * 8;
    const __half* Qh = Q + (size_t)h * n * HDP;
    const __half* Kh = K + (size_t)h * n * HDP;
    const __half* Vh = V + (size_t)h * n * HDP;
    auto load_kv = [&](int buf, int k0) {
        for (int i = tid; i < BK * CH; i += 256) {
            const int r = i / CH, c = i % CH;
            const bool ok = k0 + r < n;
            const int sb = ok ? 16 : 0;
            const void* ksrc = ok ? (const void*)(Kh + (size_t)(k0 + r) * HDP + c * 8) : (const void*)Kh;
            const void* vsrc = ok ? (const void*)(Vh + (size_t)(k0 + r) * HDP + c * 8) : (const void*)Vh;
            vis_cp_async_16(vis_smem_u32(&sK[buf][r * DS + c * 8]), ksrc, sb);
            vis_cp_async_16(vis_smem_u32(&sV[buf][r * DS + c * 8]), vsrc, sb);
        }
        vis_cp_commit();
    };
    for (int i = tid; i < BQ * CH; i += 256) {
        const int r = i / CH, c = i % CH;
        const bool ok = (q0 + r < q_end);
        const void* src = ok ? (const void*)(Qh + (size_t)(q0 + r) * HDP + c * 8) : (const void*)Qh;
        vis_cp_async_16(vis_smem_u32(&sQ[r * DS + c * 8]), src, ok ? 16 : 0);
    }
    vis_cp_commit();
    vis_cp_wait<0>();
    __syncthreads();
    uint32_t qa[KS][4];
    const int a_lr = warp * 16 + (lane & 15);
    const int a_lc = (lane >> 4) * 8;
#pragma unroll
    for (int kk = 0; kk < KS; ++kk) {
        const uint32_t addr = vis_smem_u32(&sQ[a_lr * DS + kk * 16 + a_lc]);
        vis_ldmatrix_x4(qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], addr);
    }
    __syncthreads();
    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

    if (n > 0) {
        load_kv(0, 0);
        vis_cp_wait<0>();
        __syncthreads();
    }
    int cur = 0;
    for (int k0 = 0; k0 < n; k0 += BK) {
        const bool has_next = (k0 + BK < n);
        if (has_next) load_kv(cur ^ 1, k0 + BK);
        float s[8][4];
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < KS; ++kk)
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t b0, b1, b2, b3;
                const uint32_t addr = vis_smem_u32(&sK[cur][(np * 16 + b_lr) * DS + kk * 16 + b_lc]);
                vis_ldmatrix_x4(b0, b1, b2, b3, addr);
                mma16816(s[2 * np], qa[kk], b0, b1);
                mma16816(s[2 * np + 1], qa[kk], b2, b3);
            }
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int key = k0 + nt * 8 + tg * 2 + (e & 1);
                s[nt][e] = key < n ? s[nt][e] * scale_log2 : -INFINITY;
                if (e < 2) mx0 = fmaxf(mx0, s[nt][e]); else mx1 = fmaxf(mx1, s[nt][e]);
            }
#pragma unroll
        for (int o2 = 1; o2 <= 2; o2 <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o2));
        }
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = (mn0 == m0) ? 1.0f : vis_fast_exp2(m0 - mn0);
        const float al1 = (mn1 == m1) ? 1.0f : vis_fast_exp2(m1 - mn1);
        const bool do_al0 = __any_sync(0xffffffffu, al0 != 1.0f);
        const bool do_al1 = __any_sync(0xffffffffu, al1 != 1.0f);
        m0 = mn0;
        m1 = mn1;
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = vis_fast_exp2(s[nt][0] - mn0);
            s[nt][1] = vis_fast_exp2(s[nt][1] - mn0);
            s[nt][2] = vis_fast_exp2(s[nt][2] - mn1);
            s[nt][3] = vis_fast_exp2(s[nt][3] - mn1);
            sum0 += s[nt][0] + s[nt][1];
            sum1 += s[nt][2] + s[nt][3];
        }
        l0 = l0 * al0 + sum0;
        l1 = l1 * al1 + sum1;
        if (do_al0) {
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) { o[dt][0] *= al0; o[dt][1] *= al0; }
        }
        if (do_al1) {
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) { o[dt][2] *= al1; o[dt][3] *= al1; }
        }
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t a[4];
            a[0] = pack_half2(s[2 * kt][0], s[2 * kt][1]);
            a[1] = pack_half2(s[2 * kt][2], s[2 * kt][3]);
            a[2] = pack_half2(s[2 * kt + 1][0], s[2 * kt + 1][1]);
            a[3] = pack_half2(s[2 * kt + 1][2], s[2 * kt + 1][3]);
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                uint32_t b0, b1;
                const uint32_t addr = vis_smem_u32(&sV[cur][(kt * 16 + (lane & 15)) * DS + dt * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(addr));
                mma16816(o[dt], a, b0, b1);
            }
        }
        if (has_next) {
            vis_cp_wait<0>();
            __syncthreads();
            cur ^= 1;
        }
    }
#pragma unroll
    for (int o2 = 1; o2 <= 2; o2 <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o2);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o2);
    }
    const float i0 = 1.0f / l0, i1 = 1.0f / l1;
    const int ra = q0 + warp * 16 + gq, rb = ra + 8;
#pragma unroll
    for (int dt = 0; dt < NT; ++dt) {
        const int col = h * HD + dt * 8 + tg * 2;
        if (ra < q_end) {
            const __nv_bfloat162 v = __floats2bfloat162_rn(o[dt][0] * i0, o[dt][1] * i0);
            *reinterpret_cast<__nv_bfloat162*>(&O[(size_t)(ra - q_begin) * OW + col]) = v;
        }
        if (rb < q_end) {
            const __nv_bfloat162 v = __floats2bfloat162_rn(o[dt][2] * i1, o[dt][3] * i1);
            *reinterpret_cast<__nv_bfloat162*>(&O[(size_t)(rb - q_begin) * OW + col]) = v;
        }
    }
}

// (bias_residual_k, bias_gelu_k, and bias_copy_k are fused into bf16_gemm_tc_kernel.)

inline void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

inline float bf16_host_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

void read_raw(const ModelWeights& W, const std::string& name, size_t expect_bytes, void* dst) {
    auto t = W.resolve("vision", name);
    if (!t.valid) throw std::runtime_error("vision tensor missing: " + name);
    if (t.size != expect_bytes) throw std::runtime_error("vision tensor size mismatch: " + name);
    if (W.source.has_external_vision()) {
        W.source.read_external_vision(name, dst, t.size);
        return;
    }
    W.source.read_at(t.src_file, dst, t.size, t.src_offset);
}

void read_bf16_f32(const ModelWeights& W, const std::string& name, size_t elems, float* dst) {
    auto t = W.resolve("vision", name);
    if (!t.valid) throw std::runtime_error("vision tensor missing: " + name);
    if (t.dtype != "BF16" || t.size != elems * 2)
        throw std::runtime_error("vision tensor dtype/size mismatch: " + name);
    std::vector<uint16_t> raw(elems);
    if (W.source.has_external_vision())
        W.source.read_external_vision(name, raw.data(), t.size);
    else
        W.source.read_at(t.src_file, raw.data(), t.size, t.src_offset);
    for (size_t i = 0; i < elems; ++i) dst[i] = bf16_host_to_f32(raw[i]);
}

void fill_layer_stage(const ModelWeights& W, int layer, uint8_t* stage, const LayerOff& o) {
    const std::string p = "model.visual.blocks." + std::to_string(layer) + ".";
    std::exception_ptr exc[3];
    auto rd = [&](int slot, const std::string& name, size_t bytes, size_t off) {
        try {
            read_raw(W, name, bytes, stage + off);
        } catch (...) {
            exc[slot] = std::current_exception();
        }
    };
    std::string n_qkv = p + "attn.qkv.weight", n_proj = p + "attn.proj.weight";
    std::string n_fc1 = p + "mlp.linear_fc1.weight", n_fc2 = p + "mlp.linear_fc2.weight";
    std::thread t0(rd, 0, n_qkv, (size_t)3 * VH * VH * 2, o.qkv_w);
    std::thread t1(rd, 1, n_proj, (size_t)VH * VH * 2, o.proj_w);
    std::thread t2(rd, 2, n_fc1, (size_t)VF * VH * 2, o.fc1_w);
    read_raw(W, n_fc2, (size_t)VH * VF * 2, stage + o.fc2_w);
    read_bf16_f32(W, p + "norm1.weight", VH, reinterpret_cast<float*>(stage + o.ln1w));
    read_bf16_f32(W, p + "norm1.bias", VH, reinterpret_cast<float*>(stage + o.ln1b));
    read_bf16_f32(W, p + "norm2.weight", VH, reinterpret_cast<float*>(stage + o.ln2w));
    read_bf16_f32(W, p + "norm2.bias", VH, reinterpret_cast<float*>(stage + o.ln2b));
    read_bf16_f32(W, p + "attn.qkv.bias", 3 * VH, reinterpret_cast<float*>(stage + o.bqkv));
    read_bf16_f32(W, p + "attn.proj.bias", VH, reinterpret_cast<float*>(stage + o.bo));
    read_bf16_f32(W, p + "mlp.linear_fc1.bias", VF, reinterpret_cast<float*>(stage + o.bup));
    read_bf16_f32(W, p + "mlp.linear_fc2.bias", VH, reinterpret_cast<float*>(stage + o.bdown));
    t0.join();
    t1.join();
    t2.join();
    for (int i = 0; i < 3; ++i)
        if (exc[i]) std::rethrow_exception(exc[i]);
}

}  // namespace

VisionLayout make_vision_activation_layout(int cols, int rows) {
    VisionLayout l{};
    if (cols <= 0 || rows <= 0 || (cols * rows) % 4 != 0)
        throw std::runtime_error("bad vision patch grid");
    const size_t n = (size_t)cols * (size_t)rows;
    const size_t m = n / 4;
    l.n_patches = n;
    l.n_merged = (int)m;
    l.gx_patches = cols;
    l.gy_patches = rows;
    size_t c = 0;
    auto take = [&](size_t bytes) { size_t v = c; c += up256(bytes); return v; };
    l.off_patches = take(n * 1536 * 2);
    l.off_x = take(n * VH * 4);
    l.off_g = take(n * VF * 4);
    l.off_act = take(n * VF * 2);
    l.off_rope = take(n * VROPE_PAIRS * 2 * 4);
    l.off_q = take(n * VHEAD * VDP * 2);
    l.off_k = take(n * VHEAD * VDP * 2);
    l.off_v = take(n * VHEAD * VDP * 2);
    l.off_out = take(m * VPROJ * 4);
    l.total = c;
    return l;
}

VisionWeightLayout make_vision_weight_layout() {
    VisionWeightLayout w{};
    size_t c = 0;
    auto take = [&](size_t n) { size_t v = c; c += up256(n); return v; };
    w.off_pos = take((size_t)2304 * VH * 4);
    w.off_patch_w = take((size_t)VH * 1536 * 2);
    w.off_patch_b = take((size_t)VH * 4);
    w.off_mnorm_w = take((size_t)VH * 4);
    w.off_mnorm_b = take((size_t)VH * 4);
    w.off_mm1_w = take((size_t)4 * VH * 4 * VH * 2);
    w.off_mm1_b = take((size_t)4 * VH * 4);
    w.off_mm2_w = take((size_t)VPROJ * 4 * VH * 2);
    w.off_mm2_b = take((size_t)VPROJ * 4);
    w.off_layers = c;
    w.layer_bytes = layer_offsets().bytes;
    c += (size_t)VDEPTH * w.layer_bytes;
    w.total = c;
    return w;
}

size_t vision_weight_cache_bytes() { return make_vision_weight_layout().total; }

bool vision_upload_device_cache(const ModelWeights& W, const VisionWeightLayout& wl, void* dev_cache,
                                std::string& err) {
    if (!dev_cache) { err = "vision device cache missing"; return false; }
    const LayerOff lo = layer_offsets();
    const size_t stage_bytes = std::max({lo.bytes,
        (size_t)4 * VH * 4 * VH * 2 + up256((size_t)VPROJ * 4 * VH * 2),
        (size_t)2304 * VH * 4, (size_t)VH * 1536 * 2});
    void* sp = nullptr;
    bool pinned = false;
    if (cudaHostAlloc(&sp, stage_bytes, cudaHostAllocDefault) == cudaSuccess) pinned = true;
    else {
        (void)cudaGetLastError();
        sp = std::malloc(stage_bytes);
    }
    if (!sp) { err = "vision device cache staging allocation failed"; return false; }
    uint8_t* stage = reinterpret_cast<uint8_t*>(sp);
    uint8_t* dc = reinterpret_cast<uint8_t*>(dev_cache);
    auto up = [&](const void* src, size_t bytes, uint8_t* dst) {
        ck(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, 0), "vision cache upload");
        ck(cudaStreamSynchronize(0), "vision cache sync");
    };
    try {
        read_bf16_f32(W, "model.visual.pos_embed.weight", (size_t)2304 * VH,
                      reinterpret_cast<float*>(stage));
        up(stage, (size_t)2304 * VH * 4, dc + wl.off_pos);
        read_raw(W, "model.visual.patch_embed.proj.weight", (size_t)VH * 1536 * 2, stage);
        up(stage, (size_t)VH * 1536 * 2, dc + wl.off_patch_w);
        read_bf16_f32(W, "model.visual.patch_embed.proj.bias", VH,
                      reinterpret_cast<float*>(stage));
        up(stage, (size_t)VH * 4, dc + wl.off_patch_b);
        read_bf16_f32(W, "model.visual.merger.norm.weight", VH,
                      reinterpret_cast<float*>(stage));
        up(stage, (size_t)VH * 4, dc + wl.off_mnorm_w);
        read_bf16_f32(W, "model.visual.merger.norm.bias", VH,
                      reinterpret_cast<float*>(stage));
        up(stage, (size_t)VH * 4, dc + wl.off_mnorm_b);
        read_raw(W, "model.visual.merger.linear_fc1.weight", (size_t)4 * VH * 4 * VH * 2, stage);
        up(stage, (size_t)4 * VH * 4 * VH * 2, dc + wl.off_mm1_w);
        read_bf16_f32(W, "model.visual.merger.linear_fc1.bias", 4 * VH,
                      reinterpret_cast<float*>(stage));
        up(stage, (size_t)4 * VH * 4, dc + wl.off_mm1_b);
        read_raw(W, "model.visual.merger.linear_fc2.weight", (size_t)VPROJ * 4 * VH * 2, stage);
        up(stage, (size_t)VPROJ * 4 * VH * 2, dc + wl.off_mm2_w);
        read_bf16_f32(W, "model.visual.merger.linear_fc2.bias", VPROJ,
                      reinterpret_cast<float*>(stage));
        up(stage, (size_t)VPROJ * 4, dc + wl.off_mm2_b);
        for (int lyr = 0; lyr < VDEPTH; ++lyr) {
            fill_layer_stage(W, lyr, stage, lo);
            up(stage, lo.bytes, dc + wl.off_layers + (size_t)lyr * wl.layer_bytes);
        }
        if (pinned) cudaFreeHost(stage);
        else free(stage);
        return true;
    } catch (const std::exception& e) {
        if (pinned) cudaFreeHost(stage);
        else free(stage);
        err = e.what();
        return false;
    }
}

namespace {

__device__ __forceinline__ void mma_bf16_m16n8k16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int vis_swizzle4(int row, int chunk8) {
    return chunk8 ^ (row & 3);
}

enum GemmEpi {
    EPI_NONE = 0,
    EPI_BIAS_COPY = 1,
    EPI_RESIDUAL = 2,
    EPI_GELU_BF16 = 3,
    EPI_BIAS_FP16 = 4
};

__device__ __forceinline__ float vis_gelu_fast(float x) {
    const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + vis_fast_tanh(inner));
}

// 64x128x32 BF16 GEMM tile, 256 threads (8 warps: 4 row blocks x 2 column blocks of 64),
// cp.async double-buffered XOR-swizzled shared tiles with ldmatrix.x4 fragment loads.
// Shared = 2*(64+128)*32*2 = 24 KiB, 4 CTAs/SM with zero bank conflicts.
// Optional fused epilogue writes directly to residual/bf16 output to avoid round-tripping g.
template <int EPI>
__global__ __launch_bounds__(256, 4)
void bf16_gemm_tc_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                         void* __restrict__ y_ptr, const float* __restrict__ bias,
                         int M, int N, int K) {
    constexpr int BM = 64, BN = 128, BK = 32;
    __shared__ __align__(16) uint16_t shA[2][BM][BK];
    __shared__ __align__(16) uint16_t shB[2][BN][BK];
    const int tid = (int)threadIdx.x;
    const int row_base = (int)blockIdx.y * BM;
    const int col_base = (int)blockIdx.x * BN;
    auto load_tile = [&](int buf, int k0) {
        // A: 64 rows x 4 chunks of 8 halfs = 256 copies, one per thread.
        {
            const int r = tid >> 2;
            const int c = tid & 3;
            const int sc = vis_swizzle4(r, c);
            const int xr = row_base + r;
            const bool ok = (xr < M) && (k0 + c * 8 + 8 <= K);
            const void* src = ok ? (const void*)(x + (size_t)xr * K + k0 + c * 8) : (const void*)x;
            vis_cp_async_16(vis_smem_u32(&shA[buf][r][sc * 8]), src, ok ? 16 : 0);
        }
        // B: 128 rows x 4 chunks = 512 copies, two per thread.
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int u = tid + it * 256;
            const int r = u >> 2;
            const int c = u & 3;
            const int sc = vis_swizzle4(r, c);
            const int wr = col_base + r;
            const bool ok = (wr < N) && (k0 + c * 8 + 8 <= K);
            const void* src = ok ? (const void*)(w + (size_t)wr * K + k0 + c * 8) : (const void*)w;
            vis_cp_async_16(vis_smem_u32(&shB[buf][r][sc * 8]), src, ok ? 16 : 0);
        }
        vis_cp_commit();
    };
    const int warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp >> 1, warp_n = warp & 1;
    const int gq = lane >> 2, tg = lane & 3;
    const int a_lr = warp_m * 16 + (lane & 15);
    const int a_lc = lane >> 4;
    const int b_lr = ((lane >> 4) << 3) + (lane & 7);
    const int b_lc = (lane >> 3) & 1;
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    load_tile(0, 0);
    vis_cp_wait<0>();
    __syncthreads();
    int cur = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool has_next = (k0 + BK < K);
        if (has_next) load_tile(cur ^ 1, k0 + BK);
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t a0, a1, a2, a3;
            const int asc = vis_swizzle4(a_lr, kk * 2 + a_lc);
            vis_ldmatrix_x4(a0, a1, a2, a3, vis_smem_u32(&shA[cur][a_lr][asc * 8]));
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t b0, b1, b2, b3;
                const int br = warp_n * 64 + np * 16 + b_lr;
                const int bsc = vis_swizzle4(br, kk * 2 + b_lc);
                vis_ldmatrix_x4(b0, b1, b2, b3, vis_smem_u32(&shB[cur][br][bsc * 8]));
                mma_bf16_m16n8k16(acc[2 * np], a0, a1, a2, a3, b0, b1);
                mma_bf16_m16n8k16(acc[2 * np + 1], a0, a1, a2, a3, b2, b3);
            }
        }
        if (has_next) {
            vis_cp_wait<0>();
            __syncthreads();
            cur ^= 1;
        }
    }
    const int r0 = row_base + warp_m * 16 + gq;
    const int r1 = r0 + 8;
    float* yf = reinterpret_cast<float*>(y_ptr);
    uint16_t* yb = reinterpret_cast<uint16_t*>(y_ptr);
    __half* yh = reinterpret_cast<__half*>(y_ptr);
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int col = col_base + warp_n * 64 + nt * 8 + tg * 2;
        if (col + 1 < N) {
            float b0 = 0.0f, b1 = 0.0f;
            if constexpr (EPI != EPI_NONE) {
                const float2 bv = *reinterpret_cast<const float2*>(&bias[col]);
                b0 = bv.x;
                b1 = bv.y;
            }
            if (r0 < M) {
                const size_t idx = (size_t)r0 * N + col;
                if constexpr (EPI == EPI_NONE) {
                    *reinterpret_cast<float2*>(&yf[idx]) = make_float2(acc[nt][0], acc[nt][1]);
                } else if constexpr (EPI == EPI_BIAS_COPY) {
                    *reinterpret_cast<float2*>(&yf[idx]) =
                        make_float2(acc[nt][0] + b0, acc[nt][1] + b1);
                } else if constexpr (EPI == EPI_RESIDUAL) {
                    float2 xv = *reinterpret_cast<const float2*>(&yf[idx]);
                    xv.x += acc[nt][0] + b0;
                    xv.y += acc[nt][1] + b1;
                    *reinterpret_cast<float2*>(&yf[idx]) = xv;
                } else if constexpr (EPI == EPI_BIAS_FP16) {
                    *reinterpret_cast<__half2*>(&yh[idx]) =
                        __floats2half2_rn(acc[nt][0] + b0, acc[nt][1] + b1);
                } else {
                    const __nv_bfloat162 v = __floats2bfloat162_rn(
                        vis_gelu_fast(acc[nt][0] + b0), vis_gelu_fast(acc[nt][1] + b1));
                    *reinterpret_cast<__nv_bfloat162*>(&yb[idx]) = v;
                }
            }
            if (r1 < M) {
                const size_t idx = (size_t)r1 * N + col;
                if constexpr (EPI == EPI_NONE) {
                    *reinterpret_cast<float2*>(&yf[idx]) = make_float2(acc[nt][2], acc[nt][3]);
                } else if constexpr (EPI == EPI_BIAS_COPY) {
                    *reinterpret_cast<float2*>(&yf[idx]) =
                        make_float2(acc[nt][2] + b0, acc[nt][3] + b1);
                } else if constexpr (EPI == EPI_RESIDUAL) {
                    float2 xv = *reinterpret_cast<const float2*>(&yf[idx]);
                    xv.x += acc[nt][2] + b0;
                    xv.y += acc[nt][3] + b1;
                    *reinterpret_cast<float2*>(&yf[idx]) = xv;
                } else if constexpr (EPI == EPI_BIAS_FP16) {
                    *reinterpret_cast<__half2*>(&yh[idx]) =
                        __floats2half2_rn(acc[nt][2] + b0, acc[nt][3] + b1);
                } else {
                    const __nv_bfloat162 v = __floats2bfloat162_rn(
                        vis_gelu_fast(acc[nt][2] + b0), vis_gelu_fast(acc[nt][3] + b1));
                    *reinterpret_cast<__nv_bfloat162*>(&yb[idx]) = v;
                }
            }
        }
    }
}

template <int EPI>
void bf16_gemm_tc_launch(const uint16_t* x, const uint16_t* w, void* y, const float* bias,
                         int M, int N, int K, cudaStream_t s) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (K % 16 != 0) throw std::runtime_error("bf16_gemm_tc: K must be multiple of 16");
    dim3 grid((N + 127) / 128, (M + 63) / 64, 1);
    bf16_gemm_tc_kernel<EPI><<<grid, 256, 0, s>>>(x, w, y, bias, M, N, K);
    ck(cudaGetLastError(), "bf16_gemm_tc");
}

}  // namespace

void bf16_gemm_tc(const uint16_t* x, const uint16_t* w, float* y, int M, int N, int K,
                  cudaStream_t s) {
    bf16_gemm_tc_launch<EPI_NONE>(x, w, y, nullptr, M, N, K, s);
}

bool vision_encode_gpu(const ModelWeights& W, const std::vector<float>& patches,
                       int canvas_w, int canvas_h, const VisionLayout& l,
                       void* workspace_dev, size_t workspace_bytes,
                       EncodedImage& out, std::string& err,
                       const void* host_weight_cache, const VisionWeightLayout* weight_layout,
                       bool cache_on_device) {
    if (!workspace_dev || workspace_bytes < l.total) {
        err = "vision workspace too small";
        return false;
    }
    if ((int64_t)patches.size() != (int64_t)l.n_patches * 1536) {
        err = "vision patch count mismatch";
        return false;
    }
    if (canvas_w % VPATCH || canvas_h % VPATCH ||
        l.gx_patches != canvas_w / VPATCH || l.gy_patches != canvas_h / VPATCH) {
        err = "vision canvas mismatch";
        return false;
    }
    uint8_t* ws = reinterpret_cast<uint8_t*>(workspace_dev);
    const int n = (int)l.n_patches;
    const int m = l.n_merged;
    const LayerOff lo = layer_offsets();
    const size_t stage_bytes = std::max({lo.bytes, (size_t)4 * VH * 4 * VH * 2 + up256((size_t)VPROJ * 4 * VH * 2),
                                         (size_t)2304 * VH * 4, (size_t)VH * 1536 * 2});
    uint8_t* stage = nullptr;
    bool pinned = false;
    cudaEvent_t ev_copy[2] = {nullptr, nullptr};
    cudaEvent_t ev_gpu[2] = {nullptr, nullptr};
    cudaEvent_t ev_merge = nullptr;
    cudaStream_t copy_stream = nullptr;
    const bool use_cache = (host_weight_cache != nullptr && weight_layout != nullptr);
    const bool use_dev_cache = use_cache && cache_on_device;
    const uint8_t* hc = reinterpret_cast<const uint8_t*>(host_weight_cache);
    const VisionWeightLayout wl = weight_layout ? *weight_layout : VisionWeightLayout{};
    try {
        void* sp = nullptr;
        if (!use_cache) {
            if (cudaHostAlloc(&sp, stage_bytes, cudaHostAllocDefault) == cudaSuccess) {
                stage = reinterpret_cast<uint8_t*>(sp);
                pinned = true;
            } else {
                (void)cudaGetLastError();
                stage = static_cast<uint8_t*>(std::malloc(stage_bytes));
                if (!stage) throw std::runtime_error("vision staging allocation failed");
            }
        }
        ck(cudaEventCreateWithFlags(&ev_copy[0], cudaEventDisableTiming), "vision event create");
        ck(cudaEventCreateWithFlags(&ev_copy[1], cudaEventDisableTiming), "vision event create");
        ck(cudaEventCreateWithFlags(&ev_gpu[0], cudaEventDisableTiming), "vision gpu event create");
        ck(cudaEventCreateWithFlags(&ev_gpu[1], cudaEventDisableTiming), "vision gpu event create");
        ck(cudaEventCreateWithFlags(&ev_merge, cudaEventDisableTiming), "vision merge event");
        ck(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking), "vision copy stream");
        uint8_t* bufs[2] = {stage, stage + lo.bytes};
        uint8_t* layer_devs[2] = {ws + l.off_layer, ws + l.off_layer2};
        constexpr bool vprof = false;
        std::vector<cudaEvent_t> ev_pairs;
        double host_wait_s = 0.0;
        double fill_host_s = 0.0;
        double bufwait_s = 0.0;
        auto vnow = []() {
            return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        auto vmark = [&]() -> size_t {
            if (!vprof) return 0;
            cudaEvent_t e;
            cudaEventCreate(&e);
            ev_pairs.push_back(e);
            cudaEventRecord(e, 0);
            return ev_pairs.size();
        };

        // ---- static small tensors and merger weights ----
        std::vector<float> static_host;
        if (use_dev_cache) {
            // Weights are already resident in VRAM; no uploads needed for this call.
        } else if (use_cache) {
            ck(cudaMemcpyAsync(ws + l.off_pos, hc + wl.off_pos, (size_t)2304 * VH * 4,
                               cudaMemcpyHostToDevice, copy_stream), "vision pos upload");
            ck(cudaMemcpyAsync(ws + l.off_patch_w, hc + wl.off_patch_w, (size_t)VH * 1536 * 2,
                               cudaMemcpyHostToDevice, copy_stream), "vision patch w upload");
            ck(cudaMemcpyAsync(ws + l.off_patch_b, hc + wl.off_patch_b, (size_t)VH * 4,
                               cudaMemcpyHostToDevice, copy_stream), "vision patch b upload");
            ck(cudaMemcpyAsync(ws + l.off_mnorm_w, hc + wl.off_mnorm_w, (size_t)VH * 4,
                               cudaMemcpyHostToDevice, copy_stream), "vision mnorm w upload");
            ck(cudaMemcpyAsync(ws + l.off_mnorm_b, hc + wl.off_mnorm_b, (size_t)VH * 4,
                               cudaMemcpyHostToDevice, copy_stream), "vision mnorm b upload");
            ck(cudaMemcpyAsync(ws + l.off_mm1_b, hc + wl.off_mm1_b, (size_t)4 * VH * 4,
                               cudaMemcpyHostToDevice, copy_stream), "vision mm1 b upload");
            ck(cudaMemcpyAsync(ws + l.off_mm2_b, hc + wl.off_mm2_b, (size_t)VPROJ * 4,
                               cudaMemcpyHostToDevice, copy_stream), "vision mm2 b upload");
            ck(cudaEventRecord(ev_merge, copy_stream), "vision static record");
            ck(cudaStreamWaitEvent(0, ev_merge, 0), "vision static wait");
        } else {
            {
                float* pos_host = reinterpret_cast<float*>(stage);
                read_bf16_f32(W, "model.visual.pos_embed.weight", (size_t)2304 * VH, pos_host);
                ck(cudaMemcpyAsync(ws + l.off_pos, pos_host, (size_t)2304 * VH * 4,
                                   cudaMemcpyHostToDevice, copy_stream), "vision pos upload");
                ck(cudaStreamSynchronize(copy_stream), "vision pos sync");
                read_raw(W, "model.visual.patch_embed.proj.weight", (size_t)VH * 1536 * 2, stage);
                ck(cudaMemcpyAsync(ws + l.off_patch_w, stage, (size_t)VH * 1536 * 2,
                                   cudaMemcpyHostToDevice, copy_stream),
                   "vision patch weight upload");
                ck(cudaStreamSynchronize(copy_stream), "vision patch weight sync");
            }
            const size_t n_tiny = std::max<size_t>({(size_t)4 * VH, (size_t)VPROJ, (size_t)VH});
            static_host.assign(n_tiny, 0.f);
            ck(cudaStreamSynchronize(0), "vision stream sync pre");
            auto upload_small = [&](const char* name, size_t elems, size_t dst_off) {
                read_bf16_f32(W, name, elems, static_host.data());
                ck(cudaMemcpyAsync(ws + dst_off, static_host.data(), elems * 4,
                                   cudaMemcpyHostToDevice, 0), "vision small upload");
                ck(cudaStreamSynchronize(0), "vision small upload sync");
            };
            upload_small("model.visual.patch_embed.proj.bias", VH, l.off_patch_b);
            upload_small("model.visual.merger.norm.weight", VH, l.off_mnorm_w);
            upload_small("model.visual.merger.norm.bias", VH, l.off_mnorm_b);
            upload_small("model.visual.merger.linear_fc1.bias", 4 * VH, l.off_mm1_b);
            upload_small("model.visual.merger.linear_fc2.bias", VPROJ, l.off_mm2_b);
            ck(cudaEventRecord(ev_merge, copy_stream), "vision static record");
            ck(cudaStreamWaitEvent(0, ev_merge, 0), "vision static wait");
        }

        // Preload the first transformer layer while patch embedding runs.
        if (!use_dev_cache) {
            if (use_cache) {
                ck(cudaMemcpyAsync(layer_devs[0], hc + wl.off_layers, lo.bytes,
                                   cudaMemcpyHostToDevice, copy_stream),
                   "vision layer 0 upload");
            } else {
                fill_layer_stage(W, 0, bufs[0], lo);
                ck(cudaMemcpyAsync(layer_devs[0], bufs[0], lo.bytes, cudaMemcpyHostToDevice,
                                   copy_stream), "vision layer 0 upload");
            }
            ck(cudaEventRecord(ev_copy[0], copy_stream), "vision layer 0 event");
        }

        // Patch rows to device (already bf16-rounded floats; pack to bf16 bits).
        std::vector<uint16_t> patches16(patches.size());
        for (size_t i = 0; i < patches.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &patches[i], 4);
            patches16[i] = (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        }
        ck(cudaMemcpyAsync(ws + l.off_patches, patches16.data(), patches16.size() * 2,
                           cudaMemcpyHostToDevice, 0), "vision patches upload");

        // ---- patch embedding ----
        float* x = reinterpret_cast<float*>(ws + l.off_x);
        float* g = reinterpret_cast<float*>(ws + l.off_g);
        uint16_t* act = reinterpret_cast<uint16_t*>(ws + l.off_act);
        float* rope = reinterpret_cast<float*>(ws + l.off_rope);
        __half* qh = reinterpret_cast<__half*>(ws + l.off_q);
        __half* kh = reinterpret_cast<__half*>(ws + l.off_k);
        __half* vh = reinterpret_cast<__half*>(ws + l.off_v);
        float* d_out = reinterpret_cast<float*>(ws + l.off_out);
        const int gx = l.gx_patches, gy = l.gy_patches;
        const uint16_t* w_patch = reinterpret_cast<const uint16_t*>(use_dev_cache ? (hc + wl.off_patch_w) : (ws + l.off_patch_w));
        const float* p_patch_b = reinterpret_cast<const float*>(use_dev_cache ? (hc + wl.off_patch_b) : (ws + l.off_patch_b));
        const float* p_pos = reinterpret_cast<const float*>(use_dev_cache ? (hc + wl.off_pos) : (ws + l.off_pos));
        const float* p_mnorm_w = reinterpret_cast<const float*>(use_dev_cache ? (hc + wl.off_mnorm_w) : (ws + l.off_mnorm_w));
        const float* p_mnorm_b = reinterpret_cast<const float*>(use_dev_cache ? (hc + wl.off_mnorm_b) : (ws + l.off_mnorm_b));
        const uint16_t* p_mm1_w = reinterpret_cast<const uint16_t*>(use_dev_cache ? (hc + wl.off_mm1_w) : (ws + l.off_mm1_w));
        const float* p_mm1_b = reinterpret_cast<const float*>(use_dev_cache ? (hc + wl.off_mm1_b) : (ws + l.off_mm1_b));
        const uint16_t* p_mm2_w = reinterpret_cast<const uint16_t*>(use_dev_cache ? (hc + wl.off_mm2_w) : (ws + l.off_mm2_w));
        const float* p_mm2_b = reinterpret_cast<const float*>(use_dev_cache ? (hc + wl.off_mm2_b) : (ws + l.off_mm2_b));

        size_t mark_patch0 = vmark();
        bf16_gemm_tc(reinterpret_cast<const uint16_t*>(ws + l.off_patches),
                     w_patch, x, n, VH, 1536, 0);
        embed_finish_k<<<n, 128, 0, 0>>>(x, p_patch_b, p_pos, gx, gy);
        ck(cudaGetLastError(), "vision embed_finish");
        const int rthreads = 256;
        rope_table_k<<<(n + rthreads - 1) / rthreads, rthreads, 0, 0>>>(rope, n, gx);
        ck(cudaGetLastError(), "vision rope table");
        size_t mark_patch1 = vmark();

        // ---- 27 transformer blocks ----
        const float eps = 1e-6f;
        const float scale_log2 = (1.0f / sqrtf((float)VD)) * 1.4426950408889634f;
        bool copy_busy[2] = {true, false};
        bool gpu_used[2] = {false, false};
        for (int lyr = 0; lyr < VDEPTH; ++lyr) {
            const int cur = lyr & 1;
            if (!use_dev_cache)
                ck(cudaStreamWaitEvent(0, ev_copy[cur], 0), "vision layer wait");
            size_t mark_l0 = vmark();
            double host_t0 = vprof ? vnow() : 0.0;
            std::thread pre;
            std::exception_ptr pre_exc;
            if (!use_cache) {
                if (lyr + 1 < VDEPTH) {
                    const int nxt = cur ^ 1;
                    if (copy_busy[nxt]) {
                        double bw0 = vprof ? vnow() : 0.0;
                        ck(cudaEventSynchronize(ev_copy[nxt]), "vision buffer wait");
                        if (vprof) bufwait_s += vnow() - bw0;
                        copy_busy[nxt] = false;
                    }
                    pre = std::thread([&, lyr, nxt]() {
                        try {
                            double f0 = vprof ? vnow() : 0.0;
                            fill_layer_stage(W, lyr + 1, bufs[nxt], lo);
                            if (vprof) fill_host_s += vnow() - f0;
                        } catch (...) {
                            pre_exc = std::current_exception();
                        }
                    });
                } else {
                    // Overlap the merger weight upload with the final block.
                    ck(cudaEventSynchronize(ev_copy[0]), "vision merger buffer0 wait");
                    ck(cudaEventSynchronize(ev_copy[1]), "vision merger buffer1 wait");
                    copy_busy[0] = copy_busy[1] = false;
                    pre = std::thread([&]() {
                        try {
                            const size_t mm1_b = (size_t)4 * VH * 4 * VH * 2;
                            const size_t mm2_b = (size_t)VPROJ * 4 * VH * 2;
                            std::exception_ptr mexc;
                            std::thread mt([&]() {
                                try {
                                    read_raw(W, "model.visual.merger.linear_fc2.weight", mm2_b,
                                             stage + up256(mm1_b));
                                } catch (...) {
                                    mexc = std::current_exception();
                                }
                            });
                            read_raw(W, "model.visual.merger.linear_fc1.weight", mm1_b, stage);
                            mt.join();
                            if (mexc) std::rethrow_exception(mexc);
                        } catch (...) {
                            pre_exc = std::current_exception();
                        }
                    });
                }
            }
            const uint8_t* lw = use_dev_cache
                ? (hc + wl.off_layers + (size_t)lyr * wl.layer_bytes) : layer_devs[cur];
            auto lf = [&](size_t off) { return reinterpret_cast<const float*>(lw + off); };
            const uint16_t* wqkv = reinterpret_cast<const uint16_t*>(lw + lo.qkv_w);
            const uint16_t* wproj = reinterpret_cast<const uint16_t*>(lw + lo.proj_w);
            const uint16_t* wfc1 = reinterpret_cast<const uint16_t*>(lw + lo.fc1_w);
            const uint16_t* wfc2 = reinterpret_cast<const uint16_t*>(lw + lo.fc2_w);
            layernorm_k<<<(n + 3) / 4, 128, 0, 0>>>(x, lf(lo.ln1w), lf(lo.ln1b), act, n, VH, eps);
            ck(cudaGetLastError(), "vision ln1");
            if (vprof) vmark();
            __half* g_f16 = reinterpret_cast<__half*>(g);
            bf16_gemm_tc_launch<EPI_BIAS_FP16>(act, wqkv, g_f16, lf(lo.bqkv), n, 3 * VH, VH, 0);
            if (vprof) vmark();
            qkv_epilogue_k<<<n, 128, 0, 0>>>(g_f16, rope, qh, kh, vh, n);
            ck(cudaGetLastError(), "vision qkv epi");
            if (vprof) vmark();
            attention_k<VD, VDP><<<dim3((n + 127) / 128, VHEAD, 1), 256, 0, 0>>>(qh, kh, vh, act, n, 0, n, scale_log2);
            ck(cudaGetLastError(), "vision attention");
            if (vprof) vmark();
            uint16_t* g_bf16 = reinterpret_cast<uint16_t*>(g);
            bf16_gemm_tc_launch<EPI_RESIDUAL>(act, wproj, x, lf(lo.bo), n, VH, VH, 0);
            if (vprof) vmark();
            layernorm_k<<<(n + 3) / 4, 128, 0, 0>>>(x, lf(lo.ln2w), lf(lo.ln2b), act, n, VH, eps);
            if (vprof) vmark();
            bf16_gemm_tc_launch<EPI_GELU_BF16>(act, wfc1, g_bf16, lf(lo.bup), n, VF, VH, 0);
            if (vprof) vmark();
            bf16_gemm_tc_launch<EPI_RESIDUAL>(g_bf16, wfc2, x, lf(lo.bdown), n, VH, VF, 0);
            ck(cudaGetLastError(), "vision layer");
            if (vprof) vmark();
            if (!use_dev_cache) {
                ck(cudaEventRecord(ev_gpu[cur], 0), "vision gpu layer record");
                gpu_used[cur] = true;
            }
            if (pre.joinable()) pre.join();
            if (vprof) host_wait_s += vnow() - host_t0;
            if (pre_exc) std::rethrow_exception(pre_exc);
            if (use_dev_cache) {
                // weights resident; nothing to transfer
            } else if (lyr + 1 < VDEPTH) {
                const int nxt = cur ^ 1;
                if (gpu_used[nxt])
                    ck(cudaStreamWaitEvent(copy_stream, ev_gpu[nxt], 0),
                       "vision layer dev wait");
                if (use_cache)
                    ck(cudaMemcpyAsync(layer_devs[nxt],
                                       hc + wl.off_layers + (size_t)(lyr + 1) * wl.layer_bytes,
                                       lo.bytes, cudaMemcpyHostToDevice, copy_stream),
                       "vision layer upload");
                else
                    ck(cudaMemcpyAsync(layer_devs[nxt], bufs[nxt], lo.bytes,
                                       cudaMemcpyHostToDevice, copy_stream),
                       "vision layer upload");
                ck(cudaEventRecord(ev_copy[nxt], copy_stream), "vision layer event");
                copy_busy[nxt] = true;
            } else {
                const size_t mm1_b = up256((size_t)4 * VH * 4 * VH * 2);
                const size_t mm2_b = up256((size_t)VPROJ * 4 * VH * 2);
                if (use_cache) {
                    ck(cudaMemcpyAsync(ws + l.off_mm1_w, hc + wl.off_mm1_w,
                                       (size_t)4 * VH * 4 * VH * 2, cudaMemcpyHostToDevice,
                                       copy_stream), "vision mm1 upload");
                    ck(cudaMemcpyAsync(ws + l.off_mm2_w, hc + wl.off_mm2_w,
                                       (size_t)VPROJ * 4 * VH * 2, cudaMemcpyHostToDevice,
                                       copy_stream), "vision mm2 upload");
                } else {
                    ck(cudaMemcpyAsync(ws + l.off_mm1_w, stage, (size_t)4 * VH * 4 * VH * 2,
                                       cudaMemcpyHostToDevice, copy_stream), "vision mm1 upload");
                    ck(cudaMemcpyAsync(ws + l.off_mm2_w, stage + mm1_b,
                                       (size_t)VPROJ * 4 * VH * 2, cudaMemcpyHostToDevice,
                                       copy_stream), "vision mm2 upload");
                }
                ck(cudaEventRecord(ev_merge, copy_stream), "vision merge upload event");
            }
        }
        if (!use_dev_cache) ck(cudaStreamWaitEvent(0, ev_merge, 0), "vision merge wait");
        size_t mark_merge0 = vmark();

        // ---- merger (weights preloaded during the final block) ----
        uint16_t* mg_bf16 = reinterpret_cast<uint16_t*>(g);
        layernorm_k<<<(n + 3) / 4, 128, 0, 0>>>(x, p_mnorm_w, p_mnorm_b, act, n, VH, eps);
        bf16_gemm_tc_launch<EPI_GELU_BF16>(act, p_mm1_w, mg_bf16, p_mm1_b, m, 4 * VH, 4 * VH, 0);
        bf16_gemm_tc_launch<EPI_BIAS_COPY>(mg_bf16, p_mm2_w, d_out, p_mm2_b, m, VPROJ, 4 * VH, 0);
        ck(cudaGetLastError(), "vision merger");
        size_t mark_merge1 = vmark();
        if (vprof) {
            ck(cudaStreamSynchronize(0), "vision prof sync");
            auto span = [&](size_t a, size_t b) {
                if (!a || !b || b <= a) return 0.0;
                float ms = 0.f;
                cudaEventElapsedTime(&ms, ev_pairs[a - 1], ev_pairs[b - 1]);
                return (double)ms / 1000.0;
            };
            constexpr int kStages = 8;
            constexpr int kPer = kStages + 1;
            const char* names[kStages] = {"ln1", "qkv_gemm", "qkv_epi", "attn",
                                          "proj_res", "ln2", "fc1_gelu", "fc2_res"};
            double layers_gpu = 0.0;
            double sums[kStages] = {};
            for (int l = 0; l < VDEPTH; ++l) {
                size_t base = 2 + (size_t)l * kPer;
                layers_gpu += span(base + 1, base + 1 + kStages);
                for (int j = 0; j < kStages; ++j) {
                    sums[j] += span(base + 1 + (size_t)j, base + 2 + (size_t)j);
                }
            }
            std::fprintf(stderr,
                         "vision_prof: patch=%.4f layers_gpu=%.4f merger=%.4f host_loop=%.4f\n",
                         span(mark_patch0, mark_patch1), layers_gpu,
                         span(mark_merge0, mark_merge1), host_wait_s);
            std::fprintf(stderr, "vision_prof_host: fill=%.4f bufwait=%.4f\n", fill_host_s, bufwait_s);
            for (int j = 0; j < kStages; ++j)
                std::fprintf(stderr, "vision_prof_%s=%.4f ", names[j], sums[j]);
            std::fprintf(stderr, "\n");
            for (auto e : ev_pairs) cudaEventDestroy(e);
        }
        const size_t out_elems = (size_t)m * VPROJ;
        out.embeddings.resize(out_elems);
        ck(cudaMemcpyAsync(out.embeddings.data(), d_out, out_elems * 4, cudaMemcpyDeviceToHost, 0),
           "vision result copy");
        ck(cudaStreamSynchronize(0), "vision result sync");

        for (int i = 0; i < 2; ++i) { cudaEventDestroy(ev_copy[i]); cudaEventDestroy(ev_gpu[i]); }
        cudaEventDestroy(ev_merge);
        cudaStreamDestroy(copy_stream);
        if (pinned) cudaFreeHost(stage);
        else free(stage);
        out.rows = m;
        out.gx = l.gx_patches / 2;
        out.gy = l.gy_patches / 2;
        return true;
    } catch (const std::exception& e) {
        (void)cudaStreamSynchronize(0);
        for (int i = 0; i < 2; ++i) {
            if (ev_copy[i]) cudaEventDestroy(ev_copy[i]);
            if (ev_gpu[i]) cudaEventDestroy(ev_gpu[i]);
        }
        if (ev_merge) cudaEventDestroy(ev_merge);
        if (copy_stream) cudaStreamDestroy(copy_stream);
        if (stage) { if (pinned) cudaFreeHost(stage); else free(stage); }
        err = e.what();
        return false;
    }
}

}  // namespace xxq::vision
