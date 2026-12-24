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
    l.total = c + l.layer_bytes;
    return l;
}

namespace {

__device__ __forceinline__ uint16_t bf16b(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}
__device__ __forceinline__ float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.79788456080286535587989211986876f * x * (1.0f + 0.044715f * x * x)));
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

__global__ void qkv_epilogue_k(const float* g, const float* bias, const float* rope,
                               __half* q, __half* k, __half* v, int n) {
    const int t = blockIdx.x;
    const float* r = g + (size_t)t * 3 * VH;
    for (int i = threadIdx.x; i < 2 * VHEAD * 36; i += blockDim.x) {
        const int part = i / (VHEAD * 36), rem = i % (VHEAD * 36), hd = rem / 36, j = rem % 36;
        const int base = part * VH + hd * VD;
        const float a = r[base + j] + bias[base + j], b = r[base + j + 36] + bias[base + j + 36];
        const float c = rope[((size_t)t * 36 + j) * 2], s = rope[((size_t)t * 36 + j) * 2 + 1];
        __half* dst = (part == 0 ? q : k) + ((size_t)hd * n + t) * VDP;
        dst[j] = __float2half_rn(a * c - b * s);
        dst[j + 36] = __float2half_rn(a * s + b * c);
    }
    for (int i = threadIdx.x; i < VHEAD * VD; i += blockDim.x) {
        const int hd = i / VD, d = i % VD;
        v[((size_t)hd * n + t) * VDP + d] = __float2half_rn(r[2 * VH + i] + bias[2 * VH + i]);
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

// Flash attention per head: 64 queries/block, 64 keys/step, FP32 softmax state, output bf16-round fp32.
template <int HD, int HDP>
__global__ void __launch_bounds__(128) attention_k(const __half* __restrict__ Q,
                                                   const __half* __restrict__ K,
                                                   const __half* __restrict__ V,
                                                   uint16_t* __restrict__ O, int n, int q_begin, int q_end,
                                                   float scale_log2) {
    constexpr int BQ = 64, BK = 64;
    constexpr int DS = HDP + 8;
    constexpr int KS = HDP / 16, NT = HD / 8, CH = HDP / 8, OW = 16 * HD;
    __shared__ __align__(16) __half sQ[BQ * DS], sK[BK * DS], sV[BK * DS];
    const int h = (int)blockIdx.y, q0 = q_begin + (int)blockIdx.x * BQ;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gq = lane >> 2, tg = lane & 3;
    const __half* Qh = Q + (size_t)h * n * HDP;
    const __half* Kh = K + (size_t)h * n * HDP;
    const __half* Vh = V + (size_t)h * n * HDP;
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    for (int i = tid; i < BQ * CH; i += 128) {
        const int r = i / CH, c = i % CH;
        *reinterpret_cast<uint4*>(&sQ[r * DS + c * 8]) =
            q0 + r < q_end ? *reinterpret_cast<const uint4*>(Qh + (size_t)(q0 + r) * HDP + c * 8) : zero4;
    }
    __syncthreads();
    uint32_t qa[KS][4];
    const int r0 = warp * 16 + gq;
#pragma unroll
    for (int kk = 0; kk < KS; ++kk) {
        qa[kk][0] = *reinterpret_cast<const uint32_t*>(&sQ[r0 * DS + kk * 16 + tg * 2]);
        qa[kk][1] = *reinterpret_cast<const uint32_t*>(&sQ[(r0 + 8) * DS + kk * 16 + tg * 2]);
        qa[kk][2] = *reinterpret_cast<const uint32_t*>(&sQ[r0 * DS + kk * 16 + tg * 2 + 8]);
        qa[kk][3] = *reinterpret_cast<const uint32_t*>(&sQ[(r0 + 8) * DS + kk * 16 + tg * 2 + 8]);
    }
    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

    for (int k0 = 0; k0 < n; k0 += BK) {
        __syncthreads();
        for (int i = tid; i < BK * CH; i += 128) {
            const int r = i / CH, c = i % CH;
            const bool ok = k0 + r < n;
            *reinterpret_cast<uint4*>(&sK[r * DS + c * 8]) =
                ok ? *reinterpret_cast<const uint4*>(Kh + (size_t)(k0 + r) * HDP + c * 8) : zero4;
            *reinterpret_cast<uint4*>(&sV[r * DS + c * 8]) =
                ok ? *reinterpret_cast<const uint4*>(Vh + (size_t)(k0 + r) * HDP + c * 8) : zero4;
        }
        __syncthreads();
        float s[8][4];
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < KS; ++kk)
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[(nt * 8 + gq) * DS + kk * 16 + tg * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[(nt * 8 + gq) * DS + kk * 16 + tg * 2 + 8]);
                mma16816(s[nt], qa[kk], b0, b1);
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
        const float al0 = exp2f(m0 - mn0), al1 = exp2f(m1 - mn1);
        m0 = mn0;
        m1 = mn1;
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = exp2f(s[nt][0] - mn0);
            s[nt][1] = exp2f(s[nt][1] - mn0);
            s[nt][2] = exp2f(s[nt][2] - mn1);
            s[nt][3] = exp2f(s[nt][3] - mn1);
            sum0 += s[nt][0] + s[nt][1];
            sum1 += s[nt][2] + s[nt][3];
        }
        l0 = l0 * al0 + sum0;
        l1 = l1 * al1 + sum1;
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) {
            o[dt][0] *= al0; o[dt][1] *= al0;
            o[dt][2] *= al1; o[dt][3] *= al1;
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
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sV[(kt * 16 + (lane & 15)) * DS + dt * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(addr));
                mma16816(o[dt], a, b0, b1);
            }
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

__global__ void bias_residual_k(float* x, const float* g, const float* bias, size_t total, int cols) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] += g[i] + bias[i % cols];
}

__global__ void bias_gelu_k(const float* g, const float* bias, uint16_t* y, size_t total, int cols) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] = bf16b(gelu_tanh(g[i] + bias[i % cols]));
}

__global__ void bias_copy_k(const float* g, const float* bias, float* y, size_t total, int cols) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] = g[i] + bias[i % cols];
}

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
    W.source.read_at(t.src_file, dst, t.size, t.src_offset);
}

void read_bf16_f32(const ModelWeights& W, const std::string& name, size_t elems, float* dst) {
    auto t = W.resolve("vision", name);
    if (!t.valid) throw std::runtime_error("vision tensor missing: " + name);
    if (t.dtype != "BF16" || t.size != elems * 2)
        throw std::runtime_error("vision tensor dtype/size mismatch: " + name);
    std::vector<uint16_t> raw(elems);
    W.source.read_at(t.src_file, raw.data(), t.size, t.src_offset);
    for (size_t i = 0; i < elems; ++i) dst[i] = bf16_host_to_f32(raw[i]);
}

void fill_layer_stage(const ModelWeights& W, int layer, uint8_t* stage, const LayerOff& o) {
    const std::string p = "model.visual.blocks." + std::to_string(layer) + ".";
    read_raw(W, p + "attn.qkv.weight", (size_t)3 * VH * VH * 2, stage + o.qkv_w);
    read_raw(W, p + "attn.proj.weight", (size_t)VH * VH * 2, stage + o.proj_w);
    read_raw(W, p + "mlp.linear_fc1.weight", (size_t)VF * VH * 2, stage + o.fc1_w);
    read_raw(W, p + "mlp.linear_fc2.weight", (size_t)VH * VF * 2, stage + o.fc2_w);
    read_bf16_f32(W, p + "norm1.weight", VH, reinterpret_cast<float*>(stage + o.ln1w));
    read_bf16_f32(W, p + "norm1.bias", VH, reinterpret_cast<float*>(stage + o.ln1b));
    read_bf16_f32(W, p + "norm2.weight", VH, reinterpret_cast<float*>(stage + o.ln2w));
    read_bf16_f32(W, p + "norm2.bias", VH, reinterpret_cast<float*>(stage + o.ln2b));
    read_bf16_f32(W, p + "attn.qkv.bias", 3 * VH, reinterpret_cast<float*>(stage + o.bqkv));
    read_bf16_f32(W, p + "attn.proj.bias", VH, reinterpret_cast<float*>(stage + o.bo));
    read_bf16_f32(W, p + "mlp.linear_fc1.bias", VF, reinterpret_cast<float*>(stage + o.bup));
    read_bf16_f32(W, p + "mlp.linear_fc2.bias", VH, reinterpret_cast<float*>(stage + o.bdown));
}

}  // namespace

namespace {

__device__ __forceinline__ void mma_bf16_m16n8k16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__global__ __launch_bounds__(128)
void bf16_gemm_tc_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                         float* __restrict__ y, int M, int N, int K) {
    constexpr int BM = 64, BN = 64, BK = 64, ST = BK + 8;
    __shared__ __align__(16) uint16_t shA[2][BM][ST];
    __shared__ __align__(16) uint16_t shB[2][BN][ST];
    const int tid = (int)threadIdx.x;
    const int row_base = (int)blockIdx.y * BM;
    const int col_base = (int)blockIdx.x * BN;
    auto load_tile = [&](int buf, int k0) {
        for (int u = tid; u < BM * (BK / 8); u += 128) {
            const int r = u >> 3;
            const int c8 = (u & 7) * 8;
            uint4 va = make_uint4(0, 0, 0, 0);
            const int xr = row_base + r;
            if (xr < M && k0 + c8 + 8 <= K)
                va = *reinterpret_cast<const uint4*>(x + (size_t)xr * K + k0 + c8);
            *reinterpret_cast<uint4*>(&shA[buf][r][c8]) = va;
            uint4 vb = make_uint4(0, 0, 0, 0);
            const int wr = col_base + r;
            if (wr < N && k0 + c8 + 8 <= K)
                vb = *reinterpret_cast<const uint4*>(w + (size_t)wr * K + k0 + c8);
            *reinterpret_cast<uint4*>(&shB[buf][r][c8]) = vb;
        }
    };
    const int warp = tid >> 5, lane = tid & 31;
    const int gq = lane >> 2, tg = lane & 3;
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    load_tile(0, 0);
    __syncthreads();
    int cur = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const int nxt = cur ^ 1;
        if (k0 + BK < K) load_tile(nxt, k0 + BK);
        const int row0 = warp * 16 + gq;
        const int row1 = row0 + 8;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int kc = kk * 16 + tg * 2;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&shA[cur][row0][kc]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&shA[cur][row1][kc]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&shA[cur][row0][kc + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&shA[cur][row1][kc + 8]);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int nr = nt * 8 + gq;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&shB[cur][nr][kc]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&shB[cur][nr][kc + 8]);
                mma_bf16_m16n8k16(acc[nt], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
        cur = nxt;
    }
    const int r0 = row_base + warp * 16 + gq;
    const int r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int col = col_base + nt * 8 + tg * 2;
        if (col + 1 < N) {
            if (r0 < M) {
                y[(size_t)r0 * N + col] = acc[nt][0];
                y[(size_t)r0 * N + col + 1] = acc[nt][1];
            }
            if (r1 < M) {
                y[(size_t)r1 * N + col] = acc[nt][2];
                y[(size_t)r1 * N + col + 1] = acc[nt][3];
            }
        }
    }
}

}  // namespace

void bf16_gemm_tc(const uint16_t* x, const uint16_t* w, float* y, int M, int N, int K,
                  cudaStream_t s) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (K % 16 != 0) throw std::runtime_error("bf16_gemm_tc: K must be multiple of 16");
    dim3 grid((N + 63) / 64, (M + 63) / 64, 1);
    bf16_gemm_tc_kernel<<<grid, 128, 0, s>>>(x, w, y, M, N, K);
    ck(cudaGetLastError(), "bf16_gemm_tc");
}

bool vision_encode_gpu(const ModelWeights& W, const std::vector<float>& patches,
                       int canvas_w, int canvas_h, const VisionLayout& l,
                       void* workspace_dev, size_t workspace_bytes,
                       EncodedImage& out, std::string& err) {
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
    cudaEvent_t ev = nullptr;
    try {
        void* sp = nullptr;
        if (cudaHostAlloc(&sp, stage_bytes, cudaHostAllocDefault) == cudaSuccess) {
            stage = reinterpret_cast<uint8_t*>(sp);
            pinned = true;
        } else {
            (void)cudaGetLastError();
            stage = static_cast<uint8_t*>(std::malloc(stage_bytes));
            if (!stage) throw std::runtime_error("vision staging allocation failed");
        }
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "vision event create");

        // ---- static small tensors and merger weights ----
        float* pos_host = reinterpret_cast<float*>(stage);
        read_bf16_f32(W, "model.visual.pos_embed.weight", (size_t)2304 * VH, pos_host);
        ck(cudaMemcpyAsync(ws + l.off_pos, pos_host, (size_t)2304 * VH * 4, cudaMemcpyHostToDevice, 0),
           "vision pos upload");
        ck(cudaStreamSynchronize(0), "vision pos sync");
        read_raw(W, "model.visual.patch_embed.proj.weight", (size_t)VH * 1536 * 2, stage);
        ck(cudaMemcpyAsync(ws + l.off_patch_w, stage, (size_t)VH * 1536 * 2, cudaMemcpyHostToDevice, 0),
           "vision patch weight upload");
        ck(cudaStreamSynchronize(0), "vision patch weight sync");
        float* sb = reinterpret_cast<float*>(stage);
        read_bf16_f32(W, "model.visual.patch_embed.proj.bias", VH, sb);
        ck(cudaMemcpyAsync(ws + l.off_patch_b, sb, (size_t)VH * 4, cudaMemcpyHostToDevice, 0),
           "vision patch bias upload");
        ck(cudaStreamSynchronize(0), "vision patch bias sync");
        read_bf16_f32(W, "model.visual.merger.norm.weight", VH, sb);
        ck(cudaMemcpyAsync(ws + l.off_mnorm_w, sb, (size_t)VH * 4, cudaMemcpyHostToDevice, 0),
           "vision merger norm w upload");
        ck(cudaStreamSynchronize(0), "vision merger norm w sync");
        read_bf16_f32(W, "model.visual.merger.norm.bias", VH, sb);
        ck(cudaMemcpyAsync(ws + l.off_mnorm_b, sb, (size_t)VH * 4, cudaMemcpyHostToDevice, 0),
           "vision merger norm b upload");
        ck(cudaStreamSynchronize(0), "vision merger norm b sync");
        read_bf16_f32(W, "model.visual.merger.linear_fc1.bias", 4 * VH, sb);
        ck(cudaMemcpyAsync(ws + l.off_mm1_b, sb, (size_t)4 * VH * 4, cudaMemcpyHostToDevice, 0),
           "vision merger bias1 upload");
        ck(cudaStreamSynchronize(0), "vision merger bias1 sync");
        read_bf16_f32(W, "model.visual.merger.linear_fc2.bias", VPROJ, sb);
        ck(cudaMemcpyAsync(ws + l.off_mm2_b, sb, (size_t)VPROJ * 4, cudaMemcpyHostToDevice, 0),
           "vision merger bias2 upload");
        ck(cudaStreamSynchronize(0), "vision merger bias2 sync");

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

        bf16_gemm_tc(reinterpret_cast<const uint16_t*>(ws + l.off_patches),
                     reinterpret_cast<const uint16_t*>(ws + l.off_patch_w), x, n, VH, 1536, 0);
        embed_finish_k<<<n, 128, 0, 0>>>(x, reinterpret_cast<const float*>(ws + l.off_patch_b),
                                         reinterpret_cast<const float*>(ws + l.off_pos), gx, gy);
        ck(cudaGetLastError(), "vision embed_finish");
        const int rthreads = 256;
        rope_table_k<<<(n + rthreads - 1) / rthreads, rthreads, 0, 0>>>(rope, n, gx);
        ck(cudaGetLastError(), "vision rope table");

        // ---- 27 transformer blocks ----
        uint8_t* layer_dev = ws + l.off_layer;
        fill_layer_stage(W, 0, stage, lo);
        ck(cudaMemcpyAsync(layer_dev, stage, lo.bytes, cudaMemcpyHostToDevice, 0), "vision layer 0 upload");
        ck(cudaEventRecord(ev, 0), "vision layer 0 event");
        ck(cudaEventSynchronize(ev), "vision layer 0 wait");
        const float eps = 1e-6f;
        const float scale_log2 = (1.0f / sqrtf((float)VD)) * 1.4426950408889634f;
        for (int lyr = 0; lyr < VDEPTH; ++lyr) {
            const uint8_t* lw = layer_dev;
            auto lf = [&](size_t off) { return reinterpret_cast<const float*>(lw + off); };
            const uint16_t* wqkv = reinterpret_cast<const uint16_t*>(lw + lo.qkv_w);
            const uint16_t* wproj = reinterpret_cast<const uint16_t*>(lw + lo.proj_w);
            const uint16_t* wfc1 = reinterpret_cast<const uint16_t*>(lw + lo.fc1_w);
            const uint16_t* wfc2 = reinterpret_cast<const uint16_t*>(lw + lo.fc2_w);
            layernorm_k<<<(n + 3) / 4, 128, 0, 0>>>(x, lf(lo.ln1w), lf(lo.ln1b), act, n, VH, eps);
            ck(cudaGetLastError(), "vision ln1");
            bf16_gemm_tc(act, wqkv, g, n, 3 * VH, VH, 0);
            qkv_epilogue_k<<<n, 128, 0, 0>>>(g, lf(lo.bqkv), rope, qh, kh, vh, n);
            ck(cudaGetLastError(), "vision qkv epi");
            attention_k<VD, VDP><<<dim3((n + 63) / 64, VHEAD, 1), 128, 0, 0>>>(qh, kh, vh, act, n, 0, n, scale_log2);
            ck(cudaGetLastError(), "vision attention");
            bf16_gemm_tc(act, wproj, g, n, VH, VH, 0);
            bias_residual_k<<<(int)(((size_t)n * VH + 255) / 256), 256, 0, 0>>>(x, g, lf(lo.bo), (size_t)n * VH, VH);
            layernorm_k<<<(n + 3) / 4, 128, 0, 0>>>(x, lf(lo.ln2w), lf(lo.ln2b), act, n, VH, eps);
            bf16_gemm_tc(act, wfc1, g, n, VF, VH, 0);
            bias_gelu_k<<<(int)(((size_t)n * VF + 255) / 256), 256, 0, 0>>>(g, lf(lo.bup), act, (size_t)n * VF, VF);
            bf16_gemm_tc(act, wfc2, g, n, VH, VF, 0);
            bias_residual_k<<<(int)(((size_t)n * VH + 255) / 256), 256, 0, 0>>>(x, g, lf(lo.bdown), (size_t)n * VH, VH);
            ck(cudaGetLastError(), "vision layer");
            if (lyr + 1 < VDEPTH) {
                fill_layer_stage(W, lyr + 1, stage, lo);
                ck(cudaMemcpyAsync(layer_dev, stage, lo.bytes, cudaMemcpyHostToDevice, 0),
                   "vision layer upload");
                ck(cudaEventRecord(ev, 0), "vision layer event");
                ck(cudaEventSynchronize(ev), "vision layer wait");
            }
        }
        ck(cudaStreamSynchronize(0), "vision layers sync");

        // ---- merger ----
        const size_t mm1_bytes = (size_t)4 * VH * 4 * VH * 2;
        const size_t mm2_bytes = (size_t)VPROJ * 4 * VH * 2;
        read_raw(W, "model.visual.merger.linear_fc1.weight", mm1_bytes, stage);
        ck(cudaMemcpyAsync(ws + l.off_mm1_w, stage, mm1_bytes, cudaMemcpyHostToDevice, 0),
           "vision mm1 upload");
        ck(cudaStreamSynchronize(0), "vision mm1 sync");
        read_raw(W, "model.visual.merger.linear_fc2.weight", mm2_bytes, stage);
        ck(cudaMemcpyAsync(ws + l.off_mm2_w, stage, mm2_bytes, cudaMemcpyHostToDevice, 0),
           "vision mm2 upload");
        ck(cudaStreamSynchronize(0), "vision mm2 sync");
        layernorm_k<<<(n + 3) / 4, 128, 0, 0>>>(x, reinterpret_cast<const float*>(ws + l.off_mnorm_w),
                                               reinterpret_cast<const float*>(ws + l.off_mnorm_b), act, n, VH, eps);
        bf16_gemm_tc(act, reinterpret_cast<const uint16_t*>(ws + l.off_mm1_w), g, m, 4 * VH,
                     4 * VH, 0);
        bias_gelu_k<<<(int)(((size_t)m * 4 * VH + 255) / 256), 256, 0, 0>>>(
            g, reinterpret_cast<const float*>(ws + l.off_mm1_b), act, (size_t)m * 4 * VH, 4 * VH);
        bf16_gemm_tc(act, reinterpret_cast<const uint16_t*>(ws + l.off_mm2_w), g, m, VPROJ,
                     4 * VH, 0);
        bias_copy_k<<<(int)(((size_t)m * VPROJ + 255) / 256), 256, 0, 0>>>(
            g, reinterpret_cast<const float*>(ws + l.off_mm2_b), d_out, (size_t)m * VPROJ, VPROJ);
        ck(cudaGetLastError(), "vision merger");
        const size_t out_elems = (size_t)m * VPROJ;
        out.embeddings.resize(out_elems);
        ck(cudaMemcpyAsync(out.embeddings.data(), d_out, out_elems * 4, cudaMemcpyDeviceToHost, 0),
           "vision result copy");
        ck(cudaStreamSynchronize(0), "vision result sync");

        if (pinned) cudaFreeHost(stage);
        else free(stage);
        if (ev) cudaEventDestroy(ev);
        out.rows = m;
        out.gx = l.gx_patches / 2;
        out.gy = l.gy_patches / 2;
        return true;
    } catch (const std::exception& e) {
        if (ev) { (void)cudaStreamSynchronize(0); cudaEventDestroy(ev); }
        if (stage) { if (pinned) cudaFreeHost(stage); else free(stage); }
        err = e.what();
        return false;
    }
}

}  // namespace xxq::vision
