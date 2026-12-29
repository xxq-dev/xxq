// Shared GGML block-codec device helpers (exact ggml dequant formulas, FP32 bit-exact with CPU).
// Included by ggml_gemv.cu (fused GEMV + dequant) and ggml_prefill.cu (fused quantized GEMM).
#pragma once
#include <cstdint>
#include <cuda_fp16.h>

#include "../ggml/ggml_quant.hpp"

namespace xxq::cuda::dev {
using namespace ::xxq::ggml;

// ------------------------------------------------------------------ private device tables
// Pull the codebooks/sign tables into this translation unit as device global read-only data.
// (Divergent per-lane lookups use global/read-only cache; __constant__ would serialize them.)
#define constexpr __device__ const
#include "../ggml/ggml_quant_tables.inc"
#undef constexpr

// ------------------------------------------------------------------ scalar bit helpers
__device__ __forceinline__ float f32_from_bits(uint32_t u) { return __uint_as_float(u); }
__device__ __forceinline__ uint32_t f32_to_bits(float f) { return __float_as_uint(f); }

__device__ __forceinline__ uint8_t ld_u8(const uint8_t* p) { return __ldg(p); }

// 2-byte / 8-byte loads require natural alignment; hosts validate pointer alignment per type.
__device__ __forceinline__ uint16_t ld_u16(const uint8_t* p) {
    return __ldg(reinterpret_cast<const uint16_t*>(p));
}
__device__ __forceinline__ uint32_t ld_u32(const uint8_t* p) {
    return __ldg(reinterpret_cast<const uint32_t*>(p));
}
__device__ __forceinline__ uint2 ld_u64(const uint8_t* p) {
    return __ldg(reinterpret_cast<const uint2*>(p));
}

// Table loads through the read-only cache.
__device__ __forceinline__ uint8_t tbl_u8(const uint8_t* p) { return __ldg(p); }
__device__ __forceinline__ int8_t tbl_i8(const int8_t* p) { return __ldg(p); }
__device__ __forceinline__ uint32_t tbl_u32(const uint32_t* p) { return __ldg(p); }
__device__ __forceinline__ uint64_t tbl_u64(const uint64_t* p) {
    return static_cast<uint64_t>(
        __ldg(reinterpret_cast<const unsigned long long*>(p)));
}

// Exact port of ggml_compute_fp16_to_fp32 as used by src/ggml/ggml_quant.cpp (NaN payloads).
__device__ __forceinline__ float fp16_to_f32_exact(uint16_t h) {
    const uint32_t w = static_cast<uint32_t>(h) << 16;
    const uint32_t sign = w & 0x80000000u;
    const uint32_t two_w = w + w;
    const uint32_t exp_offset = 0xE0u << 23;
    const float exp_scale = 0x1.0p-112f;
    const float normalized_value =
        __fmul_rn(f32_from_bits((two_w >> 4) + exp_offset), exp_scale);
    const uint32_t magic_mask = 126u << 23;
    const float magic_bias = 0.5f;
    const float denormalized_value =
        __fsub_rn(f32_from_bits((two_w >> 17) | magic_mask), magic_bias);
    const uint32_t denormalized_cutoff = 1u << 27;
    const uint32_t result =
        sign | (two_w < denormalized_cutoff ? f32_to_bits(denormalized_value)
                                            : f32_to_bits(normalized_value));
    return f32_from_bits(result);
}

// Hardware half->float matches the ggml bit-trick for all non-NaN patterns (verified over all
// 65536 bit patterns on sm_89); keep the exact path for NaN payloads.
__device__ __forceinline__ float fp16_to_f32(uint16_t h) {
    if ((h & 0x7c00u) == 0x7c00u && (h & 0x3ffu) != 0u) return fp16_to_f32_exact(h);
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ uint16_t f32_to_f16_bits(float f) {
    return __half_as_ushort(__float2half_rn(f));
}

__device__ __forceinline__ bool is_x16_aligned(const float* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

__device__ __forceinline__ void load_x8(const float* xr, bool vec, float (&xv)[8]) {
    if (vec) {
        const float4 a = __ldg(reinterpret_cast<const float4*>(xr));
        const float4 b = __ldg(reinterpret_cast<const float4*>(xr + 4));
        xv[0] = a.x;
        xv[1] = a.y;
        xv[2] = a.z;
        xv[3] = a.w;
        xv[4] = b.x;
        xv[5] = b.y;
        xv[6] = b.z;
        xv[7] = b.w;
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) xv[j] = __ldg(xr + j);
    }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ uint8_t grid_u8(uint64_t grind, int j) {
    return static_cast<uint8_t>(grind >> (8 * j));
}

// IQ sign application: v = db * grid, negated when sign bit j is set (bit-exact with CPU).
__device__ __forceinline__ float iq_value(float db, uint8_t gv, uint8_t signs, int j) {
    const float v = __fmul_rn(db, static_cast<float>(gv));
    return (signs >> j) & 1u ? -v : v;
}

// ------------------------------------------------------------------ scalar codecs
struct ScalarCodecF32 {
    static constexpr int kBytes = 4;
    __device__ static float decode(const uint8_t* p) { return f32_from_bits(ld_u32(p)); }
};

struct ScalarCodecF16 {
    static constexpr int kBytes = 2;
    __device__ static float decode(const uint8_t* p) { return fp16_to_f32(ld_u16(p)); }
};

struct ScalarCodecBF16 {
    static constexpr int kBytes = 2;
    __device__ static float decode(const uint8_t* p) {
        return f32_from_bits(static_cast<uint32_t>(ld_u16(p)) << 16);
    }
};

template <int TYPE>
struct ScalarCodec;
template <>
struct ScalarCodec<kF32> : ScalarCodecF32 {};
template <>
struct ScalarCodec<kF16> : ScalarCodecF16 {};
template <>
struct ScalarCodec<kBF16> : ScalarCodecBF16 {};

// ------------------------------------------------------------------ block codecs
// Every block codec exposes:
//   kBlockElems, kBlockBytes, kPerLane, kContigPerLane
//   decode(p, lane, float (&v)[kPerLane])  -> lane's dequantized values, bit-exact with CPU
//   offset(lane, j)                        -> element index within the block of v[j]
// The same decode() drives both fused GEMV and ggml_dequant_to_f16.

// Q4_K / Q5_K shared 6-bit scale/min unpacking (ggml-quants.c get_scale_min_k4).
__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    // Branchless form of the two ggml get_scale_min_k4 cases (j in 0..7), avoiding warp
    // divergence between lanes whose j is < 4 and lanes whose j is >= 4.
    const int k = j & 3;
    const uint8_t bA = ld_u8(q + k);              // q[j] (j<4) or q[j-4] (j>=4)
    const uint8_t bB = ld_u8(q + 4 + k);          // q[j+4] (j<4) or q[j] (j>=4)
    const uint8_t bC = ld_u8(q + 8 + k);          // q[j+4] (j>=4)
    const bool lo = j < 4;
    d = lo ? static_cast<uint8_t>(bA & 63)
           : static_cast<uint8_t>((bC & 0xF) | ((bA >> 6) << 4));
    m = lo ? static_cast<uint8_t>(bB & 63)
           : static_cast<uint8_t>((bC >> 4) | ((bB >> 6) << 4));
}

struct CodecQ8_0 {
    static constexpr int kBlockElems = 32;
    static constexpr int kBlockBytes = 34;
    static constexpr int kPerLane = 1;
    static constexpr bool kContigPerLane = false;
    __device__ static void decode(const uint8_t* p, int lane, float (&v)[1]) {
        const float d = fp16_to_f32(ld_u16(p));
        const float q = static_cast<float>(static_cast<int8_t>(ld_u8(p + 2 + lane)));
        v[0] = __fmul_rn(q, d);
    }
};

struct CodecQ4_K {
    static constexpr int kBlockElems = 256;
    static constexpr int kBlockBytes = 144;
    static constexpr int kPerLane = 8;
    static constexpr bool kContigPerLane = true;
    __device__ static int offset(int lane, int j) {
        const int g = lane >> 3;
        const int sub = lane & 7;
        const int base = (g << 6) + ((sub & 4) ? 32 : 0) + ((sub & 3) << 3);
        return base + j;
    }
    __device__ static void decode(const uint8_t* p, int lane, float (&v)[8]) {
        const uint32_t dm = ld_u32(p);
        const float d = fp16_to_f32(static_cast<uint16_t>(dm & 0xffffu));
        const float dmin = fp16_to_f32(static_cast<uint16_t>(dm >> 16));
        const int g = lane >> 3;
        const int sub = lane & 7;
        const int half = (sub >> 2) & 1;
        const int k = sub & 3;
        uint8_t sc = 0, m = 0;
        get_scale_min_k4(2 * g + half, p + 4, sc, m);
        const float d1 = __fmul_rn(d, static_cast<float>(sc));
        const float m1 = __fmul_rn(dmin, static_cast<float>(m));
        const uint2 q8 = ld_u64(p + 16 + 32 * g + 8 * k);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t word = (j < 4) ? q8.x : q8.y;
            const uint32_t byte = (word >> (8 * (j & 3))) & 0xffu;
            const uint32_t nib = half ? (byte >> 4) : (byte & 0xfu);
            v[j] = __fsub_rn(__fmul_rn(d1, static_cast<float>(nib)), m1);
        }
    }
};

struct CodecQ5_K {
    static constexpr int kBlockElems = 256;
    static constexpr int kBlockBytes = 176;
    static constexpr int kPerLane = 8;
    static constexpr bool kContigPerLane = true;
    __device__ static int offset(int lane, int j) {
        const int g = lane >> 3;
        const int sub = lane & 7;
        const int base = (g << 6) + ((sub & 4) ? 32 : 0) + ((sub & 3) << 3);
        return base + j;
    }
    __device__ static void decode(const uint8_t* p, int lane, float (&v)[8]) {
        const uint32_t dm = ld_u32(p);
        const float d = fp16_to_f32(static_cast<uint16_t>(dm & 0xffffu));
        const float dmin = fp16_to_f32(static_cast<uint16_t>(dm >> 16));
        const int g = lane >> 3;
        const int sub = lane & 7;
        const int half = (sub >> 2) & 1;
        const int k = sub & 3;
        uint8_t sc = 0, m = 0;
        get_scale_min_k4(2 * g + half, p + 4, sc, m);
        const float d1 = __fmul_rn(d, static_cast<float>(sc));
        const float m1 = __fmul_rn(dmin, static_cast<float>(m));
        const uint2 ql = ld_u64(p + 48 + 32 * g + 8 * k);
        const uint2 qh = ld_u64(p + 16 + 8 * k);
        const uint32_t mask = 1u << (2 * g + half);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t lword = (j < 4) ? ql.x : ql.y;
            const uint32_t hword = (j < 4) ? qh.x : qh.y;
            const uint32_t lb = (lword >> (8 * (j & 3))) & 0xffu;
            const uint32_t hb = (hword >> (8 * (j & 3))) & 0xffu;
            uint32_t nib = half ? (lb >> 4) : (lb & 0xfu);
            if (hb & mask) nib += 16u;
            v[j] = __fsub_rn(__fmul_rn(d1, static_cast<float>(nib)), m1);
        }
    }
};

struct CodecQ6_K {
    static constexpr int kBlockElems = 256;
    static constexpr int kBlockBytes = 210;
    static constexpr int kPerLane = 8;
    static constexpr bool kContigPerLane = false;
    __device__ static int offset(int lane, int j) {
        return (j >> 2) * 128 + lane + (j & 3) * 32;
    }
    __device__ static float scaled(float d, uint8_t sbyte, int q) {
        // CPU: d * static_cast<int8_t>(scales[...]) * q, left-to-right.
        const float s = static_cast<float>(static_cast<int8_t>(sbyte));
        return __fmul_rn(__fmul_rn(d, s), static_cast<float>(q));
    }
    __device__ static void decode(const uint8_t* p, int lane, float (&v)[8]) {
        const float d = fp16_to_f32(ld_u16(p + 208));
        const int is = lane >> 4;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql = p + 64 * n;
            const uint8_t* qh = p + 128 + 32 * n;
            const uint8_t* sc = p + 192 + 8 * n;
            const uint8_t ql0 = ld_u8(ql + lane);
            const uint8_t ql1 = ld_u8(ql + lane + 32);
            const uint8_t qhb = ld_u8(qh + lane);
            const int q1 = ((ql0 & 0xF) | (((qhb >> 0) & 3) << 4)) - 32;
            const int q2 = ((ql1 & 0xF) | (((qhb >> 2) & 3) << 4)) - 32;
            const int q3 = ((ql0 >> 4) | (((qhb >> 4) & 3) << 4)) - 32;
            const int q4 = ((ql1 >> 4) | (((qhb >> 6) & 3) << 4)) - 32;
            v[4 * n + 0] = scaled(d, ld_u8(sc + is + 0), q1);
            v[4 * n + 1] = scaled(d, ld_u8(sc + is + 2), q2);
            v[4 * n + 2] = scaled(d, ld_u8(sc + is + 4), q3);
            v[4 * n + 3] = scaled(d, ld_u8(sc + is + 6), q4);
        }
    }
};

struct CodecIQ2_XXS {
    static constexpr int kBlockElems = 256;
    static constexpr int kBlockBytes = 66;
    static constexpr int kPerLane = 8;
    static constexpr bool kContigPerLane = true;
    __device__ static int offset(int lane, int j) { return 8 * lane + j; }
    __device__ static void decode(const uint8_t* p, int lane, float (&v)[8]) {
        const int ib32 = lane >> 2;
        const int l = lane & 3;
        const float d = fp16_to_f32(ld_u16(p));
        const uint8_t* aux8 = p + 2 + 8 * ib32;
        const uint32_t lo = ld_u16(aux8 + 4);
        const uint32_t hi = ld_u16(aux8 + 6);
        const uint32_t aux32 = lo | (hi << 16);
        const float db = __fmul_rn(
            __fmul_rn(d, __fadd_rn(0.5f, static_cast<float>(aux32 >> 28))), 0.25f);
        const uint8_t idx = ld_u8(aux8 + l);
        const uint64_t grind = tbl_u64(&kIq2xxsGrid[idx]);
        const uint8_t signs = tbl_u8(&kSignsIq2xs[(aux32 >> (7 * l)) & 127u]);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = iq_value(db, grid_u8(grind, j), signs, j);
        }
    }
};

struct CodecIQ2_XS {
    static constexpr int kBlockElems = 256;
    static constexpr int kBlockBytes = 74;
    static constexpr int kPerLane = 8;
    static constexpr bool kContigPerLane = true;
    __device__ static int offset(int lane, int j) { return 8 * lane + j; }
    __device__ static void decode(const uint8_t* p, int lane, float (&v)[8]) {
        const int ib32 = lane >> 2;
        const int l = lane & 3;
        const float d = fp16_to_f32(ld_u16(p));
        const uint16_t q = ld_u16(p + 2 + 2 * lane);
        const uint64_t grind = tbl_u64(&kIq2xsGrid[q & 511u]);
        const uint8_t signs = tbl_u8(&kSignsIq2xs[q >> 9]);
        const uint8_t scb = ld_u8(p + 66 + ib32);
        const uint32_t nib = (l >= 2) ? (scb >> 4) : (scb & 0xfu);
        const float db = __fmul_rn(
            __fmul_rn(d, __fadd_rn(0.5f, static_cast<float>(nib))), 0.25f);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = iq_value(db, grid_u8(grind, j), signs, j);
        }
    }
};

struct CodecIQ2_S {
    static constexpr int kBlockElems = 256;
    static constexpr int kBlockBytes = 82;
    static constexpr int kPerLane = 8;
    static constexpr bool kContigPerLane = true;
    __device__ static int offset(int lane, int j) { return 8 * lane + j; }
    __device__ static void decode(const uint8_t* p, int lane, float (&v)[8]) {
        const int ib32 = lane >> 2;
        const int l = lane & 3;
        const float d = fp16_to_f32(ld_u16(p));
        const uint8_t qsb = ld_u8(p + 2 + lane);
        const uint8_t qhb = ld_u8(p + 66 + ib32);
        const uint32_t idx =
            static_cast<uint32_t>(qsb) | ((static_cast<uint32_t>(qhb) << (8 - 2 * l)) & 0x300u);
        const uint64_t grind = tbl_u64(&kIq2sGrid[idx]);
        const uint8_t sg = ld_u8(p + 34 + lane);
        const uint8_t scb = ld_u8(p + 74 + ib32);
        const uint32_t nib = (l >= 2) ? (scb >> 4) : (scb & 0xfu);
        const float db = __fmul_rn(
            __fmul_rn(d, __fadd_rn(0.5f, static_cast<float>(nib))), 0.25f);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = iq_value(db, grid_u8(grind, j), sg, j);
        }
    }
};

struct CodecIQ3_XXS {
    static constexpr int kBlockElems = 256;
    static constexpr int kBlockBytes = 98;
    static constexpr int kPerLane = 8;
    static constexpr bool kContigPerLane = true;
    __device__ static int offset(int lane, int j) { return 8 * lane + j; }
    __device__ static void decode(const uint8_t* p, int lane, float (&v)[8]) {
        const int ib32 = lane >> 2;
        const int l = lane & 3;
        const float d = fp16_to_f32(ld_u16(p));
        const uint32_t lo = ld_u16(p + 66 + 4 * ib32);
        const uint32_t hi = ld_u16(p + 68 + 4 * ib32);
        const uint32_t aux32 = lo | (hi << 16);
        const float db = __fmul_rn(
            __fmul_rn(d, __fadd_rn(0.5f, static_cast<float>(aux32 >> 28))), 0.5f);
        const uint8_t signs = tbl_u8(&kSignsIq2xs[(aux32 >> (7 * l)) & 127u]);
        const uint16_t gg = ld_u16(p + 2 + 2 * lane);
        const uint32_t g1 = tbl_u32(&kIq3xxsGrid[static_cast<uint8_t>(gg & 0xffu)]);
        const uint32_t g2 = tbl_u32(&kIq3xxsGrid[static_cast<uint8_t>(gg >> 8)]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = iq_value(db, static_cast<uint8_t>(g1 >> (8 * j)), signs, j);
            v[j + 4] = iq_value(db, static_cast<uint8_t>(g2 >> (8 * j)), signs, j + 4);
        }
    }
};

struct CodecIQ3_S {
    static constexpr int kBlockElems = 256;
    static constexpr int kBlockBytes = 110;
    static constexpr int kPerLane = 8;
    static constexpr bool kContigPerLane = true;
    __device__ static int offset(int lane, int j) { return 8 * lane + j; }
    __device__ static void decode(const uint8_t* p, int lane, float (&v)[8]) {
        const int pair = lane >> 3;
        const int half = (lane >> 2) & 1;
        const int l = lane & 3;
        const float d = fp16_to_f32(ld_u16(p));
        const uint8_t scb = ld_u8(p + 106 + pair);
        const int snib = half ? (scb >> 4) : (scb & 0xf);
        const float db = __fmul_rn(d, static_cast<float>(1 + 2 * snib));
        const uint8_t qhv = ld_u8(p + 66 + (lane >> 2));
        const uint16_t gg = ld_u16(p + 2 + 2 * lane);
        const uint32_t idx1 =
            static_cast<uint32_t>(gg & 0xffu) |
            ((static_cast<uint32_t>(qhv) << (8 - 2 * l)) & 256u);
        const uint32_t idx2 =
            static_cast<uint32_t>(gg >> 8) |
            ((static_cast<uint32_t>(qhv) << (7 - 2 * l)) & 256u);
        const uint32_t g1 = tbl_u32(&kIq3sGrid[idx1]);
        const uint32_t g2 = tbl_u32(&kIq3sGrid[idx2]);
        const uint8_t sg = ld_u8(p + 74 + lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = iq_value(db, static_cast<uint8_t>(g1 >> (8 * j)), sg, j);
            v[j + 4] = iq_value(db, static_cast<uint8_t>(g2 >> (8 * j)), sg, j + 4);
        }
    }
};

struct CodecIQ1_M {
    static constexpr int kBlockElems = 256;
    static constexpr int kBlockBytes = 56;
    static constexpr int kPerLane = 8;
    static constexpr bool kContigPerLane = true;
    __device__ static int offset(int lane, int j) { return 8 * lane + j; }
    __device__ static void decode(const uint8_t* p, int lane, float (&v)[8]) {
        const uint16_t sc0 = ld_u16(p + 48);
        const uint16_t sc1 = ld_u16(p + 50);
        const uint16_t sc2 = ld_u16(p + 52);
        const uint16_t sc3 = ld_u16(p + 54);
        const uint16_t scale_bits = static_cast<uint16_t>(
            (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000));
        const float d = fp16_to_f32(scale_bits);
        const int ib = lane >> 2;
        const int l = lane & 3;
        const int sub = ib % 2;
        const int widx = ib / 2;
        const uint16_t sw = (widx == 0) ? sc0 : ((widx == 1) ? sc1 : ((widx == 2) ? sc2 : sc3));
        const int shift = 6 * sub + ((l < 2) ? 0 : 3);
        const int dl_exp = 2 * (static_cast<int>((sw >> shift) & 0x7u)) + 1;
        const float dl = __fmul_rn(d, static_cast<float>(dl_exp));
        const uint8_t qsb = ld_u8(p + lane);
        const uint8_t qhv = ld_u8(p + 32 + (lane >> 1));
        const int ishift = (l & 1) ? 4 : 8;
        const uint16_t idx =
            static_cast<uint16_t>(qsb | ((static_cast<uint32_t>(qhv) << ishift) & 0x700u));
        const uint64_t grind = tbl_u64(&kIq1sGrid[idx]);
        const bool neg = (l & 1) ? ((qhv & 0x80u) != 0) : ((qhv & 0x08u) != 0);
        const float delta = neg ? -0.125f : 0.125f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float g = static_cast<float>(static_cast<int8_t>(grid_u8(grind, j)));
            v[j] = __fmul_rn(dl, __fadd_rn(g, delta));
        }
    }
};

struct CodecIQ4_XS {
    static constexpr int kBlockElems = 256;
    static constexpr int kBlockBytes = 136;
    static constexpr int kPerLane = 8;
    static constexpr bool kContigPerLane = true;
    __device__ static int offset(int lane, int j) { return 8 * lane + j; }
    __device__ static void decode(const uint8_t* p, int lane, float (&v)[8]) {
        const float d = fp16_to_f32(ld_u16(p));
        const uint16_t scales_h = ld_u16(p + 2);
        const int ib = lane >> 2;
        const int sub = lane & 3;
        const uint8_t sl = ld_u8(p + 4 + (ib >> 1));
        const int ls = ((sl >> (4 * (ib & 1))) & 0xf) |
                       ((static_cast<int>(scales_h >> (2 * ib)) & 3) << 4);
        const float dl = __fmul_rn(d, static_cast<float>(ls - 32));
        const uint8_t* qs = p + 8 + 16 * ib + ((sub & 1) << 3);
        const bool high = sub >= 2;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t qb = ld_u8(qs + j);
            const int nib = high ? (qb >> 4) : (qb & 0xf);
            const int8_t nl = tbl_i8(&kValuesIq4nl[nib]);
            v[j] = __fmul_rn(dl, static_cast<float>(nl));
        }
    }
};

// Map GGML type ids to codecs.
template <int TYPE>
struct BlockCodec;
template <>
struct BlockCodec<kQ8_0> : CodecQ8_0 {};
template <>
struct BlockCodec<kQ4_K> : CodecQ4_K {};
template <>
struct BlockCodec<kQ5_K> : CodecQ5_K {};
template <>
struct BlockCodec<kQ6_K> : CodecQ6_K {};
template <>
struct BlockCodec<kIQ2_XXS> : CodecIQ2_XXS {};
template <>
struct BlockCodec<kIQ2_XS> : CodecIQ2_XS {};
template <>
struct BlockCodec<kIQ2_S> : CodecIQ2_S {};
template <>
struct BlockCodec<kIQ3_XXS> : CodecIQ3_XXS {};
template <>
struct BlockCodec<kIQ3_S> : CodecIQ3_S {};
template <>
struct BlockCodec<kIQ1_M> : CodecIQ1_M {};
template <>
struct BlockCodec<kIQ4_XS> : CodecIQ4_XS {};


}  // namespace xxq::cuda::dev
