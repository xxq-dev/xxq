// GGML-quantized GEMV / dequant CUDA kernels (exact ggml dequant semantics, fp32 accumulation).
//
// Dequant formulas are ports of src/ggml/ggml_quant.cpp (itself ggml-quants.c). Every float
// operation in dequantization uses __fmul_rn/__fadd_rn/__fsub_rn in the same order as the CPU
// reference so device-dequantized fp32 bit patterns match ggml-quants.c exactly (no FMA fusion).
//
// Kernel layout (decode + dot fused, weights decoded inline and never materialized):
//   * One warp per output row for single-row GEMV.
//   * Block-256 types: each of the 32 lanes owns 8 elements of every 256-element block, chosen to
//     match the packed block layout (vectorized 8-byte weight loads for Q4_K/Q5_K, contiguous
//     8-element chunks with one grid lookup for IQ types, coalesced loads for Q6_K).
//   * Q8_0: each lane owns one element of every 32-element block.
//   * Scalar F32/F16/BF16: each lane owns every 32nd element.
//   * Multi-row: M input rows share one weight decode pass; per-row FMA order is identical to
//     M=1, so results are bit-identical to single-row gemv.
#include "ggml_gemv.hpp"

#include "../ggml/ggml_quant.hpp"

#include <cuda_fp16.h>
#include <stdexcept>
#include <string>

namespace xxq::cuda {
namespace {

using namespace xxq::ggml;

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

constexpr bool is_block_type(int type) {
    return type == kQ8_0 || type == kQ4_K || type == kQ5_K || type == kQ6_K || type == kIQ2_XXS ||
           type == kIQ2_XS || type == kIQ2_S || type == kIQ3_XXS || type == kIQ3_S ||
           type == kIQ1_M || type == kIQ4_XS;
}

template <int TYPE>
constexpr bool is_block_type_v = is_block_type(TYPE);

// ------------------------------------------------------------------ GEMV kernels
// Block-type GEMV: one warp per output row (two warps per 64-thread block). Each lane owns
// kPerLane elements of every block; the warp accumulates its lane partial sums over blocks in
// increasing order, then reduces with the fixed warp_sum shuffle tree. Multi-row kernels use
// the same per-row loop order with M independent accumulators and share each weight decode
// across the M input rows.
template <int TYPE, int M, bool FULL>
__global__ void gemv_block_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                  float* __restrict__ y, int m, int n_in, int n_out,
                                  int64_t row_bytes) {
    (void)m;
    constexpr int kBE = BlockCodec<TYPE>::kBlockElems;
    constexpr int kBB = BlockCodec<TYPE>::kBlockBytes;
    constexpr int kPL = BlockCodec<TYPE>::kPerLane;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int out = blockIdx.x * (blockDim.x >> 5) + warp;
    if (out >= n_out) return;

    const uint8_t* row = w + static_cast<size_t>(out) * static_cast<size_t>(row_bytes);
    const int n_blocks = n_in / kBE;
    float acc[M];
#pragma unroll
    for (int r = 0; r < M; ++r) acc[r] = 0.0f;

#pragma unroll 4
    for (int b = 0; b < n_blocks; ++b) {
        float v[kPL];
        BlockCodec<TYPE>::decode(row + static_cast<size_t>(b) * kBB, lane, v);
        const int block_elem = b * kBE;
        if constexpr (BlockCodec<TYPE>::kContigPerLane && kPL == 8) {
            const bool vec = is_x16_aligned(x);
            const float* xb =
                x + static_cast<size_t>(block_elem) + BlockCodec<TYPE>::offset(lane, 0);
            if constexpr (FULL) {
#pragma unroll
                for (int r = 0; r < M; ++r) {
                    float xv[8];
                    load_x8(xb + static_cast<size_t>(r) * n_in, vec, xv);
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[r] = __fmaf_rn(v[j], xv[j], acc[r]);
                }
            } else {
#pragma unroll
                for (int r = 0; r < M; ++r) {
                    if (r < m) {
                        float xv[8];
                        load_x8(xb + static_cast<size_t>(r) * n_in, vec, xv);
#pragma unroll
                        for (int j = 0; j < 8; ++j) acc[r] = __fmaf_rn(v[j], xv[j], acc[r]);
                    }
                }
            }
        } else if constexpr (kPL == 1) {
            const int idx = block_elem + lane;
            if constexpr (FULL) {
#pragma unroll
                for (int r = 0; r < M; ++r) {
                    acc[r] = __fmaf_rn(v[0], __ldg(x + static_cast<size_t>(r) * n_in + idx),
                                       acc[r]);
                }
            } else {
#pragma unroll
                for (int r = 0; r < M; ++r) {
                    if (r < m) {
                        acc[r] = __fmaf_rn(v[0], __ldg(x + static_cast<size_t>(r) * n_in + idx),
                                           acc[r]);
                    }
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < kPL; ++j) {
                const int idx = block_elem + BlockCodec<TYPE>::offset(lane, j);
                if constexpr (FULL) {
#pragma unroll
                    for (int r = 0; r < M; ++r) {
                        acc[r] = __fmaf_rn(v[j], __ldg(x + static_cast<size_t>(r) * n_in + idx),
                                           acc[r]);
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < M; ++r) {
                        if (r < m) {
                            acc[r] =
                                __fmaf_rn(v[j], __ldg(x + static_cast<size_t>(r) * n_in + idx),
                                          acc[r]);
                        }
                    }
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < M; ++r) {
        if constexpr (FULL) {
            const float s = warp_sum(acc[r]);
            if (lane == 0) y[static_cast<size_t>(r) * n_out + out] = s;
        } else {
            if (r < m) {
                const float s = warp_sum(acc[r]);
                if (lane == 0) y[static_cast<size_t>(r) * n_out + out] = s;
            }
        }
    }
}

template <int TYPE, int M, bool FULL>
__global__ void gemv_scalar_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                   float* __restrict__ y, int m, int n_in, int n_out,
                                   int64_t row_bytes) {
    (void)m;
    constexpr int kBytes = ScalarCodec<TYPE>::kBytes;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int out = blockIdx.x * (blockDim.x >> 5) + warp;
    if (out >= n_out) return;

    const uint8_t* row = w + static_cast<size_t>(out) * static_cast<size_t>(row_bytes);
    float acc[M];
#pragma unroll
    for (int r = 0; r < M; ++r) acc[r] = 0.0f;

    for (int idx = lane; idx < n_in; idx += 32) {
        const float v = ScalarCodec<TYPE>::decode(row + static_cast<size_t>(idx) * kBytes);
        if constexpr (FULL) {
#pragma unroll
            for (int r = 0; r < M; ++r) {
                acc[r] = __fmaf_rn(v, __ldg(x + static_cast<size_t>(r) * n_in + idx), acc[r]);
            }
        } else {
#pragma unroll
            for (int r = 0; r < M; ++r) {
                if (r < m) {
                    acc[r] = __fmaf_rn(v, __ldg(x + static_cast<size_t>(r) * n_in + idx), acc[r]);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < M; ++r) {
        if constexpr (FULL) {
            const float s = warp_sum(acc[r]);
            if (lane == 0) y[static_cast<size_t>(r) * n_out + out] = s;
        } else {
            if (r < m) {
                const float s = warp_sum(acc[r]);
                if (lane == 0) y[static_cast<size_t>(r) * n_out + out] = s;
            }
        }
    }
}

template <int TYPE, int M, bool FULL>
inline cudaError_t launch_gemv_kernel(const uint8_t* w, const float* x, float* y, int m,
                                      int n_in, int n_out, int64_t row_bytes, cudaStream_t s) {
    if constexpr (is_block_type_v<TYPE>) {
        constexpr int kThreads = 64;
        constexpr int kWarps = kThreads / 32;
        const int grid = (n_out + kWarps - 1) / kWarps;
        gemv_block_kernel<TYPE, M, FULL>
            <<<grid, kThreads, 0, s>>>(w, x, y, m, n_in, n_out, row_bytes);
    } else {
        constexpr int kThreads = 64;
        constexpr int kWarps = kThreads / 32;
        const int grid = (n_out + kWarps - 1) / kWarps;
        gemv_scalar_kernel<TYPE, M, FULL>
            <<<grid, kThreads, 0, s>>>(w, x, y, m, n_in, n_out, row_bytes);
    }
    return cudaGetLastError();
}

template <int TYPE>
inline bool launch_rows_typed(const uint8_t* w, const float* x, float* y, int m, int n_in,
                              int n_out, int64_t row_bytes, cudaStream_t s) {
    for (int r0 = 0; r0 < m; r0 += 8) {
        const int mc = (m - r0 < 8) ? (m - r0) : 8;
        const float* xc = x + static_cast<size_t>(r0) * static_cast<size_t>(n_in);
        float* yc = y + static_cast<size_t>(r0) * static_cast<size_t>(n_out);
        cudaError_t err = cudaSuccess;
        switch (mc) {
            case 1:
                err = launch_gemv_kernel<TYPE, 1, true>(w, xc, yc, 1, n_in, n_out, row_bytes, s);
                break;
            case 2:
                err = launch_gemv_kernel<TYPE, 2, true>(w, xc, yc, 2, n_in, n_out, row_bytes, s);
                break;
            case 3:
                err = launch_gemv_kernel<TYPE, 4, false>(w, xc, yc, 3, n_in, n_out, row_bytes, s);
                break;
            case 4:
                err = launch_gemv_kernel<TYPE, 4, true>(w, xc, yc, 4, n_in, n_out, row_bytes, s);
                break;
            case 5:
            case 6:
            case 7:
                err =
                    launch_gemv_kernel<TYPE, 8, false>(w, xc, yc, mc, n_in, n_out, row_bytes, s);
                break;
            case 8:
                err = launch_gemv_kernel<TYPE, 8, true>(w, xc, yc, 8, n_in, n_out, row_bytes, s);
                break;
            default:
                return false;
        }
        if (err != cudaSuccess) return false;
    }
    return true;
}

// ------------------------------------------------------------------ grouped MoE decode
// One warp computes one output row; block layout matches gemv_block_kernel's per-row partial
// accumulation (increasing block index, fixed element order) and warp_sum tree so results are
// bit-identical to a single-row ggml_gemv call.
template <int TYPE>
__device__ __forceinline__ float dot_row_partial_block(const uint8_t* row, const float* x,
                                                       int n_in, int lane, int64_t row_bytes) {
    (void)row_bytes;
    constexpr int kBE = BlockCodec<TYPE>::kBlockElems;
    constexpr int kBB = BlockCodec<TYPE>::kBlockBytes;
    constexpr int kPL = BlockCodec<TYPE>::kPerLane;
    const int n_blocks = n_in / kBE;
    float acc = 0.0f;
#pragma unroll 4
    for (int b = 0; b < n_blocks; ++b) {
        float v[kPL];
        BlockCodec<TYPE>::decode(row + static_cast<size_t>(b) * kBB, lane, v);
        const int block_elem = b * kBE;
        if constexpr (BlockCodec<TYPE>::kContigPerLane && kPL == 8) {
            const bool vec = is_x16_aligned(x);
            const float* xb =
                x + static_cast<size_t>(block_elem) + BlockCodec<TYPE>::offset(lane, 0);
            float xv[8];
            load_x8(xb, vec, xv);
#pragma unroll
            for (int j = 0; j < 8; ++j) acc = __fmaf_rn(v[j], xv[j], acc);
        } else if constexpr (kPL == 1) {
            const int idx = block_elem + lane;
            acc = __fmaf_rn(v[0], __ldg(x + idx), acc);
        } else {
#pragma unroll
            for (int j = 0; j < kPL; ++j) {
                const int idx = block_elem + BlockCodec<TYPE>::offset(lane, j);
                acc = __fmaf_rn(v[j], __ldg(x + idx), acc);
            }
        }
    }
    return acc;
}

template <int TYPE>
__global__ void moe_gate_up_silu_grouped_kernel(GgmlGroupedGateUp p, int n_expert) {
    const int row = (int)blockIdx.x;
    const int job = (int)blockIdx.y;
    if (job >= n_expert || row >= p.n_out) return;
    constexpr int kBE = BlockCodec<TYPE>::kBlockElems;
    constexpr int kBB = BlockCodec<TYPE>::kBlockBytes;
    const int64_t row_bytes =
        static_cast<int64_t>(p.n_in / kBE) * static_cast<int64_t>(kBB);
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    const uint8_t* wp = static_cast<const uint8_t*>(warp == 0 ? p.gate[job] : p.up[job]);
    const uint8_t* rowp = wp + static_cast<size_t>(row) * static_cast<size_t>(row_bytes);
    const float partial = dot_row_partial_block<TYPE>(rowp, p.x[job], p.n_in, lane, row_bytes);
    const float s = warp_sum(partial);
    __shared__ float sh[2];
    if (lane == 0) sh[warp] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        const float g = sh[0];
        const float u = sh[1];
        p.act[job][row] = (g / (1.0f + expf(-g))) * u;
    }
}

template <int TYPE>
__global__ void moe_down_grouped_kernel(GgmlGroupedDown p, int n_expert) {
    const int job = (int)blockIdx.y;
    if (job >= n_expert) return;
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    const int row = (int)blockIdx.x * 2 + warp;
    if (row >= p.n_out) return;
    constexpr int kBE = BlockCodec<TYPE>::kBlockElems;
    constexpr int kBB = BlockCodec<TYPE>::kBlockBytes;
    const int64_t row_bytes =
        static_cast<int64_t>(p.n_in / kBE) * static_cast<int64_t>(kBB);
    const uint8_t* wp = static_cast<const uint8_t*>(p.down[job]);
    const uint8_t* rowp = wp + static_cast<size_t>(row) * static_cast<size_t>(row_bytes);
    const float partial = dot_row_partial_block<TYPE>(rowp, p.x[job], p.n_in, lane, row_bytes);
    const float s = warp_sum(partial);
    if (lane == 0) p.y[job][row] = s;
}
template <int TYPE>
__global__ void hc_down_inject_kernel(const uint8_t* __restrict__ w_down, int n_down,
                                      const uint8_t* __restrict__ w_inject, int n_inject,
                                      const float* __restrict__ x, int n_in, float* __restrict__ dm,
                                      float* __restrict__ post, bool do_silu, float silu_div,
                                      bool do_post, float post_div) {
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    const int row = (int)blockIdx.x * 2 + warp;
    const int total = n_down + n_inject;
    if (row >= total) return;
    constexpr int kBE = BlockCodec<TYPE>::kBlockElems;
    constexpr int kBB = BlockCodec<TYPE>::kBlockBytes;
    const int64_t row_bytes = static_cast<int64_t>(n_in / kBE) * static_cast<int64_t>(kBB);
    const bool is_down = row < n_down;
    const uint8_t* wp = is_down ? w_down : w_inject;
    const int r = is_down ? row : (row - n_down);
    const uint8_t* rowp = wp + static_cast<size_t>(r) * static_cast<size_t>(row_bytes);
    const float partial = dot_row_partial_block<TYPE>(rowp, x, n_in, lane, row_bytes);
    const float s = warp_sum(partial);
    if (lane == 0) {
        if (is_down) {
            if (do_silu) {
                const float xv = s / silu_div;
                dm[row] = xv / (1.0f + expf(-xv));
            } else {
                dm[row] = s;
            }
        } else if (do_post) {
            post[r] = 2.0f * (1.0f / (1.0f + expf(-(s / post_div))));
        } else {
            post[r] = s;
        }
    }
}

template <int TYPE>
__global__ void hc_up_mixed_kernel(const uint8_t* __restrict__ w_up, const float* __restrict__ dm,
                                   const float* __restrict__ normed, float* __restrict__ mixed,
                                   int H, int D, int rank) {
    const int d = (int)blockIdx.x;
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    constexpr int kBE = BlockCodec<TYPE>::kBlockElems;
    constexpr int kBB = BlockCodec<TYPE>::kBlockBytes;
    const int64_t row_bytes = static_cast<int64_t>(rank / kBE) * static_cast<int64_t>(kBB);
    __shared__ float g[8];
    if (warp < H) {
        const int row = warp * D + d;
        const uint8_t* rowp = w_up + static_cast<size_t>(row) * static_cast<size_t>(row_bytes);
        const float partial = dot_row_partial_block<TYPE>(rowp, dm, rank, lane, row_bytes);
        const float s = warp_sum(partial);
        if (lane == 0) g[warp] = s;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int h = 0; h < H; ++h) {
            const float w = 1.0f / (1.0f + expf(-g[h]));
            sum = fmaf(w, normed[(size_t)h * (size_t)D + (size_t)d], sum);
        }
        mixed[d] = __half2float(__float2half_rn(sum / (float)H));
    }
}


// ------------------------------------------------------------------ dequant-to-f16 kernels
template <int TYPE>
__global__ void dequant_block_f16_kernel(const uint8_t* __restrict__ src,
                                         uint16_t* __restrict__ dst, int64_t n_blocks) {
    constexpr int kBE = BlockCodec<TYPE>::kBlockElems;
    constexpr int kBB = BlockCodec<TYPE>::kBlockBytes;
    constexpr int kPL = BlockCodec<TYPE>::kPerLane;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    int64_t blk =
        static_cast<int64_t>(blockIdx.x) * warps_per_block + (threadIdx.x >> 5);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * warps_per_block;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(dst) & 15u) == 0u;
    for (; blk < n_blocks; blk += stride) {
        float v[kPL];
        BlockCodec<TYPE>::decode(src + blk * kBB, lane, v);
        uint16_t* out = dst + blk * kBE;
        if constexpr (kPL == 1) {
            out[lane] = f32_to_f16_bits(v[0]);
        } else if constexpr (BlockCodec<TYPE>::kContigPerLane) {
            const int base = BlockCodec<TYPE>::offset(lane, 0);
            if (aligned16) {
                const uint32_t w0 = static_cast<uint32_t>(f32_to_f16_bits(v[0])) |
                                    (static_cast<uint32_t>(f32_to_f16_bits(v[1])) << 16);
                const uint32_t w1 = static_cast<uint32_t>(f32_to_f16_bits(v[2])) |
                                    (static_cast<uint32_t>(f32_to_f16_bits(v[3])) << 16);
                const uint32_t w2 = static_cast<uint32_t>(f32_to_f16_bits(v[4])) |
                                    (static_cast<uint32_t>(f32_to_f16_bits(v[5])) << 16);
                const uint32_t w3 = static_cast<uint32_t>(f32_to_f16_bits(v[6])) |
                                    (static_cast<uint32_t>(f32_to_f16_bits(v[7])) << 16);
                *reinterpret_cast<uint4*>(out + base) = make_uint4(w0, w1, w2, w3);
            } else {
#pragma unroll
                for (int j = 0; j < kPL; ++j) out[base + j] = f32_to_f16_bits(v[j]);
            }
        } else {
#pragma unroll
            for (int j = 0; j < kPL; ++j) {
                out[BlockCodec<TYPE>::offset(lane, j)] = f32_to_f16_bits(v[j]);
            }
        }
    }
}

struct GgmlDequantPack {
    const uint8_t* src[32];
    uint16_t* dst[32];
    int n_mats;
    int n_blocks;
};
template <int TYPE>
__global__ void dequant_block_multi_f16_kernel(GgmlDequantPack p) {
    const int mat = (int)blockIdx.y;
    if (mat >= p.n_mats) return;
    constexpr int kBE = BlockCodec<TYPE>::kBlockElems;
    constexpr int kBB = BlockCodec<TYPE>::kBlockBytes;
    constexpr int kPL = BlockCodec<TYPE>::kPerLane;
    const int lane = (int)threadIdx.x & 31;
    const int warps_per_block = (int)(blockDim.x >> 5);
    int64_t blk = (int64_t)blockIdx.x * warps_per_block + (int)(threadIdx.x >> 5);
    const int64_t stride = (int64_t)gridDim.x * warps_per_block;
    const uint8_t* src = p.src[mat];
    uint16_t* dst = p.dst[mat];
    const bool aligned16 = (reinterpret_cast<uintptr_t>(dst) & 15u) == 0u;
    for (; blk < p.n_blocks; blk += stride) {
        float v[kPL];
        BlockCodec<TYPE>::decode(src + blk * kBB, lane, v);
        uint16_t* out = dst + blk * kBE;
        if constexpr (kPL == 1) {
            out[lane] = f32_to_f16_bits(v[0]);
        } else if constexpr (BlockCodec<TYPE>::kContigPerLane) {
            const int base = BlockCodec<TYPE>::offset(lane, 0);
            if (aligned16) {
                const uint32_t w0 = static_cast<uint32_t>(f32_to_f16_bits(v[0])) |
                                    (static_cast<uint32_t>(f32_to_f16_bits(v[1])) << 16);
                const uint32_t w1 = static_cast<uint32_t>(f32_to_f16_bits(v[2])) |
                                    (static_cast<uint32_t>(f32_to_f16_bits(v[3])) << 16);
                const uint32_t w2 = static_cast<uint32_t>(f32_to_f16_bits(v[4])) |
                                    (static_cast<uint32_t>(f32_to_f16_bits(v[5])) << 16);
                const uint32_t w3 = static_cast<uint32_t>(f32_to_f16_bits(v[6])) |
                                    (static_cast<uint32_t>(f32_to_f16_bits(v[7])) << 16);
                *reinterpret_cast<uint4*>(out + base) = make_uint4(w0, w1, w2, w3);
            } else {
#pragma unroll
                for (int j = 0; j < kPL; ++j) out[base + j] = f32_to_f16_bits(v[j]);
            }
        } else {
#pragma unroll
            for (int j = 0; j < kPL; ++j) {
                out[BlockCodec<TYPE>::offset(lane, j)] = f32_to_f16_bits(v[j]);
            }
        }
    }
}

template <int TYPE>
__global__ void dequant_scalar_f16_kernel(const uint8_t* __restrict__ src,
                                          uint16_t* __restrict__ dst, int64_t n) {
    constexpr int kBytes = ScalarCodec<TYPE>::kBytes;
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) {
        const float v = ScalarCodec<TYPE>::decode(src + i * kBytes);
        dst[i] = f32_to_f16_bits(v);
    }
}

template <int TYPE>
inline void launch_dequant_block(const uint8_t* src, uint16_t* dst, int64_t n_blocks,
                                 cudaStream_t s) {
    constexpr int kThreads = 256;
    constexpr int kWarps = kThreads / 32;
    const int64_t needed = (n_blocks + kWarps - 1) / kWarps;
    const int grid = static_cast<int>(needed > 65535 ? 65535 : needed);
    dequant_block_f16_kernel<TYPE><<<grid, kThreads, 0, s>>>(src, dst, n_blocks);
}

template <int TYPE>
inline void launch_dequant_scalar(const uint8_t* src, uint16_t* dst, int64_t n,
                                  cudaStream_t s) {
    const int64_t needed = (n + 255) / 256;
    const int grid = static_cast<int>(needed > 65535 ? 65535 : needed);
    dequant_scalar_f16_kernel<TYPE><<<grid, 256, 0, s>>>(src, dst, n);
}

// ------------------------------------------------------------------ host helpers
struct TypeGeom {
    int block_elems;
    size_t block_bytes;
    int align;  // required alignment of w/src
};

bool type_geometry(int type, TypeGeom& g) {
    switch (type) {
        case kF32:
            g = {1, 4, 4};
            return true;
        case kF16:
            g = {1, 2, 2};
            return true;
        case kBF16:
            g = {1, 2, 2};
            return true;
        case kQ8_0:
            g = {32, 34, 2};
            return true;
        case kQ4_K:
            g = {256, 144, 8};
            return true;
        case kQ5_K:
            g = {256, 176, 8};
            return true;
        case kQ6_K:
            g = {256, 210, 2};
            return true;
        case kIQ2_XXS:
            g = {256, 66, 2};
            return true;
        case kIQ2_XS:
            g = {256, 74, 2};
            return true;
        case kIQ2_S:
            g = {256, 82, 2};
            return true;
        case kIQ3_XXS:
            g = {256, 98, 2};
            return true;
        case kIQ3_S:
            g = {256, 110, 2};
            return true;
        case kIQ4_XS:
            g = {256, 136, 2};
            return true;
        case kIQ1_M:
            g = {256, 56, 2};
            return true;
        default:
            return false;
    }
}

template <int TYPE>
inline void dequant_dispatch(const void* src, int n_elems, uint16_t* dst, cudaStream_t s) {
    const uint8_t* sp = static_cast<const uint8_t*>(src);
    if constexpr (is_block_type_v<TYPE>) {
        constexpr int kBE = BlockCodec<TYPE>::kBlockElems;
        launch_dequant_block<TYPE>(sp, dst, static_cast<int64_t>(n_elems / kBE), s);
    } else {
        launch_dequant_scalar<TYPE>(sp, dst, static_cast<int64_t>(n_elems), s);
    }
}

}  // namespace

// ------------------------------------------------------------------ public API
namespace {
template <int TYPE>
inline bool launch_dequant_multi(const GgmlDequantMat* mats, int n_mats, int n_elems,
                                 cudaStream_t s) {
    constexpr int kBE = BlockCodec<TYPE>::kBlockElems;
    constexpr int kBB = BlockCodec<TYPE>::kBlockBytes;
    if constexpr (!is_block_type_v<TYPE>) {
        (void)mats; (void)n_mats; (void)n_elems; (void)s;
        return false;
    } else {
        const int64_t blocks = (int64_t)n_elems / kBE;
        TypeGeom geom{};
        if (!type_geometry(TYPE, geom)) return false;
        GgmlDequantPack p{};
        p.n_mats = n_mats;
        p.n_blocks = (int)blocks;
        const uintptr_t emask = (uintptr_t)2u - 1u;
        for (int i = 0; i < n_mats; ++i) {
            if (!mats[i].src || !mats[i].dst) return false;
            if ((reinterpret_cast<uintptr_t>(mats[i].src) & ((uintptr_t)geom.align - 1u)) != 0u)
                return false;
            if ((reinterpret_cast<uintptr_t>(mats[i].dst) & emask) != 0u) return false;
            p.src[i] = static_cast<const uint8_t*>(mats[i].src);
            p.dst[i] = static_cast<uint16_t*>(mats[i].dst);
        }
        constexpr int kThreads = 256;
        constexpr int kWarps = kThreads / 32;
        const int gridx = (int)((blocks + kWarps - 1) / kWarps);
        if (gridx <= 0 || gridx > 65535 || n_mats <= 0 || n_mats > 32) return false;
        dim3 grid((unsigned)gridx, (unsigned)n_mats, 1);
        dequant_block_multi_f16_kernel<TYPE><<<grid, kThreads, 0, s>>>(p);
        return cudaGetLastError() == cudaSuccess;
    }
}
}  // namespace

bool ggml_dequant_multi_to_f16(const GgmlDequantMat* mats, int n_mats, int type, int n_elems,
                              cudaStream_t s) {
    if (!mats || n_mats <= 0 || n_mats > 32 || n_elems <= 0) return false;
    switch (type) {
        case kQ8_0: return launch_dequant_multi<kQ8_0>(mats, n_mats, n_elems, s);
        case kQ4_K: return launch_dequant_multi<kQ4_K>(mats, n_mats, n_elems, s);
        case kQ5_K: return launch_dequant_multi<kQ5_K>(mats, n_mats, n_elems, s);
        case kQ6_K: return launch_dequant_multi<kQ6_K>(mats, n_mats, n_elems, s);
        case kIQ2_XXS: return launch_dequant_multi<kIQ2_XXS>(mats, n_mats, n_elems, s);
        case kIQ2_XS: return launch_dequant_multi<kIQ2_XS>(mats, n_mats, n_elems, s);
        case kIQ2_S: return launch_dequant_multi<kIQ2_S>(mats, n_mats, n_elems, s);
        case kIQ3_XXS: return launch_dequant_multi<kIQ3_XXS>(mats, n_mats, n_elems, s);
        case kIQ3_S: return launch_dequant_multi<kIQ3_S>(mats, n_mats, n_elems, s);
        case kIQ4_XS: return launch_dequant_multi<kIQ4_XS>(mats, n_mats, n_elems, s);
        case kIQ1_M: return launch_dequant_multi<kIQ1_M>(mats, n_mats, n_elems, s);
        default: return false;
    }
}

void ggml_dequant_to_f16(const void* src, int type, int n_elems, uint16_t* dst, cudaStream_t s) {
    if (!src || !dst || n_elems <= 0) return;
    if ((reinterpret_cast<uintptr_t>(dst) & 1u) != 0u) return;
    TypeGeom geom{};
    if (!type_geometry(type, geom)) return;
    if (n_elems % geom.block_elems != 0) return;
    if ((reinterpret_cast<uintptr_t>(src) & static_cast<uintptr_t>(geom.align - 1)) != 0u) {
        return;
    }
    switch (type) {
        case kF32:
            dequant_dispatch<kF32>(src, n_elems, dst, s);
            break;
        case kF16:
            dequant_dispatch<kF16>(src, n_elems, dst, s);
            break;
        case kBF16:
            dequant_dispatch<kBF16>(src, n_elems, dst, s);
            break;
        case kQ8_0:
            dequant_dispatch<kQ8_0>(src, n_elems, dst, s);
            break;
        case kQ4_K:
            dequant_dispatch<kQ4_K>(src, n_elems, dst, s);
            break;
        case kQ5_K:
            dequant_dispatch<kQ5_K>(src, n_elems, dst, s);
            break;
        case kQ6_K:
            dequant_dispatch<kQ6_K>(src, n_elems, dst, s);
            break;
        case kIQ2_XXS:
            dequant_dispatch<kIQ2_XXS>(src, n_elems, dst, s);
            break;
        case kIQ2_XS:
            dequant_dispatch<kIQ2_XS>(src, n_elems, dst, s);
            break;
        case kIQ2_S:
            dequant_dispatch<kIQ2_S>(src, n_elems, dst, s);
            break;
        case kIQ3_XXS:
            dequant_dispatch<kIQ3_XXS>(src, n_elems, dst, s);
            break;
        case kIQ3_S:
            dequant_dispatch<kIQ3_S>(src, n_elems, dst, s);
            break;
        case kIQ4_XS:
            dequant_dispatch<kIQ4_XS>(src, n_elems, dst, s);
            break;
        case kIQ1_M:
            dequant_dispatch<kIQ1_M>(src, n_elems, dst, s);
            break;
        default:
            break;
    }
}

bool ggml_gemv_rows(const void* w, int type, const float* x, int m, int n_in, float* y,
                    int n_out, cudaStream_t s) {
    if (m <= 0 || n_in <= 0 || n_out < 0) return false;
    if (!w || !x) return false;
    if (n_out == 0) return true;
    if (!y) return false;
    if ((reinterpret_cast<uintptr_t>(x) & 3u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(y) & 3u) != 0u) return false;
    TypeGeom geom{};
    if (!type_geometry(type, geom)) return false;
    if (n_in % geom.block_elems != 0) return false;
    if ((reinterpret_cast<uintptr_t>(w) & static_cast<uintptr_t>(geom.align - 1)) != 0u) {
        return false;
    }
    const int64_t row_bytes =
        static_cast<int64_t>(n_in / geom.block_elems) * static_cast<int64_t>(geom.block_bytes);
    const uint8_t* wp = static_cast<const uint8_t*>(w);
    switch (type) {
        case kF32:
            return launch_rows_typed<kF32>(wp, x, y, m, n_in, n_out, row_bytes, s);
        case kF16:
            return launch_rows_typed<kF16>(wp, x, y, m, n_in, n_out, row_bytes, s);
        case kBF16:
            return launch_rows_typed<kBF16>(wp, x, y, m, n_in, n_out, row_bytes, s);
        case kQ8_0:
            return launch_rows_typed<kQ8_0>(wp, x, y, m, n_in, n_out, row_bytes, s);
        case kQ4_K:
            return launch_rows_typed<kQ4_K>(wp, x, y, m, n_in, n_out, row_bytes, s);
        case kQ5_K:
            return launch_rows_typed<kQ5_K>(wp, x, y, m, n_in, n_out, row_bytes, s);
        case kQ6_K:
            return launch_rows_typed<kQ6_K>(wp, x, y, m, n_in, n_out, row_bytes, s);
        case kIQ2_XXS:
            return launch_rows_typed<kIQ2_XXS>(wp, x, y, m, n_in, n_out, row_bytes, s);
        case kIQ2_XS:
            return launch_rows_typed<kIQ2_XS>(wp, x, y, m, n_in, n_out, row_bytes, s);
        case kIQ2_S:
            return launch_rows_typed<kIQ2_S>(wp, x, y, m, n_in, n_out, row_bytes, s);
        case kIQ3_XXS:
            return launch_rows_typed<kIQ3_XXS>(wp, x, y, m, n_in, n_out, row_bytes, s);
        case kIQ3_S:
            return launch_rows_typed<kIQ3_S>(wp, x, y, m, n_in, n_out, row_bytes, s);
        case kIQ4_XS:
            return launch_rows_typed<kIQ4_XS>(wp, x, y, m, n_in, n_out, row_bytes, s);
        case kIQ1_M:
            return launch_rows_typed<kIQ1_M>(wp, x, y, m, n_in, n_out, row_bytes, s);
        default:
            return false;
    }
}

namespace {
__global__ void f32_to_f16_bits_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst,
                                       int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t j = i; j < n; j += stride) dst[j] = f32_to_f16_bits(src[j]);
}
}  // namespace

void f32_to_f16_bits(const float* src, uint16_t* dst, int64_t n_elems, cudaStream_t s) {
    if (n_elems <= 0) return;
    const int64_t blocks = (n_elems + 255) / 256;
    const int grid = (int)(blocks > 65535 ? 65535 : blocks);
    f32_to_f16_bits_kernel<<<grid, 256, 0, s>>>(src, dst, n_elems);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) throw std::runtime_error(std::string("f32_to_f16_bits: ") + cudaGetErrorString(err));
}

namespace {
template <int TYPE>
inline bool launch_gate_up_grouped(const GgmlGroupedGateUp& p, int ne, cudaStream_t s) {
    dim3 grid((unsigned)p.n_out, (unsigned)ne);
    moe_gate_up_silu_grouped_kernel<TYPE><<<grid, 64, 0, s>>>(p, ne);
    return cudaGetLastError() == cudaSuccess;
}
template <int TYPE>
inline bool launch_down_grouped(const GgmlGroupedDown& p, int ne, cudaStream_t s) {
    dim3 grid((unsigned)((p.n_out + 1) / 2), (unsigned)ne);
    moe_down_grouped_kernel<TYPE><<<grid, 64, 0, s>>>(p, ne);
    return cudaGetLastError() == cudaSuccess;
}
bool grouped_type_ok(int type, int n_in) {
    TypeGeom geom{};
    if (!type_geometry(type, geom)) return false;
    if (!is_block_type(type)) return false;
    return n_in > 0 && n_in % geom.block_elems == 0;
}
bool grouped_ptrs_aligned(const void* const* w, int n, int type, int n_in) {
    TypeGeom geom{};
    if (!type_geometry(type, geom)) return false;
    const uintptr_t mask = (uintptr_t)geom.align - 1u;
    for (int i = 0; i < n; ++i) {
        if (!w[i]) return false;
        if ((reinterpret_cast<uintptr_t>(w[i]) & mask) != 0u) return false;
    }
    (void)n_in;
    return true;
}
}  // namespace

bool ggml_moe_gate_up_silu_grouped(const GgmlGroupedGateUp& p, int n_expert, int type,
                                   cudaStream_t s) {
    if (n_expert <= 0 || n_expert > 16) return false;
    if (!grouped_type_ok(type, p.n_in) || p.n_out <= 0) return false;
    for (int i = 0; i < n_expert; ++i)
        if (!p.x[i] || !p.act[i] || (reinterpret_cast<uintptr_t>(p.x[i]) & 3u) != 0u ||
            (reinterpret_cast<uintptr_t>(p.act[i]) & 3u) != 0u)
            return false;
    if (!grouped_ptrs_aligned(p.gate, n_expert, type, p.n_in) ||
        !grouped_ptrs_aligned(p.up, n_expert, type, p.n_in))
        return false;
#define XXQ_GU_CASE(T) case T: return launch_gate_up_grouped<T>(p, n_expert, s);
    switch (type) {
        XXQ_GU_CASE(kQ8_0) XXQ_GU_CASE(kQ4_K) XXQ_GU_CASE(kQ5_K) XXQ_GU_CASE(kQ6_K)
        XXQ_GU_CASE(kIQ2_XXS) XXQ_GU_CASE(kIQ2_XS) XXQ_GU_CASE(kIQ2_S)
        XXQ_GU_CASE(kIQ3_XXS) XXQ_GU_CASE(kIQ3_S) XXQ_GU_CASE(kIQ4_XS) XXQ_GU_CASE(kIQ1_M)
        default: return false;
    }
#undef XXQ_GU_CASE
}

bool ggml_moe_down_grouped(const GgmlGroupedDown& p, int n_expert, int type, cudaStream_t s) {
    if (n_expert <= 0 || n_expert > 16) return false;
    if (!grouped_type_ok(type, p.n_in) || p.n_out <= 0) return false;
    for (int i = 0; i < n_expert; ++i)
        if (!p.x[i] || !p.y[i] || (reinterpret_cast<uintptr_t>(p.x[i]) & 3u) != 0u ||
            (reinterpret_cast<uintptr_t>(p.y[i]) & 3u) != 0u)
            return false;
    if (!grouped_ptrs_aligned(p.down, n_expert, type, p.n_in)) return false;
#define XXQ_DN_CASE(T) case T: return launch_down_grouped<T>(p, n_expert, s);
    switch (type) {
        XXQ_DN_CASE(kQ8_0) XXQ_DN_CASE(kQ4_K) XXQ_DN_CASE(kQ5_K) XXQ_DN_CASE(kQ6_K)
        XXQ_DN_CASE(kIQ2_XXS) XXQ_DN_CASE(kIQ2_XS) XXQ_DN_CASE(kIQ2_S)
        XXQ_DN_CASE(kIQ3_XXS) XXQ_DN_CASE(kIQ3_S) XXQ_DN_CASE(kIQ4_XS) XXQ_DN_CASE(kIQ1_M)
        default: return false;
    }
#undef XXQ_DN_CASE
}

namespace {
template <int TYPE>
inline bool launch_hc_down_inject(const uint8_t* wd, int nd, const uint8_t* wi, int ni,
                                  const float* x, int n_in, float* dm, float* post, bool do_silu,
                                  float silu_div, bool do_post, float post_div, cudaStream_t s) {
    const int total = nd + ni;
    const int grid = (total + 1) / 2;
    hc_down_inject_kernel<TYPE><<<grid, 64, 0, s>>>(wd, nd, wi, ni, x, n_in, dm, post, do_silu,
                                                    silu_div, do_post, post_div);
    return cudaGetLastError() == cudaSuccess;
}
template <int TYPE>
inline bool launch_hc_up_mixed(const uint8_t* w, const float* dm, const float* normed,
                               float* mixed, int H, int D, int rank, cudaStream_t s) {
    hc_up_mixed_kernel<TYPE><<<D, H * 32, 0, s>>>(w, dm, normed, mixed, H, D, rank);
    return cudaGetLastError() == cudaSuccess;
}
bool row_aligned(int type, int n_in) {
    TypeGeom geom{};
    if (!type_geometry(type, geom) || !is_block_type(type)) return false;
    if (n_in <= 0 || n_in % geom.block_elems != 0) return false;
    const size_t row_bytes = (size_t)(n_in / geom.block_elems) * geom.block_bytes;
    if (geom.align > 2 && (row_bytes % (size_t)geom.align) != 0) return false;
    return true;
}
}  // namespace

bool ggml_hc_down_inject(const void* w_down, int n_down, const void* w_inject, int n_inject,
                         const float* x, int n_in, int type, float* dm, float* post, bool do_silu,
                         float silu_div, bool do_post, float post_div, cudaStream_t s) {
    if (!w_down || !x || !dm || n_down <= 0 || n_inject < 0) return false;
    if (n_inject > 0 && !w_inject) return false;
    if ((do_post || n_inject > 0) && !post) return false;
    if (!row_aligned(type, n_in)) return false;
    TypeGeom geom{};
    type_geometry(type, geom);
    const uintptr_t mask = (uintptr_t)geom.align - 1u;
    if ((reinterpret_cast<uintptr_t>(w_down) & mask) != 0u) return false;
    if (n_inject > 0 && (reinterpret_cast<uintptr_t>(w_inject) & mask) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(x) & 3u) != 0u || (reinterpret_cast<uintptr_t>(dm) & 3u) != 0u)
        return false;
    const uint8_t* wd = static_cast<const uint8_t*>(w_down);
    const uint8_t* wi = static_cast<const uint8_t*>(w_inject);
#define XXQ_HC_DI_CASE(T) \
    case T: return launch_hc_down_inject<T>(wd, n_down, wi, n_inject, x, n_in, dm, post, do_silu, silu_div, do_post, post_div, s);
    switch (type) {
        XXQ_HC_DI_CASE(kQ8_0) XXQ_HC_DI_CASE(kQ4_K) XXQ_HC_DI_CASE(kQ5_K) XXQ_HC_DI_CASE(kQ6_K)
        XXQ_HC_DI_CASE(kIQ2_XXS) XXQ_HC_DI_CASE(kIQ2_XS) XXQ_HC_DI_CASE(kIQ2_S) XXQ_HC_DI_CASE(kIQ3_XXS)
        XXQ_HC_DI_CASE(kIQ3_S) XXQ_HC_DI_CASE(kIQ4_XS) XXQ_HC_DI_CASE(kIQ1_M)
        default: return false;
    }
#undef XXQ_HC_DI_CASE
}

bool ggml_hc_up_mixed(const void* w_up, int type, const float* dm, const float* normed,
                      float* mixed, int H, int D, int rank, cudaStream_t s) {
    if (!w_up || !dm || !normed || !mixed || H <= 0 || H > 8 || D <= 0) return false;
    if (!row_aligned(type, rank)) return false;
    TypeGeom geom{};
    type_geometry(type, geom);
    if ((reinterpret_cast<uintptr_t>(w_up) & (uintptr_t)(geom.align - 1)) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(mixed) & 3u) != 0u) return false;
    const uint8_t* w = static_cast<const uint8_t*>(w_up);
#define XXQ_HC_UP_CASE(T) \
    case T: return launch_hc_up_mixed<T>(w, dm, normed, mixed, H, D, rank, s);
    switch (type) {
        XXQ_HC_UP_CASE(kQ8_0) XXQ_HC_UP_CASE(kQ4_K) XXQ_HC_UP_CASE(kQ5_K) XXQ_HC_UP_CASE(kQ6_K)
        XXQ_HC_UP_CASE(kIQ2_XXS) XXQ_HC_UP_CASE(kIQ2_XS) XXQ_HC_UP_CASE(kIQ2_S) XXQ_HC_UP_CASE(kIQ3_XXS)
        XXQ_HC_UP_CASE(kIQ3_S) XXQ_HC_UP_CASE(kIQ4_XS) XXQ_HC_UP_CASE(kIQ1_M)
        default: return false;
    }
#undef XXQ_HC_UP_CASE
}

bool ggml_gemv(const void* w, int type, const float* x, float* y, int n_out, int n_in,
               cudaStream_t s) {
    return ggml_gemv_rows(w, type, x, 1, n_in, y, n_out, s);
}

}  // namespace xxq::cuda
