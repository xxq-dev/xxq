// IEEE-754 binary16 helpers used by the xxq quant and model kernels.
#pragma once
#include <cstdint>
#include <cstring>

namespace xxq {

inline uint32_t f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

inline float f32_from_bits(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            int e = -14;
            while ((mant & 0x400) == 0) { mant <<= 1; --e; }
            mant &= 0x3ff;
            out = sign | (uint32_t)(e + 127) << 23 | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | (exp + 112) << 23 | (mant << 13);
    }
    return f32_from_bits(out);
}

// IEEE bfloat16 -> float (all bit patterns map cleanly to the upper 16 bits of fp32).
inline float bf16_to_f32(uint16_t b) {
    return f32_from_bits((uint32_t)b << 16);
}

// Round-to-nearest-even float -> bfloat16 (exact tie handling, NaN preserved).
inline uint16_t bf16_from_f32(float f) {
    uint32_t u = f32_bits(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

inline uint16_t f16_from_f32(float f) {
    uint32_t u = f32_bits(f);
    uint32_t sign = (u >> 16) & 0x8000u;
    uint32_t mant = u & 0x007fffffu;
    int exp = (int)((u >> 23) & 0xff) - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        int shift = 1 - exp;
        uint32_t half = mant >> (13 + shift);
        uint32_t rem = mant & ((1u << (13 + shift)) - 1u);
        uint32_t halfway = 1u << (12 + shift);
        if (rem > halfway || (rem == halfway && (half & 1u))) ++half;
        return (uint16_t)(sign | half);
    }
    if (exp >= 31) {
        if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)(sign | 0x7e00u);
        return (uint16_t)(sign | 0x7c00u);
    }
    uint32_t half = (uint32_t)exp << 10 | (mant >> 13);
    uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
    return (uint16_t)(sign | half);
}

}  // namespace xxq
