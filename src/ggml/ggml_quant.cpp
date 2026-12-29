#include "ggml_quant.hpp"

#include <cstring>
#include <stdexcept>
#include <string>

namespace xxq::ggml {
namespace {

// Private codebooks and sign tables (generated from llama.cpp ggml-common.h, MIT License).
#include "ggml_quant_tables.inc"

constexpr int kQKK = 256;
constexpr int kQK8_0 = 32;

// Exact copy of ggml_compute_fp16_to_fp32 (ggml-impl.h): same rounding and subnormal handling.
inline float fp32_from_bits(uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint32_t fp32_to_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline uint16_t rd16(const uint8_t* p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                 static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8));
}

inline uint32_t rd32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

inline uint8_t grid_u8(uint64_t word, int j) {
    return static_cast<uint8_t>(word >> (8 * j));
}

inline int8_t grid_i8(uint64_t word, int j) {
    return static_cast<int8_t>(grid_u8(word, j));
}

struct TypeInfo {
    int type;
    const char* name;
    int block_elems;
    std::size_t block_bytes;
};

constexpr TypeInfo kTypes[] = {
    {kF32, "F32", 1, 4},          {kF16, "F16", 1, 2},          {kQ8_0, "Q8_0", 32, 34},
    {kQ4_K, "Q4_K", 256, 144},    {kQ5_K, "Q5_K", 256, 176},    {kQ6_K, "Q6_K", 256, 210},
    {kIQ2_XXS, "IQ2_XXS", 256, 66}, {kIQ2_XS, "IQ2_XS", 256, 74}, {kIQ3_XXS, "IQ3_XXS", 256, 98},
    {kIQ3_S, "IQ3_S", 256, 110},  {kIQ2_S, "IQ2_S", 256, 82},   {kIQ4_XS, "IQ4_XS", 256, 136},
    {kIQ1_M, "IQ1_M", 256, 56},   {kBF16, "BF16", 1, 2},
};

const TypeInfo* find_type(int type) {
    for (const TypeInfo& t : kTypes) {
        if (t.type == type) return &t;
    }
    return nullptr;
}

// ------------------------------------------------------------------ block decoders
// Byte offsets below match the packed block_* structs in ggml-common.h (all little-endian).

void dequant_q8_0(const uint8_t* p, float* y) {
    const float d = fp16_to_fp32(rd16(p));
    const uint8_t* qs = p + 2;
    for (int j = 0; j < kQK8_0; ++j) {
        y[j] = static_cast<int8_t>(qs[j]) * d;
    }
}

// 6-bit scales/mins shared by Q4_K and Q5_K (ggml-quants.c get_scale_min_k4).
inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

void dequant_q4_k(const uint8_t* p, float* y) {
    const float d = fp16_to_fp32(rd16(p));
    const float min = fp16_to_fp32(rd16(p + 2));
    const uint8_t* scales = p + 4;
    const uint8_t* q = p + 16;
    int is = 0;
    for (int j = 0; j < kQKK; j += 64) {
        uint8_t sc = 0, m = 0;
        get_scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * sc;
        const float m1 = min * m;
        get_scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * sc;
        const float m2 = min * m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
        q += 32;
        is += 2;
    }
}

void dequant_q5_k(const uint8_t* p, float* y) {
    const float d = fp16_to_fp32(rd16(p));
    const float min = fp16_to_fp32(rd16(p + 2));
    const uint8_t* scales = p + 4;
    const uint8_t* qh = p + 16;
    const uint8_t* ql = p + 48;
    int is = 0;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < kQKK; j += 64) {
        uint8_t sc = 0, m = 0;
        get_scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * sc;
        const float m1 = min * m;
        get_scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * sc;
        const float m2 = min * m;
        for (int l = 0; l < 32; ++l) {
            *y++ = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
        }
        for (int l = 0; l < 32; ++l) {
            *y++ = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
        }
        ql += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

void dequant_q6_k(const uint8_t* p, float* y) {
    const float d = fp16_to_fp32(rd16(p + 208));
    const uint8_t* ql = p;
    const uint8_t* qh = p + 128;
    const uint8_t* scales = p + 192;
    for (int n = 0; n < kQKK; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = ((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l + 0] = d * static_cast<int8_t>(scales[is + 0]) * q1;
            y[l + 32] = d * static_cast<int8_t>(scales[is + 2]) * q2;
            y[l + 64] = d * static_cast<int8_t>(scales[is + 4]) * q3;
            y[l + 96] = d * static_cast<int8_t>(scales[is + 6]) * q4;
        }
        y += 128;
        ql += 64;
        qh += 32;
        scales += 8;
    }
}

void dequant_iq2_xxs(const uint8_t* p, float* y) {
    const float d = fp16_to_fp32(rd16(p));
    const uint8_t* qs = p + 2;
    for (int ib32 = 0; ib32 < kQKK / 32; ++ib32) {
        const uint8_t* aux8 = qs + 8 * ib32;
        const uint32_t aux32_1 = rd32(aux8 + 4);
        const float db = d * (0.5f + static_cast<float>(aux32_1 >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint64_t grid = kIq2xxsGrid[aux8[l]];
            const uint8_t signs = kSignsIq2xs[(aux32_1 >> (7 * l)) & 127];
            for (int j = 0; j < 8; ++j) {
                y[j] = db * grid_u8(grid, j) * ((signs & kMaskIq2xs[j]) ? -1.f : 1.f);
            }
            y += 8;
        }
    }
}

void dequant_iq2_xs(const uint8_t* p, float* y) {
    const float d = fp16_to_fp32(rd16(p));
    const uint8_t* qs = p + 2;  // uint16_t qs[32]
    const uint8_t* scales = p + 66;
    for (int ib32 = 0; ib32 < kQKK / 32; ++ib32) {
        const float db[2] = {
            d * (0.5f + static_cast<float>(scales[ib32] & 0xf)) * 0.25f,
            d * (0.5f + static_cast<float>(scales[ib32] >> 4)) * 0.25f,
        };
        for (int l = 0; l < 4; ++l) {
            const uint16_t q = rd16(qs + 2 * (4 * ib32 + l));
            const uint64_t grid = kIq2xsGrid[q & 511];
            const uint8_t signs = kSignsIq2xs[q >> 9];
            const float dl = db[l / 2];
            for (int j = 0; j < 8; ++j) {
                y[j] = dl * grid_u8(grid, j) * ((signs & kMaskIq2xs[j]) ? -1.f : 1.f);
            }
            y += 8;
        }
    }
}

void dequant_iq2_s(const uint8_t* p, float* y) {
    const float d = fp16_to_fp32(rd16(p));
    const uint8_t* qs = p + 2;       // 32 index bytes followed by 32 sign bytes
    const uint8_t* signs = p + 2 + 32;
    const uint8_t* qh = p + 66;
    const uint8_t* scales = p + 74;
    for (int ib32 = 0; ib32 < kQKK / 32; ++ib32) {
        const float db[2] = {
            d * (0.5f + static_cast<float>(scales[ib32] & 0xf)) * 0.25f,
            d * (0.5f + static_cast<float>(scales[ib32] >> 4)) * 0.25f,
        };
        for (int l = 0; l < 4; ++l) {
            const float dl = db[l / 2];
            const uint32_t idx =
                qs[4 * ib32 + l] | ((static_cast<uint32_t>(qh[ib32]) << (8 - 2 * l)) & 0x300);
            const uint64_t grid = kIq2sGrid[idx];
            const uint8_t sg = signs[4 * ib32 + l];
            for (int j = 0; j < 8; ++j) {
                y[j] = dl * grid_u8(grid, j) * ((sg & kMaskIq2xs[j]) ? -1.f : 1.f);
            }
            y += 8;
        }
    }
}

void dequant_iq3_xxs(const uint8_t* p, float* y) {
    const float d = fp16_to_fp32(rd16(p));
    const uint8_t* qs = p + 2;                  // 64 grid index bytes
    const uint8_t* scales_and_signs = p + 66;   // 32 bytes: 8 x (signs bits + 4-bit scale)
    for (int ib32 = 0; ib32 < kQKK / 32; ++ib32) {
        const uint32_t aux32 = rd32(scales_and_signs + 4 * ib32);
        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t signs = kSignsIq2xs[(aux32 >> (7 * l)) & 127];
            const uint32_t g1 = kIq3xxsGrid[qs[8 * ib32 + 2 * l + 0]];
            const uint32_t g2 = kIq3xxsGrid[qs[8 * ib32 + 2 * l + 1]];
            for (int j = 0; j < 4; ++j) {
                const uint8_t b1 = static_cast<uint8_t>(g1 >> (8 * j));
                const uint8_t b2 = static_cast<uint8_t>(g2 >> (8 * j));
                y[j + 0] = db * b1 * ((signs & kMaskIq2xs[j + 0]) ? -1.f : 1.f);
                y[j + 4] = db * b2 * ((signs & kMaskIq2xs[j + 4]) ? -1.f : 1.f);
            }
            y += 8;
        }
    }
}

void dequant_iq3_s(const uint8_t* p, float* y) {
    const float d = fp16_to_fp32(rd16(p));
    const uint8_t* qs = p + 2;        // 64 index bytes
    const uint8_t* qh = p + 66;       // 8 index high-bit bytes
    const uint8_t* signs = p + 74;    // 32 sign bytes
    const uint8_t* scales = p + 106;  // 4 scale bytes
    for (int ib32 = 0; ib32 < kQKK / 32; ib32 += 2) {
        const int pair = ib32 / 2;
        const float db_pair[2] = {
            d * (1 + 2 * (scales[pair] & 0xf)),
            d * (1 + 2 * (scales[pair] >> 4)),
        };
        for (int half = 0; half < 2; ++half) {
            const float db = db_pair[half];
            const uint8_t qhv = qh[2 * pair + half];
            const int qbase = 16 * pair + 8 * half;
            const int sbase = 8 * pair + 4 * half;
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx1 =
                    qs[qbase + 2 * l + 0] | ((static_cast<uint32_t>(qhv) << (8 - 2 * l)) & 256);
                const uint32_t idx2 =
                    qs[qbase + 2 * l + 1] | ((static_cast<uint32_t>(qhv) << (7 - 2 * l)) & 256);
                const uint32_t g1 = kIq3sGrid[idx1];
                const uint32_t g2 = kIq3sGrid[idx2];
                const uint8_t sg = signs[sbase + l];
                for (int j = 0; j < 4; ++j) {
                    const uint8_t b1 = static_cast<uint8_t>(g1 >> (8 * j));
                    const uint8_t b2 = static_cast<uint8_t>(g2 >> (8 * j));
                    y[j + 0] = db * b1 * ((sg & kMaskIq2xs[j + 0]) ? -1.f : 1.f);
                    y[j + 4] = db * b2 * ((sg & kMaskIq2xs[j + 4]) ? -1.f : 1.f);
                }
                y += 8;
            }
        }
    }
}

void dequant_iq1_m(const uint8_t* p, float* y) {
    const uint8_t* qs = p;          // 32 grid index low bytes
    const uint8_t* qh = p + 32;     // 16 index high bits + shift bits
    const uint8_t* scales = p + 48; // 4 little-endian uint16 words
    const uint16_t sc[4] = {rd16(scales), rd16(scales + 2), rd16(scales + 4), rd16(scales + 6)};
    const uint16_t scale_bits = static_cast<uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                                                      ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
    const float d = fp16_to_fp32(scale_bits);
    constexpr float kDelta = 0.125f;  // IQ1S_DELTA / IQ1M_DELTA
    for (int ib = 0; ib < kQKK / 32; ++ib) {
        const float dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
        const float dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
        const uint16_t idx[4] = {
            static_cast<uint16_t>(qs[4 * ib + 0] | ((qh[2 * ib + 0] << 8) & 0x700)),
            static_cast<uint16_t>(qs[4 * ib + 1] | ((qh[2 * ib + 0] << 4) & 0x700)),
            static_cast<uint16_t>(qs[4 * ib + 2] | ((qh[2 * ib + 1] << 8) & 0x700)),
            static_cast<uint16_t>(qs[4 * ib + 3] | ((qh[2 * ib + 1] << 4) & 0x700)),
        };
        const float delta[4] = {
            (qh[2 * ib + 0] & 0x08) ? -kDelta : kDelta,
            (qh[2 * ib + 0] & 0x80) ? -kDelta : kDelta,
            (qh[2 * ib + 1] & 0x08) ? -kDelta : kDelta,
            (qh[2 * ib + 1] & 0x80) ? -kDelta : kDelta,
        };
        for (int l = 0; l < 4; ++l) {
            const float dl = (l < 2) ? dl1 : dl2;
            const uint64_t grid = kIq1sGrid[idx[l]];
            for (int j = 0; j < 8; ++j) {
                y[j] = dl * (grid_i8(grid, j) + delta[l]);
            }
            y += 8;
        }
    }
}

void dequant_iq4_xs(const uint8_t* p, float* y) {
    const float d = fp16_to_fp32(rd16(p));
    const uint16_t scales_h = rd16(p + 2);
    const uint8_t* scales_l = p + 4;
    const uint8_t* qs = p + 8;
    for (int ib = 0; ib < kQKK / 32; ++ib) {
        const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) |
                       (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * (ls - 32);
        for (int j = 0; j < 16; ++j) {
            y[j + 0] = dl * kValuesIq4nl[qs[j] & 0xf];
            y[j + 16] = dl * kValuesIq4nl[qs[j] >> 4];
        }
        y += 32;
        qs += 16;
    }
}

void dequant_blocks(int type, const uint8_t* p, std::size_t n_blocks, float* y) {
    switch (type) {
        case kF32:
            for (std::size_t i = 0; i < n_blocks; ++i) y[i] = fp32_from_bits(rd32(p + 4 * i));
            break;
        case kF16:
            for (std::size_t i = 0; i < n_blocks; ++i) y[i] = fp16_to_fp32(rd16(p + 2 * i));
            break;
        case kBF16:
            for (std::size_t i = 0; i < n_blocks; ++i) y[i] = bf16_to_fp32(rd16(p + 2 * i));
            break;
        case kQ8_0:
            for (std::size_t i = 0; i < n_blocks; ++i) dequant_q8_0(p + 34 * i, y + 32 * i);
            break;
        case kQ4_K:
            for (std::size_t i = 0; i < n_blocks; ++i) dequant_q4_k(p + 144 * i, y + 256 * i);
            break;
        case kQ5_K:
            for (std::size_t i = 0; i < n_blocks; ++i) dequant_q5_k(p + 176 * i, y + 256 * i);
            break;
        case kQ6_K:
            for (std::size_t i = 0; i < n_blocks; ++i) dequant_q6_k(p + 210 * i, y + 256 * i);
            break;
        case kIQ2_XXS:
            for (std::size_t i = 0; i < n_blocks; ++i) dequant_iq2_xxs(p + 66 * i, y + 256 * i);
            break;
        case kIQ2_XS:
            for (std::size_t i = 0; i < n_blocks; ++i) dequant_iq2_xs(p + 74 * i, y + 256 * i);
            break;
        case kIQ3_XXS:
            for (std::size_t i = 0; i < n_blocks; ++i) dequant_iq3_xxs(p + 98 * i, y + 256 * i);
            break;
        case kIQ3_S:
            for (std::size_t i = 0; i < n_blocks; ++i) dequant_iq3_s(p + 110 * i, y + 256 * i);
            break;
        case kIQ2_S:
            for (std::size_t i = 0; i < n_blocks; ++i) dequant_iq2_s(p + 82 * i, y + 256 * i);
            break;
        case kIQ4_XS:
            for (std::size_t i = 0; i < n_blocks; ++i) dequant_iq4_xs(p + 136 * i, y + 256 * i);
            break;
        case kIQ1_M:
            for (std::size_t i = 0; i < n_blocks; ++i) dequant_iq1_m(p + 56 * i, y + 256 * i);
            break;
        default:
            throw std::invalid_argument("ggml dequant: unsupported type " + std::to_string(type));
    }
}

const TypeInfo& validate_row(int type, const void* src, std::size_t n_elems) {
    const TypeInfo* t = find_type(type);
    if (!t) {
        throw std::invalid_argument("ggml dequant: unsupported type " + std::to_string(type));
    }
    if (n_elems % static_cast<std::size_t>(t->block_elems) != 0) {
        throw std::invalid_argument("ggml dequant: n_elems " + std::to_string(n_elems) +
                                    " is not a multiple of block size " +
                                    std::to_string(t->block_elems) + " for " + t->name);
    }
    if (n_elems != 0 && !src) {
        throw std::invalid_argument("ggml dequant: null src pointer");
    }
    return *t;
}

}  // namespace

const char* type_name(int type) {
    const TypeInfo* t = find_type(type);
    return t ? t->name : "unknown";
}

bool type_valid(int type) {
    return find_type(type) != nullptr;
}

int type_block_elems(int type) {
    const TypeInfo* t = find_type(type);
    return t ? t->block_elems : 0;
}

std::size_t type_block_bytes(int type) {
    const TypeInfo* t = find_type(type);
    return t ? t->block_bytes : 0;
}

uint64_t row_bytes(int type, uint64_t n_elems) {
    const TypeInfo* t = find_type(type);
    if (!t) throw std::invalid_argument("ggml row_bytes: unsupported type " + std::to_string(type));
    const uint64_t be = static_cast<uint64_t>(t->block_elems);
    if (n_elems % be != 0) {
        throw std::invalid_argument("ggml row_bytes: n_elems " + std::to_string(n_elems) +
                                    " is not a multiple of block size " + std::to_string(be));
    }
    const uint64_t nb = n_elems / be;
    if (nb > UINT64_MAX / t->block_bytes) {
        throw std::invalid_argument("ggml row_bytes: size overflow");
    }
    return nb * t->block_bytes;
}

float fp16_to_fp32(uint16_t h) {
    const uint32_t w = static_cast<uint32_t>(h) << 16;
    const uint32_t sign = w & 0x80000000u;
    const uint32_t two_w = w + w;
    const uint32_t exp_offset = 0xE0u << 23;
    const float exp_scale = 0x1.0p-112f;
    const float normalized_value = fp32_from_bits((two_w >> 4) + exp_offset) * exp_scale;
    const uint32_t magic_mask = 126u << 23;
    const float magic_bias = 0.5f;
    const float denormalized_value = fp32_from_bits((two_w >> 17) | magic_mask) - magic_bias;
    const uint32_t denormalized_cutoff = 1u << 27;
    const uint32_t result =
        sign | (two_w < denormalized_cutoff ? fp32_to_bits(denormalized_value)
                                            : fp32_to_bits(normalized_value));
    return fp32_from_bits(result);
}

float bf16_to_fp32(uint16_t b) {
    return fp32_from_bits(static_cast<uint32_t>(b) << 16);
}

void dequant_row(int type, const void* src, std::size_t n_elems, float* dst) {
    const TypeInfo& t = validate_row(type, src, n_elems);
    if (n_elems == 0) return;
    if (!dst) throw std::invalid_argument("ggml dequant: null dst pointer");
    const std::size_t n_blocks = n_elems / static_cast<std::size_t>(t.block_elems);
    dequant_blocks(type, static_cast<const uint8_t*>(src), n_blocks, dst);
}

float dot_row(int type, const void* src, std::size_t n_elems, const float* x) {
    const TypeInfo& t = validate_row(type, src, n_elems);
    if (n_elems == 0) return 0.0f;
    if (!x) throw std::invalid_argument("ggml dot: null x pointer");
    const auto* p = static_cast<const uint8_t*>(src);
    const std::size_t be = static_cast<std::size_t>(t.block_elems);
    const std::size_t bb = t.block_bytes;
    const std::size_t n_blocks = n_elems / be;
    float tmp[256];  // largest block is QK_K = 256 elements
    float sum = 0.0f;
    for (std::size_t b = 0; b < n_blocks; ++b) {
        dequant_blocks(type, p + b * bb, 1, tmp);
        const float* xb = x + b * be;
        for (std::size_t j = 0; j < be; ++j) sum += tmp[j] * xb[j];
    }
    return sum;
}

}  // namespace xxq::ggml
