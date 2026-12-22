#include "exl3.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace xxq::exl3 {

namespace {

constexpr uint8_t kRow0[4] = {0, 1, 8, 9};

struct PermTable {
    uint8_t p[256];
    constexpr PermTable() : p{} {
        for (int t = 0; t < 32; ++t) {
            int r0 = (t % 4) * 2;
            int c0 = t / 4;
            for (int j = 0; j < 8; ++j) {
                int r = r0 + kRow0[j % 4];
                int c = c0 + 8 * (j / 4);
                p[t * 8 + j] = (uint8_t)(r * 16 + c);
            }
        }
    }
};
constexpr PermTable kPermTable;
constexpr float kInvSqrt128 = 0.08838834764831845f;

struct Mul1Table {
    uint16_t bits[65536];
    Mul1Table() {
        // kKInv, kKBias are exact fp16 values; computing the affine map in double then
        // rounding once to binary16 matches the fused fp16 FMA result for all states.
        const double ki = (double)f16_to_f32(kKInvBits);
        const double kb = (double)f16_to_f32(kKBiasBits);
        for (uint32_t s = 0; s < 65536; ++s) {
            uint32_t x = (s * kMul1) & 0xffffffffu;
            uint32_t bsum = (x & 0xffu) + ((x >> 8) & 0xffu) + ((x >> 16) & 0xffu) + (x >> 24);
            double v = (double)(1024u + bsum) * ki + kb;
            bits[s] = f16_from_f32((float)v);
        }
    }
};

const Mul1Table& mul1_table_obj() {
    static const Mul1Table t;
    return t;
}

inline uint32_t ld32(const uint16_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 16);
}

}  // namespace

const uint8_t kPerm[256] = {
#define XXQ_PERM8(i) kPermTable.p[i], kPermTable.p[(i)+1], kPermTable.p[(i)+2], kPermTable.p[(i)+3], \
                     kPermTable.p[(i)+4], kPermTable.p[(i)+5], kPermTable.p[(i)+6], kPermTable.p[(i)+7]
    XXQ_PERM8(0), XXQ_PERM8(8), XXQ_PERM8(16), XXQ_PERM8(24),
    XXQ_PERM8(32), XXQ_PERM8(40), XXQ_PERM8(48), XXQ_PERM8(56),
    XXQ_PERM8(64), XXQ_PERM8(72), XXQ_PERM8(80), XXQ_PERM8(88),
    XXQ_PERM8(96), XXQ_PERM8(104), XXQ_PERM8(112), XXQ_PERM8(120),
    XXQ_PERM8(128), XXQ_PERM8(136), XXQ_PERM8(144), XXQ_PERM8(152),
    XXQ_PERM8(160), XXQ_PERM8(168), XXQ_PERM8(176), XXQ_PERM8(184),
    XXQ_PERM8(192), XXQ_PERM8(200), XXQ_PERM8(208), XXQ_PERM8(216),
    XXQ_PERM8(224), XXQ_PERM8(232), XXQ_PERM8(240), XXQ_PERM8(248)};
#undef XXQ_PERM8

const uint16_t* mul1_table_bits() { return mul1_table_obj().bits; }

void tile_states(const uint16_t* tile, int k2, uint16_t st[256]) {
    const int nw32 = 4 * k2;
    for (int t = 0; t < 256; ++t) {
        int e = step_end(k2, t);
        int hi = (e - 1) / 32;
        int lo = (hi + nw32 - 1) % nw32;
        uint64_t v = ((uint64_t)ld32(tile + 2 * lo) << 32) | ld32(tile + 2 * hi);
        st[t] = (uint16_t)(v >> ((hi + 1) * 32 - e));
    }
}

void hadamard128(float* v, int n_blocks) {
    for (int b = 0; b < n_blocks; ++b) {
        float* x = v + b * 128;
        for (int len = 1; len < 128; len <<= 1) {
            for (int i = 0; i < 128; i += (len << 1)) {
                for (int j = i; j < i + len; ++j) {
                    float a = x[j], c = x[j + len];
                    x[j] = a + c;
                    x[j + len] = a - c;
                }
            }
        }
        for (int i = 0; i < 128; ++i) x[i] *= kInvSqrt128;
    }
}

void hadamard128(double* v, int n_blocks) {
    const double inv = 1.0 / std::sqrt(128.0);
    for (int b = 0; b < n_blocks; ++b) {
        double* x = v + b * 128;
        for (int len = 1; len < 128; len <<= 1)
            for (int i = 0; i < 128; i += (len << 1))
                for (int j = i; j < i + len; ++j) {
                    double a = x[j], c = x[j + len];
                    x[j] = a + c; x[j + len] = a - c;
                }
        for (int i = 0; i < 128; ++i) x[i] *= inv;
    }
}

void dequant_inner(const uint16_t* trellis, int kt, int nt, int k2, float* out) {
    const int n_in = kt * 16, n_out = nt * 16;
    const int words = 8 * k2;  // uint16 words in one tile = 16*K
    const uint16_t* tab = mul1_table_bits();
    uint16_t st[256];
    for (int kt_i = 0; kt_i < kt; ++kt_i) {
        for (int nt_i = 0; nt_i < nt; ++nt_i) {
            const uint16_t* tile = trellis + ((size_t)kt_i * nt + nt_i) * words;
            tile_states(tile, k2, st);
            for (int t = 0; t < 256; ++t) {
                int p = kPerm[t];
                int row = p >> 4, col = p & 15;
                out[(size_t)(16 * kt_i + row) * n_out + (16 * nt_i + col)] =
                    f16_to_f32(tab[st[t]]);
            }
        }
    }
}

void dequant_weight(const uint16_t* trellis, const uint16_t* suh, const uint16_t* svh,
                    int n_in, int n_out, int k2, float* wt_out) {
    if (n_in % 128 || n_out % 128) throw std::runtime_error("EXL3 matrix dimensions must be multiples of 128");
    const int kt = n_in / 16, nt = n_out / 16;
    std::vector<float> inner((size_t)n_in * n_out);
    dequant_inner(trellis, kt, nt, k2, inner.data());
    // Apply H_k along input dimension per 128-row block, then scale by suh.
    std::vector<float> mid((size_t)n_in * n_out);
    std::vector<float> col(128);
    for (int kb = 0; kb < n_in; kb += 128) {
        for (int j = 0; j < n_out; ++j) {
            for (int r = 0; r < 128; ++r) col[r] = inner[(size_t)(kb + r) * n_out + j];
            hadamard128(col.data());
            for (int r = 0; r < 128; ++r) {
                int i = kb + r;
                mid[(size_t)i * n_out + j] = col[r] * f16_to_f32(suh[i]);
            }
        }
    }
    // Apply H_n along output dimension per 128-column block and scale by svh; transpose to wt[out][in].
    std::vector<float> row(128);
    for (int i = 0; i < n_in; ++i) {
        for (int nb = 0; nb < n_out; nb += 128) {
            for (int c = 0; c < 128; ++c) row[c] = mid[(size_t)i * n_out + nb + c];
            hadamard128(row.data());
            for (int c = 0; c < 128; ++c) {
                int j = nb + c;
                wt_out[(size_t)j * n_in + i] = row[c] * f16_to_f32(svh[j]);
            }
        }
    }
}

}  // namespace xxq::exl3
