// Original implementation of the EXL3 mul1 trellis decoding math (format understood from the
// checkpoint specification and independent notes; no third-party code included).
#pragma once
#include <cstdint>
#include <vector>
#include "fp16.hpp"

namespace xxq::exl3 {

constexpr uint32_t kMul1 = 0x83DCD12Du;
constexpr uint16_t kKInvBits = 0x1eeeu;
constexpr uint16_t kKBiasBits = 0xc931u;
constexpr int kHad = 128;

// Tail-biting bit stream: words16 = 16*K uint16 words. K may be integer or .5 (K2 = 2*K).
inline int k2_from_words(int words16) {
    int k2 = words16 / 8;
    if (words16 % 8 != 0 || k2 < 2 || k2 > 16 || (k2 % 2 != 0 && k2 > 7))
        return 0;
    return k2;
}

inline int step_end(int k2, int t) {
    if ((k2 & 1) == 0) return (t + 1) * (k2 / 2);
    int ka = k2 / 2;
    return ((t + 1) / 2) * k2 + ((t & 1) == 0 ? ka : 0);
}

// Step -> tile input row * 16 + output column.
extern const uint8_t kPerm[256];

// All 65536 mul1 codebook values as fp16 bit patterns (lazily initialised, immutable).
const uint16_t* mul1_table_bits();
inline float mul1_value(uint16_t state) {
    return f16_to_f32(mul1_table_bits()[state]);
}

// Extract the 256 16-bit trellis states of one tile (words16 = 16*K little-endian uint16 words).
void tile_states(const uint16_t* tile, int k2, uint16_t st[256]);

// In-place normalized 128-wide Sylvester-Hadamard transform, natural order.
void hadamard128(float* v, int n_blocks = 1);
void hadamard128(double* v, int n_blocks = 1);

// Decode a trellis [kt, nt, words16] to its inner matrix fp16-valued floats,
// layout out[(16*kt_i + row_in) * (16*nt) + (16*nt_i + col_out)].
void dequant_inner(const uint16_t* trellis, int kt, int nt, int k2, float* out);

// Full rotated-basis-to-original-basis reconstruction:
//   W[in, out] = suh[in] * (H_k inner H_n)[in, out] * svh[out]
// Returns row-major output-major weights wt[out * n_in + in], matching PyTorch Linear.
void dequant_weight(const uint16_t* trellis, const uint16_t* suh, const uint16_t* svh,
                    int n_in, int n_out, int k2, float* wt_out);

}  // namespace xxq::exl3
