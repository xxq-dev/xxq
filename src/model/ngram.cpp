#include "ngram.hpp"

#include <stdexcept>

#include "../quant/exl3.hpp"
#include "../quant/fp16.hpp"

namespace xxq::ngram {

void compute_uids(const int64_t history[3], int ngram_size, int heads_per_ngram,
                  const int64_t* mult, const int64_t* offsets, const int64_t* sizes,
                  int64_t eos, std::vector<int64_t>& uids) {
    int num_heads = (ngram_size - 1) * heads_per_ngram;
    uids.assign((size_t)num_heads, 0);
    int64_t shifted[3] = {history[2], eos, eos};
    int prev_eos = -1;
    if (history[1] == eos) prev_eos = 1;
    else if (history[0] == eos) prev_eos = 0;
    int seg_start = prev_eos + 1;
    for (int s = 1; s < ngram_size; ++s) {
        bool valid = (2 - seg_start >= s) && (2 - s >= 0);
        shifted[s] = valid ? history[2 - s] : eos;
    }
    for (int ng = 2; ng <= ngram_size; ++ng) {
        uint64_t mixed = (uint64_t)shifted[0] * (uint64_t)mult[0];
        for (int p = 1; p < ng; ++p)
            mixed ^= (uint64_t)shifted[p] * (uint64_t)mult[p];
        int lo = (ng - 2) * heads_per_ngram;
        int hi = lo + heads_per_ngram;
        for (int h = lo; h < hi; ++h) {
            int64_t m = (int64_t)mixed % sizes[h];
            if (m < 0) m += sizes[h];
            uids[(size_t)h] = m + offsets[h];
        }
    }
}

void decode_row(const uint16_t* words, const uint16_t* head_bias, int row_dim, int K,
                std::vector<uint16_t>& out_bits) {
    out_bits.resize((size_t)row_dim);
    const float scale = f16_to_f32(words[0]);
    const uint16_t* cb = exl3::mul1_table_bits();
    for (int i = 0; i < row_dim; ++i) {
        uint32_t state = 0;
        for (int m = 0; m < 16; ++m) {
            int pos = i - m / K;
            if (pos < 0) pos += row_dim;
            int sb = pos * K + m % K;
            uint32_t bit = (words[1 + (sb >> 4)] >> (sb & 15)) & 1;
            state |= bit << m;
        }
        float v = f16_to_f32(cb[state]) * scale;
        float b = f16_to_f32(head_bias[i]);
        out_bits[(size_t)i] = f16_from_f32(v + b);
    }
}

}  // namespace xxq::ngram
