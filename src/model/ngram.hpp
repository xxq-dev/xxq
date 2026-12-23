// Hashed n-gram index computation and PLE trellis row decode (host side).
#pragma once
#include <cstdint>
#include <vector>

namespace xxq::ngram {

// Hashed n-gram row ids for one token at history[2] (history[0..1] are the two preceding
// eos-padded token ids). Writes (ngram_size-1)*heads_per_ngram global table row ids.
void compute_uids(const int64_t history[3], int ngram_size, int heads_per_ngram,
                  const int64_t* mult, const int64_t* offsets, const int64_t* sizes,
                  int64_t eos, std::vector<int64_t>& uids);

// Decode one trellis row (words = 1 + row_dim*K/16 little-endian uint16; words[0] = fp16 scale)
// with the per-head fp16 bias into half bit patterns (K-bit mul1 states, row_dim elements).
void decode_row(const uint16_t* words, const uint16_t* head_bias, int row_dim, int K,
                std::vector<uint16_t>& out_bits);

}  // namespace xxq::ngram
