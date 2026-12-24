// CPU reference forward for the Qwen4 model.
//
// This is the slow, original-semantics oracle used to validate CUDA kernels and the decode
// engine.  It executes one token at a time against a persistent session state (GDN recurrence,
// PLE conv, QSA K/V/indexer planes).  Weight matrices are consumed in the EXL3 rotated domain
// (same algebra as the CUDA GEMV: x' = H_k(x * suh) / sqrt(128), inner tile dot, H_n / sqrt(128)
// * svh), so no reconstructed full-precision matrix is ever materialised and memory is bounded by
// one output 128-column block per worker thread.
//
// Rounding boundaries mirror the model's device path and are documented where they occur:
//   * half/bf16 rounding at tensor materialisation (fp16 weights and activations, bf16 for the
//     GDN conv stream and beta, bf16 round-toward-zero for the GDN recurrent output)
//   * fp32 accumulation for GEMV, RMSNorm, attention and routing
//   * fp32 transcendentals modelled with libm expf/log1pf then rounded at half/bf16 boundaries.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "../model/weights.hpp"

namespace xxq {

struct CpuRefLayerTrace {
    std::vector<float> attn_in;    // D, half-valued input to the attention/GDN sublayer
    std::vector<float> attn_post;  // H, fp32 residual injection gate
    std::vector<float> attn_out;   // D, fp32 sublayer output (before residual apply)
    std::vector<float> mlp_in;     // D, half-valued input to the MoE
    std::vector<float> mlp_post;   // H, fp32 residual injection gate
    std::vector<float> mlp_out;    // D, fp32 MoE output
    std::vector<int32_t> moe_sel;  // K selected expert ids in router order
    std::vector<float> streams;    // H*D, fp32 streams after block
};

struct CpuRefTrace {
    bool enabled = false;
    std::vector<float> embed;        // D, fp32 from BF16 embedding row
    std::vector<float> streams_ple;  // H*D, after PLE (or after expand when no PLE)
    std::vector<CpuRefLayerTrace> layers;
    std::vector<float> final_mixed;  // D, half-valued pre-head mixer output
};

struct CpuRefOptions {
    bool compute_logits = true;
    bool trace = false;
    std::vector<int64_t> logits_subset;  // empty => all vocab rows (in natural order)
    int threads = 0;                     // 0 => min(8, hardware concurrency)
    int stop_after_layer = -1;           // debug: stop after this 0-based block (skip head)
};

struct CpuRefResult {
    std::vector<float> logits;       // full or subset order, half-rounded values as floats
    std::vector<int64_t> logits_rows;  // empty => full vocab in natural order; else subset rows
    CpuRefTrace trace;
};

struct CpuRefPleState {
    std::vector<uint16_t> conv_state;  // [hc * D][9] fp16 bits
    int64_t ids[2] = {0, 0};
};

struct CpuRefLayerState {
    bool is_full = false;
    // GDN (linear_attention layers)
    std::vector<uint16_t> conv_state;  // [8192][4] bf16 bits
    std::vector<uint16_t> gdn_state;   // [32][128][128] fp16 bits
    // QSA (full_attention layers)
    std::vector<uint16_t> k_cache;  // [tokens][2][256] fp16 bits
    std::vector<uint16_t> v_cache;  // [tokens][2][256] fp16 bits
    std::vector<uint16_t> raw_k;    // [tokens][128] fp16 bits
    std::vector<uint16_t> pooled;   // [tokens/4][128] fp16 bits
};

struct CpuRefSession {
    int64_t cache_len = 0;
    CpuRefPleState ple;
    std::vector<CpuRefLayerState> layers;
};

class CpuReference {
public:
    explicit CpuReference(const ModelWeights& w, int threads = 0);
    void reset(CpuRefSession& st) const;
    // Process one token at absolute position st.cache_len.
    CpuRefResult forward(CpuRefSession& st, int64_t token, const CpuRefOptions& opt = {}) const;
    // Process a prompt left-to-right; logits/trace returned for the final token only.
    CpuRefResult forward_tokens(CpuRefSession& st, const std::vector<int64_t>& tokens,
                                const CpuRefOptions& opt = {}) const;
    const ModelWeights& weights() const { return W_; }
    int threads() const { return threads_; }

private:
    const ModelWeights& W_;
    int threads_;
    int H_ = 4;
    int D_ = 2048;
    std::vector<float> inv_freq_;  // length rotary_dim / 2
};

// Helpers exposed for unit tests.
namespace cpuref {

// Hashed n-gram indices for one token from a 3-entry history (eos-padded at sequence start).
void ngram_uids(const int64_t history[3], int ngram_size, int heads_per_ngram,
                const int64_t* mult, const int64_t* offsets, const int64_t* sizes,
                int64_t eos, std::vector<int64_t>& uids);

// Decode one PLE trellis row (words = 1 + row_dim*K/16) into half bit patterns + head bias.
// words[0] is the fp16 row scale; head_bias points to 128 F16 bias bits for this head.
void decode_ple_row(const uint16_t* words, const uint16_t* head_bias, int row_dim, int K,
                    std::vector<uint16_t>& out_bits);

// Plain (unscaled) Walsh-Hadamard transform, natural order, in place.
void hadamard_plain(float* v, int n);

// QSA token selection from roped indexer query bits and pooled block key bits.
// visible = number of cached tokens visible to the query (pos + 1); nb = visible / cr.
void qsa_select_tokens_bits(const std::vector<uint16_t>& q_idx_bits,
                            const std::vector<uint16_t>& pooled_bits, int64_t nb,
                            int64_t visible, int cr, int ih, int id, int block_topk,
                            std::vector<int>& tokens);

// MoE std-router top-k + softmax weights; weights are half-rounded values as floats.
void moe_route_logits(const std::vector<float>& logits, int K, std::vector<int>& sel,
                      std::vector<float>& weights_half);

// GatedResidual fp32 reference mix (wraps the internal implementation for tests).
void gated_residual_mix_ref(const ModelWeights& W, const HCWeights& hc,
                            const std::vector<float>& streams, int H, int D, float eps, int threads,
                            std::vector<float>& post, std::vector<float>& mixed);

}  // namespace cpuref

// Write a simple binary trace for GPU parity tests (magic XXQREF01):
//   i64 token, i32 n_layers, D, H, n_logits, has_final, has_rows, moe_k;
//   if has_rows: n_logits * i64 logit row ids;
//   if trace: f32 embed[D], streams_ple[H*D], per layer f32
//     attn_in[D], attn_post[H], attn_out[D], mlp_in[D], mlp_post[H], mlp_out[D],
//     i32 moe_sel[moe_k], f32 streams[H*D],
//     then final_mixed[D] if has_final;
//   then logits[n_logits] f32.
void save_cpu_ref_trace(const std::string& path, int64_t token, const ModelConfig& cfg,
                        const CpuRefResult& res);

}  // namespace xxq
