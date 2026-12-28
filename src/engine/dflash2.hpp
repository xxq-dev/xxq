// DFlash2 block-diffusion speculative drafter runtime for xxq.
// Loads a single BF16 safetensors file (+ optional sibling config.json), keeps the 5-layer
// backbone in GPU VRAM and the large selector codebooks (pred/succ) in pinned host-mapped RAM.
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <cuda_runtime.h>

namespace xxq {

struct DFlash2Config {
    int hidden_size = 2048;
    int intermediate_size = 6144;
    int vocab_size = 248320;
    int num_layers = 5;
    int num_heads = 16;
    int num_kv_heads = 2;
    int head_dim = 128;
    int sliding_window = 2048;
    int block_size = 8;
    int conv_group_size = 16;
    int selector_rank = 256;
    int selector_top_k = 16;
    int mask_token_id = 248077;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 10000000.0f;
    std::vector<int> target_layer_ids = {19, 23, 27, 31, 35};
};

class DFlash2Drafter {
public:
    DFlash2Drafter() = default;
    ~DFlash2Drafter();
    DFlash2Drafter(const DFlash2Drafter&) = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

    // `path` may be a directory containing model.safetensors (+ optional config.json)
    // or a direct path to model.safetensors (looks for sibling config.json).
    bool load(const std::string& path, int expected_hidden, int expected_vocab,
              std::string& err);
    void unload();

    bool loaded() const { return loaded_; }
    const DFlash2Config& cfg() const { return cfg_; }
    int n_taps() const { return (int)cfg_.target_layer_ids.size(); }
    int tap_ld() const { return n_taps() * cfg_.hidden_size; }
    int max_draft_w() const { return cfg_.block_size - 1; }
    int ring_cap() const { return ring_cap_; }
    int64_t ctx_len() const { return ctx_len_; }
    int64_t min_pos() const { return min_pos_; }
    size_t vram_bytes() const { return vram_bytes_; }
    size_t host_bytes() const { return host_bytes_; }

    void reset();

    // Commit `n_rows` target taps [n_rows, tap_ld] (FP32, device pointer) at positions [pos0, pos0+n_rows).
    // Automatically handles chunking for prefill (chunks <= 256) and updates ring state.
    void commit_context(const float* taps_dev, int64_t pos0, int n_rows, cudaStream_t s = 0);

    // Same as commit_context, taking BF16 taps in pageable/pinned host memory [n_rows, tap_ld].
    void commit_context_bf16_host(const uint16_t* taps_bf16_host, int64_t pos0, int n_rows,
                                  cudaStream_t s = 0);

    // Convert device FP32 rows [rows, hidden] into BF16 and scatter into a host matrix column slice
    // with row stride `dst_row_stride` BF16 elements (reuses internal taps_bf16_ scratch).
    void copy_tap_rows_bf16_to_host(const float* src_dev, uint16_t* dst_host,
                                    int dst_row_stride, int rows, int hidden, cudaStream_t s = 0);

    // Run one parallel draft pass for block [anchor, mask, ..., mask] (B = draft_w + 1 rows)
    // at positions [pos0, pos0 + B). Uses the caller's target `lm_head` callback on
    // normalized hidden states x_norm[1..B-1] (`draft_w` rows -> FP32 logits [draft_w, vocab]).
    // `anchor_emb` and `mask_emb` are FP32 [hidden_size] host vectors from target embed_tokens.
    template <typename LmHeadFn>
    void draft_block(int32_t anchor_id, const float* anchor_emb, const float* mask_emb,
                     int64_t pos0, int draft_w, LmHeadFn&& run_lm_head,
                     int32_t* out_drafts_host, cudaStream_t s = 0) {
        float* x_last = run_backbone(anchor_emb, mask_emb, pos0, draft_w, s);
        run_lm_head(x_last, draft_w, logits_dev_);
        select_drafts(anchor_id, draft_w, out_drafts_host, s);
    }

private:
    struct LayerPtrs {
        const uint16_t* attn_norm = nullptr;
        const uint16_t* ffn_norm = nullptr;
        const uint16_t* q_norm = nullptr;
        const uint16_t* k_norm = nullptr;
        const uint16_t* base_a = nullptr;
        const uint16_t* base_f = nullptr;
        const uint16_t* conv_a = nullptr;
        const uint16_t* conv_f = nullptr;
        const uint16_t* q = nullptr;
        const uint16_t* k = nullptr;
        const uint16_t* v = nullptr;
        const uint16_t* o = nullptr;
        const uint16_t* gate = nullptr;
        const uint16_t* up = nullptr;
        const uint16_t* down = nullptr;
    };

    float* run_backbone(const float* anchor_emb, const float* mask_emb,
                        int64_t pos0, int draft_w, cudaStream_t s);
    void select_drafts(int32_t anchor_id, int draft_w, int32_t* out_drafts_host, cudaStream_t s);

    bool loaded_ = false;
    DFlash2Config cfg_;
    int ring_cap_ = 0;
    int64_t ctx_len_ = 0;
    int64_t min_pos_ = 0;
    size_t vram_bytes_ = 0;
    size_t host_bytes_ = 0;

    // Single GPU slab holding all backbone BF16 weights.
    uint8_t* w_dev_ = nullptr;
    const uint16_t* fc_w_ = nullptr;
    const uint16_t* hidden_norm_w_ = nullptr;
    const uint16_t* norm_w_ = nullptr;
    const uint16_t* sel_h_w_ = nullptr;
    std::vector<LayerPtrs> layers_;

    // Host-mapped pinned BF16 selector codebooks (zero VRAM).
    uint16_t* cb_host_ = nullptr;
    uint16_t* pred_dev_ = nullptr;
    uint16_t* succ_dev_ = nullptr;

    // Sliding-window BF16 KV rings per layer: [n_layers][ring_cap][n_kv][head_dim].
    uint16_t* k_ring_ = nullptr;
    uint16_t* v_ring_ = nullptr;

    // Reusable device scratch (sized for max(kCtxChunk=256, block_size)).
    static constexpr int kCtxChunk = 256;
    uint16_t* taps_bf16_ = nullptr;
    float* ctx_f32_ = nullptr;
    uint16_t* ctx_bf16_ = nullptr;
    float* x_f32_ = nullptr;
    float* xn_f32_ = nullptr;
    uint16_t* xn_bf16_ = nullptr;
    float* dyn_f32_ = nullptr;
    float* bh_f32_ = nullptr;
    uint16_t* bh_bf16_ = nullptr;
    float* q_f32_ = nullptr;
    float* k_f32_ = nullptr;
    float* v_f32_ = nullptr;
    float* q_rot_ = nullptr;
    uint16_t* ao_bf16_ = nullptr;
    float* tmp_f32_ = nullptr;
    float* gate_f32_ = nullptr;
    float* up_f32_ = nullptr;
    uint16_t* mlp_bf16_ = nullptr;
    float* h_sel_f32_ = nullptr;
    float* logits_dev_ = nullptr;
    int32_t* cand_ids_ = nullptr;
    float* cand_lp_ = nullptr;
    int32_t* out_ids_dev_ = nullptr;
    int32_t* out_ids_pin_ = nullptr;
    float* block_emb_pin_ = nullptr;
};

}  // namespace xxq
