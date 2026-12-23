// GPU Qwen4 engine: static dense/lm_head weights in VRAM, expert LRU cache in VRAM, host
// n-gram row fetch/decode, and original CUDA kernels for the decode path.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "../model/weights.hpp"

namespace xxq {

struct GpuTraceLayer {
    std::vector<float> attn_in, attn_post, attn_out;
    std::vector<float> mlp_in, mlp_post, mlp_out;
    std::vector<int32_t> moe_sel;
    std::vector<float> streams;
};
struct GpuTrace {
    bool enabled = false;
    std::vector<float> embed, streams_ple;
    std::vector<GpuTraceLayer> layers;
    std::vector<float> final_mixed;
};
struct GpuModelOptions {
    bool trace = false;
    bool compute_logits = true;
};
struct GpuModelResult {
    std::vector<float> logits;
    std::vector<int64_t> logits_rows;  // empty => full vocab
    GpuTrace trace;
};

class GpuModel {
public:
    explicit GpuModel(const ModelWeights& w, int expert_cache_slots = 512,
                      int64_t max_context_tokens = 8192, int ram_expert_slots = 4096);
    ~GpuModel();
    GpuModel(const GpuModel&) = delete;
    GpuModel& operator=(const GpuModel&) = delete;

    void reset();
    // One-token decode step at the session's current position (single-token pos0 path for now).
    GpuModelResult forward(int64_t token, const GpuModelOptions& opt = {});
    int64_t cache_len() const { return cache_len_; }
    size_t vram_bytes_used() const { return vram_bytes_; }
    int expert_cache_slots() const { return exp_slots_; }
    int expert_cache_entries() const { return exp_loaded_; }
    uint64_t expert_hits() const { return exp_hits_; }
    uint64_t expert_misses() const { return exp_misses_; }
    uint64_t ram_hits() const { return ram_hits_; }
    uint64_t ram_misses() const { return ram_misses_; }
    void reset_expert_stats() { exp_hits_ = exp_misses_ = ram_hits_ = ram_misses_ = 0; exp_load_s_ = 0.0; }
    double expert_load_seconds() const { return exp_load_s_; }
    size_t ram_cache_bytes() const { return ram_bytes_; }

private:
    struct LayerStateDev {
        uint16_t* conv = nullptr;  // GDN conv state [8192*4] bf16
        uint16_t* gdn = nullptr;   // GDN recurrent state [32*128*128] fp16
        // QSA planes (GPU-resident for now; disk-authoritative KV comes later)
        uint16_t* k_cache = nullptr;   // [max_context][kv_heads*head_dim] fp16
        uint16_t* v_cache = nullptr;   // [max_context][kv_heads*head_dim] fp16
        uint16_t* pooled = nullptr;    // [pooled_blocks_cap][indexer_head_dim] fp16
        uint16_t* raw_block = nullptr; // [4][indexer_head_dim] fp16 (current incomplete block)
    };

    const ModelWeights& W_;
    int H_ = 4, D_ = 2048;
    int exp_slots_ = 512;
    uint64_t exp_hits_ = 0, exp_misses_ = 0, ram_hits_ = 0, ram_misses_ = 0;
    double exp_load_s_ = 0.0;
    int64_t max_context_tokens_ = 8192;
    uint64_t pooled_blocks_cap_ = 0;
    int kv_dim_ = 512;
    int exp_loaded_ = 0;
    size_t vram_bytes_ = 0;
    int64_t cache_len_ = 0;
    int64_t ple_ids_[2] = {0, 0};

    uint8_t* dense_dev_ = nullptr;
    size_t dense_size_ = 0;
    uint8_t* lmhead_dev_ = nullptr;
    size_t lmhead_size_ = 0;

    float* arena_ = nullptr;
    size_t arena_floats_ = 0;
    size_t arena_used_ = 0;

    uint16_t* exl3_ws_ = nullptr;  // 8 * max n_in half workspace
    size_t exl3_ws_bytes_ = 0;

    float* inv_freq_dev_ = nullptr;
    int inv_freq_len_ = 0;

    uint16_t* ple_conv_state_ = nullptr;

    std::vector<LayerStateDev> state_dev_;

    // Expert LRU cache: each VRAM slot and each host RAM slot holds one 1,589,248-byte record.
    uint8_t* exp_cache_dev_ = nullptr;
    uint64_t exp_record_size_ = 0;
    std::vector<uint8_t> exp_staging_;
    std::vector<int64_t> exp_keys_;   // -1 empty
    std::vector<int64_t> exp_lru_;    // most-recent first
    int ram_slots_ = 0;
    size_t ram_bytes_ = 0;
    uint8_t* ram_cache_ = nullptr;
    std::vector<int64_t> ram_keys_;
    std::vector<int64_t> ram_lru_;
    uint8_t* pin_stage_ = nullptr;
    uint8_t* route_pin_ = nullptr;  // 64 B pinned host buffer for router sel+weights

    void upload_sections();
    void alloc_state();
    float* alloc_f32(int n);
    uint8_t* tensor_dev_ptr(const TensorRef& t) const;
    const uint16_t* tensor_dev_u16(const TensorRef& t) const;
    const uint16_t* exl3_ptr(const std::string& section, uint64_t abs_off) const;
    uint8_t* expert_slot_base(int layer, int expert);
    void gemv_exl3_ptrs(const uint16_t* tr, const uint16_t* suh, const uint16_t* svh, int kt, int nt,
                        int words16, const float* x, float* y, int round_half_out);
    void gemv_exl3_dense(const Exl3Ref& r, const std::string& section, const float* x, float* y,
                         int round_half_out);

    void ple_prepare_emb(int64_t token, float* emb_dev);
    void hc_mix_gpu(const HCWeights& hc, const float* streams, bool combine, float* post_dev,
                    float* mixed_dev);
    void gdn_layer_gpu(const LayerWeights& lw, LayerStateDev& ls, const float* x_half, float* out);
    void qsa_layer_gpu(const LayerWeights& lw, LayerStateDev& ls, const float* x_half, int64_t pos,
                       float* out);
    void moe_layer_gpu(const LayerWeights& lw, int layer_idx, const float* x_half, float* out,
                       std::vector<int32_t>* sel_out);
};

}  // namespace xxq
