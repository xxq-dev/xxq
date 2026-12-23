// GPU Qwen4 engine: static dense/lm_head weights in VRAM, expert LRU cache in VRAM, host
// n-gram row fetch/decode, and original CUDA kernels for the decode path.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <functional>
#include <vector>
#include <cuda_runtime_api.h>

#include "../model/weights.hpp"
#include "kv_disk.hpp"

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
                      int64_t max_context_tokens = 8192, int ram_expert_slots = 4096,
                      const std::string& kv_path = "");
    ~GpuModel();
    GpuModel(const GpuModel&) = delete;
    GpuModel& operator=(const GpuModel&) = delete;

    void reset();
    // One-token decode step at the session's current position (single-token pos0 path for now).
    GpuModelResult forward(int64_t token, const GpuModelOptions& opt = {});
    // Chunked token-loop-free prefill for prompt tokens (no logits). Requires all tokens fit in the
    // GPU KV mirror (visible <= gpu_kv_cap); callers use forward() for the final prompt token.
    void forward_prefill(const std::vector<int64_t>& tokens,
                         const std::function<void(int64_t)>& on_progress = {});
    int64_t cache_len() const { return cache_len_; }
    size_t vram_bytes_used() const { return vram_bytes_; }
    int expert_cache_slots() const { return exp_slots_; }
    bool mtp_probe_enabled() const { return mtp_probe_; }
    std::vector<float> mtp_get_last_trunk_hidden();
    std::vector<float> mtp_probe_forward(int64_t token, int64_t pos,
                                         const std::vector<float>* target_hidden);
    int expert_cache_entries() const { return exp_loaded_; }
    uint64_t expert_hits() const { return exp_hits_; }
    uint64_t expert_misses() const { return exp_misses_; }
    uint64_t ram_hits() const { return ram_hits_; }
    uint64_t ram_misses() const { return ram_misses_; }
    void reset_expert_stats() { exp_hits_ = exp_misses_ = ram_hits_ = ram_misses_ = 0; exp_load_s_ = 0.0; }
    double expert_load_seconds() const { return exp_load_s_; }
    size_t ram_cache_bytes() const { return ram_bytes_; }
    const KvDiskStore& kv_store() const { return kv_; }
    void tick_freq();
    void warm_vram_from_ram();
    void ple_prefetch_async(int64_t token);
    void drop_page_cache_for_ram_keys();
    bool ensure_kv_registered(int slot, int64_t block_needed);
    void unregister_kv_chunks();
    void release_lmhead_vram();
    void reload_lmhead_vram();
    void release_gpu_kv_mirror();
    void ensure_gpu_kv_mirror();
    void ram_release_after_copy(int rslot, int key);
    int lfu_evict_slot(std::vector<int>& prev, std::vector<int>& next, int& head, int& tail,
                       const std::vector<int>& slot_key, const std::vector<uint32_t>& freq);
    int gpu_kv_cache_tokens() const { return gpu_kv_cap_; }
    // Long-context checkpoint: saves/restores recurrent states + GPU pooled/raw QSA sidecars to a
    // host file; the KV/pooled disk files stay authoritative and must be preserved across processes
    // (set XXQ_KV_NO_RESET=1 before construction when loading).
    void save_checkpoint(const std::string& path);
    void load_checkpoint(const std::string& path);

private:
    struct LayerStateDev {
        uint16_t* conv = nullptr;  // GDN conv state [8192*4] bf16
        uint16_t* gdn = nullptr;   // GDN recurrent state [32*128*128] fp16
        // QSA planes (GPU-resident for now; disk-authoritative KV comes later)
        uint16_t* k_cache = nullptr;   // GPU mirror [gpu_kv_cap][kv_dim] fp16 (cache, disk is authoritative)
        uint16_t* v_cache = nullptr;   // GPU mirror [gpu_kv_cap][kv_dim] fp16
        uint16_t* pooled = nullptr;    // [pooled_blocks_cap][indexer_head_dim] fp16
        uint16_t* raw_block = nullptr; // [4][indexer_head_dim] fp16 (current incomplete block)
    };

    const ModelWeights& W_;
    int H_ = 4, D_ = 2048;
    int exp_slots_ = 512;
    uint64_t exp_hits_ = 0, exp_misses_ = 0, ram_hits_ = 0, ram_misses_ = 0;
    double exp_load_s_ = 0.0;
    int64_t max_context_tokens_ = 8192;
    int gpu_kv_cap_ = 8192;
    uint64_t pooled_blocks_cap_ = 0;
    int kv_dim_ = 512;
    int n_qsa_ = 0;
    std::vector<int> qsa_slot_;  // layer index -> QSA store slot (or -1)
    int exp_loaded_ = 0;
    size_t vram_bytes_ = 0;
    int64_t cache_len_ = 0;
    int64_t ple_ids_[2] = {0, 0};

    uint8_t* dense_dev_ = nullptr;
    size_t dense_size_ = 0;
    uint8_t* lmhead_dev_ = nullptr;
    size_t lmhead_size_ = 0;
    bool mirror_released_ = false;
    size_t mirror_freed_bytes_ = 0;
    bool mtp_probe_ = false;
    uint8_t* mtp_dev_ = nullptr;
    size_t mtp_size_ = 0;
    uint64_t mtp_pack_off_ = 0;
    int mtp_state_idx_ = -1;
    bool skip_kv_write_ = false;
    float* mtp_last_hidden_dev_ = nullptr;
    std::vector<float> mtp_last_stack_half_;

    uint16_t* kv_map_dev_ = nullptr;  // host-mapped KV store device pointer (RAM/Mmap backends)
    bool kv_gpu_mapped_ = false;
    std::vector<int64_t> kv_reg_blocks_;  // per QSA slot: registered block prefix for GPU mapping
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
    // O(1) expert cache: direct (layer,expert) -> slot maps and intrusive doubly-linked LRU lists.
    std::vector<int> exp_map_;        // [layers*E] slot or -1
    std::vector<int> exp_slot_mapidx_; // per slot: map index or -1
    std::vector<int> exp_prev_, exp_next_;
    int exp_head_ = -1, exp_tail_ = -1;
    std::vector<int> exp_free_;       // free slot stack
    std::vector<uint32_t> exp_freq_, ram_freq_;  // per-key access frequency (LFU-ish victim selection)
    uint64_t freq_accesses_ = 0;
    bool in_prefill_ = false;
    int ram_slots_ = 0;
    size_t ram_bytes_ = 0;
    uint8_t* ram_cache_ = nullptr;
    bool ram_pinned_ = false;
    std::vector<int> ram_map_;        // [layers*E] slot or -1
    std::vector<int> ram_slot_mapidx_;
    std::vector<int> ram_prev_, ram_next_;
    int ram_head_ = -1, ram_tail_ = -1;
    std::vector<int> ram_free_;
    std::vector<int> ram_released_;  // exclusive-cache slots pending async H2D completion
    std::vector<cudaEvent_t> ram_slot_ev_;
    int ram_pin_layers_ = 0;
    std::vector<uint8_t> ram_protected_;
    // Pinned staging ring for async expert H2D copies on aux_stream_.
    static constexpr int kPinRingSlots = 8;
    uint8_t* pin_ring_ = nullptr;
    int pin_ring_next_ = 0;
    std::vector<cudaEvent_t> pin_ring_ev_;
    std::vector<uint8_t> pin_ring_busy_;
    cudaStream_t aux_stream_ = nullptr;
    cudaEvent_t route_kernel_ev_ = nullptr;
    cudaEvent_t route_copy_ev_ = nullptr;
    int odirect_fd_ = -1;
    uint8_t* route_pin_ = nullptr;  // 64 B pinned host buffer for router sel+weights
    void* route_map_host_ = nullptr;   // 256 B mapped pinned router output + completion flag
    uint8_t* route_map_dev_ = nullptr;
    bool expert_copies_pending_ = false;
    std::vector<cudaEvent_t> expert_copy_ev_;

    // Disk-authoritative QSA KV store + host gather/upload staging.
    KvDiskStore kv_;
    std::vector<uint16_t*> kv_tmp_dev_;    // per QSA slot [2*kv_dim] halfs (K then V)
    std::vector<uint16_t*> kv_tmp_pin_;    // pinned mirror of kv_tmp_dev_
    std::vector<uint16_t*> pooled_tmp_dev_;
    std::vector<uint16_t*> pooled_tmp_pin_;
    std::vector<int64_t> pooled_pending_block_;
    int64_t kv_deferred_pos_ = -1;         // GPU-cached token whose disk append is deferred to flush
    int gather_cap_tokens_ = 0;
    uint16_t* gather_k_dev_ = nullptr;
    uint16_t* gather_v_dev_ = nullptr;
    uint16_t* gather_k_pin_ = nullptr;
    uint16_t* gather_v_pin_ = nullptr;
    int32_t* indices_pin_ = nullptr;       // pinned int32 staging for sparse indices
    int32_t* ntok_dev_ = nullptr;          // 1-int device scratch for batched decode attention
    // Long-context prefill layer KV staging (one full-attention layer at a time; freed after prefill).
    uint16_t* pref_k_ = nullptr;
    uint16_t* pref_v_ = nullptr;
    int64_t pref_kv_cap_ = 0;

    void upload_sections();
    void alloc_state();
    float* alloc_f32(int n);
    uint8_t* tensor_dev_ptr(const TensorRef& t) const;
    const uint16_t* tensor_dev_u16(const TensorRef& t) const;
    const uint16_t* exl3_ptr(const std::string& section, uint64_t abs_off) const;
    uint8_t* expert_slot_base(int layer, int expert);
    void sync_expert_copies();
    void finish_expert_copies(int layer_idx);
    void pread_expert_record(void* dst, size_t n, uint64_t off);
    void init_expert_cache_meta();
    void init_ram_cache_meta();
    void gemv_exl3_ptrs(const uint16_t* tr, const uint16_t* suh, const uint16_t* svh, int kt, int nt,
                        int words16, const float* x, float* y, int round_half_out);
    void gemv_exl3_dense(const Exl3Ref& r, const std::string& section, const float* x, float* y,
                         int round_half_out);

    void ple_prepare_emb(int64_t token, float* emb_dev);
    void hc_mix_gpu(const HCWeights& hc, const float* streams, bool combine, float* post_dev,
                    float* mixed_dev);
    void gemv_exl3_dense_rows(const Exl3Ref& r, const std::string& section, const float* x, int m,
                              float* y, bool round_out);
    void hc_mix_prefill(const HCWeights& hc, const float* streams_batch, bool combine,
                        float* post_batch, float* mixed_batch, int m);
    void gdn_layer_prefill(const LayerWeights& lw, LayerStateDev& ls, const float* mixed_batch,
                           int m, float* out_batch);
    void qsa_layer_prefill(const LayerWeights& lw, LayerStateDev& ls, const float* mixed_batch,
                           int m, int64_t pos0, float* out_batch, bool load_prior_kv,
                           bool force_long = false);
    void moe_layer_prefill(const LayerWeights& lw, int layer_idx, const float* x_batch, int m,
                           float* out_batch);
    void ensure_prefill_kv(int64_t tokens);
    void free_prefill_kv();
    void resize_expert_cache(int new_slots);
    void ple_prepare_emb_batch(const int64_t* tokens, int m, float* emb_dev);
    void ple_prefill(const float* ple_emb, int m, float* streams_batch);
    void gdn_layer_gpu(const LayerWeights& lw, LayerStateDev& ls, const float* x_half, float* out);
    void qsa_layer_gpu(const LayerWeights& lw, LayerStateDev& ls, const float* x_half, int64_t pos,
                       float* out);
    void gather_qsa_kv_to_device(int slot, const int32_t* tokens, int n_tokens);
    void flush_kv_disk();
    void moe_layer_gpu(const LayerWeights& lw, int layer_idx, const float* x_half, float* out,
                       std::vector<int32_t>* sel_out);
};

}  // namespace xxq
