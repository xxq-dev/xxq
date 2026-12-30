// GPU Qwen4 engine: static dense/lm_head weights in VRAM, expert LRU cache in VRAM, host
// n-gram row fetch/decode, and original CUDA kernels for the decode path.
#pragma once
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <functional>
#include <thread>
#include <vector>
#include <condition_variable>
#include <mutex>
#include <cuda_runtime_api.h>

#include "../model/weights.hpp"
#include "options.hpp"
#include "kv_disk.hpp"
#include "expert_forecast.hpp"
#include "dflash2.hpp"

namespace xxq {
namespace vision { struct EncodedImage; }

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
    bool argmax_only = false;  // greedy sampling: return argmax token instead of vocab logits
};
struct GpuModelResult {
    std::vector<float> logits;
    std::vector<int64_t> logits_rows;  // empty => full vocab
    int32_t argmax_token = -1;
    GpuTrace trace;
};
struct SpecRoundOutput {
    std::vector<int64_t> tokens;  // A accepted drafts + 1 correction/bonus token
    int accepted = 0;
    int drafted = 0;
    double draft_ms = 0.0, verify_ms = 0.0, repair_ms = 0.0;
};

class GpuModel {
public:
    explicit GpuModel(const ModelWeights& w, const EngineOptions& opts);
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
    int ram_cache_slots() const { return ram_slots_; }
    void print_cache_summary() const;
    bool kv_q8_enabled() const { return kv_q8_; }
    bool mtp_probe_enabled() const { return mtp_probe_; }
    bool mtp_spec_enabled() const { return mtp_spec_; }
    bool dflash2_enabled() const { return dflash2_.loaded(); }
    int dflash2_max_draft_w() const { return dflash2_.loaded() ? dflash2_.max_draft_w() : 0; }
    int64_t mtp_length() const { return mtp_len_; }
    std::vector<float> mtp_get_last_trunk_hidden();
    std::vector<float> mtp_probe_forward(int64_t token, int64_t pos,
                                         const std::vector<float>* target_hidden);
    // One exact greedy speculative round: pending_token is the already-sampled token to process
    // next at target position cache_len(). Drafts up to draft_w tokens with the MTP head, verifies
    // them in one batched target forward, repairs state to the accepted prefix, and returns the
    // emitted tokens (accepted drafts + correction/bonus). Requires MTP speculative mode.
    SpecRoundOutput forward_spec_greedy_round(int64_t pending_token, int draft_w);
    // Same exact greedy speculative contract using the DFlash2 block-diffusion drafter.
    SpecRoundOutput forward_dflash2_greedy_round(int64_t pending_token, int draft_w);
    // Diagnostic/qualified batch verification path (commits all tokens without rollback).
    void commit_verify_greedy(const std::vector<int64_t>& tokens, std::vector<int32_t>& argmax_out);
    int expert_cache_entries() const { return exp_loaded_; }
    uint64_t expert_hits() const { return exp_hits_; }
    uint64_t expert_misses() const { return exp_misses_; }
    uint64_t ram_hits() const { return ram_hits_; }
    uint64_t ram_misses() const { return ram_misses_; }
    bool forecaster_loaded() const { return forecaster_.loaded(); }
    uint64_t forecaster_windows() const { return forecaster_.windows_processed(); }
    double forecaster_last_ms() const { return forecaster_.last_ms(); }
    void reset_expert_stats() { exp_hits_ = exp_misses_ = ram_hits_ = ram_misses_ = 0; exp_load_s_ = 0.0; }
    double expert_load_seconds() const { return exp_load_s_; }
    size_t ram_cache_bytes() const { return ram_bytes_; }
    const KvDiskStore& kv_store() const { return kv_; }
    bool check_ram_headroom(int64_t needed_tokens, std::string& err_out) const;
    void note_kv_hwm(int64_t tokens);
    void tick_freq();
    void warm_vram_from_ram();
    void fill_expert_cache_missing();
    void ple_prefetch_async(int64_t token);
    void drop_page_cache_for_ram_keys();
    bool ensure_kv_registered(int slot, int64_t block_needed);
    void unregister_kv_chunks();
    void release_lmhead_vram();
    void reload_lmhead_vram();
    void start_lmhead_host_prefetch();
    void release_gpu_kv_mirror();
    void ensure_gpu_kv_mirror();
    void ram_release_after_copy(int rslot, int key);
    int lfu_evict_slot(std::vector<int>& prev, std::vector<int>& next, int& head, int& tail,
                       const std::vector<int>& slot_key, const std::vector<uint32_t>& freq,
                       int protect_layer, int num_experts);
    int ram_find_victim(int layer = -1) const;
    int gpu_kv_cache_tokens() const { return gpu_kv_cap_; }
    // Long-context checkpoint: saves/restores recurrent states + GPU pooled/raw QSA sidecars to a
    // host file; the KV/pooled disk files stay authoritative and must be preserved across processes
    // (set XXQ_KV_NO_RESET=1 before construction when loading).
    void save_checkpoint(const std::string& path);
    void load_checkpoint(const std::string& path);
    struct VisionSpan {
        int64_t pos_start = 0;
        int n_rows = 0;
        int64_t row_start = 0;
    };
    bool has_vision_model() const;
    bool encode_image_file(const std::string& path, vision::EncodedImage& out, std::string& err);
    void set_vision_context(std::vector<float> rows, std::vector<VisionSpan> spans,
                            const std::vector<int32_t>& mrope, int64_t mrope_cells);
    void clear_vision_context();
    int64_t vision_max_pixels() const { return vision_max_pixels_; }

private:
    struct LayerStateDev {
        uint16_t* conv = nullptr;  // GDN conv state [8192*4] bf16
        uint16_t* gdn = nullptr;   // GDN recurrent state [32*128*128] fp16
        // QSA planes (GPU-resident for now; disk-authoritative KV comes later)
        uint16_t* k_cache = nullptr;   // GPU mirror [gpu_kv_cap][kv_dim] fp16 (cache, disk is authoritative)
        uint16_t* v_cache = nullptr;   // GPU mirror [gpu_kv_cap][kv_dim] fp16
        int8_t* kq_cache = nullptr;    // opt-in q8 mirror [gpu_kv_cap][kv_dim] int8
        int8_t* vq_cache = nullptr;
        uint16_t* kq_scale = nullptr;  // opt-in q8 scales [gpu_kv_cap][kv_heads*8] f16
        uint16_t* vq_scale = nullptr;
        uint16_t* pooled = nullptr;    // [pooled_blocks_cap][indexer_head_dim] fp16
        uint16_t* raw_block = nullptr; // [4][indexer_head_dim] fp16 (current incomplete block)
    };

    const ModelWeights& W_;
    EngineOptions opts_;
    int H_ = 4, D_ = 2048;
    int exp_slots_ = 512;
    uint64_t exp_hits_ = 0, exp_misses_ = 0, ram_hits_ = 0, ram_misses_ = 0;
    double exp_load_s_ = 0.0;
    int64_t max_context_tokens_ = 8192;
    int gpu_kv_cap_ = 8192;
    uint64_t pooled_blocks_cap_ = 0;
    int kv_dim_ = 512;
    int kv_heads_ = 2;
    int kv_scale_count_ = 16;  // q8: kv_heads * 8 f32 scales per token per tensor
    bool kv_q8_ = false;
    bool hc_tc_ = false;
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
    // Host mirror of lm_head, filled asynchronously while a prefill runs so reloading the VRAM
    // copy after releasing it for the prefill arena is a single pinned H2D copy.
    uint8_t* lmhead_host_ = nullptr;
    bool lmhead_host_pinned_ = false;
    bool lmhead_host_ready_ = false;
    std::string lmhead_host_err_;
    std::thread lmhead_host_thread_;
    bool mirror_released_ = false;
    size_t mirror_freed_bytes_ = 0;
    bool mtp_probe_ = false;
    uint8_t* mtp_dev_ = nullptr;
    size_t mtp_size_ = 0;
    int mtp_state_idx_ = -1;
    bool skip_kv_write_ = false;
    float* mtp_last_hidden_dev_ = nullptr;
    std::vector<float> mtp_last_stack_half_;

    // --- MTP speculative-decoding state (draft KV on host-mapped planar storage + small helpers) ---
    bool mtp_spec_ = false;
    int64_t mtp_len_ = 0;                  // logical MTP positions prepped (should equal cache_len_)
    uint8_t* mtp_kv_host_ = nullptr;       // anonymous mmap max_context*2 KiB, planar blocks
    uint16_t* mtp_kv_dev_ = nullptr;       // UVA device pointer (equals host ptr after registration)
    int64_t mtp_kv_max_blocks_ = 0;
    int64_t mtp_kv_reg_blocks_ = 0;
    int64_t mtp_kv_block_bytes_ = 8192;
    int64_t mtp_kv_chunk_blocks_ = 2048;
    size_t mtp_kv_bytes_ = 0;
    bool mtp_kv_uva_ok_ = false;
    float* target_last_hidden_dev_ = nullptr;  // [hc_dim] half-rounded trunk stack of last processed token
    float* mtp_stack_prev_dev_ = nullptr;      // [hc_dim] previous draft output stack
    float* mtp_stack_cur_dev_ = nullptr;       // [hc_dim] current draft output stack
    std::vector<int> gdn_layer_ord_;           // layer -> GDN ordinal (for replay buffer)
    int n_gdn_layers_ = 0;
    float* verify_hidden_dev_ = nullptr;       // [max_verify][hc_dim]
    float* verify_gdn_mixed_ = nullptr;        // [n_gdn][max_verify][D]
    float* verify_ple_normed_ = nullptr;       // [max_verify][hc_dim]
    uint8_t* snap_gdn_ = nullptr;              // device snapshot of all GDN conv+gdn state
    size_t snap_gdn_bytes_ = 0;
    uint16_t* snap_ple_ = nullptr;             // device snapshot of PLE conv state
    size_t snap_ple_bytes_ = 0;
    uint16_t* snap_qsa_raw_ = nullptr;         // per QSA slot raw_block snapshot [n_qsa][4*id]
    uint16_t* verify_qsa_raw_ = nullptr;       // [n_qsa][max_verify][id] captured raw rows
    int32_t* verify_sel_pin_ = nullptr;        // pinned host route selections [max_verify*K]
    float* verify_rw_pin_ = nullptr;           // pinned host route weights [max_verify*K]
    bool verify_buffers_allocated_ = false;
    int max_verify_rows_ = 8;
    bool mtp_prep_for_forward_ = true;
    int64_t ple_ids_before_verify_[2] = {0, 0};

    uint16_t* kv_map_dev_ = nullptr;  // host-mapped KV store device pointer (RAM/Mmap backends)
    bool kv_gpu_mapped_ = false;
    std::vector<int64_t> kv_reg_blocks_;  // per QSA slot: registered block prefix for GPU mapping
    float* arena_ = nullptr;
    size_t arena_floats_ = 0;
    size_t arena_used_ = 0;

    uint16_t* exl3_ws_ = nullptr;  // 8 * max n_in half workspace
    size_t exl3_ws_bytes_ = 0;
    uint8_t* exl3_preh_dev_ = nullptr;
    size_t exl3_preh_bytes_ = 0;
    uint16_t* exl3_multi_ws_ = nullptr;  // fixed 8-row multi-row exact GEMV workspace
    size_t exl3_multi_ws_bytes_ = 0;
    float* argmax_scratch_ = nullptr;    // [argmax_capacity_rows_ * kArgmaxBlocks * 2] floats/ints
    int32_t* argmax_out_dev_ = nullptr;  // [argmax_capacity_rows_] device argmax results
    int32_t* argmax_pin_ = nullptr;      // pinned host [argmax_capacity_rows_] argmax results
    int argmax_capacity_rows_ = 0;

    float* inv_freq_dev_ = nullptr;
    int inv_freq_len_ = 0;

    uint16_t* ple_conv_state_ = nullptr;
    // Tensor-core HC scratch (fixed H=4,D=2048,rank=256; m_sub<=640).  // [640][8192] f16      // [640][256] f16
    uint16_t* hc_down16_ = nullptr;    // [256][8192] f16 scratch weights
    uint16_t* hc_up16_ = nullptr;      // [8192][256] f16 scratch weights

    std::vector<LayerStateDev> state_dev_;

    // Per-layer packed expert cache: each layer stores its experts at that layer's exact record
    // size (GGUF layers mix quant types, so uniform max-sized slots would waste ~1.7 GB). Both
    // tiers share the layer record-size table and partition slot counts per layer.
    uint8_t* exp_cache_dev_ = nullptr;
    uint64_t exp_record_size_ = 0;
    size_t exp_cache_bytes_ = 0;
    bool packed_experts_ = false;              // GGUF per-layer packed record sizes
    std::vector<size_t> layer_rec_;            // [layers] record bytes per layer
    std::vector<int> exp_layer_slots_, exp_layer_off_;   // [layers], [layers+1] global slot ids
    std::vector<size_t> exp_layer_byte_off_;   // [layers+1] byte offsets in exp_cache_dev_
    std::vector<int> exp_slot_layer_;          // [exp_slots_] owning layer per slot
    std::vector<std::vector<int>> exp_free_layers_;  // per-layer free slot stacks
    int exp_free_total_ = 0;
    std::vector<int> exp_map_;        // [layers*E] slot or -1
    std::vector<int> exp_slot_mapidx_; // per slot: map index or -1
    std::vector<int> exp_prev_, exp_next_;
    int exp_head_ = -1, exp_tail_ = -1;
    std::vector<uint32_t> exp_freq_, ram_freq_;  // per-key access frequency (LFU-ish victim selection)
    uint64_t freq_accesses_ = 0;
    bool in_prefill_ = false;
    bool prefill_ram_fill_ = false;  // populate host RAM expert cache only on the last prefill pass
    int ram_slots_ = 0;
    size_t ram_bytes_ = 0;
    uint8_t* ram_cache_ = nullptr;
    bool ram_pinned_ = false;
    std::vector<int> ram_layer_slots_, ram_layer_off_;
    std::vector<size_t> ram_layer_byte_off_;
    std::vector<int> ram_slot_layer_;
    std::vector<std::vector<int>> ram_free_layers_;
    int ram_free_total_ = 0;
    std::vector<int> ram_map_;        // [layers*E] slot or -1
    std::vector<int> ram_slot_mapidx_;
    std::vector<int> ram_prev_, ram_next_;
    int ram_head_ = -1, ram_tail_ = -1;
    std::vector<int> zc_pin_slots_;  // RAM slots referenced by pending zero-copy kernels
    uint8_t* demote_buf_a_ = nullptr;
    uint8_t* demote_buf_b_ = nullptr;
    cudaEvent_t demote_ev_ = nullptr;
    bool demote_ev_pending_ = false;
    std::vector<int> ram_released_;  // exclusive-cache slots pending async H2D completion
    std::vector<cudaEvent_t> ram_slot_ev_;
    int ram_pin_layers_ = 0;
    std::vector<uint8_t> ram_protected_;
    std::vector<uint8_t> prefill_admit_;
    std::vector<uint8_t> prefill_admit_done_;
    std::vector<uint32_t> prefill_counts_;
    int prefill_admit_n_ = 0;
    bool prefill_track_counts_ = false;
    bool prefill_defer_fill_ = false;
    // Pinned staging ring for async expert H2D copies on aux_stream_.
    static constexpr int kPinRingSlots = 8;
    uint8_t* pin_ring_ = nullptr;
    int pin_ring_next_ = 0;
    std::vector<cudaEvent_t> pin_ring_ev_;
    std::vector<uint8_t> pin_ring_busy_;
    // Decode decode-phase batched host prefetch staging (K<=8 selected experts per layer).
    uint8_t* exp_stage_buf_ = nullptr;
    bool exp_stage_pinned_ = false;
    // VRAM staging for per-layer RAM-resident expert H2D copies (decode); GPU reads the staged
    // copy at VRAM bandwidth instead of streaming pointed-to host memory through the SMs.
    uint8_t* decode_stage_dev_ = nullptr;
    int decode_stage_slot_ = 0;
    static constexpr int kDecodeStageSlots = 8;
    static constexpr int kExpStageSlots = 32;
    struct ExpStageEntry { int layer = -1; int expert = -1; };
    ExpStageEntry exp_stage_meta_[kExpStageSlots];
    int exp_stage_count_ = 0;
    cudaStream_t aux_stream_ = nullptr;
    cudaEvent_t route_kernel_ev_ = nullptr;
    cudaEvent_t route_copy_ev_ = nullptr;
    std::vector<int> odirect_fds_;
    uint8_t* exp_bounce_ = nullptr;
    size_t exp_bounce_size_ = 0;
    void* moe_preh_pin_ = nullptr;
    size_t moe_preh_pin_bytes_ = 0;
    void* vision_ws_ = nullptr;
    size_t vision_ws_bytes_ = 0;
    void* vision_weight_cache_ = nullptr;
    size_t vision_weight_cache_bytes_ = 0;
    bool vision_weight_cache_failed_ = false;
    // Long-prefill background host prefetch: final-layout records for one layer.
    uint8_t* exp_prefetch_buf_ = nullptr;
    uint8_t* exp_prefetch_buf2_ = nullptr;
    uint8_t* exp_prefetch_ready_buf_ = nullptr;
    uint8_t* exp_prefetch_dst_buf_ = nullptr;
    bool exp_prefetch_pinned_ = false;
    uint8_t* exp_prefetch_bounce_ = nullptr;
    int exp_prefetch_ready_layer_ = -1;
    int exp_prefetch_target_ = -1;
    cudaEvent_t exp_prefetch_buf_ev_ = nullptr;
    std::vector<uint8_t> exp_prefetch_skip_;
    int exp_prefetch_skip_layer_ = -1;
    bool ram_cache_primed_ = false;
    uint8_t* gguf_moe_ws_ = nullptr;
    size_t gguf_moe_ws_bytes_ = 0;
    void* gguf_task_pin_ = nullptr;
    // Pinned host ring for MoE scatter metadata (async H2D copies read the slot until its event).
    static constexpr int kScatterPinSlots = 4;
    void* scatter_pin_[kScatterPinSlots] = {};
    size_t scatter_pin_bytes_[kScatterPinSlots] = {};
    cudaEvent_t scatter_ev_[kScatterPinSlots] = {};
    bool scatter_ev_used_[kScatterPinSlots] = {};
    int scatter_slot_ = 0;
    uint8_t* mtp_exp_cache_host_ = nullptr;
    size_t mtp_exp_cache_bytes_ = 0;
    bool mtp_exp_cache_pinned_ = false;
    uint8_t* mtp_stage_dev_ = nullptr;
    uint8_t* mtp_stage_pin_ = nullptr;
    bool mtp_stage_pin_pinned_ = false;
    size_t mtp_stage_rec_ = 0;
    int mtp_stage_k_ = 0;
    void stage_mtp_experts_gguf(const int32_t* sel, int K);
    cudaEvent_t gguf_task_ev_[16] = {};
    cudaEvent_t gguf_stage_ev_[4] = {};  // [0,1] stage ready, [2,3] stage consumed
    bool gguf_stage_done_valid_[2] = {false, false};
    bool gguf_task_used_[16] = {};
    int gguf_task_next_ = 0;
    std::thread exp_prefetch_thread_;
    std::string exp_prefetch_error_;
    std::thread ple_prefetch_thread_;
    uint16_t* ple_mul1_dev_ = nullptr;
    uint16_t* ple_head_bias_dev_ = nullptr;
    uint8_t* route_pin_ = nullptr;  // 64 B pinned host buffer for router sel+weights
    void* route_map_host_ = nullptr;   // 256 B mapped pinned router output + completion flag
    uint8_t* route_map_dev_ = nullptr;
    bool expert_copies_pending_ = false;
    std::vector<cudaEvent_t> expert_copy_ev_;

    // RAM-only QSA KV store + host gather/upload staging.
    KvDiskStore kv_;
    mutable int64_t kv_hwm_tokens_ = 0;    // monotonic high-water mark of touched anonymous KV pages
    std::vector<uint16_t*> kv_tmp_dev_;    // per QSA slot [2*kv_dim] halfs (K then V) or q8 K/V bytes
    std::vector<uint16_t*> kv_tmp_pin_;    // pinned mirror of kv_tmp_dev_
    std::vector<uint16_t*> kv_tmp_scale_dev_; // q8 per-slot [2*kv_heads*8] f16 scales (K then V)
    std::vector<uint16_t*> kv_tmp_scale_pin_;
    std::vector<uint16_t*> pooled_tmp_dev_;
    std::vector<uint16_t*> pooled_tmp_pin_;
    std::vector<int64_t> pooled_pending_block_;
    int64_t kv_deferred_pos_ = -1;         // GPU-cached token whose disk append is deferred to flush
    int gather_cap_tokens_ = 0;
    uint16_t* gather_k_dev_ = nullptr;
    uint16_t* gather_v_dev_ = nullptr;
    uint16_t* gather_k_pin_ = nullptr;
    uint16_t* gather_v_pin_ = nullptr;
    int8_t* gather_kq_dev_ = nullptr;
    int8_t* gather_vq_dev_ = nullptr;
    int8_t* gather_kq_pin_ = nullptr;
    int8_t* gather_vq_pin_ = nullptr;
    uint16_t* gather_ks_dev_ = nullptr;
    uint16_t* gather_vs_dev_ = nullptr;
    uint16_t* gather_ks_pin_ = nullptr;
    uint16_t* gather_vs_pin_ = nullptr;
    int32_t* indices_pin_ = nullptr;       // pinned int32 staging for sparse indices
    // Selected QSA KV slab cache: two history slabs per QSA layer plus one rotating free slab.
    // Each slab stores token-major q8 K/V rows + scales and the selected token indices in selection
    // order, letting the next decode token reuse rows from either of the two previous selections
    // without PCIe copies.
    int8_t* qsa_cache_kq_ = nullptr;
    int8_t* qsa_cache_vq_ = nullptr;
    uint16_t* qsa_cache_ks_ = nullptr;
    uint16_t* qsa_cache_vs_ = nullptr;
    int32_t* qsa_cache_idx_ = nullptr;
    size_t qsa_cache_slabs_ = 0;
    size_t qsa_cache_cap_ = 0;
    std::vector<int> qsa_layer_slab_;       // most recent selection slab per QSA layer
    std::vector<int> qsa_layer_prev_slab_;  // previous selection slab per QSA layer
    std::vector<int> qsa_slab_n_;
    int qsa_free_slab_ = 0;
    int32_t* ntok_dev_ = nullptr;          // 1-int device scratch for batched decode attention
    float* qsa_idx_maxnorm_ = nullptr;     // [n_qsa] running max pooled key norm for certified TC indexer
    std::vector<int> qsa_idx_tracked_;     // blocks already folded into qsa_idx_maxnorm_
    // PLE superchunk prefetch: raw 66-byte ngram rows read in batch order into a host buffer by a
    // background io_uring thread; layer 1 of each superchunk consumes them without disk stalls.
    uint8_t* ple_pf_buf_ = nullptr;
    size_t ple_pf_buf_cap_ = 0;
    const int64_t* ple_pf_tokens_ = nullptr;
    int ple_pf_len_ = 0;
    int ple_pf_done_batches_ = 0;
    int ple_pf_total_batches_ = 0;
    bool ple_pf_error_ = false;
    std::string ple_pf_error_msg_;
    std::thread ple_pf_thread_;
    std::mutex ple_pf_mu_;
    std::condition_variable ple_pf_cv_;
    int32_t* ple_ident_map_dev_ = nullptr;
    size_t ple_ident_map_rows_ = 0;
    uint8_t* kv_wb_pin_ = nullptr;
    size_t kv_wb_pin_bytes_ = 0;
    // Pinned double-buffer staging for QSA prior-KV reload during long prefill.
    uint8_t* qsa_load_pin_ = nullptr;
    size_t qsa_load_pin_bytes_ = 0;
    cudaEvent_t qsa_load_ev_[2] = {nullptr, nullptr};
    cudaStream_t qsa_load_stream_ = nullptr;
    cudaEvent_t qsa_load_done_ev_ = nullptr;
    // Long-context prefill layer KV staging (one full-attention layer at a time; freed after prefill).
    uint16_t* pref_k_ = nullptr;
    uint16_t* pref_v_ = nullptr;
    int8_t* pref_kq_ = nullptr;
    int8_t* pref_vq_ = nullptr;
    uint16_t* pref_kqs_ = nullptr;
    uint16_t* pref_vqs_ = nullptr;
    int64_t pref_kv_cap_ = 0;
    int32_t* mrope_buf_ = nullptr;
    int64_t mrope_buf_cells_ = 0;
    bool mrope_active_ = false;
    int64_t vision_max_pixels_ = 4194304;
    std::vector<float> vision_rows_;
    std::vector<VisionSpan> vision_spans_;
    const int32_t* mrope_ptr() const { return mrope_active_ ? mrope_buf_ : nullptr; }

    void upload_sections();
    void upload_section_to_vram(const std::string& name, uint8_t* dev, size_t size,
                                bool keep_host_cache = false);
    void open_odirect_fds();
    void close_odirect_fds();
    bool using_odirect() const;
    void prefetch_expert_layer_host(int layer, uint8_t* dst);
    void prefetch_experts_host_decode(int layer, const int32_t* sel, int K);
    void prefetch_ple_pages(const int64_t* toks, int n, int64_t id0, int64_t id1);
    void load_expert_record(uint8_t* dst, int layer, int expert, bool use_direct);
    void alloc_state();
    float* alloc_f32(int n);
    uint8_t* tensor_dev_ptr(const TensorRef& t) const;
    const uint16_t* tensor_dev_u16(const TensorRef& t) const;
    const uint16_t* exl3_ptr(const std::string& section, uint64_t abs_off) const;
    uint8_t* expert_slot_base(int layer, int expert);
    size_t expert_rec_bytes(int layer) const {
        return (layer >= 0 && layer < (int)layer_rec_.size()) ? layer_rec_[(size_t)layer]
                                                             : (size_t)exp_record_size_;
    }
    uint8_t* exp_slot_ptr(int slot) const {
        if (!packed_experts_) return exp_cache_dev_ + (size_t)slot * (size_t)exp_record_size_;
        const int l = exp_slot_layer_[(size_t)slot];
        return exp_cache_dev_ + exp_layer_byte_off_[(size_t)l] +
               (size_t)(slot - exp_layer_off_[(size_t)l]) * layer_rec_[(size_t)l];
    }
    uint8_t* ram_slot_ptr(int slot) const {
        if (!packed_experts_) return ram_cache_ + (size_t)slot * (size_t)exp_record_size_;
        const int l = ram_slot_layer_[(size_t)slot];
        return ram_cache_ + ram_layer_byte_off_[(size_t)l] +
               (size_t)(slot - ram_layer_off_[(size_t)l]) * layer_rec_[(size_t)l];
    }
    bool exp_layer_has_free(int layer) const {
        if (!packed_experts_) return !exp_free_layers_.empty() && !exp_free_layers_[0].empty();
        return layer >= 0 && layer < (int)exp_free_layers_.size() &&
               !exp_free_layers_[(size_t)layer].empty();
    }
    int exp_take_free(int layer) {
        if (!exp_layer_has_free(layer)) return -1;
        const int li = packed_experts_ ? layer : 0;
        const int s = exp_free_layers_[(size_t)li].back();
        exp_free_layers_[(size_t)li].pop_back();
        exp_free_total_--;
        return s;
    }
    void exp_push_free(int slot) {
        const int l = exp_slot_layer_[(size_t)slot];
        exp_free_layers_[(size_t)l].push_back(slot);
        exp_free_total_++;
    }
    bool ram_layer_has_free(int layer) const {
        if (!packed_experts_) return !ram_free_layers_.empty() && !ram_free_layers_[0].empty();
        return layer >= 0 && layer < (int)ram_free_layers_.size() &&
               !ram_free_layers_[(size_t)layer].empty();
    }
    int ram_take_free(int layer) {
        if (!ram_layer_has_free(layer)) return -1;
        const int li = packed_experts_ ? layer : 0;
        const int s = ram_free_layers_[(size_t)li].back();
        ram_free_layers_[(size_t)li].pop_back();
        ram_free_total_--;
        return s;
    }
    void ram_push_free(int slot) {
        const int l = ram_slot_layer_[(size_t)slot];
        ram_free_layers_[(size_t)l].push_back(slot);
        ram_free_total_++;
    }
    int ram_alloc_free_released(int layer);
    void protect_clear() { protect_n_ = 0; }
    void protect_add(int key) { if (protect_n_ < 64) protect_keys_[protect_n_++] = key; }
    bool is_protected_key(int key) const {
        for (int i = 0; i < protect_n_; ++i) if (protect_keys_[i] == key) return true;
        return false;
    }
    static constexpr int kProtectKeysMax = 64;
    int protect_keys_[kProtectKeysMax] = {};
    int protect_n_ = 0;
    void drop_duplicate_ram_copy(int key);
    void dedup_tiers();
    const uint8_t* prefill_expert_ptr(int layer, int expert, bool admit_to_ram);
    void read_expert_host(int layer, int expert, uint8_t* dst);
    void read_mtp_expert_host(int expert, uint8_t* dst);
    void sync_expert_copies();
    void finish_expert_copies(int layer_idx);
    uint8_t* decode_expert_ptr(int layer, int expert);
    void staged_expert_used(int layer, int expert);
    float peek_ram_victim_score(int layer) const;
    uint8_t* stage_ram_expert_vram(int layer, int expert);
    uint8_t* promote_expert_demote(int layer, int expert);
    int ram_find_victim() const;
    uint32_t peek_vram_victim_freq(int protect_layer) const;
    float peek_vram_victim_score(int protect_layer) const;
    void forecast_swap_step();
    void wait_pending_forecast_swaps();
    void init_expert_cache_meta();
    void init_ram_cache_meta();
    void select_prefill_admit(int layer);
    void fill_hot_ram_from_prefetch(int layer, bool do_select);
    void refresh_prefix_expert_cache();
    void gemv_exl3_ptrs(const uint16_t* tr, const uint16_t* suh, const uint16_t* svh, int kt, int nt,
                        int words16, const float* x, float* y, int round_half_out);
    void dense_gemv(const LinearWeight& w, const float* x, float* y, bool round_half_out);
    void dense_gemv_rows(const LinearWeight& w, const float* x, int m, float* y, bool round_out);
    // Prefill helper: same math as dense_gemv_rows, optionally reusing a pre-converted F16 input
    // buffer (xh, xh_nin matching w.n_in) and/or a pre-dequantized F16 weight buffer (w16). Falls
    // back to dense_gemv_rows when shapes/pointers are not compatible.
    void dense_gemv_rows_pre(const LinearWeight& w, const float* x, const uint16_t* xh, int xh_nin,
                             const uint16_t* w16, int m, float* y, bool round_out);
    void dense_gemv_rows_tensor_pre(const TensorRef& t, const float* x, const uint16_t* xh,
                                    int xh_nin, int m, float* y, bool round_out);
    bool dense_gemv_rows_gated_norm(const LinearWeight& w, const float* core, const float* gate,
                                    const void* norm_w, bool norm_bf16, int m, float* y,
                                    float eps, bool round_out, bool core_bf16 = false);
    void dense_gemv_rows_pad(const LinearWeight& w, const float* x, int m, float* y,
                             bool round_out);
    void dense_gemv_rows_tensor(const TensorRef& t, const float* x, int m, float* y, bool round_out);
    void expert_gemv(const uint8_t* base, int layer, int proj, const float* x, float* y,
                     bool round_out);

    void ple_prepare_emb(int64_t token, float* emb_dev);
    void hc_mix_gpu(const HCWeights& hc, const float* streams, bool combine, float* post_dev,
                    float* mixed_dev);

    void hc_mix_prefill(const HCWeights& hc, const float* streams_batch, bool combine,
                        float* post_batch, float* mixed_batch, int m,
                        const float* apply_post = nullptr, const float* apply_y = nullptr);
    void apply_hc_mix_prefill(const HCWeights& hc, float* streams_batch, const float* post_in,
                              const float* y_in, int m, float* post_out, float* mixed_out);
    void gdn_layer_prefill(const LayerWeights& lw, LayerStateDev& ls, const float* mixed_batch,
                           const uint16_t* in_qkv_w16, int m, float* out_batch);
    void qsa_layer_prefill(const LayerWeights& lw, LayerStateDev& ls, const float* mixed_batch,
                           int m, int64_t pos0, float* out_batch, bool load_prior_kv,
                           bool force_long = false);
    void moe_layer_prefill(const LayerWeights& lw, int layer_idx, const float* x_batch, int m,
                           float* out_batch, float* streams_apply = nullptr,
                           const float* post_apply = nullptr);
    void ensure_prefill_kv(int64_t tokens);
    void free_prefill_kv();
    void resize_expert_cache(int new_slots);
    void ple_prepare_emb_batch(const int64_t* tokens, int m, float* emb_dev);
    void start_ple_prefetch_chunk(const int64_t* tokens, int n, int64_t id0, int64_t id1);
    void wait_ple_prefetch_chunk();
    void ple_prefill(const float* ple_emb, int m, float* streams_batch,
                     float* normed_out = nullptr);
    void ple_prefill_exact(const float* ple_emb, int m, float* streams_batch, float* normed_out);
    void hc_mix_verify(const HCWeights& hc, const float* streams_batch, int m, bool combine,
                       float* post_batch, float* mixed_batch);
    void gdn_layer_gpu(const LayerWeights& lw, LayerStateDev& ls, const float* x_half, float* out);
    void qsa_layer_gpu(const LayerWeights& lw, LayerStateDev& ls, const float* x_half, int64_t pos,
                       float* out);
    void gather_qsa_kv_to_device(int slot, const int32_t* tokens, int n_tokens);
    void gather_qsa_q8_kv_to_device(int slot, const int32_t* tokens, int n_tokens);
    void qsa_kv_cache_reset();
    int8_t* qsa_slab_kq(int slab) const {
        return qsa_cache_kq_ + (size_t)slab * qsa_cache_cap_ * (size_t)kv_dim_;
    }
    int8_t* qsa_slab_vq(int slab) const {
        return qsa_cache_vq_ + (size_t)slab * qsa_cache_cap_ * (size_t)kv_dim_;
    }
    uint16_t* qsa_slab_ks(int slab) const {
        return qsa_cache_ks_ + (size_t)slab * qsa_cache_cap_ * (size_t)kv_scale_count_;
    }
    uint16_t* qsa_slab_vs(int slab) const {
        return qsa_cache_vs_ + (size_t)slab * qsa_cache_cap_ * (size_t)kv_scale_count_;
    }
    int32_t* qsa_slab_idx(int slab) const {
        return qsa_cache_idx_ + (size_t)slab * qsa_cache_cap_;
    }
    size_t kv_token_bytes() const {
        return kv_q8_ ? (size_t)(2 * kv_dim_ + 4 * kv_scale_count_) : (size_t)(4 * kv_dim_);
    }
    int64_t kv_block_bytes() const {
        return kv_q8_ ? (int64_t)(8 * kv_dim_ + 16 * kv_scale_count_) : (int64_t)(16 * kv_dim_);
    }
    void flush_kv_disk();
    void moe_layer_gpu(const LayerWeights& lw, int layer_idx, const float* x_half, float* out,
                       std::vector<int32_t>* sel_out);
    void moe_layer_verify(const LayerWeights& lw, int layer_idx, const float* x_batch, int m,
                          float* out_batch);
    void gdn_layer_verify(const LayerWeights& lw, LayerStateDev& ls, const float* x_batch, int m,
                          float* out_batch);

    // MTP helpers
    bool ensure_mtp_kv_registered(int64_t block_needed);
    void init_mtp_spec_fields();
    void free_mtp_spec_buffers();
    void ensure_verify_buffers();
    void ensure_argmax_buffers(int rows);

    void mtp_prepare_kv_batch(const int64_t* tokens, const float* hidden_batch_dev, int64_t pos0,
                              int m, bool update_len);
    void mtp_prepare_prompt_superchunk(const int64_t* tokens, const float* streams, int S,
                                       int64_t pos0);
    void mtp_qsa_draft(const LayerWeights& lw, LayerStateDev& ls, const float* x_half, int64_t pos,
                       float* out);
    void mtp_draft_token(int64_t token, int64_t pos, const float* target_hidden_dev,
                         bool write_kv, int32_t* argmax_out, float* stack_out_dev);
    int32_t mtp_argmax_from_head(const float* stack_half_dev);
    void forward_verify_greedy(const std::vector<int64_t>& tokens,
                               std::vector<int32_t>& argmax_out);
    void qsa_layer_verify(const LayerWeights& lw, LayerStateDev& ls, const float* mixed_batch,
                          int m, int64_t pos0, float* out_batch);
    void replay_target_state(int k, const int64_t* tokens, const int64_t saved_ple_ids[2]);

    // Optional compact routing/hidden trace recorder (XXQ_DUMP_TRACE / XXQ_DUMP_PREFILL).
    TraceWriter trace_writer_;
    bool trace_new_req_ = true;
    std::vector<uint8_t> trace_dec_sel_;
    std::vector<uint16_t> trace_dec_rw_;
    std::vector<uint8_t> trace_ver_sel_;
    std::vector<uint16_t> trace_ver_rw_;
    std::vector<uint16_t> trace_ver_hidden_;
    int trace_ver_rows_ = 0;
    std::vector<uint8_t> trace_pf_sel_;
    std::vector<uint16_t> trace_pf_rw_;
    int trace_pf_S_ = 0;
    int trace_pf_bsub_ = 0;
    std::vector<float> trace_hidden_f32_;
    std::vector<uint16_t> trace_hidden_f16_;
    float* decode_hidden_pin_ = nullptr;
    cudaEvent_t decode_hidden_ev_ = nullptr;

    // Optional async CPU/AVX2 MoE expert forecaster (--forecaster / XXQ_FORECASTER).
    ExpertForecaster forecaster_;
    bool fc_admit_on_ = true;
    float fc_admit_margin_ = 0.0f;
    int fc_swap_budget_ = 0;
    float fc_swap_theta_ = 0.15f;
    bool fc_swap_pending_ = false;
    cudaEvent_t fc_swap_ev_ = nullptr;
    std::vector<int> fc_pin_slots_;


    // Optional DFlash2 block-diffusion speculative drafter (--dflash2 / XXQ_DFLASH2).
    DFlash2Drafter dflash2_;
    std::vector<int> df_tap_next_layer_;
    float* df_ver_taps_dev_ = nullptr;
    std::vector<float> df_mask_emb_host_;
    int dflash2_tap_slot(int layer_idx) const {
        for (size_t k = 0; k < df_tap_next_layer_.size(); ++k)
            if (df_tap_next_layer_[k] == layer_idx) return (int)k;
        return -1;
    }
};

}  // namespace xxq
