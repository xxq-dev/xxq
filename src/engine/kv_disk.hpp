// RAM-only QSA KV store (anonymous mmap; zero disk I/O).
// Layout: [qsa_slot][block(4 tokens)][...]
//   fp16: [4 x K(kv_dim fp16)][4 x V(kv_dim fp16)]
//   int8: [4 x K(kv_dim int8)][4 x V(kv_dim int8)][4 x (K scales kv_heads*8 f16, V scales kv_heads*8 f16)]
#pragma once
#include <cstdint>
#include <string>

namespace xxq {

class KvDiskStore {
public:
    KvDiskStore() = default;
    ~KvDiskStore();
    KvDiskStore(const KvDiskStore&) = delete;
    KvDiskStore& operator=(const KvDiskStore&) = delete;

    enum class Backend { Ram };
    void open(const std::string& kv_path, int n_slots, int kv_dim, int64_t max_context_tokens,
              int pooled_dim, int cache_blocks = 8192, const std::string& backend = "ram",
              bool q8 = false, int kv_heads = 0);
    void close();
    // Clear logical session state (anonymous RAM pages stay mapped for reuse).
    void reset_session();
    void sync();

    int64_t max_blocks() const { return max_blocks_; }
    int64_t block_bytes() const { return block_bytes_; }
    int64_t token_bytes() const { return token_bytes_; }
    int kv_dim() const { return kv_dim_; }
    int kv_heads() const { return kv_heads_; }
    int slot_count() const { return n_slots_; }
    bool q8() const { return q8_; }
    Backend backend() const { return backend_; }
    const char* backend_name() const { return "ram"; }
    size_t memory_bytes() const { return map_bytes_; }
    void* host_ptr() const { return map_; }

    // Append one token's half-rounded K/V (each kv_dim fp16 = kv_dim*2 bytes).
    void append_token(int slot, int64_t token_pos, const uint16_t* k_bits, const uint16_t* v_bits);
    // Append a contiguous token range [pos0, pos0+n) from host token-major K/V buffers.
    void append_range(int slot, int64_t pos0, int n, const uint16_t* k_bits, const uint16_t* v_bits);
    // 8-bit KV mode (per-token/per-kv-head/32-dim-block int8 + fp16 scales).
    void append_token_q8(int slot, int64_t token_pos, const int8_t* k_q, const int8_t* v_q,
                         const uint16_t* k_scale, const uint16_t* v_scale);
    void append_range_q8(int slot, int64_t pos0, int n, const int8_t* k_q, const int8_t* v_q,
                         const uint16_t* k_scale, const uint16_t* v_scale);
    void gather_q8(int slot, const int32_t* tokens, int n, int8_t* k_out, int8_t* v_out,
                   uint16_t* k_scale_out, uint16_t* v_scale_out);
    void read_sequential_q8(int slot, int64_t first, int n, int8_t* k_out, int8_t* v_out,
                            uint16_t* k_scale_out, uint16_t* v_scale_out);
    // Pooled indexer keys live on the GPU; validates bounds only.
    void write_pooled(int slot, int64_t block, const uint16_t* pooled_bits);
    // Gather K/V rows for the given token indices into contiguous [n][kv_dim] buffers (row-major).
    void gather(int slot, const int32_t* tokens, int n, uint16_t* k_out, uint16_t* v_out);
    // Read a sequential token range [first, first+n).
    void read_sequential(int slot, int64_t first, int n, uint16_t* k_out, uint16_t* v_out);
    // Counters for tests/diagnostics.
    uint64_t cache_hits() const { return cache_hits_; }
    uint64_t cache_misses() const { return cache_misses_; }
    uint64_t file_reads() const { return 0; }
    uint64_t block_writes() const { return block_writes_; }

private:
    Backend backend_ = Backend::Ram;
    uint8_t* map_ = nullptr;
    size_t map_bytes_ = 0;
    int n_slots_ = 0, kv_dim_ = 0, pooled_dim_ = 0, kv_heads_ = 0;
    bool q8_ = false;
    int64_t max_blocks_ = 0, block_bytes_ = 0, token_bytes_ = 0;
    uint64_t cache_hits_ = 0, cache_misses_ = 0, block_writes_ = 0;
};

}  // namespace xxq
