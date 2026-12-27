#include "kv_disk.hpp"
#include "engine_log.hpp"

#include <cstring>
#include <stdexcept>
#include <sys/mman.h>

namespace xxq {

KvDiskStore::~KvDiskStore() { close(); }

void KvDiskStore::close() {
    if (map_) { ::munmap(map_, map_bytes_); map_ = nullptr; }
    map_bytes_ = 0;
}

void KvDiskStore::open(const std::string& kv_path, int n_slots, int kv_dim,
                       int64_t max_context_tokens, int pooled_dim, int cache_blocks,
                       const std::string& backend, bool q8, int kv_heads) {
    (void)kv_path;
    (void)cache_blocks;
    close();
    n_slots_ = n_slots;
    kv_dim_ = kv_dim;
    pooled_dim_ = pooled_dim;
    q8_ = q8;
    kv_heads_ = kv_heads;
    if (q8_ && (kv_heads_ <= 0 || kv_dim != kv_heads_ * 256))
        throw std::runtime_error("KvDiskStore q8: expected kv_dim = kv_heads * 256");
    std::string b = backend.empty() ? "ram" : backend;
    if (b == "disk" || b == "mmap") {
        throw std::runtime_error(
            "KV disk/mmap backends have been removed to avoid SSD wear; "
            "xxq uses RAM KV only. Free system RAM or lower --max-context.");
    }
    if (b != "ram" && b != "auto") {
        throw std::runtime_error(
            "invalid XXQ_KV_MODE='" + b + "' (only 'ram' is supported)");
    }
    max_blocks_ = (max_context_tokens + 3) / 4 + 1;
    if (q8_) max_blocks_ = (max_blocks_ + 63) & ~(int64_t)63;  // page-aligned per-slot stride
    if (q8_)
        token_bytes_ = (int64_t)kv_dim * 2 + (int64_t)kv_heads * 8 * 4;  // int8 K/V + f16 scales
    else
        token_bytes_ = (int64_t)kv_dim * 2 * 2;  // K halfs + V halfs
    block_bytes_ = token_bytes_ * 4;
    cache_hits_ = cache_misses_ = block_writes_ = 0;

    const size_t total = (size_t)n_slots_ * (size_t)max_blocks_ * (size_t)block_bytes_;
    backend_ = Backend::Ram;
    void* p = ::mmap(nullptr, total, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED)
        throw std::runtime_error("KV RAM allocation failed; free system RAM or lower --max-context");
    map_ = reinterpret_cast<uint8_t*>(p);
    map_bytes_ = total;
    // Avoid transparent-hugepage compaction stalls when the pinned expert cache leaves
    // fragmented host memory; 4 KiB zero-fill faults are much cheaper under pressure.
    ::madvise(map_, map_bytes_, MADV_NOHUGEPAGE);
    xxq::log_info("KV backend=ram bytes=%.0f MiB (no disk I/O) kv=%s",
                  (double)map_bytes_ / (1024.0 * 1024.0), q8_ ? "int8" : "fp16");
}

void KvDiskStore::reset_session() {
    cache_hits_ = cache_misses_ = block_writes_ = 0;
}

void KvDiskStore::sync() {}

void KvDiskStore::append_token(int slot, int64_t token_pos, const uint16_t* k_bits,
                               const uint16_t* v_bits) {
    if (slot < 0 || slot >= n_slots_) throw std::runtime_error("kv append: bad slot");
    const int64_t block = token_pos / 4;
    const int local = (int)(token_pos % 4);
    if (block < 0 || block >= max_blocks_)
        throw std::runtime_error("kv append: context exceeds max_blocks");
    const size_t hb = (size_t)kv_dim_ * 2;
    const size_t plane_b = (size_t)block_bytes_ / 2;
    const size_t key = (size_t)slot * (size_t)max_blocks_ + (size_t)block;
    uint8_t* blk = map_ + key * (size_t)block_bytes_;
    std::memcpy(blk + (size_t)local * hb, k_bits, hb);
    std::memcpy(blk + plane_b + (size_t)local * hb, v_bits, hb);
    if (local == 3) block_writes_++;
}

void KvDiskStore::append_range(int slot, int64_t pos0, int n, const uint16_t* k_bits,
                               const uint16_t* v_bits) {
    if (n <= 0) return;
    if (slot < 0 || slot >= n_slots_) throw std::runtime_error("kv append_range: bad slot");
    if (pos0 < 0 || pos0 + n > (int64_t)max_blocks_ * 4)
        throw std::runtime_error("kv append_range: context exceeds max_blocks");
    const size_t hb = (size_t)kv_dim_ * 2;
    const size_t plane_b = (size_t)block_bytes_ / 2;
    for (int t = 0; t < n; ++t) {
        const int64_t pos = pos0 + t;
        const int64_t block = pos / 4;
        const int local = (int)(pos % 4);
        const size_t key = (size_t)slot * (size_t)max_blocks_ + (size_t)block;
        uint8_t* blk = map_ + key * (size_t)block_bytes_;
        std::memcpy(blk + (size_t)local * hb, k_bits + (size_t)t * kv_dim_, hb);
        std::memcpy(blk + plane_b + (size_t)local * hb, v_bits + (size_t)t * kv_dim_, hb);
        if (local == 3) block_writes_++;
    }
}

void KvDiskStore::append_token_q8(int slot, int64_t token_pos, const int8_t* k_q,
                                  const int8_t* v_q, const uint16_t* k_scale,
                                  const uint16_t* v_scale) {
    if (slot < 0 || slot >= n_slots_) throw std::runtime_error("kv append_q8: bad slot");
    if (!q8_) throw std::runtime_error("kv append_q8: store not in q8 mode");
    const int64_t block = token_pos / 4;
    const int local = (int)(token_pos % 4);
    if (block < 0 || block >= max_blocks_)
        throw std::runtime_error("kv append_q8: context exceeds max_blocks");
    const size_t hb = (size_t)kv_dim_;
    const size_t plane = (size_t)4 * kv_dim_;
    const size_t sc = (size_t)kv_heads_ * 8;
    const size_t sb = sc * sizeof(uint16_t);
    const size_t sbase = (size_t)8 * kv_dim_ + (size_t)local * 2 * sb;
    const size_t blk_b = (size_t)block_bytes_;
    const size_t key = (size_t)slot * (size_t)max_blocks_ + (size_t)block;
    uint8_t* blk = map_ + key * blk_b;
    std::memcpy(blk + (size_t)local * hb, k_q, hb);
    std::memcpy(blk + plane + (size_t)local * hb, v_q, hb);
    std::memcpy(blk + sbase, k_scale, sb);
    std::memcpy(blk + sbase + sb, v_scale, sb);
    if (local == 3) block_writes_++;
}

void KvDiskStore::append_range_q8(int slot, int64_t pos0, int n, const int8_t* k_q,
                                  const int8_t* v_q, const uint16_t* k_scale,
                                  const uint16_t* v_scale) {
    if (n <= 0) return;
    if (slot < 0 || slot >= n_slots_) throw std::runtime_error("kv append_range_q8: bad slot");
    if (!q8_) throw std::runtime_error("kv append_range_q8: store not in q8 mode");
    if (pos0 < 0 || pos0 + n > (int64_t)max_blocks_ * 4)
        throw std::runtime_error("kv append_range_q8: context exceeds max_blocks");
    const size_t hb = (size_t)kv_dim_;
    const size_t plane = (size_t)4 * kv_dim_;
    const size_t sc = (size_t)kv_heads_ * 8;
    const size_t sb = sc * sizeof(uint16_t);
    const size_t blk_b = (size_t)block_bytes_;
    const size_t slot_base = (size_t)slot * (size_t)max_blocks_;
    auto copy_tok = [&](int t) {
        const int64_t pos = pos0 + t;
        const int64_t block = pos / 4;
        const int local = (int)(pos % 4);
        uint8_t* blk = map_ + (slot_base + (size_t)block) * blk_b;
        std::memcpy(blk + (size_t)local * hb, k_q + (size_t)t * kv_dim_, hb);
        std::memcpy(blk + plane + (size_t)local * hb, v_q + (size_t)t * kv_dim_, hb);
        const size_t sbase = (size_t)8 * kv_dim_ + (size_t)local * 2 * sb;
        std::memcpy(blk + sbase, k_scale + (size_t)t * sc, sb);
        std::memcpy(blk + sbase + sb, v_scale + (size_t)t * sc, sb);
        if (local == 3) block_writes_++;
    };
    int t = 0;
    while (t < n && ((pos0 + t) & 3) != 0) copy_tok(t++);
    for (; t + 4 <= n; t += 4) {
        const int64_t block = (pos0 + t) / 4;
        uint8_t* blk = map_ + (slot_base + (size_t)block) * blk_b;
        std::memcpy(blk, k_q + (size_t)t * kv_dim_, plane);
        std::memcpy(blk + plane, v_q + (size_t)t * kv_dim_, plane);
        uint8_t* sbase = blk + 8 * kv_dim_;
        for (int j = 0; j < 4; ++j) {
            std::memcpy(sbase + (size_t)j * 2 * sb, k_scale + (size_t)(t + j) * sc, sb);
            std::memcpy(sbase + (size_t)j * 2 * sb + sb, v_scale + (size_t)(t + j) * sc, sb);
        }
        block_writes_++;
    }
    while (t < n) copy_tok(t++);
}

void KvDiskStore::read_sequential_q8(int slot, int64_t first, int n, int8_t* k_out,
                                     int8_t* v_out, uint16_t* k_scale_out,
                                     uint16_t* v_scale_out) {
    if (slot < 0 || slot >= n_slots_) throw std::runtime_error("kv read_seq_q8: bad slot");
    if (!q8_) throw std::runtime_error("kv read_seq_q8: store not in q8 mode");
    const size_t hb = (size_t)kv_dim_;
    const size_t plane = (size_t)4 * kv_dim_;
    const size_t sc = (size_t)kv_heads_ * 8;
    const size_t sb = sc * sizeof(uint16_t);
    const size_t blk_b = (size_t)block_bytes_;
    const size_t slot_base = (size_t)slot * (size_t)max_blocks_;
    auto copy_tok = [&](const uint8_t* blk, int local, int i) {
        std::memcpy(k_out + (size_t)i * kv_dim_, blk + (size_t)local * hb, hb);
        std::memcpy(v_out + (size_t)i * kv_dim_, blk + plane + (size_t)local * hb, hb);
        const size_t sbase = (size_t)8 * kv_dim_ + (size_t)local * 2 * sb;
        std::memcpy(k_scale_out + (size_t)i * sc, blk + sbase, sb);
        std::memcpy(v_scale_out + (size_t)i * sc, blk + sbase + sb, sb);
    };
    int i = 0;
    while (i < n && ((first + i) & 3) != 0) {
        const int64_t t = first + i;
        if (t < 0 || t / 4 >= max_blocks_)
            throw std::runtime_error("kv read_seq_q8: out of range");
        const uint8_t* blk = map_ + (slot_base + (size_t)(t / 4)) * blk_b;
        copy_tok(blk, (int)(t & 3), i);
        ++i;
    }
    for (; i + 4 <= n; i += 4) {
        const int64_t block = (first + i) / 4;
        if (first + i < 0 || block >= max_blocks_)
            throw std::runtime_error("kv read_seq_q8: out of range");
        const uint8_t* blk = map_ + (slot_base + (size_t)block) * blk_b;
        std::memcpy(k_out + (size_t)i * hb, blk, 4 * hb);
        std::memcpy(v_out + (size_t)i * hb, blk + plane, 4 * hb);
        const uint8_t* sblk = blk + 8 * (size_t)kv_dim_;
        for (int j = 0; j < 4; ++j) {
            std::memcpy(k_scale_out + (size_t)(i + j) * sc, sblk + (size_t)j * 2 * sb, sb);
            std::memcpy(v_scale_out + (size_t)(i + j) * sc,
                        sblk + (size_t)j * 2 * sb + sb, sb);
        }
    }
    while (i < n) {
        const int64_t t = first + i;
        if (t < 0 || t / 4 >= max_blocks_)
            throw std::runtime_error("kv read_seq_q8: out of range");
        const uint8_t* blk = map_ + (slot_base + (size_t)(t / 4)) * blk_b;
        copy_tok(blk, (int)(t & 3), i);
        ++i;
    }
}

void KvDiskStore::gather_q8(int slot, const int32_t* tokens, int n, int8_t* k_out,
                            int8_t* v_out, uint16_t* k_scale_out, uint16_t* v_scale_out) {
    if (slot < 0 || slot >= n_slots_) throw std::runtime_error("kv gather_q8: bad slot");
    if (!q8_) throw std::runtime_error("kv gather_q8: store not in q8 mode");
    const size_t hb = (size_t)kv_dim_;
    const size_t plane = (size_t)4 * kv_dim_;
    const size_t sc = (size_t)kv_heads_ * 8;
    const size_t sb = sc * sizeof(uint16_t);
    const size_t blk_b = (size_t)block_bytes_;
    const size_t slot_base = (size_t)slot * (size_t)max_blocks_;
    for (int i = 0; i < n; ++i) {
        const int64_t t = tokens[i];
        if (t < 0) throw std::runtime_error("kv gather_q8: negative token index");
        const int64_t block = t / 4;
        if (block >= max_blocks_) throw std::runtime_error("kv gather_q8: token out of range");
        const uint8_t* blk = map_ + (slot_base + (size_t)block) * blk_b;
        const int local = (int)(t % 4);
        std::memcpy(k_out + (size_t)i * kv_dim_, blk + (size_t)local * hb, hb);
        std::memcpy(v_out + (size_t)i * kv_dim_, blk + plane + (size_t)local * hb, hb);
        const size_t sbase = (size_t)8 * kv_dim_ + (size_t)local * 2 * sb;
        std::memcpy(k_scale_out + (size_t)i * sc, blk + sbase, sb);
        std::memcpy(v_scale_out + (size_t)i * sc, blk + sbase + sb, sb);
    }
    cache_hits_ += (uint64_t)n;
}

void KvDiskStore::write_pooled(int slot, int64_t block, const uint16_t* pooled_bits) {
    (void)pooled_bits;
    if (slot < 0 || slot >= n_slots_) throw std::runtime_error("kv pooled: bad slot");
    if (block < 0 || block >= max_blocks_)
        throw std::runtime_error("kv pooled: block exceeds max_blocks");
}

void KvDiskStore::gather(int slot, const int32_t* tokens, int n, uint16_t* k_out,
                         uint16_t* v_out) {
    if (slot < 0 || slot >= n_slots_) throw std::runtime_error("kv gather: bad slot");
    const size_t hb = (size_t)kv_dim_ * 2;
    const size_t plane_b = (size_t)block_bytes_ / 2;
    const size_t slot_base = (size_t)slot * (size_t)max_blocks_;
    int i = 0;
    while (i < n) {
        const int64_t t = tokens[i];
        if (t < 0) throw std::runtime_error("kv gather: negative token index");
        const int64_t block = t / 4;
        if (block >= max_blocks_) throw std::runtime_error("kv gather: token out of range");
        const int local = (int)(t % 4);
        const uint8_t* blk = map_ + (slot_base + (size_t)block) * (size_t)block_bytes_;
        if (local == 0 && i + 3 < n && tokens[i + 1] == t + 1 && tokens[i + 2] == t + 2 &&
            tokens[i + 3] == t + 3) {
            std::memcpy(k_out + (size_t)i * kv_dim_, blk, plane_b);
            std::memcpy(v_out + (size_t)i * kv_dim_, blk + plane_b, plane_b);
            i += 4;
            continue;
        }
        std::memcpy(k_out + (size_t)i * kv_dim_, blk + (size_t)local * hb, hb);
        std::memcpy(v_out + (size_t)i * kv_dim_, blk + plane_b + (size_t)local * hb, hb);
        i++;
    }
    cache_hits_ += (uint64_t)n;
}

void KvDiskStore::read_sequential(int slot, int64_t first, int n, uint16_t* k_out,
                                  uint16_t* v_out) {
    if (slot < 0 || slot >= n_slots_) throw std::runtime_error("kv read_sequential: bad slot");
    const size_t hb = (size_t)kv_dim_ * 2;
    const size_t plane_b = (size_t)block_bytes_ / 2;
    const size_t slot_base = (size_t)slot * (size_t)max_blocks_;
    for (int i = 0; i < n; ++i) {
        const int64_t t = first + i;
        if (t < 0 || t / 4 >= max_blocks_)
            throw std::runtime_error("kv read_sequential: out of range");
        const uint8_t* blk = map_ + (slot_base + (size_t)(t / 4)) * (size_t)block_bytes_;
        const int local = (int)(t % 4);
        std::memcpy(k_out + (size_t)i * kv_dim_, blk + (size_t)local * hb, hb);
        std::memcpy(v_out + (size_t)i * kv_dim_, blk + plane_b + (size_t)local * hb, hb);
    }
}

}  // namespace xxq
