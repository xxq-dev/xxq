#include "kv_disk.hpp"
#include "engine_log.hpp"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <liburing.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace xxq {

namespace {
int open_rw(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) throw std::runtime_error("open kv file failed: " + path + ": " + strerror(errno));
    return fd;
}
}  // namespace

KvDiskStore::~KvDiskStore() { close(); }

void KvDiskStore::close() {
    if (map_) { ::munmap(map_, map_bytes_); map_ = nullptr; }
    map_bytes_ = 0;
    if (fd_kv_ >= 0) { ::close(fd_kv_); fd_kv_ = -1; }
}

void KvDiskStore::open(const std::string& kv_path, int n_slots, int kv_dim,
                       int64_t max_context_tokens, int pooled_dim, int cache_blocks,
                       const std::string& backend, bool q8, int kv_heads) {
    close();
    n_slots_ = n_slots;
    kv_dim_ = kv_dim;
    pooled_dim_ = pooled_dim;
    q8_ = q8;
    kv_heads_ = kv_heads;
    if (q8_ && (kv_heads_ <= 0 || kv_dim != kv_heads_ * 256))
        throw std::runtime_error("KvDiskStore q8: expected kv_dim = kv_heads * 256");
    max_blocks_ = (max_context_tokens + 3) / 4 + 1;
    if (q8_) max_blocks_ = (max_blocks_ + 63) & ~(int64_t)63;  // page-aligned per-slot stride
    if (q8_)
        token_bytes_ = (int64_t)kv_dim * 2 + (int64_t)kv_heads * 8 * 4;  // int8 K/V + f16 scales
    else
        token_bytes_ = (int64_t)kv_dim * 2 * 2;  // K halfs + V halfs
    block_bytes_ = token_bytes_ * 4;
    cache_blocks_ = cache_blocks;
    if (cache_blocks_ <= 0) cache_blocks_ = 1;
    int pow2 = 1;
    while (pow2 < cache_blocks_) pow2 <<= 1;
    cache_blocks_ = pow2;
    pending_block_.assign((size_t)n_slots_, -1);
    cache_hits_ = cache_misses_ = file_reads_ = block_writes_ = 0;
    const size_t total = (size_t)n_slots_ * (size_t)max_blocks_ * (size_t)block_bytes_;
    const bool preserve = (std::getenv("XXQ_KV_NO_RESET") != nullptr);
    std::string b = backend.empty() ? "disk" : backend;
    if (b == "ram") {
        backend_ = Backend::Ram;
        void* p = ::mmap(nullptr, total, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) throw std::runtime_error("KV RAM mmap failed");
        map_ = reinterpret_cast<uint8_t*>(p);
        map_bytes_ = total;
        // Avoid transparent-hugepage compaction stalls when the pinned expert cache leaves
        // fragmented host memory; 4 KiB zero-fill faults are much cheaper under pressure.
        ::madvise(map_, map_bytes_, MADV_NOHUGEPAGE);
        xxq::log_info("KV backend=ram bytes=%.0f MiB (no disk I/O) kv=%s",
                      (double)map_bytes_ / (1024.0 * 1024.0), q8_ ? "int8" : "fp16");
        return;
    }
    if (b == "mmap") {
        backend_ = Backend::Mmap;
        fd_kv_ = ::open(kv_path.c_str(), O_RDWR | O_CREAT, 0644);
        if (fd_kv_ < 0)
            throw std::runtime_error("open kv mmap file failed: " + kv_path + ": " + strerror(errno));
        if (!preserve && ::ftruncate(fd_kv_, 0) != 0)
            throw std::runtime_error("truncate kv file failed");
        if (::ftruncate(fd_kv_, (off_t)total) != 0)
            throw std::runtime_error("ftruncate kv file failed");
        void* p = ::mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd_kv_, 0);
        if (p == MAP_FAILED) throw std::runtime_error("KV mmap failed");
        map_ = reinterpret_cast<uint8_t*>(p);
        map_bytes_ = total;
        xxq::log_info("KV backend=mmap file=%s bytes=%.0f MiB kv=%s", kv_path.c_str(),
                      (double)map_bytes_ / (1024.0 * 1024.0), q8_ ? "int8" : "fp16");
        return;
    }
    backend_ = Backend::Disk;
    cache_buf_.assign((size_t)cache_blocks_ * (size_t)block_bytes_, 0);
    cache_key_.assign((size_t)cache_blocks_, UINT64_MAX);
    pending_buf_.assign((size_t)n_slots_ * (size_t)block_bytes_, 0);
    fd_kv_ = open_rw(kv_path);
    if (::ftruncate(fd_kv_, 0) != 0) throw std::runtime_error("truncate kv file failed");
    xxq::log_info("KV backend=disk file=%s cache=%.0f MiB kv=%s", kv_path.c_str(),
                  (double)cache_blocks_ * (double)block_bytes_ / (1024.0 * 1024.0),
                  q8_ ? "int8" : "fp16");
}

void KvDiskStore::reset_session() {
    const bool preserve = (std::getenv("XXQ_KV_NO_RESET") != nullptr);
    const size_t total = (size_t)n_slots_ * (size_t)max_blocks_ * (size_t)block_bytes_;
    if (backend_ == Backend::Mmap && fd_kv_ >= 0 && !preserve) {
        // Keep the mapping stable (GPU-mapped pointers stay valid); logical session state resets,
        // and appended tokens overwrite the old contents.
        (void)total;
    } else if (backend_ == Backend::Disk && fd_kv_ >= 0 && !preserve) {
        if (::ftruncate(fd_kv_, 0) != 0) throw std::runtime_error("truncate kv failed");
        ::lseek(fd_kv_, 0, SEEK_SET);
    }
    if (!cache_key_.empty()) std::fill(cache_key_.begin(), cache_key_.end(), UINT64_MAX);
    std::fill(pending_block_.begin(), pending_block_.end(), -1);
    cache_hits_ = cache_misses_ = file_reads_ = block_writes_ = 0;
}

void KvDiskStore::sync() {
    if (backend_ == Backend::Disk && fd_kv_ >= 0) ::fdatasync(fd_kv_);
}

void KvDiskStore::pread_exact(int fd, uint8_t* dst, size_t n, uint64_t off) {
    size_t done = 0;
    while (done < n) {
        ssize_t r = ::pread(fd, dst + done, n - done, (off_t)(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("kv pread failed: ") + strerror(errno));
        }
        if (r == 0) throw std::runtime_error("kv pread unexpected EOF");
        done += (size_t)r;
    }
}

const uint8_t* KvDiskStore::load_block(int slot, int64_t block) {
    const uint64_t key = (uint64_t)slot * (uint64_t)max_blocks_ + (uint64_t)block;
    const uint64_t h = key * 0x9E3779B97F4A7C15ull;
    const size_t idx = (size_t)((h >> 32) ^ h) & (size_t)(cache_blocks_ - 1);
    if (cache_key_[idx] == key) {
        cache_hits_++;
        return cache_buf_.data() + idx * (size_t)block_bytes_;
    }
    cache_misses_++;
    file_reads_++;
    pread_exact(fd_kv_, cache_buf_.data() + idx * (size_t)block_bytes_, (size_t)block_bytes_,
                key * (uint64_t)block_bytes_);
    cache_key_[idx] = key;
    return cache_buf_.data() + idx * (size_t)block_bytes_;
}

void KvDiskStore::write_block(int slot, int64_t block, const uint8_t* data) {
    const uint64_t key = (uint64_t)slot * (uint64_t)max_blocks_ + (uint64_t)block;
    size_t done = 0;
    const size_t n = (size_t)block_bytes_;
    while (done < n) {
        ssize_t w = ::pwrite(fd_kv_, data + done, n - done, (off_t)(key * (uint64_t)block_bytes_ + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("kv pwrite failed: ") + strerror(errno));
        }
        done += (size_t)w;
    }
    block_writes_++;
    const uint64_t h = key * 0x9E3779B97F4A7C15ull;
    const size_t idx = (size_t)((h >> 32) ^ h) & (size_t)(cache_blocks_ - 1);
    if (cache_key_[idx] != key) {
        std::memcpy(cache_buf_.data() + idx * (size_t)block_bytes_, data, n);
        cache_key_[idx] = key;
    }
}

void KvDiskStore::append_token(int slot, int64_t token_pos, const uint16_t* k_bits,
                               const uint16_t* v_bits) {
    if (slot < 0 || slot >= n_slots_) throw std::runtime_error("kv append: bad slot");
    const int64_t block = token_pos / 4;
    const int local = (int)(token_pos % 4);
    if (block >= max_blocks_) throw std::runtime_error("kv append: context exceeds max_blocks");
    const size_t hb = (size_t)kv_dim_ * 2;
    const size_t plane_b = (size_t)block_bytes_ / 2;
    if (backend_ != Backend::Disk) {
        const size_t key = (size_t)slot * (size_t)max_blocks_ + (size_t)block;
        uint8_t* blk = map_ + key * (size_t)block_bytes_;
        std::memcpy(blk + (size_t)local * hb, k_bits, hb);
        std::memcpy(blk + plane_b + (size_t)local * hb, v_bits, hb);
        if (local == 3) block_writes_++;
        return;
    }
    pending_block_[(size_t)slot] = block;
    uint8_t* base = pending_buf_.data() + (size_t)slot * (size_t)block_bytes_;
    std::memcpy(base + (size_t)local * hb, k_bits, hb);
    std::memcpy(base + plane_b + (size_t)local * hb, v_bits, hb);
    if (local == 3) {
        // Write the complete 8 KiB block once (4x fewer write syscalls/IOs and linear layout).
        const uint64_t key = (uint64_t)slot * (uint64_t)max_blocks_ + (uint64_t)block;
        const uint64_t off = key * (uint64_t)block_bytes_;
        size_t done = 0;
        const size_t n = (size_t)block_bytes_;
        while (done < n) {
            ssize_t w = ::pwrite(fd_kv_, base + done, n - done, (off_t)(off + done));
            if (w < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error(std::string("kv block pwrite failed: ") + strerror(errno));
            }
            done += (size_t)w;
        }
        const uint64_t h = key * 0x9E3779B97F4A7C15ull;
        const size_t idx = (size_t)((h >> 32) ^ h) & (size_t)(cache_blocks_ - 1);
        if (cache_key_[idx] != key) {
            std::memcpy(cache_buf_.data() + idx * (size_t)block_bytes_, base, n);
            cache_key_[idx] = key;
        }
        block_writes_++;
        pending_block_[(size_t)slot] = -1;
    }
}

void KvDiskStore::append_range(int slot, int64_t pos0, int n, const uint16_t* k_bits,
                               const uint16_t* v_bits) {
    if (n <= 0) return;
    if (slot < 0 || slot >= n_slots_) throw std::runtime_error("kv append_range: bad slot");
    if (pos0 < 0 || pos0 + n > (int64_t)max_blocks_ * 4)
        throw std::runtime_error("kv append_range: context exceeds max_blocks");
    if (backend_ == Backend::Disk) {
        for (int t = 0; t < n; ++t)
            append_token(slot, pos0 + t, k_bits + (size_t)t * kv_dim_,
                         v_bits + (size_t)t * kv_dim_);
        return;
    }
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
    if (block >= max_blocks_) throw std::runtime_error("kv append_q8: context exceeds max_blocks");
    const size_t hb = (size_t)kv_dim_;
    const size_t plane = (size_t)4 * kv_dim_;
    const size_t sc = (size_t)kv_heads_ * 8;
    const size_t sb = sc * sizeof(uint16_t);
    const size_t sbase = (size_t)8 * kv_dim_ + (size_t)local * 2 * sb;
    const size_t blk_b = (size_t)block_bytes_;
    auto copy_token = [&](uint8_t* blk) {
        std::memcpy(blk + (size_t)local * hb, k_q, hb);
        std::memcpy(blk + plane + (size_t)local * hb, v_q, hb);
        std::memcpy(blk + sbase, k_scale, sb);
        std::memcpy(blk + sbase + sb, v_scale, sb);
    };
    if (backend_ != Backend::Disk) {
        const size_t key = (size_t)slot * (size_t)max_blocks_ + (size_t)block;
        uint8_t* blk = map_ + key * blk_b;
        copy_token(blk);
        if (local == 3) block_writes_++;
        return;
    }
    pending_block_[(size_t)slot] = block;
    uint8_t* base = pending_buf_.data() + (size_t)slot * blk_b;
    copy_token(base);
    if (local == 3) {
        const uint64_t key = (uint64_t)slot * (uint64_t)max_blocks_ + (uint64_t)block;
        const uint64_t off = key * (uint64_t)blk_b;
        size_t done = 0;
        while (done < blk_b) {
            ssize_t w = ::pwrite(fd_kv_, base + done, blk_b - done, (off_t)(off + done));
            if (w < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error(std::string("kv block pwrite failed: ") + strerror(errno));
            }
            done += (size_t)w;
        }
        const uint64_t h = key * 0x9E3779B97F4A7C15ull;
        const size_t idx = (size_t)((h >> 32) ^ h) & (size_t)(cache_blocks_ - 1);
        if (cache_key_[idx] != key) {
            std::memcpy(cache_buf_.data() + idx * blk_b, base, blk_b);
            cache_key_[idx] = key;
        }
        block_writes_++;
        pending_block_[(size_t)slot] = -1;
    }
}

void KvDiskStore::append_range_q8(int slot, int64_t pos0, int n, const int8_t* k_q,
                                  const int8_t* v_q, const uint16_t* k_scale,
                                  const uint16_t* v_scale) {
    if (n <= 0) return;
    if (slot < 0 || slot >= n_slots_) throw std::runtime_error("kv append_range_q8: bad slot");
    if (!q8_) throw std::runtime_error("kv append_range_q8: store not in q8 mode");
    if (pos0 < 0 || pos0 + n > (int64_t)max_blocks_ * 4)
        throw std::runtime_error("kv append_range_q8: context exceeds max_blocks");
    if (backend_ == Backend::Disk) {
        for (int t = 0; t < n; ++t)
            append_token_q8(slot, pos0 + t, k_q + (size_t)t * kv_dim_,
                            v_q + (size_t)t * kv_dim_, k_scale + (size_t)t * kv_heads_ * 8,
                            v_scale + (size_t)t * kv_heads_ * 8);
        return;
    }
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
    auto copy_tok = [&](const uint8_t* blk, int local, int i) {
        std::memcpy(k_out + (size_t)i * kv_dim_, blk + (size_t)local * hb, hb);
        std::memcpy(v_out + (size_t)i * kv_dim_, blk + plane + (size_t)local * hb, hb);
        const size_t sbase = (size_t)8 * kv_dim_ + (size_t)local * 2 * sb;
        std::memcpy(k_scale_out + (size_t)i * sc, blk + sbase, sb);
        std::memcpy(v_scale_out + (size_t)i * sc, blk + sbase + sb, sb);
    };
    if (backend_ != Backend::Disk) {
        const size_t slot_base = (size_t)slot * (size_t)max_blocks_;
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
            // K and V planes are contiguous 4-token groups in both layouts.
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
        return;
    }
    int64_t loaded_block = -1;
    const uint8_t* block_ptr = nullptr;
    for (int i = 0; i < n; ++i) {
        const int64_t t = first + i;
        if (t < 0 || t / 4 >= max_blocks_)
            throw std::runtime_error("kv read_seq_q8: out of range");
        const int64_t block = t / 4;
        if (block != loaded_block) {
            if (pending_block_[(size_t)slot] == block)
                block_ptr = pending_buf_.data() + (size_t)slot * blk_b;
            else
                block_ptr = load_block(slot, block);
            loaded_block = block;
        }
        copy_tok(block_ptr, (int)(t % 4), i);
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
    const int64_t key_base = (uint64_t)slot * (uint64_t)max_blocks_;
    auto copy_tok = [&](const uint8_t* blk, int local, int i) {
        std::memcpy(k_out + (size_t)i * kv_dim_, blk + (size_t)local * hb, hb);
        std::memcpy(v_out + (size_t)i * kv_dim_, blk + plane + (size_t)local * hb, hb);
        const size_t sbase = (size_t)8 * kv_dim_ + (size_t)local * 2 * sb;
        std::memcpy(k_scale_out + (size_t)i * sc, blk + sbase, sb);
        std::memcpy(v_scale_out + (size_t)i * sc, blk + sbase + sb, sb);
    };
    if (backend_ != Backend::Disk) {
        const int64_t slot_base = (size_t)slot * (size_t)max_blocks_;
        for (int i = 0; i < n; ++i) {
            const int64_t t = tokens[i];
            if (t < 0) throw std::runtime_error("kv gather_q8: negative token index");
            const int64_t block = t / 4;
            if (block >= max_blocks_) throw std::runtime_error("kv gather_q8: token out of range");
            const uint8_t* blk = map_ + (size_t)(slot_base + block) * blk_b;
            copy_tok(blk, (int)(t % 4), i);
        }
        cache_hits_ += (uint64_t)n;
        return;
    }
    const uint64_t kub = (uint64_t)key_base;
    const size_t mask = (size_t)(cache_blocks_ - 1);
    auto cache_idx = [&](uint64_t key) -> size_t {
        const uint64_t h = key * 0x9E3779B97F4A7C15ull;
        return (size_t)((h >> 32) ^ h) & mask;
    };
    struct Src { uint64_t key; int local; bool hit; const uint8_t* ptr; };
    std::vector<Src> src((size_t)n);
    std::vector<uint64_t> misses;
    for (int i = 0; i < n; ++i) {
        const int64_t t = tokens[i];
        if (t < 0) throw std::runtime_error("kv gather_q8: negative token index");
        const int64_t block = t / 4;
        if (block >= max_blocks_) throw std::runtime_error("kv gather_q8: token out of range");
        const uint64_t key = kub + (uint64_t)block;
        const int local = (int)(t % 4);
        if (pending_block_[(size_t)slot] == block) {
            src[(size_t)i] = {key, local, true,
                              pending_buf_.data() + (size_t)slot * blk_b};
        } else {
            const size_t ci = cache_idx(key);
            if (cache_key_[ci] == key) {
                cache_hits_++;
                src[(size_t)i] = {key, local, true, cache_buf_.data() + ci * blk_b};
            } else {
                src[(size_t)i] = {key, local, false, nullptr};
                misses.push_back(key);
            }
        }
    }
    if (!misses.empty()) {
        std::sort(misses.begin(), misses.end());
        misses.erase(std::unique(misses.begin(), misses.end()), misses.end());
        const int nm = (int)misses.size();
        cache_misses_ += (uint64_t)nm;
        file_reads_ += (uint64_t)nm;
        std::vector<uint8_t> tmp((size_t)nm * blk_b);
        bool ok = false;
        if (nm >= 8) {
            struct io_uring ring;
            constexpr unsigned kQ = 128;
            if (io_uring_queue_init(kQ, &ring, 0) == 0) {
                int submitted = 0, completed = 0;
                bool failed = false;
                while (completed < nm && !failed) {
                    while (submitted < nm && submitted - completed < (int)kQ) {
                        struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
                        if (!sqe) break;
                        io_uring_prep_read(sqe, fd_kv_,
                                           tmp.data() + (size_t)submitted * blk_b,
                                           (unsigned)blk_b,
                                           (off_t)(misses[(size_t)submitted] * (uint64_t)blk_b));
                        io_uring_sqe_set_data64(sqe, (uint64_t)submitted);
                        submitted++;
                    }
                    if (io_uring_submit(&ring) < 0) { failed = true; break; }
                    struct io_uring_cqe* cqe = nullptr;
                    if (io_uring_wait_cqe(&ring, &cqe) < 0) { failed = true; break; }
                    if (cqe->res != (int)blk_b) failed = true;
                    io_uring_cqe_seen(&ring, cqe);
                    completed++;
                }
                io_uring_queue_exit(&ring);
                ok = !failed;
            }
        }
        if (!ok) {
            for (int b = 0; b < nm; ++b)
                pread_exact(fd_kv_, tmp.data() + (size_t)b * blk_b, blk_b,
                            misses[(size_t)b] * (uint64_t)blk_b);
        }
        for (int i = 0; i < n; ++i) {
            const Src& sref = src[(size_t)i];
            const uint8_t* blk = sref.ptr;
            if (!sref.hit) {
                const int b = (int)(std::lower_bound(misses.begin(), misses.end(), sref.key) -
                                    misses.begin());
                blk = tmp.data() + (size_t)b * blk_b;
            }
            copy_tok(blk, sref.local, i);
        }
        for (int b = 0; b < nm; ++b) {
            const size_t ci = cache_idx(misses[(size_t)b]);
            if (cache_key_[ci] != misses[(size_t)b]) {
                std::memcpy(cache_buf_.data() + ci * blk_b,
                            tmp.data() + (size_t)b * blk_b, blk_b);
                cache_key_[ci] = misses[(size_t)b];
            }
        }
    } else {
        for (int i = 0; i < n; ++i) copy_tok(src[(size_t)i].ptr, src[(size_t)i].local, i);
    }
}

void KvDiskStore::write_pooled(int slot, int64_t block, const uint16_t* pooled_bits) {
    (void)pooled_bits;
    if (slot < 0 || slot >= n_slots_) throw std::runtime_error("kv pooled: bad slot");
    if (block >= max_blocks_) throw std::runtime_error("kv pooled: block exceeds max_blocks");
    // Pooled indexer state is kept on the GPU (and in checkpoints); no disk sidecar is needed.
}

void KvDiskStore::gather(int slot, const int32_t* tokens, int n, uint16_t* k_out,
                         uint16_t* v_out) {
    if (slot < 0 || slot >= n_slots_) throw std::runtime_error("kv gather: bad slot");
    const size_t hb = (size_t)kv_dim_ * 2;
    const size_t plane_b = (size_t)block_bytes_ / 2;
    if (backend_ != Backend::Disk) {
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
        return;
    }
    const int64_t half_bytes = (int64_t)kv_dim_ * 2;
    const uint64_t key_base = (uint64_t)slot * (uint64_t)max_blocks_;
    const size_t mask = (size_t)(cache_blocks_ - 1);
    auto cache_idx = [&](uint64_t key) -> size_t {
        const uint64_t h = key * 0x9E3779B97F4A7C15ull;
        return (size_t)((h >> 32) ^ h) & mask;
    };
    struct Src { uint64_t key; int local; bool hit; const uint8_t* ptr; };
    std::vector<Src> src((size_t)n);
    std::vector<uint64_t> misses;
    for (int i = 0; i < n; ++i) {
        const int64_t t = tokens[i];
        if (t < 0) throw std::runtime_error("kv gather: negative token index");
        const int64_t block = t / 4;
        const int local = (int)(t % 4);
        const uint64_t key = key_base + (uint64_t)block;
        if (pending_block_[(size_t)slot] == block) {
            src[(size_t)i] = {key, local, true,
                              pending_buf_.data() + (size_t)slot * (size_t)block_bytes_};
        } else {
            const size_t ci = cache_idx(key);
            if (cache_key_[ci] == key) {
                cache_hits_++;
                src[(size_t)i] = {key, local, true,
                                  cache_buf_.data() + ci * (size_t)block_bytes_};
            } else {
                src[(size_t)i] = {key, local, false, nullptr};
                misses.push_back(key);
            }
        }
    }
    if (!misses.empty()) {
        std::sort(misses.begin(), misses.end());
        misses.erase(std::unique(misses.begin(), misses.end()), misses.end());
        const int nm = (int)misses.size();
        cache_misses_ += (uint64_t)nm;
        file_reads_ += (uint64_t)nm;
        std::vector<uint8_t> tmp((size_t)nm * (size_t)block_bytes_);
        bool ok = false;
        if (nm >= 8) {
            struct io_uring ring;
            constexpr unsigned kQ = 128;
            if (io_uring_queue_init(kQ, &ring, 0) == 0) {
                int submitted = 0, completed = 0;
                bool failed = false;
                while (completed < nm && !failed) {
                    while (submitted < nm && submitted - completed < (int)kQ) {
                        struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
                        if (!sqe) break;
                        io_uring_prep_read(sqe, fd_kv_,
                                           tmp.data() + (size_t)submitted * (size_t)block_bytes_,
                                           (unsigned)block_bytes_,
                                           (off_t)(misses[(size_t)submitted] *
                                                   (uint64_t)block_bytes_));
                        io_uring_sqe_set_data64(sqe, (uint64_t)submitted);
                        submitted++;
                    }
                    if (io_uring_submit(&ring) < 0) { failed = true; break; }
                    struct io_uring_cqe* cqe = nullptr;
                    if (io_uring_wait_cqe(&ring, &cqe) < 0) { failed = true; break; }
                    if (cqe->res != (int)block_bytes_) failed = true;
                    io_uring_cqe_seen(&ring, cqe);
                    completed++;
                }
                io_uring_queue_exit(&ring);
                ok = !failed;
            }
        }
        if (!ok) {
            for (int b = 0; b < nm; ++b)
                pread_exact(fd_kv_, tmp.data() + (size_t)b * (size_t)block_bytes_,
                            (size_t)block_bytes_,
                            misses[(size_t)b] * (uint64_t)block_bytes_);
        }
        {
            const size_t hb2 = (size_t)kv_dim_ * 2;
            const size_t plane2 = (size_t)block_bytes_ / 2;
            int i = 0;
            while (i < n) {
                const Src& sref = src[(size_t)i];
                const uint8_t* blk;
                if (sref.hit) {
                    blk = sref.ptr;
                } else {
                    const int b = (int)(std::lower_bound(misses.begin(), misses.end(), sref.key) -
                                        misses.begin());
                    blk = tmp.data() + (size_t)b * (size_t)block_bytes_;
                }
                const int64_t t = tokens[i];
                if (sref.local == 0 && i + 3 < n && tokens[i + 1] == t + 1 &&
                    tokens[i + 2] == t + 2 && tokens[i + 3] == t + 3) {
                    std::memcpy(k_out + (size_t)i * kv_dim_, blk, plane2);
                    std::memcpy(v_out + (size_t)i * kv_dim_, blk + plane2, plane2);
                    i += 4;
                    continue;
                }
                std::memcpy(k_out + (size_t)i * kv_dim_, blk + (size_t)sref.local * hb2, hb2);
                std::memcpy(v_out + (size_t)i * kv_dim_, blk + plane2 + (size_t)sref.local * hb2, hb2);
                i++;
            }
        }
        for (int b = 0; b < nm; ++b) {
            const size_t ci = cache_idx(misses[(size_t)b]);
            if (cache_key_[ci] != misses[(size_t)b]) {
                std::memcpy(cache_buf_.data() + ci * (size_t)block_bytes_,
                            tmp.data() + (size_t)b * (size_t)block_bytes_,
                            (size_t)block_bytes_);
                cache_key_[ci] = misses[(size_t)b];
            }
        }
    } else {
        const size_t hb2 = (size_t)kv_dim_ * 2;
        const size_t plane2 = (size_t)block_bytes_ / 2;
        int i = 0;
        while (i < n) {
            const Src& sref = src[(size_t)i];
            const uint8_t* blk = sref.ptr;
            const int64_t t = tokens[i];
            if (sref.local == 0 && i + 3 < n && tokens[i + 1] == t + 1 &&
                tokens[i + 2] == t + 2 && tokens[i + 3] == t + 3) {
                std::memcpy(k_out + (size_t)i * kv_dim_, blk, plane2);
                std::memcpy(v_out + (size_t)i * kv_dim_, blk + plane2, plane2);
                i += 4;
                continue;
            }
            std::memcpy(k_out + (size_t)i * kv_dim_, blk + (size_t)sref.local * hb2, hb2);
            std::memcpy(v_out + (size_t)i * kv_dim_, blk + plane2 + (size_t)sref.local * hb2, hb2);
            i++;
        }
    }
}

void KvDiskStore::read_sequential(int slot, int64_t first, int n, uint16_t* k_out,
                                  uint16_t* v_out) {
    if (slot < 0 || slot >= n_slots_) throw std::runtime_error("kv read_sequential: bad slot");
    const size_t hb = (size_t)kv_dim_ * 2;
    const size_t plane_b = (size_t)block_bytes_ / 2;
    if (backend_ != Backend::Disk) {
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
        return;
    }
    int64_t loaded_block = -1;
    const uint8_t* block_ptr = nullptr;
    for (int i = 0; i < n; ++i) {
        const int64_t t = first + i;
        const int64_t block = t / 4;
        const int local = (int)(t % 4);
        if (block != loaded_block) {
            if (pending_block_[(size_t)slot] == block)
                block_ptr = pending_buf_.data() + (size_t)slot * (size_t)block_bytes_;
            else
                block_ptr = load_block(slot, block);
            loaded_block = block;
        }
        std::memcpy(k_out + (size_t)i * kv_dim_, block_ptr + (size_t)local * hb, hb);
        std::memcpy(v_out + (size_t)i * kv_dim_, block_ptr + plane_b + (size_t)local * hb, hb);
    }
}

}  // namespace xxq
