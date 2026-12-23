#include "kv_disk.hpp"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <liburing.h>
#include <algorithm>
#include <unordered_map>
#include <stdexcept>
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
    if (fd_kv_ >= 0) { ::close(fd_kv_); fd_kv_ = -1; }
    if (fd_pooled_ >= 0) { ::close(fd_pooled_); fd_pooled_ = -1; }
}

void KvDiskStore::open(const std::string& kv_path, int n_slots, int kv_dim,
                       int64_t max_context_tokens, int pooled_dim, int cache_blocks) {
    close();
    n_slots_ = n_slots;
    kv_dim_ = kv_dim;
    pooled_dim_ = pooled_dim;
    max_blocks_ = (max_context_tokens + 3) / 4 + 1;
    token_bytes_ = (int64_t)kv_dim * 2 * 2;  // K halfs + V halfs
    block_bytes_ = token_bytes_ * 4;
    cache_blocks_ = cache_blocks;
    if (cache_blocks_ <= 0) cache_blocks_ = 1;
    // Round cache slot count to a power of two for direct-mapped indexing.
    int pow2 = 1;
    while (pow2 < cache_blocks_) pow2 <<= 1;
    cache_blocks_ = pow2;
    cache_buf_.assign((size_t)cache_blocks_ * (size_t)block_bytes_, 0);
    cache_key_.assign((size_t)cache_blocks_, UINT64_MAX);
    pending_block_.assign((size_t)n_slots_, -1);
    pending_buf_.assign((size_t)n_slots_ * (size_t)block_bytes_, 0);
    fd_kv_ = open_rw(kv_path);
    fd_pooled_ = open_rw(kv_path + ".pooled");
    if (::ftruncate(fd_kv_, 0) != 0 || ::ftruncate(fd_pooled_, 0) != 0)
        throw std::runtime_error("truncate kv files failed");
    cache_hits_ = cache_misses_ = file_reads_ = block_writes_ = 0;
}

void KvDiskStore::reset_session() {
    if (fd_kv_ >= 0) {
        if (::ftruncate(fd_kv_, 0) != 0) throw std::runtime_error("truncate kv failed");
        ::lseek(fd_kv_, 0, SEEK_SET);
    }
    if (fd_pooled_ >= 0) {
        if (::ftruncate(fd_pooled_, 0) != 0) throw std::runtime_error("truncate pooled failed");
        ::lseek(fd_pooled_, 0, SEEK_SET);
    }
    std::fill(cache_key_.begin(), cache_key_.end(), UINT64_MAX);
    std::fill(pending_block_.begin(), pending_block_.end(), -1);
    cache_hits_ = cache_misses_ = file_reads_ = block_writes_ = 0;
}

void KvDiskStore::sync() {
    if (fd_kv_ >= 0) ::fdatasync(fd_kv_);
    if (fd_pooled_ >= 0) ::fdatasync(fd_pooled_);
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
    // Fibonacci-style multiplicative hash to spread sequential blocks across direct-mapped slots.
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
    // Keep the completed block hot in the cache so the immediately following attention can reuse it.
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
    if (pending_block_[(size_t)slot] != block) {
        pending_block_[(size_t)slot] = block;
    }
    uint8_t* base = pending_buf_.data() + (size_t)slot * (size_t)block_bytes_;
    const int64_t half_bytes = (int64_t)kv_dim_ * 2;
    std::memcpy(base + (size_t)local * (size_t)token_bytes_, k_bits, (size_t)half_bytes);
    std::memcpy(base + (size_t)local * (size_t)token_bytes_ + (size_t)half_bytes, v_bits,
                (size_t)half_bytes);
    // Write this token's K/V through to the authoritative file immediately (2 KiB buffered pwrite),
    // so even the current incomplete block's valid tokens exist on disk at all times.
    const uint64_t key = (uint64_t)slot * (uint64_t)max_blocks_ + (uint64_t)block;
    const uint64_t off = key * (uint64_t)block_bytes_ + (uint64_t)local * (uint64_t)token_bytes_;
    size_t done = 0;
    const size_t n = (size_t)token_bytes_;
    const uint8_t* tsrc = base + (size_t)local * (size_t)token_bytes_;
    while (done < n) {
        ssize_t w = ::pwrite(fd_kv_, tsrc + done, n - done, (off_t)(off + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("kv token pwrite failed: ") + strerror(errno));
        }
        done += (size_t)w;
    }
    if (local == 3) {
        // Keep the freshly completed block hot in the cache without rewriting the file.
        const uint64_t h = key * 0x9E3779B97F4A7C15ull;
        const size_t idx = (size_t)((h >> 32) ^ h) & (size_t)(cache_blocks_ - 1);
        if (cache_key_[idx] != key) {
            std::memcpy(cache_buf_.data() + idx * (size_t)block_bytes_, base, (size_t)block_bytes_);
            cache_key_[idx] = key;
        }
        block_writes_++;
        pending_block_[(size_t)slot] = -1;
    }
}

void KvDiskStore::write_pooled(int slot, int64_t block, const uint16_t* pooled_bits) {
    if (slot < 0 || slot >= n_slots_) throw std::runtime_error("kv pooled: bad slot");
    if (block >= max_blocks_) throw std::runtime_error("kv pooled: block exceeds max_blocks");
    const uint64_t key = (uint64_t)slot * (uint64_t)max_blocks_ + (uint64_t)block;
    const size_t n = (size_t)pooled_dim_ * 2;
    size_t done = 0;
    while (done < n) {
        ssize_t w = ::pwrite(fd_pooled_, reinterpret_cast<const uint8_t*>(pooled_bits) + done,
                             n - done, (off_t)(key * n + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("pooled pwrite failed: ") + strerror(errno));
        }
        done += (size_t)w;
    }
}

void KvDiskStore::gather(int slot, const int32_t* tokens, int n, uint16_t* k_out,
                         uint16_t* v_out) {
    if (slot < 0 || slot >= n_slots_) throw std::runtime_error("kv gather: bad slot");
    const int64_t half_bytes = (int64_t)kv_dim_ * 2;
    const uint64_t key_base = (uint64_t)slot * (uint64_t)max_blocks_;
    const size_t mask = (size_t)(cache_blocks_ - 1);
    auto cache_idx = [&](uint64_t key) -> size_t {
        const uint64_t h = key * 0x9E3779B97F4A7C15ull;
        return (size_t)((h >> 32) ^ h) & mask;
    };
    // First pass: classify each token's block as pending/hit or miss.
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
        // Copy every token's rows before inserting misses into the cache (hit pointers may be evicted).
        for (int i = 0; i < n; ++i) {
            const Src& sref = src[(size_t)i];
            const uint8_t* srcb;
            if (sref.hit) {
                srcb = sref.ptr + (size_t)sref.local * (size_t)token_bytes_;
            } else {
                const int b = (int)(std::lower_bound(misses.begin(), misses.end(), sref.key) -
                                    misses.begin());
                srcb = tmp.data() + (size_t)b * (size_t)block_bytes_ +
                       (size_t)sref.local * (size_t)token_bytes_;
            }
            std::memcpy(k_out + (size_t)i * kv_dim_, srcb, (size_t)half_bytes);
            std::memcpy(v_out + (size_t)i * kv_dim_, srcb + (size_t)half_bytes, (size_t)half_bytes);
        }
        // Insert the loaded blocks into the direct-mapped cache.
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
        for (int i = 0; i < n; ++i) {
            const Src& sref = src[(size_t)i];
            const uint8_t* srcb = sref.ptr + (size_t)sref.local * (size_t)token_bytes_;
            std::memcpy(k_out + (size_t)i * kv_dim_, srcb, (size_t)half_bytes);
            std::memcpy(v_out + (size_t)i * kv_dim_, srcb + (size_t)half_bytes, (size_t)half_bytes);
        }
    }
}

void KvDiskStore::read_sequential(int slot, int64_t first, int n, uint16_t* k_out,
                                  uint16_t* v_out) {
    if (slot < 0 || slot >= n_slots_) throw std::runtime_error("kv read_sequential: bad slot");
    const int64_t half_bytes = (int64_t)kv_dim_ * 2;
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
        const uint8_t* src = block_ptr + (size_t)local * (size_t)token_bytes_;
        std::memcpy(k_out + (size_t)i * kv_dim_, src, (size_t)half_bytes);
        std::memcpy(v_out + (size_t)i * kv_dim_, src + (size_t)half_bytes, (size_t)half_bytes);
    }
}

}  // namespace xxq
