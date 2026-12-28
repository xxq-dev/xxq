#include "gpu_model.hpp"
#include "engine_log.hpp"

#include "../cuda/vision_ops.hpp"
#include "../vision/preprocess.hpp"

#include <fstream>
#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <stdexcept>

#include <cuda_runtime.h>
#include <sys/mman.h>
#include <liburing.h>
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>

#include "../cuda/exl3_gemv.hpp"
#include "../cuda/prefill_ops.hpp"
#include "../cuda/qsa_indexer.hpp"
#include "../cuda/ops.hpp"
#include "../model/ngram.hpp"
#include "../quant/exl3.hpp"
#include "../quant/fp16.hpp"
#include <liburing.h>

namespace xxq {

static std::string default_kv_file() {
    namespace fs = std::filesystem;
    fs::path dir;
    if (const char* x = std::getenv("XDG_CACHE_HOME"); x && *x) dir = fs::path(x) / "xxq";
    else if (const char* h = std::getenv("HOME"); h && *h) dir = fs::path(h) / ".cache" / "xxq";
    else dir = fs::path(std::filesystem::temp_directory_path()) / "xxq";
    std::error_code ec;
    fs::create_directories(dir, ec);
    return (dir / "kv.bin").string();
}


namespace {
constexpr size_t kArenaFloats = 12u * 1024u * 1024u;  // 48 MiB decode activation bump arena
inline void cuda_ok(cudaError_t e, const char* what) { cuda::check_cuda(e, what); }
inline bool is_bf16(const TensorRef& t) { return t.dtype == "BF16"; }
inline bool env_flag(const char* name, bool def) {
    const char* e = std::getenv(name);
    if (!e || !*e) return def;
    return std::atoi(e) != 0;
}
inline bool ram_exclusive_mode() {
    // Default keeps a RAM mirror of promoted experts while spare pinned slots are available:
    // eviction then needs no D2H copy, and duplicates are evicted first when RAM space is tight.
    static const bool excl = env_flag("XXQ_RAM_EXCLUSIVE", false);
    return excl;
}
inline bool keep_decode_page_cache() {
    // Keep clean read-only safetensors pages after buffered decode reads (paired with
    // POSIX_FADV_RANDOM); Linux reclaims them without swapping. Set XXQ_DECODE_FADVISE=1 to
    // revert to per-read POSIX_FADV_DONTNEED.
    static const bool keep = []() {
        const char* e = std::getenv("XXQ_DECODE_FADVISE");
        return !(e && std::atoi(e) != 0);
    }();
    return keep;
}

size_t read_meminfo_bytes(const char* key) {
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    size_t got = 0;
    const size_t klen = std::strlen(key);
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, key, klen) == 0) {
            unsigned long long v = 0;
            if (std::sscanf(line + klen, ": %llu kB", &v) == 1) { got = (size_t)v * 1024u; break; }
        }
    }
    std::fclose(f);
    return got;
}
size_t read_mem_available_bytes() { return read_meminfo_bytes("MemAvailable"); }
size_t read_mem_total_bytes() { return read_meminfo_bytes("MemTotal"); }
inline void lru_unlink(int s, std::vector<int>& prev, std::vector<int>& next, int& head, int& tail) {
    const int p = prev[(size_t)s], n = next[(size_t)s];
    if (p >= 0) next[(size_t)p] = n; else head = n;
    if (n >= 0) prev[(size_t)n] = p; else tail = p;
    prev[(size_t)s] = next[(size_t)s] = -1;
}
inline void lru_push_front(int s, std::vector<int>& prev, std::vector<int>& next, int& head, int& tail) {
    prev[(size_t)s] = -1;
    next[(size_t)s] = head;
    if (head >= 0) prev[(size_t)head] = s; else tail = s;
    head = s;
}
inline void lru_touch(int s, std::vector<int>& prev, std::vector<int>& next, int& head, int& tail) {
    if (head == s) return;
    lru_unlink(s, prev, next, head, tail);
    lru_push_front(s, prev, next, head, tail);
}
inline int lru_pop_back(std::vector<int>& prev, std::vector<int>& next, int& head, int& tail) {
    const int s = tail;
    lru_unlink(s, prev, next, head, tail);
    return s;
}
}  // namespace

void GpuModel::tick_freq() {
    static const int decay_shift = []() {
        const char* e = std::getenv("XXQ_FREQ_DECAY_SHIFT");
        int v = e ? std::atoi(e) : 24;
        return std::max(8, std::min(30, v));
    }();
    if ((++freq_accesses_ & ((1ull << decay_shift) - 1)) == 0) {
        for (auto& v : exp_freq_) v >>= 1;
        for (auto& v : ram_freq_) v >>= 1;
    }
}

int GpuModel::lfu_evict_slot(std::vector<int>& prev, std::vector<int>& next, int& head, int& tail,
                             const std::vector<int>& slot_key, const std::vector<uint32_t>& freq,
                             int protect_layer, int num_experts) {
    // Never evict a slot belonging to the layer currently being computed: all experts used by the
    // active MoE call must stay resident until the call finishes. When the learned forecaster is
    // active, pick the global minimum predicted future-usage score across eligible VRAM slots
    // (tie-breaking by oldest LRU tail order).
    int best = -1;
    if (forecaster_.ready()) {
        float bests = 1e30f;
        int cur = tail;
        while (cur >= 0) {
            const int k = slot_key[(size_t)cur];
            const bool eligible =
                !(k >= 0 && num_experts > 0 && protect_layer >= 0 && k / num_experts == protect_layer);
            if (eligible) {
                const float s = (k >= 0) ? forecaster_.score(k) : -1e30f;
                if (best < 0 || s < bests) { bests = s; best = cur; }
            }
            cur = prev[(size_t)cur];
        }
    } else {
        static const bool evict_lru = std::getenv("XXQ_EVICT_LRU") != nullptr;
        const int kSample = evict_lru ? 1 : 32;
        uint32_t bestf = UINT32_MAX;
        int cur = tail;
        int seen = 0;
        while (cur >= 0 && seen < kSample) {
            const int k = slot_key[(size_t)cur];
            const bool eligible =
                !(k >= 0 && num_experts > 0 && protect_layer >= 0 && k / num_experts == protect_layer);
            if (eligible) {
                const uint32_t f = (k >= 0) ? freq[(size_t)k] : UINT32_MAX;
                if (best < 0 || f < bestf) { bestf = f; best = cur; }
                ++seen;
            }
            cur = prev[(size_t)cur];
        }
    }
    if (best < 0) best = tail;
    const int p = prev[(size_t)best], nx = next[(size_t)best];
    if (p >= 0) next[(size_t)p] = nx; else head = nx;
    if (nx >= 0) prev[(size_t)nx] = p; else tail = p;
    prev[(size_t)best] = next[(size_t)best] = -1;
    return best;
}

void GpuModel::ram_release_after_copy(int rslot, int key) {
    if (rslot < 0 || rslot >= ram_slots_) return;
    if (ram_protected_[(size_t)rslot]) return;  // pinned layers keep their RAM copy
    if (key >= 0 && key < (int)ram_map_.size() && ram_map_[(size_t)key] == rslot) {
        ram_map_[(size_t)key] = -1;
        ram_slot_mapidx_[(size_t)rslot] = -1;
    }
    if (ram_prev_[(size_t)rslot] >= 0 || ram_next_[(size_t)rslot] >= 0 ||
        ram_head_ == rslot || ram_tail_ == rslot) {
        lru_unlink(rslot, ram_prev_, ram_next_, ram_head_, ram_tail_);
    }
    if (!ram_slot_ev_[(size_t)rslot]) {
        cuda_ok(cudaEventCreateWithFlags(&ram_slot_ev_[(size_t)rslot], cudaEventDisableTiming),
                "create ram release event");
    }
    cuda_ok(cudaEventRecord(ram_slot_ev_[(size_t)rslot], aux_stream_), "record ram release");
    ram_released_.push_back(rslot);
}

size_t GpuModel::kv_registered_bytes() const {
    size_t total = 0;
    const size_t blk_b = (size_t)kv_.block_bytes();
    for (int64_t rb : kv_reg_blocks_) {
        if (rb > 0) total += (size_t)rb * blk_b;
    }
    if (mtp_kv_reg_blocks_ > 0 && mtp_kv_block_bytes_ > 0)
        total += (size_t)mtp_kv_reg_blocks_ * (size_t)mtp_kv_block_bytes_;
    return total;
}

int GpuModel::ram_find_victim_below(int limit_slots) const {
    if (limit_slots <= 0) return -1;
    int best_dup = -1;
    uint32_t best_dup_f = UINT32_MAX;
    for (int s = 0; s < limit_slots; ++s) {
        if (ram_protected_[(size_t)s]) continue;
        const int k = ram_slot_mapidx_[(size_t)s];
        if (k < 0) continue;
        if (exp_map_[(size_t)k] < 0) continue;
        const uint32_t f = ram_freq_[(size_t)k];
        if (best_dup < 0 || f < best_dup_f || (f == best_dup_f && s < best_dup)) {
            best_dup = s; best_dup_f = f;
        }
    }
    if (best_dup >= 0) return best_dup;
    constexpr int kSample = 48;
    int best = -1;
    uint32_t best_f = UINT32_MAX;
    int cur = ram_tail_;
    int seen = 0;
    while (cur >= 0 && seen < kSample) {
        if (cur < limit_slots && !ram_protected_[(size_t)cur]) {
            const int k = ram_slot_mapidx_[(size_t)cur];
            if (k >= 0) {
                const uint32_t f = ram_freq_[(size_t)k];
                if (best < 0 || f < best_f) { best = cur; best_f = f; }
                ++seen;
            }
        }
        cur = ram_prev_[(size_t)cur];
    }
    if (best >= 0) return best;
    for (int s = limit_slots - 1; s >= 0; --s) {
        if (!(ram_protected_[(size_t)s] & 1u)) return s;
    }
    return -1;
}

bool GpuModel::shrink_ram_cache_one_slab(size_t min_slabs, size_t upcoming_kv_bytes) {
    if (!dynamic_ram_cache_ || !ram_pinned_ || ram_slabs_.size() <= min_slabs) return false;
    // Synchronize both streams once per slab shrink (~35K tokens) so zero-copy kernels and aux
    // H2D/D2H copies referencing the tail slab are strictly complete before cudaFreeHost.
    cuda_ok(cudaStreamSynchronize(0), "slab shrink sync 0");
    if (aux_stream_) cuda_ok(cudaStreamSynchronize(aux_stream_), "slab shrink sync aux");
    for (int s : zc_pin_slots_) {
        if (s >= 0 && s < (int)ram_protected_.size()) ram_protected_[(size_t)s] &= (uint8_t)~2u;
    }
    zc_pin_slots_.clear();
    for (int s : fc_pin_slots_) {
        if (s >= 0 && s < (int)ram_protected_.size()) ram_protected_[(size_t)s] &= (uint8_t)~4u;
    }
    fc_pin_slots_.clear();
    fc_swap_pending_ = false;
    expert_copies_pending_ = false;
    std::fill(pin_ring_busy_.begin(), pin_ring_busy_.end(), (uint8_t)0);

    const int lo = (int)((ram_slabs_.size() - 1) * (size_t)kRamSlabSlots);
    const int hi = ram_active_slots_;
    const size_t rec = (size_t)exp_record_size_;

    // After aux_stream_ sync, every slot in ram_released_ is idle; reclaim < lo, drop >= lo.
    for (int s : ram_released_) {
        if (s >= 0 && s < lo) ram_free_.push_back(s);
    }
    ram_released_.clear();

    // Purge tail indices >= lo from ram_free_.
    {
        size_t w = 0;
        for (size_t i = 0; i < ram_free_.size(); ++i) {
            if (ram_free_[i] < lo) ram_free_[w++] = ram_free_[i];
        }
        ram_free_.resize(w);
    }

    auto unlink_if_linked = [&](int s) {
        if (ram_prev_[(size_t)s] >= 0 || ram_next_[(size_t)s] >= 0 ||
            ram_head_ == s || ram_tail_ == s) {
            lru_unlink(s, ram_prev_, ram_next_, ram_head_, ram_tail_);
        }
    };

    // Migrate layer-pinned experts from [lo, hi) into slots < lo so pinned layers stay resident.
    for (int s = lo; s < hi; ++s) {
        if (!(ram_protected_[(size_t)s] & 1u)) continue;
        const int key = ram_slot_mapidx_[(size_t)s];
        if (key < 0) continue;
        int dst = -1;
        if (!ram_free_.empty()) {
            dst = ram_free_.back();
            ram_free_.pop_back();
        } else {
            dst = ram_find_victim_below(lo);
            if (dst >= 0) {
                unlink_if_linked(dst);
                const int old_dst = ram_slot_mapidx_[(size_t)dst];
                if (old_dst >= 0 && old_dst < (int)ram_map_.size() && ram_map_[(size_t)old_dst] == dst)
                    ram_map_[(size_t)old_dst] = -1;
            }
        }
        if (dst >= 0) {
            std::memcpy(ram_slot_ptr(dst), ram_slot_ptr(s), rec);
            ram_slot_mapidx_[(size_t)dst] = key;
            ram_map_[(size_t)key] = dst;
            ram_protected_[(size_t)dst] = 1u;
        } else {
            if (key < (int)ram_map_.size() && ram_map_[(size_t)key] == s)
                ram_map_[(size_t)key] = -1;
        }
        unlink_if_linked(s);
        ram_slot_mapidx_[(size_t)s] = -1;
        ram_protected_[(size_t)s] = 0;
    }

    // Evict all remaining slots in [lo, hi).
    for (int s = lo; s < hi; ++s) {
        unlink_if_linked(s);
        const int old = ram_slot_mapidx_[(size_t)s];
        if (old >= 0 && old < (int)ram_map_.size() && ram_map_[(size_t)old] == s)
            ram_map_[(size_t)old] = -1;
        ram_slot_mapidx_[(size_t)s] = -1;
        ram_protected_[(size_t)s] = 0;
        if (s < (int)ram_slot_ev_.size() && ram_slot_ev_[(size_t)s]) {
            cudaEventDestroy(ram_slot_ev_[(size_t)s]);
            ram_slot_ev_[(size_t)s] = nullptr;
        }
    }

    ram_slot_mapidx_.resize((size_t)lo);
    ram_prev_.resize((size_t)lo);
    ram_next_.resize((size_t)lo);
    ram_protected_.resize((size_t)lo);
    ram_slot_ev_.resize((size_t)lo);

    cudaFreeHost(ram_slabs_.back());
    ram_slabs_.pop_back();
    ram_active_slots_ = lo;
    ram_slots_ = lo;
    ram_bytes_ = (size_t)lo * rec;
    const size_t avail_after = read_mem_available_bytes();
    log_info("RAM slab shrink: slabs=%zu active_slots=%d (%.0f MiB) avail=%.0f MiB kv_reg=%.0f MiB upcoming=%.0f MiB",
             ram_slabs_.size(), ram_active_slots_,
             (double)ram_bytes_ / (1024.0 * 1024.0),
             (double)avail_after / (1024.0 * 1024.0),
             (double)kv_registered_bytes() / (1024.0 * 1024.0),
             (double)upcoming_kv_bytes / (1024.0 * 1024.0));
    return true;
}

void GpuModel::maybe_shrink_ram_cache_for_kv(size_t upcoming_kv_bytes) {
    if (!dynamic_ram_cache_ || !ram_pinned_ || ram_slabs_.empty()) return;
    static const size_t kMinSlabsNormal = []() {
        const char* e = std::getenv("XXQ_RAM_MIN_SLABS");
        return (e && *e) ? (size_t)std::max(0, std::atoi(e)) : (size_t)8;
    }();
    static const size_t kShrinkMargin = 256ull << 20;
    const size_t target_floor = ram_os_reserve_bytes_ + upcoming_kv_bytes + kShrinkMargin;
    const size_t emerg_floor = (1024ull << 20) + upcoming_kv_bytes;
    while (true) {
        const size_t live_avail = read_mem_available_bytes();
        if (live_avail == 0 || live_avail >= target_floor) break;
        const size_t min_slabs = (live_avail < emerg_floor) ? std::min<size_t>(2, kMinSlabsNormal)
                                                            : kMinSlabsNormal;
        if (!shrink_ram_cache_one_slab(min_slabs, upcoming_kv_bytes)) break;
    }
}

void GpuModel::regrow_ram_cache() {
    if (!dynamic_ram_cache_ || !ram_pinned_ || exp_record_size_ == 0) return;
    const size_t rec = (size_t)exp_record_size_;
    const size_t slab_bytes = (size_t)kRamSlabSlots * rec;
    const size_t kv_reg = kv_registered_bytes();
    const size_t rem_init_kv = (ram_init_kv_bytes_ > kv_reg) ? (ram_init_kv_bytes_ - kv_reg) : 0;
    const size_t need_floor = ram_os_reserve_bytes_ + rem_init_kv + slab_bytes + (256ull << 20);
    int added = 0;
    while (ram_active_slots_ + kRamSlabSlots <= ram_max_slots_) {
        const size_t live_avail = read_mem_available_bytes();
        if (live_avail == 0 || live_avail < need_floor) break;
        void* slab = nullptr;
        cudaError_t he = cudaHostAlloc(&slab, slab_bytes, cudaHostAllocDefault);
        if (he != cudaSuccess) {
            cudaGetLastError();
            break;
        }
        const int old_slots = ram_active_slots_;
        const int new_slots = old_slots + kRamSlabSlots;
        ram_slabs_.push_back(reinterpret_cast<uint8_t*>(slab));
        ram_slot_mapidx_.resize((size_t)new_slots, -1);
        ram_prev_.resize((size_t)new_slots, -1);
        ram_next_.resize((size_t)new_slots, -1);
        ram_protected_.resize((size_t)new_slots, 0);
        ram_slot_ev_.resize((size_t)new_slots, nullptr);
        for (int s = new_slots - 1; s >= old_slots; --s) ram_free_.push_back(s);
        ram_active_slots_ = new_slots;
        ram_slots_ = new_slots;
        ram_bytes_ = (size_t)new_slots * rec;
        ++added;
    }
    if (added > 0) {
        log_info("RAM slab regrow: +%d slabs -> slabs=%zu active_slots=%d (%.0f MiB) avail=%.0f MiB",
                 added, ram_slabs_.size(), ram_active_slots_,
                 (double)ram_bytes_ / (1024.0 * 1024.0),
                 (double)read_mem_available_bytes() / (1024.0 * 1024.0));
    }
}

bool GpuModel::ensure_kv_registered(int slot, int64_t block_needed) {
    if (!kv_.host_ptr()) return false;
    if (slot < 0 || slot >= n_qsa_) return false;
    if ((int)kv_reg_blocks_.size() != n_qsa_) kv_reg_blocks_.assign((size_t)n_qsa_, 0);
    const int64_t max_blocks = kv_.max_blocks();
    const int64_t want = std::min<int64_t>(max_blocks, block_needed + 1);
    if (want <= kv_reg_blocks_[(size_t)slot]) return true;
    const int64_t chunk_blocks = 2048;  // 2048 * 8 KiB = 16 MiB (FP16) or ~8.5 MiB (INT8)
    uint8_t* map = reinterpret_cast<uint8_t*>(kv_.host_ptr());
    const int64_t block_bytes = kv_.block_bytes();
    while (kv_reg_blocks_[(size_t)slot] < want) {
        const int64_t start = kv_reg_blocks_[(size_t)slot];
        const int64_t n = std::min<int64_t>(chunk_blocks, max_blocks - start);
        const size_t off = ((size_t)slot * (size_t)max_blocks + (size_t)start) * (size_t)block_bytes;
        const size_t bytes = (size_t)n * (size_t)block_bytes;
        if (dynamic_ram_cache_ && start > 0) {
            const size_t upcoming = (slot == 0) ? (bytes * (size_t)std::max(1, n_qsa_)) : bytes;
            maybe_shrink_ram_cache_for_kv(upcoming);
        }
        cudaError_t e = cudaHostRegister(map + off, bytes,
                                         cudaHostRegisterMapped | cudaHostRegisterPortable);
        if (e != cudaSuccess) {
            cudaGetLastError();
            log_warn("cudaHostRegister KV chunk failed (%s)", cudaGetErrorString(e));
            return false;
        }
        if (!kv_gpu_mapped_) {
            void* dp = nullptr;
            cudaError_t ge = cudaHostGetDevicePointer(&dp, map, 0);
            if (ge != cudaSuccess || dp != map) {
                if (ge != cudaSuccess) cudaGetLastError();
                log_warn("KV GPU UVA mapping unavailable; falling back");
                cudaHostUnregister(map + off);
                return false;
            }
        }
        kv_reg_blocks_[(size_t)slot] += n;
    }
    return true;
}

void GpuModel::unregister_kv_chunks() {
    if (!kv_.host_ptr()) return;
    const int64_t max_blocks = kv_.max_blocks();
    const int64_t block_bytes = kv_.block_bytes();
    const int64_t chunk_blocks = 2048;
    uint8_t* map = reinterpret_cast<uint8_t*>(kv_.host_ptr());
    for (int slot = 0; slot < n_qsa_ && slot < (int)kv_reg_blocks_.size(); ++slot) {
        int64_t start = 0;
        while (start < kv_reg_blocks_[(size_t)slot]) {
            const int64_t n = std::min<int64_t>(chunk_blocks, max_blocks - start);
            const size_t off = ((size_t)slot * (size_t)max_blocks + (size_t)start) * (size_t)block_bytes;
            cudaHostUnregister(map + off);
            start += n;
        }
    }
    kv_reg_blocks_.assign((size_t)n_qsa_, 0);
}

void GpuModel::warm_vram_from_ram() {
    if (ram_slots_ <= 0 || exp_loaded_ > 0) return;
    const size_t rec = (size_t)exp_record_size_;
    std::vector<std::pair<uint32_t, int>> entries;
    entries.reserve((size_t)ram_slots_);
    for (int key = 0; key < (int)ram_map_.size(); ++key) {
        if (ram_map_[(size_t)key] >= 0 && exp_map_[(size_t)key] < 0)
            entries.push_back({ram_freq_[(size_t)key], key});
    }
    std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    const int n = std::min<int>((int)entries.size(), exp_slots_);
    const bool direct = ram_pinned_;
    for (int i = 0; i < n; ++i) {
        if (exp_free_.empty()) break;
        const int key = entries[(size_t)i].second;
        const int rslot = ram_map_[(size_t)key];
        const int slot = exp_free_.back();
        exp_free_.pop_back();
        exp_loaded_++;
        exp_slot_mapidx_[(size_t)slot] = key;
        exp_map_[(size_t)key] = slot;
        lru_push_front(slot, exp_prev_, exp_next_, exp_head_, exp_tail_);
        uint8_t* base = exp_cache_dev_ + (size_t)slot * rec;
        const uint8_t* src = ram_slot_ptr(rslot);
        if (direct) {
            cuda_ok(cudaMemcpyAsync(base, src, rec, cudaMemcpyHostToDevice, aux_stream_),
                    "warm expert H2D");
        } else {
            const int ps = pin_ring_next_;
            pin_ring_next_ = (pin_ring_next_ + 1) % kPinRingSlots;
            if (pin_ring_busy_[(size_t)ps]) {
                cuda_ok(cudaEventSynchronize(pin_ring_ev_[(size_t)ps]), "wait pin ring warm");
                pin_ring_busy_[(size_t)ps] = 0;
            }
            uint8_t* pin = pin_ring_ + (size_t)ps * rec;
            std::memcpy(pin, src, rec);
            cuda_ok(cudaMemcpyAsync(base, pin, rec, cudaMemcpyHostToDevice, aux_stream_),
                    "warm expert H2D staged");
            cuda_ok(cudaEventRecord(pin_ring_ev_[(size_t)ps], aux_stream_), "record warm event");
            pin_ring_busy_[(size_t)ps] = 1;
        }
    }
    if (n > 0) {
        cuda_ok(cudaStreamSynchronize(aux_stream_), "warm vram sync");
        for (auto& b : pin_ring_busy_) b = 0;
        expert_copies_pending_ = false;
        // Exclusive mode makes the pinned RAM tier disjoint from the warmed VRAM set so the two
        // tiers add capacity instead of duplicating; inclusive mode keeps the RAM copies.
        if (ram_exclusive_mode()) {
            for (int i = 0; i < n; ++i) {
                const int key = entries[(size_t)i].second;
                if (key < 0 || key >= (int)ram_map_.size()) continue;
                const int rslot = ram_map_[(size_t)key];
                if (rslot < 0 || ram_protected_[(size_t)rslot]) continue;
                if (ram_prev_[(size_t)rslot] >= 0 || ram_next_[(size_t)rslot] >= 0 ||
                    ram_head_ == rslot || ram_tail_ == rslot)
                    lru_unlink(rslot, ram_prev_, ram_next_, ram_head_, ram_tail_);
                ram_map_[(size_t)key] = -1;
                ram_slot_mapidx_[(size_t)rslot] = -1;
                ram_protected_[(size_t)rslot] = 0;
                ram_free_.push_back(rslot);
            }
        }
    }
}

GpuModel::GpuModel(const ModelWeights& w, int expert_cache_slots, int64_t max_context_tokens,
                   int ram_expert_slots, const std::string& kv_path) : W_(w) {
    H_ = W_.cfg.hc_count;
    D_ = W_.cfg.hidden_size;
    if (const char* e = std::getenv("XXQ_VISION_MAX_PIXELS")) {
        int64_t v = std::atoll(e);
        if (v >= 65536) vision_max_pixels_ = v;
    }
    if (W_.cfg.hidden_size != 2048) throw std::runtime_error("GpuModel currently expects hidden_size 2048");
    exp_slots_ = expert_cache_slots;  // <= 0 selects auto-sizing from free VRAM after static allocs
    max_context_tokens_ = std::max<int64_t>(8, max_context_tokens);
    kv_dim_ = W_.cfg.num_key_value_heads * W_.cfg.head_dim;
    kv_heads_ = W_.cfg.num_key_value_heads;
    kv_scale_count_ = kv_heads_ * 8;
    kv_q8_ = true;
    if (const char* q8e = std::getenv("XXQ_KV_Q8")) kv_q8_ = std::atoi(q8e) != 0;
    if (const char* f16e = std::getenv("XXQ_KV_FP16")) {
        if (std::atoi(f16e) != 0) kv_q8_ = false;
    }
    hc_tc_ = kv_q8_;
    if (const char* hce = std::getenv("XXQ_HC_TC")) hc_tc_ = std::atoi(hce) != 0;
    if (kv_q8_ && (W_.cfg.head_dim != 256 || kv_dim_ != kv_heads_ * 256))
        throw std::runtime_error("XXQ_KV_Q8 requires head_dim 256");
    pooled_blocks_cap_ = (uint64_t)(max_context_tokens_ / W_.cfg.indexer_compress_ratio + 2);
    gpu_kv_cap_ = (int)std::min<int64_t>(max_context_tokens_, 8192);
    if (const char* e = std::getenv("XXQ_GPU_KV_TOKENS")) {
        int v = std::atoi(e);
        gpu_kv_cap_ = std::max(0, std::min(v, (int)max_context_tokens_));
    }
    qsa_slot_.assign(W_.cfg.num_hidden_layers, -1);
    n_qsa_ = 0;
    for (int i = 0; i < W_.cfg.num_hidden_layers; ++i)
        if (W_.layers[i].is_full) qsa_slot_[i] = n_qsa_++;
    {
        std::string kp = kv_path;
        if (kp.empty()) {
            const char* e = std::getenv("XXQ_KV_FILE");
            kp = e ? e : default_kv_file();
        }
        int cache_blocks = 8192;
        if (const char* e = std::getenv("XXQ_KV_CACHE_BLOCKS")) cache_blocks = std::atoi(e);
        int64_t kv_max_blocks = (max_context_tokens_ + 3) / 4 + 1;
        if (kv_q8_) kv_max_blocks = (kv_max_blocks + 63) & ~(int64_t)63;
        const size_t kv_blk_bytes = kv_q8_ ? (size_t)(8 * kv_dim_ + 16 * kv_scale_count_)
                                           : (size_t)kv_dim_ * 16u;
        const size_t kv_bytes = (size_t)n_qsa_ * (size_t)kv_max_blocks * kv_blk_bytes;
        std::string mode = "ram";
        if (const char* e = std::getenv("XXQ_KV_MODE")) {
            if (*e) mode = e;
        }
        if (mode == "disk" || mode == "mmap") {
            throw std::runtime_error(
                "XXQ_KV_MODE=" + mode + " has been removed to avoid SSD wear; "
                "xxq uses RAM KV only. Free system RAM or lower --max-context.");
        }
        if (mode != "ram" && mode != "auto") {
            throw std::runtime_error("invalid XXQ_KV_MODE='" + mode + "' (only 'ram' is supported)");
        }
        {
            constexpr size_t kStartupReserve = 1ull << 30;  // 1 GiB OS/staging margin
            const size_t avail = read_mem_available_bytes();
            const size_t ram_b = (ram_expert_slots > 0)
                ? (size_t)ram_expert_slots * (size_t)W_.source.expert_record_size : 0;
            if (avail > 0 && ram_b + kv_bytes + kStartupReserve > avail) {
                char msg[320];
                std::snprintf(
                    msg, sizeof(msg),
                    "not enough RAM for RAM-only KV cache (max_context=%lld needs ~%.0f MiB KV%s "
                    "+ 1024 MiB reserve, MemAvailable=%.0f MiB). Close other apps to free RAM or "
                    "lower --max-context.",
                    (long long)max_context_tokens_,
                    (double)kv_bytes / (1024.0 * 1024.0),
                    ram_b ? " + explicit RAM experts" : "",
                    (double)avail / (1024.0 * 1024.0));
                throw std::runtime_error(msg);
            }
        }
        kv_.open(kp, n_qsa_, kv_dim_, max_context_tokens_, W_.cfg.indexer_head_dim, cache_blocks,
                 "ram", kv_q8_, kv_heads_);
        if (kv_q8_)
            log_info("KV quantization: int8 per-32-dim-block scales (default; XXQ_KV_Q8=0 for fp16)");
    }
    // rotary inv_freq
    inv_freq_len_ = W_.cfg.rotary_dim / 2;
    std::vector<float> inv(inv_freq_len_);
    for (int i = 0; i < inv_freq_len_; ++i)
        inv[i] = (float)(1.0 / std::pow(W_.cfg.rope_theta, (2.0 * i) / (double)W_.cfg.rotary_dim));
    cuda_ok(cudaMalloc(&inv_freq_dev_, inv.size() * sizeof(float)), "cudaMalloc inv_freq");
    vram_bytes_ += inv.size() * sizeof(float);
    cuda_ok(cudaMemcpy(inv_freq_dev_, inv.data(), inv.size() * sizeof(float), cudaMemcpyHostToDevice),
             "copy inv_freq");

    upload_sections();
    if (W_.has_ple) {
        const uint16_t* mul1 = exl3::mul1_table_bits();
        cuda_ok(cudaMalloc(&ple_mul1_dev_, 65536u * sizeof(uint16_t)), "cudaMalloc ple mul1");
        cuda_ok(cudaMemcpy(ple_mul1_dev_, mul1, 65536u * sizeof(uint16_t), cudaMemcpyHostToDevice),
                 "copy ple mul1");
        const size_t bias_bytes = W_.ple.aux.head_bias.size() * sizeof(uint16_t);
        cuda_ok(cudaMalloc(&ple_head_bias_dev_, bias_bytes), "cudaMalloc ple head bias");
        cuda_ok(cudaMemcpy(ple_head_bias_dev_, W_.ple.aux.head_bias.data(), bias_bytes,
                           cudaMemcpyHostToDevice), "copy ple head bias");
        vram_bytes_ += 65536u * sizeof(uint16_t) + bias_bytes;
        ple_ident_map_rows_ = 12288u * 16u;
        cuda_ok(cudaMalloc(&ple_ident_map_dev_, ple_ident_map_rows_ * sizeof(int32_t)),
                "cudaMalloc ple ident map");
        vram_bytes_ += ple_ident_map_rows_ * sizeof(int32_t);
        std::vector<int32_t> ident(ple_ident_map_rows_);
        for (size_t i = 0; i < ident.size(); ++i) ident[i] = (int32_t)i;
        cuda_ok(cudaMemcpy(ple_ident_map_dev_, ident.data(),
                           ident.size() * sizeof(int32_t), cudaMemcpyHostToDevice),
                "copy ple ident map");
    }
    const char* df_env = std::getenv("XXQ_DFLASH2");
    const bool want_dflash2 = (df_env && *df_env);
    mtp_probe_ = W_.mtp.present && std::getenv("XXQ_MTP_PROBE") != nullptr;
    mtp_spec_ = !want_dflash2 && W_.mtp.present &&
                (std::getenv("XXQ_MTP_SPEC") != nullptr || std::getenv("XXQ_MTP") != nullptr);
    if (want_dflash2) {
        std::string df_err;
        if (!dflash2_.load(df_env, W_.cfg.hidden_size, W_.cfg.vocab_size, df_err))
            throw std::runtime_error("failed to load DFlash2 drafter: " + df_err);
        df_tap_next_layer_.clear();
        for (int lid : dflash2_.cfg().target_layer_ids) {
            const int next_l = lid + 1;
            if (next_l < 0 || next_l >= W_.cfg.num_hidden_layers)
                throw std::runtime_error("dflash2 target_layer_id out of range: " + std::to_string(lid));
            df_tap_next_layer_.push_back(next_l);
        }
        const size_t ver_bytes = (size_t)max_verify_rows_ * (size_t)dflash2_.tap_ld() * sizeof(float);
        cuda_ok(cudaMalloc(&df_ver_taps_dev_, ver_bytes), "cudaMalloc dflash2 ver taps");
        vram_bytes_ += dflash2_.vram_bytes() + ver_bytes;
        df_mask_emb_host_ = W_.embed_row(dflash2_.cfg().mask_token_id);
        exl3_multi_ws_bytes_ = cuda::exl3_gemv_workspace_bytes(8192, 8192, 8);
        cuda_ok(cudaMalloc(&exl3_multi_ws_, exl3_multi_ws_bytes_), "cudaMalloc exl3 multi ws");
        cuda_ok(cudaMemset(exl3_multi_ws_, 0, exl3_multi_ws_bytes_), "zero exl3 multi ws");
        vram_bytes_ += exl3_multi_ws_bytes_;
    }
    if (mtp_spec_ && max_context_tokens_ > (kv_q8_ ? 800000 : 400000)) {
        // Draft KV is host-mapped planar; keep it within a sane host RAM budget for now.
        log_warn("MTP disabled: max-context %lld too large for host draft KV",
                 (long long)max_context_tokens_);
        mtp_spec_ = false;
    }
    if (mtp_probe_ || mtp_spec_) {
        const SectionMeta& msec = W_.source.section("mtp");
        mtp_size_ = (size_t)msec.size;
        cuda_ok(cudaMalloc(&mtp_dev_, mtp_size_), "cudaMalloc mtp section");
        vram_bytes_ += mtp_size_;
        upload_section_to_vram("mtp", mtp_dev_, mtp_size_);
        if (mtp_probe_) {
            cuda_ok(cudaMalloc(&mtp_last_hidden_dev_, (size_t)H_ * D_ * sizeof(float)),
                     "cudaMalloc mtp hidden");
            vram_bytes_ += (size_t)H_ * D_ * sizeof(float);
        }
        if (mtp_spec_) init_mtp_spec_fields();
    }

    exl3_ws_bytes_ = cuda::exl3_gemv_workspace_bytes(8192, 8192, 1);
    cuda_ok(cudaMalloc(&exl3_ws_, exl3_ws_bytes_), "cudaMalloc exl3 ws");
    cuda_ok(cudaMemset(exl3_ws_, 0, exl3_ws_bytes_), "zero exl3 ws");
    vram_bytes_ += exl3_ws_bytes_;

    arena_floats_ = kArenaFloats;
    cuda_ok(cudaMalloc(&arena_, arena_floats_ * sizeof(float)), "cudaMalloc arena");
    vram_bytes_ += arena_floats_ * sizeof(float);

    alloc_state();
    {
        size_t hc_scratch = (640ull * 8192ull + 640ull * 256ull + 256ull * 8192ull +
                             8192ull * 256ull) * sizeof(uint16_t);
        cuda_ok(cudaMalloc(&hc_normed16_, 640ull * 8192ull * sizeof(uint16_t)),
                 "cudaMalloc hc normed16");
        cuda_ok(cudaMalloc(&hc_dm16_, 640ull * 256ull * sizeof(uint16_t)),
                 "cudaMalloc hc dm16");
        cuda_ok(cudaMalloc(&hc_down16_, 256ull * 8192ull * sizeof(uint16_t)),
                 "cudaMalloc hc down16");
        cuda_ok(cudaMalloc(&hc_up16_, 8192ull * 256ull * sizeof(uint16_t)),
                 "cudaMalloc hc up16");
        vram_bytes_ += hc_scratch;
    }
    if (mtp_probe_ || mtp_spec_) {
        const ModelConfig& cfg = W_.cfg;
        LayerStateDev s{};
        const size_t kv_count = (size_t)std::max(1, gpu_kv_cap_) * (size_t)kv_dim_;
        size_t pool_bytes = (size_t)pooled_blocks_cap_ * (size_t)cfg.indexer_head_dim * 2;
        size_t raw_bytes = (size_t)4 * (size_t)cfg.indexer_head_dim * 2;
        if (kv_q8_) {
            const size_t kv_data = kv_count;  // int8 bytes per K/V mirror
            const size_t kv_sc = (size_t)std::max(1, gpu_kv_cap_) * (size_t)kv_scale_count_ * sizeof(uint16_t);
            cuda_ok(cudaMalloc(&s.kq_cache, kv_data), "cudaMalloc mtp kq");
            cuda_ok(cudaMalloc(&s.vq_cache, kv_data), "cudaMalloc mtp vq");
            cuda_ok(cudaMalloc(&s.kq_scale, kv_sc), "cudaMalloc mtp kqs");
            cuda_ok(cudaMalloc(&s.vq_scale, kv_sc), "cudaMalloc mtp vqs");
            vram_bytes_ += kv_data * 2 + kv_sc * 2;
        } else {
            const size_t kv_bytes = kv_count * 2;
            cuda_ok(cudaMalloc(&s.k_cache, kv_bytes), "cudaMalloc mtp k");
            cuda_ok(cudaMalloc(&s.v_cache, kv_bytes), "cudaMalloc mtp v");
            vram_bytes_ += kv_bytes * 2;
        }
        cuda_ok(cudaMalloc(&s.pooled, pool_bytes), "cudaMalloc mtp pooled");
        cuda_ok(cudaMalloc(&s.raw_block, raw_bytes), "cudaMalloc mtp raw block");
        cuda_ok(cudaMemset(s.raw_block, 0, raw_bytes), "zero mtp raw block");
        vram_bytes_ += pool_bytes + raw_bytes;
        state_dev_.push_back(s);
        qsa_slot_.push_back(0);
        mtp_state_idx_ = (int)state_dev_.size() - 1;
    }

    // Disk KV gather/upload staging and per-QSA-layer writeback staging.
    kv_tmp_dev_.assign((size_t)n_qsa_, nullptr);
    kv_tmp_pin_.assign((size_t)n_qsa_, nullptr);
    if (kv_q8_) {
        kv_tmp_scale_dev_.assign((size_t)n_qsa_, nullptr);
        kv_tmp_scale_pin_.assign((size_t)n_qsa_, nullptr);
    }
    pooled_tmp_dev_.assign((size_t)n_qsa_, nullptr);
    pooled_tmp_pin_.assign((size_t)n_qsa_, nullptr);
    pooled_pending_block_.assign((size_t)n_qsa_, -1);
    for (int s = 0; s < n_qsa_; ++s) {
        size_t kvb = kv_q8_ ? (size_t)2 * kv_dim_ : (size_t)2 * kv_dim_ * sizeof(uint16_t);
        cuda_ok(cudaMalloc(&kv_tmp_dev_[s], kvb), "cudaMalloc kv tmp");
        cuda_ok(cudaHostAlloc(&kv_tmp_pin_[s], kvb, cudaHostAllocDefault), "cudaHostAlloc kv tmp");
        vram_bytes_ += kvb;
        if (kv_q8_) {
            const size_t scb = (size_t)2 * kv_scale_count_ * sizeof(uint16_t);
            cuda_ok(cudaMalloc(&kv_tmp_scale_dev_[s], scb), "cudaMalloc kv scale tmp");
            cuda_ok(cudaHostAlloc(&kv_tmp_scale_pin_[s], scb, cudaHostAllocDefault),
                     "cudaHostAlloc kv scale tmp");
            vram_bytes_ += scb;
        }
        size_t pb = (size_t)W_.cfg.indexer_head_dim * sizeof(uint16_t);
        cuda_ok(cudaMalloc(&pooled_tmp_dev_[s], pb), "cudaMalloc pooled tmp");
        cuda_ok(cudaHostAlloc(&pooled_tmp_pin_[s], pb, cudaHostAllocDefault), "cudaHostAlloc pooled tmp");
        vram_bytes_ += pb;
    }
    gather_cap_tokens_ = std::max(2060, W_.cfg.indexer_block_topk * W_.cfg.indexer_compress_ratio + 16);
    if (gather_cap_tokens_ < W_.cfg.indexer_sparse_threshold + 16)
        gather_cap_tokens_ = W_.cfg.indexer_sparse_threshold + 16;
    {
        if (kv_q8_) {
            gather_dev_cap_tokens_ = gather_cap_tokens_ * 4;
            const size_t gbytes = (size_t)gather_cap_tokens_ * (size_t)kv_dim_;
            const size_t gsc = (size_t)gather_cap_tokens_ * (size_t)kv_scale_count_ * sizeof(uint16_t);
            const size_t dgbytes = (size_t)gather_dev_cap_tokens_ * (size_t)kv_dim_;
            const size_t dgsc = (size_t)gather_dev_cap_tokens_ * (size_t)kv_scale_count_ * sizeof(uint16_t);
            // Device gather buffers hold 4x gather_cap_tokens_ for m=2..4 union-gather verify.
            cuda_ok(cudaMalloc(&gather_kq_dev_, dgbytes), "cudaMalloc gather kq");
            cuda_ok(cudaMalloc(&gather_vq_dev_, dgbytes), "cudaMalloc gather vq");
            cuda_ok(cudaMalloc(&gather_ks_dev_, dgsc), "cudaMalloc gather ks");
            cuda_ok(cudaMalloc(&gather_vs_dev_, dgsc), "cudaMalloc gather vs");
            cuda_ok(cudaHostAlloc(&gather_kq_pin_, gbytes, cudaHostAllocDefault),
                     "cudaHostAlloc gather kq");
            cuda_ok(cudaHostAlloc(&gather_vq_pin_, gbytes, cudaHostAllocDefault),
                     "cudaHostAlloc gather vq");
            cuda_ok(cudaHostAlloc(&gather_ks_pin_, gsc, cudaHostAllocDefault),
                     "cudaHostAlloc gather ks");
            cuda_ok(cudaHostAlloc(&gather_vs_pin_, gsc, cudaHostAllocDefault),
                     "cudaHostAlloc gather vs");
            vram_bytes_ += dgbytes * 2 + dgsc * 2;
        } else {
            size_t gbytes = (size_t)gather_cap_tokens_ * kv_dim_ * sizeof(uint16_t);
            cuda_ok(cudaMalloc(&gather_k_dev_, gbytes), "cudaMalloc gather k");
            cuda_ok(cudaMalloc(&gather_v_dev_, gbytes), "cudaMalloc gather v");
            cuda_ok(cudaHostAlloc(&gather_k_pin_, gbytes, cudaHostAllocDefault),
                     "cudaHostAlloc gather k");
            cuda_ok(cudaHostAlloc(&gather_v_pin_, gbytes, cudaHostAllocDefault),
                     "cudaHostAlloc gather v");
            vram_bytes_ += gbytes * 2;
        }
        cuda_ok(cudaHostAlloc(&indices_pin_, (size_t)gather_cap_tokens_ * sizeof(int32_t),
                              cudaHostAllocDefault), "cudaHostAlloc indices");
        if (kv_q8_) {
            const size_t map_bytes = (size_t)max_context_tokens_ * sizeof(uint32_t);
            const size_t bmp_bytes = ((size_t)max_context_tokens_ + 31) / 32 * sizeof(uint32_t);
            cuda_ok(cudaMalloc(&qsa_union_map_, map_bytes), "cudaMalloc qsa union map");
            cuda_ok(cudaMalloc(&qsa_union_bitmap_, bmp_bytes), "cudaMalloc qsa union bitmap");
            vram_bytes_ += map_bytes + bmp_bytes;
        }
    }

    exp_record_size_ = W_.source.expert_record_size;
    if (exp_record_size_ == 0) throw std::runtime_error("expert record size missing");
    if (exp_slots_ <= 0) {
        size_t free_b = 0, total_b = 0;
        cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo auto expert cache");
        // Reserve headroom for lazy MTP verify buffers (snap_gdn_, verify_gdn_mixed_,
        // exl3_multi_ws_) so short prompts never OOM before prefill shrinks the expert cache.
        const size_t reserve = (mtp_spec_ || dflash2_.loaded()) ? (224ull << 20) : (128ull << 20);
        const char* vcache_env = std::getenv("XXQ_VISION_CACHE");
        const bool vcache_disabled = std::getenv("XXQ_NO_VISION") ||
            (vcache_env && std::atoi(vcache_env) == 0);
        const bool vcache_forced = vcache_env && std::atoi(vcache_env) != 0;
        // Keep VRAM expert slots maximal for text-only sessions: the persistent vision weight cache
        // is allocated lazily on the first image (shrinking the expert cache then); only an
        // explicit XXQ_VISION_CACHE=1 pre-reserves it at startup.
        size_t vision_reserve = 0;
        if (W_.source.has_section("vision") && !vcache_disabled && vcache_forced) {
            vision_reserve = vision::vision_weight_cache_bytes() +
                vision::make_vision_activation_layout(32, 32).total;
        }
        const size_t avail = (free_b > reserve + vision_reserve)
            ? (free_b - reserve - vision_reserve) : 0;
        const int max_keys = W_.cfg.num_hidden_layers * W_.cfg.num_experts;
        int auto_slots = (int)(avail / (size_t)exp_record_size_);
        auto_slots = std::max(256, std::min(auto_slots, max_keys));
        exp_slots_ = auto_slots;
        if (vision_reserve > 0)
            log_info("auto expert cache slots=%d (free=%.0f MiB, reserve=%.0f MiB, "
                     "vision_reserve=%.0f MiB)",
                     exp_slots_, free_b / (1024.0 * 1024.0),
                     reserve / (1024.0 * 1024.0),
                     vision_reserve / (1024.0 * 1024.0));
        else
            log_info("auto expert cache slots=%d (free=%.0f MiB, reserve=%.0f MiB)",
                     exp_slots_, free_b / (1024.0 * 1024.0), reserve / (1024.0 * 1024.0));
    }
    exp_slots_ = std::max(1, exp_slots_);
    if (exp_slots_ < (int)W_.cfg.num_experts) {
        // A prefill batch can touch every expert of a layer at once; fewer slots than the layer's
        // expert count would force mid-batch eviction and corrupt that layer's computation.
        log_warn("expert cache slots %d raised to %d (one full MoE layer) for correctness",
                 exp_slots_, (int)W_.cfg.num_experts);
        exp_slots_ = (int)W_.cfg.num_experts;
    }
    size_t cache_bytes = (size_t)exp_slots_ * (size_t)exp_record_size_;
    cuda_ok(cudaMalloc(&exp_cache_dev_, cache_bytes), "cudaMalloc expert cache");
    vram_bytes_ += cache_bytes;
    init_expert_cache_meta();

    // Explicit positive --ram-experts N pins N expert records in host memory. When <= 0,
    // auto-size a pinned host cache from currently available RAM after reserving the RAM-backed
    // KV store and a safety margin; the OS page cache still serves remaining misses. Setting
    // XXQ_RAM_EXPERTS=0 or XXQ_RAM_CACHE_DISABLE=1 explicitly disables the RAM cache.
    ram_slots_ = std::max(0, ram_expert_slots);
    static const bool ram_disable = std::getenv("XXQ_RAM_CACHE_DISABLE") != nullptr;
    const char* ram_env = std::getenv("XXQ_RAM_EXPERTS");
    const bool ram_env_zero = ram_env && std::atoi(ram_env) == 0;
    const bool dyn_env_on = []() {
        const char* e = std::getenv("XXQ_DYNAMIC_RAM_CACHE");
        return !(e && std::atoi(e) == 0);
    }();
    dynamic_ram_cache_ = (!ram_disable && !ram_env_zero && ram_slots_ <= 0 &&
                          exp_record_size_ > 0 && dyn_env_on);
    if (ram_disable || ram_env_zero) {
        ram_slots_ = 0;
    } else if (dynamic_ram_cache_) {
        const size_t avail = read_mem_available_bytes();
        const size_t total_ram = read_mem_total_bytes();
        size_t os_reserve = 1792ull << 20;
        if (const char* re = std::getenv("XXQ_RAM_RESERVE_MB")) {
            const long v = std::atol(re);
            if (v >= 0 && v <= 65536) os_reserve = (size_t)v << 20;
        }
        const size_t kv_total = kv_.memory_bytes();
        const size_t init_kv = std::min<size_t>(kv_total, 512ull << 20) +
                               (mtp_spec_ ? std::min<size_t>(mtp_kv_bytes_, 128ull << 20) : 0);
        ram_os_reserve_bytes_ = os_reserve;
        ram_init_kv_bytes_ = init_kv;
        const size_t slab_bytes = (size_t)kRamSlabSlots * (size_t)exp_record_size_;
        const size_t init_exp = (avail > os_reserve + init_kv) ? (avail - os_reserve - init_kv) : 0;
        const int max_keys = W_.cfg.num_hidden_layers * W_.cfg.num_experts;
        int max_slabs = max_keys / kRamSlabSlots;
        int n_slabs = (int)std::min<size_t>(init_exp / slab_bytes, (size_t)max_slabs);
        if (n_slabs < 0) n_slabs = 0;
        ram_slabs_.reserve((size_t)n_slabs);
        for (int si = 0; si < n_slabs; ++si) {
            void* slab = nullptr;
            cudaError_t he = cudaHostAlloc(&slab, slab_bytes, cudaHostAllocDefault);
            if (he != cudaSuccess) {
                cudaGetLastError();
                log_warn("dynamic RAM slab %d/%d cudaHostAlloc failed (%s); stopping growth",
                         si, n_slabs, cudaGetErrorString(he));
                break;
            }
            ram_slabs_.push_back(reinterpret_cast<uint8_t*>(slab));
        }
        ram_pinned_ = !ram_slabs_.empty();
        ram_active_slots_ = (int)ram_slabs_.size() * kRamSlabSlots;
        ram_max_slots_ = ram_active_slots_;
        ram_slots_ = ram_active_slots_;
        ram_bytes_ = (size_t)ram_active_slots_ * (size_t)exp_record_size_;
        log_info("dynamic RAM slabs=%zu slots=%d (%.0f MiB; os_reserve=%.0f MiB, init_kv=%.0f MiB, "
                 "avail=%.0f MiB, total=%.0f MiB)",
                 ram_slabs_.size(), ram_active_slots_, (double)ram_bytes_ / (1024.0 * 1024.0),
                 (double)os_reserve / (1024.0 * 1024.0), (double)init_kv / (1024.0 * 1024.0),
                 (double)avail / (1024.0 * 1024.0), (double)total_ram / (1024.0 * 1024.0));
        if (ram_slots_ > 0) init_ram_cache_meta();
    } else if (ram_slots_ <= 0 && exp_record_size_ > 0) {
        const size_t avail = read_mem_available_bytes();
        const size_t total_ram = read_mem_total_bytes();
        const size_t kv_ram = kv_.memory_bytes() + (mtp_spec_ ? mtp_kv_bytes_ : 0) +
                              (dflash2_.loaded() ? dflash2_.host_bytes() : 0);
        size_t engine_budget = 0;
        if (const char* re = std::getenv("XXQ_RAM_RESERVE_MB")) {
            const long v = std::atol(re);
            const size_t reserve = (v >= 0 && v <= 65536) ? ((size_t)v << 20) : (2560ull << 20);
            engine_budget = (avail > kv_ram + reserve) ? (avail - kv_ram - reserve) : 0;
        } else {
            // Stable cap independent of reclaimable page cache: reserve ~40% of system RAM for
            // OS/desktop/staging, and never take more than MemAvailable - 1 GiB. The RAM KV store
            // shares this budget, so long contexts automatically shrink the expert cache.
            const size_t cap = total_ram ? (total_ram * 60u / 100u) : 0;
            const size_t avail_cap = (avail > (1ull << 30)) ? avail - (1ull << 30) : 0;
            const size_t total_budget = total_ram ? std::min(cap, avail_cap) : avail_cap;
            engine_budget = total_budget > kv_ram ? total_budget - kv_ram : 0;
        }
        const int max_keys = W_.cfg.num_hidden_layers * W_.cfg.num_experts;
        int auto_ram = (int)std::min<size_t>(engine_budget / (size_t)exp_record_size_, (size_t)max_keys);
        if (auto_ram < 0) auto_ram = 0;
        ram_slots_ = auto_ram;
        if (ram_slots_ > 0) {
            log_info("auto RAM expert cache slots=%d (%.0f MiB; budget=%.0f MiB, kv=%.0f MiB, "
                     "avail=%.0f MiB, total=%.0f MiB)",
                     ram_slots_, (double)ram_slots_ * (double)exp_record_size_ / (1024.0 * 1024.0),
                     (double)(engine_budget + kv_ram) / (1024.0 * 1024.0),
                     (double)kv_ram / (1024.0 * 1024.0), (double)avail / (1024.0 * 1024.0),
                     (double)total_ram / (1024.0 * 1024.0));
        }
    }
    if (!dynamic_ram_cache_ && ram_slots_ > 0) {
        ram_bytes_ = (size_t)ram_slots_ * (size_t)exp_record_size_;
        const size_t rec = (size_t)exp_record_size_;
        int rem = ram_slots_;
        bool all_pinned = true;
        while (rem > 0) {
            const int take = std::min(rem, kRamSlabSlots);
            void* slab = nullptr;
            cudaError_t he = cudaHostAlloc(&slab, (size_t)take * rec, cudaHostAllocDefault);
            if (he != cudaSuccess) {
                cudaGetLastError();
                all_pinned = false;
                break;
            }
            ram_slabs_.push_back(reinterpret_cast<uint8_t*>(slab));
            rem -= take;
        }
        if (all_pinned) {
            ram_pinned_ = true;
            ram_active_slots_ = ram_slots_;
            ram_max_slots_ = ram_slots_;
            log_info("RAM expert cache pinned %.0f MiB (%zu slabs)",
                     (double)ram_bytes_ / (1024.0 * 1024.0), ram_slabs_.size());
        } else {
            for (auto* p : ram_slabs_) cudaFreeHost(p);
            ram_slabs_.clear();
            ram_cache_ = (uint8_t*)mmap(nullptr, ram_bytes_, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (ram_cache_ == MAP_FAILED) {
                ram_cache_ = nullptr;
                throw std::runtime_error("RAM expert cache allocation failed");
            }
            madvise(ram_cache_, ram_bytes_, MADV_HUGEPAGE);
            ram_pinned_ = false;
            ram_active_slots_ = ram_slots_;
            ram_max_slots_ = ram_slots_;
        }
        init_ram_cache_meta();
    }
    kv_reg_blocks_.assign((size_t)n_qsa_, 0);
    if (kv_.host_ptr() &&
        kv_.memory_bytes() > 0 && !std::getenv("XXQ_KV_NO_GPU_MAP")) {
        // Register only the chunks actually reached by the session (16 MiB block ranges per slot)
        // so short/medium contexts do not pin the full max-context KV reservation.
        if (ensure_kv_registered(0, 0)) {
            kv_map_dev_ = reinterpret_cast<uint16_t*>(kv_.host_ptr());
            kv_gpu_mapped_ = true;
            log_info("KV host-mapped to GPU (lazy 16 MiB chunks)");
        }
    }
    cuda_ok(cudaHostAlloc(&pin_ring_, (size_t)kPinRingSlots * (size_t)exp_record_size_,
                          cudaHostAllocDefault), "cudaHostAlloc expert ring");
    cuda_ok(cudaHostAlloc(&demote_buf_a_, (size_t)exp_record_size_, cudaHostAllocDefault),
             "cudaHostAlloc demote a");
    cuda_ok(cudaHostAlloc(&demote_buf_b_, (size_t)exp_record_size_, cudaHostAllocDefault),
             "cudaHostAlloc demote b");
    cuda_ok(cudaEventCreateWithFlags(&demote_ev_, cudaEventDisableTiming), "cudaEventCreate demote");
    {
        void* pstage = nullptr;
        const size_t sb = (size_t)kExpStageSlots * (size_t)exp_record_size_;
        if (cudaHostAlloc(&pstage, sb, cudaHostAllocDefault) == cudaSuccess) {
            exp_stage_buf_ = reinterpret_cast<uint8_t*>(pstage);
            exp_stage_pinned_ = true;
        } else {
            cudaGetLastError();
            void* q = nullptr;
            if (posix_memalign(&q, 4096, (sb + 4095) / 4096 * 4096) == 0)
                exp_stage_buf_ = reinterpret_cast<uint8_t*>(q);
        }
    }
    pin_ring_ev_.resize(kPinRingSlots);
    for (auto& ev : pin_ring_ev_) {
        cuda_ok(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate pin ring");
    }
    pin_ring_busy_.assign(kPinRingSlots, 0);
    cuda_ok(cudaStreamCreateWithFlags(&aux_stream_, cudaStreamNonBlocking), "cudaStreamCreate aux");
    cuda_ok(cudaEventCreateWithFlags(&route_kernel_ev_, cudaEventDisableTiming), "cudaEventCreate route");
    cuda_ok(cudaEventCreateWithFlags(&route_copy_ev_, cudaEventDisableTiming), "cudaEventCreate route copy");
    if (!std::getenv("XXQ_EXPERT_NO_ODIRECT")) open_odirect_fds();
    cuda_ok(cudaHostAlloc(&route_pin_, 128, cudaHostAllocDefault), "cudaHostAlloc route staging");
    cuda_ok(cudaHostAlloc(&route_map_host_, 256, cudaHostAllocMapped), "cudaHostAlloc route mapped");
    cuda_ok(cudaHostGetDevicePointer((void**)&route_map_dev_, route_map_host_, 0), "route mapped devptr");
    std::memset(route_map_host_, 0, 256);
    expert_copy_ev_.resize((size_t)W_.cfg.num_hidden_layers);
    for (auto& ev : expert_copy_ev_)
        cuda_ok(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate expert copy");
    cuda_ok(cudaMalloc(&ntok_dev_, sizeof(int32_t)), "cudaMalloc ntok scratch");
    vram_bytes_ += sizeof(int32_t);
    if (n_qsa_ > 0) {
        cuda_ok(cudaMalloc(&qsa_idx_maxnorm_, (size_t)n_qsa_ * sizeof(float)),
                "cudaMalloc qsa indexer maxnorm");
        vram_bytes_ += (size_t)n_qsa_ * sizeof(float);
    }
    qsa_idx_tracked_.assign((size_t)std::max(1, n_qsa_), 0);

    if (const char* tp = std::getenv("XXQ_DUMP_TRACE"); tp && *tp) {
        const bool dump_pf = env_flag("XXQ_DUMP_PREFILL", false);
        trace_writer_.open(tp, W_.cfg.num_hidden_layers, W_.cfg.num_experts,
                           W_.cfg.num_experts_per_tok, D_, dump_pf);
    }
    if (const char* fp = std::getenv("XXQ_FORECASTER"); fp && *fp) {
        std::string fc_err;
        if (forecaster_.load(fp, W_.cfg.num_hidden_layers, W_.cfg.num_experts, D_, fc_err)) {
            fc_admit_on_ = env_flag("XXQ_FORECAST_ADMIT", true);
            if (const char* e = std::getenv("XXQ_FORECAST_ADMIT_MARGIN"))
                fc_admit_margin_ = std::strtof(e, nullptr);
            else
                fc_admit_margin_ = dflash2_.loaded() ? 0.15f : 0.06f;
            if (const char* e = std::getenv("XXQ_FORECAST_SWAP_BUDGET"))
                fc_swap_budget_ = std::max(0, std::atoi(e));
            if (const char* e = std::getenv("XXQ_FORECAST_SWAP_THETA"))
                fc_swap_theta_ = std::strtof(e, nullptr);
            if (const char* e = std::getenv("XXQ_FORECAST_WEIGHTS")) {
                float w1 = 1.0f, w2 = 0.25f, w3 = 0.05f, w4 = 0.0f;
                if (std::sscanf(e, "%f,%f,%f,%f", &w1, &w2, &w3, &w4) == 4) {
                    forecaster_.set_range_weights(w1, w2, w3, w4);
                    log_info("forecaster weights override: R=[%.3f,%.3f,%.3f,%.3f]", w1, w2, w3, w4);
                }
            }
            cuda_ok(cudaEventCreateWithFlags(&fc_swap_ev_, cudaEventDisableTiming), "cudaEventCreate fc swap");
            log_info("forecaster policy: admit=%d margin=%.3f swap_budget=%d swap_theta=%.3f",
                     fc_admit_on_ ? 1 : 0, fc_admit_margin_, fc_swap_budget_, fc_swap_theta_);
        } else {
            throw std::runtime_error("failed loading XXQ_FORECASTER: " + fc_err);
        }
    }
    if (trace_writer_.enabled() || forecaster_.loaded()) {
        const size_t LK = (size_t)W_.cfg.num_hidden_layers * (size_t)W_.cfg.num_experts_per_tok;
        trace_dec_sel_.assign(LK, 0);
        trace_dec_rw_.assign(LK, 0);
        trace_hidden_f32_.assign((size_t)D_, 0.0f);
        trace_hidden_f16_.assign((size_t)D_, 0);
    }

    reset();
}

GpuModel::~GpuModel() {
    forecaster_.shutdown();
    if (fc_swap_ev_) { cudaEventDestroy(fc_swap_ev_); fc_swap_ev_ = nullptr; }
    if (ple_prefetch_thread_.joinable()) ple_prefetch_thread_.join();
    if (ple_pf_thread_.joinable()) ple_pf_thread_.join();
    if (ple_pf_buf_) { ::free(ple_pf_buf_); ple_pf_buf_ = nullptr; }
    if (exp_prefetch_thread_.joinable()) exp_prefetch_thread_.join();
    if (vision_ws_) { cudaFree(vision_ws_); vision_ws_ = nullptr; }
    if (vision_weight_cache_) { cudaFree(vision_weight_cache_); vision_weight_cache_ = nullptr; }
    if (exp_prefetch_buf_) {
        if (exp_prefetch_pinned_) cudaFreeHost(exp_prefetch_buf_);
        else free(exp_prefetch_buf_);
    }
    if (exp_prefetch_buf2_) cudaFreeHost(exp_prefetch_buf2_);
    if (exp_prefetch_bounce_) free(exp_prefetch_bounce_);
    if (demote_buf_a_) cudaFreeHost(demote_buf_a_);
    if (demote_buf_b_) cudaFreeHost(demote_buf_b_);
    if (demote_ev_) cudaEventDestroy(demote_ev_);
    if (dense_dev_) cudaFree(dense_dev_);
    if (lmhead_dev_) cudaFree(lmhead_dev_);
    if (mtp_dev_) cudaFree(mtp_dev_);
    if (mtp_last_hidden_dev_) cudaFree(mtp_last_hidden_dev_);
    if (df_ver_taps_dev_) { cudaFree(df_ver_taps_dev_); df_ver_taps_dev_ = nullptr; }
    free_mtp_spec_buffers();
    if (arena_) cudaFree(arena_);
    if (exl3_ws_) cudaFree(exl3_ws_);
    if (exl3_multi_ws_) cudaFree(exl3_multi_ws_);
    if (exl3_preh_dev_) cudaFree(exl3_preh_dev_);
    if (moe_preh_pin_) cudaFreeHost(moe_preh_pin_);
    if (inv_freq_dev_) cudaFree(inv_freq_dev_);
    if (mrope_buf_) cudaFree(mrope_buf_);
    if (ple_conv_state_) cudaFree(ple_conv_state_);
    if (hc_normed16_) cudaFree(hc_normed16_);
    if (hc_dm16_) cudaFree(hc_dm16_);
    if (hc_down16_) cudaFree(hc_down16_);
    if (hc_up16_) cudaFree(hc_up16_);
    if (kv_wb_pin_) cudaFreeHost(kv_wb_pin_);
    for (int i = 0; i < 2; ++i) {
        if (qsa_load_ev_[i]) {
            cudaEventSynchronize(qsa_load_ev_[i]);
            cudaEventDestroy(qsa_load_ev_[i]);
            qsa_load_ev_[i] = nullptr;
        }
    }
    if (qsa_load_done_ev_) {
        cudaEventSynchronize(qsa_load_done_ev_);
        cudaEventDestroy(qsa_load_done_ev_);
        qsa_load_done_ev_ = nullptr;
    }
    if (qsa_load_stream_) {
        cudaStreamSynchronize(qsa_load_stream_);
        cudaStreamDestroy(qsa_load_stream_);
        qsa_load_stream_ = nullptr;
    }
    if (qsa_load_pin_) {
        cudaFreeHost(qsa_load_pin_);
        qsa_load_pin_ = nullptr;
        qsa_load_pin_bytes_ = 0;
    }
    if (ple_ident_map_dev_) cudaFree(ple_ident_map_dev_);
    if (ple_mul1_dev_) cudaFree(ple_mul1_dev_);
    if (ple_head_bias_dev_) cudaFree(ple_head_bias_dev_);
    for (auto& s : state_dev_) {
        if (s.conv) cudaFree(s.conv);
        if (s.gdn) cudaFree(s.gdn);
        if (s.k_cache) cudaFree(s.k_cache);
        if (s.v_cache) cudaFree(s.v_cache);
        if (s.kq_cache) cudaFree(s.kq_cache);
        if (s.vq_cache) cudaFree(s.vq_cache);
        if (s.kq_scale) cudaFree(s.kq_scale);
        if (s.vq_scale) cudaFree(s.vq_scale);
        if (s.pooled) cudaFree(s.pooled);
        if (s.raw_block) cudaFree(s.raw_block);
    }
    if (exp_cache_dev_) cudaFree(exp_cache_dev_);
    if (kv_gpu_mapped_ || !kv_reg_blocks_.empty()) {
        unregister_kv_chunks();
        kv_gpu_mapped_ = false;
        kv_map_dev_ = nullptr;
    }
    for (auto* slab : ram_slabs_) {
        if (slab) cudaFreeHost(slab);
    }
    ram_slabs_.clear();
    if (ram_cache_) {
        munmap(ram_cache_, ram_bytes_);
        ram_cache_ = nullptr;
    }
    for (auto ev : ram_slot_ev_) if (ev) cudaEventDestroy(ev);
    if (exp_stage_buf_) {
        if (exp_stage_pinned_) cudaFreeHost(exp_stage_buf_);
        else free(exp_stage_buf_);
        exp_stage_buf_ = nullptr;
    }
    if (pin_ring_) cudaFreeHost(pin_ring_);
    for (auto ev : pin_ring_ev_) if (ev) cudaEventDestroy(ev);
    if (route_kernel_ev_) cudaEventDestroy(route_kernel_ev_);
    if (route_copy_ev_) cudaEventDestroy(route_copy_ev_);
    if (aux_stream_) cudaStreamDestroy(aux_stream_);
    close_odirect_fds();
    if (exp_bounce_) { free(exp_bounce_); exp_bounce_ = nullptr; exp_bounce_size_ = 0; }
    for (auto ev : expert_copy_ev_) if (ev) cudaEventDestroy(ev);
    if (route_map_host_) cudaFreeHost(route_map_host_);
    if (route_pin_) cudaFreeHost(route_pin_);
    for (auto* p : kv_tmp_dev_) if (p) cudaFree(p);
    for (auto* p : kv_tmp_pin_) if (p) cudaFreeHost(p);
    for (auto* p : kv_tmp_scale_dev_) if (p) cudaFree(p);
    for (auto* p : kv_tmp_scale_pin_) if (p) cudaFreeHost(p);
    for (auto* p : pooled_tmp_dev_) if (p) cudaFree(p);
    for (auto* p : pooled_tmp_pin_) if (p) cudaFreeHost(p);
    if (gather_k_dev_) cudaFree(gather_k_dev_);
    if (gather_v_dev_) cudaFree(gather_v_dev_);
    if (gather_k_pin_) cudaFreeHost(gather_k_pin_);
    if (gather_v_pin_) cudaFreeHost(gather_v_pin_);
    if (gather_kq_dev_) cudaFree(gather_kq_dev_);
    if (qsa_union_map_) cudaFree(qsa_union_map_);
    if (qsa_union_bitmap_) cudaFree(qsa_union_bitmap_);
    if (gather_vq_dev_) cudaFree(gather_vq_dev_);
    if (gather_ks_dev_) cudaFree(gather_ks_dev_);
    if (gather_vs_dev_) cudaFree(gather_vs_dev_);
    if (gather_kq_pin_) cudaFreeHost(gather_kq_pin_);
    if (gather_vq_pin_) cudaFreeHost(gather_vq_pin_);
    if (gather_ks_pin_) cudaFreeHost(gather_ks_pin_);
    if (gather_vs_pin_) cudaFreeHost(gather_vs_pin_);
    if (indices_pin_) cudaFreeHost(indices_pin_);
    if (ntok_dev_) cudaFree(ntok_dev_);
    if (qsa_idx_maxnorm_) cudaFree(qsa_idx_maxnorm_);
    if (pref_k_) cudaFree(pref_k_);
    if (pref_v_) cudaFree(pref_v_);
    if (pref_kq_) cudaFree(pref_kq_);
    if (pref_vq_) cudaFree(pref_vq_);
    if (pref_kqs_) cudaFree(pref_kqs_);
    if (pref_vqs_) cudaFree(pref_vqs_);
}

void GpuModel::init_mtp_spec_fields() {
    const ModelConfig& cfg = W_.cfg;
    mtp_kv_block_bytes_ = kv_q8_ ? (int64_t)(8 * kv_dim_ + 16 * kv_scale_count_) : 8192;
    mtp_kv_max_blocks_ = (max_context_tokens_ + 3) / 4 + 1;
    if (kv_q8_) mtp_kv_max_blocks_ = (mtp_kv_max_blocks_ + 63) & ~(int64_t)63;
    mtp_kv_chunk_blocks_ = kv_q8_ ? 4096 : 2048;
    mtp_kv_bytes_ = (size_t)mtp_kv_max_blocks_ * (size_t)mtp_kv_block_bytes_;
    void* p = mmap(nullptr, mtp_kv_bytes_, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) throw std::runtime_error("MTP KV mmap failed");
    mtp_kv_host_ = reinterpret_cast<uint8_t*>(p);
    mtp_kv_dev_ = reinterpret_cast<uint16_t*>(p);
    mtp_kv_reg_blocks_ = 0;
    // Establish UVA mapping on a small first chunk; remaining chunks are registered lazily.
    const int64_t chunk_blocks = mtp_kv_chunk_blocks_;
    const size_t first_bytes = (size_t)std::min<int64_t>(chunk_blocks, mtp_kv_max_blocks_) *
                               (size_t)mtp_kv_block_bytes_;
    cudaError_t e = cudaHostRegister(mtp_kv_host_, first_bytes,
                                     cudaHostRegisterMapped | cudaHostRegisterPortable);
    if (e != cudaSuccess) {
        cudaGetLastError();
        ::munmap(mtp_kv_host_, mtp_kv_bytes_);
        mtp_kv_host_ = nullptr;
        mtp_kv_dev_ = nullptr;
        throw std::runtime_error("MTP KV cudaHostRegister failed");
    }
    void* dp = nullptr;
    cudaError_t ge = cudaHostGetDevicePointer(&dp, mtp_kv_host_, 0);
    if (ge != cudaSuccess || dp != mtp_kv_host_) {
        if (ge != cudaSuccess) cudaGetLastError();
        cudaHostUnregister(mtp_kv_host_);
        ::munmap(mtp_kv_host_, mtp_kv_bytes_);
        mtp_kv_host_ = nullptr;
        mtp_kv_dev_ = nullptr;
        throw std::runtime_error("MTP KV UVA mapping unavailable");
    }
    mtp_kv_reg_blocks_ = std::min<int64_t>(chunk_blocks, mtp_kv_max_blocks_);
    mtp_kv_uva_ok_ = true;
    gdn_layer_ord_.assign((size_t)cfg.num_hidden_layers, -1);
    n_gdn_layers_ = 0;
    for (int i = 0; i < cfg.num_hidden_layers; ++i)
        if (!W_.layers[i].is_full) gdn_layer_ord_[(size_t)i] = n_gdn_layers_++;
    const size_t hc = (size_t)H_ * D_;
    cuda_ok(cudaMalloc(&target_last_hidden_dev_, hc * sizeof(float)), "mtp target hidden");
    cuda_ok(cudaMalloc(&mtp_stack_prev_dev_, hc * sizeof(float)), "mtp prev stack");
    cuda_ok(cudaMalloc(&mtp_stack_cur_dev_, hc * sizeof(float)), "mtp cur stack");
    vram_bytes_ += 3 * hc * sizeof(float);
    cuda_ok(cudaMemset(target_last_hidden_dev_, 0, hc * sizeof(float)), "zero mtp target hidden");
    log_info("MTP speculative mode enabled: draft KV host %.0f MiB (lazy mapped)",
             (double)mtp_kv_bytes_ / (1024.0 * 1024.0));
}

void GpuModel::free_mtp_spec_buffers() {
    if (mtp_kv_host_) {
        if (mtp_kv_uva_ok_) {
            const int64_t chunk_blocks = mtp_kv_chunk_blocks_;
            int64_t start = 0;
            while (start < mtp_kv_reg_blocks_) {
                const int64_t n = std::min<int64_t>(chunk_blocks, mtp_kv_max_blocks_ - start);
                cudaHostUnregister(mtp_kv_host_ + (size_t)start * (size_t)mtp_kv_block_bytes_);
                start += n;
            }
        }
        ::munmap(mtp_kv_host_, mtp_kv_bytes_);
        mtp_kv_host_ = nullptr;
        mtp_kv_dev_ = nullptr;
        mtp_kv_reg_blocks_ = 0;
    }
    auto cfree = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    cfree(target_last_hidden_dev_);
    cfree(mtp_stack_prev_dev_);
    cfree(mtp_stack_cur_dev_);
    cfree(verify_hidden_dev_);
    cfree(verify_gdn_mixed_);
    cfree(verify_ple_normed_);
    if (verify_gdn_qkv_) { cudaFree(verify_gdn_qkv_); verify_gdn_qkv_ = nullptr; }
    if (verify_gdn_gb_) { cudaFree(verify_gdn_gb_); verify_gdn_gb_ = nullptr; }
    for (int i = 0; i < (int)W_.layers.size() && i < (int)state_dev_.size(); ++i) {
        const int g = (i < (int)gdn_layer_ord_.size()) ? gdn_layer_ord_[(size_t)i] : -1;
        if (g >= 0 && g < (int)gdn_swapped_.size() && gdn_swapped_[(size_t)g]) {
            std::swap(state_dev_[(size_t)i].conv, gdn_alt_conv_[(size_t)g]);
            std::swap(state_dev_[(size_t)i].gdn, gdn_alt_gdn_[(size_t)g]);
            gdn_swapped_[(size_t)g] = 0;
        }
    }
    gdn_alt_conv_.clear();
    gdn_alt_gdn_.clear();
    gdn_swapped_.clear();
    verify_gdn_alt_ready_ = false;
    if (snap_gdn_) { cudaFree(snap_gdn_); snap_gdn_ = nullptr; }
    if (snap_ple_) { cudaFree(snap_ple_); snap_ple_ = nullptr; }
    if (snap_qsa_raw_) { cudaFree(snap_qsa_raw_); snap_qsa_raw_ = nullptr; }
    if (verify_qsa_raw_) { cudaFree(verify_qsa_raw_); verify_qsa_raw_ = nullptr; }
    if (verify_sel_pin_) { cudaFreeHost(verify_sel_pin_); verify_sel_pin_ = nullptr; }
    if (verify_rw_pin_) { cudaFreeHost(verify_rw_pin_); verify_rw_pin_ = nullptr; }
    if (argmax_scratch_) { cudaFree(argmax_scratch_); argmax_scratch_ = nullptr; }
    if (argmax_out_dev_) { cudaFree(argmax_out_dev_); argmax_out_dev_ = nullptr; }
    if (argmax_pin_) { cudaFreeHost(argmax_pin_); argmax_pin_ = nullptr; }
    verify_buffers_allocated_ = false;
}

bool GpuModel::ensure_mtp_kv_registered(int64_t block_needed) {
    if (!mtp_kv_host_ || !mtp_kv_uva_ok_) return false;
    const int64_t want = std::min<int64_t>(mtp_kv_max_blocks_, block_needed + 1);
    if (want <= mtp_kv_reg_blocks_) return true;
    const int64_t chunk_blocks = mtp_kv_chunk_blocks_;
    while (mtp_kv_reg_blocks_ < want) {
        const int64_t start = mtp_kv_reg_blocks_;
        const int64_t n = std::min<int64_t>(chunk_blocks, mtp_kv_max_blocks_ - start);
        const size_t bytes = (size_t)n * (size_t)mtp_kv_block_bytes_;
        if (dynamic_ram_cache_ && start > 0) maybe_shrink_ram_cache_for_kv(bytes);
        cudaError_t e = cudaHostRegister(mtp_kv_host_ + (size_t)start * (size_t)mtp_kv_block_bytes_,
                                         bytes,
                                         cudaHostRegisterMapped | cudaHostRegisterPortable);
        if (e != cudaSuccess) {
            cudaGetLastError();
            log_warn("MTP KV chunk register failed: %s", cudaGetErrorString(e));
            return false;
        }
        mtp_kv_reg_blocks_ += n;
    }
    return true;
}

void GpuModel::upload_section_to_vram(const std::string& name, uint8_t* dev, size_t size) {
    const SectionMeta& sec = W_.source.section(name);
    (void)size;
    std::vector<uint8_t> buf(8u << 20);
    for (const auto& kv : sec.tensors) {
        const TensorMeta& t = kv.second;
        uint64_t done = 0;
        while (done < t.size) {
            const size_t n = (size_t)std::min<uint64_t>(buf.size(), t.size - done);
            W_.source.read_at(t.src_file, buf.data(), n, t.src_offset + done);
            cuda_ok(cudaMemcpy(dev + t.offset + done, buf.data(), n, cudaMemcpyHostToDevice),
                     ("upload tensor " + t.name).c_str());
            done += n;
        }
        // Static sections live in VRAM for the whole session; drop their host page-cache pages
        // so that memory is available to the expert page-cache tier.
        (void)::posix_fadvise(W_.source.file_fd(t.src_file), (off_t)t.src_offset,
                              (off_t)t.size, POSIX_FADV_DONTNEED);
    }
}

void GpuModel::upload_sections() {
    auto upload = [&](const std::string& name, uint8_t** out_dev, size_t& out_size) {
        const SectionMeta& sec = W_.source.section(name);
        out_size = (size_t)sec.size;
        cuda_ok(cudaMalloc(out_dev, out_size), ("cudaMalloc section " + name).c_str());
        vram_bytes_ += out_size;
        upload_section_to_vram(name, *out_dev, out_size);
    };
    upload("dense", &dense_dev_, dense_size_);
    upload("lm_head", &lmhead_dev_, lmhead_size_);
}

void GpuModel::open_odirect_fds() {
    close_odirect_fds();
    const int n = W_.source.source_file_count();
    odirect_fds_.assign((size_t)n, -1);
    for (int i = 0; i < n; ++i) {
        odirect_fds_[(size_t)i] =
            ::open(W_.source.file_path(i).c_str(), O_RDONLY | O_DIRECT);
    }
}

void GpuModel::close_odirect_fds() {
    for (int& fd : odirect_fds_) {
        if (fd >= 0) { ::close(fd); fd = -1; }
    }
}

bool GpuModel::using_odirect() const {
    for (int fd : odirect_fds_) if (fd >= 0) return true;
    return false;
}

void GpuModel::load_expert_record(uint8_t* dst, int layer, int expert, bool use_direct) {
    for (int i = 0; i < exp_stage_count_; ++i) {
        if (exp_stage_meta_[i].layer == layer && exp_stage_meta_[i].expert == expert) {
            const size_t rec = (size_t)exp_record_size_;
            // Prefetch stages each record already remapped into the canonical cache layout.
            std::memcpy(dst, exp_stage_buf_ + (size_t)i * rec, rec);
            exp_stage_meta_[i].layer = -1;
            return;
        }
    }
    if (exp_prefetch_ready_buf_ && exp_prefetch_ready_layer_ == layer) {
        const size_t rec = (size_t)exp_record_size_;
        std::memcpy(dst, exp_prefetch_ready_buf_ + (size_t)expert * rec, rec);
        return;
    }
    const ExpertBlock& b = W_.source.expert_block(layer, expert);
    if (b.bytes == 0) throw std::runtime_error("expert source block missing");
    const size_t need = (size_t)b.bytes + 8192;
    if (!exp_bounce_ || exp_bounce_size_ < need) {
        if (exp_bounce_) free(exp_bounce_);
        void* p = nullptr;
        if (posix_memalign(&p, 4096, (need + 4095) / 4096 * 4096) != 0)
            throw std::runtime_error("expert bounce allocation failed");
        exp_bounce_ = reinterpret_cast<uint8_t*>(p);
        exp_bounce_size_ = (need + 4095) / 4096 * 4096;
    }
    bool done = false;
    if (use_direct && b.file >= 0 && b.file < (int)odirect_fds_.size() &&
        odirect_fds_[(size_t)b.file] >= 0) {
        const uint64_t lo = b.offset & ~(uint64_t)4095;
        const uint64_t hi = (b.offset + b.bytes + 4095) & ~(uint64_t)4095;
        if (hi <= W_.source.file_size(b.file)) {
            const size_t len = (size_t)(hi - lo);
            size_t got = 0;
            bool ok = true;
            while (got < len) {
                ssize_t r = ::pread(odirect_fds_[(size_t)b.file], exp_bounce_ + got, len - got,
                                    (off_t)(lo + got));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    ok = false;
                    break;
                }
                if (r == 0) { ok = false; break; }
                got += (size_t)r;
            }
            if (ok) {
                W_.source.remap_expert_block(dst, exp_bounce_ + (b.offset - lo));
                done = true;
            }
        }
    }
    if (!done) {
        // Buffered/page-cache path: copy each piece directly into its final aligned record slot.
        // This avoids the full-size bounce read + remap pass (one copy instead of two).
        for (const auto& p : W_.source.expert_pieces) {
            W_.source.read_at(b.file, dst + p.dst_offset, p.size,
                              b.offset + (uint64_t)p.src_rel);
        }
    }
}

void GpuModel::prefetch_expert_layer_host(int layer, uint8_t* dst_buf) {
    const int E = W_.cfg.num_experts;
    const size_t rec = (size_t)exp_record_size_;
    uint8_t* bounced = exp_prefetch_bounce_;
    const int max_len = (int)((rec + 8192 + 4095) & ~(size_t)4095);
    constexpr int kQD = 8;
    struct LayerReq {
        uint64_t lo = 0, src_rel = 0;
        uint32_t len = 0, bytes = 0;
        int file = -1;
        int expert = -1;
    };
    std::vector<LayerReq> meta((size_t)E);
    std::vector<int> order;
    order.reserve((size_t)E);
    const bool odirect = using_odirect();
    const bool allow_skip = (ram_slots_ > 0 && ram_pinned_ && !prefill_ram_fill_);
    for (int e = 0; e < E; ++e) {
        if (allow_skip) {
            const int key = layer * E + e;
            if (key >= 0 && key < (int)ram_map_.size() && ram_map_[(size_t)key] >= 0) continue;
        }
        const ExpertBlock& b = W_.source.expert_block(layer, e);
        if (b.bytes == 0) throw std::runtime_error("prefetch expert source missing");
        if (odirect) {
            if (b.file < 0 || b.file >= (int)odirect_fds_.size() ||
                odirect_fds_[(size_t)b.file] < 0)
                throw std::runtime_error("prefetch O_DIRECT fd missing");
            const uint64_t lo = b.offset & ~(uint64_t)4095;
            const uint64_t hi = (b.offset + b.bytes + 4095) & ~(uint64_t)4095;
            if (hi > W_.source.file_size(b.file))
                throw std::runtime_error("prefetch block exceeds source file");
            meta[(size_t)e] = {lo, b.offset - lo, (uint32_t)(hi - lo), (uint32_t)b.bytes,
                               b.file, e};
        } else {
            if (b.file < 0 || b.file >= W_.source.source_file_count())
                throw std::runtime_error("prefetch buffered fd missing");
            if (b.offset + b.bytes > W_.source.file_size(b.file))
                throw std::runtime_error("prefetch block exceeds source file");
            meta[(size_t)e] = {b.offset, 0, (uint32_t)b.bytes, (uint32_t)b.bytes, b.file, e};
        }
        order.push_back(e);
    }
    const int N = (int)order.size();
    bool ok = false;
    std::vector<uint8_t*> slots((size_t)kQD, nullptr);
    bool slots_ok = true;
    for (int i = 0; i < kQD; ++i) {
        void* p = nullptr;
        if (posix_memalign(&p, 4096, (size_t)max_len) != 0) { slots_ok = false; break; }
        slots[(size_t)i] = reinterpret_cast<uint8_t*>(p);
    }
    if (slots_ok && N > 0) {
        struct Ring {
            struct io_uring ring{};
            bool ok = false;
            Ring() { ok = (io_uring_queue_init(32, &ring, 0) == 0); }
            ~Ring() { if (ok) io_uring_queue_exit(&ring); }
        };
        Ring holder;
        if (holder.ok) {
            struct io_uring& ring = holder.ring;
            struct SlotState { int expert = -1; };
            SlotState state[kQD];
            int next_i = 0, inflight = 0, done = 0;
            bool bad = false;
            std::string err;
            while (done < N && !bad) {
                while (next_i < N && inflight < kQD) {
                    int slot = -1;
                    for (int i = 0; i < kQD; ++i) {
                        if (state[i].expert < 0) { slot = i; break; }
                    }
                    if (slot < 0) break;
                    struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
                    if (!sqe) break;
                    const int e = order[(size_t)next_i];
                    const LayerReq& r = meta[(size_t)e];
                    const int rfd = odirect ? odirect_fds_[(size_t)r.file]
                                            : W_.source.file_fd(r.file);
                    io_uring_prep_read(sqe, rfd, slots[(size_t)slot],
                                       r.len, (off_t)r.lo);
                    io_uring_sqe_set_data64(sqe, (uint64_t)slot);
                    state[slot].expert = e;
                    ++next_i;
                    ++inflight;
                }
                if (inflight == 0) { bad = true; err = "prefetch ring made no progress"; break; }
                int sr = io_uring_submit(&ring);
                if (sr < 0) { bad = true; err = "prefetch io_uring_submit failed"; break; }
                struct io_uring_cqe* cqe = nullptr;
                if (io_uring_wait_cqe(&ring, &cqe) < 0) {
                    bad = true; err = "prefetch io_uring_wait_cqe failed"; break;
                }
                struct io_uring_cqe* batch[kQD];
                unsigned nr = io_uring_peek_batch_cqe(&ring, batch, kQD);
                if (nr == 0) { batch[0] = cqe; nr = 1; }
                for (unsigned bi = 0; bi < nr; ++bi) {
                    struct io_uring_cqe* cq = batch[bi];
                    const int slot = (int)io_uring_cqe_get_data64(cq);
                    const int res = cq->res;
                    const int e = (slot >= 0 && slot < kQD) ? state[slot].expert : -1;
                    io_uring_cqe_seen(&ring, cq);
                    if (e < 0) { bad = true; err = "prefetch bad slot"; break; }
                    const LayerReq& r = meta[(size_t)e];
                    if (res != (int)r.len) {
                        bad = true; err = "prefetch short O_DIRECT read";
                        break;
                    }
                    W_.source.remap_expert_block(dst_buf + (size_t)e * rec,
                                                 slots[(size_t)slot] + r.src_rel);
                    state[slot].expert = -1;
                    --inflight;
                    ++done;
                }
                if (bad) break;
            }
            if (!bad && done == N) ok = true;
            else throw std::runtime_error("expert layer prefetch failed: " + err);
        }
    } else if (N == 0) {
        ok = true;
    }
    for (auto* p : slots) ::free(p);
    if (ok) return;
    // Fallback: synchronous single-buffer O_DIRECT pread path.
    for (int e : order) {
        const LayerReq& r = meta[(size_t)e];
        size_t got = 0;
        const int fd = odirect ? odirect_fds_[(size_t)r.file] : W_.source.file_fd(r.file);
        while (got < r.len) {
            ssize_t rd = ::pread(fd, bounced + got, r.len - got, (off_t)(r.lo + got));
            if (rd < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("prefetch pread failed");
            }
            if (rd == 0) throw std::runtime_error("prefetch short read");
            got += (size_t)rd;
        }
        W_.source.remap_expert_block(dst_buf + (size_t)e * rec,
                                     bounced + r.src_rel);
    }
}

namespace {
struct DecodeIoRing {
    struct io_uring ring{};
    bool ok = false;
    DecodeIoRing() { ok = (io_uring_queue_init(512, &ring, 0) == 0); }
    ~DecodeIoRing() { if (ok) io_uring_queue_exit(&ring); }
};
DecodeIoRing& decode_io_ring() {
    static DecodeIoRing holder;
    return holder;
}
}  // namespace

int GpuModel::submit_experts_host_decode(int layer, const int32_t* sel, uint8_t* const* dst_ptrs,
                                         int K, DecodeDiskReq* reqs, int max_req, int& out_nreq) {
    exp_stage_count_ = 0;
    out_nreq = 0;
    for (int i = 0; i < kExpStageSlots; ++i) exp_stage_meta_[i] = {-1, -1};
    if (!exp_stage_buf_ || K <= 0 || K > kExpStageSlots) return 0;
    const int E = W_.cfg.num_experts;
    const size_t rec = (size_t)exp_record_size_;
    const auto& pieces = W_.source.expert_pieces;
    // Merge adjacent source/destination pieces into contiguous runs (1 read with identity layout).
    struct Run { uint32_t src_rel, dst_off, size; };
    Run runs[16];
    int nruns = 0;
    if (!pieces.empty()) {
        int ord[16];
        const int np = (int)std::min<size_t>(pieces.size(), 16);
        for (int i = 0; i < np; ++i) ord[i] = i;
        for (int i = 1; i < np; ++i) {
            const int key = ord[i];
            int j = i - 1;
            while (j >= 0 && pieces[(size_t)ord[j]].src_rel >
                                     pieces[(size_t)key].src_rel) {
                ord[j + 1] = ord[j];
                --j;
            }
            ord[j + 1] = key;
        }
        for (int i = 0; i < np; ++i) {
            const auto& pc = pieces[(size_t)ord[i]];
            if (nruns > 0 && runs[nruns - 1].src_rel + runs[nruns - 1].size == pc.src_rel &&
                runs[nruns - 1].dst_off + runs[nruns - 1].size == pc.dst_offset) {
                runs[nruns - 1].size += pc.size;
            } else {
                runs[nruns++] = {pc.src_rel, pc.dst_offset, pc.size};
            }
        }
    }
    int nreq = 0;
    int nexpert = 0;
    for (int k = 0; k < K; ++k) {
        const int e = sel[k];
        if (e < 0 || e >= E) continue;
        uint8_t* direct_dst = dst_ptrs ? dst_ptrs[k] : nullptr;
        if (!direct_dst) {
            const int midx = layer * E + e;
            if (midx >= 0 && midx < (int)exp_map_.size() && exp_map_[(size_t)midx] >= 0) continue;
            if (!ram_map_.empty() && midx < (int)ram_map_.size() && ram_map_[(size_t)midx] >= 0) continue;
            if (exp_prefetch_ready_buf_ && exp_prefetch_ready_layer_ == layer) continue;
            bool dup = false;
            for (int i = 0; i < nexpert; ++i)
                if (exp_stage_meta_[i].layer == layer && exp_stage_meta_[i].expert == e) dup = true;
            if (dup) continue;
        }
        const ExpertBlock& b = W_.source.expert_block(layer, e);
        if (b.file < 0 || b.bytes > rec) continue;
        if (nruns == 0 || nreq + nruns > max_req) continue;
        uint8_t* base = direct_dst;
        if (!base) {
            const int slot = nexpert++;
            exp_stage_meta_[slot] = {layer, e};
            base = exp_stage_buf_ + (size_t)slot * rec;
        }
        for (int ri = 0; ri < nruns; ++ri) {
            const Run& r = runs[ri];
            if ((uint64_t)r.src_rel + r.size > b.bytes) continue;
            reqs[nreq++] = {b.file, b.offset + r.src_rel, r.size, base + r.dst_off};
        }
    }
    exp_stage_count_ = nexpert;
    out_nreq = nreq;
    if (nreq == 0) return 0;
    DecodeIoRing& holder = decode_io_ring();
    if (!holder.ok) return 0;
    struct io_uring& ring = holder.ring;
    // Pre-check SQ space before preparing any SQE so zero unsubmitted SQEs are ever left dangling.
    if (io_uring_sq_space_left(&ring) < (unsigned)nreq) return 0;
    int prepared = 0;
    for (int i = 0; i < nreq; ++i) {
        struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
        if (!sqe) break;
        const int fd = W_.source.file_fd(reqs[i].file);
        io_uring_prep_read(sqe, fd, reqs[i].dst, reqs[i].bytes, (off_t)reqs[i].off);
        io_uring_sqe_set_data64(sqe, (uint64_t)i);
        prepared++;
    }
    if (prepared == 0) return 0;
    const int sub_ret = io_uring_submit(&ring);
    if (sub_ret < 0) return 0;
    return sub_ret;
}

void GpuModel::wait_experts_host_decode(const DecodeDiskReq* reqs, int nreq, int submitted) {
    if (nreq <= 0) return;
    constexpr int kMaxDone = kExpStageSlots * 16;
    bool done[kMaxDone];
    const int lim = std::min(nreq, kMaxDone);
    std::memset(done, 0, (size_t)lim * sizeof(bool));
    if (submitted > 0) {
        struct io_uring& ring = decode_io_ring().ring;
        int completed = 0;
        while (completed < submitted) {
            struct io_uring_cqe* cqe = nullptr;
            if (io_uring_wait_cqe(&ring, &cqe) < 0) break;
            const int i = (int)io_uring_cqe_get_data64(cqe);
            if (i >= 0 && i < lim && cqe->res == (int)reqs[i].bytes) done[i] = true;
            io_uring_cqe_seen(&ring, cqe);
            completed++;
        }
    }
    for (int i = 0; i < lim; ++i) {
        if (!done[i]) {
            W_.source.read_at(reqs[i].file, reqs[i].dst, reqs[i].bytes, reqs[i].off);
        }
    }
}

void GpuModel::prefetch_experts_host_decode(int layer, const int32_t* sel, int K) {
    constexpr int kMaxReq = kExpStageSlots * 16;
    DecodeDiskReq reqs[kMaxReq];
    int nreq = 0;
    const int submitted = submit_experts_host_decode(layer, sel, nullptr, K, reqs, kMaxReq, nreq);
    wait_experts_host_decode(reqs, nreq, submitted);
}

void GpuModel::alloc_state() {
    const ModelConfig& cfg = W_.cfg;
    state_dev_.resize(cfg.num_hidden_layers);
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        if (W_.layers[i].is_full) {
            const size_t kv_tokens = (size_t)std::max(1, gpu_kv_cap_);
            const size_t kv_count = kv_tokens * (size_t)kv_dim_;
            size_t pool_bytes = (size_t)pooled_blocks_cap_ * (size_t)cfg.indexer_head_dim * 2;
            size_t raw_bytes = (size_t)4 * (size_t)cfg.indexer_head_dim * 2;
            if (kv_q8_) {
                const size_t kv_data = kv_count;  // int8 K/V bytes
                const size_t kv_sc = kv_tokens * (size_t)kv_scale_count_ * sizeof(uint16_t);
                cuda_ok(cudaMalloc(&state_dev_[i].kq_cache, kv_data), "cudaMalloc qsa kq cache");
                cuda_ok(cudaMalloc(&state_dev_[i].vq_cache, kv_data), "cudaMalloc qsa vq cache");
                cuda_ok(cudaMalloc(&state_dev_[i].kq_scale, kv_sc), "cudaMalloc qsa kq scale");
                cuda_ok(cudaMalloc(&state_dev_[i].vq_scale, kv_sc), "cudaMalloc qsa vq scale");
                vram_bytes_ += kv_data * 2 + kv_sc * 2;
            } else {
                const size_t kv_bytes = kv_count * 2;
                cuda_ok(cudaMalloc(&state_dev_[i].k_cache, kv_bytes), "cudaMalloc qsa k cache");
                cuda_ok(cudaMalloc(&state_dev_[i].v_cache, kv_bytes), "cudaMalloc qsa v cache");
                vram_bytes_ += kv_bytes * 2;
            }
            cuda_ok(cudaMalloc(&state_dev_[i].pooled, pool_bytes), "cudaMalloc qsa pooled");
            cuda_ok(cudaMalloc(&state_dev_[i].raw_block, raw_bytes), "cudaMalloc qsa raw block");
            vram_bytes_ += pool_bytes + raw_bytes;
            continue;
        }
        int conv_dim = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim +
                       cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        size_t conv_bytes = (size_t)conv_dim * cfg.linear_conv_kernel_dim * 2;
        size_t gdn_bytes = (size_t)cfg.linear_num_value_heads * cfg.linear_key_head_dim *
                           cfg.linear_value_head_dim * 2;
        cuda_ok(cudaMalloc(&state_dev_[i].conv, conv_bytes), "cudaMalloc gdn conv state");
        cuda_ok(cudaMalloc(&state_dev_[i].gdn, gdn_bytes), "cudaMalloc gdn recurrent state");
        vram_bytes_ += conv_bytes + gdn_bytes;
    }
    if (W_.has_ple) {
        int win = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
        size_t bytes = (size_t)H_ * D_ * win * 2;
        cuda_ok(cudaMalloc(&ple_conv_state_, bytes), "cudaMalloc ple conv state");
        vram_bytes_ += bytes;
    }
}

void GpuModel::reset() {
    const ModelConfig& cfg = W_.cfg;
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        if (state_dev_[i].conv) {
            cuda_ok(cudaMemset(state_dev_[i].conv, 0,
                               (size_t)(2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim +
                                        cfg.linear_num_value_heads * cfg.linear_value_head_dim) *
                                   cfg.linear_conv_kernel_dim * 2),
                     "memset conv");
        }
        if (state_dev_[i].gdn) {
            cuda_ok(cudaMemset(state_dev_[i].gdn, 0,
                               (size_t)cfg.linear_num_value_heads * cfg.linear_key_head_dim *
                                   cfg.linear_value_head_dim * 2),
                     "memset gdn");
        }
    }
    if (ple_conv_state_) {
        int win = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
        cuda_ok(cudaMemset(ple_conv_state_, 0, (size_t)H_ * D_ * win * 2), "memset ple");
    }
    ple_ids_[0] = cfg.eos_token_id;
    ple_ids_[1] = cfg.eos_token_id;
    clear_vision_context();
    if (mtp_spec_ && mtp_state_idx_ >= 0) {
        mtp_len_ = 0;
        if (state_dev_[(size_t)mtp_state_idx_].raw_block)
            cuda_ok(cudaMemset(state_dev_[(size_t)mtp_state_idx_].raw_block, 0,
                               (size_t)4 * cfg.indexer_head_dim * 2), "zero mtp raw");
        if (target_last_hidden_dev_)
            cuda_ok(cudaMemset(target_last_hidden_dev_, 0, (size_t)H_ * D_ * sizeof(float)),
                     "zero mtp target hidden");
    }
    if (!std::getenv("XXQ_KV_NO_RESET")) kv_.reset_session();
    if (qsa_idx_maxnorm_ && n_qsa_ > 0)
        cuda_ok(cudaMemsetAsync(qsa_idx_maxnorm_, 0, (size_t)n_qsa_ * sizeof(float), 0),
                "reset qsa indexer maxnorm");
    std::fill(qsa_idx_tracked_.begin(), qsa_idx_tracked_.end(), 0);
    for (auto& b : pooled_pending_block_) b = -1;
    if (cache_len_ > kv_hwm_tokens_) kv_hwm_tokens_ = cache_len_;
    kv_deferred_pos_ = -1;
    cache_len_ = 0;
    trace_new_req_ = true;
    fc_swap_pending_ = false;
    for (int s : fc_pin_slots_) {
        if (s >= 0 && s < (int)ram_protected_.size()) ram_protected_[(size_t)s] &= (uint8_t)~4u;
    }
    fc_pin_slots_.clear();
    if (dynamic_ram_cache_ && ram_pinned_) {
        const int64_t chunk_blocks = 2048;
        bool need_unreg = false;
        for (int slot = 0; slot < n_qsa_ && slot < (int)kv_reg_blocks_.size(); ++slot) {
            if (kv_reg_blocks_[(size_t)slot] > chunk_blocks) { need_unreg = true; break; }
        }
        if (mtp_kv_host_ && mtp_kv_uva_ok_ && mtp_kv_reg_blocks_ > mtp_kv_chunk_blocks_)
            need_unreg = true;
        if (need_unreg) {
            cuda_ok(cudaStreamSynchronize(0), "reset kv sync 0");
            if (aux_stream_) cuda_ok(cudaStreamSynchronize(aux_stream_), "reset kv sync aux");
            for (int s : zc_pin_slots_) {
                if (s >= 0 && s < (int)ram_protected_.size()) ram_protected_[(size_t)s] &= (uint8_t)~2u;
            }
            zc_pin_slots_.clear();
            if (kv_.host_ptr()) {
                uint8_t* map = reinterpret_cast<uint8_t*>(kv_.host_ptr());
                const int64_t max_blocks = kv_.max_blocks();
                const int64_t block_bytes = kv_.block_bytes();
                for (int slot = 0; slot < n_qsa_ && slot < (int)kv_reg_blocks_.size(); ++slot) {
                    if (kv_reg_blocks_[(size_t)slot] <= chunk_blocks) continue;
                    int64_t start = chunk_blocks;
                    while (start < kv_reg_blocks_[(size_t)slot]) {
                        const int64_t n = std::min<int64_t>(chunk_blocks, max_blocks - start);
                        const size_t off = ((size_t)slot * (size_t)max_blocks + (size_t)start) * (size_t)block_bytes;
                        cudaHostUnregister(map + off);
                        start += n;
                    }
                    const size_t c0_off = (size_t)slot * (size_t)max_blocks * (size_t)block_bytes +
                                          (size_t)chunk_blocks * (size_t)block_bytes;
                    const size_t rel_bytes = (size_t)(kv_reg_blocks_[(size_t)slot] - chunk_blocks) *
                                             (size_t)block_bytes;
                    ::madvise(map + c0_off, rel_bytes, MADV_DONTNEED);
                    kv_reg_blocks_[(size_t)slot] = std::min<int64_t>(chunk_blocks, max_blocks);
                }
            }
            if (mtp_kv_host_ && mtp_kv_uva_ok_ && mtp_kv_reg_blocks_ > mtp_kv_chunk_blocks_) {
                int64_t start = mtp_kv_chunk_blocks_;
                while (start < mtp_kv_reg_blocks_) {
                    const int64_t n = std::min<int64_t>(mtp_kv_chunk_blocks_, mtp_kv_max_blocks_ - start);
                    cudaHostUnregister(mtp_kv_host_ + (size_t)start * (size_t)mtp_kv_block_bytes_);
                    start += n;
                }
                const size_t c0_b = (size_t)mtp_kv_chunk_blocks_ * (size_t)mtp_kv_block_bytes_;
                const size_t rel_b = (size_t)(mtp_kv_reg_blocks_ - mtp_kv_chunk_blocks_) *
                                     (size_t)mtp_kv_block_bytes_;
                ::madvise(mtp_kv_host_ + c0_b, rel_b, MADV_DONTNEED);
                mtp_kv_reg_blocks_ = std::min<int64_t>(mtp_kv_chunk_blocks_, mtp_kv_max_blocks_);
            }
            kv_hwm_tokens_ = std::min<int64_t>(kv_hwm_tokens_, 8192);
        }
        if (ram_active_slots_ < ram_max_slots_) regrow_ram_cache();
    }
    if (forecaster_.loaded()) forecaster_.mark_new_request();
    if (dflash2_.loaded()) dflash2_.reset();
}

void GpuModel::note_kv_hwm(int64_t tokens) {
    if (tokens > kv_hwm_tokens_) kv_hwm_tokens_ = tokens;
}

bool GpuModel::check_ram_headroom(int64_t needed_tokens, std::string& err_out) const {
    if (cache_len_ > kv_hwm_tokens_) kv_hwm_tokens_ = cache_len_;
    const size_t avail_raw = read_mem_available_bytes();
    if (avail_raw == 0) return true;  // unavailable /proc/meminfo
    size_t reclaim_bytes = 0;
    if (dynamic_ram_cache_ && ram_pinned_ && ram_slabs_.size() > 2) {
        reclaim_bytes = (ram_slabs_.size() - 2) * (size_t)kRamSlabSlots * (size_t)exp_record_size_;
    }
    const size_t avail = avail_raw + reclaim_bytes;
    constexpr size_t kRuntimeReserve = 512ull << 20;  // 512 MiB anti-swap floor
    constexpr size_t kWarnFloor = 1024ull << 20;      // 1 GiB early warning
    constexpr size_t kCriticalFloor = 256ull << 20;   // refuse even without KV growth
    const int64_t extra_tokens = needed_tokens > kv_hwm_tokens_ ? (needed_tokens - kv_hwm_tokens_) : 0;
    const size_t kv_layers = (size_t)n_qsa_ + (mtp_spec_ ? 1u : 0u);
    const size_t extra_bytes = (size_t)extra_tokens * kv_layers * (size_t)kv_.token_bytes();
    if (extra_bytes > 0) {
        if (avail < extra_bytes + kRuntimeReserve) {
            char msg[360];
            std::snprintf(
                msg, sizeof(msg),
                "request needs ~%.0f MiB more RAM for KV (%lld -> %lld tok) + 512 MiB reserve, "
                "but only %.0f MiB MemAvailable. Close other apps to free RAM, shorten the prompt, "
                "lower --max-context, or quit/restart xxq.",
                (double)extra_bytes / (1024.0 * 1024.0),
                (long long)kv_hwm_tokens_, (long long)needed_tokens,
                (double)avail / (1024.0 * 1024.0));
            err_out = msg;
            log_warn("low memory: %s", msg);
            return false;
        }
        if (avail < extra_bytes + kWarnFloor) {
            log_warn("low system RAM headroom: %.0f MiB MemAvailable for ~%.0f MiB KV growth "
                     "(%lld -> %lld tok); close other apps to avoid swapping",
                     (double)avail / (1024.0 * 1024.0),
                     (double)extra_bytes / (1024.0 * 1024.0),
                     (long long)kv_hwm_tokens_, (long long)needed_tokens);
        }
        return true;
    }
    if (avail < kCriticalFloor) {
        char msg[300];
        std::snprintf(
            msg, sizeof(msg),
            "system RAM critically low (only %.0f MiB MemAvailable); refusing request to avoid "
            "swapping. Close other apps to free RAM or quit/restart xxq with a smaller --max-context.",
            (double)avail / (1024.0 * 1024.0));
        err_out = msg;
        log_warn("low memory: %s", msg);
        return false;
    }
    if (avail < kWarnFloor) {
        log_warn("system RAM is low (%.0f MiB MemAvailable); OS may start swapping if memory "
                 "usage grows — close other apps or restart xxq with a smaller --max-context",
                 (double)avail / (1024.0 * 1024.0));
    }
    return true;
}

void GpuModel::save_checkpoint(const std::string& path) {
    const ModelConfig& cfg = W_.cfg;
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("save_checkpoint: cannot open " + path);
    const uint32_t magic = kv_q8_ ? 0x38515858u : 0x43515858u;  // q8 checkpoints are distinct
    std::fwrite(&magic, sizeof(magic), 1, f);
    int64_t cl = cache_len_;
    int64_t pids[2] = {ple_ids_[0], ple_ids_[1]};
    std::fwrite(&cl, sizeof(cl), 1, f);
    std::fwrite(pids, sizeof(int64_t), 2, f);
    auto write_dev = [&](const void* dev, size_t bytes) {
        std::vector<uint8_t> buf(bytes);
        if (bytes) cuda_ok(cudaMemcpy(buf.data(), dev, bytes, cudaMemcpyDeviceToHost), "ckpt d2h");
        if (bytes && std::fwrite(buf.data(), 1, bytes, f) != bytes)
            throw std::runtime_error("save_checkpoint: short write");
    };
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        const LayerStateDev& ls = state_dev_[(size_t)i];
        if (ls.conv) {
            size_t conv_bytes = (size_t)(2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim +
                                         cfg.linear_num_value_heads * cfg.linear_value_head_dim) *
                                cfg.linear_conv_kernel_dim * 2;
            size_t gdn_bytes = (size_t)cfg.linear_num_value_heads * cfg.linear_key_head_dim *
                               cfg.linear_value_head_dim * 2;
            write_dev(ls.conv, conv_bytes);
            write_dev(ls.gdn, gdn_bytes);
        } else {
            size_t pool_bytes = (size_t)pooled_blocks_cap_ * cfg.indexer_head_dim * 2;
            size_t raw_bytes = (size_t)4 * cfg.indexer_head_dim * 2;
            write_dev(ls.pooled, pool_bytes);
            write_dev(ls.raw_block, raw_bytes);
        }
    }
    if (ple_conv_state_) {
        int win = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
        write_dev(ple_conv_state_, (size_t)H_ * D_ * win * 2);
    }
    std::fclose(f);
}

void GpuModel::load_checkpoint(const std::string& path) {
    const ModelConfig& cfg = W_.cfg;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("load_checkpoint: cannot open " + path);
    uint32_t magic = 0;
    int64_t cl = 0, pids[2] = {0, 0};
    const uint32_t want_magic = kv_q8_ ? 0x38515858u : 0x43515858u;
    if (std::fread(&magic, sizeof(magic), 1, f) != 1 || magic != want_magic)
        throw std::runtime_error("load_checkpoint: bad magic or KV mode mismatch");
    if (std::fread(&cl, sizeof(cl), 1, f) != 1 || std::fread(pids, sizeof(int64_t), 2, f) != 2)
        throw std::runtime_error("load_checkpoint: short header");
    if (cl < 0 || cl > max_context_tokens_)
        throw std::runtime_error("load_checkpoint: cache_len exceeds max_context");
    auto read_dev = [&](void* dev, size_t bytes) {
        std::vector<uint8_t> buf(bytes);
        if (bytes && std::fread(buf.data(), 1, bytes, f) != bytes)
            throw std::runtime_error("load_checkpoint: short read");
        if (bytes) cuda_ok(cudaMemcpy(dev, buf.data(), bytes, cudaMemcpyHostToDevice), "ckpt h2d");
    };
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        const LayerStateDev& ls = state_dev_[(size_t)i];
        if (ls.conv) {
            size_t conv_bytes = (size_t)(2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim +
                                         cfg.linear_num_value_heads * cfg.linear_value_head_dim) *
                                cfg.linear_conv_kernel_dim * 2;
            size_t gdn_bytes = (size_t)cfg.linear_num_value_heads * cfg.linear_key_head_dim *
                               cfg.linear_value_head_dim * 2;
            read_dev(ls.conv, conv_bytes);
            read_dev(ls.gdn, gdn_bytes);
        } else {
            size_t pool_bytes = (size_t)pooled_blocks_cap_ * cfg.indexer_head_dim * 2;
            size_t raw_bytes = (size_t)4 * cfg.indexer_head_dim * 2;
            read_dev(ls.pooled, pool_bytes);
            read_dev(ls.raw_block, raw_bytes);
        }
    }
    if (ple_conv_state_) {
        int win = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
        read_dev(ple_conv_state_, (size_t)H_ * D_ * win * 2);
    }
    if (std::fgetc(f) != EOF) throw std::runtime_error("load_checkpoint: trailing bytes");
    std::fclose(f);
    cache_len_ = cl;
    ple_ids_[0] = pids[0];
    ple_ids_[1] = pids[1];
    if (qsa_idx_maxnorm_ && n_qsa_ > 0)
        cuda_ok(cudaMemsetAsync(qsa_idx_maxnorm_, 0, (size_t)n_qsa_ * sizeof(float), 0),
                "reset qsa indexer maxnorm on load");
    std::fill(qsa_idx_tracked_.begin(), qsa_idx_tracked_.end(), 0);
    for (auto& b : pooled_pending_block_) b = -1;
    kv_deferred_pos_ = -1;
}

float* GpuModel::alloc_f32(int n) {
    size_t nn = (size_t)((n + 31) / 32 * 32);
    if (arena_used_ + nn > arena_floats_) throw std::runtime_error("GPU arena exhausted");
    float* p = arena_ + arena_used_;
    arena_used_ += nn;
    return p;
}

uint8_t* GpuModel::tensor_dev_ptr(const TensorRef& t) const {
    if (!t.valid) throw std::runtime_error("invalid tensor ref");
    const SectionMeta& sec = W_.source.section(t.section);
    uint8_t* base = nullptr;
    if (t.section == "dense") base = dense_dev_;
    else if (t.section == "lm_head") base = lmhead_dev_;
    else if (t.section == "mtp" && mtp_dev_) base = mtp_dev_;
    else throw std::runtime_error("section not uploaded to VRAM: " + t.section);
    return base + (t.offset - sec.offset);
}

const uint16_t* GpuModel::tensor_dev_u16(const TensorRef& t) const {
    return reinterpret_cast<const uint16_t*>(tensor_dev_ptr(t));
}

const uint16_t* GpuModel::exl3_ptr(const std::string& section, uint64_t abs_off) const {
    const SectionMeta& sec = W_.source.section(section);
    uint8_t* base = nullptr;
    if (section == "dense") base = dense_dev_;
    else if (section == "lm_head") base = lmhead_dev_;
    else if (section == "mtp" && mtp_dev_) base = mtp_dev_;
    else throw std::runtime_error("section not uploaded to VRAM: " + section);
    return reinterpret_cast<const uint16_t*>(base + (abs_off - sec.offset));
}

void GpuModel::release_lmhead_vram() {
    if (!lmhead_dev_) return;
    cudaDeviceSynchronize();
    cudaFree(lmhead_dev_);
    lmhead_dev_ = nullptr;
    vram_bytes_ -= lmhead_size_;
}

void GpuModel::reload_lmhead_vram() {
    if (lmhead_dev_ || lmhead_size_ == 0) return;
    size_t free_b = 0, total_b = 0;
    cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo lmhead reload");
    const size_t need = lmhead_size_ + (64ull << 20);
    if (free_b < need && exp_slots_ > 256 && exp_record_size_ > 0) {
        const size_t short_b = need - free_b;
        const int drop = (int)((short_b + (size_t)exp_record_size_ - 1) / (size_t)exp_record_size_) + 8;
        const int target = std::max(256, exp_slots_ - drop);
        if (target < exp_slots_) resize_expert_cache(target);
    }
    cuda_ok(cudaMalloc(&lmhead_dev_, lmhead_size_), "cudaMalloc lmhead reload");
    vram_bytes_ += lmhead_size_;
    upload_section_to_vram("lm_head", lmhead_dev_, lmhead_size_);
}

void GpuModel::release_gpu_kv_mirror() {
    if (mirror_released_) return;
    cudaDeviceSynchronize();
    const ModelConfig& cfg = W_.cfg;
    const size_t per_layer = (size_t)std::max(1, gpu_kv_cap_) * kv_token_bytes();
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        if (!W_.layers[i].is_full) continue;
        LayerStateDev& ls = state_dev_[(size_t)i];
        if (ls.k_cache) { cudaFree(ls.k_cache); ls.k_cache = nullptr; }
        if (ls.v_cache) { cudaFree(ls.v_cache); ls.v_cache = nullptr; }
        if (ls.kq_cache) { cudaFree(ls.kq_cache); ls.kq_cache = nullptr; }
        if (ls.vq_cache) { cudaFree(ls.vq_cache); ls.vq_cache = nullptr; }
        if (ls.kq_scale) { cudaFree(ls.kq_scale); ls.kq_scale = nullptr; }
        if (ls.vq_scale) { cudaFree(ls.vq_scale); ls.vq_scale = nullptr; }
        vram_bytes_ -= per_layer;
        mirror_freed_bytes_ += per_layer;
    }
    mirror_released_ = true;
}

void GpuModel::ensure_gpu_kv_mirror() {
    if (!mirror_released_) return;
    const ModelConfig& cfg = W_.cfg;
    const size_t kv_tokens = (size_t)std::max(1, gpu_kv_cap_);
    const size_t per_layer = kv_tokens * kv_token_bytes();
    const size_t need = per_layer * (size_t)cfg.n_full_layers;
    size_t free_b = 0, total_b = 0;
    cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo mirror restore");
    if (free_b < need + (64ull << 20)) {
        const size_t short_b = need + (64ull << 20) - free_b;
        const int drop = std::min(exp_slots_ - 256, (int)((short_b + exp_record_size_ - 1) / exp_record_size_));
        if (drop > 0) resize_expert_cache(exp_slots_ - drop);
    }
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        if (!W_.layers[i].is_full) continue;
        LayerStateDev& ls = state_dev_[(size_t)i];
        if (kv_q8_) {
            const size_t kv_data = kv_tokens * (size_t)kv_dim_;
            const size_t kv_sc = kv_tokens * (size_t)kv_scale_count_ * sizeof(uint16_t);
            cuda_ok(cudaMalloc(&ls.kq_cache, kv_data), "cudaMalloc qsa kq restore");
            cuda_ok(cudaMalloc(&ls.vq_cache, kv_data), "cudaMalloc qsa vq restore");
            cuda_ok(cudaMalloc(&ls.kq_scale, kv_sc), "cudaMalloc qsa kq scale restore");
            cuda_ok(cudaMalloc(&ls.vq_scale, kv_sc), "cudaMalloc qsa vq scale restore");
        } else {
            const size_t kv_bytes = kv_tokens * (size_t)kv_dim_ * sizeof(uint16_t);
            cuda_ok(cudaMalloc(&ls.k_cache, kv_bytes), "cudaMalloc qsa k restore");
            cuda_ok(cudaMalloc(&ls.v_cache, kv_bytes), "cudaMalloc qsa v restore");
        }
        vram_bytes_ += per_layer;
    }
    mirror_released_ = false;
    mirror_freed_bytes_ = 0;
}

void GpuModel::print_cache_summary() const {
    int vram_occ = 0, ram_occ = 0, dup = 0, either = 0;
    if (!exp_map_.empty() && exp_map_.size() == ram_map_.size()) {
        for (size_t i = 0; i < exp_map_.size(); ++i) {
            const bool v = exp_map_[i] >= 0, r = ram_map_[i] >= 0;
            vram_occ += v; ram_occ += r; dup += (v && r); either += (v || r);
        }
    }
    std::fprintf(stderr,
                 "[cache] vram=%d/%d ram=%d/%d ram_free=%zu dup=%d unique=%d exp_hits=%llu exp_misses=%llu "
                 "ram_hits=%llu ram_misses=%llu\n",
                 vram_occ, exp_slots_, ram_occ, ram_slots_, ram_free_.size(), dup, either,
                 (unsigned long long)exp_hits_, (unsigned long long)exp_misses_,
                 (unsigned long long)ram_hits_, (unsigned long long)ram_misses_);
}

void GpuModel::init_expert_cache_meta() {
    const int nkeys = W_.cfg.num_hidden_layers * W_.cfg.num_experts;
    if ((int)exp_freq_.size() != nkeys) exp_freq_.assign((size_t)nkeys, 0);
    exp_map_.assign((size_t)nkeys, -1);
    exp_slot_mapidx_.assign((size_t)exp_slots_, -1);
    exp_prev_.assign((size_t)exp_slots_, -1);
    exp_next_.assign((size_t)exp_slots_, -1);
    exp_head_ = exp_tail_ = -1;
    exp_free_.clear();
    exp_free_.reserve((size_t)exp_slots_);
    for (int s = exp_slots_ - 1; s >= 0; --s) exp_free_.push_back(s);
    exp_loaded_ = 0;
}

void GpuModel::init_ram_cache_meta() {
    const int nkeys = W_.cfg.num_hidden_layers * W_.cfg.num_experts;
    if ((int)ram_freq_.size() != nkeys) ram_freq_.assign((size_t)nkeys, 0);
    if ((int)prefill_admit_.size() != nkeys) {
        prefill_admit_.assign((size_t)nkeys, 0);
        prefill_counts_.assign((size_t)nkeys, 0);
    }
    if ((int)prefill_admit_done_.size() != W_.cfg.num_hidden_layers)
        prefill_admit_done_.assign((size_t)W_.cfg.num_hidden_layers, 0);
    prefill_admit_n_ = 0;
    ram_pin_layers_ = 0;
    if (const char* e = std::getenv("XXQ_RAM_PIN_LAYERS")) {
        int v = std::atoi(e);
        if (v < 0) v = 0;
        if (v > W_.cfg.num_hidden_layers) v = W_.cfg.num_hidden_layers;
        ram_pin_layers_ = v;
    }
    ram_map_.assign((size_t)nkeys, -1);
    ram_slot_mapidx_.assign((size_t)ram_slots_, -1);
    ram_prev_.assign((size_t)ram_slots_, -1);
    ram_next_.assign((size_t)ram_slots_, -1);
    ram_protected_.assign((size_t)ram_slots_, 0);
    ram_released_.clear();
    for (auto ev : ram_slot_ev_) if (ev) cudaEventDestroy(ev);
    ram_slot_ev_.assign((size_t)ram_slots_, nullptr);
    ram_head_ = ram_tail_ = -1;
    ram_free_.clear();
    ram_free_.reserve((size_t)ram_slots_);
    for (int s = ram_slots_ - 1; s >= 0; --s) ram_free_.push_back(s);
}

void GpuModel::select_prefill_admit(int layer) {
    const int L = W_.cfg.num_hidden_layers;
    const int E = W_.cfg.num_experts;
    if (layer < 0 || layer >= L) return;
    if (ram_slots_ <= 0 || prefill_admit_done_.size() < (size_t)L ||
        prefill_counts_.size() < (size_t)L * (size_t)E)
        return;
    if (prefill_admit_done_[(size_t)layer]) return;
    std::vector<std::pair<uint32_t, int>> cand;
    cand.reserve((size_t)E);
    for (int e = 0; e < E; ++e) {
        const uint32_t c = prefill_counts_[(size_t)(layer * E + e)];
        if (c > 0) cand.push_back({c, e});
    }
    if (cand.empty()) return;
    const int remaining_slots = ram_slots_ - prefill_admit_n_;
    const int rem_layers = std::max(1, L - layer);
    const int quota = remaining_slots > 0 ? remaining_slots / rem_layers : 0;
    if (quota > 0) {
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        const int take = std::min<int>((int)cand.size(), quota);
        for (int i = 0; i < take; ++i) {
            const int e = cand[(size_t)i].second;
            if (!prefill_admit_[(size_t)(layer * E + e)]) {
                prefill_admit_[(size_t)(layer * E + e)] = 1;
                prefill_admit_n_++;
            }
        }
    }
    prefill_admit_done_[(size_t)layer] = 1;
}

void GpuModel::fill_hot_ram_from_prefetch(int layer, bool do_select) {
    if (!prefill_ram_fill_ || layer < 0 || layer >= W_.cfg.num_hidden_layers) return;
    if (!ram_pinned_ || ram_slots_ <= 0 || prefill_admit_done_.size() <= (size_t)layer)
        return;
    if (do_select) select_prefill_admit(layer);
    if (!exp_prefetch_ready_buf_ || exp_prefetch_ready_layer_ != layer) return;
    const int E = W_.cfg.num_experts;
    const size_t rec = (size_t)exp_record_size_;
    const size_t base_key = (size_t)layer * (size_t)E;
    const uint8_t* base_buf = reinterpret_cast<const uint8_t*>(exp_prefetch_ready_buf_);
    for (int e = 0; e < E; ++e) {
        const size_t key = base_key + (size_t)e;
        if (key >= prefill_admit_.size() || !prefill_admit_[key]) continue;
        if (ram_map_[key] >= 0) continue;
        if (ram_free_.empty()) continue;
        const int rslot = ram_free_.back();
        ram_free_.pop_back();
        ram_slot_mapidx_[(size_t)rslot] = (int)key;
        ram_map_[key] = rslot;
        ram_protected_[(size_t)rslot] = 0;
        lru_push_front(rslot, ram_prev_, ram_next_, ram_head_, ram_tail_);
        std::memcpy(ram_slot_ptr(rslot), base_buf + (size_t)e * rec, rec);
    }
}

void GpuModel::sync_expert_copies() {
    if (aux_stream_ && expert_copies_pending_) {
        cuda_ok(cudaStreamSynchronize(aux_stream_), "sync expert copies");
        for (auto& b : pin_ring_busy_) b = 0;
    }
    expert_copies_pending_ = false;
}

void GpuModel::finish_expert_copies(int layer_idx) {
    if (!expert_copies_pending_) return;
    if (!aux_stream_ || expert_copy_ev_.empty()) { sync_expert_copies(); return; }
    cudaEvent_t ev = expert_copy_ev_[(size_t)(layer_idx % (int)expert_copy_ev_.size())];
    cuda_ok(cudaEventRecord(ev, aux_stream_), "record expert copy event");
    cuda_ok(cudaStreamWaitEvent(0, ev, 0), "stream wait expert copy");
    expert_copies_pending_ = false;
}

// Promote a decoded expert into VRAM while demoting the evicted VRAM victim into the RAM tier so
// the two tiers stay disjoint (no duplicate slots, no key lost between tiers). All record movement
// is queued on aux_stream_ without host staging copies or blocking event waits; RAM slots that
// serve as copy sources or destinations are protected until the next layer's route completes
// (finish_expert_copies orders the compute stream behind the aux copies).
uint8_t* GpuModel::promote_expert_demote(int layer, int expert) {
    const int E = W_.cfg.num_experts;
    const int midx = layer * E + expert;
    tick_freq();
    auto bump = [&](std::vector<uint32_t>& f) {
        const uint32_t old = f[(size_t)midx];
        if (old < UINT32_MAX - 8u) f[(size_t)midx] = old + 8u; else f[(size_t)midx] = UINT32_MAX;
    };
    bump(exp_freq_);
    if ((int)ram_freq_.size() > midx) bump(ram_freq_);
    const int eslot = (midx >= 0 && midx < (int)exp_map_.size()) ? exp_map_[(size_t)midx] : -1;
    if (eslot >= 0) {
        exp_hits_++;
        lru_touch(eslot, exp_prev_, exp_next_, exp_head_, exp_tail_);
        return exp_cache_dev_ + (size_t)eslot * (size_t)exp_record_size_;
    }
    exp_misses_++;
    if (in_prefill_ || ram_slots_ <= 0 || !ram_pinned_ || midx < 0 ||
        midx >= (int)ram_map_.size()) {
        return expert_slot_base(layer, expert);
    }
    auto tl0 = std::chrono::steady_clock::now();
    int slot = -1;
    int victim_key = -1;
    if (!exp_free_.empty()) {
        slot = exp_free_.back();
        exp_free_.pop_back();
        exp_loaded_++;
    } else {
        slot = lfu_evict_slot(exp_prev_, exp_next_, exp_head_, exp_tail_, exp_slot_mapidx_,
                              exp_freq_, layer, E);
        victim_key = exp_slot_mapidx_[(size_t)slot];
        if (victim_key >= 0) exp_map_[(size_t)victim_key] = -1;
    }
    exp_slot_mapidx_[(size_t)slot] = midx;
    exp_map_[(size_t)midx] = slot;
    lru_push_front(slot, exp_prev_, exp_next_, exp_head_, exp_tail_);
    const size_t rec = (size_t)exp_record_size_;
    uint8_t* base = exp_cache_dev_ + (size_t)slot * rec;

    // Locate the source record in pinned host memory (RAM cache copy or prefetched staging slot).
    const int k_rslot = ram_map_[(size_t)midx];
    const uint8_t* src = nullptr;
    int pin_ps = -1;
    uint8_t* pin_ptr = nullptr;
    bool release_k = false;
    if (k_rslot >= 0) {
        ram_hits_++;
        src = ram_slot_ptr(k_rslot);
        // Exclusive mode drops the RAM copy after the H2D source is queued (unless pinned).
        if (ram_exclusive_mode() && !ram_protected_[(size_t)k_rslot]) release_k = true;
    } else {
        ram_misses_++;
        for (int i = 0; i < exp_stage_count_; ++i) {
            if (exp_stage_meta_[i].layer == layer && exp_stage_meta_[i].expert == expert) {
                src = exp_stage_buf_ + (size_t)i * rec;
                exp_stage_meta_[i].layer = -1;
                break;
            }
        }
        if (!src) {
            // No prefetched copy available: load into a pinned ring slot whose prior copy has
            // finished (ring slots are event-tracked so at most kPinRingSlots copies in flight).
            pin_ps = pin_ring_next_;
            pin_ring_next_ = (pin_ring_next_ + 1) % kPinRingSlots;
            if (pin_ring_busy_[(size_t)pin_ps]) {
                cuda_ok(cudaEventSynchronize(pin_ring_ev_[(size_t)pin_ps]),
                        "wait pin ring slot");
                pin_ring_busy_[(size_t)pin_ps] = 0;
            }
            pin_ptr = pin_ring_ + (size_t)pin_ps * rec;
            load_expert_record(pin_ptr, layer, expert, using_odirect());
            src = pin_ptr;
        }
    }

    // Evicted victim: queue D2H into a spare RAM slot before overwriting the VRAM slot.
    if (victim_key >= 0) {
        const int v_rslot = (victim_key < (int)ram_map_.size()) ? ram_map_[(size_t)victim_key] : -1;
        if (v_rslot < 0) {
            int wslot = -1;
            if (!ram_free_.empty()) {
                wslot = ram_free_.back();
                ram_free_.pop_back();
            }
            for (int ri = (int)ram_released_.size() - 1; wslot < 0 && ri >= 0; --ri) {
                const int cand = ram_released_[(size_t)ri];
                cudaEvent_t ev = ram_slot_ev_[(size_t)cand];
                bool ready = (ev == nullptr);
                if (ev) {
                    cudaError_t q = cudaEventQuery(ev);
                    if (q == cudaSuccess) ready = true;
                    else if (q != cudaErrorNotReady) cuda_ok(q, "ram release event query");
                }
                if (ready) {
                    ram_released_.erase(ram_released_.begin() + ri);
                    wslot = cand;
                }
            }
            if (wslot < 0 && k_rslot >= 0 && ram_exclusive_mode() && release_k) {
                // Reuse K's RAM slot for the victim after the H2D of K from it has completed? Not
                // safe without staging; instead fall through to victim selection below.
            }
            if (wslot < 0) {
                int cand = ram_find_victim();
                if (cand >= 0 && (cand == k_rslot || ram_protected_[(size_t)cand])) {
                    // ram_find_victim normally skips protected slots; guard explicitly and scan.
                    cand = -1;
                    int cur = ram_tail_;
                    for (int n = 0; n < 64 && cur >= 0; ++n) {
                        if (cur != k_rslot && !ram_protected_[(size_t)cur] &&
                            ram_slot_mapidx_[(size_t)cur] >= 0) {
                            cand = cur;
                            break;
                        }
                        cur = ram_prev_[(size_t)cur];
                    }
                }
                if (cand >= 0) {
                    wslot = cand;
                    const int oldk = ram_slot_mapidx_[(size_t)wslot];
                    if (oldk >= 0) ram_map_[(size_t)oldk] = -1;
                    ram_slot_mapidx_[(size_t)wslot] = -1;
                    lru_unlink(wslot, ram_prev_, ram_next_, ram_head_, ram_tail_);
                }
            }
            if (wslot >= 0) {
                ram_slot_mapidx_[(size_t)wslot] = victim_key;
                ram_map_[(size_t)victim_key] = wslot;
                lru_push_front(wslot, ram_prev_, ram_next_, ram_head_, ram_tail_);
                // Keep the freshly written slot out of eviction/allocation until the D2H (and the
                // stream ordering wait at finish_expert_copies) has completed.
                ram_protected_[(size_t)wslot] = 2;
                zc_pin_slots_.push_back(wslot);
                cuda_ok(cudaMemcpyAsync(ram_slot_ptr(wslot), base, rec,
                                        cudaMemcpyDeviceToHost, aux_stream_),
                         "async demote victim to ram");
            }
            // If no RAM slot is free (e.g. all pinned), the victim is simply dropped.
        }
    }

    // Queue the new expert into the VRAM slot (ordered after the victim D2H on the same stream).
    if (exp_stage_pinned_ || k_rslot >= 0 || pin_ptr) {
        cuda_ok(cudaMemcpyAsync(base, src, rec, cudaMemcpyHostToDevice, aux_stream_),
                 "async promote expert h2d");
    } else {
        cuda_ok(cudaMemcpyAsync(base, src, rec, cudaMemcpyHostToDevice, aux_stream_),
                 "async promote expert h2d pageable");
    }
    if (pin_ps >= 0) {
        cuda_ok(cudaEventRecord(pin_ring_ev_[(size_t)pin_ps], aux_stream_),
                 "record promote pin ring event");
        pin_ring_busy_[(size_t)pin_ps] = 1;
    }
    if (release_k) {
        ram_release_after_copy(k_rslot, midx);
    } else if (k_rslot >= 0 && !ram_protected_[(size_t)k_rslot]) {
        // Non-exclusive mode keeps the RAM copy, but protect it from eviction while the aux H2D
        // may still be reading it; the protection clears at the next route wait.
        ram_protected_[(size_t)k_rslot] = 2;
        zc_pin_slots_.push_back(k_rslot);
    }
    expert_copies_pending_ = true;
    exp_load_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
    return base;
}

// Victim selection for the pinned RAM expert cache. A RAM entry whose key is already resident in
// VRAM is a duplicate and adds no unique coverage, so evict the coldest unprotected duplicate
// first even if it sits far from the LRU tail. Otherwise pick the lowest-frequency among the LRU
// tail sample (the classic scan-resistant choice).
int GpuModel::ram_find_victim() const {
    if (ram_tail_ < 0) return -1;
    int best_dup = -1;
    uint32_t best_dup_f = UINT32_MAX;
    for (int s = 0; s < ram_slots_; ++s) {
        if (ram_protected_[(size_t)s]) continue;
        const int k = ram_slot_mapidx_[(size_t)s];
        if (k < 0) continue;
        if (exp_map_[(size_t)k] < 0) continue;
        const uint32_t f = ram_freq_[(size_t)k];
        if (best_dup < 0 || f < best_dup_f || (f == best_dup_f && s < best_dup)) {
            best_dup = s; best_dup_f = f;
        }
    }
    if (best_dup >= 0) return best_dup;
    constexpr int kSample = 48;
    int best = -1;
    uint32_t best_f = UINT32_MAX;
    int cur = ram_tail_;
    for (int n = 0; n < kSample && cur >= 0; ++n) {
        if (!ram_protected_[(size_t)cur]) {
            const int k = ram_slot_mapidx_[(size_t)cur];
            if (k >= 0) {
                const uint32_t f = ram_freq_[(size_t)k];
                if (best < 0 || f < best_f) { best = cur; best_f = f; }
            }
        }
        cur = ram_prev_[(size_t)cur];
    }
    return best >= 0 ? best : ram_tail_;
}

// Frequency of the slot the LFU policy would evict next (no mutation), for TinyLFU admission.
uint32_t GpuModel::peek_vram_victim_freq(int protect_layer) const {
    const int E = W_.cfg.num_experts;
    const bool evict_lru = std::getenv("XXQ_EVICT_LRU") != nullptr;
    const int kSample = evict_lru ? 1 : 32;
    uint32_t bestf = UINT32_MAX;
    int best = -1;
    int cur = exp_tail_;
    int seen = 0;
    while (cur >= 0 && seen < kSample) {
        const int k = exp_slot_mapidx_[(size_t)cur];
        const bool eligible =
            !(k >= 0 && E > 0 && protect_layer >= 0 && k / E == protect_layer);
        if (eligible) {
            const uint32_t f = (k >= 0) ? exp_freq_[(size_t)k] : UINT32_MAX;
            if (best < 0 || f < bestf) { bestf = f; best = cur; }
            ++seen;
        }
        cur = exp_prev_[(size_t)cur];
    }
    return best >= 0 ? bestf : 0;
}

float GpuModel::peek_vram_victim_score(int protect_layer) const {
    if (!forecaster_.ready()) return -1.0f;
    const int E = W_.cfg.num_experts;
    float bests = 1e30f;
    bool found = false;
    int cur = exp_tail_;
    while (cur >= 0) {
        const int k = exp_slot_mapidx_[(size_t)cur];
        const bool eligible =
            !(k >= 0 && E > 0 && protect_layer >= 0 && k / E == protect_layer);
        if (eligible) {
            const float s = (k >= 0) ? forecaster_.score(k) : -1e30f;
            if (!found || s < bests) { bests = s; found = true; }
        }
        cur = exp_prev_[(size_t)cur];
    }
    return found ? bests : 0.0f;
}

void GpuModel::wait_pending_forecast_swaps() {
    if (!fc_swap_pending_) return;
    if (aux_stream_ && fc_swap_ev_) {
        cuda_ok(cudaStreamWaitEvent(0, fc_swap_ev_, 0), "wait fc swap event");
        cuda_ok(cudaEventSynchronize(fc_swap_ev_), "sync fc swap host");
    } else {
        sync_expert_copies();
    }
    for (int s : fc_pin_slots_) ram_protected_[(size_t)s] &= (uint8_t)~4u;
    fc_pin_slots_.clear();
    fc_swap_pending_ = false;
    expert_copies_pending_ = false;
}

void GpuModel::forecast_swap_step() {
    if (fc_swap_budget_ <= 0 || !forecaster_.ready() || in_prefill_ ||
        ram_slots_ <= 0 || !ram_pinned_ || !exp_free_.empty() || !aux_stream_) {
        return;
    }
    const float* sc = forecaster_.scores_ptr();
    if (!sc) return;
    const int nkeys = W_.cfg.num_hidden_layers * W_.cfg.num_experts;
    std::vector<std::pair<float, int>> cands, victs;
    cands.reserve((size_t)ram_slots_);
    victs.reserve((size_t)exp_slots_);
    for (int s = 0; s < ram_slots_; ++s) {
        if (ram_protected_[(size_t)s]) continue;
        const int k = ram_slot_mapidx_[(size_t)s];
        if (k >= 0 && k < nkeys && exp_map_[(size_t)k] < 0) cands.push_back({sc[k], k});
    }
    for (int s = 0; s < exp_slots_; ++s) {
        const int k = exp_slot_mapidx_[(size_t)s];
        if (k >= 0 && k < nkeys) victs.push_back({sc[k], k});
    }
    const int lim = std::min({fc_swap_budget_, (int)cands.size(), (int)victs.size()});
    if (lim <= 0) return;
    std::partial_sort(cands.begin(), cands.begin() + lim, cands.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    std::partial_sort(victs.begin(), victs.begin() + lim, victs.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
    const size_t rec = (size_t)exp_record_size_;
    int swapped = 0;
    for (int i = 0; i < lim; ++i) {
        if (cands[(size_t)i].first - victs[(size_t)i].first <= fc_swap_theta_) break;
        const int ck = cands[(size_t)i].second;
        const int vk = victs[(size_t)i].second;
        const int k_rslot = ram_map_[(size_t)ck];
        const int v_slot = exp_map_[(size_t)vk];
        if (k_rslot < 0 || v_slot < 0 || ram_protected_[(size_t)k_rslot]) continue;
        int wslot = -1;
        if (!ram_free_.empty()) {
            wslot = ram_free_.back();
            ram_free_.pop_back();
        } else if (ram_map_[(size_t)vk] < 0) {
            int cand = ram_find_victim();
            if (cand >= 0 && cand != k_rslot && !ram_protected_[(size_t)cand]) {
                wslot = cand;
                const int oldk = ram_slot_mapidx_[(size_t)wslot];
                if (oldk >= 0) ram_map_[(size_t)oldk] = -1;
                ram_slot_mapidx_[(size_t)wslot] = -1;
                lru_unlink(wslot, ram_prev_, ram_next_, ram_head_, ram_tail_);
            } else {
                continue;
            }
        }
        uint8_t* vbase = exp_cache_dev_ + (size_t)v_slot * rec;
        if (wslot >= 0) {
            ram_slot_mapidx_[(size_t)wslot] = vk;
            ram_map_[(size_t)vk] = wslot;
            lru_push_front(wslot, ram_prev_, ram_next_, ram_head_, ram_tail_);
            ram_protected_[(size_t)wslot] |= 4u;
            fc_pin_slots_.push_back(wslot);
            cuda_ok(cudaMemcpyAsync(ram_slot_ptr(wslot), vbase, rec,
                                    cudaMemcpyDeviceToHost, aux_stream_), "fc swap d2h");
        }
        exp_map_[(size_t)vk] = -1;
        exp_slot_mapidx_[(size_t)v_slot] = ck;
        exp_map_[(size_t)ck] = v_slot;
        lru_touch(v_slot, exp_prev_, exp_next_, exp_head_, exp_tail_);
        ram_protected_[(size_t)k_rslot] |= 4u;
        fc_pin_slots_.push_back(k_rslot);
        cuda_ok(cudaMemcpyAsync(vbase, ram_slot_ptr(k_rslot), rec,
                                cudaMemcpyHostToDevice, aux_stream_), "fc swap h2d");
        swapped++;
    }
    if (swapped > 0) {
        cuda_ok(cudaEventRecord(fc_swap_ev_, aux_stream_), "record fc swap event");
        fc_swap_pending_ = true;
        expert_copies_pending_ = true;
    }
}

// Decode-only expert resolution for zero-copy host access: returns a device-accessible pointer to
// the expert record, either from the VRAM cache or directly from the pinned RAM cache, without
// copying misses into VRAM. The caller runs one grouped kernel over all K experts.
int GpuModel::acquire_ram_slot(int layer, int expert, bool want_pin) {
    const int E = W_.cfg.num_experts;
    const int midx = layer * E + expert;
    if (ram_slots_ <= 0 || midx < 0 || midx >= (int)ram_map_.size()) return -1;
    int rslot = -1;
    if (!ram_free_.empty()) {
        rslot = ram_free_.back();
        ram_free_.pop_back();
    }
    if (rslot < 0) {
        for (int ri = (int)ram_released_.size() - 1; ri >= 0; --ri) {
            const int cand = ram_released_[(size_t)ri];
            cudaEvent_t ev = ram_slot_ev_[(size_t)cand];
            bool ready = (ev == nullptr);
            if (ev) {
                cudaError_t q = cudaEventQuery(ev);
                if (q == cudaSuccess) ready = true;
                else if (q != cudaErrorNotReady) cuda_ok(q, "ram release event query");
            }
            if (ready) {
                ram_released_.erase(ram_released_.begin() + ri);
                rslot = cand;
                break;
            }
        }
    }
    if (rslot < 0 && !ram_released_.empty()) {
        const int cand = ram_released_.back();
        cudaEvent_t ev = ram_slot_ev_[(size_t)cand];
        if (ev) cuda_ok(cudaEventSynchronize(ev), "wait ram release event");
        ram_released_.pop_back();
        rslot = cand;
    }
    if (rslot < 0) {
        rslot = ram_find_victim();
        if (rslot < 0 || rslot >= ram_slots_ || ram_protected_[(size_t)rslot])
            return -1;
        lru_unlink(rslot, ram_prev_, ram_next_, ram_head_, ram_tail_);
        const int old = ram_slot_mapidx_[(size_t)rslot];
        if (old >= 0) ram_map_[(size_t)old] = -1;
    }
    ram_protected_[(size_t)rslot] = want_pin ? 1u : 0u;
    ram_slot_mapidx_[(size_t)rslot] = midx;
    ram_map_[(size_t)midx] = rslot;
    if (!want_pin) lru_push_front(rslot, ram_prev_, ram_next_, ram_head_, ram_tail_);
    return rslot;
}

uint8_t* GpuModel::decode_expert_ptr(int layer, int expert) {
    const int E = W_.cfg.num_experts;
    const int midx = layer * E + expert;
    tick_freq();
    auto bump = [&](std::vector<uint32_t>& f) {
        const uint32_t old = f[(size_t)midx];
        if (old < UINT32_MAX - 8u) f[(size_t)midx] = old + 8u; else f[(size_t)midx] = UINT32_MAX;
    };
    bump(exp_freq_);
    if ((int)ram_freq_.size() > midx) bump(ram_freq_);
    const int slot = (midx >= 0 && midx < (int)exp_map_.size()) ? exp_map_[(size_t)midx] : -1;
    if (slot >= 0) {
        exp_hits_++;
        lru_touch(slot, exp_prev_, exp_next_, exp_head_, exp_tail_);
        return exp_cache_dev_ + (size_t)slot * (size_t)exp_record_size_;
    }
    exp_misses_++;
    if (ram_slots_ <= 0 || !ram_pinned_ || midx < 0 || midx >= (int)ram_map_.size())
        return expert_slot_base(layer, expert);
    int rslot = ram_map_[(size_t)midx];
    if (rslot >= 0) {
        ram_hits_++;
        if (!ram_protected_[(size_t)rslot])
            lru_touch(rslot, ram_prev_, ram_next_, ram_head_, ram_tail_);
        if (!(ram_protected_[(size_t)rslot] & 2)) {
            ram_protected_[(size_t)rslot] |= 2;
            zc_pin_slots_.push_back(rslot);
        }
        return ram_slot_ptr(rslot);
    }
    ram_misses_++;
    auto tl0 = std::chrono::steady_clock::now();
    const bool want_pin = (layer < ram_pin_layers_);
    rslot = acquire_ram_slot(layer, expert, want_pin);
    if (rslot < 0)
        throw std::runtime_error("ram cache eviction failed (no eligible slot)");
    uint8_t* rbuf = ram_slot_ptr(rslot);
    load_expert_record(rbuf, layer, expert, using_odirect());
    if (!using_odirect() && !keep_decode_page_cache()) {
        const ExpertBlock& blk = W_.source.expert_block(layer, expert);
        (void)::posix_fadvise(W_.source.file_fd(blk.file), (off_t)blk.offset,
                              (off_t)blk.bytes, POSIX_FADV_DONTNEED);
    }
    if (!(ram_protected_[(size_t)rslot] & 2)) {
        ram_protected_[(size_t)rslot] |= 2;
        zc_pin_slots_.push_back(rslot);
    }
    exp_load_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
    return rbuf;
}

uint8_t* GpuModel::expert_slot_base(int layer, int expert) {
    const int E = W_.cfg.num_experts;
    const int midx = layer * E + expert;
    int slot = (midx >= 0 && midx < (int)exp_map_.size()) ? exp_map_[(size_t)midx] : -1;
    tick_freq();
    const uint32_t fw = in_prefill_ ? 1u : 8u;
    auto bump = [&](std::vector<uint32_t>& f) {
        const uint32_t old = f[(size_t)midx];
        if (old < UINT32_MAX - fw) f[(size_t)midx] = old + fw; else f[(size_t)midx] = UINT32_MAX;
    };
    bump(exp_freq_);
    if ((int)ram_freq_.size() > midx) bump(ram_freq_);
    if (slot >= 0) {
        exp_hits_++;
        lru_touch(slot, exp_prev_, exp_next_, exp_head_, exp_tail_);
        return exp_cache_dev_ + (size_t)slot * exp_record_size_;
    }
    exp_misses_++;
    if (!exp_free_.empty()) {
        slot = exp_free_.back();
        exp_free_.pop_back();
        exp_loaded_++;
    } else {
        slot = lfu_evict_slot(exp_prev_, exp_next_, exp_head_, exp_tail_, exp_slot_mapidx_,
                              exp_freq_, layer, E);
        const int old = exp_slot_mapidx_[(size_t)slot];
        if (old >= 0) exp_map_[(size_t)old] = -1;
    }
    exp_slot_mapidx_[(size_t)slot] = midx;
    exp_map_[(size_t)midx] = slot;
    lru_push_front(slot, exp_prev_, exp_next_, exp_head_, exp_tail_);

    auto tl0 = std::chrono::steady_clock::now();
    const ExpertBlock& blk = W_.source.expert_block(layer, expert);
    const size_t rec = (size_t)exp_record_size_;
    uint8_t* base = exp_cache_dev_ + (size_t)slot * rec;
    const bool use_direct = using_odirect();
    const uint8_t* src = nullptr;
    int ram_hit_rslot = -1;
    const bool want_ram = !in_prefill_ ||
                          (prefill_ram_fill_ && midx < (int)prefill_admit_.size() &&
                           prefill_admit_[(size_t)midx] != 0);
    if (ram_slots_ > 0) {
        int rslot = ram_map_[(size_t)midx];
        if (rslot >= 0) {
            ram_hits_++;
            if (!ram_protected_[(size_t)rslot])
                lru_touch(rslot, ram_prev_, ram_next_, ram_head_, ram_tail_);
            src = ram_slot_ptr(rslot);
            ram_hit_rslot = rslot;
        } else if (want_ram) {
            ram_misses_++;
            const bool want_pin = (layer < ram_pin_layers_);
            rslot = -1;
            if (!ram_free_.empty()) {
                rslot = ram_free_.back();
                ram_free_.pop_back();
            }
            if (rslot < 0) {
                for (int ri = (int)ram_released_.size() - 1; ri >= 0; --ri) {
                    const int cand = ram_released_[(size_t)ri];
                    cudaEvent_t ev = ram_slot_ev_[(size_t)cand];
                    bool ready = (ev == nullptr);
                    if (ev) {
                        cudaError_t q = cudaEventQuery(ev);
                        if (q == cudaSuccess) ready = true;
                        else if (q != cudaErrorNotReady) cuda_ok(q, "ram release event query");
                    }
                    if (ready) {
                        ram_released_.erase(ram_released_.begin() + ri);
                        rslot = cand;
                        break;
                    }
                }
            }
            if (rslot < 0 && !ram_released_.empty()) {
                const int cand = ram_released_.back();
                cudaEvent_t ev = ram_slot_ev_[(size_t)cand];
                if (ev) cuda_ok(cudaEventSynchronize(ev), "wait ram release event");
                ram_released_.pop_back();
                rslot = cand;
            }
            bool bypass = false;
            if (rslot < 0) {
                const int best = ram_find_victim();
                const int best_key = (best >= 0) ? ram_slot_mapidx_[(size_t)best] : -1;
                const bool best_dup = (best_key >= 0 && exp_map_[(size_t)best_key] >= 0);
                const uint32_t best_f = (best_key >= 0) ? ram_freq_[(size_t)best_key] : UINT32_MAX;
                // Frequency admission: optionally bypass cold misses to the OS page cache.
                static const bool no_bypass = std::getenv("XXQ_RAM_NO_BYPASS") != nullptr;
                if (!no_bypass && !in_prefill_ && !want_pin && !best_dup &&
                    ram_freq_[(size_t)midx] < best_f) {
                    bypass = true;
                } else {
                    rslot = best;
                    if (rslot < 0 || rslot >= ram_slots_) {
                        rslot = -1;
                        bypass = true;
                    } else {
                        lru_unlink(rslot, ram_prev_, ram_next_, ram_head_, ram_tail_);
                        const int old = ram_slot_mapidx_[(size_t)rslot];
                        if (old >= 0) ram_map_[(size_t)old] = -1;
                    }
                }
            }
            if (!bypass) {
                ram_protected_[(size_t)rslot] = 0;
                ram_slot_mapidx_[(size_t)rslot] = midx;
                ram_map_[(size_t)midx] = rslot;
                if (want_pin) {
                    ram_protected_[(size_t)rslot] = 1;
                } else {
                    lru_push_front(rslot, ram_prev_, ram_next_, ram_head_, ram_tail_);
                }
                uint8_t* rbuf = ram_slot_ptr(rslot);
                if (exp_prefetch_ready_buf_ && exp_prefetch_ready_layer_ == layer) {
                    std::memcpy(rbuf, exp_prefetch_ready_buf_ + (size_t)expert * rec, rec);
                } else {
                    load_expert_record(rbuf, layer, expert, use_direct);
                }
                src = rbuf;
                if (!in_prefill_ && !use_direct && !keep_decode_page_cache()) {
                    (void)::posix_fadvise(W_.source.file_fd(blk.file), (off_t)blk.offset,
                                          (off_t)blk.bytes, POSIX_FADV_DONTNEED);
                }
            }
        } else {
            ram_misses_++;
        }
    }
    bool prefetch_src = false;
    if (!src && exp_prefetch_ready_buf_ && exp_prefetch_ready_layer_ == layer) {
        src = exp_prefetch_ready_buf_ + (size_t)expert * rec;
        prefetch_src = true;
    }
    const bool release_promoted = ram_exclusive_mode() && ram_hit_rslot >= 0 &&
                                  !ram_protected_[(size_t)ram_hit_rslot] && !in_prefill_;
    if (src && (ram_pinned_ || (prefetch_src && exp_prefetch_pinned_))) {
        // Source is pinned host memory: direct async DMA with no staging copy.
        cuda_ok(cudaMemcpyAsync(base, src, rec, cudaMemcpyHostToDevice, aux_stream_),
                 "copy expert record async");
        if (release_promoted) ram_release_after_copy(ram_hit_rslot, midx);
    } else {
        const int ps = pin_ring_next_;
        pin_ring_next_ = (pin_ring_next_ + 1) % kPinRingSlots;
        if (pin_ring_busy_[(size_t)ps]) {
            cuda_ok(cudaEventSynchronize(pin_ring_ev_[(size_t)ps]), "wait pin ring slot");
            pin_ring_busy_[(size_t)ps] = 0;
        }
        uint8_t* pin = pin_ring_ + (size_t)ps * rec;
        if (src) std::memcpy(pin, src, rec);
        else load_expert_record(pin, layer, expert, use_direct);
        if (release_promoted) ram_release_after_copy(ram_hit_rslot, midx);
        cuda_ok(cudaMemcpyAsync(base, pin, rec, cudaMemcpyHostToDevice, aux_stream_),
                 "copy expert record async");
        cuda_ok(cudaEventRecord(pin_ring_ev_[(size_t)ps], aux_stream_), "record pin ring event");
        pin_ring_busy_[(size_t)ps] = 1;
    }
    expert_copies_pending_ = true;
    exp_load_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
    return base;
}

void GpuModel::drop_page_cache_for_ram_keys() {
    const int E = W_.cfg.num_experts;
    if (ram_slots_ <= 0) return;
    for (int key = 0; key < (int)ram_map_.size(); ++key) {
        const bool hot = ram_map_[(size_t)key] >= 0 || exp_map_[(size_t)key] >= 0;
        if (!hot) continue;
        const ExpertBlock& blk = W_.source.expert_block(key / E, key % E);
        (void)::posix_fadvise(W_.source.file_fd(blk.file), (off_t)blk.offset,
                              (off_t)blk.bytes, POSIX_FADV_DONTNEED);
    }
}

void GpuModel::gemv_exl3_ptrs(const uint16_t* tr, const uint16_t* suh, const uint16_t* svh, int kt,
                              int nt, int words16, const float* x, float* y, int round_half_out) {
    int n_in = kt * 16, n_out = nt * 16;
    cuda::exl3_gemv(tr, suh, svh, kt, nt, words16, x, n_in, y, n_out, 1, exl3_ws_, 0);
    if (round_half_out) cuda::round_half_f32(y, y, n_out);
}

void GpuModel::gemv_exl3_dense(const Exl3Ref& r, const std::string& section, const float* x, float* y,
                               int round_half_out) {
    if (!r.valid) throw std::runtime_error("invalid EXL3 ref");
    gemv_exl3_ptrs(exl3_ptr(section, r.trellis_off), exl3_ptr(section, r.suh_off),
                   exl3_ptr(section, r.svh_off), r.kt, r.nt, r.words16, x, y, round_half_out);
}

void GpuModel::ple_prefetch_async(int64_t token) {
    const ModelConfig& cfg = W_.cfg;
    if (!W_.has_ple) return;
    int64_t hist[3] = {ple_ids_[0], ple_ids_[1], token};
    std::vector<int64_t> uids;
    ngram::compute_uids(hist, cfg.ngram_size, cfg.heads_per_ngram,
                        W_.ple.aux.layer_multipliers.data(), W_.ple.aux.head_offsets.data(),
                        W_.ple.aux.head_vocab_sizes.data(), cfg.eos_token_id, uids);
    for (int h = 0; h < 16 && h < (int)uids.size(); ++h) {
        const int64_t uid = uids[(size_t)h];
        const uint64_t shard = (uint64_t)uid / W_.source.ple_rows_per_shard;
        const uint64_t row = (uint64_t)uid % W_.source.ple_rows_per_shard;
        const uint64_t off = W_.source.ple_row_offset((int)shard, row);
        const uint64_t page = off & ~(uint64_t)4095;
        (void)::posix_fadvise(W_.source.file_fd(W_.source.ple_file), (off_t)page, 4096,
                              POSIX_FADV_WILLNEED);
    }
}

void GpuModel::prefetch_ple_pages(const int64_t* toks, int n, int64_t id0, int64_t id1) {
    if (!W_.has_ple) return;
    const ModelConfig& cfg = W_.cfg;
    const int fd = W_.source.file_fd(W_.source.ple_file);
    std::vector<int64_t> uids;
    int64_t p0 = id0, p1 = id1;
    for (int t = 0; t < n; ++t) {
        const int64_t tok = toks[t];
        int64_t hist[3] = {p0, p1, tok};
        ngram::compute_uids(hist, cfg.ngram_size, cfg.heads_per_ngram,
                            W_.ple.aux.layer_multipliers.data(), W_.ple.aux.head_offsets.data(),
                            W_.ple.aux.head_vocab_sizes.data(), cfg.eos_token_id, uids);
        for (int h = 0; h < 16 && h < (int)uids.size(); ++h) {
            const int64_t uid = uids[(size_t)h];
            const uint64_t shard = (uint64_t)uid / W_.source.ple_rows_per_shard;
            const uint64_t row = (uint64_t)uid % W_.source.ple_rows_per_shard;
            const uint64_t off = W_.source.ple_row_offset((int)shard, row);
            const uint64_t page = off & ~(uint64_t)4095;
            (void)::posix_fadvise(fd, (off_t)page, 4096, POSIX_FADV_WILLNEED);
        }
        p0 = p1;
        p1 = tok;
    }
}

void GpuModel::ple_prepare_emb(int64_t token, float* emb_dev) {
    const ModelConfig& cfg = W_.cfg;
    const int head_dim = 128;
    const int num_heads = 16;
    const int ple_dim = cfg.ple_embed_dim;
    if (W_.source.ple_row_bytes != 66) throw std::runtime_error("PLE row bytes changed");
    int64_t hist[3] = {ple_ids_[0], ple_ids_[1], token};
    std::vector<int64_t> uids;
    ngram::compute_uids(hist, cfg.ngram_size, cfg.heads_per_ngram,
                        W_.ple.aux.layer_multipliers.data(), W_.ple.aux.head_offsets.data(),
                        W_.ple.aux.head_vocab_sizes.data(), cfg.eos_token_id, uids);
    std::vector<uint16_t> words(W_.source.ple_row_bytes / 2);
    std::vector<float> emb((size_t)ple_dim);
    std::vector<uint16_t> row_bits;
    for (int h = 0; h < num_heads; ++h) {
        int64_t uid = uids[h];
        uint64_t shard = (uint64_t)uid / W_.source.ple_rows_per_shard;
        uint64_t row = (uint64_t)uid % W_.source.ple_rows_per_shard;
        W_.source.read_at(W_.source.ple_file, words.data(), words.size() * 2,
                          W_.source.ple_row_offset((int)shard, row));
        ngram::decode_row(words.data(), W_.ple.aux.head_bias.data() + (size_t)h * head_dim, head_dim, 4,
                          row_bits);
        for (int d = 0; d < head_dim; ++d) emb[(size_t)h * head_dim + d] = f16_to_f32(row_bits[d]);
    }
    ple_ids_[0] = ple_ids_[1];
    ple_ids_[1] = token;
    cuda_ok(cudaMemcpy(emb_dev, emb.data(), emb.size() * sizeof(float), cudaMemcpyHostToDevice),
             "copy ple emb");
}

void GpuModel::hc_mix_gpu(const HCWeights& hc, const float* streams, bool combine, float* post_dev,
                          float* mixed_dev) {
    const int hc_dim = H_ * D_;
    float* normed = alloc_f32(hc_dim);
    const uint16_t* norm_w = tensor_dev_u16(hc.hc_norm);
    cuda::rms_norm(streams, norm_w, is_bf16(hc.hc_norm), normed, H_, D_, H_, 1.0f,
                   (float)W_.cfg.rms_norm_eps, 1, false);
    int rank = (int)hc.down.shape[0];
    if ((int)hc.down.shape[1] != hc_dim) throw std::runtime_error("hc down shape");
    float* dm = alloc_f32(rank);
    if (combine && !hc.inject.valid) throw std::runtime_error("hc inject missing");
    cuda::hc_down_inject_decode(tensor_dev_u16(hc.down), is_bf16(hc.down),
                                combine ? tensor_dev_u16(hc.inject) : nullptr,
                                combine ? is_bf16(hc.inject) : false,
                                normed, dm, post_dev, rank, H_, hc_dim);
    if (H_ == 4 && (rank & 7) == 0 && rank <= 1024) {
        cuda::hc_up_mixed_decode(tensor_dev_u16(hc.up), is_bf16(hc.up),
                                 dm, normed, mixed_dev, rank, H_, D_);
    } else {
        float* g = alloc_f32(hc_dim);
        cuda::matvec_raw_fast(tensor_dev_u16(hc.up), is_bf16(hc.up), dm, g, hc_dim, rank);
        cuda::hc_mixed(normed, g, mixed_dev, H_, D_);
    }
}

void GpuModel::gdn_layer_gpu(const LayerWeights& lw, LayerStateDev& ls, const float* x_half, float* out) {
    const ModelConfig& cfg = W_.cfg;
    const int nk = cfg.linear_num_key_heads, nv = cfg.linear_num_value_heads;
    const int kd = cfg.linear_key_head_dim, vd = cfg.linear_value_head_dim;
    const int channels = 2 * nk * kd + nv * vd;
    const int zn = nv * vd;
    float* qkv = alloc_f32(channels);
    gemv_exl3_dense(lw.gdn.in_qkv, "dense", x_half, qkv, 0);
    float* z = alloc_f32(zn);
    gemv_exl3_dense(lw.gdn.in_z, "dense", x_half, z, 0);
    float* beta = alloc_f32(nv);
    float* gv = alloc_f32(nv);
    cuda::gdn_ba_fused(tensor_dev_u16(lw.gdn.in_b), tensor_dev_u16(lw.gdn.in_a),
                       is_bf16(lw.gdn.in_b), tensor_dev_u16(lw.gdn.dt_bias),
                       tensor_dev_u16(lw.gdn.a_log), x_half, beta, gv, nv, D_);
    float* conv_out = alloc_f32(channels);
    cuda::gdn_conv_step(qkv, tensor_dev_u16(lw.gdn.conv1d), ls.conv, conv_out, channels,
                        cfg.linear_conv_kernel_dim);
    float* core = alloc_f32(zn);
    cuda::gdn_recurrence(conv_out, gv, beta, ls.gdn, core, nk, nv, kd, vd);
    float* norm_half = alloc_f32(zn);
    cuda::gated_rms_norm_sigmoid(core, tensor_dev_u16(lw.gdn.norm), z, norm_half, nv, vd,
                                 (float)cfg.rms_norm_eps);
    gemv_exl3_dense(lw.gdn.out_proj, "dense", norm_half, out, 0);
}

void GpuModel::gather_qsa_kv_to_device(int slot, const int32_t* tokens, int n_tokens) {
    if (n_tokens > gather_cap_tokens_) throw std::runtime_error("QSA gather capacity exceeded");
    kv_.gather(slot, tokens, n_tokens, gather_k_pin_, gather_v_pin_);
    const size_t bytes = (size_t)n_tokens * (size_t)kv_dim_ * sizeof(uint16_t);
    cuda_ok(cudaMemcpyAsync(gather_k_dev_, gather_k_pin_, bytes, cudaMemcpyHostToDevice, 0),
             "qsa gather k h2d");
    cuda_ok(cudaMemcpyAsync(gather_v_dev_, gather_v_pin_, bytes, cudaMemcpyHostToDevice, 0),
             "qsa gather v h2d");
}

void GpuModel::gather_qsa_q8_kv_to_device(int slot, const int32_t* tokens, int n_tokens) {
    if (n_tokens > gather_cap_tokens_) throw std::runtime_error("QSA q8 gather capacity exceeded");
    kv_.gather_q8(slot, tokens, n_tokens, gather_kq_pin_, gather_vq_pin_, gather_ks_pin_,
                  gather_vs_pin_);
    const size_t dbytes = (size_t)n_tokens * (size_t)kv_dim_;
    const size_t sbytes = (size_t)n_tokens * (size_t)kv_scale_count_ * sizeof(uint16_t);
    cuda_ok(cudaMemcpyAsync(gather_kq_dev_, gather_kq_pin_, dbytes, cudaMemcpyHostToDevice, 0),
             "qsa gather kq h2d");
    cuda_ok(cudaMemcpyAsync(gather_vq_dev_, gather_vq_pin_, dbytes, cudaMemcpyHostToDevice, 0),
             "qsa gather vq h2d");
    cuda_ok(cudaMemcpyAsync(gather_ks_dev_, gather_ks_pin_, sbytes, cudaMemcpyHostToDevice, 0),
             "qsa gather ks h2d");
    cuda_ok(cudaMemcpyAsync(gather_vs_dev_, gather_vs_pin_, sbytes, cudaMemcpyHostToDevice, 0),
             "qsa gather vs h2d");
}

void GpuModel::flush_kv_disk() {
    bool any = (kv_deferred_pos_ >= 0);
    for (int64_t b : pooled_pending_block_)
        if (b >= 0) any = true;
    if (!any) return;
    cuda_ok(cudaStreamSynchronize(0), "kv flush sync");
    if (kv_deferred_pos_ >= 0) {
        if (kv_q8_) {
            for (int s = 0; s < n_qsa_; ++s) {
                const int8_t* kp8 = reinterpret_cast<const int8_t*>(kv_tmp_pin_[s]);
                kv_.append_token_q8(s, kv_deferred_pos_, kp8, kp8 + kv_dim_,
                                    kv_tmp_scale_pin_[s],
                                    kv_tmp_scale_pin_[s] + kv_scale_count_);
            }
        } else {
            for (int s = 0; s < n_qsa_; ++s)
                kv_.append_token(s, kv_deferred_pos_, kv_tmp_pin_[s], kv_tmp_pin_[s] + kv_dim_);
        }
        kv_deferred_pos_ = -1;
    }
    for (int s = 0; s < n_qsa_; ++s) {
        if (pooled_pending_block_[s] >= 0) {
            kv_.write_pooled(s, pooled_pending_block_[s], pooled_tmp_pin_[s]);
            pooled_pending_block_[s] = -1;
        }
    }
}

void GpuModel::qsa_layer_gpu(const LayerWeights& lw, LayerStateDev& ls, const float* x_half,
                             int64_t pos, float* out) {
    const ModelConfig& cfg = W_.cfg;
    const int qh = cfg.num_attention_heads, kvh = cfg.num_key_value_heads, hd = cfg.head_dim;
    const int qdim = qh * hd, kvdim = kvh * hd;
    const int ih = cfg.indexer_n_heads, id = cfg.indexer_head_dim;
    const int cr = cfg.indexer_compress_ratio;
    const float eps = (float)cfg.rms_norm_eps;
    const int layer_idx = (int)(&ls - state_dev_.data());
    const int slot = qsa_slot_.at(layer_idx);
    const char* sec = lw.is_mtp ? "mtp" : "dense";
    const bool use_gpu_kv = ((pos + 1) <= gpu_kv_cap_ &&
                             (kv_q8_ ? state_dev_[layer_idx].kq_cache != nullptr
                                     : state_dev_[layer_idx].k_cache != nullptr));
    const bool dprof = (std::getenv("XXQ_QSA_DECODE_PROFILE") != nullptr);
    auto dnow = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double dt0 = dprof ? dnow() : 0.0, dt_idx = 0, dt_qkv = 0, dt_sel = 0, dt_gather = 0, dt_attn = 0, dt_out = 0;
    uint64_t kv_m0 = kv_.cache_misses(), kv_r0 = kv_.file_reads();
    if (dprof) cudaStreamSynchronize(0);

    // --- indexer planes ----------------------------------------------------------------
    float* qk = alloc_f32((ih + 1) * id);
    gemv_exl3_dense(lw.qsa.index_qk, sec, x_half, qk, 1);
    // raw_k = last 128 columns of the half-rounded index_qk projection; current block slot
    cuda::store_half_bits(qk + (size_t)ih * id, ls.raw_block + (size_t)(pos % cr) * id, id);
    float* qln = alloc_f32((size_t)ih * id);
    cuda::rms_norm(qk, tensor_dev_u16(lw.qsa.q_layernorm), is_bf16(lw.qsa.q_layernorm), qln, ih, id,
                   1, 1.0f, eps, 0, true);
    float* qidx = alloc_f32((size_t)ih * id);
    cuda::rope_apply(qln, qidx, ih, id, cfg.rotary_dim, pos, inv_freq_dev_, mrope_ptr());
    if ((pos + 1) % cr == 0) {
        int64_t block_idx = pos / cr;
        if ((uint64_t)block_idx >= pooled_blocks_cap_)
            throw std::runtime_error("QSA pooled capacity exceeded (increase max_context_tokens)");
        float* mean = alloc_f32(id);
        cuda::pool_mean4(ls.raw_block, mean, id);
        float* pnorm = alloc_f32(id);
        cuda::rms_norm(mean, tensor_dev_u16(lw.qsa.k_layernorm), is_bf16(lw.qsa.k_layernorm), pnorm, 1,
                       id, 1, 1.0f, eps, 0, true);
        float* prope = alloc_f32(id);
        cuda::rope_apply(pnorm, prope, 1, id, cfg.rotary_dim, pos + 1 - cr, inv_freq_dev_, mrope_ptr());
        cuda::store_half_bits(prope, ls.pooled + (size_t)block_idx * id, id);
    }
    if (dprof) { cudaStreamSynchronize(0); double t = dnow(); dt_idx = t - dt0; dt0 = t; }

    // --- main projections --------------------------------------------------------------
    float* qg = alloc_f32(qh * 2 * hd);
    gemv_exl3_dense(lw.qsa.q_proj, sec, x_half, qg, 1);
    float* kp = alloc_f32(kvdim);
    float* vp = alloc_f32(kvdim);
    const auto& kr = lw.qsa.k_proj;
    const auto& vr = lw.qsa.v_proj;
    if (!(kr.valid && vr.valid && kr.kt == vr.kt && kr.nt == vr.nt && kr.words16 == vr.words16 &&
          cuda::exl3_k5_pair_decode_exact(
              exl3_ptr(sec, kr.trellis_off), exl3_ptr(sec, kr.suh_off), exl3_ptr(sec, kr.svh_off),
              exl3_ptr(sec, vr.trellis_off), exl3_ptr(sec, vr.suh_off), exl3_ptr(sec, vr.svh_off),
              kr.kt, kr.nt, kr.words16, x_half, kp, vp, true, false, exl3_ws_, 0))) {
        gemv_exl3_dense(kr, sec, x_half, kp, 1);
        gemv_exl3_dense(vr, sec, x_half, vp, 1);
    }
    float* qraw = alloc_f32(qdim);
    float* gg = alloc_f32(qdim);
    cuda::deinterleave_qg(qg, qraw, gg, qh, hd);
    float* qrope = alloc_f32(qdim);
    cuda::norm_rope_fused(qraw, qrope, qh, hd, cfg.rotary_dim, tensor_dev_u16(lw.qsa.q_norm), 1.0f, eps,
                          pos, inv_freq_dev_, mrope_ptr());
    float* krope = alloc_f32(kvdim);
    cuda::norm_rope_fused(kp, krope, kvh, hd, cfg.rotary_dim, tensor_dev_u16(lw.qsa.k_norm), 1.0f, eps,
                          pos, inv_freq_dev_, mrope_ptr());
    if (dprof) { cudaStreamSynchronize(0); double t = dnow(); dt_qkv = t - dt0; dt0 = t; }

    if (kv_q8_) {
        int8_t* kq = reinterpret_cast<int8_t*>(alloc_f32((int)((kvdim + 3) / 4)));
        int8_t* vq = reinterpret_cast<int8_t*>(alloc_f32((int)((kvdim + 3) / 4)));
        const int sc_bytes = kv_scale_count_ * (int)sizeof(uint16_t);
        uint16_t* ks = reinterpret_cast<uint16_t*>(alloc_f32((sc_bytes + 3) / 4));
        uint16_t* vs = reinterpret_cast<uint16_t*>(alloc_f32((sc_bytes + 3) / 4));
        cuda::quantize_kv_f32_to_q8(krope, vp, kq, vq, ks, vs, 1, kvdim, kvh, 0);
        if (use_gpu_kv) {
            cuda_ok(cudaMemcpyAsync(ls.kq_cache + (size_t)pos * kvdim, kq, (size_t)kvdim,
                                    cudaMemcpyDeviceToDevice, 0), "q8 mirror k");
            cuda_ok(cudaMemcpyAsync(ls.vq_cache + (size_t)pos * kvdim, vq, (size_t)kvdim,
                                    cudaMemcpyDeviceToDevice, 0), "q8 mirror v");
            cuda_ok(cudaMemcpyAsync(ls.kq_scale + (size_t)pos * kv_scale_count_, ks,
                                    (size_t)kv_scale_count_ * sizeof(uint16_t), cudaMemcpyDeviceToDevice,
                                    0), "q8 mirror ks");
            cuda_ok(cudaMemcpyAsync(ls.vq_scale + (size_t)pos * kv_scale_count_, vs,
                                    (size_t)kv_scale_count_ * sizeof(uint16_t), cudaMemcpyDeviceToDevice,
                                    0), "q8 mirror vs");
            if (!skip_kv_write_) {
                int8_t* pin8 = reinterpret_cast<int8_t*>(kv_tmp_pin_[slot]);
                cuda_ok(cudaMemcpyAsync(pin8, kq, (size_t)kvdim, cudaMemcpyDeviceToHost, 0),
                         "q8 cache d2h k");
                cuda_ok(cudaMemcpyAsync(pin8 + kvdim, vq, (size_t)kvdim, cudaMemcpyDeviceToHost, 0),
                         "q8 cache d2h v");
                cuda_ok(cudaMemcpyAsync(kv_tmp_scale_pin_[slot], ks,
                                        (size_t)kv_scale_count_ * sizeof(uint16_t),
                                        cudaMemcpyDeviceToHost, 0), "q8 cache d2h ks");
                cuda_ok(cudaMemcpyAsync(kv_tmp_scale_pin_[slot] + kv_scale_count_, vs,
                                        (size_t)kv_scale_count_ * sizeof(uint16_t),
                                        cudaMemcpyDeviceToHost, 0), "q8 cache d2h vs");
                kv_deferred_pos_ = pos;
            }
        } else if (kv_gpu_mapped_) {
            if (!ensure_kv_registered(slot, pos / 4)) {
                kv_gpu_mapped_ = false;
                throw std::runtime_error("KV GPU chunk registration failed during decode");
            }
            if (!skip_kv_write_) {
                const int64_t block = pos / 4;
                const int loc = (int)(pos % 4);
                const size_t blk_b = (size_t)kv_block_bytes();
                uint8_t* blk = reinterpret_cast<uint8_t*>(kv_map_dev_) +
                               ((size_t)slot * (size_t)kv_.max_blocks() + (size_t)block) * blk_b;
                cuda::store_q8_planar_token(kq, vq, ks, vs, blk, loc, kvdim, kvh, 0);
            }
        } else {
            int8_t* tmp8 = reinterpret_cast<int8_t*>(kv_tmp_dev_[slot]);
            cuda_ok(cudaMemcpyAsync(tmp8, kq, (size_t)kvdim, cudaMemcpyDeviceToDevice, 0),
                     "q8 tmp k");
            cuda_ok(cudaMemcpyAsync(tmp8 + kvdim, vq, (size_t)kvdim, cudaMemcpyDeviceToDevice, 0),
                     "q8 tmp v");
            cuda_ok(cudaMemcpyAsync(kv_tmp_scale_dev_[slot], ks,
                                    (size_t)kv_scale_count_ * sizeof(uint16_t),
                                    cudaMemcpyDeviceToDevice, 0), "q8 tmp ks");
            cuda_ok(cudaMemcpyAsync(kv_tmp_scale_dev_[slot] + kv_scale_count_, vs,
                                    (size_t)kv_scale_count_ * sizeof(uint16_t),
                                    cudaMemcpyDeviceToDevice, 0), "q8 tmp vs");
            int8_t* pin8 = reinterpret_cast<int8_t*>(kv_tmp_pin_[slot]);
            cuda_ok(cudaMemcpyAsync(pin8, tmp8, (size_t)2 * kvdim, cudaMemcpyDeviceToHost, 0),
                     "q8 disk d2h");
            cuda_ok(cudaMemcpyAsync(kv_tmp_scale_pin_[slot], kv_tmp_scale_dev_[slot],
                                    (size_t)2 * kv_scale_count_ * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, 0), "q8 disk scales d2h");
            cuda_ok(cudaStreamSynchronize(0), "qsa q8 kv d2h sync");
            kv_.append_token_q8(slot, pos, pin8, pin8 + kvdim, kv_tmp_scale_pin_[slot],
                                kv_tmp_scale_pin_[slot] + kv_scale_count_);
        }
    } else if (use_gpu_kv) {
        cuda::store_half_bits(krope, ls.k_cache + (size_t)pos * kvdim, kvdim);
        cuda::store_half_bits(vp, ls.v_cache + (size_t)pos * kvdim, kvdim);
        // Queue K/V copy for the deferred disk append at the end of forward.
        if (!skip_kv_write_) {
            cuda_ok(cudaMemcpyAsync(kv_tmp_pin_[slot], ls.k_cache + (size_t)pos * kvdim,
                                    (size_t)kvdim * sizeof(uint16_t), cudaMemcpyDeviceToHost, 0),
                     "kv cache d2h k");
            cuda_ok(cudaMemcpyAsync(kv_tmp_pin_[slot] + kvdim, ls.v_cache + (size_t)pos * kvdim,
                                    (size_t)kvdim * sizeof(uint16_t), cudaMemcpyDeviceToHost, 0),
                     "kv cache d2h v");
            kv_deferred_pos_ = pos;
        }
    } else if (kv_gpu_mapped_) {
        if (!ensure_kv_registered(slot, pos / 4)) {
            kv_gpu_mapped_ = false;
            throw std::runtime_error("KV GPU chunk registration failed during decode");
        }
        if (!skip_kv_write_) {
            const int64_t block = pos / 4;
            const int loc = (int)(pos % 4);
            const size_t base = ((size_t)slot * (size_t)kv_.max_blocks() + (size_t)block) *
                                (size_t)(8 * kvdim);
            uint16_t* blk = kv_map_dev_ + base;
            cuda::store_half_planar_kv(krope, vp, blk + (size_t)loc * kvdim,
                                       blk + (size_t)(4 * kvdim + loc * kvdim), kvdim, 0);
        }
    } else {
        cuda::store_half_bits(krope, kv_tmp_dev_[slot], kvdim);
        cuda::store_half_bits(vp, kv_tmp_dev_[slot] + kvdim, kvdim);
        cuda_ok(cudaMemcpyAsync(kv_tmp_pin_[slot], kv_tmp_dev_[slot],
                                (size_t)2 * kvdim * sizeof(uint16_t), cudaMemcpyDeviceToHost, 0),
                 "kv disk d2h");
        cuda_ok(cudaStreamSynchronize(0), "qsa kv d2h sync");
        kv_.append_token(slot, pos, kv_tmp_pin_[slot], kv_tmp_pin_[slot] + kvdim);
    }

    // --- token selection ---------------------------------------------------------------
    const int64_t visible = pos + 1;
    const bool sparse = visible > cfg.indexer_sparse_threshold;
    int n_tokens = 0;
    const int32_t* indices_dev = nullptr;
    if (!sparse) {
        n_tokens = (int)visible;
    } else {
        int64_t nb = visible / cr;
        if ((uint64_t)nb > pooled_blocks_cap_) throw std::runtime_error("QSA pooled nb capacity");
        float* bscores = alloc_f32((int)nb);
        cuda::qsa_block_scores(qidx, ls.pooled, (int)nb, ih, id, 1.0f / std::sqrt((float)id), bscores);
        int ksel = (int)std::min<int64_t>(cfg.indexer_block_topk, nb);
        int32_t* sel_dev = reinterpret_cast<int32_t*>(alloc_f32(ksel));
        cuda::qsa_topk_blocks(bscores, (int)nb, ksel, sel_dev);
        int64_t tail = visible - nb * cr;
        n_tokens = (int)((int64_t)ksel * cr + tail);
        int32_t* idx_buf = reinterpret_cast<int32_t*>(alloc_f32(n_tokens));
        cuda::qsa_expand_indices(sel_dev, ksel, (int)nb, (int)visible, cr, idx_buf, n_tokens);
        indices_dev = idx_buf;
    }

    if (dprof) { cudaStreamSynchronize(0); double t = dnow(); dt_sel = t - dt0; dt0 = t; }
    float* o_pre = alloc_f32(qdim);
    float* asc = alloc_f32(qh * n_tokens);
    float* aprobs = alloc_f32(qh * n_tokens);
    if (kv_q8_) {
        const int8_t* kq_src = ls.kq_cache;
        const int8_t* vq_src = ls.vq_cache;
        const uint16_t* ks_src = ls.kq_scale;
        const uint16_t* vs_src = ls.vq_scale;
        const int32_t* q8_indices = indices_dev;
        if (!use_gpu_kv) {
            if (n_tokens > gather_cap_tokens_) throw std::runtime_error("QSA gather token capacity");
            if (kv_gpu_mapped_) {
                const int64_t slot_block_base = (int64_t)slot * (int64_t)kv_.max_blocks();
                cuda::kv_gather_planar_q8(kv_map_dev_, slot_block_base, indices_dev, n_tokens,
                                          gather_kq_dev_, gather_vq_dev_, gather_ks_dev_,
                                          gather_vs_dev_, kvdim, kvh, 0);
                kq_src = gather_kq_dev_;
                vq_src = gather_vq_dev_;
                ks_src = gather_ks_dev_;
                vs_src = gather_vs_dev_;
                q8_indices = nullptr;
            } else {
                std::vector<int32_t> host_tokens((size_t)n_tokens);
                if (!sparse) {
                    for (int i = 0; i < n_tokens; ++i) host_tokens[(size_t)i] = i;
                } else {
                    cuda_ok(cudaMemcpyAsync(indices_pin_, indices_dev,
                                            (size_t)n_tokens * sizeof(int32_t),
                                            cudaMemcpyDeviceToHost, 0), "qsa indices d2h");
                    cuda_ok(cudaStreamSynchronize(0), "qsa indices sync");
                    std::memcpy(host_tokens.data(), indices_pin_,
                                (size_t)n_tokens * sizeof(int32_t));
                }
                gather_qsa_q8_kv_to_device(slot, host_tokens.data(), n_tokens);
                kq_src = gather_kq_dev_;
                vq_src = gather_vq_dev_;
                ks_src = gather_ks_dev_;
                vs_src = gather_vs_dev_;
                q8_indices = nullptr;
            }
        }
        if (dprof) { cudaStreamSynchronize(0); double t = dnow(); dt_gather = t - dt0; dt0 = t; }
        const float scale = 1.0f / std::sqrt((float)hd);
        cuda::attn_scores_q8(qrope, kq_src, ks_src, q8_indices, n_tokens, kvdim, qh, kvh, hd,
                             scale, asc);
        cuda::attn_softmax(asc, aprobs, n_tokens, qh);
        cuda::attn_pv_q8(aprobs, vq_src, vs_src, q8_indices, n_tokens, kvdim, qh, kvh, hd, o_pre);
    } else {
        const uint16_t* k_src = ls.k_cache;
        const uint16_t* v_src = ls.v_cache;
        const int32_t* attn_indices = indices_dev;
        if (!use_gpu_kv) {
            if (n_tokens > gather_cap_tokens_) throw std::runtime_error("QSA gather token capacity");
            if (kv_gpu_mapped_) {
                const int64_t slot_block_base = (int64_t)slot * (int64_t)kv_.max_blocks();
                cuda::kv_gather_planar(kv_map_dev_, slot_block_base, indices_dev, n_tokens,
                                       gather_k_dev_, gather_v_dev_, kvdim, 0);
                k_src = gather_k_dev_;
                v_src = gather_v_dev_;
                attn_indices = nullptr;
            } else {
                std::vector<int32_t> host_tokens((size_t)n_tokens);
                if (!sparse) {
                    for (int i = 0; i < n_tokens; ++i) host_tokens[(size_t)i] = i;
                } else {
                    cuda_ok(cudaMemcpyAsync(indices_pin_, indices_dev,
                                            (size_t)n_tokens * sizeof(int32_t),
                                            cudaMemcpyDeviceToHost, 0),
                             "qsa indices d2h");
                    cuda_ok(cudaStreamSynchronize(0), "qsa indices sync");
                    std::memcpy(host_tokens.data(), indices_pin_,
                                (size_t)n_tokens * sizeof(int32_t));
                }
                gather_qsa_kv_to_device(slot, host_tokens.data(), n_tokens);
                k_src = gather_k_dev_;
                v_src = gather_v_dev_;
                attn_indices = nullptr;
            }
        }
        if (dprof) { cudaStreamSynchronize(0); double t = dnow(); dt_gather = t - dt0; dt0 = t; }
        // Single-query attention: the grid over (selected token, q-head) parallelizes across all
        // SMs and is ~2.5-3x faster than the 2-block batched decode kernel (microbench: dense
        // n=300 28.7us vs 74.2us; sparse n=2048 226.7us vs 561.0us at locked 2400MHz).
        cuda::attn_scores(qrope, k_src, attn_indices, n_tokens, kvdim, qh, kvh, hd,
                          1.0f / std::sqrt((float)hd), asc);
        cuda::attn_softmax(asc, aprobs, n_tokens, qh);
        cuda::attn_pv(aprobs, v_src, attn_indices, n_tokens, kvdim, qh, kvh, hd, o_pre);
    }
    if (dprof) { cudaStreamSynchronize(0); double t = dnow(); dt_attn = t - dt0; dt0 = t; }
    cuda::sigmoid_gate_mul_half(o_pre, gg, qdim);
    gemv_exl3_dense(lw.qsa.o_proj, sec, o_pre, out, 0);
    if (dprof) {
        cudaStreamSynchronize(0); double t = dnow(); dt_out = t - dt0;
        std::fprintf(stderr,
                     "qsadec[layer=%d pos=%lld n=%d sparse=%d gpu_kv=%d]: idx=%.4f qkv=%.4f sel=%.4f gather=%.4f attn=%.4f out=%.4f total=%.4f kv_r=%llu kv_m=%llu\n",
                     layer_idx, (long long)pos, n_tokens, sparse ? 1 : 0, use_gpu_kv ? 1 : 0,
                     dt_idx, dt_qkv, dt_sel, dt_gather, dt_attn, dt_out,
                     t - (dnow() - (dt_idx + dt_qkv + dt_sel + dt_gather + dt_attn + dt_out)),
                     (unsigned long long)(kv_.file_reads() - kv_r0),
                     (unsigned long long)(kv_.cache_misses() - kv_m0));
        std::fflush(stderr);
    }
}

void GpuModel::moe_layer_gpu(const LayerWeights& lw, int layer_idx, const float* x_half, float* out,
                             std::vector<int32_t>* sel_out) {
    if (fc_swap_pending_) wait_pending_forecast_swaps();
    const bool mprof = std::getenv("XXQ_PROFILE") != nullptr;
    auto pnow = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double mt_route=0, mt_sel=0, mt_load=0, mt_experts=0, mt_shared=0;
    double t0 = pnow();
    const ModelConfig& cfg = W_.cfg;
    const int H = cfg.hidden_size, I = cfg.moe_intermediate_size;
    const int E = cfg.num_experts, K = cfg.num_experts_per_tok;
    float* logits = alloc_f32(E);
    float* sg = alloc_f32(1);
    cuda::moe_gate_shared_gate_decode(tensor_dev_u16(lw.moe.gate), is_bf16(lw.moe.gate),
                                      tensor_dev_u16(lw.moe.shared_gate),
                                      is_bf16(lw.moe.shared_gate), x_half, logits, sg, E, H);
    // Mapped pinned route output: layout sel[16] ints @0, rw[16] floats @64, flag @128.
    int32_t* sel_map_dev = reinterpret_cast<int32_t*>(route_map_dev_);
    float* rw_map_dev = reinterpret_cast<float*>(route_map_dev_ + 64);
    int* flag_map_dev = reinterpret_cast<int*>(route_map_dev_ + 128);
    volatile int* flag_host = reinterpret_cast<volatile int*>(reinterpret_cast<char*>(route_map_host_) + 128);
    *flag_host = 0;
    cuda::moe_route_mapped(logits, E, K, sel_map_dev, rw_map_dev, flag_map_dev, 0);
    double t1 = pnow(); mt_route += t1 - t0;

    const ExpertLayout& L = W_.source.layout;
    const int kt_gu = H / 16, nt_gu = I / 16;
    const int kt_d = I / 16, nt_d = H / 16;
    const bool grouped = (K <= 16 && kt_gu == 128 && nt_gu == 32 && kt_d == 32 && nt_d == 128);
    // Shared expert (5-bit EXL3 dense weights) is queued immediately after the route kernel on
    // the main stream; the host polls the mapped route flag and resolves routed experts while the
    // GPU executes the shared expert.
    float* sgy = alloc_f32(I);
    float* suy = alloc_f32(I);
    const auto& sgr = lw.moe.shared.gate;
    const auto& sur = lw.moe.shared.up;
    if (!(sgr.valid && sur.valid && sgr.kt == sur.kt && sgr.nt == sur.nt &&
          sgr.words16 == sur.words16 &&
          cuda::exl3_k5_pair_decode_exact(
              exl3_ptr("dense", sgr.trellis_off), exl3_ptr("dense", sgr.suh_off),
              exl3_ptr("dense", sgr.svh_off),
              exl3_ptr("dense", sur.trellis_off), exl3_ptr("dense", sur.suh_off),
              exl3_ptr("dense", sur.svh_off),
              sgr.kt, sgr.nt, sgr.words16, x_half, sgy, suy, true, true, exl3_ws_, 0))) {
        gemv_exl3_dense(sgr, "dense", x_half, sgy, 1);
        gemv_exl3_dense(sur, "dense", x_half, suy, 1);
        cuda::silu_mul_half(sgy, suy, sgy, I);
    }
    float* sdown = alloc_f32(H);
    const auto& sdr = lw.moe.shared.down;
    if (!(sdr.valid &&
          cuda::exl3_k5_single_decode_exact(
              exl3_ptr("dense", sdr.trellis_off), exl3_ptr("dense", sdr.suh_off),
              exl3_ptr("dense", sdr.svh_off), sdr.kt, sdr.nt, sdr.words16,
              sgy, sdown, false, exl3_ws_, 0))) {
        gemv_exl3_dense(sdr, "dense", sgy, sdown, 0);
    }

    {
        uint64_t spins = 0;
        while (*flag_host == 0) {
            asm volatile("pause" ::: "memory");
            if ((++spins & 0x3fffffffULL) == 0) {
                uint64_t checks = spins >> 30;
                if (checks >= 8) {
                    cudaError_t qe = cudaStreamSynchronize(0);
                    cuda_ok(qe, "route spin timeout");
                    if (*flag_host == 0) throw std::runtime_error("moe route mapped flag not set");
                    break;
                }
            }
        }
    }
    for (int s : zc_pin_slots_) ram_protected_[(size_t)s] &= (uint8_t)~2u;
    zc_pin_slots_.clear();
    double t2 = pnow(); mt_sel += t2 - t1;
    int32_t sel[64];
    float rw[64];
    std::memcpy(sel, reinterpret_cast<const char*>(route_map_host_) + 0, K * sizeof(int32_t));
    std::memcpy(rw, reinterpret_cast<const char*>(route_map_host_) + 64, K * sizeof(float));
    if (sel_out) sel_out->assign(sel, sel + K);
    if ((trace_writer_.enabled() || forecaster_.loaded()) && !in_prefill_ && layer_idx >= 0 &&
        layer_idx < W_.cfg.num_hidden_layers) {
        const size_t base = (size_t)layer_idx * (size_t)K;
        for (int k = 0; k < K; ++k) {
            trace_dec_sel_[base + (size_t)k] = (uint8_t)sel[k];
            if (trace_writer_.enabled())
                trace_dec_rw_[base + (size_t)k] = TraceWriter::float_to_f16(rw[k]);
        }
    }

    uint8_t* bases[64];
    float* dy_all = nullptr;
    float* routed = nullptr;
    double t3 = t2;
    static const bool zc_env = env_flag("XXQ_DECODE_ZEROCOPY", true);
    const bool zero_copy = zc_env && grouped && !in_prefill_ && ram_slots_ > 0 && ram_pinned_;
    if (grouped) {
        for (int k = 0; k < K; ++k) bases[k] = nullptr;
        std::vector<int> hit_k, miss_k, file_k;
        hit_k.reserve((size_t)K);
        miss_k.reserve((size_t)K);
        file_k.reserve((size_t)K);
        static const uint64_t admit_k = []() {
            const char* e = std::getenv("XXQ_ZC_ADMIT_K");
            long v = e ? std::atol(e) : 0;
            return v <= 0 ? 0ull : (uint64_t)v;
        }();
        static const bool demote_on = env_flag("XXQ_DECODE_DEMOTE", true);
        const bool use_fc_admit = forecaster_.ready() && fc_admit_on_;
        const float victim_s = (use_fc_admit && exp_free_.empty())
                               ? peek_vram_victim_score(layer_idx) : 0.0f;
        const uint32_t victim_f = (!use_fc_admit && exp_free_.empty())
                                  ? peek_vram_victim_freq(layer_idx) : 0;
        auto admitted = [&](int midx) {
            if (!exp_free_.empty()) return true;
            if (use_fc_admit) return forecaster_.score(midx) >= victim_s + fc_admit_margin_;
            return admit_k == 0 ||
                   (uint64_t)(exp_freq_[(size_t)midx] + 8u) >= (uint64_t)victim_f * admit_k;
        };
        if (zero_copy) {
            for (int k = 0; k < K; ++k) {
                const int midx = layer_idx * E + sel[k];
                const int slot = (midx >= 0 && midx < (int)exp_map_.size()) ? exp_map_[(size_t)midx] : -1;
                if (slot >= 0) {
                    bases[k] = expert_slot_base(layer_idx, sel[k]);
                    hit_k.push_back(k);
                } else if (midx >= 0 && midx < (int)ram_map_.size() &&
                           ram_map_[(size_t)midx] >= 0) {
                    if (admitted(midx)) {
                        bases[k] = demote_on ? promote_expert_demote(layer_idx, sel[k])
                                             : expert_slot_base(layer_idx, sel[k]);
                        miss_k.push_back(k);
                    } else {
                        bases[k] = decode_expert_ptr(layer_idx, sel[k]);
                        hit_k.push_back(k);
                    }
                } else {
                    file_k.push_back(k);
                }
            }
        } else {
            for (int k = 0; k < K; ++k) {
                const int midx = layer_idx * E + sel[k];
                const bool in_vram = (midx >= 0 && midx < (int)exp_map_.size() &&
                                      exp_map_[(size_t)midx] >= 0);
                if (in_vram) {
                    bases[k] = expert_slot_base(layer_idx, sel[k]);
                    hit_k.push_back(k);
                } else {
                    miss_k.push_back(k);
                }
            }
        }
        dy_all = alloc_f32((size_t)K * H);
        const int ks_gu = (K <= 16 && ((kt_gu / 8) % 8) == 0 &&
                           (size_t)2 * K * 8 * (nt_gu * 16) <= 262144) ? 8 : 4;
        const int ks_dn = (K <= 16 && ((kt_d / 8) % 4) == 0 &&
                           (size_t)K * 4 * (nt_d * 16) <= 262144) ? 4 : 2;
        auto run_subset = [&](const std::vector<int>& ks) {
            const int n = (int)ks.size();
            if (n <= 0) return;
            cuda::MoeGateUpExpert gu[16];
            for (int e = 0; e < n; ++e) {
                uint8_t* base = bases[ks[(size_t)e]];
                auto u16 = [&](uint64_t off) { return reinterpret_cast<const uint16_t*>(base + off); };
                gu[e].gate_trellis = u16(L.gate_trellis);
                gu[e].gate_suh = u16(L.gate_suh);
                gu[e].gate_svh = u16(L.gate_svh);
                gu[e].up_trellis = u16(L.up_trellis);
                gu[e].up_suh = u16(L.up_suh);
                gu[e].up_svh = u16(L.up_svh);
            }
            float* gu_gate = alloc_f32((size_t)n * I);
            float* gu_up = alloc_f32((size_t)n * I);
            cuda::moe_gate_up_grouped(gu, n, kt_gu, nt_gu, ks_gu, x_half, gu_gate, gu_up, I,
                                      exl3_ws_, 0);
            cuda::silu_mul_half(gu_gate, gu_up, gu_gate, n * I);
            cuda::MoeDownExpert dn[16];
            for (int e = 0; e < n; ++e) {
                const int k = ks[(size_t)e];
                uint8_t* base = bases[k];
                auto u16 = [&](uint64_t off) { return reinterpret_cast<const uint16_t*>(base + off); };
                dn[e].down_trellis = u16(L.down_trellis);
                dn[e].down_suh = u16(L.down_suh);
                dn[e].down_svh = u16(L.down_svh);
                dn[e].x = gu_gate + (size_t)e * I;
                dn[e].y = dy_all + (size_t)k * H;
            }
            cuda::moe_down_grouped(dn, n, kt_d, nt_d, ks_dn, exl3_ws_, 0);
        };
        // Start VRAM/RAM-hit and zero-copy experts immediately; then prefetch file misses while hit
        // kernels execute, queue their async copies, and append miss kernel work after copies.
        run_subset(hit_k);
        if (zero_copy && !file_k.empty()) {
            int32_t fsel[64];
            for (size_t i = 0; i < file_k.size(); ++i) fsel[i] = sel[file_k[i]];
            prefetch_experts_host_decode(layer_idx, fsel, (int)file_k.size());
            for (int k : file_k) {
                const int midx = layer_idx * E + sel[k];
                if (admitted(midx)) {
                    bases[k] = demote_on ? promote_expert_demote(layer_idx, sel[k])
                                         : expert_slot_base(layer_idx, sel[k]);
                } else {
                    bases[k] = decode_expert_ptr(layer_idx, sel[k]);
                }
                miss_k.push_back(k);
            }
        }
        if (!miss_k.empty()) {
            if (!zero_copy) {
                std::vector<int32_t> miss_sel(miss_k.size());
                for (size_t i = 0; i < miss_k.size(); ++i)
                    miss_sel[i] = sel[miss_k[i]];
                if (!in_prefill_)
                    prefetch_experts_host_decode(layer_idx, miss_sel.data(), (int)miss_k.size());
                for (int k : miss_k) bases[k] = expert_slot_base(layer_idx, sel[k]);
            }
            finish_expert_copies(layer_idx);
            run_subset(miss_k);
        }
        t3 = pnow(); mt_load += t3 - t2;
    } else {
        if (!in_prefill_) prefetch_experts_host_decode(layer_idx, sel, K);
        for (int k = 0; k < K; ++k) bases[k] = expert_slot_base(layer_idx, sel[k]);
        finish_expert_copies(layer_idx);
        t3 = pnow(); mt_load += t3 - t2;
        routed = alloc_f32(H);
        cuda_ok(cudaMemset(routed, 0, H * sizeof(float)), "memset routed");
        for (int k = 0; k < K; ++k) {
            uint8_t* base = bases[k];
            auto u16 = [&](uint64_t off) { return reinterpret_cast<const uint16_t*>(base + off); };
            float* gy = alloc_f32(I);
            gemv_exl3_ptrs(u16(L.gate_trellis), u16(L.gate_suh), u16(L.gate_svh), kt_gu, nt_gu, 64, x_half,
                           gy, 1);
            float* uy = alloc_f32(I);
            gemv_exl3_ptrs(u16(L.up_trellis), u16(L.up_suh), u16(L.up_svh), kt_gu, nt_gu, 64, x_half, uy, 1);
            cuda::silu_mul_half(gy, uy, gy, I);
            float* dy = alloc_f32(H);
            gemv_exl3_ptrs(u16(L.down_trellis), u16(L.down_suh), u16(L.down_svh), kt_d, nt_d, 64, gy, dy,
                           0);
            cuda::weighted_add(routed, dy, rw[k], H);
        }
    }
    double t4 = pnow(); mt_experts += t4 - t3;
    if (grouped)
        cuda::moe_weighted_finalize_grouped(dy_all, rw_map_dev, sdown, sg, out, H, K);
    else
        cuda::moe_finalize(routed, sdown, sg, out, H);
    if (mprof) cuda::check_cuda(cudaStreamSynchronize(0), "moe sync");
    double t5 = pnow(); mt_shared += t5 - t4;
    if (mprof) {
        std::fprintf(stderr, "moeprof[%d]: route=%.4f selcopy=%.4f load=%.4f experts=%.4f shared=%.4f total=%.4f\n",
                     layer_idx, mt_route, mt_sel, mt_load, mt_experts, mt_shared, t5 - t0);
    }
}

void GpuModel::gdn_layer_verify(const LayerWeights& lw, LayerStateDev& ls, const float* x_batch,
                                int m, float* out_batch, float* qkv_save,
                                float* beta_save, float* gv_save,
                                uint16_t* conv_out_state, uint16_t* gdn_out_state) {
    const ModelConfig& cfg = W_.cfg;
    const int nk = cfg.linear_num_key_heads, nv = cfg.linear_num_value_heads;
    const int kd = cfg.linear_key_head_dim, vd = cfg.linear_value_head_dim;
    const int channels = 2 * nk * kd + nv * vd;
    const int zn = nv * vd;
    float* qkv = qkv_save ? qkv_save : alloc_f32((size_t)m * channels);
    gemv_exl3_dense_rows(lw.gdn.in_qkv, "dense", x_batch, m, qkv, false);
    float* z = alloc_f32((size_t)m * zn);
    gemv_exl3_dense_rows(lw.gdn.in_z, "dense", x_batch, m, z, false);
    float* beta = beta_save ? beta_save : alloc_f32((size_t)m * nv);
    float* gv = gv_save ? gv_save : alloc_f32((size_t)m * nv);
    cuda::gdn_ba_fused_batch(tensor_dev_u16(lw.gdn.in_b), tensor_dev_u16(lw.gdn.in_a),
                             is_bf16(lw.gdn.in_b), tensor_dev_u16(lw.gdn.dt_bias),
                             tensor_dev_u16(lw.gdn.a_log), x_batch, m, beta, gv, nv, D_);
    float* conv_out = alloc_f32((size_t)m * channels);
    if (conv_out_state && gdn_out_state) {
        cuda::gdn_conv_chunk_io(qkv, tensor_dev_u16(lw.gdn.conv1d), ls.conv, conv_out_state,
                                conv_out, m, channels, cfg.linear_conv_kernel_dim, 0);
        float* core = alloc_f32((size_t)m * zn);
        cuda::gdn_recurrence_chunk_io(conv_out, gv, beta, ls.gdn, gdn_out_state, core,
                                      m, nk, nv, kd, vd, true, 0);
        float* norm_half = alloc_f32((size_t)m * zn);
        cuda::gated_rms_norm_sigmoid(core, tensor_dev_u16(lw.gdn.norm), z, norm_half, m * nv, vd,
                                     (float)cfg.rms_norm_eps, 0);
        gemv_exl3_dense_rows(lw.gdn.out_proj, "dense", norm_half, m, out_batch, false);
        return;
    }
    cuda::gdn_conv_chunk(qkv, tensor_dev_u16(lw.gdn.conv1d), ls.conv, conv_out, m, channels,
                         cfg.linear_conv_kernel_dim, 0);
    float* core = alloc_f32((size_t)m * zn);
    cuda::gdn_recurrence_chunk(conv_out, gv, beta, ls.gdn, core, m, nk, nv, kd, vd, 0);
    float* norm_half = alloc_f32((size_t)m * zn);
    cuda::gated_rms_norm_sigmoid(core, tensor_dev_u16(lw.gdn.norm), z, norm_half, m * nv, vd,
                                 (float)cfg.rms_norm_eps, 0);
    gemv_exl3_dense_rows(lw.gdn.out_proj, "dense", norm_half, m, out_batch, false);
}

void GpuModel::moe_layer_verify(const LayerWeights& lw, int layer_idx, const float* x_batch,
                                int m, float* out_batch) {
    if (fc_swap_pending_) wait_pending_forecast_swaps();
    const ModelConfig& cfg = W_.cfg;
    const int H = cfg.hidden_size, I = cfg.moe_intermediate_size;
    const int E = cfg.num_experts, K = cfg.num_experts_per_tok;
    // Gate logits: multi-row raw matvec preserves the exact single-row FMA order per row.
    float* logits = alloc_f32((size_t)m * E);
    cuda::matvec_raw_rows(tensor_dev_u16(lw.moe.gate), is_bf16(lw.moe.gate), x_batch, m, D_,
                          logits, E, 0, 0.0f);
    int32_t* sel_dev = reinterpret_cast<int32_t*>(alloc_f32((size_t)m * K));
    float* rw_dev = alloc_f32((size_t)m * K);
    cuda::moe_route_batch(logits, m, E, K, sel_dev, rw_dev, 0);
    cuda_ok(cudaEventRecord(route_kernel_ev_, 0), "verify route event");
    cuda_ok(cudaStreamWaitEvent(aux_stream_, route_kernel_ev_, 0), "verify aux wait route");
    cuda_ok(cudaMemcpyAsync(verify_sel_pin_, sel_dev, (size_t)m * K * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, aux_stream_), "verify sel d2h");
    cuda_ok(cudaMemcpyAsync(verify_rw_pin_, rw_dev, (size_t)m * K * sizeof(float),
                            cudaMemcpyDeviceToHost, aux_stream_), "verify rw d2h");
    cuda_ok(cudaEventRecord(route_copy_ev_, aux_stream_), "verify route copy event");

    // Shared expert (overlaps the route readback). In the default Q8 mode it is folded into the
    // grouped MoE kernels as extra expert tasks; in exact FP16 mode it keeps the per-row dense
    // path so reference greedy tokens are unchanged.
    const int kt_gu = H / 16, nt_gu = I / 16;
    const int kt_d = I / 16, nt_d = H / 16;
    const bool grouped = (K <= 16 && kt_gu == 128 && nt_gu == 32 && kt_d == 32 && nt_d == 128);
    // Shared expert (5-bit EXL3 dense weights) overlaps the route readback.
    float* sg = alloc_f32((size_t)m);
    cuda::matvec_raw_rows(tensor_dev_u16(lw.moe.shared_gate), is_bf16(lw.moe.shared_gate),
                          x_batch, m, D_, sg, 1, 0, 0.0f);
    float* sdown = alloc_f32((size_t)m * H);
    float* sgy = alloc_f32((size_t)m * I);
    float* suy = alloc_f32((size_t)m * I);
    auto gemv_split_rows = [&](const Exl3Ref& ref, const float* xin, int rows, float* yout,
                               bool round) {
        const int nout = ref.nt * 16;
        for (int off = 0; off < rows; off += 4096) {
            const int part = std::min(4096, rows - off);
            gemv_exl3_dense_rows(ref, "dense", xin + (size_t)off * D_, part,
                                 yout + (size_t)off * nout, round);
        }
    };
    gemv_split_rows(lw.moe.shared.gate, x_batch, m, sgy, true);
    gemv_split_rows(lw.moe.shared.up, x_batch, m, suy, true);
    cuda::silu_mul_half(sgy, suy, sgy, m * I, 0);
    gemv_split_rows(lw.moe.shared.down, sgy, m, sdown, false);

    cuda_ok(cudaEventSynchronize(route_copy_ev_), "verify route sync");
    if ((trace_writer_.enabled() || forecaster_.loaded()) && !in_prefill_ && layer_idx >= 0 &&
        layer_idx < W_.cfg.num_hidden_layers) {
        const size_t L = (size_t)W_.cfg.num_hidden_layers;
        const size_t need = (size_t)m * L * (size_t)K;
        if (trace_ver_sel_.size() < need) {
            trace_ver_sel_.assign(need, 0);
            if (trace_writer_.enabled()) trace_ver_rw_.assign(need, 0);
        }
        for (int t = 0; t < m; ++t) {
            const size_t dst = ((size_t)t * L + (size_t)layer_idx) * (size_t)K;
            for (int k = 0; k < K; ++k) {
                trace_ver_sel_[dst + (size_t)k] = (uint8_t)verify_sel_pin_[(size_t)t * K + k];
                if (trace_writer_.enabled())
                    trace_ver_rw_[dst + (size_t)k] =
                        TraceWriter::float_to_f16(verify_rw_pin_[(size_t)t * K + k]);
            }
        }
    }
    for (int s : zc_pin_slots_) ram_protected_[(size_t)s] &= (uint8_t)~2u;
    zc_pin_slots_.clear();
    const ExpertLayout& L = W_.source.layout;
    const bool fast_multi = grouped && m >= 2 && m <= 8 && K == 8;
    if (!fast_multi) {
        if (!in_prefill_) prefetch_experts_host_decode(layer_idx, verify_sel_pin_, m * K);
    }
    std::vector<uint8_t*> bases((size_t)m * K);
    if (!fast_multi) {
        for (int t = 0; t < m; ++t)
            for (int k = 0; k < K; ++k)
                bases[(size_t)t * K + k] =
                    expert_slot_base(layer_idx, verify_sel_pin_[(size_t)t * K + k]);
        finish_expert_copies(layer_idx);
    }
    if (fast_multi) {
        // 2..4 verified rows: resolve experts with the zero-copy/admission policy, launch the hit
        // subset while disk misses are prefetched and promoted misses are copied, then run the
        // remaining experts. Same per-expert kernels and split-K order as single-token decode.
        const int NR = m * K;
        static const uint64_t admit_k_v = []() {
            const char* e = std::getenv("XXQ_ZC_ADMIT_K");
            long v = e ? std::atol(e) : 0;
            return v <= 0 ? 0ull : (uint64_t)v;
        }();
        static const bool demote_v = env_flag("XXQ_DECODE_DEMOTE", true);
        const bool no_draft_promote = env_flag("XXQ_VERIFY_NO_DRAFT_PROMOTE", dflash2_.loaded());
        const bool use_zc = env_flag("XXQ_DECODE_ZEROCOPY", true) && ram_slots_ > 0 && ram_pinned_ &&
                            !in_prefill_;
        const bool use_fc_admit_v = use_zc && forecaster_.ready() && fc_admit_on_;
        const float victim_s_v = (use_fc_admit_v && exp_free_.empty())
                                 ? peek_vram_victim_score(layer_idx) : 0.0f;
        const uint32_t victim_f = (use_zc && !use_fc_admit_v && exp_free_.empty())
                                  ? peek_vram_victim_freq(layer_idx) : 0;
        auto admitted_v = [&](int midx) {
            if (!exp_free_.empty()) return true;
            if (use_fc_admit_v) return forecaster_.score(midx) >= victim_s_v + fc_admit_margin_;
            return admit_k_v == 0 ||
                   (uint64_t)(exp_freq_[(size_t)midx] + 8u) >= (uint64_t)victim_f * admit_k_v;
        };
        uint8_t is_row0[256];
        if (no_draft_promote) {
            std::memset(is_row0, 0, sizeof(is_row0));
            for (int e = 0; e < K && e < NR; ++e) is_row0[verify_sel_pin_[(size_t)e]] = 1;
        }
        std::vector<int> hit_e, miss_e, disk_pos;
        std::vector<int> disk_unique;
        std::vector<uint8_t*> bases_v((size_t)NR, nullptr);
        // Resolve each unique expert ID once so duplicates share the same VRAM/RAM/disk decision
        // and are never prefetched or promoted multiple times in one layer.
        std::vector<int8_t> exp_state((size_t)E, -1);  // -1=unseen, 0=hit, 1=miss, 2=disk
        std::vector<uint8_t*> exp_base_cache((size_t)E, nullptr);
        int pending_midx[64];
        int n_pending = 0;
        auto is_pending = [&](int mkey) {
            for (int i = 0; i < n_pending; ++i)
                if (pending_midx[i] == mkey) return true;
            return false;
        };
        for (int e = 0; e < NR; ++e) {
            const int expert = verify_sel_pin_[(size_t)e];
            if (exp_state[(size_t)expert] >= 0) {
                bases_v[(size_t)e] = exp_base_cache[(size_t)expert];
                if (exp_state[(size_t)expert] == 0) hit_e.push_back(e);
                else if (exp_state[(size_t)expert] == 1) miss_e.push_back(e);
                else disk_pos.push_back(e);
                continue;
            }
            const int midx = layer_idx * E + expert;
            const int slot = (midx >= 0 && midx < (int)exp_map_.size()) ? exp_map_[(size_t)midx] : -1;
            if (!use_zc) {
                exp_state[(size_t)expert] = 1;
                miss_e.push_back(e);
            } else if (slot >= 0) {
                uint8_t* b = expert_slot_base(layer_idx, expert);
                bases_v[(size_t)e] = exp_base_cache[(size_t)expert] = b;
                // If an earlier row promoted this same expert in this loop, keep it behind sync.
                if (is_pending(midx)) { exp_state[(size_t)expert] = 1; miss_e.push_back(e); }
                else { exp_state[(size_t)expert] = 0; hit_e.push_back(e); }
            } else if (midx >= 0 && midx < (int)ram_map_.size() && ram_map_[(size_t)midx] >= 0) {
                const bool allow_p = !no_draft_promote || is_row0[expert];
                if (allow_p && admitted_v(midx)) {
                    uint8_t* b = demote_v ? promote_expert_demote(layer_idx, expert)
                                          : expert_slot_base(layer_idx, expert);
                    bases_v[(size_t)e] = exp_base_cache[(size_t)expert] = b;
                    if (n_pending < 64) pending_midx[n_pending++] = midx;
                    exp_state[(size_t)expert] = 1;
                    miss_e.push_back(e);
                } else {
                    uint8_t* b = decode_expert_ptr(layer_idx, expert);
                    bases_v[(size_t)e] = exp_base_cache[(size_t)expert] = b;
                    exp_state[(size_t)expert] = 0;
                    hit_e.push_back(e);
                }
            } else {
                exp_state[(size_t)expert] = 2;
                disk_unique.push_back(expert);
                disk_pos.push_back(e);
            }
        }
        float* dy_all = alloc_f32((size_t)NR * H);
        auto run_set = [&](const std::vector<int>& es) {
            const int total = (int)es.size();
            if (total <= 0) return;
            // Group assignment indices in `es` by unique expert ID (reads each weight once).
            int exp_to_u[256];
            std::memset(exp_to_u, -1, sizeof(exp_to_u));
            cuda::MoeDedupGuItem gu_items[64];
            cuda::MoeDedupDownItem dn_items[64];
            int n_unique = 0;
            for (int i = 0; i < total; ++i) {
                const int e = es[(size_t)i];
                const int expert = verify_sel_pin_[(size_t)e];
                int u = exp_to_u[expert];
                if (u < 0) {
                    u = n_unique++;
                    exp_to_u[expert] = u;
                    uint8_t* base = bases_v[(size_t)e];
                    auto u16 = [&](uint64_t o) { return reinterpret_cast<const uint16_t*>(base + o); };
                    gu_items[u].gate_trellis = u16(L.gate_trellis);
                    gu_items[u].gate_suh = u16(L.gate_suh);
                    gu_items[u].gate_svh = u16(L.gate_svh);
                    gu_items[u].up_trellis = u16(L.up_trellis);
                    gu_items[u].up_suh = u16(L.up_suh);
                    gu_items[u].up_svh = u16(L.up_svh);
                    gu_items[u].n_rows = 0;
                    dn_items[u].down_trellis = u16(L.down_trellis);
                    dn_items[u].down_suh = u16(L.down_suh);
                    dn_items[u].down_svh = u16(L.down_svh);
                    dn_items[u].n_rows = 0;
                }
                const int r = gu_items[u].n_rows++;
                gu_items[u].tok_rows[r] = e / K;
                gu_items[u].out_slots[r] = i;
                dn_items[u].n_rows = r + 1;
                dn_items[u].in_slots[r] = i;
                dn_items[u].out_slots[r] = e;
            }
            const size_t saved_a = arena_used_;
            float* gu_gate = alloc_f32((size_t)total * I);
            float* gu_up = alloc_f32((size_t)total * I);
            cuda::moe_gate_up_dedup(gu_items, n_unique, x_batch, D_, gu_gate, gu_up, I,
                                    kt_gu, nt_gu, exl3_ws_, 0);
            cuda::silu_mul_half(gu_gate, gu_up, gu_gate, total * I);
            cuda::moe_down_dedup(dn_items, n_unique, gu_gate, I, dy_all, H,
                                 kt_d, nt_d, exl3_ws_, 0);
            arena_used_ = saved_a;
        };
        // Hit + zero-copy experts first, overlapping hardened direct-to-RAM io_uring reads of
        // disk misses behind run_set(hit_e) so NVMe transfers run concurrently with GPU work and
        // non-admitted misses avoid staging copies and double reads.
        static const bool overlap_disk = env_flag("XXQ_OVERLAP_DISK_IO", true);
        if (overlap_disk && !disk_unique.empty() && (int)disk_unique.size() <= kExpStageSlots) {
            constexpr int kMaxDiskReq = kExpStageSlots * 16;
            DecodeDiskReq dreqs[kMaxDiskReq];
            int dnreq = 0;
            int32_t dsel[kExpStageSlots];
            uint8_t* ddst[kExpStageSlots];
            bool disk_direct[kExpStageSlots];
            bool disk_admit[kExpStageSlots];
            const int ndisk = (int)disk_unique.size();
            for (int i = 0; i < ndisk; ++i) {
                const int expert = disk_unique[(size_t)i];
                const int midx = layer_idx * E + expert;
                const bool allow_p = !no_draft_promote || is_row0[expert];
                const bool admit = allow_p && admitted_v(midx);
                dsel[i] = expert;
                disk_admit[i] = admit;
                disk_direct[i] = false;
                ddst[i] = nullptr;
                if (use_zc && !admit) {
                    const bool want_pin = (layer_idx < ram_pin_layers_);
                    const int rslot = acquire_ram_slot(layer_idx, expert, want_pin);
                    if (rslot >= 0) {
                        tick_freq();
                        auto bump = [&](std::vector<uint32_t>& f) {
                            const uint32_t old = f[(size_t)midx];
                            if (old < UINT32_MAX - 8u) f[(size_t)midx] = old + 8u;
                            else f[(size_t)midx] = UINT32_MAX;
                        };
                        bump(exp_freq_);
                        if ((int)ram_freq_.size() > midx) bump(ram_freq_);
                        exp_misses_++;
                        ram_misses_++;
                        ram_protected_[(size_t)rslot] |= 2u;
                        zc_pin_slots_.push_back(rslot);
                        uint8_t* rbuf = ram_slot_ptr(rslot);
                        ddst[i] = rbuf;
                        exp_base_cache[(size_t)expert] = rbuf;
                        disk_direct[i] = true;
                    }
                }
            }
            const int dsub = submit_experts_host_decode(layer_idx, dsel, ddst, ndisk,
                                                        dreqs, kMaxDiskReq, dnreq);
            run_set(hit_e);
            wait_experts_host_decode(dreqs, dnreq, dsub);
            for (int i = 0; i < ndisk; ++i) {
                const int expert = disk_unique[(size_t)i];
                if (disk_direct[i]) {
                    if (!using_odirect() && !keep_decode_page_cache()) {
                        const ExpertBlock& blk = W_.source.expert_block(layer_idx, expert);
                        (void)::posix_fadvise(W_.source.file_fd(blk.file), (off_t)blk.offset,
                                              (off_t)blk.bytes, POSIX_FADV_DONTNEED);
                    }
                } else if (disk_admit[i]) {
                    exp_base_cache[(size_t)expert] = demote_v
                        ? promote_expert_demote(layer_idx, expert)
                        : expert_slot_base(layer_idx, expert);
                } else {
                    exp_base_cache[(size_t)expert] = decode_expert_ptr(layer_idx, expert);
                }
            }
            for (int e : disk_pos) {
                bases_v[(size_t)e] = exp_base_cache[(size_t)verify_sel_pin_[(size_t)e]];
                miss_e.push_back(e);
            }
        } else {
            run_set(hit_e);
            if (!disk_unique.empty()) {
                std::vector<int32_t> dsel(disk_unique.size());
                for (size_t i = 0; i < disk_unique.size(); ++i) dsel[i] = disk_unique[i];
                prefetch_experts_host_decode(layer_idx, dsel.data(), (int)dsel.size());
                for (int expert : disk_unique) {
                    const int midx = layer_idx * E + expert;
                    const bool allow_p = !no_draft_promote || is_row0[expert];
                    uint8_t* b = (allow_p && admitted_v(midx))
                        ? (demote_v ? promote_expert_demote(layer_idx, expert)
                                    : expert_slot_base(layer_idx, expert))
                        : decode_expert_ptr(layer_idx, expert);
                    exp_base_cache[(size_t)expert] = b;
                }
                for (int e : disk_pos) {
                    bases_v[(size_t)e] = exp_base_cache[(size_t)verify_sel_pin_[(size_t)e]];
                    miss_e.push_back(e);
                }
            }
        }
        if (!miss_e.empty()) {
            if (!use_zc) {
                std::vector<int32_t> msel;
                msel.reserve(miss_e.size());
                std::vector<uint8_t> seen((size_t)E, 0);
                for (int e : miss_e) {
                    const int ex = verify_sel_pin_[(size_t)e];
                    if (!seen[(size_t)ex]) { seen[(size_t)ex] = 1; msel.push_back(ex); }
                }
                if (!in_prefill_) prefetch_experts_host_decode(layer_idx, msel.data(), (int)msel.size());
                for (int ex : msel) exp_base_cache[(size_t)ex] = expert_slot_base(layer_idx, ex);
                for (int e : miss_e)
                    bases_v[(size_t)e] = exp_base_cache[(size_t)verify_sel_pin_[(size_t)e]];
            }
            finish_expert_copies(layer_idx);
            run_set(miss_e);
        }
        cuda::moe_weighted_finalize_grouped_multi(dy_all, rw_dev, sdown, sg, out_batch, m, H, K, 0);
        return;
    }
    for (int t = 0; t < m; ++t) {
        const float* x_row = x_batch + (size_t)t * D_;
        float* out_row = out_batch + (size_t)t * D_;
        if (grouped) {
            cuda::MoeGateUpExpert gu[32];
            for (int k = 0; k < K; ++k) {
                uint8_t* base = bases[(size_t)t * K + k];
                auto u16 = [&](uint64_t off) { return reinterpret_cast<const uint16_t*>(base + off); };
                gu[k].gate_trellis = u16(L.gate_trellis);
                gu[k].gate_suh = u16(L.gate_suh);
                gu[k].gate_svh = u16(L.gate_svh);
                gu[k].up_trellis = u16(L.up_trellis);
                gu[k].up_suh = u16(L.up_suh);
                gu[k].up_svh = u16(L.up_svh);
            }
            float* gu_gate = alloc_f32((size_t)K * I);
            float* gu_up = alloc_f32((size_t)K * I);
            cuda::moe_gate_up_grouped(gu, K, kt_gu, nt_gu, 8, x_row, gu_gate, gu_up, I, exl3_ws_, 0);
            cuda::silu_mul_half(gu_gate, gu_up, gu_gate, K * I);
            float* dy_all = alloc_f32((size_t)K * H);
            cuda::MoeDownExpert dn[32];
            for (int k = 0; k < K; ++k) {
                uint8_t* base = bases[(size_t)t * K + k];
                auto u16 = [&](uint64_t off) { return reinterpret_cast<const uint16_t*>(base + off); };
                dn[k].down_trellis = u16(L.down_trellis);
                dn[k].down_suh = u16(L.down_suh);
                dn[k].down_svh = u16(L.down_svh);
                dn[k].x = gu_gate + (size_t)k * I;
                dn[k].y = dy_all + (size_t)k * H;
            }
            cuda::moe_down_grouped(dn, K, kt_d, nt_d, 4, exl3_ws_, 0);
            cuda::moe_weighted_finalize_grouped(dy_all, rw_dev + (size_t)t * K,
                                                sdown + (size_t)t * H, sg + (size_t)t, out_row, H, K);
        } else {
            float* routed = alloc_f32(H);
            cuda_ok(cudaMemset(routed, 0, H * sizeof(float)), "memset routed");
            for (int k = 0; k < K; ++k) {
                uint8_t* base = bases[(size_t)t * K + k];
                auto u16 = [&](uint64_t off) { return reinterpret_cast<const uint16_t*>(base + off); };
                float* gy = alloc_f32(I);
                gemv_exl3_ptrs(u16(L.gate_trellis), u16(L.gate_suh), u16(L.gate_svh), kt_gu, nt_gu,
                               64, x_row, gy, 1);
                float* uy = alloc_f32(I);
                gemv_exl3_ptrs(u16(L.up_trellis), u16(L.up_suh), u16(L.up_svh), kt_gu, nt_gu, 64,
                               x_row, uy, 1);
                cuda::silu_mul_half(gy, uy, gy, I);
                float* dy = alloc_f32(H);
                gemv_exl3_ptrs(u16(L.down_trellis), u16(L.down_suh), u16(L.down_svh), kt_d, nt_d, 64,
                               gy, dy, 0);
                cuda::weighted_add(routed, dy, verify_rw_pin_[(size_t)t * K + k], H);
            }
            cuda::moe_finalize(routed, sdown + (size_t)t * H, sg + (size_t)t, out_row, H);
        }
    }
}

void GpuModel::gemv_exl3_dense_rows(const Exl3Ref& r, const std::string& section, const float* x,
                                    int m, float* y, bool round_out) {
    if (!r.valid) throw std::runtime_error("invalid EXL3 ref");
    const int n_in = r.kt * 16, n_out = r.nt * 16;
    if (m <= 8) {
        if (m >= 2 && !exl3_multi_ws_) {
            exl3_multi_ws_bytes_ = cuda::exl3_gemv_workspace_bytes(8192, 8192, 8);
            cuda_ok(cudaMalloc(&exl3_multi_ws_, exl3_multi_ws_bytes_), "cudaMalloc exl3 multi ws");
            cuda_ok(cudaMemset(exl3_multi_ws_, 0, exl3_multi_ws_bytes_), "zero exl3 multi ws");
            vram_bytes_ += exl3_multi_ws_bytes_;
        }
        if (m >= 2 &&
            cuda::exl3_gemv_multi_exact(exl3_ptr(section, r.trellis_off),
                                        exl3_ptr(section, r.suh_off),
                                        exl3_ptr(section, r.svh_off), r.kt, r.nt, r.words16, x,
                                        n_in, y, n_out, m, exl3_multi_ws_, 0)) {
            if (round_out) cuda::round_half_f32(y, y, m * n_out);
            return;
        }
        for (int row = 0; row < m; ++row)
            gemv_exl3_ptrs(exl3_ptr(section, r.trellis_off), exl3_ptr(section, r.suh_off),
                           exl3_ptr(section, r.svh_off), r.kt, r.nt, r.words16,
                           x + (size_t)row * n_in, y + (size_t)row * n_out, round_out);
        return;
    }
    static const bool preh_on = []() {
        const char* e = std::getenv("XXQ_EXL3_PREH");
        return !(e && std::atoi(e) == 0);
    }();
    if (preh_on && m >= 16 && m <= 4096 && n_in >= 128 && n_out % 128 == 0) {
        const size_t need = (size_t)m * (size_t)n_in * 2;
        if (!exl3_preh_dev_ || exl3_preh_bytes_ < need) {
            if (exl3_preh_dev_) { cudaFree(exl3_preh_dev_); vram_bytes_ -= exl3_preh_bytes_; }
            size_t cap = 20ull * 1024ull * 1024ull;
            if (cap < need) cap = (need + 4095) & ~(size_t)4095;
            cuda_ok(cudaMalloc(&exl3_preh_dev_, cap), "cudaMalloc exl3 preh scratch");
            exl3_preh_bytes_ = cap;
            vram_bytes_ += cap;
        }
        if (cuda::exl3_gemv_rows_preh(exl3_ptr(section, r.trellis_off),
                                      exl3_ptr(section, r.suh_off),
                                      exl3_ptr(section, r.svh_off), r.kt, r.nt, r.words16, x,
                                      n_in, y, n_out, m, round_out, exl3_ws_, exl3_preh_dev_, 0))
            return;
    }
    cuda::exl3_gemv_rows(exl3_ptr(section, r.trellis_off), exl3_ptr(section, r.suh_off),
                         exl3_ptr(section, r.svh_off), r.kt, r.nt, r.words16, x, n_in, y, n_out, m,
                         round_out, exl3_ws_, 0);
}

bool GpuModel::gemv_exl3_dense_rows_gated_norm(const Exl3Ref& r, const std::string& section,
                                               const float* core, const float* gate,
                                               const void* norm_w, bool norm_bf16, int m, float* y,
                                               float eps, bool round_out, bool core_bf16) {
    if (!r.valid) return false;
    const int n_in = r.kt * 16, n_out = r.nt * 16;
    if (m < 16 || m > 4096 || n_in < 128 || n_out % 128 != 0) return false;
    const size_t need = (size_t)m * (size_t)n_in * 2;
    if (!exl3_preh_dev_ || exl3_preh_bytes_ < need) {
        if (exl3_preh_dev_) { cudaFree(exl3_preh_dev_); vram_bytes_ -= exl3_preh_bytes_; }
        size_t cap = 20ull * 1024ull * 1024ull;
        if (cap < need) cap = (need + 4095) & ~(size_t)4095;
        cuda_ok(cudaMalloc(&exl3_preh_dev_, cap), "cudaMalloc exl3 preh scratch fused");
        exl3_preh_bytes_ = cap;
        vram_bytes_ += cap;
    }
    return cuda::exl3_gemv_rows_preh_gated_norm(
        exl3_ptr(section, r.trellis_off), exl3_ptr(section, r.suh_off),
        exl3_ptr(section, r.svh_off), r.kt, r.nt, r.words16, core, gate, norm_w, norm_bf16, y,
        m, eps, round_out, exl3_ws_, exl3_preh_dev_, 0, core_bf16);
}

void GpuModel::hc_mix_verify(const HCWeights& hc, float* streams_batch, int m, bool combine,
                             float* post_batch, float* mixed_batch,
                             const float* apply_post, const float* apply_y,
                             const float* pre_normed) {
    const int hc_dim = H_ * D_;
    const int rank = (int)hc.down.shape[0];
    if ((int)hc.down.shape[1] != hc_dim) throw std::runtime_error("hc down shape");
    const float* normed_src = pre_normed;
    float* normed = nullptr;
    if (!normed_src) {
        normed = alloc_f32(m * hc_dim);
        if (apply_post && apply_y) {
            cuda::apply_and_rms_norm(streams_batch, apply_post, apply_y,
                                     tensor_dev_u16(hc.hc_norm), is_bf16(hc.hc_norm),
                                     normed, m, H_, D_, 1.0f, (float)W_.cfg.rms_norm_eps, 0);
        } else {
            cuda::rms_norm(streams_batch, tensor_dev_u16(hc.hc_norm), is_bf16(hc.hc_norm), normed,
                           m * H_, D_, H_, 1.0f, (float)W_.cfg.rms_norm_eps, 1, false);
        }
        normed_src = normed;
    }
    float* dm = alloc_f32(m * rank);
    if (combine && !hc.inject.valid) throw std::runtime_error("hc inject missing");
    if (m <= 8 && (hc_dim & 7) == 0 && (rank & 7) == 0 && H_ == 4 && (size_t)m * rank <= 4096) {
        cuda::hc_down_inject_multi(tensor_dev_u16(hc.down), is_bf16(hc.down),
                                   combine ? tensor_dev_u16(hc.inject) : nullptr,
                                   combine ? is_bf16(hc.inject) : false,
                                   normed_src, dm, post_batch, m, rank, H_, hc_dim, 0);
        cuda::hc_up_mixed_multi(tensor_dev_u16(hc.up), is_bf16(hc.up),
                                dm, normed_src, mixed_batch, m, rank, H_, D_, 0);
        return;
    }
    cuda::matvec_raw_rows(tensor_dev_u16(hc.down), is_bf16(hc.down), normed_src, m, hc_dim, dm, rank,
                          1, (float)H_);
    float* g = alloc_f32(m * hc_dim);
    cuda::matvec_raw_rows(tensor_dev_u16(hc.up), is_bf16(hc.up), dm, m, rank, g, hc_dim, 0, 0.0f);
    cuda::hc_mixed_batch(normed_src, g, mixed_batch, m, H_, D_, 0);
    if (combine) {
        float* dinj = alloc_f32(m * H_);
        cuda::matvec_raw_rows(tensor_dev_u16(hc.inject), is_bf16(hc.inject), normed_src, m, hc_dim,
                              dinj, H_, 0, 0.0f);
        cuda::hc_post_batch(dinj, post_batch, m, H_, 0);
    }
}

void GpuModel::hc_mix_prefill(const HCWeights& hc, const float* streams_batch, bool combine,
                              float* post_batch, float* mixed_batch, int m) {
    const int hc_dim = H_ * D_;
    const int rank = (int)hc.down.shape[0];
    if ((int)hc.down.shape[1] != hc_dim) throw std::runtime_error("hc down shape");
    static const bool hprof = std::getenv("XXQ_HC_PROFILE") != nullptr;
    auto hnow = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double h0=0,h1=0,h2=0,h3=0,h4=0,h5=0,h6=0;
    if (hprof) { cudaStreamSynchronize(0); h0 = hnow(); }
    const bool hc_tc_on = hc_tc_;
    static const bool hc_fp16_acc = std::getenv("XXQ_HC_FP16_ACC") != nullptr;
    if (hc_tc_on && H_ == 4 && D_ == 2048 && rank == 256 && hc_normed16_ && hc_down16_ &&
        hc_up16_ && hc_dm16_) {
        const bool down_bf = is_bf16(hc.down);
        const bool up_bf = is_bf16(hc.up);
        const void* down_raw = tensor_dev_ptr(hc.down);
        const void* up_raw = tensor_dev_ptr(hc.up);
        const void* down_ptr = down_raw;
        const void* up_ptr = up_raw;
        if (down_bf || ((uintptr_t)down_raw & 15u) != 0) {
            cuda::hc_tc_convert_weight(down_raw, down_bf, hc_down16_, 256 * 8192, 0);
            down_ptr = hc_down16_;
        }
        if (up_bf || ((uintptr_t)up_raw & 15u) != 0) {
            cuda::hc_tc_convert_weight(up_raw, up_bf, hc_up16_, 8192 * 256, 0);
            up_ptr = hc_up16_;
        }
        const void* winj = nullptr;
        bool wi_bf = false;
        if (combine) {
            if (!hc.inject.valid) throw std::runtime_error("hc inject missing");
            winj = tensor_dev_u16(hc.inject);
            wi_bf = is_bf16(hc.inject);
        }
        float* dinj_fused = combine ? alloc_f32(m * H_) : nullptr;
        const int kMaxSubM = 640;
        double t_rms = 0, t_down = 0, t_up = 0;
        for (int off = 0; off < m; off += kMaxSubM) {
            const int m_sub = std::min(kMaxSubM, m - off);
            const float* ssub = streams_batch + (size_t)off * H_ * D_;
            float* dinj_sub = combine ? (dinj_fused + (size_t)off * H_) : nullptr;
            double q0 = hprof ? hnow() : 0.0;
            cuda::hc_tc_rmsnorm_inject_half(ssub, m_sub, tensor_dev_u16(hc.hc_norm),
                                            is_bf16(hc.hc_norm), winj, wi_bf, hc_normed16_,
                                            dinj_sub, (float)W_.cfg.rms_norm_eps, 0);
            if (hprof) { cudaStreamSynchronize(0); double q1 = hnow(); t_rms += q1 - q0; q0 = q1; }
            cuda::hc_tc_down_silu(hc_normed16_, down_ptr, hc_dm16_, m_sub, hc_fp16_acc, 0);
            if (hprof) { cudaStreamSynchronize(0); double q1 = hnow(); t_down += q1 - q0; q0 = q1; }
            cuda::hc_tc_up_mixed(hc_dm16_, up_ptr, hc_normed16_,
                                 mixed_batch + (size_t)off * D_, m_sub, hc_fp16_acc, 0);
            if (hprof) { cudaStreamSynchronize(0); t_up += hnow() - q0; }
        }
        if (hprof)
            std::fprintf(stderr, "hcpf_parts[m=%d c=%d]: rms=%.4f down=%.4f up=%.4f\n", m,
                         combine ? 1 : 0, t_rms, t_down, t_up);
        if (combine) cuda::hc_post_batch(dinj_fused, post_batch, m, H_, 0);
        if (hprof) {
            cudaStreamSynchronize(0);
            h6 = hnow();
            std::fprintf(stderr, "hcpf_tc[m=%d c=%d]: total=%.5f\n", m, combine ? 1 : 0,
                         h6 - h0);
            std::fflush(stderr);
        }
        return;
    }
    float* normed = alloc_f32(m * hc_dim);
    float* dinj_fused = nullptr;
    static const bool hc_fuse_rms_inj = []() {
        const char* e = std::getenv("XXQ_HC_FUSE_RMS_INJ");
        return !(e && std::atoi(e) == 0);
    }();
    const bool do_rms_inj_fuse = hc_fuse_rms_inj && combine && hc.inject.valid && m >= 64 &&
                                 H_ == 4 && D_ == 2048 && rank == 256;
    if (do_rms_inj_fuse) {
        dinj_fused = alloc_f32(m * H_);
        cuda::hc_rmsnorm_inject_fused(streams_batch, tensor_dev_u16(hc.hc_norm),
                                      is_bf16(hc.hc_norm), tensor_dev_u16(hc.inject),
                                      is_bf16(hc.inject), normed, dinj_fused, m,
                                      (float)W_.cfg.rms_norm_eps, 0);
    } else {
        cuda::rms_norm(streams_batch, tensor_dev_u16(hc.hc_norm), is_bf16(hc.hc_norm), normed,
                       m * H_, D_, H_, 1.0f, (float)W_.cfg.rms_norm_eps, 1, false);
    }
    if (hprof) { cudaStreamSynchronize(0); h1 = hnow(); }
    float* dm = alloc_f32(m * rank);
    cuda::raw_gemm(tensor_dev_u16(hc.down), is_bf16(hc.down), normed, m, hc_dim, dm, rank, 0);
    if (hprof) { cudaStreamSynchronize(0); h2 = hnow(); }
    cuda::silu_div(dm, dm, m * rank, (float)H_);
    static const bool hc_fuse = []() {
        const char* e = std::getenv("XXQ_HC_FUSE");
        return !(e && std::atoi(e) == 0);
    }();
    if (hc_fuse && m >= 64 && rank == 256 && H_ == 4 && D_ == 2048) {
        cuda::raw_gemm_up_mixed(tensor_dev_u16(hc.up), is_bf16(hc.up), dm, normed, mixed_batch,
                                m, rank, H_, D_, 0);
        if (hprof) { cudaStreamSynchronize(0); h3 = hnow(); h4 = h3; }
    } else {
        float* g = alloc_f32(m * hc_dim);
        cuda::raw_gemm(tensor_dev_u16(hc.up), is_bf16(hc.up), dm, m, rank, g, hc_dim, 0);
        if (hprof) { cudaStreamSynchronize(0); h3 = hnow(); }
        cuda::hc_mixed_batch(normed, g, mixed_batch, m, H_, D_, 0);
        if (hprof) { cudaStreamSynchronize(0); h4 = hnow(); }
    }
    if (combine) {
        if (!hc.inject.valid) throw std::runtime_error("hc inject missing");
        float* dinj = dinj_fused;
        if (!dinj) {
            dinj = alloc_f32(m * H_);
            cuda::raw_gemm(tensor_dev_u16(hc.inject), is_bf16(hc.inject), normed, m, hc_dim, dinj,
                           H_, 0);
        }
        if (hprof) { cudaStreamSynchronize(0); h5 = hnow(); }
        cuda::hc_post_batch(dinj, post_batch, m, H_, 0);
        if (hprof) { cudaStreamSynchronize(0); h6 = hnow(); }
    } else if (hprof) { h5 = h4; h6 = h4; }
    if (hprof) {
        std::fprintf(stderr, "hcpf[m=%d c=%d]: rms=%.5f down=%.5f up=%.5f mixed=%.5f inject=%.5f post=%.5f total=%.5f\n",
                     m, combine?1:0, h1-h0, h2-h1, h3-h2, h4-h3, h5-h4, h6-h5, h6-h0);
        std::fflush(stderr);
    }
}

void GpuModel::apply_hc_mix_prefill(const HCWeights& hc, float* streams_batch,
                                   const float* post_in, const float* y_in, int m, float* post_out,
                                   float* mixed_out) {
    const int hc_dim = H_ * D_;
    const int rank = (int)hc.down.shape[0];
    if ((int)hc.down.shape[1] != hc_dim) throw std::runtime_error("hc down shape");
    static const bool hc_fp16_acc = std::getenv("XXQ_HC_FP16_ACC") != nullptr;
    if (hc_tc_ && H_ == 4 && D_ == 2048 && rank == 256 && hc_normed16_ && hc_down16_ &&
        hc_up16_ && hc_dm16_) {
        const bool down_bf = is_bf16(hc.down);
        const bool up_bf = is_bf16(hc.up);
        const void* down_raw = tensor_dev_ptr(hc.down);
        const void* up_raw = tensor_dev_ptr(hc.up);
        const void* down_ptr = down_raw;
        const void* up_ptr = up_raw;
        if (down_bf || ((uintptr_t)down_raw & 15u) != 0) {
            cuda::hc_tc_convert_weight(down_raw, down_bf, hc_down16_, 256 * 8192, 0);
            down_ptr = hc_down16_;
        }
        if (up_bf || ((uintptr_t)up_raw & 15u) != 0) {
            cuda::hc_tc_convert_weight(up_raw, up_bf, hc_up16_, 8192 * 256, 0);
            up_ptr = hc_up16_;
        }
        if (!hc.inject.valid) throw std::runtime_error("hc inject missing");
        const void* winj = tensor_dev_u16(hc.inject);
        const bool wi_bf = is_bf16(hc.inject);
        float* dinj_fused = alloc_f32(m * H_);
        const int kMaxSubM = 640;
        static const bool hprof2 = std::getenv("XXQ_HC_PROFILE") != nullptr;
        auto hnow2 = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        double t_rms2 = 0, t_down2 = 0, t_up2 = 0;
        for (int off = 0; off < m; off += kMaxSubM) {
            const int m_sub = std::min(kMaxSubM, m - off);
            double q0 = hprof2 ? hnow2() : 0.0;
            cuda::hc_tc_apply_rmsnorm_inject_half(
                streams_batch + (size_t)off * H_ * D_, post_in + (size_t)off * H_,
                y_in + (size_t)off * D_, m_sub, tensor_dev_u16(hc.hc_norm),
                is_bf16(hc.hc_norm), winj, wi_bf, hc_normed16_,
                dinj_fused + (size_t)off * H_, (float)W_.cfg.rms_norm_eps, 0);
            if (hprof2) { cudaStreamSynchronize(0); double q1 = hnow2(); t_rms2 += q1 - q0; q0 = q1; }
            cuda::hc_tc_down_silu(hc_normed16_, down_ptr, hc_dm16_, m_sub, hc_fp16_acc, 0);
            if (hprof2) { cudaStreamSynchronize(0); double q1 = hnow2(); t_down2 += q1 - q0; q0 = q1; }
            cuda::hc_tc_up_mixed(hc_dm16_, up_ptr, hc_normed16_,
                                 mixed_out + (size_t)off * D_, m_sub, hc_fp16_acc, 0);
            if (hprof2) { cudaStreamSynchronize(0); t_up2 += hnow2() - q0; }
        }
        if (hprof2)
            std::fprintf(stderr, "hcap_parts[m=%d]: rms=%.4f down=%.4f up=%.4f\n", m, t_rms2,
                         t_down2, t_up2);
        cuda::hc_post_batch(dinj_fused, post_out, m, H_, 0);
        return;
    }
    cuda::apply_streams_batch(streams_batch, post_in, y_in, m, H_, D_, 0);
    hc_mix_prefill(hc, streams_batch, true, post_out, mixed_out, m);
}

void GpuModel::gdn_layer_prefill(const LayerWeights& lw, LayerStateDev& ls,
                                 const float* mixed_batch, int m, float* out_batch) {
    static const bool gprof = std::getenv("XXQ_PREFILL_GDN_DETAIL") != nullptr;
    auto gnow = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double gt0 = gnow();
    const ModelConfig& cfg = W_.cfg;
    const int nk = cfg.linear_num_key_heads, nv = cfg.linear_num_value_heads;
    const int kd = cfg.linear_key_head_dim, vd = cfg.linear_value_head_dim;
    const int channels = 2 * nk * kd + nv * vd;
    const int zn = nv * vd;
    float* qkv = alloc_f32(m * channels);
    gemv_exl3_dense_rows(lw.gdn.in_qkv, "dense", mixed_batch, m, qkv, false);
    float* z = alloc_f32(m * zn);
    gemv_exl3_dense_rows(lw.gdn.in_z, "dense", mixed_batch, m, z, false);
    float* b = alloc_f32(m * nv);
    cuda::raw_gemm(tensor_dev_u16(lw.gdn.in_b), is_bf16(lw.gdn.in_b), mixed_batch, m, D_, b, nv, 0);
    float* a = alloc_f32(m * nv);
    cuda::raw_gemm(tensor_dev_u16(lw.gdn.in_a), is_bf16(lw.gdn.in_a), mixed_batch, m, D_, a, nv, 0);
    float* beta = alloc_f32(m * nv);
    float* gv = alloc_f32(m * nv);
    cuda::gdn_beta_g_batch(b, a, tensor_dev_u16(lw.gdn.dt_bias), tensor_dev_u16(lw.gdn.a_log), beta,
                           gv, m, nv, 0);
    if (gprof) cudaStreamSynchronize(0);
    double gt1 = gnow();
    static const bool gdn_wy_on = []() {
        const char* e = std::getenv("XXQ_GDN_WY");
        return !(e && std::atoi(e) == 0);
    }();
    static const bool gdn_fuse_out = []() {
        const char* e = std::getenv("XXQ_GDN_FUSE_OUT");
        return !(e && std::atoi(e) == 0);
    }();
    const bool use_wy_bf16 = kv_q8_ && gdn_wy_on && m >= 256 && kd == 128 && vd == 128;
    const bool pack_core = use_wy_bf16 && gdn_fuse_out && m >= 16 && m <= 4096 &&
                           lw.gdn.out_proj.valid;
    float* core = pack_core
        ? alloc_f32((int)(((size_t)m * (size_t)zn + 1) / 2))
        : alloc_f32((size_t)m * zn);
    double gt2 = gt1, gt3 = gt1;
    if (use_wy_bf16) {
        uint16_t* conv_packed = reinterpret_cast<uint16_t*>(
            alloc_f32((int)(((size_t)m * (size_t)channels + 1) / 2)));
        cuda::gdn_conv_chunk_bf16(qkv, tensor_dev_u16(lw.gdn.conv1d), ls.conv, conv_packed, m,
                                  channels, cfg.linear_conv_kernel_dim, 0);
        if (gprof) cudaStreamSynchronize(0);
        gt2 = gnow();
        float* qk_inv = alloc_f32((size_t)m * (size_t)nk * 2);
        cuda::gdn_norm_qk_inv_bf16(conv_packed, qk_inv, qk_inv + (size_t)m * nk, m, nk, nv, kd, 0);
        cuda::gdn_recurrence_chunk_wy_bf16(conv_packed, qk_inv, qk_inv + (size_t)m * nk, gv, beta,
                                           ls.gdn, core, m, nk, nv, kd, vd, pack_core, 0);
        if (gprof) cudaStreamSynchronize(0);
        gt3 = gnow();
    } else {
        float* conv_out = alloc_f32(m * channels);
        cuda::gdn_conv_chunk(qkv, tensor_dev_u16(lw.gdn.conv1d), ls.conv, conv_out, m, channels,
                             cfg.linear_conv_kernel_dim, 0);
        if (gprof) cudaStreamSynchronize(0);
        gt2 = gnow();
        if (kv_q8_ && gdn_wy_on && m >= 256)
            cuda::gdn_recurrence_chunk_wy(conv_out, gv, beta, ls.gdn, core, m, nk, nv, kd, vd, 0);
        else
            cuda::gdn_recurrence_chunk(conv_out, gv, beta, ls.gdn, core, m, nk, nv, kd, vd, 0);
        if (gprof) cudaStreamSynchronize(0);
        gt3 = gnow();
    }
    float* norm_half = nullptr;
    bool fused_out = false;
    if (kv_q8_ && gdn_fuse_out && m >= 16 && m <= 4096) {
        fused_out = gemv_exl3_dense_rows_gated_norm(
            lw.gdn.out_proj, "dense", core, z, tensor_dev_u16(lw.gdn.norm),
            is_bf16(lw.gdn.norm), m, out_batch, (float)cfg.rms_norm_eps, false, pack_core);
    }
    if (!fused_out) {
        if (pack_core) throw std::runtime_error("GDN packed core fallback unsupported");
        norm_half = alloc_f32(m * zn);
        cuda::gated_rms_norm_sigmoid(core, tensor_dev_u16(lw.gdn.norm), z, norm_half, m * nv, vd,
                                     (float)cfg.rms_norm_eps, 0);
    }
    if (gprof) cudaStreamSynchronize(0);
    double gt4 = gnow();
    if (!fused_out) gemv_exl3_dense_rows(lw.gdn.out_proj, "dense", norm_half, m, out_batch, false);
    if (gprof) {
        cudaStreamSynchronize(0);
        double gt5 = gnow();
        std::fprintf(stderr, "gdnpf[m=%d]: proj=%.5f conv=%.5f rec=%.5f norm=%.5f outproj=%.5f total=%.5f\n",
                     m, gt1 - gt0, gt2 - gt1, gt3 - gt2, gt4 - gt3, gt5 - gt4, gt5 - gt0);
    }
}

void GpuModel::start_ple_prefetch_chunk(const int64_t* tokens, int n, int64_t id0, int64_t id1) {
    if (!W_.has_ple || n <= 0) return;
    if (ple_pf_thread_.joinable()) ple_pf_thread_.join();
    const int num_heads = 16;
    const int row_bytes = (int)W_.source.ple_row_bytes;
    if (row_bytes != 66) throw std::runtime_error("PLE row bytes changed");
    const size_t need = (size_t)n * (size_t)num_heads * (size_t)row_bytes;
    if (ple_pf_buf_cap_ < need) {
        if (ple_pf_buf_) ::free(ple_pf_buf_);
        ple_pf_buf_ = nullptr;
        ple_pf_buf_cap_ = 0;
        void* p = nullptr;
        const size_t alloc = (need + 4095) / 4096 * 4096;
        if (posix_memalign(&p, 4096, alloc) != 0)
            throw std::runtime_error("PLE prefetch buffer allocation failed");
        ple_pf_buf_ = reinterpret_cast<uint8_t*>(p);
        ple_pf_buf_cap_ = alloc;
    }
    ple_pf_tokens_ = tokens;
    ple_pf_len_ = n;
    {
        std::lock_guard<std::mutex> lk(ple_pf_mu_);
        ple_pf_done_batches_ = 0;
        ple_pf_total_batches_ = (n + 4095) / 4096;
        ple_pf_error_ = false;
        ple_pf_error_msg_.clear();
    }
    ple_pf_thread_ = std::thread([this, tokens, n, id0, id1]() {
        try {
            const ModelConfig& cfg = W_.cfg;
            const int num_heads = 16;
            const int row_bytes = (int)W_.source.ple_row_bytes;
            struct PleRing {
                struct io_uring ring{};
                bool ok = false;
                PleRing() { ok = (io_uring_queue_init(1024, &ring, 0) == 0); }
                ~PleRing() { if (ok) io_uring_queue_exit(&ring); }
            };
            PleRing ring_holder;
            if (!ring_holder.ok)
                throw std::runtime_error("io_uring_queue_init failed for PLE prefetch");
            struct io_uring& ring = ring_holder.ring;
            struct PleReq { uint64_t off; uint32_t idx; };
            constexpr unsigned kQDepth = 1024;
            struct io_uring_cqe* cqes[kQDepth];
            int64_t hist0 = id0, hist1 = id1;
            int batch_index = 0;
            for (int b0 = 0; b0 < n; b0 += 4096, ++batch_index) {
                const int m = std::min(4096, n - b0);
                std::vector<PleReq> reqs;
                reqs.reserve((size_t)m * (size_t)num_heads);
                std::vector<int64_t> uids;
                for (int t = 0; t < m; ++t) {
                    const int64_t tok = tokens[b0 + t];
                    int64_t hist[3] = {hist0, hist1, tok};
                    ngram::compute_uids(hist, cfg.ngram_size, cfg.heads_per_ngram,
                                        W_.ple.aux.layer_multipliers.data(),
                                        W_.ple.aux.head_offsets.data(),
                                        W_.ple.aux.head_vocab_sizes.data(), cfg.eos_token_id, uids);
                    for (int h = 0; h < num_heads; ++h) {
                        const int64_t uid = uids[(size_t)h];
                        const uint64_t shard = (uint64_t)uid / W_.source.ple_rows_per_shard;
                        const uint64_t row = (uint64_t)uid % W_.source.ple_rows_per_shard;
                        const uint64_t off = W_.source.ple_row_offset((int)shard, row);
                        reqs.push_back({off,
                                        (uint32_t)((size_t)(b0 + t) * (size_t)num_heads + (size_t)h)});
                    }
                    hist0 = hist1;
                    hist1 = tok;
                }
                std::sort(reqs.begin(), reqs.end(), [](const PleReq& a, const PleReq& b) {
                    if (a.off != b.off) return a.off < b.off;
                    return a.idx < b.idx;
                });
                const int nreq = (int)reqs.size();
                int submitted = 0, completed = 0;
                while (completed < nreq) {
                    while (submitted < nreq && submitted - completed < (int)kQDepth) {
                        struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
                        if (!sqe) break;
                        const int i = submitted;
                        uint8_t* dst = ple_pf_buf_ + (size_t)reqs[(size_t)i].idx * (size_t)row_bytes;
                        io_uring_prep_read(sqe, W_.source.file_fd(W_.source.ple_file), dst,
                                           row_bytes, (off_t)reqs[(size_t)i].off);
                        io_uring_sqe_set_data64(sqe, (uint64_t)i);
                        submitted++;
                    }
                    if (submitted > completed) {
                        int r = io_uring_submit(&ring);
                        if (r < 0)
                            throw std::runtime_error("io_uring_submit failed for PLE prefetch");
                    }
                    struct io_uring_cqe* one = nullptr;
                    int c = io_uring_wait_cqe(&ring, &one);
                    if (c < 0)
                        throw std::runtime_error("io_uring_wait_cqe failed for PLE prefetch");
                    unsigned nr = io_uring_peek_batch_cqe(&ring, cqes, kQDepth);
                    if (nr == 0) {
                        if (one->res != row_bytes) {
                            io_uring_cqe_seen(&ring, one);
                            throw std::runtime_error("short PLE prefetch row read");
                        }
                        io_uring_cqe_seen(&ring, one);
                        completed++;
                    } else {
                        unsigned lim = nr < kQDepth ? nr : kQDepth;
                        for (unsigned i = 0; i < lim; ++i) {
                            struct io_uring_cqe* cq = cqes[i];
                            if (cq->res != row_bytes) {
                                for (unsigned j = 0; j < lim; ++j) io_uring_cqe_seen(&ring, cqes[j]);
                                throw std::runtime_error("short PLE prefetch row read");
                            }
                            io_uring_cqe_seen(&ring, cq);
                        }
                        completed += (int)lim;
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(ple_pf_mu_);
                    ple_pf_done_batches_ = batch_index + 1;
                }
                ple_pf_cv_.notify_all();
            }
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(ple_pf_mu_);
            ple_pf_error_ = true;
            ple_pf_error_msg_ = e.what();
            ple_pf_cv_.notify_all();
        } catch (...) {
            std::lock_guard<std::mutex> lk(ple_pf_mu_);
            ple_pf_error_ = true;
            ple_pf_error_msg_ = "unknown PLE prefetch error";
            ple_pf_cv_.notify_all();
        }
    });
}

void GpuModel::wait_ple_prefetch_chunk() {
    if (ple_pf_thread_.joinable()) ple_pf_thread_.join();
    if (ple_pf_error_) {
        const std::string msg = ple_pf_error_msg_;
        ple_pf_error_ = false;
        throw std::runtime_error("PLE prefetch failed: " + msg);
    }
}

void GpuModel::ple_prepare_emb_batch(const int64_t* tokens, int m, float* emb_dev) {
    static const bool pprof = std::getenv("XXQ_PLE_PROFILE") != nullptr;
    auto pnow = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double pt0 = pprof ? pnow() : 0.0, pt_uid = 0, pt_sort = 0, pt_read = 0, pt_decode = 0, pt_h2d = 0;
    const ModelConfig& cfg = W_.cfg;
    const int num_heads = 16;
    const int row_bytes = (int)W_.source.ple_row_bytes;
    if (row_bytes != 66) throw std::runtime_error("PLE row bytes changed");
    const int total_rows = m * num_heads;
    if (ple_pf_tokens_ && tokens >= ple_pf_tokens_ &&
        tokens + (size_t)m <= ple_pf_tokens_ + (size_t)ple_pf_len_ && ple_pf_buf_) {
        const size_t rel = (size_t)(tokens - ple_pf_tokens_);
        if (rel % 4096 == 0 && m <= 12288 && total_rows <= (int)ple_ident_map_rows_) {
            const int bi = (int)(rel / 4096);
            const int last_bi = (int)((rel + (size_t)m - 1) / 4096);
            {
                std::unique_lock<std::mutex> lk(ple_pf_mu_);
                ple_pf_cv_.wait(lk, [&]() {
                    return ple_pf_done_batches_ > last_bi || ple_pf_error_;
                });
                if (ple_pf_error_) {
                    const std::string msg = ple_pf_error_msg_;
                    lk.unlock();
                    throw std::runtime_error("PLE prefetch failed: " + msg);
                }
            }
            if (m == 1) {
                ple_ids_[0] = ple_ids_[1];
                ple_ids_[1] = tokens[0];
            } else if (m >= 2) {
                ple_ids_[0] = tokens[m - 2];
                ple_ids_[1] = tokens[m - 1];
            }
            const int saved_arena = (int)arena_used_;
            const size_t raw_bytes = (size_t)total_rows * (size_t)row_bytes;
            uint16_t* raw_dev = reinterpret_cast<uint16_t*>(
                alloc_f32((int)((raw_bytes + 3) / 4)));
            const uint8_t* src = ple_pf_buf_ + rel * (size_t)num_heads * (size_t)row_bytes;
            cuda_ok(cudaMemcpy(raw_dev, src, raw_bytes, cudaMemcpyHostToDevice),
                    "ple prefetch rows h2d");
            cuda::ple_decode_rows(raw_dev, ple_ident_map_dev_, ple_mul1_dev_,
                                  ple_head_bias_dev_, emb_dev, total_rows, row_bytes, num_heads, 0);
            arena_used_ = saved_arena;
            if (pprof) {
                double n = pnow();
                std::fprintf(stderr,
                             "pleprep[m=%d pf_batch=%d]: uid=%.4f sort=%.4f read=%.4f decode=%.4f copyh2d=%.4f total=%.4f\n",
                             m, bi, 0.0, 0.0, 0.0, n - pt0, 0.0, n - pt0);
            }
            return;
        }
    }
    std::vector<int64_t> a_ids((size_t)total_rows);
    int64_t id0 = ple_ids_[0], id1 = ple_ids_[1];
    for (int t = 0; t < m; ++t) {
        const int64_t tok = tokens[t];
        int64_t hist[3] = {id0, id1, tok};
        std::vector<int64_t> uids;
        ngram::compute_uids(hist, cfg.ngram_size, cfg.heads_per_ngram,
                            W_.ple.aux.layer_multipliers.data(), W_.ple.aux.head_offsets.data(),
                            W_.ple.aux.head_vocab_sizes.data(), cfg.eos_token_id, uids);
        for (int h = 0; h < num_heads; ++h) a_ids[(size_t)t * num_heads + h] = uids[(size_t)h];
        id0 = id1;
        id1 = tok;
    }
    ple_ids_[0] = id0;
    ple_ids_[1] = id1;
    if (pprof) { double n = pnow(); pt_uid = n - pt0; pt0 = n; }

    struct PleReq { uint64_t off; int head; int idx; };
    std::vector<PleReq> reqs;
    reqs.reserve((size_t)total_rows);
    for (int idx = 0; idx < total_rows; ++idx) {
        const int64_t uid = a_ids[(size_t)idx];
        const uint64_t shard = (uint64_t)uid / W_.source.ple_rows_per_shard;
        const uint64_t row = (uint64_t)uid % W_.source.ple_rows_per_shard;
        reqs.push_back({W_.source.ple_row_offset((int)shard, row), idx % num_heads, idx});
    }
    std::sort(reqs.begin(), reqs.end(), [](const PleReq& a, const PleReq& b) {
        if (a.off != b.off) return a.off < b.off;
        if (a.head != b.head) return a.head < b.head;
        return a.idx < b.idx;
    });
    std::vector<uint64_t> uniq_off;
    std::vector<int> uniq_head;
    std::vector<int> row_to_uniq((size_t)total_rows);
    uniq_off.reserve((size_t)total_rows);
    uniq_head.reserve((size_t)total_rows);
    for (const auto& r : reqs) {
        if (uniq_off.empty() || r.off != uniq_off.back() || r.head != uniq_head.back()) {
            uniq_off.push_back(r.off);
            uniq_head.push_back(r.head);
        }
        row_to_uniq[(size_t)r.idx] = (int)uniq_off.size() - 1;
    }
    const int n_unique = (int)uniq_off.size();
    if (pprof) { double n = pnow(); pt_sort = n - pt0; pt0 = n; }
    std::vector<uint8_t> rows_raw((size_t)n_unique * (size_t)row_bytes);

    struct PleRing {
        struct io_uring ring{};
        bool ok = false;
        PleRing() { ok = (io_uring_queue_init(1024, &ring, 0) == 0); }
        ~PleRing() { if (ok) io_uring_queue_exit(&ring); }
    };
    static PleRing ring_holder;
    if (!ring_holder.ok) throw std::runtime_error("io_uring_queue_init failed for PLE batch");
    struct io_uring& ring = ring_holder.ring;
    constexpr unsigned kQDepth = 1024;
    int submitted = 0, completed = 0;
    struct io_uring_cqe* cqes[kQDepth];
    while (completed < n_unique) {
        while (submitted < n_unique && submitted - completed < (int)kQDepth) {
            struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
            if (!sqe) break;
            uint8_t* dst = rows_raw.data() + (size_t)submitted * (size_t)row_bytes;
            io_uring_prep_read(sqe, W_.source.file_fd(W_.source.ple_file), dst, row_bytes,
                               (off_t)uniq_off[(size_t)submitted]);
            io_uring_sqe_set_data64(sqe, (uint64_t)submitted);
            submitted++;
        }
        if (submitted > completed) {
            int r = io_uring_submit(&ring);
            if (r < 0) throw std::runtime_error("io_uring_submit failed for PLE batch");
        }
        // Wait once, then harvest all ready completions in one batch.
        struct io_uring_cqe* one = nullptr;
        int c = io_uring_wait_cqe(&ring, &one);
        if (c < 0) throw std::runtime_error("io_uring_wait_cqe failed for PLE batch");
        unsigned nr = io_uring_peek_batch_cqe(&ring, cqes, kQDepth);
        if (nr == 0) {
            if (one->res != row_bytes) {
                io_uring_cqe_seen(&ring, one);
                throw std::runtime_error("short PLE ngram row read");
            }
            io_uring_cqe_seen(&ring, one);
            completed++;
        } else {
            unsigned lim = nr < kQDepth ? nr : kQDepth;
            for (unsigned i = 0; i < lim; ++i) {
                struct io_uring_cqe* cq = cqes[i];
                if (cq->res != row_bytes) {
                    for (unsigned j = 0; j < lim; ++j) io_uring_cqe_seen(&ring, cqes[j]);
                    throw std::runtime_error("short PLE ngram row read");
                }
                io_uring_cqe_seen(&ring, cq);
            }
            completed += (int)lim;
        }
    }
    if (pprof) { double n = pnow(); pt_read = n - pt0; pt0 = n; }
    // Decode the unique rows on the GPU and scatter directly into emb_dev [m][16][128].
    const int saved_arena = (int)arena_used_;
    const size_t raw_bytes = (size_t)n_unique * (size_t)row_bytes;
    uint16_t* raw_dev = reinterpret_cast<uint16_t*>(alloc_f32((int)((raw_bytes + 3) / 4)));
    int32_t* map_dev = reinterpret_cast<int32_t*>(alloc_f32(total_rows));
    cuda_ok(cudaMemcpyAsync(raw_dev, rows_raw.data(), raw_bytes, cudaMemcpyHostToDevice, 0),
             "ple raw rows h2d");
    cuda_ok(cudaMemcpyAsync(map_dev, row_to_uniq.data(), (size_t)total_rows * sizeof(int32_t),
                            cudaMemcpyHostToDevice, 0), "ple row map h2d");
    cuda::ple_decode_rows(raw_dev, map_dev, ple_mul1_dev_, ple_head_bias_dev_, emb_dev, total_rows,
                          row_bytes, num_heads, 0);
    arena_used_ = saved_arena;
    if (pprof) {
        double n = pnow(); pt_decode = n - pt0; pt_h2d = 0;
        std::fprintf(stderr, "pleprep[m=%d uniq=%d]: uid=%.4f sort=%.4f read=%.4f decode=%.4f copyh2d=%.4f total=%.4f\n",
                     m, n_unique, pt_uid, pt_sort, pt_read, pt_decode, pt_h2d, n - (pt0 - (pt_uid+pt_sort+pt_read+pt_decode)));
    }
}

void GpuModel::ple_prefill(const float* ple_emb, int m, float* streams_batch,
                           float* normed_out) {
    const ModelConfig& cfg = W_.cfg;
    const int hc_dim = H_ * D_;
    float* key_all = alloc_f32(m * hc_dim);
    cuda::raw_gemm(tensor_dev_u16(W_.ple.key_proj), is_bf16(W_.ple.key_proj), ple_emb, m,
                   cfg.ple_embed_dim, key_all, hc_dim, 0);
    cuda::round_half_f32(key_all, key_all, m * hc_dim);
    float* value_all = alloc_f32(m * D_);
    cuda::raw_gemm(tensor_dev_u16(W_.ple.value_proj), is_bf16(W_.ple.value_proj), ple_emb, m,
                   cfg.ple_embed_dim, value_all, D_, 0);
    cuda::round_half_f32(value_all, value_all, m * D_);
    const float eps = (float)cfg.rms_norm_eps;
    float* key_n = alloc_f32(m * hc_dim);
    cuda::rms_norm(key_all, tensor_dev_u16(W_.ple.norm_key), is_bf16(W_.ple.norm_key), key_n,
                   m * H_, D_, H_, 1.0f, eps, 0, false);
    float* query_n = alloc_f32(m * hc_dim);
    cuda::rms_norm(streams_batch, tensor_dev_u16(W_.ple.norm_query),
                   is_bf16(W_.ple.norm_query), query_n, m * H_, D_, H_, 1.0f, eps, 0, false);
    float* gated = alloc_f32(m * hc_dim);
    cuda::ple_gate_batch(key_n, query_n, value_all, gated, m, H_, D_,
                         1.0f / std::sqrt((float)D_));
    float* normed = alloc_f32(m * hc_dim);
    cuda::rms_norm(gated, tensor_dev_u16(W_.ple.norm_conv), is_bf16(W_.ple.norm_conv), normed,
                   m * H_, D_, H_, 1.0f, eps, 0, true);
    if (normed_out) {
        cuda_ok(cudaMemcpyAsync(normed_out, normed, (size_t)m * hc_dim * sizeof(float),
                                cudaMemcpyDeviceToDevice, 0), "capture ple normed");
    }
    const int win = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
    cuda::ple_conv_chunk(tensor_dev_u16(W_.ple.conv1d), ple_conv_state_, normed, gated,
                         streams_batch, m, hc_dim, win, cfg.ngram_size);
}

void GpuModel::ple_prefill_exact(const float* ple_emb, int m, float* streams_batch,
                                 float* normed_out) {
    const ModelConfig& cfg = W_.cfg;
    const int hc_dim = H_ * D_;
    const int win = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
    const size_t base = arena_used_;
    for (int t = 0; t < m; ++t) {
        arena_used_ = base;
        const float* emb = ple_emb + (size_t)t * cfg.ple_embed_dim;
        float* streams = streams_batch + (size_t)t * hc_dim;
        float* key = alloc_f32(hc_dim);
        cuda::matvec_raw_fast(tensor_dev_u16(W_.ple.key_proj), is_bf16(W_.ple.key_proj), emb, key,
                              hc_dim, cfg.ple_embed_dim);
        cuda::round_half_f32(key, key, hc_dim);
        float* value = alloc_f32(D_);
        cuda::matvec_raw_fast(tensor_dev_u16(W_.ple.value_proj), is_bf16(W_.ple.value_proj), emb,
                              value, D_, cfg.ple_embed_dim);
        cuda::round_half_f32(value, value, D_);
        float* key_n = alloc_f32(hc_dim);
        cuda::rms_norm(key, tensor_dev_u16(W_.ple.norm_key), is_bf16(W_.ple.norm_key), key_n, H_, D_,
                       H_, 1.0f, (float)cfg.rms_norm_eps, 0, false);
        float* query_n = alloc_f32(hc_dim);
        cuda::rms_norm(streams, tensor_dev_u16(W_.ple.norm_query), is_bf16(W_.ple.norm_query),
                       query_n, H_, D_, H_, 1.0f, (float)cfg.rms_norm_eps, 0, false);
        float* gated = alloc_f32(hc_dim);
        cuda::ple_gate(key_n, query_n, value, gated, H_, D_, 1.0f / std::sqrt((float)D_));
        float* normed = alloc_f32(hc_dim);
        cuda::rms_norm(gated, tensor_dev_u16(W_.ple.norm_conv), is_bf16(W_.ple.norm_conv), normed, H_,
                       D_, H_, 1.0f, (float)cfg.rms_norm_eps, 0, true);
        if (normed_out) {
            cuda_ok(cudaMemcpyAsync(normed_out + (size_t)t * hc_dim, normed,
                                    (size_t)hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, 0),
                     "capture ple normed exact");
        }
        cuda::ple_conv_step(tensor_dev_u16(W_.ple.conv1d), ple_conv_state_, normed, gated, streams,
                            hc_dim, win, cfg.ngram_size);
    }
    arena_used_ = base;
}

void GpuModel::ensure_prefill_kv(int64_t tokens) {
    if (tokens <= pref_kv_cap_) return;
    const int64_t new_cap = std::max<int64_t>(tokens, pref_kv_cap_ + 16384);
    const size_t per_tok = kv_token_bytes();
    const size_t total = (size_t)new_cap * per_tok;
    const size_t old_total = (size_t)pref_kv_cap_ * per_tok;
    {
        size_t free_b = 0, total_b = 0;
        cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo prefill kv");
        const size_t need = total > old_total ? total - old_total : 0;
        if (need + (100ull << 20) > free_b) {
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "prefill KV staging needs %.0f MiB but only %.0f MiB VRAM is free; "
                          "use a smaller max-context or the token-loop decode path",
                          need / (1024.0 * 1024.0), free_b / (1024.0 * 1024.0));
            throw std::runtime_error(msg);
        }
    }
    if (pref_k_) { cudaFree(pref_k_); pref_k_ = nullptr; }
    if (pref_v_) { cudaFree(pref_v_); pref_v_ = nullptr; }
    if (pref_kq_) { cudaFree(pref_kq_); pref_kq_ = nullptr; }
    if (pref_vq_) { cudaFree(pref_vq_); pref_vq_ = nullptr; }
    if (pref_kqs_) { cudaFree(pref_kqs_); pref_kqs_ = nullptr; }
    if (pref_vqs_) { cudaFree(pref_vqs_); pref_vqs_ = nullptr; }
    if (kv_q8_) {
        const size_t data_b = (size_t)new_cap * (size_t)kv_dim_;
        const size_t sc_b = (size_t)new_cap * (size_t)kv_scale_count_ * sizeof(uint16_t);
        cuda_ok(cudaMalloc(&pref_kq_, data_b), "cudaMalloc pref kq");
        cuda_ok(cudaMalloc(&pref_vq_, data_b), "cudaMalloc pref vq");
        cuda_ok(cudaMalloc(&pref_kqs_, sc_b), "cudaMalloc pref kqs");
        cuda_ok(cudaMalloc(&pref_vqs_, sc_b), "cudaMalloc pref vqs");
    } else {
        const size_t bytes = (size_t)new_cap * (size_t)kv_dim_ * sizeof(uint16_t);
        cuda_ok(cudaMalloc(&pref_k_, bytes), "cudaMalloc pref k");
        cuda_ok(cudaMalloc(&pref_v_, bytes), "cudaMalloc pref v");
    }
    vram_bytes_ = vram_bytes_ + total - old_total;
    pref_kv_cap_ = new_cap;
}

void GpuModel::free_prefill_kv() {
    const size_t old_total = (size_t)pref_kv_cap_ * kv_token_bytes();
    if (pref_k_) { cudaFree(pref_k_); pref_k_ = nullptr; }
    if (pref_v_) { cudaFree(pref_v_); pref_v_ = nullptr; }
    if (pref_kq_) { cudaFree(pref_kq_); pref_kq_ = nullptr; }
    if (pref_vq_) { cudaFree(pref_vq_); pref_vq_ = nullptr; }
    if (pref_kqs_) { cudaFree(pref_kqs_); pref_kqs_ = nullptr; }
    if (pref_vqs_) { cudaFree(pref_vqs_); pref_vqs_ = nullptr; }
    vram_bytes_ -= old_total;
    pref_kv_cap_ = 0;
}

void GpuModel::qsa_layer_prefill(const LayerWeights& lw, LayerStateDev& ls,
                                 const float* mixed_batch, int m, int64_t pos0, float* out_batch,
                                 bool load_prior_kv, bool force_long) {
    static const bool qprof = std::getenv("XXQ_PREFILL_QSA_DETAIL") != nullptr;
    auto qnow = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double qt0 = qnow(), qt_proj = 0, qt_loop = 0, qt_attn_batch = 0, qt_out = 0, qt_disk_sync = 0, qt_disk_append = 0;
    static const bool qlprof = std::getenv("XXQ_QSA_LOOP_PROFILE") != nullptr;
    double lsc = 0, ltk = 0, lex = 0;
    const ModelConfig& cfg = W_.cfg;
    const int qh = cfg.num_attention_heads, kvh = cfg.num_key_value_heads, hd = cfg.head_dim;
    const int qdim = qh * hd, kvdim = kvh * hd;
    const int ih = cfg.indexer_n_heads, id = cfg.indexer_head_dim;
    const int cr = cfg.indexer_compress_ratio;
    const float eps = (float)cfg.rms_norm_eps;
    const int layer_idx = (int)(&ls - state_dev_.data());
    const int slot = qsa_slot_.at(layer_idx);
    const bool long_ctx = force_long || (pos0 + m > gpu_kv_cap_);
    std::jthread qsa_load_thread;
    std::exception_ptr qsa_load_exc = nullptr;
    if (qprof) cudaStreamSynchronize(0);
    if (long_ctx) {
        ensure_prefill_kv(pos0 + m);
        if (load_prior_kv && pos0 > 0) {
            const int64_t step = 4096;
            if (kv_q8_) {
                const size_t per_tok = kv_token_bytes();
                const size_t per_buf = (size_t)step * per_tok;
                if (qsa_load_pin_bytes_ < 2 * per_buf) {
                    for (int i = 0; i < 2; ++i) {
                        if (qsa_load_ev_[i]) cudaEventSynchronize(qsa_load_ev_[i]);
                    }
                    if (qsa_load_pin_) cudaFreeHost(qsa_load_pin_);
                    qsa_load_pin_ = nullptr;
                    qsa_load_pin_bytes_ = 0;
                    uint8_t* pin = nullptr;
                    cuda_ok(cudaHostAlloc(&pin, 2 * per_buf, cudaHostAllocDefault),
                             "cudaHostAlloc qsa load staging");
                    qsa_load_pin_ = pin;
                    qsa_load_pin_bytes_ = 2 * per_buf;
                }
                for (int i = 0; i < 2; ++i) {
                    if (!qsa_load_ev_[i])
                        cuda_ok(cudaEventCreateWithFlags(&qsa_load_ev_[i], cudaEventDisableTiming),
                                 "create qsa load event");
                }
                if (!qsa_load_done_ev_)
                    cuda_ok(cudaEventCreateWithFlags(&qsa_load_done_ev_, cudaEventDisableTiming),
                             "create qsa load done event");
                const size_t data_step = (size_t)step * (size_t)kvdim;
                const size_t scale_step = (size_t)step * (size_t)kv_scale_count_;
                if (!qsa_load_stream_) {
                    int least_pri = 0, greatest_pri = 0;
                    cudaError_t pe = cudaDeviceGetStreamPriorityRange(&least_pri, &greatest_pri);
                    if (pe != cudaSuccess) { (void)cudaGetLastError(); greatest_pri = 0; }
                    cuda_ok(cudaStreamCreateWithPriority(&qsa_load_stream_, cudaStreamNonBlocking,
                                                         greatest_pri),
                             "create qsa load stream");
                }
                cudaStream_t qstream = qsa_load_stream_;
                qsa_load_thread = std::jthread(
                    [this, &qsa_load_exc, slot, pos0, step, per_buf, data_step, scale_step,
                     kvdim, qstream]() {
                        try {
                            int step_idx = 0;
                            for (int64_t t0 = 0; t0 < pos0; t0 += step, ++step_idx) {
                                const int n = (int)std::min<int64_t>(step, pos0 - t0);
                                const int b = step_idx & 1;
                                if (step_idx >= 2)
                                    cuda_ok(cudaEventSynchronize(qsa_load_ev_[b]),
                                            "wait qsa load staging");
                                uint8_t* bp = qsa_load_pin_ + (size_t)b * per_buf;
                                int8_t* hk = reinterpret_cast<int8_t*>(bp);
                                int8_t* hv = hk + data_step;
                                uint16_t* hks = reinterpret_cast<uint16_t*>(hv + data_step);
                                uint16_t* hvs = hks + scale_step;
                                kv_.read_sequential_q8(slot, t0, n, hk, hv, hks, hvs);
                                cuda_ok(cudaMemcpyAsync(pref_kq_ + (size_t)t0 * kvdim, hk,
                                                        (size_t)n * kvdim,
                                                        cudaMemcpyHostToDevice, qstream),
                                         "prefill q8 ctx k h2d");
                                cuda_ok(cudaMemcpyAsync(pref_vq_ + (size_t)t0 * kvdim, hv,
                                                        (size_t)n * kvdim,
                                                        cudaMemcpyHostToDevice, qstream),
                                         "prefill q8 ctx v h2d");
                                cuda_ok(cudaMemcpyAsync(pref_kqs_ + (size_t)t0 * kv_scale_count_,
                                                        hks,
                                                        (size_t)n * kv_scale_count_ *
                                                            sizeof(uint16_t),
                                                        cudaMemcpyHostToDevice, qstream),
                                         "prefill q8 ctx ks h2d");
                                cuda_ok(cudaMemcpyAsync(pref_vqs_ + (size_t)t0 * kv_scale_count_,
                                                        hvs,
                                                        (size_t)n * kv_scale_count_ *
                                                            sizeof(uint16_t),
                                                        cudaMemcpyHostToDevice, qstream),
                                         "prefill q8 ctx vs h2d");
                                cuda_ok(cudaEventRecord(qsa_load_ev_[b], qstream),
                                         "record qsa load staging");
                            }
                            cuda_ok(cudaEventRecord(qsa_load_done_ev_, qstream),
                                     "record qsa load done");
                        } catch (...) {
                            qsa_load_exc = std::current_exception();
                        }
                    });
            } else {
                std::vector<uint16_t> hk((size_t)step * kvdim), hv((size_t)step * kvdim);
                for (int64_t t0 = 0; t0 < pos0; t0 += step) {
                    const int n = (int)std::min<int64_t>(step, pos0 - t0);
                    kv_.read_sequential(slot, t0, n, hk.data(), hv.data());
                    cuda_ok(cudaMemcpyAsync(pref_k_ + (size_t)t0 * kvdim, hk.data(),
                                            (size_t)n * kvdim * sizeof(uint16_t),
                                            cudaMemcpyHostToDevice, 0),
                             "prefill ctx k h2d");
                    cuda_ok(cudaMemcpyAsync(pref_v_ + (size_t)t0 * kvdim, hv.data(),
                                            (size_t)n * kvdim * sizeof(uint16_t),
                                            cudaMemcpyHostToDevice, 0),
                             "prefill ctx v h2d");
                }
            }
            if (!kv_q8_) cuda_ok(cudaStreamSynchronize(0), "prefill ctx sync");
        }
    }
    // Batched two-pass attention is used for all prefill chunks. Each query attends to at most
    // 2051 tokens (dense visible <=2051 or sparse top-512 blocks*4 + tail<=3), fitting nmax=2060.
    const int nmax = 2060;
    const bool batch_attn = (m >= 1);
    const bool chunk_may_sparse = (pos0 + (int64_t)m > (int64_t)cfg.indexer_sparse_threshold);
    if (qprof) cudaStreamSynchronize(0);

    float* qk_all = alloc_f32(m * (ih + 1) * id);
    gemv_exl3_dense_rows(lw.qsa.index_qk, "dense", mixed_batch, m, qk_all, true);
    float* qg_all = alloc_f32(m * qh * 2 * hd);
    gemv_exl3_dense_rows(lw.qsa.q_proj, "dense", mixed_batch, m, qg_all, true);
    float* kp_all = alloc_f32(m * kvdim);
    gemv_exl3_dense_rows(lw.qsa.k_proj, "dense", mixed_batch, m, kp_all, true);
    float* vp_all = alloc_f32(m * kvdim);
    gemv_exl3_dense_rows(lw.qsa.v_proj, "dense", mixed_batch, m, vp_all, true);
    if (qprof) { cudaStreamSynchronize(0); qt_proj = qnow() - qt0; }
    double ql0 = qnow();
    float* o_pre_all = alloc_f32(m * qdim);
    int32_t* idx_all = nullptr;
    float* qrope_all = nullptr;
    float* gg_all = nullptr;
    float* attn_probs = nullptr;
    float* attn_probs_half = nullptr;
    int32_t* ntok_dev = nullptr;
    std::vector<int32_t> ntok_host;
    float* qidx_all = nullptr;
    if (batch_attn) {
        if (chunk_may_sparse) {
            idx_all = reinterpret_cast<int32_t*>(alloc_f32((size_t)m * nmax));
            qidx_all = alloc_f32((size_t)m * ih * id);
        }
        qrope_all = alloc_f32((size_t)m * qdim);
        gg_all = alloc_f32((size_t)m * qdim);
        attn_probs = alloc_f32((size_t)std::min(m, 128) * qh * nmax);
        attn_probs_half = alloc_f32((size_t)std::min(m, 128) * qh * nmax / 2);
        ntok_dev = reinterpret_cast<int32_t*>(alloc_f32(m));
        ntok_host.assign((size_t)m, 0);
    }
    const int base = (int)arena_used_;
    if (cfg.rotary_dim != 64) throw std::runtime_error("qsa batch prep expects rotary_dim 64");
    int nd = 0;
    while (nd < m && (pos0 + nd + 1) <= cfg.indexer_sparse_threshold) ++nd;
    for (int t = 0; t < m; ++t) {
        const int64_t visible = pos0 + t + 1;
        if (t >= nd) {
            const int64_t nb = visible / cr;
            if ((uint64_t)nb > pooled_blocks_cap_)
                throw std::runtime_error("QSA pooled nb capacity");
            const int ksel = (int)std::min<int64_t>(cfg.indexer_block_topk, nb);
            ntok_host[(size_t)t] = (int32_t)((int64_t)ksel * cr + (visible - nb * cr));
        } else {
            ntok_host[(size_t)t] = (int32_t)visible;
        }
    }
    const int64_t bi_first = pos0 / cr;
    const int64_t nb_done = (pos0 + (int64_t)m) / cr - pos0 / cr;
    const int64_t bi_last = bi_first + nb_done - 1;
    if (nb_done > 0 && (uint64_t)bi_last >= pooled_blocks_cap_)
        throw std::runtime_error("QSA pooled capacity exceeded");
    const int qk_stride = (ih + 1) * id;
    const size_t raw_bytes = (size_t)cr * id * sizeof(uint16_t);
    uint8_t* raw_old = nullptr;
    if (nb_done > 0) {
        raw_old = reinterpret_cast<uint8_t*>(alloc_f32((int)((raw_bytes + 3) / 4)));
        cuda_ok(cudaMemcpyAsync(raw_old, ls.raw_block, raw_bytes, cudaMemcpyDeviceToDevice, 0),
                "qsa raw snapshot");
    }
    cuda::qsa_raw_tail(qk_all, ls.raw_block, pos0, m, cr, qk_stride, ih, 0);
    if (nb_done > 0) {
        cuda::qsa_pool_batch(qk_all, raw_old, tensor_dev_u16(lw.qsa.k_layernorm),
                             is_bf16(lw.qsa.k_layernorm), ls.pooled, pos0, bi_first, nb_done,
                             qk_stride, ih, eps, inv_freq_dev_, mrope_ptr(), 0);
    }
    cuda::qsa_q_prep_batch(qg_all, qrope_all, gg_all, tensor_dev_u16(lw.qsa.q_norm),
                           is_bf16(lw.qsa.q_norm), pos0, m, qh, eps, inv_freq_dev_, mrope_ptr(), 0);
    if (kv_q8_) {
        const size_t th_bytes = (size_t)m * (size_t)kvdim * sizeof(uint16_t);
        uint16_t* tmp_kh = reinterpret_cast<uint16_t*>(alloc_f32((int)((th_bytes + 3) / 4)));
        uint16_t* tmp_vh = reinterpret_cast<uint16_t*>(alloc_f32((int)((th_bytes + 3) / 4)));
        cuda::qsa_kv_prep_batch(kp_all, vp_all, tensor_dev_u16(lw.qsa.k_norm),
                                is_bf16(lw.qsa.k_norm), tmp_kh, tmp_vh, pos0, m, kvh, kvdim, eps,
                                inv_freq_dev_, mrope_ptr(), 0);
        int8_t* kq_dst = long_ctx ? (pref_kq_ + (size_t)pos0 * kvdim)
                                  : (ls.kq_cache + (size_t)pos0 * kvdim);
        int8_t* vq_dst = long_ctx ? (pref_vq_ + (size_t)pos0 * kvdim)
                                  : (ls.vq_cache + (size_t)pos0 * kvdim);
        uint16_t* ks_dst = long_ctx ? (pref_kqs_ + (size_t)pos0 * kv_scale_count_)
                                    : (ls.kq_scale + (size_t)pos0 * kv_scale_count_);
        uint16_t* vs_dst = long_ctx ? (pref_vqs_ + (size_t)pos0 * kv_scale_count_)
                                    : (ls.vq_scale + (size_t)pos0 * kv_scale_count_);
        cuda::quantize_kv_half_to_q8(tmp_kh, tmp_vh, kq_dst, vq_dst, ks_dst, vs_dst, m, kvdim,
                                     kv_heads_, 0);
    } else {
        uint16_t* k_base = long_ctx ? (pref_k_ + (size_t)pos0 * kvdim)
                                    : (ls.k_cache + (size_t)pos0 * kvdim);
        uint16_t* v_base = long_ctx ? (pref_v_ + (size_t)pos0 * kvdim)
                                    : (ls.v_cache + (size_t)pos0 * kvdim);
        cuda::qsa_kv_prep_batch(kp_all, vp_all, tensor_dev_u16(lw.qsa.k_norm),
                                is_bf16(lw.qsa.k_norm), k_base, v_base, pos0, m, kvh, kvdim, eps,
                                inv_freq_dev_, mrope_ptr(), 0);
    }
    if (nd < m)
        cuda::qsa_index_q_prep(qk_all, tensor_dev_u16(lw.qsa.q_layernorm),
                               is_bf16(lw.qsa.q_layernorm), qidx_all, pos0, nd, m - nd, qk_stride,
                               ih, id, eps, inv_freq_dev_, mrope_ptr(), 0);
    if (batch_attn) {
        if (nd < m) {
            if (!idx_all || !qidx_all) throw std::runtime_error("qsa sparse buffers missing");
            const int K = cfg.indexer_block_topk;
            const int64_t max_nb_all = (pos0 + (int64_t)m) / cr;
            const size_t avail_bytes =
                (arena_floats_ > (size_t)base ? arena_floats_ - (size_t)base : 0) * sizeof(float);
            uint64_t score_budget = 64ull << 20;
            if (avail_bytes > (64ull << 20)) {
                const uint64_t dyn = 2ull * (uint64_t)(avail_bytes - (40ull << 20));
                score_budget = std::min<uint64_t>(512ull << 20, std::max<uint64_t>(64ull << 20, dyn));
            }
            static const bool qsa_idx_old = []() {
                const char* e = std::getenv("XXQ_QSA_INDEXER_OLD");
                return e && std::atoi(e) != 0;
            }();
            const bool use_tc_idx = !qsa_idx_old && K == 512 && ih == 4 && id == 128 && cr == 4 &&
                                    qsa_idx_maxnorm_ != nullptr &&
                                    slot >= 0 && slot < (int)qsa_idx_tracked_.size();
            int r0 = nd;
            while (r0 < m) {
                int mb = (int)std::max<int64_t>(1, std::min<int64_t>(
                    m - r0, (int64_t)(score_budget / (4 * (size_t)max_nb_all + 1))));
                const int64_t nb_max = (pos0 + r0 + mb) / cr;
                arena_used_ = base;
                int32_t* sel_buf = reinterpret_cast<int32_t*>(alloc_f32((size_t)mb * K));
                double lt = 0;
                if (use_tc_idx) {
                    const int score_stride = (int)((nb_max + 7) & ~7ll);
                    float* q_half_f = alloc_f32((int)(((size_t)mb * 4 * 128 * 2 + 3) / 4));
                    float* scores16_f = alloc_f32((int)(((size_t)mb * score_stride * 2 + 3) / 4));
                    int32_t* cand_idx =
                        reinterpret_cast<int32_t*>(alloc_f32((size_t)mb * 2048));
                    int32_t* cand_count = reinterpret_cast<int32_t*>(alloc_f32((size_t)mb));
                    float* row_eps = alloc_f32(mb);
                    int* row_ovf = reinterpret_cast<int*>(alloc_f32((size_t)mb));
                    if (qlprof) { cudaStreamSynchronize(0); lt = qnow(); }
                    cuda::qsa_indexer_select_prefill_tc(
                        slot, n_qsa_, qidx_all + (size_t)r0 * ih * id, ih * id, ls.pooled,
                        qsa_idx_maxnorm_, &qsa_idx_tracked_[(size_t)slot], q_half_f, scores16_f,
                        cand_idx, cand_count, row_eps, row_ovf, sel_buf, mb, pos0 + r0, cr, 0);
                    if (qlprof) { cudaStreamSynchronize(0); double n = qnow(); lsc += n - lt; lt = n; }
                } else {
                    float* scores = alloc_f32((size_t)mb * (size_t)nb_max);
                    if (qlprof) { cudaStreamSynchronize(0); lt = qnow(); }
                    cuda::qsa_block_scores_batch(qidx_all + (size_t)r0 * ih * id, ih * id,
                                                 ls.pooled, scores, pos0 + r0, mb, (int)nb_max, ih,
                                                 id, 1.0f / std::sqrt((float)id), cr, 0);
                    if (qlprof) { cudaStreamSynchronize(0); double n = qnow(); lsc += n - lt; lt = n; }
                    cuda::qsa_topk_blocks_batch(scores, sel_buf, pos0 + r0, mb, (int)nb_max, K, cr,
                                                0);
                    if (qlprof) { cudaStreamSynchronize(0); double n = qnow(); ltk += n - lt; lt = n; }
                }
                cuda::qsa_expand_indices_batch(sel_buf, idx_all + (size_t)r0 * nmax, pos0 + r0, mb,
                                               cr, K, nmax, 0);
                if (qlprof) { cudaStreamSynchronize(0); lex += qnow() - lt; }
                r0 += mb;
            }
            arena_used_ = base;
        }
        if (std::getenv("XXQ_QSA_OVERLAP") && nd < m && ntok_host.size() > 0) {
            static int dbg_calls = 0;
            static const int64_t overlap_at = []() {
                const char* e = std::getenv("XXQ_QSA_OVERLAP_AT");
                return e ? (int64_t)std::atoll(e) : (int64_t)6000;
            }();
            if (pos0 >= overlap_at && dbg_calls < 6) {
                cudaStreamSynchronize(0);
                std::vector<int32_t> hi((size_t)m * nmax);
                cuda_ok(cudaMemcpy(hi.data(), idx_all, hi.size() * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost), "qsa overlap d2h");
                std::unordered_set<int32_t> all;
                double sum_adj = 0; int adj_n = 0;
                for (int t = nd; t < m; ++t) {
                    const int n = ntok_host[(size_t)t];
                    for (int j = 0; j < n; ++j) all.insert(hi[(size_t)t * nmax + j]);
                    if (t > nd) {
                        std::unordered_set<int32_t> prev;
                        const int n0 = ntok_host[(size_t)t - 1];
                        for (int j = 0; j < n0; ++j) prev.insert(hi[(size_t)(t - 1) * nmax + j]);
                        int inter = 0;
                        for (int j = 0; j < n; ++j) if (prev.count(hi[(size_t)t * nmax + j])) inter++;
                        sum_adj += (double)inter / (double)n;
                        adj_n++;
                    }
                }
                std::fprintf(stderr, "qsa_overlap[m=%d pos=%lld nd=%d]: avg_tok=%d union_chunk=%zu overlap_vs_tok=%.2f adj_inter_frac=%.3f\n",
                             m, (long long)pos0, nd, ntok_host[(size_t)nd], all.size(),
                             (double)all.size() / (double)(m - nd), sum_adj / std::max(1, adj_n));
                dbg_calls++;
            }
        }
        if (qprof) cudaStreamSynchronize(0);
        double qa0 = qnow(); qt_loop = qa0 - ql0;
        cuda_ok(cudaMemcpyAsync(ntok_dev, ntok_host.data(), (size_t)m * sizeof(int32_t),
                                cudaMemcpyHostToDevice, 0),
                 "qsa ntok h2d");
        if (qsa_load_thread.joinable()) {
            qsa_load_thread.join();
            if (qsa_load_exc) std::rethrow_exception(qsa_load_exc);
            cuda_ok(cudaStreamWaitEvent(0, qsa_load_done_ev_, 0),
                     "qsa load wait on compute stream");
        }
        auto run_attn_chunked = [&](const float* qb, const int32_t* ind_b,
                                    const int32_t* ntok_b, int rows, float* ob) {
            for (int r0 = 0; r0 < rows; r0 += 128) {
                const int mc = std::min(128, rows - r0);
                if (kv_q8_) {
                    const int8_t* kq_src = long_ctx ? pref_kq_ : ls.kq_cache;
                    const int8_t* vq_src = long_ctx ? pref_vq_ : ls.vq_cache;
                    const uint16_t* ks_src = long_ctx ? pref_kqs_ : ls.kq_scale;
                    const uint16_t* vs_src = long_ctx ? pref_vqs_ : ls.vq_scale;
                    cuda::qsa_batch_attention_q8(
                        qb + (size_t)r0 * qdim, kq_src, ks_src, vq_src, vs_src,
                        ind_b ? (ind_b + (size_t)r0 * nmax) : nullptr, ntok_b + r0, mc, nmax,
                        ob + (size_t)r0 * qdim, attn_probs,
                        reinterpret_cast<void*>(attn_probs_half), kvdim, kv_heads_, 0);
                } else {
                    const uint16_t* k_src_b = long_ctx ? pref_k_ : ls.k_cache;
                    const uint16_t* v_src_b = long_ctx ? pref_v_ : ls.v_cache;
                    cuda::qsa_batch_attention(qb + (size_t)r0 * qdim, k_src_b, v_src_b,
                                              ind_b ? (ind_b + (size_t)r0 * nmax) : nullptr,
                                              ntok_b + r0, mc, nmax,
                                              ob + (size_t)r0 * qdim, attn_probs, kvdim, 0);
                }
            }
        };
        if (nd > 0) run_attn_chunked(qrope_all, nullptr, ntok_dev, nd, o_pre_all);
        if (nd < m) {
            if (!idx_all) throw std::runtime_error("qsa sparse indices buffer missing");
            run_attn_chunked(qrope_all + (size_t)nd * qdim, idx_all + (size_t)nd * nmax,
                             ntok_dev + nd, m - nd, o_pre_all + (size_t)nd * qdim);
        }
        cuda::sigmoid_gate_mul_half(o_pre_all, gg_all, m * qdim, 0);
        if (qprof) { cudaStreamSynchronize(0); qt_attn_batch = qnow() - qa0; }
    } else if (qprof) {
        cudaStreamSynchronize(0); qt_loop = qnow() - ql0;
    }
    if (qprof) cudaStreamSynchronize(0);
    double qo0 = qnow();
    arena_used_ = base;
    gemv_exl3_dense_rows(lw.qsa.o_proj, "dense", o_pre_all, m, out_batch, false);
    if (qprof) { cudaStreamSynchronize(0); qt_out = qnow() - qo0; }

    // K/V writeback is deferred to the end of each layer's superchunk in forward_prefill:
    // one bulk D2H copy per QSA layer/superchunk instead of one stream sync per 256-token subchunk.
    (void)qt_disk_sync; (void)qt_disk_append;
    if (qprof) {
        std::fprintf(stderr, "qsapf[layer? m=%d pos0=%lld long=%d batch=%d]: proj=%.4f loop=%.4f attn_batch=%.4f out=%.4f disk_sync=%.4f disk_append=%.4f total=%.4f sc=%.4f tk=%.4f ex=%.4f\n",
                     m, (long long)pos0, (int)long_ctx, (int)batch_attn, qt_proj, qt_loop, qt_attn_batch, qt_out, qt_disk_sync, qt_disk_append, qnow() - qt0, lsc, ltk, lex);
        std::fflush(stderr);
    }
}

void GpuModel::moe_layer_prefill(const LayerWeights& lw, int layer_idx, const float* x_batch,
                                 int m, float* out_batch, float* streams_apply,
                                 const float* post_apply) {
    static const bool mprof = std::getenv("XXQ_PREFILL_PROFILE_DETAIL") != nullptr;
    auto pnow = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double p_t0 = pnow();
    double p_route = 0, p_shared = 0, p_load = 0;
    const ModelConfig& cfg = W_.cfg;
    const int H = cfg.hidden_size, I = cfg.moe_intermediate_size;
    const int E = cfg.num_experts, K = cfg.num_experts_per_tok;
    const int total_assign = m * K;
    float* logits = alloc_f32((size_t)m * E);
    cuda::raw_gemm(tensor_dev_u16(lw.moe.gate), is_bf16(lw.moe.gate), x_batch, m, D_, logits, E, 0);
    int32_t* sel_dev = reinterpret_cast<int32_t*>(alloc_f32((size_t)m * K));
    float* rw_dev = alloc_f32((size_t)m * K);
    cuda::moe_route_batch(logits, m, E, K, sel_dev, rw_dev, 0);
    cuda_ok(cudaEventRecord(route_kernel_ev_, 0), "record prefill route event");
    cuda_ok(cudaStreamWaitEvent(aux_stream_, route_kernel_ev_, 0), "aux wait prefill route");
    std::vector<int32_t> hsel((size_t)m * K);
    std::vector<float> hrw((size_t)m * K);
    cuda_ok(cudaMemcpyAsync(hsel.data(), sel_dev, (size_t)m * K * 4, cudaMemcpyDeviceToHost, aux_stream_),
             "moe chunk sel d2h");
    cuda_ok(cudaMemcpyAsync(hrw.data(), rw_dev, (size_t)m * K * 4, cudaMemcpyDeviceToHost, aux_stream_),
             "moe chunk rw d2h");
    cuda_ok(cudaEventRecord(route_copy_ev_, aux_stream_), "record prefill route copy event");
    // Shared expert compute is independent of routing; launch it now on the main stream so it runs
    // while the host waits for routing and streams expert records from RAM/disk.
    float* sg = alloc_f32(m);
    cuda::raw_gemm(tensor_dev_u16(lw.moe.shared_gate), is_bf16(lw.moe.shared_gate), x_batch, m, D_,
                   sg, 1, 0);
    float* sdown = alloc_f32((size_t)m * H);
    const int shared_aux_mark = (int)arena_used_;
    float* sgy = alloc_f32((size_t)m * I);
    float* suy = alloc_f32((size_t)m * I);
    if (m <= 4096) {
        gemv_exl3_dense_rows(lw.moe.shared.gate, "dense", x_batch, m, sgy, true);
        gemv_exl3_dense_rows(lw.moe.shared.up, "dense", x_batch, m, suy, true);
    } else {
        for (int off = 0; off < m; off += 4096) {
            const int mm = std::min(4096, m - off);
            gemv_exl3_dense_rows(lw.moe.shared.gate, "dense", x_batch + (size_t)off * D_, mm,
                                 sgy + (size_t)off * I, true);
            gemv_exl3_dense_rows(lw.moe.shared.up, "dense", x_batch + (size_t)off * D_, mm,
                                 suy + (size_t)off * I, true);
        }
    }
    cuda::silu_mul_half(sgy, suy, sgy, m * I, 0);
    if (m <= 4096) {
        gemv_exl3_dense_rows(lw.moe.shared.down, "dense", sgy, m, sdown, false);
    } else {
        for (int off = 0; off < m; off += 4096) {
            const int mm = std::min(4096, m - off);
            gemv_exl3_dense_rows(lw.moe.shared.down, "dense", sgy + (size_t)off * I, mm,
                                 sdown + (size_t)off * H, false);
        }
    }
    arena_used_ = (size_t)shared_aux_mark;
    cuda_ok(cudaEventSynchronize(route_copy_ev_), "moe chunk route sync");
    if (trace_writer_.dump_prefill() && trace_pf_S_ > 0 && layer_idx >= 0 &&
        layer_idx < W_.cfg.num_hidden_layers) {
        const size_t L = (size_t)W_.cfg.num_hidden_layers;
        for (int t = 0; t < m; ++t) {
            const int tok = trace_pf_bsub_ + t;
            if (tok < 0 || tok >= trace_pf_S_) continue;
            const size_t dst = ((size_t)tok * L + (size_t)layer_idx) * (size_t)K;
            for (int k = 0; k < K; ++k) {
                trace_pf_sel_[dst + (size_t)k] = (uint8_t)hsel[(size_t)t * K + k];
                trace_pf_rw_[dst + (size_t)k] = TraceWriter::float_to_f16(hrw[(size_t)t * K + k]);
            }
        }
    }
    double p_t1 = pnow(); p_route = p_t1 - p_t0;
    double load0 = exp_load_s_;
    std::vector<int> cnt((size_t)E, 0), off((size_t)E + 1, 0), cur((size_t)E, 0);
    for (int i = 0; i < total_assign; ++i) cnt[(size_t)hsel[(size_t)i]]++;
    if (prefill_track_counts_ && layer_idx >= 0 &&
        layer_idx < W_.cfg.num_hidden_layers &&
        !prefill_admit_done_.empty() &&
        prefill_admit_done_.size() >= (size_t)W_.cfg.num_hidden_layers &&
        prefill_counts_.size() >= (size_t)W_.cfg.num_hidden_layers * (size_t)E) {
        const size_t base_key = (size_t)layer_idx * (size_t)E;
        for (int e = 0; e < E; ++e) {
            if (cnt[(size_t)e] == 0) continue;
            prefill_counts_[base_key + (size_t)e] += (uint32_t)cnt[(size_t)e];
        }
        if (prefill_ram_fill_ && !prefill_admit_done_[(size_t)layer_idx] &&
            !(prefill_defer_fill_ && layer_idx > 0)) {
            select_prefill_admit(layer_idx);
        }
    }
    for (int e = 0; e < E; ++e) off[(size_t)e + 1] = off[(size_t)e] + cnt[(size_t)e];
    std::vector<int32_t> htoken((size_t)total_assign), hassign((size_t)m * K);
    for (int t = 0; t < m; ++t) {
        for (int k = 0; k < K; ++k) {
            const int e = hsel[(size_t)t * K + k];
            const int r = off[(size_t)e] + cur[(size_t)e]++;
            htoken[(size_t)r] = t;
            hassign[(size_t)t * K + k] = r;
        }
    }
    (void)hrw;
    int32_t* token_ids_dev = reinterpret_cast<int32_t*>(alloc_f32((size_t)total_assign));
    int32_t* sel_assign_dev = reinterpret_cast<int32_t*>(alloc_f32((size_t)m * K));
    cuda_ok(cudaMemcpyAsync(token_ids_dev, htoken.data(), (size_t)total_assign * 4,
                            cudaMemcpyHostToDevice, 0), "moe token ids h2d");
    cuda_ok(cudaMemcpyAsync(sel_assign_dev, hassign.data(), (size_t)m * K * 4,
                            cudaMemcpyHostToDevice, 0), "moe sel assign h2d");

    const ExpertLayout& L = W_.source.layout;
    uint16_t* gate_rows = reinterpret_cast<uint16_t*>(
        alloc_f32((int)(((size_t)total_assign * I + 1) / 2)));
    uint16_t* up_rows = reinterpret_cast<uint16_t*>(
        alloc_f32((int)(((size_t)total_assign * I + 1) / 2)));
    static const bool moe_grouped_on = []() {
        const char* e = std::getenv("XXQ_MOE_GROUPED");
        return !(e && std::atoi(e) == 0);
    }();
    const size_t peak_grouped_bytes =
        (size_t)total_assign * (size_t)H * 4u + (16ull << 20);
    const size_t arena_free_bytes =
        (arena_floats_ > arena_used_ ? arena_floats_ - arena_used_ : 0) * sizeof(float);
    const bool grouped_full = moe_grouped_on && kv_q8_ && K == 8 && H == 2048 && I == 512 &&
                              peak_grouped_bytes <= arena_free_bytes;
    float* dy_all = nullptr;
    void* dy_half = nullptr;
    int after_a_gate_mark = 0;
    if (kv_q8_) {
        if (!grouped_full) dy_half = alloc_f32((size_t)total_assign * H / 2);
    } else {
        dy_all = alloc_f32((size_t)total_assign * H);
    }

    // Resolve expert VRAM slots for all routed experts and wait for their H2D (usually already
    // complete from the layer-start preload overlapping attention).
    const size_t rec_bytes = (size_t)exp_record_size_;
    std::vector<int> slot_e((size_t)E, -1);
    // Submit concurrent io_uring reads for experts that are in neither VRAM nor the pinned host
    // cache, in batches, so cold prefill (including incremental long-context prefills) does not
    // serialize one small piece read per expert.
    std::vector<int32_t> missing;
    missing.reserve((size_t)E);
    for (int e = 0; e < E; ++e) {
        if (cnt[(size_t)e] == 0) continue;
        const int midx = layer_idx * E + e;
        const bool in_vram = (midx >= 0 && midx < (int)exp_map_.size() && exp_map_[(size_t)midx] >= 0);
        const bool in_ram = (ram_slots_ > 0 && midx >= 0 && midx < (int)ram_map_.size() &&
                             ram_map_[(size_t)midx] >= 0);
        if (!in_vram && !in_ram) missing.push_back(e);
    }
    size_t mi = 0;
    while (mi < missing.size()) {
        const int n = (int)std::min<size_t>((size_t)kExpStageSlots, missing.size() - mi);
        prefetch_experts_host_decode(layer_idx, missing.data() + mi, n);
        for (int j = 0; j < n; ++j) {
            const int e = missing[mi + (size_t)j];
            uint8_t* base = expert_slot_base(layer_idx, e);
            slot_e[(size_t)e] = (int)((base - exp_cache_dev_) / rec_bytes);
        }
        mi += (size_t)n;
    }
    for (int e = 0; e < E; ++e) {
        if (cnt[(size_t)e] == 0 || slot_e[(size_t)e] >= 0) continue;
        uint8_t* base = expert_slot_base(layer_idx, e);
        slot_e[(size_t)e] = (int)((base - exp_cache_dev_) / rec_bytes);
    }
    sync_expert_copies();
    double p_t2 = pnow(); p_load += p_t2 - p_t1;
    std::thread hot_copy_thread;
    if (prefill_ram_fill_ && prefill_defer_fill_ && layer_idx > 0 &&
        !prefill_admit_done_.empty() &&
        layer_idx < W_.cfg.num_hidden_layers &&
        !prefill_admit_done_[(size_t)layer_idx]) {
        select_prefill_admit(layer_idx);
        if (exp_prefetch_ready_buf_ && exp_prefetch_ready_layer_ == layer_idx && ram_pinned_)
            hot_copy_thread = std::thread([this, layer_idx]() {
                fill_hot_ram_from_prefetch(layer_idx, false);
            });
    }

    std::vector<int16_t> slot_all((size_t)total_assign);
    for (int e = 0; e < E; ++e) {
        if (cnt[(size_t)e] == 0) continue;
        const int16_t s = (int16_t)slot_e[(size_t)e];
        for (int r = off[(size_t)e]; r < off[(size_t)e + 1]; ++r) slot_all[(size_t)r] = s;
    }
    struct WaveInfo { int base, rows, gu_off, gu_cnt, dn_off, dn_cnt; };
    std::vector<WaveInfo> waves;
    std::vector<cuda::MoePrehTask> gu_all, dn_all;
    gu_all.reserve((size_t)4 * (E + total_assign / 64 + 2));
    dn_all.reserve((size_t)16 * (E + total_assign / 64 + 2));
    int max_wave = 0;
    bool full_wave_built = false;
    {
        constexpr int kTaskM = 64;
        constexpr int kChunksPerWave = 40;   // gate/up: 4*40=160 blocks = 2 full 80-block waves
        constexpr int kSliceRows = kChunksPerWave * kTaskM;
        auto build_wave = [&](int base, int rows, int e0, int e1) {
            WaveInfo wi{};
            wi.base = base; wi.rows = rows;
            wi.gu_off = (int)gu_all.size();
            wi.dn_off = (int)dn_all.size();
            for (int ee = e0; ee < e1; ++ee) {
                if (cnt[(size_t)ee] == 0) continue;
                const int r0 = std::max(off[(size_t)ee], base);
                const int r1 = std::min(off[(size_t)ee + 1], base + rows);
                if (r0 >= r1) continue;
                const int16_t slot = (int16_t)slot_e[(size_t)ee];
                for (int r = r0; r < r1; r += kTaskM) {
                    const int16_t rc = (int16_t)std::min(kTaskM, r1 - r);
                    const int32_t a0 = (int32_t)(r - base);
                    for (int nb = 0; nb < I / 128; ++nb)
                        gu_all.push_back({a0, r, rc, (int16_t)nb, (int32_t)slot});
                    for (int nb = 0; nb < H / 128; ++nb)
                        dn_all.push_back({a0, r, rc, (int16_t)nb, (int32_t)slot});
                }
            }
            wi.gu_cnt = (int)gu_all.size() - wi.gu_off;
            wi.dn_cnt = (int)dn_all.size() - wi.dn_off;
            if (wi.gu_cnt > 0) {
                waves.push_back(wi);
                max_wave = std::max(max_wave, rows);
            }
        };
        if (grouped_full) {
            build_wave(0, total_assign, 0, E);
            full_wave_built = !waves.empty();
        }
        int e = 0;
        while (!grouped_full && e < E) {
            while (e < E && cnt[(size_t)e] == 0) ++e;
            if (e >= E) break;
            const int e0 = e;
            if (cnt[(size_t)e] > kSliceRows) {
                const int total = cnt[(size_t)e];
                for (int sub = 0; sub < total; sub += kSliceRows) {
                    const int rows = std::min(kSliceRows, total - sub);
                    build_wave(off[(size_t)e] + sub, rows, e, e + 1);
                }
                ++e;
                continue;
            }
            int chunks = 0;
            int e1 = e;
            while (e1 < E) {
                if (cnt[(size_t)e1] == 0) { ++e1; continue; }
                const int cch = (cnt[(size_t)e1] + kTaskM - 1) / kTaskM;
                if (chunks > 0 && chunks + cch > kChunksPerWave) break;
                chunks += cch;
                ++e1;
            }
            build_wave(off[(size_t)e0], off[(size_t)e1] - off[(size_t)e0], e0, e1);
            e = e1;
        }
    }
    // Copy routing metadata + all task lists to device using a persistent pinned staging buffer.
    const size_t slot_bytes = (size_t)total_assign * sizeof(int16_t);
    const size_t gu_bytes = gu_all.size() * sizeof(cuda::MoePrehTask);
    const size_t dn_bytes = dn_all.size() * sizeof(cuda::MoePrehTask);
    const size_t pin_need = slot_bytes + gu_bytes + dn_bytes;
    if (!moe_preh_pin_ || moe_preh_pin_bytes_ < pin_need) {
        if (moe_preh_pin_) cudaFreeHost(moe_preh_pin_);
        moe_preh_pin_ = nullptr;
        moe_preh_pin_bytes_ = 0;
        size_t cap = std::max<size_t>(pin_need, 512ull * 1024ull);
        cuda_ok(cudaHostAlloc(&moe_preh_pin_, cap, cudaHostAllocDefault), "moe preh pinned staging");
        moe_preh_pin_bytes_ = cap;
    }
    uint8_t* pin_b = reinterpret_cast<uint8_t*>(moe_preh_pin_);
    int16_t* pin_slot = reinterpret_cast<int16_t*>(pin_b);
    cuda::MoePrehTask* pin_gu = reinterpret_cast<cuda::MoePrehTask*>(pin_b + slot_bytes);
    cuda::MoePrehTask* pin_dn = reinterpret_cast<cuda::MoePrehTask*>(pin_b + slot_bytes + gu_bytes);
    std::memcpy(pin_slot, slot_all.data(), slot_bytes);
    if (gu_bytes) std::memcpy(pin_gu, gu_all.data(), gu_bytes);
    if (dn_bytes) std::memcpy(pin_dn, dn_all.data(), dn_bytes);
    int16_t* slot_dev = reinterpret_cast<int16_t*>(alloc_f32((int)((slot_bytes + 3) / 4)));
    cuda::MoePrehTask* gu_dev = reinterpret_cast<cuda::MoePrehTask*>(
        alloc_f32((int)((gu_bytes + 3) / 4)));
    cuda::MoePrehTask* dn_dev = reinterpret_cast<cuda::MoePrehTask*>(
        alloc_f32((int)((dn_bytes + 3) / 4)));
    cuda_ok(cudaMemcpyAsync(slot_dev, pin_slot, slot_bytes, cudaMemcpyHostToDevice, 0),
            "moe slot map h2d");
    if (gu_bytes)
        cuda_ok(cudaMemcpyAsync(gu_dev, pin_gu, gu_bytes, cudaMemcpyHostToDevice, 0),
                "moe gu tasks h2d");
    if (dn_bytes)
        cuda_ok(cudaMemcpyAsync(dn_dev, pin_dn, dn_bytes, cudaMemcpyHostToDevice, 0),
                "moe dn tasks h2d");

    const size_t a_halves = (size_t)std::max(max_wave, 1) * (size_t)H;
    const int a_floats = (int)((a_halves + 1) / 2);
    float* a_gate = alloc_f32(a_floats);
    after_a_gate_mark = (int)arena_used_;
    float* a_up = alloc_f32(a_floats);
    double w_pre=0, w_gu=0, w_silu=0, w_pred=0, w_dn=0;
    auto wnow = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    for (const auto& w : waves) {
        const int base = w.base, rows = w.rows;
        double wt0 = mprof ? wnow() : 0;
        if (grouped_full && full_wave_built) {
            cuda::moe_preh_precompute_dual_grouped(
                x_batch, D_, sel_assign_dev, slot_dev, exp_cache_dev_, rec_bytes,
                L.gate_suh, L.up_suh, reinterpret_cast<void*>(a_gate),
                reinterpret_cast<void*>(a_up), m, H, K, 0);
        } else {
            cuda::moe_preh_precompute_dual(x_batch, D_, token_ids_dev + base,
                                           exp_cache_dev_, rec_bytes, L.gate_suh, L.up_suh,
                                           slot_dev + base, reinterpret_cast<void*>(a_gate),
                                           reinterpret_cast<void*>(a_up), rows, H, 0);
        }
        if (mprof) { cudaStreamSynchronize(0); double x = wnow(); w_pre += x - wt0; wt0 = x; }
        cuda::moe_preh_gemm_tasks_dual(gu_dev + w.gu_off, w.gu_cnt, 4, H, I,
                                       L.gate_trellis, L.gate_svh, L.up_trellis, L.up_svh,
                                       a_gate, a_up, exp_cache_dev_, rec_bytes, gate_rows,
                                       up_rows, true, true, 0);
        if (mprof) { cudaStreamSynchronize(0); double x = wnow(); w_gu += x - wt0; wt0 = x; }
        cuda::moe_preh_precompute_down_silu_half(
            gate_rows, up_rows, I, base, exp_cache_dev_, rec_bytes, L.down_suh,
            slot_dev + base, reinterpret_cast<void*>(a_gate), rows, I, 0);
        if (mprof) { cudaStreamSynchronize(0); double x = wnow(); w_silu += x - wt0; wt0 = x; }
        if (grouped_full && full_wave_built) {
            // A_up is consumed by the gate/up GEMM above; reuse its arena space for dy_half.
            arena_used_ = (size_t)after_a_gate_mark;
            dy_half = alloc_f32((size_t)total_assign * H / 2);
        }
        if (kv_q8_) {
            cuda::moe_preh_gemm_tasks(dn_dev + w.dn_off, w.dn_cnt, 4, I, H,
                                      exp_cache_dev_, rec_bytes, L.down_trellis, L.down_svh,
                                      a_gate, dy_half, true, true, 0);
        } else {
            cuda::moe_preh_gemm_tasks(dn_dev + w.dn_off, w.dn_cnt, 4, I, H,
                                      exp_cache_dev_, rec_bytes, L.down_trellis, L.down_svh,
                                      a_gate, dy_all, false, false, 0);
        }
        if (mprof) { cudaStreamSynchronize(0); w_dn += wnow() - wt0; }
    }

    if (mprof) cuda_ok(cudaStreamSynchronize(0), "moepf detail sync");
    double p_t3 = pnow();
    if (streams_apply && post_apply) {
        cuda::moe_weighted_finalize_apply(kv_q8_ ? dy_half : (void*)dy_all, kv_q8_,
                                          sel_assign_dev, rw_dev, sdown, sg,
                                          streams_apply ? nullptr : out_batch, streams_apply,
                                          post_apply, m, H, K, H_, 0);
    } else if (kv_q8_) {
        cuda::moe_weighted_finalize_chunk_half(dy_half, sel_assign_dev, rw_dev, sdown, sg,
                                               out_batch, m, H, K, 0);
    } else {
        cuda::moe_weighted_finalize_chunk(dy_all, sel_assign_dev, rw_dev, sdown, sg, out_batch, m,
                                          H, K, 0);
    }
    if (mprof) {
        cuda_ok(cudaStreamSynchronize(0), "moepf detail sync2");
        double p_t4 = pnow();
        p_shared = p_t4 - p_t3;
        if (hot_copy_thread.joinable()) hot_copy_thread.join();
        std::fprintf(stderr, "moepf_det[layer %d m=%d]: route=%.4f load=%.4f pre=%.4f gu=%.4f silu=%.4f pred=%.4f dn=%.4f fin=%.4f total=%.4f tasks=%zu waves=%zu\n",
                     layer_idx, m, p_route, p_load, w_pre, w_gu, w_silu, w_pred, w_dn, p_shared, p_t4 - p_t0, gu_all.size(), waves.size());
        std::fflush(stderr);
    } else if (hot_copy_thread.joinable()) {
        hot_copy_thread.join();
    }
    p_load += exp_load_s_ - load0;
}

void GpuModel::resize_expert_cache(int new_slots) {
    new_slots = std::max(1, new_slots);
    if (new_slots == exp_slots_) return;
    if (new_slots > exp_slots_ && exp_record_size_ > 0) {
        const size_t new_bytes = (size_t)new_slots * (size_t)exp_record_size_;
        const size_t old_bytes = (size_t)exp_slots_ * (size_t)exp_record_size_;
        size_t free_b = 0, total_b = 0;
        cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo expert resize");
        if (new_bytes > old_bytes && new_bytes - old_bytes + (64ull << 20) > free_b)
            throw std::runtime_error("expert cache resize: insufficient VRAM");
    }
    cuda_ok(cudaStreamSynchronize(0), "expert cache resize sync");
    if (exp_cache_dev_) { cudaFree(exp_cache_dev_); exp_cache_dev_ = nullptr; }
    vram_bytes_ -= (size_t)exp_slots_ * (size_t)exp_record_size_;
    const size_t new_bytes = (size_t)new_slots * (size_t)exp_record_size_;
    cuda_ok(cudaMalloc(&exp_cache_dev_, new_bytes), "cudaMalloc expert cache resize");
    vram_bytes_ += new_bytes;
    exp_slots_ = new_slots;
    init_expert_cache_meta();
}

void GpuModel::forward_prefill(const std::vector<int64_t>& tokens,
                               const std::function<void(int64_t)>& on_progress) {
    const ModelConfig& cfg = W_.cfg;
    static const bool pprof = std::getenv("XXQ_PREFILL_PROFILE") != nullptr;
    const bool progress = std::getenv("XXQ_PROGRESS") != nullptr;
    auto t_start_pf = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    auto pnow = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double tp_hc = 0, tp_gdn = 0, tp_qsa = 0, tp_moe = 0, tp_apply = 0, tp_ple = 0, tp_embed = 0;
    double tp_prefwait = 0, tp_preload = 0, tp_kvwb = 0, tp_kvd2h = 0, tp_kvapp = 0;
    double tp_emball = 0;
    auto psync = [&]() { if (pprof) cudaStreamSynchronize(0); };
    if (tokens.empty()) return;
    in_prefill_ = true;
    if (cache_len_ + (int64_t)tokens.size() > max_context_tokens_)
        throw std::runtime_error("GpuModel max_context_tokens exceeded");
    constexpr int kSub = 256;
    constexpr int kSuperShort = 8192;
    constexpr int kSuperLongMax = 131072;
    const size_t total_new = tokens.size();
    const bool prefill_start_empty = (cache_len_ == 0);
    prefill_track_counts_ = prefill_start_empty;
    prefill_defer_fill_ = false;
    if (prefill_start_empty && !prefill_admit_.empty()) {
        std::fill(prefill_admit_.begin(), prefill_admit_.end(), (uint8_t)0);
        std::fill(prefill_counts_.begin(), prefill_counts_.end(), 0u);
        std::fill(prefill_admit_done_.begin(), prefill_admit_done_.end(), (uint8_t)0);
        prefill_admit_n_ = 0;
    }
    static const bool small_pf_keep_lmhead = env_flag("XXQ_SMALL_PF_KEEP_LMHEAD", true);
    auto prefill_temp_need = [&](size_t chunk_s) -> size_t {
        if (small_pf_keep_lmhead && chunk_s <= 128) {
            const size_t attn = chunk_s * 60196u + (2u << 20);
            const size_t moe = chunk_s * 27941u + (2u << 20);
            const size_t ple = chunk_s * 6148u + (1u << 20);
            return std::max(std::max(attn, moe), ple);
        }
        const size_t b = std::min<size_t>(chunk_s, 8192);
        const size_t attn = b * 8196u + std::min<size_t>(chunk_s, 4096) * 30000u + (8u << 20);
        const size_t moe = b * 27941u + (6u << 20);
        const size_t ple = b * 6148u + (16u << 20);
        return std::max(std::max(attn, moe), ple) + (12u << 20);
    };
    const size_t probe_s = std::min<size_t>(total_new, (size_t)kSuperLongMax);
    const size_t temp_need_floats = prefill_temp_need(probe_s);
    if (mtp_spec_ && mtp_len_ != cache_len_)
        throw std::runtime_error("MTP state desynchronized in forward_prefill");
    if (!(cache_len_ + (int64_t)total_new > gpu_kv_cap_ ||
          (cache_len_ == 0 && total_new > (size_t)gpu_kv_cap_))) {
        // Short/mirror-resident prefill path needs the GPU KV mirror.
        if (total_new <= (size_t)gpu_kv_cap_) ensure_gpu_kv_mirror();
    }
    const bool buffered_prefill =
        !std::getenv("XXQ_EXPERT_NO_ODIRECT") &&
        (std::getenv("XXQ_EXPERT_PREFILL_BUFFERED") != nullptr ||
         (total_new <= 32768 && std::getenv("XXQ_EXPERT_ODIRECT_ALWAYS") == nullptr));
    if (buffered_prefill) {
        close_odirect_fds();
    } else if (!using_odirect() && !std::getenv("XXQ_EXPERT_NO_ODIRECT")) {
        open_odirect_fds();
    }
    static const bool ple_pf_on = []() {
        const char* e = std::getenv("XXQ_PLE_PREFETCH");
        return !(e && std::atoi(e) == 0);
    }();
    // A large pinned expert cache leaves little page-cache room; PLE page fadvise readahead then
    // thrashes/evicts against it and blocks the prefetch thread, so disable it with RAM cache.
    static const bool ple_raw_pf = []() {
        const char* e = std::getenv("XXQ_PLE_RAW_PREFETCH");
        return !(e && std::atoi(e) == 0);
    }();
    const bool ple_pf = ple_pf_on && ram_slots_ <= 0 && !ple_raw_pf;
    const bool will_long_ctx = (cache_len_ + (int64_t)total_new > gpu_kv_cap_);
    static const bool prefetch_off = []() {
        const char* e = std::getenv("XXQ_LAYER_PREFETCH");
        return e && std::atoi(e) == 0;
    }();
    static const int min_layer_prefetch_toks = []() {
        const char* e = std::getenv("XXQ_LAYER_PREFETCH_MIN_TOKENS");
        return (e && *e) ? std::max(1, std::atoi(e)) : 512;
    }();
    static const bool prefetch_double_on = []() {
        const char* e = std::getenv("XXQ_PREFETCH_DOUBLE");
        return e && std::atoi(e) != 0;
    }();
    const bool layer_prefetch =
        will_long_ctx && total_new >= (size_t)min_layer_prefetch_toks && !prefetch_off &&
        cfg.num_experts > 0 && exp_record_size_ > 0;
    prefill_defer_fill_ = layer_prefetch;
    if (layer_prefetch && !exp_prefetch_buf_) {
        const size_t pbytes = (size_t)cfg.num_experts * (size_t)exp_record_size_;
        if (dynamic_ram_cache_) {
            const size_t extra = pbytes * (prefetch_double_on ? 2u : 1u) + (256ull << 20);
            maybe_shrink_ram_cache_for_kv(extra);
        }
        void* pbuf = nullptr;
        if (cudaHostAlloc(&pbuf, pbytes, cudaHostAllocDefault) == cudaSuccess) {
            exp_prefetch_buf_ = reinterpret_cast<uint8_t*>(pbuf);
            exp_prefetch_pinned_ = true;
        } else {
            cudaGetLastError();
            if (posix_memalign(&pbuf, 4096, pbytes) != 0)
                throw std::runtime_error("expert prefetch buffer allocation failed");
            exp_prefetch_buf_ = reinterpret_cast<uint8_t*>(pbuf);
            exp_prefetch_pinned_ = false;
        }
        if (exp_prefetch_pinned_ && prefetch_double_on) {
            void* pbuf2 = nullptr;
            if (cudaHostAlloc(&pbuf2, pbytes, cudaHostAllocDefault) == cudaSuccess) {
                exp_prefetch_buf2_ = reinterpret_cast<uint8_t*>(pbuf2);
            } else {
                (void)cudaGetLastError();
            }
        }
        void* bbuf = nullptr;
        if (posix_memalign(&bbuf, 4096, (size_t)exp_record_size_ + 8192) != 0)
            throw std::runtime_error("expert prefetch bounce allocation failed");
        exp_prefetch_bounce_ = reinterpret_cast<uint8_t*>(bbuf);
    }
    const bool prefetch_double = (exp_prefetch_buf2_ != nullptr);
    auto launch_prefetch = [&](int layer) {
        if (exp_prefetch_thread_.joinable()) {
            exp_prefetch_thread_.join();
            if (!exp_prefetch_error_.empty())
                throw std::runtime_error("expert prefetch failed: " + exp_prefetch_error_);
        }
        exp_prefetch_error_.clear();
        uint8_t* dst = exp_prefetch_buf_;
        if (prefetch_double && exp_prefetch_ready_buf_ == exp_prefetch_buf_)
            dst = exp_prefetch_buf2_;
        exp_prefetch_dst_buf_ = dst;
        exp_prefetch_target_ = layer;
        exp_prefetch_thread_ = std::thread([this, layer, dst]() {
            try {
                prefetch_expert_layer_host(layer, dst);
            } catch (const std::exception& e) {
                exp_prefetch_error_ = e.what();
            } catch (...) {
                exp_prefetch_error_ = "unknown prefetch error";
            }
        });
    };
    auto wait_prefetch_for = [&](int layer) {
        if (exp_prefetch_thread_.joinable()) {
            exp_prefetch_thread_.join();
            if (!exp_prefetch_error_.empty())
                throw std::runtime_error("expert prefetch failed: " + exp_prefetch_error_);
            if (exp_prefetch_target_ != layer)
                throw std::runtime_error("expert prefetch target mismatch");
            exp_prefetch_ready_layer_ = layer;
            exp_prefetch_ready_buf_ = exp_prefetch_dst_buf_;
        } else {
            exp_prefetch_ready_layer_ = -1;
            exp_prefetch_ready_buf_ = nullptr;
        }
    };
    auto cleanup_prefetch = [&]() {
        if (exp_prefetch_thread_.joinable()) exp_prefetch_thread_.join();
        exp_prefetch_ready_layer_ = -1;
        exp_prefetch_ready_buf_ = nullptr;
        exp_prefetch_target_ = -1;
        exp_prefetch_error_.clear();
        if (exp_prefetch_buf_) {
            if (exp_prefetch_pinned_) cudaFreeHost(exp_prefetch_buf_);
            else free(exp_prefetch_buf_);
            exp_prefetch_buf_ = nullptr;
        }
        if (exp_prefetch_buf2_) {
            cudaFreeHost(exp_prefetch_buf2_);
            exp_prefetch_buf2_ = nullptr;
        }
        exp_prefetch_pinned_ = false;
        exp_prefetch_dst_buf_ = nullptr;
        if (exp_prefetch_bounce_) {
            free(exp_prefetch_bounce_);
            exp_prefetch_bounce_ = nullptr;
        }
    };
    // Any prompt that would cross the GPU KV mirror starts directly in long-chunk mode (the mirror is
    // unused at that final context), avoiding a separate tiny short-chunk expert sweep.
    const bool long_only = (cache_len_ == 0 && total_new > (size_t)gpu_kv_cap_);
    size_t super_long = std::min<size_t>((size_t)kSuperLongMax, total_new);
    const int saved_exp_slots = exp_slots_;
    bool shrunk_experts = false;
    if (cache_len_ + (int64_t)total_new > gpu_kv_cap_) {
        size_t free_b = 0, total_b = 0;
        cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo prefill plan");
        const size_t max_pos = (size_t)(cache_len_ + (int64_t)total_new);
        const size_t pref_bytes = max_pos * kv_token_bytes();
        const size_t est_stream = std::min<size_t>((size_t)kSuperShort, total_new);
        const bool fits_existing_arena =
            small_pf_keep_lmhead && total_new <= 128 &&
            (total_new * (size_t)H_ * (size_t)D_ + temp_need_floats) <= arena_floats_;
        const size_t min_temp = fits_existing_arena ? 0 :
            (est_stream * (size_t)H_ * (size_t)D_ + temp_need_floats) * sizeof(float);
        const size_t plan_margin = fits_existing_arena ? (24ull << 20) : (100ull << 20);
        const size_t need_pref = pref_bytes + min_temp + plan_margin;
        const size_t freed_experts = (exp_slots_ > 256)
            ? (size_t)(exp_slots_ - 256) * (size_t)exp_record_size_ : 0;
        if (long_only) {
            // Long single-prompt prefill does not need logits until the end of the prompt and
            // does not use the small GPU KV mirror. Release both and shrink the expert cache to
            // one layer (256 slots, exactly what the layer-prefetch pipeline stages) so the
            // streaming arena gets >=200K/3 token superchunks instead of 4 passes.
            release_gpu_kv_mirror();
            release_lmhead_vram();
            if (exp_slots_ > 256) {
                resize_expert_cache(256);
                shrunk_experts = true;
            }
            cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo prefill plan freed");
        }
        if (need_pref > free_b) {
            // Free lm_head and the unused GPU KV mirror before considering an expert-cache
            // shrink; incremental prefills usually fit without disturbing VRAM experts.
            release_lmhead_vram();
            release_gpu_kv_mirror();
            cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo prefill plan freed");
        }
        if (need_pref > free_b && exp_slots_ > 256) {
            if (need_pref <= free_b + freed_experts) {
                resize_expert_cache(256);
                shrunk_experts = true;
                cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo prefill plan 2");
            }
        }
        const size_t margin = 200ull << 20;
        const size_t budget = (free_b > pref_bytes + margin) ? free_b - pref_bytes - margin : 0;
        const size_t arena_floats = budget / sizeof(float);
        const size_t fixed = temp_need_floats;
        size_t s_fit = 0;
        if (arena_floats > fixed) s_fit = (arena_floats - fixed) / ((size_t)H_ * (size_t)D_);
        size_t cap_chunk = std::min<size_t>((size_t)kSuperLongMax, std::min(total_new, s_fit));
        if (cap_chunk < (size_t)kSuperShort) cap_chunk = std::min<size_t>((size_t)kSuperShort, total_new);
        super_long = cap_chunk;
        if (progress) {
            std::fprintf(stderr, "[pf] plan pref=%.0fMiB free=%.0fMiB super_long=%zu chunks=%zu long_only=%d\n",
                         pref_bytes / (1024.0 * 1024.0), free_b / (1024.0 * 1024.0), super_long,
                         (total_new + super_long - 1) / super_long, long_only ? 1 : 0);
            std::fflush(stderr);
        }
    }
    const size_t super_max = std::max(std::min<size_t>((size_t)kSuperShort, total_new), super_long);
    // Prefill needs a much larger activation arena (streams buffer for the superchunk + stage temps);
    // allocate it lazily for the duration of this call and restore the small decode arena afterwards.
    const size_t prefill_need = super_max * (size_t)H_ * (size_t)D_ + temp_need_floats;
    float* saved_arena = arena_;
    size_t saved_arena_floats = arena_floats_;
    size_t saved_arena_used = arena_used_;
    bool temp_arena = false;
    if (prefill_need > arena_floats_) {
        const size_t need_bytes = prefill_need * sizeof(float) + (64ull << 20);
        size_t free_b = 0, total_b = 0;
        cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo prefill arena");
        if (need_bytes > free_b && lmhead_dev_) {
            // Short-context prefill skips the long-path planner; free the unused lm_head for the
            // duration of this call (restored below) so auto-sized expert caches do not OOM.
            release_lmhead_vram();
            cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo prefill arena 2");
        }
        if (need_bytes > free_b && !shrunk_experts && exp_slots_ > 256) {
            resize_expert_cache(256);
            shrunk_experts = true;
            cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo prefill arena 3");
        }
        cuda_ok(cudaMalloc(&arena_, prefill_need * sizeof(float)), "cudaMalloc prefill arena");
        vram_bytes_ += prefill_need * sizeof(float);
        arena_floats_ = prefill_need;
        arena_used_ = 0;
        temp_arena = true;
    }
    size_t off = 0;
    bool allocated_long = false;
    try {
    std::vector<std::pair<size_t, int>> chunk_plan;
    {
        int64_t cl = cache_len_;
        size_t o = 0;
        while (o < tokens.size()) {
            const int64_t remaining = (int64_t)tokens.size() - (int64_t)o;
            int S;
            const bool long_ctx_plan = long_only || (cl >= gpu_kv_cap_);
            if (!long_ctx_plan) {
                S = (int)std::min<int64_t>((int64_t)kSuperShort, remaining);
                S = (int)std::min<int64_t>((int64_t)S, (int64_t)gpu_kv_cap_ - cl);
                if (S > (int)super_max) S = (int)super_max;
            } else {
                const int64_t chunks = std::max<int64_t>(
                    1, (remaining + (int64_t)super_long - 1) / (int64_t)super_long);
                S = (int)std::min<int64_t>((int64_t)super_long,
                                           (remaining + chunks - 1) / chunks);
            }
            if (S <= 0) throw std::runtime_error("forward_prefill: cannot make progress");
            chunk_plan.push_back({o, S});
            o += (size_t)S;
            cl += S;
        }
    }
    int last_ple_layer = -1;
    if (W_.has_ple) {
        for (int i = 0; i < cfg.num_hidden_layers; ++i)
            if (cfg.ple_before_layer(i)) last_ple_layer = i;
    }
    const int64_t pf_init0 = ple_ids_[0], pf_init1 = ple_ids_[1];
    auto start_chunk_ple_pf = [&](size_t ci) {
        if (!W_.has_ple || !ple_raw_pf || ci >= chunk_plan.size()) return;
        const size_t o = chunk_plan[ci].first;
        const int len = chunk_plan[ci].second;
        int64_t id0 = pf_init0, id1 = pf_init1;
        if (o >= 2) { id0 = tokens[o - 2]; id1 = tokens[o - 1]; }
        else if (o == 1) { id0 = pf_init1; id1 = tokens[0]; }
        start_ple_prefetch_chunk(tokens.data() + o, len, id0, id1);
    };
    bool ple_pf_started = false;
    if (W_.has_ple && ple_raw_pf && !chunk_plan.empty()) {
        start_chunk_ple_pf(0);
        ple_pf_started = true;
    }
    struct EmbedChunk {
        std::vector<int32_t> tok_uid;
        std::vector<int8_t> tok_vision;
        std::vector<uint16_t> embed_unique;
    };
    auto prepare_embed_chunk = [&](size_t chunk_off, int chunk_len, int64_t chunk_pos) {
        EmbedChunk out;
        out.tok_uid.assign((size_t)chunk_len, -1);
        out.tok_vision.assign((size_t)chunk_len, 0);
        std::vector<int64_t> uids;
        std::unordered_map<int64_t, int32_t> uid_map;
        uid_map.reserve((size_t)chunk_len * 2u);
        for (int t = 0; t < chunk_len; ++t) {
            const int64_t tok = tokens[chunk_off + (size_t)t];
            if (tok < 0 || tok >= cfg.vocab_size)
                throw std::runtime_error("token out of range");
            const int64_t gpos = chunk_pos + (int64_t)t;
            bool vis = false;
            for (const auto& sp : vision_spans_) {
                if (gpos >= sp.pos_start && gpos < sp.pos_start + sp.n_rows) {
                    vis = true;
                    break;
                }
            }
            if (vis) {
                out.tok_vision[(size_t)t] = 1;
                continue;
            }
            auto ins = uid_map.emplace(tok, (int32_t)uids.size());
            if (ins.second) uids.push_back(tok);
            out.tok_uid[(size_t)t] = ins.first->second;
        }
        if (uids.size() > 1) {
            std::sort(uids.begin(), uids.end());
            std::unordered_map<int64_t, int32_t> sorted_map;
            sorted_map.reserve(uids.size() * 2u);
            for (size_t i = 0; i < uids.size(); ++i) sorted_map[uids[i]] = (int32_t)i;
            for (int t = 0; t < chunk_len; ++t) {
                if (out.tok_vision[(size_t)t]) continue;
                out.tok_uid[(size_t)t] = sorted_map[tokens[chunk_off + (size_t)t]];
            }
        }
        const size_t erow_bytes = (size_t)D_ * 2;
        out.embed_unique.resize(uids.size() * (size_t)D_);
        if (!uids.empty()) {
            const int efd = W_.source.file_fd(W_.embed.src_file);
            bool ok_batch = false;
            struct EIoRing {
                struct io_uring ring{};
                bool ok = false;
                EIoRing() { ok = (io_uring_queue_init(128, &ring, 0) == 0); }
                ~EIoRing() { if (ok) io_uring_queue_exit(&ring); }
            };
            EIoRing holder;
            if (holder.ok && efd >= 0) {
                struct io_uring& ring = holder.ring;
                constexpr int kQD = 64;
                size_t next = 0, done = 0;
                int inflight = 0;
                bool bad = false;
                while (done < uids.size() && !bad) {
                    while (next < uids.size() && inflight < kQD) {
                        struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
                        if (!sqe) break;
                        io_uring_prep_read(sqe, efd,
                                           out.embed_unique.data() + next * (size_t)D_,
                                           (unsigned)erow_bytes,
                                           (off_t)(W_.embed.src_offset +
                                                   (uint64_t)uids[next] * erow_bytes));
                        io_uring_sqe_set_data64(sqe, (uint64_t)next);
                        ++next;
                        ++inflight;
                    }
                    if (inflight == 0) { bad = true; break; }
                    if (io_uring_submit(&ring) < 0) { bad = true; break; }
                    struct io_uring_cqe* cqe = nullptr;
                    if (io_uring_wait_cqe(&ring, &cqe) < 0) { bad = true; break; }
                    struct io_uring_cqe* batch[32];
                    unsigned nr = io_uring_peek_batch_cqe(&ring, batch, 32);
                    if (nr == 0) { batch[0] = cqe; nr = 1; }
                    for (unsigned bi = 0; bi < nr; ++bi) {
                        struct io_uring_cqe* cq = batch[bi];
                        if (cq->res != (int)erow_bytes) bad = true;
                        io_uring_cqe_seen(&ring, cq);
                        --inflight;
                        ++done;
                    }
                }
                ok_batch = !bad && done == uids.size();
            }
            if (!ok_batch) {
                for (size_t i = 0; i < uids.size(); ++i)
                    W_.source.read_at(W_.embed.src_file,
                                      out.embed_unique.data() + i * (size_t)D_,
                                      erow_bytes, W_.embed.src_offset +
                                      (uint64_t)uids[i] * erow_bytes);
            }
        }
        return out;
    };
    EmbedChunk embed_prefetched;
    bool embed_pf_ready = false;
    std::string embed_pf_error;
    std::jthread embed_pf_thread;
    size_t chunk_idx = 0;
    while (off < tokens.size()) {
        if (chunk_idx >= chunk_plan.size() || chunk_plan[chunk_idx].first != off)
            throw std::runtime_error("forward_prefill: chunk plan mismatch");
        const int S = chunk_plan[chunk_idx].second;
        const bool long_ctx = long_only || (cache_len_ >= gpu_kv_cap_);
        prefill_ram_fill_ = prefill_start_empty && (off + (size_t)S >= tokens.size());
        if (long_ctx) {
            ensure_prefill_kv(cache_len_ + S);
            allocated_long = true;
        }
        const int64_t pos_chunk0 = cache_len_;
        if (progress) {
            double el = pnow() - t_start_pf;
            std::fprintf(stderr, "[pf] superchunk start pos=%lld S=%d long=%d elapsed=%.1fs\n",
                         (long long)pos_chunk0, S, long_ctx ? 1 : 0, el);
            std::fflush(stderr);
        }
        if (layer_prefetch) launch_prefetch(0);
        arena_used_ = 0;
        float* streams = alloc_f32((size_t)S * H_ * D_);
        const int persist_end = (int)arena_used_;
        std::vector<uint16_t> kv_host_k, kv_host_v;
        std::vector<int8_t> kv_host_kq, kv_host_vq;
        std::vector<uint16_t> kv_host_ks, kv_host_vs;
        double temb0 = pnow();
        static const bool eprof = std::getenv("XXQ_EMB_PROFILE") != nullptr;
        double te_prep = 0, te_cpu = 0, te_h2d = 0, te_gpu = 0;
        EmbedChunk cur_embed;
        double te_mark = pnow();
        if (embed_pf_thread.joinable()) {
            embed_pf_thread.join();
            if (!embed_pf_error.empty()) {
                const std::string msg = embed_pf_error;
                embed_pf_error.clear();
                throw std::runtime_error("embedding prefetch failed: " + msg);
            }
            if (!embed_pf_ready) throw std::runtime_error("embedding prefetch missing");
            cur_embed = std::move(embed_prefetched);
            embed_pf_ready = false;
        } else {
            cur_embed = prepare_embed_chunk(off, S, pos_chunk0);
        }
        if (eprof) te_prep = pnow() - te_mark;
        const bool embed_bf16 = (W_.embed.dtype == "BF16");
        for (int sub = 0; sub < S; sub += kSub) {
            const int m = std::min(kSub, S - sub);
            arena_used_ = persist_end;
            double tc0 = eprof ? pnow() : 0.0;
            std::vector<float> emb_host((size_t)m * D_);
            for (int t = 0; t < m; ++t) {
                const int tt = sub + t;
                const int64_t gpos = pos_chunk0 + tt;
                if (cur_embed.tok_vision[(size_t)tt]) {
                    const float* vrow = nullptr;
                    for (const auto& sp : vision_spans_) {
                        if (gpos >= sp.pos_start && gpos < sp.pos_start + sp.n_rows) {
                            vrow = vision_rows_.data() +
                                   (sp.row_start + (gpos - sp.pos_start)) * (int64_t)D_;
                            break;
                        }
                    }
                    if (vrow) std::memcpy(emb_host.data() + (size_t)t * D_, vrow,
                                          (size_t)D_ * sizeof(float));
                    continue;
                }
                const uint16_t* raw =
                    cur_embed.embed_unique.data() + (size_t)cur_embed.tok_uid[(size_t)tt] * (size_t)D_;
                float* dst = emb_host.data() + (size_t)t * D_;
                if (embed_bf16) {
                    int i = 0;
                    for (; i + 16 <= D_; i += 16) {
                        const __m256i h = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(raw + i));
                        const __m256i lo = _mm256_slli_epi32(
                            _mm256_cvtepu16_epi32(_mm256_castsi256_si128(h)), 16);
                        const __m256i hi = _mm256_slli_epi32(
                            _mm256_cvtepu16_epi32(_mm256_extracti128_si256(h, 1)), 16);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), lo);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 8), hi);
                    }
                    for (; i < D_; ++i) {
                        const uint32_t u = (uint32_t)raw[i] << 16;
                        std::memcpy(dst + i, &u, 4);
                    }
                } else {
                    for (int i = 0; i < D_; ++i) dst[i] = f16_to_f32(raw[i]);
                }
            }
            double tc1 = eprof ? pnow() : 0.0;
            if (eprof) te_cpu += tc1 - tc0;
            float* emb_dev = alloc_f32(m * D_);
            cuda_ok(cudaMemcpy(emb_dev, emb_host.data(), emb_host.size() * sizeof(float),
                               cudaMemcpyHostToDevice),
                     "copy prefill emb");
            double tc2 = eprof ? pnow() : 0.0;
            if (eprof) te_h2d += tc2 - tc1;
            psync(); double te0 = pnow();
            cuda::expand_streams_batch(emb_dev, m, streams + (size_t)sub * H_ * D_, H_, D_, 0);
            psync(); tp_embed += pnow() - te0;
            if (eprof) te_gpu += pnow() - tc2;
        }
        const size_t embed_uniq_count =
            D_ > 0 ? cur_embed.embed_unique.size() / (size_t)D_ : 0;
        {
            EmbedChunk empty;
            cur_embed = std::move(empty);
        }
        if (chunk_idx + 1 < chunk_plan.size()) {
            const size_t noff = chunk_plan[chunk_idx + 1].first;
            const int nlen = chunk_plan[chunk_idx + 1].second;
            const int64_t npos = pos_chunk0 + (int64_t)S;
            embed_pf_ready = false;
            embed_pf_error.clear();
            embed_pf_thread = std::jthread(
                [this, &tokens, noff, nlen, npos, &prepare_embed_chunk,
                 &embed_prefetched, &embed_pf_ready, &embed_pf_error]() {
                    try {
                        embed_prefetched = prepare_embed_chunk(noff, (int)nlen, npos);
                        embed_pf_ready = true;
                    } catch (const std::exception& e) {
                        embed_pf_error = e.what();
                    } catch (...) {
                        embed_pf_error = "unknown error";
                    }
                });
        }
        if (eprof) {
            std::fprintf(stderr, "embprof[S=%d uniq=%zu]: prep=%.4f cpu=%.4f h2d=%.4f gpu=%.4f total=%.4f\n",
                         S, embed_uniq_count, te_prep, te_cpu, te_h2d, te_gpu, pnow() - temb0);
        }
        tp_emball += pnow() - temb0;
        int df_cap_s0 = S, df_cap_n = 0;
        std::vector<uint16_t> df_pf_taps_bf16;
        if (dflash2_.loaded() && S > 0) {
            const int64_t win = dflash2_.cfg().sliding_window;
            const int64_t tail_start = std::max<int64_t>(0, (int64_t)tokens.size() - win);
            df_cap_s0 = (int)std::max<int64_t>(0, tail_start - (int64_t)off);
            if (df_cap_s0 < S) {
                df_cap_n = S - df_cap_s0;
                df_pf_taps_bf16.resize((size_t)df_cap_n * (size_t)dflash2_.tap_ld());
            }
        }
        for (int i = 0; i < cfg.num_hidden_layers; ++i) {
            const LayerWeights& lw = W_.layers[i];
            if (i == 1 && W_.has_ple && S > 0 && ple_pf) {
                if (ple_prefetch_thread_.joinable()) ple_prefetch_thread_.join();
                const int64_t pf_id0 = ple_ids_[0], pf_id1 = ple_ids_[1];
                ple_prefetch_thread_ = std::thread([this, &tokens, off, S, pf_id0, pf_id1]() {
                    prefetch_ple_pages(tokens.data() + off, S, pf_id0, pf_id1);
                });
            }
            if (layer_prefetch) {
                double pw0 = pnow();
                wait_prefetch_for(i);
                double pw1 = pnow();
                tp_prefwait += pw1 - pw0;
                {
                    // Stage this layer's expert records into VRAM before batch-0 attention so the
                    // async H2D overlaps HC/attention compute; stream 0 must be idle before any
                    // previous-layer slots can be overwritten.
                    cuda_ok(cudaStreamSynchronize(0), "layer prefetch preload sync");
                    const size_t rec = (size_t)exp_record_size_;
                    if (prefill_defer_fill_ && exp_slots_ == cfg.num_experts &&
                        exp_prefetch_pinned_ && exp_prefetch_ready_buf_) {
                        init_expert_cache_meta();
                        for (int e = 0; e < cfg.num_experts; ++e) {
                            const int key = i * cfg.num_experts + e;
                            exp_map_[(size_t)key] = e;
                            exp_slot_mapidx_[(size_t)e] = key;
                            lru_push_front(e, exp_prev_, exp_next_, exp_head_, exp_tail_);
                            exp_loaded_++;
                        }
                        exp_free_.clear();
                        const int E = cfg.num_experts;
                        for (int e = 0; e < E; ++e) {
                            const int key = i * E + e;
                            const int rslot = (key >= 0 && key < (int)ram_map_.size())
                                ? ram_map_[(size_t)key] : -1;
                            const uint8_t* src = (rslot >= 0 && ram_pinned_)
                                ? ram_slot_ptr(rslot)
                                : (exp_prefetch_ready_buf_ + (size_t)e * rec);
                            cuda_ok(cudaMemcpyAsync(exp_cache_dev_ + (size_t)e * rec, src, rec,
                                                    cudaMemcpyHostToDevice, aux_stream_),
                                    "bulk expert layer H2D");
                        }
                        expert_copies_pending_ = true;
                    } else {
                        for (int e = 0; e < cfg.num_experts; ++e)
                            (void)expert_slot_base(i, e);
                    }
                }
                // With two prefetch buffers the next layer's disk read can start immediately and
                // overlap the entire current layer; otherwise it starts after batch-0 MoE.
                if (layer_prefetch && prefetch_double && i + 1 < cfg.num_hidden_layers)
                    launch_prefetch(i + 1);
                tp_preload += pnow() - pw1;
            }
            // Batch several 256-token subchunks into one MoE call so each expert's weights
            // are read from VRAM once per batch instead of once per subchunk.
            static const int kBatchOverride = []() {
                const char* e = std::getenv("XXQ_PREFILL_BATCH");
                return e ? std::atoi(e) : 0;
            }();
            const size_t temp_floats = arena_floats_ - (size_t)persist_end;
            auto batch_fits = [&](int b) -> bool {
                const size_t moe_req = (size_t)b * 27941u + (6u << 20);
                const size_t attn_req = (size_t)b * 8196u + (122u << 20);
                const size_t req = std::max(moe_req, attn_req);
                return req + (2u << 20) <= temp_floats;
            };
            int kMoeBatchTokens = 4096;
            if (kBatchOverride == 4096 || kBatchOverride == 8192 || kBatchOverride == 12288) {
                kMoeBatchTokens = kBatchOverride;
            } else if (batch_fits(12288)) {
                kMoeBatchTokens = 12288;
            } else if (batch_fits(8192)) {
                kMoeBatchTokens = 8192;
            }
            if (std::getenv("XXQ_PREFILL_PROFILE")) {
                std::fprintf(stderr, "[pf] batch_tokens=%d temp=%.0fMiB\n", kMoeBatchTokens,
                             temp_floats * sizeof(float) / (1024.0 * 1024.0));
            }
            for (int bsub = 0; bsub < S; bsub += kMoeBatchTokens) {
                const int batch_tokens = std::min(kMoeBatchTokens, S - bsub);
                trace_pf_bsub_ = bsub;
                if (trace_writer_.dump_prefill() && i == 0 && bsub == 0) {
                    const size_t need = (size_t)S * (size_t)cfg.num_hidden_layers *
                                        (size_t)cfg.num_experts_per_tok;
                    trace_pf_S_ = S;
                    trace_pf_sel_.assign(need, 0);
                    trace_pf_rw_.assign(need, 0);
                }
                arena_used_ = persist_end;
                float* mixed2_all = alloc_f32((size_t)batch_tokens * D_);
                float* mlp_out_all = alloc_f32((size_t)batch_tokens * D_);
                float* post2_all = alloc_f32((size_t)batch_tokens * H_);
                const int keep_end = (int)arena_used_;
                float* batch_streams = streams + (size_t)bsub * H_ * D_;
                // PLE runs sequentially over the batch's tokens (causal conv state).
                if (W_.has_ple && cfg.ple_before_layer(i)) {
                    arena_used_ = keep_end;
                    psync(); double t0p = pnow();
                    float* ple_emb_all = alloc_f32((size_t)batch_tokens * cfg.ple_embed_dim);
                    ple_prepare_emb_batch(tokens.data() + off + (size_t)bsub, batch_tokens,
                                          ple_emb_all);
                    psync(); tp_ple += pnow() - t0p;
                    const int ple_base = (int)arena_used_;
                    for (int local = 0; local < batch_tokens; local += kSub) {
                        const int m = std::min(kSub, batch_tokens - local);
                        const int sub = bsub + local;
                        float* srow = streams + (size_t)sub * H_ * D_;
                        arena_used_ = ple_base;
                        psync(); double t1p = pnow();
                        ple_prefill(ple_emb_all + (size_t)local * cfg.ple_embed_dim, m, srow);
                        psync(); tp_ple += pnow() - t1p;
                    }
                }
                // Attention-phase inputs (freed before HC MLP/MoE temp).
                arena_used_ = keep_end;
                float* mixed_all = alloc_f32((size_t)batch_tokens * D_);
                float* post_all = alloc_f32((size_t)batch_tokens * H_);
                const int attn_keep_end = (int)arena_used_;
                arena_used_ = attn_keep_end;
                psync(); double th0p = pnow();
                hc_mix_prefill(lw.attn_hc, batch_streams, true, post_all, mixed_all, batch_tokens);
                if (df_cap_n > 0) {
                    const int dslot = dflash2_tap_slot(i);
                    if (dslot >= 0) {
                        const int ov0 = std::max(bsub, df_cap_s0);
                        const int ov1 = std::min(bsub + batch_tokens, df_cap_s0 + df_cap_n);
                        if (ov1 > ov0) {
                            const int tld = dflash2_.tap_ld();
                            dflash2_.copy_tap_rows_bf16_to_host(
                                mixed_all + (size_t)(ov0 - bsub) * D_,
                                df_pf_taps_bf16.data() + (size_t)(ov0 - df_cap_s0) * tld +
                                    (size_t)dslot * D_,
                                tld, ov1 - ov0, D_, 0);
                        }
                    }
                }
                psync(); tp_hc += pnow() - th0p;
                arena_used_ = attn_keep_end;
                float* attn_out_batch = alloc_f32((size_t)batch_tokens * D_);
                const int attn_work_end = (int)arena_used_;
                if (!lw.is_full) {
                    double tatt0 = pnow();
                    for (int local = 0; local < batch_tokens; local += 4096) {
                        const int m = std::min(4096, batch_tokens - local);
                        arena_used_ = attn_work_end;
                        gdn_layer_prefill(lw, state_dev_[i], mixed_all + (size_t)local * D_, m,
                                          attn_out_batch + (size_t)local * D_);
                    }
                    psync(); tp_gdn += pnow() - tatt0;
                } else {
                    double tatt0 = pnow();
                    static const int kQsaSub = []() {
                        const char* e = std::getenv("XXQ_QSA_SUB");
                        int v = e ? std::atoi(e) : 1024;
                        if (v < 1) v = 1;
                        if (v > 4096) v = 4096;
                        return v;
                    }();
                    for (int local = 0; local < batch_tokens; local += kQsaSub) {
                        const int m = std::min(kQsaSub, batch_tokens - local);
                        const int sub = bsub + local;
                        const int64_t pos0 = pos_chunk0 + sub;
                        arena_used_ = attn_work_end;
                        qsa_layer_prefill(lw, state_dev_[i], mixed_all + (size_t)local * D_, m, pos0,
                                          attn_out_batch + (size_t)local * D_,
                                          long_ctx && sub == 0, long_ctx);
                    }
                    psync(); tp_qsa += pnow() - tatt0;
                }
                arena_used_ = keep_end;
                psync(); double th1p = pnow();
                apply_hc_mix_prefill(lw.mlp_hc, batch_streams, post_all, attn_out_batch,
                                     batch_tokens, post2_all, mixed2_all);
                psync(); tp_hc += pnow() - th1p;
                arena_used_ = keep_end;
                psync(); double tm0p = pnow();
                arena_used_ = (size_t)keep_end;
                moe_layer_prefill(lw, i, mixed2_all, batch_tokens, mlp_out_all, batch_streams,
                                  post2_all);
                psync(); tp_moe += pnow() - tm0p;
                if (layer_prefetch && !prefetch_double && bsub == 0 &&
                    i + 1 < cfg.num_hidden_layers)
                    launch_prefetch(i + 1);
                arena_used_ = keep_end;
                // apply_streams is fused into the MoE finalize epilogue above.
                psync();
                arena_used_ = persist_end;
            }
            if (i == last_ple_layer && ple_pf_started) {
                wait_ple_prefetch_chunk();
                ple_pf_started = false;
                if (chunk_idx + 1 < chunk_plan.size()) {
                    start_chunk_ple_pf(chunk_idx + 1);
                    ple_pf_started = true;
                }
            }
            double kw0 = pnow();
            if (lw.is_full) {
                const int slot = qsa_slot_.at(i);
                auto ensure_kv_wb_pin = [&](size_t need) -> uint8_t* {
                    if (kv_wb_pin_bytes_ < need) {
                        if (kv_wb_pin_) { cudaFreeHost(kv_wb_pin_); kv_wb_pin_ = nullptr; kv_wb_pin_bytes_ = 0; }
                        size_t cap = (need + 4095) & ~(size_t)4095;
                        cuda_ok(cudaHostAlloc(&kv_wb_pin_, cap, cudaHostAllocDefault),
                                "cudaHostAlloc kv writeback staging");
                        kv_wb_pin_bytes_ = cap;
                    }
                    return kv_wb_pin_;
                };
                if (kv_q8_) {
                    const size_t nvals = (size_t)S * (size_t)kv_dim_;
                    const size_t nsc = (size_t)S * (size_t)kv_scale_count_;
                    const size_t kbytes = nvals;
                    const size_t sbytes = nsc * sizeof(uint16_t);
                    const size_t off_v = (kbytes + 255) & ~(size_t)255;
                    const size_t off_ks = (off_v + kbytes + 255) & ~(size_t)255;
                    const size_t off_vs = (off_ks + sbytes + 255) & ~(size_t)255;
                    uint8_t* pin = ensure_kv_wb_pin(off_vs + sbytes);
                    int8_t* h_kq = reinterpret_cast<int8_t*>(pin);
                    int8_t* h_vq = reinterpret_cast<int8_t*>(pin + off_v);
                    uint16_t* h_ks = reinterpret_cast<uint16_t*>(pin + off_ks);
                    uint16_t* h_vs = reinterpret_cast<uint16_t*>(pin + off_vs);
                    const int8_t* k_src =
                        long_ctx ? (pref_kq_ + (size_t)pos_chunk0 * kv_dim_)
                                 : (state_dev_[i].kq_cache + (size_t)pos_chunk0 * kv_dim_);
                    const int8_t* v_src =
                        long_ctx ? (pref_vq_ + (size_t)pos_chunk0 * kv_dim_)
                                 : (state_dev_[i].vq_cache + (size_t)pos_chunk0 * kv_dim_);
                    const uint16_t* ks_src =
                        long_ctx ? (pref_kqs_ + (size_t)pos_chunk0 * kv_scale_count_)
                                 : (state_dev_[i].kq_scale + (size_t)pos_chunk0 * kv_scale_count_);
                    const uint16_t* vs_src =
                        long_ctx ? (pref_vqs_ + (size_t)pos_chunk0 * kv_scale_count_)
                                 : (state_dev_[i].vq_scale + (size_t)pos_chunk0 * kv_scale_count_);
                    cuda_ok(cudaMemcpyAsync(h_kq, k_src, kbytes, cudaMemcpyDeviceToHost, 0),
                            "prefill q8 kv k bulk d2h");
                    cuda_ok(cudaMemcpyAsync(h_vq, v_src, kbytes, cudaMemcpyDeviceToHost, 0),
                            "prefill q8 kv v bulk d2h");
                    cuda_ok(cudaMemcpyAsync(h_ks, ks_src, sbytes, cudaMemcpyDeviceToHost, 0),
                            "prefill q8 kv ks bulk d2h");
                    cuda_ok(cudaMemcpyAsync(h_vs, vs_src, sbytes, cudaMemcpyDeviceToHost, 0),
                            "prefill q8 kv vs bulk d2h");
                    cuda_ok(cudaStreamSynchronize(0), "prefill q8 kv bulk sync");
                    double kd1 = pnow(); tp_kvd2h += kd1 - kw0;
                    kv_.append_range_q8(slot, pos_chunk0, S, h_kq, h_vq, h_ks, h_vs);
                    tp_kvapp += pnow() - kd1;
                } else {
                    const size_t nvals = (size_t)S * (size_t)kv_dim_;
                    const size_t bytes = nvals * sizeof(uint16_t);
                    const size_t off_v = (bytes + 255) & ~(size_t)255;
                    uint8_t* pin = ensure_kv_wb_pin(off_v + bytes);
                    uint16_t* h_k = reinterpret_cast<uint16_t*>(pin);
                    uint16_t* h_v = reinterpret_cast<uint16_t*>(pin + off_v);
                    const uint16_t* k_src = long_ctx ? (pref_k_ + (size_t)pos_chunk0 * kv_dim_)
                                                     : (state_dev_[i].k_cache + (size_t)pos_chunk0 * kv_dim_);
                    const uint16_t* v_src = long_ctx ? (pref_v_ + (size_t)pos_chunk0 * kv_dim_)
                                                     : (state_dev_[i].v_cache + (size_t)pos_chunk0 * kv_dim_);
                    cuda_ok(cudaMemcpyAsync(h_k, k_src, bytes, cudaMemcpyDeviceToHost, 0),
                            "prefill kv k bulk d2h");
                    cuda_ok(cudaMemcpyAsync(h_v, v_src, bytes, cudaMemcpyDeviceToHost, 0),
                            "prefill kv v bulk d2h");
                    cuda_ok(cudaStreamSynchronize(0), "prefill kv bulk sync");
                    kv_.append_range(slot, pos_chunk0, S, h_k, h_v);
                }
            }
            psync(); tp_kvwb += pnow() - kw0;
        }
        if (trace_writer_.dump_prefill() && trace_pf_S_ == S && S > 0) {
            const size_t L = (size_t)cfg.num_hidden_layers;
            const size_t K = (size_t)cfg.num_experts_per_tok;
            const size_t LK = L * K;
            const size_t avail_f = (arena_floats_ > (size_t)persist_end) ? (arena_floats_ - (size_t)persist_end) : 0;
            const int max_bt = (int)std::min<size_t>(1024, avail_f / (size_t)D_);
            if (max_bt > 0) {
                trace_hidden_f32_.resize((size_t)max_bt * (size_t)D_);
                for (int b = 0; b < S; b += max_bt) {
                    const int bt = std::min(max_bt, S - b);
                    arena_used_ = persist_end;
                    float* pf_final = alloc_f32((size_t)bt * (size_t)D_);
                    hc_mix_prefill(W_.mixer, streams + (size_t)b * H_ * D_, false, nullptr,
                                   pf_final, bt);
                    cuda_ok(cudaMemcpyAsync(trace_hidden_f32_.data(), pf_final,
                                            (size_t)bt * (size_t)D_ * sizeof(float),
                                            cudaMemcpyDeviceToHost, 0),
                            "trace prefill hidden d2h");
                    cuda_ok(cudaStreamSynchronize(0), "trace prefill hidden sync");
                    for (int t = 0; t < bt; ++t) {
                        const float* row = trace_hidden_f32_.data() + (size_t)t * (size_t)D_;
                        for (int d = 0; d < D_; ++d)
                            trace_hidden_f16_[(size_t)d] = TraceWriter::float_to_f16(row[d]);
                        const size_t rbase = (size_t)(b + t) * LK;
                        trace_writer_.write_record(1, 1, trace_new_req_, trace_hidden_f16_.data(),
                                                   trace_pf_sel_.data() + rbase,
                                                   trace_pf_rw_.data() + rbase);
                        trace_new_req_ = false;
                    }
                }
            }
            trace_pf_S_ = 0;
        }
        if (mtp_spec_) {
            arena_used_ = persist_end;
            mtp_prepare_prompt_superchunk(tokens.data() + off, streams, S, pos_chunk0);
        }
        if (dflash2_.loaded() && df_cap_n > 0) {
            dflash2_.commit_context_bf16_host(df_pf_taps_bf16.data(), pos_chunk0 + df_cap_s0,
                                              df_cap_n, 0);
            std::vector<uint16_t>().swap(df_pf_taps_bf16);
        }
        arena_used_ = 0;
        cache_len_ += S;
        off += (size_t)S;
        ++chunk_idx;
        if (ple_prefetch_thread_.joinable()) ple_prefetch_thread_.join();
        if (on_progress) on_progress((int64_t)off);
        if (progress) {
            double el = pnow() - t_start_pf;
            std::fprintf(stderr, "[pf] superchunk done  pos=%lld S=%d elapsed=%.1fs rate=%.1f tok/s\n",
                         (long long)(cache_len_ - S), S, el, (double)cache_len_ / (el > 1e-9 ? el : 1));
            std::fflush(stderr);
        }
    }
    if (ple_pf_thread_.joinable()) ple_pf_thread_.join();
    if (ple_pf_buf_) { ::free(ple_pf_buf_); ple_pf_buf_ = nullptr; ple_pf_buf_cap_ = 0; }
    ple_pf_tokens_ = nullptr;
    ple_pf_len_ = 0;
    if (allocated_long) free_prefill_kv();
    } catch (...) {
        if (ple_prefetch_thread_.joinable()) ple_prefetch_thread_.join();
        if (ple_pf_thread_.joinable()) ple_pf_thread_.join();
        if (ple_pf_buf_) { ::free(ple_pf_buf_); ple_pf_buf_ = nullptr; ple_pf_buf_cap_ = 0; }
        ple_pf_tokens_ = nullptr;
        ple_pf_len_ = 0;
        if (layer_prefetch) cleanup_prefetch();
        if (allocated_long) free_prefill_kv();
        if (temp_arena) {
            cudaFree(arena_);
            vram_bytes_ -= arena_floats_ * sizeof(float);
            arena_ = saved_arena;
            arena_floats_ = saved_arena_floats;
            arena_used_ = saved_arena_used;
        }
        if (!lmhead_dev_) { try { reload_lmhead_vram(); } catch (...) {} }
        if (shrunk_experts) {
            try { resize_expert_cache(saved_exp_slots); } catch (...) {}
        }
        if (mirror_released_ && cache_len_ + (int64_t)total_new <= gpu_kv_cap_) {
            try { ensure_gpu_kv_mirror(); } catch (...) {}
        }
        in_prefill_ = false;
        prefill_ram_fill_ = false;
        prefill_track_counts_ = false;
        prefill_defer_fill_ = false;
        throw;
    }
    if (pprof) {
        std::fprintf(stderr, "prefill_prof: embed=%.3f emball=%.3f ple=%.3f hc=%.3f gdn=%.3f qsa=%.3f moe=%.3f apply=%.3f prefwait=%.3f preload=%.3f kvwb=%.3f kv_d2h=%.3f kv_app=%.3f\n",
                     tp_embed, tp_emball, tp_ple, tp_hc, tp_gdn, tp_qsa, tp_moe, tp_apply, tp_prefwait, tp_preload, tp_kvwb, tp_kvd2h, tp_kvapp);
    }
    double trs0 = pnow();
    if (temp_arena) {
        cudaFree(arena_);
        vram_bytes_ -= arena_floats_ * sizeof(float);
        arena_ = saved_arena;
        arena_floats_ = saved_arena_floats;
        arena_used_ = saved_arena_used;
    }
    if (layer_prefetch) {
        cleanup_prefetch();
        static const bool post_pf_regrow = env_flag("XXQ_POST_PREFILL_REGROW", true);
        if (post_pf_regrow && dynamic_ram_cache_ && ram_active_slots_ < ram_max_slots_)
            regrow_ram_cache();
    }
    if (!lmhead_dev_ && cache_len_ >= 0) reload_lmhead_vram();
    if (shrunk_experts) {
        int target_slots = saved_exp_slots;
        if (mirror_released_ && mirror_freed_bytes_ > (32ull << 20)) {
            const int extra = (int)((mirror_freed_bytes_ - (32ull << 20)) /
                                    (size_t)exp_record_size_);
            const int max_keys = W_.cfg.num_hidden_layers * W_.cfg.num_experts;
            target_slots = std::min(max_keys, saved_exp_slots + extra);
        }
        // Clamp target_slots to what actually fits after lm_head and prefetch cleanup.
        size_t free_b = 0, total_b = 0;
        if (exp_record_size_ > 0 && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            const size_t old_bytes = (size_t)exp_slots_ * (size_t)exp_record_size_;
            const size_t avail = free_b + old_bytes;
            const size_t reserve = 64ull << 20;
            const int fit_slots = avail > reserve
                ? (int)((avail - reserve) / (size_t)exp_record_size_) : 256;
            target_slots = std::max(exp_slots_, std::min(target_slots, fit_slots));
        }
        if (target_slots > exp_slots_) {
            resize_expert_cache(target_slots);
            warm_vram_from_ram();
        }
    }
    if (!std::getenv("XXQ_EXPERT_ODIRECT_ALWAYS")) {
        // After prefill, decode expert misses use buffered reads so the OS page cache becomes a
        // third (clean, reclaimable) expert tier: repeated misses become memory reads with no SSD I/O.
        close_odirect_fds();
        for (int fi = 0; fi < W_.source.source_file_count(); ++fi) {
            if (fi == W_.source.ple_file) continue;
            (void)::posix_fadvise(W_.source.file_fd(fi), 0, 0, POSIX_FADV_RANDOM);
        }
        log_info("expert reads: buffered decode (page-cache expert tier, FADV_RANDOM)");
        drop_page_cache_for_ram_keys();
    }
    in_prefill_ = false;
    prefill_ram_fill_ = false;
    prefill_track_counts_ = false;
    prefill_defer_fill_ = false;
    if (pprof) {
        std::fprintf(stderr, "prefill_tail: restore_cleanup=%.3f\n", pnow() - trs0);
    }
}

bool GpuModel::has_vision_model() const { return W_.source.has_section("vision"); }

bool GpuModel::encode_image_file(const std::string& path, vision::EncodedImage& out, std::string& err) {
    if (!has_vision_model()) { err = "model has no vision tower"; return false; }
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open image file " + path; return false; }
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (bytes.empty()) { err = "empty image file"; return false; }
    vision::Geometry geo;
    std::vector<float> patches;
    vision::Size canvas;
    if (!vision::prepare_image(bytes.data(), bytes.size(), geo, patches, canvas, err, vision_max_pixels_))
        return false;
    const int gx = canvas.w / geo.patch, gy = canvas.h / geo.patch;
    vision::VisionLayout layout;
    try {
        layout = vision::make_vision_layout(gx, gy);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    const vision::VisionWeightLayout wlay = vision::make_vision_weight_layout();
    const bool vision_cache_off = std::getenv("XXQ_NO_VISION") ||
        (std::getenv("XXQ_VISION_CACHE") && std::atoi(std::getenv("XXQ_VISION_CACHE")) == 0);
    if (!vision_weight_cache_ && !vision_weight_cache_failed_ && !vision_cache_off) {
        const int old_slots = exp_slots_;
        bool cache_shrunk = false;
        size_t free_b = 0, total_b = 0;
        cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo vision cache");
        if (free_b < wlay.total + (64ull << 20) && exp_slots_ > 256) {
            const size_t rec = (size_t)exp_record_size_;
            const size_t short_by = wlay.total + (64ull << 20) - free_b;
            int release = (int)((short_by + rec - 1) / rec) + 8;
            int target = std::max(256, exp_slots_ - release);
            try {
                resize_expert_cache(target);
                cache_shrunk = true;
            } catch (...) {
                cache_shrunk = false;
            }
        }
        void* vc = nullptr;
        cudaError_t ce2 = cudaMalloc(&vc, wlay.total);
        bool ok_cache = false;
        if (ce2 == cudaSuccess) {
            std::string berr;
            ok_cache = vision::vision_upload_device_cache(W_, wlay, vc, berr);
            if (!ok_cache) {
                cudaFree(vc);
                log_warn("vision weight cache upload failed: %s", berr.c_str());
            }
        } else {
            (void)cudaGetLastError();
        }
        if (ok_cache) {
            vision_weight_cache_ = vc;
            vision_weight_cache_bytes_ = wlay.total;
            vram_bytes_ += wlay.total;
        } else {
            if (cache_shrunk) { try { resize_expert_cache(old_slots); } catch (...) {} }
            vision_weight_cache_failed_ = true;
            log_warn("vision weight cache unavailable; using streaming uploads");
        }
    }
    const vision::VisionLayout wl_use = vision_weight_cache_
        ? vision::make_vision_activation_layout(gx, gy) : layout;
    void* ws = vision_ws_;
    if (vision_ws_bytes_ < wl_use.total) {
        if (vision_ws_) {
            cudaFree(vision_ws_);
            vision_ws_ = nullptr;
            vision_ws_bytes_ = 0;
        }
        ws = nullptr;
        cudaError_t ce = cudaMalloc(&ws, wl_use.total);
        if (ce != cudaSuccess) {
            (void)cudaGetLastError();
            const size_t rec = (size_t)exp_record_size_;
            const size_t want = wl_use.total + (64ull << 20);
            while (!ws && exp_slots_ > 256) {
                size_t free_b = 0, total_b = 0;
                cudaError_t qe = cudaMemGetInfo(&free_b, &total_b);
                if (qe != cudaSuccess) break;
                const size_t short_by = want > free_b ? want - free_b : 0;
                int release = (int)((short_by + rec - 1) / rec) + 8;
                int target = std::max(256, exp_slots_ - release);
                if (target >= exp_slots_) break;
                try {
                    resize_expert_cache(target);
                } catch (...) {
                    break;
                }
                ce = cudaMalloc(&ws, wl_use.total);
                if (ce != cudaSuccess) (void)cudaGetLastError();
            }
        }
        if (!ws) {
            err = std::string("vision workspace allocation failed: ") + cudaGetErrorString(ce);
            return false;
        }
        vision_ws_ = ws;
        vision_ws_bytes_ = wl_use.total;
    }
    bool ok = vision::vision_encode_gpu(
        W_, patches, canvas.w, canvas.h, wl_use, ws, wl_use.total, out, err,
        vision_weight_cache_, vision_weight_cache_ ? &wlay : nullptr, true);
    return ok;
}

void GpuModel::set_vision_context(std::vector<float> rows, std::vector<VisionSpan> spans,
                                  const std::vector<int32_t>& mrope, int64_t mrope_cells) {
    vision_rows_ = std::move(rows);
    vision_spans_ = std::move(spans);
    if (mrope.empty() || mrope_cells <= 0) {
        mrope_active_ = false;
        return;
    }
    if ((int64_t)mrope.size() < mrope_cells * 3) throw std::runtime_error("mrope table too small");
    if (mrope_buf_cells_ < mrope_cells) {
        if (mrope_buf_) { cudaFree(mrope_buf_); mrope_buf_ = nullptr; mrope_buf_cells_ = 0; }
        const size_t bytes = (size_t)mrope_cells * 3 * sizeof(int32_t);
        cuda_ok(cudaMalloc(&mrope_buf_, bytes), "cudaMalloc mrope table");
        mrope_buf_cells_ = mrope_cells;
    }
    cuda_ok(cudaMemcpyAsync(mrope_buf_, mrope.data(), (size_t)mrope_cells * 3 * sizeof(int32_t),
                            cudaMemcpyHostToDevice, 0), "copy mrope table");
    cuda_ok(cudaStreamSynchronize(0), "sync mrope table");
    mrope_active_ = true;
}

void GpuModel::clear_vision_context() {
    mrope_active_ = false;
    vision_spans_.clear();
    std::vector<float>().swap(vision_rows_);
}

GpuModelResult GpuModel::forward(int64_t token, const GpuModelOptions& opt) {
    const ModelConfig& cfg = W_.cfg;
    if (token < 0 || token >= cfg.vocab_size) throw std::runtime_error("token out of range");
    if (cache_len_ >= max_context_tokens_)
        throw std::runtime_error("GpuModel max_context_tokens exceeded");
    const int64_t pos = cache_len_;
    arena_used_ = 0;
    if (mtp_spec_) {
        if (mtp_len_ != pos) throw std::runtime_error("MTP state desynchronized in forward");
        mtp_prepare_kv_batch(&token, target_last_hidden_dev_, pos, 1, true);
    }
    const bool prof = std::getenv("XXQ_PROFILE") != nullptr;
    const bool evprof = std::getenv("XXQ_PROFILE_EVENTS") != nullptr;
    auto pnow = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double host_t0 = pnow();
    std::vector<cudaEvent_t> evs;
    std::vector<const char*> evlbl;
    size_t evn = 0;
    auto ev_ensure = [&]() {
        if (!evs.empty()) return;
        const size_t cap = (size_t)cfg.num_hidden_layers * 16 + 64;
        evs.resize(cap);
        for (auto& e : evs) cudaEventCreate(&e);
        evlbl.reserve(cap);
    };
    auto ev_mark = [&](const char* lbl) {
        if (!evprof) return;
        ev_ensure();
        if (evn < evs.size()) {
            cudaEventRecord(evs[evn], 0);
            if (evn > 0) evlbl.push_back(lbl);
            evn++;
        }
    };
    ev_mark("start");
    double t_ple = 0, t_hc = 0, t_gdn = 0, t_qsa = 0, t_moe = 0, t_apply = 0, t_head = 0;
    auto sync_if_prof = [&]() { if (prof) cudaStreamSynchronize(0); };
    GpuModelResult res;
    if (opt.trace) {
        res.trace.enabled = true;
        res.trace.layers.resize(cfg.num_hidden_layers);
    }

    if (W_.has_ple) ple_prefetch_async(token);
    auto emb = W_.embed_row(token);
    float* embed_dev = alloc_f32(D_);
    cuda_ok(cudaMemcpy(embed_dev, emb.data(), emb.size() * sizeof(float), cudaMemcpyHostToDevice),
             "copy embed");
    if (opt.trace) res.trace.embed = emb;
    float* streams = alloc_f32(H_ * D_);
    cuda::expand_streams(embed_dev, streams, H_, D_);
    ev_mark("embed");
    if (!W_.has_ple && opt.trace) {
        // CPU trace captures expanded streams when no PLE layer exists.
    }

    auto cvt = [&](const float* dev, int n) {
        std::vector<float> v((size_t)n);
        cuda_ok(cudaMemcpy(v.data(), dev, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost), "trace copy");
        return v;
    };

    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        if (W_.has_ple && cfg.ple_before_layer(i)) {
            sync_if_prof(); double tp0 = pnow();
            ev_mark("ple");
            float* emb_ple = alloc_f32(cfg.ple_embed_dim);
            ple_prepare_emb(token, emb_ple);
            float* key = alloc_f32(H_ * D_);
            cuda::matvec_raw_fast(tensor_dev_u16(W_.ple.key_proj), is_bf16(W_.ple.key_proj), emb_ple, key,
                             H_ * D_, cfg.ple_embed_dim);
            cuda::round_half_f32(key, key, H_ * D_);
            float* value = alloc_f32(D_);
            cuda::matvec_raw_fast(tensor_dev_u16(W_.ple.value_proj), is_bf16(W_.ple.value_proj), emb_ple,
                             value, D_, cfg.ple_embed_dim);
            cuda::round_half_f32(value, value, D_);
            float* key_n = alloc_f32(H_ * D_);
            cuda::rms_norm(key, tensor_dev_u16(W_.ple.norm_key), is_bf16(W_.ple.norm_key), key_n, H_, D_,
                           H_, 1.0f, (float)cfg.rms_norm_eps, 0, false);
            float* query_n = alloc_f32(H_ * D_);
            cuda::rms_norm(streams, tensor_dev_u16(W_.ple.norm_query), is_bf16(W_.ple.norm_query), query_n,
                           H_, D_, H_, 1.0f, (float)cfg.rms_norm_eps, 0, false);
            float* gated = alloc_f32(H_ * D_);
            cuda::ple_gate(key_n, query_n, value, gated, H_, D_, 1.0f / std::sqrt((float)D_));
            float* normed = alloc_f32(H_ * D_);
            cuda::rms_norm(gated, tensor_dev_u16(W_.ple.norm_conv), is_bf16(W_.ple.norm_conv), normed, H_,
                           D_, H_, 1.0f, (float)cfg.rms_norm_eps, 0, true);
            int win = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
            cuda::ple_conv_step(tensor_dev_u16(W_.ple.conv1d), ple_conv_state_, normed, gated, streams,
                                H_ * D_, win, cfg.ngram_size);
            sync_if_prof(); t_ple += pnow() - tp0;
            ev_mark("ple");
            if (opt.trace) res.trace.streams_ple = cvt(streams, H_ * D_);
        }
        const LayerWeights& lw = W_.layers[i];
        GpuTraceLayer* lt = opt.trace ? &res.trace.layers[i] : nullptr;
        float* post = alloc_f32(H_);
        float* mixed = alloc_f32(D_);
        sync_if_prof(); double thc0 = pnow();
        ev_mark("hc");
        hc_mix_gpu(lw.attn_hc, streams, true, post, mixed);
        if (dflash2_.loaded()) {
            const int dslot = dflash2_tap_slot(i);
            if (dslot >= 0) {
                cuda_ok(cudaMemcpyAsync(df_ver_taps_dev_ + (size_t)dslot * D_, mixed,
                                        (size_t)D_ * sizeof(float), cudaMemcpyDeviceToDevice, 0),
                        "dflash2 fwd tap");
            }
        }
        sync_if_prof(); t_hc += pnow() - thc0;
        ev_mark("hc");
        if (lt) {
            lt->attn_in = cvt(mixed, D_);
            lt->attn_post = cvt(post, H_);
        }
        float* attn_out = alloc_f32(D_);
        float* attn_out_dummy = attn_out;
        (void)attn_out_dummy;
        sync_if_prof(); double ta0 = pnow();
        ev_mark(lw.is_full ? "qsa" : "gdn");
        if (!lw.is_full) gdn_layer_gpu(lw, state_dev_[i], mixed, attn_out);
        else qsa_layer_gpu(lw, state_dev_[i], mixed, pos, attn_out);
        sync_if_prof(); if (!lw.is_full) t_gdn += pnow() - ta0; else t_qsa += pnow() - ta0;
        ev_mark(lw.is_full ? "qsa" : "gdn");
        if (lt) lt->attn_out = cvt(attn_out, D_);
        sync_if_prof(); double tap0 = pnow();
        ev_mark("apply");
        cuda::apply_streams(streams, post, attn_out, H_, D_);
        sync_if_prof(); t_apply += pnow() - tap0;
        ev_mark("apply");

        float* post2 = alloc_f32(H_);
        float* mixed2 = alloc_f32(D_);
        sync_if_prof(); thc0 = pnow();
        ev_mark("hc");
        hc_mix_gpu(lw.mlp_hc, streams, true, post2, mixed2);
        sync_if_prof(); t_hc += pnow() - thc0;
        ev_mark("hc");
        if (lt) {
            lt->mlp_in = cvt(mixed2, D_);
            lt->mlp_post = cvt(post2, H_);
        }
        float* mlp_out = alloc_f32(D_);
        sync_if_prof(); double tm0 = pnow();
        ev_mark("moe");
        moe_layer_gpu(lw, i, mixed2, mlp_out, lt ? &lt->moe_sel : nullptr);
        sync_if_prof(); t_moe += pnow() - tm0;
        ev_mark("moe");
        if (lt) lt->mlp_out = cvt(mlp_out, D_);
        sync_if_prof(); tap0 = pnow();
        ev_mark("apply");
        cuda::apply_streams(streams, post2, mlp_out, H_, D_);
        sync_if_prof(); t_apply += pnow() - tap0;
        ev_mark("apply");
        if (lt) lt->streams = cvt(streams, H_ * D_);
    }

    sync_if_prof(); double th0 = pnow();
    ev_mark("hc");
    if (mtp_probe_) cuda::round_half_f32(mtp_last_hidden_dev_, streams, H_ * D_, 0);
    if (mtp_spec_) cuda::round_half_f32(target_last_hidden_dev_, streams, H_ * D_, 0);
    float* mixer_post = alloc_f32(H_);
    float* final_mixed = alloc_f32(D_);
    hc_mix_gpu(W_.mixer, streams, false, mixer_post, final_mixed);
    if ((trace_writer_.enabled() || forecaster_.loaded()) && !in_prefill_) {
        cuda_ok(cudaMemcpyAsync(trace_hidden_f32_.data(), final_mixed,
                                (size_t)D_ * sizeof(float), cudaMemcpyDeviceToHost, 0),
                "trace decode hidden d2h");
        cuda_ok(cudaStreamSynchronize(0), "trace decode hidden sync");
        if (trace_writer_.enabled()) {
            for (int d = 0; d < D_; ++d)
                trace_hidden_f16_[(size_t)d] = TraceWriter::float_to_f16(trace_hidden_f32_[(size_t)d]);
            trace_writer_.write_record(1, 1, trace_new_req_, trace_hidden_f16_.data(),
                                       trace_dec_sel_.data(), trace_dec_rw_.data());
            trace_new_req_ = false;
        }
        if (forecaster_.loaded()) {
            forecaster_.submit_window(trace_dec_sel_.data(), nullptr, 1, cfg.num_experts_per_tok,
                                      trace_hidden_f32_.data(), false);
            forecast_swap_step();
        }
    }
    ev_mark("hc");
    ev_mark("head");
    if (opt.trace) res.trace.final_mixed = cvt(final_mixed, D_);

    if (opt.compute_logits) {
        float* logits = alloc_f32(cfg.vocab_size);
        gemv_exl3_dense(W_.lm_head, "lm_head", final_mixed, logits, 1);
        res.logits.resize((size_t)cfg.vocab_size);
        cuda_ok(cudaMemcpy(res.logits.data(), logits, res.logits.size() * sizeof(float),
                           cudaMemcpyDeviceToHost),
                 "copy logits");
    }
    ev_mark("head");
    sync_if_prof(); t_head = pnow() - th0;
    if (evprof && evn > 1) {
        cudaStreamSynchronize(0);
        double acc_embed = 0, acc_ple = 0, acc_hc = 0, acc_gdn = 0, acc_qsa = 0, acc_apply = 0, acc_moe = 0, acc_head = 0, acc_other = 0;
        for (size_t k = 1; k < evn; ++k) {
            float ms = 0;
            cudaEventElapsedTime(&ms, evs[k - 1], evs[k]);
            const char* lbl = (k - 1 < evlbl.size()) ? evlbl[k - 1] : "x";
            if (!strcmp(lbl, "embed")) acc_embed += ms;
            else if (!strcmp(lbl, "ple")) acc_ple += ms;
            else if (!strcmp(lbl, "hc")) acc_hc += ms;
            else if (!strcmp(lbl, "gdn")) acc_gdn += ms;
            else if (!strcmp(lbl, "qsa")) acc_qsa += ms;
            else if (!strcmp(lbl, "apply")) acc_apply += ms;
            else if (!strcmp(lbl, "moe")) acc_moe += ms;
            else if (!strcmp(lbl, "head")) acc_head += ms;
            else acc_other += ms;
        }
        const double host_ms = (pnow() - host_t0) * 1000.0;
        if (std::getenv("XXQ_PROFILE_EVENTS_DETAIL")) {
            std::vector<std::pair<float, std::pair<int, const char*>>> iv;
            for (size_t k = 1; k < evn; ++k) {
                float ms2 = 0; cudaEventElapsedTime(&ms2, evs[k - 1], evs[k]);
                iv.push_back({ms2, {(int)k, (k - 1 < evlbl.size()) ? evlbl[k - 1] : "x"}});
            }
            std::sort(iv.begin(), iv.end(), [](auto& a, auto& b) { return a.first > b.first; });
            for (size_t q = 0; q < iv.size() && q < 14; ++q)
                std::fprintf(stderr, "  evtop idx=%d lbl=%s ms=%.3f\n", iv[q].second.first, iv[q].second.second, iv[q].first);
        }
        const double sum = acc_embed + acc_ple + acc_hc + acc_gdn + acc_qsa + acc_apply + acc_moe + acc_head + acc_other;
        std::fprintf(stderr, "evprof[%lld]: sum=%.2f host=%.2f embed=%.2f ple=%.2f hc=%.2f gdn=%.2f qsa=%.2f moe=%.2f apply=%.2f head=%.2f other=%.2f ms\n",
                     (long long)pos, sum, host_ms, acc_embed, acc_ple, acc_hc, acc_gdn, acc_qsa, acc_moe, acc_apply, acc_head, acc_other);
        for (auto& e : evs) cudaEventDestroy(e);
    }
    if (prof) {
        std::fprintf(stderr, "prof[%lld]: ple=%.4f hc=%.4f gdn=%.4f qsa=%.4f moe=%.4f apply=%.4f head=%.4f exp_load=%.4f\n",
                     (long long)pos, t_ple, t_hc, t_gdn, t_qsa, t_moe, t_apply, t_head, exp_load_s_);
    }
    flush_kv_disk();
    if (dflash2_.loaded()) dflash2_.commit_context(df_ver_taps_dev_, pos, 1, 0);
    cache_len_ = pos + 1;
    return res;
}



void GpuModel::ensure_verify_buffers() {
    if (verify_buffers_allocated_) return;
    const ModelConfig& cfg = W_.cfg;
    if ((int)gdn_layer_ord_.size() != cfg.num_hidden_layers) {
        gdn_layer_ord_.assign((size_t)cfg.num_hidden_layers, -1);
        n_gdn_layers_ = 0;
        for (int i = 0; i < cfg.num_hidden_layers; ++i)
            if (!W_.layers[i].is_full) gdn_layer_ord_[(size_t)i] = n_gdn_layers_++;
    }
    const size_t hc = (size_t)H_ * D_;
    const size_t conv_bytes = (size_t)(2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim +
                                       cfg.linear_num_value_heads * cfg.linear_value_head_dim) *
                              cfg.linear_conv_kernel_dim * 2;
    const size_t gdn_bytes = (size_t)cfg.linear_num_value_heads * cfg.linear_key_head_dim *
                             cfg.linear_value_head_dim * 2;
    snap_gdn_bytes_ = (size_t)n_gdn_layers_ * (conv_bytes + gdn_bytes);
    cuda_ok(cudaMalloc(&snap_gdn_, snap_gdn_bytes_), "mtp snap gdn");
    gdn_alt_conv_.assign((size_t)n_gdn_layers_, nullptr);
    gdn_alt_gdn_.assign((size_t)n_gdn_layers_, nullptr);
    gdn_swapped_.assign((size_t)n_gdn_layers_, 0);
    const size_t gdn_layer_bytes = conv_bytes + gdn_bytes;
    for (int g = 0; g < n_gdn_layers_; ++g) {
        uint8_t* base_g = snap_gdn_ + (size_t)g * gdn_layer_bytes;
        gdn_alt_conv_[(size_t)g] = reinterpret_cast<uint16_t*>(base_g);
        gdn_alt_gdn_[(size_t)g] = reinterpret_cast<uint16_t*>(base_g + conv_bytes);
    }
    const size_t gdn_channels = (size_t)(2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim +
                                         cfg.linear_num_value_heads * cfg.linear_value_head_dim);
    const size_t qkv_bytes = (size_t)n_gdn_layers_ * (size_t)verify_gdn_qkv_cap_ *
                             gdn_channels * sizeof(float);
    const size_t gb_bytes = (size_t)n_gdn_layers_ * (size_t)(2 * verify_gdn_qkv_cap_) *
                            (size_t)cfg.linear_num_value_heads * sizeof(float);
    cuda_ok(cudaMalloc(&verify_gdn_qkv_, qkv_bytes), "mtp verify gdn qkv");
    cuda_ok(cudaMalloc(&verify_gdn_gb_, gb_bytes), "mtp verify gdn gb");
    if (W_.has_ple) {
        int win = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
        snap_ple_bytes_ = hc * (size_t)win * 2;
        cuda_ok(cudaMalloc(&snap_ple_, snap_ple_bytes_), "mtp snap ple");
    }
    cuda_ok(cudaMalloc(&verify_hidden_dev_, (size_t)max_verify_rows_ * hc * sizeof(float)),
             "mtp verify hidden");
    cuda_ok(cudaMalloc(&verify_gdn_mixed_,
                       (size_t)n_gdn_layers_ * (size_t)max_verify_rows_ * D_ * sizeof(float)),
             "mtp verify gdn mixed");
    cuda_ok(cudaMalloc(&verify_ple_normed_, (size_t)max_verify_rows_ * hc * sizeof(float)),
             "mtp verify ple normed");
    const size_t raw_slot_bytes = (size_t)4 * cfg.indexer_head_dim * 2;
    cuda_ok(cudaMalloc(&snap_qsa_raw_, (size_t)n_qsa_ * raw_slot_bytes), "mtp snap qsa raw");
    cuda_ok(cudaMalloc(&verify_qsa_raw_,
                       (size_t)n_qsa_ * (size_t)max_verify_rows_ * cfg.indexer_head_dim * 2),
             "mtp verify qsa raw");
    cuda_ok(cudaHostAlloc(&verify_sel_pin_,
                          (size_t)max_verify_rows_ * (size_t)cfg.num_experts_per_tok * sizeof(int32_t),
                          cudaHostAllocDefault), "verify sel pin");
    cuda_ok(cudaHostAlloc(&verify_rw_pin_,
                          (size_t)max_verify_rows_ * (size_t)cfg.num_experts_per_tok * sizeof(float),
                          cudaHostAllocDefault), "verify rw pin");
    if (!argmax_scratch_) {
        const size_t am_scratch = (size_t)max_verify_rows_ * cuda::kArgmaxBlocks * 2 * sizeof(float);
        cuda_ok(cudaMalloc(&argmax_scratch_, am_scratch), "cudaMalloc argmax scratch");
        cuda_ok(cudaMalloc(&argmax_out_dev_, (size_t)max_verify_rows_ * sizeof(int32_t)),
                 "cudaMalloc argmax out");
        cuda_ok(cudaHostAlloc(&argmax_pin_, (size_t)max_verify_rows_ * sizeof(int32_t),
                              cudaHostAllocDefault), "argmax pin");
        vram_bytes_ += am_scratch + (size_t)max_verify_rows_ * sizeof(int32_t);
    }
    vram_bytes_ += snap_gdn_bytes_ + snap_ple_bytes_ + qkv_bytes + gb_bytes +
                   (size_t)max_verify_rows_ * hc * sizeof(float) * 2 +
                   (size_t)n_gdn_layers_ * (size_t)max_verify_rows_ * D_ * sizeof(float) +
                   (size_t)n_qsa_ * raw_slot_bytes +
                   (size_t)n_qsa_ * (size_t)max_verify_rows_ * cfg.indexer_head_dim * 2;
    verify_buffers_allocated_ = true;
}

void GpuModel::gemv_exl3_dense_rows_pad(const Exl3Ref& r, const std::string& section,
                                        const float* x, int m, float* y, bool round_out) {
    if (m <= 0) return;
    if (!r.valid) throw std::runtime_error("invalid EXL3 ref");
    if (m == 1) { gemv_exl3_dense(r, section, x, y, round_out); return; }
    if (m < 8) {
        const int n_in = r.kt * 16, n_out = r.nt * 16;
        float* xp = alloc_f32(8 * n_in);
        float* yp = alloc_f32(8 * n_out);
        cuda_ok(cudaMemsetAsync(xp, 0, (size_t)8 * n_in * sizeof(float), 0), "gemv pad memset");
        cuda_ok(cudaMemcpyAsync(xp, x, (size_t)m * n_in * sizeof(float),
                                cudaMemcpyDeviceToDevice, 0), "gemv pad x");
        cuda::exl3_gemv_rows(exl3_ptr(section, r.trellis_off), exl3_ptr(section, r.suh_off),
                             exl3_ptr(section, r.svh_off), r.kt, r.nt, r.words16, xp, n_in, yp,
                             n_out, 8, round_out, exl3_ws_, 0);
        cuda_ok(cudaMemcpyAsync(y, yp, (size_t)m * n_out * sizeof(float),
                                cudaMemcpyDeviceToDevice, 0), "gemv pad y");
        return;
    }
    gemv_exl3_dense_rows(r, section, x, m, y, round_out);
}

void GpuModel::commit_gdn_alt_swap() {
    if (!verify_gdn_alt_ready_) return;
    const ModelConfig& cfg = W_.cfg;
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        const int g = gdn_layer_ord_[(size_t)i];
        if (g < 0) continue;
        std::swap(state_dev_[(size_t)i].conv, gdn_alt_conv_[(size_t)g]);
        std::swap(state_dev_[(size_t)i].gdn, gdn_alt_gdn_[(size_t)g]);
        gdn_swapped_[(size_t)g] ^= 1u;
    }
    verify_gdn_alt_ready_ = false;
}

void GpuModel::replay_target_state(int k, const int64_t* tokens, const int64_t saved_ple_ids[2]) {
    const ModelConfig& cfg = W_.cfg;
    const int nk = cfg.linear_num_key_heads, nv = cfg.linear_num_value_heads;
    const int kd = cfg.linear_key_head_dim, vd = cfg.linear_value_head_dim;
    const int channels = 2 * nk * kd + nv * vd;
    const size_t conv_bytes = (size_t)channels * cfg.linear_conv_kernel_dim * 2;
    const size_t gdn_bytes = (size_t)nv * kd * vd * 2;
    const size_t layer_bytes = conv_bytes + gdn_bytes;
    const bool fast_gdn = verify_gdn_alt_ready_ && verify_gdn_qkv_ && verify_gdn_gb_ &&
                          k <= verify_gdn_qkv_cap_;
    if (fast_gdn) {
        verify_gdn_alt_ready_ = false;
        arena_used_ = 0;
        float* replay_conv = alloc_f32((size_t)k * channels);
        for (int i = 0; i < cfg.num_hidden_layers; ++i) {
            const int g = gdn_layer_ord_[(size_t)i];
            if (g < 0) continue;
            LayerStateDev& ls = state_dev_[(size_t)i];
            const float* qkv_g = verify_gdn_qkv_ +
                (size_t)g * (size_t)verify_gdn_qkv_cap_ * (size_t)channels;
            const float* beta_g = verify_gdn_gb_ +
                (size_t)g * (size_t)(2 * verify_gdn_qkv_cap_) * (size_t)nv;
            const float* gv_g = beta_g + (size_t)verify_gdn_qkv_cap_ * (size_t)nv;
            cuda::gdn_conv_chunk_io(qkv_g, tensor_dev_u16(W_.layers[i].gdn.conv1d),
                                    ls.conv, ls.conv, replay_conv, k, channels, 4, 0);
            cuda::gdn_recurrence_chunk_io(replay_conv, gv_g, beta_g, ls.gdn, ls.gdn, nullptr,
                                          k, nk, nv, kd, vd, true, 0);
        }
    } else {
        verify_gdn_alt_ready_ = false;
        for (int i = 0; i < cfg.num_hidden_layers; ++i) {
            const int g = gdn_layer_ord_[(size_t)i];
            if (g < 0) continue;
            LayerStateDev& ls = state_dev_[(size_t)i];
            const uint8_t* src = snap_gdn_ + (size_t)g * layer_bytes;
            cuda_ok(cudaMemcpyAsync(ls.conv, src, conv_bytes, cudaMemcpyDeviceToDevice, 0), "restore conv");
            cuda_ok(cudaMemcpyAsync(ls.gdn, src + conv_bytes, gdn_bytes, cudaMemcpyDeviceToDevice, 0),
                    "restore gdn");
        }
        arena_used_ = 0;
        float* dummy_out = alloc_f32((size_t)k * D_);
        const size_t base = arena_used_;
        for (int i = 0; i < cfg.num_hidden_layers; ++i) {
            const int g = gdn_layer_ord_[(size_t)i];
            if (g < 0) continue;
            const float* mixed = verify_gdn_mixed_ +
                ((size_t)g * (size_t)max_verify_rows_ * (size_t)D_);
            for (int t = 0; t < k; ++t) {
                arena_used_ = base;
                gdn_layer_gpu(W_.layers[i], state_dev_[(size_t)i], mixed + (size_t)t * D_,
                              dummy_out + (size_t)t * D_);
            }
        }
    }
    if (W_.has_ple && snap_ple_) {
        cuda_ok(cudaMemcpyAsync(ple_conv_state_, snap_ple_, snap_ple_bytes_,
                                cudaMemcpyDeviceToDevice, 0), "restore ple conv");
    }
    if (W_.has_ple) {
        const int win = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
        const int hc_dim = H_ * D_;
        for (int t = 0; t < k; ++t) {
            cuda::ple_conv_push(ple_conv_state_, verify_ple_normed_ + (size_t)t * hc_dim,
                                hc_dim, win, 0);
        }
        // Advance PLE token history by the accepted tokens.
        int64_t a = saved_ple_ids[0], b = saved_ple_ids[1];
        for (int t = 0; t < k; ++t) {
            const int64_t tok = tokens[t];
            a = b; b = tok;
            (void)a;
        }
        ple_ids_[0] = (k == 1) ? saved_ple_ids[1] : tokens[k - 2];
        ple_ids_[1] = tokens[k - 1];
    }
    // Restore QSA raw_block per layer and replay accepted raw rows into their slots.
    const int id = cfg.indexer_head_dim;
    const int cr = cfg.indexer_compress_ratio;
    const size_t raw_slot_u16 = (size_t)4 * id;
    const int64_t pos0 = cache_len_;
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        if (!W_.layers[i].is_full) continue;
        const int slot = qsa_slot_.at(i);
        LayerStateDev& ls = state_dev_[(size_t)i];
        if (!ls.raw_block || !verify_qsa_raw_) continue;
        cuda_ok(cudaMemcpyAsync(ls.raw_block, snap_qsa_raw_ + (size_t)slot * raw_slot_u16,
                                raw_slot_u16 * 2, cudaMemcpyDeviceToDevice, 0),
                "restore qsa raw snap");
        cuda::restore_index_raw_slots(
            verify_qsa_raw_ + ((size_t)slot * (size_t)max_verify_rows_ * (size_t)id), k, pos0,
            cr, id, ls.raw_block, 0);
    }
    arena_used_ = 0;
}

void GpuModel::qsa_layer_verify(const LayerWeights& lw, LayerStateDev& ls,
                                const float* mixed_batch, int m, int64_t pos0, float* out_batch) {
    const ModelConfig& cfg = W_.cfg;
    const int qh = cfg.num_attention_heads, kvh = cfg.num_key_value_heads, hd = cfg.head_dim;
    const int qdim = qh * hd, kvdim = kvh * hd;
    const int ih = cfg.indexer_n_heads, id = cfg.indexer_head_dim;
    const int cr = cfg.indexer_compress_ratio;
    const float eps = (float)cfg.rms_norm_eps;
    const int layer_idx = (int)(&ls - state_dev_.data());
    const int slot = qsa_slot_.at(layer_idx);
    const int qk_stride = (ih + 1) * id;
    const int nmax = 2060;

    float* qk_all = alloc_f32((size_t)m * qk_stride);
    gemv_exl3_dense_rows(lw.qsa.index_qk, "dense", mixed_batch, m, qk_all, true);
    if (verify_qsa_raw_) {
        cuda::capture_index_raw_rows(qk_all, m, qk_stride, ih, id,
            verify_qsa_raw_ + ((size_t)slot * (size_t)max_verify_rows_ * (size_t)id), 0);
    }
    float* qg_all = alloc_f32((size_t)m * qh * 2 * hd);
    gemv_exl3_dense_rows(lw.qsa.q_proj, "dense", mixed_batch, m, qg_all, true);
    float* kp_all = alloc_f32((size_t)m * kvdim);
    gemv_exl3_dense_rows(lw.qsa.k_proj, "dense", mixed_batch, m, kp_all, true);
    float* vp_all = alloc_f32((size_t)m * kvdim);
    gemv_exl3_dense_rows(lw.qsa.v_proj, "dense", mixed_batch, m, vp_all, true);

    // Update raw block / pooled indexer state for the batch (arbitrary pos0 alignment).
    const size_t raw_bytes = (size_t)cr * id * sizeof(uint16_t);
    float* raw_old = alloc_f32((int)((raw_bytes + 3) / 4));
    cuda_ok(cudaMemcpyAsync(raw_old, ls.raw_block, raw_bytes, cudaMemcpyDeviceToDevice, 0),
            "verify raw snap");
    cuda::qsa_raw_tail(qk_all, ls.raw_block, pos0, m, cr, qk_stride, ih, 0);
    const int64_t bi_first = pos0 / cr;
    const int64_t nb_done = (pos0 + (int64_t)m) / cr - pos0 / cr;
    if (nb_done > 0) {
        if ((uint64_t)(bi_first + nb_done - 1) >= pooled_blocks_cap_)
            throw std::runtime_error("verify QSA pooled capacity exceeded");
        cuda::qsa_pool_batch(qk_all, raw_old, tensor_dev_u16(lw.qsa.k_layernorm),
                             is_bf16(lw.qsa.k_layernorm), ls.pooled, pos0, bi_first, nb_done,
                             qk_stride, ih, eps, inv_freq_dev_, mrope_ptr(), 0);
    }

    float* qrope_all = alloc_f32((size_t)m * qdim);
    float* gg_all = alloc_f32((size_t)m * qdim);
    cuda::qsa_q_prep_batch(qg_all, qrope_all, gg_all, tensor_dev_u16(lw.qsa.q_norm),
                           is_bf16(lw.qsa.q_norm), pos0, m, qh, eps, inv_freq_dev_, mrope_ptr(), 0);
    float* qidx_all = alloc_f32((size_t)m * ih * id);
    cuda::qsa_index_q_prep(qk_all, tensor_dev_u16(lw.qsa.q_layernorm),
                           is_bf16(lw.qsa.q_layernorm), qidx_all, pos0, 0, m, qk_stride, ih, id,
                           eps, inv_freq_dev_, mrope_ptr(), 0);

    // fp16 K/V for this batch.
    const size_t kv_u16 = (size_t)m * kvdim;
    uint16_t* temp_k = reinterpret_cast<uint16_t*>(alloc_f32((int)((kv_u16 * 2 + 3) / 4)));
    uint16_t* temp_v = reinterpret_cast<uint16_t*>(alloc_f32((int)((kv_u16 * 2 + 3) / 4)));
    cuda::qsa_kv_prep_batch(kp_all, vp_all, tensor_dev_u16(lw.qsa.k_norm),
                            is_bf16(lw.qsa.k_norm), temp_k, temp_v, pos0, m, kvh, kvdim, eps,
                            inv_freq_dev_, mrope_ptr(), 0);
    int8_t* temp_kq = nullptr;
    int8_t* temp_vq = nullptr;
    uint16_t* temp_ks = nullptr;
    uint16_t* temp_vs = nullptr;
    if (kv_q8_) {
        const size_t qbytes = (size_t)m * (size_t)kvdim;
        temp_kq = reinterpret_cast<int8_t*>(alloc_f32((int)((qbytes + 3) / 4)));
        temp_vq = reinterpret_cast<int8_t*>(alloc_f32((int)((qbytes + 3) / 4)));
        temp_ks = reinterpret_cast<uint16_t*>(
            alloc_f32((int)(((size_t)m * kv_scale_count_ * sizeof(uint16_t) + 3) / 4)));
        temp_vs = reinterpret_cast<uint16_t*>(
            alloc_f32((int)(((size_t)m * kv_scale_count_ * sizeof(uint16_t) + 3) / 4)));
        cuda::quantize_kv_half_to_q8(temp_k, temp_v, temp_kq, temp_vq, temp_ks, temp_vs, m,
                                     kvdim, kv_heads_, 0);
        // Keep GPU mirror populated for positions within mirror capacity.
        if (ls.kq_cache && pos0 < gpu_kv_cap_) {
            const int m1 = (int)std::min<int64_t>(m, (int64_t)gpu_kv_cap_ - pos0);
            if (m1 > 0) {
                cuda_ok(cudaMemcpyAsync(ls.kq_cache + (size_t)pos0 * kvdim, temp_kq,
                                        (size_t)m1 * kvdim, cudaMemcpyDeviceToDevice, 0),
                         "verify q8 mirror k");
                cuda_ok(cudaMemcpyAsync(ls.vq_cache + (size_t)pos0 * kvdim, temp_vq,
                                        (size_t)m1 * kvdim, cudaMemcpyDeviceToDevice, 0),
                         "verify q8 mirror v");
                cuda_ok(cudaMemcpyAsync(ls.kq_scale + (size_t)pos0 * kv_scale_count_, temp_ks,
                                        (size_t)m1 * kv_scale_count_ * sizeof(uint16_t),
                                        cudaMemcpyDeviceToDevice, 0), "verify q8 mirror ks");
                cuda_ok(cudaMemcpyAsync(ls.vq_scale + (size_t)pos0 * kv_scale_count_, temp_vs,
                                        (size_t)m1 * kv_scale_count_ * sizeof(uint16_t),
                                        cudaMemcpyDeviceToDevice, 0), "verify q8 mirror vs");
            }
        }
        if (kv_gpu_mapped_) {
            if (!ensure_kv_registered(slot, (pos0 + m - 1) / 4))
                throw std::runtime_error("verify KV chunk registration failed");
            const size_t blk_b = (size_t)kv_block_bytes();
            uint8_t* slot_map = reinterpret_cast<uint8_t*>(kv_map_dev_) +
                                (size_t)slot * (size_t)kv_.max_blocks() * blk_b;
            cuda::store_kv_planar_batch_q8(temp_kq, temp_vq, temp_ks, temp_vs, slot_map, pos0, m,
                                           kvdim, kv_heads_, 0);
        } else {
            std::vector<int8_t> hk((size_t)m * kvdim), hv((size_t)m * kvdim);
            std::vector<uint16_t> hks((size_t)m * kv_scale_count_),
                hvs((size_t)m * kv_scale_count_);
            cuda_ok(cudaMemcpyAsync(hk.data(), temp_kq, (size_t)m * kvdim,
                                    cudaMemcpyDeviceToHost, 0), "verify q8 kv k d2h");
            cuda_ok(cudaMemcpyAsync(hv.data(), temp_vq, (size_t)m * kvdim,
                                    cudaMemcpyDeviceToHost, 0), "verify q8 kv v d2h");
            cuda_ok(cudaMemcpyAsync(hks.data(), temp_ks,
                                    (size_t)m * kv_scale_count_ * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, 0), "verify q8 kv ks d2h");
            cuda_ok(cudaMemcpyAsync(hvs.data(), temp_vs,
                                    (size_t)m * kv_scale_count_ * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, 0), "verify q8 kv vs d2h");
            cuda_ok(cudaStreamSynchronize(0), "verify q8 kv d2h sync");
            for (int t = 0; t < m; ++t)
                kv_.append_token_q8(slot, pos0 + t, hk.data() + (size_t)t * kvdim,
                                    hv.data() + (size_t)t * kvdim,
                                    hks.data() + (size_t)t * kv_scale_count_,
                                    hvs.data() + (size_t)t * kv_scale_count_);
        }
    } else {
        // Keep GPU mirror populated for positions within mirror capacity.
        if (ls.k_cache && pos0 < gpu_kv_cap_) {
            const int m1 = (int)std::min<int64_t>(m, (int64_t)gpu_kv_cap_ - pos0);
            if (m1 > 0) {
                cuda_ok(cudaMemcpyAsync(ls.k_cache + (size_t)pos0 * kvdim, temp_k,
                                        (size_t)m1 * kvdim * sizeof(uint16_t),
                                        cudaMemcpyDeviceToDevice, 0), "verify mirror k");
                cuda_ok(cudaMemcpyAsync(ls.v_cache + (size_t)pos0 * kvdim, temp_v,
                                        (size_t)m1 * kvdim * sizeof(uint16_t),
                                        cudaMemcpyDeviceToDevice, 0), "verify mirror v");
            }
        }
        // Authoritative host RAM KV store write (mapped fast path or CPU copy).
        if (kv_gpu_mapped_) {
            if (!ensure_kv_registered(slot, (pos0 + m - 1) / 4))
                throw std::runtime_error("verify KV chunk registration failed");
            const size_t slot_u16 = (size_t)slot * (size_t)kv_.max_blocks() * (size_t)(8 * kvdim);
            cuda::store_kv_planar_batch(temp_k, temp_v, kv_map_dev_ + slot_u16, pos0, m, kvdim, 0);
        } else {
            std::vector<uint16_t> hk(kv_u16), hv(kv_u16);
            cuda_ok(cudaMemcpyAsync(hk.data(), temp_k, kv_u16 * 2, cudaMemcpyDeviceToHost, 0),
                    "verify kv k d2h");
            cuda_ok(cudaMemcpyAsync(hv.data(), temp_v, kv_u16 * 2, cudaMemcpyDeviceToHost, 0),
                    "verify kv v d2h");
            cuda_ok(cudaStreamSynchronize(0), "verify kv d2h sync");
            for (int t = 0; t < m; ++t)
                kv_.append_token(slot, pos0 + t, hk.data() + (size_t)t * kvdim,
                                 hv.data() + (size_t)t * kvdim);
        }
    }

    float* o_pre_all = alloc_f32((size_t)m * qdim);
    const int max_nb = (int)((pos0 + m + cr - 1) / cr) + 1;
    const float scale = 1.0f / std::sqrt((float)hd);
    const int64_t slot_base_u16 = (size_t)slot * (size_t)kv_.max_blocks() * (size_t)(8 * kvdim);
    const int64_t slot_base_blocks = (int64_t)slot * (int64_t)kv_.max_blocks();

    // Fast deduplicated m=2 sparse Q8 mapped path (200K/300K/512K MTP verify):
    //   1. Single pooled[] scan scores both rows (2x less indexer DRAM traffic).
    //   2. Row 0 gathers its full K/V block set over PCIe once; row 1 only fetches blocks absent
    //      from row 0 (typically ~5-15% of blocks), then attends directly on the L2 union buffer.
    const bool sparse_m2_q8 =
        (m == 2 && kv_q8_ && kv_gpu_mapped_ &&
         (pos0 + 1) > cfg.indexer_sparse_threshold &&
         !(ls.kq_cache != nullptr && (pos0 + 2) <= gpu_kv_cap_));
    if (sparse_m2_q8) {
        const int64_t vis0 = pos0 + 1, vis1 = pos0 + 2;
        const int64_t nb0 = vis0 / cr, nb1 = vis1 / cr;
        if ((uint64_t)nb1 > pooled_blocks_cap_)
            throw std::runtime_error("verify QSA pooled nb capacity");
        const int ksel0 = (int)std::min<int64_t>(cfg.indexer_block_topk, nb0);
        const int ksel1 = (int)std::min<int64_t>(cfg.indexer_block_topk, nb1);
        const int tail0 = (int)(vis0 - nb0 * cr);
        const int tail1 = (int)(vis1 - nb1 * cr);
        const int n0 = ksel0 * cr + tail0;
        const int n1 = ksel1 * cr + tail1;
        if (ksel0 == ksel1 && n0 <= gather_cap_tokens_ && n1 <= gather_cap_tokens_) {
            float* bsc0 = alloc_f32(max_nb);
            float* bsc1 = alloc_f32(max_nb);
            int32_t* sel0 = reinterpret_cast<int32_t*>(alloc_f32(512));
            int32_t* sel1 = reinterpret_cast<int32_t*>(alloc_f32(512));
            int32_t* idx0 = reinterpret_cast<int32_t*>(alloc_f32(gather_cap_tokens_));
            int32_t* new_toks = reinterpret_cast<int32_t*>(alloc_f32(gather_cap_tokens_));
            int32_t* new_cnt = reinterpret_cast<int32_t*>(alloc_f32(1));
            int32_t* r1_remap = reinterpret_cast<int32_t*>(alloc_f32(gather_cap_tokens_));
            cuda::qsa_block_scores_m2(qidx_all, qidx_all + (size_t)ih * id, ls.pooled,
                                      (int)nb0, (int)nb1, ih, id,
                                      1.0f / std::sqrt((float)id), bsc0, bsc1, 0);
            cuda::qsa_topk_blocks(bsc0, (int)nb0, ksel0, sel0, 0);
            cuda::qsa_topk_blocks(bsc1, (int)nb1, ksel1, sel1, 0);
            cuda::qsa_expand_indices(sel0, ksel0, (int)nb0, (int)vis0, cr, idx0, n0, 0);
            cuda::kv_gather_planar_q8(kv_map_dev_, slot_base_blocks, idx0, n0,
                                      gather_kq_dev_, gather_vq_dev_, gather_ks_dev_,
                                      gather_vs_dev_, kvdim, kvh, 0);
            cuda::qsa_plan_gather_m2(sel0, sel1, ksel0, (int)nb0, tail0, (int)nb1, tail1, cr,
                                     new_toks, new_cnt, r1_remap, 0);
            const int max_new = std::min(gather_cap_tokens_, ksel1 * cr + cr);
            cuda::kv_gather_planar_q8_indirect(
                kv_map_dev_, slot_base_blocks, new_toks, new_cnt, max_new,
                gather_kq_dev_ + (size_t)n0 * kvdim,
                gather_vq_dev_ + (size_t)n0 * kvdim,
                gather_ks_dev_ + (size_t)n0 * kv_scale_count_,
                gather_vs_dev_ + (size_t)n0 * kv_scale_count_, kvdim, kvh, 0);
            float* asc0 = alloc_f32((size_t)qh * n0);
            float* apr0 = alloc_f32((size_t)qh * n0);
            cuda::attn_scores_q8(qrope_all, gather_kq_dev_, gather_ks_dev_, nullptr, n0,
                                 kvdim, qh, kvh, hd, scale, asc0, 0);
            cuda::attn_softmax(asc0, apr0, n0, qh, 0);
            cuda::attn_pv_q8(apr0, gather_vq_dev_, gather_vs_dev_, nullptr, n0,
                             kvdim, qh, kvh, hd, o_pre_all, 0);
            float* asc1 = alloc_f32((size_t)qh * n1);
            float* apr1 = alloc_f32((size_t)qh * n1);
            cuda::attn_scores_q8(qrope_all + qdim, gather_kq_dev_, gather_ks_dev_, r1_remap, n1,
                                 kvdim, qh, kvh, hd, scale, asc1, 0);
            cuda::attn_softmax(asc1, apr1, n1, qh, 0);
            cuda::attn_pv_q8(apr1, gather_vq_dev_, gather_vs_dev_, r1_remap, n1,
                             kvdim, qh, kvh, hd, o_pre_all + qdim, 0);
            cuda::sigmoid_gate_mul_half(o_pre_all, gg_all, m * qdim, 0);
            gemv_exl3_dense_rows(lw.qsa.o_proj, "dense", o_pre_all, m, out_batch, false);
            return;
        }
    }

    // Deduplicated union-gather for m=3..4 sparse Q8 mapped verify (MTP w=2/3, DFlash2 w=2/3).
    static const bool qsa_union_gather_on = env_flag("XXQ_QSA_UNION_GATHER", true);
    const bool qsa_union_on = qsa_union_gather_on && kv_q8_ && m >= 3 && m <= 4 &&
                              kv_gpu_mapped_ && (pos0 + 1) > cfg.indexer_sparse_threshold &&
                              !(ls.kq_cache != nullptr && (pos0 + m) <= gpu_kv_cap_) &&
                              qsa_union_map_ != nullptr && gather_dev_cap_tokens_ >= m * gather_cap_tokens_;
    if (qsa_union_on) {
        const int row_stride = gather_cap_tokens_;
        int32_t* idx_rows = reinterpret_cast<int32_t*>(alloc_f32((size_t)m * (size_t)row_stride));
        int32_t* union_list = reinterpret_cast<int32_t*>(alloc_f32((size_t)m * (size_t)row_stride));
        int32_t* union_count = reinterpret_cast<int32_t*>(alloc_f32(1));
        int32_t* sel_dev = reinterpret_cast<int32_t*>(alloc_f32(512));
        float* bsc0 = alloc_f32(max_nb);
        float* bsc1 = alloc_f32(max_nb);
        const float qidx_scale = 1.0f / std::sqrt((float)id);
        int row_ntok[4] = {0, 0, 0, 0};
        for (int r = 0; r < m; r += 2) {
            if (r + 1 < m) {
                const int64_t vis0 = pos0 + r + 1, vis1 = pos0 + r + 2;
                const int64_t nb0 = vis0 / cr, nb1 = vis1 / cr;
                if ((uint64_t)nb1 > pooled_blocks_cap_)
                    throw std::runtime_error("verify QSA pooled nb capacity");
                cuda::qsa_block_scores_m2(qidx_all + (size_t)r * ih * id,
                                          qidx_all + (size_t)(r + 1) * ih * id,
                                          ls.pooled, (int)nb0, (int)nb1, ih, id,
                                          qidx_scale, bsc0, bsc1, 0);
                for (int j = 0; j < 2; ++j) {
                    const int64_t vis = pos0 + r + j + 1;
                    const int64_t nb = vis / cr;
                    const int ksel = (int)std::min<int64_t>(cfg.indexer_block_topk, nb);
                    const int n_tok = (int)((int64_t)ksel * cr + (vis - nb * cr));
                    if (n_tok > row_stride) throw std::runtime_error("verify QSA union row cap");
                    cuda::qsa_topk_blocks(j == 0 ? bsc0 : bsc1, (int)nb, ksel, sel_dev, 0);
                    cuda::qsa_expand_indices(sel_dev, ksel, (int)nb, (int)vis, cr,
                                             idx_rows + (size_t)(r + j) * row_stride, n_tok, 0);
                    row_ntok[r + j] = n_tok;
                }
            } else {
                const int64_t vis = pos0 + r + 1;
                const int64_t nb = vis / cr;
                if ((uint64_t)nb > pooled_blocks_cap_)
                    throw std::runtime_error("verify QSA pooled nb capacity");
                cuda::qsa_block_scores(qidx_all + (size_t)r * ih * id, ls.pooled, (int)nb, ih, id,
                                       qidx_scale, bsc0, 0);
                const int ksel = (int)std::min<int64_t>(cfg.indexer_block_topk, nb);
                const int n_tok = (int)((int64_t)ksel * cr + (vis - nb * cr));
                if (n_tok > row_stride) throw std::runtime_error("verify QSA union row cap");
                cuda::qsa_topk_blocks(bsc0, (int)nb, ksel, sel_dev, 0);
                cuda::qsa_expand_indices(sel_dev, ksel, (int)nb, (int)vis, cr,
                                         idx_rows + (size_t)r * row_stride, n_tok, 0);
                row_ntok[r] = n_tok;
            }
        }
        const int max_visible = (int)(pos0 + m);
        const int bmp_words = (max_visible + 31) / 32;
        cuda_ok(cudaMemsetAsync(qsa_union_bitmap_, 0, (size_t)bmp_words * sizeof(uint32_t), 0),
                "qsa union bitmap clear");
        cuda::qsa_union_set_bits(idx_rows, row_stride, m, pos0, cr, cfg.indexer_block_topk,
                                 qsa_union_bitmap_, 0);
        cuda::qsa_union_compact(qsa_union_bitmap_, bmp_words, union_list, qsa_union_map_,
                                union_count, 0);
        cuda::qsa_union_remap(idx_rows, row_stride, m, pos0, cr, cfg.indexer_block_topk,
                              qsa_union_map_, 0);
        cuda::kv_gather_planar_q8_indirect(kv_map_dev_, slot_base_blocks, union_list, union_count,
                                           m * row_stride, gather_kq_dev_, gather_vq_dev_,
                                           gather_ks_dev_, gather_vs_dev_, kvdim, kvh, 0);
        for (int r = 0; r < m; ++r) {
            const int n_tokens = row_ntok[r];
            float* asc = alloc_f32((size_t)qh * n_tokens);
            float* aprobs = alloc_f32((size_t)qh * n_tokens);
            const int32_t* ridx = idx_rows + (size_t)r * row_stride;
            cuda::attn_scores_q8(qrope_all + (size_t)r * qdim, gather_kq_dev_, gather_ks_dev_,
                                 ridx, n_tokens, kvdim, qh, kvh, hd, scale, asc, 0);
            cuda::attn_softmax(asc, aprobs, n_tokens, qh, 0);
            cuda::attn_pv_q8(aprobs, gather_vq_dev_, gather_vs_dev_, ridx, n_tokens, kvdim, qh,
                             kvh, hd, o_pre_all + (size_t)r * qdim, 0);
        }
        cuda::sigmoid_gate_mul_half(o_pre_all, gg_all, m * qdim, 0);
        gemv_exl3_dense_rows(lw.qsa.o_proj, "dense", o_pre_all, m, out_batch, false);
        return;
    }

    float* bscores = alloc_f32(max_nb);
    int32_t* sel_dev = reinterpret_cast<int32_t*>(alloc_f32(512));
    int32_t* idx_buf = reinterpret_cast<int32_t*>(alloc_f32(gather_cap_tokens_));
    for (int r = 0; r < m; ++r) {
        const int64_t visible = pos0 + r + 1;
        const bool sparse = visible > cfg.indexer_sparse_threshold;
        int n_tokens = 0;
        const int32_t* indices_dev = nullptr;
        if (!sparse) {
            n_tokens = (int)visible;
        } else {
            const int64_t nb = visible / cr;
            if ((uint64_t)nb > pooled_blocks_cap_)
                throw std::runtime_error("verify QSA pooled nb capacity");
            const float* qidx_r = qidx_all + (size_t)r * ih * id;
            cuda::qsa_block_scores(qidx_r, ls.pooled, (int)nb, ih, id, 1.0f / std::sqrt((float)id),
                                   bscores, 0);
            const int ksel = (int)std::min<int64_t>(cfg.indexer_block_topk, nb);
            cuda::qsa_topk_blocks(bscores, (int)nb, ksel, sel_dev, 0);
            const int64_t tail = visible - nb * cr;
            n_tokens = (int)((int64_t)ksel * cr + tail);
            cuda::qsa_expand_indices(sel_dev, ksel, (int)nb, (int)visible, cr, idx_buf, n_tokens, 0);
            indices_dev = idx_buf;
        }
        if (n_tokens > gather_cap_tokens_) throw std::runtime_error("verify QSA gather capacity");
        float* asc = alloc_f32((size_t)qh * n_tokens);
        float* aprobs = alloc_f32((size_t)qh * n_tokens);
        if (kv_q8_) {
            const int8_t* kq_src = nullptr;
            const int8_t* vq_src = nullptr;
            const uint16_t* ks_src = nullptr;
            const uint16_t* vs_src = nullptr;
            const int32_t* q8_indices = nullptr;
            const bool use_mirror = (ls.kq_cache != nullptr && visible <= gpu_kv_cap_);
            if (use_mirror) {
                kq_src = ls.kq_cache;
                vq_src = ls.vq_cache;
                ks_src = ls.kq_scale;
                vs_src = ls.vq_scale;
                q8_indices = indices_dev;
            } else if (kv_gpu_mapped_) {
                cuda::kv_gather_planar_q8(kv_map_dev_, slot_base_blocks, indices_dev, n_tokens,
                                          gather_kq_dev_, gather_vq_dev_, gather_ks_dev_,
                                          gather_vs_dev_, kvdim, kvh, 0);
                kq_src = gather_kq_dev_;
                vq_src = gather_vq_dev_;
                ks_src = gather_ks_dev_;
                vs_src = gather_vs_dev_;
            } else {
                std::vector<int32_t> host_tokens((size_t)n_tokens);
                if (!sparse) {
                    for (int i = 0; i < n_tokens; ++i) host_tokens[(size_t)i] = i;
                } else {
                    cuda_ok(cudaMemcpyAsync(indices_pin_, indices_dev,
                                            (size_t)n_tokens * sizeof(int32_t),
                                            cudaMemcpyDeviceToHost, 0), "verify idx d2h");
                    cuda_ok(cudaStreamSynchronize(0), "verify idx sync");
                    std::memcpy(host_tokens.data(), indices_pin_,
                                (size_t)n_tokens * sizeof(int32_t));
                }
                gather_qsa_q8_kv_to_device(slot, host_tokens.data(), n_tokens);
                kq_src = gather_kq_dev_;
                vq_src = gather_vq_dev_;
                ks_src = gather_ks_dev_;
                vs_src = gather_vs_dev_;
            }
            cuda::attn_scores_q8(qrope_all + (size_t)r * qdim, kq_src, ks_src, q8_indices, n_tokens,
                                 kvdim, qh, kvh, hd, scale, asc, 0);
            cuda::attn_softmax(asc, aprobs, n_tokens, qh, 0);
            cuda::attn_pv_q8(aprobs, vq_src, vs_src, q8_indices, n_tokens, kvdim, qh, kvh, hd,
                             o_pre_all + (size_t)r * qdim, 0);
        } else {
            const uint16_t* k_src = nullptr;
            const uint16_t* v_src = nullptr;
            const int32_t* attn_indices = nullptr;
            const bool use_mirror = (ls.k_cache != nullptr && visible <= gpu_kv_cap_);
            if (use_mirror) {
                k_src = ls.k_cache;
                v_src = ls.v_cache;
                attn_indices = indices_dev;
            } else if (kv_gpu_mapped_) {
                cuda::kv_gather_planar(kv_map_dev_ + slot_base_u16, 0, indices_dev, n_tokens,
                                       gather_k_dev_, gather_v_dev_, kvdim, 0);
                k_src = gather_k_dev_;
                v_src = gather_v_dev_;
            } else {
                std::vector<int32_t> host_tokens((size_t)n_tokens);
                if (!sparse) {
                    for (int i = 0; i < n_tokens; ++i) host_tokens[(size_t)i] = i;
                } else {
                    cuda_ok(cudaMemcpyAsync(indices_pin_, indices_dev,
                                            (size_t)n_tokens * sizeof(int32_t),
                                            cudaMemcpyDeviceToHost, 0), "verify idx d2h");
                    cuda_ok(cudaStreamSynchronize(0), "verify idx sync");
                    std::memcpy(host_tokens.data(), indices_pin_,
                                (size_t)n_tokens * sizeof(int32_t));
                }
                gather_qsa_kv_to_device(slot, host_tokens.data(), n_tokens);
                k_src = gather_k_dev_;
                v_src = gather_v_dev_;
            }
            cuda::attn_scores(qrope_all + (size_t)r * qdim, k_src, attn_indices, n_tokens, kvdim, qh,
                              kvh, hd, scale, asc, 0);
            cuda::attn_softmax(asc, aprobs, n_tokens, qh, 0);
            cuda::attn_pv(aprobs, v_src, attn_indices, n_tokens, kvdim, qh, kvh, hd,
                          o_pre_all + (size_t)r * qdim, 0);
        }
        (void)nmax;
    }
    cuda::sigmoid_gate_mul_half(o_pre_all, gg_all, m * qdim, 0);
    gemv_exl3_dense_rows(lw.qsa.o_proj, "dense", o_pre_all, m, out_batch, false);
}

void GpuModel::forward_verify_greedy(const std::vector<int64_t>& tokens,
                                     std::vector<int32_t>& argmax_out) {
    const ModelConfig& cfg = W_.cfg;
    const int m = (int)tokens.size();
    if (m <= 0 || m > max_verify_rows_) throw std::runtime_error("verify batch size out of range");
    ensure_verify_buffers();
    if ((int)gdn_layer_ord_.size() != cfg.num_hidden_layers) {
        gdn_layer_ord_.assign((size_t)cfg.num_hidden_layers, -1);
        n_gdn_layers_ = 0;
        for (int i = 0; i < cfg.num_hidden_layers; ++i)
            if (!W_.layers[i].is_full) gdn_layer_ord_[(size_t)i] = n_gdn_layers_++;
    }
    const bool vprof = std::getenv("XXQ_VERIFY_PROFILE") != nullptr;
    auto vnow = []() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double vt_embed=0, vt_ple=0, vt_hc=0, vt_gdn=0, vt_qsa=0, vt_apply=0, vt_moe=0, vt_head=0;
    auto vmark = [&]() { if (vprof) cudaStreamSynchronize(0); return vnow(); };
    double vtp = vmark();
    const int64_t pos0 = cache_len_;
    ple_ids_before_verify_[0] = ple_ids_[0];
    ple_ids_before_verify_[1] = ple_ids_[1];
    const size_t hc = (size_t)H_ * D_;
    const size_t conv_bytes = (size_t)(2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim +
                                       cfg.linear_num_value_heads * cfg.linear_value_head_dim) *
                              cfg.linear_conv_kernel_dim * 2;
    const size_t gdn_bytes = (size_t)cfg.linear_num_value_heads * cfg.linear_key_head_dim *
                             cfg.linear_value_head_dim * 2;
    const size_t layer_bytes = conv_bytes + gdn_bytes;
    static const bool gdn_fast_on = env_flag("XXQ_VERIFY_GDN_FAST", true);
    const bool use_gdn_fast = gdn_fast_on && verify_gdn_qkv_ && verify_gdn_gb_ &&
                              m <= verify_gdn_qkv_cap_;
    verify_gdn_alt_ready_ = use_gdn_fast;
    const size_t gdn_channels = (size_t)(2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim +
                                         cfg.linear_num_value_heads * cfg.linear_value_head_dim);
    if (!use_gdn_fast) {
        for (int i = 0; i < cfg.num_hidden_layers; ++i) {
            const int g = gdn_layer_ord_[(size_t)i];
            if (g < 0) continue;
            const LayerStateDev& ls = state_dev_[(size_t)i];
            uint8_t* dst = snap_gdn_ + (size_t)g * layer_bytes;
            cuda_ok(cudaMemcpyAsync(dst, ls.conv, conv_bytes, cudaMemcpyDeviceToDevice, 0),
                    "verify snap conv");
            cuda_ok(cudaMemcpyAsync(dst + conv_bytes, ls.gdn, gdn_bytes, cudaMemcpyDeviceToDevice, 0),
                    "verify snap gdn");
        }
    }
    if (W_.has_ple && snap_ple_) {
        cuda_ok(cudaMemcpyAsync(snap_ple_, ple_conv_state_, snap_ple_bytes_,
                                cudaMemcpyDeviceToDevice, 0), "verify snap ple");
    }
    const size_t raw_slot_bytes = (size_t)4 * cfg.indexer_head_dim * 2;
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        if (!W_.layers[i].is_full) continue;
        const int slot = qsa_slot_.at(i);
        if (state_dev_[(size_t)i].raw_block)
            cuda_ok(cudaMemcpyAsync(snap_qsa_raw_ + (size_t)slot * (raw_slot_bytes / 2),
                                    state_dev_[(size_t)i].raw_block, raw_slot_bytes,
                                    cudaMemcpyDeviceToDevice, 0), "verify snap qsa raw");
    }
    arena_used_ = 0;
    float* streams = alloc_f32((size_t)m * hc);
    {
        std::vector<float> emb_host((size_t)m * D_);
        for (int t = 0; t < m; ++t) {
            auto emb = W_.embed_row(tokens[(size_t)t]);
            std::memcpy(emb_host.data() + (size_t)t * D_, emb.data(), (size_t)D_ * sizeof(float));
        }
        float* emb_dev = alloc_f32((size_t)m * D_);
        cuda_ok(cudaMemcpyAsync(emb_dev, emb_host.data(), emb_host.size() * sizeof(float),
                                cudaMemcpyHostToDevice, 0), "verify emb h2d");
        cuda::expand_streams_batch(emb_dev, m, streams, H_, D_, 0);
    }
    { double t = vmark(); vt_embed += t - vtp; vtp = t; }
    static const bool fuse_apply_norm = env_flag("XXQ_FUSE_APPLY_NORM", true);
    float* carry_normed = fuse_apply_norm ? alloc_f32((size_t)m * hc) : nullptr;
    bool have_carry_normed = false;
    const size_t persist_end = arena_used_;
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        arena_used_ = persist_end;
        const LayerWeights& lw = W_.layers[i];
        if (W_.has_ple && cfg.ple_before_layer(i)) {
            float* ple_emb = alloc_f32((size_t)m * cfg.ple_embed_dim);
            ple_prepare_emb_batch(tokens.data(), m, ple_emb);
            ple_prefill_exact(ple_emb, m, streams, verify_ple_normed_);
            { double t = vmark(); vt_ple += t - vtp; vtp = t; }
            arena_used_ = persist_end;
            have_carry_normed = false;
        }
        float* post = alloc_f32((size_t)m * H_);
        float* mixed = alloc_f32((size_t)m * D_);
        hc_mix_verify(lw.attn_hc, streams, m, true, post, mixed, nullptr, nullptr,
                      have_carry_normed ? carry_normed : nullptr);
        have_carry_normed = false;
        if (dflash2_.loaded()) {
            const int dslot = dflash2_tap_slot(i);
            if (dslot >= 0) {
                const int tld = dflash2_.tap_ld();
                cuda_ok(cudaMemcpy2DAsync(df_ver_taps_dev_ + (size_t)dslot * D_,
                                          (size_t)tld * sizeof(float), mixed,
                                          (size_t)D_ * sizeof(float), (size_t)D_ * sizeof(float),
                                          (size_t)m, cudaMemcpyDeviceToDevice, 0),
                        "dflash2 ver tap");
            }
        }
        { double t = vmark(); vt_hc += t - vtp; vtp = t; }
        float* attn_out = alloc_f32((size_t)m * D_);
        double vt_attn0 = vmark(); vtp = vt_attn0;
        if (!lw.is_full) {
            const int g = gdn_layer_ord_[(size_t)i];
            if (use_gdn_fast) {
                float* qkv_g = verify_gdn_qkv_ +
                    (size_t)g * (size_t)verify_gdn_qkv_cap_ * gdn_channels;
                float* beta_g = verify_gdn_gb_ +
                    (size_t)g * (size_t)(2 * verify_gdn_qkv_cap_) *
                    (size_t)cfg.linear_num_value_heads;
                float* gv_g = beta_g +
                    (size_t)verify_gdn_qkv_cap_ * (size_t)cfg.linear_num_value_heads;
                gdn_layer_verify(lw, state_dev_[(size_t)i], mixed, m, attn_out,
                                 qkv_g, beta_g, gv_g,
                                 gdn_alt_conv_[(size_t)g], gdn_alt_gdn_[(size_t)g]);
            } else {
                cuda_ok(cudaMemcpyAsync(verify_gdn_mixed_ +
                                            (size_t)g * (size_t)max_verify_rows_ * (size_t)D_,
                                        mixed, (size_t)m * D_ * sizeof(float),
                                        cudaMemcpyDeviceToDevice, 0), "verify capture gdn mixed");
                gdn_layer_verify(lw, state_dev_[(size_t)i], mixed, m, attn_out);
            }
            { double t = vmark(); vt_gdn += t - vtp; vtp = t; }
        } else {
            qsa_layer_verify(lw, state_dev_[(size_t)i], mixed, m, pos0, attn_out);
            { double t = vmark(); vt_qsa += t - vtp; vtp = t; }
        }
        float* post2 = alloc_f32((size_t)m * H_);
        float* mixed2 = alloc_f32((size_t)m * D_);
        if (fuse_apply_norm) {
            hc_mix_verify(lw.mlp_hc, streams, m, true, post2, mixed2, post, attn_out);
        } else {
            cuda::apply_streams_batch(streams, post, attn_out, m, H_, D_, 0);
            { double t = vmark(); vt_apply += t - vtp; vtp = t; }
            hc_mix_verify(lw.mlp_hc, streams, m, true, post2, mixed2);
        }
        { double t = vmark(); vt_hc += t - vtp; vtp = t; }
        float* mlp_out = alloc_f32((size_t)m * D_);
        moe_layer_verify(lw, i, mixed2, m, mlp_out);
        { double t = vmark(); vt_moe += t - vtp; vtp = t; }
        if (fuse_apply_norm && i + 1 < cfg.num_hidden_layers &&
            !(W_.has_ple && cfg.ple_before_layer(i + 1))) {
            const HCWeights& nhc = W_.layers[i + 1].attn_hc;
            cuda::apply_and_rms_norm(streams, post2, mlp_out,
                                     tensor_dev_u16(nhc.hc_norm), is_bf16(nhc.hc_norm),
                                     carry_normed, m, H_, D_, 1.0f, (float)cfg.rms_norm_eps, 0);
            have_carry_normed = true;
        } else {
            cuda::apply_streams_batch(streams, post2, mlp_out, m, H_, D_, 0);
        }
        { double t = vmark(); vt_apply += t - vtp; vtp = t; }
    }
    cuda::round_half_f32(verify_hidden_dev_, streams, m * (int)hc, 0);
    arena_used_ = persist_end;
    float* final_mixed = alloc_f32((size_t)m * D_);
    hc_mix_verify(W_.mixer, streams, m, false, nullptr, final_mixed);
    if ((trace_writer_.enabled() || forecaster_.loaded()) && !in_prefill_) {
        const size_t hd = (size_t)m * (size_t)D_;
        trace_hidden_f32_.resize(hd);
        cuda_ok(cudaMemcpyAsync(trace_hidden_f32_.data(), final_mixed, hd * sizeof(float),
                                cudaMemcpyDeviceToHost, 0),
                "trace verify hidden d2h");
        cuda_ok(cudaStreamSynchronize(0), "trace verify hidden sync");
        if (trace_writer_.enabled()) {
            trace_ver_hidden_.resize(hd);
            for (size_t i = 0; i < hd; ++i)
                trace_ver_hidden_[i] = TraceWriter::float_to_f16(trace_hidden_f32_[i]);
        }
        trace_ver_rows_ = m;
    }
    float* logits = alloc_f32((size_t)m * cfg.vocab_size);
    gemv_exl3_dense_rows(W_.lm_head, "lm_head", final_mixed, m, logits, false);
    cuda::argmax_rows(logits, m, cfg.vocab_size, argmax_out_dev_, argmax_scratch_, 0);
    cuda_ok(cudaMemcpyAsync(argmax_pin_, argmax_out_dev_, (size_t)m * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, 0), "verify argmax d2h");
    cuda_ok(cudaStreamSynchronize(0), "verify argmax sync");
    argmax_out.assign(argmax_pin_, argmax_pin_ + m);
    { double t = vmark(); vt_head += t - vtp; vtp = t;
      if (vprof)
        std::fprintf(stderr, "vprof[m=%d]: embed=%.2f ple=%.2f hc=%.2f gdn=%.2f qsa=%.2f apply=%.2f moe=%.2f head=%.2f total=%.2f ms\n",
                     m, vt_embed, vt_ple, vt_hc, vt_gdn, vt_qsa, vt_apply, vt_moe, vt_head,
                     vt_embed+vt_ple+vt_hc+vt_gdn+vt_qsa+vt_apply+vt_moe+vt_head); }
    arena_used_ = 0;
}

void GpuModel::mtp_prepare_kv_batch(const int64_t* tokens, const float* hidden_batch_dev,
                                    int64_t pos0, int m, bool update_len) {
    if (!mtp_spec_) throw std::runtime_error("MTP speculative mode not enabled");
    const ModelConfig& cfg = W_.cfg;
    const LayerWeights& lw = W_.mtp.layer;
    LayerStateDev& ls = state_dev_[(size_t)mtp_state_idx_];
    const int hc = H_ * D_;
    const int ih = cfg.indexer_n_heads, id = cfg.indexer_head_dim;
    const int cr = cfg.indexer_compress_ratio;
    const int kvh = cfg.num_key_value_heads, kvdim = kvh * cfg.head_dim;
    const float eps = (float)cfg.rms_norm_eps;
    const int qk_stride = (ih + 1) * id;
    const size_t saved = arena_used_;
    static const bool mpp = std::getenv("XXQ_MTP_PREP_PROFILE") != nullptr;
    auto mnow = []() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double mp0 = mpp ? (cudaStreamSynchronize(0), mnow()) : 0.0;

    float* streams = alloc_f32((size_t)m * hc);
    float* hout = alloc_f32((size_t)m * hc);
    float* eh = alloc_f32((size_t)m * D_);
    const size_t after_first = arena_used_;
    {
        std::vector<float> emb_host((size_t)m * D_);
        for (int t = 0; t < m; ++t) {
            auto emb = W_.embed_row(tokens[t]);
            for (auto& v : emb) v = f16_to_f32(f16_from_f32(v));
            std::memcpy(emb_host.data() + (size_t)t * D_, emb.data(), (size_t)D_ * sizeof(float));
        }
        float* emb_dev = alloc_f32((size_t)m * D_);
        cuda_ok(cudaMemcpyAsync(emb_dev, emb_host.data(), emb_host.size() * sizeof(float),
                                cudaMemcpyHostToDevice, 0), "mtp prep emb h2d");
        float* en = alloc_f32((size_t)m * D_);
        cuda::mtp_norm_flat_batch(emb_dev, tensor_dev_u16(W_.mtp.pre_fc_norm_embedding),
                                  is_bf16(W_.mtp.pre_fc_norm_embedding), en, m, D_, eps, true, true,
                                  0);
        gemv_exl3_dense_rows_pad(W_.mtp.fc_embedding, "mtp", en, m, eh, true);
        arena_used_ = after_first;
    }
    double mp1 = 0; if (mpp) { cudaStreamSynchronize(0); mp1 = mnow(); }
    {
        float* normed = alloc_f32((size_t)m * hc);
        cuda::mtp_norm_flat_batch(hidden_batch_dev, tensor_dev_u16(W_.mtp.pre_fc_norm_hidden),
                                  is_bf16(W_.mtp.pre_fc_norm_hidden), normed, m, hc, eps, false, true,
                                  0);
        gemv_exl3_dense_rows(W_.mtp.fc_hidden, "mtp", normed, m * H_, hout, true);
        arena_used_ = after_first;
    }
    double mp2 = 0; if (mpp) { cudaStreamSynchronize(0); mp2 = mnow(); }
    cuda::mtp_add_broadcast_batch(hout, eh, streams, m, H_, D_, 0);
    arena_used_ = saved + (size_t)m * hc;  // keep streams only; release hout/eh
    float* mixed = alloc_f32((size_t)m * D_);
    const size_t after_mixed = arena_used_;
    hc_mix_prefill(lw.attn_hc, streams, false, nullptr, mixed, m);
    arena_used_ = after_mixed;
    double mp3 = 0; if (mpp) { cudaStreamSynchronize(0); mp3 = mnow(); }
    float* qk_all = alloc_f32((size_t)m * qk_stride);
    gemv_exl3_dense_rows_pad(lw.qsa.index_qk, "mtp", mixed, m, qk_all, true);
    float* kp_all = alloc_f32((size_t)m * kvdim);
    gemv_exl3_dense_rows_pad(lw.qsa.k_proj, "mtp", mixed, m, kp_all, true);
    float* vp_all = alloc_f32((size_t)m * kvdim);
    gemv_exl3_dense_rows_pad(lw.qsa.v_proj, "mtp", mixed, m, vp_all, true);

    const size_t raw_bytes = (size_t)cr * id * sizeof(uint16_t);
    float* raw_old = alloc_f32((int)((raw_bytes + 3) / 4));
    cuda_ok(cudaMemcpyAsync(raw_old, ls.raw_block, raw_bytes, cudaMemcpyDeviceToDevice, 0),
            "mtp raw snap");
    cuda::qsa_raw_tail(qk_all, ls.raw_block, pos0, m, cr, qk_stride, ih, 0);
    const int64_t bi_first = pos0 / cr;
    const int64_t nb_done = (pos0 + (int64_t)m) / cr - pos0 / cr;
    if (nb_done > 0) {
        cuda::qsa_pool_batch(qk_all, raw_old, tensor_dev_u16(lw.qsa.k_layernorm),
                             is_bf16(lw.qsa.k_layernorm), ls.pooled, pos0, bi_first, nb_done,
                             qk_stride, ih, eps, inv_freq_dev_, mrope_ptr(), 0);
    }
    const size_t kv_u16 = (size_t)m * kvdim;
    uint16_t* temp_k = reinterpret_cast<uint16_t*>(alloc_f32((int)((kv_u16 * 2 + 3) / 4)));
    uint16_t* temp_v = reinterpret_cast<uint16_t*>(alloc_f32((int)((kv_u16 * 2 + 3) / 4)));
    cuda::qsa_kv_prep_batch(kp_all, vp_all, tensor_dev_u16(lw.qsa.k_norm),
                            is_bf16(lw.qsa.k_norm), temp_k, temp_v, pos0, m, kvh, kvdim, eps,
                            inv_freq_dev_, mrope_ptr(), 0);
    if (kv_q8_) {
        const size_t qbytes = (size_t)m * (size_t)kvdim;
        int8_t* tkq = reinterpret_cast<int8_t*>(alloc_f32((int)((qbytes + 3) / 4)));
        int8_t* tvq = reinterpret_cast<int8_t*>(alloc_f32((int)((qbytes + 3) / 4)));
        uint16_t* tks = reinterpret_cast<uint16_t*>(
            alloc_f32((int)(((size_t)m * kv_scale_count_ * sizeof(uint16_t) + 3) / 4)));
        uint16_t* tvs = reinterpret_cast<uint16_t*>(
            alloc_f32((int)(((size_t)m * kv_scale_count_ * sizeof(uint16_t) + 3) / 4)));
        cuda::quantize_kv_half_to_q8(temp_k, temp_v, tkq, tvq, tks, tvs, m, kvdim, kv_heads_, 0);
        if (!ensure_mtp_kv_registered((pos0 + m - 1) / 4))
            throw std::runtime_error("MTP KV registration failed");
        cuda::store_kv_planar_batch_q8(tkq, tvq, tks, tvs, reinterpret_cast<void*>(mtp_kv_dev_),
                                       pos0, m, kvdim, kv_heads_, 0);
        double mp4 = 0; if (mpp) { cudaStreamSynchronize(0); mp4 = mnow();
            std::fprintf(stderr, "mtp_prep[m=%d]: emb=%.3f hid=%.3f hc=%.3f qkv=%.3f total=%.3f ms\n",
                         m, mp1-mp0, mp2-mp1, mp3-mp2, mp4-mp3, mp4-mp0); }
        if (ls.kq_cache && pos0 < gpu_kv_cap_) {
            const int m1 = (int)std::min<int64_t>(m, (int64_t)gpu_kv_cap_ - pos0);
            if (m1 > 0) {
                cuda_ok(cudaMemcpyAsync(ls.kq_cache + (size_t)pos0 * kvdim, tkq,
                                        (size_t)m1 * kvdim, cudaMemcpyDeviceToDevice, 0),
                         "mtp q8 mirror k");
                cuda_ok(cudaMemcpyAsync(ls.vq_cache + (size_t)pos0 * kvdim, tvq,
                                        (size_t)m1 * kvdim, cudaMemcpyDeviceToDevice, 0),
                         "mtp q8 mirror v");
                cuda_ok(cudaMemcpyAsync(ls.kq_scale + (size_t)pos0 * kv_scale_count_, tks,
                                        (size_t)m1 * kv_scale_count_ * sizeof(uint16_t),
                                        cudaMemcpyDeviceToDevice, 0), "mtp q8 mirror ks");
                cuda_ok(cudaMemcpyAsync(ls.vq_scale + (size_t)pos0 * kv_scale_count_, tvs,
                                        (size_t)m1 * kv_scale_count_ * sizeof(uint16_t),
                                        cudaMemcpyDeviceToDevice, 0), "mtp q8 mirror vs");
            }
        }
    } else {
        if (!ensure_mtp_kv_registered((pos0 + m - 1) / 4))
            throw std::runtime_error("MTP KV registration failed");
        cuda::store_kv_planar_batch(temp_k, temp_v, mtp_kv_dev_, pos0, m, kvdim, 0);
        double mp4 = 0; if (mpp) { cudaStreamSynchronize(0); mp4 = mnow();
            std::fprintf(stderr, "mtp_prep[m=%d]: emb=%.3f hid=%.3f hc=%.3f qkv=%.3f total=%.3f ms\n",
                         m, mp1-mp0, mp2-mp1, mp3-mp2, mp4-mp3, mp4-mp0); }
        if (ls.k_cache && pos0 < gpu_kv_cap_) {
            const int m1 = (int)std::min<int64_t>(m, (int64_t)gpu_kv_cap_ - pos0);
            if (m1 > 0) {
                cuda_ok(cudaMemcpyAsync(ls.k_cache + (size_t)pos0 * kvdim, temp_k,
                                        (size_t)m1 * kvdim * sizeof(uint16_t),
                                        cudaMemcpyDeviceToDevice, 0), "mtp mirror k");
                cuda_ok(cudaMemcpyAsync(ls.v_cache + (size_t)pos0 * kvdim, temp_v,
                                        (size_t)m1 * kvdim * sizeof(uint16_t),
                                        cudaMemcpyDeviceToDevice, 0), "mtp mirror v");
            }
        }
    }
    if (update_len) mtp_len_ = pos0 + m;
    arena_used_ = saved;
}

void GpuModel::mtp_prepare_prompt_superchunk(const int64_t* tokens, const float* streams, int S,
                                             int64_t pos0) {
    if (!mtp_spec_) return;
    const int hc = H_ * D_;
    if (mtp_len_ != pos0)
        throw std::runtime_error("MTP prompt prep length mismatch (expected mtp_len == cache_len)");
    const int base = (int)arena_used_;
    const int sub = 256;
    for (int off = 0; off < S; off += sub) {
        const int m = std::min(sub, S - off);
        arena_used_ = base;
        float* hidden = alloc_f32((size_t)m * hc);
        if (off == 0) {
            if (m > 0)
                cuda_ok(cudaMemcpyAsync(hidden, target_last_hidden_dev_,
                                        (size_t)hc * sizeof(float), cudaMemcpyDeviceToDevice, 0),
                        "mtp shift carry");
            if (m > 1)
                cuda::round_half_f32(hidden + hc, streams, (m - 1) * hc, 0);
        } else {
            cuda::round_half_f32(hidden, streams + (size_t)(off - 1) * hc, m * hc, 0);
        }
        mtp_prepare_kv_batch(tokens + off, hidden, pos0 + off, m, false);
        arena_used_ = base;
    }
    cuda_ok(cudaMemcpyAsync(target_last_hidden_dev_, streams + (size_t)(S - 1) * hc,
                            (size_t)hc * sizeof(float), cudaMemcpyDeviceToDevice, 0),
            "mtp chunk carry");
    cuda::round_half_f32(target_last_hidden_dev_, target_last_hidden_dev_, hc, 0);
    mtp_len_ = pos0 + S;
    arena_used_ = base;
}

void GpuModel::mtp_qsa_draft(const LayerWeights& lw, LayerStateDev& ls, const float* x_half,
                             int64_t pos, float* out) {
    const ModelConfig& cfg = W_.cfg;
    const int qh = cfg.num_attention_heads, kvh = cfg.num_key_value_heads, hd = cfg.head_dim;
    const int qdim = qh * hd, kvdim = kvh * hd;
    const int ih = cfg.indexer_n_heads, id = cfg.indexer_head_dim;
    const int cr = cfg.indexer_compress_ratio;
    const float eps = (float)cfg.rms_norm_eps;
    float* qk = alloc_f32((ih + 1) * id);
    gemv_exl3_dense(lw.qsa.index_qk, "mtp", x_half, qk, 1);
    cuda::store_half_bits(qk + (size_t)ih * id, ls.raw_block + (size_t)(pos % cr) * id, id);
    float* qln = alloc_f32((size_t)ih * id);
    cuda::rms_norm(qk, tensor_dev_u16(lw.qsa.q_layernorm), is_bf16(lw.qsa.q_layernorm), qln, ih, id, 1,
                   1.0f, eps, 0, true);
    float* qidx = alloc_f32((size_t)ih * id);
    cuda::rope_apply(qln, qidx, ih, id, cfg.rotary_dim, pos, inv_freq_dev_, mrope_ptr());
    if ((pos + 1) % cr == 0) {
        const int64_t block_idx = pos / cr;
        if ((uint64_t)block_idx >= pooled_blocks_cap_)
            throw std::runtime_error("MTP QSA pooled capacity exceeded");
        float* mean = alloc_f32(id);
        cuda::pool_mean4(ls.raw_block, mean, id);
        float* pnorm = alloc_f32(id);
        cuda::rms_norm(mean, tensor_dev_u16(lw.qsa.k_layernorm), is_bf16(lw.qsa.k_layernorm), pnorm, 1,
                       id, 1, 1.0f, eps, 0, true);
        float* prope = alloc_f32(id);
        cuda::rope_apply(pnorm, prope, 1, id, cfg.rotary_dim, pos + 1 - cr, inv_freq_dev_, mrope_ptr());
        cuda::store_half_bits(prope, ls.pooled + (size_t)block_idx * id, id);
    }
    float* qg = alloc_f32(qh * 2 * hd);
    gemv_exl3_dense(lw.qsa.q_proj, "mtp", x_half, qg, 1);
    float* kp = alloc_f32(kvdim);
    gemv_exl3_dense(lw.qsa.k_proj, "mtp", x_half, kp, 1);
    float* vp = alloc_f32(kvdim);
    gemv_exl3_dense(lw.qsa.v_proj, "mtp", x_half, vp, 1);
    float* qraw = alloc_f32(qdim);
    float* gg = alloc_f32(qdim);
    cuda::deinterleave_qg(qg, qraw, gg, qh, hd);
    float* qrope = alloc_f32(qdim);
    cuda::norm_rope_fused(qraw, qrope, qh, hd, cfg.rotary_dim, tensor_dev_u16(lw.qsa.q_norm), 1.0f, eps,
                          pos, inv_freq_dev_, mrope_ptr());
    float* krope = alloc_f32(kvdim);
    cuda::norm_rope_fused(kp, krope, kvh, hd, cfg.rotary_dim, tensor_dev_u16(lw.qsa.k_norm), 1.0f, eps,
                          pos, inv_freq_dev_, mrope_ptr());
    if (kv_q8_) {
        int8_t* kq = reinterpret_cast<int8_t*>(alloc_f32((int)((kvdim + 3) / 4)));
        int8_t* vq = reinterpret_cast<int8_t*>(alloc_f32((int)((kvdim + 3) / 4)));
        const int sc_bytes = kv_scale_count_ * (int)sizeof(uint16_t);
        uint16_t* ks = reinterpret_cast<uint16_t*>(alloc_f32((sc_bytes + 3) / 4));
        uint16_t* vs = reinterpret_cast<uint16_t*>(alloc_f32((sc_bytes + 3) / 4));
        cuda::quantize_kv_f32_to_q8(krope, vp, kq, vq, ks, vs, 1, kvdim, kvh, 0);
        if (!ensure_mtp_kv_registered(pos / 4))
            throw std::runtime_error("MTP draft KV registration failed");
        const int64_t block = pos / 4;
        const int loc = (int)(pos % 4);
        uint8_t* blk = mtp_kv_host_ + (size_t)block * (size_t)mtp_kv_block_bytes_;
        cuda::store_q8_planar_token(kq, vq, ks, vs, blk, loc, kvdim, kvh, 0);
        if (ls.kq_cache && pos < gpu_kv_cap_) {
            cuda_ok(cudaMemcpyAsync(ls.kq_cache + (size_t)pos * kvdim, kq, (size_t)kvdim,
                                    cudaMemcpyDeviceToDevice, 0), "mtp q8 mirror k");
            cuda_ok(cudaMemcpyAsync(ls.vq_cache + (size_t)pos * kvdim, vq, (size_t)kvdim,
                                    cudaMemcpyDeviceToDevice, 0), "mtp q8 mirror v");
            cuda_ok(cudaMemcpyAsync(ls.kq_scale + (size_t)pos * kv_scale_count_, ks,
                                    (size_t)kv_scale_count_ * sizeof(uint16_t),
                                    cudaMemcpyDeviceToDevice, 0), "mtp q8 mirror ks");
            cuda_ok(cudaMemcpyAsync(ls.vq_scale + (size_t)pos * kv_scale_count_, vs,
                                    (size_t)kv_scale_count_ * sizeof(uint16_t),
                                    cudaMemcpyDeviceToDevice, 0), "mtp q8 mirror vs");
        }
    } else {
        if (!ensure_mtp_kv_registered(pos / 4))
            throw std::runtime_error("MTP draft KV registration failed");
        {
            const int64_t block = pos / 4;
            const int loc = (int)(pos % 4);
            uint16_t* blk = mtp_kv_dev_ + (size_t)block * (size_t)(8 * kvdim);
            cuda::store_half_planar_kv(krope, vp, blk + (size_t)loc * kvdim,
                                       blk + (size_t)(4 * kvdim + loc * kvdim), kvdim, 0);
        }
        if (ls.k_cache && pos < gpu_kv_cap_) {
            cuda::store_half_bits(krope, ls.k_cache + (size_t)pos * kvdim, kvdim);
            cuda::store_half_bits(vp, ls.v_cache + (size_t)pos * kvdim, kvdim);
        }
    }
    const int64_t visible = pos + 1;
    const bool sparse = visible > cfg.indexer_sparse_threshold;
    int n_tokens = 0;
    const int32_t* indices_dev = nullptr;
    if (!sparse) {
        n_tokens = (int)visible;
    } else {
        const int64_t nb = visible / cr;
        float* bscores = alloc_f32((int)nb);
        cuda::qsa_block_scores(qidx, ls.pooled, (int)nb, ih, id, 1.0f / std::sqrt((float)id), bscores);
        const int ksel = (int)std::min<int64_t>(cfg.indexer_block_topk, nb);
        int32_t* sel_dev = reinterpret_cast<int32_t*>(alloc_f32(ksel));
        cuda::qsa_topk_blocks(bscores, (int)nb, ksel, sel_dev);
        const int64_t tail = visible - nb * cr;
        n_tokens = (int)((int64_t)ksel * cr + tail);
        int32_t* idx_buf = reinterpret_cast<int32_t*>(alloc_f32(n_tokens));
        cuda::qsa_expand_indices(sel_dev, ksel, (int)nb, (int)visible, cr, idx_buf, n_tokens);
        indices_dev = idx_buf;
    }
    if (n_tokens > gather_cap_tokens_) throw std::runtime_error("MTP QSA gather capacity");
    float* o_pre = alloc_f32(qdim);
    float* asc = alloc_f32((size_t)qh * n_tokens);
    float* aprobs = alloc_f32((size_t)qh * n_tokens);
    if (kv_q8_) {
        const int8_t* kq_src = nullptr;
        const int8_t* vq_src = nullptr;
        const uint16_t* ks_src = nullptr;
        const uint16_t* vs_src = nullptr;
        const int32_t* q8_indices = nullptr;
        const bool use_mirror = (ls.kq_cache != nullptr && visible <= gpu_kv_cap_);
        if (use_mirror) {
            kq_src = ls.kq_cache;
            vq_src = ls.vq_cache;
            ks_src = ls.kq_scale;
            vs_src = ls.vq_scale;
            q8_indices = indices_dev;
        } else {
            cuda::kv_gather_planar_q8(mtp_kv_dev_, 0, indices_dev, n_tokens, gather_kq_dev_,
                                      gather_vq_dev_, gather_ks_dev_, gather_vs_dev_, kvdim, kvh,
                                      0);
            kq_src = gather_kq_dev_;
            vq_src = gather_vq_dev_;
            ks_src = gather_ks_dev_;
            vs_src = gather_vs_dev_;
        }
        cuda::attn_scores_q8(qrope, kq_src, ks_src, q8_indices, n_tokens, kvdim, qh, kvh, hd,
                             1.0f / std::sqrt((float)hd), asc);
        cuda::attn_softmax(asc, aprobs, n_tokens, qh);
        cuda::attn_pv_q8(aprobs, vq_src, vs_src, q8_indices, n_tokens, kvdim, qh, kvh, hd, o_pre);
    } else {
        const uint16_t* k_src = nullptr;
        const uint16_t* v_src = nullptr;
        const int32_t* attn_indices = nullptr;
        const bool use_mirror = (ls.k_cache != nullptr && visible <= gpu_kv_cap_);
        if (use_mirror) {
            k_src = ls.k_cache;
            v_src = ls.v_cache;
            attn_indices = indices_dev;
        } else {
            cuda::kv_gather_planar(mtp_kv_dev_, 0, indices_dev, n_tokens, gather_k_dev_,
                                   gather_v_dev_, kvdim, 0);
            k_src = gather_k_dev_;
            v_src = gather_v_dev_;
        }
        cuda::attn_scores(qrope, k_src, attn_indices, n_tokens, kvdim, qh, kvh, hd,
                          1.0f / std::sqrt((float)hd), asc);
        cuda::attn_softmax(asc, aprobs, n_tokens, qh);
        cuda::attn_pv(aprobs, v_src, attn_indices, n_tokens, kvdim, qh, kvh, hd, o_pre);
    }
    cuda::sigmoid_gate_mul_half(o_pre, gg, qdim);
    gemv_exl3_dense(lw.qsa.o_proj, "mtp", o_pre, out, 0);
    mtp_len_ = pos + 1;
}

int32_t GpuModel::mtp_argmax_from_head(const float* stack_half_dev) {
    const ModelConfig& cfg = W_.cfg;
    float* mpost = alloc_f32(H_);
    float* final_mixed = alloc_f32(D_);
    hc_mix_gpu(W_.mtp.mixer, stack_half_dev, false, mpost, final_mixed);
    float* logits = alloc_f32(cfg.vocab_size);
    gemv_exl3_dense(W_.lm_head, "lm_head", final_mixed, logits, 1);
    if (!argmax_scratch_) {
        const size_t am_scratch = (size_t)max_verify_rows_ * cuda::kArgmaxBlocks * 2 * sizeof(float);
        cuda_ok(cudaMalloc(&argmax_scratch_, am_scratch), "cudaMalloc mtp argmax scratch");
        cuda_ok(cudaMalloc(&argmax_out_dev_, (size_t)max_verify_rows_ * sizeof(int32_t)),
                 "cudaMalloc mtp argmax out");
        cuda_ok(cudaHostAlloc(&argmax_pin_, (size_t)max_verify_rows_ * sizeof(int32_t),
                              cudaHostAllocDefault), "mtp argmax pin");
        vram_bytes_ += am_scratch + (size_t)max_verify_rows_ * sizeof(int32_t);
    }
    cuda::argmax_rows(logits, 1, cfg.vocab_size, argmax_out_dev_, argmax_scratch_, 0);
    cuda_ok(cudaMemcpyAsync(argmax_pin_, argmax_out_dev_, sizeof(int32_t),
                            cudaMemcpyDeviceToHost, 0), "mtp argmax d2h");
    cuda_ok(cudaStreamSynchronize(0), "mtp argmax sync");
    return argmax_pin_[0];
}

void GpuModel::mtp_draft_token(int64_t token, int64_t pos, const float* target_hidden_dev,
                               bool write_kv, int32_t* argmax_out, float* stack_out_dev) {
    if (!mtp_spec_) throw std::runtime_error("MTP speculative mode not enabled");
    const ModelConfig& cfg = W_.cfg;
    const LayerWeights& lw = W_.mtp.layer;
    LayerStateDev& ls = state_dev_[(size_t)mtp_state_idx_];
    const int H = cfg.hidden_size, I = cfg.moe_intermediate_size;
    const int E = cfg.num_experts, K = cfg.num_experts_per_tok;
    const int hc = H_ * D_;
    const float eps = (float)cfg.rms_norm_eps;
    const size_t saved_arena = arena_used_;
    arena_used_ = 0;

    float* hc_normed = alloc_f32(hc);
    cuda::mtp_norm_flat_batch(target_hidden_dev, tensor_dev_u16(W_.mtp.pre_fc_norm_hidden),
                              is_bf16(W_.mtp.pre_fc_norm_hidden), hc_normed, 1, hc, eps, false, true,
                              0);
    float* hout = alloc_f32(hc);
    gemv_exl3_dense_rows(W_.mtp.fc_hidden, "mtp", hc_normed, H_, hout, true);
    auto emb = W_.embed_row(token);
    for (auto& v : emb) v = f16_to_f32(f16_from_f32(v));
    float* emb_dev = alloc_f32(D_);
    cuda_ok(cudaMemcpyAsync(emb_dev, emb.data(), emb.size() * sizeof(float), cudaMemcpyHostToDevice, 0),
            "mtp draft emb h2d");
    float* en = alloc_f32(D_);
    cuda::mtp_norm_flat_batch(emb_dev, tensor_dev_u16(W_.mtp.pre_fc_norm_embedding),
                              is_bf16(W_.mtp.pre_fc_norm_embedding), en, 1, D_, eps, true, true, 0);
    float* eh = alloc_f32(D_);
    gemv_exl3_dense_rows_pad(W_.mtp.fc_embedding, "mtp", en, 1, eh, true);
    float* streams = alloc_f32(hc);
    cuda::mtp_add_broadcast_batch(hout, eh, streams, 1, H_, D_, 0);
    float* post = alloc_f32(H_);
    float* mixed = alloc_f32(D_);
    hc_mix_gpu(lw.attn_hc, streams, true, post, mixed);
    float* attn_out = alloc_f32(D_);
    mtp_qsa_draft(lw, ls, mixed, pos, attn_out);
    cuda::apply_streams(streams, post, attn_out, H_, D_, 0);
    float* post2 = alloc_f32(H_);
    float* mixed2 = alloc_f32(D_);
    hc_mix_gpu(lw.mlp_hc, streams, true, post2, mixed2);
    {
        float* logits = alloc_f32(E);
        cuda::matvec_raw_fast(tensor_dev_u16(lw.moe.gate), is_bf16(lw.moe.gate), mixed2, logits, E, D_);
        float* route_dev = alloc_f32(K + K);
        int32_t* sel_dev = reinterpret_cast<int32_t*>(route_dev);
        float* rw_dev = route_dev + K;
        cuda::moe_route(logits, E, K, sel_dev, rw_dev, 0);
        cuda_ok(cudaMemcpyAsync(route_pin_, route_dev, (K + K) * 4, cudaMemcpyDeviceToHost, 0),
                "mtp route d2h");
        cuda_ok(cudaStreamSynchronize(0), "mtp route sync");
        int32_t sel[64];
        std::memcpy(sel, route_pin_, K * sizeof(int32_t));
        float* sg = alloc_f32(1);
        cuda::matvec_raw_fast(tensor_dev_u16(lw.moe.shared_gate), is_bf16(lw.moe.shared_gate),
                              mixed2, sg, 1, D_);
        float* sgy = alloc_f32(I);
        gemv_exl3_dense(lw.moe.shared.gate, "mtp", mixed2, sgy, 1);
        float* suy = alloc_f32(I);
        gemv_exl3_dense(lw.moe.shared.up, "mtp", mixed2, suy, 1);
        cuda::silu_mul_half(sgy, suy, sgy, I);
        float* sdown = alloc_f32(D_);
        gemv_exl3_dense(lw.moe.shared.down, "mtp", sgy, sdown, 0);
        cuda::MoeGateUpExpert gu[16];
        float* gate_rows = alloc_f32((size_t)K * I);
        float* up_rows = alloc_f32((size_t)K * I);
        for (int k = 0; k < K; ++k) {
            Exl3Ref g = W_.mtp_expert_exl3(sel[k], "gate");
            Exl3Ref u = W_.mtp_expert_exl3(sel[k], "up");
            if (!g.valid || !u.valid) throw std::runtime_error("mtp expert refs missing");
            gu[k].gate_trellis = exl3_ptr("mtp", g.trellis_off);
            gu[k].gate_suh = exl3_ptr("mtp", g.suh_off);
            gu[k].gate_svh = exl3_ptr("mtp", g.svh_off);
            gu[k].up_trellis = exl3_ptr("mtp", u.trellis_off);
            gu[k].up_suh = exl3_ptr("mtp", u.suh_off);
            gu[k].up_svh = exl3_ptr("mtp", u.svh_off);
        }
        cuda::moe_gate_up_grouped(gu, K, H / 16, I / 16, 4, mixed2, gate_rows, up_rows, I, exl3_ws_, 0);
        cuda::silu_mul_half(gate_rows, up_rows, gate_rows, K * I);
        float* dy = alloc_f32((size_t)K * D_);
        cuda::MoeDownExpert dn[16];
        for (int k = 0; k < K; ++k) {
            Exl3Ref d = W_.mtp_expert_exl3(sel[k], "down");
            if (!d.valid) throw std::runtime_error("mtp expert down missing");
            dn[k].down_trellis = exl3_ptr("mtp", d.trellis_off);
            dn[k].down_suh = exl3_ptr("mtp", d.suh_off);
            dn[k].down_svh = exl3_ptr("mtp", d.svh_off);
            dn[k].x = gate_rows + (size_t)k * I;
            dn[k].y = dy + (size_t)k * D_;
        }
        cuda::moe_down_grouped(dn, K, I / 16, D_ / 16, 2, exl3_ws_, 0);
        float* mlp_out = alloc_f32(D_);
        cuda::moe_weighted_finalize_grouped(dy, rw_dev, sdown, sg, mlp_out, D_, K, 0);
        cuda::apply_streams(streams, post2, mlp_out, H_, D_, 0);
    }
    cuda::round_half_f32(stack_out_dev, streams, hc, 0);
    if (argmax_out) *argmax_out = mtp_argmax_from_head(stack_out_dev);
    if (write_kv) mtp_len_ = pos + 1;
    arena_used_ = saved_arena;
}

void GpuModel::commit_verify_greedy(const std::vector<int64_t>& tokens,
                                    std::vector<int32_t>& argmax_out) {
    const int64_t K = cache_len_;
    forward_verify_greedy(tokens, argmax_out);
    commit_gdn_alt_swap();
    cache_len_ = K + (int64_t)tokens.size();
    if (mtp_spec_) {
        cuda_ok(cudaMemcpyAsync(target_last_hidden_dev_,
                                verify_hidden_dev_ + (size_t)(tokens.size() - 1) * (size_t)H_ * D_,
                                (size_t)H_ * D_ * sizeof(float), cudaMemcpyDeviceToDevice, 0),
                "verify commit hidden");
        const int64_t saved[2] = {ple_ids_before_verify_[0], ple_ids_before_verify_[1]};
        (void)saved;
    }
}

SpecRoundOutput GpuModel::forward_spec_greedy_round(int64_t pending_token, int draft_w) {
    if (!mtp_spec_) throw std::runtime_error("MTP speculative mode not enabled");
    if (draft_w < 1 || draft_w > max_verify_rows_ - 1)
        throw std::runtime_error("draft width out of range");
    SpecRoundOutput out;
    const int64_t K = cache_len_;
    if (mtp_len_ != K)
        throw std::runtime_error("MTP speculative state desynchronized (mtp_len != cache_len)");
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> drafts((size_t)draft_w);
    const float* hidden = target_last_hidden_dev_;
    float* cur = mtp_stack_prev_dev_;
    float* next = mtp_stack_cur_dev_;
    for (int w = 0; w < draft_w; ++w) {
        const int64_t tok = (w == 0) ? pending_token : (int64_t)drafts[(size_t)w - 1];
        mtp_draft_token(tok, K + w, hidden, true, &drafts[(size_t)w], cur);
        hidden = cur;
        std::swap(cur, next);
    }
    const auto t1 = std::chrono::steady_clock::now();
    std::vector<int64_t> vtokens((size_t)draft_w + 1);
    vtokens[0] = pending_token;
    for (int w = 0; w < draft_w; ++w) vtokens[(size_t)w + 1] = drafts[(size_t)w];
    std::vector<int32_t> varg;
    forward_verify_greedy(vtokens, varg);
    const auto t2 = std::chrono::steady_clock::now();
    int accepted = 0;
    while (accepted < draft_w && drafts[(size_t)accepted] == varg[(size_t)accepted]) ++accepted;
    const int k = accepted + 1;
    if ((trace_writer_.enabled() || forecaster_.loaded()) &&
        trace_ver_rows_ == (int)vtokens.size() && k >= 1 && k <= trace_ver_rows_) {
        if (trace_writer_.enabled()) {
            const uint16_t* h = trace_ver_hidden_.data() + (size_t)(k - 1) * (size_t)D_;
            trace_writer_.write_record((int32_t)trace_ver_rows_, (int32_t)k, trace_new_req_, h,
                                       trace_ver_sel_.data(), trace_ver_rw_.data());
            trace_new_req_ = false;
        }
        if (forecaster_.loaded()) {
            const float* h = trace_hidden_f32_.data() + (size_t)(k - 1) * (size_t)D_;
            forecaster_.submit_window(trace_ver_sel_.data(), nullptr, trace_ver_rows_,
                                      W_.cfg.num_experts_per_tok, h, false);
            forecast_swap_step();
        }
        trace_ver_rows_ = 0;
    }
    const int next_tok = varg[(size_t)accepted];
    out.tokens.reserve((size_t)k);
    for (int i = 0; i < accepted; ++i) out.tokens.push_back(drafts[(size_t)i]);
    out.tokens.push_back(next_tok);
    out.accepted = accepted;
    out.drafted = draft_w;
    if (k < (int)vtokens.size()) {
        int64_t saved_ids[2] = {ple_ids_before_verify_[0], ple_ids_before_verify_[1]};
        replay_target_state(k, vtokens.data(), saved_ids);
    } else {
        commit_gdn_alt_swap();
    }
    cache_len_ = K + k;
    cuda_ok(cudaMemcpyAsync(target_last_hidden_dev_,
                            verify_hidden_dev_ + (size_t)(k - 1) * (size_t)H_ * D_,
                            (size_t)H_ * D_ * sizeof(float), cudaMemcpyDeviceToDevice, 0),
            "spec target hidden update");
    if (accepted > 0) {
        mtp_prepare_kv_batch(vtokens.data() + 1, verify_hidden_dev_, K + 1, accepted, false);
    }
    mtp_len_ = K + k;
    const auto t3 = std::chrono::steady_clock::now();
    out.draft_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out.verify_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    out.repair_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    return out;
}

SpecRoundOutput GpuModel::forward_dflash2_greedy_round(int64_t pending_token, int draft_w) {
    if (!dflash2_.loaded()) throw std::runtime_error("DFlash2 drafter not enabled");
    const int max_w = std::min(dflash2_.max_draft_w(), max_verify_rows_ - 1);
    if (draft_w < 1 || draft_w > max_w)
        throw std::runtime_error("DFlash2 draft width out of range");
    const int64_t K = cache_len_;
    if (dflash2_.ctx_len() != K)
        throw std::runtime_error("DFlash2 state desynchronized (ctx_len != cache_len)");
    SpecRoundOutput out;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> anchor_emb = W_.embed_row(pending_token);
    std::vector<int32_t> drafts((size_t)draft_w);
    dflash2_.draft_block((int32_t)pending_token, anchor_emb.data(), df_mask_emb_host_.data(),
                         K, draft_w,
                         [&](const float* x_last, int m, float* logits_dev) {
                             gemv_exl3_dense_rows(W_.lm_head, "lm_head", x_last, m, logits_dev,
                                                  false);
                         },
                         drafts.data(), 0);
    const auto t1 = std::chrono::steady_clock::now();
    std::vector<int64_t> vtokens((size_t)draft_w + 1);
    vtokens[0] = pending_token;
    for (int w = 0; w < draft_w; ++w) vtokens[(size_t)w + 1] = drafts[(size_t)w];
    std::vector<int32_t> varg;
    forward_verify_greedy(vtokens, varg);
    const auto t2 = std::chrono::steady_clock::now();
    int accepted = 0;
    while (accepted < draft_w && drafts[(size_t)accepted] == varg[(size_t)accepted]) ++accepted;
    const int k = accepted + 1;
    if ((trace_writer_.enabled() || forecaster_.loaded()) &&
        trace_ver_rows_ == (int)vtokens.size() && k >= 1 && k <= trace_ver_rows_) {
        if (trace_writer_.enabled()) {
            const uint16_t* h = trace_ver_hidden_.data() + (size_t)(k - 1) * (size_t)D_;
            trace_writer_.write_record((int32_t)trace_ver_rows_, (int32_t)k, trace_new_req_, h,
                                       trace_ver_sel_.data(), trace_ver_rw_.data());
            trace_new_req_ = false;
        }
        if (forecaster_.loaded()) {
            const float* h = trace_hidden_f32_.data() + (size_t)(k - 1) * (size_t)D_;
            forecaster_.submit_window(trace_ver_sel_.data(), nullptr, trace_ver_rows_,
                                      W_.cfg.num_experts_per_tok, h, false);
            forecast_swap_step();
        }
        trace_ver_rows_ = 0;
    }
    const int next_tok = varg[(size_t)accepted];
    out.tokens.reserve((size_t)k);
    for (int i = 0; i < accepted; ++i) out.tokens.push_back(drafts[(size_t)i]);
    out.tokens.push_back(next_tok);
    out.accepted = accepted;
    out.drafted = draft_w;
    if (k < (int)vtokens.size()) {
        int64_t saved_ids[2] = {ple_ids_before_verify_[0], ple_ids_before_verify_[1]};
        replay_target_state(k, vtokens.data(), saved_ids);
    } else {
        commit_gdn_alt_swap();
    }
    cache_len_ = K + k;
    dflash2_.commit_context(df_ver_taps_dev_, K, k, 0);
    const auto t3 = std::chrono::steady_clock::now();
    out.draft_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out.verify_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    out.repair_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    return out;
}

std::vector<float> GpuModel::mtp_get_last_trunk_hidden() {
    if (!mtp_probe_) throw std::runtime_error("MTP probe not enabled");
    std::vector<float> out((size_t)H_ * D_);
    cuda_ok(cudaMemcpy(out.data(), mtp_last_hidden_dev_, out.size() * sizeof(float),
                       cudaMemcpyDeviceToHost), "mtp hidden d2h");
    return out;
}

std::vector<float> GpuModel::mtp_probe_forward(int64_t token, int64_t pos,
                                               const std::vector<float>* target_hidden) {
    if (!mtp_probe_) throw std::runtime_error("MTP probe not enabled");
    const ModelConfig& cfg = W_.cfg;
    const int H = cfg.hidden_size, I = cfg.moe_intermediate_size;
    const int E = cfg.num_experts, K = cfg.num_experts_per_tok;
    const int hc_dim = H_ * D_;
    const float eps = (float)cfg.rms_norm_eps;
    arena_used_ = 0;
    const std::vector<float>& thr = target_hidden ? *target_hidden : mtp_last_stack_half_;
    if ((int)thr.size() != hc_dim) throw std::runtime_error("mtp target_hidden size mismatch");
    float* th = alloc_f32(hc_dim);
    cuda_ok(cudaMemcpyAsync(th, thr.data(), (size_t)hc_dim * sizeof(float), cudaMemcpyHostToDevice, 0),
            "mtp hidden h2d");
    float* normed = alloc_f32(hc_dim);
    cuda::mtp_norm_flat(th, tensor_dev_u16(W_.mtp.pre_fc_norm_hidden),
                        is_bf16(W_.mtp.pre_fc_norm_hidden), normed, hc_dim, eps, false, true, 0);
    float* hout = alloc_f32(hc_dim);
    gemv_exl3_dense_rows(W_.mtp.fc_hidden, "mtp", normed, H_, hout, true);
    auto emb = W_.embed_row(token);
    for (auto& v : emb) v = f16_to_f32(f16_from_f32(v));
    float* emb_dev = alloc_f32(D_);
    cuda_ok(cudaMemcpyAsync(emb_dev, emb.data(), (size_t)D_ * sizeof(float), cudaMemcpyHostToDevice, 0),
            "mtp emb h2d");
    float* en = alloc_f32(D_);
    cuda::mtp_norm_flat(emb_dev, tensor_dev_u16(W_.mtp.pre_fc_norm_embedding),
                        is_bf16(W_.mtp.pre_fc_norm_embedding), en, D_, eps, true, true, 0);
    float* eh = alloc_f32(D_);
    gemv_exl3_dense_rows(W_.mtp.fc_embedding, "mtp", en, 1, eh, true);
    float* streams = alloc_f32(hc_dim);
    cuda::mtp_add_broadcast(hout, eh, streams, H_, D_, 0);

    const LayerWeights& lw = W_.mtp.layer;
    if (!lw.is_full) throw std::runtime_error("MTP layer weights not full-attention");
    LayerStateDev& ls = state_dev_[(size_t)mtp_state_idx_];
    float* post = alloc_f32(H_);
    float* mixed = alloc_f32(D_);
    hc_mix_gpu(lw.attn_hc, streams, true, post, mixed);
    float* attn_out = alloc_f32(D_);
    const bool saved_skip = skip_kv_write_;
    skip_kv_write_ = true;
    try {
        qsa_layer_gpu(lw, ls, mixed, pos, attn_out);
    } catch (...) {
        skip_kv_write_ = saved_skip;
        throw;
    }
    skip_kv_write_ = saved_skip;
    cuda::apply_streams(streams, post, attn_out, H_, D_, 0);
    float* post2 = alloc_f32(H_);
    float* mixed2 = alloc_f32(D_);
    hc_mix_gpu(lw.mlp_hc, streams, true, post2, mixed2);

    // MTP MoE (all weights resident in uploaded mtp section; no expert cache involvement).
    {
        float* logits = alloc_f32(E);
        cuda::matvec_raw_fast(tensor_dev_u16(lw.moe.gate), is_bf16(lw.moe.gate), mixed2, logits, E, D_);
        float* route_dev = alloc_f32(K + K);
        int32_t* sel_dev = reinterpret_cast<int32_t*>(route_dev);
        float* rw_dev = route_dev + K;
        cuda::moe_route(logits, E, K, sel_dev, rw_dev);
        cuda_ok(cudaMemcpyAsync(route_pin_, route_dev, (K + K) * 4, cudaMemcpyDeviceToHost, 0),
                "mtp route d2h");
        cuda_ok(cudaStreamSynchronize(0), "mtp route sync");
        int32_t sel[64];
        std::memcpy(sel, route_pin_, K * sizeof(int32_t));
        float* sg = alloc_f32(1);
        cuda::matvec_raw_fast(tensor_dev_u16(lw.moe.shared_gate), is_bf16(lw.moe.shared_gate),
                              mixed2, sg, 1, D_);
        float* sgy = alloc_f32(I);
        gemv_exl3_dense(lw.moe.shared.gate, "mtp", mixed2, sgy, 1);
        float* suy = alloc_f32(I);
        gemv_exl3_dense(lw.moe.shared.up, "mtp", mixed2, suy, 1);
        cuda::silu_mul_half(sgy, suy, sgy, I);
        float* sdown = alloc_f32(D_);
        gemv_exl3_dense(lw.moe.shared.down, "mtp", sgy, sdown, 0);
        cuda::MoeGateUpExpert gu[16];
        float* gate_rows = alloc_f32((size_t)K * I);
        float* up_rows = alloc_f32((size_t)K * I);
        for (int k = 0; k < K; ++k) {
            Exl3Ref g = W_.mtp_expert_exl3(sel[k], "gate");
            Exl3Ref u = W_.mtp_expert_exl3(sel[k], "up");
            if (!g.valid || !u.valid) throw std::runtime_error("mtp expert refs missing");
            gu[k].gate_trellis = exl3_ptr("mtp", g.trellis_off);
            gu[k].gate_suh = exl3_ptr("mtp", g.suh_off);
            gu[k].gate_svh = exl3_ptr("mtp", g.svh_off);
            gu[k].up_trellis = exl3_ptr("mtp", u.trellis_off);
            gu[k].up_suh = exl3_ptr("mtp", u.suh_off);
            gu[k].up_svh = exl3_ptr("mtp", u.svh_off);
        }
        cuda::moe_gate_up_grouped(gu, K, H / 16, I / 16, 4, mixed2, gate_rows, up_rows, I,
                                  exl3_ws_, 0);
        cuda::silu_mul_half(gate_rows, up_rows, gate_rows, K * I);
        float* dy = alloc_f32((size_t)K * D_);
        cuda::MoeDownExpert dn[16];
        for (int k = 0; k < K; ++k) {
            Exl3Ref d = W_.mtp_expert_exl3(sel[k], "down");
            if (!d.valid) throw std::runtime_error("mtp expert down missing");
            dn[k].down_trellis = exl3_ptr("mtp", d.trellis_off);
            dn[k].down_suh = exl3_ptr("mtp", d.suh_off);
            dn[k].down_svh = exl3_ptr("mtp", d.svh_off);
            dn[k].x = gate_rows + (size_t)k * I;
            dn[k].y = dy + (size_t)k * D_;
        }
        cuda::moe_down_grouped(dn, K, I / 16, D_ / 16, 2, exl3_ws_, 0);
        float* mlp_out = alloc_f32(D_);
        cuda::moe_weighted_finalize_grouped(dy, rw_dev, sdown, sg, mlp_out, D_, K, 0);
        cuda::apply_streams(streams, post2, mlp_out, H_, D_, 0);
    }

    float* stack_half = alloc_f32(hc_dim);
    cuda::round_half_f32(stack_half, streams, hc_dim, 0);
    mtp_last_stack_half_.resize((size_t)hc_dim);
    cuda_ok(cudaMemcpyAsync(mtp_last_stack_half_.data(), stack_half,
                            (size_t)hc_dim * sizeof(float), cudaMemcpyDeviceToHost, 0),
            "mtp stack d2h");
    float* mpost = alloc_f32(H_);
    float* final_mixed = alloc_f32(D_);
    hc_mix_gpu(W_.mtp.mixer, stack_half, false, mpost, final_mixed);
    float* logits = alloc_f32(cfg.vocab_size);
    gemv_exl3_dense(W_.lm_head, "lm_head", final_mixed, logits, 1);
    std::vector<float> out((size_t)cfg.vocab_size);
    cuda_ok(cudaMemcpy(out.data(), logits, out.size() * sizeof(float), cudaMemcpyDeviceToHost),
            "mtp logits d2h");
    arena_used_ = 0;
    return out;
}
}  // namespace xxq
