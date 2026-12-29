#include "gpu_model.hpp"
#include "engine_common.hpp"
#include "engine_log.hpp"

#include "../cuda/vision_ops.hpp"
#include "../vision/preprocess.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <immintrin.h>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include <cuda_runtime.h>
#include <sys/mman.h>
#include <liburing.h>
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>

#include "../cuda/exl3_gemv.hpp"
#include "../cuda/ggml_gemv.hpp"
#include "../cuda/prefill_ops.hpp"
#include "../cuda/qsa_indexer.hpp"
#include "../cuda/ops.hpp"
#include "../model/ngram.hpp"
#include "../quant/exl3.hpp"
#include "../quant/fp16.hpp"

namespace xxq {

namespace {
void read_gguf_expert_record(const ModelSource& src, int layer, int expert, uint8_t* dst) {
    const GgufExpertLayout& el = src.gguf_expert.at((size_t)layer);
    const uint64_t idx = (uint64_t)expert;
    src.read_at(el.file, dst + el.gate_off, (size_t)el.gate_bytes,
                el.gate_tensor + idx * el.gate_bytes);
    src.read_at(el.file, dst + el.up_off, (size_t)el.up_bytes,
                el.up_tensor + idx * el.up_bytes);
    src.read_at(el.file, dst + el.down_off, (size_t)el.down_bytes,
                el.down_tensor + idx * el.down_bytes);
}
void fadvise_expert_drop(const ModelSource& src, int layer, int expert) {
    if (src.format == ModelSource::Format::Gguf) {
        if (layer < 0 || layer >= (int)src.gguf_expert.size() || expert < 0) return;
        const GgufExpertLayout& el = src.gguf_expert[(size_t)layer];
        if (el.file < 0 || el.file >= src.source_file_count()) return;
        const int fd = src.file_fd(el.file);
        const uint64_t idx = (uint64_t)expert;
        (void)::posix_fadvise(fd, (off_t)(el.gate_tensor + idx * el.gate_bytes),
                              (off_t)el.gate_bytes, POSIX_FADV_DONTNEED);
        (void)::posix_fadvise(fd, (off_t)(el.up_tensor + idx * el.up_bytes),
                              (off_t)el.up_bytes, POSIX_FADV_DONTNEED);
        (void)::posix_fadvise(fd, (off_t)(el.down_tensor + idx * el.down_bytes),
                              (off_t)el.down_bytes, POSIX_FADV_DONTNEED);
        return;
    }
    const ExpertBlock& blk = src.expert_block(layer, expert);
    (void)::posix_fadvise(src.file_fd(blk.file), (off_t)blk.offset, (off_t)blk.bytes,
                          POSIX_FADV_DONTNEED);
}
}  // namespace

void GpuModel::tick_freq() {
    constexpr int decay_shift = 24;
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
    if (packed_experts_) {
        if (forecaster_.ready()) {
            float bests = 1e30f;
            int cur = tail;
            while (cur >= 0) {
                const int k = slot_key[(size_t)cur];
                if (k >= 0 && (k / num_experts) == protect_layer && !is_protected_key(k)) {
                    const float sc = forecaster_.score(k);
                    if (best < 0 || sc < bests) { bests = sc; best = cur; }
                }
                cur = prev[(size_t)cur];
            }
        } else {
            uint32_t bestf = UINT32_MAX;
            int cur = tail;
            while (cur >= 0) {
                const int k = slot_key[(size_t)cur];
                if (k >= 0 && (k / num_experts) == protect_layer && !is_protected_key(k)) {
                    const uint32_t f = freq[(size_t)k];
                    if (best < 0 || f < bestf) { bestf = f; best = cur; }
                }
                cur = prev[(size_t)cur];
            }
        }
        if (best < 0) return -1;
        const int p = prev[(size_t)best], nx = next[(size_t)best];
        if (p >= 0) next[(size_t)p] = nx; else head = nx;
        if (nx >= 0) prev[(size_t)nx] = p; else tail = p;
        prev[(size_t)best] = next[(size_t)best] = -1;
        return best;
    }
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
        constexpr int kSample = 32;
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

void GpuModel::read_mtp_expert_host(int expert, uint8_t* dst) {
    const GgufExpertLayout& el = W_.source.gguf_mtp_expert;
    const uint64_t e = (uint64_t)expert;
    W_.source.read_at(el.file, dst + el.gate_off, (size_t)el.gate_bytes,
                      el.gate_tensor + e * el.gate_bytes);
    W_.source.read_at(el.file, dst + el.up_off, (size_t)el.up_bytes,
                      el.up_tensor + e * el.up_bytes);
    W_.source.read_at(el.file, dst + el.down_off, (size_t)el.down_bytes,
                      el.down_tensor + e * el.down_bytes);
}

void GpuModel::read_expert_host(int layer, int expert, uint8_t* dst) {
    if (W_.source.format == ModelSource::Format::Gguf) {
        read_gguf_expert_record(W_.source, layer, expert, dst);
        return;
    }
    load_expert_record(dst, layer, expert, using_odirect());
}

int GpuModel::ram_alloc_free_released(int layer) {
    if (ram_layer_has_free(layer)) return ram_take_free(layer);
    for (int ri = (int)ram_released_.size() - 1; ri >= 0; --ri) {
        const int cand = ram_released_[(size_t)ri];
        if (packed_experts_ && layer >= 0 && ram_slot_layer_[(size_t)cand] != layer) continue;
        cudaEvent_t ev = ram_slot_ev_[(size_t)cand];
        bool ready = (ev == nullptr) || (cudaEventQuery(ev) == cudaSuccess);
        if (ev && !ready) (void)cudaGetLastError();
        if (ready) {
            ram_released_.erase(ram_released_.begin() + ri);
            return cand;
        }
    }
    return -1;
}

const uint8_t* GpuModel::prefill_expert_ptr(int layer, int expert, bool admit_to_ram) {
    const int E = W_.cfg.num_experts;
    const int midx = layer * E + expert;
    const size_t rec = expert_rec_bytes(layer);
    tick_freq();
    auto bump = [&](std::vector<uint32_t>& f) {
        const uint32_t old = f[(size_t)midx];
        if (old < UINT32_MAX - 1u) f[(size_t)midx] = old + 1u; else f[(size_t)midx] = UINT32_MAX;
    };
    bump(exp_freq_);
    if ((int)ram_freq_.size() > midx) bump(ram_freq_);
    const int es = (midx >= 0 && midx < (int)exp_map_.size()) ? exp_map_[(size_t)midx] : -1;
    if (es >= 0) {
        lru_touch(es, exp_prev_, exp_next_, exp_head_, exp_tail_);
        return exp_slot_ptr(es);
    }
    const int rs = (ram_slots_ > 0 && midx >= 0 && midx < (int)ram_map_.size())
                       ? ram_map_[(size_t)midx] : -1;
    if (rs >= 0) {
        lru_touch(rs, ram_prev_, ram_next_, ram_head_, ram_tail_);
        return ram_slot_ptr(rs);
    }
    if (admit_to_ram && ram_slots_ > 0 && ram_pinned_ && ram_layer_has_free(layer)) {
        const int rslot = ram_take_free(layer);
        ram_map_[(size_t)midx] = rslot;
        ram_slot_mapidx_[(size_t)rslot] = midx;
        ram_protected_[(size_t)rslot] = 0;
        lru_push_front(rslot, ram_prev_, ram_next_, ram_head_, ram_tail_);
        uint8_t* rbuf = ram_slot_ptr(rslot);
        load_expert_record(rbuf, layer, expert, using_odirect());
        ram_misses_++;
        return rbuf;
    }
    // VRAM tier: use a free slot of this layer, otherwise evict a non-protected slot in this layer.
    exp_misses_++;
    int slot = exp_take_free(layer);
    if (slot < 0) {
        slot = lfu_evict_slot(exp_prev_, exp_next_, exp_head_, exp_tail_, exp_slot_mapidx_,
                              exp_freq_, layer, E);
        if (slot < 0) return nullptr;
        const int old = exp_slot_mapidx_[(size_t)slot];
        if (old >= 0) exp_map_[(size_t)old] = -1;
    } else {
        exp_loaded_++;
    }
    exp_slot_mapidx_[(size_t)slot] = midx;
    exp_map_[(size_t)midx] = slot;
    lru_push_front(slot, exp_prev_, exp_next_, exp_head_, exp_tail_);
    uint8_t* base = exp_slot_ptr(slot);
    const uint8_t* src = nullptr;
    for (int i = 0; i < exp_stage_count_; ++i) {
        if (exp_stage_meta_[i].layer == layer && exp_stage_meta_[i].expert == expert) {
            src = exp_stage_buf_ + (size_t)i * (size_t)exp_record_size_;
            exp_stage_meta_[i].layer = -1;
            break;
        }
    }
    if (src && exp_stage_pinned_) {
        cuda_ok(cudaMemcpyAsync(base, src, rec, cudaMemcpyHostToDevice, aux_stream_),
                "prefill expert copy staged async");
    } else {
        const int ps = pin_ring_next_;
        pin_ring_next_ = (pin_ring_next_ + 1) % kPinRingSlots;
        if (pin_ring_busy_[(size_t)ps]) {
            cuda_ok(cudaEventSynchronize(pin_ring_ev_[(size_t)ps]), "wait pin ring slot prefill");
            pin_ring_busy_[(size_t)ps] = 0;
        }
        uint8_t* pin = pin_ring_ + (size_t)ps * (size_t)exp_record_size_;
        if (src) std::memcpy(pin, src, rec);
        else load_expert_record(pin, layer, expert, using_odirect());
        cuda_ok(cudaMemcpyAsync(base, pin, rec, cudaMemcpyHostToDevice, aux_stream_),
                "prefill expert copy async");
        cuda_ok(cudaEventRecord(pin_ring_ev_[(size_t)ps], aux_stream_), "record prefill pin event");
        pin_ring_busy_[(size_t)ps] = 1;
    }
    expert_copies_pending_ = true;
    return base;
}

void GpuModel::dedup_tiers() {
    if (!ram_exclusive_mode() || ram_slots_ <= 0) return;
    sync_expert_copies();
    for (auto& b : pin_ring_busy_) b = 0;
    zc_pin_slots_.clear();
    for (int key = 0; key < (int)ram_map_.size(); ++key) {
        const int rslot = ram_map_[(size_t)key];
        if (rslot < 0) continue;
        if (key >= (int)exp_map_.size() || exp_map_[(size_t)key] < 0) continue;
        if (ram_protected_[(size_t)rslot]) continue;
        ram_map_[(size_t)key] = -1;
        ram_slot_mapidx_[(size_t)rslot] = -1;
        lru_unlink(rslot, ram_prev_, ram_next_, ram_head_, ram_tail_);
        ram_push_free(rslot);
    }
}

void GpuModel::drop_duplicate_ram_copy(int key) {
    if (!ram_exclusive_mode() || in_prefill_ || key < 0 || key >= (int)ram_map_.size()) return;
    const int rslot = ram_map_[(size_t)key];
    if (rslot < 0 || ram_protected_[(size_t)rslot]) return;
    ram_map_[(size_t)key] = -1;
    ram_slot_mapidx_[(size_t)rslot] = -1;
    lru_unlink(rslot, ram_prev_, ram_next_, ram_head_, ram_tail_);
    ram_push_free(rslot);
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

void GpuModel::warm_vram_from_ram() {
    if (ram_slots_ <= 0 || exp_loaded_ > 0) return;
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
    const int E = W_.cfg.num_experts;
    std::vector<int> moved;
    moved.reserve(entries.size());
    for (auto& ent : entries) {
        const int key = ent.second;
        const int layer = key / E;
        if (!exp_layer_has_free(layer)) continue;
        if (ram_map_[(size_t)key] < 0) continue;
        const int rslot = ram_map_[(size_t)key];
        if (rslot < 0 || ram_protected_[(size_t)rslot]) continue;
        const size_t rec = expert_rec_bytes(layer);
        const int slot = exp_take_free(layer);
        exp_loaded_++;
        exp_slot_mapidx_[(size_t)slot] = key;
        exp_map_[(size_t)key] = slot;
        lru_push_front(slot, exp_prev_, exp_next_, exp_head_, exp_tail_);
        uint8_t* base = exp_slot_ptr(slot);
        const uint8_t* src = ram_slot_ptr(rslot);
        if (ram_pinned_) {
            cuda_ok(cudaMemcpyAsync(base, src, rec, cudaMemcpyHostToDevice, aux_stream_),
                    "warm expert H2D");
        } else {
            const int ps = pin_ring_next_;
            pin_ring_next_ = (pin_ring_next_ + 1) % kPinRingSlots;
            if (pin_ring_busy_[(size_t)ps]) {
                cuda_ok(cudaEventSynchronize(pin_ring_ev_[(size_t)ps]), "wait pin ring warm");
                pin_ring_busy_[(size_t)ps] = 0;
            }
            uint8_t* pin = pin_ring_ + (size_t)ps * (size_t)exp_record_size_;
            std::memcpy(pin, src, rec);
            cuda_ok(cudaMemcpyAsync(base, pin, rec, cudaMemcpyHostToDevice, aux_stream_),
                    "warm expert H2D staged");
            cuda_ok(cudaEventRecord(pin_ring_ev_[(size_t)ps], aux_stream_), "record warm event");
            pin_ring_busy_[(size_t)ps] = 1;
        }
        moved.push_back(key);
    }
    if (!moved.empty()) {
        cuda_ok(cudaStreamSynchronize(aux_stream_), "warm vram sync");
        for (auto& b : pin_ring_busy_) b = 0;
        expert_copies_pending_ = false;
        if (ram_exclusive_mode()) {
            for (int key : moved) {
                if (key < 0 || key >= (int)ram_map_.size()) continue;
                const int rslot = ram_map_[(size_t)key];
                if (rslot < 0 || ram_protected_[(size_t)rslot]) continue;
                if (ram_prev_[(size_t)rslot] >= 0 || ram_next_[(size_t)rslot] >= 0 ||
                    ram_head_ == rslot || ram_tail_ == rslot)
                    lru_unlink(rslot, ram_prev_, ram_next_, ram_head_, ram_tail_);
                ram_map_[(size_t)key] = -1;
                ram_slot_mapidx_[(size_t)rslot] = -1;
                ram_protected_[(size_t)rslot] = 0;
                ram_push_free(rslot);
            }
        }
    }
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
            const size_t rec = expert_rec_bytes(layer);
            // Prefetch stages each record already remapped into the canonical cache layout.
            std::memcpy(dst, exp_stage_buf_ + (size_t)i * (size_t)exp_record_size_, rec);
            exp_stage_meta_[i].layer = -1;
            return;
        }
    }
    const bool pf_skipped =
        exp_prefetch_skip_layer_ == layer && expert >= 0 &&
        expert < (int)exp_prefetch_skip_.size() && exp_prefetch_skip_[(size_t)expert] != 0;
    if (exp_prefetch_ready_buf_ && exp_prefetch_ready_layer_ == layer && !pf_skipped) {
        const size_t rec = expert_rec_bytes(layer);
        std::memcpy(dst, exp_prefetch_ready_buf_ + (size_t)expert * (size_t)exp_record_size_, rec);
        return;
    }
    if (W_.source.format == ModelSource::Format::Gguf) {
        read_gguf_expert_record(W_.source, layer, expert, dst);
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
    if (W_.source.format == ModelSource::Format::Gguf) {
        const GgufExpertLayout& el = W_.source.gguf_expert.at((size_t)layer);
        const bool use_mask = exp_prefetch_skip_layer_ == layer &&
                              (int)exp_prefetch_skip_.size() == E;
        struct GReq { uint64_t off; uint32_t bytes; uint64_t dst; int file; };
        std::vector<GReq> reqs;
        reqs.reserve((size_t)E * 3);
        for (int e = 0; e < E; ++e) {
            bool skip = false;
            if (use_mask) skip = exp_prefetch_skip_[(size_t)e] != 0;
            else if (allow_skip) {
                const int key = layer * E + e;
                skip = key >= 0 && key < (int)ram_map_.size() && ram_map_[(size_t)key] >= 0;
            }
            if (skip) continue;
            const uint64_t ei = (uint64_t)e;
            uint8_t* base = dst_buf + (size_t)e * rec;
            reqs.push_back({el.gate_tensor + ei * el.gate_bytes, (uint32_t)el.gate_bytes,
                            (uint64_t)(uintptr_t)(base + el.gate_off), el.file});
            reqs.push_back({el.up_tensor + ei * el.up_bytes, (uint32_t)el.up_bytes,
                            (uint64_t)(uintptr_t)(base + el.up_off), el.file});
            reqs.push_back({el.down_tensor + ei * el.down_bytes, (uint32_t)el.down_bytes,
                            (uint64_t)(uintptr_t)(base + el.down_off), el.file});
        }
        if (reqs.empty()) return;
        // Sort by source offset for sequential readahead when the file is on page cache/SSD.
        std::sort(reqs.begin(), reqs.end(), [](const GReq& a, const GReq& b) {
            return a.off < b.off;
        });
        const int nreq = (int)reqs.size();
        bool ok = false;
        struct PRing {
            struct io_uring ring{};
            bool ok = false;
            PRing() { ok = (io_uring_queue_init(1024, &ring, 0) == 0); }
            ~PRing() { if (ok) io_uring_queue_exit(&ring); }
        };
        PRing holder;
        if (holder.ok) {
            struct io_uring& ring = holder.ring;
            int submitted = 0, completed = 0;
            bool bad = false;
            while (completed < nreq && !bad) {
                while (submitted < nreq && submitted - completed < 1024) {
                    struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
                    if (!sqe) break;
                    const GReq& r = reqs[(size_t)submitted];
                    io_uring_prep_read(sqe, W_.source.file_fd(r.file),
                                       reinterpret_cast<void*>(static_cast<uintptr_t>(r.dst)), r.bytes,
                                       (off_t)r.off);
                    io_uring_sqe_set_data64(sqe, (uint64_t)submitted);
                    submitted++;
                }
                if (submitted > completed) {
                    int sr = io_uring_submit(&ring);
                    if (sr < 0) { bad = true; break; }
                }
                struct io_uring_cqe* one = nullptr;
                if (io_uring_wait_cqe(&ring, &one) < 0) { bad = true; break; }
                struct io_uring_cqe* batch[1024];
                unsigned nr = io_uring_peek_batch_cqe(&ring, batch, 1024);
                if (nr == 0) { batch[0] = one; nr = 1; }
                for (unsigned bi = 0; bi < nr; ++bi) {
                    struct io_uring_cqe* cq = batch[bi];
                    const int ri = (int)io_uring_cqe_get_data64(cq);
                    if (ri < 0 || ri >= nreq || cq->res != (int)reqs[(size_t)ri].bytes)
                        bad = true;
                    io_uring_cqe_seen(&ring, cq);
                }
                if (bad) break;
                completed += (int)nr;
            }
            ok = !bad;
        }
        if (!ok) {
            for (const GReq& r : reqs)
                W_.source.read_at(r.file, reinterpret_cast<void*>(static_cast<uintptr_t>(r.dst)), r.bytes,
                                  r.off);
        }
        return;
    }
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

void GpuModel::prefetch_experts_host_decode(int layer, const int32_t* sel, int K) {
    exp_stage_count_ = 0;
    for (int i = 0; i < kExpStageSlots; ++i) exp_stage_meta_[i] = {-1, -1};
    if (!exp_stage_buf_ || K <= 0 || K > kExpStageSlots) return;
    const int E = W_.cfg.num_experts;
    const size_t rec = (size_t)exp_record_size_;
    if (W_.source.format == ModelSource::Format::Gguf) {
        const GgufExpertLayout& el = W_.source.gguf_expert.at((size_t)layer);
        constexpr int kMaxReq = kExpStageSlots * 16;
        struct GReq { int slot; int file; uint64_t off; uint32_t bytes; uint8_t* dst; };
        GReq reqs[kMaxReq];
        int nreq = 0, nexpert = 0;
        for (int k = 0; k < K; ++k) {
            const int e = sel[k];
            if (e < 0 || e >= E) continue;
            const int midx = layer * E + e;
            if (midx >= 0 && midx < (int)exp_map_.size() && exp_map_[(size_t)midx] >= 0) continue;
            if (!ram_map_.empty() && midx < (int)ram_map_.size() && ram_map_[(size_t)midx] >= 0)
                continue;
            if (exp_prefetch_ready_buf_ && exp_prefetch_ready_layer_ == layer) continue;
            bool dup = false;
            for (int i = 0; i < nexpert; ++i)
                if (exp_stage_meta_[i].layer == layer && exp_stage_meta_[i].expert == e) dup = true;
            if (dup) continue;
            if (nexpert >= kExpStageSlots || nreq + 3 > kMaxReq) break;
            const int slot = nexpert++;
            exp_stage_meta_[slot] = {layer, e};
            uint8_t* base = exp_stage_buf_ + (size_t)slot * rec;
            const uint64_t ei = (uint64_t)e;
            reqs[nreq++] = {slot, el.file, el.gate_tensor + ei * el.gate_bytes,
                            (uint32_t)el.gate_bytes, base + el.gate_off};
            reqs[nreq++] = {slot, el.file, el.up_tensor + ei * el.up_bytes,
                            (uint32_t)el.up_bytes, base + el.up_off};
            reqs[nreq++] = {slot, el.file, el.down_tensor + ei * el.down_bytes,
                            (uint32_t)el.down_bytes, base + el.down_off};
        }
        exp_stage_count_ = nexpert;
        if (nreq == 0) return;
        struct IoRing {
            struct io_uring ring{};
            bool ok = false;
            IoRing() { ok = (io_uring_queue_init(512, &ring, 0) == 0); }
            ~IoRing() { if (ok) io_uring_queue_exit(&ring); }
        };
        static IoRing holder;
        bool all_ok = false;
        if (holder.ok) {
            struct io_uring& ring = holder.ring;
            int submitted = 0;
            bool submit_fail = false;
            for (int i = 0; i < nreq; ++i) {
                struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
                if (!sqe) { submit_fail = true; break; }
                io_uring_prep_read(sqe, W_.source.file_fd(reqs[i].file), reqs[i].dst,
                                   reqs[i].bytes, (off_t)reqs[i].off);
                io_uring_sqe_set_data64(sqe, (uint64_t)i);
                submitted++;
            }
            if (!submit_fail && io_uring_submit(&ring) >= 0) {
                int completed = 0;
                bool bad = false;
                while (completed < submitted && !bad) {
                    struct io_uring_cqe* cqe = nullptr;
                    if (io_uring_wait_cqe(&ring, &cqe) < 0) { bad = true; break; }
                    const int i = (int)io_uring_cqe_get_data64(cqe);
                    if (cqe->res != (int)reqs[i].bytes) bad = true;
                    io_uring_cqe_seen(&ring, cqe);
                    completed++;
                }
                all_ok = !bad;
            }
        }
        if (!all_ok) {
            for (int i = 0; i < nreq; ++i)
                W_.source.read_at(reqs[i].file, reqs[i].dst, reqs[i].bytes, reqs[i].off);
        }
        return;
    }
    const auto& pieces = W_.source.expert_pieces;
    struct Req { int slot; int file; uint64_t off; uint32_t bytes; uint8_t* dst; };
    constexpr int kMaxReq = kExpStageSlots * 16;
    Req reqs[kMaxReq];
    // Merge adjacent source/destination pieces into contiguous runs (fewer io_uring requests
    // while still landing each block directly in canonical cache layout).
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
        const int midx = layer * E + e;
        if (midx >= 0 && midx < (int)exp_map_.size() && exp_map_[(size_t)midx] >= 0) continue;
        if (!ram_map_.empty() && midx < (int)ram_map_.size() && ram_map_[(size_t)midx] >= 0) continue;
        if (exp_prefetch_ready_buf_ && exp_prefetch_ready_layer_ == layer) continue;
        bool dup = false;
        for (int i = 0; i < nexpert; ++i)
            if (exp_stage_meta_[i].layer == layer && exp_stage_meta_[i].expert == e) dup = true;
        if (dup) continue;
        const ExpertBlock& b = W_.source.expert_block(layer, e);
        if (b.file < 0 || b.bytes > rec) continue;
        if (nruns == 0 || nruns * (nexpert + 1) > kMaxReq) continue;
        const int slot = nexpert++;
        exp_stage_meta_[slot] = {layer, e};
        uint8_t* base = exp_stage_buf_ + (size_t)slot * rec;
        for (int ri = 0; ri < nruns; ++ri) {
            const Run& r = runs[ri];
            if ((uint64_t)r.src_rel + r.size > b.bytes) continue;
            reqs[nreq++] = {slot, b.file, b.offset + r.src_rel, r.size,
                            base + r.dst_off};
        }
    }
    exp_stage_count_ = nexpert;
    if (nreq == 0) return;
    struct IoRing {
        struct io_uring ring{};
        bool ok = false;
        IoRing() { ok = (io_uring_queue_init(512, &ring, 0) == 0); }
        ~IoRing() { if (ok) io_uring_queue_exit(&ring); }
    };
    static IoRing holder;
    bool all_ok = false;
    if (holder.ok) {
        struct io_uring& ring = holder.ring;
        int submitted = 0;
        bool submit_fail = false;
        for (int i = 0; i < nreq; ++i) {
            struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
            if (!sqe) { submit_fail = true; break; }
            const int fd = W_.source.file_fd(reqs[i].file);
            io_uring_prep_read(sqe, fd, reqs[i].dst, reqs[i].bytes, (off_t)reqs[i].off);
            io_uring_sqe_set_data64(sqe, (uint64_t)i);
            submitted++;
        }
        if (!submit_fail) {
            if (io_uring_submit(&ring) >= 0) {
                int completed = 0;
                bool bad = false;
                while (completed < submitted && !bad) {
                    struct io_uring_cqe* cqe = nullptr;
                    if (io_uring_wait_cqe(&ring, &cqe) < 0) { bad = true; break; }
                    const int i = (int)io_uring_cqe_get_data64(cqe);
                    if (cqe->res != (int)reqs[i].bytes) bad = true;
                    io_uring_cqe_seen(&ring, cqe);
                    completed++;
                }
                all_ok = !bad;
            }
        }
    }
    if (!all_ok) {
        for (int i = 0; i < nreq; ++i) {
            W_.source.read_at(reqs[i].file, reqs[i].dst, reqs[i].bytes, reqs[i].off);
        }
    }
}

void GpuModel::init_expert_cache_meta() {
    const int nkeys = W_.cfg.num_hidden_layers * W_.cfg.num_experts;
    if ((int)exp_freq_.size() != nkeys) exp_freq_.assign((size_t)nkeys, 0);
    exp_map_.assign((size_t)nkeys, -1);
    exp_slot_mapidx_.assign((size_t)exp_slots_, -1);
    exp_prev_.assign((size_t)exp_slots_, -1);
    exp_next_.assign((size_t)exp_slots_, -1);
    exp_head_ = exp_tail_ = -1;
    exp_free_layers_.clear();
    exp_free_total_ = 0;
    if (packed_experts_) {
        const int L = W_.cfg.num_hidden_layers;
        exp_free_layers_.resize((size_t)L);
        for (int l = 0; l < L; ++l) {
            const int off = exp_layer_off_[(size_t)l];
            const int cnt = exp_layer_slots_[(size_t)l];
            auto& fl = exp_free_layers_[(size_t)l];
            fl.reserve((size_t)cnt);
            for (int k = cnt - 1; k >= 0; --k) fl.push_back(off + k);
            exp_free_total_ += cnt;
        }
    } else {
        exp_free_layers_.resize(1);
        auto& fl = exp_free_layers_[0];
        fl.reserve((size_t)exp_slots_);
        for (int s = exp_slots_ - 1; s >= 0; --s) fl.push_back(s);
        exp_free_total_ = exp_slots_;
        if (exp_slot_layer_.size() < (size_t)exp_slots_)
            exp_slot_layer_.assign((size_t)exp_slots_, 0);
    }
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
    ram_map_.assign((size_t)nkeys, -1);
    ram_slot_mapidx_.assign((size_t)ram_slots_, -1);
    ram_prev_.assign((size_t)ram_slots_, -1);
    ram_next_.assign((size_t)ram_slots_, -1);
    ram_protected_.assign((size_t)ram_slots_, 0);
    ram_released_.clear();
    for (auto ev : ram_slot_ev_) if (ev) cudaEventDestroy(ev);
    ram_slot_ev_.assign((size_t)ram_slots_, nullptr);
    ram_head_ = ram_tail_ = -1;
    ram_free_layers_.clear();
    ram_free_total_ = 0;
    if (ram_slots_ <= 0) return;
    if (packed_experts_) {
        const int L = W_.cfg.num_hidden_layers;
        ram_free_layers_.resize((size_t)L);
        for (int l = 0; l < L; ++l) {
            const int off = ram_layer_off_[(size_t)l];
            const int cnt = ram_layer_slots_[(size_t)l];
            auto& fl = ram_free_layers_[(size_t)l];
            fl.reserve((size_t)cnt);
            for (int k = cnt - 1; k >= 0; --k) fl.push_back(off + k);
            ram_free_total_ += cnt;
        }
    } else {
        ram_free_layers_.resize(1);
        auto& fl = ram_free_layers_[0];
        fl.reserve((size_t)ram_slots_);
        for (int s = ram_slots_ - 1; s >= 0; --s) fl.push_back(s);
        ram_free_total_ = ram_slots_;
        if (ram_slot_layer_.size() < (size_t)ram_slots_)
            ram_slot_layer_.assign((size_t)ram_slots_, 0);
    }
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
    int quota = remaining_slots > 0 ? remaining_slots / rem_layers : 0;
    if (packed_experts_) {
        // Keep a few free slots in both tiers for asynchronous tier moves: RAM takes only
        // E - vram_slots + 4 keys of this layer, leaving VRAM with spare slots.
        const int n_experts = W_.cfg.num_experts;
        int cap = std::min(n_experts, std::max(0, n_experts - exp_layer_slots_[(size_t)layer] + 4));
        cap = std::min(cap, ram_layer_slots_[(size_t)layer]);
        quota = std::min(quota, cap);
    }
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
    const size_t rec = expert_rec_bytes(layer);
    const size_t base_key = (size_t)layer * (size_t)E;
    const uint8_t* base_buf = reinterpret_cast<const uint8_t*>(exp_prefetch_ready_buf_);
    for (int e = 0; e < E; ++e) {
        const size_t key = base_key + (size_t)e;
        if (key >= prefill_admit_.size() || !prefill_admit_[key]) continue;
        if (ram_map_[key] >= 0) continue;
        if (!ram_layer_has_free(layer)) continue;
        const int rslot = ram_take_free(layer);
        if (rslot < 0) continue;
        ram_slot_mapidx_[(size_t)rslot] = (int)key;
        ram_map_[key] = rslot;
        ram_protected_[(size_t)rslot] = 0;
        lru_push_front(rslot, ram_prev_, ram_next_, ram_head_, ram_tail_);
        std::memcpy(ram_slot_ptr(rslot), base_buf + (size_t)e * (size_t)exp_record_size_, rec);
    }
}

// Rebuild both expert tiers from the just-finished prompt's routing counts. Used when the
// combined tiers cannot hold every layer's experts: a cache pre-warmed on unrelated calibration
// tokens would otherwise force every decode token to page in cold experts. Counts rank hot
// experts per layer; the top slices go to VRAM (fastest tier) and the next slice to pinned RAM.
void GpuModel::refresh_prefix_expert_cache() {
    const int L = W_.cfg.num_hidden_layers;
    const int E = W_.cfg.num_experts;
    if (W_.source.format != ModelSource::Format::Gguf || L <= 0 || E <= 0 ||
        prefill_counts_.size() < (size_t)L * (size_t)E || exp_stage_buf_ == nullptr ||
        !exp_stage_pinned_ || exp_slots_ <= 0) {
        return;
    }
    init_expert_cache_meta();
    init_ram_cache_meta();
    for (int key = 0; key < L * E; ++key) {
        exp_freq_[(size_t)key] = prefill_counts_[(size_t)key];
        if ((int)ram_freq_.size() > key) ram_freq_[(size_t)key] = prefill_counts_[(size_t)key];
    }
    if (packed_experts_) {
        for (int l = 0; l < L; ++l) {
            const int nv_cap = exp_layer_slots_[(size_t)l];
            const int nr_cap = ram_slots_ > 0 && ram_pinned_
                ? (l < (int)ram_layer_slots_.size() ? ram_layer_slots_[(size_t)l] : 0) : 0;
            const uint32_t* counts = prefill_counts_.data() + (size_t)l * (size_t)E;
            std::vector<int> ord((size_t)E);
            for (int e = 0; e < E; ++e) ord[(size_t)e] = e;
            std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                if (counts[a] != counts[b]) return counts[a] > counts[b];
                return a < b;
            });
            std::vector<int8_t> dest((size_t)E, -1);
            int nv = std::min(nv_cap, E);
            int nr = std::min(nr_cap, E - nv);
            for (int i = 0; i < nv; ++i) dest[(size_t)ord[(size_t)i]] = 0;
            for (int i = nv; i < nv + nr; ++i) dest[(size_t)ord[(size_t)i]] = 1;
            // Read selected experts in ascending expert order so each tensor stream is sequential.
            std::vector<int> sel;
            sel.reserve((size_t)(nv + nr));
            for (int e = 0; e < E; ++e)
                if (dest[(size_t)e] >= 0) sel.push_back(e);
            const size_t rec = expert_rec_bytes(l);
            const int stage_cap = kExpStageSlots;
            for (size_t mi = 0; mi < sel.size(); mi += (size_t)stage_cap) {
                const int n = (int)std::min<size_t>((size_t)stage_cap, sel.size() - mi);
                prefetch_experts_host_decode(l, sel.data() + mi, n);
                for (int j = 0; j < n; ++j) {
                    const int e = sel[mi + (size_t)j];
                    const int key = l * E + e;
                    const uint8_t* src = exp_stage_buf_ + (size_t)j * (size_t)exp_record_size_;
                    if (dest[(size_t)e] == 0) {
                        const int slot = exp_take_free(l);
                        if (slot < 0) break;
                        exp_slot_mapidx_[(size_t)slot] = key;
                        exp_map_[(size_t)key] = slot;
                        lru_push_front(slot, exp_prev_, exp_next_, exp_head_, exp_tail_);
                        exp_loaded_++;
                        cuda_ok(cudaMemcpyAsync(exp_slot_ptr(slot), src, rec,
                                                cudaMemcpyHostToDevice, aux_stream_),
                                "refresh vram expert h2d");
                    } else if (dest[(size_t)e] == 1) {
                        const int rslot = ram_take_free(l);
                        if (rslot < 0) break;
                        ram_slot_mapidx_[(size_t)rslot] = key;
                        ram_map_[(size_t)key] = rslot;
                        ram_protected_[(size_t)rslot] = 0;
                        lru_push_front(rslot, ram_prev_, ram_next_, ram_head_, ram_tail_);
                        std::memcpy(ram_slot_ptr(rslot), src, rec);
                    }
                }
                cuda_ok(cudaStreamSynchronize(aux_stream_), "refresh batch sync");
            }
        }
    }
    for (int i = 0; i < kExpStageSlots; ++i) exp_stage_meta_[i] = {-1, -1};
    exp_stage_count_ = 0;
    sync_expert_copies();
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
        drop_duplicate_ram_copy(midx);
        lru_touch(eslot, exp_prev_, exp_next_, exp_head_, exp_tail_);
        return exp_slot_ptr(eslot);
    }
    exp_misses_++;
    if (in_prefill_ || ram_slots_ <= 0 || !ram_pinned_ || midx < 0 ||
        midx >= (int)ram_map_.size()) {
        return expert_slot_base(layer, expert);
    }
    auto tl0 = std::chrono::steady_clock::now();
    int slot = -1;
    int victim_key = -1;
    slot = exp_take_free(layer);
    if (slot >= 0) {
        exp_loaded_++;
    } else {
        slot = lfu_evict_slot(exp_prev_, exp_next_, exp_head_, exp_tail_, exp_slot_mapidx_,
                              exp_freq_, layer, E);
        if (slot < 0) return nullptr;
        victim_key = exp_slot_mapidx_[(size_t)slot];
        if (victim_key >= 0) exp_map_[(size_t)victim_key] = -1;
    }
    exp_slot_mapidx_[(size_t)slot] = midx;
    exp_map_[(size_t)midx] = slot;
    lru_push_front(slot, exp_prev_, exp_next_, exp_head_, exp_tail_);
    const size_t rec = expert_rec_bytes(layer);
    uint8_t* base = exp_slot_ptr(slot);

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
                src = exp_stage_buf_ + (size_t)i * (size_t)exp_record_size_;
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
            pin_ptr = pin_ring_ + (size_t)pin_ps * (size_t)exp_record_size_;
            load_expert_record(pin_ptr, layer, expert, using_odirect());
            src = pin_ptr;
        }
    }

    // Evicted victim: queue D2H into a spare RAM slot before overwriting the VRAM slot.
    if (victim_key >= 0) {
        const int v_rslot = (victim_key < (int)ram_map_.size()) ? ram_map_[(size_t)victim_key] : -1;
        if (v_rslot < 0) {
            const int vlayer = victim_key / E;
            const size_t vrec = expert_rec_bytes(vlayer);
            int wslot = ram_alloc_free_released(vlayer);
            if (wslot < 0) {
                int cand = ram_find_victim(vlayer);
                if (cand >= 0 && (cand == k_rslot || ram_protected_[(size_t)cand])) {
                    cand = -1;
                    if (packed_experts_) {
                        uint32_t best_f = UINT32_MAX;
                        for (int cs = 0; cs < ram_slots_; ++cs) {
                            if (cs == k_rslot || ram_protected_[(size_t)cs] ||
                                ram_slot_layer_[(size_t)cs] != vlayer) continue;
                            const int ck = ram_slot_mapidx_[(size_t)cs];
                            if (ck < 0) continue;
                            const uint32_t f = ram_freq_[(size_t)ck];
                            if (cand < 0 || f < best_f) { cand = cs; best_f = f; }
                        }
                    } else {
                        int cur = ram_tail_;
                        for (int n = 0; n < 128 && cur >= 0; ++n) {
                            if (cur != k_rslot && !ram_protected_[(size_t)cur] &&
                                ram_slot_mapidx_[(size_t)cur] >= 0) {
                                cand = cur;
                                break;
                            }
                            cur = ram_prev_[(size_t)cur];
                        }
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
                ram_protected_[(size_t)wslot] = 2;
                zc_pin_slots_.push_back(wslot);
                cuda_ok(cudaMemcpyAsync(ram_slot_ptr(wslot), base, vrec,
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
int GpuModel::ram_find_victim(int layer) const {
    if (ram_tail_ < 0) return -1;
    const bool fc = forecaster_.ready();
    if (packed_experts_ && layer >= 0) {
        // Packed tiers have a dedicated slot pool per layer; scan that pool directly instead of
        // sampling the global LRU tail, which may miss the layer entirely at many layers/contexts.
        // Collect the minimum predicted future-use expert (duplicates in VRAM are dropped first).
        const int s0 = (layer < (int)ram_layer_off_.size() - 1) ? ram_layer_off_[(size_t)layer] : 0;
        const int s1 = (layer < (int)ram_layer_off_.size() - 1) ? ram_layer_off_[(size_t)layer + 1]
                                                                : ram_slots_;
        int best_dup = -1, best = -1;
        float best_dup_s = 1e30f, best_s = 1e30f;
        uint32_t best_dup_f = UINT32_MAX, best_f = UINT32_MAX;
        for (int s = s0; s < s1; ++s) {
            if (ram_protected_[(size_t)s]) continue;
            const int k = ram_slot_mapidx_[(size_t)s];
            if (k < 0) continue;
            const bool dup = exp_map_[(size_t)k] >= 0;
            if (dup) {
                if (!fc) {
                    const uint32_t f = ram_freq_[(size_t)k];
                    if (best_dup < 0 || f < best_dup_f ||
                        (f == best_dup_f && s < best_dup)) {
                        best_dup = s;
                        best_dup_f = f;
                    }
                } else {
                    const float sc = forecaster_.score(k);
                    if (best_dup < 0 || sc < best_dup_s ||
                        (sc == best_dup_s && s < best_dup)) {
                        best_dup = s;
                        best_dup_s = sc;
                    }
                }
            }
            if (!fc) {
                const uint32_t f = ram_freq_[(size_t)k];
                if (best < 0 || f < best_f || (f == best_f && s < best)) {
                    best = s;
                    best_f = f;
                }
            } else {
                const float sc = forecaster_.score(k);
                if (best < 0 || sc < best_s || (sc == best_s && s < best)) {
                    best = s;
                    best_s = sc;
                }
            }
        }
        return best_dup >= 0 ? best_dup : best;
    }
    int best_dup = -1;
    uint32_t best_dup_f = UINT32_MAX;
    for (int s = 0; s < ram_slots_; ++s) {
        if (ram_protected_[(size_t)s]) continue;
        const int k = ram_slot_mapidx_[(size_t)s];
        if (k < 0) continue;
        if (exp_map_[(size_t)k] < 0) continue;
        const uint32_t f = ram_freq_[(size_t)k];
        if (best_dup < 0 || f < best_dup_f || (f == best_dup_f && s < best_dup)) {
            best_dup = s;
            best_dup_f = f;
        }
    }
    if (best_dup >= 0) return best_dup;
    if (fc) {
        float best_s = 1e30f;
        int best = -1;
        for (int s = 0; s < ram_slots_; ++s) {
            if (ram_protected_[(size_t)s]) continue;
            const int k = ram_slot_mapidx_[(size_t)s];
            if (k < 0) continue;
            const float sc = forecaster_.score(k);
            if (best < 0 || sc < best_s || (sc == best_s && s < best)) { best = s; best_s = sc; }
        }
        if (best >= 0) return best;
    }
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
    if (best >= 0) return best;
    return ram_tail_;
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
        ram_slots_ <= 0 || !ram_pinned_ || !aux_stream_) {
        return;
    }
    const float* sc = forecaster_.scores_ptr();
    if (!sc) return;
    const int nkeys = W_.cfg.num_hidden_layers * W_.cfg.num_experts;
    const int E = W_.cfg.num_experts;
    const int L = W_.cfg.num_hidden_layers;
    const int per_layer = packed_experts_ ? 0 : fc_swap_budget_;
    int swapped = 0;
    const int nlayers = packed_experts_ ? L : 1;
    std::vector<std::pair<float, int>> cands, victs;
    for (int li = 0; li < nlayers && swapped < fc_swap_budget_; ++li) {
        cands.clear();
        victs.clear();
        for (int s = 0; s < ram_slots_; ++s) {
            if (ram_protected_[(size_t)s]) continue;
            if (packed_experts_ && ram_slot_layer_[(size_t)s] != li) continue;
            const int k = ram_slot_mapidx_[(size_t)s];
            if (k >= 0 && k < nkeys && exp_map_[(size_t)k] < 0) cands.push_back({sc[k], k});
        }
        for (int s = 0; s < exp_slots_; ++s) {
            if (packed_experts_ && exp_slot_layer_[(size_t)s] != li) continue;
            const int k = exp_slot_mapidx_[(size_t)s];
            if (k >= 0 && k < nkeys) victs.push_back({sc[k], k});
        }
        const int lim = std::min({fc_swap_budget_ - swapped, (int)cands.size(), (int)victs.size()});
        if (lim <= 0) continue;
        std::partial_sort(cands.begin(), cands.begin() + lim, cands.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        std::partial_sort(victs.begin(), victs.begin() + lim, victs.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
        for (int i = 0; i < lim && swapped < fc_swap_budget_; ++i) {
            if (cands[(size_t)i].first - victs[(size_t)i].first <= fc_swap_theta_) break;
            const int ck = cands[(size_t)i].second;
            const int vk = victs[(size_t)i].second;
            const int c_layer = ck / E;
            const int v_layer = vk / E;
            if (c_layer != v_layer) continue;
            const int k_rslot = ram_map_[(size_t)ck];
            const int v_slot = exp_map_[(size_t)vk];
            if (k_rslot < 0 || v_slot < 0 || ram_protected_[(size_t)k_rslot]) continue;
            int wslot = ram_alloc_free_released(c_layer);
            if (wslot >= 0 && (wslot == k_rslot || ram_protected_[(size_t)wslot])) {
                ram_push_free(wslot);
                wslot = -1;
            }
            if (wslot < 0) {
                int cand = ram_find_victim(c_layer);
                if (cand < 0 || cand == k_rslot || ram_protected_[(size_t)cand]) continue;
                wslot = cand;
                const int oldk = ram_slot_mapidx_[(size_t)wslot];
                if (oldk >= 0) ram_map_[(size_t)oldk] = -1;
                ram_slot_mapidx_[(size_t)wslot] = -1;
                lru_unlink(wslot, ram_prev_, ram_next_, ram_head_, ram_tail_);
            }
            const size_t rec = expert_rec_bytes(c_layer);
            uint8_t* vbase = exp_slot_ptr(v_slot);
            ram_slot_mapidx_[(size_t)wslot] = vk;
            ram_map_[(size_t)vk] = wslot;
            lru_push_front(wslot, ram_prev_, ram_next_, ram_head_, ram_tail_);
            ram_protected_[(size_t)wslot] |= 4u;
            fc_pin_slots_.push_back(wslot);
            cuda_ok(cudaMemcpyAsync(ram_slot_ptr(wslot), vbase, rec, cudaMemcpyDeviceToHost,
                                    aux_stream_), "fc swap d2h");
            exp_map_[(size_t)vk] = -1;
            exp_slot_mapidx_[(size_t)v_slot] = ck;
            exp_map_[(size_t)ck] = v_slot;
            lru_touch(v_slot, exp_prev_, exp_next_, exp_head_, exp_tail_);
            const uint8_t* csrc = ram_slot_ptr(k_rslot);
            cuda_ok(cudaMemcpyAsync(vbase, csrc, rec, cudaMemcpyHostToDevice, aux_stream_),
                    "fc swap h2d");
            ram_release_after_copy(k_rslot, ck);
            swapped++;
        }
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
        drop_duplicate_ram_copy(midx);
        lru_touch(slot, exp_prev_, exp_next_, exp_head_, exp_tail_);
        return exp_slot_ptr(slot);
    }
    exp_misses_++;
    if (ram_slots_ <= 0 || !ram_pinned_ || midx < 0 || midx >= (int)ram_map_.size())
        return expert_slot_base(layer, expert);
    const size_t rec = expert_rec_bytes(layer);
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
    rslot = ram_alloc_free_released(layer);
    if (rslot < 0) {
        for (int ri = (int)ram_released_.size() - 1; ri >= 0 && rslot < 0; --ri) {
            const int cand = ram_released_[(size_t)ri];
            if (packed_experts_ && ram_slot_layer_[(size_t)cand] != layer) continue;
            cudaEvent_t ev = ram_slot_ev_[(size_t)cand];
            if (ev) { cuda_ok(cudaEventSynchronize(ev), "wait ram release event"); }
            ram_released_.erase(ram_released_.begin() + ri);
            rslot = cand;
        }
    }
    if (rslot < 0) {
        rslot = ram_find_victim(layer);
        if (rslot < 0 || rslot >= ram_slots_)
            throw std::runtime_error("ram cache eviction failed (no eligible slot)");
        lru_unlink(rslot, ram_prev_, ram_next_, ram_head_, ram_tail_);
        const int old = ram_slot_mapidx_[(size_t)rslot];
        if (old >= 0) ram_map_[(size_t)old] = -1;
    }
    ram_protected_[(size_t)rslot] = 0;
    ram_slot_mapidx_[(size_t)rslot] = midx;
    ram_map_[(size_t)midx] = rslot;
    if (want_pin) {
        ram_protected_[(size_t)rslot] = 1;
    } else {
        lru_push_front(rslot, ram_prev_, ram_next_, ram_head_, ram_tail_);
    }
    uint8_t* rbuf = ram_slot_ptr(rslot);
    load_expert_record(rbuf, layer, expert, using_odirect());
    if (!using_odirect() && !keep_decode_page_cache())
        fadvise_expert_drop(W_.source, layer, expert);
    if (!(ram_protected_[(size_t)rslot] & 2)) {
        ram_protected_[(size_t)rslot] |= 2;
        zc_pin_slots_.push_back(rslot);
    }
    exp_load_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
    return rbuf;
}

float GpuModel::peek_ram_victim_score(int layer) const {
    if (!forecaster_.ready() || !packed_experts_ || layer < 0 ||
        layer + 1 >= (int)ram_layer_off_.size())
        return -1e30f;
    const int s0 = ram_layer_off_[(size_t)layer];
    const int s1 = ram_layer_off_[(size_t)layer + 1];
    float best = 1e30f;
    for (int s = s0; s < s1; ++s) {
        if (ram_protected_[(size_t)s]) continue;
        const int k = ram_slot_mapidx_[(size_t)s];
        if (k < 0) continue;
        const float sc = forecaster_.score(k);
        if (sc < best) best = sc;
    }
    return best < 1e29f ? best : 1e30f;
}

uint8_t* GpuModel::stage_ram_expert_vram(int layer, int expert) {
    if (!decode_stage_dev_ || !aux_stream_ || decode_stage_slot_ >= kDecodeStageSlots) return nullptr;
    const int E = W_.cfg.num_experts;
    const int midx = layer * E + expert;
    if (midx < 0 || midx >= (int)ram_map_.size()) return nullptr;
    const int rslot = ram_map_[(size_t)midx];
    if (rslot < 0) return nullptr;
    const size_t rec = expert_rec_bytes(layer);
    uint8_t* dst = decode_stage_dev_ +
                   (size_t)decode_stage_slot_++ * (size_t)exp_record_size_;
    cuda_ok(cudaMemcpyAsync(dst, ram_slot_ptr(rslot), rec, cudaMemcpyHostToDevice, aux_stream_),
            "decode RAM expert stage H2D");
    expert_copies_pending_ = true;
    return dst;
}

void GpuModel::staged_expert_used(int layer, int expert) {
    const int E = W_.cfg.num_experts;
    const int midx = layer * E + expert;
    tick_freq();
    auto bump = [&](std::vector<uint32_t>& f) {
        const uint32_t old = f[(size_t)midx];
        if (old < UINT32_MAX - 8u) f[(size_t)midx] = old + 8u; else f[(size_t)midx] = UINT32_MAX;
    };
    bump(exp_freq_);
    if ((int)ram_freq_.size() > midx) bump(ram_freq_);
    exp_misses_++;
    ram_misses_++;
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
        drop_duplicate_ram_copy(midx);
        lru_touch(slot, exp_prev_, exp_next_, exp_head_, exp_tail_);
        return exp_slot_ptr(slot);
    }
    exp_misses_++;
    slot = exp_take_free(layer);
    if (slot >= 0) {
        exp_loaded_++;
    } else {
        slot = lfu_evict_slot(exp_prev_, exp_next_, exp_head_, exp_tail_, exp_slot_mapidx_,
                              exp_freq_, layer, E);
        if (slot < 0) return nullptr;
        const int old = exp_slot_mapidx_[(size_t)slot];
        if (old >= 0) exp_map_[(size_t)old] = -1;
    }
    exp_slot_mapidx_[(size_t)slot] = midx;
    exp_map_[(size_t)midx] = slot;
    lru_push_front(slot, exp_prev_, exp_next_, exp_head_, exp_tail_);

    auto tl0 = std::chrono::steady_clock::now();
    const size_t rec = expert_rec_bytes(layer);
    uint8_t* base = exp_slot_ptr(slot);
    const bool use_direct = using_odirect();
    const uint8_t* src = nullptr;
    int ram_hit_rslot = -1;
    const bool want_ram = !in_prefill_ ||
                          (prefill_ram_fill_ && midx < (int)prefill_admit_.size() &&
                           prefill_admit_[(size_t)midx] != 0);
    if (ram_slots_ > 0 && midx >= 0 && midx < (int)ram_map_.size()) {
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
            rslot = ram_alloc_free_released(layer);
            if (rslot < 0) {
                for (int ri = (int)ram_released_.size() - 1; ri >= 0 && rslot < 0; --ri) {
                    const int cand = ram_released_[(size_t)ri];
                    if (packed_experts_ && ram_slot_layer_[(size_t)cand] != layer) continue;
                    cudaEvent_t ev = ram_slot_ev_[(size_t)cand];
                    if (ev) cuda_ok(cudaEventSynchronize(ev), "wait ram release event");
                    ram_released_.erase(ram_released_.begin() + ri);
                    rslot = cand;
                }
            }
            bool bypass = false;
            if (rslot < 0) {
                const int best = ram_find_victim(layer);
                const int best_key = (best >= 0) ? ram_slot_mapidx_[(size_t)best] : -1;
                const bool best_dup = (best_key >= 0 && exp_map_[(size_t)best_key] >= 0);
                const uint32_t best_f = (best_key >= 0) ? ram_freq_[(size_t)best_key] : UINT32_MAX;
                constexpr bool no_bypass = false;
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
                    fadvise_expert_drop(W_.source, layer, expert);
                }
            }
        } else {
            ram_misses_++;
        }
    }
    bool prefetch_src = false;
    if (!src && exp_prefetch_ready_buf_ && exp_prefetch_ready_layer_ == layer) {
        src = exp_prefetch_ready_buf_ + (size_t)expert * (size_t)exp_record_size_;
        prefetch_src = true;
    }
    const bool release_promoted = ram_exclusive_mode() && ram_hit_rslot >= 0 &&
                                  !ram_protected_[(size_t)ram_hit_rslot] && !in_prefill_;
    if (src && (ram_pinned_ || (prefetch_src && exp_prefetch_pinned_))) {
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
        uint8_t* pin = pin_ring_ + (size_t)ps * (size_t)exp_record_size_;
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
        fadvise_expert_drop(W_.source, key / E, key % E);
    }
}

void GpuModel::fill_expert_cache_missing() {
    const int L = W_.cfg.num_hidden_layers;
    const int E = W_.cfg.num_experts;
    if (W_.source.format != ModelSource::Format::Gguf || L <= 0 || E <= 0) return;
    sync_expert_copies();
    // Reclaim completed release slots before sizing capacity.
    for (int ri = (int)ram_released_.size() - 1; ri >= 0; --ri) {
        const int cand = ram_released_[(size_t)ri];
        cudaEvent_t ev = ram_slot_ev_[(size_t)cand];
        bool ready = (ev == nullptr) || (cudaEventQuery(ev) == cudaSuccess);
        if (!ready) (void)cudaGetLastError();
        if (ready) {
            ram_released_.erase(ram_released_.begin() + ri);
            ram_push_free(cand);
        }
    }
    int filled = 0, missing = 0;
    std::vector<int32_t> chunk;
    for (int layer = 0; layer < L; ++layer) {
        chunk.clear();
        for (int e = 0; e < E; ++e) {
            const int key = layer * E + e;
            const bool have = key < (int)exp_map_.size() &&
                              (exp_map_[(size_t)key] >= 0 ||
                               (key < (int)ram_map_.size() && ram_map_[(size_t)key] >= 0));
            if (!have) chunk.push_back(e);
        }
        size_t mi = 0;
        while (mi < chunk.size()) {
            const int n = (int)std::min<size_t>((size_t)kExpStageSlots, chunk.size() - mi);
            prefetch_experts_host_decode(layer, chunk.data() + mi, n);
            for (int j = 0; j < n; ++j) {
                const int e = chunk[mi + (size_t)j];
                const int key = layer * E + e;
                if (exp_layer_has_free(layer)) {
                    (void)prefill_expert_ptr(layer, e, false);
                    filled++;
                } else if (ram_layer_has_free(layer)) {
                    (void)prefill_expert_ptr(layer, e, true);
                    filled++;
                } else if (exp_map_[(size_t)key] >= 0 || ram_map_[(size_t)key] >= 0) {
                    // already cached via concurrent path
                } else {
                    missing++;
                }
            }
            sync_expert_copies();
            mi += (size_t)n;
        }
    }
    exp_stage_count_ = 0;
    for (int i = 0; i < kExpStageSlots; ++i) exp_stage_meta_[i] = {-1, -1};
    log_info("expert cache fill: filled=%d remaining=%d (vram=%d/%d ram=%d/%d)", filled, missing,
             exp_loaded_, exp_slots_, ram_slots_ - ram_free_total_, ram_slots_);
}

void GpuModel::resize_expert_cache(int new_slots) {
    new_slots = std::max(1, new_slots);
    if (!packed_experts_) {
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
        exp_slot_layer_.assign((size_t)exp_slots_, 0);
        init_expert_cache_meta();
        return;
    }
    // Packed layout: recompute per-layer slot counts from the requested slot-budget bytes.
    const int L = W_.cfg.num_hidden_layers;
    const int E = W_.cfg.num_experts;
    const size_t budget = (size_t)new_slots * (size_t)exp_record_size_;
    std::vector<size_t> rec = layer_rec_;
    size_t total_bytes = 0;
    for (int l = 0; l < L; ++l) total_bytes += (size_t)E * rec[(size_t)l];
    std::vector<int> ns((size_t)L, E);
    size_t used = 0;
    if (budget < total_bytes) {
        const double frac = total_bytes ? (double)budget / (double)total_bytes : 0.0;
        for (int l = 0; l < L; ++l) {
            int sl = (int)(frac * (double)E);
            if (sl < 0) sl = 0;
            if (sl > E) sl = E;
            ns[(size_t)l] = sl;
            used += (size_t)sl * rec[(size_t)l];
        }
        bool progress = true;
        while (progress) {
            progress = false;
            int best = -1;
            size_t best_rec = SIZE_MAX;
            for (int l = 0; l < L; ++l) {
                if (ns[(size_t)l] >= E) continue;
                if (used + rec[(size_t)l] > budget) continue;
                if (rec[(size_t)l] < best_rec) { best = l; best_rec = rec[(size_t)l]; }
            }
            if (best >= 0) { ns[(size_t)best]++; used += rec[(size_t)best]; progress = true; }
        }
    }
    std::vector<int> loff((size_t)L + 1, 0);
    std::vector<size_t> boff((size_t)L + 1, 0);
    size_t bytes = 0;
    for (int l = 0; l < L; ++l) {
        loff[(size_t)l + 1] = loff[(size_t)l] + ns[(size_t)l];
        bytes = (bytes + 255ull) & ~255ull;
        boff[(size_t)l] = bytes;
        bytes += (size_t)ns[(size_t)l] * rec[(size_t)l];
    }
    bytes = (bytes + 255ull) & ~255ull;
    boff[(size_t)L] = bytes;
    size_t free_b = 0, total_b = 0;
    cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo expert resize");
    if (bytes > exp_cache_bytes_ && bytes - exp_cache_bytes_ + (64ull << 20) > free_b)
        throw std::runtime_error("expert cache resize: insufficient VRAM");
    cuda_ok(cudaStreamSynchronize(0), "expert cache resize sync");
    if (exp_cache_dev_) { cudaFree(exp_cache_dev_); exp_cache_dev_ = nullptr; }
    vram_bytes_ -= exp_cache_bytes_;
    if (bytes > 0) {
        cuda_ok(cudaMalloc(&exp_cache_dev_, bytes), "cudaMalloc expert cache resize");
        vram_bytes_ += bytes;
    }
    exp_cache_bytes_ = bytes;
    exp_layer_slots_ = ns;
    exp_layer_off_ = loff;
    exp_layer_byte_off_ = boff;
    exp_slot_layer_.assign((size_t)loff[(size_t)L], 0);
    for (int l = 0; l < L; ++l)
        for (int k = 0; k < ns[(size_t)l]; ++k)
            exp_slot_layer_[(size_t)loff[(size_t)l] + (size_t)k] = l;
    exp_slots_ = loff[(size_t)L];
    init_expert_cache_meta();
}

uint32_t GpuModel::peek_vram_victim_freq(int protect_layer) const {
    const int E = W_.cfg.num_experts;
    constexpr int kSample = 32;
    uint32_t bestf = UINT32_MAX;
    int best = -1;
    int cur = exp_tail_;
    int seen = 0;
    while (cur >= 0 && seen < kSample) {
        const int k = exp_slot_mapidx_[(size_t)cur];
        bool eligible;
        if (packed_experts_) {
            eligible = k >= 0 && E > 0 && protect_layer >= 0 && (k / E) == protect_layer &&
                       !is_protected_key(k);
        } else {
            eligible = !(k >= 0 && E > 0 && protect_layer >= 0 && k / E == protect_layer);
        }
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
        bool eligible;
        if (packed_experts_) {
            eligible = k >= 0 && E > 0 && protect_layer >= 0 && (k / E) == protect_layer &&
                       !is_protected_key(k);
        } else {
            eligible = !(k >= 0 && E > 0 && protect_layer >= 0 && k / E == protect_layer);
        }
        if (eligible) {
            const float s = (k >= 0) ? forecaster_.score(k) : -1e30f;
            if (!found || s < bests) { bests = s; found = true; }
        }
        cur = exp_prev_[(size_t)cur];
    }
    return found ? bests : 0.0f;
}

}  // namespace xxq
