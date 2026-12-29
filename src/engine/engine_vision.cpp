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
#include "../cuda/prefill_ops.hpp"
#include "../cuda/qsa_indexer.hpp"
#include "../cuda/ops.hpp"
#include "../model/ngram.hpp"
#include "../quant/exl3.hpp"
#include "../quant/fp16.hpp"

namespace xxq {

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
    const bool vision_cache_off = !opts_.vision;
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

}  // namespace xxq
