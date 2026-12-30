// Single typed configuration surface for the xxq engine. All user-facing and internal
// runtime settings live here; components do not read environment variables directly.
#pragma once
#include <cfloat>
#include <cstdint>
#include <string>

namespace xxq {

struct EngineOptions {
    // Server / model lifecycle
    int64_t max_context = 200000;
    int expert_slots = 0;          // <= 0: auto-size from free VRAM
    int ram_expert_slots = 0;      // <= 0: auto-size from available RAM
    bool ram_cache_enabled = true; // false forces the RAM expert tier off
    int gpu_kv_tokens = -1;        // < 0: auto; 0: disable device KV mirror
    bool kv_fp16 = false;          // default INT8 KV (opt-in FP16 for exact parity reference)
    int mtp_width = 0;             // greedy MTP speculative draft width; 0 = disabled
    std::string dflash2_path;      // DFlash2 drafter dir/model.safetensors (replaces MTP)
    int dflash2_draft_w = 0;       // 0 = drafter default
    bool vision = true;
    int64_t vision_max_pixels = 4194304;
    std::string vision_path;       // optional external mmproj GGUF (GGUF main models)
    std::string forecaster_path;

    // Diagnostics (explicit CLI options, never hidden environment switches)
    std::string trace_path;        // XXQTRC1 route/hidden trace output path
    bool trace_prefill = false;
    bool profile = false;
    bool mtp_probe = false;        // dev/test hook: run MTP head probe every forward

    // Forecaster policy: only placement/caching decisions, never model math.
    bool fc_admit = true;
    float fc_admit_margin = 0.05f;
    int fc_swap_budget = 24;
    float fc_swap_theta = 0.015f;
    float fc_r1 = 1.0f, fc_r2 = 0.25f, fc_r3 = 0.05f, fc_r4 = 0.0f;
};

}  // namespace xxq
