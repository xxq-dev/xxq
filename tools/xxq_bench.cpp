// Quick GPU engine benchmark: load time, decode step time (with/without head), expert hit stats.
// usage: xxq-bench <pack_dir> [--experts N] [--max-context N] [--steps N] [--no-logits]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../src/engine/gpu_model.hpp"

using namespace xxq;
static double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <pack_dir> [--experts N] [--max-context N] [--steps N] [--no-logits]\n", argv[0]); return 2; }
    std::string pack = argv[1];
    int experts = 512, max_ctx = 8192, steps = 16, ram_experts = 4096, warm = 1;
    bool compute_logits = true;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--experts" && i + 1 < argc) experts = std::atoi(argv[++i]);
        else if (a == "--max-context" && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) steps = std::atoi(argv[++i]);
        else if (a == "--ram-experts" && i + 1 < argc) ram_experts = std::atoi(argv[++i]);
        else if (a == "--warm" && i + 1 < argc) warm = std::atoi(argv[++i]);
        else if (a == "--no-logits") compute_logits = false;
    }
    try {
        auto t0 = now_s();
        ModelWeights W;
        W.open(pack);
        GpuModel g(W, experts, max_ctx, ram_experts);
        double load_s = now_s() - t0;
        std::printf("load wall=%.3fs vram=%.1f MiB slots=%d\n", load_s,
                    g.vram_bytes_used() / (1024.0 * 1024.0), g.expert_cache_slots());
        g.reset();
        GpuModelOptions o;
        o.compute_logits = compute_logits;
        o.trace = false;
        // warm tokens (fills selected experts / caches)
        auto w0 = now_s();
        int tok = 5;
        for (int w = 0; w < warm; ++w) g.forward(tok++, o);
        double warm_s = (now_s() - w0) / std::max(1, warm);
        g.reset_expert_stats();
        std::vector<double> times;
        for (int s = 0; s < steps; ++s) {
            auto a = now_s();
            auto r = g.forward(tok++, o);
            double d = now_s() - a;
            times.push_back(d);
            if (s == 0 && !r.logits.empty()) std::printf("logits[0]=%g\n", r.logits[0]);
        }
        std::sort(times.begin(), times.end());
        double sum = 0; for (double d : times) sum += d;
        std::printf("warm_step=%.4fs steps=%d mean=%.4fs median=%.4fs min=%.4fs max=%.4fs tok/s(med)=%.2f\n",
                    warm_s, steps, sum / steps, times[steps / 2], times.front(), times.back(),
                    steps / sum);
        std::printf("experts: vram_hits=%llu vram_misses=%llu hit_rate=%.3f ram_hits=%llu ram_misses=%llu ram_mib=%.0f\n",
                    (unsigned long long)g.expert_hits(), (unsigned long long)g.expert_misses(),
                    (double)g.expert_hits() / (double)(g.expert_hits() + g.expert_misses()),
                    (unsigned long long)g.ram_hits(), (unsigned long long)g.ram_misses(),
                    g.ram_cache_bytes() / (1024.0 * 1024.0));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
