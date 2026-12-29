// Greedy speculative MTP correctness test (+ dev timing diagnostic; NOT for release benchmarks).
// usage: xxq-test-mtp-spec <model_dir> <ids_file> <n_gen> <draft_w> <max_ctx> [experts] [ram_experts]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "../src/engine/gpu_model.hpp"
using namespace xxq;

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static int argmax(const std::vector<float>& v) {
    int bi = 0;
    float bv = v[0];
    for (size_t i = 1; i < v.size(); ++i)
        if (v[i] > bv) { bv = v[i]; bi = (int)i; }
    return bi;
}
static long long io_bytes(const char* key) {
    std::ifstream f("/proc/self/io");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind(key, 0) == 0) {
            size_t p = line.find(':');
            return p == std::string::npos ? -1 : std::atoll(line.c_str() + p + 1);
        }
    }
    return -1;
}
static double top2_margin(const std::vector<float>& v) {
    float b1 = -1e30f, b2 = -1e30f;
    for (float x : v) {
        if (x > b1) { b2 = b1; b1 = x; }
        else if (x > b2) { b2 = x; }
    }
    return (double)b1 - (double)b2;
}
static double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
static double tail_median(const std::vector<double>& v) {
    if (v.size() < 8) return median(v);
    return median(std::vector<double>(v.begin() + v.size() / 2, v.end()));
}
struct Res {
    std::vector<int64_t> toks;
    std::vector<double> margins;
    std::vector<double> emit_ms;
    double prefill_s = 0, decode_s = 0;
    int rounds = 0, drafted = 0, accepted = 0;
    double draft_ms = 0, verify_ms = 0, repair_ms = 0;
    double load_s = 0;
    long long read_bytes = 0, rchar = 0;
    unsigned long long exp_hits = 0, exp_misses = 0, ram_hits = 0, ram_misses = 0;
};

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr,
                     "usage: %s <model_dir> <ids_file> <n_gen> <draft_w> <max_ctx> [experts] [ram_experts]\n",
                     argv[0]);
        return 2;
    }
    std::string model_dir = argv[1], ids_path = argv[2];
    int ngen = std::atoi(argv[3]), draft_w = std::atoi(argv[4]);
    int64_t maxctx = std::atoll(argv[5]);
    int experts = argc > 6 ? std::atoi(argv[6]) : 0;
    int ram = argc > 7 ? std::atoi(argv[7]) : 1024;
    int mode = argc > 8 ? std::atoi(argv[8]) : 0;  // 0=both, 1=baseline only, 2=spec only
    bool quiet_tokens = false, print_margin = false;
    for (int i = 6; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--quiet-tokens") quiet_tokens = true;
        else if (a == "--print-margin") print_margin = true;
    }
    std::vector<int64_t> prompt;
    {
        std::ifstream f(ids_path);
        std::string s;
        std::getline(f, s);
        std::stringstream ss(s);
        std::string tok;
        while (std::getline(ss, tok, ','))
            if (!tok.empty()) prompt.push_back(std::atoll(tok.c_str()));
    }
    if (prompt.empty()) { std::fprintf(stderr, "empty prompt\n"); return 2; }
    try {
        ModelWeights Wm;
        Wm.open(model_dir);
        // Baseline target decode (no MTP).
        EngineOptions bopts;
        bopts.expert_slots = experts; bopts.max_context = maxctx; bopts.ram_expert_slots = ram;
        Res base;
        if (mode != 2) {
            GpuModel g(Wm, bopts);
            g.reset();
            double t0 = now_s();
            std::vector<int64_t> bulk(prompt.begin(), prompt.end() - 1);
            if (!bulk.empty()) g.forward_prefill(bulk);
            GpuModelOptions o;
            o.compute_logits = true;
            o.trace = false;
            auto r = g.forward(prompt.back(), o);
            int tok = argmax(r.logits);
            if (print_margin) base.margins.push_back(top2_margin(r.logits));
            base.prefill_s = now_s() - t0;
            base.toks.push_back(tok);
            g.reset_expert_stats();
            long long rb0 = io_bytes("read_bytes"), rc0 = io_bytes("rchar");
            cudaDeviceSynchronize();
            double t1 = now_s();
            double prev_t = t1;
            for (int i = 1; i < ngen; ++i) {
                auto rr = g.forward(tok, o);
                int prev_tok = tok;
                int ntok = argmax(rr.logits);
                (void)prev_tok;
                tok = ntok;
                if (print_margin)
                    base.margins.push_back(top2_margin(rr.logits));
                base.toks.push_back(tok);
                double tn = now_s();
                base.emit_ms.push_back((tn - prev_t) * 1e3);
                prev_t = tn;
            }
            base.decode_s = now_s() - t1;
            cudaDeviceSynchronize();
            base.read_bytes = io_bytes("read_bytes") - rb0;
            base.rchar = io_bytes("rchar") - rc0;
            base.exp_hits = g.expert_hits();
            base.exp_misses = g.expert_misses();
            base.ram_hits = g.ram_hits();
            base.ram_misses = g.ram_misses();
            base.load_s = g.expert_load_seconds();
            const double hit_pct = (base.exp_hits + base.exp_misses)
                ? 100.0 * (double)base.exp_hits / (double)(base.exp_hits + base.exp_misses) : 0.0;
            std::printf("base_stats: exp_hits=%llu exp_misses=%llu hit_pct=%.1f ram_hits=%llu ram_misses=%llu "
                        "load_s=%.3f slots=%d read_MiB=%.1f rchar_MiB=%.1f\n",
                        base.exp_hits, base.exp_misses, hit_pct, base.ram_hits, base.ram_misses,
                        base.load_s, g.expert_cache_slots(), base.read_bytes / 1048576.0,
                        base.rchar / 1048576.0);
        }
        cudaDeviceSynchronize();
        cudaGetLastError();
        // Speculative run with MTP.
        EngineOptions sopts = bopts;
        sopts.mtp_width = 1;
        Res spec;
        if (mode != 1) {
            GpuModel g(Wm, sopts);
            g.reset();
            double t0 = now_s();
            std::vector<int64_t> bulk(prompt.begin(), prompt.end() - 1);
            if (!bulk.empty()) g.forward_prefill(bulk);
            GpuModelOptions o;
            o.compute_logits = true;
            o.trace = false;
            auto r = g.forward(prompt.back(), o);
            int tok = argmax(r.logits);
            spec.prefill_s = now_s() - t0;
            spec.toks.push_back(tok);
            g.reset_expert_stats();
            long long rb0 = io_bytes("read_bytes"), rc0 = io_bytes("rchar");
            cudaDeviceSynchronize();
            double t1 = now_s();
            double prev_t = t1;
            if (mode == 4) {
                // MTP enabled but ordinary token-by-token decode (measures MTP state-update overhead).
                for (int i = 1; i < ngen; ++i) {
                    auto rr = g.forward(tok, o);
                    tok = argmax(rr.logits);
                    spec.toks.push_back(tok);
                    double tn = now_s();
                    spec.emit_ms.push_back((tn - prev_t) * 1e3);
                    prev_t = tn;
                }
            }
            while (mode != 4 && (int)spec.toks.size() < ngen) {
                auto rd = g.forward_spec_greedy_round(tok, draft_w);
                spec.rounds++;
                spec.drafted += rd.drafted;
                spec.accepted += rd.accepted;
                spec.draft_ms += rd.draft_ms;
                spec.verify_ms += rd.verify_ms;
                spec.repair_ms += rd.repair_ms;
                double tn = now_s();
                for (int64_t t : rd.tokens) {
                    if ((int)spec.toks.size() < ngen) {
                        spec.toks.push_back(t);
                        spec.emit_ms.push_back((tn - prev_t) * 1e3);
                        prev_t = tn;
                    }
                }
                tok = rd.tokens.empty() ? 0 : (int)rd.tokens.back();
            }
            spec.decode_s = now_s() - t1;
            cudaDeviceSynchronize();
            spec.read_bytes = io_bytes("read_bytes") - rb0;
            spec.rchar = io_bytes("rchar") - rc0;
            spec.exp_hits = g.expert_hits();
            spec.exp_misses = g.expert_misses();
            spec.ram_hits = g.ram_hits();
            spec.ram_misses = g.ram_misses();
            spec.load_s = g.expert_load_seconds();
            std::printf("mtp_spec_enabled=%d cache_len=%lld mtp_len=%lld\n",
                        g.mtp_spec_enabled() ? 1 : 0, (long long)g.cache_len(),
                        (long long)g.mtp_length());
            const double hit_pct = (spec.exp_hits + spec.exp_misses)
                ? 100.0 * (double)spec.exp_hits / (double)(spec.exp_hits + spec.exp_misses) : 0.0;
            std::printf("spec_stats: exp_hits=%llu exp_misses=%llu hit_pct=%.1f ram_hits=%llu ram_misses=%llu "
                        "load_s=%.3f slots=%d read_MiB=%.1f rchar_MiB=%.1f\n",
                        spec.exp_hits, spec.exp_misses, hit_pct, spec.ram_hits, spec.ram_misses,
                        spec.load_s, g.expert_cache_slots(), spec.read_bytes / 1048576.0,
                        spec.rchar / 1048576.0);
        }
        bool same = (mode == 0 || mode == 4) ? (base.toks.size() == spec.toks.size()) : true;
        int first_diff = -1;
        if (mode == 0 || mode == 4) {
            for (size_t i = 0; i < std::min(base.toks.size(), spec.toks.size()); ++i)
                if (base.toks[i] != spec.toks[i]) { same = false; first_diff = (int)i; break; }
        }
        std::printf("[dev check only - not a release benchmark; use benchmark/run_release.py]\n");
        std::printf("tokens_same=%d first_diff=%d ngen=%d\n", same ? 1 : 0, first_diff, ngen);
        if (!same) {
            int lo = std::max(0, first_diff - 3);
            int hi = std::min((int)base.toks.size(), first_diff + 4);
            std::printf("diff base:"); for (int i = lo; i < hi; ++i) std::printf(" %d:%lld", i, (long long)base.toks[(size_t)i]);
            std::printf("\ndiff spec:"); for (int i = lo; i < hi && i < (int)spec.toks.size(); ++i) std::printf(" %d:%lld", i, (long long)spec.toks[(size_t)i]);
            std::printf("\n");
            if ((int)base.margins.size() > first_diff && first_diff >= 0)
                std::printf("diff base_margin_at[%d]=%.6f\n", first_diff, base.margins[(size_t)first_diff]);
        }
        if (mode != 2) {
            std::printf("base: prefill=%.3fs decode=%.3fs (%.2f tok/s) lat_med=%.2f tail_med=%.2f tokens:",
                        base.prefill_s, base.decode_s,
                        base.decode_s > 0 ? (ngen - 1) / base.decode_s : 0.0,
                        median(base.emit_ms), tail_median(base.emit_ms));
            if (!quiet_tokens)
                for (int64_t t : base.toks) std::printf(" %lld", (long long)t);
            std::printf("\n");
        }
        if (mode != 1) {
            std::printf("spec: prefill=%.3fs decode=%.3fs (%.2f tok/s) lat_med=%.2f tail_med=%.2f tokens:",
                        spec.prefill_s, spec.decode_s,
                        spec.decode_s > 0 ? (ngen - 1) / spec.decode_s : 0.0,
                        median(spec.emit_ms), tail_median(spec.emit_ms));
            if (!quiet_tokens)
                for (int64_t t : spec.toks) std::printf(" %lld", (long long)t);
            std::printf("\n");
            std::printf("rounds=%d drafted=%d accepted=%d acc_rate=%.3f avg_accept=%.2f ms/round: "
                        "draft=%.2f verify=%.2f repair=%.2f\n",
                        spec.rounds, spec.drafted, spec.accepted,
                        spec.drafted ? (double)spec.accepted / spec.drafted : 0.0,
                        spec.rounds ? (double)spec.toks.size() / spec.rounds : 0.0,
                        spec.rounds ? spec.draft_ms / spec.rounds : 0.0,
                        spec.rounds ? spec.verify_ms / spec.rounds : 0.0,
                        spec.rounds ? spec.repair_ms / spec.rounds : 0.0);
        }
        return same ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
