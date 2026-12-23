// Long-context prefill + decode benchmark with per-step timing and cache stats.
// usage: xxq-ctx-bench <pack> [--n N] [--steps S] [--experts E] [--ram-experts R]
//        [--max-context M] [--kv-file PATH] [--ids FILE] [--profile-step K] [--no-logits]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "../src/engine/gpu_model.hpp"

using namespace xxq;
static double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}
static long long io_read_bytes() {
    FILE* f = std::fopen("/proc/self/io", "r");
    if (!f) return 0;
    char line[256];
    long long rb = 0, wb = 0;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::sscanf(line, "read_bytes: %lld", &rb) == 1) { std::fclose(f); return rb; }
        if (std::sscanf(line, "write_bytes: %lld", &wb) == 1) {}
    }
    std::fclose(f);
    return 0;
}
static int argmax(const std::vector<float>& v) {
    int bi = 0;
    for (size_t i = 1; i < v.size(); ++i) if (v[i] > v[(size_t)bi]) bi = (int)i;
    return bi;
}
int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <pack> ...\n", argv[0]); return 2; }
    std::string pack = argv[1];
    int n = 2048, steps = 16, experts = 0, ram_experts = 4096;
    int64_t max_ctx = 8192;
    std::string kv_file = "/home/e0u/xxq_ctx_kv.bin", ids_file, save_ckpt, load_ckpt, tokens_out;
    int profile_step = -1, qsa_profile_step = -1, trials = 1;
    bool compute_logits = true;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--n" && i + 1 < argc) n = std::atoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) steps = std::atoi(argv[++i]);
        else if (a == "--experts" && i + 1 < argc) experts = std::atoi(argv[++i]);
        else if (a == "--ram-experts" && i + 1 < argc) ram_experts = std::atoi(argv[++i]);
        else if (a == "--max-context" && i + 1 < argc) max_ctx = std::atoll(argv[++i]);
        else if (a == "--kv-file" && i + 1 < argc) kv_file = argv[++i];
        else if (a == "--ids" && i + 1 < argc) ids_file = argv[++i];
        else if (a == "--save-ckpt" && i + 1 < argc) save_ckpt = argv[++i];
        else if (a == "--tokens-out" && i + 1 < argc) tokens_out = argv[++i];
        else if (a == "--load-ckpt" && i + 1 < argc) load_ckpt = argv[++i];
        else if (a == "--profile-step" && i + 1 < argc) profile_step = std::atoi(argv[++i]);
        else if (a == "--qsa-prof-step" && i + 1 < argc) qsa_profile_step = std::atoi(argv[++i]);
        else if (a == "--trials" && i + 1 < argc) trials = std::atoi(argv[++i]);
        else if (a == "--no-logits") compute_logits = false;
    }
    try {
        ModelWeights W;
        W.open(pack);
        int vocab = W.cfg.vocab_size;
        std::vector<int64_t> ids;
        if (!ids_file.empty()) {
            std::ifstream f(ids_file);
            std::string s, tok;
            while (std::getline(f, s)) {
                std::stringstream ss(s);
                while (std::getline(ss, tok, ','))
                    if (!tok.empty()) ids.push_back(std::atoll(tok.c_str()));
            }
        }
        std::vector<int64_t> toks((size_t)n);
        for (int i = 0; i < n; ++i) {
            if (!ids.empty() && i < (int)ids.size()) toks[(size_t)i] = ids[(size_t)i];
            else toks[(size_t)i] = 100 + ((i * 7919 + 13) % 1900);
        }
        if (!load_ckpt.empty()) setenv("XXQ_KV_NO_RESET", "1", 1);
        long long io0 = io_read_bytes();
        long long io_after_prefill = io0;
        auto t0 = now_s();
        GpuModel g(W, experts, max_ctx, ram_experts, kv_file);
        if (!load_ckpt.empty()) g.load_checkpoint(load_ckpt);
        double load_s = now_s() - t0;
        long long io_load = io_read_bytes();
        std::printf("load wall=%.3fs vram=%.1f MiB slots=%d ram_mib=%.0f gpu_kv=%d read_MiB=%.0f\n", load_s,
                    g.vram_bytes_used() / (1024.0 * 1024.0), g.expert_cache_slots(),
                    g.ram_cache_bytes() / (1024.0 * 1024.0), g.gpu_kv_cache_tokens(),
                    (io_load - io0) / (1024.0 * 1024.0));
        std::fflush(stdout);
        GpuModelOptions o;
        o.compute_logits = true;
        o.trace = false;
        GpuModelResult r;
        if (load_ckpt.empty()) {
            g.reset();
            double p0 = now_s();
            int bulk = n - 1;
            if (bulk > 0) {
                std::vector<int64_t> pt(toks.begin(), toks.begin() + bulk);
                g.forward_prefill(pt);
            }
            r = g.forward(toks[(size_t)bulk], o);
            double pre_s = now_s() - p0;
            long long io_pre = io_read_bytes();
            io_after_prefill = io_pre;
            std::printf("prefill n=%d %.3fs %.2f tok/s argmax=%d read_MiB=%.0f\n", n, pre_s, n / pre_s,
                        r.logits.empty() ? -1 : argmax(r.logits), (io_pre - io_load) / (1024.0 * 1024.0));
            if (!save_ckpt.empty()) {
                g.save_checkpoint(save_ckpt);
                std::printf("saved checkpoint %s cache_len=%lld\n", save_ckpt.c_str(),
                            (long long)g.cache_len());
            }
            std::fflush(stdout);
        } else {
            std::printf("restored checkpoint cache_len=%lld\n", (long long)g.cache_len());
            std::fflush(stdout);
            n = (int)g.cache_len();  // report current context, keep stepping
            r.logits.assign(1, 0.0f);
        }
        int tok = (load_ckpt.empty() && !r.logits.empty()) ? argmax(r.logits) : 0;
        std::vector<int> out_tokens;
        for (int tr = 0; tr < trials; ++tr) {
            if (!load_ckpt.empty() && tr > 0) g.load_checkpoint(load_ckpt);
            if (!load_ckpt.empty() && tr == 0) {
                std::printf("restored checkpoint cache_len=%lld\n", (long long)g.cache_len());
                std::fflush(stdout);
            }
            g.reset_expert_stats();
            g.kv_store(); // keep reference
            if (tr == 0) out_tokens.clear();
            long long io_trial0 = io_read_bytes();
            uint64_t kv_h0 = g.kv_store().cache_hits(), kv_m0 = g.kv_store().cache_misses();
            uint64_t kv_f0 = g.kv_store().file_reads();
            std::vector<double> times;
            for (int s = 0; s < steps; ++s) {
                bool last_trial = (tr == trials - 1);
                bool prof_this = last_trial && (s == profile_step);
                bool qprof_this = last_trial && (s == qsa_profile_step);
                if (prof_this) setenv("XXQ_PROFILE", "1", 1);
                if (qprof_this) setenv("XXQ_QSA_DECODE_PROFILE", "1", 1);
                if (tr == trials - 1) out_tokens.push_back(tok);
                auto a0 = now_s();
                GpuModelOptions oo;
                oo.compute_logits = compute_logits;
                oo.trace = false;
                auto rr = g.forward(tok, oo);
                double d = now_s() - a0;
                if (prof_this) unsetenv("XXQ_PROFILE");
                if (qprof_this) unsetenv("XXQ_QSA_DECODE_PROFILE");
                times.push_back(d);
                int am = rr.logits.empty() ? -1 : argmax(rr.logits);
                if (!rr.logits.empty()) tok = am;
                uint64_t kh = g.kv_store().cache_hits(), km = g.kv_store().cache_misses();
                uint64_t kf = g.kv_store().file_reads();
                if (tr == 0 || tr == trials - 1)
                std::printf("t%d step %d ctx=%lld %.4fs argmax=%d exp_h=%llu exp_m=%llu ram_h=%llu ram_m=%llu exp_load=%.3fs kv_hit=%llu kv_miss=%llu kv_reads=%llu\n",
                            tr, s, (long long)g.cache_len(), d, am,
                            (unsigned long long)g.expert_hits(), (unsigned long long)g.expert_misses(),
                            (unsigned long long)g.ram_hits(), (unsigned long long)g.ram_misses(),
                            g.expert_load_seconds(),
                            (unsigned long long)(kh - kv_h0), (unsigned long long)(km - kv_m0),
                            (unsigned long long)(kf - kv_f0));
                std::fflush(stdout);
                kv_h0 = kh; kv_m0 = km; kv_f0 = kf;
            }
            std::vector<double> sorted = times;
            std::sort(sorted.begin(), sorted.end());
            double sum = 0; for (double d : times) sum += d;
            std::printf("trial %d/%d: steps=%d mean=%.4fs median=%.4fs min=%.4fs max=%.4fs tok/s(mean)=%.2f exp_load=%.3fs exp_h=%llu exp_m=%llu ram_h=%llu ram_m=%llu read_MiB=%.0f\n",
                        tr + 1, trials, steps, sum / steps, sorted[steps / 2], sorted.front(), sorted.back(),
                        steps / sum, g.expert_load_seconds(), (unsigned long long)g.expert_hits(),
                        (unsigned long long)g.expert_misses(), (unsigned long long)g.ram_hits(),
                        (unsigned long long)g.ram_misses(),
                        (io_read_bytes() - io_trial0) / (1024.0 * 1024.0));
            std::fflush(stdout);
            if (!load_ckpt.empty() && tok >= 0 && !times.empty()) {}
            if (tr + 1 < trials) tok = 0;
        }
        if (!tokens_out.empty()) {
            // The final forward's logits were produced inside the last step; tok now holds its argmax.
            // Sequence written: tokens actually fed (each is a generated token) plus the next argmax.
            if (!out_tokens.empty()) {
                out_tokens.push_back(tok);
                std::ofstream f(tokens_out);
                for (int t : out_tokens) f << t << "\n";
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
