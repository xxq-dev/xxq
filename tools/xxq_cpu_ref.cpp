// CPU reference forward CLI.
// usage: xxq-cpu-ref <pack_dir> [token] [options]
//   --tokens a,b,c        run a prompt (incremental) and return last-token logits/trace
//   --threads N
//   --subset i,j,...      compute only the listed logits rows (default: full vocab)
//   --no-logits
//   --trace <path>        write binary activation trace (see save_cpu_ref_trace)
//   --stop-after L        debug: stop after block L
//   --topk K              print top-K full-vocab logits (default 8)
//   --quiet               only print timings and top logits
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#include "../src/engine/cpu_reference.hpp"

using namespace xxq;

static std::vector<int64_t> parse_i64_list(const std::string& s) {
    std::vector<int64_t> out;
    size_t pos = 0;
    while (pos < s.size()) {
        size_t comma = s.find(',', pos);
        std::string part = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (!part.empty()) out.push_back(std::stoll(part));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}

static void stats(const char* name, const std::vector<float>& v) {
    double ss = 0.0, mx = 0.0;
    for (float x : v) {
        ss += (double)x * x;
        double a = std::fabs((double)x);
        if (a > mx) mx = a;
    }
    double rms = v.empty() ? 0.0 : std::sqrt(ss / (double)v.size());
    std::printf("  %-12s n=%zu rms=%.6g max=%.6g\n", name, v.size(), rms, mx);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <pack_dir> [token] [--tokens a,b,c] [--threads N] [--subset i,j] [--trace path] [--topk K]\n", argv[0]);
        return 2;
    }
    std::string pack_dir = argv[1];
    std::vector<int64_t> tokens;
    std::vector<int64_t> subset;
    std::string trace_path;
    int threads = 0, topk = 8, stop_after = -1;
    bool no_logits = false, quiet = false;
    int argi = 2;
    if (argi < argc && argv[argi][0] != '-') {
        tokens.push_back(std::atoll(argv[argi++]));
    }
    for (; argi < argc; ++argi) {
        std::string a = argv[argi];
        auto need = [&](const char* name) -> std::string {
            if (argi + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", name); std::exit(2); }
            return argv[++argi];
        };
        if (a == "--tokens") tokens = parse_i64_list(need("--tokens"));
        else if (a == "--threads") threads = std::atoi(need("--threads").c_str());
        else if (a == "--subset") subset = parse_i64_list(need("--subset"));
        else if (a == "--trace") trace_path = need("--trace");
        else if (a == "--topk") topk = std::atoi(need("--topk").c_str());
        else if (a == "--stop-after") stop_after = std::atoi(need("--stop-after").c_str());
        else if (a == "--no-logits") no_logits = true;
        else if (a == "--quiet") quiet = true;
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    if (tokens.empty()) tokens.push_back(1);
    try {
        auto t0 = std::chrono::steady_clock::now();
        ModelWeights W;
        W.open(pack_dir);
        CpuReference ref(W, threads);
        CpuRefSession sess;
        ref.reset(sess);
        CpuRefOptions opt;
        opt.compute_logits = !no_logits;
        opt.trace = true;
        opt.logits_subset = subset;
        opt.threads = threads;
        opt.stop_after_layer = stop_after;
        auto res = ref.forward_tokens(sess, tokens, opt);
        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        std::printf("tokens=%zu threads=%d wall=%.3fs\n", tokens.size(), ref.threads(), sec);

        if (!quiet && res.trace.enabled) {
            stats("embed", res.trace.embed);
            stats("streams_ple", res.trace.streams_ple);
            int nl = (int)res.trace.layers.size();
            for (int i = 0; i < nl; ++i) {
                const auto& lt = res.trace.layers[i];
                if (lt.attn_in.empty()) break;
                std::printf("layer %d\n", i);
                stats("attn_in", lt.attn_in);
                stats("attn_out", lt.attn_out);
                stats("mlp_in", lt.mlp_in);
                stats("mlp_out", lt.mlp_out);
                stats("streams", lt.streams);
            }
            stats("final_mixed", res.trace.final_mixed);
        }
        if (opt.compute_logits && !res.logits.empty()) {
            if (!subset.empty()) {
                std::printf("logits subset (%zu):\n", res.logits.size());
                for (size_t i = 0; i < res.logits.size(); ++i)
                    std::printf("  row %lld = %.8g\n", (long long)subset[i], res.logits[i]);
            } else {
                int K = std::min<int>(topk, (int)res.logits.size());
                std::vector<int> idx(res.logits.size());
                std::iota(idx.begin(), idx.end(), 0);
                std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                                  [&](int a, int b) {
                                      if (res.logits[a] != res.logits[b]) return res.logits[a] > res.logits[b];
                                      return a < b;
                                  });
                std::printf("top-%d logits (fp16-rounded):\n", K);
                for (int k = 0; k < K; ++k) {
                    float v = res.logits[idx[k]];
                    std::printf("  %3d: token %6d logit %.8g\n", k, idx[k], v);
                }
            }
        }
        if (!trace_path.empty()) {
            save_cpu_ref_trace(trace_path, tokens.back(), W.cfg, res);
            std::printf("trace written: %s\n", trace_path.c_str());
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
