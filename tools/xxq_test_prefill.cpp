// Chunked prefill vs token-loop correctness test (timings are dev-only, NOT release benchmarks).
// usage: xxq-test-prefill <model_dir> [n_tokens] [--seed N] [--ids-file PATH] [--no-ref] [--max-ctx N] [--decode N]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "../src/engine/gpu_model.hpp"

using namespace xxq;
static double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}
static int compare_logits(const std::vector<float>& a, const std::vector<float>& b) {
    double ssd = 0, ssr = 0, mx = 0;
    int argmax_a = 0, argmax_b = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = (double)a[i] - b[i];
        ssd += d * d; ssr += (double)a[i] * a[i];
        if (std::fabs(d) > mx) mx = std::fabs(d);
        if (a[i] > a[(size_t)argmax_a]) argmax_a = (int)i;
        if (b[i] > b[(size_t)argmax_b]) argmax_b = (int)i;
    }
    double rel = std::sqrt(ssd / (ssr + 1e-30));
    std::printf("logits rel=%.4g max_abs=%.4g argmax cpu=%d gpu=%d\n", rel, mx, argmax_a, argmax_b);
    return rel > 0.01 ? 1 : 0;
}
int main(int argc, char** argv) {
    if (argc < 2) return 2;
    std::string model_dir = argv[1];
    int n = argc > 2 ? atoi(argv[2]) : 20;
    int seed = 123;
    bool no_ref = false;
    int max_ctx = 8192;
    int decode_steps = 0;
    std::string ids_file;
    for (int i = 3; i < argc; ++i) {
        if (std::string(argv[i]) == "--seed" && i + 1 < argc) seed = atoi(argv[++i]);
        else if (std::string(argv[i]) == "--no-ref") no_ref = true;
        else if (std::string(argv[i]) == "--max-ctx" && i + 1 < argc) max_ctx = atoi(argv[++i]);
        else if (std::string(argv[i]) == "--decode" && i + 1 < argc) decode_steps = atoi(argv[++i]);
        else if (std::string(argv[i]) == "--ids-file" && i + 1 < argc) ids_file = argv[++i];
    }
    ModelWeights W;
    W.open(model_dir);
    std::vector<int64_t> toks;
    if (!ids_file.empty()) {
        std::ifstream f(ids_file);
        std::string s;
        std::getline(f, s);
        std::stringstream ss(s);
        std::string item;
        while (std::getline(ss, item, ',') && (int)toks.size() < n)
            if (!item.empty()) toks.push_back(std::atoll(item.c_str()));
        if (toks.empty()) { std::fprintf(stderr, "empty ids file: %s\n", ids_file.c_str()); return 2; }
        n = (int)toks.size();
    } else {
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> dist(100, 2000);
        toks.resize((size_t)n);
        for (auto& t : toks) t = dist(rng);
        if (n > 1) toks[0] = 5;
        if (n > 2) toks[1] = 6;
    }
    std::printf("[correctness test only - %s prompt; NOT a release benchmark]\n",
                ids_file.empty() ? "synthetic random" : "real ids-file");

    int ram_experts = 4096;
    if (const char* e = std::getenv("XXQ_RAM_EXPERTS")) ram_experts = std::atoi(e);
    GpuModel model(W, 512, max_ctx, ram_experts);
    // Token loop reference.
    std::vector<float> last_a;
    GpuTrace trace_a, trace_b;
    const bool do_trace = std::getenv("XXQ_PREFILL_TRACE") != nullptr;
    double loop_s = 0.0;
    if (!no_ref) {
    double t0 = now_s();
    for (int i = 0; i < n; ++i) {
        GpuModelOptions o;
        o.compute_logits = (i == n - 1);
        o.trace = do_trace && (i == n - 1);
        auto r = model.forward(toks[(size_t)i], o);
        if (i == n - 1) { last_a = r.logits; trace_a = r.trace; }
    }
    loop_s = now_s() - t0;
    }

    model.reset();
    double t1 = now_s();
    if (n > 1) model.forward_prefill(std::vector<int64_t>(toks.begin(), toks.end() - 1));
    GpuModelOptions o;
    o.trace = do_trace;
    auto res = model.forward(toks.back(), o);
    trace_b = res.trace;
    double prefill_s = now_s() - t1;
    std::printf("n=%d token_loop=%.3fs (%.2f tok/s) prefill+last=%.3fs (%.2f tok/s) speedup=%.2fx\n",
                n, loop_s, loop_s > 0 ? n / loop_s : 0.0, prefill_s, n / prefill_s, loop_s > 0 ? loop_s / prefill_s : 0.0);
    if (no_ref) {
        std::printf("no-ref run\n");
        if (decode_steps > 0) {
            int tok = 10;
            for (int s = 0; s < decode_steps; ++s) {
                double td0 = now_s();
                GpuModelOptions o;
                o.compute_logits = true;
                auto r = model.forward(tok++, o);
                double td = now_s() - td0;
                int am = 0;
                for (size_t i = 1; i < r.logits.size(); ++i) if (r.logits[i] > r.logits[(size_t)am]) am = (int)i;
                std::printf("decode step %d (ctx=%lld): %.4fs argmax=%d\n", s, (long long)model.cache_len() - 1, td, am);
            }
        }
        return 0;
    }
    int rc = compare_logits(last_a, res.logits);
    if (do_trace && trace_a.layers.size() == trace_b.layers.size()) {
        auto rel2 = [](const std::vector<float>& a, const std::vector<float>& b) {
            double sd = 0, sr = 0;
            for (size_t i = 0; i < a.size(); ++i) { double d = (double)a[i] - b[i]; sd += d*d; sr += (double)a[i]*a[i]; }
            return std::sqrt(sd / (sr + 1e-30));
        };
        for (size_t l = 0; l < trace_a.layers.size(); ++l) {
            auto& A = trace_a.layers[l]; auto& B = trace_b.layers[l];
            double r_in = rel2(A.attn_in, B.attn_in), r_out = rel2(A.attn_out, B.attn_out), r_min = rel2(A.mlp_in, B.mlp_in), r_mlp = rel2(A.mlp_out, B.mlp_out);
            bool sel_eq = (A.moe_sel == B.moe_sel);
            if (r_in > 2e-3 || r_out > 2e-3 || r_mlp > 2e-3 || !sel_eq) {
                std::printf("first diverge-ish layer %zu: in=%.3g out=%.3g mlin=%.3g mlp=%.3g sel_eq=%d\n", l, r_in, r_out, r_min, r_mlp, sel_eq ? 1 : 0);
                if (l < 2 || r_in > 1e-2) break;
            }
        }
    }
    std::printf("%s\n", rc ? "FAIL" : "PASS");
    return rc;
}
