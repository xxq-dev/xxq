// GPU forward vs CPU reference trace parity (one token at position 0).
// usage: xxq-test-gpu-parity <model_dir> <cpu_trace.bin> [--experts N] [--max-rel R] [--quiet]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "../src/engine/gpu_model.hpp"

using namespace xxq;

struct RefTrace {
    int64_t token = 0;
    int32_t n_layers = 0, D = 0, H = 0, n_logits = 0, has_final = 0, has_rows = 0, moe_k = 0;
    std::vector<int64_t> rows;
    std::vector<float> embed, streams_ple, final_mixed, logits;
    struct L {
        std::vector<float> attn_in, attn_post, attn_out, mlp_in, mlp_post, mlp_out, streams;
        std::vector<int32_t> moe_sel;
    };
    std::vector<L> layers;
};

static void die(const std::string& m) {
    std::fprintf(stderr, "error: %s\n", m.c_str());
    std::exit(2);
}

static RefTrace load_trace(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) die("cannot open trace " + path);
    auto rd = [&](void* p, size_t n) {
        if (!f.read(reinterpret_cast<char*>(p), (std::streamsize)n)) die("short trace " + path);
    };
    char magic[8];
    rd(magic, 8);
    if (std::memcmp(magic, "XXQREF01", 8) != 0) die("bad trace magic");
    auto ri32 = [&]() { int32_t v; rd(&v, 4); return v; };
    RefTrace t;
    rd(&t.token, 8);
    t.n_layers = ri32();
    t.D = ri32();
    t.H = ri32();
    t.n_logits = ri32();
    t.has_final = ri32();
    t.has_rows = ri32();
    t.moe_k = ri32();
    if (t.has_rows) {
        t.rows.resize((size_t)t.n_logits);
        for (int32_t i = 0; i < t.n_logits; ++i) rd(&t.rows[(size_t)i], 8);
    }
    auto rf = [&](size_t n) {
        std::vector<float> v(n);
        if (n) rd(v.data(), n * sizeof(float));
        return v;
    };
    if (t.n_layers > 0) {
        t.embed = rf((size_t)t.D);
        t.streams_ple = rf((size_t)t.H * t.D);
        t.layers.resize((size_t)t.n_layers);
        for (int32_t i = 0; i < t.n_layers; ++i) {
            auto& l = t.layers[(size_t)i];
            l.attn_in = rf((size_t)t.D);
            l.attn_post = rf((size_t)t.H);
            l.attn_out = rf((size_t)t.D);
            l.mlp_in = rf((size_t)t.D);
            l.mlp_post = rf((size_t)t.H);
            l.mlp_out = rf((size_t)t.D);
            l.moe_sel.resize((size_t)t.moe_k);
            if (t.moe_k > 0) rd(l.moe_sel.data(), (size_t)t.moe_k * 4);
            l.streams = rf((size_t)t.H * t.D);
        }
        if (t.has_final) t.final_mixed = rf((size_t)t.D);
    }
    if (t.n_logits > 0) t.logits = rf((size_t)t.n_logits);
    return t;
}

struct Diff {
    double max_abs = 0.0, rel_l2 = 0.0, mean_abs = 0.0, ref_rms = 0.0;
    size_t n = 0, bad_half = 0;
};

static Diff compare(const std::vector<float>& a, const std::vector<float>& b, float half_tol = 0.0f) {
    Diff d;
    if (a.size() != b.size()) {
        d.max_abs = INFINITY;
        d.rel_l2 = INFINITY;
        return d;
    }
    double ssd = 0, ssr = 0, sa = 0;
    d.n = a.size();
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            d.max_abs = INFINITY;
            continue;
        }
        double diff = (double)a[i] - b[i];
        double ad = std::fabs(diff);
        if (ad > d.max_abs) d.max_abs = ad;
        ssd += diff * diff;
        ssr += (double)a[i] * a[i];
        sa += ad;
        if (half_tol > 0.0f && ad > (double)half_tol + 1e-3 * std::fabs((double)a[i])) d.bad_half++;
    }
    d.rel_l2 = std::sqrt(ssd / (ssr + 1e-30));
    d.mean_abs = sa / (double)std::max<size_t>(1, a.size());
    d.ref_rms = std::sqrt(ssr / (double)std::max<size_t>(1, a.size()));
    return d;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <model_dir> <trace.bin> [--experts N] [--max-rel R] [--quiet]\n", argv[0]);
        return 2;
    }
    std::string model_dir = argv[1], trace_path = argv[2];
    int experts = 512;
    double max_rel = 0.01;
    bool quiet = false;
    bool allow_route_mismatch = false;
    bool use_prefill = false;
    std::vector<int64_t> prompt;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--experts" && i + 1 < argc) experts = std::atoi(argv[++i]);
        else if (a == "--max-rel" && i + 1 < argc) max_rel = std::atof(argv[++i]);
        else if (a == "--tokens" && i + 1 < argc) {
            std::string s = argv[++i];
            size_t p0 = 0;
            while (p0 < s.size()) {
                size_t c = s.find(',', p0);
                std::string part = s.substr(p0, c == std::string::npos ? std::string::npos : c - p0);
                if (!part.empty()) prompt.push_back(std::stoll(part));
                if (c == std::string::npos) break;
                p0 = c + 1;
            }
        } else if (a == "--quiet") quiet = true;
        else if (a == "--allow-routing-near-tie") allow_route_mismatch = true;
        else if (a == "--prefill") use_prefill = true;
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    try {
        RefTrace ref = load_trace(trace_path);
        if (prompt.empty()) prompt.push_back(ref.token);
        if (prompt.back() != ref.token) {
            std::fprintf(stderr, "error: prompt last token %lld != trace token %lld\n",
                         (long long)prompt.back(), (long long)ref.token);
            return 2;
        }
        auto t0 = std::chrono::steady_clock::now();
        ModelWeights W;
        W.open(model_dir);
        int64_t max_ctx = std::max<int64_t>(8192, (int64_t)prompt.size() + 8);
        EngineOptions eopts;
        eopts.expert_slots = experts;
        eopts.max_context = max_ctx;
        GpuModel gpu(W, eopts);
        gpu.reset();
        GpuModelResult res;
        double gen_sec = 0.0;
        auto tg0 = std::chrono::steady_clock::now();
        if (use_prefill && prompt.size() > 1) {
            std::vector<int64_t> pre(prompt.begin(), prompt.end() - 1);
            gpu.forward_prefill(pre);
            GpuModelOptions po;
            po.trace = true;
            po.compute_logits = true;
            auto t_a = std::chrono::steady_clock::now();
            res = gpu.forward(prompt.back(), po);
            auto t_b = std::chrono::steady_clock::now();
            gen_sec = std::chrono::duration<double>(t_b - t_a).count();
        } else {
            for (size_t i = 0; i < prompt.size(); ++i) {
                GpuModelOptions po;
                po.trace = (i + 1 == prompt.size());
                po.compute_logits = (i + 1 == prompt.size());
                auto t_a = std::chrono::steady_clock::now();
                res = gpu.forward(prompt[i], po);
                auto t_b = std::chrono::steady_clock::now();
                if (i + 1 == prompt.size())
                    gen_sec = std::chrono::duration<double>(t_b - t_a).count();
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        (void)tg0;
        std::printf("gpu forward: prompt=%zu last_token=%lld wall_total=%.3fs last_step=%.4fs vram=%.1f MiB expert_slots=%d loaded=%d\n",
                    prompt.size(), (long long)ref.token, sec, gen_sec,
                    gpu.vram_bytes_used() / (1024.0 * 1024.0), gpu.expert_cache_slots(),
                    gpu.expert_cache_entries());

        int fails = 0;
        bool near_tie_route = false;
        auto report = [&](const char* name, const std::vector<float>& a, const std::vector<float>& b,
                          bool must_pass) {
            Diff d = compare(a, b);
            if (!quiet) {
                std::printf("  %-14s ref_rms=%.5g max_abs=%.5g rel_l2=%.5g mean_abs=%.4g\n", name,
                            d.ref_rms, d.max_abs, d.rel_l2, d.mean_abs);
            }
            if (!(d.rel_l2 <= max_rel) || !std::isfinite(d.max_abs)) {
                if (must_pass) {
                    std::printf("FAIL %s rel_l2=%.5g max_abs=%.5g\n", name, d.rel_l2, d.max_abs);
                    fails++;
                }
            }
        };
        if (!quiet) std::printf("top-level:\n");
        report("embed", ref.embed, res.trace.embed, true);
        report("streams_ple", ref.streams_ple, res.trace.streams_ple, true);
        if (!quiet) std::printf("layers:\n");
        double worst_rel = 0;
        int worst_layer = -1;
        for (int i = 0; i < ref.n_layers; ++i) {
            const auto& rl = ref.layers[(size_t)i];
            const auto& gl = res.trace.layers[(size_t)i];
            Diff din = compare(rl.attn_in, gl.attn_in);
            Diff dap = compare(rl.attn_post, gl.attn_post);
            Diff dao = compare(rl.attn_out, gl.attn_out);
            Diff dmi = compare(rl.mlp_in, gl.mlp_in);
            Diff dmp = compare(rl.mlp_post, gl.mlp_post);
            Diff dmo = compare(rl.mlp_out, gl.mlp_out);
            Diff dst = compare(rl.streams, gl.streams);
            double wr = std::max({din.rel_l2, dap.rel_l2, dao.rel_l2, dmi.rel_l2, dmp.rel_l2,
                                  dmo.rel_l2, dst.rel_l2});
            if (wr > worst_rel) { worst_rel = wr; worst_layer = i; }
            bool route_mismatch = (rl.moe_sel != gl.moe_sel);
            bool set_mismatch = false;
            if (route_mismatch) {
                std::vector<int32_t> a = rl.moe_sel, b = gl.moe_sel;
                std::sort(a.begin(), a.end());
                std::sort(b.begin(), b.end());
                set_mismatch = (a != b);
                if (set_mismatch) near_tie_route = true;
                std::printf("ROUTE%s layer %02d sel differs:", set_mismatch ? "-SET" : "-ORDER", i);
                std::printf(" cpu=[");
                for (size_t k = 0; k < rl.moe_sel.size(); ++k) std::printf("%s%d", k ? "," : "", rl.moe_sel[k]);
                std::printf("] gpu=[");
                for (size_t k = 0; k < gl.moe_sel.size(); ++k) std::printf("%s%d", k ? "," : "", gl.moe_sel[k]);
                std::printf("]\n");
            }
            if (!quiet || wr > max_rel * 0.5) {
                std::printf("L%02d rel: in=%.3g post=%.3g out=%.3g mlin=%.3g mlp=%.3g mlo=%.3g str=%.3g | max out=%.4g mlo=%.4g\n",
                            i, din.rel_l2, dap.rel_l2, dao.rel_l2, dmi.rel_l2, dmp.rel_l2, dmo.rel_l2,
                            dst.rel_l2, dao.max_abs, dmo.max_abs);
            }
            double layer_limit = max_rel;
            if (allow_route_mismatch && (route_mismatch || near_tie_route)) layer_limit = std::max(layer_limit, 0.25);
            if (wr > layer_limit) {
                if (fails < 20)
                    std::printf("FAIL layer %d worst rel_l2=%.5g (in=%.3g post=%.3g out=%.3g mlin=%.3g mlp=%.3g mlo=%.3g str=%.3g)\n",
                                i, wr, din.rel_l2, dap.rel_l2, dao.rel_l2, dmi.rel_l2, dmp.rel_l2,
                                dmo.rel_l2, dst.rel_l2);
                fails++;
            }
        }
        std::printf("worst layer %d rel_l2=%.5g%s\n", worst_layer, worst_rel,
                    near_tie_route ? " (near-tie routing set mismatch occurred)" : "");

        {
            Diff dfm = compare(ref.final_mixed, res.trace.final_mixed);
            if (!quiet)
                std::printf("  %-14s ref_rms=%.5g max_abs=%.5g rel_l2=%.5g mean_abs=%.4g\n", "final_mixed",
                            dfm.ref_rms, dfm.max_abs, dfm.rel_l2, dfm.mean_abs);
            double limit = max_rel;
            if (allow_route_mismatch && near_tie_route) limit = std::max(limit, 0.10);
            if (!(dfm.rel_l2 <= limit) || !std::isfinite(dfm.max_abs)) {
                std::printf("FAIL final_mixed rel_l2=%.5g max_abs=%.5g\n", dfm.rel_l2, dfm.max_abs);
                fails++;
            }
        }

        if (ref.n_logits > 0) {
            std::vector<float> gl;
            if (ref.has_rows) {
                gl.resize(ref.rows.size());
                for (size_t i = 0; i < ref.rows.size(); ++i) {
                    if (ref.rows[i] < 0 || ref.rows[i] >= (int64_t)res.logits.size())
                        die("trace logit row out of range");
                    gl[i] = res.logits[(size_t)ref.rows[i]];
                }
            } else {
                gl = res.logits;
            }
            Diff dl = compare(ref.logits, gl);
            std::printf("logits: n=%zu ref_rms=%.5g max_abs=%.5g rel_l2=%.5g mean_abs=%.4g\n",
                        ref.logits.size(), dl.ref_rms, dl.max_abs, dl.rel_l2, dl.mean_abs);
            if (!ref.has_rows && ref.logits.size() > 0) {
                int topk = 10;
                std::vector<int> idx(ref.logits.size());
                for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)i;
                std::partial_sort(idx.begin(), idx.begin() + topk, idx.end(),
                                  [&](int a, int b) {
                                      if (ref.logits[(size_t)a] != ref.logits[(size_t)b])
                                          return ref.logits[(size_t)a] > ref.logits[(size_t)b];
                                      return a < b;
                                  });
                std::vector<int> gidx(res.logits.size());
                for (size_t i = 0; i < gidx.size(); ++i) gidx[i] = (int)i;
                std::partial_sort(gidx.begin(), gidx.begin() + topk, gidx.end(),
                                  [&](int a, int b) {
                                      if (res.logits[(size_t)a] != res.logits[(size_t)b])
                                          return res.logits[(size_t)a] > res.logits[(size_t)b];
                                      return a < b;
                                  });
                int matches = 0;
                for (int k = 0; k < topk; ++k) {
                    int r = idx[k];
                    int gb = -1;
                    for (int j = 0; j < topk; ++j) if (gidx[(size_t)j] == r) { gb = j; break; }
                    if (gb >= 0) matches++;
                    std::printf("  top %2d ref tok %6d (%9.5f) gpu rank %d\n", k, r, ref.logits[(size_t)r], gb);
                }
                std::printf("top-%d overlap: %d/%d\n", topk, matches, topk);
            }
            double logit_limit = max_rel;
            if (allow_route_mismatch && near_tie_route) logit_limit = std::max(logit_limit, 0.10);
            if (!(dl.rel_l2 <= logit_limit) || !std::isfinite(dl.max_abs)) {
                std::printf("FAIL logits rel_l2=%.5g max_abs=%.5g\n", dl.rel_l2, dl.max_abs);
                fails++;
            }
        }
        if (fails) {
            std::printf("%d parity check(s) FAILED (max_rel=%g)\n", fails, max_rel);
            return 1;
        }
        std::printf("GPU parity checks passed (max_rel=%g)\n", max_rel);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
