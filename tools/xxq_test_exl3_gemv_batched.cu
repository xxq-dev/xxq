// Batched EXL3 GEMM vs per-row GEMV real-checkpoint test + timing.
// usage: xxq-test-exl3-gemv-batched <pack_dir> <m>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include "../src/model/weights.hpp"
#include "../src/cuda/exl3_gemv.hpp"

using namespace xxq;
static void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); exit(2); }
}
static double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}
struct Case { std::string name; Exl3Ref r; };
int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <pack_dir> <m>\n", argv[0]); return 2; }
    ModelWeights W; W.open(argv[1]);
    int m = atoi(argv[2]);
    std::vector<Case> cases;
    cases.push_back({"dense qkv", W.load_exl3("dense", "model.language_model.layers.0.linear_attn.in_proj_qkv")});
    cases.push_back({"dense out_proj", W.load_exl3("dense", "model.language_model.layers.0.linear_attn.out_proj")});
    cases.push_back({"shared gate", W.load_exl3("dense", "model.language_model.layers.0.mlp.shared_expert.gate_proj")});
    cases.push_back({"expert gate", W.expert_exl3(0, 0, "gate")});
    cases.push_back({"expert down", W.expert_exl3(0, 0, "down")});
    cases.push_back({"lm_head", W.lm_head});
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    int failures = 0;
    for (auto& c : cases) {
        const Exl3Ref& r = c.r;
        if (!r.valid) { fprintf(stderr, "invalid %s\n", c.name.c_str()); return 2; }
        auto tr = W.file.read(r.trellis_off, r.trellis_bytes());
        auto su = W.file.read(r.suh_off, r.suh_bytes());
        auto sv = W.file.read(r.svh_off, r.svh_bytes());
        // Expert record parts may be only 4-byte aligned; copy each component to aligned buffers.
        std::vector<float> x((size_t)m * r.n_in);
        for (auto& v : x) v = f16_to_f32(f16_from_f32(nd(rng)));
        void *dtr, *dsu, *dsv, *dx, *yb, *yr, *dws;
        ck(cudaMalloc(&dtr, tr.size()), "m");
        ck(cudaMalloc(&dsu, su.size()), "m");
        ck(cudaMalloc(&dsv, sv.size()), "m");
        ck(cudaMalloc(&dx, x.size() * 4), "m");
        ck(cudaMalloc(&yb, (size_t)m * r.n_out * 4), "m");
        ck(cudaMalloc(&yr, (size_t)m * r.n_out * 4), "m");
        size_t ws_bytes = cuda::exl3_gemv_workspace_bytes(r.n_in, r.n_out, 8);
        ck(cudaMalloc(&dws, ws_bytes), "m");
        ck(cudaMemset(dws, 0, ws_bytes), "z");
        ck(cudaMemcpy(dtr, tr.data(), tr.size(), cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dsu, su.data(), su.size(), cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dsv, sv.data(), sv.size(), cudaMemcpyHostToDevice), "c");
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "c");
        // Reference: per-row v2 GEMV (round_out not needed for comparison).
        for (int row = 0; row < m; ++row)
            cuda::exl3_gemv((const uint16_t*)dtr, dsu, dsv, r.kt, r.nt, r.words16,
                            (const float*)dx + (size_t)row * r.n_in, r.n_in,
                            (float*)yr + (size_t)row * r.n_out, r.n_out, 1, dws, 0);
        cuda::exl3_gemv_rows((const uint16_t*)dtr, dsu, dsv, r.kt, r.nt, r.words16,
                             (const float*)dx, r.n_in, (float*)yb, r.n_out, m, false, dws, 0);
        ck(cudaDeviceSynchronize(), "sync");
        std::vector<float> y1((size_t)m * r.n_out), y2((size_t)m * r.n_out);
        ck(cudaMemcpy(y1.data(), yr, y1.size() * 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(y2.data(), yb, y2.size() * 4, cudaMemcpyDeviceToHost), "c");
        double ssd = 0, ssr = 0, mx = 0;
        for (size_t i = 0; i < y1.size(); ++i) {
            double d = (double)y1[i] - y2[i];
            ssd += d * d; ssr += (double)y1[i] * y1[i];
            if (std::fabs(d) > mx) mx = std::fabs(d);
        }
        double rel = std::sqrt(ssd / (ssr + 1e-30));
        int iters = (r.n_out > 100000) ? 3 : 10;
        // timing batched warm
        cuda::exl3_gemv_rows((const uint16_t*)dtr, dsu, dsv, r.kt, r.nt, r.words16,
                             (const float*)dx, r.n_in, (float*)yb, r.n_out, m, false, dws, 0);
        cudaDeviceSynchronize();
        double t0 = now_s();
        for (int i = 0; i < iters; ++i)
            cuda::exl3_gemv_rows((const uint16_t*)dtr, dsu, dsv, r.kt, r.nt, r.words16,
                                 (const float*)dx, r.n_in, (float*)yb, r.n_out, m, false, dws, 0);
        cudaDeviceSynchronize();
        double tb = (now_s() - t0) / iters * 1e6;
        // timing per-row loop (sequential)
        t0 = now_s();
        for (int i = 0; i < iters; ++i)
            for (int row = 0; row < m; ++row)
                cuda::exl3_gemv((const uint16_t*)dtr, dsu, dsv, r.kt, r.nt, r.words16,
                                (const float*)dx + (size_t)row * r.n_in, r.n_in,
                                (float*)yr + (size_t)row * r.n_out, r.n_out, 1, dws, 0);
        cudaDeviceSynchronize();
        double ts = (now_s() - t0) / iters * 1e6;
        double gbs = (double)(tr.size() + su.size() + sv.size()) * m / (tb * 1e-6) / 1e9;
        std::printf("%-15s in=%4d out=%6d m=%d rel=%.3g max=%.3g | batched=%.1f us (%.2f ms/row, %.2f GB/s eff) rowloop=%.1f us speedup=%.2fx\n",
                    c.name.c_str(), r.n_in, r.n_out, m, rel, mx, tb, tb / 1000.0 / m, gbs, ts, ts / tb);
        if (rel > 1e-3 || !std::isfinite(rel)) failures++;
        cudaFree(dtr); cudaFree(dsu); cudaFree(dsv); cudaFree(dx); cudaFree(yb); cudaFree(yr); cudaFree(dws);
    }
    return failures ? 1 : 0;
}
