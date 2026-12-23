// GPU EXL3 GEMV vs CPU reconstructed-weight reference on real packed tensors.
// usage: xxq-test-exl3-gemv <pack_dir> dense <prefix> [m]
//        xxq-test-exl3-gemv <pack_dir> expert <layer> <expert> <gate|up|down> [m]
//        xxq-test-exl3-gemv <pack_dir> lm_head [m]
//        xxq-test-exl3-gemv <pack_dir> mtp_expert <expert> <gate|up|down> [m]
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

static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); exit(2); }
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <pack_dir> ...\n", argv[0]); return 2; }
    try {
        ModelWeights W; W.open(argv[1]);
        std::string kind = argv[2];
        Exl3Ref r;
        int argi = 3;
        if (kind == "dense") { r = W.load_exl3("dense", argv[argi++]); }
        else if (kind == "expert") { int l = atoi(argv[argi++]), e = atoi(argv[argi++]); r = W.expert_exl3(l, e, argv[argi++]); }
        else if (kind == "lm_head") { r = W.lm_head; }
        else if (kind == "mtp_expert") {
            int e = atoi(argv[argi++]); std::string p = argv[argi++];
            r = W.expert_exl3(0, e, p); // mtp layer marked is_mtp
            // ModelWeights.layers[0].is_mtp is false; build directly:
            std::string pre = "mtp.layers.0.mlp.experts." + std::to_string(e) + "." + p + "_proj";
            r = W.load_exl3("mtp", pre);
        }
        else { fprintf(stderr, "unknown kind\n"); return 2; }
        int m = argc > argi ? atoi(argv[argi]) : 3;
        if (!r.valid) { fprintf(stderr, "invalid exl3 ref\n"); return 2; }
        printf("matrix n_in=%d n_out=%d kt=%d nt=%d K2=%d m=%d\n", r.n_in, r.n_out, r.kt, r.nt, r.k2, m);

        auto tr = W.file.read(r.trellis_off, r.trellis_bytes());
        auto su = W.file.read(r.suh_off, r.suh_bytes());
        auto sv = W.file.read(r.svh_off, r.svh_bytes());
        auto wt = W.dequant(r);

        std::mt19937 rng(12345);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> x((size_t)m * r.n_in);
        for (auto& v : x) v = nd(rng);
        // Round x to fp16 as the real engine feeds linear layers with fp16 activations.
        for (auto& v : x) v = f16_to_f32(f16_from_f32(v));

        std::vector<float> ycpu((size_t)m * r.n_out, 0.0f);
        for (int t = 0; t < m; ++t)
            for (int o = 0; o < r.n_out; ++o) {
                double acc = 0.0;
                const float* w = &wt[(size_t)o * r.n_in];
                const float* xr = &x[(size_t)t * r.n_in];
                for (int i = 0; i < r.n_in; ++i) acc += (double)w[i] * xr[i];
                ycpu[(size_t)t * r.n_out + o] = (float)acc;
            }

        void *dtr, *dsu, *dsv, *dx, *dy, *dws;
        ck(cudaMalloc(&dtr, tr.size()), "malloc tr");
        ck(cudaMalloc(&dsu, su.size()), "malloc su");
        ck(cudaMalloc(&dsv, sv.size()), "malloc sv");
        ck(cudaMalloc(&dx, x.size() * 4), "malloc x");
        ck(cudaMalloc(&dy, (size_t)m * r.n_out * 4), "malloc y");
        size_t ws_bytes = cuda::exl3_gemv_workspace_bytes(r.n_in, r.n_out, m);
        ck(cudaMalloc(&dws, ws_bytes), "malloc ws");
        ck(cudaMemset(dws, 0, ws_bytes), "zero ws");
        ck(cudaMemcpy(dtr, tr.data(), tr.size(), cudaMemcpyHostToDevice), "copy tr");
        ck(cudaMemcpy(dsu, su.data(), su.size(), cudaMemcpyHostToDevice), "copy su");
        ck(cudaMemcpy(dsv, sv.data(), sv.size(), cudaMemcpyHostToDevice), "copy sv");
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x");
        cuda::exl3_gemv((const uint16_t*)dtr, dsu, dsv, r.kt, r.nt, r.words16,
                        (const float*)dx, r.n_in, (float*)dy, r.n_out, m, dws, 0);
        ck(cudaDeviceSynchronize(), "sync");
        std::vector<float> ygpu((size_t)m * r.n_out);
        ck(cudaMemcpy(ygpu.data(), dy, ygpu.size() * 4, cudaMemcpyDeviceToHost), "copy y");

        double maxdiff = 0, maxref = 0, sumdiff = 0;
        int bad = 0;
        for (size_t i = 0; i < ycpu.size(); ++i) {
            double d = std::abs((double)ycpu[i] - ygpu[i]);
            maxdiff = std::max(maxdiff, d);
            maxref = std::max(maxref, std::abs((double)ycpu[i]));
            sumdiff += d;
            if (d > 2e-2 * (1.0 + std::abs(ycpu[i]))) ++bad;
        }
        printf("max_abs_y=%.6g max_abs_diff=%.6g mean_abs_diff=%.6g rel=%.3g bad=%d\n",
               maxref, maxdiff, sumdiff / ycpu.size(), maxdiff / (maxref + 1e-30), bad);
        cudaFree(dtr); cudaFree(dsu); cudaFree(dsv); cudaFree(dx); cudaFree(dy); cudaFree(dws);
        return bad ? 1 : 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
