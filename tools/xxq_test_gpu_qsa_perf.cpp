// QSA indexer block-score / top-k correctness + timing test (original CUDA kernels).
// usage: xxq-test-gpu-qsa-perf [nb ...]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "../src/cuda/ops.hpp"

using namespace xxq;

static double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    std::vector<int> sizes;
    for (int i = 1; i < argc; ++i) sizes.push_back(atoi(argv[i]));
    if (sizes.empty()) sizes = {513, 50000, 250000};
    const int ih = 4, id = 128;
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> small(0, 100);  // integer scores to force many ties
    for (int nb : sizes) {
        std::vector<float> scores((size_t)nb);
        for (int i = 0; i < nb; ++i) scores[(size_t)i] = (float)small(rng);
        const int K = std::min(512, nb);
        std::vector<int> idx((size_t)nb);
        std::iota(idx.begin(), idx.end(), 0);
        auto cmp = [&](int a, int b) {
            if (scores[(size_t)a] != scores[(size_t)b]) return scores[(size_t)a] > scores[(size_t)b];
            return a < b;
        };
        if (K < nb) std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), cmp);
        else std::sort(idx.begin(), idx.end(), cmp);
        std::vector<int> expect(idx.begin(), idx.begin() + K);
        std::sort(expect.begin(), expect.end());

        float* ds = nullptr;
        int32_t* dsel = nullptr;
        cudaMalloc(&ds, (size_t)nb * 4);
        cudaMalloc(&dsel, (size_t)K * 4);
        cudaMemcpy(ds, scores.data(), (size_t)nb * 4, cudaMemcpyHostToDevice);
        cuda::qsa_topk_blocks(ds, nb, K, dsel);
        cudaDeviceSynchronize();
        std::vector<int32_t> sel((size_t)K);
        cudaMemcpy(sel.data(), dsel, (size_t)K * 4, cudaMemcpyDeviceToHost);
        int mism = 0;
        for (int i = 0; i < K; ++i) if (sel[(size_t)i] != expect[(size_t)i]) ++mism;

        // Timing (warm).
        cudaEvent_t a, b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        int iters = nb <= 1000 ? 200 : 20;
        cudaEventRecord(a);
        for (int it = 0; it < iters; ++it) cuda::qsa_topk_blocks(ds, nb, K, dsel);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        const double topk_us = ms * 1000.0 / iters;

        // Block scores + topk from random q_idx/pooled.
        std::vector<uint16_t> pooled((size_t)nb * id), qbits((size_t)ih * id);
        std::normal_distribution<float> nd(0.0f, 0.05f);
        auto hb = [](float x) {
            uint32_t u;
            __half h = __float2half_rn(x);
            u = (uint32_t)__half_as_ushort(h);
            return (uint16_t)u;
        };
        for (auto& v : pooled) v = hb(nd(rng));
        for (auto& v : qbits) v = hb(nd(rng));
        std::vector<float> qf(qbits.size());
        for (size_t i = 0; i < qbits.size(); ++i)
            qf[i] = __half2float(__ushort_as_half(qbits[i]));
        uint16_t* dpool = nullptr;
        float* dq = nullptr;
        cudaMalloc(&dpool, pooled.size() * 2);
        cudaMalloc(&dq, qf.size() * 4);
        cudaMemcpy(dpool, pooled.data(), pooled.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dq, qf.data(), qf.size() * 4, cudaMemcpyHostToDevice);
        float* dsc = nullptr;
        cudaMalloc(&dsc, (size_t)nb * 4);
        cuda::qsa_block_scores(dq, dpool, nb, ih, id, 1.0f / std::sqrt((float)id), dsc);
        cudaDeviceSynchronize();
        cudaEventRecord(a);
        for (int it = 0; it < iters; ++it)
            cuda::qsa_block_scores(dq, dpool, nb, ih, id, 1.0f / std::sqrt((float)id), dsc);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        cudaEventElapsedTime(&ms, a, b);
        const double score_us = ms * 1000.0 / iters;
        cudaEventRecord(a);
        for (int it = 0; it < iters; ++it) cuda::qsa_topk_blocks(dsc, nb, K, dsel);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        cudaEventElapsedTime(&ms, a, b);
        const double score_topk_us = ms * 1000.0 / iters;

        std::printf("nb=%d K=%d topk_mism=%d topk_us=%.1f | block_scores_us=%.1f scores+topk_us=%.1f\n",
                    nb, K, mism, topk_us, score_us, score_topk_us);
        cudaFree(ds); cudaFree(dsel); cudaFree(dpool); cudaFree(dq); cudaFree(dsc);
        cudaEventDestroy(a); cudaEventDestroy(b);
        if (mism) return 1;
    }
    return 0;
}
