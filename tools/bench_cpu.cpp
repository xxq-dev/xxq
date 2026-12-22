// P0 CPU microbenchmark: DRAM read/copy bandwidth versus thread count.
#include <immintrin.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#include <algorithm>
#include <sched.h>
#include <pthread.h>

static void pin_thread(int cpu) {
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

int main() {
    const size_t bytes = 1ull << 30; // 1 GiB
    uint8_t* src = (uint8_t*)aligned_alloc(64, bytes);
    uint8_t* dst = (uint8_t*)aligned_alloc(64, bytes);
    if (!src || !dst) { fprintf(stderr, "alloc failed\n"); return 1; }
    memset(src, 1, bytes); memset(dst, 2, bytes);
    // touch pages
    for (size_t i = 0; i < bytes; i += 4096) src[i] = (uint8_t)i;

    for (int nt : {1, 2, 4, 6, 8, 12, 16}) {
        std::vector<std::thread> th;
        std::atomic<size_t> idx{0};
        const size_t chunk = 1 << 20;
        const int reps = 3;
        for (int rep = 0; rep < reps + 1; ++rep) { // warmup + timed
            std::atomic<uint64_t> sum{0};
            auto t0 = std::chrono::steady_clock::now();
            for (int t = 0; t < nt; ++t) {
                th.emplace_back([&, t]() {
                    pin_thread(t);
                    uint64_t acc = 0;
                    while (true) {
                        size_t c = idx.fetch_add(chunk);
                        if (c >= bytes) break;
                        const uint8_t* p = src + c;
                        for (size_t i = 0; i < chunk; i += 32) {
                            __m256i v = _mm256_loadu_si256((const __m256i*)(p + i));
                            acc += (uint64_t)_mm256_extract_epi64(v, 0);
                        }
                    }
                    sum.fetch_add(acc);
                });
            }
            for (auto& x : th) x.join();
            th.clear();
            auto t1 = std::chrono::steady_clock::now();
            double s = std::chrono::duration<double>(t1 - t0).count();
            if (rep > 0) printf("read nt=%2d: %.1f GB/s (%.4fs)\n", nt, bytes / s / 1e9, s);
            // reset idx each rep
            idx.store(0);
        }
        // copy test
        idx.store(0);
        std::vector<std::thread> ct;
        auto t0 = std::chrono::steady_clock::now();
        for (int t = 0; t < nt; ++t) {
            ct.emplace_back([&]() {
                while (true) {
                    size_t c = idx.fetch_add(chunk);
                    if (c >= bytes) break;
                    memcpy(dst + c, src + c, chunk);
                }
            });
        }
        for (auto& x : ct) x.join();
        auto t1 = std::chrono::steady_clock::now();
        double s = std::chrono::duration<double>(t1 - t0).count();
        printf("copy nt=%2d: %.1f GB/s (r+w; %.4fs)\n", nt, 2.0 * bytes / s / 1e9, s);
    }
    free(src); free(dst);
    return 0;
}
