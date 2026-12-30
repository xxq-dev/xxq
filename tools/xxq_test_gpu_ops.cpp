// Op-level GPU tests: QSA indexer selection (block scores/top-k/expand) and attention
// (dense + gathered/indexed) vs independent CPU implementations on synthetic half inputs.
// usage: xxq-test-gpu-ops
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "../src/cuda/ops.hpp"
#include "../src/engine/cpu_reference.hpp"

using namespace xxq;

static int g_fail = 0;
#define CHECK(cond, ...)                                      \
    do {                                                      \
        if (!(cond)) {                                        \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);  \
            std::printf(__VA_ARGS__);                         \
            std::printf("\n");                                \
            ++g_fail;                                         \
        }                                                     \
    } while (0)

static uint32_t g_lcg = 0x12345678u;
static float rnd(float scale) {
    g_lcg = g_lcg * 1664525u + 1013904223u;
    return ((float)(g_lcg >> 8) / 16777216.0f - 0.5f) * 2.0f * scale;
}
static uint16_t hb(float x) { return f16_from_f32(x); }
static float hf(uint16_t b) { return f16_to_f32(b); }

template <class T>
static T* dalloc(size_t n) {
    T* p = nullptr;
    cudaError_t e = cudaMalloc(&p, n * sizeof(T));
    if (e != cudaSuccess) { std::printf("cudaMalloc failed: %s\n", cudaGetErrorString(e)); std::exit(2); }
    return p;
}
template <class T>
static void h2d(T* d, const std::vector<T>& h) {
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
}
template <class T>
static std::vector<T> d2h(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

static void test_selection_large() {
    const int ih = 4, id = 128, cr = 4, nb = 513;
    const int64_t visible = 2052;
    std::vector<uint16_t> qbits((size_t)ih * id), pooled((size_t)nb * id);
    for (auto& b : qbits) b = hb(rnd(0.05f));
    for (auto& b : pooled) b = hb(rnd(0.05f));
    std::vector<int> cpu_tokens;
    cpuref::qsa_select_tokens_bits(qbits, pooled, nb, visible, cr, ih, id, 512, cpu_tokens);
    // GPU
    std::vector<float> qf(qbits.size());
    for (size_t i = 0; i < qbits.size(); ++i) qf[i] = hf(qbits[i]);
    float* dq = dalloc<float>(qf.size());
    uint16_t* dp = dalloc<uint16_t>(pooled.size());
    float* ds = dalloc<float>(nb);
    int32_t* dsel = dalloc<int32_t>(512);
    int32_t* didx = dalloc<int32_t>(512 * cr);
    h2d(dq, qf);
    h2d(dp, pooled);
    cuda::qsa_block_scores(dq, dp, nb, ih, id, 1.0f / std::sqrt((float)id), ds);
    cuda::qsa_topk_blocks(ds, nb, 512, dsel);
    cuda::qsa_expand_indices(dsel, 512, nb, (int)visible, cr, didx, 512 * cr);
    auto gpu_idx = d2h(didx, 512 * cr);
    std::sort(gpu_idx.begin(), gpu_idx.end());
    std::sort(cpu_tokens.begin(), cpu_tokens.end());
    CHECK(cpu_tokens.size() == gpu_idx.size(), "selection sizes %zu vs %zu", cpu_tokens.size(), gpu_idx.size());
    int mism = 0;
    for (size_t i = 0; i < std::min(cpu_tokens.size(), gpu_idx.size()); ++i)
        if (cpu_tokens[i] != gpu_idx[i]) ++mism;
    CHECK(mism == 0, "selection mismatches=%d of %zu", mism, cpu_tokens.size());
    std::printf("selection nb=%d top512: %s (mism=%d)\n", nb, mism ? "FAIL" : "ok", mism);
    cudaFree(dq); cudaFree(dp); cudaFree(ds); cudaFree(dsel); cudaFree(didx);
}

static void test_selection_tie() {
    // ih=1, id=4: block scores are q0 * pooled[j][0]; blocks 1 and 2 tie at 3 -> pick block 1.
    const int ih = 1, id = 4, cr = 4, nb = 4, visible = 17;
    std::vector<uint16_t> qbits(4, hb(0.0f));
    qbits[0] = hb(1.0f);
    std::vector<uint16_t> pooled(16, hb(0.0f));
    pooled[0 * 4 + 0] = hb(1.0f);
    pooled[1 * 4 + 0] = hb(3.0f);
    pooled[2 * 4 + 0] = hb(3.0f);
    pooled[3 * 4 + 0] = hb(2.0f);
    std::vector<int> cpu_tokens;
    cpuref::qsa_select_tokens_bits(qbits, pooled, nb, visible, cr, ih, id, 1, cpu_tokens);
    std::vector<float> qf(4);
    for (int i = 0; i < 4; ++i) qf[i] = hf(qbits[i]);
    float* dq = dalloc<float>(4);
    uint16_t* dp = dalloc<uint16_t>(16);
    float* ds = dalloc<float>(nb);
    int32_t* dsel = dalloc<int32_t>(1);
    int32_t* didx = dalloc<int32_t>(5);
    h2d(dq, qf);
    h2d(dp, pooled);
    cuda::qsa_block_scores(dq, dp, nb, ih, id, 1.0f / std::sqrt((float)id), ds);
    cuda::qsa_topk_blocks(ds, nb, 1, dsel);
    cuda::qsa_expand_indices(dsel, 1, nb, visible, cr, didx, 5);
    auto sel = d2h(dsel, 1);
    auto idx = d2h(didx, 5);
    std::vector<int> expect = {4, 5, 6, 7, 16};
    CHECK(sel[0] == 1, "tie kernel selected block %d", sel[0]);
    CHECK(std::equal(idx.begin(), idx.end(), expect.begin()), "tie expand indices");
    CHECK(cpu_tokens == std::vector<int>({4, 5, 6, 7, 16}), "tie CPU reference mismatch");
    std::printf("selection tie: %s\n", sel[0] == 1 ? "ok" : "FAIL");
    cudaFree(dq); cudaFree(dp); cudaFree(ds); cudaFree(dsel); cudaFree(didx);
}

static void run_attention_case(int T, const std::vector<int32_t>* indices, const char* name) {
    const int qh = 16, kvh = 2, hd = 256, kv_dim = kvh * hd;
    std::vector<uint16_t> qb((size_t)qh * hd), kb((size_t)T * kv_dim), vb((size_t)T * kv_dim);
    for (auto& b : qb) b = hb(rnd(0.3f));
    for (auto& b : kb) b = hb(rnd(0.3f));
    for (auto& b : vb) b = hb(rnd(0.3f));
    std::vector<float> qf(qb.size());
    for (size_t i = 0; i < qb.size(); ++i) qf[i] = hf(qb[i]);
    int ntok = indices ? (int)indices->size() : T;
    const float scale = 1.0f / std::sqrt((float)hd);

    // CPU reference: fp32 softmax over half values, output rounded half.
    std::vector<float> cpu_out((size_t)qh * hd);
    for (int h = 0; h < qh; ++h) {
        int kvh_i = h / (qh / kvh);
        std::vector<float> scores(ntok);
        float mx = -1e30f;
        for (int i = 0; i < ntok; ++i) {
            int t = indices ? (*indices)[i] : i;
            double dot = 0.0;
            for (int d = 0; d < hd; ++d)
                dot += (double)qf[(size_t)h * hd + d] * hf(kb[(size_t)t * kv_dim + kvh_i * hd + d]);
            scores[i] = (float)dot * scale;
            if (scores[i] > mx) mx = scores[i];
        }
        double sum = 0.0;
        for (int i = 0; i < ntok; ++i) { scores[i] = std::exp(scores[i] - mx); sum += scores[i]; }
        float inv = (float)(1.0 / sum);
        for (int d = 0; d < hd; ++d) {
            double acc = 0.0;
            for (int i = 0; i < ntok; ++i) {
                int t = indices ? (*indices)[i] : i;
                acc += (double)(scores[i] * inv) * hf(vb[(size_t)t * kv_dim + kvh_i * hd + d]);
            }
            cpu_out[(size_t)h * hd + d] = hf(hb((float)acc));
        }
    }

    float* dq = dalloc<float>(qf.size());
    uint16_t* dk = dalloc<uint16_t>(kb.size());
    uint16_t* dv = dalloc<uint16_t>(vb.size());
    float* dsc = dalloc<float>((size_t)qh * ntok);
    float* dpr = dalloc<float>((size_t)qh * ntok);
    float* dout = dalloc<float>((size_t)qh * hd);
    int32_t* didx = nullptr;
    if (indices) {
        didx = dalloc<int32_t>(indices->size());
        h2d(didx, *indices);
    }
    h2d(dq, qf); h2d(dk, kb); h2d(dv, vb);
    cuda::attn_scores(dq, dk, didx, ntok, kv_dim, qh, kvh, hd, scale, dsc);
    cuda::attn_softmax(dsc, dpr, ntok, qh);
    cuda::attn_pv(dpr, dv, didx, ntok, kv_dim, qh, kvh, hd, dout);
    auto gpu_out = d2h(dout, (size_t)qh * hd);
    double ssd = 0, ssr = 0, mx = 0;
    size_t bad = 0;
    for (size_t i = 0; i < cpu_out.size(); ++i) {
        double diff = (double)cpu_out[i] - gpu_out[i];
        ssd += diff * diff;
        ssr += (double)cpu_out[i] * cpu_out[i];
        mx = std::max(mx, std::fabs(diff));
        if (std::fabs(diff) > 1e-3 + 1e-3 * std::fabs((double)cpu_out[i])) ++bad;
    }
    double rel = std::sqrt(ssd / (ssr + 1e-30));
    CHECK(rel < 2e-3, "attention %s rel=%g max_abs=%g bad=%zu", name, rel, mx, bad);
    std::printf("attention %-8s ntok=%d rel_l2=%.3g max_abs=%.3g bad=%zu\n", name, ntok, rel, mx, bad);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dsc); cudaFree(dpr); cudaFree(dout);
    if (didx) cudaFree(didx);
}

// Cached QSA q8 KV gather reuses rows from a previous selection buffer and fetches only new
// tokens from the host-mapped planar KV store. Verify every mode is bit-identical to the
// uncached gather over the same token indices.
static void test_cached_q8_gather() {
    const int kv_heads = 2, kv_dim = 512, sc = kv_heads * 8;
    const int max_blocks = 512;
    const size_t block_bytes = (size_t)8 * kv_dim + (size_t)16 * sc;
    const size_t map_bytes = (size_t)max_blocks * block_bytes;
    std::vector<uint8_t> hmap(map_bytes);
    uint32_t st = 0x9e3779b9u;
    for (auto& b : hmap) { st = st * 1664525u + 1013904223u; b = (uint8_t)(st >> 24); }
    void* dmap = nullptr;
    CHECK(cudaMalloc(&dmap, map_bytes) == cudaSuccess, "cached gather map alloc");
    CHECK(cudaMemcpy(dmap, hmap.data(), map_bytes, cudaMemcpyHostToDevice) == cudaSuccess,
          "cached gather map upload");

    std::vector<int32_t> cur;
    for (int i = 0; i < 300; ++i) cur.push_back((i * 97 + 13) % 2048);
    std::sort(cur.begin(), cur.end());
    cur.erase(std::unique(cur.begin(), cur.end()), cur.end());
    std::vector<int32_t> prev;
    for (size_t i = 0; i < cur.size(); ++i)
        if (i % 4 != 0) prev.push_back(cur[i]);
    const std::vector<int32_t> empty;

    auto run = [&](const char* name, const std::vector<int32_t>& p) {
        const int np = (int)p.size(), nc = (int)cur.size(), cap = std::max(np, nc);
        int8_t *pk, *pv, *ek, *ev, *ck, *cv;
        uint16_t *pks, *pvs, *eks, *evs, *cks, *cvs;
        int32_t *pidx, *oidx, *cidx;
        auto alloc = [&](auto** ptr, size_t bytes) {
            CHECK(cudaMalloc((void**)ptr, bytes) == cudaSuccess, "cached gather alloc");
        };
        alloc(&pk, (size_t)cap * kv_dim); alloc(&pv, (size_t)cap * kv_dim);
        alloc(&ek, (size_t)cap * kv_dim); alloc(&ev, (size_t)cap * kv_dim);
        alloc(&ck, (size_t)nc * kv_dim); alloc(&cv, (size_t)nc * kv_dim);
        alloc(&pks, (size_t)cap * sc * 2); alloc(&pvs, (size_t)cap * sc * 2);
        alloc(&eks, (size_t)cap * sc * 2); alloc(&evs, (size_t)cap * sc * 2);
        alloc(&cks, (size_t)nc * sc * 2); alloc(&cvs, (size_t)nc * sc * 2);
        alloc(&pidx, (size_t)std::max(1, np) * 4); alloc(&oidx, (size_t)nc * 4);
        alloc(&cidx, (size_t)nc * 4);
        h2d(cidx, cur);
        h2d(oidx, cur);
        if (np > 0) {
            h2d(pidx, p);
            cuda::kv_gather_planar_q8(dmap, 0, pidx, np, pk, pv, pks, pvs, kv_dim, kv_heads, 0);
        }
        cuda::kv_gather_planar_q8(dmap, 0, cidx, nc, ek, ev, eks, evs, kv_dim, kv_heads, 0);
        cuda::kv_gather_planar_q8_cached(dmap, 0, cidx, nc, np ? pidx : nullptr, np,
                                         np ? pk : nullptr, np ? pv : nullptr,
                                         np ? pks : nullptr, np ? pvs : nullptr,
                                         nullptr, 0, nullptr, nullptr, nullptr, nullptr,
                                         ck, cv, cks, cvs, oidx, kv_dim, kv_heads, 0);
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "cached gather sync");
        auto k0 = d2h(ek, (size_t)nc * kv_dim), k1 = d2h(ck, (size_t)nc * kv_dim);
        auto v0 = d2h(ev, (size_t)nc * kv_dim), v1 = d2h(cv, (size_t)nc * kv_dim);
        auto ks0 = d2h(eks, (size_t)nc * sc), ks1 = d2h(cks, (size_t)nc * sc);
        auto vs0 = d2h(evs, (size_t)nc * sc), vs1 = d2h(cvs, (size_t)nc * sc);
        auto idx = d2h(oidx, (size_t)nc);
        CHECK(std::memcmp(k0.data(), k1.data(), k0.size()) == 0 &&
                  std::memcmp(v0.data(), v1.data(), v0.size()) == 0 &&
                  std::memcmp(ks0.data(), ks1.data(), ks0.size() * 2) == 0 &&
                  std::memcmp(vs0.data(), vs1.data(), vs0.size() * 2) == 0 &&
                  std::memcmp(idx.data(), cur.data(), cur.size() * 4) == 0,
              "cached gather %s bit-identical to uncached gather", name);
        cudaFree(pk); cudaFree(pv); cudaFree(ek); cudaFree(ev); cudaFree(ck); cudaFree(cv);
        cudaFree(pks); cudaFree(pvs); cudaFree(eks); cudaFree(evs); cudaFree(cks); cudaFree(cvs);
        cudaFree(pidx); cudaFree(oidx); cudaFree(cidx);
    };
    run("all-miss", empty);
    run("partial-hit", prev);
    run("all-hit", cur);
    {
        // Second-history hit: prev0 holds some rows, prev1 holds the rest of the current set.
        std::vector<int32_t> p0, p1;
        for (size_t i = 0; i < cur.size(); ++i) (i % 2 ? p1 : p0).push_back(cur[i]);
        const int np0 = (int)p0.size(), np1 = (int)p1.size(), nc = (int)cur.size();
        int8_t *k0, *v0, *k1, *v1, *ek, *ev, *ck, *cv;
        uint16_t *ks0, *vs0, *ks1, *vs1, *eks, *evs, *cks, *cvs;
        int32_t *i0, *i1, *ci, *oi;
        auto alloc = [&](auto** ptr, size_t bytes) { CHECK(cudaMalloc((void**)ptr, bytes) == cudaSuccess, "alloc"); };
        alloc(&k0, (size_t)np0 * kv_dim); alloc(&v0, (size_t)np0 * kv_dim);
        alloc(&k1, (size_t)np1 * kv_dim); alloc(&v1, (size_t)np1 * kv_dim);
        alloc(&ek, (size_t)nc * kv_dim); alloc(&ev, (size_t)nc * kv_dim);
        alloc(&ck, (size_t)nc * kv_dim); alloc(&cv, (size_t)nc * kv_dim);
        alloc(&ks0, (size_t)np0 * sc * 2); alloc(&vs0, (size_t)np0 * sc * 2);
        alloc(&ks1, (size_t)np1 * sc * 2); alloc(&vs1, (size_t)np1 * sc * 2);
        alloc(&eks, (size_t)nc * sc * 2); alloc(&evs, (size_t)nc * sc * 2);
        alloc(&cks, (size_t)nc * sc * 2); alloc(&cvs, (size_t)nc * sc * 2);
        alloc(&i0, (size_t)np0 * 4); alloc(&i1, (size_t)np1 * 4);
        alloc(&ci, (size_t)nc * 4); alloc(&oi, (size_t)nc * 4);
        h2d(i0, p0); h2d(i1, p1); h2d(ci, cur);
        cuda::kv_gather_planar_q8(dmap, 0, i0, np0, k0, v0, ks0, vs0, kv_dim, kv_heads, 0);
        cuda::kv_gather_planar_q8(dmap, 0, i1, np1, k1, v1, ks1, vs1, kv_dim, kv_heads, 0);
        cuda::kv_gather_planar_q8(dmap, 0, ci, nc, ek, ev, eks, evs, kv_dim, kv_heads, 0);
        cuda::kv_gather_planar_q8_cached(dmap, 0, ci, nc, i0, np0, k0, v0, ks0, vs0,
                                         i1, np1, k1, v1, ks1, vs1, ck, cv, cks, cvs, oi,
                                         kv_dim, kv_heads, 0);
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "cached gather2 sync");
        auto a = d2h(ek, (size_t)nc * kv_dim), b = d2h(ck, (size_t)nc * kv_dim);
        auto va = d2h(ev, (size_t)nc * kv_dim), vb = d2h(cv, (size_t)nc * kv_dim);
        auto ksa = d2h(eks, (size_t)nc * sc), ksb = d2h(cks, (size_t)nc * sc);
        auto vsa = d2h(evs, (size_t)nc * sc), vsb = d2h(cvs, (size_t)nc * sc);
        CHECK(std::memcmp(a.data(), b.data(), a.size()) == 0 &&
                  std::memcmp(va.data(), vb.data(), va.size()) == 0 &&
                  std::memcmp(ksa.data(), ksb.data(), ksa.size() * 2) == 0 &&
                  std::memcmp(vsa.data(), vsb.data(), vsa.size() * 2) == 0,
              "cached gather two-history bit-identical");
        cudaFree(k0); cudaFree(v0); cudaFree(k1); cudaFree(v1); cudaFree(ek); cudaFree(ev);
        cudaFree(ck); cudaFree(cv); cudaFree(ks0); cudaFree(vs0); cudaFree(ks1); cudaFree(vs1);
        cudaFree(eks); cudaFree(evs); cudaFree(cks); cudaFree(cvs); cudaFree(i0); cudaFree(i1);
        cudaFree(ci); cudaFree(oi);
    }
    cudaFree(dmap);
    std::printf("cached q8 gather all-miss/partial-hit/all-hit bit-exact\n");
}

int main() {
    const int T = 17;
    run_attention_case(T, nullptr, "dense");
    std::vector<int32_t> sparse_idx = {16, 3, 0, 9, 1, 14, 7, 12, 2, 15, 4, 10, 5, 11, 6, 13, 8};
    run_attention_case(T, &sparse_idx, "sparse");
    test_selection_large();
    test_selection_tie();
    test_cached_q8_gather();
    if (g_fail) { std::printf("%d GPU op test(s) FAILED\n", g_fail); return 1; }
    std::printf("GPU op tests passed\n");
    return 0;
}
