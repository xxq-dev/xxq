// CPU reference unit + smoke tests.
// usage: xxq-test-cpu-ref [pack_dir]
// Without pack_dir runs fast synthetic unit tests; with pack_dir also exercises real GatedResidual,
// PLE, GDN, QSA dense/sparse and MoE paths on the packed checkpoint.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#include "../src/engine/cpu_reference.hpp"

using namespace xxq;

static int g_fail = 0;
#define CHECK(cond, ...)                                              \
    do {                                                              \
        if (!(cond)) {                                                \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);          \
            std::printf(__VA_ARGS__);                                 \
            std::printf("\n");                                        \
            ++g_fail;                                                 \
        }                                                             \
    } while (0)

static uint16_t hbits(float x) { return f16_from_f32(x); }
static float fh(uint16_t b) { return f16_to_f32(b); }

static float rms_val(const std::vector<float>& v) {
    double s = 0;
    for (float x : v) s += (double)x * x;
    return v.empty() ? 0.0f : (float)std::sqrt(s / (double)v.size());
}
static bool all_finite(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}

static void test_hadamard() {
    for (int n : {8, 128}) {
        std::vector<float> x(n);
        for (int i = 0; i < n; ++i) x[i] = std::sin(i * 0.37f + 0.1f);
        std::vector<float> y = x;
        cpuref::hadamard_plain(y.data(), n);
        cpuref::hadamard_plain(y.data(), n);
        double maxd = 0;
        for (int i = 0; i < n; ++i) maxd = std::max(maxd, (double)std::fabs(y[i] - n * x[i]));
        CHECK(maxd < 1e-4, "hadamard involution n=%d maxd=%g", n, maxd);
    }
    std::vector<float> e(128, 0.0f);
    e[0] = 1.0f;
    cpuref::hadamard_plain(e.data(), 128);
    for (int i = 0; i < 128; ++i) CHECK(e[i] == 1.0f, "hadamard delta");
}

static void test_ngram() {
    // Synthetic hash tables: 16 heads of sizes 100 (head 0..7 bigram, 8..15 trigram).
    int64_t mult[3] = {0, 0, 0};
    int64_t offs[16], sizes[16];
    for (int h = 0; h < 16; ++h) { offs[h] = h * 1000; sizes[h] = 997; }
    const int64_t eos = 99;
    std::vector<int64_t> u;

    auto arr = [](int64_t a, int64_t b, int64_t c) { return std::vector<int64_t>{a, b, c}; };
    // current token only
    mult[0] = 1;
    {
        auto h = arr(eos, eos, 5);
        cpuref::ngram_uids(h.data(), 3, 8, mult, offs, sizes, eos, u);
    }
    for (int h = 0; h < 16; ++h) CHECK(u[h] == 5 + offs[h], "ngram tok-only h=%d got %lld", h, (long long)u[h]);

    // bigram shifts: second position
    mult[0] = 0; mult[1] = 1;
    {
        auto h = arr(eos, eos, 5);
        cpuref::ngram_uids(h.data(), 3, 8, mult, offs, sizes, eos, u);
    }
    for (int h = 0; h < 8; ++h) CHECK(u[h] == eos + offs[h], "bigram start eos h=%d", h);
    {
        auto h = arr(7, 9, 5);
        cpuref::ngram_uids(h.data(), 3, 8, mult, offs, sizes, eos, u);
    }
    for (int h = 0; h < 8; ++h) CHECK(u[h] == 9 + offs[h], "bigram normal h=%d", h);
    {
        auto h = arr(eos, 9, 5);
        cpuref::ngram_uids(h.data(), 3, 8, mult, offs, sizes, eos, u);
    }
    for (int h = 0; h < 8; ++h) CHECK(u[h] == 9 + offs[h], "bigram after eos h=%d", h);
    {
        auto h = arr(7, eos, 5);
        cpuref::ngram_uids(h.data(), 3, 8, mult, offs, sizes, eos, u);
    }
    for (int h = 0; h < 8; ++h) CHECK(u[h] == eos + offs[h], "bigram crossing eos h=%d", h);

    // trigram shifts: third position; heads 8..15
    mult[0] = 0; mult[1] = 0; mult[2] = 1;
    {
        auto h = arr(7, 9, 5);
        cpuref::ngram_uids(h.data(), 3, 8, mult, offs, sizes, eos, u);
    }
    for (int h = 8; h < 16; ++h) CHECK(u[h] == 7 + offs[h], "trigram normal h=%d got %lld", h, (long long)u[h]);
    {
        auto h = arr(eos, 9, 5);
        cpuref::ngram_uids(h.data(), 3, 8, mult, offs, sizes, eos, u);
    }
    for (int h = 8; h < 16; ++h) CHECK(u[h] == eos + offs[h], "trigram after eos h=%d", h);
    {
        auto h = arr(7, eos, 5);
        cpuref::ngram_uids(h.data(), 3, 8, mult, offs, sizes, eos, u);
    }
    for (int h = 8; h < 16; ++h) CHECK(u[h] == eos + offs[h], "trigram crossing eos h=%d", h);

    // mixed wraparound / remainder sign behavior with large multipliers
    int64_t mult2[3] = {23703573157769LL, 20109073645365LL, 8052911324071LL};
    int64_t offs2[16], sizes2[16];
    for (int h = 0; h < 16; ++h) {
        offs2[h] = h * 10000000LL + h * 37;
        sizes2[h] = 10000019LL + h * 2;
    }
    {
        int64_t h[3] = {12, 34, 56};
        cpuref::ngram_uids(h, 3, 8, mult2, offs2, sizes2, 248044, u);
    }
    uint64_t m2 = (uint64_t)56 * (uint64_t)mult2[0] ^ (uint64_t)34 * (uint64_t)mult2[1];
    uint64_t m3 = m2 ^ (uint64_t)12 * (uint64_t)mult2[2];
    for (int h = 0; h < 8; ++h) {
        int64_t rem = (int64_t)m2 % sizes2[h];
        if (rem < 0) rem += sizes2[h];
        CHECK(u[h] == rem + offs2[h], "ngram wrap bigram h=%d", h);
    }
    for (int h = 8; h < 16; ++h) {
        int64_t rem = (int64_t)m3 % sizes2[h];
        if (rem < 0) rem += sizes2[h];
        CHECK(u[h] == rem + offs2[h], "ngram wrap trigram h=%d", h);
    }
}

static void test_ple_row() {
    uint16_t words[33];
    words[0] = hbits(0.375f);
    uint32_t lcg = 0x1234567u;
    for (int i = 1; i < 33; ++i) {
        lcg = lcg * 1664525u + 1013904223u;
        words[i] = (uint16_t)(lcg >> 16);
    }
    uint16_t bias[128];
    for (int i = 0; i < 128; ++i) bias[i] = hbits((float)((i % 17) - 8) * 0.03125f);

    std::vector<uint16_t> out;
    cpuref::decode_ple_row(words, bias, 128, 4, out);
    CHECK(out.size() == 128, "ple row size");
    // Independent bit-array decoding.
    uint8_t bits[512];
    for (int b = 0; b < 512; ++b) bits[b] = (uint8_t)((words[1 + (b >> 4)] >> (b & 15)) & 1);
    const uint16_t* cb = exl3::mul1_table_bits();
    const float scale = fh(words[0]);
    int mismatches = 0;
    for (int i = 0; i < 128; ++i) {
        uint32_t state = 0;
        for (int m = 0; m < 16; ++m) {
            int pos = ((i - m / 4) % 128 + 128) % 128;
            int bp = pos * 4 + (m & 3);
            state |= (uint32_t)bits[bp] << m;
        }
        float v = fh(cb[state]) * scale + fh(bias[i]);
        uint16_t exp = hbits(v);
        if (exp != out[i]) ++mismatches;
    }
    CHECK(mismatches == 0, "ple row decode mismatches=%d", mismatches);
    CHECK(all_finite([&]() { std::vector<float> f(128); for (int i = 0; i < 128; ++i) f[i] = fh(out[i]); return f; }()),
          "ple row non-finite");
}

static void test_moe_route() {
    std::vector<int> sel;
    std::vector<float> w;
    std::vector<float> logits = {0.0f, 5.0f, 5.0f, 1.0f, 5.0f, -1.0f, 2.0f, 2.0f};
    cpuref::moe_route_logits(logits, 2, sel, w);
    CHECK(sel.size() == 2 && sel[0] == 1 && sel[1] == 2, "moe tie select got %d,%d",
          sel.size() > 0 ? sel[0] : -1, sel.size() > 1 ? sel[1] : -1);
    CHECK(std::fabs(w[0] - 0.5f) < 1e-6f && std::fabs(w[1] - 0.5f) < 1e-6f, "moe weights %g %g", w[0], w[1]);

    std::vector<float> logits2(256);
    for (int e = 0; e < 256; ++e) logits2[e] = std::sin(e * 0.7f) * 2.0f + (e % 5) * 0.1f;
    cpuref::moe_route_logits(logits2, 8, sel, w);
    CHECK(sel.size() == 8, "moe sel size");
    bool sorted = true;
    for (int k = 1; k < 8; ++k) {
        if (logits2[sel[k]] > logits2[sel[k - 1]] ||
            (logits2[sel[k]] == logits2[sel[k - 1]] && sel[k] <= sel[k - 1])) sorted = false;
    }
    CHECK(sorted, "moe top-k order");
    float sw = 0;
    for (int k = 0; k < 8; ++k) {
        sw += w[k];
        CHECK(fh(hbits(w[k])) == w[k], "moe weight half repr");
    }
    CHECK(sw > 0.99f && sw < 1.01f, "moe weight sum %g", sw);
}

static void test_qsa_select() {
    const int ih = 1, id = 4, cr = 4, block_topk = 2;
    std::vector<uint16_t> q((size_t)ih * id, hbits(0.0f));
    q[0] = hbits(1.0f);
    // blocks: b0 key0=1, b1=5, b2=4, b3=5
    std::vector<uint16_t> pooled(16, hbits(0.0f));
    pooled[0 * 4 + 0] = hbits(1.0f);
    pooled[1 * 4 + 0] = hbits(5.0f);
    pooled[2 * 4 + 0] = hbits(4.0f);
    pooled[3 * 4 + 0] = hbits(5.0f);
    std::vector<int> tokens;
    int64_t visible = 17, nb = 4;  // tail token 16
    cpuref::qsa_select_tokens_bits(q, pooled, nb, visible, cr, ih, id, block_topk, tokens);
    std::vector<int> expect = {4, 5, 6, 7, 12, 13, 14, 15, 16};
    CHECK(tokens == expect, "qsa select top2 tokens mismatch (size %zu)", tokens.size());

    // tie between blocks 1 and 3 with block_topk=1 -> lower index 1
    cpuref::qsa_select_tokens_bits(q, pooled, nb, visible, cr, ih, id, 1, tokens);
    std::vector<int> expect2 = {4, 5, 6, 7, 16};
    CHECK(tokens == expect2, "qsa select tie tokens mismatch");

    // tail with two partial tokens
    visible = 18;
    cpuref::qsa_select_tokens_bits(q, pooled, nb, visible, cr, ih, id, 2, tokens);
    std::vector<int> expect3 = {4, 5, 6, 7, 12, 13, 14, 15, 16, 17};
    CHECK(tokens == expect3, "qsa select tail tokens mismatch");

    // fewer blocks than topk selects all complete blocks
    visible = 10;  // nb=2 complete blocks + tail 8,9
    cpuref::qsa_select_tokens_bits(q, pooled, 2, visible, cr, ih, id, 8, tokens);
    std::vector<int> expect4 = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    CHECK(tokens == expect4, "qsa select all blocks");
}

static void test_gated_residual(const ModelWeights& W) {
    const int H = W.cfg.hc_count, D = W.cfg.hidden_size;
    const float eps = (float)W.cfg.rms_norm_eps;
    for (int site = 0; site < 2; ++site) {
        const HCWeights& hc = site == 0 ? W.layers[0].attn_hc : W.layers[0].mlp_hc;
        std::vector<float> zero((size_t)H * D, 0.0f), post, mixed;
        cpuref::gated_residual_mix_ref(W, hc, zero, H, D, eps, 2, post, mixed);
        CHECK(post.size() == (size_t)H, "hc post size");
        for (int h = 0; h < H; ++h) CHECK(std::fabs(post[h] - 1.0f) < 1e-6f, "hc zero post[%d]=%g", h, post[h]);
        CHECK(mixed.size() == (size_t)D, "hc mixed size");
        for (float v : mixed) CHECK(v == 0.0f, "hc zero mixed nonzero");

        std::vector<float> streams((size_t)H * D);
        uint32_t st = 0x9e3779b9u;
        for (float& v : streams) {
            st = st * 1664525u + 1013904223u;
            v = ((float)(st >> 8) / 16777216.0f - 0.5f) * 2.0f;
        }
        std::vector<float> p1, m1, p2, m2;
        cpuref::gated_residual_mix_ref(W, hc, streams, H, D, eps, 4, p1, m1);
        std::vector<float> streams2 = streams;
        for (float& v : streams2) v *= 2.0f;
        cpuref::gated_residual_mix_ref(W, hc, streams2, H, D, eps, 4, p2, m2);
        CHECK(all_finite(m1) && all_finite(p1), "hc non-finite");
        double l2 = 0, ref = 0, l2p = 0;
        for (int d = 0; d < D; ++d) {
            double diff = (double)m1[d] - m2[d];
            l2 += diff * diff;
            ref += (double)m1[d] * m1[d];
        }
        for (int h = 0; h < H; ++h) {
            CHECK(p1[h] > 0.0f && p1[h] < 2.0f, "hc post range %g", p1[h]);
            double dp = (double)p1[h] - p2[h];
            l2p += dp * dp;
        }
        double rel = std::sqrt(l2 / (ref + 1e-12));
        double relp = std::sqrt(l2p / 4.0);
        CHECK(rel < 2e-3, "hc scale invariance rel=%g", rel);
        CHECK(relp < 2e-3, "hc post scale invariance diff=%g", relp);
        for (float v : m1) CHECK(fh(hbits(v)) == v, "hc mixed not half representable");
    }
}

static std::vector<uint16_t> fill_random_half(size_t n, uint32_t seed, float scale) {
    std::vector<uint16_t> v(n);
    uint32_t st = seed;
    for (size_t i = 0; i < n; ++i) {
        st = st * 1664525u + 1013904223u;
        float x = ((float)(st >> 8) / 16777216.0f - 0.5f) * 2.0f * scale;
        v[i] = hbits(x);
    }
    return v;
}

static void test_real_forward(const ModelWeights& W) {
    const ModelConfig& cfg = W.cfg;
    CpuReference ref(W, 4);
    CpuRefSession sess;
    ref.reset(sess);

    // One-token subset logits forward with tracing.
    CpuRefOptions opt;
    opt.compute_logits = true;
    opt.trace = true;
    opt.logits_subset = {0, 123, 5000, 248319};
    int64_t tok = 5;
    auto res = ref.forward(sess, tok, opt);
    CHECK(res.logits.size() == 4, "subset logits size %zu", res.logits.size());
    for (float v : res.logits) CHECK(std::isfinite(v), "logits finite");
    CHECK(sess.cache_len == 1, "cache_len %lld", (long long)sess.cache_len);

    CHECK(res.trace.enabled && res.trace.layers.size() == (size_t)cfg.num_hidden_layers, "trace layers");
    CHECK(res.trace.embed.size() == (size_t)cfg.hidden_size &&
              res.trace.embed == W.embed_row(tok), "embed trace mismatch");
    CHECK(res.trace.streams_ple.size() == (size_t)cfg.hc_count * cfg.hidden_size, "streams_ple size");
    CHECK(res.trace.final_mixed.size() == (size_t)cfg.hidden_size, "final_mixed size");
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        const auto& lt = res.trace.layers[i];
        CHECK(lt.attn_in.size() == (size_t)cfg.hidden_size &&
                  lt.attn_out.size() == (size_t)cfg.hidden_size &&
                  lt.mlp_in.size() == (size_t)cfg.hidden_size &&
                  lt.mlp_out.size() == (size_t)cfg.hidden_size &&
                  lt.streams.size() == (size_t)cfg.hc_count * cfg.hidden_size &&
                  lt.attn_post.size() == (size_t)cfg.hc_count,
              "layer %d trace sizes", i);
        CHECK(all_finite(lt.attn_out) && all_finite(lt.mlp_out) && all_finite(lt.streams), "layer %d non-finite", i);
    }
    CHECK(all_finite(res.trace.final_mixed), "final mixed non-finite");

    // PLE state: ids advanced, conv state populated, output delta nonzero.
    CHECK(sess.ple.ids[0] == cfg.eos_token_id && sess.ple.ids[1] == tok, "PLE ids state");
    bool ple_conv_nonzero = false;
    for (uint16_t h : sess.ple.conv_state) if (h != 0) { ple_conv_nonzero = true; break; }
    CHECK(ple_conv_nonzero, "PLE conv state empty");
    double sple_diff = 0.0;
    auto emb = W.embed_row(tok);
    for (int h = 0; h < cfg.hc_count; ++h)
        for (int d = 0; d < cfg.hidden_size; ++d)
            sple_diff += std::fabs((double)res.trace.streams_ple[(size_t)h * cfg.hidden_size + d] - emb[d]);
    CHECK(sple_diff > 1e-3, "PLE did not perturb streams (diff=%g)", sple_diff);

    // GDN layer 0 state populated; QSA layer 3 dense path populated caches/raw keys.
    bool gdn_conv_nz = false, gdn_state_nz = false;
    for (uint16_t h : sess.layers[0].conv_state) if (h != 0) { gdn_conv_nz = true; break; }
    for (uint16_t h : sess.layers[0].gdn_state) if (h != 0) { gdn_state_nz = true; break; }
    CHECK(gdn_conv_nz && gdn_state_nz, "GDN state not populated");
    CHECK(sess.layers[3].raw_k.size() == 128, "QSA raw_k size %zu", sess.layers[3].raw_k.size());
    CHECK(sess.layers[3].k_cache.size() == 512 && sess.layers[3].v_cache.size() == 512, "QSA kv size");
    CHECK(sess.layers[3].pooled.empty(), "QSA pooled should be empty at pos 0");

    // Second token: memoryless smoke, cache_len increments.
    CpuRefOptions opt2;
    opt2.compute_logits = false;
    opt2.trace = false;
    ref.forward(sess, tok + 1, opt2);
    CHECK(sess.cache_len == 2, "cache_len2");
    CHECK(sess.layers[3].raw_k.size() == 256, "QSA raw_k2");

    // Sparse QSA smoke: prefilled planes at pos=2051 trigger the >2051 sparse path.
    CpuRefSession sp;
    ref.reset(sp);
    const int64_t pos = 2051;
    sp.cache_len = pos;
    const int kvdim = cfg.num_key_value_heads * cfg.head_dim;
    const int id = cfg.indexer_head_dim;
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        if (!W.layers[i].is_full) continue;
        auto& ls = sp.layers[i];
        ls.raw_k = fill_random_half((size_t)pos * id, 100u + i, 0.05f);
        ls.pooled = fill_random_half((size_t)(pos / 4) * id, 200u + i, 0.05f);
        ls.k_cache = fill_random_half((size_t)pos * kvdim, 300u + i, 0.05f);
        ls.v_cache = fill_random_half((size_t)pos * kvdim, 400u + i, 0.05f);
    }
    CpuRefOptions opt3;
    opt3.compute_logits = false;
    opt3.trace = true;
    auto res3 = ref.forward(sp, 7, opt3);
    CHECK(sp.cache_len == pos + 1, "sparse cache_len");
    CHECK(sp.layers[3].raw_k.size() == (size_t)(pos + 1) * id, "sparse raw_k grew");
    CHECK(sp.layers[3].pooled.size() == (size_t)((pos + 1) / 4) * id, "sparse pooled grew");
    CHECK(sp.layers[3].k_cache.size() == (size_t)(pos + 1) * kvdim, "sparse kv grew");
    CHECK(all_finite(res3.trace.layers[3].attn_out) && rms_val(res3.trace.layers[3].attn_out) > 0.0f,
          "sparse QSA attn_out");
    std::printf("real forward smoke: layer3 sparse attn_out rms=%.6g\n",
                rms_val(res3.trace.layers[3].attn_out));

    // Logits subset path must equal the full-vocab path on the same token.
    {
        std::vector<float> sub = res.logits;
        std::vector<int64_t> rows = opt.logits_subset;
        CpuRefSession sess2;
        ref.reset(sess2);
        CpuRefOptions of;
        of.compute_logits = true;
        of.trace = false;
        auto full = ref.forward(sess2, tok, of);
        CHECK(full.logits.size() == (size_t)cfg.vocab_size, "full logits size");
        for (size_t i = 0; i < rows.size(); ++i) {
            float a = sub[i], b = full.logits[(size_t)rows[i]];
            CHECK(a == b, "subset logit mismatch row=%lld sub=%g full=%g", (long long)rows[i], a, b);
        }
        std::printf("subset/full logits bit-match: rows=%zu\n", rows.size());
    }
}

int main(int argc, char** argv) {
    test_hadamard();
    test_ngram();
    test_ple_row();
    test_moe_route();
    test_qsa_select();
    if (argc > 1) {
        try {
            ModelWeights W;
            W.open(argv[1]);
            test_gated_residual(W);
            test_real_forward(W);
        } catch (const std::exception& e) {
            std::printf("FAIL exception: %s\n", e.what());
            return 2;
        }
    }
    if (g_fail) {
        std::printf("%d CPU reference test(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("CPU reference tests passed\n");
    return 0;
}
