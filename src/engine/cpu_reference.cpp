#include "cpu_reference.hpp"

#include "../model/ngram.hpp"
#include "../ggml/ggml_quant.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <exception>
#include <fstream>
#include <immintrin.h>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace xxq {

namespace {

constexpr float kInvSqrt128 = 0.08838834764831845f;

inline float hval(float x) { return f16_to_f32(f16_from_f32(x)); }
inline uint16_t hbits(float x) { return f16_from_f32(x); }
inline float fh(uint16_t b) { return f16_to_f32(b); }
inline float bfv(uint16_t b) { return bf16_to_f32(b); }
inline uint16_t bfb(float x) { return bf16_from_f32(x); }
inline uint16_t bf_rz(float x) {
    uint32_t u = f32_bits(x);
    return (uint16_t)(u >> 16);
}
inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float silu_f(float x) { return x / (1.0f + std::exp(-x)); }
inline float softplus_f(float x) {
    if (x > 20.0f) return x;
    return std::log1p(std::exp(x));
}

template <class Fn>
void parallel_for(int n, int threads, Fn&& fn) {
    if (n <= 0) return;
    int nt = std::max(1, std::min(threads, n));
    if (nt == 1) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    std::atomic<int> next{0};
    std::exception_ptr err;
    std::mutex err_mu;
    std::vector<std::thread> pool;
    pool.reserve(nt);
    for (int t = 0; t < nt; ++t) {
        pool.emplace_back([&]() {
            try {
                for (;;) {
                    int i = next.fetch_add(1, std::memory_order_relaxed);
                    if (i >= n) break;
                    fn(i);
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!err) err = std::current_exception();
            }
        });
    }
    for (auto& th : pool) th.join();
    if (err) std::rethrow_exception(err);
}

inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

inline __m256 load8_f16(const uint16_t* p) {
    __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_cvtph_ps(h);
}
inline __m256 load8_bf16(const uint16_t* p) {
    __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    __m256i u = _mm256_cvtepu16_epi32(h);
    return _mm256_castsi256_ps(_mm256_slli_epi32(u, 16));
}

float dot_f16(const uint16_t* w, const float* x, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 wv = load8_f16(w + i);
        __m256 xv = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(wv, xv, acc);
    }
    float s = hsum256(acc);
    for (; i < n; ++i) s += fh(w[i]) * x[i];
    return s;
}
float dot_bf16(const uint16_t* w, const float* x, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 wv = load8_bf16(w + i);
        __m256 xv = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(wv, xv, acc);
    }
    float s = hsum256(acc);
    for (; i < n; ++i) s += bfv(w[i]) * x[i];
    return s;
}
float dot_f32(const float* w, const float* x, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 wv = _mm256_loadu_ps(w + i);
        __m256 xv = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(wv, xv, acc);
    }
    float s = hsum256(acc);
    for (; i < n; ++i) s += w[i] * x[i];
    return s;
}

std::vector<float> load_half_vec(const ModelWeights& W, const TensorRef& t, int expected) {
    if (!t.valid) throw std::runtime_error("missing tensor for load_half_vec");
    int n = expected >= 0 ? expected : (int)(t.size / 2);
    if ((uint64_t)n * 2 != t.size) throw std::runtime_error("tensor size mismatch: " + t.name);
    auto raw = W.source.read_at(t.src_file, t.src_offset, t.size);
    std::vector<float> v(n);
    const uint16_t* h = reinterpret_cast<const uint16_t*>(raw.data());
    if (t.dtype == "F16") {
        for (int i = 0; i < n; ++i) v[i] = fh(h[i]);
    } else if (t.dtype == "BF16") {
        for (int i = 0; i < n; ++i) v[i] = bfv(h[i]);
    } else if (t.dtype == "F32") {
        std::memcpy(v.data(), raw.data(), (size_t)n * 4);
    } else {
        throw std::runtime_error("unsupported dtype " + t.dtype + " for " + t.name);
    }
    return v;
}

// Matrix-vector product against a raw checkpoint tensor [n_out, n_in] with fp32 accumulation.
std::vector<float> tensor_matvec2d(const ModelWeights& W, const TensorRef& t, const std::vector<float>& x,
                                   bool out_half, int threads) {
    if (!t.valid) throw std::runtime_error("missing tensor for matvec");
    if (t.shape.size() != 2) throw std::runtime_error("matvec tensor not 2-D: " + t.name);
    int nout = (int)t.shape[0], nin = (int)t.shape[1];
    if ((int)x.size() != nin) throw std::runtime_error("matvec input size mismatch: " + t.name);
    auto raw = W.source.read_at(t.src_file, t.src_offset, t.size);
    std::vector<float> y(nout);
    if (t.dtype == "F16" || t.dtype == "BF16") {
        const uint16_t* w = reinterpret_cast<const uint16_t*>(raw.data());
        parallel_for(nout, threads, [&](int o) {
            float a = (t.dtype == "F16") ? dot_f16(w + (size_t)o * nin, x.data(), nin)
                                         : dot_bf16(w + (size_t)o * nin, x.data(), nin);
            y[o] = out_half ? hval(a) : a;
        });
    } else if (t.dtype == "F32") {
        const float* w = reinterpret_cast<const float*>(raw.data());
        parallel_for(nout, threads, [&](int o) {
            float a = dot_f32(w + (size_t)o * nin, x.data(), nin);
            y[o] = out_half ? hval(a) : a;
        });
    } else {
        throw std::runtime_error("unsupported matvec dtype " + t.dtype);
    }
    return y;
}

const float* mul1_f32_table() {
    static const std::vector<float> tab = []() {
        std::vector<float> t(65536);
        const uint16_t* b = exl3::mul1_table_bits();
        for (int i = 0; i < 65536; ++i) t[i] = f16_to_f32(b[i]);
        return t;
    }();
    return tab.data();
}

struct PermRC {
    uint8_t row[256], col[256];
    PermRC() {
        for (int t = 0; t < 256; ++t) {
            row[t] = (uint8_t)(exl3::kPerm[t] >> 4);
            col[t] = (uint8_t)(exl3::kPerm[t] & 15);
        }
    }
};
const PermRC& perm_rc() {
    static const PermRC p;
    return p;
}

struct Exl3Loaded {
    std::vector<uint8_t> tr, su, sv;
    int kt = 0, nt = 0, words16 = 0, k2 = 0, n_in = 0, n_out = 0;
};

Exl3Loaded load_exl3_data(const ModelWeights& W, const Exl3Ref& r) {
    if (!r.valid) throw std::runtime_error("invalid EXL3 ref");
    Exl3Loaded d;
    d.kt = r.kt;
    d.nt = r.nt;
    d.words16 = r.words16;
    d.k2 = r.k2;
    d.n_in = r.n_in;
    d.n_out = r.n_out;
    if (d.n_in % 128 != 0 || d.n_out % 128 != 0)
        throw std::runtime_error("EXL3 dims must be multiples of 128");
    d.tr = W.source.read_at(r.src_file, r.src_trellis_off, r.trellis_bytes());
    d.su = W.source.read_at(r.src_file, r.src_suh_off, r.suh_bytes());
    d.sv = W.source.read_at(r.src_file, r.src_svh_off, r.svh_bytes());
    return d;
}

// EXL3 rotated-domain GEMV for a single row x (already exact half-valued floats where applicable).
// If rows != nullptr, only the requested output rows are computed and returned in rows order.
std::vector<float> exl3_gemv_rows(const ModelWeights& W, const Exl3Ref& r, const std::vector<float>& x,
                                  const std::vector<int64_t>* rows, bool out_half, int threads) {
    Exl3Loaded d = load_exl3_data(W, r);
    if ((int)x.size() != d.n_in) throw std::runtime_error("EXL3 GEMV input size mismatch");
    const uint16_t* suh = reinterpret_cast<const uint16_t*>(d.su.data());
    const uint16_t* svh = reinterpret_cast<const uint16_t*>(d.sv.data());
    const uint16_t* tr = reinterpret_cast<const uint16_t*>(d.tr.data());
    const float* codebook = mul1_f32_table();
    const PermRC& rc = perm_rc();

    // xh = half(H_k(x * suh) / sqrt(128)) per 128-input block
    std::vector<float> xh(d.n_in);
    for (int kb = 0; kb < d.n_in; kb += 128) {
        float tmp[128];
        for (int c = 0; c < 128; ++c) tmp[c] = x[kb + c] * fh(suh[kb + c]);
        cpuref::hadamard_plain(tmp, 128);
        for (int c = 0; c < 128; ++c) xh[kb + c] = hval(tmp[c] * kInvSqrt128);
    }

    const int total_blocks = d.n_out / 128;
    std::vector<float> y;
    std::vector<int> block_list;
    std::vector<std::vector<std::pair<int, int>>> by_block;
    bool subset = rows != nullptr;
    if (subset) {
        y.assign(rows->size(), 0.0f);
        by_block.resize(total_blocks);
        for (int i = 0; i < (int)rows->size(); ++i) {
            int64_t row = (*rows)[i];
            if (row < 0 || row >= d.n_out) throw std::runtime_error("logit row out of range");
            by_block[(int)(row / 128)].push_back({(int)(row % 128), i});
        }
        for (int b = 0; b < total_blocks; ++b)
            if (!by_block[b].empty()) block_list.push_back(b);
    } else {
        y.assign(d.n_out, 0.0f);
        block_list.resize(total_blocks);
        std::iota(block_list.begin(), block_list.end(), 0);
    }

    parallel_for((int)block_list.size(), threads, [&](int bi) {
        const int b = block_list[bi];
        float acc[128];
        std::memset(acc, 0, sizeof(acc));
        for (int kti = 0; kti < d.kt; ++kti) {
            const float* xr = xh.data() + (size_t)kti * 16;
            for (int j = 0; j < 8; ++j) {
                const uint16_t* tile =
                    tr + ((size_t)kti * d.nt + (size_t)b * 8 + j) * (size_t)d.words16;
                uint16_t st[256];
                exl3::tile_states(tile, d.k2, st);
                float* a = acc + 16 * j;
                for (int t = 0; t < 256; ++t) {
                    a[rc.col[t]] += xr[rc.row[t]] * codebook[st[t]];
                }
            }
        }
        cpuref::hadamard_plain(acc, 128);
        for (int c = 0; c < 128; ++c)
            acc[c] = (acc[c] * kInvSqrt128) * fh(svh[b * 128 + c]);
        if (subset) {
            for (auto& pr : by_block[b]) {
                float v = acc[pr.first];
                y[pr.second] = out_half ? hval(v) : v;
            }
        } else {
            float* yp = y.data() + (size_t)b * 128;
            for (int c = 0; c < 128; ++c) yp[c] = out_half ? hval(acc[c]) : acc[c];
        }
    });
    return y;
}

std::vector<float> linear_exl3(const ModelWeights& W, const Exl3Ref& r, const std::vector<float>& x,
                               bool out_half, int threads) {
    return exl3_gemv_rows(W, r, x, nullptr, out_half, threads);
}

std::vector<uint8_t> tensor_bytes(const ModelWeights& W, const TensorRef& t) {
    if (!t.valid) throw std::runtime_error("missing tensor " + t.name);
    if (t.host_blob) {
        auto it = W.source.raw_blobs.find(t.section + "/" + t.name);
        if (it == W.source.raw_blobs.end()) throw std::runtime_error("missing host blob " + t.name);
        return it->second;
    }
    return W.source.read_at(t.src_file, t.src_offset, (size_t)t.size);
}

// Matrix-vector product for any LinearWeight (EXL3, raw F16/BF16/F32, or GGML-quantized bytes).
std::vector<float> linear_matvec(const ModelWeights& W, const LinearWeight& w,
                                 const std::vector<float>& x, bool out_half, int threads) {
    if (w.is_exl3()) return exl3_gemv_rows(W, w.exl3, x, nullptr, out_half, threads);
    if ((int)x.size() != w.n_in) throw std::runtime_error("linear matvec input size mismatch: " + w.t.name);
    std::vector<float> y((size_t)w.n_out, 0.0f);
    auto raw = tensor_bytes(W, w.t);
    if (w.is_raw()) {
        if ((int)raw.size() != w.n_in * w.n_out * (w.t.dtype == "F32" ? 4 : 2))
            throw std::runtime_error("raw linear size mismatch: " + w.t.name);
        if (w.t.dtype == "F32") {
            const float* wf = reinterpret_cast<const float*>(raw.data());
            parallel_for(w.n_out, threads, [&](int o) {
                float a = dot_f32(wf + (size_t)o * w.n_in, x.data(), w.n_in);
                y[(size_t)o] = out_half ? hval(a) : a;
            });
        } else {
            const uint16_t* wh = reinterpret_cast<const uint16_t*>(raw.data());
            const bool bf = w.t.dtype == "BF16";
            parallel_for(w.n_out, threads, [&](int o) {
                float a = bf ? dot_bf16(wh + (size_t)o * w.n_in, x.data(), w.n_in)
                             : dot_f16(wh + (size_t)o * w.n_in, x.data(), w.n_in);
                y[(size_t)o] = out_half ? hval(a) : a;
            });
        }
        return y;
    }
    if (w.is_ggml()) {
        const int type = w.t.ggml_type;
        const int be = ggml::type_block_elems(type);
        if (be <= 0 || raw.size() < (size_t)w.n_out * ggml::row_bytes(type, (uint64_t)w.n_in))
            throw std::runtime_error("ggml linear size mismatch: " + w.t.name);
        const size_t rowb = (size_t)ggml::row_bytes(type, (uint64_t)w.n_in);
        parallel_for(w.n_out, threads, [&](int o) {
            std::vector<float> wr((size_t)w.n_in);
            ggml::dequant_row(type, raw.data() + (size_t)o * rowb, (size_t)w.n_in, wr.data());
            float a = 0.0f;
            for (int i = 0; i < w.n_in; ++i) a = std::fma(wr[(size_t)i], x[(size_t)i], a);
            y[(size_t)o] = out_half ? hval(a) : a;
        });
        return y;
    }
    throw std::runtime_error("unsupported linear weight kind");
}

// Standard grouped RMSNorm (norm.cu order): y = (x * (weight_row + bias)) * rsqrt(mean(x^2)+eps).
// Weight rows are cycled by row % groups. Output is fp32 or half-rounded values as floats.
void rms_norm_rows(const float* x, int rows, int dim, const std::vector<float>& w, int groups,
                   float bias, float eps, bool out_half, std::vector<float>& y) {
    y.resize((size_t)rows * dim);
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t)r * dim;
        float sum = 0.0f;
        for (int d = 0; d < dim; ++d) sum += xr[d] * xr[d];
        float rmf = 1.0f / std::sqrt(sum / (float)dim + eps);
        const float* wr = w.data() + (size_t)(r % groups) * dim;
        float* yr = y.data() + (size_t)r * dim;
        for (int d = 0; d < dim; ++d) {
            float v = (xr[d] * (wr[d] + bias)) * rmf;
            yr[d] = out_half ? hval(v) : v;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// RoPE helpers (NEOX partial rotary, accurate sin/cos matching rope.cu sincos_accurate)
// ---------------------------------------------------------------------------------------------

void rope_sincos(int64_t pos, const std::vector<float>& inv_freq, float* sin_out, float* cos_out) {
    const int half = (int)inv_freq.size();
    for (int i = 0; i < half; ++i) {
        float x = inv_freq[i] * (float)pos;
        float k = std::rint(x * 0.15915494309189535f);
        float r = std::fma(-k, 6.28318548202514648f, x);
        r = std::fma(-k, -1.74845553e-7f, r);
        sin_out[i] = std::sin(r);
        cos_out[i] = std::cos(r);
    }
}

void apply_rope_half_bits(std::vector<uint16_t>& x, int n_heads, int head_dim, int rotary_dim,
                          int64_t pos, const std::vector<float>& inv_freq) {
    const int half = rotary_dim / 2;
    std::vector<float> sn(half), cs(half);
    rope_sincos(pos, inv_freq, sn.data(), cs.data());
    for (int h = 0; h < n_heads; ++h) {
        uint16_t* base = x.data() + (size_t)h * head_dim;
        for (int i = 0; i < half; ++i) {
            float v1 = fh(base[i]);
            float v2 = fh(base[i + half]);
            float c = cs[i], s = sn[i];
            base[i] = hbits(v1 * c - v2 * s);
            base[i + half] = hbits(v2 * c + v1 * s);
        }
    }
}

// Main attention fused q/k RMSNorm + partial NEOX rope (rope.cu order):
// norm stores half((x * rmf) * (w + bias)) then rope reads half values and stores half.
void rmsnorm_rope_half_bits(std::vector<uint16_t>& x, int n_heads, int head_dim, int rotary_dim,
                            const std::vector<float>& w, float bias, float eps, int64_t pos,
                            const std::vector<float>& inv_freq) {
    for (int h = 0; h < n_heads; ++h) {
        uint16_t* base = x.data() + (size_t)h * head_dim;
        float sum = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            float v = fh(base[d]);
            sum += v * v;
        }
        float rmf = 1.0f / std::sqrt(sum / (float)head_dim + eps);
        for (int d = 0; d < head_dim; ++d) {
            float v = (fh(base[d]) * rmf) * (w[d] + bias);
            base[d] = hbits(v);
        }
    }
    apply_rope_half_bits(x, n_heads, head_dim, rotary_dim, pos, inv_freq);
}

// Separate RMSNorm (norm.cu order) producing half bit patterns, followed by no rope here.
void rmsnorm_to_half_bits(const std::vector<float>& x, int rows, int dim, const std::vector<float>& w,
                          int groups, float bias, float eps, std::vector<uint16_t>& bits) {
    std::vector<float> tmp;
    rms_norm_rows(x.data(), rows, dim, w, groups, bias, eps, true, tmp);
    bits.resize(tmp.size());
    for (size_t i = 0; i < tmp.size(); ++i) bits[i] = hbits(tmp[i]);
}

// ---------------------------------------------------------------------------------------------
// GatedResidual (site form / final combine-less mixer)
// ---------------------------------------------------------------------------------------------

void gated_residual_mix(const ModelWeights& W, const HCWeights& hc,
                        const std::vector<float>& streams, int H, int D, float eps, int threads,
                        std::vector<float>& post, std::vector<float>& mixed) {
    const int hc_dim = H * D;
    std::vector<float> norm_w = load_half_vec(W, hc.hc_norm, hc_dim);
    for (float& v : norm_w) v += 1.0f;

    std::vector<float> normed(hc_dim);
    for (int h = 0; h < H; ++h) {
        const float* xr = streams.data() + (size_t)h * D;
        const float* wr = norm_w.data() + (size_t)h * D;
        float sum = 0.0f;
        for (int d = 0; d < D; ++d) sum += xr[d] * xr[d];
        float rmf = 1.0f / std::sqrt(sum / (float)D + eps);
        float* nr = normed.data() + (size_t)h * D;
        for (int d = 0; d < D; ++d) nr[d] = (xr[d] * rmf) * wr[d];
    }

    // down: [rank, H*D] F16 -> fp32
    auto dm = linear_matvec(W, hc.down, normed, false, threads);
    const int rank = (int)dm.size();
    std::vector<float> t(rank);
    for (int i = 0; i < rank; ++i) {
        float v = dm[i] / (float)H;
        t[i] = silu_f(v);
    }
    // up: [H*D, rank] F16 -> fp32
    auto g = linear_matvec(W, hc.up, t, false, threads);
    std::vector<float> wgate(hc_dim);
    for (int i = 0; i < hc_dim; ++i) wgate[i] = sigmoid_f(g[i]);

    std::vector<float> mf(D, 0.0f);
    for (int h = 0; h < H; ++h) {
        const float* nr = normed.data() + (size_t)h * D;
        const float* wr = wgate.data() + (size_t)h * D;
        for (int d = 0; d < D; ++d) mf[d] += wr[d] * nr[d];
    }
    mixed.resize(D);
    for (int d = 0; d < D; ++d) mixed[d] = hval(mf[d] / (float)H);

    if (hc.use_combine) {
        auto dinj = linear_matvec(W, hc.inject, normed, false, threads);
        post.resize(H);
        for (int h = 0; h < H; ++h) post[h] = 2.0f * sigmoid_f(dinj[h] / (float)H);
    } else {
        post.clear();
    }
}

void apply_streams(std::vector<float>& streams, const std::vector<float>& post, int H, int D,
                   const std::vector<float>& y) {
    for (int h = 0; h < H; ++h) {
        float ph = post[h];
        float* sr = streams.data() + (size_t)h * D;
        for (int d = 0; d < D; ++d) sr[d] += ph * y[d];
    }
}

// ---------------------------------------------------------------------------------------------
// PLE
// ---------------------------------------------------------------------------------------------

void ple_forward(const ModelWeights& W, CpuRefPleState& state,
                 std::vector<float>& streams, int H, int D, float eps, int64_t token, int threads) {
    const ModelConfig& cfg = W.cfg;
    const int ple_dim = cfg.ple_embed_dim;
    const int num_heads = (int)W.ple.aux.head_bias.size() / 128;
    const int head_dim = 128;
    const int K = 4;  // trellis row K from cfg: row_bytes 66 => (33-1)*16/128 = 4
    if (num_heads != 16 || ple_dim != num_heads * head_dim)
        throw std::runtime_error("PLE head geometry mismatch");
    if (W.source.ple_row_bytes != 66) throw std::runtime_error("PLE unsupported row bytes");

    int64_t hist[3] = {state.ids[0], state.ids[1], token};
    std::vector<int64_t> uids;
    cpuref::ngram_uids(hist, cfg.ngram_size, cfg.heads_per_ngram,
                       W.ple.aux.layer_multipliers.data(), W.ple.aux.head_offsets.data(),
                       W.ple.aux.head_vocab_sizes.data(), cfg.eos_token_id, uids);

    std::vector<uint16_t> emb_bits((size_t)ple_dim);
    std::vector<uint16_t> words(W.source.ple_row_bytes / 2);
    for (int h = 0; h < num_heads; ++h) {
        int64_t uid = uids[h];
        uint64_t shard = (uint64_t)uid / W.source.ple_rows_per_shard;
        uint64_t row = (uint64_t)uid % W.source.ple_rows_per_shard;
        W.source.read_at(W.source.ple_file, words.data(), words.size() * 2,
                         W.source.ple_row_offset((int)shard, row));
        std::vector<uint16_t> row_out;
        cpuref::decode_ple_row(words.data(), W.ple.aux.head_bias.data() + (size_t)h * head_dim,
                               head_dim, K, row_out);
        std::memcpy(emb_bits.data() + (size_t)h * head_dim, row_out.data(), row_out.size() * 2);
    }
    // Update id state after hashing.
    state.ids[0] = state.ids[1];
    state.ids[1] = token;

    std::vector<float> emb(ple_dim);
    for (int i = 0; i < ple_dim; ++i) emb[i] = fh(emb_bits[i]);

    auto key = tensor_matvec2d(W, W.ple.key_proj, emb, true, threads);      // [H*D] half
    auto value = tensor_matvec2d(W, W.ple.value_proj, emb, true, threads);  // [D] half

    auto norm_key_w = load_half_vec(W, W.ple.norm_key, H * D);
    auto norm_query_w = load_half_vec(W, W.ple.norm_query, H * D);
    auto norm_conv_w = load_half_vec(W, W.ple.norm_conv, H * D);

    std::vector<float> key_n;
    rms_norm_rows(key.data(), H, D, norm_key_w, H, 1.0f, eps, false, key_n);
    std::vector<float> query_n;
    rms_norm_rows(streams.data(), H, D, norm_query_w, H, 1.0f, eps, false, query_n);

    const float gate_scale = 1.0f / std::sqrt((float)D);
    std::vector<float> gate(H);
    for (int h = 0; h < H; ++h) {
        float dot = 0.0f;
        const float* kr = key_n.data() + (size_t)h * D;
        const float* qr = query_n.data() + (size_t)h * D;
        for (int d = 0; d < D; ++d) dot += kr[d] * qr[d];
        gate[h] = dot * gate_scale;
    }

    std::vector<float> gated((size_t)H * D);
    for (int h = 0; h < H; ++h) {
        float g = gate[h];
        float a = std::sqrt(std::fmax(std::fabs(g), 1e-6f));
        float ss = g > 0.0f ? a : (g < 0.0f ? -a : 0.0f);
        float s = sigmoid_f(ss);
        float* gr = gated.data() + (size_t)h * D;
        for (int d = 0; d < D; ++d) gr[d] = s * value[d];
    }

    std::vector<float> normed;
    rms_norm_rows(gated.data(), H, D, norm_conv_w, H, 1.0f, eps, true, normed);

    auto conv_w = load_half_vec(W, W.ple.conv1d, H * D * cfg.ple_conv_kernel_size);
    const int win = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
    if ((int)state.conv_state.size() != H * D * win)
        throw std::runtime_error("PLE conv state size mismatch");

    std::vector<float> delta((size_t)H * D);
    for (int c = 0; c < H * D; ++c) {
        uint16_t* st = state.conv_state.data() + (size_t)c * win;
        float acc = 0.0f;
        acc = std::fma(fh(st[0]), conv_w[(size_t)c * 4 + 0], acc);
        acc = std::fma(fh(st[3]), conv_w[(size_t)c * 4 + 1], acc);
        acc = std::fma(fh(st[6]), conv_w[(size_t)c * 4 + 2], acc);
        for (int j = 0; j < win - 1; ++j) st[j] = st[j + 1];
        uint16_t nb = hbits(normed[c]);
        st[win - 1] = nb;
        acc = std::fma(fh(nb), conv_w[(size_t)c * 4 + 3], acc);
        float conv_out = silu_f(acc);
        delta[c] = gated[c] + conv_out;
    }
    for (int i = 0; i < H * D; ++i) streams[i] += delta[i];
}

// ---------------------------------------------------------------------------------------------
// GDN (linear_attention) layer
// ---------------------------------------------------------------------------------------------

void gdn_forward(const ModelWeights& W, const LayerWeights& lw, CpuRefLayerState& ls,
                 const std::vector<float>& x_half, int threads, std::vector<float>& out) {
    const ModelConfig& cfg = W.cfg;
    const int nk = cfg.linear_num_key_heads;      // 16
    const int nv = cfg.linear_num_value_heads;    // 32
    const int kd = cfg.linear_key_head_dim;       // 128
    const int vd = cfg.linear_value_head_dim;     // 128
    const int kdim = nk * kd, vdim = nv * vd;
    const int conv_dim = 2 * kdim + vdim;
    const int H = W.cfg.hidden_size;
    const int qkv_n = 2 * kdim + vdim;
    if (qkv_n != lw.gdn.in_qkv.n_out) throw std::runtime_error("GDN qkv projection width mismatch");

    // Projections. The decode path consumes the fp32 qkv projection directly in the causal conv
    // (the conv state stores bf16-rounded inputs and the conv output is bf16); z, b, a are fp32.
    auto qkv = linear_matvec(W, lw.gdn.in_qkv, x_half, false, threads);

    auto z = linear_matvec(W, lw.gdn.in_z, x_half, false, threads);
    auto b = tensor_matvec2d(W, lw.gdn.in_b, x_half, false, threads);
    auto a = tensor_matvec2d(W, lw.gdn.in_a, x_half, false, threads);

    auto a_log_w = load_half_vec(W, lw.gdn.a_log, nv);
    auto dt_bias_w = load_half_vec(W, lw.gdn.dt_bias, nv);

    std::vector<float> beta(nv), g(nv);
    for (int h = 0; h < nv; ++h) {
        uint16_t bb = bfb(sigmoid_f(b[h]));
        beta[h] = bfv(bb);
        g[h] = -softplus_f(a[h] + dt_bias_w[h]) * std::exp(a_log_w[h]);
    }

    // Causal depthwise conv (kernel 4, bf16 weights/state/output, fp32 fma + silu -> bf16).
    auto conv_w = load_half_vec(W, lw.gdn.conv1d, conv_dim * cfg.linear_conv_kernel_dim);
    if ((int)ls.conv_state.size() != conv_dim * 4) throw std::runtime_error("GDN conv state size mismatch");
    std::vector<uint16_t> conv_bits(conv_dim);
    for (int c = 0; c < conv_dim; ++c) {
        uint16_t* st = ls.conv_state.data() + (size_t)c * 4;
        uint16_t old1 = st[1], old2 = st[2], old3 = st[3];
        float xcur = qkv[c];  // fp32 projection output enters the conv directly
        float win[4] = {bfv(old1), bfv(old2), bfv(old3), xcur};
        float acc = 0.0f;
        for (int k = 0; k < 4; ++k) acc = std::fma(conv_w[(size_t)c * 4 + k], win[k], acc);
        acc *= sigmoid_f(acc);
        conv_bits[c] = bfb(acc);
        st[0] = old1;
        st[1] = old2;
        st[2] = old3;
        st[3] = bfb(xcur);
    }

    const int group = nv / nk;
    const float scale = 1.0f / std::sqrt((float)kd);
    const size_t head_state_elems = (size_t)kd * vd;
    if (ls.gdn_state.size() != (size_t)nv * head_state_elems)
        throw std::runtime_error("GDN recycled state size mismatch");
    std::vector<uint16_t> core_out((size_t)nv * vd);
    std::vector<float> st((size_t)kd * vd), dot1(vd), veff(vd), outv(vd);
    std::vector<float> qn(kd), kn(kd);

    for (int vh = 0; vh < nv; ++vh) {
        int kh = vh / group;
        const uint16_t* qbits = conv_bits.data() + (size_t)kh * kd;
        const uint16_t* kbits = conv_bits.data() + (size_t)kdim + (size_t)kh * kd;
        const uint16_t* vbits = conv_bits.data() + (size_t)(2 * kdim) + (size_t)vh * vd;

        float sumq = 0.0f, sumk = 0.0f;
        for (int d = 0; d < kd; ++d) {
            float qv = bfv(qbits[d]);
            float kv = bfv(kbits[d]);
            sumq += qv * qv;
            sumk += kv * kv;
        }
        float rmq = 1.0f / std::sqrt(sumq + 1e-6f);
        float rmk = 1.0f / std::sqrt(sumk + 1e-6f);
        for (int d = 0; d < kd; ++d) {
            qn[d] = bfv(qbits[d]) * rmq;
            kn[d] = bfv(kbits[d]) * rmk;
        }

        uint16_t* state_bits = ls.gdn_state.data() + (size_t)vh * head_state_elems;
        for (size_t i = 0; i < st.size(); ++i) st[i] = fh(state_bits[i]);

        float gh = std::exp(g[vh]);
        float bh = beta[vh];
        std::fill(dot1.begin(), dot1.end(), 0.0f);
        for (int k = 0; k < kd; ++k) {
            float kk = kn[k];
            const float* srow = st.data() + (size_t)k * vd;
            for (int v = 0; v < vd; ++v) dot1[v] += kk * srow[v];
        }
        for (int v = 0; v < vd; ++v) veff[v] = bfv(vbits[v]) - dot1[v] * gh;

        std::fill(outv.begin(), outv.end(), 0.0f);
        for (int k = 0; k < kd; ++k) {
            float kk = kn[k];
            float qk = qn[k];
            float* srow = st.data() + (size_t)k * vd;
            uint16_t* brow = state_bits + (size_t)k * vd;
            for (int v = 0; v < vd; ++v) {
                float upd = (kk * veff[v]) * bh;
                float ns = srow[v] * gh + upd;
                srow[v] = ns;
                brow[v] = hbits(ns);
                outv[v] += qk * ns;
            }
        }
        uint16_t* ob = core_out.data() + (size_t)vh * vd;
        for (int v = 0; v < vd; ++v) ob[v] = bf_rz(outv[v] * scale);
    }

    // Sigmoid-gated RMSNorm over each value head (shared weight [vd], BF16, bias 0).
    auto norm_w = load_half_vec(W, lw.gdn.norm, vd);
    std::vector<uint16_t> norm_bits((size_t)nv * vd);
    for (int vh = 0; vh < nv; ++vh) {
        const uint16_t* xb = core_out.data() + (size_t)vh * vd;
        const float* zv = z.data() + (size_t)vh * vd;
        float sum = 0.0f;
        for (int d = 0; d < vd; ++d) {
            float xv = bfv(xb[d]);
            sum += xv * xv;
        }
        float rmf = 1.0f / std::sqrt(sum / (float)vd + cfg.rms_norm_eps);
        uint16_t* nb = norm_bits.data() + (size_t)vh * vd;
        for (int d = 0; d < vd; ++d) {
            float xv = bfv(xb[d]);
            float y = ((xv * norm_w[d]) * rmf) * sigmoid_f(zv[d]);
            nb[d] = hbits(y);
        }
    }
    std::vector<float> norm_f((size_t)nv * vd);
    for (size_t i = 0; i < norm_f.size(); ++i) norm_f[i] = fh(norm_bits[i]);

    out = linear_matvec(W, lw.gdn.out_proj, norm_f, false, threads);
    (void)H;
}

// ---------------------------------------------------------------------------------------------
// QSA (full_attention) layer
// ---------------------------------------------------------------------------------------------

void qsa_forward(const ModelWeights& W, const LayerWeights& lw, CpuRefLayerState& ls,
                 const std::vector<float>& x_half, int64_t pos, int threads,
                 const std::vector<float>& inv_freq, std::vector<float>& out) {
    const ModelConfig& cfg = W.cfg;
    const int H = cfg.hidden_size;
    const int head_dim = cfg.head_dim;             // 256
    const int q_heads = cfg.num_attention_heads;   // 16
    const int kv_heads = cfg.num_key_value_heads;  // 2
    const int qdim = q_heads * head_dim;           // 4096
    const int kvdim = kv_heads * head_dim;         // 512
    const int ih = cfg.indexer_n_heads;            // 4
    const int id = cfg.indexer_head_dim;           // 128
    const int cr = cfg.indexer_compress_ratio;     // 4
    const int block_topk = cfg.indexer_block_topk; // 512
    const float eps = cfg.rms_norm_eps;

    auto q_norm_w = load_half_vec(W, lw.qsa.q_norm, head_dim);
    auto k_norm_w = load_half_vec(W, lw.qsa.k_norm, head_dim);
    auto q_ln_w = load_half_vec(W, lw.qsa.q_layernorm, id);
    auto k_ln_w = load_half_vec(W, lw.qsa.k_layernorm, id);

    // --- indexer planes ----------------------------------------------------------------
    auto qk = linear_matvec(W, lw.qsa.index_qk, x_half, true, threads);  // [5*128] half
    std::vector<uint16_t> raw_k_bits(id);
    for (int d = 0; d < id; ++d) raw_k_bits[d] = hbits(qk[(size_t)ih * id + d]);

    std::vector<uint16_t> q_idx_bits((size_t)ih * id);
    {
        std::vector<float> q_part(qk.begin(), qk.begin() + (size_t)ih * id);
        std::vector<uint16_t> qb;
        rmsnorm_to_half_bits(q_part, ih, id, q_ln_w, 1, 1.0f, eps, qb);
        q_idx_bits = qb;
        apply_rope_half_bits(q_idx_bits, ih, id, cfg.rotary_dim, pos, inv_freq);
    }

    // append raw key; rebuild completed pool if this token finishes a 4-token block
    const size_t expect_raw = (size_t)pos * id;
    if (ls.raw_k.size() != expect_raw) throw std::runtime_error("QSA raw_k cache length mismatch");
    ls.raw_k.insert(ls.raw_k.end(), raw_k_bits.begin(), raw_k_bits.end());
    if ((pos + 1) % cr == 0) {
        size_t start = (size_t)(pos + 1 - cr) * id;
        std::vector<uint16_t> mean_bits(id);
        for (int d = 0; d < id; ++d) {
            float sum = 0.0f;
            for (int j = 0; j < cr; ++j) sum += fh(ls.raw_k[start + (size_t)j * id + d]);
            mean_bits[d] = hbits(sum / (float)cr);
        }
        std::vector<float> mean_f(id);
        for (int d = 0; d < id; ++d) mean_f[d] = fh(mean_bits[d]);
        std::vector<uint16_t> pool_bits;
        rmsnorm_to_half_bits(mean_f, 1, id, k_ln_w, 1, 1.0f, eps, pool_bits);
        apply_rope_half_bits(pool_bits, 1, id, cfg.rotary_dim, pos + 1 - cr, inv_freq);
        ls.pooled.insert(ls.pooled.end(), pool_bits.begin(), pool_bits.end());
    }

    // --- main projections --------------------------------------------------------------
    auto qg = linear_matvec(W, lw.qsa.q_proj, x_half, true, threads);  // interleaved q/g
    auto kp = linear_matvec(W, lw.qsa.k_proj, x_half, true, threads);
    auto vp = linear_matvec(W, lw.qsa.v_proj, x_half, true, threads);

    std::vector<uint16_t> qbits((size_t)qdim), gbits((size_t)qdim);
    for (int h = 0; h < q_heads; ++h) {
        const int src = h * 2 * head_dim;
        for (int d = 0; d < head_dim; ++d) {
            qbits[(size_t)h * head_dim + d] = hbits(qg[src + d]);
            gbits[(size_t)h * head_dim + d] = hbits(qg[src + head_dim + d]);
        }
    }
    std::vector<uint16_t> kbits(kvdim), vbits(kvdim);
    for (int i = 0; i < kvdim; ++i) {
        kbits[i] = hbits(kp[i]);
        vbits[i] = hbits(vp[i]);
    }
    rmsnorm_rope_half_bits(qbits, q_heads, head_dim, cfg.rotary_dim, q_norm_w, 1.0f, eps, pos, inv_freq);
    rmsnorm_rope_half_bits(kbits, kv_heads, head_dim, cfg.rotary_dim, k_norm_w, 1.0f, eps, pos, inv_freq);

    if (ls.k_cache.size() != (size_t)pos * kvdim) throw std::runtime_error("QSA k cache length mismatch");
    ls.k_cache.insert(ls.k_cache.end(), kbits.begin(), kbits.end());
    ls.v_cache.insert(ls.v_cache.end(), vbits.begin(), vbits.end());

    // --- token selection ---------------------------------------------------------------
    std::vector<int> tokens;
    const int64_t visible = pos + 1;
    const bool sparse = visible > cfg.indexer_sparse_threshold;
    if (!sparse) {
        tokens.resize((size_t)visible);
        std::iota(tokens.begin(), tokens.end(), 0);
    } else {
        int64_t nb = visible / cr;
        if ((int64_t)(ls.pooled.size() / id) != nb)
            throw std::runtime_error("QSA pooled plane length mismatch");
        cpuref::qsa_select_tokens_bits(q_idx_bits, ls.pooled, nb, visible, cr, ih, id, block_topk,
                                       tokens);
    }

    // --- attention ---------------------------------------------------------------------
    const int group = q_heads / kv_heads;
    const float sm_scale = 1.0f / std::sqrt((float)head_dim);
    std::vector<uint16_t> o_bits((size_t)qdim);
    std::vector<float> qf(head_dim), logits(tokens.size()), probs(tokens.size()), acc(head_dim);
    for (int h = 0; h < q_heads; ++h) {
        int kvh = h / group;
        for (int d = 0; d < head_dim; ++d) qf[d] = fh(qbits[(size_t)h * head_dim + d]);
        float maxlog = -1e30f;
        for (size_t ti = 0; ti < tokens.size(); ++ti) {
            int t = tokens[ti];
            const uint16_t* kb = ls.k_cache.data() + (size_t)t * kvdim + (size_t)kvh * head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) dot += qf[d] * fh(kb[d]);
            float lg = dot * sm_scale;
            logits[ti] = lg;
            if (lg > maxlog) maxlog = lg;
        }
        float sum = 0.0f;
        for (size_t ti = 0; ti < tokens.size(); ++ti) {
            float e = std::exp(logits[ti] - maxlog);
            probs[ti] = e;
            sum += e;
        }
        float inv = 1.0f / sum;
        std::fill(acc.begin(), acc.end(), 0.0f);
        for (size_t ti = 0; ti < tokens.size(); ++ti) {
            float p = probs[ti] * inv;
            int t = tokens[ti];
            const uint16_t* vb = ls.v_cache.data() + (size_t)t * kvdim + (size_t)kvh * head_dim;
            for (int d = 0; d < head_dim; ++d) acc[d] += p * fh(vb[d]);
        }
        uint16_t* ob = o_bits.data() + (size_t)h * head_dim;
        const uint16_t* gb = gbits.data() + (size_t)h * head_dim;
        for (int d = 0; d < head_dim; ++d) {
            float oh = fh(hbits(acc[d]));
            float gf = fh(gb[d]);
            ob[d] = hbits(oh * sigmoid_f(gf));
        }
    }
    std::vector<float> of((size_t)qdim);
    for (size_t i = 0; i < of.size(); ++i) of[i] = fh(o_bits[i]);

    out = linear_matvec(W, lw.qsa.o_proj, of, false, threads);
    (void)H;
}

// ---------------------------------------------------------------------------------------------
// MoE + shared expert
// ---------------------------------------------------------------------------------------------

void silu_mul_half(const std::vector<float>& gate, const std::vector<float>& up,
                   std::vector<float>& act) {
    act.resize(gate.size());
    for (size_t i = 0; i < gate.size(); ++i) {
        float g = gate[i];
        float u = up[i];
        float e = hval(std::exp(-g));
        float s = hval(1.0f + e);
        float r = hval(1.0f / s);
        float silu = hval(g * r);
        act[i] = hval(silu * u);
    }
}

void moe_forward(const ModelWeights& W, int layer_idx, const LayerWeights& lw,
                 const std::vector<float>& x_half, int threads, std::vector<float>& out,
                 std::vector<int32_t>* sel_out = nullptr) {
    const ModelConfig& cfg = W.cfg;
    const int H = cfg.hidden_size;
    const int I = cfg.moe_intermediate_size;
    const int E = cfg.num_experts;
    const int K = cfg.num_experts_per_tok;

    auto logits = tensor_matvec2d(W, lw.moe.gate, x_half, false, threads);
    if ((int)logits.size() != E) throw std::runtime_error("router logits size mismatch");

    std::vector<int> sel;
    std::vector<float> rw;
    cpuref::moe_route_logits(logits, K, sel, rw);
    if (sel_out) {
        sel_out->resize(sel.size());
        for (size_t k = 0; k < sel.size(); ++k) (*sel_out)[k] = (int32_t)sel[k];
    }

    std::vector<float> routed(H, 0.0f);
    for (int k = 0; k < K; ++k) {
        Exl3Ref rg = W.expert_exl3(layer_idx, sel[k], "gate");
        Exl3Ref ru = W.expert_exl3(layer_idx, sel[k], "up");
        Exl3Ref rd = W.expert_exl3(layer_idx, sel[k], "down");
        auto gy = linear_exl3(W, rg, x_half, true, threads);
        auto uy = linear_exl3(W, ru, x_half, true, threads);
        if ((int)gy.size() != I || (int)uy.size() != I) throw std::runtime_error("expert width mismatch");
        std::vector<float> act;
        silu_mul_half(gy, uy, act);
        auto dy = linear_exl3(W, rd, act, false, threads);
        float wgt = rw[k];
        for (int d = 0; d < H; ++d) routed[d] += wgt * dy[d];
    }

    // Shared expert gate (F16 raw weight [1,H]) and GatedMLP.
    auto sg_logit = tensor_matvec2d(W, lw.moe.shared_gate, x_half, false, threads);
    float sg = sigmoid_f(sg_logit[0]);
    auto sgy = linear_matvec(W, lw.moe.shared.gate, x_half, true, threads);
    auto suy = linear_matvec(W, lw.moe.shared.up, x_half, true, threads);
    std::vector<float> sact;
    silu_mul_half(sgy, suy, sact);
    auto sdown = linear_matvec(W, lw.moe.shared.down, sact, false, threads);

    out.resize(H);
    for (int d = 0; d < H; ++d) out[d] = routed[d] + sdown[d] * sg;
}

// ---------------------------------------------------------------------------------------------
// One block attention sublayer dispatch
// ---------------------------------------------------------------------------------------------

struct LayerWork {
    // Buffers reused across calls
    std::vector<float> post, mixed, attn_out, mlp_out;
};

}  // namespace

// ---------------------------------------------------------------------------------------------
// Exposed helpers
// ---------------------------------------------------------------------------------------------

namespace cpuref {

void hadamard_plain(float* v, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = i; j < i + len; ++j) {
                float a = v[j], b = v[j + len];
                v[j] = a + b;
                v[j + len] = a - b;
            }
        }
    }
}

void ngram_uids(const int64_t history[3], int ngram_size, int heads_per_ngram,
                const int64_t* mult, const int64_t* offsets, const int64_t* sizes,
                int64_t eos, std::vector<int64_t>& uids) {
    xxq::ngram::compute_uids(history, ngram_size, heads_per_ngram, mult, offsets, sizes, eos,
                             uids);
}

void qsa_select_tokens_bits(const std::vector<uint16_t>& q_idx_bits,
                            const std::vector<uint16_t>& pooled_bits, int64_t nb,
                            int64_t visible, int cr, int ih, int id, int block_topk,
                            std::vector<int>& tokens) {
    tokens.clear();
    if ((int64_t)q_idx_bits.size() < (int64_t)ih * id) throw std::runtime_error("q_idx_bits size");
    if ((int64_t)pooled_bits.size() < nb * id) throw std::runtime_error("pooled_bits size");
    if (nb <= 0) return;
    std::vector<float> qf((size_t)ih * id), pf((size_t)id), scores((size_t)nb);
    for (int h = 0; h < ih; ++h)
        for (int d = 0; d < id; ++d) qf[(size_t)h * id + d] = fh(q_idx_bits[(size_t)h * id + d]);
    const float index_scale = 1.0f / std::sqrt((float)id);
    for (int64_t j = 0; j < nb; ++j) {
        const uint16_t* pb = pooled_bits.data() + (size_t)j * id;
        for (int d = 0; d < id; ++d) pf[(size_t)d] = fh(pb[d]);
        float s = 0.0f;
        for (int h = 0; h < ih; ++h) {
            float dot = 0.0f;
            const float* qr = qf.data() + (size_t)h * id;
            for (int d = 0; d < id; ++d) dot += qr[d] * pf[(size_t)d];
            s += std::fmax(dot, 0.0f);
        }
        scores[(size_t)j] = s * index_scale;
    }
    int ksel = (int)std::min<int64_t>(block_topk, nb);
    std::vector<int64_t> idx((size_t)nb);
    std::iota(idx.begin(), idx.end(), 0);
    auto cmp = [&](int64_t a, int64_t b) {
        float sa = scores[(size_t)a], sb = scores[(size_t)b];
        if (sa != sb) return sa > sb;
        return a < b;
    };
    if (ksel < (int)nb)
        std::partial_sort(idx.begin(), idx.begin() + ksel, idx.end(), cmp);
    else
        std::sort(idx.begin(), idx.end(), cmp);
    idx.resize((size_t)ksel);
    std::sort(idx.begin(), idx.end());  // ascending token order
    for (int64_t j : idx) {
        for (int k = 0; k < cr; ++k) {
            int64_t t = j * cr + k;
            if (t < visible) tokens.push_back((int)t);
        }
    }
    for (int64_t t = nb * cr; t < visible; ++t) tokens.push_back((int)t);
}

void moe_route_logits(const std::vector<float>& logits, int K, std::vector<int>& sel,
                      std::vector<float>& weights_half) {
    const int E = (int)logits.size();
    if (K <= 0 || K > E) throw std::runtime_error("moe_route_logits: bad K");
    std::vector<int> idx((size_t)E);
    std::iota(idx.begin(), idx.end(), 0);
    auto cmp = [&](int a, int b) {
        if (logits[a] != logits[b]) return logits[a] > logits[b];
        return a < b;
    };
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), cmp);
    sel.assign(idx.begin(), idx.begin() + K);
    float maxlog = logits[0];
    for (int e = 1; e < E; ++e) if (logits[e] > maxlog) maxlog = logits[e];
    std::vector<float> ex((size_t)K);
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        ex[(size_t)k] = std::exp(logits[sel[k]] - maxlog);
        sum += ex[(size_t)k];
    }
    sum += 1e-20f;
    weights_half.resize((size_t)K);
    for (int k = 0; k < K; ++k)
        weights_half[(size_t)k] = f16_to_f32(f16_from_f32(ex[(size_t)k] / sum));
}

void gated_residual_mix_ref(const ModelWeights& W, const HCWeights& hc,
                            const std::vector<float>& streams, int H, int D, float eps, int threads,
                            std::vector<float>& post, std::vector<float>& mixed) {
    gated_residual_mix(W, hc, streams, H, D, eps, threads, post, mixed);
}

void decode_ple_row(const uint16_t* words, const uint16_t* head_bias, int row_dim, int K,
                    std::vector<uint16_t>& out_bits) {
    xxq::ngram::decode_row(words, head_bias, row_dim, K, out_bits);
}

}  // namespace cpuref

// ---------------------------------------------------------------------------------------------
// CpuReference
// ---------------------------------------------------------------------------------------------

CpuReference::CpuReference(const ModelWeights& w, int threads) : W_(w), threads_(threads) {
    if (threads_ <= 0) {
        unsigned hc = std::thread::hardware_concurrency();
        threads_ = (int)std::max(1u, std::min(hc ? hc : 1u, 8u));
    }
    H_ = W_.cfg.hc_count;
    D_ = W_.cfg.hidden_size;
    const int half = W_.cfg.rotary_dim / 2;
    inv_freq_.resize(half);
    for (int i = 0; i < half; ++i) {
        inv_freq_[i] = (float)(1.0 / std::pow(W_.cfg.rope_theta, (2.0 * i) / (double)W_.cfg.rotary_dim));
    }
}

void CpuReference::reset(CpuRefSession& st) const {
    const ModelConfig& cfg = W_.cfg;
    st.cache_len = 0;
    st.layers.clear();
    st.layers.resize(cfg.num_hidden_layers);
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        CpuRefLayerState& ls = st.layers[i];
        ls.is_full = W_.layers[i].is_full;
        if (!ls.is_full) {
            int conv_dim = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim +
                           cfg.linear_num_value_heads * cfg.linear_value_head_dim;
            ls.conv_state.assign((size_t)conv_dim * cfg.linear_conv_kernel_dim, 0);
            ls.gdn_state.assign((size_t)cfg.linear_num_value_heads * cfg.linear_key_head_dim *
                                    cfg.linear_value_head_dim,
                                0);
        } else {
            ls.k_cache.clear();
            ls.v_cache.clear();
            ls.raw_k.clear();
            ls.pooled.clear();
        }
    }
    if (W_.has_ple) {
        int hc_dim = H_ * D_;
        int win = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
        st.ple.conv_state.assign((size_t)hc_dim * win, 0);
        st.ple.ids[0] = cfg.eos_token_id;
        st.ple.ids[1] = cfg.eos_token_id;
    }
}

CpuRefResult CpuReference::forward(CpuRefSession& st, int64_t token, const CpuRefOptions& opt) const {
    const ModelConfig& cfg = W_.cfg;
    if (st.layers.size() != (size_t)cfg.num_hidden_layers) reset(st);
    if (token < 0 || token >= cfg.vocab_size) throw std::runtime_error("token id out of range");
    const int64_t pos = st.cache_len;

    CpuRefResult res;
    if (opt.trace) {
        res.trace.enabled = true;
        res.trace.layers.resize(cfg.num_hidden_layers);
    }

    std::vector<float> streams((size_t)H_ * D_);
    {
        auto emb = W_.embed_row(token);
        for (int h = 0; h < H_; ++h)
            std::memcpy(streams.data() + (size_t)h * D_, emb.data(), (size_t)D_ * sizeof(float));
        if (opt.trace) res.trace.embed = emb;
    }

    std::vector<float> post, mixed;
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        if (W_.has_ple && cfg.ple_before_layer(i)) {
            ple_forward(W_, st.ple, streams, H_, D_, (float)cfg.rms_norm_eps, token, threads_);
            if (opt.trace) res.trace.streams_ple = streams;
        }
        const LayerWeights& lw = W_.layers[i];
        CpuRefLayerState& ls = st.layers[i];
        CpuRefLayerTrace* lt = opt.trace ? &res.trace.layers[i] : nullptr;

        if (opt.trace && i == 0 && !W_.has_ple) res.trace.streams_ple = streams;

        gated_residual_mix(W_, lw.attn_hc, streams, H_, D_, (float)cfg.rms_norm_eps, threads_,
                           post, mixed);
        if (lt) {
            lt->attn_in = mixed;
            lt->attn_post = post;
        }

        std::vector<float> attn_out;
        if (!lw.is_full) {
            gdn_forward(W_, lw, ls, mixed, threads_, attn_out);
        } else {
            qsa_forward(W_, lw, ls, mixed, pos, threads_, inv_freq_, attn_out);
        }
        if (lt) lt->attn_out = attn_out;
        apply_streams(streams, post, H_, D_, attn_out);

        gated_residual_mix(W_, lw.mlp_hc, streams, H_, D_, (float)cfg.rms_norm_eps, threads_,
                           post, mixed);
        if (lt) {
            lt->mlp_in = mixed;
            lt->mlp_post = post;
        }
        std::vector<float> mlp_out;
        moe_forward(W_, i, lw, mixed, threads_, mlp_out, lt ? &lt->moe_sel : nullptr);
        if (lt) lt->mlp_out = mlp_out;
        apply_streams(streams, post, H_, D_, mlp_out);
        if (lt) lt->streams = streams;

        if (opt.stop_after_layer == i) {
            return res;
        }
    }

    std::vector<float> final_mixed;
    gated_residual_mix(W_, W_.mixer, streams, H_, D_, (float)cfg.rms_norm_eps, threads_, post,
                       final_mixed);
    if (opt.trace) res.trace.final_mixed = final_mixed;

    if (opt.compute_logits) {
        if (W_.lm_head.is_exl3()) {
            if (opt.logits_subset.empty()) {
                res.logits = linear_exl3(W_, W_.lm_head.exl3, final_mixed, true, threads_);
            } else {
                res.logits = exl3_gemv_rows(W_, W_.lm_head.exl3, final_mixed, &opt.logits_subset, true,
                                            threads_);
                res.logits_rows = opt.logits_subset;
            }
        } else {
            auto full = linear_matvec(W_, W_.lm_head, final_mixed, true, threads_);
            if (opt.logits_subset.empty()) {
                res.logits = std::move(full);
            } else {
                res.logits.resize(opt.logits_subset.size());
                for (size_t i = 0; i < opt.logits_subset.size(); ++i) {
                    const int64_t id = opt.logits_subset[i];
                    if (id < 0 || id >= (int64_t)full.size())
                        throw std::runtime_error("logits subset row out of range");
                    res.logits[i] = full[(size_t)id];
                }
                res.logits_rows = opt.logits_subset;
            }
        }
    }
    st.cache_len++;
    return res;
}

CpuRefResult CpuReference::forward_tokens(CpuRefSession& st, const std::vector<int64_t>& tokens,
                                          const CpuRefOptions& opt) const {
    if (tokens.empty()) throw std::runtime_error("forward_tokens: empty token list");
    CpuRefResult res;
    for (size_t i = 0; i < tokens.size(); ++i) {
        CpuRefOptions o = opt;
        if (i + 1 != tokens.size()) {
            o.compute_logits = false;
            o.trace = false;
        }
        res = forward(st, tokens[i], o);
    }
    return res;
}

void save_cpu_ref_trace(const std::string& path, int64_t token, const ModelConfig& cfg,
                        const CpuRefResult& res) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open trace output: " + path);
    const char magic[8] = {'X', 'X', 'Q', 'R', 'E', 'F', '0', '1'};
    f.write(magic, 8);
    auto w_i32 = [&](int32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
    auto w_i64 = [&](int64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); };
    auto w_fv = [&](const std::vector<float>& v) {
        f.write(reinterpret_cast<const char*>(v.data()), (std::streamsize)(v.size() * sizeof(float)));
    };
    const int32_t n_layers = res.trace.enabled ? (int32_t)res.trace.layers.size() : 0;
    const int32_t D = cfg.hidden_size;
    const int32_t H = cfg.hc_count;
    const int32_t n_logits = (int32_t)res.logits.size();
    const int32_t has_final = res.trace.enabled && !res.trace.final_mixed.empty() ? 1 : 0;
    const int32_t has_rows = res.logits_rows.empty() ? 0 : 1;
    const int32_t moe_k = cfg.num_experts_per_tok;
    w_i64(token);
    w_i32(n_layers);
    w_i32(D);
    w_i32(H);
    w_i32(n_logits);
    w_i32(has_final);
    w_i32(has_rows);
    w_i32(moe_k);
    if (has_rows)
        for (int32_t i = 0; i < n_logits; ++i) w_i64(res.logits_rows[(size_t)i]);
    if (res.trace.enabled) {
        w_fv(res.trace.embed);
        w_fv(res.trace.streams_ple);
        for (int32_t i = 0; i < n_layers; ++i) {
            const auto& lt = res.trace.layers[i];
            // Empty traces (if stopped early) are written as zero-filled arrays of the same size.
            auto wf = [&](const std::vector<float>& v, size_t expect) {
                std::vector<float> z;
                const std::vector<float>* p = &v;
                if (v.size() != expect) {
                    z.assign(expect, 0.0f);
                    p = &z;
                }
                w_fv(*p);
            };
            wf(lt.attn_in, (size_t)D);
            wf(lt.attn_post, (size_t)H);
            wf(lt.attn_out, (size_t)D);
            wf(lt.mlp_in, (size_t)D);
            wf(lt.mlp_post, (size_t)H);
            wf(lt.mlp_out, (size_t)D);
            {
                std::vector<int32_t> z((size_t)moe_k, -1);
                const int32_t* sp = z.data();
                if (lt.moe_sel.size() == z.size()) sp = lt.moe_sel.data();
                f.write(reinterpret_cast<const char*>(sp), (std::streamsize)((size_t)moe_k * 4));
            }
            wf(lt.streams, (size_t)H * D);
        }
        if (has_final) w_fv(res.trace.final_mixed);
    }
    if (n_logits > 0) w_fv(res.logits);
    if (!f) throw std::runtime_error("failed writing trace output");
}

}  // namespace xxq
