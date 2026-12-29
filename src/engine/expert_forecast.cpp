#include "expert_forecast.hpp"
#include "../quant/fp16.hpp"
#include "engine_log.hpp"
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <unordered_map>

namespace xxq {

namespace {
constexpr char kTraceMagic[8] = {'X', 'X', 'Q', 'T', 'R', 'C', '1', '\0'};
constexpr uint32_t kTraceVersion = 1;
constexpr char kModelMagic[8] = {'X', 'X', 'Q', 'F', '1', '\0', '\0', '\0'};
constexpr uint32_t kModelVersion = 2;
constexpr int kNEma = 5;
constexpr int kNRanges = 4;
constexpr int kAgeCap = 4096;
constexpr int64_t kReqAgeCap = 65536;
constexpr float kRangeLen[4] = {1.0f, 3.0f, 12.0f, 48.0f};

static inline float hsum_m256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, lo);
    lo = _mm_add_ss(lo, shuf);
    return _mm_cvtss_f32(lo);
}

static inline float dot_f32(const float* a, const float* b, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    float s = hsum_m256(acc);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

static inline float sigmoid_fast(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

template <typename T>
static bool read_pod(const uint8_t* data, size_t len, size_t& pos, T& out) {
    if (pos + sizeof(T) > len) return false;
    std::memcpy(&out, data + pos, sizeof(T));
    pos += sizeof(T);
    return true;
}

}  // namespace

TraceWriter::~TraceWriter() { close(); }

bool TraceWriter::open(const std::string& path, int n_layers, int n_experts, int top_k,
                       int hidden_dim, bool dump_prefill) {
    close();
    if (path.empty() || n_layers <= 0 || n_experts <= 0 || n_experts > 256 || top_k <= 0 ||
        hidden_dim <= 0) {
        return false;
    }
    FILE* fp = std::fopen(path.c_str(), "ab");
    if (!fp) {
        log_warn("trace writer: cannot open %s for append", path.c_str());
        return false;
    }
    std::fseek(fp, 0, SEEK_END);
    if (std::ftell(fp) == 0) {
        uint32_t hdr[6] = {
            kTraceVersion,
            (uint32_t)n_layers,
            (uint32_t)n_experts,
            (uint32_t)top_k,
            (uint32_t)hidden_dim,
            0u,
        };
        if (std::fwrite(kTraceMagic, 1, 8, fp) != 8 || std::fwrite(hdr, 4, 6, fp) != 6) {
            log_warn("trace writer: failed writing header to %s", path.c_str());
            std::fclose(fp);
            return false;
        }
    }
    fp_ = fp;
    n_layers_ = n_layers;
    n_experts_ = n_experts;
    top_k_ = top_k;
    hidden_dim_ = hidden_dim;
    dump_prefill_ = dump_prefill;
    zero_hidden_.assign((size_t)hidden_dim, 0);
    log_info("trace writer: opened %s (layers=%d experts=%d k=%d hidden=%d prefill=%d)",
             path.c_str(), n_layers_, n_experts_, top_k_, hidden_dim_, dump_prefill_ ? 1 : 0);
    return true;
}

void TraceWriter::close() {
    if (fp_) {
        std::fflush(fp_);
        std::fclose(fp_);
        fp_ = nullptr;
    }
}

uint16_t TraceWriter::float_to_f16(float f) { return f16_from_f32(f); }

void TraceWriter::write_record(int32_t rows, int32_t accepted, bool new_request,
                               const uint16_t* hidden_f16, const uint8_t* sel,
                               const uint16_t* rw_f16) {
    if (!fp_ || rows <= 0 || !sel || !rw_f16) return;
    const int32_t has_hidden = hidden_f16 ? 1 : 0;
    const int32_t hdr[4] = {rows, accepted, new_request ? 1 : 0, has_hidden};
    const size_t n_ent = (size_t)rows * (size_t)n_layers_ * (size_t)top_k_;
    std::fwrite(hdr, sizeof(int32_t), 4, fp_);
    const uint16_t* h = hidden_f16 ? hidden_f16 : zero_hidden_.data();
    std::fwrite(h, sizeof(uint16_t), (size_t)hidden_dim_, fp_);
    std::fwrite(sel, sizeof(uint8_t), n_ent, fp_);
    std::fwrite(rw_f16, sizeof(uint16_t), n_ent, fp_);
}

ExpertForecaster::~ExpertForecaster() { shutdown(); }

void ExpertForecaster::shutdown() {
    if (worker_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        worker_.join();
    }
    loaded_ = false;
}

void ExpertForecaster::set_range_weights(float w1, float w2, float w3, float w4) {
    w_r1_.store(w1, std::memory_order_relaxed);
    w_r2_.store(w2, std::memory_order_relaxed);
    w_r3_.store(w3, std::memory_order_relaxed);
    w_r4_.store(w4, std::memory_order_relaxed);
}

void ExpertForecaster::mark_new_request() {
    pending_new_req_.store(true, std::memory_order_release);
}

bool ExpertForecaster::load(const std::string& path, int expect_layers, int expect_experts,
                            int expect_ctx_dim, std::string& err_out) {
    shutdown();
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { err_out = "cannot open forecaster file " + path; return false; }
    const std::streamsize sz = f.tellg();
    if (sz < 96) { err_out = "forecaster file too small"; return false; }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf((size_t)sz);
    if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) {
        err_out = "failed reading forecaster file";
        return false;
    }
    if (std::memcmp(buf.data(), kModelMagic, 8) != 0) {
        err_out = "invalid XXQF1 magic";
        return false;
    }
    size_t pos = 40;  // skip magic (8) + sha256 (32)
    uint32_t ver = 0, nl = 0, ne = 0, cd = 0, ed = 0, w = 0, nt = 0, flags = 0, n_t = 0;
    float hl_min = 0.5f, hl_max = 4096.0f, w1 = 1.0f, w2 = 0.25f, w3 = 0.05f, w4 = 0.0f;
    if (!read_pod(buf.data(), buf.size(), pos, ver) ||
        !read_pod(buf.data(), buf.size(), pos, nl) ||
        !read_pod(buf.data(), buf.size(), pos, ne) ||
        !read_pod(buf.data(), buf.size(), pos, cd) ||
        !read_pod(buf.data(), buf.size(), pos, ed) ||
        !read_pod(buf.data(), buf.size(), pos, w) ||
        !read_pod(buf.data(), buf.size(), pos, nt) ||
        !read_pod(buf.data(), buf.size(), pos, flags) ||
        !read_pod(buf.data(), buf.size(), pos, hl_min) ||
        !read_pod(buf.data(), buf.size(), pos, hl_max) ||
        !read_pod(buf.data(), buf.size(), pos, w1) ||
        !read_pod(buf.data(), buf.size(), pos, w2) ||
        !read_pod(buf.data(), buf.size(), pos, w3) ||
        !read_pod(buf.data(), buf.size(), pos, w4) ||
        !read_pod(buf.data(), buf.size(), pos, n_t)) {
        err_out = "truncated XXQF1 header";
        return false;
    }
    if (ver != kModelVersion && ver != kModelVersion + 1) { err_out = "unsupported XXQF1 version"; return false; }
    if ((int)nl != expect_layers || (int)ne != expect_experts || (int)cd != expect_ctx_dim) {
        err_out = "XXQF1 dimensions mismatch model (got " + std::to_string(nl) + "x" +
                  std::to_string(ne) + "x" + std::to_string(cd) + ")";
        return false;
    }
    if (ed == 0 || w == 0 || nt == 0 || n_t > 64) {
        err_out = "invalid XXQF1 hyperparameters";
        return false;
    }

    struct RawT { std::vector<uint32_t> shape; const float* ptr; size_t count; };
    std::unordered_map<std::string, RawT> tensors;
    for (uint32_t i = 0; i < n_t; ++i) {
        uint16_t nlen = 0; uint8_t ndim = 0, dt = 0;
        if (!read_pod(buf.data(), buf.size(), pos, nlen) ||
            !read_pod(buf.data(), buf.size(), pos, ndim) ||
            !read_pod(buf.data(), buf.size(), pos, dt) || dt != 0 || ndim == 0 || ndim > 4) {
            err_out = "malformed XXQF1 tensor header";
            return false;
        }
        if (pos + nlen > buf.size()) { err_out = "truncated XXQF1 tensor name"; return false; }
        std::string name(reinterpret_cast<const char*>(buf.data() + pos), nlen);
        pos += nlen;
        std::vector<uint32_t> shape(ndim);
        size_t cnt = 1;
        for (uint8_t d = 0; d < ndim; ++d) {
            if (!read_pod(buf.data(), buf.size(), pos, shape[d])) {
                err_out = "truncated XXQF1 tensor shape";
                return false;
            }
            cnt *= shape[d];
        }
        if (pos + cnt * 4 > buf.size()) { err_out = "truncated XXQF1 tensor data"; return false; }
        tensors[name] = {std::move(shape), reinterpret_cast<const float*>(buf.data() + pos), cnt};
        pos += cnt * 4;
    }
    if (pos != buf.size()) { err_out = "unexpected trailing bytes in XXQF1 file"; return false; }

    auto take = [&](const char* name, std::vector<float>& dst, const std::vector<uint32_t>& exp_sh) -> bool {
        auto it = tensors.find(name);
        if (it == tensors.end()) { err_out = std::string("missing XXQF1 tensor: ") + name; return false; }
        if (it->second.shape != exp_sh) { err_out = std::string("bad shape for tensor: ") + name; return false; }
        dst.resize(it->second.count);
        std::memcpy(dst.data(), it->second.ptr, it->second.count * sizeof(float));
        for (float v : dst) {
            if (!std::isfinite(v)) { err_out = std::string("non-finite value in tensor: ") + name; return false; }
        }
        return true;
    };

    n_layers_ = (int)nl;
    n_experts_ = (int)ne;
    n_pairs_ = n_layers_ * n_experts_;
    ctx_dim_ = (int)cd;
    embed_dim_ = (int)ed;
    width_ = (int)w;
    n_topic_ = (int)nt;
    use_rw_ = (flags & 1u) != 0;
    use_route_ = (flags & 2u) != 0;
    if (use_route_ && ver < 3u) { err_out = "XXQF1 v2 cannot set route feature flag"; return false; }
    hl_min_ = hl_min;
    hl_max_ = hl_max;
    const int n_pair_feat = kNEma + 4 + (use_rw_ ? kNEma + 1 : 0);
    mlp_in_ = n_pair_feat + kNRanges + n_topic_ + 2;

    std::vector<float> theta, topic_hls;
    if (!take("E", E_, {(uint32_t)n_pairs_, ed}) ||
        !take("b", b_, {(uint32_t)n_pairs_, kNRanges}) ||
        !take("U", U_, {kNRanges, cd, ed}) ||
        !take("theta", theta, {nl, kNEma}) ||
        !take("rank_log", rank_log_, {(uint32_t)n_pairs_}) ||
        !take("topic_hls", topic_hls, {nt}) ||
        !take("mlp.0.weight", mlp0_w_, {w, (uint32_t)mlp_in_}) ||
        !take("mlp.0.bias", mlp0_b_, {w}) ||
        !take("mlp.2.weight", mlp2_w_, {w, w}) ||
        !take("mlp.2.bias", mlp2_b_, {w}) ||
        !take("mlp.4.weight", mlp4_w_, {kNRanges, w}) ||
        !take("mlp.4.bias", mlp4_b_, {kNRanges}) ||
        !take("film_c1.weight", film1_w_, {w, cd}) ||
        !take("film_c1.bias", film1_b_, {w}) ||
        !take("film_c2.weight", film2_w_, {2 * w, w}) ||
        !take("film_c2.bias", film2_b_, {2 * w})) {
        return false;
    }
    if (use_route_) {
        if (!take("R", R_, {(uint32_t)n_pairs_, ed}) ||
            !take("route_mix", route_mix_, {kNRanges, kNEma + 1})) {
            return false;
        }
    }

    mlp0_wt_.resize((size_t)mlp_in_ * (size_t)width_);
    for (int o = 0; o < width_; ++o)
        for (int j = 0; j < mlp_in_; ++j)
            mlp0_wt_[(size_t)j * (size_t)width_ + (size_t)o] = mlp0_w_[(size_t)o * (size_t)mlp_in_ + (size_t)j];
    mlp2_wt_.resize((size_t)width_ * (size_t)width_);
    for (int o = 0; o < width_; ++o)
        for (int j = 0; j < width_; ++j)
            mlp2_wt_[(size_t)j * (size_t)width_ + (size_t)o] = mlp2_w_[(size_t)o * (size_t)width_ + (size_t)j];

    alpha_.resize((size_t)n_pairs_ * kNEma);
    for (int l = 0; l < n_layers_; ++l) {
        float a_l[kNEma];
        for (int k = 0; k < kNEma; ++k) {
            const float hl = std::clamp(std::exp(theta[(size_t)l * kNEma + k]), hl_min_, hl_max_);
            a_l[k] = (float)(1.0 - std::pow(0.5, 1.0 / (double)hl));
        }
        for (int e = 0; e < n_experts_; ++e) {
            std::memcpy(alpha_.data() + (size_t)(l * n_experts_ + e) * kNEma, a_l, sizeof(a_l));
        }
    }
    topic_step_.resize((size_t)n_topic_);
    for (int k = 0; k < n_topic_; ++k) {
        topic_step_[(size_t)k] = (float)(1.0 - std::pow(0.5, 1.0 / (double)topic_hls[(size_t)k]));
    }

    set_range_weights(w1, w2, w3, w4);

    t_ = -1;
    req_age_ = -1;
    ema_.assign((size_t)n_pairs_ * kNEma, 0.0f);
    rw_ema_.assign(use_rw_ ? (size_t)n_pairs_ * kNEma : 0, 0.0f);
    last_use_.assign((size_t)n_pairs_, -1);
    share_.assign((size_t)n_pairs_, 0.0f);
    last_rw_.assign(use_rw_ ? (size_t)n_pairs_ : 0, 0.0f);
    log_age_lut_.resize(kAgeCap + 1);
    for (int a = 0; a <= kAgeCap; ++a) log_age_lut_[(size_t)a] = std::log1p((float)a);
    topic_avg_.assign((size_t)n_topic_ * (size_t)ctx_dim_, 0.0f);
    ctx_norm_.assign((size_t)ctx_dim_, 0.0f);
    topic_shift_.assign((size_t)n_topic_, 0.0f);
    uniq_cnt_.assign((size_t)n_pairs_, 0.0f);
    uniq_rw_.assign(use_rw_ ? (size_t)n_pairs_ : 0, 0.0f);
    uniq_stamp_.assign((size_t)n_pairs_, 0);
    stamp_ = 0;

    dirs_.assign((size_t)kNRanges * (size_t)embed_dim_, 0.0f);
    route_dirs_.assign((size_t)kNRanges * (size_t)embed_dim_, 0.0f);
    lin_scores_.assign((size_t)n_pairs_ * kNRanges, 0.0f);
    f1_h_.assign((size_t)width_, 0.0f);
    film_g_.assign((size_t)2 * width_, 0.0f);
    x_in_.assign((size_t)mlp_in_, 0.0f);
    h0_.assign((size_t)width_, 0.0f);
    h1_.assign((size_t)width_, 0.0f);
    scores_[0].assign((size_t)n_pairs_, 0.0f);
    scores_[1].assign((size_t)n_pairs_, 0.0f);
    active_buf_.store(0, std::memory_order_relaxed);
    ready_.store(false, std::memory_order_relaxed);
    pending_new_req_.store(false, std::memory_order_relaxed);
    windows_done_.store(0, std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = false;
        has_pending_ = false;
        queue_.clear();
        submitted_ = 0;
        completed_ = 0;
    }
    loaded_ = true;
    worker_ = std::thread([this]() { worker_loop(); });
    log_info("forecaster loaded: %s (%dx%d ctx=%d ed=%d w=%d rw=%d route=%d, %.2f MiB)",
             path.c_str(), n_layers_, n_experts_, ctx_dim_, embed_dim_, width_, use_rw_ ? 1 : 0,
             use_route_ ? 1 : 0, (double)buf.size() / (1024.0 * 1024.0));
    return true;
}

void ExpertForecaster::submit_window(const uint8_t* sel, const float* rw, int rows, int top_k,
                                     const float* hidden, bool new_request) {
    if (!loaded_ || !sel || rows <= 0 || top_k <= 0) return;
    const bool nr = new_request || pending_new_req_.exchange(false, std::memory_order_acq_rel);
    Pending p;
    p.rows = rows;
    p.top_k = top_k;
    p.has_hidden = (hidden != nullptr);
    p.new_req = nr;
    const size_t n_ent = (size_t)rows * (size_t)n_layers_ * (size_t)top_k;
    p.sel.assign(sel, sel + n_ent);
    if (use_rw_ && rw) p.rw.assign(rw, rw + n_ent);
    if (hidden) p.hidden.assign(hidden, hidden + ctx_dim_);
    {
        std::lock_guard<std::mutex> lk(mu_);
        // Cap backlog softly (keep most recent windows if decode ever outruns CPU worker).
        if (queue_.size() >= 16) queue_.erase(queue_.begin());
        queue_.push_back(std::move(p));
        submitted_++;
        has_pending_ = true;
    }
    cv_.notify_one();
}

void ExpertForecaster::flush() {
    if (!loaded_) return;
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&]() { return completed_ >= submitted_; });
}

void ExpertForecaster::step_sync(const uint8_t* sel, const float* rw, int rows, int top_k,
                                 const float* hidden, bool new_request, float* out_probs_p_x_4) {
    flush();
    run_step(sel, rw, rows, top_k, hidden, hidden != nullptr, new_request, out_probs_p_x_4);
}

void ExpertForecaster::worker_loop() {
    while (true) {
        Pending p;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&]() { return stop_ || has_pending_; });
            if (stop_ && queue_.empty()) break;
            p = std::move(queue_.front());
            queue_.erase(queue_.begin());
            has_pending_ = !queue_.empty();
        }
        run_step(p.sel.data(), p.rw.empty() ? nullptr : p.rw.data(), p.rows, p.top_k,
                 p.hidden.empty() ? nullptr : p.hidden.data(), p.has_hidden, p.new_req, nullptr);
        {
            std::lock_guard<std::mutex> lk(mu_);
            completed_++;
        }
        done_cv_.notify_all();
    }
}

void ExpertForecaster::run_step(const uint8_t* sel, const float* rw, int rows, int top_k,
                                const float* hidden, bool has_hidden, bool new_req,
                                float* out_probs_p_x_4) {
    const auto t0 = std::chrono::steady_clock::now();
    t_ += 1;
    stamp_ += 1;
    if (stamp_ <= 0) {
        std::fill(uniq_stamp_.begin(), uniq_stamp_.end(), 0);
        stamp_ = 1;
    }

    // Collect unique pairs in this window (matches TraceData CSR exactly).
    std::vector<int> used;
    used.reserve((size_t)rows * (size_t)n_layers_ * (size_t)top_k);
    const size_t LK = (size_t)n_layers_ * (size_t)top_k;
    for (int r = 0; r < rows; ++r) {
        for (int l = 0; l < n_layers_; ++l) {
            const size_t base = (size_t)r * LK + (size_t)l * (size_t)top_k;
            for (int k = 0; k < top_k; ++k) {
                const int e = (int)sel[base + (size_t)k];
                if (e < 0 || e >= n_experts_) continue;
                const int midx = l * n_experts_ + e;
                if (uniq_stamp_[(size_t)midx] != stamp_) {
                    uniq_stamp_[(size_t)midx] = stamp_;
                    uniq_cnt_[(size_t)midx] = 0.0f;
                    if (use_rw_) uniq_rw_[(size_t)midx] = 0.0f;
                    used.push_back(midx);
                }
                uniq_cnt_[(size_t)midx] += 1.0f;
                if (use_rw_ && rw) uniq_rw_[(size_t)midx] += rw[base + (size_t)k];
            }
        }
    }

    // Decay EMAs across all pairs, then add current window hits.
    const float* a_ptr = alpha_.data();
    float* e_ptr = ema_.data();
    const size_t n_ema_tot = (size_t)n_pairs_ * kNEma;
    if (use_rw_) {
        float* re_ptr = rw_ema_.data();
        for (size_t i = 0; i < n_ema_tot; ++i) {
            const float a = a_ptr[i];
            e_ptr[i] -= a * e_ptr[i];
            re_ptr[i] -= a * re_ptr[i];
        }
    } else {
        size_t i = 0;
        for (; i + 8 <= n_ema_tot; i += 8) {
            __m256 va = _mm256_loadu_ps(a_ptr + i);
            __m256 ve = _mm256_loadu_ps(e_ptr + i);
            _mm256_storeu_ps(e_ptr + i, _mm256_fnmadd_ps(va, ve, ve));
        }
        for (; i < n_ema_tot; ++i) e_ptr[i] -= a_ptr[i] * e_ptr[i];
    }

    std::fill(share_.begin(), share_.end(), 0.0f);
    if (use_rw_) std::fill(last_rw_.begin(), last_rw_.end(), 0.0f);
    const float inv_rows = rows > 0 ? 1.0f / (float)rows : 0.0f;
    for (int midx : used) {
        const size_t eb = (size_t)midx * kNEma;
        const float rwv = use_rw_ ? uniq_rw_[(size_t)midx] * inv_rows : 0.0f;
        for (int k = 0; k < kNEma; ++k) {
            const float a = a_ptr[eb + k];
            e_ptr[eb + k] += a;
            if (use_rw_) rw_ema_[eb + k] += a * rwv;
        }
        last_use_[(size_t)midx] = (int32_t)t_;
        share_[(size_t)midx] = uniq_cnt_[(size_t)midx] * inv_rows;
        if (use_rw_) last_rw_[(size_t)midx] = rwv;
    }

    if (use_route_) {
        const int rk = kNEma + 1;
        std::fill(route_dirs_.begin(), route_dirs_.end(), 0.0f);
        for (int r = 0; r < kNRanges; ++r) {
            const float* mixr = route_mix_.data() + (size_t)r * rk;
            float* rd = route_dirs_.data() + (size_t)r * embed_dim_;
            for (int p = 0; p < n_pairs_; ++p) {
                const float* ep = ema_.data() + (size_t)p * kNEma;
                float w = mixr[kNEma] * share_[(size_t)p];
                for (int k = 0; k < kNEma; ++k) w += mixr[k] * ep[k];
                if (w == 0.0f) continue;
                const float* rp = R_.data() + (size_t)p * embed_dim_;
                const __m256 vw = _mm256_set1_ps(w);
                int d = 0;
                for (; d + 8 <= embed_dim_; d += 8) {
                    __m256 acc = _mm256_loadu_ps(rd + d);
                    acc = _mm256_fmadd_ps(vw, _mm256_loadu_ps(rp + d), acc);
                    _mm256_storeu_ps(rd + d, acc);
                }
                for (; d < embed_dim_; ++d) rd[d] += w * rp[d];
            }
        }
    }

    // Shared context + topic shift.
    req_age_ = (new_req || req_age_ < 0) ? 0 : req_age_ + 1;
    std::fill(topic_shift_.begin(), topic_shift_.end(), 0.0f);
    if (!has_hidden) {
        std::fill(ctx_norm_.begin(), ctx_norm_.end(), 0.0f);
    } else {
        double sum = 0.0, sum2 = 0.0;
        for (int d = 0; d < ctx_dim_; ++d) {
            // Match fp16 trace rounding so offline and online match tightly.
            const float v = f16_to_f32(f16_from_f32(hidden[d]));
            ctx_norm_[(size_t)d] = v;
            sum += v;
            sum2 += (double)v * v;
        }
        const float mean = (float)(sum / ctx_dim_);
        const float var = std::max(0.0f, (float)(sum2 / ctx_dim_ - (double)mean * mean));
        const float inv_std = 1.0f / std::max(std::sqrt(var), 1e-6f);
        float c_norm2 = 0.0f;
        for (int d = 0; d < ctx_dim_; ++d) {
            const float z = (ctx_norm_[(size_t)d] - mean) * inv_std;
            ctx_norm_[(size_t)d] = z;
            c_norm2 += z * z;
        }
        const float c_norm = std::sqrt(c_norm2);
        for (int k = 0; k < n_topic_; ++k) {
            float* avg = topic_avg_.data() + (size_t)k * (size_t)ctx_dim_;
            const float a_norm = std::sqrt(dot_f32(avg, avg, ctx_dim_));
            const float denom = a_norm * c_norm;
            if (denom > 1e-12f) {
                topic_shift_[(size_t)k] = 1.0f - dot_f32(avg, ctx_norm_.data(), ctx_dim_) / denom;
            }
            const float st = topic_step_[(size_t)k];
            for (int d = 0; d < ctx_dim_; ++d) avg[d] += st * (ctx_norm_[(size_t)d] - avg[d]);
        }
    }

    // dirs[r, d] = sum_c ctx[c] * U[r, c, d].
    std::fill(dirs_.begin(), dirs_.end(), 0.0f);
    for (int r = 0; r < kNRanges; ++r) {
        float* dr = dirs_.data() + (size_t)r * (size_t)embed_dim_;
        const float* Ur = U_.data() + (size_t)r * (size_t)ctx_dim_ * (size_t)embed_dim_;
        for (int c = 0; c < ctx_dim_; ++c) {
            const float cv = ctx_norm_[(size_t)c];
            if (cv == 0.0f) continue;
            const float* row = Ur + (size_t)c * (size_t)embed_dim_;
            __m256 vc = _mm256_set1_ps(cv);
            int d = 0;
            for (; d + 8 <= embed_dim_; d += 8) {
                __m256 acc = _mm256_loadu_ps(dr + d);
                acc = _mm256_fmadd_ps(vc, _mm256_loadu_ps(row + d), acc);
                _mm256_storeu_ps(dr + d, acc);
            }
            for (; d < embed_dim_; ++d) dr[d] += cv * row[d];
        }
    }

    // FiLM scale/shift from ctx.
    for (int o = 0; o < width_; ++o) {
        const float v = dot_f32(film1_w_.data() + (size_t)o * (size_t)ctx_dim_,
                                ctx_norm_.data(), ctx_dim_) + film1_b_[(size_t)o];
        f1_h_[(size_t)o] = v > 0.0f ? v : 0.0f;
    }
    for (int o = 0; o < 2 * width_; ++o) {
        film_g_[(size_t)o] = dot_f32(film2_w_.data() + (size_t)o * (size_t)width_,
                                     f1_h_.data(), width_) + film2_b_[(size_t)o];
    }
    const float* film_scale = film_g_.data();
    const float* film_shift = film_g_.data() + width_;

    const float req_age_f = std::log1p((float)std::min<int64_t>(req_age_, kReqAgeCap));
    const float new_req_f = new_req ? 1.0f : 0.0f;
    const int shared_off = mlp_in_ - (n_topic_ + 2);
    const int scores_off = shared_off - kNRanges;
    for (int k = 0; k < n_topic_; ++k) x_in_[(size_t)(shared_off + k)] = topic_shift_[(size_t)k];
    x_in_[(size_t)(shared_off + n_topic_)] = new_req_f;
    x_in_[(size_t)(shared_off + n_topic_ + 1)] = req_age_f;

    const int dst_buf = 1 - active_buf_.load(std::memory_order_relaxed);
    float* dst = scores_[dst_buf].data();
    const float w1 = w_r1_.load(std::memory_order_relaxed);
    const float w2 = w_r2_.load(std::memory_order_relaxed);
    const float w3 = w_r3_.load(std::memory_order_relaxed);
    const float w4 = w_r4_.load(std::memory_order_relaxed);

    // Per-pair scoring loop (register-resident when width == 64; generic AVX2 fallback).
    for (int p = 0; p < n_pairs_; ++p) {
        const float* Ep = E_.data() + (size_t)p * (size_t)embed_dim_;
        float sc[4];
        for (int r = 0; r < kNRanges; ++r) {
            sc[r] = dot_f32(Ep, dirs_.data() + (size_t)r * (size_t)embed_dim_, embed_dim_);
            if (use_route_)
                sc[r] += dot_f32(Ep, route_dirs_.data() + (size_t)r * (size_t)embed_dim_, embed_dim_);
        }
        const float* ep = ema_.data() + (size_t)p * kNEma;
        for (int k = 0; k < kNEma; ++k) x_in_[(size_t)k] = ep[k];
        const int32_t lu = last_use_[(size_t)p];
        const bool used_ever = (lu >= 0);
        const int age = used_ever ? (int)std::min<int64_t>(t_ - lu, kAgeCap) : kAgeCap;
        x_in_[kNEma] = log_age_lut_[(size_t)age];
        x_in_[kNEma + 1] = used_ever ? 0.0f : 1.0f;
        x_in_[kNEma + 2] = share_[(size_t)p];
        x_in_[kNEma + 3] = rank_log_[(size_t)p];
        if (use_rw_) {
            const float* rp = rw_ema_.data() + (size_t)p * kNEma;
            for (int k = 0; k < kNEma; ++k) x_in_[(size_t)(kNEma + 4 + k)] = rp[k];
            x_in_[(size_t)(2 * kNEma + 4)] = last_rw_[(size_t)p];
        }
        for (int r = 0; r < kNRanges; ++r) x_in_[(size_t)(scores_off + r)] = sc[r];

        // Layer 0 + FiLM + ReLU (AVX2 transposed outer-product when width_ == 64).
        if (width_ == 64) {
            __m256 acc[8];
            for (int v = 0; v < 8; ++v) acc[v] = _mm256_loadu_ps(mlp0_b_.data() + v * 8);
            const float* wt = mlp0_wt_.data();
            for (int j = 0; j < mlp_in_; ++j) {
                const float xj = x_in_[(size_t)j];
                if (xj != 0.0f) {
                    const __m256 vx = _mm256_set1_ps(xj);
                    const float* row = wt + (size_t)j * 64;
                    for (int v = 0; v < 8; ++v)
                        acc[v] = _mm256_fmadd_ps(vx, _mm256_loadu_ps(row + v * 8), acc[v]);
                }
            }
            const __m256 vzero = _mm256_setzero_ps();
            const __m256 vone = _mm256_set1_ps(1.0f);
            for (int v = 0; v < 8; ++v) {
                const __m256 scv = _mm256_add_ps(vone, _mm256_loadu_ps(film_scale + v * 8));
                const __m256 shv = _mm256_loadu_ps(film_shift + v * 8);
                _mm256_storeu_ps(h0_.data() + v * 8, _mm256_max_ps(vzero, _mm256_fmadd_ps(scv, acc[v], shv)));
            }
            // Layer 1 + ReLU (skip zero ReLU activations for ~2x speedup).
            for (int v = 0; v < 8; ++v) acc[v] = _mm256_loadu_ps(mlp2_b_.data() + v * 8);
            const float* w2t = mlp2_wt_.data();
            for (int j = 0; j < 64; ++j) {
                const float hj = h0_[(size_t)j];
                if (hj != 0.0f) {
                    const __m256 vh = _mm256_set1_ps(hj);
                    const float* row = w2t + (size_t)j * 64;
                    for (int v = 0; v < 8; ++v)
                        acc[v] = _mm256_fmadd_ps(vh, _mm256_loadu_ps(row + v * 8), acc[v]);
                }
            }
            for (int v = 0; v < 8; ++v)
                _mm256_storeu_ps(h1_.data() + v * 8, _mm256_max_ps(vzero, acc[v]));
        } else {
            for (int o = 0; o < width_; ++o) {
                const float z = dot_f32(mlp0_w_.data() + (size_t)o * (size_t)mlp_in_, x_in_.data(), mlp_in_) +
                                mlp0_b_[(size_t)o];
                const float v = (1.0f + film_scale[o]) * z + film_shift[o];
                h0_[(size_t)o] = v > 0.0f ? v : 0.0f;
            }
            for (int o = 0; o < width_; ++o) {
                const float v = dot_f32(mlp2_w_.data() + (size_t)o * (size_t)width_, h0_.data(), width_) +
                                mlp2_b_[(size_t)o];
                h1_[(size_t)o] = v > 0.0f ? v : 0.0f;
            }
        }
        // Output layer + bilinear skip + per-pair bias.
        const float* bp = b_.data() + (size_t)p * kNRanges;
        float pr[4];
        for (int r = 0; r < kNRanges; ++r) {
            const float lg = dot_f32(mlp4_w_.data() + (size_t)r * (size_t)width_, h1_.data(), width_) +
                             mlp4_b_[(size_t)r] + sc[r] + bp[r];
            pr[r] = kRangeLen[r] * sigmoid_fast(lg);
            if (out_probs_p_x_4) out_probs_p_x_4[(size_t)p * kNRanges + (size_t)r] = pr[r];
        }
        dst[(size_t)p] = w1 * pr[0] + w2 * pr[1] + w3 * pr[2] + w4 * pr[3];
    }

    active_buf_.store(dst_buf, std::memory_order_release);
    ready_.store(true, std::memory_order_release);
    windows_done_.fetch_add(1, std::memory_order_release);
    last_ms_.store(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                   std::memory_order_relaxed);
}

}  // namespace xxq
