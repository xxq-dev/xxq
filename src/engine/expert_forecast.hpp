// Compact binary routing/hidden trace writer (XXQTRC1) and async CPU/AVX2 MoE expert forecaster
// (XXQF1). Zero allocations, zero VRAM, and zero overhead unless explicitly enabled.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace xxq {

class TraceWriter {
public:
    TraceWriter() = default;
    ~TraceWriter();
    TraceWriter(const TraceWriter&) = delete;
    TraceWriter& operator=(const TraceWriter&) = delete;

    bool open(const std::string& path, int n_layers, int n_experts, int top_k, int hidden_dim,
              bool dump_prefill);
    void close();

    bool enabled() const { return fp_ != nullptr; }
    bool dump_prefill() const { return fp_ != nullptr && dump_prefill_; }

    // Write one window record: hidden_f16[hidden_dim] (or nullptr), sel[rows * n_layers * top_k],
    // rw_f16[rows * n_layers * top_k] (row-major: row, layer, k).
    void write_record(int32_t rows, int32_t accepted, bool new_request, const uint16_t* hidden_f16,
                      const uint8_t* sel, const uint16_t* rw_f16);

    static uint16_t float_to_f16(float f);

private:
    FILE* fp_ = nullptr;
    int n_layers_ = 0;
    int n_experts_ = 0;
    int top_k_ = 0;
    int hidden_dim_ = 0;
    bool dump_prefill_ = false;
    std::vector<uint16_t> zero_hidden_;
};

class ExpertForecaster {
public:
    ExpertForecaster() = default;
    ~ExpertForecaster();
    ExpertForecaster(const ExpertForecaster&) = delete;
    ExpertForecaster& operator=(const ExpertForecaster&) = delete;

    bool load(const std::string& path, int expect_layers, int expect_experts, int expect_ctx_dim,
              std::string& err_out);
    void shutdown();

    bool loaded() const { return loaded_; }
    bool ready() const { return ready_.load(std::memory_order_acquire); }
    int n_pairs() const { return n_pairs_; }
    int n_layers() const { return n_layers_; }
    int n_experts() const { return n_experts_; }
    int ctx_dim() const { return ctx_dim_; }
    bool use_rw() const { return use_rw_; }
    uint64_t windows_processed() const { return windows_done_.load(std::memory_order_acquire); }
    double last_ms() const { return last_ms_.load(std::memory_order_relaxed); }

    void set_range_weights(float w1, float w2, float w3, float w4);
    void mark_new_request();

    // Non-blocking enqueue of a completed decode/verify window.
    // sel[rows * n_layers * top_k] (expert ids 0..n_experts-1), rw[same] (float, or nullptr).
    // hidden[ctx_dim] (float, or nullptr if unavailable).
    void submit_window(const uint8_t* sel, const float* rw, int rows, int top_k,
                       const float* hidden, bool new_request);

    // Wait until all queued windows are reflected in scores (used by parity tests / shutdown).
    void flush();

    // Lock-free read of the latest published expected future-usage score for pair midx=layer*E+exp.
    inline float score(int midx) const {
        if (!ready_.load(std::memory_order_acquire) || midx < 0 || midx >= n_pairs_) return -1.0f;
        const int b = active_buf_.load(std::memory_order_acquire);
        return scores_[b][(size_t)midx];
    }

    // Lock-free pointer to the latest published score array [n_pairs], or nullptr if not ready.
    inline const float* scores_ptr() const {
        if (!ready_.load(std::memory_order_acquire)) return nullptr;
        return scores_[active_buf_.load(std::memory_order_acquire)].data();
    }

    // Synchronous step used for exact parity verification against xxq-forecast/trace_io.py.
    void step_sync(const uint8_t* sel, const float* rw, int rows, int top_k,
                   const float* hidden, bool new_request, float* out_probs_p_x_4 = nullptr);

private:
    struct Pending {
        int rows = 0;
        int top_k = 0;
        bool has_hidden = false;
        bool new_req = false;
        std::vector<uint8_t> sel;
        std::vector<float> rw;
        std::vector<float> hidden;
    };

    void worker_loop();
    void run_step(const uint8_t* sel, const float* rw, int rows, int top_k,
                  const float* hidden, bool has_hidden, bool new_req, float* out_probs_p_x_4);

    bool loaded_ = false;
    int n_layers_ = 0;
    int n_experts_ = 0;
    int n_pairs_ = 0;
    int ctx_dim_ = 0;
    int embed_dim_ = 0;
    int width_ = 0;
    int n_topic_ = 0;
    int mlp_in_ = 0;
    bool use_rw_ = false;
    bool use_route_ = false;
    float hl_min_ = 0.5f, hl_max_ = 4096.0f;
    std::atomic<float> w_r1_{1.0f}, w_r2_{0.25f}, w_r3_{0.05f}, w_r4_{0.0f};

    // Weights (immutable after load).
    std::vector<float> E_;          // [P, embed_dim]
    std::vector<float> b_;          // [P, 4]
    std::vector<float> U_;          // [4, ctx_dim, embed_dim]
    std::vector<float> R_;          // [P, embed_dim] route co-occurrence keys (v3)
    std::vector<float> route_mix_;  // [4, 5+1] horizon mix of EMAs + current share (v3)
    std::vector<float> alpha_;      // [P, 5] derived from theta
    std::vector<float> rank_log_;   // [P]
    std::vector<float> topic_step_; // [n_topic]
    std::vector<float> mlp0_w_;     // [width, mlp_in]
    std::vector<float> mlp0_wt_;    // [mlp_in, width] (transposed for AVX2 outer-product loop)
    std::vector<float> mlp0_b_;     // [width]
    std::vector<float> mlp2_w_;     // [width, width]
    std::vector<float> mlp2_wt_;    // [width, width]
    std::vector<float> mlp2_b_;     // [width]
    std::vector<float> mlp4_w_;     // [4, width]
    std::vector<float> mlp4_b_;     // [4]
    std::vector<float> film1_w_;    // [width, ctx_dim]
    std::vector<float> film1_b_;    // [width]
    std::vector<float> film2_w_;    // [2*width, width]
    std::vector<float> film2_b_;    // [2*width]

    // Mutable inference state (owned solely by worker thread once started).
    int64_t t_ = -1;
    int64_t req_age_ = -1;
    std::vector<float> ema_;          // [P * 5]
    std::vector<float> rw_ema_;       // [P * 5]
    std::vector<int32_t> last_use_;   // [P]
    std::vector<float> share_;        // [P]
    std::vector<float> last_rw_;      // [P]
    std::vector<float> log_age_lut_;  // [4097]
    std::vector<float> topic_avg_;    // [n_topic * ctx_dim]
    std::vector<float> ctx_norm_;     // [ctx_dim]
    std::vector<float> topic_shift_;  // [n_topic]
    std::vector<float> uniq_cnt_;     // [P]
    std::vector<float> uniq_rw_;      // [P]
    std::vector<int32_t> uniq_stamp_; // [P]
    int32_t stamp_ = 0;

    // Scratch buffers (worker thread only).
    std::vector<float> dirs_;       // [4 * embed_dim]
    std::vector<float> route_dirs_; // [4 * embed_dim]
    std::vector<float> lin_scores_; // [P * 4]
    std::vector<float> f1_h_;       // [width]
    std::vector<float> film_g_;     // [2 * width]
    std::vector<float> x_in_;       // [mlp_in]
    std::vector<float> h0_, h1_;    // [width]

    // Double-buffered published scores.
    std::vector<float> scores_[2];
    std::atomic<int> active_buf_{0};
    std::atomic<bool> ready_{false};
    std::atomic<bool> pending_new_req_{false};
    std::atomic<uint64_t> windows_done_{0};
    std::atomic<double> last_ms_{0.0};

    // Background worker synchronization.
    std::thread worker_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    bool stop_ = false;
    bool has_pending_ = false;
    std::vector<Pending> queue_;
    uint64_t submitted_ = 0;
    uint64_t completed_ = 0;
};

}  // namespace xxq
