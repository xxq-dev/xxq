// xxq engine daemon (line protocol spoken by the xxq HTTP server).
// usage: xxq-engine --serve --model <model_dir> [--max-context N] [--experts N]
//        [--ram-experts N] [--kv-file PATH] [--mtp W] [--gpu-kv-tokens N]
// Protocol: prints READY <max_context> stop; reads GEN <max_new> [key=value ...] <ids,ids,...>
// and STOP / QUIT; streams T <id> lines then DONE <...>.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "../src/engine/gpu_model.hpp"
#include "../src/cuda/vision_ops.hpp"

#ifndef XXQ_VERSION_STR
#define XXQ_VERSION_STR "dev"
#endif
using namespace xxq;

namespace {

struct Sampling {
    double temperature = 0.0;
    double top_p = 1.0;
    int top_k = 0;
    double min_p = 0.0;
    double penalty_repeat = 1.0;
    double penalty_freq = 0.0;
    double penalty_present = 0.0;
    int penalty_last_n = 64;
    uint64_t seed = 0;
    bool seed_set = false;
    bool ignore_eos = false;
    bool cache_prompt = true;
    std::vector<std::string> images;
    std::vector<std::string> img_keys;
};

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static std::vector<std::string> split_ws(const std::string& line) {
    std::vector<std::string> out;
    size_t i = 0, n = line.size();
    while (i < n) {
        while (i < n && std::isspace((unsigned char)line[i])) ++i;
        if (i >= n) break;
        size_t j = i;
        while (j < n && !std::isspace((unsigned char)line[j])) ++j;
        out.push_back(line.substr(i, j - i));
        i = j;
    }
    return out;
}

static std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> ids;
    size_t p = 0;
    while (p < s.size()) {
        size_t c = s.find(',', p);
        std::string part = s.substr(p, c == std::string::npos ? std::string::npos : c - p);
        if (!part.empty()) ids.push_back(std::stoi(part));
        if (c == std::string::npos) break;
        p = c + 1;
    }
    return ids;
}

static std::string decode_image_path(const std::string& v) {
    std::string out;
    out.reserve(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        if (v[i] == '%' && i + 2 < v.size()) {
            if (v[i + 1] == '2' && v[i + 2] == '0') { out.push_back(' '); i += 2; continue; }
            if (v[i + 1] == '2' && v[i + 2] == '5') { out.push_back('%'); i += 2; continue; }
        }
        out.push_back(v[i]);
    }
    return out;
}

static uint64_t hash_bytes(const uint8_t* p, size_t n) {
    uint64_t h = 1469598103934665603ull ^ (uint64_t)n;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static double to_double(const std::string& v) { return std::strtod(v.c_str(), nullptr); }
static int to_int(const std::string& v) { return (int)std::strtol(v.c_str(), nullptr, 10); }

static Sampling parse_sampling(const std::vector<std::string>& kv) {
    Sampling s;
    for (const auto& tok : kv) {
        size_t eq = tok.find('=');
        if (eq == std::string::npos) continue;
        std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
        if (k == "temperature") s.temperature = to_double(v);
        else if (k == "top_p") s.top_p = to_double(v);
        else if (k == "top_k") s.top_k = to_int(v);
        else if (k == "min_p") s.min_p = to_double(v);
        else if (k == "penalty_repeat") s.penalty_repeat = to_double(v);
        else if (k == "penalty_freq") s.penalty_freq = to_double(v);
        else if (k == "penalty_present") s.penalty_present = to_double(v);
        else if (k == "penalty_last_n") s.penalty_last_n = std::max(0, to_int(v));
        else if (k == "seed") { s.seed = (uint64_t)std::strtoull(v.c_str(), nullptr, 10); s.seed_set = true; }
        else if (k == "ignore_eos") s.ignore_eos = to_int(v) != 0;
        else if (k == "cache_prompt") s.cache_prompt = to_int(v) != 0;
        else if (k == "image") s.images.push_back(decode_image_path(v));
        else if (k == "img_keys") {
            size_t p0 = 0;
            while (p0 < v.size()) {
                size_t c = v.find(',', p0);
                if (c == std::string::npos) c = v.size();
                if (c > p0) s.img_keys.push_back(v.substr(p0, c - p0));
                p0 = c + 1;
            }
        }
        // unknown keys (hold, cvec, loop_*, logprobs, ...) are ignored for now
    }
    return s;
}

static int sample_token(std::vector<float>& logits, const Sampling& st, const std::vector<int>& history,
                        std::mt19937_64& rng) {
    const int V = (int)logits.size();
    if (st.temperature <= 0.0) {
        int best = 0;
        float bv = logits[0];
        for (int i = 1; i < V; ++i) if (logits[i] > bv) { bv = logits[i]; best = i; }
        return best;
    }
    // penalties over the recent window
    int start = history.empty() ? 0 : std::max<int>(0, (int)history.size() - st.penalty_last_n);
    if (st.penalty_repeat != 1.0 || st.penalty_freq != 0.0 || st.penalty_present != 0.0) {
        std::unordered_map<int, int> counts;
        for (int i = start; i < (int)history.size(); ++i) counts[history[(size_t)i]]++;
        for (auto& kv : counts) {
            int id = kv.first, c = kv.second;
            if (id < 0 || id >= V) continue;
            float l = logits[(size_t)id];
            if (st.penalty_repeat != 1.0) l = l > 0.0f ? (float)(l / st.penalty_repeat) : (float)(l * st.penalty_repeat);
            if (st.penalty_freq != 0.0) l = (float)(l - st.penalty_freq * c);
            if (st.penalty_present != 0.0) l = (float)(l - st.penalty_present);
            logits[(size_t)id] = l;
        }
    }
    const float invT = (float)(1.0 / st.temperature);
    for (float& v : logits) v *= invT;

    // Build candidate list (top_k if set, else all)
    int k = st.top_k > 0 ? std::min(st.top_k, V) : V;
    std::vector<int> cand;
    if (k < V) {
        cand.resize((size_t)V);
        std::iota(cand.begin(), cand.end(), 0);
        std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                          [&](int a, int b) {
                              if (logits[(size_t)a] != logits[(size_t)b]) return logits[(size_t)a] > logits[(size_t)b];
                              return a < b;
                          });
        cand.resize((size_t)k);
    } else {
        cand.resize((size_t)V);
        std::iota(cand.begin(), cand.end(), 0);
        std::sort(cand.begin(), cand.end(), [&](int a, int b) {
            if (logits[(size_t)a] != logits[(size_t)b]) return logits[(size_t)a] > logits[(size_t)b];
            return a < b;
        });
    }
    // Softmax over candidates
    float mx = logits[(size_t)cand[0]];
    double sum = 0.0;
    std::vector<double> probs(cand.size());
    for (size_t i = 0; i < cand.size(); ++i) {
        probs[i] = std::exp((double)logits[(size_t)cand[i]] - mx);
        sum += probs[i];
    }
    for (double& p : probs) p /= sum;
    // top_p + min_p filtering (cand sorted descending)
    if (st.min_p > 0.0) {
        double pmax = probs[0] * st.min_p;
        for (size_t i = 0; i < cand.size(); ++i) if (probs[i] < pmax) probs[i] = 0.0;
    }
    if (st.top_p < 1.0) {
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < cand.size(); ++i) {
            cum += probs[i];
            keep = i + 1;
            if (cum >= st.top_p) break;
        }
        for (size_t i = keep; i < cand.size(); ++i) probs[i] = 0.0;
    }
    double total = 0.0;
    for (double p : probs) total += p;
    if (!(total > 0.0)) return cand[0];
    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * total;
    double cum = 0.0;
    for (size_t i = 0; i < cand.size(); ++i) {
        cum += probs[i];
        if (u <= cum) return cand[i];
    }
    return cand.back();
}

}  // namespace

static void print_usage(const char* argv0) {
    std::fprintf(stderr,
        "usage: %s --serve --model <model_dir> [options]\n"
        "\n"
        "options:\n"
        "  --model DIR          Mia-AiLab Qwen4-35B-A3B-EXL3-v3 directory (safetensors + tokenizer)\n"
        "  --max-context N      context capacity in tokens (default 200000)\n"
        "  --experts N          VRAM expert cache slots, 0 = auto (default 0)\n"
        "  --ram-experts N      pinned RAM expert cache slots, 0 = auto (default 0)\n"
        "  --kv-file PATH       KV file used when the KV backend is disk/mmap (default: cache dir)\n"
        "  --gpu-kv-tokens N    GPU KV mirror tokens (default auto, max 8192)\n"
        "  --mtp W              greedy speculative decoding draft width (default 0 = off)\n"
        "  --vision             enable the built-in Qwen4 vision tower (default: on)\n"
        "  --no-vision          disable image input\n"
        "  --vision-max-pixels N  cap image pixels fed to vision (default 4194304)\n"
        "  --version            print version and exit\n",
        argv0);
}

int main(int argc, char** argv) {
    bool serve = false;
    std::string model_dir;
    int64_t max_context = 200000;
    int experts = 0;
    int ram_experts = 0;
    int mtp_width = 0;
    std::string kv_file;
    int gpu_kv_tokens = -1;
    bool vision_enabled = true;
    int64_t vision_max_pixels = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
        if (a == "--version") { std::printf("xxq-engine " XXQ_VERSION_STR "\n"); return 0; }
        if (a == "--serve") serve = true;
        else if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--max-context" && i + 1 < argc) max_context = std::atoll(argv[++i]);
        else if (a == "--experts" && i + 1 < argc) experts = std::atoi(argv[++i]);
        else if (a == "--ram-experts" && i + 1 < argc) ram_experts = std::atoi(argv[++i]);
        else if (a == "--kv-file" && i + 1 < argc) kv_file = argv[++i];
        else if (a == "--gpu-kv-tokens" && i + 1 < argc) gpu_kv_tokens = std::atoi(argv[++i]);
        else if (a == "--mtp" && i + 1 < argc) mtp_width = std::atoi(argv[++i]);
        else if (a == "--vision") vision_enabled = true;
        else if (a == "--no-vision") vision_enabled = false;
        else if (a == "--vision-max-pixels" && i + 1 < argc) vision_max_pixels = std::atoll(argv[++i]);
        else {
            std::fprintf(stderr, "xxq-engine: unknown argument %s\n", a.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }
    if (!serve || model_dir.empty()) {
        print_usage(argv[0]);
        return 2;
    }
    try {
        ModelWeights W;
        W.open(model_dir);
        if (gpu_kv_tokens >= 0) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%d", gpu_kv_tokens);
            setenv("XXQ_GPU_KV_TOKENS", buf, 1);
        }
        if (vision_max_pixels >= 65536) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%lld", (long long)vision_max_pixels);
            setenv("XXQ_VISION_MAX_PIXELS", buf, 1);
        }
        const bool env_mtp = std::getenv("XXQ_MTP_SPEC") || std::getenv("XXQ_MTP");
        if (mtp_width > 0) {
            setenv("XXQ_MTP_SPEC", "1", 1);
        } else if (env_mtp) {
            mtp_width = 1;
        }
        GpuModel model(W, experts, max_context, ram_experts, kv_file);
        model.reset();

        std::atomic<bool> stop_requested{false};
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> cmds;
        std::atomic<bool> eof{false};
        std::thread reader([&]() {
            std::string line;
            while (std::getline(std::cin, line)) {
                while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
                if (line.empty()) continue;
                if (line == "STOP") { stop_requested.store(true); continue; }
                {
                    std::lock_guard<std::mutex> lk(mu);
                    cmds.push_back(line);
                }
                cv.notify_one();
            }
            eof.store(true);
            cv.notify_one();
        });
        reader.detach();  // never joinable: unwind on a generation exception must not std::terminate

        const bool vision_ready = vision_enabled && model.has_vision_model();
        std::printf("INFO engine=xxq-" XXQ_VERSION_STR " kv=%s expert_slots=%d ram_expert_slots=%d mtp=%d images=%d\n",
                    model.kv_q8_enabled() ? "int8" : "fp16",
                    model.expert_cache_slots(), model.ram_cache_slots(),
                    (model.mtp_spec_enabled() && mtp_width > 0) ? mtp_width : 0,
                    vision_ready ? 1 : 0);
        std::printf("READY %lld stop\n", (long long)max_context);
        std::fflush(stdout);

        std::vector<int> processed_tokens;  // tokens whose state is in the model
        std::vector<int> chat_history;      // prompt + generated for penalty window
        const std::set<int> eos_ids = {(int)W.cfg.eos_token_id, 248046};
        std::mt19937_64 fallback_rng((uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count());
        struct CachedImage { vision::EncodedImage enc; uint64_t stamp = 0; };
        std::unordered_map<uint64_t, CachedImage> image_cache;
        size_t image_cache_rows = 0;
        uint64_t image_stamp = 0;
        std::vector<uint64_t> last_state_img_hashes;
        bool quit = false;
        while (!quit) {
            std::string line;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&]() { return !cmds.empty() || eof.load(); });
                if (cmds.empty()) break;
                line = cmds.front();
                cmds.pop_front();
            }
            auto f = split_ws(line);
            if (f.empty()) continue;
            if (f[0] == "QUIT") break;
            if (f[0] != "GEN") {
                if (f[0] == "VRAM") {
                    std::printf("VRAM expert_slots=%d expert_cache_mib=%.0f vram_free_mib=0\n",
                                model.expert_cache_slots(),
                                model.expert_cache_slots() * 1.589248);
                    std::fflush(stdout);
                }
                continue;
            }
            stop_requested.store(false);
            if (f.size() < 2) {
                std::printf("ERR malformed GEN\n");
                std::fflush(stdout);
                continue;
            }
            int max_new = to_int(f[1]);
            std::vector<std::string> kv;
            std::string ids_str;
            for (size_t i = 2; i < f.size(); ++i) {
                if (f[i].find('=') != std::string::npos) kv.push_back(f[i]);
                else ids_str = f[i];
            }
            Sampling st = parse_sampling(kv);
            bool prefill_only = false;
            for (const auto& tok : kv)
                if (tok == "prefill=1") prefill_only = true;
            std::vector<int> prompt;
            if (!ids_str.empty()) prompt = parse_ids(ids_str);
            if (prompt.empty()) {
                std::printf("ERR empty prompt\n");
                std::fflush(stdout);
                continue;
            }
            const bool has_images = !st.images.empty();
            std::vector<float> vision_rows;
            std::vector<GpuModel::VisionSpan> vision_spans;
            std::vector<int32_t> vision_mrope;
            int64_t vision_mrope_cells = 0;
            std::vector<uint64_t> cur_img_hashes;
            if (has_images) {
                if (!vision_ready) {
                    std::printf("ERR image: vision is disabled or this model has no vision tower\n");
                    std::fflush(stdout);
                    continue;
                }
                int npad = 0;
                for (int id : prompt) if (id == 248056) ++npad;
                if (npad != (int)st.images.size()) {
                    std::printf("ERR image: prompt has %d image placeholders but %zu images were sent\n",
                                npad, st.images.size());
                    std::fflush(stdout);
                    continue;
                }
                struct Grid { int rows, gx, gy; };
                auto& all_rows = vision_rows;
                auto& spans = vision_spans;
                std::vector<Grid> grids;
                std::vector<int> expanded;
                expanded.reserve(prompt.size() + 256);
                int64_t row_start = 0;
                std::string ierr;
                bool iok = true;
                size_t img_i = 0;
                for (int id : prompt) {
                    if (id == 248056) {
                        const std::string& ipath = st.images[img_i];
                        std::vector<uint8_t> ibytes;
                        {
                            std::ifstream fi(ipath, std::ios::binary);
                            if (!fi) { iok = false; ierr = "cannot open image file " + ipath; break; }
                            ibytes.assign((std::istreambuf_iterator<char>(fi)),
                                          std::istreambuf_iterator<char>());
                        }
                        const uint64_t ih = hash_bytes(ibytes.data(), ibytes.size());
                        cur_img_hashes.push_back(ih);
                        auto itc = image_cache.find(ih);
                        if (itc != image_cache.end()) {
                            itc->second.stamp = ++image_stamp;
                            const vision::EncodedImage& enc = itc->second.enc;
                            const int start = (int)expanded.size();
                            expanded.insert(expanded.end(), (size_t)enc.rows, 248056);
                            spans.push_back(GpuModel::VisionSpan{start, enc.rows, row_start});
                            all_rows.insert(all_rows.end(), enc.embeddings.begin(), enc.embeddings.end());
                            row_start += enc.rows;
                            grids.push_back(Grid{enc.rows, enc.gx, enc.gy});
                            ++img_i;
                            continue;
                        }
                        vision::EncodedImage enc;
                        if (!model.encode_image_file(ipath, enc, ierr)) {
                            iok = false;
                            break;
                        }
                        const int start = (int)expanded.size();
                        expanded.insert(expanded.end(), (size_t)enc.rows, 248056);
                        spans.push_back(GpuModel::VisionSpan{start, enc.rows, row_start});
                        all_rows.insert(all_rows.end(), enc.embeddings.begin(), enc.embeddings.end());
                        row_start += enc.rows;
                        grids.push_back(Grid{enc.rows, enc.gx, enc.gy});
                        ++img_i;
                        // Cache encoded rows (bounded: 8 images / 16384 rows).
                        if ((int)enc.rows > 0 && enc.rows <= 16384) {
                            CachedImage ci;
                            ci.enc = std::move(enc);
                            ci.stamp = ++image_stamp;
                            image_cache_rows += (size_t)ci.enc.rows;
                            image_cache[ih] = std::move(ci);
                            while (image_cache.size() > 8 || image_cache_rows > 16384) {
                                auto ev = image_cache.end();
                                uint64_t best = UINT64_MAX;
                                for (auto it = image_cache.begin(); it != image_cache.end(); ++it) {
                                    if (it->second.stamp < best) { best = it->second.stamp; ev = it; }
                                }
                                if (ev == image_cache.end()) break;
                                image_cache_rows -= (size_t)ev->second.enc.rows;
                                image_cache.erase(ev);
                            }
                        }
                    } else {
                        expanded.push_back(id);
                    }
                }
                if (!iok) {
                    model.reset();
                    std::printf("ERR image: %s\n", ierr.c_str());
                    std::fflush(stdout);
                    continue;
                }
                const int64_t cells = max_context + 64;
                std::vector<int32_t> mrope((size_t)cells * 3, 0);
                int64_t p = 0;
                size_t ci = 0, gi = 0;
                bool mok = true;
                while (ci < expanded.size()) {
                    if (expanded[ci] != 248056) {
                        mrope[ci * 3] = mrope[ci * 3 + 1] = mrope[ci * 3 + 2] = (int32_t)p;
                        ++p;
                        ++ci;
                        continue;
                    }
                    if (gi >= grids.size()) { mok = false; break; }
                    const Grid& g = grids[gi++];
                    if (ci + (size_t)g.rows > expanded.size()) { mok = false; break; }
                    for (int j = 0; j < g.rows; ++j) {
                        if (expanded[ci + (size_t)j] != 248056) { mok = false; break; }
                        mrope[(ci + (size_t)j) * 3] = (int32_t)p;
                        mrope[(ci + (size_t)j) * 3 + 1] = (int32_t)(p + j / g.gx);
                        mrope[(ci + (size_t)j) * 3 + 2] = (int32_t)(p + j % g.gx);
                    }
                    if (!mok) break;
                    ci += (size_t)g.rows;
                    p += std::max(g.gx, g.gy);
                }
                if (!mok || gi != grids.size()) {
                    model.reset();
                    std::printf("ERR image: malformed image placeholder run\n");
                    std::fflush(stdout);
                    continue;
                }
                for (int64_t c = (int64_t)expanded.size(); c < cells; ++c)
                    mrope[(size_t)c * 3] = mrope[(size_t)c * 3 + 1] = mrope[(size_t)c * 3 + 2] =
                        (int32_t)(p + (c - (int64_t)expanded.size()));
                vision_mrope = std::move(mrope);
                vision_mrope_cells = cells;
                prompt.swap(expanded);
            }
            if ((int64_t)prompt.size() >= max_context) {
                std::printf("ERR prompt does not fit (%zu >= %lld)\n", prompt.size(), (long long)max_context);
                std::fflush(stdout);
                continue;
            }
            int left = max_new;
            if ((int64_t)prompt.size() + left > max_context)
                left = (int)std::max<int64_t>(0, max_context - (int64_t)prompt.size());

            // Prefix reuse: keep state when the new prompt starts with all processed tokens; otherwise
            // replay the prompt from token 0 (state reset).  (Checkpointed partial rewind is future work.)
            int reused = 0;
            int common = 0;
            const bool img_state_ok = (cur_img_hashes == last_state_img_hashes);
            if (st.cache_prompt && img_state_ok) {
                size_t lim = std::min(prompt.size(), processed_tokens.size());
                while ((size_t)common < lim && prompt[(size_t)common] == processed_tokens[(size_t)common]) ++common;
            }
            if (common > 0 && common == (int)processed_tokens.size() &&
                (common < (int)prompt.size() || prefill_only || max_new <= 0)) {
                reused = common;
            } else {
                reused = 0;
                model.reset();
                processed_tokens.clear();
            }
            if (has_images) {
                model.set_vision_context(std::move(vision_rows), std::move(vision_spans),
                                         vision_mrope, vision_mrope_cells);
            }
            last_state_img_hashes = cur_img_hashes;

            auto t_start = now_ms();
            double t_prefill0 = now_ms();
            std::vector<float> logits;
            bool cancelled = false;
            int prompt_read = reused;
            if (reused > 0) {
                std::printf("RESUME %d\n", reused);
                std::fflush(stdout);
            }
            {
                const bool need_logits = (!prefill_only && left > 0);
                const int total_new = (int)prompt.size() - reused;
                const int bulk = need_logits ? total_new - 1 : total_new;
                if (bulk > 0) {
                    std::vector<int64_t> ptok;
                    ptok.reserve((size_t)bulk);
                    for (int i = reused; i < reused + bulk; ++i) ptok.push_back(prompt[(size_t)i]);
                    model.forward_prefill(ptok, [&](int64_t done) {
                        const int pr = reused + (int)done;
                        double el = (now_ms() - t_prefill0) / 1000.0;
                        double rate = el > 0 ? (double)(pr - reused) / el : 0.0;
                        std::printf("PP %d %zu %.3f %.2f\n", pr, prompt.size(), el * 1000.0, rate);
                        std::fflush(stdout);
                    });
                    for (int i = reused; i < reused + bulk; ++i)
                        processed_tokens.push_back(prompt[(size_t)i]);
                    prompt_read = reused + bulk;
                    if (stop_requested.load()) cancelled = true;
                    double el = (now_ms() - t_prefill0) / 1000.0;
                    double rate = el > 0 ? (double)bulk / el : 0.0;
                    std::printf("PP %d %zu %.3f %.2f\n", prompt_read, prompt.size(), el * 1000.0, rate);
                    std::fflush(stdout);
                }
                if (!cancelled && need_logits) {
                    GpuModelOptions o;
                    o.compute_logits = true;
                    o.trace = false;
                    auto res = model.forward(prompt.back(), o);
                    logits = std::move(res.logits);
                    processed_tokens.push_back(prompt.back());
                    prompt_read = (int)prompt.size();
                    double el = (now_ms() - t_prefill0) / 1000.0;
                    double rate = el > 0 ? (double)(prompt.size() - reused) / el : 0.0;
                    std::printf("PP %d %zu %.3f %.2f\n", prompt_read, prompt.size(), el * 1000.0, rate);
                    std::fflush(stdout);
                }
            }
            double prompt_ms = now_ms() - t_prefill0;
            chat_history.clear();
            chat_history.reserve(prompt.size() + 64);
            for (int id : prompt) chat_history.push_back(id);

            auto emit_done = [&](int generated, const char* finish, double decode_ms, int pread) {
                std::printf("DONE %d %zu %.3f %.3f %s 0 0 %d 0 0 0 0 0.0 %d 0\n", generated,
                            prompt.size(), prompt_ms, decode_ms, finish, reused, pread);
                std::fflush(stdout);
            };

            if (cancelled) {
                emit_done(0, "stopped", 0.0, prompt_read);
                continue;
            }
            if (prefill_only || left <= 0) {
                emit_done(0, "length", 0.0, (int)prompt.size());
                continue;
            }

            std::mt19937_64 rng;
            uint64_t seed = st.seed_set ? st.seed : fallback_rng();
            if (seed == 0) seed = 1;
            rng.seed(seed);
            auto t_gen0 = now_ms();
            int generated = 0;
            const char* finish = "length";
            const bool greedy_spec = model.mtp_spec_enabled() && mtp_width > 0 && st.temperature <= 0.0;
            if (greedy_spec && left > 0) {
                auto emit_tok = [&](int tok) -> bool {
                    std::printf("T %d\n", tok);
                    std::fflush(stdout);
                    generated++;
                    chat_history.push_back(tok);
                    if (!st.ignore_eos && eos_ids.count(tok)) { finish = "stop"; return false; }
                    return true;
                };
                int pending = sample_token(logits, st, chat_history, rng);
                bool stop_now = !emit_tok(pending);
                if (!stop_now && generated >= left) { finish = "length"; stop_now = true; }
                GpuModelOptions o;
                o.compute_logits = true;
                o.trace = false;
                // Adaptive speculative scheduling: if recent MTP draft acceptance is low, temporarily
                // pause speculation (ordinary exact greedy steps keep MTP state in sync) and probe
                // again after a short window. High-acceptance workloads stay on the speculative path.
                int acc_window_acc = 0, acc_window_draft = 0;
                int pause_remaining = 0;
                constexpr double kMinAccept = 0.75;
                while (!stop_now) {
                    if (stop_requested.load()) { finish = "stopped"; break; }
                    const int rem = left - generated;
                    const int64_t K = model.cache_len();
                    const int64_t room = max_context - K - 1;
                    int w = (int)std::min<int64_t>(mtp_width, std::max<int64_t>(0, room));
                    const bool paused = pause_remaining > 0;
                    if (paused) --pause_remaining;
                    if (paused || w < 1 || rem <= 1) {
                        // Tail/context fallback: ordinary exact greedy step (also advances MTP state).
                        auto res = model.forward((int64_t)pending, o);
                        processed_tokens.push_back(pending);
                        int t = sample_token(res.logits, st, chat_history, rng);
                        if (!emit_tok(t)) stop_now = true;
                        else if (generated >= left) { finish = "length"; stop_now = true; }
                        pending = t;
                        continue;
                    }
                    // pending is already emitted and not yet consumed by the target; a speculative
                    // round consumes pending + accepted drafts and returns accepted drafts + bonus.
                    SpecRoundOutput rd = model.forward_spec_greedy_round((int64_t)pending, w);
                    acc_window_acc += rd.accepted;
                    acc_window_draft += rd.drafted;
                    if (acc_window_draft >= 8) {
                        if ((double)acc_window_acc / (double)acc_window_draft < kMinAccept)
                            pause_remaining = 32;
                        acc_window_acc = 0;
                        acc_window_draft = 0;
                    }
                    processed_tokens.push_back(pending);
                    for (int i = 0; i < rd.accepted && i < (int)rd.tokens.size(); ++i)
                        processed_tokens.push_back((int)rd.tokens[(size_t)i]);
                    bool emitted_all = true;
                    for (size_t i = 0; i < rd.tokens.size(); ++i) {
                        if (generated >= left) { emitted_all = false; break; }
                        int t = (int)rd.tokens[i];
                        if (!emit_tok(t)) { stop_now = true; emitted_all = false; break; }
                    }
                    if (!emitted_all) break;
                    if (generated >= left) { finish = "length"; break; }
                    pending = rd.tokens.empty() ? pending : (int)rd.tokens.back();
                }
            } else {
                for (int g = 0; g < left; ++g) {
                    if (stop_requested.load()) { finish = "stopped"; break; }
                    int tok = sample_token(logits, st, chat_history, rng);
                    std::printf("T %d\n", tok);
                    std::fflush(stdout);
                    generated++;
                    chat_history.push_back(tok);
                    if (!st.ignore_eos && eos_ids.count(tok)) { finish = "stop"; break; }
                    if (g + 1 >= left) { finish = "length"; break; }
                    // Advance state by the generated token to get the next logits.
                    if (stop_requested.load()) { finish = "stopped"; break; }
                    GpuModelOptions o;
                    o.compute_logits = true;
                    o.trace = false;
                    auto res = model.forward(tok, o);
                    processed_tokens.push_back(tok);
                    logits = std::move(res.logits);
                }
            }
            double decode_ms = now_ms() - t_gen0;
            emit_done(generated, finish, decode_ms, (int)prompt.size());
            (void)t_start;
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "xxq fatal: %s\n", e.what());
        try { std::printf("ERR fatal: %s\n", e.what()); std::fflush(stdout); } catch (...) {}
        return 1;
    }
}
