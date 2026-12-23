// MTP draft acceptance probe: runs trunk prompt token-loop, populates MTP cache from shifted trunk
// hidden streams, drafts W greedy tokens, then checks them against the trunk's own greedy continuation.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "../src/engine/gpu_model.hpp"
using namespace xxq;
static int argmax(const std::vector<float>& v) {
    int bi = 0;
    for (size_t i = 1; i < v.size(); ++i) if (v[i] > v[(size_t)bi]) bi = (int)i;
    return bi;
}
int main(int argc, char** argv) {
    if (argc < 5) { std::fprintf(stderr, "usage: %s <pack> <ids_file> <W> <experts> [ram_experts]\n", argv[0]); return 2; }
    setenv("XXQ_MTP_PROBE", "1", 1);
    std::string pack = argv[1], ids_file = argv[2];
    int W = std::atoi(argv[3]), experts = std::atoi(argv[4]);
    int ram_experts = argc > 5 ? std::atoi(argv[5]) : 2048;
    std::vector<int64_t> ids;
    {
        std::ifstream f(ids_file);
        std::string s; std::getline(f, s);
        std::stringstream ss(s);
        std::string tok;
        while (std::getline(ss, tok, ',')) if (!tok.empty()) ids.push_back(std::atoll(tok.c_str()));
    }
    if (ids.empty()) { std::fprintf(stderr, "empty ids\n"); return 2; }
    try {
        ModelWeights Wm; Wm.open(pack);
        GpuModel g(Wm, experts, 4096, ram_experts, "/tmp/opencode/mtp_probe_kv.bin");
        g.reset();
        if (!g.mtp_probe_enabled()) { std::fprintf(stderr, "mtp probe not enabled\n"); return 2; }
        const int P = (int)ids.size();
        const int hc_dim = Wm.cfg.hc_count * Wm.cfg.hidden_size;
        std::vector<std::vector<float>> hidden((size_t)P);
        std::vector<float> last_logits;
        for (int i = 0; i < P; ++i) {
            GpuModelOptions o; o.trace = false; o.compute_logits = (i == P - 1);
            auto r = g.forward(ids[(size_t)i], o);
            hidden[(size_t)i] = g.mtp_get_last_trunk_hidden();
            if (i == P - 1) last_logits = std::move(r.logits);
        }
        {
            float hmx = 0, hsum = 0;
            for (float v : hidden[(size_t)P - 1]) { hmx = std::max(hmx, v); hsum += v; }
            std::printf("hidden_max=%.4f hidden_sum=%.4f\n", hmx, hsum);
        }
        int t0 = argmax(last_logits);
        {
            float mx = -1e30f; int mi = -1; int nan = 0;
            for (size_t z = 0; z < last_logits.size(); ++z) {
                if (last_logits[z] != last_logits[z]) nan++;
                else if (last_logits[z] > mx) { mx = last_logits[z]; mi = (int)z; }
            }
            std::printf("trunk_logits size=%zu nan=%d argmax=%d max=%.4f first=%.4f\n",
                        last_logits.size(), nan, mi, mx, last_logits.empty() ? 0.0f : last_logits[0]);
        }
        std::vector<float> zero((size_t)hc_dim, 0.0f);
        int mtp_self_pred = -1;
        for (int i = 0; i < P; ++i) {
            const std::vector<float>* th = (i == 0) ? &zero : &hidden[(size_t)i - 1];
            auto lg = g.mtp_probe_forward(ids[(size_t)i], i, th);
            if (i == P - 1) mtp_self_pred = argmax(lg);
        }
        std::vector<int64_t> draft((size_t)W);
        std::vector<int> draft_src((size_t)W);
        int64_t tok = t0;
        for (int w = 0; w < W; ++w) {
            const std::vector<float>* th = (w == 0) ? &hidden[(size_t)P - 1] : nullptr;
            auto lg = g.mtp_probe_forward(tok, P + w, th);
            draft[(size_t)w] = argmax(lg);
            draft_src[(size_t)w] = argmax(lg);
            tok = draft[(size_t)w];
        }
        // Verify against trunk greedy continuation starting from fed token t0.
        std::vector<int64_t> truth((size_t)W);
        tok = t0;
        for (int w = 0; w < W; ++w) {
            GpuModelOptions o; o.trace = false; o.compute_logits = true;
            auto r = g.forward(tok, o);
            truth[(size_t)w] = argmax(r.logits);
            tok = truth[(size_t)w];
        }
        int accept = 0;
        while (accept < W && draft[(size_t)accept] == truth[(size_t)accept]) accept++;
        std::printf("prompt_tokens=%d t0=%llu mtp_prefill_pred=%d match_t0=%d W=%d accepted_prefix=%d\n",
                    P, (unsigned long long)t0, mtp_self_pred, mtp_self_pred == t0 ? 1 : 0, W, accept);
        std::printf("draft:");
        for (int w = 0; w < W; ++w) std::printf(" %lld", (long long)draft[(size_t)w]);
        std::printf("\ntruth:");
        for (int w = 0; w < W; ++w) std::printf(" %lld", (long long)truth[(size_t)w]);
        std::printf("\n");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
