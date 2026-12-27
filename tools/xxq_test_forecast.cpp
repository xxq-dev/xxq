// Standalone parity & latency check for ExpertForecaster (no CUDA required).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "../src/engine/expert_forecast.hpp"
#include "../src/quant/fp16.hpp"

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <model.xxqf1> <trace.xxqtrc> <steps> [dump_bin]\n", argv[0]);
        return 2;
    }
    const std::string model_path = argv[1];
    const std::string trace_path = argv[2];
    const int steps = std::atoi(argv[3]);
    const char* dump_path = argc > 4 ? argv[4] : nullptr;

    FILE* fp = std::fopen(trace_path.c_str(), "rb");
    if (!fp) { std::perror("fopen trace"); return 1; }
    char magic[8];
    uint32_t hdr[6];
    if (std::fread(magic, 1, 8, fp) != 8 || std::memcmp(magic, "XXQTRC1\0", 8) != 0 ||
        std::fread(hdr, 4, 6, fp) != 6) {
        std::fprintf(stderr, "bad trace header\n");
        std::fclose(fp);
        return 1;
    }
    const int n_layers = (int)hdr[1], n_experts = (int)hdr[2];
    const int top_k = (int)hdr[3], hidden_dim = (int)hdr[4];

    xxq::ExpertForecaster fc;
    std::string err;
    if (!fc.load(model_path, n_layers, n_experts, hidden_dim, err)) {
        std::fprintf(stderr, "load failed: %s\n", err.c_str());
        std::fclose(fp);
        return 1;
    }

    std::vector<uint16_t> h16((size_t)hidden_dim);
    std::vector<float> h32((size_t)hidden_dim);
    std::vector<uint8_t> sel;
    std::vector<uint16_t> rw16;
    std::vector<float> rw32;
    std::vector<float> probs((size_t)fc.n_pairs() * 4);
    double sum_ms = 0.0, max_ms = 0.0;
    int ran = 0;

    FILE* out = dump_path ? std::fopen(dump_path, "wb") : nullptr;
    for (int i = 0; i < steps; ++i) {
        int32_t rh[4];
        if (std::fread(rh, 4, 4, fp) != 4) break;
        const int rows = rh[0], new_req = rh[2], has_h = rh[3];
        const size_t n_ent = (size_t)rows * (size_t)n_layers * (size_t)top_k;
        sel.resize(n_ent);
        rw16.resize(n_ent);
        rw32.resize(n_ent);
        if (std::fread(h16.data(), 2, (size_t)hidden_dim, fp) != (size_t)hidden_dim ||
            std::fread(sel.data(), 1, n_ent, fp) != n_ent ||
            std::fread(rw16.data(), 2, n_ent, fp) != n_ent) break;
        for (int d = 0; d < hidden_dim; ++d) h32[(size_t)d] = xxq::f16_to_f32(h16[(size_t)d]);
        for (size_t j = 0; j < n_ent; ++j) rw32[j] = xxq::f16_to_f32(rw16[j]);
        fc.step_sync(sel.data(), rw32.data(), rows, top_k, has_h ? h32.data() : nullptr,
                     new_req != 0, probs.data());
        const double ms = fc.last_ms();
        sum_ms += ms;
        if (ms > max_ms) max_ms = ms;
        ran++;
    }
    if (out) {
        std::fwrite(probs.data(), sizeof(float), probs.size(), out);
        std::fclose(out);
    }
    std::fclose(fp);
    std::printf("ran=%d avg_ms=%.3f max_ms=%.3f\n", ran, ran ? sum_ms / ran : 0.0, max_ms);
    return 0;
}
