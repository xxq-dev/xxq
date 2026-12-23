// VRAM fit report for 200K/1M context with lazy vision/MTP sections.
// usage: xxq-test-vram-fit <pack_dir>
#include <cstdio>
#include <string>
#include <cuda_runtime.h>
#include "../src/engine/gpu_model.hpp"
using namespace xxq;
int main(int argc, char** argv) {
    if (argc < 2) return 2;
    ModelWeights W;
    W.open(argv[1]);
    const size_t vision_bytes = W.pack.section("vision").size;
    const size_t mtp_bytes = W.pack.has_section("mtp") ? W.pack.section("mtp").size : 0;
    const int64_t ctxs[] = {8192, 200000, 1000000};
    for (int64_t ctx : ctxs) {
        char kv[128];
        std::snprintf(kv, sizeof(kv), "/tmp/opencode/fit_%lld.bin", (long long)ctx);
        GpuModel m(W, 512, ctx, 2048, kv);
        m.reset();
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        std::printf("ctx=%lld model_vram=%.1f MiB cuda_free=%.1f MiB vision=%.1f MiB mtp=%.1f MiB vision_fits=%d both_fit=%d\n",
                    (long long)ctx, m.vram_bytes_used() / (1024.0 * 1024.0),
                    free_b / (1024.0 * 1024.0), vision_bytes / (1024.0 * 1024.0),
                    mtp_bytes / (1024.0 * 1024.0),
                    (vision_bytes + (64ull << 20) <= free_b) ? 1 : 0,
                    (vision_bytes + mtp_bytes + (64ull << 20) <= free_b) ? 1 : 0);
    }
    return 0;
}
