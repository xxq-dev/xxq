// Qwen4/Qwen3-VL compatible vision tower (BF16 weights streamed from the checkpoint, FP32 residual).
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <cuda_runtime_api.h>
#include <vector>

namespace xxq {
class ModelWeights;
}

namespace xxq::vision {

struct EncodedImage {
    int rows = 0;       // merged tokens
    int gx = 0, gy = 0; // merged grid width/height
    std::vector<float> embeddings;  // [rows][2048]
};

struct VisionLayout {
    size_t n_patches = 0;
    int n_merged = 0;
    int gx_patches = 0, gy_patches = 0;  // patch grid
    size_t off_patches = 0;   // bf16 [n][1536]
    size_t off_x = 0;         // float [n][1152]
    size_t off_g = 0;         // float [n][4304]
    size_t off_act = 0;       // bf16 [n][4304]
    size_t off_rope = 0;      // float [n][72]
    size_t off_q = 0;         // half [16][n][80]
    size_t off_k = 0;
    size_t off_v = 0;
    size_t off_out = 0;       // float [m][2048]
    size_t off_pos = 0;       // float [2304][1152]
    size_t off_patch_w = 0;   // bf16 [1152][1536] (checkpoint layout)
    size_t off_patch_b = 0;   // float [1152]
    size_t off_mnorm_w = 0;   // float [1152]
    size_t off_mnorm_b = 0;   // float [1152]
    size_t off_mm1_w = 0;     // bf16 [4608][4608]
    size_t off_mm1_b = 0;     // float [4608]
    size_t off_mm2_w = 0;     // bf16 [2048][4608]
    size_t off_mm2_b = 0;     // float [2048]
    size_t off_layer = 0;     // one layer's weights (reused for every layer)
    size_t layer_bytes = 0;
    size_t total = 0;
};

VisionLayout make_vision_layout(int patches_cols, int patches_rows);

/// BF16 tensor-core GEMM: Y[M][N] = X[M][K] . W[N][K]^T (bf16 inputs, fp32 accumulation).
void bf16_gemm_tc(const uint16_t* x, const uint16_t* w, float* y, int M, int N, int K,
                  cudaStream_t s = 0);

/// Encode prepared patch rows with the weights in W using the caller-provided device workspace.
bool vision_encode_gpu(const ModelWeights& W, const std::vector<float>& patches,
                       int canvas_w, int canvas_h, const VisionLayout& layout,
                       void* workspace_dev, size_t workspace_bytes,
                       EncodedImage& out, std::string& err);

}  // namespace xxq::vision
