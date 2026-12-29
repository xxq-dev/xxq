// GGML block quantization geometry and reference dequantization (pure C++20, no CUDA).
#pragma once

#include <cstddef>
#include <cstdint>

namespace xxq::ggml {

// GGML type ids supported by this module (ids match ggml.h and GGUF).
enum Type : int {
    kF32 = 0,
    kF16 = 1,
    kQ8_0 = 8,
    kQ4_K = 12,
    kQ5_K = 13,
    kQ6_K = 14,
    kIQ2_XXS = 16,
    kIQ2_XS = 17,
    kIQ3_XXS = 18,
    kIQ3_S = 21,
    kIQ2_S = 22,
    kIQ4_XS = 23,
    kIQ1_M = 29,
    kBF16 = 30,
};

// Human-readable type name ("F32", "Q4_K", ...); "unknown" for ids outside the supported set.
const char* type_name(int type);

// True when this module knows the type's block geometry and dequantizer.
bool type_valid(int type);

// Block geometry: elements per block and bytes per block. Both return 0 for unsupported types.
int type_block_elems(int type);
std::size_t type_block_bytes(int type);

// Bytes needed to store n_elems values of `type`. Throws std::invalid_argument when the type is
// unsupported, n_elems is not a multiple of the block element count, or the size overflows.
uint64_t row_bytes(int type, uint64_t n_elems);

// IEEE half / bfloat16 to fp32, bit-exact with ggml's conversions (ggml-impl.h).
float fp16_to_fp32(uint16_t h);
float bf16_to_fp32(uint16_t b);

// Dequantize n_elems values from `src` to `dst`; n_elems must be a multiple of the type's block
// element count. Arithmetic follows ggml-quants.c in the same operation order (no reassociation).
// Throws std::invalid_argument on an unsupported type, bad element count, or null pointers.
void dequant_row(int type, const void* src, std::size_t n_elems, float* dst);

// Convenience dot product: dequantizes each block and accumulates dst[i] * x[i] in fp32.
float dot_row(int type, const void* src, std::size_t n_elems, const float* x);

}  // namespace xxq::ggml
