// Image decoding and Qwen-VL (smart resize / bicubic / normalization / patch layout) preprocessing.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace xxq::vision {

struct Image {
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;  // interleaved RGB
};

struct Size {
    int w = 0, h = 0;
    bool operator==(const Size& o) const { return w == o.w && h == o.h; }
};

struct Geometry {
    int patch = 16;
    int merge = 2;
    int64_t min_pixels = 65536;
    int64_t max_pixels = 16777216;
};

/// JPEG, PNG, BMP or GIF (first frame) from memory; alpha composited over white.
bool decode_image(const uint8_t* data, size_t len, Image& out, std::string& err,
                  int64_t max_pixels = 64ll << 20);

/// Qwen2-VL/Qwen4 smart_resize arithmetic: both sides multiple of patch*merge, pixel count in
/// [min_pixels, max_pixels] (max_pixels may be lowered by the caller's cap).
Size fit_size(int w, int h, const Geometry& g);

/// Pillow-style bicubic resample (scalar path, deterministic fixed-point taps).
Image resize_bicubic_to(const Image& src, int w, int h);

/// Decode preprocess input into the vision tower's patch rows (float values rounded to BF16):
/// [n_patches][3 * 2 * 16 * 16] in (channel, temporal, row, col) order, patches in 2x2 merge order.
/// |patches| is empty if the image is invalid.
bool prepare_image(const uint8_t* data, size_t len, const Geometry& g,
                   std::vector<float>& patches, Size& canvas, std::string& err,
                   int64_t max_pixels_override = 0);

}  // namespace xxq::vision
