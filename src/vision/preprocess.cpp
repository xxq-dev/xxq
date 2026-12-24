#include "preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#define STBI_NO_STDIO
#include "stb_image.h"

namespace xxq::vision {
namespace {

constexpr int kBicubicBits = 22;

struct Taps {
    int ksize = 0;
    int max_count = 0;
    std::vector<int> start, count;
    std::vector<int32_t> w;
};

double cubic(double x) {
    constexpr double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}

inline uint8_t clip8(int v) { return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v); }

Taps make_taps(int in, int out) {
    const double scale = (double)in / out;
    const double fscale = std::max(1.0, scale);
    const double support = 2.0 * fscale;
    Taps t;
    t.ksize = (int)std::ceil(support) * 2 + 1;
    t.start.resize(out);
    t.count.resize(out);
    t.w.assign((size_t)out * t.ksize, 0);
    std::vector<double> tmp(t.ksize);
    int max_cnt = 0;
    for (int o = 0; o < out; ++o) {
        const double center = (o + 0.5) * scale;
        int lo = (int)(center - support + 0.5);
        int hi = (int)(center + support + 0.5);
        lo = std::max(lo, 0);
        hi = std::min(hi, in) - lo;
        const double ss = 1.0 / fscale;
        double sum = 0.0;
        for (int i = 0; i < hi; ++i) {
            tmp[i] = cubic((i + lo - center + 0.5) * ss);
            sum += tmp[i];
        }
        for (int i = 0; i < hi; ++i) {
            const double v = sum != 0.0 ? tmp[i] / sum : tmp[i];
            const double s = v * (double)(1 << kBicubicBits);
            t.w[(size_t)o * t.ksize + i] = (int32_t)(s + (v < 0 ? -0.5 : 0.5));
        }
        t.start[o] = lo;
        t.count[o] = hi;
        if (hi > max_cnt) max_cnt = hi;
    }
    t.max_count = max_cnt;
    return t;
}

void resample_x_scalar(const uint8_t* src, uint8_t* dst, int iw, int ih, int ow, const Taps& t) {
    for (int y = 0; y < ih; ++y) {
        const uint8_t* row = src + (size_t)y * iw * 3;
        uint8_t* d = dst + (size_t)y * ow * 3;
        for (int x = 0; x < ow; ++x) {
            const int32_t* k = &t.w[(size_t)x * t.ksize];
            const uint8_t* p = row + (size_t)t.start[x] * 3;
            int32_t s0 = 1 << (kBicubicBits - 1), s1 = s0, s2 = s0;
            for (int i = 0; i < t.count[x]; ++i, p += 3) {
                const int32_t w = k[i];
                s0 += p[0] * w;
                s1 += p[1] * w;
                s2 += p[2] * w;
            }
            d[x * 3] = clip8(s0 >> kBicubicBits);
            d[x * 3 + 1] = clip8(s1 >> kBicubicBits);
            d[x * 3 + 2] = clip8(s2 >> kBicubicBits);
        }
    }
}

void resample_y_row_ring_scalar(const uint8_t* ring, int ring_cap, int start_slot, int cnt,
                                const int32_t* k, uint8_t* dst_row, size_t row_bytes) {
    constexpr size_t kTile = 256;
    const int n0 = std::min(cnt, ring_cap - start_slot);
    const int n1 = cnt - n0;
    const uint8_t* base0 = ring + (size_t)start_slot * row_bytes;
    int32_t acc[kTile];
    for (size_t j0 = 0; j0 < row_bytes; j0 += kTile) {
        const size_t len = std::min(kTile, row_bytes - j0);
        for (size_t j = 0; j < len; ++j) acc[j] = 1 << (kBicubicBits - 1);
        auto accum_seg = [&](const uint8_t* base, const int32_t* ks, int n) {
            int i = 0;
            for (; i + 4 <= n; i += 4) {
                const uint8_t* s0 = base + (size_t)i * row_bytes + j0;
                const uint8_t* s1 = s0 + row_bytes;
                const uint8_t* s2 = s1 + row_bytes;
                const uint8_t* s3 = s2 + row_bytes;
                const int32_t k0 = ks[i], k1 = ks[i + 1], k2 = ks[i + 2], k3 = ks[i + 3];
                for (size_t j = 0; j < len; ++j)
                    acc[j] += s0[j] * k0 + s1[j] * k1 + s2[j] * k2 + s3[j] * k3;
            }
            for (; i < n; ++i) {
                const uint8_t* s = base + (size_t)i * row_bytes + j0;
                const int32_t ki = ks[i];
                for (size_t j = 0; j < len; ++j) acc[j] += s[j] * ki;
            }
        };
        accum_seg(base0, k, n0);
        if (n1 > 0) accum_seg(ring, k + n0, n1);
        for (size_t j = 0; j < len; ++j) dst_row[j0 + j] = clip8(acc[j] >> kBicubicBits);
    }
}

void resample_y_scalar(const uint8_t* src, uint8_t* dst, int iw, int oh, const Taps& t) {
    const size_t row = (size_t)iw * 3;
    for (int y = 0; y < oh; ++y) {
        const uint8_t* base = src + (size_t)t.start[y] * row;
        resample_y_row_ring_scalar(base, t.count[y], 0, t.count[y],
                                   &t.w[(size_t)y * t.ksize], dst + (size_t)y * row, row);
    }
}

inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    // round to nearest even, preserving NaN quiet bit
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    return (uint16_t)(u >> 16);
}

inline float bf16_round_f32(float f) {
    uint32_t u = (uint32_t)f32_to_bf16_bits(f) << 16;
    float out;
    std::memcpy(&out, &u, 4);
    return out;
}

}  // namespace

bool decode_image(const uint8_t* data, size_t len, Image& out, std::string& err, int64_t max_pixels) {
    if (data == nullptr || len == 0) { err = "empty image"; return false; }
    const int n = (int)std::min<size_t>(len, 0x7fffffff);
    int w = 0, h = 0, c = 0;
    if (!stbi_info_from_memory(data, n, &w, &h, &c) || w <= 0 || h <= 0) {
        const char* r = stbi_failure_reason();
        err = (r && r[0]) ? r : "unreadable image";
        return false;
    }
    if (max_pixels <= 0 || (int64_t)w * (int64_t)h > max_pixels) {
        const std::string limit = max_pixels >= (1 << 20) ? std::to_string(max_pixels >> 20) + " megapixels"
                                                          : std::to_string(max_pixels) + " pixels";
        err = "the image is " + std::to_string(w) + "x" + std::to_string(h) + " pixels; the limit is " + limit;
        return false;
    }
    uint8_t* px = stbi_load_from_memory(data, n, &w, &h, &c, 4);
    if (!px) {
        const char* r = stbi_failure_reason();
        err = (r && r[0]) ? r : "unreadable image";
        return false;
    }
    out.w = w;
    out.h = h;
    const size_t np = (size_t)w * h;
    out.rgb.resize(np * 3);
    for (size_t i = 0; i < np; ++i) {
        const uint32_t a = px[i * 4 + 3];
        if (a == 255) {
            out.rgb[i * 3] = px[i * 4];
            out.rgb[i * 3 + 1] = px[i * 4 + 1];
            out.rgb[i * 3 + 2] = px[i * 4 + 2];
        } else {
            const uint32_t ia = 255 - a;
            for (int ch = 0; ch < 3; ++ch) {
                const uint32_t v = (uint32_t)px[i * 4 + ch] * a + 255u * ia;
                out.rgb[i * 3 + ch] = (uint8_t)std::min<uint32_t>(255u, (v + 127u) / 255u);
            }
        }
    }
    stbi_image_free(px);
    return true;
}

Size fit_size(int w, int h, const Geometry& g) {
    if (w <= 0 || h <= 0 || g.patch <= 0 || g.merge <= 0) return {0, 0};
    const int64_t f = (int64_t)g.patch * g.merge;
    const int64_t min_px = g.min_pixels;
    const int64_t max_px = g.max_pixels;
    if (max_px < f * f) return {0, 0};
    auto round_f = [f](double x) { return (int64_t)std::nearbyint(x / (double)f) * f; };
    auto ceil_f = [f](double x) { return (int64_t)std::ceil(x / (double)f) * f; };
    auto floor_f = [f](double x) { return (int64_t)std::floor(x / (double)f) * f; };
    int64_t wb = round_f((double)w), hb = round_f((double)h);
    if (hb * wb > max_px) {
        const double beta = std::sqrt((double)h * (double)w / (double)max_px);
        hb = std::max(f, floor_f((double)h / beta));
        wb = std::max(f, floor_f((double)w / beta));
    } else if (hb * wb < min_px) {
        const double beta = std::sqrt((double)min_px / ((double)h * (double)w));
        hb = ceil_f((double)h * beta);
        wb = ceil_f((double)w * beta);
    }
    hb = std::max(f, hb);
    wb = std::max(f, wb);
    while ((hb / f) * (wb / f) > max_px / (f * f)) {
        if (hb == f && wb == f) break;
        if (hb == f) {
            wb = std::max(f, (max_px / (f * f)) * f);
        } else if (wb == f) {
            hb = std::max(f, (max_px / (f * f)) * f);
        } else {
            const double beta = std::sqrt((double)hb * (double)wb / (double)max_px);
            const int64_t h2 = std::max(f, floor_f((double)hb / beta));
            const int64_t w2 = std::max(f, floor_f((double)wb / beta));
            if (h2 == hb && w2 == wb) {
                if (hb > wb) hb -= f; else wb -= f;
            } else {
                hb = h2;
                wb = w2;
            }
        }
    }
    return {(int)wb, (int)hb};
}

Image resize_bicubic_to(const Image& s, int ow, int oh) {
    Image d;
    d.w = ow;
    d.h = oh;
    if (s.w <= 0 || s.h <= 0 || ow <= 0 || oh <= 0) return d;
    const bool hx = ow != s.w, hy = oh != s.h;
    if (hx && hy) {
        const Taps tx = make_taps(s.w, ow);
        const Taps ty = make_taps(s.h, oh);
        d.rgb.resize((size_t)ow * oh * 3);
        const int ring_cap = std::min(s.h, (ty.max_count + 15) & ~7);
        const size_t src_row = (size_t)s.w * 3;
        const size_t mid_row = (size_t)ow * 3;
        auto ring = std::make_unique_for_overwrite<uint8_t[]>((size_t)ring_cap * mid_row);
        int produced = 0;
        for (int y = 0; y < oh; ++y) {
            const int need = ty.start[y] + ty.count[y];
            while (produced < need) {
                const int batch = std::min(8, s.h - produced);
                resample_x_scalar(s.rgb.data() + (size_t)produced * src_row,
                                  ring.get() + (size_t)(produced % ring_cap) * mid_row,
                                  s.w, batch, ow, tx);
                produced += batch;
            }
            resample_y_row_ring_scalar(ring.get(), ring_cap, ty.start[y] % ring_cap, ty.count[y],
                                       &ty.w[(size_t)y * ty.ksize],
                                       d.rgb.data() + (size_t)y * mid_row, mid_row);
        }
    } else if (hx) {
        d.rgb.resize((size_t)ow * s.h * 3);
        resample_x_scalar(s.rgb.data(), d.rgb.data(), s.w, s.h, ow, make_taps(s.w, ow));
    } else if (hy) {
        d.rgb.resize((size_t)s.w * oh * 3);
        resample_y_scalar(s.rgb.data(), d.rgb.data(), s.w, oh, make_taps(s.h, oh));
    } else {
        d.rgb = s.rgb;
    }
    return d;
}

bool prepare_image(const uint8_t* data, size_t len, const Geometry& g,
                   std::vector<float>& patches, Size& canvas, std::string& err,
                   int64_t max_pixels_override) {
    Geometry geo = g;
    if (max_pixels_override > 0 && max_pixels_override < geo.max_pixels) geo.max_pixels = max_pixels_override;
    if (geo.max_pixels < geo.min_pixels) geo.min_pixels = geo.max_pixels;
    Image img;
    if (!decode_image(data, len, img, err)) return false;
    canvas = fit_size(img.w, img.h, geo);
    if (canvas.w <= 0 || canvas.h <= 0) {
        err = "image dimensions do not fit the vision processor";
        return false;
    }
    Image resized = (img.w == canvas.w && img.h == canvas.h) ? std::move(img)
                                                             : resize_bicubic_to(img, canvas.w, canvas.h);
    const int P = geo.patch, M = geo.merge;
    const int gh = canvas.h / P, gw = canvas.w / P;
    if (gh <= 0 || gw <= 0 || gh % M || gw % M) {
        err = "canvas is not a whole number of patch merge groups";
        return false;
    }
    const size_t row_vals = (size_t)3 * 2 * P * P;
    patches.resize((size_t)gh * gw * row_vals);
    const size_t plane = (size_t)canvas.w * canvas.h;
    size_t n = 0;
    for (int cy = 0; cy < gh / M; ++cy) {
        for (int cx = 0; cx < gw / M; ++cx) {
            for (int dy = 0; dy < M; ++dy) {
                for (int dx = 0; dx < M; ++dx, ++n) {
                    float* dst = patches.data() + n * row_vals;
                    const int py = cy * M + dy, px = cx * M + dx;
                    for (int c = 0; c < 3; ++c) {
                        float vals[256];
                        for (int ky = 0; ky < P; ++ky) {
                            const uint8_t* rowp = resized.rgb.data() +
                                ((size_t)(py * P + ky) * canvas.w + (size_t)px * P) * 3 + (size_t)c;
                            for (int kx = 0; kx < P; ++kx) {
                                float v = (float)rowp[kx * 3] * (1.0f / 255.0f);
                                v = (v - 0.5f) / 0.5f;
                                vals[ky * P + kx] = bf16_round_f32(v);
                            }
                        }
                        float* d0 = dst + ((size_t)c * 2 * P * P);
                        float* d1 = d0 + P * P;
                        std::memcpy(d0, vals, P * P * sizeof(float));
                        std::memcpy(d1, vals, P * P * sizeof(float));
                    }
                }
            }
        }
    }
    (void)plane;
    return true;
}

}  // namespace xxq::vision
