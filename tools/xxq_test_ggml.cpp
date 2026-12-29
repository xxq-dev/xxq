// Standalone validation for the pure-C++20 GGML quant math and GGUF v3 reader.
// Build from the xxq directory:
//   g++ -O2 -std=c++20 -Wall -Wextra -Isrc tools/xxq_test_ggml.cpp src/ggml/ggml_quant.cpp
//       src/ggml/gguf.cpp -o /tmp/xxq_test_ggml
//
// Default run checks the Qwen4-35B-A3B-GSQ-RCO GGUF files. Pass two/three paths to override:
//   xxq_test_ggml [main.gguf ngram.gguf [mtp.gguf]]
// Or write deterministic quant fixtures for an external reference dequantizer:
//   xxq_test_ggml --dump-fixtures <dir>

#include "ggml/ggml_quant.hpp"
#include "ggml/gguf.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace xxq::ggml;

constexpr const char* kDefaultMain =
    "/home/e0u/Projects/models/Qwen4-35B-A3B-GSQ-RCO-GGUF/"
    "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
constexpr const char* kDefaultNgram =
    "/home/e0u/Projects/models/Qwen4-35B-A3B-GSQ-RCO-GGUF/ngram/"
    "Qwen4-35B-A3B-ngram-Q8_0.gguf";
constexpr const char* kDefaultMtp =
    "/home/e0u/Projects/models/Qwen4-35B-A3B-GSQ-RCO-GGUF/MTP/"
    "dflash-Qwen4-35B-A3B-Q8_0.gguf";

int g_passed = 0;
int g_failed = 0;

void check(bool ok, const std::string& what) {
    if (ok) {
        ++g_passed;
        std::printf("  PASS  %s\n", what.c_str());
    } else {
        ++g_failed;
        std::printf("  FAIL  %s\n", what.c_str());
    }
}

void section(const char* name) { std::printf("\n== %s ==\n", name); }

template <class F>
bool throws_runtime(F&& f) {
    try {
        f();
    } catch (const std::runtime_error&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

template <class F>
bool throws_invalid(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

std::string hex64(uint64_t v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "0x%016llx", static_cast<unsigned long long>(v));
    return buf;
}

uint32_t bits_of(float f) { return std::bit_cast<uint32_t>(f); }

void write_u16(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v);
    p[1] = static_cast<uint8_t>(v >> 8);
}

void write_u32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>(v >> (8 * i)));
}

void write_u64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>(v >> (8 * i)));
}

void write_str(std::vector<uint8_t>& b, const std::string& s) {
    write_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

uint32_t read_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

uint16_t read_u16(const uint8_t* p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                 static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8));
}

// Tiny independent fp16 -> fp32 reference (exact for finite values; NaN payload not modelled).
float ref_fp16(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1f;
    const uint32_t mant = h & 0x3ff;
    if (exp == 0) {
        if (mant == 0) return std::bit_cast<float>(sign);
        const double v = std::ldexp(static_cast<double>(mant), -24);
        return static_cast<float>(sign ? -v : v);
    }
    if (exp == 31) {
        return std::bit_cast<float>(sign | 0x7f800000u | (mant << 13));
    }
    const double v = std::ldexp(1.0 + static_cast<double>(mant) / 1024.0,
                                static_cast<int>(exp) - 15);
    return static_cast<float>(sign ? -v : v);
}

// ------------------------------------------------------------------ fixtures

struct FixtureSpec {
    int type;
    int nblocks;  // element count for scalar types, block count otherwise
};

constexpr FixtureSpec kFixtureSpecs[] = {
    {kF32, 1024},     {kF16, 2048},     {kBF16, 1024},   {kQ8_0, 16},
    {kQ4_K, 8},       {kQ5_K, 8},       {kQ6_K, 8},      {kIQ2_XXS, 64},
    {kIQ2_XS, 128},   {kIQ3_XXS, 64},   {kIQ3_S, 128},   {kIQ2_S, 128},
    {kIQ4_XS, 8},     {kIQ1_M, 256},
};

// FNV-1a 64 over the little-endian bytes of each float bit pattern.
uint64_t hash_floats(const float* out, std::size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (std::size_t i = 0; i < n; ++i) {
        const uint32_t b = bits_of(out[i]);
        for (int k = 0; k < 4; ++k) {
            h ^= static_cast<uint8_t>(b >> (8 * k));
            h *= 0x100000001b3ull;
        }
    }
    return h;
}

uint32_t lcg_next(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

// Deterministic test bytes: LCG-filled blocks with finite fp16 scale fields, or random finite
// scalar values for F32/F16/BF16. Shared by the embedded-hash check and --dump-fixtures.
std::vector<uint8_t> make_fixture_bytes(int type, int nblocks) {
    const int be = type_block_elems(type);
    const std::size_t bb = type_block_bytes(type);
    std::vector<uint8_t> data(static_cast<std::size_t>(nblocks) * bb);
    uint32_t s = 0x9e3779b9u ^ (static_cast<uint32_t>(type) * 2654435761u);
    for (int i = 0; i < 32; ++i) lcg_next(s);

    if (be == 1) {
        for (int i = 0; i < nblocks; ++i) {
            if (type == kF32) {
                uint32_t u = lcg_next(s);
                if ((u & 0x7f800000u) == 0x7f800000u) u ^= 0x00800000u;  // avoid Inf/NaN
                for (int k = 0; k < 4; ++k) {
                    data[static_cast<std::size_t>(4 * i + k)] =
                        static_cast<uint8_t>(u >> (8 * k));
                }
            } else {
                uint16_t v = static_cast<uint16_t>(lcg_next(s));
                if (type == kF16) {
                    if ((v & 0x7c00u) == 0x7c00u) v ^= 0x0400u;
                } else {
                    if ((v & 0x7f80u) == 0x7f80u) v ^= 0x0080u;
                }
                write_u16(data.data() + 2 * i, v);
            }
        }
        return data;
    }

    for (uint8_t& b : data) b = static_cast<uint8_t>(lcg_next(s) >> 24);
    constexpr uint16_t kD[4] = {0x3400, 0x3800, 0x3c00, 0x4000};      // 0.25, 0.5, 1, 2
    constexpr uint16_t kDmin[3] = {0x3000, 0x3400, 0x3800};           // 0.125, 0.25, 0.5
    for (int i = 0; i < nblocks; ++i) {
        uint8_t* blk = data.data() + static_cast<std::size_t>(i) * bb;
        switch (type) {
            case kQ8_0:
            case kIQ2_XXS:
            case kIQ2_XS:
            case kIQ2_S:
            case kIQ3_XXS:
            case kIQ3_S:
            case kIQ4_XS:
                write_u16(blk, kD[i % 4]);
                break;
            case kQ4_K:
            case kQ5_K:
                write_u16(blk, kD[i % 4]);
                write_u16(blk + 2, kDmin[i % 3]);
                break;
            case kQ6_K:
                write_u16(blk + 208, kD[i % 4]);
                break;
            case kIQ1_M: {
                // Scale fp16 is assembled from the high nibbles of bytes 49, 51, 53, 55.
                // Pin them to 0, 0, 8, 3 -> fp16 0x3800 = 0.5 (finite, non-zero).
                blk[49] = static_cast<uint8_t>((blk[49] & 0x0f) | 0x00);
                blk[51] = static_cast<uint8_t>((blk[51] & 0x0f) | 0x00);
                blk[53] = static_cast<uint8_t>((blk[53] & 0x0f) | 0x80);
                blk[55] = static_cast<uint8_t>((blk[55] & 0x0f) | 0x30);
                break;
            }
            default:
                break;
        }
    }
    return data;
}

// Reference hashes computed from llama.cpp's ggml-quants.c (dequantize_row_*) over exactly the
// fixture bytes produced by make_fixture_bytes(). Filled by the verification harness.
constexpr uint64_t kReferenceHash[] = {
    0xff6098faffc8f4c2ull,  // F32
    0xfe54c37b5b771e22ull,  // F16
    0xd99794477bb67b11ull,  // BF16
    0x37ecd840be77f2c0ull,  // Q8_0
    0x03853b2b482a2eceull,  // Q4_K
    0x22fbaaf4cf85dedcull,  // Q5_K
    0x106ea4f784271adfull,  // Q6_K
    0x55acd26577f5ccf8ull,  // IQ2_XXS
    0x9b9d1bd06ac62ec9ull,  // IQ2_XS
    0xd70f0470f2b119d0ull,  // IQ3_XXS
    0x0c3cd9a48dd68015ull,  // IQ3_S
    0xe1a5d7e3af40e945ull,  // IQ2_S
    0x82d17f6563c63034ull,  // IQ4_XS
    0x2be36ce5abf36af3ull,  // IQ1_M
};

int dump_fixtures(const std::string& dir) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        std::fprintf(stderr, "cannot create %s: %s\n", dir.c_str(), ec.message().c_str());
        return 1;
    }
    for (const FixtureSpec& spec : kFixtureSpecs) {
        const int be = type_block_elems(spec.type);
        std::vector<uint8_t> data = make_fixture_bytes(spec.type, spec.nblocks);
        const uint64_t n_elems = static_cast<uint64_t>(spec.nblocks) * be;
        const std::string path = dir + "/fixture_type" + std::to_string(spec.type) + ".bin";
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(data.data()),
                  static_cast<std::streamsize>(data.size()));
        if (!out) {
            std::fprintf(stderr, "failed writing %s\n", path.c_str());
            return 1;
        }
        std::printf("type=%d name=%s blocks=%d elems=%llu raw_bytes=%zu file=%s\n", spec.type,
                    type_name(spec.type), spec.nblocks,
                    static_cast<unsigned long long>(n_elems), data.size(), path.c_str());
    }
    return 0;
}

// ------------------------------------------------------------------ geometry & hand blocks

void test_geometry() {
    section("type geometry helpers");
    struct Expected {
        int type;
        const char* name;
        int elems;
        std::size_t bytes;
    };
    constexpr Expected kExpected[] = {
        {kF32, "F32", 1, 4},          {kF16, "F16", 1, 2},
        {kQ8_0, "Q8_0", 32, 34},      {kQ4_K, "Q4_K", 256, 144},
        {kQ5_K, "Q5_K", 256, 176},    {kQ6_K, "Q6_K", 256, 210},
        {kIQ2_XXS, "IQ2_XXS", 256, 66}, {kIQ2_XS, "IQ2_XS", 256, 74},
        {kIQ3_XXS, "IQ3_XXS", 256, 98}, {kIQ3_S, "IQ3_S", 256, 110},
        {kIQ2_S, "IQ2_S", 256, 82},   {kIQ4_XS, "IQ4_XS", 256, 136},
        {kIQ1_M, "IQ1_M", 256, 56},   {kBF16, "BF16", 1, 2},
    };
    bool all = true;
    for (const Expected& e : kExpected) {
        const bool ok = type_valid(e.type) && std::strcmp(type_name(e.type), e.name) == 0 &&
                        type_block_elems(e.type) == e.elems &&
                        type_block_bytes(e.type) == e.bytes &&
                        row_bytes(e.type, static_cast<uint64_t>(e.elems) * 3) == e.bytes * 3 &&
                        row_bytes(e.type, 0) == 0;
        if (!ok) {
            std::printf("    mismatch for type %d (%s)\n", e.type, e.name);
            all = false;
        }
    }
    check(all, "14 supported types have expected names, block elements and block bytes");

    check(!type_valid(2) && !type_valid(-1) && !type_valid(99) && !type_valid(144),
          "unsupported/unknown type ids report invalid");
    check(std::strcmp(type_name(2), "unknown") == 0 && type_block_elems(2) == 0 &&
              type_block_bytes(2) == 0,
          "unsupported type has name 'unknown' and zero geometry");
    check(throws_invalid([] { (void)row_bytes(kQ8_0, 31); }) &&
              throws_invalid([] { (void)row_bytes(2, 32); }) &&
              throws_invalid([] { (void)row_bytes(kQ4_K, 1); }),
          "row_bytes throws on bad element count or unsupported type");

    float out[256] = {};
    uint8_t dummy[256] = {};
    check(throws_invalid([&] { dequant_row(2, dummy, 32, out); }) &&
              throws_invalid([&] { dequant_row(kQ8_0, dummy, 31, out); }) &&
              throws_invalid([&] { dequant_row(kQ8_0, nullptr, 32, out); }) &&
              throws_invalid([&] { dequant_row(kQ8_0, dummy, 32, nullptr); }) &&
              throws_invalid([&] { (void)dot_row(kQ8_0, dummy, 31, out); }) &&
              throws_invalid([&] { (void)dot_row(kQ8_0, nullptr, 32, out); }),
          "dequant_row/dot_row throw on unsupported type, bad count, or null pointers");
    dequant_row(kQ8_0, dummy, 0, nullptr);  // must be a no-op
    check(dot_row(kQ8_0, nullptr, 0, nullptr) == 0.0f, "zero-element row is a no-op");
}

void test_scalar_conversions() {
    section("F32 / F16 / BF16 exact values");
    constexpr uint16_t kF16Vals[] = {0x0000, 0x8000, 0x3c00, 0xc000, 0x3400, 0x3e00,
                                     0x0001, 0x03ff, 0x0400, 0x7bff, 0xfbff};
    std::vector<uint8_t> raw;
    for (uint16_t h : kF16Vals) {
        raw.push_back(static_cast<uint8_t>(h));
        raw.push_back(static_cast<uint8_t>(h >> 8));
    }
    std::vector<float> out(std::size(kF16Vals));
    dequant_row(kF16, raw.data(), out.size(), out.data());
    bool ok = true;
    for (std::size_t i = 0; i < out.size(); ++i) {
        if (bits_of(out[i]) != bits_of(ref_fp16(kF16Vals[i]))) ok = false;
    }
    check(ok, "F16 known values (0, -0, 1, -2, subnormals, max finite) are bit-exact");

    constexpr uint16_t kF16Special[] = {0x7c00, 0xfc00, 0x7e00, 0xfe01};
    raw.clear();
    for (uint16_t h : kF16Special) {
        raw.push_back(static_cast<uint8_t>(h));
        raw.push_back(static_cast<uint8_t>(h >> 8));
    }
    out.assign(std::size(kF16Special), 0.0f);
    dequant_row(kF16, raw.data(), out.size(), out.data());
    check(std::isinf(out[0]) && std::signbit(out[0]) == false && std::isinf(out[1]) &&
              std::signbit(out[1]) && std::isnan(out[2]) && std::isnan(out[3]),
          "F16 +Inf/-Inf/NaN decode correctly");

    bool exhaustive = true;
    for (uint32_t h = 0; h < 65536; ++h) {
        const uint16_t hh = static_cast<uint16_t>(h);
        const float got = fp16_to_fp32(hh);
        if (((hh >> 10) & 0x1f) == 31) {
            if ((hh & 0x3ff) == 0) {
                if (!std::isinf(got) || std::signbit(got) != (((hh >> 15) & 1) != 0)) {
                    exhaustive = false;
                    break;
                }
            } else if (!std::isnan(got)) {
                exhaustive = false;
                break;
            }
        } else if (bits_of(got) != bits_of(ref_fp16(hh))) {
            exhaustive = false;
            break;
        }
    }
    check(exhaustive, "fp16_to_fp32 matches independent conversion for all 65536 patterns");

    constexpr uint16_t kBf16Vals[] = {0x0000, 0x8000, 0x3f80, 0xbf80, 0x4000,
                                      0x3f00, 0x7f7f, 0x0001, 0x0080};
    raw.clear();
    for (uint16_t h : kBf16Vals) {
        raw.push_back(static_cast<uint8_t>(h));
        raw.push_back(static_cast<uint8_t>(h >> 8));
    }
    out.assign(std::size(kBf16Vals), 0.0f);
    dequant_row(kBF16, raw.data(), out.size(), out.data());
    ok = true;
    for (std::size_t i = 0; i < out.size(); ++i) {
        if (bits_of(out[i]) != (static_cast<uint32_t>(kBf16Vals[i]) << 16)) ok = false;
    }
    bool bf_public_ok = true;
    for (uint32_t h = 0; h < 65536; h += 7) {
        if (bits_of(bf16_to_fp32(static_cast<uint16_t>(h))) != (h << 16)) bf_public_ok = false;
    }
    check(ok && bf_public_ok, "BF16 values equal the upper 16 bits of fp32 (bit-exact)");

    constexpr uint32_t kF32Bits[] = {0x3f800000, 0xbf000000, 0x00000000, 0x80000000,
                                     0x7f7fffff, 0x00000001, 0x40490fdb};
    raw.clear();
    for (uint32_t u : kF32Bits) {
        for (int k = 0; k < 4; ++k) raw.push_back(static_cast<uint8_t>(u >> (8 * k)));
    }
    out.assign(std::size(kF32Bits), 0.0f);
    dequant_row(kF32, raw.data(), out.size(), out.data());
    ok = true;
    for (std::size_t i = 0; i < out.size(); ++i) {
        if (bits_of(out[i]) != kF32Bits[i]) ok = false;
    }
    check(ok, "F32 copies little-endian fp32 values bit-exactly");
}

void test_hand_blocks() {
    section("hand-checkable quant blocks (bit-exact)");
    std::vector<float> out;

    // Q8_0: d = 0.5, qs pattern with int8 edges.
    {
        std::vector<uint8_t> blk(68, 0);
        write_u16(blk.data(), 0x3800);  // d = 0.5
        int8_t qs[32];
        for (int j = 0; j < 32; ++j) qs[j] = static_cast<int8_t>(j * 8 - 124);
        qs[0] = -128;
        qs[1] = 127;
        std::memcpy(blk.data() + 2, qs, 32);
        write_u16(blk.data() + 34, 0xb400);  // second block d = -0.25
        std::memset(blk.data() + 36, 0x80, 32);  // qs = -128
        out.assign(64, 0.0f);
        dequant_row(kQ8_0, blk.data(), 64, out.data());
        bool ok = true;
        for (int j = 0; j < 32; ++j) {
            if (bits_of(out[j]) != bits_of(static_cast<float>(qs[j]) * 0.5f)) ok = false;
            if (bits_of(out[32 + j]) != bits_of(32.0f)) ok = false;  // -128 * -0.25
        }
        check(ok, "Q8_0 two-block block (d=0.5/-0.25, int8 edges) matches hand values");
    }

    // Q4_K / Q5_K share hand-computed scale/min table entries for all 8 sub-blocks.
    const uint8_t kScales[12] = {0x41, 0x82, 0xC3, 0x04, 0x85, 0x46,
                                 0x07, 0xC8, 0x09, 0x1A, 0x2B, 0x3C};
    // d = 1.0, dmin = 0.5 -> per group (d1, m1, d2, m2):
    const float kD1[4] = {1.0f, 3.0f, 25.0f, 59.0f};
    const float kM1[4] = {2.5f, 3.5f, 16.0f, 1.0f};
    const float kD2[4] = {2.0f, 4.0f, 42.0f, 12.0f};
    const float kM2[4] = {3.0f, 4.0f, 8.5f, 25.5f};

    {
        std::vector<uint8_t> blk(144, 0);
        write_u16(blk.data(), 0x3c00);      // d = 1.0
        write_u16(blk.data() + 2, 0x3800);  // dmin = 0.5
        std::memcpy(blk.data() + 4, kScales, 12);
        for (int k = 0; k < 128; ++k) blk[16 + k] = static_cast<uint8_t>((k * 37 + 11) & 0xff);
        out.assign(256, 0.0f);
        dequant_row(kQ4_K, blk.data(), 256, out.data());
        bool ok = true;
        for (int g = 0; g < 4; ++g) {
            const uint8_t* q = blk.data() + 16 + 32 * g;
            for (int l = 0; l < 32; ++l) {
                const float e0 = kD1[g] * (q[l] & 0xF) - kM1[g];
                const float e1 = kD2[g] * (q[l] >> 4) - kM2[g];
                if (bits_of(out[64 * g + l]) != bits_of(e0)) ok = false;
                if (bits_of(out[64 * g + 32 + l]) != bits_of(e1)) ok = false;
            }
        }
        check(ok, "Q4_K hand block (all 8 scale/min entries, 6-bit packing) matches");
    }

    {
        std::vector<uint8_t> blk(176, 0);
        write_u16(blk.data(), 0x3c00);
        write_u16(blk.data() + 2, 0x3800);
        std::memcpy(blk.data() + 4, kScales, 12);
        for (int l = 0; l < 32; ++l) blk[16 + l] = static_cast<uint8_t>((l * 13 + 5) & 0xff);
        for (int k = 0; k < 128; ++k) blk[48 + k] = static_cast<uint8_t>((k * 37 + 11) & 0xff);
        out.assign(256, 0.0f);
        dequant_row(kQ5_K, blk.data(), 256, out.data());
        bool ok = true;
        for (int g = 0; g < 4; ++g) {
            const uint8_t* ql = blk.data() + 48 + 32 * g;
            const uint8_t* qh = blk.data() + 16;
            const uint8_t u1 = static_cast<uint8_t>(1u << (2 * g));
            const uint8_t u2 = static_cast<uint8_t>(2u << (2 * g));
            for (int l = 0; l < 32; ++l) {
                const int lo = (ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0);
                const int hi = (ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                const float e0 = kD1[g] * lo - kM1[g];
                const float e1 = kD2[g] * hi - kM2[g];
                if (bits_of(out[64 * g + l]) != bits_of(e0)) ok = false;
                if (bits_of(out[64 * g + 32 + l]) != bits_of(e1)) ok = false;
            }
        }
        check(ok, "Q5_K hand block (qh bit planes and scale/min entries) matches");
    }

    {
        std::vector<uint8_t> blk(210, 0);
        for (int k = 0; k < 128; ++k) blk[k] = static_cast<uint8_t>((k * 29 + 7) & 0xff);
        for (int k = 0; k < 64; ++k) blk[128 + k] = static_cast<uint8_t>((k * 11 + 3) & 0xff);
        const int8_t sc[16] = {-8, -7, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7, 8};
        std::memcpy(blk.data() + 192, sc, 16);
        write_u16(blk.data() + 208, 0x3400);  // d = 0.25
        const float d = 0.25f;
        out.assign(256, 0.0f);
        dequant_row(kQ6_K, blk.data(), 256, out.data());
        bool ok = true;
        for (int n = 0; n < 256; n += 128) {
            const uint8_t* ql = blk.data() + (n / 128) * 64;
            const uint8_t* qh = blk.data() + 128 + (n / 128) * 32;
            const int8_t* scp = sc + (n / 128) * 8;
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = ((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                const float e[4] = {d * scp[is + 0] * q1, d * scp[is + 2] * q2,
                                    d * scp[is + 4] * q3, d * scp[is + 6] * q4};
                for (int k = 0; k < 4; ++k) {
                    if (bits_of(out[n + l + 32 * k]) != bits_of(e[k])) ok = false;
                }
            }
        }
        check(ok, "Q6_K hand block (ql/qh nibbles, signed scales) matches");
    }

    // IQ blocks with all-zero index/scale bits: base grid entry and base scale factor only.
    struct ZeroCase {
        int type;
        std::size_t bytes;
        uint16_t d_bits;
        float expected;
    };
    constexpr ZeroCase kZeroCases[] = {
        {kIQ2_XXS, 66, 0x3c00, 1.0f},   // d * 0.5 * 0.25 * 8
        {kIQ2_XS, 74, 0x3c00, 1.0f},    // d * 0.5 * 0.25 * 8
        {kIQ2_S, 82, 0x3c00, 1.0f},     // d * 0.5 * 0.25 * 8
        {kIQ3_XXS, 98, 0x3c00, 1.0f},   // d * 0.5 * 0.5 * 4
        {kIQ3_S, 110, 0x3c00, 1.0f},    // d * 1 * 1
    };
    for (const ZeroCase& c : kZeroCases) {
        std::vector<uint8_t> blk(c.bytes, 0);
        write_u16(blk.data(), c.d_bits);
        out.assign(256, 0.0f);
        dequant_row(c.type, blk.data(), 256, out.data());
        bool ok = true;
        for (float v : out) {
            if (bits_of(v) != bits_of(c.expected)) ok = false;
        }
        check(ok, std::string(type_name(c.type)) + " zero-index block equals hand value " +
                      std::to_string(c.expected));
    }

    // IQ4_XS: scales_h = 0xffff, scales_l = 0 -> ls = 48, d = 0.0625 -> dl = 1.0;
    // qs nibbles equal j % 16, so values follow the kvalues_iq4nl table.
    {
        const int8_t kValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                    1,    13,   25,  38,  53,  69,  89,  113};
        std::vector<uint8_t> blk(136, 0);
        write_u16(blk.data(), 0x2c00);        // d = 0.0625
        write_u16(blk.data() + 2, 0xffff);    // scales_h
        for (int j = 0; j < 128; ++j) {
            const int nib = j % 16;
            blk[8 + j] = static_cast<uint8_t>(nib | (nib << 4));
        }
        out.assign(256, 0.0f);
        dequant_row(kIQ4_XS, blk.data(), 256, out.data());
        bool ok = true;
        for (int ib = 0; ib < 8; ++ib) {
            for (int j = 0; j < 16; ++j) {
                const float e = static_cast<float>(kValues[j]);
                if (bits_of(out[32 * ib + j]) != bits_of(e)) ok = false;
                if (bits_of(out[32 * ib + 16 + j]) != bits_of(e)) ok = false;
            }
        }
        check(ok, "IQ4_XS hand block follows kvalues_iq4nl table with dl=1");
    }

    // IQ1_M: hand-built fp16 scale 1.0, all-zero qs/qh -> grid[0] (-1) + delta (0.125).
    {
        std::vector<uint8_t> blk(56, 0);
        // Scales words (LE): sc0=0, sc1=0, sc2=0xc000, sc3=0x3000 -> fp16 0x3c00 = 1.0.
        blk[53] = 0xc0;
        blk[55] = 0x30;
        out.assign(256, 0.0f);
        dequant_row(kIQ1_M, blk.data(), 256, out.data());
        const float expected = -0.875f;  // 1.0 * (-1 + 0.125)
        bool ok = true;
        for (float v : out) {
            if (bits_of(v) != bits_of(expected)) ok = false;
        }
        check(ok, "IQ1_M hand block (scale 1.0, grid[0], delta +0.125) equals -0.875");
    }
}

void test_fixtures_vs_reference() {
    section("reference dequantization hashes (llama.cpp ggml-quants.c)");
    for (std::size_t i = 0; i < std::size(kFixtureSpecs); ++i) {
        const FixtureSpec& spec = kFixtureSpecs[i];
        const int be = type_block_elems(spec.type);
        const std::size_t n_elems = static_cast<std::size_t>(spec.nblocks) * be;
        std::vector<uint8_t> raw = make_fixture_bytes(spec.type, spec.nblocks);
        std::vector<float> out(n_elems, 0.0f);
        dequant_row(spec.type, raw.data(), n_elems, out.data());

        bool finite = true;
        for (float v : out) {
            if (!std::isfinite(v)) finite = false;
        }
        const uint64_t h = hash_floats(out.data(), out.size());
        char desc[160];
        std::snprintf(desc, sizeof(desc), "%-7s %5d blocks (%zu elems) finite + hash matches reference",
                      type_name(spec.type), spec.nblocks, n_elems);
        const bool ok = finite && h == kReferenceHash[i];
        check(ok, desc);
        if (!ok) {
            std::printf("        actual=%s expected=%s finite=%s\n", hex64(h).c_str(),
                        hex64(kReferenceHash[i]).c_str(), finite ? "yes" : "no");
        }
    }

    // dot_row consistency on the Q4_K fixture.
    {
        const FixtureSpec& spec = kFixtureSpecs[4];  // Q4_K
        const int be = type_block_elems(spec.type);
        const std::size_t n = static_cast<std::size_t>(spec.nblocks) * be;
        std::vector<uint8_t> raw = make_fixture_bytes(spec.type, spec.nblocks);
        std::vector<float> out(n);
        dequant_row(spec.type, raw.data(), n, out.data());
        std::vector<float> x(n);
        for (std::size_t k = 0; k < n; ++k) {
            x[k] = std::sin(static_cast<float>(k) * 0.017f) * 0.5f;
        }
        float expected = 0.0f;
        for (std::size_t k = 0; k < n; ++k) expected += out[k] * x[k];
        const float got = dot_row(spec.type, raw.data(), n, x.data());
        check(bits_of(got) == bits_of(expected), "dot_row matches dequant + fp32 accumulation");
        std::vector<float> zeros(n, 0.0f);
        check(dot_row(spec.type, raw.data(), n, zeros.data()) == 0.0f,
              "dot_row with zero vector is zero");
    }
}

// ------------------------------------------------------------------ synthetic GGUF v3

struct KvBuilder {
    std::vector<uint8_t> bytes;
    void key(const std::string& k, uint32_t type) {
        write_str(bytes, k);
        write_u32(bytes, type);
    }
    void u8(const std::string& k, uint8_t v) { key(k, 0); bytes.push_back(v); }
    void i8(const std::string& k, int8_t v) { key(k, 1); bytes.push_back(static_cast<uint8_t>(v)); }
    void u16(const std::string& k, uint16_t v) {
        key(k, 2);
        bytes.push_back(static_cast<uint8_t>(v));
        bytes.push_back(static_cast<uint8_t>(v >> 8));
    }
    void i16(const std::string& k, int16_t v) {
        key(k, 3);
        const uint16_t u = static_cast<uint16_t>(v);
        bytes.push_back(static_cast<uint8_t>(u));
        bytes.push_back(static_cast<uint8_t>(u >> 8));
    }
    void u32(const std::string& k, uint32_t v) { key(k, 4); write_u32(bytes, v); }
    void i32(const std::string& k, int32_t v) { key(k, 5); write_u32(bytes, static_cast<uint32_t>(v)); }
    void f32(const std::string& k, float v) { key(k, 6); write_u32(bytes, bits_of(v)); }
    void boolean(const std::string& k, bool v) { key(k, 7); bytes.push_back(v ? 1 : 0); }
    void str(const std::string& k, const std::string& v) { key(k, 8); write_str(bytes, v); }
    void u64(const std::string& k, uint64_t v) { key(k, 10); write_u64(bytes, v); }
    void i64(const std::string& k, int64_t v) { key(k, 11); write_u64(bytes, static_cast<uint64_t>(v)); }
    void f64(const std::string& k, double v) { key(k, 12); write_u64(bytes, std::bit_cast<uint64_t>(v)); }
    void arr_begin(const std::string& k, uint32_t elem_type, uint64_t count) {
        key(k, 9);
        write_u32(bytes, elem_type);
        write_u64(bytes, count);
    }
};

void add_tensor_info(std::vector<uint8_t>& bytes, const std::string& name, uint32_t type,
                     const std::vector<uint64_t>& dims, uint64_t rel_offset) {
    write_str(bytes, name);
    write_u32(bytes, static_cast<uint32_t>(dims.size()));
    for (uint64_t d : dims) write_u64(bytes, d);
    write_u32(bytes, type);
    write_u64(bytes, rel_offset);
}

std::filesystem::path write_synthetic_gguf(const std::string& filename, uint32_t version,
                                           uint32_t magic, bool bad_tensor_type = false) {
    KvBuilder kv;
    if (version == 3 && magic == 0x46554747u) {
        kv.u8("t.u8", 200);
        kv.i8("t.i8", -5);
        kv.u16("t.u16", 65000);
        kv.i16("t.i16", -1234);
        kv.u32("t.u32", 4000000000u);
        kv.i32("t.i32", -123456789);
        kv.f32("t.f32", 1.5f);
        kv.boolean("t.bool.t", true);
        kv.boolean("t.bool.f", false);
        kv.str("t.str", "hello GGUF");
        kv.u64("t.u64", 18000000000000000000ull);
        kv.i64("t.i64", -9000000000000000000ll);
        kv.f64("t.f64", -2.25);
        kv.u32("general.alignment", 64);

        kv.arr_begin("t.arr.u8", 0, 3);
        for (uint8_t v : {1, 2, 3}) kv.bytes.push_back(v);
        kv.arr_begin("t.arr.i16", 3, 3);
        for (int16_t v : {-1, 2, -3}) {
            kv.bytes.push_back(static_cast<uint8_t>(v));
            kv.bytes.push_back(static_cast<uint8_t>(static_cast<uint16_t>(v) >> 8));
        }
        kv.arr_begin("t.arr.u64", 10, 2);
        write_u64(kv.bytes, 5);
        write_u64(kv.bytes, 18000000000000000000ull);
        kv.arr_begin("t.arr.i64", 11, 2);
        write_u64(kv.bytes, static_cast<uint64_t>(-7));
        write_u64(kv.bytes, 8);
        kv.arr_begin("t.arr.f32", 6, 2);
        write_u32(kv.bytes, bits_of(0.5f));
        write_u32(kv.bytes, bits_of(-1.25f));
        kv.arr_begin("t.arr.f64", 12, 2);
        write_u64(kv.bytes, std::bit_cast<uint64_t>(3.5));
        write_u64(kv.bytes, std::bit_cast<uint64_t>(-0.125));
        kv.arr_begin("t.arr.str", 8, 3);
        write_str(kv.bytes, "a");
        write_str(kv.bytes, "bb");
        write_str(kv.bytes, "");
        kv.arr_begin("t.arr.bool", 7, 3);
        for (uint8_t v : {1, 0, 1}) kv.bytes.push_back(v);
    }

    std::vector<uint8_t> header;
    write_u32(header, magic);
    write_u32(header, version);
    write_u64(header, (version == 3 && magic == 0x46554747u) ? 2 : 0);  // tensor count
    write_u64(header, (version == 3 && magic == 0x46554747u) ? 22 : 0); // kv count
    header.insert(header.end(), kv.bytes.begin(), kv.bytes.end());
    if (version == 3 && magic == 0x46554747u) {
        add_tensor_info(header, "a", bad_tensor_type ? 2u : 8u, {32}, 0);
        add_tensor_info(header, "b", 12, {256, 2}, 64);
    }
    std::filesystem::path path =
        std::filesystem::temp_directory_path() / filename;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(header.data()),
              static_cast<std::streamsize>(header.size()));
    if (version == 3 && magic == 0x46554747u) {
        std::size_t pos = static_cast<std::size_t>(out.tellp());
        const std::size_t data_start = (pos + 63) / 64 * 64;
        std::vector<uint8_t> zeros(data_start + 64 + 288 - pos, 0);
        out.write(reinterpret_cast<const char*>(zeros.data()),
                  static_cast<std::streamsize>(zeros.size()));
    }
    out.close();
    return path;
}

void test_synthetic_gguf() {
    section("synthetic GGUF v3: all metadata widths, alignment, arrays, errors");
    const std::filesystem::path path =
        write_synthetic_gguf("xxq_test_ggml_synthetic.gguf", 3, 0x46554747u);
    try {
        GgufFile g;
        g.open(path.string());
        check(g.alignment() == 64 && g.data_offset() % 64 == 0 && g.tensors().size() == 2,
              "synthetic file opens with alignment 64 and 2 tensors");

        bool ghosts = true;
        for (const auto& name : {"t.u8", "t.i8", "t.u16", "t.i16", "t.u32", "t.i32", "t.f32",
                                 "t.bool.t", "t.bool.f", "t.str", "t.u64", "t.i64", "t.f64",
                                 "t.arr.u8", "t.arr.i16", "t.arr.u64", "t.arr.i64", "t.arr.f32",
                                 "t.arr.f64", "t.arr.str", "t.arr.bool", "general.alignment"}) {
            if (!g.has(name)) ghosts = false;
        }
        check(ghosts && !g.has("missing.key"), "has() finds all keys and rejects missing keys");

        check(g.get_u64("t.u8") == 200 && g.get_i64("t.i8") == -5 && g.get_u64("t.u16") == 65000 &&
                  g.get_i64("t.i16") == -1234 && g.get_u64("t.u32") == 4000000000ull &&
                  g.get_i64("t.i32") == -123456789 && g.get_u64("t.u64") == 18000000000000000000ull &&
                  g.get_i64("t.i64") == -9000000000000000000ll && g.get_i64("t.u32") == 4000000000ll,
              "integer getters cover u8/i8/u16/i16/u32/i32/u64/i64");
        check(g.get_f64("t.f32") == 1.5 && g.get_f64("t.f64") == -2.25, "f32/f64 getters");
        check(g.get_bool("t.bool.t") && !g.get_bool("t.bool.f") &&
                  g.get_u64("t.bool.t") == 1 && g.get_u64("t.bool.f") == 0,
              "bool getter and integer view of bool");
        check(g.get_str("t.str") == "hello GGUF", "string getter");
        check(g.get_i64_array("t.arr.u8") == (std::vector<int64_t>{1, 2, 3}) &&
                  g.get_i64_array("t.arr.i16") == (std::vector<int64_t>{-1, 2, -3}) &&
                  g.get_i64_array("t.arr.i64") == (std::vector<int64_t>{-7, 8}) &&
                  g.get_i64_array("t.arr.bool") == (std::vector<int64_t>{1, 0, 1}),
              "integer array getter covers u8/i16/i64/bool arrays");
        check(g.get_f64_array("t.arr.f32") == (std::vector<double>{0.5, -1.25}) &&
                  g.get_f64_array("t.arr.f64") == (std::vector<double>{3.5, -0.125}),
              "float array getter covers f32/f64 arrays");
        check(g.get_str_array("t.arr.str") == (std::vector<std::string>{"a", "bb", ""}),
              "string array getter (including empty string)");

        check(throws_runtime([&] { (void)g.get_u64("missing.key"); }) &&
                  throws_runtime([&] { (void)g.get_i64("t.u64"); }) &&
                  throws_runtime([&] { (void)g.get_u64("t.i8"); }) &&
                  throws_runtime([&] { (void)g.get_u64("t.str"); }) &&
                  throws_runtime([&] { (void)g.get_f64("t.u32"); }) &&
                  throws_runtime([&] { (void)g.get_bool("t.u8"); }) &&
                  throws_runtime([&] { (void)g.get_str("t.arr.str"); }) &&
                  throws_runtime([&] { (void)g.get_f64("t.arr.f32"); }) &&
                  throws_runtime([&] { (void)g.get_i64_array("t.u32"); }) &&
                  throws_runtime([&] { (void)g.get_i64_array("t.arr.f32"); }) &&
                  throws_runtime([&] { (void)g.get_i64_array("t.arr.str"); }) &&
                  throws_runtime([&] { (void)g.get_i64_array("t.arr.u64"); }) &&
                  throws_runtime([&] { (void)g.get_f64_array("t.arr.i64"); }) &&
                  throws_runtime([&] { (void)g.get_str_array("t.arr.u8"); }),
              "getters throw std::runtime_error on missing keys, mismatches, overflow/negative");

        const auto& a = g.tensors().at("a");
        const auto& b = g.tensors().at("b");
        check(a.type == kQ8_0 && a.shape == (std::vector<int64_t>{32}) && a.size == 34 &&
                  a.abs_offset == g.data_offset() && a.file == 0,
              "tensor a: Q8_0 [32], size 34, abs_offset = data_offset, file 0");
        check(b.type == kQ4_K && b.shape == (std::vector<int64_t>{256, 2}) && b.size == 288 &&
                  b.abs_offset == g.data_offset() + 64 && b.file == 0 &&
                  b.abs_offset + b.size == std::filesystem::file_size(path),
              "tensor b: Q4_K [256,2], size 288, abs_offset = data_offset+64, file 0");
    } catch (const std::exception& e) {
        check(false, std::string("synthetic GGUF opened without error: ") + e.what());
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);

    const std::filesystem::path v2 =
        write_synthetic_gguf("xxq_test_ggml_v2.gguf", 2, 0x46554747u);
    GgufFile g2;
    check(throws_runtime([&] { g2.open(v2.string()); }), "GGUF v2 is rejected with std::runtime_error");
    std::filesystem::remove(v2, ec);

    const std::filesystem::path badmagic =
        write_synthetic_gguf("xxq_test_ggml_badmagic.gguf", 3, 0x12345678u);
    check(throws_runtime([&] { GgufFile g; g.open(badmagic.string()); }),
          "bad magic is rejected with std::runtime_error");
    std::filesystem::remove(badmagic, ec);

    const std::filesystem::path badtype =
        write_synthetic_gguf("xxq_test_ggml_badtype.gguf", 3, 0x46554747u, true);
    check(throws_runtime([&] { GgufFile g; g.open(badtype.string()); }),
          "unsupported tensor type (Q4_0 id 2) is rejected with std::runtime_error");
    std::filesystem::remove(badtype, ec);
    check(throws_runtime([] { GgufFile g; g.open("/nonexistent/xxq_test_missing.gguf"); }),
          "missing file is rejected with std::runtime_error");
}

// ------------------------------------------------------------------ real GGUF files

struct GeometrySummary {
    std::size_t num_bad = 0;
    std::map<int, int> histogram;
    uint64_t total_bytes = 0;
    uint64_t max_end = 0;
};

GeometrySummary verify_geometry(const GgufFile& g, const std::string& path) {
    GeometrySummary s;
    const uint64_t fsize = std::filesystem::file_size(path);
    for (const auto& kv : g.tensors()) {
        const TensorInfo& t = kv.second;
        bool ok = type_valid(t.type) && !t.shape.empty();
        uint64_t numel = 1;
        uint64_t row_elems = 0;
        if (ok) {
            row_elems = static_cast<uint64_t>(t.shape[0]);
            for (int64_t d : t.shape) {
                if (d <= 0) {
                    ok = false;
                    break;
                }
                if (numel > UINT64_MAX / static_cast<uint64_t>(d)) {
                    ok = false;
                    break;
                }
                numel *= static_cast<uint64_t>(d);
            }
        }
        if (ok) {
            const uint64_t be = static_cast<uint64_t>(type_block_elems(t.type));
            ok = row_elems % be == 0 && numel % be == 0 && row_bytes(t.type, numel) == t.size;
        }
        if (t.file != 0 && t.file != 1) ok = false;
        if (t.abs_offset < g.data_offset()) {
            ok = false;
        } else {
            const uint64_t rel = t.abs_offset - g.data_offset();
            if (rel % g.alignment() != 0 || t.abs_offset % g.alignment() != 0) ok = false;
        }
        if (t.abs_offset > fsize || t.size > fsize - t.abs_offset) ok = false;
        if (!ok) {
            ++s.num_bad;
            if (s.num_bad <= 5) {
                std::printf("    bad tensor: %s type=%d shape[0]=%lld size=%llu abs=%llu\n",
                            t.name.c_str(), t.type, static_cast<long long>(row_elems),
                            static_cast<unsigned long long>(t.size),
                            static_cast<unsigned long long>(t.abs_offset));
            }
        }
        s.total_bytes += t.size;
        s.max_end = std::max(s.max_end, t.abs_offset + t.size);
        s.histogram[t.type]++;
    }
    char line[256];
    std::snprintf(line, sizeof(line),
                  "geometry: %zu/%zu tensors match block size, offset alignment and file bounds "
                  "(data=%llu bytes)",
                  g.tensors().size() - s.num_bad, g.tensors().size(),
                  static_cast<unsigned long long>(s.total_bytes));
    check(s.num_bad == 0, line);
    return s;
}

void print_histogram(const std::map<int, int>& hist) {
    std::printf("  type histogram:");
    for (const auto& kv : hist) {
        std::printf(" %s=%d", type_name(kv.first), kv.second);
    }
    std::printf("\n");
}

std::vector<uint8_t> read_range(const std::string& path, uint64_t offset, uint64_t nbytes) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    std::vector<uint8_t> buf(static_cast<std::size_t>(nbytes));
    if (nbytes != 0 &&
        !in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(nbytes))) {
        throw std::runtime_error("short read from " + path + " at offset " + std::to_string(offset));
    }
    return buf;
}

void test_scalar_row_exact(int type, const std::vector<uint8_t>& raw,
                           const std::vector<float>& out) {
    bool ok = true;
    if (type == kF32) {
        for (std::size_t i = 0; i < out.size(); ++i) {
            if (bits_of(out[i]) != read_u32(raw.data() + 4 * i)) ok = false;
        }
        check(ok, "F32 model row is bit-exact identity of raw file bytes");
    } else if (type == kBF16) {
        for (std::size_t i = 0; i < out.size(); ++i) {
            if (bits_of(out[i]) != (static_cast<uint32_t>(read_u16(raw.data() + 2 * i)) << 16)) {
                ok = false;
            }
        }
        check(ok, "BF16 model row is bit-exact (u16 << 16)");
    } else if (type == kQ8_0) {
        const std::size_t nblocks = raw.size() / 34;
        for (std::size_t b = 0; b < nblocks; ++b) {
            const uint8_t* p = raw.data() + 34 * b;
            const float d = ref_fp16(read_u16(p));
            for (int j = 0; j < 32; ++j) {
                const float e = static_cast<float>(static_cast<int8_t>(p[2 + j])) * d;
                if (bits_of(out[32 * b + j]) != bits_of(e)) ok = false;
            }
        }
        check(ok, "Q8_0 model row matches independent block decode bit-exactly");
    }
}

void verify_rows(const GgufFile& g, const std::string& path,
                 const std::vector<int>& expected_types) {
    std::map<int, const TensorInfo*> pick;
    std::map<int, uint64_t> pick_numel;
    for (const auto& kv : g.tensors()) {
        const TensorInfo& t = kv.second;
        uint64_t numel = 1;
        for (int64_t d : t.shape) numel *= static_cast<uint64_t>(d);
        auto it = pick_numel.find(t.type);
        if (it == pick_numel.end() || numel < it->second) {
            pick[t.type] = &t;
            pick_numel[t.type] = numel;
        }
    }
    for (int type : expected_types) {
        check(pick.count(type) != 0,
              std::string("row coverage: ") + type_name(type) + " tensor present");
    }
    for (const auto& kv : pick) {
        const int type = kv.first;
        const TensorInfo& t = *kv.second;
        const uint64_t n64 = static_cast<uint64_t>(t.shape[0]);
        const std::size_t n = static_cast<std::size_t>(n64);
        const uint64_t nb = row_bytes(type, n64);
        const std::vector<uint8_t> raw = read_range(path, t.abs_offset, nb);
        std::vector<float> out(n, 0.0f);
        dequant_row(type, raw.data(), n, out.data());

        bool finite = true;
        float lo = std::numeric_limits<float>::infinity();
        float hi = -std::numeric_limits<float>::infinity();
        double sum = 0.0;
        for (float v : out) {
            if (!std::isfinite(v)) finite = false;
            lo = std::min(lo, v);
            hi = std::max(hi, v);
            sum += static_cast<double>(v);
        }
        const double mean = sum / static_cast<double>(n);
        std::printf("  row %-7s tensor=%-30s elems=%-5zu min=%.6g max=%.6g mean=%.6g finite=%s\n",
                    type_name(type), t.name.c_str(), n, static_cast<double>(lo),
                    static_cast<double>(hi), mean, finite ? "yes" : "NO");
        check(finite, std::string(type_name(type)) + " row dequantizes to finite values (" +
                          std::to_string(n) + " elements)");
        test_scalar_row_exact(type, raw, out);
    }
}

void test_target_metadata(const GgufFile& g) {
    struct StrCheck { const char* key; const char* expected; };
    constexpr StrCheck kStr[] = {
        {"general.architecture", "qwen4exp"},
        {"general.type", "model"},
        {"general.name", "Qwen4 35B A3B GSQ-RCO"},
        {"general.license", "apache-2.0"},
        {"tokenizer.ggml.model", "gpt2"},
        {"tokenizer.ggml.pre", "qwen4"},
        {"quantize.imatrix.file", "imatrix.gguf"},
    };
    bool all_str = true;
    for (const auto& c : kStr) {
        if (!g.has(c.key) || g.get_str(c.key) != c.expected) {
            std::printf("    string mismatch %s\n", c.key);
            all_str = false;
        }
    }
    check(all_str, "metadata strings: architecture/type/name/license/tokenizer/imatrix");

    struct U64Check { const char* key; uint64_t expected; };
    constexpr U64Check kU64[] = {
        {"general.file_type", 23},
        {"general.quantization_version", 2},
        {"qwen4exp.context_length", 1048576},
        {"qwen4exp.embedding_length", 2048},
        {"qwen4exp.block_count", 41},
        {"qwen4exp.nextn_predict_layers", 1},
        {"qwen4exp.expert_count", 256},
        {"qwen4exp.expert_used_count", 8},
        {"qwen4exp.expert_feed_forward_length", 512},
        {"qwen4exp.attention.head_count", 16},
        {"qwen4exp.attention.head_count_kv", 2},
        {"qwen4exp.attention.key_length", 256},
        {"qwen4exp.attention.value_length", 256},
        {"qwen4exp.full_attention_interval", 4},
        {"qwen4exp.ssm.conv_kernel", 4},
        {"qwen4exp.ssm.state_size", 128},
        {"qwen4exp.ssm.inner_size", 4096},
        {"qwen4exp.ssm.group_count", 16},
        {"qwen4exp.ssm.time_step_rank", 32},
        {"qwen4exp.ple.ngram_size", 3},
        {"qwen4exp.ple.heads_per_ngram", 8},
        {"qwen4exp.ple.eos_token_id", 248044},
        {"qwen4exp.ple.image_token_id", 248056},
        {"qwen4exp.embedding_length_per_layer_input", 128},
        {"quantize.imatrix.entries_count", 632},
        {"quantize.imatrix.chunks_count", 1000},
        {"tokenizer.ggml.eos_token_id", 248046},
        {"tokenizer.ggml.padding_token_id", 248044},
        {"split.no", 0},
        {"split.count", 2},
        {"split.tensors.count", 912},
        {"general.sampling.top_k", 20},
    };
    bool all_u = true;
    for (const auto& c : kU64) {
        if (!g.has(c.key) || g.get_u64(c.key) != c.expected) {
            std::printf("    integer mismatch %s\n", c.key);
            all_u = false;
        }
    }
    check(all_u, "metadata integers (u16/u32/i32 widths) match expected model values");
    check(g.get_i64("split.tensors.count") == 912 && g.get_i64("general.file_type") == 23 &&
              g.get_i64("qwen4exp.context_length") == 1048576,
          "get_i64 accepts signed and unsigned integer metadata");

    check(std::fabs(g.get_f64("qwen4exp.rope.freq_base") - 10000000.0) < 1e-9 &&
              std::fabs(g.get_f64("qwen4exp.attention.layer_norm_rms_epsilon") - 1e-6) < 1e-12 &&
              std::fabs(g.get_f64("general.sampling.top_p") - 0.95) < 1e-6 &&
              g.get_f64("general.sampling.temp") == 1.0,
          "f32 metadata values read through get_f64");
    check(!g.get_bool("tokenizer.ggml.add_bos_token") &&
              !g.get_bool("tokenizer.ggml.add_eos_token") &&
              g.get_u64("tokenizer.ggml.add_bos_token") == 0,
          "bool metadata (add_bos/add_eos) read through get_bool");

    check(g.get_i64_array("qwen4exp.rope.dimension_sections") ==
                  (std::vector<int64_t>{11, 11, 10, 0}) &&
              g.get_i64_array("qwen4exp.ple.layers") == (std::vector<int64_t>{1}) &&
              g.get_i64_array("qwen4exp.ple.layer_multipliers") ==
                  (std::vector<int64_t>{23703573157769ll, 20109073645365ll, 8052911324071ll}) &&
              g.get_i64_array("qwen4exp.ple.head_offsets").size() == 16 &&
              g.get_i64_array("qwen4exp.ple.head_offsets")[1] == 10000019 &&
              g.get_i64_array("qwen4exp.ple.head_vocab_sizes").size() == 16 &&
              g.get_i64_array("qwen4exp.ple.head_vocab_sizes")[0] == 10000019,
          "integer arrays (i32/u64) match expected values");
    const std::vector<int64_t> rec = g.get_i64_array("qwen4exp.attention.recurrent_layers");
    bool rec_ok = rec.size() == 41;
    for (std::size_t i = 0; rec_ok && i < rec.size(); ++i) {
        const bool expected = (i % 4) != 3 && i != 40;  // layer 40 (nextn) is also non-recurrent
        if ((rec[i] != 0) != expected) rec_ok = false;
    }
    check(rec_ok, "bool array (recurrent_layers) maps to 0/1 via get_i64_array");

    check(g.get_str_array("general.tags") == (std::vector<std::string>{"image-text-to-text"}) &&
              g.get_str("tokenizer.chat_template").size() > 1000,
          "general.tags string array and chat_template string");
    const std::vector<std::string> tokens = g.get_str_array("tokenizer.ggml.tokens");
    const std::vector<std::string> merges = g.get_str_array("tokenizer.ggml.merges");
    const std::vector<int64_t> token_type = g.get_i64_array("tokenizer.ggml.token_type");
    check(tokens.size() == 248320 && tokens.front() == "!" && tokens.back() == "[PAD248319]" &&
              merges.size() == 247587 && merges.front() == "\u0120 \u0120" &&
              token_type.size() == 248320 && token_type.front() == 1 &&
              g.get_i64_array("qwen4exp.rope.dimension_sections").size() == 4,
          "large string/int arrays (tokens/merges/token_type) have expected sizes and edges");

    check(g.alignment() == 32 && g.data_offset() == 11006752 && !g.has("general.alignment"),
          "default alignment 32 (no general.alignment key) and data offset 11006752");

    check(throws_runtime([&] { (void)g.get_u64("no.such.key"); }) &&
              throws_runtime([&] { (void)g.get_u64("general.architecture"); }) &&
              throws_runtime([&] { (void)g.get_u64("tokenizer.ggml.tokens"); }) &&
              throws_runtime([&] { (void)g.get_str("qwen4exp.embedding_length"); }) &&
              throws_runtime([&] { (void)g.get_i64_array("qwen4exp.embedding_length"); }) &&
              throws_runtime([&] { (void)g.get_i64_array("tokenizer.ggml.tokens"); }) &&
              throws_runtime([&] { (void)g.get_str_array("tokenizer.ggml.token_type"); }) &&
              throws_runtime([&] { (void)g.get_f64("split.no"); }) &&
              throws_runtime([&] { (void)g.get_bool("split.no"); }) &&
              throws_runtime([&] { (void)g.get_f64_array("tokenizer.ggml.token_type"); }),
          "target metadata getters throw runtime_error on missing keys and type mismatches");
}

void test_ngram_metadata(const GgufFile& g, const GgufFile& main_g) {
    check(g.tensors().size() == 1 && g.alignment() == 32 && g.data_offset() == 192,
          "ngram GGUF: 1 tensor, alignment 32, data offset 192");
    check(g.get_u64("split.no") == 1 && g.get_u64("split.count") == 2 &&
              g.get_i64("split.tensors.count") == 912,
          "ngram metadata: split.no=1, split.count=2, split.tensors.count=912");
    const auto& t = g.tensors().begin()->second;
    check(g.tensors().begin()->first == "per_layer_token_embd.weight" && t.type == kQ8_0 &&
              t.shape == (std::vector<int64_t>{128, 160003584ll}) &&
              t.size == 21760487424ull && t.abs_offset == 192 && t.file == 1,
          "ngram tensor: Q8_0 [128, 160003584], 21760487424 bytes, abs_offset 192, file 1");
    check(main_g.tensors().size() + g.tensors().size() ==
              static_cast<std::size_t>(main_g.get_u64("split.tensors.count")),
          "main + ngram tensor counts sum to split.tensors.count (912)");
}

void test_main_file(const std::string& path, const GgufFile& g) {
    section(("target GGUF: " + path).c_str());
    std::printf("  tensors=%zu alignment=%llu data_offset=%llu file_size=%llu\n",
                g.tensors().size(), static_cast<unsigned long long>(g.alignment()),
                static_cast<unsigned long long>(g.data_offset()),
                static_cast<unsigned long long>(std::filesystem::file_size(path)));
    check(g.tensors().size() == 911, "tensor count is 911");
    test_target_metadata(g);

    const GeometrySummary geom = verify_geometry(g, path);
    print_histogram(geom.histogram);
    check(geom.num_bad == 0 && geom.max_end == std::filesystem::file_size(path),
          "tensor data ends exactly at file size (no gap/truncation)");

    struct TypeCount { int type; int count; };
    constexpr TypeCount kExpectedCounts[] = {
        {kF32, 335}, {kBF16, 78}, {kQ8_0, 280}, {kQ6_K, 10},      {kQ5_K, 37},
        {kQ4_K, 31}, {kIQ4_XS, 20}, {kIQ3_S, 66}, {kIQ3_XXS, 10},
        {kIQ2_S, 22}, {kIQ2_XS, 9}, {kIQ2_XXS, 11}, {kIQ1_M, 2},
    };
    bool types_ok = true;
    for (const auto& c : kExpectedCounts) {
        const auto it = geom.histogram.find(c.type);
        if (it == geom.histogram.end() || it->second != c.count) {
            std::printf("    type count mismatch %s expected=%d\n", type_name(c.type), c.count);
            types_ok = false;
        }
    }
    check(types_ok, "exactly the 13 expected GGML types with expected tensor counts");

    const auto& out = g.tensors().at("output.weight");
    check(out.type == kQ6_K && out.shape == (std::vector<int64_t>{2048, 248320}) &&
              out.abs_offset == g.data_offset() && out.size == 417177600,
          "output.weight: Q6_K [2048, 248320], rel offset 0, 417177600 bytes");
    const auto& last = g.tensors().at("blk.40.nextn.hnorm.weight");
    check(last.type == kF32 && last.shape == (std::vector<int64_t>{8192}) && last.size == 32768 &&
              last.abs_offset + last.size == std::filesystem::file_size(path),
          "last tensor blk.40.nextn.hnorm.weight ends at EOF");

    section("dequantized first rows from target GGUF (one per type)");
    verify_rows(g, path, {kF32, kBF16, kQ8_0, kQ6_K, kQ5_K, kQ4_K, kIQ4_XS, kIQ3_S, kIQ3_XXS,
                          kIQ2_S, kIQ2_XS, kIQ2_XXS, kIQ1_M});
}

void test_ngram_file(const std::string& path, const GgufFile& g, const GgufFile& main_g) {
    section(("ngram GGUF: " + path).c_str());
    std::printf("  tensors=%zu alignment=%llu data_offset=%llu file_size=%llu\n",
                g.tensors().size(), static_cast<unsigned long long>(g.alignment()),
                static_cast<unsigned long long>(g.data_offset()),
                static_cast<unsigned long long>(std::filesystem::file_size(path)));
    test_ngram_metadata(g, main_g);
    const GeometrySummary geom = verify_geometry(g, path);
    print_histogram(geom.histogram);
    check(geom.num_bad == 0 && geom.max_end == std::filesystem::file_size(path) &&
              geom.total_bytes == 21760487424ull,
          "ngram tensor data spans the whole file with expected byte total");

    section("dequantized first row from ngram GGUF");
    verify_rows(g, path, {kQ8_0});
}

void test_mtp_file(const std::string& path, const GgufFile& g) {
    section(("MTP/dflash GGUF: " + path).c_str());
    std::printf("  tensors=%zu alignment=%llu data_offset=%llu file_size=%llu\n",
                g.tensors().size(), static_cast<unsigned long long>(g.alignment()),
                static_cast<unsigned long long>(g.data_offset()),
                static_cast<unsigned long long>(std::filesystem::file_size(path)));
    check(g.get_str("general.architecture") == "dflash" && g.get_u64("dflash.block_count") == 5 &&
              g.get_u64("dflash.embedding_length") == 2048 &&
              g.get_u64("dflash.attention.head_count") == 16,
          "dflash metadata checks");
    const GeometrySummary geom = verify_geometry(g, path);
    print_histogram(geom.histogram);
    const auto q8_count = geom.histogram.find(kQ8_0);
    const auto f32_count = geom.histogram.find(kF32);
    check(q8_count != geom.histogram.end() && q8_count->second == 49 &&
              f32_count != geom.histogram.end() && f32_count->second == 32 &&
              geom.max_end <= std::filesystem::file_size(path),
          "dflash has 49 Q8_0 + 32 F32 tensors, all in bounds");
    section("dequantized first rows from MTP/dflash GGUF");
    verify_rows(g, path, {kF32, kQ8_0});
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 3 && std::string(argv[1]) == "--dump-fixtures") {
        return dump_fixtures(argv[2]);
    }
    std::string main_path = kDefaultMain;
    std::string ngram_path = kDefaultNgram;
    std::string mtp_path = kDefaultMtp;
    if (argc >= 2) main_path = argv[1];
    if (argc >= 3) ngram_path = argv[2];
    if (argc >= 4) mtp_path = argv[3];

    try {
        test_geometry();
        test_scalar_conversions();
        test_hand_blocks();
        test_fixtures_vs_reference();
        test_synthetic_gguf();

        GgufFile main_g;
        main_g.open(main_path);
        test_main_file(main_path, main_g);

        GgufFile ngram_g;
        ngram_g.open(ngram_path);
        test_ngram_file(ngram_path, ngram_g, main_g);

        if (std::filesystem::exists(mtp_path)) {
            GgufFile mtp_g;
            mtp_g.open(mtp_path);
            test_mtp_file(mtp_path, mtp_g);
        } else {
            std::printf("\n== MTP/dflash GGUF ==\n  SKIP  %s not present\n", mtp_path.c_str());
        }
    } catch (const std::exception& e) {
        std::printf("\nFATAL: %s\n", e.what());
        ++g_failed;
    }
    std::printf("\n%s: %d passed, %d failed\n", g_failed ? "FAIL" : "PASS", g_passed, g_failed);
    return g_failed ? 1 : 0;
}
