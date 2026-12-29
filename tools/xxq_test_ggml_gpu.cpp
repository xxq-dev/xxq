// Standalone validation + benchmark for CUDA GGML-quantized GEMV kernels.
//
// Build from the xxq directory:
//   /opt/cuda/bin/nvcc -O3 -std=c++20 -arch=native -Isrc
//       tools/xxq_test_ggml_gpu.cpp src/cuda/ggml_gemv.cu src/ggml/ggml_quant.cpp
//       -o /tmp/opencode/xxq_build/xxq_test_ggml_gpu -lcudart
//
// Tests:
//   * dequant_to_f16 bit-exact vs CPU dequant_row -> IEEE fp16 (all 14 types, synthetic and
//     real GGUF rows).
//   * fp32 dequant bit-exactness via one-hot identity rows through gemv_rows (all 14 types).
//   * gemv / gemv_rows (m=1,2,4,8) vs CPU dequant + dot in double and float, max abs/rel error,
//     NaN check, and bit-identical gemv_rows vs single-row gemv order.
//   * real rows from the Qwen4-35B-A3B-GSQ-RCO GGUF for all 11 quant types used by weights.
//   * invalid type/shape return-value checks, edge n_in=128 cases.
//   * timing benchmarks with CUDA events (warmup + best of 3 trials).
#include "cuda/ggml_gemv.hpp"
#include "cuda/ggml_prefill.hpp"
#include "ggml/ggml_quant.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace xxq::ggml;

constexpr const char* kGgufPath =
    "/home/e0u/Projects/models/Qwen4-35B-A3B-GSQ-RCO-GGUF/"
    "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";

// Minimal GGUF v3 header reader (tensor infos only) so this tool needs no gguf.cpp at link.
struct GgufTensor {
    std::string name;
    int type = 0;
    std::vector<uint64_t> dims;
    uint64_t abs_offset = 0;
    uint64_t size = 0;
};

struct GgufHeader {
    std::string path;
    std::vector<GgufTensor> tensors;
};

struct GgufCursor {
    const uint8_t* p = nullptr;
    const uint8_t* end = nullptr;
    bool ok = true;
    bool need(size_t n) {
        if (static_cast<size_t>(end - p) < n) {
            ok = false;
            return false;
        }
        return true;
    }
    uint8_t u8() {
        if (!need(1)) return 0;
        return *p++;
    }
    uint16_t u16() {
        if (!need(2)) return 0;
        const uint16_t v = static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(p[1] << 8);
        p += 2;
        return v;
    }
    uint32_t u32() {
        if (!need(4)) return 0;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(p[i]) << (8 * i);
        p += 4;
        return v;
    }
    uint64_t u64() {
        if (!need(8)) return 0;
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
        p += 8;
        return v;
    }
    void skip(uint64_t n) {
        if (!ok) return;
        if (n > static_cast<uint64_t>(end - p)) {
            ok = false;
            return;
        }
        p += n;
    }
    std::string str() {
        const uint64_t n = u64();
        if (!ok || n > static_cast<uint64_t>(end - p)) {
            ok = false;
            return {};
        }
        std::string s(reinterpret_cast<const char*>(p), static_cast<size_t>(n));
        p += n;
        return s;
    }
};

bool gguf_skip_value(GgufCursor& c, uint32_t type, uint64_t* out_int) {
    switch (type) {
        case 0:
        case 1:
        case 7:
            if (out_int) *out_int = c.u8();
            else c.skip(1);
            return c.ok;
        case 2:
        case 3: {
            const uint16_t v = c.u16();
            if (out_int) *out_int = v;
            return c.ok;
        }
        case 4:
        case 5: {
            const uint32_t v = c.u32();
            if (out_int) *out_int = v;
            return c.ok;
        }
        case 6:
            c.skip(4);
            return c.ok;
        case 10:
        case 11: {
            const uint64_t v = c.u64();
            if (out_int) *out_int = v;
            return c.ok;
        }
        case 12:
            c.skip(8);
            return c.ok;
        case 8: {
            const uint64_t n = c.u64();
            c.skip(n);
            return c.ok;
        }
        case 9: {
            const uint32_t et = c.u32();
            const uint64_t count = c.u64();
            if (!c.ok) return false;
            if (et == 8) {
                for (uint64_t i = 0; i < count && c.ok; ++i) {
                    const uint64_t n = c.u64();
                    c.skip(n);
                }
                return c.ok;
            }
            size_t es = 0;
            switch (et) {
                case 0: case 1: case 7: es = 1; break;
                case 2: case 3: es = 2; break;
                case 4: case 5: case 6: es = 4; break;
                case 10: case 11: case 12: es = 8; break;
                default: return false;
            }
            if (count > (UINT64_MAX / es)) return false;
            c.skip(count * es);
            return c.ok;
        }
        default:
            return false;
    }
}

bool gguf_read_header(const std::string& path, GgufHeader& out) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const uint64_t file_size = static_cast<uint64_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    const uint64_t prefix = std::min<uint64_t>(file_size, 64ull << 20);
    std::vector<uint8_t> buf(static_cast<size_t>(prefix));
    if (!in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(prefix))) {
        return false;
    }
    GgufCursor c{buf.data(), buf.data() + buf.size(), true};
    const uint32_t magic = c.u32();
    const uint32_t version = c.u32();
    if (!c.ok || magic != 0x46554747u || version != 3) return false;
    const uint64_t n_tensors = c.u64();
    const uint64_t n_kv = c.u64();
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        const std::string key = c.str();
        const uint32_t vtype = c.u32();
        uint64_t iv = 0;
        const bool capture = (key == "general.alignment") && (vtype == 2 || vtype == 4 || vtype == 10);
        if (!gguf_skip_value(c, vtype, capture ? &iv : nullptr) || !c.ok) return false;
        if (capture && iv > 0) alignment = iv;
    }
    out.path = path;
    out.tensors.clear();
    out.tensors.reserve(static_cast<size_t>(std::min<uint64_t>(n_tensors, 100000)));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensor t;
        t.name = c.str();
        const uint32_t ndims = c.u32();
        if (ndims > 8) return false;
        t.dims.resize(ndims);
        for (uint32_t d = 0; d < ndims; ++d) t.dims[d] = c.u64();
        t.type = static_cast<int>(c.u32());
        const uint64_t rel = c.u64();
        if (!c.ok) return false;
        t.abs_offset = rel;  // fixed up below once the data offset is known
        uint64_t numel = 1;
        for (uint64_t d : t.dims) numel *= d;
        const int be = type_block_elems(t.type);
        const size_t bb = type_block_bytes(t.type);
        t.size = (be > 0 && bb > 0) ? (numel / static_cast<uint64_t>(be)) * bb : 0;
        out.tensors.push_back(std::move(t));
    }
    if (!c.ok) return false;
    const uint64_t rel_end = static_cast<uint64_t>(c.p - buf.data());
    if (alignment == 0 || alignment > (1u << 20)) return false;
    const uint64_t data_off = (rel_end + alignment - 1) / alignment * alignment;
    if (data_off > file_size) return false;
    for (GgufTensor& t : out.tensors) t.abs_offset += data_off;
    return true;
}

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

std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
std::string fmt(const char* f, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return buf;
}

// ------------------------------------------------------------------ basic helpers

uint32_t bits_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

void put_u16(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v);
    p[1] = static_cast<uint8_t>(v >> 8);
}

uint32_t lcg_next(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

// Uniform in [-1, 1).
float rand_uniform(uint32_t& s) {
    return static_cast<float>(static_cast<int32_t>(lcg_next(s) >> 8) - 8388608) /
           8388608.0f;
}

// IEEE fp32 -> fp16 bit pattern, round-to-nearest-even (independent host reference).
uint16_t float_to_half_bits(float f) {
    const uint32_t u = bits_of(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp_bits = (u >> 23) & 0xffu;
    const uint32_t mant = u & 0x7fffffu;
    if (exp_bits == 0xffu) {
        if (mant == 0) return static_cast<uint16_t>(sign | 0x7c00u);
        return static_cast<uint16_t>(sign | 0x7e00u | (mant >> 13));
    }
    const int exp = static_cast<int>(exp_bits) - 127;
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7c00u);
    if (exp >= -14) {
        uint32_t h = (static_cast<uint32_t>(exp + 15) << 10) | (mant >> 13);
        const uint32_t rem = mant & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
        return static_cast<uint16_t>(sign | h);
    }
    const int shift = -exp - 1;  // exp <= -15 -> shift >= 14
    if (shift > 40) return static_cast<uint16_t>(sign);
    const uint64_t num = 0x800000ull | mant;
    uint64_t q = num >> shift;
    const uint64_t rem = num & ((1ull << shift) - 1);
    const uint64_t half = 1ull << (shift - 1);
    if (rem > half || (rem == half && (q & 1))) ++q;
    return static_cast<uint16_t>(sign | static_cast<uint32_t>(q));
}

size_t rb_of(int type, int n_in) {
    const int be = type_block_elems(type);
    return static_cast<size_t>(n_in / be) * type_block_bytes(type);
}

struct CudaBuf {
    void* p = nullptr;
    size_t bytes = 0;
    CudaBuf() = default;
    explicit CudaBuf(size_t n) { alloc(n); }
    ~CudaBuf() {
        if (p) cudaFree(p);
    }
    CudaBuf(const CudaBuf&) = delete;
    CudaBuf& operator=(const CudaBuf&) = delete;
    bool alloc(size_t n) {
        bytes = n;
        if (n == 0) return true;
        const cudaError_t e = cudaMalloc(&p, n);
        if (e != cudaSuccess) {
            std::fprintf(stderr, "cudaMalloc(%zu) failed: %s\n", n, cudaGetErrorString(e));
            p = nullptr;
            return false;
        }
        return true;
    }
    bool upload(const void* src, size_t n) {
        return cudaMemcpy(p, src, n, cudaMemcpyHostToDevice) == cudaSuccess;
    }
    bool download(void* dst, size_t n) const {
        return cudaMemcpy(dst, p, n, cudaMemcpyDeviceToHost) == cudaSuccess;
    }
};

bool cuda_sync_ok(const char* where) {
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        std::printf("    CUDA error at %s: %s\n", where, cudaGetErrorString(e));
        return false;
    }
    return true;
}

// ------------------------------------------------------------------ synthetic data
// Random-ish blocks with finite, modest scales. Scalar types get finite random values.
std::vector<uint8_t> make_synth_bytes(int type, int n_out, int n_in) {
    const int be = type_block_elems(type);
    const size_t bb = type_block_bytes(type);
    const size_t rb = rb_of(type, n_in);
    std::vector<uint8_t> data(rb * static_cast<size_t>(n_out), 0);
    uint32_t s = 0x9e3779b9u ^ (static_cast<uint32_t>(type) * 2654435761u) ^
                 (static_cast<uint32_t>(n_in) * 2246822519u) ^
                 (static_cast<uint32_t>(n_out) * 3266489917u);
    for (int i = 0; i < 32; ++i) lcg_next(s);

    if (be == 1) {
        const size_t n = static_cast<size_t>(n_out) * static_cast<size_t>(n_in);
        for (size_t i = 0; i < n; ++i) {
            const float v = rand_uniform(s);
            if (type == kF32) {
                const uint32_t u = bits_of(v);
                for (int k = 0; k < 4; ++k) {
                    data[4 * i + k] = static_cast<uint8_t>(u >> (8 * k));
                }
            } else if (type == kF16) {
                put_u16(data.data() + 2 * i, float_to_half_bits(v));
            } else {
                put_u16(data.data() + 2 * i, static_cast<uint16_t>(bits_of(v) >> 16));
            }
        }
        return data;
    }

    for (uint8_t& b : data) b = static_cast<uint8_t>(lcg_next(s) >> 24);
    constexpr uint16_t kD[4] = {0x2000, 0x2400, 0x2800, 0x2c00};     // 2^-7 .. 2^-4
    constexpr uint16_t kDmin[3] = {0x1c00, 0x2000, 0x2400};          // 2^-8 .. 2^-6
    const size_t nblocks = data.size() / bb;
    for (size_t i = 0; i < nblocks; ++i) {
        uint8_t* blk = data.data() + i * bb;
        switch (type) {
            case kQ8_0:
            case kIQ2_XXS:
            case kIQ2_XS:
            case kIQ2_S:
            case kIQ3_XXS:
            case kIQ3_S:
            case kIQ4_XS:
                put_u16(blk, kD[i % 4]);
                break;
            case kQ4_K:
            case kQ5_K:
                put_u16(blk, kD[i % 4]);
                put_u16(blk + 2, kDmin[i % 3]);
                break;
            case kQ6_K:
                put_u16(blk + 208, kD[i % 4]);
                break;
            case kIQ1_M: {
                // High nibbles of bytes 49/51/53/55 assemble fp16 scale 0x2800 (2^-5).
                blk[49] = static_cast<uint8_t>((blk[49] & 0x0f) | 0x00);
                blk[51] = static_cast<uint8_t>((blk[51] & 0x0f) | 0x00);
                blk[53] = static_cast<uint8_t>((blk[53] & 0x0f) | 0x80);
                blk[55] = static_cast<uint8_t>((blk[55] & 0x0f) | 0x20);
                break;
            }
            default:
                break;
        }
    }
    return data;
}

// ------------------------------------------------------------------ CPU reference helpers
void cpu_dequant_matrix(int type, const std::vector<uint8_t>& raw, int n_out, int n_in,
                        std::vector<float>& wdq) {
    const size_t rb = rb_of(type, n_in);
    wdq.resize(static_cast<size_t>(n_out) * n_in);
    for (int r = 0; r < n_out; ++r) {
        dequant_row(type, raw.data() + static_cast<size_t>(r) * rb, n_in,
                    wdq.data() + static_cast<size_t>(r) * n_in);
    }
}

struct RefOut {
    std::vector<double> f64;
    std::vector<float> f32;
    bool finite = true;
};

RefOut cpu_dot_rows(int n_in, int n_out, int m, const std::vector<float>& wdq,
                    const std::vector<float>& x) {
    RefOut out;
    out.f64.assign(static_cast<size_t>(m) * n_out, 0.0);
    out.f32.assign(static_cast<size_t>(m) * n_out, 0.0f);
    for (int k = 0; k < m; ++k) {
        for (int r = 0; r < n_out; ++r) {
            const float* w = wdq.data() + static_cast<size_t>(r) * n_in;
            const float* xr = x.data() + static_cast<size_t>(k) * n_in;
            double s64 = 0.0;
            float s32 = 0.0f;
            for (int i = 0; i < n_in; ++i) {
                s64 += static_cast<double>(w[i]) * static_cast<double>(xr[i]);
                s32 += w[i] * xr[i];
            }
            out.f64[static_cast<size_t>(k) * n_out + r] = s64;
            out.f32[static_cast<size_t>(k) * n_out + r] = s32;
            if (!std::isfinite(s64) || !std::isfinite(s32)) out.finite = false;
        }
    }
    return out;
}

// ------------------------------------------------------------------ tests

constexpr int kAllTypes[] = {kF32,      kF16,     kBF16,    kQ8_0,    kQ4_K,    kQ5_K, kQ6_K,
                             kIQ2_XXS, kIQ2_XS,  kIQ2_S,   kIQ4_XS,  kIQ3_XXS, kIQ3_S, kIQ1_M};
constexpr int kRealTypes[] = {kQ8_0,    kQ4_K,   kQ5_K,  kQ6_K,  kIQ4_XS, kIQ2_XXS,
                              kIQ2_XS,  kIQ2_S,  kIQ3_XXS, kIQ3_S, kIQ1_M};

bool test_dequant_f16_case(int type, const uint8_t* raw, size_t n_elems,
                           const std::string& label) {
    const size_t nbytes = rb_of(type, static_cast<int>(n_elems));
    std::vector<float> ref(n_elems);
    try {
        dequant_row(type, raw, n_elems, ref.data());
    } catch (const std::exception& e) {
        check(false, label + ": CPU dequant_row threw " + e.what());
        return false;
    }
    std::vector<uint16_t> expected(n_elems);
    bool ref_finite = true;
    for (size_t i = 0; i < n_elems; ++i) {
        if (!std::isfinite(ref[i])) ref_finite = false;
        expected[i] = float_to_half_bits(ref[i]);
    }
    CudaBuf dsrc(nbytes), ddst(n_elems * sizeof(uint16_t));
    bool ok = dsrc.p && ddst.p && dsrc.upload(raw, nbytes);
    if (ok) {
        xxq::cuda::ggml_dequant_to_f16(dsrc.p, type, static_cast<int>(n_elems),
                                       static_cast<uint16_t*>(ddst.p), 0);
        ok = cuda_sync_ok("ggml_dequant_to_f16");
    }
    std::vector<uint16_t> got(n_elems, 0);
    if (ok) ok = ddst.download(got.data(), got.size() * sizeof(uint16_t));
    size_t mismatches = 0;
    size_t first_bad = 0;
    if (ok) {
        for (size_t i = 0; i < n_elems; ++i) {
            if (got[i] != expected[i]) {
                if (mismatches == 0) first_bad = i;
                ++mismatches;
            }
        }
    }
    const std::string desc =
        fmt("dequant_to_f16 %-7s %s %zu elems bit-exact (mismatches=%zu finite_ref=%s)", type_name(type),
            label.c_str(), n_elems, mismatches, ref_finite ? "yes" : "NO");
    check(ok && ref_finite && mismatches == 0, desc);
    if (mismatches != 0) {
        std::printf("        first mismatch i=%zu got=0x%04x expected=0x%04x ref=%.9g\n",
                    first_bad, static_cast<unsigned>(got[first_bad]),
                    static_cast<unsigned>(expected[first_bad]),
                    static_cast<double>(ref[first_bad]));
    }
    return ok && ref_finite && mismatches == 0;
}

void test_dequant_f16(const GgufHeader* gguf, bool gguf_ok) {
    section("dequant_to_f16 bit-exact vs CPU dequant_row + IEEE fp16");
    bool all = true;
    for (int type : kAllTypes) {
        const std::vector<uint8_t> raw = make_synth_bytes(type, 1, 1024);
        all &= test_dequant_f16_case(type, raw.data(), 1024, "synth");
    }
    if (gguf_ok && gguf) {
        for (int type : kRealTypes) {
            const GgufTensor* pick = nullptr;
            for (const GgufTensor& t : gguf->tensors) {
                if (t.type != type || t.dims.empty() || t.dims[0] != 2048) continue;
                if (t.size < rb_of(type, 2048)) continue;
                if (!pick || t.size < pick->size) pick = &t;
            }
            if (!pick) {
                check(false, fmt("dequant_to_f16 %s real: tensor with n_in=2048 not found",
                                 type_name(type)));
                all = false;
                continue;
            }
            const size_t nbytes = rb_of(type, 2048);
            std::ifstream in(gguf->path, std::ios::binary);
            std::vector<uint8_t> raw(nbytes);
            in.seekg(static_cast<std::streamoff>(pick->abs_offset), std::ios::beg);
            if (!in.read(reinterpret_cast<char*>(raw.data()),
                         static_cast<std::streamsize>(nbytes))) {
                check(false, fmt("dequant_to_f16 %s real: read failed", type_name(type)));
                all = false;
                continue;
            }
            all &= test_dequant_f16_case(type, raw.data(), 2048, "real");
        }
    }
    (void)all;
}

// Exact fp32 dequant verification: gemv_rows with x = identity (m=512, n_out=1) makes
// y[k] == dequantized weight[k] with no accumulation rounding (one nonzero x element per lane).
void test_f32_dequant_onehot() {
    section("fp32 dequant bit-exactness via one-hot identity gemv_rows (m=512, n_out=1)");
    const int N = 512;
    std::vector<float> identity(static_cast<size_t>(N) * N, 0.0f);
    for (int k = 0; k < N; ++k) identity[static_cast<size_t>(k) * N + k] = 1.0f;
    for (int type : kAllTypes) {
        const std::vector<uint8_t> raw = make_synth_bytes(type, 1, N);
        std::vector<float> ref(N, 0.0f);
        dequant_row(type, raw.data(), N, ref.data());
        CudaBuf dw(raw.size()), dx(identity.size() * sizeof(float)),
            dy(static_cast<size_t>(N) * sizeof(float));
        bool ok = dw.p && dx.p && dy.p && dw.upload(raw.data(), raw.size()) &&
                  dx.upload(identity.data(), identity.size() * sizeof(float));
        if (ok) {
            ok = xxq::cuda::ggml_gemv_rows(dw.p, type, static_cast<const float*>(dx.p), N, N,
                                           static_cast<float*>(dy.p), 1, 0);
            ok = ok && cuda_sync_ok("onehot gemv_rows");
        }
        std::vector<float> got(N, 0.0f);
        if (ok) ok = dy.download(got.data(), got.size() * sizeof(float));
        size_t mismatches = 0;
        size_t zero_mismatch = 0;
        size_t first_bad = 0;
        bool finite = true;
        for (int k = 0; k < N; ++k) {
            if (!std::isfinite(got[k]) || !std::isfinite(ref[k])) finite = false;
            if (bits_of(got[k]) != bits_of(ref[k])) {
                // +0 vs -0 is the only permitted difference (zero accumulation sign).
                if (got[k] == 0.0f && ref[k] == 0.0f) {
                    ++zero_mismatch;
                } else {
                    if (mismatches == 0) first_bad = static_cast<size_t>(k);
                    ++mismatches;
                }
            }
        }
        check(ok && finite && mismatches == 0,
              fmt("fp32 dequant %-7s bit-exact over %d elems (mismatches=%zu zero_sign=%zu)",
                  type_name(type), N, mismatches, zero_mismatch));
        if (mismatches != 0) {
            std::printf("        first mismatch k=%zu got=0x%08x (%.9g) expected=0x%08x (%.9g)\n",
                        first_bad, bits_of(got[first_bad]), static_cast<double>(got[first_bad]),
                        bits_of(ref[first_bad]), static_cast<double>(ref[first_bad]));
        }
    }
}

struct ErrorStats {
    double max_abs = 0.0;
    double max_rel = 0.0;
    bool finite = true;
    bool tol_ok = true;
    int worst_r = 0, worst_o = 0;
    double worst_diff = 0.0;
    double worst_ref = 0.0;
};

ErrorStats compare_rows(const std::vector<float>& got, const std::vector<double>& ref64,
                        const std::vector<float>& ref32, int m, int n_out) {
    ErrorStats st;
    for (int r = 0; r < m; ++r) {
        for (int o = 0; o < n_out; ++o) {
            const size_t idx = static_cast<size_t>(r) * n_out + o;
            const double gv = static_cast<double>(got[idx]);
            const double rv = ref64[idx];
            const double fv = static_cast<double>(ref32[idx]);
            if (!std::isfinite(gv)) st.finite = false;
            const double diff = std::fabs(gv - rv);
            const double diff32 = std::fabs(gv - fv);
            if (diff > st.max_abs) {
                st.max_abs = diff;
                st.worst_r = r;
                st.worst_o = o;
                st.worst_diff = diff;
                st.worst_ref = rv;
            }
            const double rel = diff / std::max(std::fabs(rv), 1.0);
            if (rel > st.max_rel) st.max_rel = rel;
            // Relative 1e-4 with a 1e-4 absolute floor for near-zero outputs.
            const double tol = 1.0e-4 * std::max(std::fabs(rv), 1.0);
            if (diff > tol) st.tol_ok = false;
            const double tol32 = 1.0e-4 * std::max(std::fabs(fv), 1.0);
            if (diff32 > tol32) st.tol_ok = false;
        }
    }
    return st;
}

bool test_matrix_case(int type, const std::vector<uint8_t>& raw, int n_in, int n_out,
                      const std::string& label) {
    constexpr int kMaxM = 8;
    const size_t rb = rb_of(type, n_in);
    if (raw.size() < rb * static_cast<size_t>(n_out)) {
        check(false, label + ": raw buffer too small");
        return false;
    }
    std::vector<float> x(static_cast<size_t>(kMaxM) * n_in);
    uint32_t st = 0x51ed270bu ^ (static_cast<uint32_t>(type) * 2654435761u) ^
                  (static_cast<uint32_t>(n_in) * 40503u) ^
                  (static_cast<uint32_t>(n_out) * 12289u);
    for (int k = 0; k < kMaxM; ++k) {
        for (int i = 0; i < n_in; ++i) x[static_cast<size_t>(k) * n_in + i] = rand_uniform(st);
    }

    std::vector<float> wdq;
    cpu_dequant_matrix(type, raw, n_out, n_in, wdq);
    const RefOut ref = cpu_dot_rows(n_in, n_out, kMaxM, wdq, x);

    CudaBuf dw(raw.size());
    CudaBuf dx(x.size() * sizeof(float));
    CudaBuf dy(static_cast<size_t>(kMaxM) * n_out * sizeof(float));
    bool ok = dw.p && dx.p && dy.p && dw.upload(raw.data(), raw.size()) &&
              dx.upload(x.data(), x.size() * sizeof(float));

    // Single-row gemv calls for every one of the 8 input rows (reference for order matching).
    std::vector<float> single(static_cast<size_t>(kMaxM) * n_out, 0.0f);
    if (ok) {
        for (int k = 0; k < kMaxM; ++k) {
            ok = ok && xxq::cuda::ggml_gemv(
                           dw.p, type,
                           static_cast<const float*>(dx.p) + static_cast<size_t>(k) * n_in,
                           static_cast<float*>(dy.p) + static_cast<size_t>(k) * n_out, n_out,
                           n_in, 0);
        }
        ok = ok && cuda_sync_ok("single-row gemv");
        if (ok) ok = dy.download(single.data(), single.size() * sizeof(float));
    }

    const int ms[] = {1, 2, 4, 8};
    double worst_abs = 0.0;
    double worst_rel = 0.0;
    bool all_finite = true;
    bool tol_ok = true;
    bool order_ok = true;
    size_t order_mismatch = 0;
    std::string failure_note;
    for (int m : ms) {
        std::vector<float> got(static_cast<size_t>(m) * n_out, 0.0f);
        if (ok) {
            ok = xxq::cuda::ggml_gemv_rows(dw.p, type, static_cast<const float*>(dx.p), m, n_in,
                                           static_cast<float*>(dy.p), n_out, 0);
            ok = ok && cuda_sync_ok("gemv_rows");
            if (ok) {
                ok = dy.download(got.data(), got.size() * sizeof(float));
            }
        }
        if (!ok) {
            failure_note = "launch/copy failed";
            break;
        }
        std::vector<double> ref64_m(static_cast<size_t>(m) * n_out);
        std::vector<float> ref32_m(static_cast<size_t>(m) * n_out);
        for (size_t i = 0; i < ref64_m.size(); ++i) {
            ref64_m[i] = ref.f64[i];
            ref32_m[i] = ref.f32[i];
        }
        const ErrorStats es = compare_rows(got, ref64_m, ref32_m, m, n_out);
        worst_abs = std::max(worst_abs, es.max_abs);
        worst_rel = std::max(worst_rel, es.max_rel);
        all_finite = all_finite && es.finite;
        if (!es.tol_ok) {
            tol_ok = false;
            failure_note = fmt("m=%d worst r=%d o=%d got=%.9g ref64=%.9g diff=%.3g", m,
                               es.worst_r, es.worst_o,
                               static_cast<double>(got[static_cast<size_t>(es.worst_r) * n_out +
                                                       es.worst_o]),
                               es.worst_ref, es.worst_diff);
        }
        for (int r = 0; r < m; ++r) {
            for (int o = 0; o < n_out; ++o) {
                const float a = got[static_cast<size_t>(r) * n_out + o];
                const float b = single[static_cast<size_t>(r) * n_out + o];
                if (bits_of(a) != bits_of(b)) {
                    if (order_mismatch == 0) {
                        failure_note = fmt("m=%d r=%d o=%d gemv_rows=0x%08x gemv=0x%08x", m, r, o,
                                           bits_of(a), bits_of(b));
                    }
                    ++order_mismatch;
                    order_ok = false;
                }
            }
        }
    }

    const bool pass = ok && all_finite && tol_ok && order_ok;
    const std::string desc =
        fmt("%-7s %-5s n_in=%-4d n_out=%-3d m=1,2,4,8 max_abs=%.3g max_rel=%.3g finite=%s "
            "order_match=%s",
            type_name(type), label.c_str(), n_in, n_out, worst_abs, worst_rel,
            all_finite ? "yes" : "NO", order_ok ? "yes" : "NO");
    check(pass, desc);
    if (!pass) {
        if (!failure_note.empty()) std::printf("        %s\n", failure_note.c_str());
        if (order_mismatch) std::printf("        order mismatches=%zu\n", order_mismatch);
    }
    return pass;
}

void test_gemv_synth() {
    section("GEMV / GEMV_ROWS vs CPU reference (synthetic, n_in=512, n_out=128)");
    for (int type : kAllTypes) {
        const std::vector<uint8_t> raw = make_synth_bytes(type, 128, 512);
        test_matrix_case(type, raw, 512, 128, "synth");
    }
}

void test_gemv_real(const GgufHeader* gguf, bool gguf_ok) {
    section("GEMV / GEMV_ROWS vs CPU reference (real GGUF rows, n_in=2048, n_out=128)");
    if (!gguf_ok || !gguf) {
        std::printf("  SKIP  real GGUF not available\n");
        return;
    }
    for (int type : kRealTypes) {
        const size_t rb = rb_of(type, 2048);
        const GgufTensor* pick = nullptr;
        for (const GgufTensor& t : gguf->tensors) {
            if (t.type != type || t.dims.empty() || t.dims[0] != 2048) continue;
            if (t.size < rb * 128) continue;
            if (!pick || t.size < pick->size) pick = &t;
        }
        if (!pick) {
            check(false, fmt("%s real: no tensor with n_in=2048 and >=128 rows", type_name(type)));
            continue;
        }
        std::vector<uint8_t> raw(rb * 128);
        std::ifstream in(gguf->path, std::ios::binary);
        in.seekg(static_cast<std::streamoff>(pick->abs_offset), std::ios::beg);
        if (!in.read(reinterpret_cast<char*>(raw.data()),
                     static_cast<std::streamsize>(raw.size()))) {
            check(false, fmt("%s real: short read", type_name(type)));
            continue;
        }
        test_matrix_case(type, raw, 2048, 128, "real");
        (void)pick;
    }
}

void test_edge_and_errors() {
    section("edge shapes (n_in=128) and unsupported input handling");
    {
        const std::vector<uint8_t> raw = make_synth_bytes(kQ8_0, 128, 128);
        test_matrix_case(kQ8_0, raw, 128, 128, "synth");
    }
    {
        const std::vector<uint8_t> raw = make_synth_bytes(kF32, 128, 128);
        test_matrix_case(kF32, raw, 128, 128, "synth");
    }
    {
        const std::vector<uint8_t> raw = make_synth_bytes(kF16, 128, 64);
        test_matrix_case(kF16, raw, 64, 128, "synth");
    }

    CudaBuf dw(4096), dx(4096), dy(4096);
    std::vector<float> xh(64, 0.25f);
    std::vector<uint8_t> wh(4096, 0);
    bool setup = dw.p && dx.p && dy.p && dw.upload(wh.data(), wh.size()) &&
                 dx.upload(xh.data(), xh.size() * sizeof(float));
    if (!setup) {
        check(false, "edge setup allocation/upload failed");
        return;
    }
    bool nan_ok = false;
    if (setup) {
        // Unsupported type id (Q4_0 = 2).
        const bool r_unknown =
            xxq::cuda::ggml_gemv(dw.p, 2, static_cast<const float*>(dx.p),
                                 static_cast<float*>(dy.p), 16, 64, 0);
        // Block-256 type with n_in=128 (not a multiple of 256).
        const bool r_badshape =
            xxq::cuda::ggml_gemv(dw.p, kQ4_K, static_cast<const float*>(dx.p),
                                 static_cast<float*>(dy.p), 16, 128, 0);
        const bool r_badm =
            xxq::cuda::ggml_gemv_rows(dw.p, kQ8_0, static_cast<const float*>(dx.p), 0, 64,
                                      static_cast<float*>(dy.p), 16, 0);
        const bool r_badn =
            xxq::cuda::ggml_gemv_rows(dw.p, kQ8_0, static_cast<const float*>(dx.p), 1, 0,
                                      static_cast<float*>(dy.p), 16, 0);
        const bool r_badq =
            xxq::cuda::ggml_gemv_rows(dw.p, kQ8_0, static_cast<const float*>(dx.p), 1, 33,
                                      static_cast<float*>(dy.p), 16, 0);
        nan_ok = !r_unknown && !r_badshape && !r_badm && !r_badn && !r_badq;
        nan_ok = nan_ok && cuda_sync_ok("invalid calls");
    }
    check(nan_ok, "unsupported type / bad shape / m=0 / n_in=0 return false");

    // dequant_to_f16 invalid inputs must be a no-op.
    {
        CudaBuf dsrc(1024), ddst(2048);
        std::vector<uint16_t> sentinel(1024, 0xbeef);
        std::vector<uint16_t> after(1024, 0);
        bool ok = dsrc.p && ddst.p && ddst.upload(sentinel.data(), sentinel.size() * 2);
        if (ok) {
            xxq::cuda::ggml_dequant_to_f16(dsrc.p, 2, 512, static_cast<uint16_t*>(ddst.p), 0);
            xxq::cuda::ggml_dequant_to_f16(dsrc.p, kQ4_K, 128, static_cast<uint16_t*>(ddst.p), 0);
            xxq::cuda::ggml_dequant_to_f16(nullptr, kQ4_K, 256, static_cast<uint16_t*>(ddst.p),
                                           0);
            ok = cuda_sync_ok("invalid dequant_to_f16") && ddst.download(after.data(), after.size() * 2);
        }
        const bool unchanged = ok && std::memcmp(after.data(), sentinel.data(), sentinel.size() * 2) == 0;
        check(unchanged, "dequant_to_f16 ignores unsupported type/bad count/null src");
    }
}

// ------------------------------------------------------------------ benchmarks

bool run_benchmark(const char* label, int type, int n_in, int n_out, int m, int iters,
                   double* us_per_call, double* weight_gbs) {
    const std::vector<uint8_t> raw = make_synth_bytes(type, n_out, n_in);
    const size_t wbytes = raw.size();
    std::vector<float> x(static_cast<size_t>(m) * n_in);
    uint32_t s = 0x12345678u ^ (static_cast<uint32_t>(type) * 2654435761u);
    for (float& v : x) v = rand_uniform(s);
    CudaBuf dw(wbytes), dx(x.size() * sizeof(float)),
        dy(static_cast<size_t>(m) * n_out * sizeof(float));
    if (!dw.p || !dx.p || !dy.p || !dw.upload(raw.data(), wbytes) ||
        !dx.upload(x.data(), x.size() * sizeof(float))) {
        check(false, std::string("benchmark setup failed: ") + label);
        return false;
    }
    auto launch = [&]() -> bool {
        if (m == 1) {
            return xxq::cuda::ggml_gemv(dw.p, type, static_cast<const float*>(dx.p),
                                        static_cast<float*>(dy.p), n_out, n_in, 0);
        }
        return xxq::cuda::ggml_gemv_rows(dw.p, type, static_cast<const float*>(dx.p), m, n_in,
                                         static_cast<float*>(dy.p), n_out, 0);
    };
    for (int i = 0; i < 50; ++i) {
        if (!launch()) {
            check(false, std::string("benchmark launch failed: ") + label);
            return false;
        }
    }
    if (!cuda_sync_ok("benchmark warmup")) return false;
    std::vector<float> y(static_cast<size_t>(m) * n_out);
    if (!dy.download(y.data(), y.size() * sizeof(float)) || !std::isfinite(y[0])) {
        check(false, std::string("benchmark output not finite: ") + label);
        return false;
    }

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    if (cudaEventCreate(&ev0) != cudaSuccess || cudaEventCreate(&ev1) != cudaSuccess) {
        check(false, "cudaEventCreate failed");
        return false;
    }
    double best_ms = std::numeric_limits<double>::infinity();
    for (int trial = 0; trial < 5; ++trial) {
        cudaEventRecord(ev0);
        for (int i = 0; i < iters; ++i) {
            if (!launch()) {
                check(false, std::string("benchmark launch failed: ") + label);
                cudaEventDestroy(ev0);
                cudaEventDestroy(ev1);
                return false;
            }
        }
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, ev0, ev1) != cudaSuccess) {
            check(false, "cudaEventElapsedTime failed");
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            return false;
        }
        best_ms = std::min(best_ms, static_cast<double>(ms));
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    const double us = best_ms * 1000.0 / iters;
    const double gbs = static_cast<double>(wbytes) / (us * 1.0e3);
    *us_per_call = us;
    *weight_gbs = gbs;
    std::printf("  BENCH %-28s m=%d n_in=%-4d n_out=%-4d weights=%.2f MiB  %8.2f us/call  "
                "%7.1f GB/s\n",
                label, m, n_in, n_out, static_cast<double>(wbytes) / (1024.0 * 1024.0), us, gbs);
    return true;
}

// Drive the GPU long enough to reach steady clocks/power state before measuring.
float half_bits_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t)(h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            int e = -14;
            uint32_t m = mant;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            bits = sign | ((uint32_t)(e + 127) << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

void test_dequant_multi() {
    section("dequant_multi_to_f16 bit-exactness");
    const int types[] = {kQ8_0, kQ4_K, kIQ3_XXS, kIQ2_S, kQ6_K};
    for (int type : types) {
        const int n_mats = 3, n_out = 37, n_in = 1024;
        const int be = type_block_elems(type);
        if (be <= 0 || (n_in % be) != 0) continue;
        std::vector<CudaBuf> w(n_mats), dst_multi(n_mats), dst_single(n_mats);
        std::vector<xxq::cuda::GgmlDequantMat> mats(n_mats);
        bool ok = true;
        for (int i = 0; i < n_mats && ok; ++i) {
            auto raw = make_synth_bytes(type, n_out, n_in);
            const size_t bytes = (size_t)n_out * n_in * 2;
            ok = w[i].alloc(raw.size()) && dst_multi[i].alloc(bytes) &&
                 dst_single[i].alloc(bytes) && w[i].upload(raw.data(), raw.size());
            mats[i] = {w[i].p, dst_multi[i].p};
        }
        ok = ok && xxq::cuda::ggml_dequant_multi_to_f16(mats.data(), n_mats, type, n_out * n_in, 0);
        for (int i = 0; i < n_mats && ok; ++i)
            xxq::cuda::ggml_dequant_to_f16(w[i].p, type, n_out * n_in,
                                           static_cast<uint16_t*>(dst_single[i].p), 0);
        ok = ok && cuda_sync_ok("dequant_multi");
        if (ok) {
            const size_t bytes = (size_t)n_out * n_in * 2;
            std::vector<uint16_t> a(bytes / 2), b(bytes / 2);
            for (int i = 0; i < n_mats && ok; ++i) {
                ok = dst_multi[i].download(a.data(), bytes) &&
                     dst_single[i].download(b.data(), bytes) &&
                     std::memcmp(a.data(), b.data(), bytes) == 0;
            }
        }
        check(ok, fmt("dequant_multi bit-identical to dequant_to_f16 (%s x%d)",
                      type_name(type), n_mats));
    }
    uint8_t dummy_src[64] = {}, dummy_dst[64] = {};
    xxq::cuda::GgmlDequantMat bad{dummy_src, dummy_dst};
    check(!xxq::cuda::ggml_dequant_multi_to_f16(&bad, 1, 9999, 32, 0),
          "dequant_multi rejects unsupported type");
}

void test_grouped_moe() {
    section("grouped MoE decode parity");
    const int types[] = {kQ8_0, kQ4_K, kIQ3_XXS};
    const int ne = 5, n_in = 1024, n_out = 256;
    uint32_t rng = 0x1234567u;
    for (int type : types) {
        const int be = type_block_elems(type);
        if (be <= 0 || (n_in % be) != 0) continue;
        std::vector<CudaBuf> gate(ne), up(ne), down(ne), act(ne), dy(ne), dy_ref(ne);
        std::vector<CudaBuf> x(ne), xd(ne), gref(ne), uref(ne);
        std::vector<std::vector<float>> xh(ne), xdh(ne);
        bool ok = true;
        xxq::cuda::GgmlGroupedGateUp gup{};
        xxq::cuda::GgmlGroupedDown gdn{};
        gup.n_in = n_in; gup.n_out = n_out;
        gdn.n_in = n_in; gdn.n_out = n_out;
        for (int e = 0; e < ne && ok; ++e) {
            xh[e].resize((size_t)n_in);
            xdh[e].resize((size_t)n_in);
            for (float& v : xh[e]) v = rand_uniform(rng);
            for (float& v : xdh[e]) v = rand_uniform(rng);
            auto rg = make_synth_bytes(type, n_out, n_in);
            auto ru = make_synth_bytes(type, n_out, n_in);
            auto rd = make_synth_bytes(type, n_out, n_in);
            auto alloc_up = [&](CudaBuf& b, const std::vector<float>& h, size_t n) {
                return b.alloc(n * 4) && b.upload(h.data(), n * 4);
            };
            ok = gate[e].alloc(rg.size()) && up[e].alloc(ru.size()) && down[e].alloc(rd.size()) &&
                 act[e].alloc((size_t)n_out * 4) && dy[e].alloc((size_t)n_out * 4) &&
                 dy_ref[e].alloc((size_t)n_out * 4) && gref[e].alloc((size_t)n_out * 4) &&
                 uref[e].alloc((size_t)n_out * 4) &&
                 gate[e].upload(rg.data(), rg.size()) && up[e].upload(ru.data(), ru.size()) &&
                 down[e].upload(rd.data(), rd.size()) && alloc_up(x[e], xh[e], n_in) &&
                 alloc_up(xd[e], xdh[e], n_in);
            if (!ok) break;
            gup.gate[e] = gate[e].p; gup.up[e] = up[e].p;
            gup.act[e] = static_cast<float*>(act[e].p);
            gup.x[e] = static_cast<const float*>(x[e].p);
            gdn.down[e] = down[e].p;
            gdn.x[e] = static_cast<const float*>(xd[e].p);
            gdn.y[e] = static_cast<float*>(dy[e].p);
        }
        ok = ok && xxq::cuda::ggml_moe_gate_up_silu_grouped(gup, ne, type, 0);
        ok = ok && xxq::cuda::ggml_moe_down_grouped(gdn, ne, type, 0);
        for (int e = 0; e < ne && ok; ++e) {
            ok = ok && xxq::cuda::ggml_gemv(gate[e].p, type, static_cast<const float*>(x[e].p),
                                            static_cast<float*>(gref[e].p), n_out, n_in, 0) &&
                 xxq::cuda::ggml_gemv(up[e].p, type, static_cast<const float*>(x[e].p),
                                      static_cast<float*>(uref[e].p), n_out, n_in, 0) &&
                 xxq::cuda::ggml_gemv(down[e].p, type, static_cast<const float*>(xd[e].p),
                                      static_cast<float*>(dy_ref[e].p), n_out, n_in, 0);
        }
        ok = ok && cuda_sync_ok("grouped_moe");
        double max_act_rel = 0.0;
        bool down_exact = true;
        if (ok) {
            std::vector<float> a((size_t)n_out), g((size_t)n_out), u((size_t)n_out);
            for (int e = 0; e < ne && ok; ++e) {
                ok = act[e].download(a.data(), a.size() * 4) &&
                     gref[e].download(g.data(), g.size() * 4) &&
                     uref[e].download(u.data(), u.size() * 4);
                for (int i = 0; i < n_out && ok; ++i) {
                    const float ref = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
                    const double denom = std::max(1e-6, (double)std::fabs(ref));
                    max_act_rel = std::max(max_act_rel, std::fabs((double)a[i] - ref) / denom);
                }
                std::vector<float> y((size_t)n_out), yr((size_t)n_out);
                ok = dy[e].download(y.data(), y.size() * 4) &&
                     dy_ref[e].download(yr.data(), yr.size() * 4);
                if (ok && std::memcmp(y.data(), yr.data(), y.size() * 4) != 0)
                    down_exact = false;
            }
        }
        check(ok && max_act_rel < 2e-5,
              fmt("grouped gate/up+SiLU matches GEMV+silu (%s, max_rel=%.3g)",
                  type_name(type), max_act_rel));
        check(ok && down_exact,
              fmt("grouped down bit-identical to gemv_rows (%s)", type_name(type)));
    }
    xxq::cuda::GgmlGroupedGateUp zero{};
    check(!xxq::cuda::ggml_moe_gate_up_silu_grouped(zero, 17, kQ8_0, 0),
          "grouped gate/up rejects >16 experts");
}

void test_quant_gemm_fused() {
    section("fused quantized prefill GEMM parity (bit-exact vs dequant + F16 TC tasks)");
    const int types[] = {kIQ2_XXS, kIQ2_XS, kIQ2_S, kIQ3_XXS, kIQ3_S, kIQ4_XS, kIQ1_M};
    struct Shape { int m, n, k; };
    const Shape shapes[] = {{13, 512, 512}, {70, 512, 2048}, {150, 2048, 512}, {260, 512, 512}, {400, 2048, 512}, {7, 512, 2048}};
    const int n_tasks = (int)(sizeof(shapes) / sizeof(shapes[0]));
    uint32_t rng = 0x77a11ce5u;
    for (int type : types) {
        check(xxq::cuda::quant_gemm_type_supported(type),
              fmt("quant_gemm_type_supported(%s)", type_name(type)));
        std::vector<CudaBuf> w(n_tasks), wf16(n_tasks), a(n_tasks), y(n_tasks), yref(n_tasks);
        std::vector<xxq::cuda::F16QuantGemmTask> qt(n_tasks);
        std::vector<xxq::cuda::F16GemmTask> rt(n_tasks);
        bool ok = true;
        int q_blocks = 0, r_blocks = 0;
        for (int i = 0; i < n_tasks && ok; ++i) {
            const int m = shapes[i].m, n = shapes[i].n, k = shapes[i].k;
            auto raw = make_synth_bytes(type, n, k);
            std::vector<uint16_t> ah((size_t)m * k);
            for (uint16_t& v : ah) v = float_to_half_bits(rand_uniform(rng) * 1.5f);
            ok = w[i].alloc(raw.size()) && wf16[i].alloc((size_t)n * k * 2) &&
                 a[i].alloc(ah.size() * 2) && y[i].alloc((size_t)m * n * 4) &&
                 yref[i].alloc((size_t)m * n * 4) &&
                 w[i].upload(raw.data(), raw.size()) && a[i].upload(ah.data(), ah.size() * 2);
            if (!ok) break;
            xxq::cuda::ggml_dequant_to_f16(w[i].p, type, n * k,
                                           static_cast<uint16_t*>(wf16[i].p), 0);
            const int qmt = (m + 127) / 128, qnt = (n + 63) / 64;
            const int rmt = (m + 63) / 64, rnt = (n + 127) / 128;
            qt[i] = {a[i].p, w[i].p, y[i].p, m, n, k, qmt, qnt, q_blocks};
            rt[i] = {a[i].p, wf16[i].p, yref[i].p, m, n, k, rmt, rnt, r_blocks};
            q_blocks += qmt * qnt;
            r_blocks += rmt * rnt;
        }
        for (int qbm : {128, 256}) {
            int q_blocks_bm = 0;
            for (int i = 0; i < n_tasks; ++i) {
                const int qmt = (shapes[i].m + qbm - 1) / qbm, qnt = (shapes[i].n + 63) / 64;
                qt[i].m_tiles = qmt; qt[i].n_tiles = qnt; qt[i].block_start = q_blocks_bm;
                q_blocks_bm += qmt * qnt;
            }
            if (ok) {
                CudaBuf qt_dev(qt.size() * sizeof(qt[0])), rt_dev(rt.size() * sizeof(rt[0]));
                ok = qt_dev.alloc(qt.size() * sizeof(qt[0])) &&
                     rt_dev.alloc(rt.size() * sizeof(rt[0])) &&
                     qt_dev.upload(qt.data(), qt.size() * sizeof(qt[0])) &&
                     rt_dev.upload(rt.data(), rt.size() * sizeof(rt[0]));
                if (ok) {
                    xxq::cuda::f16_gemm_tc_tasks(static_cast<const xxq::cuda::F16GemmTask*>(rt_dev.p),
                                                 n_tasks, r_blocks, 0);
                    xxq::cuda::f16_quant_gemm_tasks(
                        static_cast<const xxq::cuda::F16QuantGemmTask*>(qt_dev.p), n_tasks,
                        q_blocks_bm, type, qbm, 0);
                }
            }
            ok = ok && cuda_sync_ok("quant_gemm_fused");
            bool exact = ok;
            double max_abs = 0.0;
            for (int i = 0; i < n_tasks && ok; ++i) {
                const size_t ne = (size_t)shapes[i].m * shapes[i].n;
                std::vector<float> yo(ne), yr(ne);
                ok = y[i].download(yo.data(), ne * 4) && yref[i].download(yr.data(), ne * 4);
                if (ok) {
                    for (size_t j = 0; j < ne; ++j) {
                        if (std::isnan(yo[j]) || std::isnan(yr[j])) exact = false;
                        max_abs = std::max(max_abs, (double)std::fabs(yo[j] - yr[j]));
                        if (std::memcmp(&yo[j], &yr[j], 4) != 0) exact = false;
                    }
                }
            }
            check(ok && exact,
                  fmt("fused quant GEMM bm=%d bit-identical (%s, %d tasks, max_abs=%.3g)",
                      qbm, type_name(type), n_tasks, max_abs));
        }
        {
            // Mixed BM128/256 task list through the unified dynamic-height kernel.
            int dyn_blocks = 0;
            for (int i = 0; i < n_tasks; ++i) {
                const int c = shapes[i].m;
                const int n128 = (c + 127) / 128, n256 = (c + 255) / 256;
                const int bm = (n256 * 304 < n128 * 176) ? 256 : 128;
                const int qmt = (c + bm - 1) / bm, qnt = (shapes[i].n + 63) / 64;
                qt[i].m_tiles = qmt; qt[i].n_tiles = qnt; qt[i].block_start = dyn_blocks;
                dyn_blocks += qmt * qnt;
            }
            if (ok) {
                CudaBuf qt_dev(qt.size() * sizeof(qt[0])), rt_dev(rt.size() * sizeof(rt[0]));
                ok = qt_dev.alloc(qt.size() * sizeof(qt[0])) &&
                     rt_dev.alloc(rt.size() * sizeof(rt[0])) &&
                     qt_dev.upload(qt.data(), qt.size() * sizeof(qt[0])) &&
                     rt_dev.upload(rt.data(), rt.size() * sizeof(rt[0]));
                if (ok) {
                    xxq::cuda::f16_gemm_tc_tasks(static_cast<const xxq::cuda::F16GemmTask*>(rt_dev.p),
                                                 n_tasks, r_blocks, 0);
                    xxq::cuda::f16_quant_gemm_tasks_dyn(
                        static_cast<const xxq::cuda::F16QuantGemmTask*>(qt_dev.p), n_tasks,
                        dyn_blocks, type, 0);
                }
            }
            ok = ok && cuda_sync_ok("quant_gemm_fused_dyn");
            bool exact = ok;
            double max_abs = 0.0;
            for (int i = 0; i < n_tasks && ok; ++i) {
                const size_t ne = (size_t)shapes[i].m * shapes[i].n;
                std::vector<float> yo(ne), yr(ne);
                ok = y[i].download(yo.data(), ne * 4) && yref[i].download(yr.data(), ne * 4);
                if (ok) {
                    for (size_t j = 0; j < ne; ++j) {
                        if (std::isnan(yo[j]) || std::isnan(yr[j])) exact = false;
                        max_abs = std::max(max_abs, (double)std::fabs(yo[j] - yr[j]));
                        if (std::memcmp(&yo[j], &yr[j], 4) != 0) exact = false;
                    }
                }
            }
            check(ok && exact,
                  fmt("fused quant GEMM mixed-BM dyn bit-identical (%s, %d tasks, max_abs=%.3g)",
                      type_name(type), n_tasks, max_abs));
        }

    }
    check(!xxq::cuda::quant_gemm_type_supported(kQ8_0),
          "quant_gemm_type_supported rejects Q8_0");
}

void test_hc_fused() {
    section("fused GGUF hyper-connection decode parity");
    const int types[] = {kQ8_0, kQ4_K};
    const int H = 4, D = 256, rank = 256, n_in = 1024;
    uint32_t rng = 0x7654321u;
    for (int type : types) {
        const int be = type_block_elems(type);
        if (be <= 0 || (n_in % be) != 0 || (rank % be) != 0) continue;
        const size_t rb_in = rb_of(type, n_in), rb_rank = rb_of(type, rank);
        auto wd_raw = make_synth_bytes(type, rank, n_in);
        auto wi_raw = make_synth_bytes(type, H, n_in);
        auto wu_raw = make_synth_bytes(type, H * D, rank);
        std::vector<float> x(n_in), normed(H * D), dm(rank);
        for (float& v : x) v = rand_uniform(rng);
        for (float& v : normed) v = rand_uniform(rng);
        for (float& v : dm) v = rand_uniform(rng);
        CudaBuf wd(wd_raw.size()), wi(wi_raw.size()), wu(wu_raw.size());
        CudaBuf dx(n_in * 4), dnormed(H * D * 4), ddm(rank * 4), dpost(H * 4);
        CudaBuf dm_ref(rank * 4), inj_ref(H * 4), mixed(D * 4), mixed_ref(D * 4);
        CudaBuf gout(D * 4);
        bool ok = wd.upload(wd_raw.data(), wd_raw.size()) && wi.upload(wi_raw.data(), wi_raw.size()) &&
                  wu.upload(wu_raw.data(), wu_raw.size()) && dx.upload(x.data(), n_in * 4) &&
                  dnormed.upload(normed.data(), H * D * 4) && ddm.upload(dm.data(), rank * 4);
        ok = ok && xxq::cuda::ggml_hc_down_inject(
                       wd.p, rank, wi.p, H, static_cast<const float*>(dx.p), n_in, type,
                       static_cast<float*>(ddm.p), static_cast<float*>(dpost.p), true, (float)H,
                       true, (float)H, 0);
        ok = ok && xxq::cuda::ggml_hc_up_mixed(
                       wu.p, type, static_cast<const float*>(ddm.p),
                       static_cast<const float*>(dnormed.p), static_cast<float*>(mixed.p), H, D,
                       rank, 0);
        ok = ok && xxq::cuda::ggml_gemv(wd.p, type, static_cast<const float*>(dx.p),
                                        static_cast<float*>(dm_ref.p), rank, n_in, 0) &&
                  xxq::cuda::ggml_gemv(wi.p, type, static_cast<const float*>(dx.p),
                                       static_cast<float*>(inj_ref.p), H, n_in, 0);
        std::vector<std::vector<float>> gh(H, std::vector<float>((size_t)D));
        std::vector<CudaBuf> gbuf(H);
        for (int h = 0; h < H && ok; ++h) {
            ok = gbuf[h].alloc((size_t)D * 4) &&
                 xxq::cuda::ggml_gemv(
                     static_cast<const uint8_t*>(wu.p) + (size_t)h * D * rb_rank, type,
                     static_cast<const float*>(ddm.p), static_cast<float*>(gbuf[h].p), D, rank, 0);
        }
        ok = ok && cuda_sync_ok("hc_fused");
        double dm_max_rel = 0.0, post_max_abs = 0.0, mixed_max_rel = 0.0;
        if (ok) {
            std::vector<float> got_dm(rank), ref_dm(rank), got_post(H), ref_post(H);
            ok = ddm.download(got_dm.data(), rank * 4) && dm_ref.download(ref_dm.data(), rank * 4) &&
                 dpost.download(got_post.data(), H * 4) && inj_ref.download(ref_post.data(), H * 4);
            for (int i = 0; i < rank && ok; ++i) {
                const float ref = (ref_dm[i] / (float)H) / (1.0f + std::exp(-(ref_dm[i] / (float)H)));
                dm_max_rel = std::max(dm_max_rel, std::fabs((double)got_dm[i] - ref) /
                                    std::max(1e-6, (double)std::fabs(ref)));
            }
            for (int h = 0; h < H && ok; ++h) {
                const float ref = 2.0f / (1.0f + std::exp(-(ref_post[h] / (float)H)));
                post_max_abs = std::max(post_max_abs, (double)std::fabs(got_post[h] - ref));
                ok = gbuf[h].download(gh[h].data(), (size_t)D * 4);
            }
            std::vector<float> got_mixed(D);
            ok = ok && mixed.download(got_mixed.data(), D * 4);
            for (int d = 0; d < D && ok; ++d) {
                float sum = 0.0f;
                for (int h = 0; h < H; ++h) {
                    const float w = 1.0f / (1.0f + std::exp(-gh[h][(size_t)d]));
                    sum = std::fmaf(w, normed[(size_t)h * D + (size_t)d], sum);
                }
                const float ref = half_bits_to_float(float_to_half_bits(sum / (float)H));
                mixed_max_rel = std::max(mixed_max_rel, std::fabs((double)got_mixed[d] - ref) /
                                         std::max(1e-6, (double)std::fabs(ref)));
            }
        }
        check(ok && dm_max_rel < 2e-5 && post_max_abs < 2e-6,
              fmt("HC down+inject matches gemv+silu/post (%s, dm_rel=%.3g post=%.3g)",
                  type_name(type), dm_max_rel, post_max_abs));
        check(ok && mixed_max_rel < 2e-5,
              fmt("HC up+mixed matches gemv+mixed (%s, rel=%.3g)", type_name(type), mixed_max_rel));
    }
}

bool warmup_gpu() {
    const int n_in = 4096, n_out = 2048;
    const std::vector<uint8_t> raw = make_synth_bytes(kQ5_K, n_out, n_in);
    std::vector<float> x(n_in);
    uint32_t s = 0xabcdef01u;
    for (float& v : x) v = rand_uniform(s);
    CudaBuf dw(raw.size()), dx(x.size() * sizeof(float)), dy(n_out * sizeof(float));
    if (!dw.p || !dx.p || !dy.p || !dw.upload(raw.data(), raw.size()) ||
        !dx.upload(x.data(), x.size() * sizeof(float))) {
        return false;
    }
    auto launch = [&]() {
        return xxq::cuda::ggml_gemv(dw.p, kQ5_K, static_cast<const float*>(dx.p),
                                    static_cast<float*>(dy.p), n_out, n_in, 0);
    };
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    double elapsed_ms = 0.0;
    cudaEventRecord(e0);
    bool ok = true;
    int batches = 0;
    while (elapsed_ms < 300.0 && batches < 10000 && ok) {
        for (int i = 0; i < 20; ++i) ok = launch() && ok;
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        elapsed_ms = ms;
        ++batches;
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return ok && elapsed_ms >= 0.0;
}

void run_benchmarks() {
    section("benchmarks (CUDA events, 50 warmup + best of 5 x N calls; listed shapes fit L2, so "
            "these are cache-warm; last row streams HBM)");
    if (!warmup_gpu()) {
        check(false, "GPU warmup launch failed");
        return;
    }
    struct BenchCase {
        const char* name;
        int type;
        int n_in;
        int n_out;
        int iters;
    };
    const BenchCase cases[] = {
        {"Q4_K 2048x512", kQ4_K, 2048, 512, 300},
        {"IQ2_S 2048x512", kIQ2_S, 2048, 512, 300},
        {"Q6_K 4096x2048", kQ6_K, 4096, 2048, 100},
        {"Q5_K 4096x2048", kQ5_K, 4096, 2048, 100},
        {"Q8_0 2048x512", kQ8_0, 2048, 512, 300},
    };
    bool all = true;
    for (const BenchCase& c : cases) {
        double us = 0.0, gbs = 0.0;
        all &= run_benchmark(c.name, c.type, c.n_in, c.n_out, 1, c.iters, &us, &gbs);
        double us8 = 0.0, gbs8 = 0.0;
        all &= run_benchmark(fmt("%s rows8", c.name).c_str(), c.type, c.n_in, c.n_out, 8,
                             std::max(20, c.iters / 4), &us8, &gbs8);
    }
    {
        // 46 MB weight matrix (> 24 MiB L2 on this GPU): steady-state HBM streaming rate.
        double us = 0.0, gbs = 0.0;
        all &= run_benchmark("Q5_K 4096x16384 HBM", kQ5_K, 4096, 16384, 1, 15, &us, &gbs);
    }
    check(all, "all benchmark runs launched and produced finite output");
}

}  // namespace

int main() {
    std::printf("== CUDA device ==\n");
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        std::printf("  %s (sm_%d%d, %d SMs, %.1f GiB, L2 %.1f MiB)\n", prop.name, prop.major,
                    prop.minor, prop.multiProcessorCount,
                    static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));
    } else {
        std::printf("  FAIL  no usable CUDA device\n");
        return 1;
    }

    GgufHeader gguf;
    const bool gguf_ok = gguf_read_header(kGgufPath, gguf);
    if (gguf_ok) {
        std::printf("  GGUF: %s (%zu tensors)\n", kGgufPath, gguf.tensors.size());
    } else {
        std::printf("  GGUF unavailable (%s) -- skipping real-data sections\n", kGgufPath);
    }

    test_dequant_f16(gguf_ok ? &gguf : nullptr, gguf_ok);
    test_f32_dequant_onehot();
    test_gemv_synth();
    test_gemv_real(gguf_ok ? &gguf : nullptr, gguf_ok);
    test_edge_and_errors();
    test_dequant_multi();
    test_grouped_moe();
    test_quant_gemm_fused();
    test_hc_fused();
    run_benchmarks();

    std::printf("\n== summary ==\n");
    std::printf("  passed=%d failed=%d\n", g_passed, g_failed);
    std::printf("%s\n", g_failed == 0 ? "PASS" : "FAIL");
    return g_failed == 0 ? 0 : 1;
}
