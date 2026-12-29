#include "ggml_prefill.hpp"
#include "ggml_codec_dev.cuh"
#include "../ggml/ggml_quant.hpp"
#include <cuda_fp16.h>
#include <cstdint>
#include <cstring>

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace xxq::cuda {

namespace {

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ void cp_async_16(uint32_t dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src),
                 "r"(src_bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2,
                                            uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
__device__ __forceinline__ void mma_f16_m16n8k16(float* c, uint32_t a0, uint32_t a1, uint32_t a2,
                                                 uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int swizzle4(int row, int chunk8) { return chunk8 ^ (row & 3); }

// 64x128x32 FP16 MMA tile, 256 threads (8 warps: 4 row blocks x 2 column blocks of 64).
// Double-buffered cp.async shared tiles (24 KiB), FP32 accumulation, row-major output.
__global__ __launch_bounds__(256, 4)
void f16_gemm_tc_kernel(const uint16_t* __restrict__ a, const uint16_t* __restrict__ b,
                        float* __restrict__ y, int M, int N, int K) {
    constexpr int BM = 64, BN = 128, BK = 32;
    __shared__ __align__(16) uint16_t shA[2][BM][BK];
    __shared__ __align__(16) uint16_t shB[2][BN][BK];
    const int tid = (int)threadIdx.x;
    const int row_base = (int)blockIdx.x * BM;
    const int col_base = (int)blockIdx.y * BN;
    auto load_tile = [&](int buf, int k0) {
        {
            const int r = tid >> 2;
            const int c = tid & 3;
            const int sc = swizzle4(r, c);
            const int ar = row_base + r;
            const bool ok = (ar < M) && (k0 + c * 8 + 8 <= K);
            const void* src = ok ? (const void*)(a + (size_t)ar * K + k0 + c * 8) : (const void*)a;
            cp_async_16(smem_u32(&shA[buf][r][sc * 8]), src, ok ? 16 : 0);
        }
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int u = tid + it * 256;
            const int r = u >> 2;
            const int c = u & 3;
            const int sc = swizzle4(r, c);
            const int br = col_base + r;
            const bool ok = (br < N) && (k0 + c * 8 + 8 <= K);
            const void* src = ok ? (const void*)(b + (size_t)br * K + k0 + c * 8) : (const void*)b;
            cp_async_16(smem_u32(&shB[buf][r][sc * 8]), src, ok ? 16 : 0);
        }
        cp_commit();
    };
    const int warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp >> 1, warp_n = warp & 1;
    const int gq = lane >> 2, tg = lane & 3;
    const int a_lr = warp_m * 16 + (lane & 15);
    const int a_lc = lane >> 4;
    const int b_lr = ((lane >> 4) << 3) + (lane & 7);
    const int b_lc = (lane >> 3) & 1;
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    load_tile(0, 0);
    cp_wait_all();
    __syncthreads();
    int cur = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool has_next = (k0 + BK < K);
        if (has_next) load_tile(cur ^ 1, k0 + BK);
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t a0, a1, a2, a3;
            const int asc = swizzle4(a_lr, kk * 2 + a_lc);
            ldmatrix_x4(a0, a1, a2, a3, smem_u32(&shA[cur][a_lr][asc * 8]));
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t b0, b1, b2, b3;
                const int br = warp_n * 64 + np * 16 + b_lr;
                const int bsc = swizzle4(br, kk * 2 + b_lc);
                ldmatrix_x4(b0, b1, b2, b3, smem_u32(&shB[cur][br][bsc * 8]));
                mma_f16_m16n8k16(acc[2 * np], a0, a1, a2, a3, b0, b1);
                mma_f16_m16n8k16(acc[2 * np + 1], a0, a1, a2, a3, b2, b3);
            }
        }
        if (has_next) {
            cp_wait_all();
            __syncthreads();
            cur ^= 1;
        }
    }
    const int r0 = row_base + warp_m * 16 + gq;
    const int r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int col = col_base + warp_n * 64 + nt * 8 + tg * 2;
        if (col + 1 < N) {
            if (r0 < M)
                *reinterpret_cast<float2*>(&y[(size_t)r0 * N + col]) =
                    make_float2(acc[nt][0], acc[nt][1]);
            if (r1 < M)
                *reinterpret_cast<float2*>(&y[(size_t)r1 * N + col]) =
                    make_float2(acc[nt][2], acc[nt][3]);
        }
    }
}

// 16x64x32 FP16 MMA tile, 128 threads (4 warps each owning 16 output columns).
__global__ __launch_bounds__(128, 4)
void f16_gemm_tc_small_kernel(const uint16_t* __restrict__ a, const uint16_t* __restrict__ b,
                              float* __restrict__ y, int M, int N, int K) {
    constexpr int BM = 16, BN = 64, BK = 32;
    __shared__ __align__(16) uint16_t shA[2][BM][BK];
    __shared__ __align__(16) uint16_t shB[2][BN][BK];
    const int tid = (int)threadIdx.x;
    const int row_base = (int)blockIdx.y * BM;
    const int col_base = (int)blockIdx.x * BN;
    auto load_tile = [&](int buf, int k0) {
        if (tid < 64) {
            const int r = tid >> 2;
            const int c = tid & 3;
            const int sc = swizzle4(r, c);
            const int ar = row_base + r;
            const bool ok = (ar < M) && (k0 + c * 8 + 8 <= K);
            const void* src = ok ? (const void*)(a + (size_t)ar * K + k0 + c * 8) : (const void*)a;
            cp_async_16(smem_u32(&shA[buf][r][sc * 8]), src, ok ? 16 : 0);
        }
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int u = tid + it * 128;
            const int r = u >> 2;
            const int c = u & 3;
            const int sc = swizzle4(r, c);
            const int br = col_base + r;
            const bool ok = (br < N) && (k0 + c * 8 + 8 <= K);
            const void* src = ok ? (const void*)(b + (size_t)br * K + k0 + c * 8) : (const void*)b;
            cp_async_16(smem_u32(&shB[buf][r][sc * 8]), src, ok ? 16 : 0);
        }
        cp_commit();
    };
    const int warp = tid >> 5, lane = tid & 31;
    const int warp_n = warp;
    const int gq = lane >> 2, tg = lane & 3;
    const int a_lr = lane & 15;
    const int a_lc = lane >> 4;
    const int b_lr = ((lane >> 4) << 3) + (lane & 7);
    const int b_lc = (lane >> 3) & 1;
    float acc[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    load_tile(0, 0);
    cp_wait_all();
    __syncthreads();
    int cur = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool has_next = (k0 + BK < K);
        if (has_next) load_tile(cur ^ 1, k0 + BK);
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t a0, a1, a2, a3;
            const int asc = swizzle4(a_lr, kk * 2 + a_lc);
            ldmatrix_x4(a0, a1, a2, a3, smem_u32(&shA[cur][a_lr][asc * 8]));
            uint32_t b0, b1, b2, b3;
            const int br = warp_n * 16 + b_lr;
            const int bsc = swizzle4(br, kk * 2 + b_lc);
            ldmatrix_x4(b0, b1, b2, b3, smem_u32(&shB[cur][br][bsc * 8]));
            mma_f16_m16n8k16(acc[0], a0, a1, a2, a3, b0, b1);
            mma_f16_m16n8k16(acc[1], a0, a1, a2, a3, b2, b3);
        }
        if (has_next) {
            cp_wait_all();
            __syncthreads();
            cur ^= 1;
        }
    }
    const int r0 = row_base + gq;
    const int r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int col = col_base + warp_n * 16 + nt * 8 + tg * 2;
        if (col + 1 < N) {
            if (r0 < M)
                *reinterpret_cast<float2*>(&y[(size_t)r0 * N + col]) =
                    make_float2(acc[nt][0], acc[nt][1]);
            if (r1 < M)
                *reinterpret_cast<float2*>(&y[(size_t)r1 * N + col]) =
                    make_float2(acc[nt][2], acc[nt][3]);
        }
    }
}

__global__ __launch_bounds__(256, 4)
void f16_gemm_tc_tasks_kernel(const F16GemmTask* __restrict__ tasks, int n_tasks, int total_blocks) {
    const int bid = (int)blockIdx.x;
    if (bid >= total_blocks || n_tasks <= 0) return;
    int lo = 0, hi = n_tasks - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (tasks[mid].block_start <= bid) lo = mid;
        else hi = mid - 1;
    }
    const F16GemmTask t = tasks[lo];
    const int local = bid - t.block_start;
    const int mtile = local % t.m_tiles;
    const int ntile = local / t.m_tiles;
    constexpr int BM = 64, BN = 128, BK = 32;
    __shared__ __align__(16) uint16_t shA[2][BM][BK];
    __shared__ __align__(16) uint16_t shB[2][BN][BK];
    const uint16_t* a = reinterpret_cast<const uint16_t*>(t.a);
    const uint16_t* b = reinterpret_cast<const uint16_t*>(t.b);
    float* y = reinterpret_cast<float*>(t.y);
    const int tid = (int)threadIdx.x;
    const int row_base = mtile * BM;
    const int col_base = ntile * BN;
    const int M = t.m, N = t.n, K = t.k;
    auto load_tile = [&](int buf, int k0) {
        {
            const int r = tid >> 2;
            const int c = tid & 3;
            const int sc = swizzle4(r, c);
            const int ar = row_base + r;
            const bool ok = (ar < M) && (k0 + c * 8 + 8 <= K);
            const void* src = ok ? (const void*)(a + (size_t)ar * K + k0 + c * 8) : (const void*)a;
            cp_async_16(smem_u32(&shA[buf][r][sc * 8]), src, ok ? 16 : 0);
        }
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int u = tid + it * 256;
            const int r = u >> 2;
            const int c = u & 3;
            const int sc = swizzle4(r, c);
            const int br = col_base + r;
            const bool ok = (br < N) && (k0 + c * 8 + 8 <= K);
            const void* src = ok ? (const void*)(b + (size_t)br * K + k0 + c * 8) : (const void*)b;
            cp_async_16(smem_u32(&shB[buf][r][sc * 8]), src, ok ? 16 : 0);
        }
        cp_commit();
    };
    const int warp = tid >> 5, lane = tid & 31;
    const int warp_m = warp >> 1, warp_n = warp & 1;
    const int gq = lane >> 2, tg = lane & 3;
    const int a_lr = warp_m * 16 + (lane & 15);
    const int a_lc = lane >> 4;
    const int b_lr = ((lane >> 4) << 3) + (lane & 7);
    const int b_lc = (lane >> 3) & 1;
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    load_tile(0, 0);
    cp_wait_all();
    __syncthreads();
    int cur = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool has_next = (k0 + BK < K);
        if (has_next) load_tile(cur ^ 1, k0 + BK);
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t a0, a1, a2, a3;
            const int asc = swizzle4(a_lr, kk * 2 + a_lc);
            ldmatrix_x4(a0, a1, a2, a3, smem_u32(&shA[cur][a_lr][asc * 8]));
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t b0, b1, b2, b3;
                const int br = warp_n * 64 + np * 16 + b_lr;
                const int bsc = swizzle4(br, kk * 2 + b_lc);
                ldmatrix_x4(b0, b1, b2, b3, smem_u32(&shB[cur][br][bsc * 8]));
                mma_f16_m16n8k16(acc[2 * np], a0, a1, a2, a3, b0, b1);
                mma_f16_m16n8k16(acc[2 * np + 1], a0, a1, a2, a3, b2, b3);
            }
        }
        if (has_next) {
            cp_wait_all();
            __syncthreads();
            cur ^= 1;
        }
    }
    const int r0 = row_base + warp_m * 16 + gq;
    const int r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int col = col_base + warp_n * 64 + nt * 8 + tg * 2;
        if (col + 1 < N) {
            if (r0 < M)
                *reinterpret_cast<float2*>(&y[(size_t)r0 * N + col]) =
                    make_float2(acc[nt][0], acc[nt][1]);
            if (r1 < M)
                *reinterpret_cast<float2*>(&y[(size_t)r1 * N + col]) =
                    make_float2(acc[nt][2], acc[nt][3]);
        }
    }
}

// Fused quantized expert GEMM: BMxBN(64) tile (BM 128 or 256), K consumed in 256-element quant
// blocks. B (weights) is dequantized once per K block into shared memory (swizzled per 32-K
// slice for ldmatrix) by the 8 warps (8 rows per warp). Each warp owns a disjoint set of 16-row
// strips (BM/128 strips) and all 64 output columns; it loads its A slices into warp-private
// shared tiles with cp.async (no block-wide barriers inside a K block). The FP32 accumulation
// order over K matches the dequantize-to-F16 + f16_gemm_tc_tasks path, bit-exact.
template <int TYPE, int BM>
__global__ __launch_bounds__(256, 2)
void f16_quant_gemm_tasks_kernel(const F16QuantGemmTask* __restrict__ tasks, int n_tasks,
                                 int total_blocks) {
    const int bid = (int)blockIdx.x;
    if (bid >= total_blocks || n_tasks <= 0) return;
    int lo = 0, hi = n_tasks - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (tasks[mid].block_start <= bid) lo = mid;
        else hi = mid - 1;
    }
    const F16QuantGemmTask t = tasks[lo];
    const int local = bid - t.block_start;
    const int mtile = local % t.m_tiles;
    const int ntile = local / t.m_tiles;
    constexpr int BN = 64, BK = 256;
    constexpr int STRIPS = BM / 128;
    constexpr int WROWS = STRIPS * 16;
    constexpr int NPS = BN / 16;           // 16-column mma groups
    constexpr int BROW_PER_WARP = BN / 8;  // BN weight rows spread over 8 warps
    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint16_t* shB = reinterpret_cast<uint16_t*>(smem_raw);  // [BN][BK]
    uint16_t* shA = shB + (size_t)BN * BK;                 // [8][WROWS][32]
    const uint16_t* a = reinterpret_cast<const uint16_t*>(t.a);
    const uint8_t* bq = reinterpret_cast<const uint8_t*>(t.b);
    float* y = reinterpret_cast<float*>(t.y);
    const int tid = (int)threadIdx.x;
    const int row_base = mtile * BM;
    const int col_base = ntile * BN;
    const int M = t.m, N = t.n, K = t.k;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gq = lane >> 2, tg = lane & 3;
    const int a_lr = lane & 15;
    const int a_lc = lane >> 4;
    const int b_lr = ((lane >> 4) << 3) + (lane & 7);
    const int b_lc = (lane >> 3) & 1;
    const int nkb = K / 256;
    float acc[STRIPS][NPS * 2][4];
#pragma unroll
    for (int s = 0; s < STRIPS; ++s)
#pragma unroll
        for (int nt = 0; nt < NPS * 2; ++nt)
            acc[s][nt][0] = acc[s][nt][1] = acc[s][nt][2] = acc[s][nt][3] = 0.0f;

    auto dequant_b = [&](int kb) {
        using Codec = dev::BlockCodec<TYPE>;
        static_assert(Codec::kBlockElems == 256 && Codec::kPerLane == 8 &&
                          Codec::kContigPerLane,
                      "fused quant GEMM requires contiguous 256-element block codecs");
        constexpr int kBB = Codec::kBlockBytes;
        const int slice = lane >> 2;
        const int chunk = lane & 3;
#pragma unroll
        for (int i = 0; i < BROW_PER_WARP; ++i) {
            const int r = warp * BROW_PER_WARP + i;
            const int row_g = col_base + r;
            float v[8];
            if (row_g < N) {
                const uint8_t* ptr =
                    bq + ((size_t)row_g * (size_t)nkb + (size_t)kb) * (size_t)kBB;
                Codec::decode(ptr, lane, v);
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = 0.0f;
            }
            const int swc = swizzle4(r, chunk);
            uint16_t* dst = shB + (size_t)r * BK + (size_t)slice * 32 + (size_t)swc * 8;
            const __half2 h01 = __floats2half2_rn(v[0], v[1]);
            const __half2 h23 = __floats2half2_rn(v[2], v[3]);
            const __half2 h45 = __floats2half2_rn(v[4], v[5]);
            const __half2 h67 = __floats2half2_rn(v[6], v[7]);
            uint4 packed;
            std::memcpy(&packed, &h01, 4);
            std::memcpy(reinterpret_cast<char*>(&packed) + 4, &h23, 4);
            std::memcpy(reinterpret_cast<char*>(&packed) + 8, &h45, 4);
            std::memcpy(reinterpret_cast<char*>(&packed) + 12, &h67, 4);
            *reinterpret_cast<uint4*>(dst) = packed;
        }
    };
    auto load_a = [&](int k0) {
        uint16_t* dst_base = shA + (size_t)warp * (WROWS * 32);
#pragma unroll
        for (int it = 0; it < (WROWS * 4) / 32; ++it) {
            const int u = lane + it * 32;
            const int r = u >> 2;
            const int c = u & 3;
            const int strip = r >> 4;
            const int r0 = r & 15;
            const int ar = row_base + strip * 128 + warp * 16 + r0;
            const bool ok = (ar < M) && (k0 + c * 8 + 8 <= K);
            const void* src = ok ? (const void*)(a + (size_t)ar * K + k0 + c * 8) : (const void*)a;
            const int sc = swizzle4(r0, c);
            cp_async_16(smem_u32(dst_base + (size_t)r * 32 + sc * 8), src, ok ? 16 : 0);
        }
        cp_commit();
    };

    const uint16_t* abase = shA + (size_t)warp * (WROWS * 32);
    for (int kb = 0; kb < nkb; ++kb) {
        if (kb > 0) __syncthreads();  // previous K block done reading shB
        dequant_b(kb);
        __syncthreads();              // next B block visible to all warps
        for (int sl = 0; sl < 8; ++sl) {
            load_a(kb * 256 + sl * 32);
            cp_wait_all();
            __syncwarp();
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                uint32_t av[STRIPS][4];
                const int asc = swizzle4(a_lr, kk * 2 + a_lc);
#pragma unroll
                for (int s = 0; s < STRIPS; ++s) {
                    ldmatrix_x4(av[s][0], av[s][1], av[s][2], av[s][3],
                                smem_u32(abase + (size_t)(s * 16 + a_lr) * 32 + asc * 8));
                }
#pragma unroll
                for (int np = 0; np < NPS; ++np) {
                    uint32_t b0, b1, b2, b3;
                    const int br = np * 16 + b_lr;
                    const int bsc = swizzle4(br, kk * 2 + b_lc);
                    ldmatrix_x4(b0, b1, b2, b3,
                                smem_u32(shB + (size_t)br * BK + (size_t)sl * 32 + bsc * 8));
#pragma unroll
                    for (int s = 0; s < STRIPS; ++s) {
                        mma_f16_m16n8k16(acc[s][2 * np], av[s][0], av[s][1], av[s][2],
                                         av[s][3], b0, b1);
                        mma_f16_m16n8k16(acc[s][2 * np + 1], av[s][0], av[s][1], av[s][2],
                                         av[s][3], b2, b3);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int s = 0; s < STRIPS; ++s) {
        const int r0 = row_base + s * 128 + warp * 16 + gq;
        const int r1 = r0 + 8;
#pragma unroll
        for (int nt = 0; nt < NPS * 2; ++nt) {
            const int col = col_base + nt * 8 + tg * 2;
            if (col + 1 < N) {
                if (r0 < M)
                    *reinterpret_cast<float2*>(&y[(size_t)r0 * N + col]) =
                        make_float2(acc[s][nt][0], acc[s][nt][1]);
                if (r1 < M)
                    *reinterpret_cast<float2*>(&y[(size_t)r1 * N + col]) =
                        make_float2(acc[s][nt][2], acc[s][nt][3]);
            }
        }
    }
}


// Unified quantized expert GEMM for mixed BM=128/256 task lists. Splitting a group's experts
// into separate BM128 and BM256 kernel launches leaves two under-filled tail waves; one launch
// with BM256 tasks first (LPT order) packs both sizes into the same waves. Each block still runs
// the exact same tile schedule and K accumulation order as the fixed-BM kernels (bit-exact).
// Preconditions (guaranteed by the GGUF fused path): N % 64 == 0 and K % 256 == 0.
template <int TYPE, int STRIPS>
__device__ __forceinline__ void f16_quant_gemm_dyn_body(const F16QuantGemmTask& t, int local,
                                                        uint16_t* shB, uint16_t* shA) {
    constexpr int BN = 64, BK = 256;
    constexpr int BM = STRIPS * 128;
    constexpr int WROWS = STRIPS * 16;
    constexpr int NPS = BN / 16;
    constexpr int BROW_PER_WARP = BN / 8;
    const uint16_t* a = reinterpret_cast<const uint16_t*>(t.a);
    const uint8_t* bq = reinterpret_cast<const uint8_t*>(t.b);
    float* y = reinterpret_cast<float*>(t.y);
    const int tid = (int)threadIdx.x;
    const int mtile = local % t.m_tiles;
    const int ntile = local / t.m_tiles;
    const int row_base = mtile * BM;
    const int col_base = ntile * BN;
    const int M = t.m, N = t.n, K = t.k;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gq = lane >> 2, tg = lane & 3;
    const int a_lr = lane & 15;
    const int a_lc = lane >> 4;
    const int b_lr = ((lane >> 4) << 3) + (lane & 7);
    const int b_lc = (lane >> 3) & 1;
    const int nkb = K / 256;
    float acc[STRIPS][NPS * 2][4];
#pragma unroll
    for (int s = 0; s < STRIPS; ++s)
#pragma unroll
        for (int nt = 0; nt < NPS * 2; ++nt)
            acc[s][nt][0] = acc[s][nt][1] = acc[s][nt][2] = acc[s][nt][3] = 0.0f;

    auto dequant_b = [&](int kb) {
        using Codec = dev::BlockCodec<TYPE>;
        static_assert(Codec::kBlockElems == 256 && Codec::kPerLane == 8 &&
                          Codec::kContigPerLane,
                      "fused quant GEMM requires contiguous 256-element block codecs");
        constexpr int kBB = Codec::kBlockBytes;
        const int slice = lane >> 2;
        const int chunk = lane & 3;
#pragma unroll
        for (int i = 0; i < BROW_PER_WARP; ++i) {
            const int r = warp * BROW_PER_WARP + i;
            const int row_g = col_base + r;
            const uint8_t* ptr =
                bq + ((size_t)row_g * (size_t)nkb + (size_t)kb) * (size_t)kBB;
            float v[8];
            Codec::decode(ptr, lane, v);
            const int swc = swizzle4(r, chunk);
            uint16_t* dst = shB + (size_t)r * BK + (size_t)slice * 32 + (size_t)swc * 8;
            const __half2 h01 = __floats2half2_rn(v[0], v[1]);
            const __half2 h23 = __floats2half2_rn(v[2], v[3]);
            const __half2 h45 = __floats2half2_rn(v[4], v[5]);
            const __half2 h67 = __floats2half2_rn(v[6], v[7]);
            uint4 packed;
            std::memcpy(&packed, &h01, 4);
            std::memcpy(reinterpret_cast<char*>(&packed) + 4, &h23, 4);
            std::memcpy(reinterpret_cast<char*>(&packed) + 8, &h45, 4);
            std::memcpy(reinterpret_cast<char*>(&packed) + 12, &h67, 4);
            *reinterpret_cast<uint4*>(dst) = packed;
        }
    };
    auto load_a = [&](int k0) {
        uint16_t* dst_base = shA + (size_t)warp * (WROWS * 32);
#pragma unroll
        for (int it = 0; it < (WROWS * 4) / 32; ++it) {
            const int u = lane + it * 32;
            const int r = u >> 2;
            const int c = u & 3;
            const int strip = r >> 4;
            const int r0 = r & 15;
            const int ar = row_base + strip * 128 + warp * 16 + r0;
            const bool ok = ar < M;
            const void* src = ok ? (const void*)(a + (size_t)ar * K + k0 + c * 8) : (const void*)a;
            const int sc = swizzle4(r0, c);
            cp_async_16(smem_u32(dst_base + (size_t)r * 32 + sc * 8), src, ok ? 16 : 0);
        }
        cp_commit();
    };
    const uint16_t* abase = shA + (size_t)warp * (WROWS * 32);
    for (int kb = 0; kb < nkb; ++kb) {
        if (kb > 0) __syncthreads();
        dequant_b(kb);
        __syncthreads();
        for (int sl = 0; sl < 8; ++sl) {
            load_a(kb * 256 + sl * 32);
            cp_wait_all();
            __syncwarp();
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                uint32_t av[STRIPS][4];
                const int asc = swizzle4(a_lr, kk * 2 + a_lc);
#pragma unroll
                for (int s = 0; s < STRIPS; ++s) {
                    ldmatrix_x4(av[s][0], av[s][1], av[s][2], av[s][3],
                                smem_u32(abase + (size_t)(s * 16 + a_lr) * 32 + asc * 8));
                }
#pragma unroll
                for (int np = 0; np < NPS; ++np) {
                    uint32_t b0, b1, b2, b3;
                    const int br = np * 16 + b_lr;
                    const int bsc = swizzle4(br, kk * 2 + b_lc);
                    ldmatrix_x4(b0, b1, b2, b3,
                                smem_u32(shB + (size_t)br * BK + (size_t)sl * 32 + bsc * 8));
#pragma unroll
                    for (int s = 0; s < STRIPS; ++s) {
                        mma_f16_m16n8k16(acc[s][2 * np], av[s][0], av[s][1], av[s][2],
                                         av[s][3], b0, b1);
                        mma_f16_m16n8k16(acc[s][2 * np + 1], av[s][0], av[s][1], av[s][2],
                                         av[s][3], b2, b3);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int s = 0; s < STRIPS; ++s) {
        const int r0 = row_base + s * 128 + warp * 16 + gq;
        const int r1 = r0 + 8;
#pragma unroll
        for (int nt = 0; nt < NPS * 2; ++nt) {
            const int col = col_base + nt * 8 + tg * 2;
            if (r0 < M)
                *reinterpret_cast<float2*>(&y[(size_t)r0 * N + col]) =
                    make_float2(acc[s][nt][0], acc[s][nt][1]);
            if (r1 < M)
                *reinterpret_cast<float2*>(&y[(size_t)r1 * N + col]) =
                    make_float2(acc[s][nt][2], acc[s][nt][3]);
        }
    }
}

template <int TYPE>
__global__ __launch_bounds__(256, 2)
void f16_quant_gemm_tasks_dyn_kernel(const F16QuantGemmTask* __restrict__ tasks, int n_tasks,
                                     int total_blocks) {
    const int bid = (int)blockIdx.x;
    if (bid >= total_blocks || n_tasks <= 0) return;
    int lo = 0, hi = n_tasks - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (tasks[mid].block_start <= bid) lo = mid;
        else hi = mid - 1;
    }
    const F16QuantGemmTask t = tasks[lo];
    const int local = bid - t.block_start;
    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint16_t* shB = reinterpret_cast<uint16_t*>(smem_raw);
    uint16_t* shA = shB + (size_t)64 * 256;
    if (t.m_tiles * 128 < t.m)
        f16_quant_gemm_dyn_body<TYPE, 2>(t, local, shB, shA);
    else
        f16_quant_gemm_dyn_body<TYPE, 1>(t, local, shB, shA);
}

__global__ void gather_rows_f32_to_f16_kernel(const float* __restrict__ src, int dim,
                                              const int32_t* __restrict__ idx,
                                              uint16_t* __restrict__ dst, int n_rows) {
    const int r = blockIdx.y;
    if (r >= n_rows) return;
    const int row = idx[r];
    const float* s = src + (size_t)row * (size_t)dim;
    uint16_t* d = dst + (size_t)r * (size_t)dim;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < dim;
         i += blockDim.x * gridDim.x)
        d[i] = __half_as_ushort(__float2half_rn(s[i]));
}

__global__ void gather_group_f32_to_f16_kernel(const float* __restrict__ src, int dim,
                                               const int32_t* __restrict__ token_ids,
                                               uint16_t* __restrict__ dst, GatherGroup g) {
    const int r = (int)blockIdx.x;
    int ei = 0;
    while (ei + 1 < g.ne && r >= g.e[ei + 1].local) ++ei;
    const GatherGroupEntry en = g.e[ei];
    const int tok = token_ids[en.row_start + (r - en.local)];
    const float* s = src + (size_t)tok * (size_t)dim;
    uint16_t* d = dst + (size_t)r * (size_t)dim;
    const int tid = (int)threadIdx.x;
    const bool vec = (dim & 7) == 0 && ((reinterpret_cast<uintptr_t>(s) & 15u) == 0u) &&
                     ((reinterpret_cast<uintptr_t>(d) & 15u) == 0u);
    if (vec) {
        for (int i = tid * 8; i < dim; i += (int)blockDim.x * 8) {
            const float4 v0 = *reinterpret_cast<const float4*>(s + i);
            const float4 v1 = *reinterpret_cast<const float4*>(s + i + 4);
            const __half2 h0 = __floats2half2_rn(v0.x, v0.y);
            const __half2 h1 = __floats2half2_rn(v0.z, v0.w);
            const __half2 h2 = __floats2half2_rn(v1.x, v1.y);
            const __half2 h3 = __floats2half2_rn(v1.z, v1.w);
            uint4 p;
            std::memcpy(&p.x, &h0, 4);
            std::memcpy(&p.y, &h1, 4);
            std::memcpy(&p.z, &h2, 4);
            std::memcpy(&p.w, &h3, 4);
            *reinterpret_cast<uint4*>(d + i) = p;
        }
    } else {
        for (int i = tid; i < dim; i += (int)blockDim.x)
            d[i] = __half_as_ushort(__float2half_rn(s[i]));
    }
}

}  // namespace

void gather_rows_f32_to_f16(const float* src, int dim, const int32_t* idx, void* dst16,
                            int n_rows, cudaStream_t s) {
    if (n_rows <= 0 || dim <= 0) return;
    dim3 grid((dim + 255) / 256, n_rows, 1);
    gather_rows_f32_to_f16_kernel<<<grid, 256, 0, s>>>(
        src, dim, idx, reinterpret_cast<uint16_t*>(dst16), n_rows);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("gather_rows_f32_to_f16: ") + cudaGetErrorString(err));
}

void gather_group_f32_to_f16(const float* src, int dim, const int32_t* token_ids, void* dst16,
                             const GatherGroup& g, cudaStream_t s) {
    if (g.ne <= 0 || g.ne > 10) throw std::runtime_error("gather_group_f32_to_f16: bad ne");
    int rows = 0;
    for (int i = 0; i < g.ne; ++i) rows = std::max(rows, g.e[i].local + g.e[i].rows);
    if (rows <= 0 || dim <= 0) return;
    gather_group_f32_to_f16_kernel<<<rows, 256, 0, s>>>(
        src, dim, token_ids, reinterpret_cast<uint16_t*>(dst16), g);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("gather_group_f32_to_f16: ") +
                                 cudaGetErrorString(err));
}

void f16_gemm_tc_tasks(const F16GemmTask* tasks_dev, int n_tasks, int total_blocks,
                       cudaStream_t s) {
    if (n_tasks <= 0 || total_blocks <= 0) return;
    f16_gemm_tc_tasks_kernel<<<total_blocks, 256, 0, s>>>(tasks_dev, n_tasks, total_blocks);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("f16_gemm_tc_tasks: ") + cudaGetErrorString(err));
}

void f16_gemm_tc_small(const void* a_half, const void* b_half, float* y, int m, int n, int k,
                       cudaStream_t s) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    if ((k & 31) != 0) throw std::runtime_error("f16_gemm_tc_small: k must be multiple of 32");
    if ((n & 1) != 0) throw std::runtime_error("f16_gemm_tc_small: n must be even");
    dim3 grid((n + 63) / 64, (m + 15) / 16, 1);
    f16_gemm_tc_small_kernel<<<grid, 128, 0, s>>>(
        reinterpret_cast<const uint16_t*>(a_half), reinterpret_cast<const uint16_t*>(b_half), y,
        m, n, k);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("f16_gemm_tc_small: ") + cudaGetErrorString(err));
}

namespace {
__global__ void bf16_to_f16_kernel(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst,
                                   int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t j = i; j < n; j += stride) {
        const uint32_t u = static_cast<uint32_t>(src[j]) << 16;
        const float f = __uint_as_float(u);
        dst[j] = __half_as_ushort(__float2half_rn(f));
    }
}
}  // namespace

void bf16_to_f16(const void* src, void* dst, int64_t n_elems, cudaStream_t s) {
    if (n_elems <= 0) return;
    const int64_t blocks = (n_elems + 255) / 256;
    const int grid = (int)(blocks > 65535 ? 65535 : blocks);
    bf16_to_f16_kernel<<<grid, 256, 0, s>>>(
        reinterpret_cast<const uint16_t*>(src), reinterpret_cast<uint16_t*>(dst), n_elems);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("bf16_to_f16: ") + cudaGetErrorString(err));
}

void f16_gemm_tc(const void* a_half, const void* b_half, float* y, int m, int n, int k,
                 cudaStream_t s) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    if ((k & 31) != 0) throw std::runtime_error("f16_gemm_tc: k must be multiple of 32");
    if ((n & 1) != 0) throw std::runtime_error("f16_gemm_tc: n must be even");
    dim3 grid((m + 63) / 64, (n + 127) / 128, 1);
    f16_gemm_tc_kernel<<<grid, 256, 0, s>>>(reinterpret_cast<const uint16_t*>(a_half),
                                             reinterpret_cast<const uint16_t*>(b_half), y, m, n, k);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("f16_gemm_tc: ") + cudaGetErrorString(err));
}


namespace {
template <int BM>
constexpr int quant_gemm_smem_bytes() {
    return (64 * 256 + 8 * (BM / 128) * 16 * 32) * 2;  // BN=64, BK=256, warp-private A
}

template <int TYPE, int BM>
void launch_quant_gemm_tasks(const F16QuantGemmTask* tasks_dev, int n_tasks, int total_blocks,
                             cudaStream_t s) {
    static bool attr_done = false;
    constexpr int kSmem = quant_gemm_smem_bytes<BM>();
    if (!attr_done) {
        cudaError_t ae = cudaFuncSetAttribute(f16_quant_gemm_tasks_kernel<TYPE, BM>,
                                              cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        if (ae != cudaSuccess) {
            (void)cudaGetLastError();
            throw std::runtime_error(std::string("f16_quant_gemm_tasks attr: ") +
                                     cudaGetErrorString(ae));
        }
        attr_done = true;
    }
    f16_quant_gemm_tasks_kernel<TYPE, BM>
        <<<total_blocks, 256, kSmem, s>>>(tasks_dev, n_tasks, total_blocks);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("f16_quant_gemm_tasks: ") +
                                 cudaGetErrorString(err));
}

template <int TYPE>
void launch_quant_gemm_tasks_dyn(const F16QuantGemmTask* tasks_dev, int n_tasks, int total_blocks,
                                 cudaStream_t s) {
    static bool attr_done = false;
    constexpr int kSmem = quant_gemm_smem_bytes<256>();
    if (!attr_done) {
        cudaError_t ae = cudaFuncSetAttribute(f16_quant_gemm_tasks_dyn_kernel<TYPE>,
                                              cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        if (ae != cudaSuccess) {
            (void)cudaGetLastError();
            throw std::runtime_error(std::string("f16_quant_gemm_tasks_dyn attr: ") +
                                     cudaGetErrorString(ae));
        }
        attr_done = true;
    }
    f16_quant_gemm_tasks_dyn_kernel<TYPE>
        <<<total_blocks, 256, kSmem, s>>>(tasks_dev, n_tasks, total_blocks);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("f16_quant_gemm_tasks_dyn: ") +
                                 cudaGetErrorString(err));
}

template <int BM>
void dispatch_quant_gemm_type(const F16QuantGemmTask* tasks_dev, int n_tasks, int total_blocks,
                              int ggml_type, cudaStream_t s) {
    using namespace xxq::ggml;
    switch (ggml_type) {
        case kIQ2_XXS: launch_quant_gemm_tasks<kIQ2_XXS, BM>(tasks_dev, n_tasks, total_blocks, s); break;
        case kIQ2_XS: launch_quant_gemm_tasks<kIQ2_XS, BM>(tasks_dev, n_tasks, total_blocks, s); break;
        case kIQ2_S: launch_quant_gemm_tasks<kIQ2_S, BM>(tasks_dev, n_tasks, total_blocks, s); break;
        case kIQ3_XXS: launch_quant_gemm_tasks<kIQ3_XXS, BM>(tasks_dev, n_tasks, total_blocks, s); break;
        case kIQ3_S: launch_quant_gemm_tasks<kIQ3_S, BM>(tasks_dev, n_tasks, total_blocks, s); break;
        case kIQ4_XS: launch_quant_gemm_tasks<kIQ4_XS, BM>(tasks_dev, n_tasks, total_blocks, s); break;
        case kIQ1_M: launch_quant_gemm_tasks<kIQ1_M, BM>(tasks_dev, n_tasks, total_blocks, s); break;
        default:
            throw std::runtime_error("f16_quant_gemm_tasks: unsupported ggml type " +
                                     std::to_string(ggml_type));
    }
}
}  // namespace

bool quant_gemm_type_supported(int ggml_type) {
    using namespace xxq::ggml;
    switch (ggml_type) {
        case kIQ2_XXS:
        case kIQ2_XS:
        case kIQ2_S:
        case kIQ3_XXS:
        case kIQ3_S:
        case kIQ4_XS:
        case kIQ1_M:
            return true;
        default:
            return false;
    }
}

void f16_quant_gemm_tasks(const F16QuantGemmTask* tasks_dev, int n_tasks, int total_blocks,
                          int ggml_type, int bm, cudaStream_t s) {
    if (n_tasks <= 0 || total_blocks <= 0) return;
    if (bm == 256) dispatch_quant_gemm_type<256>(tasks_dev, n_tasks, total_blocks, ggml_type, s);
    else if (bm == 128) dispatch_quant_gemm_type<128>(tasks_dev, n_tasks, total_blocks, ggml_type, s);
    else throw std::runtime_error("f16_quant_gemm_tasks: unsupported BM " + std::to_string(bm));
}

void f16_quant_gemm_tasks_dyn(const F16QuantGemmTask* tasks_dev, int n_tasks, int total_blocks,
                              int ggml_type, cudaStream_t s) {
    if (n_tasks <= 0 || total_blocks <= 0) return;
    using namespace xxq::ggml;
    switch (ggml_type) {
        case kIQ2_XXS: launch_quant_gemm_tasks_dyn<kIQ2_XXS>(tasks_dev, n_tasks, total_blocks, s); break;
        case kIQ2_XS: launch_quant_gemm_tasks_dyn<kIQ2_XS>(tasks_dev, n_tasks, total_blocks, s); break;
        case kIQ2_S: launch_quant_gemm_tasks_dyn<kIQ2_S>(tasks_dev, n_tasks, total_blocks, s); break;
        case kIQ3_XXS: launch_quant_gemm_tasks_dyn<kIQ3_XXS>(tasks_dev, n_tasks, total_blocks, s); break;
        case kIQ3_S: launch_quant_gemm_tasks_dyn<kIQ3_S>(tasks_dev, n_tasks, total_blocks, s); break;
        case kIQ4_XS: launch_quant_gemm_tasks_dyn<kIQ4_XS>(tasks_dev, n_tasks, total_blocks, s); break;
        case kIQ1_M: launch_quant_gemm_tasks_dyn<kIQ1_M>(tasks_dev, n_tasks, total_blocks, s); break;
        default:
            throw std::runtime_error("f16_quant_gemm_tasks_dyn: unsupported ggml type " +
                                     std::to_string(ggml_type));
    }
}
}  // namespace xxq::cuda
