#include "exl3_gemv.hpp"
#include "../quant/exl3.hpp"
#include <cuda_fp16.h>
#include <stdexcept>
#include <string>

namespace xxq::cuda {

namespace {

constexpr int kThreads = 128;
constexpr float kInvSqrt128 = 0.08838834764831845f;

// Static device copy of the 65536-entry fp16 mul1 codebook, built by the host-side decoder table.
const uint16_t* g_mul1_dev[16] = {nullptr};
uint16_t* g_mul1_host = nullptr;

void ensure_mul1_device(int dev) {
    if (g_mul1_dev[dev]) return;
    if (!g_mul1_host) g_mul1_host = const_cast<uint16_t*>(exl3::mul1_table_bits());
    uint16_t* p = nullptr;
    cudaError_t e = cudaMalloc((void**)&p, 65536 * sizeof(uint16_t));
    if (e != cudaSuccess) throw std::runtime_error(std::string("cudaMalloc mul1: ") + cudaGetErrorString(e));
    e = cudaMemcpy(p, g_mul1_host, 65536 * sizeof(uint16_t), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) throw std::runtime_error(std::string("cudaMemcpy mul1: ") + cudaGetErrorString(e));
    g_mul1_dev[dev] = p;
}

__device__ __forceinline__ __half sh_half(uint16_t b) { return __ushort_as_half(b); }

// x (float rows) * suh (fp16) -> Hadamard128 per 128 block -> half workspace.
__global__ __launch_bounds__(kThreads)
void prep_x_kernel(const float* __restrict__ x, int ldx, const __half* __restrict__ suh,
                   int n_in, __half* __restrict__ xh, int m) {
    int blocks = n_in / 128;
    int row = blockIdx.x / blocks;
    int blk = blockIdx.x % blocks;
    if (row >= m) return;
    int t = threadIdx.x;
    int i = blk * 128 + t;
    __shared__ float sh[128];
    float v = x[(size_t)row * ldx + i] * __half2float(suh[i]);
    sh[t] = v;
    __syncthreads();
    for (int len = 1; len < 128; len <<= 1) {
        if ((t & len) == 0) {
            float a = sh[t], b = sh[t + len];
            sh[t] = a + b;
            sh[t + len] = a - b;
        }
        __syncthreads();
    }
    xh[(size_t)row * n_in + i] = __float2half(sh[t] * kInvSqrt128);
}

template <int K>
__global__ __launch_bounds__(kThreads)
void exl3_gemv_kernel(const uint16_t* __restrict__ trellis,
                      const __half* __restrict__ mul1,
                      const __half* __restrict__ xh,
                      const __half* __restrict__ svh,
                      int nt, int n_in, int n_out,
                      float* __restrict__ y, int ldy, int m, int m0) {
    constexpr int kWords16 = 16 * K;
    constexpr int kNw32 = 8 * K;
    __shared__ uint32_t sw[8 * kNw32];
    __shared__ float sh[128];

    int c = threadIdx.x; // output column within the 128-wide group
    int nt_local = c >> 4;
    int col = c & 15;
    int ntile = (int)blockIdx.x * 8 + nt_local;
    int n_rows = min(8, m - m0);

    float acc[8];
    #pragma unroll
    for (int u = 0; u < 8; ++u) acc[u] = 0.0f;

    int kt_tot = n_in / 16;
    int c0 = col & 7;
    int upper = col >> 3;

    for (int kt_i = 0; kt_i < kt_tot; ++kt_i) {
        // Cooperative load of the 8 tiles for this kt slice: 8 * kNw32 uint32 words.
        const uint32_t* base = reinterpret_cast<const uint32_t*>(
            trellis + ((size_t)kt_i * nt + (size_t)blockIdx.x * 8) * kWords16);
        for (int i = c; i < 8 * kNw32; i += kThreads) {
            // tile order in trellis is contiguous across nt: tile nt_local starts at nt_local*kNw32
            sw[i] = base[i];
        }
        __syncthreads();

        const uint32_t* tw = sw + nt_local * kNw32;
        __half hv[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            int qrow = (r & 7) >> 1;
            int rowsub = (r & 1) | (((r >> 3) & 1) << 1);
            int s = (((c0 * 4 + qrow) << 3) | (upper << 2) | rowsub);
            int e = (s + 1) * K;
            int hi = (e - 1) >> 5;
            int shift = ((hi + 1) << 5) - e;
            int lo = hi + kNw32 - 1;
            if (lo >= kNw32) lo -= kNw32;
            uint64_t v = ((uint64_t)tw[lo] << 32) | (uint64_t)tw[hi];
            uint16_t state = (uint16_t)(v >> shift);
            hv[r] = mul1[state];
        }
        const __half* xb = xh + (size_t)m0 * n_in + (size_t)kt_i * 16;
        for (int u = 0; u < n_rows; ++u) {
            const __half* xu = xb + (size_t)u * n_in;
            float a = 0.0f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) a = __fmaf_rn(__half2float(hv[r]), __half2float(xu[r]), a);
            acc[u] += a;
        }
        __syncthreads();
    }

    int out_base = (int)blockIdx.x * 128;
    for (int u = 0; u < n_rows; ++u) {
        sh[c] = acc[u];
        __syncthreads();
        for (int len = 1; len < 128; len <<= 1) {
            if ((c & len) == 0) {
                float a = sh[c], b = sh[c + len];
                sh[c] = a + b;
                sh[c + len] = a - b;
            }
            __syncthreads();
        }
        float out = sh[c] * kInvSqrt128 * __half2float(svh[out_base + c]);
        y[(size_t)(m0 + u) * ldy + out_base + c] = out;
        __syncthreads();
    }
}

template <int K>
void launch_k(const uint16_t* trellis, const void* suh, const void* svh, int kt, int nt, int n_in,
              const float* x, int ldx, float* y, int ldy, int m, void* workspace, cudaStream_t stream,
              const uint16_t* mul1_dev) {
    (void)suh;
    __half* xh = reinterpret_cast<__half*>(workspace);
    int blocks = n_in / 128;
    prep_x_kernel<<<blocks * m, kThreads, 0, stream>>>(x, ldx, reinterpret_cast<const __half*>(suh), n_in, xh, m);
    int n_out = nt * 16;
    dim3 grid(n_out / 128, 1, (m + 7) / 8);
    for (int m0 = 0; m0 < m; m0 += 8) {
        exl3_gemv_kernel<K><<<dim3(n_out / 128, 1, 1), kThreads, 0, stream>>>(
            trellis, reinterpret_cast<const __half*>(mul1_dev), xh,
            reinterpret_cast<const __half*>(svh), nt, n_in, n_out, y, ldy, m, m0);
    }
}

} // namespace

const uint16_t* mul1_table_device() {
    int dev = 0;
    cudaGetDevice(&dev);
    ensure_mul1_device(dev);
    return g_mul1_dev[dev];
}

void exl3_gemv(const uint16_t* trellis, const void* suh_half, const void* svh_half,
               int kt, int nt, int words16,
               const float* x, int ldx, float* y, int ldy, int m,
               void* workspace, cudaStream_t stream) {
    int k2 = exl3::k2_from_words(words16);
    int n_in = kt * 16;
    const uint16_t* mul1 = mul1_table_device();
    if (k2 == 8) launch_k<4>(trellis, suh_half, svh_half, kt, nt, n_in, x, ldx, y, ldy, m, workspace, stream, mul1);
    else if (k2 == 10) launch_k<5>(trellis, suh_half, svh_half, kt, nt, n_in, x, ldx, y, ldy, m, workspace, stream, mul1);
    else if (k2 == 12) launch_k<6>(trellis, suh_half, svh_half, kt, nt, n_in, x, ldx, y, ldy, m, workspace, stream, mul1);
    else throw std::runtime_error("exl3_gemv: unsupported K (only integer K=4,5,6 implemented)");
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("exl3_gemv launch: ") + cudaGetErrorString(e));
}

} // namespace xxq::cuda
