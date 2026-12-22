// P0 GPU microbenchmark: HBM read/copy bandwidth, pinned H2D, FP16 GEMM throughput.
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA err %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
#define CB(x) do { cublasStatus_t s = (x); if (s != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cuBLAS err %d at %s:%d\n", (int)s, __FILE__, __LINE__); exit(1); } } while (0)

__global__ void read_kernel(const uint4* __restrict__ p, size_t n, uint32_t* out) {
    uint32_t acc = 0;
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        uint4 v = p[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xdeadbeefu) out[0] = acc;
}

__global__ void write_kernel(uint4* __restrict__ p, size_t n, uint4 val) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) p[i] = val;
}

static float time_ms(cudaEvent_t a, cudaEvent_t b) {
    float ms = 0; CK(cudaEventElapsedTime(&ms, a, b)); return ms;
}

int main() {
    int dev = 0; CK(cudaSetDevice(dev));
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, dev));
    printf("device: %s sm_%d%d SMs=%d mem=%.1f MiB bus=%d bit\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.totalGlobalMem / 1048576.0,
           prop.memoryBusWidth);
    size_t freeb = 0, totalb = 0; CK(cudaMemGetInfo(&freeb, &totalb));
    printf("mem free=%.1f MiB total=%.1f MiB\n", freeb / 1048576.0, totalb / 1048576.0);

    const size_t bytes = 512ull << 20; // 512 MiB
    const size_t n = bytes / sizeof(uint4);
    uint4 *a, *b; uint32_t* out;
    CK(cudaMalloc(&a, bytes)); CK(cudaMalloc(&b, bytes)); CK(cudaMalloc(&out, 4));
    CK(cudaMemset(a, 1, bytes)); CK(cudaMemset(b, 2, bytes));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

    // read-only bandwidth, sweep grid sizes a bit and take best median
    for (int blocks : {256, 512, 1024, 2048}) {
        int threads = 256;
        read_kernel<<<blocks, threads>>>(a, n, out);
        CK(cudaDeviceSynchronize());
        std::vector<float> ms;
        for (int r = 0; r < 9; ++r) {
            CK(cudaEventRecord(e0));
            read_kernel<<<blocks, threads>>>(a, n, out);
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            ms.push_back(time_ms(e0, e1));
        }
        std::sort(ms.begin(), ms.end());
        float m = ms[ms.size() / 2];
        printf("read_bw blocks=%4d: %.1f GB/s (median %.3f ms)\n", blocks, bytes / (m * 1e-3) / 1e9, m);
    }

    // write-only
    {
        int blocks = 1024, threads = 256;
        write_kernel<<<blocks, threads>>>(b, n, make_uint4(1,2,3,4));
        CK(cudaDeviceSynchronize());
        std::vector<float> ms;
        for (int r = 0; r < 7; ++r) {
            CK(cudaEventRecord(e0));
            write_kernel<<<blocks, threads>>>(b, n, make_uint4(1,2,3,4));
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            ms.push_back(time_ms(e0, e1));
        }
        std::sort(ms.begin(), ms.end());
        float m = ms[ms.size() / 2];
        printf("write_bw: %.1f GB/s (median %.3f ms)\n", bytes / (m * 1e-3) / 1e9, m);

        CK(cudaDeviceSynchronize());
        std::vector<float> cm;
        for (int r = 0; r < 7; ++r) {
            CK(cudaEventRecord(e0));
            CK(cudaMemcpyAsync(b, a, bytes, cudaMemcpyDeviceToDevice));
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            cm.push_back(time_ms(e0, e1));
        }
        std::sort(cm.begin(), cm.end());
        float m2 = cm[cm.size() / 2];
        printf("d2d_copy_bw: %.1f GB/s (r+w bytes; median %.3f ms)\n", 2.0 * bytes / (m2 * 1e-3) / 1e9, m2);
    }

    // pinned H2D
    {
        const size_t hb = 128ull << 20;
        void* h; CK(cudaHostAlloc(&h, hb, cudaHostAllocDefault));
        CK(cudaMemset(a, 3, hb)); CK(cudaMemset(h, 4, hb));
        CK(cudaDeviceSynchronize());
        std::vector<float> ms;
        for (int r = 0; r < 7; ++r) {
            CK(cudaEventRecord(e0));
            CK(cudaMemcpyAsync(a, h, hb, cudaMemcpyHostToDevice));
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            ms.push_back(time_ms(e0, e1));
        }
        std::sort(ms.begin(), ms.end());
        float m = ms[ms.size() / 2];
        printf("pinned_h2d_bw: %.2f GB/s (median %.3f ms for 128 MiB)\n", hb / (m * 1e-3) / 1e9, m);
        CK(cudaFreeHost(h));
    }

    // FP16 GEMM via cuBLAS (FP32 accumulate), measure sustained throughput
    {
        cublasHandle_t h; CB(cublasCreate(&h));
        const int sizes[] = {2048, 4096, 8192};
        for (int N : sizes) {
            size_t sz = (size_t)N * N;
            __half *A, *Bm, *C;
            CK(cudaMalloc(&A, sz * 2)); CK(cudaMalloc(&Bm, sz * 2)); CK(cudaMalloc(&C, sz * 2));
            CK(cudaMemset(A, 0, sz * 2)); CK(cudaMemset(Bm, 0, sz * 2)); CK(cudaMemset(C, 0, sz * 2));
            float alpha = 1.f, beta = 0.f;
            auto run = [&]() {
                CB(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N,
                                &alpha, A, CUDA_R_16F, N, Bm, CUDA_R_16F, N,
                                &beta, C, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            };
            run(); CK(cudaDeviceSynchronize());
            std::vector<float> ms;
            int reps = (N <= 4096) ? 9 : 5;
            for (int r = 0; r < reps; ++r) {
                CK(cudaEventRecord(e0)); run(); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
                ms.push_back(time_ms(e0, e1));
            }
            std::sort(ms.begin(), ms.end());
            float m = ms[ms.size() / 2];
            double flops = 2.0 * N * N * N;
            printf("fp16_gemm %4d^3: %.1f TFLOPS (median %.3f ms)\n", N, flops / (m * 1e-3) / 1e12, m);
            CK(cudaFree(A)); CK(cudaFree(Bm)); CK(cudaFree(C));
        }
        CB(cublasDestroy(h));
    }

    CK(cudaFree(a)); CK(cudaFree(b)); CK(cudaFree(out));
    return 0;
}
