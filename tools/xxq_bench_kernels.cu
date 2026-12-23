// Microbenchmark of original EXL3 GEMV kernel by shape (real packed tensors).
// usage: xxq-bench-kernels <pack_dir>
#include <cstdio>
#include <vector>
#include <cuda_runtime.h>
#include "../src/model/weights.hpp"
#include "../src/cuda/exl3_gemv.hpp"
using namespace xxq;
static void ck(cudaError_t e,const char*w){if(e!=cudaSuccess){fprintf(stderr,"%s: %s\n",w,cudaGetErrorString(e));exit(2);}}
static void bench(const char* name, const ModelWeights& W, const Exl3Ref& r, int iters){
  auto tr=W.file.read(r.trellis_off,r.trellis_bytes());
  auto su=W.file.read(r.suh_off,r.suh_bytes());
  auto sv=W.file.read(r.svh_off,r.svh_bytes());
  void *dtr,*dsu,*dsv,*dx,*dy,*dws;
  size_t ws_bytes = cuda::exl3_gemv_workspace_bytes(r.n_in, r.n_out, 1);
  ck(cudaMalloc(&dtr,tr.size()),"m"); ck(cudaMalloc(&dsu,su.size()),"m"); ck(cudaMalloc(&dsv,sv.size()),"m");
  ck(cudaMalloc(&dx,(size_t)r.n_in*4),"m"); ck(cudaMalloc(&dy,(size_t)r.n_out*4),"m"); ck(cudaMalloc(&dws,ws_bytes),"m");
  ck(cudaMemset(dws,0,ws_bytes),"z");
  ck(cudaMemcpy(dtr,tr.data(),tr.size(),cudaMemcpyHostToDevice),"c"); ck(cudaMemcpy(dsu,su.data(),su.size(),cudaMemcpyHostToDevice),"c"); ck(cudaMemcpy(dsv,sv.data(),sv.size(),cudaMemcpyHostToDevice),"c");
  cudaMemset(dx,0,(size_t)r.n_in*4);
  // warmup
  cuda::exl3_gemv((const uint16_t*)dtr,dsu,dsv,r.kt,r.nt,r.words16,(const float*)dx,r.n_in,(float*)dy,r.n_out,1,dws,0);
  ck(cudaDeviceSynchronize(),"s");
  cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
  cudaEventRecord(a);
  for(int i=0;i<iters;i++)
    cuda::exl3_gemv((const uint16_t*)dtr,dsu,dsv,r.kt,r.nt,r.words16,(const float*)dx,r.n_in,(float*)dy,r.n_out,1,dws,0);
  cudaEventRecord(b); ck(cudaEventSynchronize(b),"s");
  float ms=0; cudaEventElapsedTime(&ms,a,b);
  double us=ms*1000.0/iters;
  double mac=(double)r.n_in*r.n_out;
  printf("%-22s in=%4d out=%6d K=%d  %.1f us  %.2f GFLOP/s  %.2f GB/s(weights~)\n",name,r.n_in,r.n_out,r.k2/2,us,2*mac/(us*1e3), (tr.size()+su.size()+sv.size())/(us*1e3));
  cudaFree(dtr);cudaFree(dsu);cudaFree(dsv);cudaFree(dx);cudaFree(dy);cudaFree(dws);
}
int main(int argc,char**argv){
  ModelWeights W; W.open(argv[1]);
  bench("layer0 qkv",W,W.layers[0].gdn.in_qkv,50);
  bench("layer0 z",W,W.layers[0].gdn.in_z,50);
  bench("layer0 out_proj",W,W.layers[0].gdn.out_proj,50);
  bench("layer3 q_proj",W,W.layers[3].qsa.q_proj,50);
  bench("layer3 k_proj",W,W.layers[3].qsa.k_proj,50);
  bench("layer3 o_proj",W,W.layers[3].qsa.o_proj,50);
  bench("layer3 index_qk",W,W.layers[3].qsa.index_qk,50);
  bench("layer0 shared gate",W,W.layers[0].moe.shared.gate,50);
  bench("layer0 shared down",W,W.layers[0].moe.shared.down,50);
  bench("expert0 gate",W,W.expert_exl3(0,0,"gate"),100);
  bench("expert0 up",W,W.expert_exl3(0,0,"up"),100);
  bench("expert0 down",W,W.expert_exl3(0,0,"down"),100);
  bench("lm_head",W,W.lm_head,10);
  return 0;
}
