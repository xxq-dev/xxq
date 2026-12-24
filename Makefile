# xxq build (Makefile; CMakeLists to follow once cmake is available)
CUDA_HOME ?= /opt/cuda
NVCC      ?= $(CUDA_HOME)/bin/nvcc
CXX       ?= g++
CXXFLAGS  ?= -O3 -std=c++20 -mavx2 -mfma -mf16c -Wall -Wextra -Wno-unused-parameter
LDFLAGS   ?=
CUDAFLAGS ?= -O3 -arch=sm_89 -std=c++20 --expt-relaxed-constexpr -Xcompiler -Wall
CUDALDG   ?= -L$(CUDA_HOME)/lib64 -lcudart -lcublas
INC       ?= -Isrc -I$(CUDA_HOME)/include

B := build

.PHONY: all tools clean

all: tools

tools: $(B)/xxq-bench $(B)/xxq-bench-kernels $(B)/bench_gpu $(B)/bench_cpu $(B)/bench_io $(B)/xxq-pack $(B)/xxq-info $(B)/xxq-exl3-decode $(B)/xxq-test-exl3-gemv $(B)/xxq-cpu-ref $(B)/xxq-test-cpu-ref $(B)/xxq-test-gpu-parity $(B)/xxq-test-mtp-spec $(B)/xxq-test-vram-fit $(B)/xxq-test-prefill

$(B):
	mkdir -p $(B)

$(B)/exl3.o: src/quant/exl3.cpp src/quant/exl3.hpp src/quant/fp16.hpp | $(B)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(B)/ngram.o: src/model/ngram.cpp src/model/ngram.hpp src/quant/exl3.hpp src/quant/fp16.hpp | $(B)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(B)/cpu_reference.o: src/engine/cpu_reference.cpp src/engine/cpu_reference.hpp src/model/weights.hpp src/model/config.hpp src/model/ngram.hpp src/quant/exl3.hpp src/quant/fp16.hpp | $(B)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(B)/xxq-cpu-ref: tools/xxq_cpu_ref.cpp $(B)/cpu_reference.o $(B)/ngram.o $(B)/exl3.o | $(B)
	$(CXX) $(CXXFLAGS) $(INC) $< $(B)/cpu_reference.o $(B)/ngram.o $(B)/exl3.o -o $@ -pthread

$(B)/xxq-test-cpu-ref: tools/xxq_test_cpu_ref.cpp $(B)/cpu_reference.o $(B)/ngram.o $(B)/exl3.o | $(B)
	$(CXX) $(CXXFLAGS) $(INC) $< $(B)/cpu_reference.o $(B)/ngram.o $(B)/exl3.o -o $@ -pthread

$(B)/exl3_gemv.o: src/cuda/exl3_gemv.cu src/cuda/exl3_gemv.hpp src/quant/exl3.hpp src/quant/fp16.hpp | $(B)
	$(NVCC) $(CUDAFLAGS) $(INC) -Xcompiler -fPIC -c $< -o $@

$(B)/ops.o: src/cuda/ops.cu src/cuda/ops.hpp | $(B)
	$(NVCC) $(CUDAFLAGS) $(INC) -Xcompiler -fPIC -c $< -o $@

$(B)/prefill_ops.o: src/cuda/prefill_ops.cu src/cuda/prefill_ops.hpp | $(B)
	$(NVCC) $(CUDAFLAGS) $(INC) -Xcompiler -fPIC -c $< -o $@

$(B)/kv_disk.o: src/engine/kv_disk.cpp src/engine/kv_disk.hpp | $(B)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(B)/gpu_model.o: src/engine/gpu_model.cpp src/engine/gpu_model.hpp src/model/weights.hpp src/model/ngram.hpp src/cuda/ops.hpp src/cuda/exl3_gemv.hpp src/cuda/prefill_ops.hpp src/engine/kv_disk.hpp | $(B)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(B)/xxq-test-gpu-parity: tools/xxq_test_gpu_parity.cpp $(B)/gpu_model.o $(B)/kv_disk.o $(B)/ops.o $(B)/prefill_ops.o $(B)/exl3_gemv.o $(B)/exl3.o $(B)/ngram.o | $(B)
	$(CXX) $(CXXFLAGS) $(INC) $< $(B)/gpu_model.o $(B)/kv_disk.o $(B)/ops.o $(B)/prefill_ops.o $(B)/exl3_gemv.o $(B)/exl3.o $(B)/ngram.o -o $@ $(CUDALDG) -luring -lcudart -Wl,-rpath,$(CUDA_HOME)/lib64

$(B)/xxq-test-gpu-ops: tools/xxq_test_gpu_ops.cpp $(B)/ops.o $(B)/cpu_reference.o $(B)/exl3.o $(B)/ngram.o | $(B)
	$(CXX) $(CXXFLAGS) $(INC) $< $(B)/ops.o $(B)/cpu_reference.o $(B)/exl3.o $(B)/ngram.o -o $@ $(CUDALDG) -lcudart -Wl,-rpath,$(CUDA_HOME)/lib64 -pthread

$(B)/xxq: tools/xxq_server.cpp $(B)/gpu_model.o $(B)/kv_disk.o $(B)/ops.o $(B)/prefill_ops.o $(B)/exl3_gemv.o $(B)/exl3.o $(B)/ngram.o | $(B)
	$(CXX) $(CXXFLAGS) $(INC) $< $(B)/gpu_model.o $(B)/kv_disk.o $(B)/ops.o $(B)/prefill_ops.o $(B)/exl3_gemv.o $(B)/exl3.o $(B)/ngram.o -o $@ $(CUDALDG) -luring -lcudart -Wl,-rpath,$(CUDA_HOME)/lib64

$(B)/xxq-test-exl3-gemv: tools/xxq_test_exl3_gemv.cu $(B)/exl3_gemv.o $(B)/exl3.o src/model/weights.hpp src/model/config.hpp src/loader/xxq_model.hpp | $(B)
	$(NVCC) $(CUDAFLAGS) $(INC) $< $(B)/exl3_gemv.o $(B)/exl3.o -o $@ $(CUDALDG) -lcudart -lcublas

$(B)/xxq-bench-kernels: tools/xxq_bench_kernels.cu $(B)/exl3_gemv.o $(B)/exl3.o $(B)/ngram.o src/model/weights.hpp src/model/config.hpp src/loader/xxq_model.hpp | $(B)
	$(NVCC) $(CUDAFLAGS) $(INC) $< $(B)/exl3_gemv.o $(B)/exl3.o $(B)/ngram.o -o $@ $(CUDALDG) -lcudart -lcublas

$(B)/xxq-test-vram-fit: tools/xxq_test_vram_fit.cpp $(B)/gpu_model.o $(B)/kv_disk.o $(B)/ops.o $(B)/prefill_ops.o $(B)/exl3_gemv.o $(B)/exl3.o $(B)/ngram.o | $(B)
	$(CXX) $(CXXFLAGS) $(INC) $< $(B)/gpu_model.o $(B)/kv_disk.o $(B)/ops.o $(B)/prefill_ops.o $(B)/exl3_gemv.o $(B)/exl3.o $(B)/ngram.o -o $@ $(CUDALDG) -luring -lcudart -Wl,-rpath,$(CUDA_HOME)/lib64

$(B)/xxq-test-mtp-spec: tools/xxq_test_mtp_spec.cpp $(B)/gpu_model.o $(B)/kv_disk.o $(B)/ops.o $(B)/prefill_ops.o $(B)/exl3_gemv.o $(B)/exl3.o $(B)/ngram.o | $(B)
	$(CXX) $(CXXFLAGS) $(INC) $< $(B)/gpu_model.o $(B)/kv_disk.o $(B)/ops.o $(B)/prefill_ops.o $(B)/exl3_gemv.o $(B)/exl3.o $(B)/ngram.o -o $@ $(CUDALDG) -luring -lcudart -Wl,-rpath,$(CUDA_HOME)/lib64

$(B)/xxq-ctx-bench: tools/xxq_ctx_bench.cpp $(B)/gpu_model.o $(B)/kv_disk.o $(B)/ops.o $(B)/prefill_ops.o $(B)/exl3_gemv.o $(B)/exl3.o $(B)/ngram.o | $(B)
	$(CXX) $(CXXFLAGS) $(INC) $< $(B)/gpu_model.o $(B)/kv_disk.o $(B)/ops.o $(B)/prefill_ops.o $(B)/exl3_gemv.o $(B)/exl3.o $(B)/ngram.o -o $@ $(CUDALDG) -luring -lcudart -Wl,-rpath,$(CUDA_HOME)/lib64

$(B)/xxq-test-mtp-probe: tools/xxq_test_mtp_probe.cpp $(B)/gpu_model.o $(B)/kv_disk.o $(B)/ops.o $(B)/prefill_ops.o $(B)/exl3_gemv.o $(B)/exl3.o $(B)/ngram.o | $(B)
	$(CXX) $(CXXFLAGS) $(INC) $< $(B)/gpu_model.o $(B)/kv_disk.o $(B)/ops.o $(B)/prefill_ops.o $(B)/exl3_gemv.o $(B)/exl3.o $(B)/ngram.o -o $@ $(CUDALDG) -luring -lcudart -Wl,-rpath,$(CUDA_HOME)/lib64

$(B)/xxq-test-prefill: tools/xxq_test_prefill.cpp $(B)/gpu_model.o $(B)/kv_disk.o $(B)/ops.o $(B)/prefill_ops.o $(B)/exl3_gemv.o $(B)/exl3.o $(B)/ngram.o | $(B)
	$(CXX) $(CXXFLAGS) $(INC) $< $(B)/gpu_model.o $(B)/kv_disk.o $(B)/ops.o $(B)/prefill_ops.o $(B)/exl3_gemv.o $(B)/exl3.o $(B)/ngram.o -o $@ $(CUDALDG) -luring -lcudart -Wl,-rpath,$(CUDA_HOME)/lib64

$(B)/xxq-test-exl3-gemv-batched: tools/xxq_test_exl3_gemv_batched.cu $(B)/exl3_gemv.o $(B)/exl3.o | $(B)
	$(NVCC) $(CUDAFLAGS) $(INC) $< $(B)/exl3_gemv.o $(B)/exl3.o -o $@ $(CUDALDG) -lcudart

$(B)/xxq-test-gpu-qsa-perf: tools/xxq_test_gpu_qsa_perf.cpp $(B)/ops.o | $(B)
	$(NVCC) $(CUDAFLAGS) $(INC) $< $(B)/ops.o -o $@ $(CUDALDG) -lcudart

$(B)/bench_gpu: tools/bench_gpu.cu | $(B)
	$(NVCC) $(CUDAFLAGS) $< -o $@ $(CUDALDG) -lcuda

$(B)/bench_cpu: tools/bench_cpu.cpp | $(B)
	$(CXX) $(CXXFLAGS) $< -o $@ -pthread

$(B)/bench_io: tools/bench_io.cpp | $(B)
	$(CXX) $(CXXFLAGS) $< -o $@ -luring -pthread

$(B)/xxq-pack: tools/xxq_pack.cpp src/util/json.hpp src/loader/safetensors.hpp | $(B)
	$(CXX) $(CXXFLAGS) $(INC) $< -o $@ -lcrypto

$(B)/xxq-info: tools/xxq_info.cpp src/loader/xxq_model.hpp src/loader/safetensors.hpp src/util/json.hpp | $(B)
	$(CXX) $(CXXFLAGS) $(INC) $< -o $@

$(B)/xxq-exl3-decode: tools/xxq_exl3_decode.cpp src/quant/exl3.cpp src/quant/exl3.hpp src/quant/fp16.hpp src/loader/xxq_model.hpp | $(B)
	$(CXX) $(CXXFLAGS) $(INC) $< src/quant/exl3.cpp -o $@

clean:
	rm -rf $(B)

$(B)/xxq-bench: tools/xxq_bench.cpp $(B)/gpu_model.o $(B)/kv_disk.o $(B)/ops.o $(B)/prefill_ops.o $(B)/exl3_gemv.o $(B)/exl3.o $(B)/ngram.o | $(B)
	$(CXX) $(CXXFLAGS) $(INC) $< $(B)/gpu_model.o $(B)/kv_disk.o $(B)/ops.o $(B)/prefill_ops.o $(B)/exl3_gemv.o $(B)/exl3.o $(B)/ngram.o -o $@ $(CUDALDG) -luring -lcudart -Wl,-rpath,$(CUDA_HOME)/lib64
