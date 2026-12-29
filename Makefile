# xxq build. Requirements: g++ (C++20), CUDA toolkit (nvcc), liburing-dev.
#   make                    build build/xxq-engine and build/xxq-info
#   make CUDA_ARCH=89       target one GPU architecture (default: native)
#   make tests              also build the validation tests
#   make clean

XXQ_VERSION := $(shell cat VERSION)
CUDA_HOME ?= $(shell dirname "$$(dirname "$$(command -v nvcc 2>/dev/null || echo /opt/cuda/bin/nvcc)")")
NVCC      ?= $(CUDA_HOME)/bin/nvcc
CXX       ?= g++
B         ?= build
CUDA_ARCH ?= native

CXXFLAGS  ?= -O3 -std=c++20 -mavx2 -mfma -mf16c -Wall -Wextra -Wno-unused-parameter
NVCCFLAGS ?= -O3 -std=c++20 --expt-relaxed-constexpr -Xcompiler -Wall
ifeq ($(strip $(CUDA_ARCH)),native)
  ARCH_FLAGS := -arch=native
else
  ARCH_FLAGS := $(foreach a,$(CUDA_ARCH),-gencode arch=compute_$(a),code=sm_$(a))
  ifeq ($(strip $(CUDA_PTX)),1)
    ARCH_FLAGS += -gencode arch=compute_$(lastword $(CUDA_ARCH)),code=compute_$(lastword $(CUDA_ARCH))
  endif
endif
INC  := -Isrc -I$(CUDA_HOME)/include -DXXQ_VERSION_STR=\"$(XXQ_VERSION)\"
LD   := -L$(CUDA_HOME)/lib64 -lcudart_static -ldl -lrt -lpthread -luring \
        -Wl,-rpath,'$$ORIGIN/../lib' 

CORE_OBJS := $(B)/ggml_quant.o $(B)/gguf.o $(B)/gguf_model_source.o $(B)/engine_core.o $(B)/engine_experts.o $(B)/engine_dense.o $(B)/engine_decode.o $(B)/engine_prefill.o $(B)/engine_spec.o $(B)/engine_vision.o $(B)/kv_disk.o $(B)/expert_forecast.o $(B)/dflash2.o $(B)/dflash2_ops.o \
             $(B)/ops.o $(B)/prefill_ops.o \
             $(B)/qsa_indexer.o $(B)/exl3_gemv.o $(B)/ggml_gemv.o $(B)/ggml_prefill.o $(B)/exl3.o $(B)/ngram.o \
             $(B)/vision_ops.o $(B)/vision_preprocess.o

.PHONY: all tests clean
all: $(B)/xxq-engine $(B)/xxq-info

$(B):
	mkdir -p $(B)

$(B)/ggml_quant.o: src/ggml/ggml_quant.cpp src/ggml/ggml_quant.hpp | $(B)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(B)/gguf.o: src/ggml/gguf.cpp src/ggml/gguf.hpp | $(B)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(B)/gguf_model_source.o: src/loader/gguf_model_source.cpp src/loader/model_source.hpp src/ggml/gguf.hpp src/ggml/ggml_quant.hpp src/quant/fp16.hpp | $(B)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(B)/exl3.o: src/quant/exl3.cpp src/quant/exl3.hpp src/quant/fp16.hpp | $(B)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(B)/ngram.o: src/model/ngram.cpp src/model/ngram.hpp src/quant/exl3.hpp src/quant/fp16.hpp | $(B)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(B)/ggml_prefill.o: src/cuda/ggml_prefill.cu src/cuda/ggml_prefill.hpp src/cuda/ggml_codec_dev.cuh src/ggml/ggml_quant_tables.inc | $(B)
	$(NVCC) $(NVCCFLAGS) $(ARCH_FLAGS) $(INC) -c $< -o $@

$(B)/ggml_gemv.o: src/cuda/ggml_gemv.cu src/cuda/ggml_gemv.hpp src/cuda/ggml_codec_dev.cuh src/ggml/ggml_quant_tables.inc | $(B)
	$(NVCC) $(NVCCFLAGS) $(ARCH_FLAGS) $(INC) -c $< -o $@

$(B)/exl3_gemv.o: src/cuda/exl3_gemv.cu src/cuda/exl3_gemv.hpp src/quant/exl3.hpp | $(B)
	$(NVCC) $(NVCCFLAGS) $(ARCH_FLAGS) $(INC) -c $< -o $@

$(B)/ops.o: src/cuda/ops.cu src/cuda/ops.hpp | $(B)
	$(NVCC) $(NVCCFLAGS) $(ARCH_FLAGS) $(INC) -c $< -o $@

$(B)/prefill_ops.o: src/cuda/prefill_ops.cu src/cuda/prefill_ops.hpp | $(B)
	$(NVCC) $(NVCCFLAGS) $(ARCH_FLAGS) $(INC) -c $< -o $@

$(B)/qsa_indexer.o: src/cuda/qsa_indexer.cu src/cuda/qsa_indexer.hpp | $(B)
	$(NVCC) $(NVCCFLAGS) $(ARCH_FLAGS) $(INC) -c $< -o $@

$(B)/vision_preprocess.o: src/vision/preprocess.cpp src/vision/preprocess.hpp src/vision/stb_image.h | $(B)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(B)/vision_ops.o: src/cuda/vision_ops.cu src/cuda/vision_ops.hpp src/model/weights.hpp src/cuda/prefill_ops.hpp | $(B)
	$(NVCC) $(NVCCFLAGS) $(ARCH_FLAGS) $(INC) -c $< -o $@

$(B)/kv_disk.o: src/engine/kv_disk.cpp src/engine/kv_disk.hpp src/engine/engine_log.hpp | $(B)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(B)/expert_forecast.o: src/engine/expert_forecast.cpp src/engine/expert_forecast.hpp src/quant/fp16.hpp src/engine/engine_log.hpp | $(B)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(B)/dflash2_ops.o: src/cuda/dflash2_ops.cu src/cuda/dflash2_ops.hpp src/cuda/vision_ops.hpp | $(B)
	$(NVCC) $(NVCCFLAGS) $(ARCH_FLAGS) $(INC) -c $< -o $@

$(B)/dflash2.o: src/engine/dflash2.cpp src/engine/dflash2.hpp src/cuda/dflash2_ops.hpp src/util/json.hpp src/loader/safetensors.hpp src/engine/engine_log.hpp | $(B)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

ENGINE_HDRS := src/engine/gpu_model.hpp src/engine/options.hpp src/engine/engine_common.hpp src/engine/expert_forecast.hpp src/engine/dflash2.hpp src/engine/engine_log.hpp src/engine/warmup_tokens.hpp src/model/weights.hpp src/loader/model_source.hpp src/model/ngram.hpp src/cuda/ops.hpp src/cuda/exl3_gemv.hpp src/cuda/prefill_ops.hpp src/cuda/vision_ops.hpp src/vision/preprocess.hpp src/engine/kv_disk.hpp
$(B)/engine_core.o: src/engine/engine_core.cpp $(ENGINE_HDRS) | $(B)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@
$(B)/engine_experts.o: src/engine/engine_experts.cpp $(ENGINE_HDRS) | $(B)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@
$(B)/engine_dense.o: src/engine/engine_dense.cpp $(ENGINE_HDRS) | $(B)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@
$(B)/engine_decode.o: src/engine/engine_decode.cpp $(ENGINE_HDRS) | $(B)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@
$(B)/engine_prefill.o: src/engine/engine_prefill.cpp $(ENGINE_HDRS) | $(B)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@
$(B)/engine_spec.o: src/engine/engine_spec.cpp $(ENGINE_HDRS) | $(B)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@
$(B)/engine_vision.o: src/engine/engine_vision.cpp $(ENGINE_HDRS) | $(B)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(B)/cpu_reference.o: src/engine/cpu_reference.cpp src/engine/cpu_reference.hpp src/model/weights.hpp src/loader/model_source.hpp src/model/config.hpp src/model/ngram.hpp src/quant/exl3.hpp src/quant/fp16.hpp | $(B)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(B)/xxq-engine: tools/xxq_server.cpp $(CORE_OBJS) | $(B)
	$(CXX) $(CXXFLAGS) $(INC) $< $(CORE_OBJS) -o $@ $(LD)

$(B)/xxq-info: tools/xxq_info.cpp $(B)/gguf_model_source.o $(B)/ggml_quant.o $(B)/gguf.o | $(B)
	$(CXX) $(CXXFLAGS) $(INC) $< $(B)/gguf_model_source.o $(B)/ggml_quant.o $(B)/gguf.o -o $@

$(B)/xxq-test-gpu-ops: tools/xxq_test_gpu_ops.cpp $(B)/ops.o $(B)/cpu_reference.o $(B)/exl3.o $(B)/ngram.o $(B)/ggml_quant.o | $(B)
	$(CXX) $(CXXFLAGS) $(INC) $< $(B)/ops.o $(B)/cpu_reference.o $(B)/exl3.o $(B)/ngram.o $(B)/ggml_quant.o -o $@ -L$(CUDA_HOME)/lib64 -lcudart_static -ldl -lrt -lpthread

$(B)/xxq-test-gpu-parity: tools/xxq_test_gpu_parity.cpp $(CORE_OBJS) | $(B)
	$(CXX) $(CXXFLAGS) $(INC) $< $(CORE_OBJS) -o $@ $(LD)

$(B)/xxq-test-prefill: tools/xxq_test_prefill.cpp $(CORE_OBJS) | $(B)
	$(CXX) $(CXXFLAGS) $(INC) $< $(CORE_OBJS) -o $@ $(LD)

$(B)/xxq-test-mtp-spec: tools/xxq_test_mtp_spec.cpp $(CORE_OBJS) | $(B)
	$(CXX) $(CXXFLAGS) $(INC) $< $(CORE_OBJS) -o $@ $(LD)

$(B)/xxq-test-ggml: tools/xxq_test_ggml.cpp $(B)/ggml_quant.o $(B)/gguf.o | $(B)
	$(CXX) $(CXXFLAGS) $(INC) $< $(B)/ggml_quant.o $(B)/gguf.o -o $@

$(B)/xxq-test-ggml-gpu: tools/xxq_test_ggml_gpu.cpp $(B)/ggml_gemv.o $(B)/ggml_prefill.o $(B)/ggml_quant.o | $(B)
	$(CXX) $(CXXFLAGS) $(INC) $< $(B)/ggml_gemv.o $(B)/ggml_prefill.o $(B)/ggml_quant.o -o $@ -L$(CUDA_HOME)/lib64 -lcudart_static -ldl -lrt -lpthread

tests: $(B)/xxq-test-ggml $(B)/xxq-test-ggml-gpu $(B)/xxq-test-gpu-ops $(B)/xxq-test-gpu-parity $(B)/xxq-test-prefill $(B)/xxq-test-mtp-spec

clean:
	rm -rf $(B)
