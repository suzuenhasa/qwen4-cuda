NVCC := /usr/local/cuda/bin/nvcc
CXX  := g++

ARCH := -arch=sm_75
CXXFLAGS := -O3 -std=c++17 -march=native -mavx2 -mfma -mf16c -Wall -Wextra -Iinclude -I/usr/local/cuda/include -pthread
NVCCFLAGS := -O3 -std=c++17 $(ARCH) -Iinclude --use_fast_math -Xcompiler "-Wall -Wextra -pthread"
LDFLAGS := -L/usr/local/cuda/lib64 -lcudart -lpthread

OBJS := build/gguf.o build/tokenizer.o build/cpu_moe_avx2.o build/expert_cache.o build/casd.o build/qwen4_model.o build/kernels.o build/dflash2.o build/main.o

all: qwen4-cuda

build:
	mkdir -p build

build/%.o: src/%.cpp include/*.h include/*.cuh | build
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/kernels.o: src/kernels.cu include/kernels.cuh include/ggml_quants.h | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/dflash2.o: src/dflash2.cu include/dflash2.h include/kernels.cuh include/ggml_quants.h include/gguf.h | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

qwen4-cuda: $(OBJS)
	$(CXX) $(OBJS) $(LDFLAGS) -o $@

unit_test: tests/unit_test.cu build/kernels.o build/cpu_moe_avx2.o build/casd.o build/expert_cache.o build/gguf.o | build
	$(NVCC) $(NVCCFLAGS) tests/unit_test.cu build/kernels.o build/cpu_moe_avx2.o build/casd.o build/expert_cache.o build/gguf.o -o build/unit_test $(LDFLAGS)

test: unit_test
	./build/unit_test

clean:
	rm -rf build qwen4-cuda

.PHONY: all test clean
