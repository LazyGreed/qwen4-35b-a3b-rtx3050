NVCC ?= /opt/cuda/bin/nvcc
ARCH ?= sm_86
CXXFLAGS ?= -O3 -std=c++17 -march=native -mavx2 -mfma -mf16c -mavxvnni -pthread

all: ampere_q4km

ampere_q4km: csrc/engine_iq.cu csrc/cpu_cold_moe.hpp csrc/engine_contracts.hpp csrc/kernels_iq_sm86.cuh csrc/kernels_iq_w4.cuh csrc/ggml_iq_common.cuh csrc/ggml_iq_tables.cuh csrc/model_format_iq.hpp
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) --use_fast_math -Xcompiler "$(CXXFLAGS)" -o $@ csrc/engine_iq.cu -lcublas -lpthread

clean:
	rm -f ampere_q4km blackwell_q4km
