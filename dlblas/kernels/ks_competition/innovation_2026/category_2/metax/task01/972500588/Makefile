
maca_cc=$(MACA_PATH)tools/cu-bridge/bin/cucc
.DEFAULT_GOAL := all
cpp=/usr/bin/g++
$(info ${maca_cc})
cuda_cc=/usr/local/cuda/bin/nvcc

include= -I $(MACA_PATH)tools/cu-bridge/include/ \
		-I ./inc/

cudaInclude= -I ./inc/

PYTHON ?= python3
TORCH_ROOT ?= $(shell $(PYTHON) -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent)')
TORCH_INCLUDE = -I $(TORCH_ROOT)/include \
	-I $(TORCH_ROOT)/include/torch/csrc/api/include
PYTHON_INCLUDE = -I $(shell $(PYTHON) -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
TORCH_LIB = -L $(TORCH_ROOT)/lib -Wl,-rpath,$(TORCH_ROOT)/lib \
	-ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -ltorch_python

LIBS=-lmcruntime -lmxc-runtime64 -lcurand -lmcToolsExt

CFLAG=-D_MACACC_RTC__ -D__FAST_HALF_CVT__ -O3 -arch=sm_80 -use-dim-intrinsic -mllvm -metaxgpu-new-streg-abi=true --fast-bfloat16-math rz -DUSE_MACA
CFLAG += $(EXTRA_CFLAGS)
CUDAFLAG=-arch=sm_80
objs=./src/tmp_test.cu

.PHONY: all clean
all: ks_engram_hash_ext.so libks_engram_hash.so

asm:$(objs)
	$(maca_cc) $(CFLAG) $(include) $^ -maca-device-only $(LIBS) -aop -S -o test.asm
test_maca:$(objs)
	$(maca_cc) $(CFLAG) $(include) $^ -o test_maca $(LIBS) --kernel-probe 0
test_cuda:$(objs)
	$(cuda_cc) $(CUDAFLAG) $(cudaInclude) $^ -o test_cuda
ks_engram_hash_ext.so: torch_extension.cu
	$(maca_cc) $(CFLAG) -std=c++17 -shared -fPIC \
		-D_GLIBCXX_USE_CXX11_ABI=1 $(include) $(TORCH_INCLUDE) $(PYTHON_INCLUDE) $< \
		-o $@ $(TORCH_LIB) $(LIBS)
libks_engram_hash.so: ks_engram_hash_ext.so
	ln -sf $< $@
clean:
	$(RM) *.o *.asm *.s *.bc *.macai *.out *.pftrace *.mcfb *.dat_dpc_0 *.json \
		test_maca test_cuda test libks_engram_hash.so ks_engram_hash_ext.so -r
