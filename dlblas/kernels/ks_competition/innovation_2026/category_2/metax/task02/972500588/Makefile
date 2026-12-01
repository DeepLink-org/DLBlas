maca_cc := $(MACA_PATH)tools/cu-bridge/bin/cucc
PYTHON ?= python3
TORCH_ROOT ?= $(shell $(PYTHON) -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent)')
TORCH_INCLUDE = -I $(TORCH_ROOT)/include \
	-I $(TORCH_ROOT)/include/torch/csrc/api/include
MACA_INCLUDE = -I $(MACA_PATH)tools/cu-bridge/include -I $(MACA_PATH)include
TORCH_LIB = -L $(TORCH_ROOT)/lib -Wl,-rpath,$(TORCH_ROOT)/lib \
	-ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda
LIBS = -L $(MACA_PATH)lib -lmcblasLt -lmcblas -lmcruntime -lmxc-runtime64 -lcurand \
	-lmcToolsExt
# KS_SORT_THREADS=64 makes each top-k block exactly one wave64, so the block
# sort needs no __syncthreads. Measured 3.322x -> 3.550x. The stage capacities
# (128/256/384/512/640) are identical to the 128-thread path, so the gain is
# from the block size alone.
# KS_REGISTER_TOPK_WEIGHTS_FROM_ITEMS=1 is neutral at 128 threads but adds a
# further gain on top of the 64-thread baseline: 3.550x -> 3.664x (median of
# five runs; three candidates within 0.14% were tied, this is the simplest).
DEFAULT_OPT_FLAGS = -DKS_FUSE_WEIGHT_SCALE \
	-DKS_STRIPED_SCORE_LOAD_FROM_ITEMS=3 \
	-DKS_TRANSPOSE_QK_LAYOUT \
	-DKS_PREPARE_BLOCK=512 \
	-DKS_DIRECT_HEAD_MAJOR_Q \
	-DKS_SORT_THREADS=64 \
	-DKS_REGISTER_TOPK_WEIGHTS_FROM_ITEMS=1
CFLAGS = -D_MACACC_RTC__ -D__FAST_HALF_CVT__ -O3 -arch=sm_80 \
	-use-dim-intrinsic -mllvm -metaxgpu-new-streg-abi=true \
	--fast-bfloat16-math rz -DUSE_MACA $(DEFAULT_OPT_FLAGS) $(EXTRA_CFLAGS)

.PHONY: all clean
all: libks_indexer.so

libks_indexer.so: torch_extension.cu
	$(maca_cc) $(CFLAGS) -std=c++17 -shared -fPIC \
		-D_GLIBCXX_USE_CXX11_ABI=1 $(MACA_INCLUDE) $(TORCH_INCLUDE) $< \
		-o $@ $(TORCH_LIB) $(LIBS)

clean:
	$(RM) libks_indexer.so *.o *.asm *.s *.bc *.macai *.out *.pftrace \
		*.mcfb *.dat_dpc_0 *.json
