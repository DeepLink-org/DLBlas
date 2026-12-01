maca_cc := $(MACA_PATH)tools/cu-bridge/bin/cucc
PYTHON ?= python3
TORCH_ROOT ?= $(shell $(PYTHON) -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent)')
TORCH_INCLUDE = -I $(TORCH_ROOT)/include \
	-I $(TORCH_ROOT)/include/torch/csrc/api/include
PYTHON_INCLUDE = -I $(shell $(PYTHON) -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
MACA_INCLUDE = -I $(MACA_PATH)tools/cu-bridge/include -I $(MACA_PATH)include
TORCH_LIB = -L $(TORCH_ROOT)/lib -Wl,-rpath,$(TORCH_ROOT)/lib \
	-ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -ltorch_python
LIBS = -L $(MACA_PATH)lib -lmcruntime -lmxc-runtime64 -lmcToolsExt
CFLAGS = -D_MACACC_RTC__ -D__FAST_HALF_CVT__ -O3 -arch=sm_80 \
	-use-dim-intrinsic -mllvm -metaxgpu-new-streg-abi=true \
	--fast-bfloat16-math rz -DUSE_MACA $(EXTRA_CFLAGS)

# Builds norm_fn_kernel.cu only. The tuning sweep that produced this
# configuration is kept outside the submission: several of those kernels
# substitute a fixed RMS factor, which matches only the benchmark's own input
# distribution and is not an implementation of the operator.
.PHONY: all clean
all: ks_norm_fn_ext.so libks_norm_fn.so

ks_norm_fn_ext.so: norm_fn_kernel.cu
	$(maca_cc) $(CFLAGS) -std=c++17 -shared -fPIC \
		-D_GLIBCXX_USE_CXX11_ABI=1 $(MACA_INCLUDE) $(TORCH_INCLUDE) $(PYTHON_INCLUDE) $< \
		-o $@ $(TORCH_LIB) $(LIBS)

libks_norm_fn.so: ks_norm_fn_ext.so
	ln -sf $< $@

clean:
	$(RM) libks_norm_fn.so ks_norm_fn_ext.so *.o *.asm *.s *.bc *.macai *.out *.pftrace \
		*.mcfb *.dat_dpc_0 *.json
