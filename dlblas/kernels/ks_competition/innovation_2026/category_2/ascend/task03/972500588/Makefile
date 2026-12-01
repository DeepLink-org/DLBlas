CANN_ROOT ?= /usr/local/Ascend/cann-9.0.0
BISHENG := $(CANN_ROOT)/bin/bisheng
ARCH ?= dav-c220
CORE_COUNT ?= 32
EXTRA_ASC_FLAGS ?=
BUILD_DIR := build
KERNEL_OBJ := $(BUILD_DIR)/sinkhorn.asc.o
LIBRARY := $(BUILD_DIR)/libks_sinkhorn.so
BATCH_KERNEL_OBJ := $(BUILD_DIR)/sinkhorn_batch.asc.o
BATCH_LIBRARY := $(BUILD_DIR)/libks_sinkhorn_batch.so
BATCH32_KERNEL_OBJ := $(BUILD_DIR)/sinkhorn_batch32.asc.o
BATCH32_LIBRARY := $(BUILD_DIR)/libks_sinkhorn_batch32.so
BOUND_KERNEL_OBJ := $(BUILD_DIR)/sinkhorn_bound.asc.o
BOUND_LIBRARY := $(BUILD_DIR)/libks_sinkhorn_bound.so
TORCH_ROOT ?= /usr/local/python3.11.15/lib/python3.11/site-packages/torch
TORCH_NPU_ROOT ?= /usr/local/python3.11.15/lib/python3.11/site-packages/torch_npu
PYTHON_ROOT ?= /usr/local/python3.11.15
TORCH_LAUNCHER := $(BUILD_DIR)/_ks_sinkhorn_launcher.so
OFFSETS_KERNEL_OBJ := $(BUILD_DIR)/sinkhorn_offsets.asc.o
OFFSETS_LIBRARY := $(BUILD_DIR)/libks_sinkhorn_offsets.so
OFFSETS_LAUNCHER := $(BUILD_DIR)/_ks_sinkhorn_offsets_launcher.so

.PHONY: all clean batch-experiment bound-launch-experiment torch-launch-experiment

all: $(LIBRARY) $(TORCH_LAUNCHER)

batch-experiment: $(BATCH_LIBRARY) $(BATCH32_LIBRARY)

bound-launch-experiment: $(BOUND_LIBRARY)

torch-launch-experiment: $(TORCH_LAUNCHER)

offsets-experiment: $(OFFSETS_LAUNCHER)

$(BUILD_DIR):
	mkdir -p $@

$(KERNEL_OBJ): sinkhorn.asc | $(BUILD_DIR)
	$(BISHENG) -O3 -fPIC --asc-aicore-lang \
		--cce-aicore-arch=$(ARCH) -DCORE_COUNT=$(CORE_COUNT) \
		-DBATCH_VECTOR_OPS=1 $(EXTRA_ASC_FLAGS) -c $< -o $@

$(LIBRARY): $(KERNEL_OBJ)
	$(BISHENG) -shared -Wl,-soname,libks_sinkhorn.so -o $@ $<

$(BATCH_KERNEL_OBJ): sinkhorn.asc | $(BUILD_DIR)
	$(BISHENG) -O3 -fPIC --asc-aicore-lang \
		--cce-aicore-arch=$(ARCH) -DCORE_COUNT=$(CORE_COUNT) \
		-DBATCH_VECTOR_OPS=1 $(EXTRA_ASC_FLAGS) -c $< -o $@

$(BATCH_LIBRARY): $(BATCH_KERNEL_OBJ)
	$(BISHENG) -shared -Wl,-soname,libks_sinkhorn_batch.so -o $@ $<

$(BATCH32_KERNEL_OBJ): sinkhorn.asc | $(BUILD_DIR)
	$(BISHENG) -O3 -fPIC --asc-aicore-lang \
		--cce-aicore-arch=$(ARCH) -DCORE_COUNT=32 \
		-DBATCH_VECTOR_OPS=1 $(EXTRA_ASC_FLAGS) -c $< -o $@

$(BATCH32_LIBRARY): $(BATCH32_KERNEL_OBJ)
	$(BISHENG) -shared -Wl,-soname,libks_sinkhorn_batch32.so -o $@ $<

$(BOUND_KERNEL_OBJ): sinkhorn.asc | $(BUILD_DIR)
	$(BISHENG) -O3 -fPIC --asc-aicore-lang \
		--cce-aicore-arch=$(ARCH) -DCORE_COUNT=32 \
		-DBATCH_VECTOR_OPS=1 -DBOUND_LAUNCH_EXPERIMENT=1 \
		$(EXTRA_ASC_FLAGS) -c $< -o $@

$(BOUND_LIBRARY): $(BOUND_KERNEL_OBJ)
	$(BISHENG) -shared -Wl,-soname,libks_sinkhorn_bound.so -o $@ $<

$(TORCH_LAUNCHER): torch_launcher.cpp $(LIBRARY) | $(BUILD_DIR)
	$(CXX) -O3 -fPIC -shared -std=c++17 \
		-D_GLIBCXX_USE_CXX11_ABI=1 \
		-DTORCH_EXTENSION_NAME=_ks_sinkhorn_launcher \
		-I$(PYTHON_ROOT)/include/python3.11 \
		-I$(TORCH_ROOT)/include \
		-I$(TORCH_ROOT)/include/torch/csrc/api/include \
		-I$(TORCH_NPU_ROOT)/include \
		$< -L$(TORCH_ROOT)/lib -ltorch_python -ltorch -ltorch_cpu -lc10 \
		-L$(TORCH_NPU_ROOT)/lib -ltorch_npu \
		-L$(BUILD_DIR) -lks_sinkhorn \
		-Wl,-rpath,'$$ORIGIN' \
		-Wl,-rpath,$(TORCH_ROOT)/lib \
		-Wl,-rpath,$(TORCH_NPU_ROOT)/lib \
		-o $@

$(OFFSETS_KERNEL_OBJ): sinkhorn.asc | $(BUILD_DIR)
	$(BISHENG) -O3 -fPIC --asc-aicore-lang \
		--cce-aicore-arch=$(ARCH) -DCORE_COUNT=32 \
		-DBATCH_VECTOR_OPS=1 -DPRECOMPUTED_PACK_OFFSETS=1 \
		$(EXTRA_ASC_FLAGS) -c $< -o $@

$(OFFSETS_LIBRARY): $(OFFSETS_KERNEL_OBJ)
	$(BISHENG) -shared -Wl,-soname,libks_sinkhorn_offsets.so -o $@ $<

$(OFFSETS_LAUNCHER): torch_offsets_launcher.cpp $(OFFSETS_LIBRARY) | $(BUILD_DIR)
	$(CXX) -O3 -fPIC -shared -std=c++17 \
		-D_GLIBCXX_USE_CXX11_ABI=1 \
		-DTORCH_EXTENSION_NAME=_ks_sinkhorn_offsets_launcher \
		-I$(PYTHON_ROOT)/include/python3.11 \
		-I$(TORCH_ROOT)/include \
		-I$(TORCH_ROOT)/include/torch/csrc/api/include \
		-I$(TORCH_NPU_ROOT)/include \
		$< -L$(TORCH_ROOT)/lib -ltorch_python -ltorch -ltorch_cpu -lc10 \
		-L$(TORCH_NPU_ROOT)/lib -ltorch_npu \
		-L$(BUILD_DIR) -lks_sinkhorn_offsets \
		-Wl,-rpath,'$$ORIGIN' \
		-Wl,-rpath,$(TORCH_ROOT)/lib \
		-Wl,-rpath,$(TORCH_NPU_ROOT)/lib \
		-o $@

clean:
	rm -f $(KERNEL_OBJ) $(LIBRARY) $(BATCH_KERNEL_OBJ) $(BATCH_LIBRARY) \
		$(BATCH32_KERNEL_OBJ) $(BATCH32_LIBRARY) \
		$(BOUND_KERNEL_OBJ) $(BOUND_LIBRARY) $(TORCH_LAUNCHER) \
		$(OFFSETS_KERNEL_OBJ) $(OFFSETS_LIBRARY) $(OFFSETS_LAUNCHER)
