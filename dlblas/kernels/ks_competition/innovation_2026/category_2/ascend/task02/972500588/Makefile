ASCEND_HOME_PATH ?= /usr/local/Ascend/cann-9.0.0
BISHENG := $(ASCEND_HOME_PATH)/bin/bisheng
ASC_LLD := $(ASCEND_HOME_PATH)/bin/ld.lld
CXX ?= g++
TORCH_ROOT ?= /usr/local/python3.11.15/lib/python3.11/site-packages/torch
TORCH_NPU_ROOT ?= /usr/local/python3.11.15/lib/python3.11/site-packages/torch_npu
PYTHON_ROOT ?= /usr/local/python3.11.15

BUILD_DIR := build
DEVICE_OBJ := $(BUILD_DIR)/index_score_token_mix.asc.o
FATBIN := $(BUILD_DIR)/ks_index_score_mix.o
TOPK_DEVICE_OBJ := $(BUILD_DIR)/index_topk.asc.o
TOPK_FATBIN := $(BUILD_DIR)/ks_index_topk.o
BF16_DEVICE_OBJ := $(BUILD_DIR)/index_score_token_mix_bf16.asc.o
BF16_FATBIN := $(BUILD_DIR)/ks_index_score_mix_bf16.o
SYNC_SCORE_DEVICE_OBJ := $(BUILD_DIR)/index_score_token_mix_sync.asc.o
SYNC_SCORE_FATBIN := $(BUILD_DIR)/ks_index_score_mix_sync.o
COPY_SCORE_DEVICE_OBJ := $(BUILD_DIR)/index_score_token_mix_copy.asc.o
COPY_SCORE_FATBIN := $(BUILD_DIR)/ks_index_score_mix_copy.o
TRANSPOSE_SCORE_DEVICE_OBJ := $(BUILD_DIR)/index_score_token_mix_transpose.asc.o
TRANSPOSE_SCORE_FATBIN := $(BUILD_DIR)/ks_index_score_mix_transpose.o
NM_SCORE_DEVICE_OBJ := $(BUILD_DIR)/index_score_nm_mix.asc.o
NM_SCORE_FATBIN := $(BUILD_DIR)/ks_index_score_nm_mix.o
FUSED_DEVICE_OBJ := $(BUILD_DIR)/index_fused_mix.asc.o
FUSED_FATBIN := $(BUILD_DIR)/ks_index_fused_mix.o
FUSED_RAW_WEIGHT_DEVICE_OBJ := $(BUILD_DIR)/index_fused_raw_weight.asc.o
FUSED_RAW_WEIGHT_FATBIN := $(BUILD_DIR)/ks_index_fused_raw_weight.o
FUSED_BRCB_DEVICE_OBJ := $(BUILD_DIR)/index_fused_brcb.asc.o
FUSED_BRCB_FATBIN := $(BUILD_DIR)/ks_index_fused_brcb.o
FUSED_DIRECT_DEVICE_OBJ := $(BUILD_DIR)/index_fused_direct.asc.o
FUSED_DIRECT_FATBIN := $(BUILD_DIR)/ks_index_fused_direct.o
FUSED_SKIP_INIT_DEVICE_OBJ := $(BUILD_DIR)/index_fused_skip_init.asc.o
FUSED_SKIP_INIT_FATBIN := $(BUILD_DIR)/ks_index_fused_skip_init.o
FUSED_DEFER_TOPK_DEVICE_OBJ := $(BUILD_DIR)/index_fused_defer_topk.asc.o
FUSED_DEFER_TOPK_FATBIN := $(BUILD_DIR)/ks_index_fused_defer_topk.o
FUSED_DEFER_TOPK_T4_DEVICE_OBJ := $(BUILD_DIR)/index_fused_defer_topk_t4.asc.o
FUSED_DEFER_TOPK_T4_FATBIN := $(BUILD_DIR)/ks_index_fused_defer_topk_t4.o
FUSED_DEFER_TOPK_API_DEVICE_OBJ := $(BUILD_DIR)/index_fused_defer_topk_api.asc.o
FUSED_DEFER_TOPK_API_FATBIN := $(BUILD_DIR)/ks_index_fused_defer_topk_api.o
FUSED_DEFER_FP32_DEVICE_OBJ := $(BUILD_DIR)/index_fused_defer_fp32.asc.o
FUSED_DEFER_FP32_FATBIN := $(BUILD_DIR)/ks_index_fused_defer_fp32.o
FUSED_DEFER_T32_DEVICE_OBJ := $(BUILD_DIR)/index_fused_defer_t32.asc.o
FUSED_DEFER_T32_FATBIN := $(BUILD_DIR)/ks_index_fused_defer_t32.o
FUSED_DEFER_T24_DEVICE_OBJ := $(BUILD_DIR)/index_fused_defer_t24.asc.o
FUSED_DEFER_T24_FATBIN := $(BUILD_DIR)/ks_index_fused_defer_t24.o
FUSED_DEFER_T12_DEVICE_OBJ := $(BUILD_DIR)/index_fused_defer_t12.asc.o
FUSED_DEFER_T12_FATBIN := $(BUILD_DIR)/ks_index_fused_defer_t12.o
FUSED_DEFER_T20_DEVICE_OBJ := $(BUILD_DIR)/index_fused_defer_t20.asc.o
FUSED_DEFER_T20_FATBIN := $(BUILD_DIR)/ks_index_fused_defer_t20.o
FUSED_DEFER_T28_DEVICE_OBJ := $(BUILD_DIR)/index_fused_defer_t28.asc.o
FUSED_DEFER_T28_FATBIN := $(BUILD_DIR)/ks_index_fused_defer_t28.o
FUSED_STAGE ?= 0
# SAFETY: FUSED_STAGE >= 4 deletes the MIX kernel's CrossCoreSetFlag/WaitFlag
# pairs. The AIC and AIV halves then never rendezvous, the kernel hangs, and the
# card is left in Health=Alarm requiring a platform-side instance rebuild
# (cost: 5 hours on 2026-08-22). Deletion probes may remove arithmetic and data
# movement, never synchronisation. Measure sync cost constructively instead.
ifeq ($(shell test $(FUSED_STAGE) -ge 4 && echo yes),yes)
$(error FUSED_STAGE=$(FUSED_STAGE) removes cross-core synchronisation and will wedge the NPU. Refusing to build.)
endif
FUSED_PIPELINE_DEPTH ?= 2
# Head reduction across the 16 heads. 0 = TransDataTo5HD transpose feeding a
# quarter-width WholeReduceSum; 1 = four full-width Add levels (16->8->4->2->1)
# straight down the contiguous score tile, no transpose needed.
# Measured on 910B4, warmup 20 / repeat 100, exact INT64 check both ways:
#   add_tree=0  1.678935 ms  mismatch 0
#   add_tree=1  0.953420 ms  mismatch 0   <- production
FUSED_ADD_TREE_REDUCE ?= 1
FUSED_AIC_PROBE ?= 0
FUSED_GROUP_FLAGS ?= 0
# Stage each m-tile's KV into L1 with one Nd2Nz instead of one per n-tile.
# Same bytes moved; b1 queue round trips 4016 -> 1304. Direction-alternating A/B,
# warmup 50 / repeat 300, three rounds, staged arm won every round:
#   off  1.0287  0.9514  1.0155   median 1.0155 ms
#   on   0.8783  0.9261  0.8407   median 0.8783 ms   <- production
# mismatch 0 in all six runs.
FUSED_KV_MTILE_L1 ?= 1
FUSED_ADD_TREE_LEVEL_MAJOR ?= 0
FUSED_BF16_WEIGHT_MUL ?= 0
FUSED_B2_GROUP ?= 1
FUSED_AIV_SCORE_PROBE ?= 0
FUSED_CAUSAL_TRIM ?= 0
FUSED_DEFER_BATCH_DEVICE_OBJ := $(BUILD_DIR)/index_fused_defer_batch_g$(FUSED_STAGE)_d$(FUSED_PIPELINE_DEPTH)_t$(FUSED_ADD_TREE_REDUCE)_p$(FUSED_AIC_PROBE)_f$(FUSED_GROUP_FLAGS)_k$(FUSED_KV_MTILE_L1)_m$(FUSED_ADD_TREE_LEVEL_MAJOR)_w$(FUSED_BF16_WEIGHT_MUL)_b$(FUSED_B2_GROUP)_s$(FUSED_AIV_SCORE_PROBE)_c$(FUSED_CAUSAL_TRIM).asc.o
FUSED_DEFER_BATCH_FATBIN := $(BUILD_DIR)/ks_index_fused_defer_batch_g$(FUSED_STAGE)_d$(FUSED_PIPELINE_DEPTH)_t$(FUSED_ADD_TREE_REDUCE)_p$(FUSED_AIC_PROBE)_f$(FUSED_GROUP_FLAGS)_k$(FUSED_KV_MTILE_L1)_m$(FUSED_ADD_TREE_LEVEL_MAJOR)_w$(FUSED_BF16_WEIGHT_MUL)_b$(FUSED_B2_GROUP)_s$(FUSED_AIV_SCORE_PROBE)_c$(FUSED_CAUSAL_TRIM).o
FUSED_DEFER_SOURCE_CACHE_DEVICE_OBJ := $(BUILD_DIR)/index_fused_defer_source_cache.asc.o
FUSED_DEFER_SOURCE_CACHE_FATBIN := $(BUILD_DIR)/ks_index_fused_defer_source_cache.o
FUSED_DEFER_MULTIWAY_DEVICE_OBJ := $(BUILD_DIR)/index_fused_defer_multiway.asc.o
FUSED_DEFER_MULTIWAY_FATBIN := $(BUILD_DIR)/ks_index_fused_defer_multiway.o
FUSED_DEFER_BATCH_SORT_DEVICE_OBJ := $(BUILD_DIR)/index_fused_defer_batch_sort.asc.o
FUSED_DEFER_BATCH_SORT_FATBIN := $(BUILD_DIR)/ks_index_fused_defer_batch_sort.o
FUSED_DEFER_WEIGHT_CACHE_DEVICE_OBJ := $(BUILD_DIR)/index_fused_defer_weight_cache.asc.o
FUSED_DEFER_WEIGHT_CACHE_FATBIN := $(BUILD_DIR)/ks_index_fused_defer_weight_cache.o
FUSED_DEFER_FP16_SORT_DEVICE_OBJ := $(BUILD_DIR)/index_fused_defer_fp16_sort.asc.o
FUSED_DEFER_FP16_SORT_FATBIN := $(BUILD_DIR)/ks_index_fused_defer_fp16_sort.o
FUSED_DEFER_FP16_SORT_EAGER_DEVICE_OBJ := $(BUILD_DIR)/index_fused_defer_fp16_sort_eager.asc.o
FUSED_DEFER_FP16_SORT_EAGER_FATBIN := $(BUILD_DIR)/ks_index_fused_defer_fp16_sort_eager.o
FUSED_DEFER_SINGLE_SORT32_DEVICE_OBJ := $(BUILD_DIR)/index_fused_defer_single_sort32.asc.o
FUSED_DEFER_SINGLE_SORT32_FATBIN := $(BUILD_DIR)/ks_index_fused_defer_single_sort32.o
FUSED_DEFER_EARLY_MULTIWAY_DEVICE_OBJ := $(BUILD_DIR)/index_fused_defer_early_multiway.asc.o
FUSED_DEFER_EARLY_MULTIWAY_FATBIN := $(BUILD_DIR)/ks_index_fused_defer_early_multiway.o
FUSED_DEFER_DIRECT_MULTIWAY_DEVICE_OBJ := $(BUILD_DIR)/index_fused_defer_direct_multiway.asc.o
FUSED_DEFER_DIRECT_MULTIWAY_FATBIN := $(BUILD_DIR)/ks_index_fused_defer_direct_multiway.o
FUSED_DEFER_TAIL_PAD_DEVICE_OBJ := $(BUILD_DIR)/index_fused_defer_tail_pad.asc.o
FUSED_DEFER_TAIL_PAD_FATBIN := $(BUILD_DIR)/ks_index_fused_defer_tail_pad.o
FUSED_ROPE_DEVICE_OBJ := $(BUILD_DIR)/index_fused_rope.asc.o
FUSED_ROPE_FATBIN := $(BUILD_DIR)/ks_index_fused_rope.o
FUSED_ROPE_NOOP_DEVICE_OBJ := $(BUILD_DIR)/index_fused_rope_noop.asc.o
FUSED_ROPE_NOOP_FATBIN := $(BUILD_DIR)/ks_index_fused_rope_noop.o
BRCB_T8_SCORE_DEVICE_OBJ := $(BUILD_DIR)/index_score_token_mix_transpose_brcb_t8.asc.o
BRCB_T8_SCORE_FATBIN := $(BUILD_DIR)/ks_index_score_mix_transpose_brcb_t8.o
BF16_TOPK_DEVICE_OBJ := $(BUILD_DIR)/index_topk_bf16.asc.o
BF16_TOPK_FATBIN := $(BUILD_DIR)/ks_index_topk_bf16.o
SPARSE_TOPK_DEVICE_OBJ := $(BUILD_DIR)/index_topk_sparse.asc.o
SPARSE_TOPK_FATBIN := $(BUILD_DIR)/ks_index_topk_sparse.o
DYNAMIC_TOPK_DEVICE_OBJ := $(BUILD_DIR)/index_topk_sparse_dynamic.asc.o
DYNAMIC_TOPK_FATBIN := $(BUILD_DIR)/ks_index_topk_sparse_dynamic.o
DYNAMIC_TOPK_T40_DEVICE_OBJ := $(BUILD_DIR)/index_topk_sparse_dynamic_t40.asc.o
DYNAMIC_TOPK_T40_FATBIN := $(BUILD_DIR)/ks_index_topk_sparse_dynamic_t40.o
ROTARY_DEVICE_OBJ := $(BUILD_DIR)/index_rotary.asc.o
ROTARY_FATBIN := $(BUILD_DIR)/ks_index_rotary.o
QPROJ_M_TILE ?= 80
QPROJ_N_TILE ?= 64
QPROJ_N_STORE ?= 256
QR_M_TILE ?= 80
QR_N_TILE ?= 64
QR_N_STORE ?= 256
QR_DEPTH ?= 2
QPROJ_ROPE_DEVICE_OBJ := $(BUILD_DIR)/index_qproj_rope_m$(QR_M_TILE)_n$(QR_N_TILE)_s$(QR_N_STORE)_d$(QR_DEPTH).asc.o
QPROJ_ROPE_FATBIN := $(BUILD_DIR)/ks_index_qproj_rope_m$(QR_M_TILE)_n$(QR_N_TILE)_s$(QR_N_STORE)_d$(QR_DEPTH).o
QPROJ_DEVICE_OBJ := $(BUILD_DIR)/index_qproj_m$(QPROJ_M_TILE)_n$(QPROJ_N_TILE)_s$(QPROJ_N_STORE).asc.o
QPROJ_FATBIN := $(BUILD_DIR)/ks_index_qproj_m$(QPROJ_M_TILE)_n$(QPROJ_N_TILE)_s$(QPROJ_N_STORE).o
WPROJ_M_TILE ?= 80
WPROJ_K_TILE ?= 128
WPROJ_DEVICE_OBJ := $(BUILD_DIR)/index_wproj_m$(WPROJ_M_TILE)_k$(WPROJ_K_TILE).asc.o
WPROJ_FATBIN := $(BUILD_DIR)/ks_index_wproj_m$(WPROJ_M_TILE)_k$(WPROJ_K_TILE).o
ROTARY_TOKENS_PER_TILE ?= 10
ROTARY_STAGE ?= 0
ROTARY_WIDE_MUL ?= 0
ROTARY_FMA ?= 0
ROTARY_BATCH_DEVICE_OBJ := $(BUILD_DIR)/index_rotary_batch_t$(ROTARY_TOKENS_PER_TILE)_s$(ROTARY_STAGE)_x$(ROTARY_WIDE_MUL)_f$(ROTARY_FMA).asc.o
ROTARY_BATCH_FATBIN := $(BUILD_DIR)/ks_index_rotary_batch_t$(ROTARY_TOKENS_PER_TILE)_s$(ROTARY_STAGE)_x$(ROTARY_WIDE_MUL)_f$(ROTARY_FMA).o
LAUNCHER := $(BUILD_DIR)/libks_indexer_launcher.so
TORCH_LAUNCHER := $(BUILD_DIR)/_ks_indexer_launcher.so

ASC_FLAGS := \
	--aicore-only \
	--asc-aicore-lang \
	--cce-aicore-arch=dav-c220 \
	-O3 \
	-fPIC \
	$(EXTRA_ASC_FLAGS)

.PHONY: all clean check experiments torch-launch-experiment fp16-sort-experiment fp16-sort-eager-experiment single-sort32-experiment early-multiway-experiment direct-multiway-experiment tail-pad-experiment

all: $(FUSED_DEFER_BATCH_FATBIN) $(ROTARY_BATCH_FATBIN) $(WPROJ_FATBIN) $(QPROJ_FATBIN) $(LAUNCHER) check
	cp $(ROTARY_BATCH_FATBIN) $(BUILD_DIR)/ks_index_rotary_batch.o
	cp $(WPROJ_FATBIN) $(BUILD_DIR)/ks_index_wproj.o
	cp $(QPROJ_FATBIN) $(BUILD_DIR)/ks_index_qproj.o
	cp $(FUSED_DEFER_BATCH_FATBIN) $(BUILD_DIR)/ks_index_fused_defer_batch.o

torch-launch-experiment: $(TORCH_LAUNCHER)

fp16-sort-experiment: $(FUSED_DEFER_FP16_SORT_FATBIN)

fp16-sort-eager-experiment: $(FUSED_DEFER_FP16_SORT_EAGER_FATBIN)

single-sort32-experiment: $(FUSED_DEFER_SINGLE_SORT32_FATBIN)

early-multiway-experiment: $(FUSED_DEFER_EARLY_MULTIWAY_FATBIN)

direct-multiway-experiment: $(FUSED_DEFER_DIRECT_MULTIWAY_FATBIN)

tail-pad-experiment: $(FUSED_DEFER_TAIL_PAD_FATBIN)

source-cache-experiment: $(FUSED_DEFER_SOURCE_CACHE_FATBIN)

multiway-merge-experiment: $(FUSED_DEFER_MULTIWAY_FATBIN)

batch-row-sort-experiment: $(FUSED_DEFER_BATCH_SORT_FATBIN)

weight-cache-experiment: $(FUSED_DEFER_WEIGHT_CACHE_FATBIN)


experiments: $(ROTARY_FATBIN) $(ROTARY_BATCH_FATBIN) $(BF16_FATBIN) $(SYNC_SCORE_FATBIN) $(COPY_SCORE_FATBIN) $(TRANSPOSE_SCORE_FATBIN) $(NM_SCORE_FATBIN) $(FUSED_FATBIN) $(FUSED_RAW_WEIGHT_FATBIN) $(FUSED_BRCB_FATBIN) $(FUSED_DIRECT_FATBIN) $(FUSED_SKIP_INIT_FATBIN) $(FUSED_DEFER_TOPK_FATBIN) $(BRCB_T8_SCORE_FATBIN) $(BF16_TOPK_FATBIN) $(DYNAMIC_TOPK_FATBIN) $(DYNAMIC_TOPK_T40_FATBIN)

$(BUILD_DIR):
	mkdir -p $@

$(DEVICE_OBJ): index_score_token_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -c $< -o $@

$(FATBIN): $(DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(TOPK_DEVICE_OBJ): index_topk.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -c $< -o $@

$(TOPK_FATBIN): $(TOPK_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(BF16_DEVICE_OBJ): index_score_token_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DSCORE_OUTPUT_BF16=1 -c $< -o $@

$(BF16_FATBIN): $(BF16_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(SYNC_SCORE_DEVICE_OBJ): index_score_token_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DVECTOR_SYNC_ONLY=1 -c $< -o $@

$(SYNC_SCORE_FATBIN): $(SYNC_SCORE_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(COPY_SCORE_DEVICE_OBJ): index_score_token_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DVECTOR_COPY_ONLY=1 -c $< -o $@

$(COPY_SCORE_FATBIN): $(COPY_SCORE_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(TRANSPOSE_SCORE_DEVICE_OBJ): index_score_token_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DVECTOR_TRANSPOSE_REDUCE=1 -c $< -o $@

$(TRANSPOSE_SCORE_FATBIN): $(TRANSPOSE_SCORE_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(NM_SCORE_DEVICE_OBJ): index_score_nm_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -c $< -o $@

$(NM_SCORE_FATBIN): $(NM_SCORE_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_DEVICE_OBJ): index_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -c $< -o $@

$(FUSED_FATBIN): $(FUSED_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_RAW_WEIGHT_DEVICE_OBJ): index_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DAPPLY_WEIGHT_SCALE=1 -c $< -o $@

$(FUSED_RAW_WEIGHT_FATBIN): $(FUSED_RAW_WEIGHT_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_BRCB_DEVICE_OBJ): index_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DFUSED_BRCB_WEIGHTS=1 \
		-DFUSED_CHUNK_TOKENS=8 -c $< -o $@

$(FUSED_BRCB_FATBIN): $(FUSED_BRCB_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_DIRECT_DEVICE_OBJ): index_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DFUSED_BRCB_WEIGHTS=1 \
		-DFUSED_CHUNK_TOKENS=8 -DFUSED_DIRECT_FIRST_TILE=1 -c $< -o $@

$(FUSED_DIRECT_FATBIN): $(FUSED_DIRECT_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_SKIP_INIT_DEVICE_OBJ): index_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DFUSED_BRCB_WEIGHTS=1 \
		-DFUSED_CHUNK_TOKENS=8 -DFUSED_DIRECT_FIRST_TILE=1 \
		-DFUSED_SKIP_FULL_INIT=1 -c $< -o $@

$(FUSED_SKIP_INIT_FATBIN): $(FUSED_SKIP_INIT_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_DEFER_TOPK_DEVICE_OBJ): index_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DFUSED_BRCB_WEIGHTS=1 \
		-DFUSED_CHUNK_TOKENS=8 -DFUSED_DEFER_TOPK=1 -c $< -o $@

$(FUSED_DEFER_TOPK_FATBIN): $(FUSED_DEFER_TOPK_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_DEFER_TOPK_T4_DEVICE_OBJ): index_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DFUSED_BRCB_WEIGHTS=1 \
		-DFUSED_CHUNK_TOKENS=4 -DFUSED_DEFER_TOPK=1 -c $< -o $@

$(FUSED_DEFER_TOPK_T4_FATBIN): $(FUSED_DEFER_TOPK_T4_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_DEFER_TOPK_API_DEVICE_OBJ): index_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DFUSED_BRCB_WEIGHTS=1 \
		-DFUSED_CHUNK_TOKENS=8 -DFUSED_DEFER_TOPK=1 \
		-DFUSED_DEFER_TOPK_API=1 -c $< -o $@

$(FUSED_DEFER_TOPK_API_FATBIN): $(FUSED_DEFER_TOPK_API_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_DEFER_FP32_DEVICE_OBJ): index_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DFUSED_BRCB_WEIGHTS=1 \
		-DFUSED_CHUNK_TOKENS=8 -DFUSED_DEFER_TOPK=1 \
		-DFUSED_DEFER_FP32=1 -c $< -o $@

$(FUSED_DEFER_FP32_FATBIN): $(FUSED_DEFER_FP32_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_DEFER_T32_DEVICE_OBJ): index_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DFUSED_BRCB_WEIGHTS=1 \
		-DFUSED_CHUNK_TOKENS=8 -DFUSED_DEFER_TOPK=1 \
		-DFUSED_TOKEN_TILE=32 -DFUSED_SPLIT_M=1 -c $< -o $@

$(FUSED_DEFER_T32_FATBIN): $(FUSED_DEFER_T32_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_DEFER_T24_DEVICE_OBJ): index_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DFUSED_BRCB_WEIGHTS=1 \
		-DFUSED_CHUNK_TOKENS=8 -DFUSED_DEFER_TOPK=1 \
		-DFUSED_TOKEN_TILE=24 -DFUSED_SPLIT_M=1 -c $< -o $@

$(FUSED_DEFER_T24_FATBIN): $(FUSED_DEFER_T24_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_DEFER_T12_DEVICE_OBJ): index_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DFUSED_BRCB_WEIGHTS=1 \
		-DFUSED_CHUNK_TOKENS=8 -DFUSED_DEFER_TOPK=1 \
		-DFUSED_TOKEN_TILE=12 -c $< -o $@

$(FUSED_DEFER_T12_FATBIN): $(FUSED_DEFER_T12_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_DEFER_T20_DEVICE_OBJ): index_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DFUSED_BRCB_WEIGHTS=1 \
		-DFUSED_CHUNK_TOKENS=8 -DFUSED_DEFER_TOPK=1 \
		-DFUSED_TOKEN_TILE=20 -DFUSED_SPLIT_M=1 -c $< -o $@

$(FUSED_DEFER_T20_FATBIN): $(FUSED_DEFER_T20_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_DEFER_T28_DEVICE_OBJ): index_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DFUSED_BRCB_WEIGHTS=1 \
		-DFUSED_CHUNK_TOKENS=8 -DFUSED_DEFER_TOPK=1 \
		-DFUSED_TOKEN_TILE=28 -DFUSED_SPLIT_M=1 -c $< -o $@

$(FUSED_DEFER_T28_FATBIN): $(FUSED_DEFER_T28_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_DEFER_BATCH_DEVICE_OBJ): index_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DFUSED_STAGE=$(FUSED_STAGE) -DFUSED_PIPELINE_DEPTH=$(FUSED_PIPELINE_DEPTH) -DFUSED_ADD_TREE_REDUCE=$(FUSED_ADD_TREE_REDUCE) -DFUSED_AIC_PROBE=$(FUSED_AIC_PROBE) -DFUSED_GROUP_FLAGS=$(FUSED_GROUP_FLAGS) -DFUSED_KV_MTILE_L1=$(FUSED_KV_MTILE_L1) -DFUSED_ADD_TREE_LEVEL_MAJOR=$(FUSED_ADD_TREE_LEVEL_MAJOR) -DFUSED_BF16_WEIGHT_MUL=$(FUSED_BF16_WEIGHT_MUL) -DFUSED_B2_GROUP=$(FUSED_B2_GROUP) -DFUSED_AIV_SCORE_PROBE=$(FUSED_AIV_SCORE_PROBE) -DFUSED_CAUSAL_TRIM=$(FUSED_CAUSAL_TRIM) -DFUSED_BRCB_WEIGHTS=1 \
		-DFUSED_CHUNK_TOKENS=8 -DFUSED_DEFER_TOPK=1 \
		-DFUSED_BATCH_REDUCE=1 -DFUSED_CACHE_SOURCE_INDICES=1 \
		-DFUSED_MULTIWAY_GROUP_MERGE=1 \
		-DFUSED_CACHE_EXPANDED_WEIGHTS=1 -c $< -o $@

$(FUSED_DEFER_BATCH_FATBIN): $(FUSED_DEFER_BATCH_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_DEFER_SOURCE_CACHE_DEVICE_OBJ): index_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DFUSED_BRCB_WEIGHTS=1 \
		-DFUSED_CHUNK_TOKENS=8 -DFUSED_DEFER_TOPK=1 \
		-DFUSED_BATCH_REDUCE=1 -DFUSED_CACHE_SOURCE_INDICES=1 -c $< -o $@

$(FUSED_DEFER_SOURCE_CACHE_FATBIN): $(FUSED_DEFER_SOURCE_CACHE_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_DEFER_MULTIWAY_DEVICE_OBJ): index_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DFUSED_BRCB_WEIGHTS=1 \
		-DFUSED_CHUNK_TOKENS=8 -DFUSED_DEFER_TOPK=1 \
		-DFUSED_BATCH_REDUCE=1 -DFUSED_CACHE_SOURCE_INDICES=1 \
		-DFUSED_MULTIWAY_GROUP_MERGE=1 -c $< -o $@

$(FUSED_DEFER_MULTIWAY_FATBIN): $(FUSED_DEFER_MULTIWAY_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_DEFER_BATCH_SORT_DEVICE_OBJ): index_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DFUSED_BRCB_WEIGHTS=1 \
		-DFUSED_CHUNK_TOKENS=8 -DFUSED_DEFER_TOPK=1 \
		-DFUSED_BATCH_REDUCE=1 -DFUSED_CACHE_SOURCE_INDICES=1 \
		-DFUSED_MULTIWAY_GROUP_MERGE=1 -DFUSED_BATCH_ROW_SORT=1 \
		-c $< -o $@

$(FUSED_DEFER_BATCH_SORT_FATBIN): $(FUSED_DEFER_BATCH_SORT_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_DEFER_WEIGHT_CACHE_DEVICE_OBJ): index_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DFUSED_BRCB_WEIGHTS=1 \
		-DFUSED_CHUNK_TOKENS=8 -DFUSED_DEFER_TOPK=1 \
		-DFUSED_BATCH_REDUCE=1 -DFUSED_CACHE_SOURCE_INDICES=1 \
		-DFUSED_MULTIWAY_GROUP_MERGE=1 \
		-DFUSED_CACHE_EXPANDED_WEIGHTS=1 -c $< -o $@

$(FUSED_DEFER_WEIGHT_CACHE_FATBIN): $(FUSED_DEFER_WEIGHT_CACHE_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_DEFER_FP16_SORT_DEVICE_OBJ): index_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DFUSED_BRCB_WEIGHTS=1 \
		-DFUSED_CHUNK_TOKENS=8 -DFUSED_DEFER_TOPK=1 \
		-DFUSED_BATCH_REDUCE=1 -DFUSED_CACHE_SOURCE_INDICES=1 \
		-DFUSED_MULTIWAY_GROUP_MERGE=1 \
		-DFUSED_CACHE_EXPANDED_WEIGHTS=1 -DFUSED_FP16_SORT=1 \
		-c $< -o $@

$(FUSED_DEFER_FP16_SORT_FATBIN): $(FUSED_DEFER_FP16_SORT_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_DEFER_FP16_SORT_EAGER_DEVICE_OBJ): index_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DFUSED_BRCB_WEIGHTS=1 \
		-DFUSED_CHUNK_TOKENS=8 -DFUSED_DEFER_TOPK=1 \
		-DFUSED_BATCH_REDUCE=1 -DFUSED_CACHE_SOURCE_INDICES=1 \
		-DFUSED_MULTIWAY_GROUP_MERGE=1 \
		-DFUSED_CACHE_EXPANDED_WEIGHTS=1 -DFUSED_FP16_SORT=1 \
		-DFUSED_FP16_SORT_EAGER=1 -c $< -o $@

$(FUSED_DEFER_FP16_SORT_EAGER_FATBIN): $(FUSED_DEFER_FP16_SORT_EAGER_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_DEFER_SINGLE_SORT32_DEVICE_OBJ): index_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DFUSED_BRCB_WEIGHTS=1 \
		-DFUSED_CHUNK_TOKENS=8 -DFUSED_DEFER_TOPK=1 \
		-DFUSED_BATCH_REDUCE=1 -DFUSED_CACHE_SOURCE_INDICES=1 \
		-DFUSED_MULTIWAY_GROUP_MERGE=1 \
		-DFUSED_CACHE_EXPANDED_WEIGHTS=1 -DFUSED_SINGLE_SORT32=1 \
		-c $< -o $@

$(FUSED_DEFER_SINGLE_SORT32_FATBIN): $(FUSED_DEFER_SINGLE_SORT32_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_DEFER_EARLY_MULTIWAY_DEVICE_OBJ): index_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DFUSED_BRCB_WEIGHTS=1 \
		-DFUSED_CHUNK_TOKENS=8 -DFUSED_DEFER_TOPK=1 \
		-DFUSED_BATCH_REDUCE=1 -DFUSED_CACHE_SOURCE_INDICES=1 \
		-DFUSED_MULTIWAY_GROUP_MERGE=1 \
		-DFUSED_CACHE_EXPANDED_WEIGHTS=1 \
		-DFUSED_EARLY_MULTIWAY_MERGE=1 -c $< -o $@

$(FUSED_DEFER_EARLY_MULTIWAY_FATBIN): $(FUSED_DEFER_EARLY_MULTIWAY_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_DEFER_DIRECT_MULTIWAY_DEVICE_OBJ): index_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DFUSED_BRCB_WEIGHTS=1 \
		-DFUSED_CHUNK_TOKENS=8 -DFUSED_DEFER_TOPK=1 \
		-DFUSED_BATCH_REDUCE=1 -DFUSED_CACHE_SOURCE_INDICES=1 \
		-DFUSED_MULTIWAY_GROUP_MERGE=1 \
		-DFUSED_CACHE_EXPANDED_WEIGHTS=1 \
		-DFUSED_DIRECT_MULTIWAY_ACCUM=1 -c $< -o $@

$(FUSED_DEFER_DIRECT_MULTIWAY_FATBIN): $(FUSED_DEFER_DIRECT_MULTIWAY_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_DEFER_TAIL_PAD_DEVICE_OBJ): index_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DFUSED_BRCB_WEIGHTS=1 \
		-DFUSED_CHUNK_TOKENS=8 -DFUSED_DEFER_TOPK=1 \
		-DFUSED_BATCH_REDUCE=1 -DFUSED_CACHE_SOURCE_INDICES=1 \
		-DFUSED_MULTIWAY_GROUP_MERGE=1 \
		-DFUSED_CACHE_EXPANDED_WEIGHTS=1 -DFUSED_TAIL_PAD_ONLY=1 \
		-c $< -o $@

$(FUSED_DEFER_TAIL_PAD_FATBIN): $(FUSED_DEFER_TAIL_PAD_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_ROPE_DEVICE_OBJ): index_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DFUSED_BRCB_WEIGHTS=1 \
		-DFUSED_CHUNK_TOKENS=8 -DFUSED_DEFER_TOPK=1 \
		-DFUSED_BATCH_REDUCE=1 -DFUSED_ROPE=1 -c $< -o $@

$(FUSED_ROPE_FATBIN): $(FUSED_ROPE_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_ROPE_NOOP_DEVICE_OBJ): index_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DFUSED_BRCB_WEIGHTS=1 \
		-DFUSED_CHUNK_TOKENS=8 -DFUSED_DEFER_TOPK=1 \
		-DFUSED_BATCH_REDUCE=1 -DFUSED_ROPE=1 \
		-DFUSED_ROPE_NOOP=1 -c $< -o $@

$(FUSED_ROPE_NOOP_FATBIN): $(FUSED_ROPE_NOOP_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(BRCB_T8_SCORE_DEVICE_OBJ): index_score_token_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DVECTOR_TRANSPOSE_REDUCE=1 \
		-DVECTOR_BRCB_WEIGHTS=1 -DSCORE_CHUNK_TOKENS=8 -c $< -o $@

$(BRCB_T8_SCORE_FATBIN): $(BRCB_T8_SCORE_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(BF16_TOPK_DEVICE_OBJ): index_topk.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DSCORE_INPUT_BF16=1 -c $< -o $@

$(BF16_TOPK_FATBIN): $(BF16_TOPK_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(SPARSE_TOPK_DEVICE_OBJ): index_topk_sparse.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -c $< -o $@

$(SPARSE_TOPK_FATBIN): $(SPARSE_TOPK_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(DYNAMIC_TOPK_DEVICE_OBJ): index_topk_sparse.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DDYNAMIC_CAUSAL_TOPK=1 -c $< -o $@

$(DYNAMIC_TOPK_FATBIN): $(DYNAMIC_TOPK_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(DYNAMIC_TOPK_T40_DEVICE_OBJ): index_topk_sparse.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DDYNAMIC_CAUSAL_TOPK=1 -DTOPK_ROWS_PER_TILE=40 -c $< -o $@

$(DYNAMIC_TOPK_T40_FATBIN): $(DYNAMIC_TOPK_T40_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(ROTARY_DEVICE_OBJ): index_rotary.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -c $< -o $@

$(ROTARY_FATBIN): $(ROTARY_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(QPROJ_ROPE_DEVICE_OBJ): index_qproj_rope_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DQR_M_TILE=$(QR_M_TILE) -DQR_N_TILE=$(QR_N_TILE) -DQR_N_STORE=$(QR_N_STORE) -DQR_DEPTH=$(QR_DEPTH) -c $< -o $@

$(QPROJ_ROPE_FATBIN): $(QPROJ_ROPE_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

qproj-rope: $(QPROJ_ROPE_FATBIN)

$(QPROJ_DEVICE_OBJ): index_qproj.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DQPROJ_M_TILE=$(QPROJ_M_TILE) -DQPROJ_N_TILE=$(QPROJ_N_TILE) -DQPROJ_N_STORE=$(QPROJ_N_STORE) -c $< -o $@

$(QPROJ_FATBIN): $(QPROJ_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(WPROJ_DEVICE_OBJ): index_wproj.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DWPROJ_M_TILE=$(WPROJ_M_TILE) -DWPROJ_K_TILE=$(WPROJ_K_TILE) -c $< -o $@

$(WPROJ_FATBIN): $(WPROJ_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(ROTARY_BATCH_DEVICE_OBJ): index_rotary_batch.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DROTARY_TOKENS_PER_TILE=$(ROTARY_TOKENS_PER_TILE) -DROTARY_STAGE=$(ROTARY_STAGE) -DROTARY_WIDE_MUL=$(ROTARY_WIDE_MUL) -DROTARY_FMA=$(ROTARY_FMA) -c $< -o $@

$(ROTARY_BATCH_FATBIN): $(ROTARY_BATCH_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(LAUNCHER): acl_launcher.cpp | $(BUILD_DIR)
	$(CXX) -O3 -fPIC -shared \
		-I$(ASCEND_HOME_PATH)/aarch64-linux/include $< \
		-L$(ASCEND_HOME_PATH)/lib64 -lascendcl -o $@

$(TORCH_LAUNCHER): torch_launcher.cpp $(LAUNCHER) | $(BUILD_DIR)
	$(CXX) -O3 -fPIC -shared -std=c++17 \
		-D_GLIBCXX_USE_CXX11_ABI=1 \
		-DTORCH_EXTENSION_NAME=_ks_indexer_launcher \
		-I$(PYTHON_ROOT)/include/python3.11 \
		-I$(TORCH_ROOT)/include \
		-I$(TORCH_ROOT)/include/torch/csrc/api/include \
		-I$(TORCH_NPU_ROOT)/include \
		$< -L$(TORCH_ROOT)/lib -ltorch_python -ltorch -ltorch_cpu -lc10 \
		-L$(TORCH_NPU_ROOT)/lib -ltorch_npu \
		-L$(BUILD_DIR) -lks_indexer_launcher \
		-L$(ASCEND_HOME_PATH)/lib64 -lascendcl \
		-Wl,-rpath,'$$ORIGIN' \
		-Wl,-rpath,$(TORCH_ROOT)/lib \
		-Wl,-rpath,$(TORCH_NPU_ROOT)/lib \
		-o $@

check: $(FUSED_DEFER_BATCH_FATBIN) $(LAUNCHER)
	@readelf -sW $(FUSED_DEFER_BATCH_FATBIN) | grep -Eq 'FUNC.*ks_index_fused_mix_mix_aic$$'
	@readelf -sW $(FUSED_DEFER_BATCH_FATBIN) | grep -Eq 'FUNC.*ks_index_fused_mix_mix_aiv$$'
	@readelf -sW $(LAUNCHER) | grep -Eq 'FUNC.*ksLaunchKernel2$$'
	@readelf -sW $(LAUNCHER) | grep -Eq 'FUNC.*ksLaunchKernel5$$'

clean:
	rm -rf $(BUILD_DIR)
