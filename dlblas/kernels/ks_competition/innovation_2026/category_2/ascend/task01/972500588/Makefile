ASCEND_HOME_PATH ?= /usr/local/Ascend/cann-9.0.0
BISHENG := $(ASCEND_HOME_PATH)/bin/bisheng
ASC_LLD := $(ASCEND_HOME_PATH)/bin/ld.lld
CXX ?= g++
TORCH_ROOT ?= /usr/local/python3.11.15/lib/python3.11/site-packages/torch
TORCH_NPU_ROOT ?= /usr/local/python3.11.15/lib/python3.11/site-packages/torch_npu
PYTHON_ROOT ?= /usr/local/python3.11.15

BUILD_DIR := build
SCORE_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention.asc.o
CACHED_SCORE_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_score_cached.asc.o
CACHED_SCORE_T2_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_score_cached_t2.asc.o
CACHED_SCORE_T4_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_score_cached_t4.asc.o
CACHED_SCORE_T4_DB_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_score_cached_t4_db.asc.o
WEIGHTS_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_vector.asc.o
OUTPUT_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_output.asc.o
DENSE_WEIGHTS_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_vector_dense.asc.o
COUNT_WEIGHTS_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_vector_count.asc.o
COUNT_WEIGHTS_T2_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_vector_count_t2.asc.o
COUNT_WEIGHTS_T2_DB_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_vector_count_t2_db.asc.o
COUNT_WEIGHTS_T2_DB_VEC_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_vector_count_t2_db_vec.asc.o
DENSE_OUTPUT_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_output_dense.asc.o
DENSE_OUTPUT_T2_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_output_dense_t2.asc.o
DENSE_OUTPUT_T4_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_output_dense_t4.asc.o
DENSE_OUTPUT_T4_DB_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_output_dense_t4_db.asc.o
FUSED_MIX_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_fused_mix.asc.o
FUSED_MIX_DIRECT_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_fused_mix_direct.asc.o
FUSED_MIX_DIRECT_D3_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_fused_mix_direct_d3.asc.o
FUSED_MIX_DIRECT_D4_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_fused_mix_direct_d4.asc.o
FUSED_MIX_DIRECT_D5_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_fused_mix_direct_d5.asc.o
FUSED_MIX_DIRECT_D6_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_fused_mix_direct_d6.asc.o
FUSED_MIX_DIRECT_D7_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_fused_mix_direct_d7.asc.o
FUSED_MIX_DIRECT_D8_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_fused_mix_direct_d8.asc.o
FUSED_MIX_DIRECT_D6_FP16_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_fused_mix_direct_d6_fp16.asc.o
FUSED_MIX_DIRECT_D6_PREFETCH_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_fused_mix_direct_d6_prefetch.asc.o
FUSED_MIX_DIRECT_D6_L2_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_fused_mix_direct_d6_l2.asc.o
FUSED_MIX_DIRECT_D6_RECIP_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_fused_mix_direct_d6_recip.asc.o
FUSED_MIX_DIRECT_D6_FMA_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_fused_mix_direct_d6_fma.asc.o
FUSED_MIX_DIRECT_D6_LOG_COUNT_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_fused_mix_direct_d6_log_count.asc.o
FUSED_MIX_DIRECT_D6_LOG_COUNT_NODUP_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_fused_mix_direct_d6_log_count_nodup.asc.o
FUSED_MIX_DIRECT_D6_LOG_COUNT_SCALAR_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_fused_mix_direct_d6_log_count_scalar.asc.o
FUSED_MIX_DIRECT_D6_LOG_COUNT_GATHER_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_fused_mix_direct_d6_log_count_gather.asc.o
FUSED_MIX_DIRECT_D6_STAGED_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_fused_mix_direct_d6_staged.asc.o
FUSED_MIX_DIRECT_D6_AIC_PREFETCH_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_fused_mix_direct_d6_aic_prefetch.asc.o
FUSED_MIX_DIRECT_D6_T8_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_fused_mix_direct_d6_t8.asc.o
FUSED_MIX_DIRECT_D6_PAD512_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_fused_mix_direct_d6_pad512.asc.o
FUSED_MIX_DIRECT_D6_PAD1024_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_fused_mix_direct_d6_pad1024.asc.o
FUSED_MIX_DIRECT_D6_PAD2048_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_fused_mix_direct_d6_pad2048.asc.o
FUSED_MIX_DIRECT_D6_PAD4096_DEVICE_OBJ := $(BUILD_DIR)/sparse_attention_fused_mix_direct_d6_pad4096.asc.o
ACL_LAUNCHER_SO := $(BUILD_DIR)/libks_acl_launcher.so
TORCH_LAUNCHER_SO := $(BUILD_DIR)/_ks_sparse_launcher.so
DIRECT_HOST_OBJ := $(BUILD_DIR)/sparse_attention_fused_mix_host.asc.o
DIRECT_HOST_SO := $(BUILD_DIR)/libks_sparse_direct.so
TORCH_DIRECT_LAUNCHER_SO := $(BUILD_DIR)/_ks_sparse_direct_launcher.so
SCORE_FATBIN := $(BUILD_DIR)/ks_sparse_score.o
CACHED_SCORE_FATBIN := $(BUILD_DIR)/ks_sparse_score_cached.o
CACHED_SCORE_T2_FATBIN := $(BUILD_DIR)/ks_sparse_score_cached_t2.o
CACHED_SCORE_T4_FATBIN := $(BUILD_DIR)/ks_sparse_score_cached_t4.o
CACHED_SCORE_T4_DB_FATBIN := $(BUILD_DIR)/ks_sparse_score_cached_t4_db.o
WEIGHTS_FATBIN := $(BUILD_DIR)/ks_sparse_weights.o
OUTPUT_FATBIN := $(BUILD_DIR)/ks_sparse_output.o
DENSE_WEIGHTS_FATBIN := $(BUILD_DIR)/ks_sparse_weights_dense.o
COUNT_WEIGHTS_FATBIN := $(BUILD_DIR)/ks_sparse_weights_count.o
COUNT_WEIGHTS_T2_FATBIN := $(BUILD_DIR)/ks_sparse_weights_count_t2.o
COUNT_WEIGHTS_T2_DB_FATBIN := $(BUILD_DIR)/ks_sparse_weights_count_t2_db.o
COUNT_WEIGHTS_T2_DB_VEC_FATBIN := $(BUILD_DIR)/ks_sparse_weights_count_t2_db_vec.o
DENSE_OUTPUT_FATBIN := $(BUILD_DIR)/ks_sparse_output_dense.o
DENSE_OUTPUT_T2_FATBIN := $(BUILD_DIR)/ks_sparse_output_dense_t2.o
DENSE_OUTPUT_T4_FATBIN := $(BUILD_DIR)/ks_sparse_output_dense_t4.o
DENSE_OUTPUT_T4_DB_FATBIN := $(BUILD_DIR)/ks_sparse_output_dense_t4_db.o
FUSED_MIX_FATBIN := $(BUILD_DIR)/ks_sparse_fused_mix.o
FUSED_MIX_DIRECT_FATBIN := $(BUILD_DIR)/ks_sparse_fused_mix_direct.o
FUSED_MIX_DIRECT_D3_FATBIN := $(BUILD_DIR)/ks_sparse_fused_mix_direct_d3.o
FUSED_MIX_DIRECT_D4_FATBIN := $(BUILD_DIR)/ks_sparse_fused_mix_direct_d4.o
FUSED_MIX_DIRECT_D5_FATBIN := $(BUILD_DIR)/ks_sparse_fused_mix_direct_d5.o
FUSED_MIX_DIRECT_D6_FATBIN := $(BUILD_DIR)/ks_sparse_fused_mix_direct_d6.o
FUSED_MIX_DIRECT_D7_FATBIN := $(BUILD_DIR)/ks_sparse_fused_mix_direct_d7.o
FUSED_MIX_DIRECT_D8_FATBIN := $(BUILD_DIR)/ks_sparse_fused_mix_direct_d8.o
FUSED_MIX_DIRECT_D6_FP16_FATBIN := $(BUILD_DIR)/ks_sparse_fused_mix_direct_d6_fp16.o
FUSED_MIX_DIRECT_D6_PREFETCH_FATBIN := $(BUILD_DIR)/ks_sparse_fused_mix_direct_d6_prefetch.o
FUSED_MIX_DIRECT_D6_L2_FATBIN := $(BUILD_DIR)/ks_sparse_fused_mix_direct_d6_l2.o
FUSED_MIX_DIRECT_D6_RECIP_FATBIN := $(BUILD_DIR)/ks_sparse_fused_mix_direct_d6_recip.o
FUSED_MIX_DIRECT_D6_FMA_FATBIN := $(BUILD_DIR)/ks_sparse_fused_mix_direct_d6_fma.o
FUSED_MIX_DIRECT_D6_LOG_COUNT_FATBIN := $(BUILD_DIR)/ks_sparse_fused_mix_direct_d6_log_count.o
FUSED_MIX_DIRECT_D6_LOG_COUNT_NODUP_FATBIN := $(BUILD_DIR)/ks_sparse_fused_mix_direct_d6_log_count_nodup.o
FUSED_MIX_DIRECT_D6_LOG_COUNT_SCALAR_FATBIN := $(BUILD_DIR)/ks_sparse_fused_mix_direct_d6_log_count_scalar.o
FUSED_MIX_DIRECT_D6_LOG_COUNT_GATHER_FATBIN := $(BUILD_DIR)/ks_sparse_fused_mix_direct_d6_log_count_gather.o
LOG_COUNT_DEPTHS := 3 4 5 7 8
LOG_COUNT_DEPTH_FATBINS := $(foreach depth,$(LOG_COUNT_DEPTHS),$(BUILD_DIR)/ks_sparse_fused_mix_log_d$(depth).o)
FUSED_MIX_DIRECT_D6_STAGED_FATBIN := $(BUILD_DIR)/ks_sparse_fused_mix_direct_d6_staged.o
FUSED_MIX_DIRECT_D6_AIC_PREFETCH_FATBIN := $(BUILD_DIR)/ks_sparse_fused_mix_direct_d6_aic_prefetch.o
FUSED_MIX_DIRECT_D6_T8_FATBIN := $(BUILD_DIR)/ks_sparse_fused_mix_direct_d6_t8.o
FUSED_MIX_DIRECT_D6_PAD512_FATBIN := $(BUILD_DIR)/ks_sparse_fused_mix_direct_d6_pad512.o
FUSED_MIX_DIRECT_D6_PAD1024_FATBIN := $(BUILD_DIR)/ks_sparse_fused_mix_direct_d6_pad1024.o
FUSED_MIX_DIRECT_D6_PAD2048_FATBIN := $(BUILD_DIR)/ks_sparse_fused_mix_direct_d6_pad2048.o
FUSED_MIX_DIRECT_D6_PAD4096_FATBIN := $(BUILD_DIR)/ks_sparse_fused_mix_direct_d6_pad4096.o

ASC_FLAGS := \
	--aicore-only \
	--asc-aicore-lang \
	--cce-aicore-arch=dav-c220 \
	-O3 \
	-fPIC

.PHONY: all clean check experiments check-experiments fp16-experiment l2-experiment reciprocal-experiment fma-experiment log-count-experiment log-count-nodup-experiment log-count-scalar-experiment log-count-gather-experiment log-count-depth-sweep staged-experiment aic-prefetch-experiment tile8-experiment ub-pad-sweep depth-sweep torch-launch-experiment direct-host-experiment

all: $(FUSED_MIX_DIRECT_D6_FATBIN) $(ACL_LAUNCHER_SO) \
	$(TORCH_LAUNCHER_SO) check

torch-launch-experiment: $(TORCH_LAUNCHER_SO)

direct-host-experiment: $(TORCH_DIRECT_LAUNCHER_SO)

fp16-experiment: $(FUSED_MIX_DIRECT_D6_FP16_FATBIN) $(ACL_LAUNCHER_SO)
	@readelf -sW $(FUSED_MIX_DIRECT_D6_FP16_FATBIN) | grep -Eq 'FUNC.*ks_sparse_fused_mix_mix_aic$$'
	@readelf -sW $(FUSED_MIX_DIRECT_D6_FP16_FATBIN) | grep -Eq 'FUNC.*ks_sparse_fused_mix_mix_aiv$$'

l2-experiment: $(FUSED_MIX_DIRECT_D6_L2_FATBIN) $(ACL_LAUNCHER_SO)
	@readelf -sW $(FUSED_MIX_DIRECT_D6_L2_FATBIN) | grep -Eq 'FUNC.*ks_sparse_fused_mix_mix_aic$$'
	@readelf -sW $(FUSED_MIX_DIRECT_D6_L2_FATBIN) | grep -Eq 'FUNC.*ks_sparse_fused_mix_mix_aiv$$'

reciprocal-experiment: $(FUSED_MIX_DIRECT_D6_RECIP_FATBIN) $(ACL_LAUNCHER_SO)
	@readelf -sW $(FUSED_MIX_DIRECT_D6_RECIP_FATBIN) | grep -Eq 'FUNC.*ks_sparse_fused_mix_mix_aic$$'
	@readelf -sW $(FUSED_MIX_DIRECT_D6_RECIP_FATBIN) | grep -Eq 'FUNC.*ks_sparse_fused_mix_mix_aiv$$'

fma-experiment: $(FUSED_MIX_DIRECT_D6_FMA_FATBIN) $(ACL_LAUNCHER_SO)
	@readelf -sW $(FUSED_MIX_DIRECT_D6_FMA_FATBIN) | grep -Eq 'FUNC.*ks_sparse_fused_mix_mix_aic$$'
	@readelf -sW $(FUSED_MIX_DIRECT_D6_FMA_FATBIN) | grep -Eq 'FUNC.*ks_sparse_fused_mix_mix_aiv$$'

log-count-experiment: $(FUSED_MIX_DIRECT_D6_LOG_COUNT_FATBIN) $(ACL_LAUNCHER_SO)
	@readelf -sW $(FUSED_MIX_DIRECT_D6_LOG_COUNT_FATBIN) | grep -Eq 'FUNC.*ks_sparse_fused_mix_mix_aic$$'
	@readelf -sW $(FUSED_MIX_DIRECT_D6_LOG_COUNT_FATBIN) | grep -Eq 'FUNC.*ks_sparse_fused_mix_mix_aiv$$'

log-count-nodup-experiment: $(FUSED_MIX_DIRECT_D6_LOG_COUNT_NODUP_FATBIN) $(ACL_LAUNCHER_SO)
	@readelf -sW $(FUSED_MIX_DIRECT_D6_LOG_COUNT_NODUP_FATBIN) | grep -Eq 'FUNC.*ks_sparse_fused_mix_mix_aic$$'
	@readelf -sW $(FUSED_MIX_DIRECT_D6_LOG_COUNT_NODUP_FATBIN) | grep -Eq 'FUNC.*ks_sparse_fused_mix_mix_aiv$$'

log-count-scalar-experiment: $(FUSED_MIX_DIRECT_D6_LOG_COUNT_SCALAR_FATBIN) $(ACL_LAUNCHER_SO)
	@readelf -sW $(FUSED_MIX_DIRECT_D6_LOG_COUNT_SCALAR_FATBIN) | grep -Eq 'FUNC.*ks_sparse_fused_mix_mix_aic$$'
	@readelf -sW $(FUSED_MIX_DIRECT_D6_LOG_COUNT_SCALAR_FATBIN) | grep -Eq 'FUNC.*ks_sparse_fused_mix_mix_aiv$$'

log-count-gather-experiment: $(FUSED_MIX_DIRECT_D6_LOG_COUNT_GATHER_FATBIN) $(ACL_LAUNCHER_SO)
	@readelf -sW $(FUSED_MIX_DIRECT_D6_LOG_COUNT_GATHER_FATBIN) | grep -Eq 'FUNC.*ks_sparse_fused_mix_mix_aic$$'
	@readelf -sW $(FUSED_MIX_DIRECT_D6_LOG_COUNT_GATHER_FATBIN) | grep -Eq 'FUNC.*ks_sparse_fused_mix_mix_aiv$$'

log-count-depth-sweep: $(LOG_COUNT_DEPTH_FATBINS) $(ACL_LAUNCHER_SO)

staged-experiment: $(FUSED_MIX_DIRECT_D6_STAGED_FATBIN) $(ACL_LAUNCHER_SO)
	@readelf -sW $(FUSED_MIX_DIRECT_D6_STAGED_FATBIN) | grep -Eq 'FUNC.*ks_sparse_fused_mix_mix_aic$$'
	@readelf -sW $(FUSED_MIX_DIRECT_D6_STAGED_FATBIN) | grep -Eq 'FUNC.*ks_sparse_fused_mix_mix_aiv$$'

aic-prefetch-experiment: $(FUSED_MIX_DIRECT_D6_AIC_PREFETCH_FATBIN) $(ACL_LAUNCHER_SO)
	@readelf -sW $(FUSED_MIX_DIRECT_D6_AIC_PREFETCH_FATBIN) | grep -Eq 'FUNC.*ks_sparse_fused_mix_mix_aic$$'
	@readelf -sW $(FUSED_MIX_DIRECT_D6_AIC_PREFETCH_FATBIN) | grep -Eq 'FUNC.*ks_sparse_fused_mix_mix_aiv$$'

tile8-experiment: $(FUSED_MIX_DIRECT_D6_T8_FATBIN) $(ACL_LAUNCHER_SO)
	@readelf -sW $(FUSED_MIX_DIRECT_D6_T8_FATBIN) | grep -Eq 'FUNC.*ks_sparse_fused_mix_mix_aic$$'
	@readelf -sW $(FUSED_MIX_DIRECT_D6_T8_FATBIN) | grep -Eq 'FUNC.*ks_sparse_fused_mix_mix_aiv$$'

ub-pad-sweep: $(FUSED_MIX_DIRECT_D6_PAD512_FATBIN) \
	$(FUSED_MIX_DIRECT_D6_PAD1024_FATBIN) \
	$(FUSED_MIX_DIRECT_D6_PAD2048_FATBIN) \
	$(FUSED_MIX_DIRECT_D6_PAD4096_FATBIN) $(ACL_LAUNCHER_SO)

depth-sweep: $(FUSED_MIX_DIRECT_FATBIN) $(FUSED_MIX_DIRECT_D3_FATBIN) \
	$(FUSED_MIX_DIRECT_D4_FATBIN) $(FUSED_MIX_DIRECT_D5_FATBIN) \
	$(FUSED_MIX_DIRECT_D6_FATBIN) $(FUSED_MIX_DIRECT_D7_FATBIN) \
	$(FUSED_MIX_DIRECT_D8_FATBIN) $(ACL_LAUNCHER_SO)

$(FUSED_MIX_DIRECT_D6_PREFETCH_DEVICE_OBJ): sparse_attention_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DDIRECT_SCORE_KV=1 -DPIPELINE_DEPTH=6 \
		-DVECTOR_PREFETCH=1 -c $< -o $@

$(FUSED_MIX_DIRECT_D6_PREFETCH_FATBIN): $(FUSED_MIX_DIRECT_D6_PREFETCH_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_MIX_DIRECT_D6_L2_DEVICE_OBJ): sparse_attention_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DDIRECT_SCORE_KV=1 -DPIPELINE_DEPTH=6 \
		-DSTREAM_L2_HINT=1 -c $< -o $@

$(FUSED_MIX_DIRECT_D6_L2_FATBIN): $(FUSED_MIX_DIRECT_D6_L2_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_MIX_DIRECT_D6_RECIP_DEVICE_OBJ): sparse_attention_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DDIRECT_SCORE_KV=1 -DPIPELINE_DEPTH=6 \
		-DSTREAM_L2_HINT=1 -DRECIPROCAL_SOFTMAX=1 -c $< -o $@

$(FUSED_MIX_DIRECT_D6_RECIP_FATBIN): $(FUSED_MIX_DIRECT_D6_RECIP_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_MIX_DIRECT_D6_FMA_DEVICE_OBJ): sparse_attention_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DDIRECT_SCORE_KV=1 -DPIPELINE_DEPTH=6 \
		-DSTREAM_L2_HINT=1 -DFUSED_SCALE_SUB=1 -c $< -o $@

$(FUSED_MIX_DIRECT_D6_FMA_FATBIN): $(FUSED_MIX_DIRECT_D6_FMA_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_MIX_DIRECT_D6_LOG_COUNT_DEVICE_OBJ): sparse_attention_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DDIRECT_SCORE_KV=1 -DPIPELINE_DEPTH=6 \
		-DSTREAM_L2_HINT=1 -DLOG_MULTIPLICITY=1 -c $< -o $@

$(FUSED_MIX_DIRECT_D6_LOG_COUNT_FATBIN): $(FUSED_MIX_DIRECT_D6_LOG_COUNT_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_MIX_DIRECT_D6_LOG_COUNT_NODUP_DEVICE_OBJ): sparse_attention_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DDIRECT_SCORE_KV=1 -DPIPELINE_DEPTH=6 \
		-DSTREAM_L2_HINT=1 -DLOG_MULTIPLICITY=1 \
		-DSKIP_COUNT_DUPLICATE=1 -c $< -o $@

$(FUSED_MIX_DIRECT_D6_LOG_COUNT_NODUP_FATBIN): $(FUSED_MIX_DIRECT_D6_LOG_COUNT_NODUP_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_MIX_DIRECT_D6_LOG_COUNT_SCALAR_DEVICE_OBJ): sparse_attention_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DDIRECT_SCORE_KV=1 -DPIPELINE_DEPTH=6 \
		-DSTREAM_L2_HINT=1 -DLOG_MULTIPLICITY=1 \
		-DSCALAR_LOG_MULTIPLICITY=1 -c $< -o $@

$(FUSED_MIX_DIRECT_D6_LOG_COUNT_SCALAR_FATBIN): $(FUSED_MIX_DIRECT_D6_LOG_COUNT_SCALAR_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_MIX_DIRECT_D6_LOG_COUNT_GATHER_DEVICE_OBJ): sparse_attention_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DDIRECT_SCORE_KV=1 -DPIPELINE_DEPTH=6 \
		-DSTREAM_L2_HINT=1 -DLOG_MULTIPLICITY=1 \
		-DGATHER_LOG_MULTIPLICITY=1 -c $< -o $@

$(FUSED_MIX_DIRECT_D6_LOG_COUNT_GATHER_FATBIN): $(FUSED_MIX_DIRECT_D6_LOG_COUNT_GATHER_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(BUILD_DIR)/sparse_attention_fused_mix_log_d%.asc.o: sparse_attention_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DDIRECT_SCORE_KV=1 -DPIPELINE_DEPTH=$* \
		-DSTREAM_L2_HINT=1 -DLOG_MULTIPLICITY=1 -c $< -o $@

$(BUILD_DIR)/ks_sparse_fused_mix_log_d%.o: $(BUILD_DIR)/sparse_attention_fused_mix_log_d%.asc.o
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_MIX_DIRECT_D6_STAGED_DEVICE_OBJ): sparse_attention_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DDIRECT_SCORE_KV=1 -DPIPELINE_DEPTH=6 \
		-DSTREAM_L2_HINT=1 -DSTAGED_SOFTMAX=1 -c $< -o $@

$(FUSED_MIX_DIRECT_D6_STAGED_FATBIN): $(FUSED_MIX_DIRECT_D6_STAGED_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_MIX_DIRECT_D6_AIC_PREFETCH_DEVICE_OBJ): sparse_attention_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DDIRECT_SCORE_KV=1 -DPIPELINE_DEPTH=6 \
		-DSTREAM_L2_HINT=1 -DAIC_SCORE_PREFETCH=1 -c $< -o $@

$(FUSED_MIX_DIRECT_D6_AIC_PREFETCH_FATBIN): $(FUSED_MIX_DIRECT_D6_AIC_PREFETCH_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_MIX_DIRECT_D6_T8_DEVICE_OBJ): sparse_attention_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DDIRECT_SCORE_KV=1 -DPIPELINE_DEPTH=6 \
		-DSTREAM_L2_HINT=1 -DCUBE_TOKEN_TILE=8 -c $< -o $@

$(FUSED_MIX_DIRECT_D6_T8_FATBIN): $(FUSED_MIX_DIRECT_D6_T8_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_MIX_DIRECT_D6_PAD512_DEVICE_OBJ): sparse_attention_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DDIRECT_SCORE_KV=1 -DPIPELINE_DEPTH=6 \
		-DSTREAM_L2_HINT=1 -DVECTOR_UB_PAD_BYTES=512 -c $< -o $@

$(FUSED_MIX_DIRECT_D6_PAD512_FATBIN): $(FUSED_MIX_DIRECT_D6_PAD512_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_MIX_DIRECT_D6_PAD1024_DEVICE_OBJ): sparse_attention_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DDIRECT_SCORE_KV=1 -DPIPELINE_DEPTH=6 \
		-DSTREAM_L2_HINT=1 -DVECTOR_UB_PAD_BYTES=1024 -c $< -o $@

$(FUSED_MIX_DIRECT_D6_PAD1024_FATBIN): $(FUSED_MIX_DIRECT_D6_PAD1024_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_MIX_DIRECT_D6_PAD2048_DEVICE_OBJ): sparse_attention_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DDIRECT_SCORE_KV=1 -DPIPELINE_DEPTH=6 \
		-DSTREAM_L2_HINT=1 -DVECTOR_UB_PAD_BYTES=2048 -c $< -o $@

$(FUSED_MIX_DIRECT_D6_PAD2048_FATBIN): $(FUSED_MIX_DIRECT_D6_PAD2048_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_MIX_DIRECT_D6_PAD4096_DEVICE_OBJ): sparse_attention_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DDIRECT_SCORE_KV=1 -DPIPELINE_DEPTH=6 \
		-DSTREAM_L2_HINT=1 -DVECTOR_UB_PAD_BYTES=4096 -c $< -o $@

$(FUSED_MIX_DIRECT_D6_PAD4096_FATBIN): $(FUSED_MIX_DIRECT_D6_PAD4096_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

experiments: $(SCORE_FATBIN) $(CACHED_SCORE_FATBIN) $(WEIGHTS_FATBIN) $(OUTPUT_FATBIN) \
	$(DENSE_WEIGHTS_FATBIN) $(COUNT_WEIGHTS_FATBIN) $(DENSE_OUTPUT_FATBIN) \
	$(CACHED_SCORE_T4_FATBIN) $(COUNT_WEIGHTS_T2_FATBIN) \
	$(COUNT_WEIGHTS_T2_DB_FATBIN) $(COUNT_WEIGHTS_T2_DB_VEC_FATBIN) \
	$(CACHED_SCORE_T4_DB_FATBIN) $(DENSE_OUTPUT_T4_FATBIN) \
	$(DENSE_OUTPUT_T4_DB_FATBIN) $(FUSED_MIX_FATBIN) \
	$(FUSED_MIX_DIRECT_FATBIN) check-experiments

$(BUILD_DIR):
	mkdir -p $@

$(SCORE_DEVICE_OBJ): sparse_attention.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -c $< -o $@

$(CACHED_SCORE_DEVICE_OBJ): sparse_attention_score_cached.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -c $< -o $@

$(CACHED_SCORE_T2_DEVICE_OBJ): sparse_attention_score_cached.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DTOKEN_TILE=2 -c $< -o $@

$(CACHED_SCORE_T4_DEVICE_OBJ): sparse_attention_score_cached.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DTOKEN_TILE=4 -c $< -o $@

$(CACHED_SCORE_T4_DB_DEVICE_OBJ): sparse_attention_score_cached.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DTOKEN_TILE=4 -DA1_DEPTH=2 -DA2_DEPTH=1 \
		-DC1_DEPTH=2 -c $< -o $@

$(WEIGHTS_DEVICE_OBJ): sparse_attention_vector.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -c $< -o $@

$(OUTPUT_DEVICE_OBJ): sparse_attention_output.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -c $< -o $@

$(DENSE_WEIGHTS_DEVICE_OBJ): sparse_attention_vector_dense.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -c $< -o $@

$(COUNT_WEIGHTS_DEVICE_OBJ): sparse_attention_vector_count.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -c $< -o $@

$(COUNT_WEIGHTS_T2_DEVICE_OBJ): sparse_attention_vector_count.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DTOKEN_TILE=2 -c $< -o $@

$(COUNT_WEIGHTS_T2_DB_DEVICE_OBJ): sparse_attention_vector_count.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DTOKEN_TILE=2 -DBUFFER_NUM=2 -c $< -o $@

$(COUNT_WEIGHTS_T2_DB_VEC_DEVICE_OBJ): sparse_attention_vector_count.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DTOKEN_TILE=2 -DBUFFER_NUM=2 \
		-DVECTOR_HISTOGRAM=1 -c $< -o $@

$(DENSE_OUTPUT_DEVICE_OBJ): sparse_attention_output_dense.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -c $< -o $@

$(DENSE_OUTPUT_T2_DEVICE_OBJ): sparse_attention_output_dense.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DTOKEN_TILE=2 -c $< -o $@

$(DENSE_OUTPUT_T4_DEVICE_OBJ): sparse_attention_output_dense.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DTOKEN_TILE=4 -c $< -o $@

$(DENSE_OUTPUT_T4_DB_DEVICE_OBJ): sparse_attention_output_dense.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DTOKEN_TILE=4 -DA1_DEPTH=2 -DA2_DEPTH=2 \
		-DC1_DEPTH=1 -c $< -o $@

$(FUSED_MIX_DEVICE_OBJ): sparse_attention_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -c $< -o $@

$(FUSED_MIX_DIRECT_DEVICE_OBJ): sparse_attention_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DDIRECT_SCORE_KV=1 -DSTREAM_L2_HINT=1 -c $< -o $@

$(FUSED_MIX_DIRECT_D3_DEVICE_OBJ): sparse_attention_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DDIRECT_SCORE_KV=1 -DPIPELINE_DEPTH=3 \
		-DSTREAM_L2_HINT=1 -c $< -o $@

$(FUSED_MIX_DIRECT_D4_DEVICE_OBJ): sparse_attention_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DDIRECT_SCORE_KV=1 -DPIPELINE_DEPTH=4 \
		-DSTREAM_L2_HINT=1 -c $< -o $@

$(FUSED_MIX_DIRECT_D5_DEVICE_OBJ): sparse_attention_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DDIRECT_SCORE_KV=1 -DPIPELINE_DEPTH=5 \
		-DSTREAM_L2_HINT=1 -c $< -o $@

$(FUSED_MIX_DIRECT_D6_DEVICE_OBJ): sparse_attention_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DDIRECT_SCORE_KV=1 -DPIPELINE_DEPTH=6 \
		-DSTREAM_L2_HINT=1 -DLOG_MULTIPLICITY=1 -c $< -o $@

$(FUSED_MIX_DIRECT_D7_DEVICE_OBJ): sparse_attention_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DDIRECT_SCORE_KV=1 -DPIPELINE_DEPTH=7 \
		-DSTREAM_L2_HINT=1 -c $< -o $@

$(FUSED_MIX_DIRECT_D8_DEVICE_OBJ): sparse_attention_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DDIRECT_SCORE_KV=1 -DPIPELINE_DEPTH=8 \
		-DSTREAM_L2_HINT=1 -c $< -o $@

$(FUSED_MIX_DIRECT_D6_FP16_DEVICE_OBJ): sparse_attention_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) $(ASC_FLAGS) -DDIRECT_SCORE_KV=1 -DPIPELINE_DEPTH=6 \
		-DSCORE_FP16=1 -c $< -o $@

$(ACL_LAUNCHER_SO): acl_launcher.cpp | $(BUILD_DIR)
	$(CXX) -O3 -fPIC -shared \
		-I$(ASCEND_HOME_PATH)/aarch64-linux/include $< \
		-L$(ASCEND_HOME_PATH)/lib64 -lascendcl -o $@

$(TORCH_LAUNCHER_SO): torch_launcher.cpp $(ACL_LAUNCHER_SO) | $(BUILD_DIR)
	$(CXX) -O3 -fPIC -shared -std=c++17 \
		-D_GLIBCXX_USE_CXX11_ABI=1 \
		-DTORCH_EXTENSION_NAME=_ks_sparse_launcher \
		-I$(PYTHON_ROOT)/include/python3.11 \
		-I$(TORCH_ROOT)/include \
		-I$(TORCH_ROOT)/include/torch/csrc/api/include \
		-I$(TORCH_NPU_ROOT)/include \
		$< -L$(TORCH_ROOT)/lib -ltorch_python -ltorch -ltorch_cpu -lc10 \
		-L$(TORCH_NPU_ROOT)/lib -ltorch_npu \
		-L$(BUILD_DIR) -lks_acl_launcher \
		-L$(ASCEND_HOME_PATH)/lib64 -lascendcl \
		-Wl,-rpath,'$$ORIGIN' \
		-Wl,-rpath,$(TORCH_ROOT)/lib \
		-Wl,-rpath,$(TORCH_NPU_ROOT)/lib \
		-o $@

$(DIRECT_HOST_OBJ): sparse_attention_fused_mix.asc | $(BUILD_DIR)
	$(BISHENG) --asc-aicore-lang --cce-aicore-arch=dav-c220 \
		-O3 -fPIC -DDIRECT_SCORE_KV=1 -DPIPELINE_DEPTH=6 \
		-DSTREAM_L2_HINT=1 -c $< -o $@

$(DIRECT_HOST_SO): $(DIRECT_HOST_OBJ)
	$(BISHENG) -shared -Wl,-soname,libks_sparse_direct.so -o $@ $<

$(TORCH_DIRECT_LAUNCHER_SO): torch_direct_launcher.cpp $(DIRECT_HOST_SO) | $(BUILD_DIR)
	$(CXX) -O3 -fPIC -shared -std=c++17 \
		-D_GLIBCXX_USE_CXX11_ABI=1 \
		-DTORCH_EXTENSION_NAME=_ks_sparse_direct_launcher \
		-I$(PYTHON_ROOT)/include/python3.11 \
		-I$(TORCH_ROOT)/include \
		-I$(TORCH_ROOT)/include/torch/csrc/api/include \
		-I$(TORCH_NPU_ROOT)/include \
		$< -L$(TORCH_ROOT)/lib -ltorch_python -ltorch -ltorch_cpu -lc10 \
		-L$(TORCH_NPU_ROOT)/lib -ltorch_npu \
		-L$(BUILD_DIR) -lks_sparse_direct \
		-Wl,-rpath,'$$ORIGIN' \
		-Wl,-rpath,$(TORCH_ROOT)/lib \
		-Wl,-rpath,$(TORCH_NPU_ROOT)/lib \
		-o $@

$(SCORE_FATBIN): $(SCORE_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(CACHED_SCORE_FATBIN): $(CACHED_SCORE_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(CACHED_SCORE_T2_FATBIN): $(CACHED_SCORE_T2_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(CACHED_SCORE_T4_FATBIN): $(CACHED_SCORE_T4_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(CACHED_SCORE_T4_DB_FATBIN): $(CACHED_SCORE_T4_DB_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(WEIGHTS_FATBIN): $(WEIGHTS_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(OUTPUT_FATBIN): $(OUTPUT_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(DENSE_WEIGHTS_FATBIN): $(DENSE_WEIGHTS_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(COUNT_WEIGHTS_FATBIN): $(COUNT_WEIGHTS_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(COUNT_WEIGHTS_T2_FATBIN): $(COUNT_WEIGHTS_T2_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(COUNT_WEIGHTS_T2_DB_FATBIN): $(COUNT_WEIGHTS_T2_DB_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(COUNT_WEIGHTS_T2_DB_VEC_FATBIN): $(COUNT_WEIGHTS_T2_DB_VEC_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(DENSE_OUTPUT_FATBIN): $(DENSE_OUTPUT_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(DENSE_OUTPUT_T2_FATBIN): $(DENSE_OUTPUT_T2_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(DENSE_OUTPUT_T4_FATBIN): $(DENSE_OUTPUT_T4_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(DENSE_OUTPUT_T4_DB_FATBIN): $(DENSE_OUTPUT_T4_DB_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_MIX_FATBIN): $(FUSED_MIX_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_MIX_DIRECT_FATBIN): $(FUSED_MIX_DIRECT_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_MIX_DIRECT_D3_FATBIN): $(FUSED_MIX_DIRECT_D3_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_MIX_DIRECT_D4_FATBIN): $(FUSED_MIX_DIRECT_D4_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_MIX_DIRECT_D5_FATBIN): $(FUSED_MIX_DIRECT_D5_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_MIX_DIRECT_D6_FATBIN): $(FUSED_MIX_DIRECT_D6_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_MIX_DIRECT_D7_FATBIN): $(FUSED_MIX_DIRECT_D7_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_MIX_DIRECT_D8_FATBIN): $(FUSED_MIX_DIRECT_D8_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

$(FUSED_MIX_DIRECT_D6_FP16_FATBIN): $(FUSED_MIX_DIRECT_D6_FP16_DEVICE_OBJ)
	$(ASC_LLD) -m aicorelinux -Ttext=0 -static $< -o $@

check: $(FUSED_MIX_DIRECT_D6_FATBIN) $(ACL_LAUNCHER_SO)
	@readelf -sW $(FUSED_MIX_DIRECT_D6_FATBIN) | grep -Eq 'FUNC.*ks_sparse_fused_mix_mix_aic$$'
	@readelf -sW $(FUSED_MIX_DIRECT_D6_FATBIN) | grep -Eq 'FUNC.*ks_sparse_fused_mix_mix_aiv$$'
	@readelf -sW $(ACL_LAUNCHER_SO) | grep -Eq 'FUNC.*ksLaunchKernel8$$'

check-experiments: $(SCORE_FATBIN) $(CACHED_SCORE_FATBIN) $(WEIGHTS_FATBIN) $(OUTPUT_FATBIN) \
	$(DENSE_WEIGHTS_FATBIN) $(COUNT_WEIGHTS_FATBIN) $(DENSE_OUTPUT_FATBIN) \
	$(CACHED_SCORE_T4_FATBIN) $(COUNT_WEIGHTS_T2_FATBIN) \
	$(COUNT_WEIGHTS_T2_DB_FATBIN) $(COUNT_WEIGHTS_T2_DB_VEC_FATBIN) \
	$(CACHED_SCORE_T4_DB_FATBIN) $(DENSE_OUTPUT_T4_FATBIN) \
	$(DENSE_OUTPUT_T4_DB_FATBIN) $(FUSED_MIX_FATBIN) \
	$(FUSED_MIX_DIRECT_FATBIN) $(FUSED_MIX_DIRECT_D6_FATBIN) \
	$(ACL_LAUNCHER_SO)
	@readelf -sW $(SCORE_FATBIN) | grep -Eq 'FUNC.*ks_sparse_score$$'
	@readelf -sW $(CACHED_SCORE_FATBIN) | grep -Eq 'FUNC.*ks_sparse_score_cached$$'
	@readelf -sW $(WEIGHTS_FATBIN) | grep -Eq 'FUNC.*ks_sparse_weights$$'
	@readelf -sW $(OUTPUT_FATBIN) | grep -Eq 'FUNC.*ks_sparse_output$$'
	@readelf -sW $(DENSE_WEIGHTS_FATBIN) | grep -Eq 'FUNC.*ks_sparse_weights_dense$$'
	@readelf -sW $(COUNT_WEIGHTS_FATBIN) | grep -Eq 'FUNC.*ks_sparse_weights_count$$'
	@readelf -sW $(COUNT_WEIGHTS_T2_FATBIN) | grep -Eq 'FUNC.*ks_sparse_weights_count$$'
	@readelf -sW $(COUNT_WEIGHTS_T2_DB_FATBIN) | grep -Eq 'FUNC.*ks_sparse_weights_count$$'
	@readelf -sW $(COUNT_WEIGHTS_T2_DB_VEC_FATBIN) | grep -Eq 'FUNC.*ks_sparse_weights_count$$'
	@readelf -sW $(DENSE_OUTPUT_FATBIN) | grep -Eq 'FUNC.*ks_sparse_output_dense$$'
	@readelf -sW $(CACHED_SCORE_T4_FATBIN) | grep -Eq 'FUNC.*ks_sparse_score_cached$$'
	@readelf -sW $(CACHED_SCORE_T4_DB_FATBIN) | grep -Eq 'FUNC.*ks_sparse_score_cached$$'
	@readelf -sW $(DENSE_OUTPUT_T4_FATBIN) | grep -Eq 'FUNC.*ks_sparse_output_dense$$'
	@readelf -sW $(DENSE_OUTPUT_T4_DB_FATBIN) | grep -Eq 'FUNC.*ks_sparse_output_dense$$'
	@readelf -sW $(FUSED_MIX_FATBIN) | grep -Eq 'FUNC.*ks_sparse_fused_mix_mix_aic$$'
	@readelf -sW $(FUSED_MIX_FATBIN) | grep -Eq 'FUNC.*ks_sparse_fused_mix_mix_aiv$$'
	@readelf -sW $(FUSED_MIX_DIRECT_FATBIN) | grep -Eq 'FUNC.*ks_sparse_fused_mix_mix_aic$$'
	@readelf -sW $(FUSED_MIX_DIRECT_FATBIN) | grep -Eq 'FUNC.*ks_sparse_fused_mix_mix_aiv$$'
	@if readelf -sW $(SCORE_FATBIN) | grep -Eiq 'ks_sparse_score.*(aiv|mix)'; then \
		echo 'error: score fatbin contains an AIV or mixed entry' >&2; \
		exit 1; \
	fi

clean:
	rm -rf $(BUILD_DIR)
