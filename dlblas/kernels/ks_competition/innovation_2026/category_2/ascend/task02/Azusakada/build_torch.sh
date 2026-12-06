#!/bin/bash
# builds libindexer.so from indexer.cpp (kernels) + indexer_torch.cpp (torch glue)
set -e
name=indexer
source /usr/local/Ascend/cann-9.0.0/bin/setenv.bash >/dev/null 2>&1
INST=/usr/local/Ascend/cann-9.0.0
PY_INC=$(python3 -c "import sysconfig; print(sysconfig.get_paths()['include'])")
TORCH_INC=/usr/local/python3.11.15/lib/python3.11/site-packages/torch
TORCH_NPU=/usr/local/python3.11.15/lib/python3.11/site-packages/torch_npu
ccec -x cce kernel/${name}.cpp -x c++ kernel/${name}_torch.cpp -shared -fPIC -O2 -std=c++17 --cce-aicore-arch=dav-c220 \
  -I${INST}/include -I${INST}/aarch64-linux/asc/include -I${INST}/aarch64-linux/asc/include/c_api -I${INST}/aarch64-linux/asc/impl -I${INST}/aarch64-linux/asc/impl/c_api -I${INST}/aarch64-linux/asc/impl/c_api/instr_impl/npu_arch_2201/utils_impl -I${INST}/aarch64-linux/asc/impl/c_api/instr_impl/npu_arch_2201 \
  -I${INST}/compiler/tikcpp/tikcfw -I${INST}/compiler/tikcpp/tikcfw/impl -I${INST}/compiler/tikcpp/tikcfw/interface \
  -I${INST}/tools/tikicpulib/lib/include \
  -I${TORCH_INC}/include -I${TORCH_INC}/include/torch/csrc/api/include -I${TORCH_NPU}/include -I${PY_INC} \
  -L${INST}/lib64 -L${INST}/aarch64-linux/lib64 -L${INST}/aarch64-linux/devlib -L${INST}/aarch64-linux/devlib/linux/aarch64 -L${INST}/aarch64-linux/devlib/device \
  -L${INST}/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64 \
  -L${TORCH_NPU}/lib -L${TORCH_INC}/lib \
  -ltorch -ltorch_cpu -ltorch_npu -lascendcl -lruntime -lstdc++ -lm -lplatform -lascendalog -lunified_dlog -lc_sec -lopp_registry -loptiling \
  -x none ${INST}/aarch64-linux/lib64/libtiling_api.a ${INST}/aarch64-linux/devlib/libgraph.so \
  ${INST}/lib64/libacl_op_executor_impl.so -o lib${name}.so
