#!/bin/bash
# builds libsinkhorn.so from sinkhorn_v3.cpp (kernel) + sinkhorn_torch.cpp (torch glue)
# ModelNew.py loads libsinkhorn.so, so the artifact is renamed after the build.
set -e
cd "$(dirname "$0")"
name=sinkhorn_v3
source /usr/local/Ascend/cann-9.0.0/bin/setenv.bash >/dev/null 2>&1
PY_INC=$(python3 -c "import sysconfig; print(sysconfig.get_paths()['include'])")
TORCH_INC=$(python3 -c "import torch, os; print(os.path.dirname(torch.__file__))")
TORCH_NPU=$(python3 -c "import torch_npu, os; print(os.path.dirname(torch_npu.__file__))")
INST=/usr/local/Ascend/cann-9.0.0
ccec -x cce kernel/${name}.cpp -x c++ kernel/sinkhorn_torch.cpp -shared -fPIC -O2 -std=c++17 \
  -I${INST}/include -I${INST}/aarch64-linux/asc/include -I${INST}/compiler/tikcpp/tikcfw -I${INST}/compiler/tikcpp/tikcfw/impl -I${INST}/compiler/tikcpp/tikcfw/interface -I${INST}/tools/tikicpulib/lib/include \
  -I${TORCH_INC}/include -I${TORCH_INC}/include/torch/csrc/api/include -I${TORCH_NPU}/include -I${PY_INC} \
  --cce-aicore-arch=dav-c220 -L${INST}/lib64 -L${INST}/aarch64-linux/lib64 -L${TORCH_NPU}/lib -L${TORCH_INC}/lib \
  -ltorch -ltorch_cpu -ltorch_npu -lascendcl -lruntime -lstdc++ -x none ${INST}/aarch64-linux/lib64/libtiling_api.a -o libsinkhorn.so
echo "built libsinkhorn.so from kernel/sinkhorn_v3.cpp + kernel/sinkhorn_torch.cpp"
