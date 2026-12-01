#!/usr/bin/env bash
# Source this before building or benchmarking.
set -u
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
d=/usr/local/Ascend
export LD_LIBRARY_PATH=$d/cann-9.0.0/lib64:$d/cann-9.0.0/lib64/plugin/opskernel:$d/cann-9.0.0/lib64/plugin/nnengine:$d/driver/lib64/common:$d/driver/lib64/driver:$d/driver/lib64:/usr/local/python3.11.15/lib:${LD_LIBRARY_PATH:-}

# npu-smi ships broken in the Ascend dev containers: it resolves
# libascend_hal.so to CANN's devlib stub, which does not define
# drvSetDeviceInfo. Forcing the driver directory first makes it work, which is
# the only way to read the chip's RAS error codes.
smi() {
  local drv=/usr/local/Ascend/driver/lib64
  LD_LIBRARY_PATH=$drv/driver:$drv:$drv/common npu-smi "$@"
}
