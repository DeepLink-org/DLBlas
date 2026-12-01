# Task01 SparseAttention - Ascend A2

Ascend C implementation for Ascend 910B4 with CANN 9.0.0. The submitted
kernel is a fused `KERNEL_TYPE_MIX_AIC_1_2` operator using 20 AICs and 40
AIVs. Six in-flight workspace slots overlap score MMAD, multiplicity-weighted
softmax, and output MMAD. One-pass `q` reads and `output` writes bypass L2,
while reused KV and producer-consumer workspaces remain cacheable.
`acl_launcher.cpp` applies the official ACLRT system-managed argument
sequence. `torch_launcher.cpp` obtains torch-npu's current NPU stream and
performs tensor-to-pointer conversion behind one Python-to-C call.

## Requirements

- Ascend 910B4 (`dav-c220`)
- CANN 9.0.0 installed at `/usr/local/Ascend/cann-9.0.0`
- Python 3.10 or 3.11
- PyTorch and `torch-npu` 2.7.1
- GNU Make and an AArch64 C++ compiler

The repository environment is recorded in `env/environment.env`.

## Build

```bash
./build.sh
```

The default Makefile target builds and validates only the submitted artifacts:

- `build/ks_sparse_fused_mix_direct_d6.o`
- `build/libks_acl_launcher.so`
- `build/_ks_sparse_launcher.so`

Historical tuning kernels are optional:

```bash
make experiments
```

## Benchmark

Run from the `ascend-a2` directory with the runtime libraries ahead of CANN's
development stubs:

```bash
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.0.0/lib64:/usr/local/Ascend/cann-9.0.0/lib64/plugin/opskernel:/usr/local/Ascend/cann-9.0.0/lib64/plugin/nnengine:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64:/usr/local/python3.11.15/lib

python tools/auto_bench.py \
  --v0_file references/task01_sparse_attention.py \
  --v1_file ./solution.py \
  --warmup 200 \
  --repeat 500 \
  --full-traceback
```

Final 910B4 runs with 200 warmups and 500 repeats:

| Run A | Run B | Run C | Run D | Isolated package reproduction |
| ---: | ---: | ---: | ---: | ---: |
| 11.616x | 11.630x | 11.560x | 11.526x | 11.606x |

Correctness passed with `atol=1e-2` and `rtol=1e-2`. The maximum absolute
error in the dedicated repeated-index and all-invalid-row probe was
`0.015625`; the all-invalid row was exactly zero. See
`VENDOR_REFERENCES.md` for the Huawei manuals, official sample paths,
profiler evidence, and rejected launch approaches.

The final kernel folds duplicate-index multiplicity into the exponent as
`exp(score + log(count))`. `FusedMulAdd` computes the scaled score plus this
term, removing the separate full-tile scale and multiplicity multiplies while
preserving the reference's softmax result within the official tolerance.

## Originality and attribution

The submitted Ascend C kernel and its integration code were developed for this
competition entry. Huawei manuals, installed headers, and public samples used
as technical references are identified in `VENDOR_REFERENCES.md`; no external
kernel implementation is presented as original work.
