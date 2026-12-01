# Task01 engram_hash - MetaX C500

This solution runs the fixed competition shape in a native MACA CLike kernel.
Python calls the compiled kernel directly through pybind; the timed path does
not execute PyTorch tensor operators or fall back to the reference.

## Optimization

- One output element per thread with contiguous stores for all 16 tables.
- Fixed-shape index decoding and persistent output storage.
- Exact int64 hash and modulo semantics for bit-for-bit integer output.
- Direct pybind entry point avoids the boxed `torch.ops` dispatcher.
- A C500 16-lane row-broadcast variant is retained for reproducibility, but
  the scalar variant is selected because it measured slightly faster.

## Build and benchmark

```bash
export MACA_PATH=/opt/maca-3.7.2/
export LD_LIBRARY_PATH="$MACA_PATH/mxgpu_llvm/lib:$MACA_PATH/lib:$LD_LIBRARY_PATH"
make
./run.sh
```

Final C500 result with 200 warmups and 500 repeats, reported as the median level
of six independent runs:

```text
PASS accuracy; v0=0.315 ms, v1=0.0316 ms, speedup=9.94x
```

The following layered measurement is retained as a tuning sample showing why
kernel-only figures differ from official end-to-end timing:

```text
GPU event: reference=0.230374 ms, solution=0.007908 ms, speedup=29.132x
synchronized host: reference=0.276129 ms, solution=0.025141 ms, speedup=10.983x
```
