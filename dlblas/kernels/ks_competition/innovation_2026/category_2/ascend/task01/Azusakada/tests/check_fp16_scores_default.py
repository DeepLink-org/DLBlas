from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HOST = (ROOT / "kernel/sparse_attn_v17h_torch.cpp").read_text()
KERNEL = (ROOT / "kernel/sparse_attn_v17h.cpp").read_text()


assert HOST.count('f16Env ? atoi(f16Env) : 1') == 2, (
    "fp16 score storage must be the default in both forward entry points"
)
assert 'nchEnv ? atoi(nchEnv) : 1' in HOST, (
    "the captured fp16 pipeline uses one full-batch chunk by default"
)
assert "constexpr int32_t kMsub = 65" in HOST
assert HOST.count("int32_t mchunk = 16640") == 2
assert "Cast(scoreF, scoreIn16, RoundMode::CAST_NONE" in KERNEL, (
    "half-to-float conversion on dav-c220 only supports CAST_NONE"
)
assert "Cast(scores, s16, RoundMode::CAST_RINT" not in KERNEL

print("fp16 score default and conversion mode verified")
