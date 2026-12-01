import torch
import torch.nn as nn
import ctypes
import importlib
from pathlib import Path
import sys

import torch_npu


def sparse_attn_ref(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Pure PyTorch reference implementation of sparse attention."""
    b, m, h, d = q.shape
    topk = topk_idxs.shape[-1]

    valid_mask = topk_idxs >= 0
    safe_idxs = topk_idxs.clamp(min=0).long()
    b_idx = torch.arange(b, device=q.device)[:, None, None].expand(b, m, topk)
    gathered_kv = kv[b_idx, safe_idxs]
    gathered_kv = gathered_kv.masked_fill(~valid_mask.unsqueeze(-1), 0.0)

    scores = torch.einsum(
        "bmhd,bmtd->bmht", q.float(), gathered_kv.float()
    ) * softmax_scale
    scores = scores.masked_fill(~valid_mask.unsqueeze(2), float("-inf"))

    sink = attn_sink.float().view(1, 1, h, 1)
    max_scores = torch.amax(scores, dim=-1, keepdim=True)
    max_scores = torch.maximum(max_scores, sink)
    exp_scores = torch.exp(scores - max_scores)
    exp_scores = exp_scores.masked_fill(~valid_mask.unsqueeze(2), 0.0)
    exp_sink = torch.exp(sink - max_scores)
    sum_exp = exp_scores.sum(dim=-1, keepdim=True) + exp_sink
    attn_weights = exp_scores / sum_exp

    output = torch.einsum(
        "bmht,bmtd->bmhd", attn_weights, gathered_kv.float()
    )
    return output.to(q.dtype)


class Model(nn.Module):
    def __init__(self, n_heads: int, head_dim: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.softmax_scale = head_dim ** -0.5
        self.attn_sink = nn.Parameter(torch.zeros(n_heads, dtype=torch.float32))

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        topk_idxs: torch.Tensor,
    ) -> torch.Tensor:
        return sparse_attn_ref(
            q, kv, self.attn_sink, topk_idxs, self.softmax_scale
        )


batch_size = 8
seq_len = 2600
n_kv = 32
n_heads = 64
head_dim = 128
topk = 16


def get_inputs():
    q = torch.randn(
        batch_size, seq_len, n_heads, head_dim, dtype=torch.bfloat16
    )
    kv = torch.randn(batch_size, n_kv, head_dim, dtype=torch.bfloat16)
    topk_idxs = torch.randint(
        0, n_kv, (batch_size, seq_len, topk), dtype=torch.int32
    )
    return [q, kv, topk_idxs]


def get_init_inputs():
    return [n_heads, head_dim]

class _AclKernel:
    def __init__(self, library, binary_name, function_name, block_dim):
        self.library = library
        self.block_dim = block_dim
        self.binary_handle = ctypes.c_void_p()
        self.function_handle = ctypes.c_void_p()
        binary = Path(__file__).resolve().parent / "build" / binary_name
        self._check(
            library.aclrtBinaryLoadFromFile(
                str(binary).encode(), None, ctypes.byref(self.binary_handle)
            ),
            "aclrtBinaryLoadFromFile",
        )
        self._check(
            library.aclrtBinaryGetFunction(
                self.binary_handle,
                function_name.encode(),
                ctypes.byref(self.function_handle),
            ),
            "aclrtBinaryGetFunction",
        )
    @staticmethod
    def _check(code, operation):
        if code != 0:
            raise RuntimeError(f"{operation} failed with ACL error {code}")

    def _initialize_args(self, pointers):
        args_handle = ctypes.c_void_p()
        self._check(
            self.library.aclrtKernelArgsInit(
                self.function_handle, ctypes.byref(args_handle)
            ),
            "aclrtKernelArgsInit",
        )
        params = []
        for pointer in pointers:
            value = ctypes.c_void_p(pointer)
            param_handle = ctypes.c_void_p()
            self._check(
                self.library.aclrtKernelArgsAppend(
                    args_handle,
                    ctypes.byref(value),
                    ctypes.sizeof(value),
                    ctypes.byref(param_handle),
                ),
                "aclrtKernelArgsAppend",
            )
            params.append(param_handle)
        return args_handle

    def __call__(self, *tensors):
        pointers = [tensor.data_ptr() for tensor in tensors]
        # The CANN 9.0.0 system-managed args handle is not reusable after an
        # asynchronous launch on this target. Follow the official sample's
        # one Init/Append/Finalize sequence per launch.
        args_handle = self._initialize_args(pointers)
        self._check(
            self.library.aclrtKernelArgsFinalize(args_handle),
            "aclrtKernelArgsFinalize",
        )
        stream = torch.npu.current_stream().npu_stream
        self._check(
            self.library.aclrtLaunchKernelWithConfig(
                self.function_handle,
                self.block_dim,
                stream,
                None,
                args_handle,
                None,
            ),
            "aclrtLaunchKernelWithConfig",
        )


class _NativeAclKernel(_AclKernel):
    def __init__(
        self, library, launcher, binary_name, function_name, block_dim
    ):
        super().__init__(library, binary_name, function_name, block_dim)
        self.launcher = launcher
        launcher.ksLaunchKernel8.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            *([ctypes.c_void_p] * 8),
        ]
        launcher.ksLaunchKernel8.restype = ctypes.c_int

    def __call__(self, *tensors):
        if len(tensors) != 8:
            raise RuntimeError("ksLaunchKernel8 requires exactly eight tensors")
        stream = torch.npu.current_stream().npu_stream
        self._check(
            self.launcher.ksLaunchKernel8(
                self.function_handle,
                self.block_dim,
                stream,
                *(tensor.data_ptr() for tensor in tensors),
            ),
            "ksLaunchKernel8",
        )


class _SparseAttentionRuntime:
    def __init__(self):
        library = ctypes.CDLL("libascendcl.so")
        library.aclrtBinaryLoadFromFile.argtypes = [
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        library.aclrtBinaryLoadFromFile.restype = ctypes.c_int
        library.aclrtBinaryGetFunction.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        library.aclrtBinaryGetFunction.restype = ctypes.c_int
        library.aclrtKernelArgsInit.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        library.aclrtKernelArgsInit.restype = ctypes.c_int
        library.aclrtKernelArgsAppend.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        library.aclrtKernelArgsAppend.restype = ctypes.c_int
        library.aclrtKernelArgsFinalize.argtypes = [ctypes.c_void_p]
        library.aclrtKernelArgsFinalize.restype = ctypes.c_int
        library.aclrtLaunchKernelWithConfig.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        library.aclrtLaunchKernelWithConfig.restype = ctypes.c_int

        self.score = _AclKernel(
            library,
            "ks_sparse_score_cached_t4_db.o",
            "ks_sparse_score_cached",
            20,
        )
        self.weights = _AclKernel(
            library,
            "ks_sparse_weights_count_t2_db.o",
            "ks_sparse_weights_count",
            40,
        )
        self.output = _AclKernel(
            library,
            "ks_sparse_output_dense_t4.o",
            "ks_sparse_output_dense",
            20,
        )

    def __call__(
        self,
        q,
        kv_transposed,
        topk_idxs,
        attn_sink,
        kv,
        scores,
        weights,
        output,
    ):
        self.score(q, kv_transposed, scores)
        self.weights(scores, topk_idxs, attn_sink, weights)
        self.output(weights, kv, output)


class _SparseMixRuntime:
    def __init__(self):
        library = ctypes.CDLL("libascendcl.so")
        library.aclrtBinaryLoadFromFile.argtypes = [
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        library.aclrtBinaryLoadFromFile.restype = ctypes.c_int
        library.aclrtBinaryGetFunction.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        library.aclrtBinaryGetFunction.restype = ctypes.c_int
        launcher = ctypes.CDLL(
            str(
                Path(__file__).resolve().parent
                / "build"
                / "libks_acl_launcher.so"
            )
        )
        self.kernel = _NativeAclKernel(
            library,
            launcher,
            "ks_sparse_fused_mix_direct_d6.o",
            "ks_sparse_fused_mix",
            20,
        )
        build_dir = Path(__file__).resolve().parent / "build"
        sys.path.insert(0, str(build_dir))
        try:
            launcher_module = importlib.import_module("_ks_sparse_launcher")
        finally:
            sys.path.pop(0)
        launcher_module.initialize(
            str(build_dir / "ks_sparse_fused_mix_direct_d6.o")
        )
        self.launch = launcher_module.launch

    def __call__(
        self,
        q,
        kv_transposed,
        topk_idxs,
        attn_sink,
        kv,
        output,
        score_workspace,
        weight_workspace,
    ):
        self.launch(
            q,
            kv_transposed,
            topk_idxs,
            attn_sink,
            kv,
            output,
            score_workspace,
            weight_workspace,
        )


class ModelNew(Model):
    def __init__(self, n_heads: int, head_dim: int):
        super().__init__(n_heads, head_dim)
        self._runtime = None
        self._workspace_device = None

    def _allocate_workspace(self, q):
        device = q.device
        if self._workspace_device == device:
            return
        self._score_workspace = torch.empty(
            20, 6, 4, 64, 32, dtype=torch.float32, device=device
        )
        self._weight_workspace = torch.empty(
            20, 6, 4, 64, 32, dtype=torch.bfloat16, device=device
        )
        self._output = torch.empty(
            8, 2600, 64, 128, dtype=torch.bfloat16, device=device
        )
        self._workspace_device = device

    def forward(self, q, kv, topk_idxs):
        self._allocate_workspace(q)
        if self._runtime is None:
            self._runtime = _SparseMixRuntime()
        self._runtime(
            q,
            kv,
            topk_idxs,
            self.attn_sink,
            kv,
            self._output,
            self._score_workspace,
            self._weight_workspace,
        )
        return self._output
