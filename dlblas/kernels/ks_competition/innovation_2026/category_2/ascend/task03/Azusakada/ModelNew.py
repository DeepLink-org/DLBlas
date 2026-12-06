import os
import torch
import torch.nn as nn


class ModelNew(nn.Module):
    """Sinkhorn normalize via custom AscendC kernel (sinkhorn_v3).

    Pure device implementation: forward dispatches to the compiled
    AscendC/CLike kernel through torch.ops.npu.sinkhorn_v3; no PyTorch
    fallback in the execution path.
    """

    def __init__(self, repeat: int = 10, eps: float = 1e-6):
        super().__init__()
        self.repeat = repeat
        self.eps = eps
        torch.ops.load_library(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libsinkhorn.so"))
        self.register_buffer(
            "_sinkhorn_out", torch.empty(1, 1024, 4, 4), persistent=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.ops.npu.sinkhorn_v3_out(x, self._sinkhorn_out)


def get_init_inputs():
    return []


def get_inputs():
    x = torch.randn(1, 1024, 4, 4)
    return [x]
