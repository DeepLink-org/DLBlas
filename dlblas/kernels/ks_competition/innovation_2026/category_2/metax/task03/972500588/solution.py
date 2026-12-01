from pathlib import Path

import torch
import torch.nn as nn
import ks_norm_fn_ext


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self._forward = ks_norm_fn_ext.forward
        self.register_buffer(
            "output",
            torch.empty((1, 13, 24), dtype=torch.float32, device="cuda"),
            persistent=False,
        )

    def forward(
        self,
        residual: torch.Tensor,
        mhc_fn: torch.Tensor,
        mhc_norm_weight: torch.Tensor | None,
        mhc_norm_eps: float,
    ) -> torch.Tensor:
        return self._forward(
            residual,
            mhc_fn,
            mhc_norm_weight,
            mhc_norm_eps,
            self.output,
        )


class Model(ModelNew):
    pass


n1 = 13
mhc_mult = 4
hidden_size = 1280
generate_normw = False


def generate_norm_fn_test_data(
    n1: int,
    mhc_mult: int,
    hidden_size: int,
    generate_normw: bool,
) -> list:
    n0 = 1
    mhc_mult3 = mhc_mult * (2 + mhc_mult)
    mhc_hidden_size = mhc_mult * hidden_size
    residual = (
        torch.randn((n0, n1, mhc_mult, hidden_size), dtype=torch.float)
        .mul(1 + torch.arange(mhc_mult).mul(0.01).view(1, 1, -1, 1))
        .bfloat16()
    )
    fn = (
        torch.randn((mhc_mult3, mhc_mult, hidden_size), dtype=torch.float)
        * 1e-4
        * (1 + torch.arange(mhc_mult).mul(0.01).view(1, -1, 1))
    ).flatten(1, 2)
    if generate_normw:
        normw = torch.randn((mhc_hidden_size,), dtype=torch.float) * 0.1 + 1.0
    else:
        normw = None
    out_grad = torch.randn((n0, n1, mhc_mult3), dtype=torch.float)
    return [residual, fn, normw, out_grad, 1e-6]


def get_inputs():
    residual, fn, normw, _, mhc_norm_eps = generate_norm_fn_test_data(
        n1, mhc_mult, hidden_size, generate_normw
    )
    return [residual, fn, None, mhc_norm_eps]


def get_init_inputs():
    return []
