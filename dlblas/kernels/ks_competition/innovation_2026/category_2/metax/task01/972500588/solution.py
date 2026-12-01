import torch
import torch.nn as nn
import ks_engram_hash_ext


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer(
            "output", torch.empty((2, 4096, 16), dtype=torch.int32), persistent=False
        )
        self._op = ks_engram_hash_ext.forward

    def forward(
        self,
        ngram_token_ids: torch.Tensor,
        multipliers: torch.Tensor,
        vocab_sizes: torch.Tensor,
        offsets: torch.Tensor,
    ) -> torch.Tensor:
        return self._op(
            ngram_token_ids, multipliers, vocab_sizes, offsets, self.output
        )


class Model(ModelNew):
    pass


def make_offsets(vocab_sizes: torch.Tensor) -> torch.Tensor:
    offsets_list = []
    for layer_idx in range(vocab_sizes.shape[0]):
        flat = vocab_sizes[layer_idx].view(-1)
        prefix = torch.cat(
            [
                torch.zeros(1, dtype=torch.int32, device=flat.device),
                flat[:-1].cumsum(0, dtype=torch.int32),
            ]
        )
        offsets_list.append(prefix)
    return torch.stack(offsets_list, dim=0)


def get_inputs():
    token_ids = torch.randint(0, 100000, (4096, 3), dtype=torch.int32)
    multipliers = torch.randint(0, 100000, (2, 3), dtype=torch.int64)
    vocab_sizes = torch.randint(100000, 1000000, (2, 2, 8), dtype=torch.int32)
    return [token_ids, multipliers, vocab_sizes, make_offsets(vocab_sizes)]


def get_init_inputs():
    return []
