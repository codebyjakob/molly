"""Int4 weight-only quantization (group-wise asymmetric, round-to-nearest with MSE clipping).

A quantized `molly.modules.Linear` swaps its dense `weight` parameter for an `Int4Weight`, which
cuts the 7B LM from ~16.7 GB to ~4.5 GB and makes decoding ~4x faster (it is bandwidth bound).
Quantized weights are frozen; train adapters on top of them (`molly.lora`, i.e. QLoRA).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .kernels import int4_dequantize, int4_matmul, supported_int4_group

_CLIP_RATIOS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75)


@dataclass(frozen=True)
class QuantConfig:
    group_size: int = 128
    clip_search: bool = True  # per group, shrink the range when that lowers the squared error
    skip: tuple[str, ...] = ()  # module names (prefix match) to keep dense

    def __post_init__(self) -> None:
        _validate_group_size(self.group_size)

    def wants(self, name: str, in_features: int) -> bool:
        return in_features % self.group_size == 0 and not any(name == s or name.startswith(s + ".") for s in self.skip)


def _validate_group_size(group: int) -> None:
    if not supported_int4_group(group):
        raise ValueError(f"int4 group_size must be a power of two of at least 32 (got {group})")


def _quantize_rows(w: Tensor, group: int, clip_search: bool) -> tuple[Tensor, Tensor, Tensor]:
    """`w[R, K]` -> codes `[R, K/G, G]` (0..15) and bf16 `scale`, `zero` `[R, K/G]`."""
    wg = w.float().view(w.shape[0], -1, group)
    lo, hi = wg.amin(-1), wg.amax(-1)
    best = None
    for r in _CLIP_RATIOS if clip_search else (1.0,):
        # Round scale / zero to their storage dtype first so the error search sees the real grid.
        scale = ((hi - lo) * r / 15).clamp(min=1e-10).to(torch.bfloat16)
        zero = (lo * r).to(torch.bfloat16)
        s, z = scale.float()[..., None], zero.float()[..., None]
        q = ((wg - z) / s).round_().clamp_(0, 15)
        err = (q * s + z - wg).square_().sum(-1)
        if best is None:
            best = [err, q, scale, zero]
            continue
        better = err < best[0]
        best[0] = torch.where(better, err, best[0])
        best[1] = torch.where(better[..., None], q, best[1])
        best[2] = torch.where(better, scale, best[2])
        best[3] = torch.where(better, zero, best[3])
    return best[1].to(torch.uint8), best[2], best[3]


@torch.no_grad()
def quantize_int4(w: Tensor, group_size: int = 128, clip_search: bool = True) -> tuple[Tensor, Tensor, Tensor]:
    """Pack `w[(S,) N, K]` into `(qweight[S, K/2, N], scales[S, K/G, N], zeros[S, K/G, N])`.

    Runs on `w`'s device in row chunks, so quantizing a 7B model layer by layer on a small GPU
    only needs a few hundred MB of scratch memory.
    """
    w3 = w.reshape(-1, *w.shape[-2:])
    S, N, K = w3.shape
    G = group_size
    _validate_group_size(G)
    if K % G:
        raise ValueError(f"in_features {K} is not a multiple of group size {G}")
    rows = w3.reshape(S * N, K)
    q = torch.empty(S * N, K // G, G // 2, dtype=torch.uint8, device=w.device)
    scales = torch.empty(S * N, K // G, dtype=torch.bfloat16, device=w.device)
    zeros = torch.empty_like(scales)
    chunk = max(1, (1 << 22) // K)
    for i in range(0, S * N, chunk):
        codes, s, z = _quantize_rows(rows[i : i + chunk], G, clip_search)
        q[i : i + chunk] = codes[..., : G // 2] | (codes[..., G // 2 :] << 4)
        scales[i : i + chunk], zeros[i : i + chunk] = s, z
    # Input-major storage: [S, N, K/G, G/2] -> [S, K/G, G/2, N] (see `molly.kernels`).
    q = q.view(S, N, K // G, G // 2).permute(0, 2, 3, 1).contiguous().view(S, K // 2, N)
    return q, scales.view(S, N, K // G).mT.contiguous(), zeros.view(S, N, K // G).mT.contiguous()


class Int4Weight(nn.Module):
    """Frozen int4 weight of logical shape `[(S,) N, K]` (layout: `molly.kernels`)."""

    def __init__(self, qweight: Tensor, scales: Tensor, zeros: Tensor, shape: Sequence[int]):
        super().__init__()
        self.shape = torch.Size(shape)
        self.register_buffer("qweight", qweight)
        self.register_buffer("scales", scales)
        self.register_buffer("zeros", zeros)

    @classmethod
    def from_dense(cls, w: Tensor, group_size: int = 128, clip_search: bool = True) -> Int4Weight:
        return cls(*quantize_int4(w, group_size, clip_search), shape=w.shape)

    @property
    def dtype(self) -> torch.dtype:  # compute dtype
        return self.scales.dtype

    @property
    def device(self) -> torch.device:
        return self.qweight.device

    @property
    def group_size(self) -> int:
        return 2 * self.qweight.shape[-2] // self.scales.shape[-2]

    def dequantize(self) -> Tensor:
        return int4_dequantize(self.qweight, self.scales, self.zeros).mT.reshape(self.shape)

    def matmul(self, x: Tensor, steps: slice = slice(None)) -> Tensor:
        """`x[S' | 1, M, K] @ W[steps]^T -> [S', M, N]` (see `molly.kernels.int4_matmul`)."""
        q, s, z = self.qweight[steps], self.scales[steps], self.zeros[steps]
        return int4_matmul(x.to(self.dtype), q, s, z)

    def extra_repr(self) -> str:
        return f"shape={tuple(self.shape)}, group_size={self.group_size}"


def quantize_(model: nn.Module, cfg: QuantConfig = QuantConfig()) -> nn.Module:
    """Quantize every eligible dense `molly.modules.Linear` of `model` in place."""
    from .modules.linear import Linear

    for name, module in model.named_modules():
        if isinstance(module, Linear) and isinstance(module.weight, Tensor) and cfg.wants(name, module.in_features):
            module.replace_weight(Int4Weight.from_dense(module.weight.data, cfg.group_size, cfg.clip_search))
    return model
