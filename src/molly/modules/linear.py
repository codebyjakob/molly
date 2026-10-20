"""The one linear layer used everywhere: dense or int4, per-step or shared, with optional LoRA."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..quant import Int4Weight

if TYPE_CHECKING:
    from ..lora import LoRA


class Linear(nn.Module):
    """Bias-free `y = x W^T`.

    `weight` is a dense `[(S,) out, in]` parameter, or an `Int4Weight` after `molly.quant`.
    `lora` optionally holds a low-rank adapter (`molly.lora`) whose output is added.

    With `num_steps` the layer holds one weight per step (the depth transformer's per-codebook
    weights) and takes *step-major* input: `x[S', N, in]` with `S' <= num_steps` runs step `s`
    of the input through weight `s`, all as one batched GEMM.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_steps: int | None = None,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.in_features, self.out_features, self.num_steps = in_features, out_features, num_steps
        shape = (out_features, in_features)
        shape = shape if num_steps is None else (num_steps, *shape)
        self.weight: nn.Parameter | Int4Weight = nn.Parameter(torch.empty(shape, device=device, dtype=dtype))
        self.lora: LoRA | None = None
        if self.weight.device.type != "meta":
            bound = 1.0 / math.sqrt(in_features)  # nn.Linear's default
            nn.init.uniform_(self.weight, -bound, bound)

    @property
    def quantized(self) -> bool:
        return isinstance(self.weight, Int4Weight)

    def replace_weight(self, weight: Tensor | Int4Weight) -> None:
        """Swap in a new weight, e.g. its `Int4Weight` (a module cannot overwrite a parameter)."""
        del self.weight
        self.weight = weight if isinstance(weight, (nn.Parameter, Int4Weight)) else nn.Parameter(weight)

    def forward(self, x: Tensor) -> Tensor:
        """`[..., in] -> [..., out]`; per-step layers: step-major `[S', N, in] -> [S', N, out]`."""
        w = self.weight
        if self.num_steps is None:
            if isinstance(w, Int4Weight):
                y = w.matmul(x.reshape(1, -1, x.shape[-1])).view(*x.shape[:-1], -1)
            else:
                y = F.linear(x, w)
        else:
            steps = slice(0, x.shape[0])
            y = w.matmul(x, steps) if isinstance(w, Int4Weight) else torch.bmm(x, w[steps].mT)
        return y if self.lora is None else y + self.lora(x)

    def forward_shared(self, x: Tensor, num_steps: int | None = None) -> Tensor:
        """Per-step layers, same input for every step: `[..., in] -> [S, ..., out]`."""
        S = num_steps or self.num_steps
        w = self.weight
        lead = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        if isinstance(w, Int4Weight):
            y = w.matmul(x2[None], slice(0, S))
        else:
            y = F.linear(x2, w[:S].flatten(0, 1)).view(-1, S, self.out_features).transpose(0, 1)
        if self.lora is not None:
            y = y + self.lora.forward_shared(x2, S)
        return y.reshape(S, *lead, self.out_features)

    def step(self, x: Tensor, s: int) -> Tensor:
        """Per-step layers, a single step: `[..., in] -> [..., out]` through weight `s`."""
        w = self.weight
        if isinstance(w, Int4Weight):
            y = w.matmul(x.reshape(1, -1, x.shape[-1]), slice(s, s + 1)).view(*x.shape[:-1], -1)
        else:
            y = F.linear(x, w[s])
        return y if self.lora is None else y + self.lora.step(x, s)

    def extra_repr(self) -> str:
        steps = "" if self.num_steps is None else f", num_steps={self.num_steps}"
        return f"in_features={self.in_features}, out_features={self.out_features}{steps}"
