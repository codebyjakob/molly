"""The one linear layer used everywhere: dense or int4, shared or per-step, with an optional LoRA."""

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
    weights) and takes *step-major* input `x[S', N, in]`: row `s` goes through weight `step + s`,
    all in one batched GEMM. An input shared by all steps can be expanded to `[S', N, in]` for free.
    """

    def __init__(
        self, in_features: int, out_features: int, num_steps: int | None = None, device=None, dtype=None
    ) -> None:
        super().__init__()
        self.in_features, self.out_features, self.num_steps = in_features, out_features, num_steps
        shape = (out_features, in_features) if num_steps is None else (num_steps, out_features, in_features)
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

    def forward(self, x: Tensor, step: int = 0) -> Tensor:
        """`[..., in] -> [..., out]`; per-step layers: `[S', N, in] -> [S', N, out]` from weight `step` on."""
        w = self.weight
        if self.num_steps is None:
            if isinstance(w, Int4Weight):
                y = w.matmul(x.reshape(1, -1, x.shape[-1])).view(*x.shape[:-1], -1)
            else:
                y = F.linear(x, w)
        else:
            steps = slice(step, step + x.shape[0])
            y = w.matmul(x, steps) if isinstance(w, Int4Weight) else torch.bmm(x, w[steps].mT)
        return y if self.lora is None else y + self.lora(x, step)

    def extra_repr(self) -> str:
        steps = "" if self.num_steps is None else f", num_steps={self.num_steps}"
        return f"in_features={self.in_features}, out_features={self.out_features}{steps}"
