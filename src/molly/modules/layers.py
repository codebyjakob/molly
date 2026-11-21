"""Small building blocks shared by the LM and the Mimi codec."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .linear import Linear


class RMSNorm(nn.Module):
    """RMSNorm computed in float32 (Moshi's `rms_norm_f32`)."""

    def __init__(self, dim: int, eps: float = 1e-8, device=None, dtype=None) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, device=device, dtype=dtype))

    def forward(self, x: Tensor) -> Tensor:
        if x.dtype == self.weight.dtype:  # the fused kernel accumulates in float32 anyway
            return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)
        return F.rms_norm(x.float(), (x.shape[-1],), self.weight.float(), self.eps).to(x.dtype)


def make_norm(kind: str, dim: int, eps: float, device=None, dtype=None) -> nn.Module:
    if kind == "rms_f32":
        return RMSNorm(dim, eps, device=device, dtype=dtype)
    if kind == "layer_norm":
        return nn.LayerNorm(dim, eps=eps, device=device, dtype=dtype)
    raise ValueError(f"unknown norm {kind!r}")


class LayerScale(nn.Module):
    def __init__(self, dim: int, init: float, device=None, dtype=None) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.full((dim,), init, device=device, dtype=dtype))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.scale


class FFN(nn.Module):
    """SwiGLU (`linear_in` packs [gate | value]) or a plain GELU MLP. With `num_steps` it holds one
    weight set per step, like `Linear`."""

    def __init__(
        self, dim: int, hidden: int, kind: str = "swiglu", num_steps: int | None = None, device=None, dtype=None
    ) -> None:
        super().__init__()
        if kind not in ("swiglu", "gelu"):
            raise ValueError(f"unknown ffn {kind!r}")
        self.kind = kind
        kw = {"num_steps": num_steps, "device": device, "dtype": dtype}
        self.linear_in = Linear(dim, 2 * hidden if kind == "swiglu" else hidden, **kw)
        self.linear_out = Linear(hidden, dim, **kw)

    def forward(self, x: Tensor, step: int = 0) -> Tensor:
        h = self.linear_in(x, step)
        if self.kind == "swiglu":
            gate, value = h.chunk(2, dim=-1)
            h = F.silu(gate) * value
        else:
            h = F.gelu(h)
        return self.linear_out(h, step)


class MultiEmbedding(nn.Module):
    """One embedding table per stream, stored as a single `[sum(cards), dim]` matrix.

    Token `ZERO_TOKEN` (-1) embeds to exactly zero, as in Moshi's `ScaledEmbedding(zero_idx=-1)`.
    """

    def __init__(self, cards: Sequence[int], dim: int, device=None, dtype=None) -> None:
        super().__init__()
        self.cards = tuple(cards)
        self.weight = nn.Parameter(torch.randn(sum(self.cards), dim, device=device, dtype=dtype))
        self.reset_buffers(device)

    def reset_buffers(self, device=None) -> None:
        """(Re)build the table offsets, e.g. after materializing the module from the meta device."""
        offsets = torch.tensor([0, *self.cards[:-1]], device=device).cumsum(0)
        self.register_buffer("offsets", offsets, persistent=False)

    def forward(self, tokens: Tensor, first: int = 0) -> Tensor:
        """Stream-major `tokens[S, ...]`: row `s` is embedded with table `first + s` -> `[S, ..., D]`."""
        offsets = self.offsets[first : first + tokens.shape[0]].view(-1, *[1] * (tokens.dim() - 1))
        emb = F.embedding(tokens.clamp(min=0) + offsets, self.weight)
        return emb * (tokens >= 0).unsqueeze(-1).to(emb.dtype)

    def summed(self, tokens: Tensor) -> Tensor:
        """The sum over all streams, `tokens[..., K] -> [..., D]`, in one fused `embedding_bag`."""
        idx = (tokens.clamp(min=0) + self.offsets).reshape(-1, tokens.shape[-1])
        keep = (tokens >= 0).reshape(-1, tokens.shape[-1]).to(self.weight.dtype)
        out = F.embedding_bag(idx, self.weight, mode="sum", per_sample_weights=keep)
        return out.view(*tokens.shape[:-1], -1)
