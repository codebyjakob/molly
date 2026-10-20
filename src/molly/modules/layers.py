"""Small building blocks shared by the LM and the Mimi codec."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .linear import Linear


class RMSNorm(nn.Module):
    """RMSNorm always computed in float32 (Moshi's `rms_norm_f32`)."""

    def __init__(self, dim: int, eps: float = 1e-8, device=None, dtype=None) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, device=device, dtype=dtype))

    def forward(self, x: Tensor) -> Tensor:
        if x.dtype == self.weight.dtype:  # the fused kernel accumulates in float32: same result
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


def _activate(h: Tensor, kind: str) -> Tensor:
    if kind == "swiglu":
        gate, value = h.chunk(2, dim=-1)
        return F.silu(gate) * value
    if kind == "gelu":
        return F.gelu(h)
    raise ValueError(f"unknown ffn {kind!r}")


class FFN(nn.Module):
    """SwiGLU (`linear_in` packs [gate | value]) or plain GELU MLP; optionally one weight set per
    step (Moshi's depformer `weights_per_step`), see `Linear`."""

    def __init__(
        self,
        dim: int,
        hidden: int,
        kind: str = "swiglu",
        num_steps: int | None = None,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.kind = kind
        width = 2 * hidden if kind == "swiglu" else hidden
        kw = {"num_steps": num_steps, "device": device, "dtype": dtype}
        self.linear_in = Linear(dim, width, **kw)
        self.linear_out = Linear(hidden, dim, **kw)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear_out(_activate(self.linear_in(x), self.kind))

    def step(self, x: Tensor, s: int) -> Tensor:
        return self.linear_out.step(_activate(self.linear_in.step(x, s), self.kind), s)


class MultiEmbedding(nn.Module):
    """Several embedding tables stored as one `[sum(cards), dim]` matrix.

    Token id `ZERO_TOKEN` (-1) embeds to exactly zero, as in Moshi's `ScaledEmbedding(zero_idx=-1)`.
    `summed` adds the embeddings of all streams in one fused `embedding_bag` call.
    """

    def __init__(self, cards: Sequence[int], dim: int, device=None, dtype=None) -> None:
        super().__init__()
        self.cards = tuple(cards)
        self.weight = nn.Parameter(torch.randn(sum(self.cards), dim, device=device, dtype=dtype))
        self.reset_buffers(device)

    def reset_buffers(self, device=None) -> None:
        """(Re)build the constant offsets, e.g. after materializing from the meta device."""
        offsets = torch.tensor([0, *self.cards[:-1]], device=device).cumsum(0)
        self.register_buffer("offsets", offsets, persistent=False)

    def _index(self, tokens: Tensor, dim: int) -> tuple[Tensor, Tensor]:
        """Flat table indices and the "real token" mask; the stream axis of `tokens` is `dim`."""
        k = tokens.shape[dim]
        shape = [1] * tokens.dim()
        shape[dim] = k
        return tokens.clamp(min=0) + self.offsets[:k].view(shape), tokens >= 0

    def forward(self, tokens: Tensor, dim: int = -1) -> Tensor:
        """Per-stream embeddings, stream `k` (index `k` along `dim`) uses table `k`:
        `tokens[...] -> [..., D]`."""
        idx, keep = self._index(tokens, dim)
        emb = F.embedding(idx, self.weight)
        return emb * keep.unsqueeze(-1).to(emb.dtype)

    def summed(self, tokens: Tensor) -> Tensor:
        """Sum over streams: `tokens[..., K] -> [..., D]`."""
        idx, keep = self._index(tokens, -1)
        out = F.embedding_bag(
            idx.reshape(-1, idx.shape[-1]),
            self.weight,
            mode="sum",
            per_sample_weights=keep.reshape(-1, keep.shape[-1]).to(self.weight.dtype),
        )
        return out.view(*idx.shape[:-1], -1)

    def embed_stream(self, tokens: Tensor, stream: int) -> Tensor:
        """Embed `tokens[...]` with table `stream` only -> `[..., D]`."""
        emb = F.embedding(tokens.clamp(min=0) + self.offsets[stream], self.weight)
        return emb * (tokens >= 0).unsqueeze(-1).to(emb.dtype)
