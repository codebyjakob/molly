"""Small building blocks shared by the LM and the Mimi codec."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class RMSNorm(nn.Module):
    """RMSNorm always computed in float32 (Moshi's `rms_norm_f32`)."""

    def __init__(self, dim: int, eps: float = 1e-8, device=None, dtype=None) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, device=device, dtype=dtype))

    def forward(self, x: Tensor) -> Tensor:
        return F.rms_norm(x.float(), (x.shape[-1],), self.weight.float(), self.eps).to(
            x.dtype
        )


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
    """SwiGLU (`linear_in` packs [gate | value]) or plain GELU MLP."""

    def __init__(
        self, dim: int, hidden: int, kind: str = "swiglu", device=None, dtype=None
    ) -> None:
        super().__init__()
        self.kind = kind
        width = 2 * hidden if kind == "swiglu" else hidden
        self.linear_in = nn.Linear(dim, width, bias=False, device=device, dtype=dtype)
        self.linear_out = nn.Linear(hidden, dim, bias=False, device=device, dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear_out(_activate(self.linear_in(x), self.kind))


def _activate(h: Tensor, kind: str) -> Tensor:
    if kind == "swiglu":
        gate, value = h.chunk(2, dim=-1)
        return F.silu(gate) * value
    if kind == "gelu":
        return F.gelu(h)
    raise ValueError(f"unknown ffn {kind!r}")


class MultiLinear(nn.Module):
    """A stack of `num_steps` independent bias-free linears, weight `[steps, out, in]`.

    Used for the depth transformer's per-codebook weights: step `s` of an `[N, S, in]` input goes
    through linear `s`. All steps run as one batched GEMM instead of a Python loop of matmuls.
    """

    def __init__(
        self,
        num_steps: int,
        in_features: int,
        out_features: int,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.num_steps = num_steps
        self.weight = nn.Parameter(
            torch.empty(
                num_steps, out_features, in_features, device=device, dtype=dtype
            )
        )
        bound = 1.0 / math.sqrt(in_features)
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        """`x[..., S, in] -> [..., S, out]` using the first `S` weight sets."""
        return torch.einsum("...si,soi->...so", x, self.weight[: x.shape[-2]])

    def forward_shared(self, x: Tensor, num_steps: int | None = None) -> Tensor:
        """Same input for every step: `x[..., in] -> [..., S, out]` as a single GEMM."""
        w = self.weight[: num_steps or self.num_steps]
        return F.linear(x, w.flatten(0, 1)).unflatten(-1, w.shape[:2])

    def step(self, x: Tensor, step: int) -> Tensor:
        return F.linear(x, self.weight[step])


class PerStepFFN(nn.Module):
    """FFN with one weight set per depth step (Moshi's `weights_per_step` gating)."""

    def __init__(
        self,
        num_steps: int,
        dim: int,
        hidden: int,
        kind: str = "swiglu",
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.kind = kind
        width = 2 * hidden if kind == "swiglu" else hidden
        self.linear_in = MultiLinear(num_steps, dim, width, device=device, dtype=dtype)
        self.linear_out = MultiLinear(
            num_steps, hidden, dim, device=device, dtype=dtype
        )

    def forward(self, x: Tensor) -> Tensor:  # [N, S, dim]
        return self.linear_out(_activate(self.linear_in(x), self.kind))

    def step(self, x: Tensor, step: int) -> Tensor:  # [N, dim]
        return self.linear_out.step(
            _activate(self.linear_in.step(x, step), self.kind), step
        )


class MultiEmbedding(nn.Module):
    """Several embedding tables stored as one `[sum(cards), dim]` matrix.

    Token id `ZERO_TOKEN` (-1) embeds to exactly zero, as in Moshi's `ScaledEmbedding(zero_idx=-1)`.
    `summed` adds the embeddings of all streams in one fused `embedding_bag` call.
    """

    def __init__(self, cards: Sequence[int], dim: int, device=None, dtype=None) -> None:
        super().__init__()
        self.cards = tuple(cards)
        offsets = torch.tensor([0, *self.cards[:-1]], device=device).cumsum(0)
        self.register_buffer("offsets", offsets, persistent=False)
        self.weight = nn.Parameter(
            torch.randn(sum(self.cards), dim, device=device, dtype=dtype)
        )

    def _index(self, tokens: Tensor) -> tuple[Tensor, Tensor]:
        """`tokens[..., K]` -> flat table indices and the "real token" mask."""
        k = tokens.shape[-1]
        keep = tokens >= 0
        return tokens.clamp(min=0) + self.offsets[:k], keep

    def forward(self, tokens: Tensor) -> Tensor:
        """Per-stream embeddings: `tokens[..., K] -> [..., K, dim]` (stream k uses table k)."""
        idx, keep = self._index(tokens)
        emb = F.embedding(idx, self.weight)
        return emb * keep.unsqueeze(-1).to(emb.dtype)

    def summed(self, tokens: Tensor) -> Tensor:
        """Sum over streams: `tokens[..., K] -> [..., dim]`."""
        idx, keep = self._index(tokens)
        lead = idx.shape[:-1]
        out = F.embedding_bag(
            idx.reshape(-1, idx.shape[-1]),
            self.weight,
            mode="sum",
            per_sample_weights=keep.reshape(-1, keep.shape[-1]).to(self.weight.dtype),
        )
        return out.view(*lead, -1)

    def embed_stream(self, tokens: Tensor, stream: int) -> Tensor:
        """Embed `tokens[...]` with table `stream` only -> `[..., dim]`."""
        emb = F.embedding(tokens.clamp(min=0) + self.offsets[stream], self.weight)
        return emb * (tokens >= 0).unsqueeze(-1).to(emb.dtype)

    def reset_offsets(self) -> None:
        """Recompute the (non-persistent) offsets, e.g. after materializing from the meta device."""
        self.offsets = torch.tensor(
            [0, *self.cards[:-1]], device=self.weight.device
        ).cumsum(0)
