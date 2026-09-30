"""Causal transformers with parallel (training), prefill and single-step (streaming) paths.

Two flavours:

* `Transformer`: shared weights across positions, RoPE, optional sliding window (`context`).
  Used for the 7B temporal transformer and for Mimi's encoder/decoder transformers.
* `DepthTransformer`: one weight set per position ("step") and no positional embedding.
  Used for the depformer that predicts the codebooks of a frame one after another.

Streaming state lives in explicit, preallocated `KVState` objects (not hidden in modules), so a
single-token step has static shapes and can be captured in a CUDA graph.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ..config import TransformerConfig
from .layers import FFN, LayerScale, MultiLinear, PerStepFFN, make_norm


# ----------------------------------------------------------------------------------------- RoPE
def rope_tables(
    positions: Tensor, head_dim: int, max_period: float
) -> tuple[Tensor, Tensor]:
    """cos/sin tables `[T, head_dim // 2]` (float32) for integer `positions[T]`."""
    freqs = torch.exp(
        torch.arange(head_dim // 2, device=positions.device, dtype=torch.float32)
        * (-math.log(max_period) * 2.0 / head_dim)
    )
    angles = positions.float()[:, None] * freqs
    return angles.cos(), angles.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate `x[B, H, T, D]` with interleaved (real, imag) pairs, as in Moshi."""
    xf = x.float().unflatten(-1, (-1, 2))
    xr, xi = xf[..., 0], xf[..., 1]
    out = torch.stack((xr * cos - xi * sin, xr * sin + xi * cos), dim=-1)
    return out.flatten(-2).to(x.dtype)


# ------------------------------------------------------------------------------------ KV state
@dataclass
class KVState:
    """Ring-buffer KV cache for all layers of one `Transformer`.

    `slot_pos[c]` is the absolute position stored in slot `c` (-1 = empty). All layers write the
    same slots, so positions are tracked once per transformer instead of once per layer.
    """

    k: Tensor  # [L, B, H, C, Dh]
    v: Tensor
    slot_pos: Tensor  # [C] long
    offset: Tensor  # [] long, absolute position of the next token (device side)
    window: int  # attention span; a key at distance >= window is invisible

    @property
    def capacity(self) -> int:
        return self.k.shape[3]

    def reset(self) -> None:
        self.slot_pos.fill_(-1)
        self.offset.zero_()


def _split_heads(qkv: Tensor, num_heads: int) -> tuple[Tensor, Tensor, Tensor]:
    """`[B, T, 3*D] -> 3 x [B, H, T, Dh]` with Moshi's `(p h d)` packing."""
    q, k, v = qkv.unflatten(-1, (3, num_heads, -1)).permute(2, 0, 3, 1, 4).unbind(0)
    return q, k, v


def _merge_heads(x: Tensor) -> Tensor:
    return x.transpose(1, 2).flatten(2)


def _window_mask(q_pos: Tensor, k_pos: Tensor, window: int | None) -> Tensor:
    """Boolean `[Tq, Tk]` mask: causal, valid keys only, inside the sliding window."""
    delta = q_pos[:, None] - k_pos[None, :]
    mask = (k_pos[None, :] >= 0) & (delta >= 0)
    if window is not None:
        mask &= delta < window
    return mask


# --------------------------------------------------------------------------------------- layers
class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int, device=None, dtype=None) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.in_proj = nn.Linear(dim, 3 * dim, bias=False, device=device, dtype=dtype)
        self.out_proj = nn.Linear(dim, dim, bias=False, device=device, dtype=dtype)

    def forward(
        self,
        x: Tensor,
        rope: tuple[Tensor, Tensor] | None,
        mask: Tensor | None,
        cache=None,
    ) -> Tensor:
        """`cache = (k_ring, v_ring, slots, decode)`; see `Transformer.step`."""
        q, k, v = _split_heads(self.in_proj(x), self.num_heads)
        if rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        if (
            cache is None
        ):  # parallel path; no mask means plain causal (flash-attention eligible)
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=mask is None
            )
        else:
            ck, cv, slots, decode = cache
            if (
                decode
            ):  # one token: write its slot first, then attend over the whole ring
                ck.index_copy_(2, slots, k)
                cv.index_copy_(2, slots, v)
                out = F.scaled_dot_product_attention(q, ck, cv, attn_mask=mask)
            else:  # chunk: attend over [ring ; chunk], then keep the newest entries in the ring
                keys, values = torch.cat((ck, k), dim=2), torch.cat((cv, v), dim=2)
                out = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask)
                n = slots.shape[0]
                ck.index_copy_(2, slots, k[:, :, -n:])
                cv.index_copy_(2, slots, v[:, :, -n:])
        return self.out_proj(_merge_heads(out))


class TransformerLayer(nn.Module):
    def __init__(self, cfg: TransformerConfig, device=None, dtype=None) -> None:
        super().__init__()
        kw = dict(device=device, dtype=dtype)
        self.attn_norm = make_norm(cfg.norm, cfg.dim, cfg.norm_eps, **kw)
        self.attn = Attention(cfg.dim, cfg.num_heads, **kw)
        self.ffn_norm = make_norm(cfg.norm, cfg.dim, cfg.norm_eps, **kw)
        self.ffn = FFN(cfg.dim, cfg.ffn_hidden, cfg.ffn, **kw)
        if cfg.layer_scale is None:
            self.attn_scale, self.ffn_scale = nn.Identity(), nn.Identity()
        else:
            self.attn_scale = LayerScale(cfg.dim, cfg.layer_scale, **kw)
            self.ffn_scale = LayerScale(cfg.dim, cfg.layer_scale, **kw)

    def forward(self, x: Tensor, rope, mask, cache=None) -> Tensor:
        x = x + self.attn_scale(self.attn(self.attn_norm(x), rope, mask, cache))
        return x + self.ffn_scale(self.ffn(self.ffn_norm(x)))


class Transformer(nn.Module):
    """Stack of `TransformerLayer`s with shared RoPE tables and an optional KV state."""

    def __init__(self, cfg: TransformerConfig, device=None, dtype=None) -> None:
        super().__init__()
        self.cfg = cfg
        self.layers = nn.ModuleList(
            TransformerLayer(cfg, device, dtype) for _ in range(cfg.num_layers)
        )
        self.gradient_checkpointing = False

    # -- training / offline -------------------------------------------------------------------
    def forward(self, x: Tensor, start: int = 0) -> Tensor:
        """Full causal pass over `x[B, T, D]` (positions `start .. start+T-1`), no cache."""
        T = x.shape[1]
        pos = torch.arange(start, start + T, device=x.device)
        rope = self._rope(pos)
        ctx = self.cfg.context
        # SDPA's flash / mem-efficient kernels only take `is_causal`; build a band only when needed.
        mask = None if ctx is None or T <= ctx else _window_mask(pos, pos, ctx)
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                x = checkpoint(layer, x, rope, mask, use_reentrant=False)
            else:
                x = layer(x, rope, mask)
        return x

    # -- streaming ----------------------------------------------------------------------------
    def init_state(
        self, batch_size: int, capacity: int | None = None, device=None, dtype=None
    ) -> KVState:
        cfg = self.cfg
        p = next(self.parameters())
        device, dtype = device or p.device, dtype or p.dtype
        cap = capacity or cfg.context
        if cap is None:
            raise ValueError(
                "a streaming cache needs a capacity (the model has no context)"
            )
        shape = (cfg.num_layers, batch_size, cfg.num_heads, cap, cfg.head_dim)
        return KVState(
            k=torch.zeros(shape, device=device, dtype=dtype),
            v=torch.zeros(shape, device=device, dtype=dtype),
            slot_pos=torch.full((cap,), -1, device=device, dtype=torch.long),
            offset=torch.zeros((), device=device, dtype=torch.long),
            window=min(cap, cfg.context or cap),
        )

    def step(self, x: Tensor, state: KVState) -> Tensor:
        """Stream `x[B, T, D]` through the cache. `T == 1` is the static-shape decode path."""
        T = x.shape[1]
        decode = T == 1
        q_pos = state.offset + torch.arange(T, device=x.device)
        keep = min(
            T, state.capacity
        )  # only the newest `capacity` positions survive in the ring
        slots = q_pos[-keep:].remainder(state.capacity)
        if decode:
            state.slot_pos.index_copy_(0, slots, q_pos)
            mask = _window_mask(q_pos, state.slot_pos, state.window)
        else:
            mask = _window_mask(q_pos, torch.cat((state.slot_pos, q_pos)), state.window)
        rope = self._rope(q_pos)
        for i, layer in enumerate(self.layers):
            x = layer(x, rope, mask, (state.k[i], state.v[i], slots, decode))
        if not decode:
            state.slot_pos.index_copy_(0, slots, q_pos[-keep:])
        state.offset.add_(T)
        return x

    def _rope(self, pos: Tensor) -> tuple[Tensor, Tensor] | None:
        if not self.cfg.rope:
            return None
        return rope_tables(pos, self.cfg.head_dim, self.cfg.max_period)


# ---------------------------------------------------------------------------- depth transformer
class DepthAttention(nn.Module):
    def __init__(
        self, num_steps: int, dim: int, num_heads: int, device=None, dtype=None
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.in_proj = MultiLinear(num_steps, dim, 3 * dim, device=device, dtype=dtype)
        self.out_proj = MultiLinear(num_steps, dim, dim, device=device, dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:  # [N, S, D], causal over S
        q, k, v = _split_heads(self.in_proj(x), self.num_heads)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out_proj(_merge_heads(out))

    def step(self, x: Tensor, s: int, ck: Tensor, cv: Tensor) -> Tensor:  # x [N, D]
        q, k, v = _split_heads(self.in_proj.step(x, s)[:, None], self.num_heads)
        ck[:, :, s : s + 1] = k
        cv[:, :, s : s + 1] = v
        out = F.scaled_dot_product_attention(q, ck[:, :, : s + 1], cv[:, :, : s + 1])
        return self.out_proj.step(_merge_heads(out)[:, 0], s)


class DepthLayer(nn.Module):
    def __init__(
        self, cfg: TransformerConfig, num_steps: int, device=None, dtype=None
    ) -> None:
        super().__init__()
        kw = dict(device=device, dtype=dtype)
        self.attn_norm = make_norm(cfg.norm, cfg.dim, cfg.norm_eps, **kw)
        self.attn = DepthAttention(num_steps, cfg.dim, cfg.num_heads, **kw)
        self.ffn_norm = make_norm(cfg.norm, cfg.dim, cfg.norm_eps, **kw)
        self.ffn = PerStepFFN(num_steps, cfg.dim, cfg.ffn_hidden, cfg.ffn, **kw)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.attn_norm(x))
        return x + self.ffn(self.ffn_norm(x))

    def step(self, x: Tensor, s: int, ck: Tensor, cv: Tensor) -> Tensor:
        x = x + self.attn.step(self.attn_norm(x), s, ck, cv)
        return x + self.ffn.step(self.ffn_norm(x), s)


class DepthTransformer(nn.Module):
    """Transformer over the codebook axis of one frame, with per-step weights."""

    def __init__(
        self, cfg: TransformerConfig, num_steps: int, device=None, dtype=None
    ) -> None:
        super().__init__()
        if cfg.rope or cfg.layer_scale is not None:
            raise ValueError("the depth transformer uses neither RoPE nor layer scale")
        self.cfg = cfg
        self.num_steps = num_steps
        self.layers = nn.ModuleList(
            DepthLayer(cfg, num_steps, device, dtype) for _ in range(cfg.num_layers)
        )
        self.gradient_checkpointing = False

    def forward(self, x: Tensor) -> Tensor:
        """`x[N, S, D]` for the first `S <= num_steps` steps, all in parallel."""
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        return x

    def init_cache(
        self, batch_size: int, device=None, dtype=None
    ) -> tuple[Tensor, Tensor]:
        cfg = self.cfg
        p = next(self.parameters())
        shape = (
            cfg.num_layers,
            batch_size,
            cfg.num_heads,
            self.num_steps,
            cfg.head_dim,
        )
        kw = dict(device=device or p.device, dtype=dtype or p.dtype)
        return torch.zeros(shape, **kw), torch.zeros(shape, **kw)

    def step(self, x: Tensor, s: int, cache: tuple[Tensor, Tensor]) -> Tensor:
        """Run step `s` for `x[N, D]`; steps must be taken in order 0, 1, ... within a frame."""
        ck, cv = cache
        for i, layer in enumerate(self.layers):
            x = layer.step(x, s, ck[i], cv[i])
        return x
