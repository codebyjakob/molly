"""Causal transformers with a parallel path (training, offline) and a streaming path (`step`).

* `Transformer`: shared weights across positions, RoPE, optional sliding window (`context`).
  Used for the 7B temporal transformer and for Mimi's encoder / decoder transformers.
* `DepthTransformer`: one weight set per position ("step"), no positional embedding, activations
  kept step-major `[S, N, D]` so every per-step projection is a plain batched GEMM. Used for
  the depformer that predicts the codebooks of a frame one after another.

Streaming state lives in explicit, preallocated caches (not hidden in modules), so a step has
static shapes and can be captured in a CUDA graph. `forward` never touches a cache, which keeps
it free of in-place updates and therefore a clean target for `torch.compile`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ..config import TransformerConfig
from .layers import FFN, LayerScale, make_norm
from .linear import Linear

Rope = tuple[Tensor, Tensor] | None


# ----------------------------------------------------------------------------------------- RoPE
def rope_tables(positions: Tensor, head_dim: int, max_period: float) -> tuple[Tensor, Tensor]:
    """cos/sin tables `[T, head_dim // 2]` (float32) for integer `positions[T]`."""
    freqs = torch.exp(
        torch.arange(head_dim // 2, device=positions.device, dtype=torch.float32)
        * (-math.log(max_period) * 2.0 / head_dim)
    )
    angles = positions.float()[:, None] * freqs
    return angles.cos(), angles.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate `x[..., T, D]` with interleaved (real, imag) pairs, as in Moshi; float32 math."""
    xr, xi = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((xr * cos - xi * sin, xr * sin + xi * cos), dim=-1).flatten(-2).to(x.dtype)


# ------------------------------------------------------------------------------------ KV cache
@dataclass
class KVCache:
    """Ring-buffer KV cache for all layers of one `Transformer`.

    `pos[c]` is the absolute position stored in slot `c` (-1 = empty). All layers write the
    same slots, so positions are tracked once per transformer instead of once per layer.
    `keep[b, c]` optionally hides slot `c` from batch row `b` alone: rows may then hold keys
    the others do not have yet (a note written to one conversation, `molly.notes`).
    """

    k: Tensor  # [L, B, H, C, Dh]
    v: Tensor
    pos: Tensor  # [C] long
    offset: Tensor  # [] long, absolute position of the next token (device side)
    window: int  # attention span; a key at distance >= window is invisible
    keep: Tensor | None = None  # [B, C] bool

    @property
    def capacity(self) -> int:
        return self.k.shape[3]

    def reset(self) -> None:
        self.pos.fill_(-1)
        self.offset.zero_()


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
        self.in_proj = Linear(dim, 3 * dim, device=device, dtype=dtype)
        self.out_proj = Linear(dim, dim, device=device, dtype=dtype)

    def _qkv(self, x: Tensor, rope: Rope) -> tuple[Tensor, Tensor, Tensor]:
        """`x[B, T, D]` -> q, k, v `[B, H, T, Dh]` (Moshi's `(p h d)` packing), RoPE on q and k."""
        qkv = self.in_proj(x).unflatten(-1, (3, self.num_heads, -1)).permute(2, 0, 3, 1, 4)
        if rope is None:
            return qkv.unbind(0)
        q, k = apply_rope(qkv[:2], *rope).unbind(0)  # one fused rotation for q and k
        return q, k, qkv[2]

    def _out(self, x: Tensor) -> Tensor:
        return self.out_proj(x.transpose(1, 2).flatten(2))

    def forward(self, x: Tensor, rope: Rope, mask: Tensor | None) -> Tensor:
        q, k, v = self._qkv(x, rope)
        # No mask means plain causal, which keeps SDPA on its flash-attention kernel.
        return self._out(F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None))

    def step(self, x: Tensor, rope: Rope, mask: Tensor, ck: Tensor, cv: Tensor, slots: Tensor) -> Tensor:
        """Attend over the ring `ck / cv [B, H, C, Dh]` and store the newest keys in `slots`."""
        q, k, v = self._qkv(x, rope)
        if x.shape[1] == 1:  # decode: write first, then attend over the (static-size) ring
            ck.index_copy_(2, slots, k)
            cv.index_copy_(2, slots, v)
            out = F.scaled_dot_product_attention(q, ck, cv, attn_mask=mask)
        else:  # chunk: attend over [ring ; chunk], then keep the newest entries in the ring
            keys, values = torch.cat((ck, k), dim=2), torch.cat((cv, v), dim=2)
            out = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask)
            n = slots.shape[0]
            ck.index_copy_(2, slots, k[:, :, -n:])
            cv.index_copy_(2, slots, v[:, :, -n:])
        return self._out(out)


class TransformerLayer(nn.Module):
    def __init__(self, cfg: TransformerConfig, device=None, dtype=None) -> None:
        super().__init__()
        kw = {"device": device, "dtype": dtype}
        self.attn_norm = make_norm(cfg.norm, cfg.dim, cfg.norm_eps, **kw)
        self.attn = Attention(cfg.dim, cfg.num_heads, **kw)
        self.ffn_norm = make_norm(cfg.norm, cfg.dim, cfg.norm_eps, **kw)
        self.ffn = FFN(cfg.dim, cfg.ffn_hidden, cfg.ffn, **kw)
        if cfg.layer_scale is None:
            self.attn_scale, self.ffn_scale = nn.Identity(), nn.Identity()
        else:
            self.attn_scale = LayerScale(cfg.dim, cfg.layer_scale, **kw)
            self.ffn_scale = LayerScale(cfg.dim, cfg.layer_scale, **kw)

    def forward(self, x: Tensor, rope: Rope, mask: Tensor | None) -> Tensor:
        x = x + self.attn_scale(self.attn(self.attn_norm(x), rope, mask))
        return x + self.ffn_scale(self.ffn(self.ffn_norm(x)))

    def step(self, x: Tensor, rope: Rope, mask: Tensor, *cache: Tensor) -> Tensor:
        x = x + self.attn_scale(self.attn.step(self.attn_norm(x), rope, mask, *cache))
        return x + self.ffn_scale(self.ffn(self.ffn_norm(x)))


class Transformer(nn.Module):
    """Stack of `TransformerLayer`s with shared RoPE tables and an optional KV cache."""

    def __init__(self, cfg: TransformerConfig, device=None, dtype=None) -> None:
        super().__init__()
        self.cfg = cfg
        self.layers = nn.ModuleList(TransformerLayer(cfg, device, dtype) for _ in range(cfg.num_layers))
        self.gradient_checkpointing = False

    # -- training / offline -------------------------------------------------------------------
    def forward(self, x: Tensor, start: int = 0, mask: Tensor | None = None) -> Tensor:
        """Full causal pass over `x[B, T, D]` (positions `start .. start+T-1`), no cache. `mask`
        (`[B, 1, T, T]` or `[T, T]` bool, True = attend) replaces the causal mask; it must be
        causal itself and leave every position a key to attend to."""
        T = x.shape[1]
        pos = torch.arange(start, start + T, device=x.device)
        rope = self._rope(pos)
        ctx = self.cfg.context
        # SDPA's flash kernel only takes `is_causal`; build a band mask only when it matters.
        if ctx is not None and T > ctx:
            window = _window_mask(pos, pos, ctx)
            mask = window if mask is None else mask & window
        for layer in self.layers:
            if self.gradient_checkpointing and torch.is_grad_enabled():
                x = checkpoint(layer, x, rope, mask, use_reentrant=False)
            else:
                x = layer(x, rope, mask)
        return x

    # -- streaming ----------------------------------------------------------------------------
    def init_cache(self, batch_size: int, capacity: int | None = None, device=None, dtype=None) -> KVCache:
        cfg = self.cfg
        norm = self.layers[0].attn_norm.weight
        device, dtype = device or norm.device, dtype or norm.dtype
        cap = capacity or cfg.context
        if cap is None:
            raise ValueError("a streaming cache needs a capacity (the model has no context)")
        shape = (cfg.num_layers, batch_size, cfg.num_heads, cap, cfg.head_dim)
        return KVCache(
            k=torch.zeros(shape, device=device, dtype=dtype),
            v=torch.zeros(shape, device=device, dtype=dtype),
            pos=torch.full((cap,), -1, device=device, dtype=torch.long),
            offset=torch.zeros((), device=device, dtype=torch.long),
            window=min(cap, cfg.context or cap),
        )

    def step(self, x: Tensor, cache: KVCache) -> Tensor:
        """Stream `x[B, T, D]` through the cache. `T == 1` is the static-shape decode path."""
        T = x.shape[1]
        q_pos = cache.offset + torch.arange(T, device=x.device)
        keep = min(T, cache.capacity)  # only the newest `capacity` positions survive in the ring
        slots = q_pos[-keep:].remainder(cache.capacity)
        if T == 1:
            cache.pos.index_copy_(0, slots, q_pos)
            mask = _window_mask(q_pos, cache.pos, cache.window)
            if cache.keep is not None:  # a slot the stream itself writes is every row's
                cache.keep.index_fill_(1, slots, True)
                mask = mask & cache.keep[:, None, None, :]
        else:
            mask = _window_mask(q_pos, torch.cat((cache.pos, q_pos)), cache.window)
            if cache.keep is not None:
                mask = mask & F.pad(cache.keep, (0, T), value=True)[:, None, None, :]
        rope = self._rope(q_pos)
        for i, layer in enumerate(self.layers):
            x = layer.step(x, rope, mask, cache.k[i], cache.v[i], slots)
        if T > 1:
            cache.pos.index_copy_(0, slots, q_pos[-keep:])
            if cache.keep is not None:
                cache.keep.index_fill_(1, slots, True)
        cache.offset.add_(T)
        return x

    def _rope(self, pos: Tensor) -> Rope:
        if not self.cfg.rope:
            return None
        return rope_tables(pos, self.cfg.head_dim, self.cfg.max_period)


# ---------------------------------------------------------------------------- depth transformer
class DepthAttention(nn.Module):
    def __init__(self, num_steps: int, dim: int, num_heads: int, device=None, dtype=None) -> None:
        super().__init__()
        self.num_heads = num_heads
        kw = {"num_steps": num_steps, "device": device, "dtype": dtype}
        self.in_proj = Linear(dim, 3 * dim, **kw)
        self.out_proj = Linear(dim, dim, **kw)

    def forward(self, x: Tensor) -> Tensor:
        """Step-major `x[S, N, D]`, causal over the steps."""
        S, N, D = x.shape
        q, k, v = self.in_proj(x).view(S, N, 3, self.num_heads, -1).permute(2, 1, 3, 0, 4)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # [N, H, S, Dh]
        return self.out_proj(out.permute(2, 0, 1, 3).reshape(S, N, D))

    def step(self, x: Tensor, s: int, ck: Tensor, cv: Tensor) -> Tensor:
        """Step `s` for `x[B, D]` against the cache `ck / cv [B, H, S, Dh]`."""
        q, k, v = self.in_proj.step(x, s).view(x.shape[0], 1, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        ck[:, :, s : s + 1] = k
        cv[:, :, s : s + 1] = v
        out = F.scaled_dot_product_attention(q, ck[:, :, : s + 1], cv[:, :, : s + 1])
        return self.out_proj.step(out.flatten(1), s)


class DepthLayer(nn.Module):
    def __init__(self, cfg: TransformerConfig, num_steps: int, device=None, dtype=None) -> None:
        super().__init__()
        kw = {"device": device, "dtype": dtype}
        self.attn_norm = make_norm(cfg.norm, cfg.dim, cfg.norm_eps, **kw)
        self.attn = DepthAttention(num_steps, cfg.dim, cfg.num_heads, **kw)
        self.ffn_norm = make_norm(cfg.norm, cfg.dim, cfg.norm_eps, **kw)
        self.ffn = FFN(cfg.dim, cfg.ffn_hidden, cfg.ffn, num_steps=num_steps, **kw)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.attn_norm(x))
        return x + self.ffn(self.ffn_norm(x))

    def step(self, x: Tensor, s: int, ck: Tensor, cv: Tensor) -> Tensor:
        x = x + self.attn.step(self.attn_norm(x), s, ck, cv)
        return x + self.ffn.step(self.ffn_norm(x), s)


class DepthTransformer(nn.Module):
    """Transformer over the codebook axis of one frame, with per-step weights."""

    def __init__(self, cfg: TransformerConfig, num_steps: int, device=None, dtype=None) -> None:
        super().__init__()
        if cfg.rope or cfg.layer_scale is not None:
            raise ValueError("the depth transformer uses neither RoPE nor layer scale")
        self.cfg = cfg
        self.num_steps = num_steps
        self.layers = nn.ModuleList(DepthLayer(cfg, num_steps, device, dtype) for _ in range(cfg.num_layers))
        self.gradient_checkpointing = False

    def forward(self, x: Tensor) -> Tensor:
        """Step-major `x[S, N, D]` for the first `S <= num_steps` steps, all in parallel."""
        for layer in self.layers:
            if self.gradient_checkpointing and torch.is_grad_enabled():
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        return x

    def init_cache(self, batch_size: int, num_steps: int | None = None) -> tuple[Tensor, Tensor]:
        cfg = self.cfg
        norm = self.layers[0].attn_norm.weight
        shape = (cfg.num_layers, batch_size, cfg.num_heads, num_steps or self.num_steps, cfg.head_dim)
        kw = {"device": norm.device, "dtype": norm.dtype}
        return torch.zeros(shape, **kw), torch.zeros(shape, **kw)

    def step(self, x: Tensor, s: int, cache: tuple[Tensor, Tensor]) -> Tensor:
        """Run step `s` for `x[B, D]`; steps must be taken in order 0, 1, ... within a frame."""
        ck, cv = cache
        for i, layer in enumerate(self.layers):
            x = layer.step(x, s, ck[i], cv[i])
        return x
