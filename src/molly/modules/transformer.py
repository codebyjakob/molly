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
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ..config import TransformerConfig
from .layers import FFN, LayerScale, make_norm
from .linear import Linear

Rope = tuple[Tensor, Tensor] | None
Hook = Callable[[int, Tensor], Tensor]  # (layer index, its input) -> its new input
SpeakerKV = tuple[Tensor, Tensor, Tensor | None, Tensor, Tensor, Tensor, Tensor, Tensor | None]
KVProvider = Callable[[int], SpeakerKV | None]  # layer index -> speaker KV tensors (or None)


# ----------------------------------------------------------------------------------------- RoPE
def rope_tables(positions: Tensor, head_dim: int, max_period: float) -> tuple[Tensor, Tensor]:
    """cos / sin tables `[T, head_dim // 2]` (float32) for integer `positions[T]`."""
    exponents = torch.arange(head_dim // 2, device=positions.device, dtype=torch.float32) * 2.0 / head_dim
    angles = positions.float()[:, None] * torch.exp(-math.log(max_period) * exponents)
    return angles.cos(), angles.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate `x[..., T, D]` with interleaved (real, imag) pairs, as in Moshi; float32 math."""
    real, imag = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1).flatten(-2).to(x.dtype)


# ------------------------------------------------------------------------------------ KV cache
@dataclass
class KVCache:
    """Ring-buffer KV cache for all layers of one `Transformer`.

    `pos[c]` is the absolute position stored in slot `c` (-1 = empty). All layers write the
    same slots, so positions are tracked once per transformer instead of once per layer.
    """

    k: Tensor  # [L, B, H, C, Dh]
    v: Tensor
    pos: Tensor  # [C] long
    offset: Tensor  # [] long, absolute position of the next token (device side)
    window: int  # attention span; a key at distance >= window is invisible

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


def _speaker_kv_attend(
    q_raw: Tensor, out: Tensor, spk_kv: SpeakerKV, want_stats: bool = False
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """Zero-initialized gated Prefix-KV attention over M speaker tokens using pre-RoPE queries `q_raw[B, H, T, Dh]`.

    `spk_kv = (k_spk, v_spk, slot_idx, heard, null_bias, logit_scale, gate[, k_null])`:
    - Streaming (`slot_idx is None`): `k_spk, v_spk [B, H_kv, M, Dh]`, `heard [B, T]`.
    - Parallel training (`slot_idx [B, T, M]`): `k_spk, v_spk [B, H_kv, U*M, Dh]`, `heard [B, T]`.
    - Optional query-conditioned null key `k_null [H, Dh]`: adds `scale * <q_norm, k_null>` to `null_bias`,
      letting heads conditionally route non-voice / abstention queries to the null sink while staying
      exactly equivalent to base at step 0 (`k_null = 0`, `gate = 0`).
    """
    k_spk, v_spk, slot_idx, heard, null_bias, logit_scale, gate, *rest = spk_kv
    k_null = rest[0] if rest else None
    B, H, T, Dh = q_raw.shape
    H_kv = k_spk.shape[1]
    G = H // H_kv
    q_norm = F.rms_norm(q_raw.float(), (Dh,), eps=1e-5)
    k_norm = F.rms_norm(k_spk.float(), (Dh,), eps=1e-5)
    scale = logit_scale.float().clamp(max=math.log(16.0)).exp() * (Dh**-0.5)
    scale_view = scale.view(1, H_kv, G, 1, 1)
    nb = null_bias.float().view(1, H_kv, G, 1, 1).expand(B, H_kv, G, T, 1)
    if k_null is not None:
        qn_g = q_norm.view(B, H_kv, G, T, Dh)
        nb = nb + (qn_g * k_null.float().view(1, H_kv, G, 1, Dh)).sum(-1, keepdim=True) * scale_view
    if slot_idx is None:
        qg = q_norm.view(B, H_kv, G, T, Dh)
        scores = torch.einsum("bhgtd,bhmd->bhgtm", qg, k_norm) * scale_view
        w = torch.softmax(torch.cat((scores, nb), dim=-1), dim=-1)[..., :-1]
        w = w * heard[:, None, None, :, None].float()
        spk_out = torch.einsum("bhgtm,bhmd->bhgtd", w, v_spk.float()).reshape(B, H, T, Dh)
    else:
        M, UM = slot_idx.shape[-1], k_norm.shape[2]
        dtype = q_raw.dtype
        qg = q_norm.to(dtype).view(B, H_kv, G * T, Dh)
        all_scores = torch.matmul(qg, k_norm.to(dtype).transpose(-1, -2)).view(B, H_kv, G, T, UM)
        si = slot_idx[:, None, None, :, :].expand(B, H_kv, G, T, M)
        scores = all_scores.gather(-1, si).float() * scale_view
        w = torch.softmax(torch.cat((scores, nb), dim=-1), dim=-1)[..., :-1]
        w = w * heard[:, None, None, :, None].float()
        w_full = torch.zeros(B, H_kv, G, T, UM, device=q_raw.device, dtype=dtype)
        w_full.scatter_(-1, si, w.to(dtype))
        spk_out = torch.matmul(w_full.view(B, H_kv, G * T, UM), v_spk.to(dtype)).view(B, H, T, Dh).float()
    delta = torch.tanh(gate.float()).view(1, H, 1, 1) * spk_out
    merged = out + delta.to(out.dtype)
    if not want_stats:
        return merged, None, None
    # Mean speaker attention mass across heads [B, T] (kept differentiable for optional null-sink
    # sparsity regularization; callers detach when logging), and relative head-output delta norm [B, T].
    mass = w.sum(-1).reshape(B, H, T).mean(1)
    d_norm = delta.detach().transpose(1, 2).flatten(2).norm(dim=-1)
    o_norm = out.detach().float().transpose(1, 2).flatten(2).norm(dim=-1).clamp(min=1e-6)
    return merged, mass, d_norm / o_norm


# ------------------------------------------------------------------------- temporal transformer
class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int, device=None, dtype=None) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.in_proj = Linear(dim, 3 * dim, device=device, dtype=dtype)
        self.out_proj = Linear(dim, dim, device=device, dtype=dtype)

    def _qkv_raw(self, x: Tensor, rope: Rope) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """`x[B, T, D]` -> `q_raw, q, k, v [B, H, T, Dh]` (Moshi's `(p h d)` packing); RoPE on q and k only."""
        qkv = self.in_proj(x).unflatten(-1, (3, self.num_heads, -1)).permute(2, 0, 3, 1, 4)
        q_raw = qkv[0]
        if rope is None:
            return q_raw, q_raw, qkv[1], qkv[2]
        q, k = apply_rope(qkv[:2], *rope).unbind(0)  # one fused rotation for q and k
        return q_raw, q, k, qkv[2]

    def _qkv(self, x: Tensor, rope: Rope) -> tuple[Tensor, Tensor, Tensor]:
        """`x[B, T, D]` -> q, k, v `[B, H, T, Dh]` (Moshi's `(p h d)` packing), RoPE on q and k."""
        _, q, k, v = self._qkv_raw(x, rope)
        return q, k, v

    def _out(self, x: Tensor) -> Tensor:
        return self.out_proj(x.transpose(1, 2).flatten(2))

    def forward(
        self, x: Tensor, rope: Rope, mask: Tensor | None, spk_kv: SpeakerKV | None = None, want_stats: bool = False
    ) -> Tensor | tuple[Tensor, Tensor | None, Tensor | None]:
        q_raw, q, k, v = self._qkv_raw(x, rope)
        # No mask means plain causal, which keeps SDPA on its flash-attention kernel.
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        if spk_kv is not None:
            out, mass, rel = _speaker_kv_attend(q_raw, out, spk_kv, want_stats)
            if want_stats:
                return self._out(out), mass, rel
        return self._out(out)

    def step(
        self,
        x: Tensor,
        rope: Rope,
        mask: Tensor,
        ck: Tensor,
        cv: Tensor,
        slots: Tensor,
        spk_kv: SpeakerKV | None = None,
    ) -> Tensor:
        """Attend over the ring `ck / cv [B, H, C, Dh]` and store the newest keys in `slots`."""
        q_raw, q, k, v = self._qkv_raw(x, rope)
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
        if spk_kv is not None:
            out, _, _ = _speaker_kv_attend(q_raw, out, spk_kv, want_stats=False)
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

    def forward(
        self,
        x: Tensor,
        rope: Rope,
        mask: Tensor | None,
        k_spk: Tensor | None = None,
        v_spk: Tensor | None = None,
        slot_idx: Tensor | None = None,
        heard: Tensor | None = None,
        null_bias: Tensor | None = None,
        logit_scale: Tensor | None = None,
        gate: Tensor | None = None,
        k_null: Tensor | None = None,
        want_stats: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor | None, Tensor | None]:
        spk_kv = None if k_spk is None else (k_spk, v_spk, slot_idx, heard, null_bias, logit_scale, gate, k_null)
        attn_out = self.attn(self.attn_norm(x), rope, mask, spk_kv, want_stats)
        if want_stats and spk_kv is not None:
            a, mass, rel = attn_out
            x = x + self.attn_scale(a)
            return x + self.ffn_scale(self.ffn(self.ffn_norm(x))), mass, rel
        x = x + self.attn_scale(attn_out)
        return x + self.ffn_scale(self.ffn(self.ffn_norm(x)))

    def step(self, x: Tensor, rope: Rope, mask: Tensor, *cache: Tensor, spk_kv: SpeakerKV | None = None) -> Tensor:
        x = x + self.attn_scale(self.attn.step(self.attn_norm(x), rope, mask, *cache, spk_kv=spk_kv))
        return x + self.ffn_scale(self.ffn(self.ffn_norm(x)))


class Transformer(nn.Module):
    """Stack of `TransformerLayer`s with shared RoPE tables and an optional KV cache."""

    def __init__(self, cfg: TransformerConfig, device=None, dtype=None) -> None:
        super().__init__()
        self.cfg = cfg
        self.layers = nn.ModuleList(TransformerLayer(cfg, device, dtype) for _ in range(cfg.num_layers))
        self.gradient_checkpointing = False

    def forward(
        self,
        x: Tensor,
        hook: Hook | None = None,
        start: int = 0,
        kv: KVProvider | None = None,
        record_kv: Callable[[Tensor, Tensor], None] | None = None,
    ) -> Tensor:
        """Full causal pass over `x[B, T, D]` (positions `0 .. T-1`), no cache. `hook(i, x)` may
        change the input of every layer `i` (e.g. the voice embedding's FiLM). `kv(i)` may return
        speaker KV tensors for layer `i`'s self-attention. `start`: `x` is the input of that layer
        (a pass resumed there), and the layers below it do not run."""
        T = x.shape[1]
        pos = torch.arange(T, device=x.device)
        rope = self._rope(pos)
        ctx = self.cfg.context
        # SDPA's flash kernel only takes `is_causal`; build a band mask only when it matters.
        mask = None if ctx is None or T <= ctx else _window_mask(pos, pos, ctx)
        want_stats = record_kv is not None
        for i, layer in enumerate(self.layers):
            if i < start:
                continue
            if hook is not None:
                x = hook(i, x)
            spk_kv = None if kv is None else kv(i)
            if spk_kv is None:
                if self.gradient_checkpointing and torch.is_grad_enabled():
                    x = checkpoint(layer, x, rope, mask, use_reentrant=False)
                else:
                    x = layer(x, rope, mask)
            else:
                if self.gradient_checkpointing and torch.is_grad_enabled():
                    out = checkpoint(layer, x, rope, mask, *spk_kv, want_stats, use_reentrant=False)
                else:
                    out = layer(x, rope, mask, *spk_kv, want_stats)
                if want_stats:
                    x, mass, rel = out
                    record_kv(mass, rel)
                else:
                    x = out
        return x

    def init_cache(self, batch_size: int, capacity: int | None = None) -> KVCache:
        cfg, like = self.cfg, self.layers[0].attn_norm.weight
        capacity = capacity or cfg.context
        if capacity is None:
            raise ValueError("a streaming cache needs a capacity (the model has no context)")
        shape = (cfg.num_layers, batch_size, cfg.num_heads, capacity, cfg.head_dim)
        return KVCache(
            k=like.new_zeros(shape),
            v=like.new_zeros(shape),
            pos=torch.full((capacity,), -1, device=like.device, dtype=torch.long),
            offset=torch.zeros((), device=like.device, dtype=torch.long),
            window=min(capacity, cfg.context or capacity),
        )

    def step(self, x: Tensor, cache: KVCache, hook: Hook | None = None, kv: KVProvider | None = None) -> Tensor:
        """Stream `x[B, T, D]` through the cache. `T == 1` is the static-shape decode path."""
        T = x.shape[1]
        q_pos = cache.offset + torch.arange(T, device=x.device)
        keep = min(T, cache.capacity)  # only the newest `capacity` positions survive in the ring
        slots = q_pos[-keep:].remainder(cache.capacity)
        if T == 1:
            cache.pos.index_copy_(0, slots, q_pos)
            mask = _window_mask(q_pos, cache.pos, cache.window)
        else:
            mask = _window_mask(q_pos, torch.cat((cache.pos, q_pos)), cache.window)
        rope = self._rope(q_pos)
        for i, layer in enumerate(self.layers):
            if hook is not None:
                x = hook(i, x)
            spk_kv = None if kv is None else kv(i)
            x = layer.step(x, rope, mask, cache.k[i], cache.v[i], slots, spk_kv=spk_kv)
        if T > 1:
            cache.pos.index_copy_(0, slots, q_pos[-keep:])
        cache.offset.add_(T)
        return x

    def _rope(self, pos: Tensor) -> Rope:
        return rope_tables(pos, self.cfg.head_dim, self.cfg.max_period) if self.cfg.rope else None


# ---------------------------------------------------------------------------- depth transformer
DepthCache = tuple[Tensor, Tensor]  # keys / values of every layer and step: [L, B, H, S, Dh] each


class DepthAttention(nn.Module):
    def __init__(self, num_steps: int, dim: int, num_heads: int, device=None, dtype=None) -> None:
        super().__init__()
        self.num_heads = num_heads
        kw = {"num_steps": num_steps, "device": device, "dtype": dtype}
        self.in_proj = Linear(dim, 3 * dim, **kw)
        self.out_proj = Linear(dim, dim, **kw)

    def forward(self, x: Tensor, step: int = 0, cache: tuple[Tensor, Tensor] | None = None) -> Tensor:
        """Step-major `x[S, N, D]` of steps `step ..`, causal over the steps. Streaming passes one
        step at a time with this layer's `cache` (`ck / cv [N, H, num_steps, Dh]`), which holds
        the keys of the steps before it."""
        S, N, D = x.shape
        q, k, v = self.in_proj(x, step).view(S, N, 3, self.num_heads, -1).permute(2, 1, 3, 0, 4)  # [N, H, S, Dh]
        if cache is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            ck, cv = cache
            ck[:, :, step : step + S] = k
            cv[:, :, step : step + S] = v
            out = F.scaled_dot_product_attention(q, ck[:, :, : step + S], cv[:, :, : step + S])
        return self.out_proj(out.permute(2, 0, 1, 3).reshape(S, N, D), step)


class DepthLayer(nn.Module):
    def __init__(self, cfg: TransformerConfig, num_steps: int, device=None, dtype=None) -> None:
        super().__init__()
        kw = {"device": device, "dtype": dtype}
        self.attn_norm = make_norm(cfg.norm, cfg.dim, cfg.norm_eps, **kw)
        self.attn = DepthAttention(num_steps, cfg.dim, cfg.num_heads, **kw)
        self.ffn_norm = make_norm(cfg.norm, cfg.dim, cfg.norm_eps, **kw)
        self.ffn = FFN(cfg.dim, cfg.ffn_hidden, cfg.ffn, num_steps=num_steps, **kw)

    def forward(self, x: Tensor, step: int = 0, cache: tuple[Tensor, Tensor] | None = None) -> Tensor:
        x = x + self.attn(self.attn_norm(x), step, cache)
        return x + self.ffn(self.ffn_norm(x), step)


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

    def init_cache(self, batch_size: int, num_steps: int | None = None) -> DepthCache:
        cfg, like = self.cfg, self.layers[0].attn_norm.weight
        shape = (cfg.num_layers, batch_size, cfg.num_heads, num_steps or self.num_steps, cfg.head_dim)
        return like.new_zeros(shape), like.new_zeros(shape)

    def step(self, x: Tensor, s: int, cache: DepthCache) -> Tensor:
        """Step `s` of `x[1, B, D]`; steps run in order 0, 1, ... within a frame."""
        ck, cv = cache
        for i, layer in enumerate(self.layers):
            x = layer(x, s, (ck[i], cv[i]))
        return x
