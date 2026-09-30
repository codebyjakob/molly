"""Moshi / PersonaPlex multi-stream language model.

Per 80 ms frame the model reads one row of `K = 17` tokens (text, 8 agent codebooks, 8 user
codebooks), sums their embeddings and runs the 7B *temporal* transformer over frames. From the
temporal state of step `t` it predicts:

* the text token of step `t` (linear head), then
* the audio codebooks of step `t` one after another with the small *depth* transformer, each
  step conditioned on the token of the previous stream (text for the first codebook).

Acoustic codebooks are delayed by one step relative to text and the semantic codebook, so a
"step" (delayed domain) and a "frame" (aligned domain) differ for those streams. The model owns
that bookkeeping: callers always pass *aligned* codes.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .config import ZERO_TOKEN, LMConfig
from .modules.layers import MultiEmbedding, MultiLinear, RMSNorm
from .modules.transformer import DepthTransformer, KVState, Transformer


# ------------------------------------------------------------------------------ delay patterns
def delay_codes(codes: Tensor, delays: Tensor, fill: Tensor) -> Tensor:
    """Aligned `codes[B, K, T]` -> delayed: `out[:, s, t] = codes[:, s, t - d_s]`, `fill[s]` before."""
    B, K, T = codes.shape
    src = torch.arange(T, device=codes.device)[None, :] - delays[:, None]  # [K, T]
    out = codes.gather(2, src.clamp(min=0).expand(B, K, T))
    return torch.where(src >= 0, out, fill.view(1, K, 1).to(codes.dtype))


def undelay(x: Tensor, delays: Tensor, dim: int = 2) -> tuple[Tensor, Tensor]:
    """Inverse of `delay_codes` along `dim` for any tensor `[B, K, T, ...]`.

    Returns the aligned tensor and a `[K, T]` validity mask (the last `d_s` frames of stream `s`
    have no step inside the window).
    """
    K, T = x.shape[1], x.shape[dim]
    src = torch.arange(T, device=x.device)[None, :] + delays[:, None]  # [K, T]
    index = src.clamp(max=T - 1)
    shape = [1] * x.dim()
    shape[1], shape[dim] = K, T
    index = index.view(shape).expand(*x.shape[:dim], T, *x.shape[dim + 1 :])
    return x.gather(dim, index), src < T


# ------------------------------------------------------------------------------------ outputs
@dataclass
class LMOutput:
    """Training outputs, all in the *delayed* (step) domain and time-major.

    Position `t` of stream `s` targets `codes[s, t - d_s]`; `*_valid` is False where no such
    frame exists, the target is `ZERO_TOKEN`, or the caller's loss mask excludes it.
    """

    text_logits: Tensor  # [B, T, text_card]
    audio_logits: Tensor  # [B, T, S, card]   S = number of depth steps that were run
    text_target: Tensor  # [B, T]
    audio_target: Tensor  # [B, T, S]
    text_valid: Tensor  # [B, T] bool
    audio_valid: Tensor  # [B, T, S] bool


# ------------------------------------------------------------------------------ depth decoder
class DepthDecoder(nn.Module):
    """Depformer: predicts the `dep_q` audio codebooks of one step from the temporal state."""

    def __init__(self, cfg: LMConfig, device=None, dtype=None) -> None:
        super().__init__()
        d_cfg, D = cfg.depth, cfg.temporal.dim
        kw = {"device": device, "dtype": dtype}
        self.num_steps = cfg.dep_q
        # Step k adds the embedding of stream k (text for k = 0) to a per-step projection of h.
        self.in_proj = MultiLinear(cfg.dep_q, D, d_cfg.dim, **kw)
        self.embed = MultiEmbedding(
            [cfg.text_card + 1] + [cfg.card + 1] * (cfg.dep_q - 1), d_cfg.dim, **kw
        )
        self.transformer = DepthTransformer(d_cfg, cfg.dep_q, **kw)
        self.heads = MultiLinear(cfg.dep_q, d_cfg.dim, cfg.card, **kw)

    def forward(self, h: Tensor, prev: Tensor) -> Tensor:
        """Teacher-forced: `h[B, T, D]`, `prev[B, T, S]` (streams 0..S-1) -> logits `[B, T, S, card]`."""
        B, T, S = prev.shape
        x = self.in_proj.forward_shared(h, S) + self.embed(prev)  # [B, T, S, Dd]
        x = self.transformer(x.flatten(0, 1))
        return self.heads(x).view(B, T, S, -1)

    def init_cache(self, batch_size: int) -> tuple[Tensor, Tensor]:
        return self.transformer.init_cache(batch_size)

    def step(
        self, h: Tensor, prev_token: Tensor, s: int, cache: tuple[Tensor, Tensor]
    ) -> Tensor:
        """Logits `[B, card]` of depth step `s` given `h[B, D]` and the token `prev_token[B]` of
        stream `s` (the text token for `s == 0`). Steps run in order 0, 1, ... per frame."""
        x = self.in_proj.step(h, s) + self.embed.embed_stream(prev_token, s)
        x = self.transformer.step(x, s, cache)
        return self.heads.step(x, s)


# ---------------------------------------------------------------------------------------- LM
class DuplexLM(nn.Module):
    def __init__(self, cfg: LMConfig, device=None, dtype=None) -> None:
        super().__init__()
        self.cfg = cfg
        t_cfg = cfg.temporal
        kw = {"device": device, "dtype": dtype}
        self.embed = MultiEmbedding(
            [cfg.text_card + 1] + [cfg.card + 1] * cfg.n_q, t_cfg.dim, **kw
        )
        self.transformer = Transformer(t_cfg, **kw)
        self.out_norm = RMSNorm(t_cfg.dim, t_cfg.norm_eps, **kw)
        self.text_head = nn.Linear(t_cfg.dim, cfg.text_card, bias=False, **kw)
        self.depth = DepthDecoder(cfg, **kw)
        self._register_constants(device)

    # -- constants ----------------------------------------------------------------------------
    def _register_constants(self, device=None) -> None:
        cfg = self.cfg
        initial = [cfg.text_initial_token] + [cfg.audio_initial_token] * cfg.n_q
        self.register_buffer(
            "delays", torch.tensor(cfg.delays, device=device), persistent=False
        )
        self.register_buffer(
            "initial", torch.tensor(initial, device=device), persistent=False
        )

    def init_non_persistent_buffers(self) -> None:
        """Rebuild constant buffers after materializing the model from the meta device."""
        device = self.text_head.weight.device
        self._register_constants(device)
        self.embed.reset_offsets()
        self.depth.embed.reset_offsets()

    # -- training -----------------------------------------------------------------------------
    def forward(
        self,
        codes: Tensor,
        loss_mask: Tensor | None = None,
        depth_steps: int | None = None,
    ) -> LMOutput:
        """Teacher-forced pass over aligned `codes[B, K, T]` (K = 1 + n_q, `ZERO_TOKEN` allowed).

        `loss_mask` (aligned, `[B, T]` or `[B, K, T]`, True = train on it) removes e.g. the
        system prompt from the loss. `depth_steps` runs only the first depth steps; use 8 to skip
        predicting the user stream (steps are causal, so the agent logits are unchanged).
        """
        cfg = self.cfg
        B, K, _T = codes.shape
        if K != cfg.num_streams:
            raise ValueError(f"expected {cfg.num_streams} streams, got {K}")
        S = min(depth_steps or cfg.dep_q, cfg.dep_q)

        delayed = delay_codes(
            codes, self.delays, self.initial
        )  # targets of steps 0..T-1
        inputs = torch.cat(
            (self.initial.view(1, K, 1).expand(B, K, 1), delayed[:, :, :-1]), dim=2
        )

        h = self.transformer(self.embed.summed(inputs.transpose(1, 2)))
        h = self.out_norm(h)
        text_logits = self.text_head(h)
        targets = delayed.transpose(1, 2)  # [B, T, K]
        audio_logits = self.depth(h, targets[:, :, :S])

        valid = self._valid_targets(codes, loss_mask)  # [B, T, K], delayed domain
        return LMOutput(
            text_logits=text_logits,
            audio_logits=audio_logits,
            text_target=targets[:, :, 0],
            audio_target=targets[:, :, 1 : 1 + S],
            text_valid=valid[:, :, 0],
            audio_valid=valid[:, :, 1 : 1 + S],
        )

    def _valid_targets(self, codes: Tensor, loss_mask: Tensor | None) -> Tensor:
        B, K, T = codes.shape
        keep = codes != ZERO_TOKEN
        if loss_mask is not None:
            keep = (
                keep
                & (loss_mask if loss_mask.dim() == 3 else loss_mask[:, None, :]).bool()
            )
        # Step t of stream s targets frame t - d_s: invalid before the stream starts.
        valid = delay_codes(keep.long(), self.delays, torch.zeros_like(self.initial))
        return valid.bool().transpose(1, 2)

    # -- streaming primitives (used by `sva.generate`) ----------------------------------------
    def init_state(self, batch_size: int) -> KVState:
        return self.transformer.init_state(batch_size)

    def temporal_step(
        self, rows: Tensor | None, state: KVState, embeddings: Tensor | None = None
    ) -> Tensor:
        """Feed `rows[B, T, K]` (or precomputed `embeddings[B, T, D]`); returns normed `h[B, T, D]`."""
        x = self.embed.summed(rows) if embeddings is None else embeddings
        return self.out_norm(self.transformer.step(x, state))

    # -- optimization helpers -----------------------------------------------------------------
    def param_groups(
        self, lr_temporal: float, lr_depth: float, weight_decay: float = 0.0
    ) -> list[dict]:
        """PersonaPlex fine-tuning uses different learning rates for the two transformers
        (paper: temporal 2e-6, depth 4e-6). Norms and embeddings are never weight-decayed."""
        groups: dict[tuple[bool, bool], list[nn.Parameter]] = {}
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            is_depth = name.startswith("depth.")
            decay = weight_decay > 0 and p.dim() >= 2 and "embed" not in name
            groups.setdefault((is_depth, decay), []).append(p)
        return [
            {
                "params": params,
                "lr": lr_depth if is_depth else lr_temporal,
                "weight_decay": weight_decay if decay else 0.0,
                "name": ("depth" if is_depth else "temporal")
                + ("" if decay else "_no_decay"),
            }
            for (is_depth, decay), params in groups.items()
        ]

    def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.transformer.gradient_checkpointing = enabled
        self.depth.transformer.gradient_checkpointing = enabled

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
