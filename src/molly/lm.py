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

An optional `speaker` module (`molly.speaker_embedding`) adds an embedding of the user's voice to
the temporal transformer's input of every dialogue step.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .config import ZERO_TOKEN, LMConfig
from .modules.layers import MultiEmbedding, RMSNorm
from .modules.linear import Linear
from .modules.transformer import DepthTransformer, KVCache, Transformer
from .speaker_embedding import SpeakerEmbedding, dialogue_start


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
    """Teacher-forced pass in the *delayed* (step) domain; audio tensors are step-major.

    Step `t` of stream `s` targets `codes[s, t - d_s]`; `*_valid` is False where no such frame
    exists, the target is `ZERO_TOKEN`, or the loss mask excludes it. Logits are not
    materialized: use `DuplexLM.text_logits` / `audio_logits`, or `molly.loss.duplex_loss`,
    which applies the heads chunk by chunk.
    """

    text_hidden: Tensor  # [B, T, D]   normed temporal states
    audio_hidden: Tensor  # [S, B*T, Dd] depth-transformer outputs, S = depth steps run
    text_target: Tensor  # [B, T]
    audio_target: Tensor  # [S, B*T]
    text_valid: Tensor  # [B, T] bool
    audio_valid: Tensor  # [S, B*T] bool
    speaker: Tensor | None = None  # [B, T, E] speaker embedding per step (with a `speaker` module)


# ------------------------------------------------------------------------------ depth decoder
class DepthDecoder(nn.Module):
    """Depformer: predicts the `dep_q` audio codebooks of one step from the temporal state."""

    def __init__(self, cfg: LMConfig, device=None, dtype=None) -> None:
        super().__init__()
        d_cfg, D = cfg.depth, cfg.temporal.dim
        kw = {"device": device, "dtype": dtype}
        self.num_steps = cfg.dep_q
        # Step k adds the embedding of stream k (text for k = 0) to a per-step projection of h.
        self.in_proj = Linear(D, d_cfg.dim, num_steps=cfg.dep_q, **kw)
        self.embed = MultiEmbedding([cfg.text_card + 1] + [cfg.card + 1] * (cfg.dep_q - 1), d_cfg.dim, **kw)
        self.transformer = DepthTransformer(d_cfg, cfg.dep_q, **kw)
        self.heads = Linear(d_cfg.dim, cfg.card, num_steps=cfg.dep_q, **kw)

    def forward(self, h: Tensor, prev: Tensor) -> Tensor:
        """Teacher-forced: `h[N, D]`, step-major `prev[S, N]` (streams 0..S-1) -> `[S, N, Dd]`."""
        x = self.in_proj.forward_shared(h, prev.shape[0]) + self.embed(prev, dim=0)
        return self.transformer(x)

    # -- streaming ----------------------------------------------------------------------------
    def init_cache(self, batch_size: int, num_steps: int | None = None) -> tuple[Tensor, Tensor]:
        return self.transformer.init_cache(batch_size, num_steps)

    def project(self, h: Tensor, num_steps: int) -> Tensor:
        """Per-step input projections of `h[B, D]` for the first steps at once -> `[S, B, Dd]`."""
        return self.in_proj.forward_shared(h, num_steps)

    def step(self, x: Tensor, prev_token: Tensor, s: int, cache: tuple[Tensor, Tensor]) -> Tensor:
        """Logits `[B, card]` of depth step `s` from its projection `x[B, Dd]` and the token
        `prev_token[B]` of stream `s` (text for `s == 0`). Steps run in order 0, 1, ... per frame."""
        x = self.transformer.step(x + self.embed.embed_stream(prev_token, s), s, cache)
        return self.heads.step(x, s)


# ---------------------------------------------------------------------------------------- LM
class DuplexLM(nn.Module):
    def __init__(self, cfg: LMConfig, device=None, dtype=None) -> None:
        super().__init__()
        self.cfg = cfg
        t_cfg = cfg.temporal
        kw = {"device": device, "dtype": dtype}
        self.embed = MultiEmbedding([cfg.text_card + 1] + [cfg.card + 1] * cfg.n_q, t_cfg.dim, **kw)
        self.transformer = Transformer(t_cfg, **kw)
        self.out_norm = RMSNorm(t_cfg.dim, t_cfg.norm_eps, **kw)
        self.text_head = Linear(t_cfg.dim, cfg.text_card, **kw)
        self.depth = DepthDecoder(cfg, **kw)
        self.speaker: SpeakerEmbedding | None = None  # optional, see `molly.speaker_embedding`
        self.reset_buffers(device)

    def reset_buffers(self, device=None) -> None:
        """(Re)build the constant, non-persistent buffers, e.g. after loading on the meta device."""
        self.register_buffer("delays", torch.tensor(self.cfg.delays, device=device), persistent=False)
        self.register_buffer("initial", torch.tensor(self.cfg.initial_tokens, device=device), persistent=False)
        self.embed.reset_buffers(device)
        self.depth.embed.reset_buffers(device)

    @property
    def device(self) -> torch.device:
        return self.out_norm.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.out_norm.weight.dtype

    def embed_rows(self, rows: Tensor) -> Tensor:
        """Temporal-transformer input of token rows `[..., K] -> [..., D]` (sum over streams)."""
        return self.embed.summed(rows)

    # -- training -----------------------------------------------------------------------------
    def forward(
        self,
        codes: Tensor,
        loss_mask: Tensor | None = None,
        depth_steps: int | None = None,
        attention: Tensor | None = None,
        prompt: Tensor | None = None,
    ) -> LMOutput:
        """Teacher-forced pass over aligned `codes[B, K, T]` (K = 1 + n_q, `ZERO_TOKEN` allowed).

        `loss_mask` (aligned, `[B, T]` or `[B, K, T]`, True = train on it) removes e.g. the
        system prompt from the loss. `depth_steps` runs only the first depth steps; use 8 to skip
        predicting the user stream (steps are causal, so the agent outputs are unchanged).
        `attention` (`[B, 1, T, T]` bool, True = step may attend to step) replaces plain causal
        attention in the temporal transformer, e.g. to hide a note until it is written
        (`molly.notes`). `prompt[B]` is where each dialogue starts, for a `speaker` embedding
        (default: the first frame the loss mask trains on).
        """
        cfg = self.cfg
        B, K, T = codes.shape
        if K != cfg.num_streams:
            raise ValueError(f"expected {cfg.num_streams} streams, got {K}")
        S = min(depth_steps or cfg.dep_q, cfg.dep_q)

        delayed = delay_codes(codes, self.delays, self.initial)  # targets of steps 0..T-1
        inputs = torch.cat((self.initial.view(1, K, 1).expand(B, K, 1), delayed[:, :, :-1]), dim=2)
        x = self.embed_rows(inputs.transpose(1, 2))
        speaker = None
        if self.speaker is not None:
            start = dialogue_start(loss_mask, B, codes.device) if prompt is None else prompt
            speaker = self.speaker(codes[:, cfg.user_streams.start :], start, cfg.max_delay)
            x = x + self.speaker.project(speaker).to(x.dtype)
        h = self.out_norm(self.transformer(x, mask=attention))
        targets = delayed.transpose(1, 2)  # [B, T, K]
        valid = self._valid_targets(codes, loss_mask)  # [B, T, K]

        def step_major(t: Tensor) -> Tensor:  # [B, T, S] -> [S, B*T]
            return t.reshape(B * T, -1).T

        return LMOutput(
            text_hidden=h,
            audio_hidden=self.depth(h.reshape(B * T, -1), step_major(targets[:, :, :S])),
            text_target=targets[:, :, 0],
            audio_target=step_major(targets[:, :, 1 : 1 + S]),
            text_valid=valid[:, :, 0],
            audio_valid=step_major(valid[:, :, 1 : 1 + S]),
            speaker=speaker,
        )

    def _valid_targets(self, codes: Tensor, loss_mask: Tensor | None) -> Tensor:
        keep = codes != ZERO_TOKEN
        if loss_mask is not None:
            keep = keep & (loss_mask if loss_mask.dim() == 3 else loss_mask[:, None, :]).bool()
        # Step t of stream s targets frame t - d_s: invalid before the stream starts.
        valid = delay_codes(keep.long(), self.delays, torch.zeros_like(self.initial))
        return valid.bool().transpose(1, 2)

    def text_logits(self, out: LMOutput) -> Tensor:
        """`[B, T, text_card]`."""
        return self.text_head(out.text_hidden)

    def audio_logits(self, out: LMOutput) -> Tensor:
        """`[B, T, S, card]`."""
        B, T = out.text_target.shape
        return self.depth.heads(out.audio_hidden).view(-1, B, T, self.cfg.card).permute(1, 2, 0, 3)

    # -- streaming primitives (used by `molly.generate`) ---------------------------------------
    def init_cache(self, batch_size: int, capacity: int | None = None) -> KVCache:
        return self.transformer.init_cache(batch_size, capacity)

    def temporal_step(
        self,
        rows: Tensor | None,
        cache: KVCache,
        embeddings: Tensor | None = None,
        speaker: Tensor | None = None,
    ) -> Tensor:
        """Feed `rows[B, T, K]` (or precomputed `embeddings[B, T, D]`), plus the `speaker`
        embedding `[B, T, E]` if any; returns normed `h[B, T, D]`."""
        x = self.embed_rows(rows) if embeddings is None else embeddings
        if speaker is not None:
            x = x + self.speaker.project(speaker).to(x.dtype)
        return self.out_norm(self.transformer.step(x, cache))

    # -- optimization helpers -----------------------------------------------------------------
    def param_groups(self, lr: float, weight_decay: float = 0.0, **module_lr: float) -> list[dict]:
        """Optimizer groups with a learning rate per top-level submodule (`depth=4e-6`; `lr` for
        all others). Norms, embeddings and 1-d parameters are never weight-decayed."""
        groups: dict[tuple[str, bool], list[nn.Parameter]] = {}
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            kind = name.split(".", 1)[0]
            kind = kind if kind in module_lr else "default"
            decay = weight_decay > 0 and p.dim() >= 2 and "embed" not in name
            groups.setdefault((kind, decay), []).append(p)
        return [
            {
                "params": params,
                "lr": module_lr.get(kind, lr),
                "weight_decay": weight_decay if decay else 0.0,
                "name": kind + ("" if decay else "_no_decay"),
            }
            for (kind, decay), params in groups.items()
        ]

    def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.transformer.gradient_checkpointing = enabled
        self.depth.transformer.gradient_checkpointing = enabled

    def compile_layers(self, **kwargs) -> None:
        """Regional `torch.compile`: every transformer layer's parallel `forward` (identical
        layers share one compiled graph, so this compiles in seconds, not minutes)."""
        for layer in (*self.transformer.layers, *self.depth.transformer.layers):
            layer.compile(**kwargs)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
