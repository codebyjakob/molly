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

An optional `voice` module (`molly.voice.embedding`) conditions the upper temporal layers and the
depth decoder on an embedding of the user's voice.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from .config import ZERO_TOKEN, LMConfig
from .modules.layers import MultiEmbedding, RMSNorm
from .modules.linear import Linear
from .modules.transformer import DepthCache, DepthTransformer, KVCache, Transformer

if TYPE_CHECKING:
    from .voice.embedding import VoiceContext, VoiceEmbedding, VoiceInput


# ------------------------------------------------------------------------------ delay patterns
def delay_codes(codes: Tensor, delays: Tensor, fill: Tensor) -> Tensor:
    """Aligned `codes[B, K, T]` -> delayed: `out[:, s, t] = codes[:, s, t - d_s]`, `fill[s]` before."""
    B, K, T = codes.shape
    src = torch.arange(T, device=codes.device)[None, :] - delays[:, None]  # [K, T]
    out = codes.gather(2, src.clamp(min=0).expand(B, K, T))
    return torch.where(src >= 0, out, fill.view(1, K, 1).to(codes.dtype))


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
    # The pass's voice (with a `voice` module): z of every update, the update each step hears, the input
    # of the first layer that hears it (`DuplexLM.resume_text`), the FiLM gates and update norms
    voice: VoiceContext | None = None

    def select(self, rows: Tensor) -> LMOutput:
        """The output of the batch rows `rows[B]` (bool) only (without the voice context)."""
        B, T = self.text_target.shape
        step_major = lambda t: t.view(t.shape[0], B, T, *t.shape[2:])[:, rows].flatten(1, 2)
        return LMOutput(
            text_hidden=self.text_hidden[rows],
            audio_hidden=step_major(self.audio_hidden),
            text_target=self.text_target[rows],
            audio_target=step_major(self.audio_target),
            text_valid=self.text_valid[rows],
            audio_valid=step_major(self.audio_valid),
        )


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

    def project(self, h: Tensor, num_steps: int, cond: Tensor | None = None) -> Tensor:
        """Every step's input projection of the temporal states `h[N, D]` -> `[S, N, Dd]`, plus `cond[k, N, Dd]`
        on the first `k` steps (the voice embedding's)."""
        x = self.in_proj(h.expand(num_steps, *h.shape))
        if cond is None:
            return x
        k = cond.shape[0]
        return torch.cat((x[:k] + cond.to(x.dtype), x[k:]))

    def forward(self, h: Tensor, prev: Tensor, cond: Tensor | None = None) -> Tensor:
        """Teacher-forced: `h[N, D]`, step-major `prev[S, N]` (streams 0..S-1) -> `[S, N, Dd]`."""
        return self.transformer(self.project(h, prev.shape[0], cond) + self.embed(prev))

    # -- streaming ----------------------------------------------------------------------------
    def init_cache(self, batch_size: int, num_steps: int | None = None) -> DepthCache:
        return self.transformer.init_cache(batch_size, num_steps)

    def step(self, x: Tensor, prev_token: Tensor, s: int, cache: DepthCache) -> Tensor:
        """Logits `[B, card]` of depth step `s` from its projection `x[B, Dd]` and the token
        `prev_token[B]` of stream `s` (text for `s == 0`). Steps run in order 0, 1, ... per frame."""
        x = x[None] + self.embed(prev_token[None], s)  # step-major [1, B, Dd]
        return self.heads(self.transformer.step(x, s, cache), s)[0]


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
        self.voice: VoiceEmbedding | None = None  # optional, see `molly.voice.embedding`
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

    # -- training -----------------------------------------------------------------------------
    def forward(
        self,
        codes: Tensor,
        loss_mask: Tensor | None = None,
        depth_steps: int | None = None,
        prompt: Tensor | None = None,
        voice: VoiceInput | None = None,
        drop_streams: Tensor | None = None,
    ) -> LMOutput:
        """Teacher-forced pass over aligned `codes[B, K, T]` (K = 1 + n_q, `ZERO_TOKEN` allowed).

        `loss_mask` (aligned, `[B, T]` or `[B, K, T]`, True = train on it) removes e.g. the
        system prompt from the loss. `depth_steps` runs only the first depth steps; use 8 to skip
        predicting the user stream (steps are causal, so the agent outputs are unchanged).
        A model with a voice embedding needs `prompt[B]`, the system-prompt frames of each example
        (where it starts listening), and its front-end updates `voice` (`molly.data.Batch.voice`).
        `drop_streams[B, K]` (bool) removes those streams of each row's dialogue frames (from its prompt
        on) from the input, as streaming does when it hides them: their tokens embed to zero, and they
        stay targets (e.g. the user's acoustic codebooks, so the voice must come from `voice`).
        """
        cfg = self.cfg
        B, K, T = codes.shape
        if K != cfg.num_streams:
            raise ValueError(f"expected {cfg.num_streams} streams, got {K}")
        S = min(depth_steps or cfg.dep_q, cfg.dep_q)

        delayed = delay_codes(codes, self.delays, self.initial)  # targets of steps 0..T-1
        inputs = torch.cat((self.initial.view(1, K, 1).expand(B, K, 1), delayed[:, :, :-1]), dim=2)
        if drop_streams is not None:
            if prompt is None:
                raise ValueError("dropping input streams needs the prompt lengths")
            # Step t reads frame t - 1 - d_s of stream s.
            frame = torch.arange(T, device=codes.device)[None] - 1 - self.delays[:, None]  # [K, T]
            dialogue = frame[None] >= prompt[:, None, None]  # [B, K, T]
            inputs = inputs.masked_fill(drop_streams[:, :, None].bool() & dialogue, ZERO_TOKEN)
        x = self.embed.summed(inputs.transpose(1, 2))
        context = None
        if self.voice is not None:
            if prompt is None or voice is None:
                raise ValueError("a model with a voice embedding needs the prompt lengths and its updates")
            context = self.voice.context(voice, prompt, T, track=True)
            x = context.input(x)
        kv = None if context is None or not self.voice.kv else context.kv
        rec = None if kv is None or not context.track else context.record_kv
        h = self.out_norm(self.transformer(x, None if context is None else context.hook, kv=kv, record_kv=rec))
        targets = delayed.transpose(1, 2)  # [B, T, K]
        valid = self._valid_targets(codes, loss_mask)  # [B, T, K]

        def step_major(t: Tensor) -> Tensor:  # [B, T, S] -> [S, B*T]
            return t.reshape(B * T, -1).T

        cond = None if context is None else context.depth(S)
        return LMOutput(
            text_hidden=h,
            audio_hidden=self.depth(h.reshape(B * T, -1), step_major(targets[:, :, :S]), cond),
            text_target=targets[:, :, 0],
            audio_target=step_major(targets[:, :, 1 : 1 + S]),
            text_valid=valid[:, :, 0],
            audio_valid=step_major(valid[:, :, 1 : 1 + S]),
            voice=context,
        )

    def resume_text(self, entry: Tensor, context: VoiceContext) -> Tensor:
        """The normed temporal states of a pass resumed where the voice enters, from that layer's input
        `entry` (`LMOutput.voice.entry`), hearing `context` instead (e.g. its `swapped` or `zeroed`
        variant): the layers below do not hear the voice, so they need not run again."""
        kv = context.kv if self.voice.kv else None
        if self.voice.inject is not None:
            return self.out_norm(self.transformer(context.input(entry), context.hook, kv=kv))
        return self.out_norm(self.transformer(entry, context.hook, start=self.voice.first_layer, kv=kv))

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
        self, rows: Tensor | None, cache: KVCache, embeddings: Tensor | None = None, voice: Tensor | None = None
    ) -> Tensor:
        """Feed token `rows[B, T, K]` (or precomputed `embeddings[B, T, D]`), hearing the voice embedding
        `voice[B, *embed_shape]` (one step; zeros: nothing) if given; returns the normed temporal states `h[B, T, D]`."""
        x = self.embed.summed(rows) if embeddings is None else embeddings
        context = None if voice is None else self.voice.stream_context(voice)
        if context is not None:
            x = context.input(x)
        kv = None if context is None or not self.voice.kv else context.kv
        return self.out_norm(self.transformer.step(x, cache, None if context is None else context.hook, kv=kv))

    def depth_project(self, h: Tensor, num_steps: int, voice: Tensor | None = None) -> Tensor:
        """Every depth step's input projection `[S, B, Dd]` of the temporal states `h[B, D]` (one step),
        conditioned on the voice embedding `voice[B, dim]` if given."""
        cond = None if voice is None else self.voice.stream_context(voice).depth(num_steps)
        return self.depth.project(h, num_steps, cond)

    # -- optimization helpers -----------------------------------------------------------------
    def param_groups(self, lr: float, weight_decay: float | dict[str, float] = 0.0, **module_lr: float) -> list[dict]:
        """Optimizer groups with a learning rate per kind of parameter: a top-level submodule (`depth=4e-6`;
        `lr` for all others), except the voice embedding's encoder, `voice_encoder`. Norms, embeddings,
        1-d parameters and the encoder's layer mixing are never weight-decayed. `weight_decay` may be a
        dict per kind (default 0)."""
        groups: dict[tuple[str, bool], list[nn.Parameter]] = {}
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("voice.encoder."):
                kind = "voice_encoder"
            elif name.startswith("voice.kv.") and name.rsplit(".", 1)[-1] in ("gate", "null_bias", "logit_scale"):
                kind = "voice_gate"
            else:
                kind = name.split(".", 1)[0]
            kind = kind if kind in module_lr else "default"
            wd = weight_decay.get(kind, 0.0) if isinstance(weight_decay, dict) else weight_decay
            decay = wd > 0 and p.dim() >= 2 and not any(k in name for k in ("embed", ".mix", "queries", "_emb"))
            groups.setdefault((kind, decay), []).append(p)
        return [
            {
                "params": params,
                "lr": module_lr.get(kind, lr),
                "weight_decay": (weight_decay.get(kind, 0.0) if isinstance(weight_decay, dict) else weight_decay)
                if decay
                else 0.0,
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
        torch._dynamo.config.recompile_limit = max(128, torch._dynamo.config.recompile_limit)
        kwargs.setdefault("dynamic", True)
        for layer in (*self.transformer.layers, *self.depth.transformer.layers):
            layer.compile(**kwargs)
