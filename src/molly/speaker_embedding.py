"""Speaker embedding: a summary of the user's voice, added to the temporal transformer's input.

The base model hears the user only through each frame's summed token embeddings; nothing in its
input summarizes *who* is speaking. `SpeakerEmbedding` adds that summary. It holds a swappable
encoder (`molly.speaker_encoders`) and does the rest the same way for every encoder:

* timing: dialogue step `t` hears the encoder's embedding of dialogue frame `t - 1 - max_delay`.
  That is the newest frame the LM's input at step `t` holds completely: step `t` reads row
  `t - 1`, whose acoustic codebooks are those of frame `t - 2`. Steps before that frame exists,
  or before the encoder's `warmup`, get a learned `empty` embedding. The system prompt gets none;
* standardization by the training data's mean and deviation per dimension, then RMSNorm. This
  matters for frozen encoders: all speakers share a direction that would otherwise dominate;
* a zero-initialized projection into the LM's input, in units of the LM's token embeddings
  (`inject_scale`, their RMS, ~0.01). Training thus starts from the base model, and the
  embedding trains at its own learning rate without swamping the tokens;
* optional proxy losses that tie the embedding to the user's labels and identity: one linear
  classifier per TEARS attribute, and the cosine to the speaker's x-vector (`molly speaker targets`).
  On a frozen encoder they train only themselves, i.e. a running linear probe of what it encodes;
* streaming (`init_state`, `step`), eagerly, outside the generator's CUDA graph.

In teacher-forced passes a trainable encoder runs on its input (the user's codes or audio); a
frozen one's embeddings come precomputed from its cache (`molly speaker embed`). `source` names
what a batch must carry (`molly.data.TokenDataset.frames`).

A spec names the encoder and its options, e.g. `mimi:dim=256,layers=4` or `wavlm:stride=12`.
"""

from __future__ import annotations

import inspect
import json
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .audio import StreamResampler
from .config import FRAME_SIZE
from .modules.layers import RMSNorm
from .modules.linear import Linear
from .speaker_encoders import ENCODERS, RATE, SpeakerEncoder


# ------------------------------------------------------------------------------------- config
@dataclass(frozen=True)
class SpeakerConfig:
    encoder: str  # a name in `ENCODERS`
    options: dict[str, Any] = field(default_factory=dict)  # its constructor's arguments, all of them
    attributes: dict[str, list[str]] = field(default_factory=dict)  # proxy classifiers: classes per attribute
    xvector_dim: int = 0  # width of the identity head (0: none)

    @classmethod
    def parse(cls, spec: str, **kwargs) -> SpeakerConfig:
        """`name` or `name:key=value,...` (values are JSON where they parse, strings otherwise);
        the options it leaves out take the encoder's defaults."""
        name, _, rest = spec.partition(":")
        if name not in ENCODERS:
            raise ValueError(f"unknown speaker encoder {name!r} (known: {', '.join(sorted(ENCODERS))})")
        given = dict(item.split("=", 1) for item in rest.split(",") if item)
        params = inspect.signature(ENCODERS[name]).parameters
        if unknown := set(given) - set(params):
            raise ValueError(f"{name} has no option {', '.join(sorted(unknown))} (it has: {', '.join(params)})")
        if missing := [k for k, p in params.items() if k not in given and p.default is p.empty]:
            raise ValueError(f"{name} needs {', '.join(missing)}")
        options = {k: _value(given[k]) if k in given else p.default for k, p in params.items()}
        return cls(name, options, **kwargs)

    @property
    def spec(self) -> str:
        """The canonical spec: every option, in order, e.g. `wavlm:stride=12,window=125`."""
        options = ",".join(f"{k}={v if isinstance(v, str) else json.dumps(v)}" for k, v in sorted(self.options.items()))
        return f"{self.encoder}:{options}" if options else self.encoder

    @property
    def name(self) -> str:
        """The spec as a file name (of the encoder's cache)."""
        return re.sub(r"[^\w.=-]+", "_", self.spec)


def _value(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


@dataclass
class SpeakerInput:
    """A teacher-forced batch's input to the speaker embedding (`molly.data.Batch.speaker`)."""

    # [B, N, ...] per dialogue frame from the first: what the encoder reads, or a frozen one's embeddings
    frames: Tensor
    skip: Tensor  # [B] dialogue frames the batch's window leaves out after the prompt

    def to(self, device: torch.device) -> SpeakerInput:
        return SpeakerInput(self.frames.to(device, non_blocking=True), self.skip.to(device, non_blocking=True))


@dataclass
class SpeakerStream:
    """Streaming state of a `SpeakerEmbedding`."""

    encoder: Any  # the encoder's own state
    unheard: deque[Tensor]  # the newest `lag` embeddings, which no step may hear yet
    resampler: StreamResampler | None  # 24 kHz -> 16 kHz, for an encoder that reads audio
    frames: int = 0  # dialogue frames given so far


@dataclass
class ProxyLoss:
    loss: Tensor
    attributes: Tensor  # mean cross-entropy over the attributes (detached, for logging)
    accuracy: Tensor  # mean top-1 accuracy over the attributes
    identity: Tensor  # mean cosine similarity to the x-vector


def scored_steps(frames: Tensor, start: Tensor) -> Tensor:
    """`[B, T]`: the real frames (`frames[B, T]` True) from frame `start[B]` on, where the proxy
    losses apply (the encoder has heard some of the user by then)."""
    t = torch.arange(frames.shape[-1], device=frames.device)
    return frames.bool() & (t >= start.to(frames.device)[:, None])


# ---------------------------------------------------------------------------------- embedding
class SpeakerEmbedding(nn.Module):
    def __init__(self, cfg: SpeakerConfig, lm_dim: int, lag: int, device=None) -> None:
        """`lag`: how many frames behind its dialogue step a step hears (`1 + max_delay`)."""
        super().__init__()
        self.cfg, self.lag = cfg, lag
        self.encoder: SpeakerEncoder = ENCODERS[cfg.encoder](**cfg.options).to(device)
        if self.encoder.reads == "audio" and lag < StreamResampler.delay_frames:
            raise ValueError("speaker embedding lag must cover the streaming resampler's delay")
        dim = self.encoder.dim
        kw = {"device": device, "dtype": torch.float32}  # small: float32 weights, autocast computes
        self.register_buffer("mean", torch.zeros(dim, **kw))
        self.register_buffer("std", torch.ones(dim, **kw))
        self.norm = RMSNorm(dim, 1e-5, **kw)
        self.empty = nn.Parameter(torch.randn(dim, **kw))  # nothing heard yet (unit RMS, like a normed embedding)
        self.inject = Linear(dim, lm_dim, **kw)
        nn.init.zeros_(self.inject.weight)
        self.register_buffer("inject_scale", torch.ones((), **kw))  # the LM's token-embedding RMS
        self.heads = nn.ModuleDict({a: Linear(dim, len(v), **kw) for a, v in cfg.attributes.items()})
        self.identity = Linear(dim, cfg.xvector_dim, **kw) if cfg.xvector_dim else None

    @property
    def source(self) -> str:
        """What a teacher-forced batch must carry (`molly.data.TokenDataset.frames`)."""
        return f"user_{self.encoder.reads}" if self.encoder.trainable else f"speaker_emb/{self.cfg.name}"

    @property
    def has_proxy(self) -> bool:
        return bool(self.heads) or self.identity is not None

    @torch.no_grad()
    def standardize_(self, mean: Tensor, std: Tensor) -> None:
        self.mean.copy_(mean)
        self.std.copy_(std.clamp(min=1e-6))

    def _normed(self, e: Tensor) -> Tensor:
        return self.norm((e.float() - self.mean) / self.std)

    def project(self, embedding: Tensor) -> Tensor:
        """Speaker embedding `[..., dim]` -> its addition to the LM's input `[..., lm_dim]`."""
        return self.inject(embedding) * self.inject_scale

    def forward(self, x: SpeakerInput, prompt: Tensor, steps: int) -> Tensor:
        """Teacher-forced embeddings `[B, steps, dim]` of a batch whose rows start their dialogue
        at step `prompt[B]` (zero on the prompt steps)."""
        e = self._normed(self.encoder(x.frames) if self.encoder.trainable else x.frames)
        t = torch.arange(steps, device=e.device)
        frame = x.skip[:, None] + t - prompt[:, None] - self.lag  # the dialogue frame step t hears
        heard = e.gather(1, frame.clamp(0, e.shape[1] - 1)[..., None].expand(-1, -1, e.shape[-1]))
        out = torch.where((frame >= self.encoder.warmup)[..., None], heard, self.empty)
        return out * (t >= prompt[:, None])[..., None]

    # -- streaming ----------------------------------------------------------------------------
    def init_state(self, batch_size: int, capacity: int) -> SpeakerStream:
        """A fresh conversation's state, for at most `capacity` dialogue frames."""
        device = self.empty.device
        resampler = StreamResampler(batch_size, FRAME_SIZE, out_rate=RATE) if self.encoder.reads == "audio" else None
        return SpeakerStream(self.encoder.init_state(batch_size, capacity, device), deque(), resampler)

    def step(self, codes: Tensor, pcm: np.ndarray | Tensor | None, state: SpeakerStream) -> Tensor:
        """The embedding `[B, 1, dim]` for the LM step that consumes the next dialogue frame, from
        that frame's user `codes[B, 8]` and, for an encoder that reads audio, its 24 kHz `pcm[B, 1920]`
        (what Mimi encoded; None: silence)."""
        B = codes.shape[0]
        heard = state.frames - self.lag  # the dialogue frame this step hears
        state.frames += 1
        if self.encoder.reads == "codes":
            frame = codes
        else:
            pcm = np.zeros((B, FRAME_SIZE), np.float32) if pcm is None else pcm
            resampler = state.resampler
            resampled = resampler(pcm)
            # Use one frame of the LM's existing delay to resample. The encoder sees the same
            # first audio frame and update times as it does on offline audio.
            if state.frames <= resampler.delay_frames:
                return self.empty.expand(B, 1, -1)
            frame = torch.from_numpy(resampled).to(self.empty.device)
        state.unheard.append(self.encoder.step(frame, state.encoder))
        e = state.unheard.popleft() if heard >= 0 else None
        if heard < self.encoder.warmup:
            return self.empty.expand(B, 1, -1)
        return self._normed(e)[:, None]

    # -- proxy losses -------------------------------------------------------------------------
    def proxy_loss(
        self, embedding: Tensor, steps: Tensor, labels: Tensor, xvector: Tensor, identity_weight: float = 1.0
    ) -> ProxyLoss:
        """`embedding[B, T, dim]` on the `steps[B, T]` against the user's `labels[B, A]` (class ids
        in `cfg.attributes` order, -1 = unknown) and centered unit `xvector[B, X]` (zero = unknown).
        Each attribute's cross-entropy is averaged over its known steps, then over the attributes."""
        e, w = embedding.float(), steps.float()
        zero = e.new_zeros(())
        ce, acc, present = [], [], []
        for a, head in enumerate(self.heads.values()):
            logits = head(e).float()
            y = labels[:, a, None].expand_as(w)
            m = w * (y >= 0)
            n = m.sum()
            loss = F.cross_entropy(logits.flatten(0, 1), y.clamp(min=0).flatten(), reduction="none")
            ce.append((loss.view_as(m) * m).sum() / n.clamp(min=1))
            acc.append(((logits.argmax(-1) == y) * m).sum() / n.clamp(min=1))
            present.append(n > 0)
        attributes = accuracy = identity = zero
        if ce:
            present = torch.stack(present).float()
            attributes = (torch.stack(ce) * present).sum() / present.sum().clamp(min=1)
            accuracy = (torch.stack(acc) * present).sum() / present.sum().clamp(min=1)
        loss = attributes
        if self.identity is not None:
            cos = (F.normalize(self.identity(e).float(), dim=-1) * xvector[:, None].float()).sum(-1)
            m = w * (xvector.norm(dim=-1) > 0)[:, None]
            identity = (cos * m).sum() / m.sum().clamp(min=1)
            loss = loss + identity_weight * (1 - identity) * (m.sum() > 0)
        return ProxyLoss(loss, attributes.detach(), accuracy.detach(), identity.detach())


def attach_speaker_(lm: nn.Module, cfg: SpeakerConfig) -> SpeakerEmbedding:
    """Give the `DuplexLM` `lm` a new speaker embedding of `cfg` (on its device)."""
    speaker = SpeakerEmbedding(cfg, lm.cfg.temporal.dim, 1 + lm.cfg.max_delay, lm.device)
    emb = lm.embed.weight.detach()  # its RMS, in chunks (a float32 copy may not fit)
    speaker.inject_scale.fill_((sum(c.float().square().sum() for c in emb.split(8192)) / emb.numel()).sqrt())
    lm.speaker = speaker
    return speaker
