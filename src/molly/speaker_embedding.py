"""Speaker embedding: a learned voice profile of the user, added to the temporal transformer's input.

The base model hears the user only through each frame's summed token embeddings; nothing in its
input summarizes *who* is speaking. `SpeakerEmbedding` adds that summary:

* input: the user's Mimi latents, i.e. the codec's 512-d frame vectors (the sum of the user
  codebooks' RVQ entries, looked up from the token grid in frozen tables: no audio needed);
* a small causal transformer over every user frame since the dialogue began (with its own KV
  cache when streaming) emits one embedding per step;
* a zero-initialized projection adds the embedding to the LM's input, so the model starts out as
  its base and the adapters learn to use it. Its output is in units of the LM's token embeddings
  (`inject_scale`, their RMS, ~0.01), so it trains at the encoder's learning rate without
  swamping them;
* proxy losses tie the embedding to the speaker's voice profile and identity: one linear
  classifier per TEARS label (gender, age, accent, ..., pitch, rate, loudness), and the cosine
  distance to the speaker's WavLM x-vector (centered over the training speakers, so the direction
  all speakers share does not dominate). Targets: `molly speaker targets`.

Causality: step `t` reads the input row of step `t - 1`, which holds the acoustic codebooks of
frame `t - 2` (delay 1), so the embedding of step `t` sees the complete frames up to
`t - 1 - max_delay`; steps before the first complete dialogue frame read a learned empty input.
The prompt gets no embedding: the encoder starts with the dialogue (the first frame the loss mask
trains on), in training and when streaming alike.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import TransformerConfig
from .modules.layers import RMSNorm
from .modules.linear import Linear
from .modules.transformer import KVCache, Transformer

MIMI_DIM = 512


@dataclass(frozen=True)
class SpeakerEmbeddingConfig:
    dim: int = 256
    num_layers: int = 4
    context: int = 3000  # user frames the encoder attends to (the LM's own context)
    codebooks: int = 8  # user codebooks read
    attributes: dict[str, list[str]] = field(default_factory=dict)  # classifier labels per attribute
    xvector_dim: int = 512

    def transformer(self) -> TransformerConfig:
        return TransformerConfig(
            dim=self.dim, num_heads=self.dim // 64, num_layers=self.num_layers, ffn_hidden=self.dim * 11 // 4,
            norm_eps=1e-5, context=self.context,
        )  # fmt: skip


@dataclass
class ProxyLoss:
    loss: Tensor
    attributes: Tensor  # mean cross-entropy over the attributes (detached, for logging)
    accuracy: Tensor  # mean top-1 accuracy over the attributes
    identity: Tensor  # mean cosine similarity to the x-vector


def dialogue_start(loss_mask: Tensor | None, batch_size: int, device=None) -> Tensor:
    """`[B]` first frame the loss mask trains on (the end of the system prompt)."""
    if loss_mask is None:
        return torch.zeros(batch_size, dtype=torch.long, device=device)
    mask = loss_mask if loss_mask.dim() == 2 else loss_mask.any(1)
    return mask.long().argmax(1)


def scored_steps(frames: Tensor, offset: Tensor, prompt: Tensor | None = None) -> Tensor:
    """`[B, T]` dialogue steps from `offset[B]` frames after the dialogue start on, where the
    proxy losses apply (the encoder has heard some of the user by then). `frames[B, T]` is True
    on the frames to consider: the loss mask, or with `prompt[B]` (the frames before each
    dialogue; default: up to the first True) simply every real frame, so that frames the LM
    loss leaves out still count."""
    t = torch.arange(frames.shape[-1], device=frames.device)
    start = dialogue_start(frames, frames.shape[0]) if prompt is None else prompt
    return frames.bool() & (t >= (start + offset.to(start.device))[:, None])


class SpeakerEmbedding(nn.Module):
    def __init__(self, cfg: SpeakerEmbeddingConfig, lm_dim: int, card: int = 2048, device=None) -> None:
        super().__init__()
        self.cfg, self.card = cfg, card
        kw = {"device": device, "dtype": torch.float32}  # small: float32 weights, autocast computes
        # Mimi latent of every code of every codebook (`load_mimi_`).
        self.register_buffer("latent_table", torch.zeros(cfg.codebooks * card, MIMI_DIM, **kw))
        self.in_norm = RMSNorm(MIMI_DIM, 1e-5, **kw)
        self.in_proj = Linear(MIMI_DIM, cfg.dim, **kw)
        self.empty = nn.Parameter(torch.randn(cfg.dim, **kw) * 0.5)  # ~ a real input (not 0: RMSNorm)
        self.transformer = Transformer(cfg.transformer(), **kw)
        self.out_norm = RMSNorm(cfg.dim, 1e-5, **kw)
        self.inject = Linear(cfg.dim, lm_dim, **kw)
        nn.init.zeros_(self.inject.weight)
        self.register_buffer("inject_scale", torch.ones((), **kw))  # the LM's token-embedding RMS
        self.heads = nn.ModuleDict({a: Linear(cfg.dim, len(v), **kw) for a, v in cfg.attributes.items()})
        self.identity = Linear(cfg.dim, cfg.xvector_dim, **kw)

    @torch.no_grad()
    def load_mimi_(self, mimi) -> SpeakerEmbedding:
        """Fill the latent tables from Mimi's quantizer: `sum_k table_k[code_k]` is exactly
        `mimi.quantizer.decode(codes)`, since the RVQ sum and its output projection are linear."""
        q = mimi.quantizer
        first = q.first.output_proj(q.first.codebooks[0].float())
        rest = [q.rest.output_proj(cb.float()) for cb in q.rest.codebooks[: self.cfg.codebooks - 1]]
        self.latent_table.copy_(torch.cat((first, *rest)))
        return self

    def project(self, embedding: Tensor) -> Tensor:
        """Speaker embedding `[..., dim]` -> its addition to the LM's input `[..., lm_dim]`."""
        return self.inject(embedding) * self.inject_scale

    def latents(self, codes: Tensor) -> Tensor:
        """User codes `[B, 8, T]` -> Mimi latents `[B, T, 512]`."""
        offsets = torch.arange(self.cfg.codebooks, device=codes.device)[:, None] * self.card
        return F.embedding(codes.clamp(0, self.card - 1) + offsets, self.latent_table).sum(1)

    def _inputs(self, codes: Tensor, valid: Tensor) -> Tensor:
        """Encoder inputs `[B, T, dim]` of user codes `[B, 8, T]`: the empty input where not
        `valid` or where a code is not a real one (`ZERO_TOKEN`, the initial token)."""
        valid = valid & ((codes >= 0) & (codes < self.card)).all(1)
        x = self.in_proj(self.in_norm(self.latents(codes)))
        return torch.where(valid[..., None], x, self.empty.to(x.dtype))

    def forward(self, user: Tensor, start: Tensor, delay: int) -> Tensor:
        """Teacher-forced embeddings `[B, T, dim]` per step, from aligned user codes `user[B, 8, T]`
        whose dialogue starts at frame `start[B]` (zero on the prompt steps)."""
        B, _, T = user.shape
        j = torch.arange(T, device=user.device)
        frame = start[:, None] + j - 1 - delay  # the frame encoder position j reads
        codes = user.gather(2, frame.clamp(0, T - 1)[:, None].expand_as(user))
        valid = (frame >= start[:, None]) & (frame < T)
        h = self.out_norm(self.transformer(self._inputs(codes, valid)))
        pos = j - start[:, None]  # step t <- encoder position t - start
        e = h.gather(1, pos.clamp(min=0)[..., None].expand_as(h))
        return e * (pos >= 0)[..., None].to(e.dtype)

    # -- streaming ----------------------------------------------------------------------------
    def init_cache(self, batch_size: int, capacity: int | None = None) -> KVCache:
        return self.transformer.init_cache(batch_size, capacity)

    def step(self, frame: Tensor, active: Tensor, cache: KVCache) -> Tensor:
        """Stream one complete user frame `[B, 8]` -> `[B, 1, dim]`; `active` (a bool scalar)
        is False on the first dialogue steps, before any dialogue frame is complete."""
        valid = active.expand(frame.shape[0], 1)
        return self.out_norm(self.transformer.step(self._inputs(frame[:, :, None], valid), cache))

    # -- proxy losses -------------------------------------------------------------------------
    def proxy_loss(
        self, embedding: Tensor, steps: Tensor, labels: Tensor, xvector: Tensor, identity_weight: float = 1.0
    ) -> ProxyLoss:
        """`embedding[B, T, dim]` on the `steps[B, T]` against the user's `labels[B, A]` (class ids
        in `cfg.attributes` order, -1 = unknown) and centered unit `xvector[B, X]` (zero = unknown).
        Each attribute's cross-entropy is averaged over its known steps, then over the attributes."""
        e, w = embedding.float(), steps.float()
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
        present = torch.stack(present).float()
        attributes = (torch.stack(ce) * present).sum() / present.sum().clamp(min=1)
        accuracy = (torch.stack(acc) * present).sum() / present.sum().clamp(min=1)
        cos = (F.normalize(self.identity(e).float(), dim=-1) * xvector[:, None].float()).sum(-1)
        m = w * (xvector.norm(dim=-1) > 0)[:, None]
        identity = (cos * m).sum() / m.sum().clamp(min=1)
        return ProxyLoss(
            loss=attributes + identity_weight * (1 - identity) * (m.sum() > 0),
            attributes=attributes.detach(),
            accuracy=accuracy.detach(),
            identity=identity.detach(),
        )
