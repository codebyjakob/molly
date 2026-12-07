"""Training objective: weighted cross-entropy over the text and audio streams.

Defaults follow the PersonaPlex paper (sec. 3.1): acoustic codebooks are down-weighted to 0.02
and padded text to 0.3 relative to the semantic codebook / real text tokens, and the loss is
masked on the hybrid system prompt (pass `loss_mask` to `DuplexLM.forward`).
Each modality is normalised by its own weight sum (as in Moshi / moshi-finetune) and summed.

The output heads are applied chunk by chunk under activation checkpointing, so the float32
logits (`T x 32000` text + `T x 16 x 2048` audio, >1 GB for 2048 frames with gradients) never
exist at once: peak memory is one chunk's logits.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from .config import TEXT_EPAD, TEXT_PAD
from .lm import DuplexLM, LMOutput


@dataclass(frozen=True)
class LossWeights:
    text_pad: float = 0.3  # PAD / EPAD text targets
    semantic: float = 1.0  # codebook 0 of each speaker
    acoustic: float = 0.02  # codebooks 1..7
    user: float = 1.0  # multiplier on the user stream (depth steps 8..15); 0 skips those steps


@dataclass
class LossOutput:
    loss: Tensor
    text: Tensor
    audio: Tensor
    agent_semantic: Tensor  # unweighted mean CE, for logging
    agent_acoustic: Tensor
    user: Tensor


def _ce(head: Callable[[Tensor], Tensor], hidden: Tensor, target: Tensor) -> Tensor:
    logits = head(hidden).float()
    return F.cross_entropy(logits.flatten(0, -2), target.flatten(), reduction="none").view_as(target)


def chunked_cross_entropy(
    head: Callable[[Tensor], Tensor], hidden: Tensor, target: Tensor, dim: int, chunk: int
) -> Tensor:
    """Per-token CE of `head(hidden)` against `target`, computed in chunks of `chunk` along
    `dim` and recomputed in backward (float32 math). `target` must be a valid class everywhere."""
    if not torch.is_grad_enabled() or hidden.shape[dim] <= chunk:
        return _ce(head, hidden, target)
    parts = [
        checkpoint(_ce, head, h, t, use_reentrant=False)
        for h, t in zip(hidden.split(chunk, dim), target.split(chunk, dim), strict=True)
    ]
    return torch.cat(parts, dim)


def _masked_mean(x: Tensor, mask: Tensor) -> Tensor:
    return (x * mask).sum() / mask.sum().clamp(min=1)


def duplex_loss(
    lm: DuplexLM,
    out: LMOutput,
    weights: LossWeights = LossWeights(),
    chunk_frames: int = 512,
    text_scale: Tensor | None = None,
) -> LossOutput:
    """`text_scale[B, T]` optionally multiplies each text target's weight (e.g. 2 on the lexical
    tokens of replies to voice questions); the text loss stays normalized by the weight sum."""
    cpspk = lm.cfg.codebooks_per_speaker

    # Text. Zero-weight targets (initial tokens, `ZERO_TOKEN`, masked frames) become class 0.
    tw = out.text_valid.float() * torch.where(
        (out.text_target == TEXT_PAD) | (out.text_target == TEXT_EPAD), weights.text_pad, 1.0
    )
    if text_scale is not None:
        tw = tw * text_scale
    text_target = torch.where(tw > 0, out.text_target, 0)
    text_ce = chunked_cross_entropy(lm.text_head, out.text_hidden, text_target, 1, chunk_frames)
    text_loss = (text_ce * tw).sum() / tw.sum().clamp(min=1e-6)

    # Audio, step-major [S, N]: per-step weights broadcast over frames.
    S = out.audio_target.shape[0]
    step = torch.arange(S, device=out.audio_target.device)[:, None]
    codebook = step % cpspk
    per_step = torch.where(codebook == 0, weights.semantic, weights.acoustic)
    per_step = per_step * torch.where(step >= cpspk, weights.user, 1.0)
    valid = out.audio_valid.float()
    aw = valid * per_step
    audio_target = torch.where(out.audio_valid, out.audio_target, 0)
    chunk = max(1, chunk_frames * out.text_target.shape[0])
    audio_ce = chunked_cross_entropy(lm.depth.heads, out.audio_hidden, audio_target, 1, chunk)
    audio_loss = (audio_ce * aw).sum() / aw.sum().clamp(min=1e-6)

    ce = audio_ce.detach()
    agent = step < cpspk
    return LossOutput(
        loss=text_loss + audio_loss,
        text=text_loss.detach(),
        audio=audio_loss.detach(),
        agent_semantic=_masked_mean(ce, valid * (agent & (codebook == 0))),
        agent_acoustic=_masked_mean(ce, valid * (agent & (codebook != 0))),
        user=_masked_mean(ce, valid * ~agent),
    )


# --------------------------------------------------------------------------------- distillation
def _kl_rows(head: Callable[[Tensor], Tensor], base: Tensor, tuned: Tensor) -> Tensor:
    """Per-row KL(base || tuned) of `head` logits, `[N]` (float32 math)."""
    lb = head(base).float().log_softmax(-1)
    lt = head(tuned).float().log_softmax(-1)
    return (lb.exp() * (lb - lt)).sum(-1)


def chunked_kl(head: Callable[[Tensor], Tensor], base: Tensor, tuned: Tensor, chunk: int = 2048) -> Tensor:
    """Summed KL(base || tuned) over the rows of `base` / `tuned` `[N, D]`, chunk by chunk and recomputed in
    backward (the vocabulary-sized logits of all rows never exist at once)."""
    total = tuned.new_zeros((), dtype=torch.float32)
    for b, t in zip(base.split(chunk), tuned.split(chunk), strict=True):
        total = total + (checkpoint(_kl_rows, head, b, t, use_reentrant=False) if torch.is_grad_enabled()
                         else _kl_rows(head, b, t)).sum()  # fmt: skip
    return total


@dataclass
class DistillOutput:
    loss: Tensor  # mean KL per text position + mean KL per agent semantic position
    text: Tensor  # (detached, for logging)
    semantic: Tensor


def distill_loss(lm: DuplexLM, tuned: LMOutput, base: LMOutput) -> DistillOutput:
    """Forward KL(base || tuned) of the agent's text and semantic-codebook distributions, averaged over
    the trained positions. `tuned` and `base` are passes over the same rows and tokens (`base` without
    adapters, under `no_grad`; it needs depth step 0 only). Anchors the fine-tuned model to the base
    where the voice is irrelevant (replay, ordinary and anti-stereotype turns)."""
    text = tuned.text_valid
    text_kl = chunked_kl(lm.text_head, base.text_hidden[text], tuned.text_hidden[text]) / text.sum().clamp(min=1)
    semantic = tuned.audio_valid[0]  # depth step 0, [B*T]
    semantic_head = lambda h: lm.depth.heads(h[None])[0]
    sem_kl = chunked_kl(semantic_head, base.audio_hidden[0][semantic], tuned.audio_hidden[0][semantic])
    sem_kl = sem_kl / semantic.sum().clamp(min=1)
    return DistillOutput(text_kl + sem_kl, text_kl.detach(), sem_kl.detach())


def word_steps(out: LMOutput) -> Tensor:
    """`[B, T]`: the trained steps whose text target is a word token (not PAD / EPAD)."""
    return out.text_valid & (out.text_target != TEXT_PAD) & (out.text_target != TEXT_EPAD)
