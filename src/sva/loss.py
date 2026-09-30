"""Training objective: weighted cross-entropy over the text and audio streams.

Defaults follow the PersonaPlex paper (sec. 3.1): acoustic codebooks are down-weighted to 0.02
and padded text to 0.3 relative to the semantic codebook / real text tokens, and the loss is
masked on the hybrid system prompt (pass `loss_mask` to `DuplexLM.forward`).
Each modality is normalised by its own weight sum (as in Moshi / moshi-finetune) and summed.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from .config import TEXT_EPAD, TEXT_PAD
from .lm import LMOutput


@dataclass(frozen=True)
class LossWeights:
    text_pad: float = 0.3  # PAD / EPAD text targets
    semantic: float = 1.0  # codebook 0 of each speaker
    acoustic: float = 0.02  # codebooks 1..7
    user: float = (
        1.0  # multiplier on the user stream (depth steps 8..15); 0 disables it
    )


@dataclass
class LossOutput:
    loss: Tensor
    text: Tensor
    audio: Tensor
    agent_semantic: Tensor  # unweighted mean CE, for logging
    agent_acoustic: Tensor
    user: Tensor


def _weighted_ce(
    logits: Tensor, target: Tensor, weight: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Weighted CE sum, weight sum and the raw per-token CE; float32 math. Targets with zero weight
    (initial tokens before a delayed stream starts, `ZERO_TOKEN`, masked frames) are replaced by 0."""
    target = torch.where(weight > 0, target, torch.zeros_like(target))
    ce = F.cross_entropy(
        logits.flatten(0, -2).float(), target.flatten(), reduction="none"
    )
    ce = ce.view_as(weight)
    return (ce * weight).sum(), weight.sum(), ce


def _masked_mean(x: Tensor, mask: Tensor) -> Tensor:
    return (x * mask).sum() / mask.sum().clamp(min=1)


def duplex_loss(
    out: LMOutput, weights: LossWeights = LossWeights(), codebooks_per_speaker: int = 8
) -> LossOutput:
    # Text.
    tw = out.text_valid.float()
    is_pad = (out.text_target == TEXT_PAD) | (out.text_target == TEXT_EPAD)
    tw = tw * torch.where(is_pad, weights.text_pad, 1.0)
    t_sum, t_norm, _ = _weighted_ce(out.text_logits, out.text_target, tw)
    text_loss = t_sum / t_norm.clamp(min=1e-6)

    # Audio: per-step weights [S] broadcast over [B, T, S].
    S = out.audio_target.shape[-1]
    step = torch.arange(S, device=out.audio_target.device)
    codebook = step % codebooks_per_speaker
    per_step = torch.where(codebook == 0, weights.semantic, weights.acoustic)
    per_step = per_step * torch.where(step >= codebooks_per_speaker, weights.user, 1.0)
    valid = out.audio_valid.float()
    aw = valid * per_step
    a_sum, a_norm, ce = _weighted_ce(out.audio_logits, out.audio_target, aw)
    audio_loss = a_sum / a_norm.clamp(min=1e-6)

    agent = step < codebooks_per_speaker
    return LossOutput(
        loss=text_loss + audio_loss,
        text=text_loss.detach(),
        audio=audio_loss.detach(),
        agent_semantic=_masked_mean(ce, valid * (agent & (codebook == 0))).detach(),
        agent_acoustic=_masked_mean(ce, valid * (agent & (codebook != 0))).detach(),
        user=_masked_mean(ce, valid * ~agent).detach(),
    )
