"""Token sampling without host synchronisation (safe inside CUDA graphs)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class SamplingConfig:
    """PersonaPlex defaults: audio T=0.8 / top-250, text T=0.7 / top-25."""

    temperature: float = 0.8
    top_k: int = 250
    text_temperature: float = 0.7
    text_top_k: int = 25

    @classmethod
    def greedy(cls) -> SamplingConfig:
        return cls(temperature=0.0, text_temperature=0.0)


def sample(logits: Tensor, temperature: float, top_k: int = 0) -> Tensor:
    """Sample one token per row of `logits[..., V]`; `temperature <= 0` is argmax."""
    if temperature <= 0:
        return logits.argmax(-1)
    logits = logits.float() / temperature
    if 0 < top_k < logits.shape[-1]:
        values, indices = logits.topk(top_k, dim=-1)
        return indices.gather(-1, _gumbel_argmax(values)[..., None])[..., 0]
    return _gumbel_argmax(logits)


def _gumbel_argmax(logits: Tensor) -> Tensor:
    # argmax(log p - log E), E ~ Exp(1)  <=>  a categorical draw; no softmax or multinomial sync.
    noise = torch.empty_like(logits).exponential_().log_()
    return (logits - noise).argmax(-1)
