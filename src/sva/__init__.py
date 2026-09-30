"""sva: a clean re-implementation of the Moshi / PersonaPlex full-duplex speech model.

Training:   `load_lm` -> `DuplexLM.forward(codes, loss_mask)` -> `duplex_loss`
Inference:  `DuplexGenerator` (tokens) or `DuplexChat` (PCM in / PCM + text out)
"""

from .config import LMConfig, TransformerConfig, moshiko_7b, personaplex_7b
from .data import align_text, build_example, collate, encode_dialogue
from .generate import DuplexGenerator, StepOutput
from .lm import DuplexLM, LMOutput, delay_codes, undelay
from .loaders import (
    convert_lm_state_dict,
    export_lm_state_dict,
    load_lm,
    load_mimi,
    load_text_tokenizer,
    load_voice_embeddings,
    personaplex_voices,
)
from .loss import LossOutput, LossWeights, duplex_loss
from .mimi import Mimi
from .prompts import build_system_prompt, wrap_system_tags
from .sampling import SamplingConfig


def main() -> None:
    from .cli import main as _main

    _main()


__all__ = [
    "DuplexGenerator",
    "DuplexLM",
    "LMConfig",
    "LMOutput",
    "LossOutput",
    "LossWeights",
    "Mimi",
    "SamplingConfig",
    "StepOutput",
    "TransformerConfig",
    "align_text",
    "build_example",
    "build_system_prompt",
    "collate",
    "convert_lm_state_dict",
    "delay_codes",
    "duplex_loss",
    "encode_dialogue",
    "export_lm_state_dict",
    "load_lm",
    "load_mimi",
    "load_text_tokenizer",
    "load_voice_embeddings",
    "main",
    "moshiko_7b",
    "personaplex_7b",
    "personaplex_voices",
    "undelay",
    "wrap_system_tags",
]
