"""molly: a clean, efficient implementation of the Moshi / PersonaPlex full-duplex speech model.

Training:   `load_lm` -> `DuplexLM.forward(codes, loss_mask)` -> `duplex_loss` (or `molly train`)
Inference:  `DuplexGenerator` (tokens) or `DuplexChat` (PCM in / PCM + text out)
Small GPUs: `load_lm(..., quant=QuantConfig())` (int4) and `add_lora_` (QLoRA)
"""

from .chat import DuplexChat
from .checkpoint import (
    convert_lm_state_dict,
    export_lm_state_dict,
    load_lm,
    load_mimi,
    load_text_tokenizer,
    load_voice_embeddings,
    personaplex_voices,
    save_lm,
)
from .config import LMConfig, TransformerConfig, moshiko_7b, personaplex_7b, tiny
from .data import TokenDataset, TokenDatasetWriter, align_text, build_example, collate, encode_dialogue
from .generate import DuplexGenerator, StepOutput
from .lm import DuplexLM, LMOutput, delay_codes, undelay
from .lora import LoRAConfig, add_lora_, load_lora, merge_lora_, save_lora
from .loss import LossOutput, LossWeights, duplex_loss
from .mimi import Mimi
from .prompts import build_system_prompt, wrap_system_tags
from .quant import Int4Weight, QuantConfig, quantize_
from .sampling import SamplingConfig
from .train import TrainConfig, train


def main() -> None:
    from .cli import main as _main

    _main()


__all__ = [
    "DuplexChat",
    "DuplexGenerator",
    "DuplexLM",
    "Int4Weight",
    "LMConfig",
    "LMOutput",
    "LoRAConfig",
    "LossOutput",
    "LossWeights",
    "Mimi",
    "QuantConfig",
    "SamplingConfig",
    "StepOutput",
    "TokenDataset",
    "TokenDatasetWriter",
    "TrainConfig",
    "TransformerConfig",
    "add_lora_",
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
    "load_lora",
    "load_mimi",
    "load_text_tokenizer",
    "load_voice_embeddings",
    "main",
    "merge_lora_",
    "moshiko_7b",
    "personaplex_7b",
    "personaplex_voices",
    "quantize_",
    "save_lm",
    "save_lora",
    "tiny",
    "train",
    "undelay",
    "wrap_system_tags",
]
