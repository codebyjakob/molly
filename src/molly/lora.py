"""Low-rank adapters (LoRA) for `molly.modules.Linear`, including per-step depth weights.

On top of an int4-quantized base model this is QLoRA: the 7B LM then trains in ~6 GB.

    add_lora_(model, LoRAConfig(rank=16))      # freezes everything but the adapters
    ... train ...
    save_lora(model, "adapter.safetensors")    # a few tens of MB
    load_lora(model, "adapter.safetensors")    # later, on a freshly loaded base model

A model's speaker embedding (`molly.speaker_embedding`), if any, counts as part of its adapter:
it is saved and loaded with it, and detached by `lora_disabled`. So does the note slot an
adapter was trained with (`molly.notes`): a model loaded with it sets the slot aside (`note_frames`).
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .modules.linear import Linear


@dataclass(frozen=True)
class LoRAConfig:
    rank: int = 16
    alpha: float = 32.0
    dropout: float = 0.0
    # Regex over module names; default: every linear inside the temporal and depth transformers.
    target: str = r"(depth\.)?transformer\.layers\.\d+\..*"

    @property
    def scale(self) -> float:
        return self.alpha / self.rank


class LoRA(nn.Module):
    """`x -> dropout(x) A^T B^T * alpha / rank`, `A[(S,) r, in]`, `B[(S,) out, r]`; B starts at 0
    so an adapted model is initially identical to its base. Kept in float32 for the optimizer."""

    def __init__(self, base: Linear, cfg: LoRAConfig, device=None) -> None:
        super().__init__()
        lead = () if base.num_steps is None else (base.num_steps,)
        kw = {"device": device, "dtype": torch.float32}
        self.a = nn.Parameter(torch.empty(*lead, cfg.rank, base.in_features, **kw))
        self.b = nn.Parameter(torch.zeros(*lead, base.out_features, cfg.rank, **kw))
        nn.init.uniform_(self.a, -1 / math.sqrt(base.in_features), 1 / math.sqrt(base.in_features))
        self.scale = cfg.scale
        self.dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()

    def _cast(self, x: Tensor) -> tuple[Tensor, Tensor]:
        # Under autocast F.linear / bmm cast by themselves; outside it, match the activations.
        return self.a.to(x.dtype), self.b.to(x.dtype)

    def forward(self, x: Tensor) -> Tensor:
        a, b = self._cast(x)
        x = self.dropout(x)
        if a.dim() == 2:
            return F.linear(F.linear(x, a), b) * self.scale
        steps = slice(0, x.shape[0])
        return torch.bmm(torch.bmm(x, a[steps].mT), b[steps].mT) * self.scale

    def forward_shared(self, x: Tensor, num_steps: int) -> Tensor:
        """`x[N, in]` shared by all steps -> `[S, N, out]`."""
        a, b = self._cast(x)
        h = F.linear(self.dropout(x), a[:num_steps].flatten(0, 1))  # [N, S * r]
        h = h.view(x.shape[0], num_steps, -1).transpose(0, 1)
        return torch.bmm(h, b[:num_steps].mT) * self.scale

    def step(self, x: Tensor, s: int) -> Tensor:
        a, b = self._cast(x)
        return F.linear(F.linear(self.dropout(x), a[s]), b[s]) * self.scale

    def delta(self) -> Tensor:
        """The dense weight update `B A * scale`, shaped like the base weight."""
        return (self.b @ self.a) * self.scale


def lora_layers(model: nn.Module) -> dict[str, Linear]:
    return {n: m for n, m in model.named_modules() if isinstance(m, Linear) and m.lora is not None}


@contextmanager
def lora_disabled(model: nn.Module) -> Iterator[nn.Module]:
    """The base model inside the block (adapters, speaker embedding and note slot detached, no
    copy). CUDA graphs captured before or inside the block keep what they captured: build
    generators where they are used."""
    layers = lora_layers(model)
    adapters = {name: layer.lora for name, layer in layers.items()}
    speaker, note_frames = getattr(model, "speaker", None), getattr(model, "note_frames", 0)
    for layer in layers.values():
        layer.lora = None
    if speaker is not None:
        model.speaker = None
    model.note_frames = 0  # the base model has no note slot
    try:
        yield model
    finally:
        for name, layer in layers.items():
            layer.lora = adapters[name]
        if speaker is not None:
            model.speaker = speaker
        model.note_frames = note_frames


def add_lora_(model: nn.Module, cfg: LoRAConfig = LoRAConfig(), freeze: bool = True) -> nn.Module:
    """Attach adapters to every `Linear` whose name fully matches `cfg.target`; with `freeze`,
    adapters become the only trainable parameters."""
    pattern = re.compile(cfg.target)
    added = 0
    for name, module in model.named_modules():
        if isinstance(module, Linear) and module.lora is None and pattern.fullmatch(name):
            module.lora = LoRA(module, cfg, device=module.weight.device)
            added += 1
    if not added:
        raise ValueError(f"no Linear matches {cfg.target!r}")
    if freeze:
        for name, p in model.named_parameters():
            p.requires_grad_(".lora." in f".{name}")
    model.lora_config = cfg
    return model


@torch.no_grad()
def merge_lora_(model: nn.Module) -> nn.Module:
    """Fold every adapter into its (dense) base weight and remove it."""
    if getattr(model, "speaker", None) is not None:
        raise ValueError("a speaker embedding is a module of its own: it cannot be merged into the weights")
    for name, layer in lora_layers(model).items():
        if layer.quantized:
            raise ValueError(f"{name}: merge adapters into a dense (non-quantized) model")
        layer.weight.copy_(layer.weight.float() + layer.lora.delta())  # fp32 sum, one rounding
        layer.lora = None
    return model


def lora_state_dict(model: nn.Module) -> dict[str, Tensor]:
    return {n: p.detach() for n, p in model.named_parameters() if ".lora." in f".{n}"}


def save_lora(model: nn.Module, path: str | Path) -> None:
    from safetensors.torch import save_file

    meta = {"lora_config": json.dumps(asdict(model.lora_config))}
    if getattr(model, "note_frames", 0):
        meta["note_frames"] = str(model.note_frames)
    tensors = lora_state_dict(model)
    if (speaker := getattr(model, "speaker", None)) is not None:
        meta["speaker_config"] = json.dumps(asdict(speaker.cfg))
        tensors |= {f"speaker.{k}": v.detach() for k, v in speaker.state_dict().items()}
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(path), meta)


def load_lora(model: nn.Module, path: str | Path, freeze: bool = True) -> nn.Module:
    """Attach the adapters saved by `save_lora` to `model` and load their weights."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata()
        tensors = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
    add_lora_(model, LoRAConfig(**json.loads(meta["lora_config"])), freeze=freeze)
    model.note_frames = int(meta.get("note_frames", 0))
    speaker = {k.removeprefix("speaker."): tensors.pop(k) for k in list(tensors) if k.startswith("speaker.")}
    if "speaker_config" in meta:
        from .speaker_embedding import SpeakerEmbedding, SpeakerEmbeddingConfig

        cfg = SpeakerEmbeddingConfig(**json.loads(meta["speaker_config"]))
        model.speaker = SpeakerEmbedding(cfg, model.cfg.temporal.dim, model.cfg.card, device=model.device)
        model.speaker.load_state_dict(speaker)
    missing = set(lora_state_dict(model)) - set(tensors)
    if missing:
        raise KeyError(f"adapter file lacks {sorted(missing)[:4]}")
    params = dict(model.named_parameters())
    for name, t in tensors.items():
        p = params[name].data
        if t.shape != p.shape and t.shape[1:] == p.shape[1:]:  # per-step adapter, other step count
            n = min(len(t), len(p))  # extra model steps keep B = 0, i.e. no update
            p[:n].copy_(t[:n])
        else:
            p.copy_(t)
    return model
