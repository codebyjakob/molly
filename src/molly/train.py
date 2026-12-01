"""Training: full fine-tuning, LoRA, QLoRA (int4 base + LoRA) or from scratch, on one GPU.

PersonaPlex recipe (full fine-tuning): AdamW, cosine decay, temporal lr 2e-6, depth lr 4e-6,
batch 32 x 2048 frames = 163.84 s, loss masked on the system prompt. That needs datacenter GPUs;
QLoRA trains the 7B model on an 8 GB consumer GPU:

    molly prepare --manifest dialogues.jsonl --out data/
    molly train --data data/ --out runs/qlora --quant --lora-rank 16 --seq-len 1024

Every `TrainConfig` field is a `molly train` flag. A run directory holds `config.json`, the
weights (`adapter.safetensors` for LoRA runs, `model.safetensors` otherwise) and `state.pt`
(optimizer, schedule, RNG), so re-running the same command resumes. LoRA runs also keep every
checkpoint's adapter (`adapter_000250.safetensors`, ...), to pick the step by validation loss.

`--speaker <spec>` adds a speaker embedding (`molly.speaker_embedding`) trained with the adapters,
e.g. `--speaker mimi:dim=256` (a trainable encoder) or `--speaker wavlm` (a frozen one, read from its
`molly speaker embed` cache). With speaker targets in the data (`molly speaker targets`) its proxy
losses add to the LM loss.
"""

from __future__ import annotations

import dataclasses
import json
import math
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .checkpoint import PERSONAPLEX_REPO, load_lm, save_lm
from .config import PRESETS, personaplex_7b
from .data import TokenDataset, TokenMixture, frame_stats, open_tokens
from .lm import DuplexLM
from .lora import LoRAConfig, add_lora_, load_lora, save_lora
from .loss import LossWeights, duplex_loss
from .quant import QuantConfig
from .speaker_embedding import SpeakerConfig, attach_speaker_, scored_steps


@dataclass
class TrainConfig:
    data: str  # directory written by `molly prepare`, or a mixture `dir:weight,dir:weight,...`
    out: str  # run directory (resumes if it already holds a run)
    init: str | None = PERSONAPLEX_REPO  # checkpoint (HF repo, file or dir); None = random init
    model: str | None = None  # config preset; default: the checkpoint's own (PersonaPlex-7B)
    dtype: str = "bfloat16"  # weight dtype; "float32" keeps fp32 master weights (full FT)
    quant: bool = False  # int4 base weights (QLoRA; needs lora_rank > 0)
    lora_rank: int = 0  # 0 = train all weights
    lora_alpha: float = 32.0
    lora_dropout: float = 0.0
    seq_len: int = 2048  # longest example in frames (12.5 per second); batches pad to their longest
    batch_size: int = 1
    grad_accum: int = 32
    steps: int = 1000
    warmup: int = 50
    lr: float | None = None  # temporal lr; default 2e-6 (full) or 1e-4 (LoRA)
    depth_lr_scale: float = 2.0  # depth lr = scale * lr (PersonaPlex: 4e-6 vs 2e-6)
    min_lr_ratio: float = 0.0
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    text_pad_weight: float = 0.3
    semantic_weight: float = 1.0
    acoustic_weight: float = 0.02
    user_weight: float = 1.0  # 0 skips the user-stream depth steps entirely
    speaker: str | None = None  # a speaker embedding, e.g. "mimi:dim=256" (LoRA runs; `molly.speaker_embedding`)
    speaker_lr: float = 1e-3
    speaker_weight: float = 1.0  # its proxy losses (attributes + identity) relative to the LM loss
    grad_checkpointing: bool = True
    offload_optimizer: bool | None = None  # AdamW state in CPU memory; None = on for QLoRA
    compile: bool = True  # regional torch.compile of the transformer layers
    log_every: int = 10
    save_every: int = 250  # LoRA runs keep each checkpoint's adapter as well
    seed: int = 0
    device: str = "cuda"

    def loss_weights(self) -> LossWeights:
        return LossWeights(self.text_pad_weight, self.semantic_weight, self.acoustic_weight, self.user_weight)


def cosine_schedule(optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int = 0, min_ratio: float = 0.0):
    """Linear warm-up then cosine decay to `min_ratio` of each group's base lr."""

    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


class OffloadedAdamW(torch.optim.AdamW):
    """AdamW whose float32 master weights and moments live in pinned CPU memory (ZeRO-offload
    on one GPU): the GPU only keeps the trainable weights and their gradients, saving 12 bytes
    per trainable parameter. Meant for adapters, whose optimizer step is tiny next to the
    forward / backward passes it follows (one transfer each way per optimizer step)."""

    def __init__(self, groups: list[dict], **kwargs) -> None:
        self._pairs: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
        cpu_groups = []
        for group in groups:
            masters = []
            for p in group["params"]:
                master = torch.empty(p.shape, dtype=torch.float32, device="cpu", pin_memory=p.is_cuda).copy_(p.detach())
                master.grad = torch.zeros(p.shape, dtype=torch.float32, device="cpu", pin_memory=p.is_cuda)
                self._pairs.append((p, master))
                masters.append(master)
            cpu_groups.append({**group, "params": masters})
        super().__init__(cpu_groups, foreach=True, **kwargs)
        self._cuda_devices = {p.device for p, _ in self._pairs if p.is_cuda}

    @torch.no_grad()
    def step(self, closure=None):
        for p, master in self._pairs:
            if p.grad is not None:
                master.grad.copy_(p.grad, non_blocking=True)
            else:
                master.grad.zero_()
        for device in self._cuda_devices:
            torch.cuda.current_stream(device).synchronize()
        super().step()
        for p, master in self._pairs:
            p.copy_(master, non_blocking=True)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p, _ in self._pairs:
            p.grad = None


def build_optimizer(
    model: DuplexLM,
    lr: float,
    depth_lr: float,
    weight_decay: float = 0.0,
    offload: bool = False,
    module_lr: dict[str, float] | None = None,
) -> torch.optim.Optimizer:
    groups = model.param_groups(lr, weight_decay, depth=depth_lr, **(module_lr or {}))
    kwargs = {"betas": (0.9, 0.95), "eps": 1e-8}
    if offload:
        return OffloadedAdamW(groups, **kwargs)
    fused = all(p.is_cuda for p in model.parameters() if p.requires_grad)
    return torch.optim.AdamW(groups, fused=fused or None, **kwargs)


def build_model(cfg: TrainConfig, data: TokenDataset | TokenMixture, resume: Path | None = None) -> DuplexLM:
    """`data`: what a new speaker embedding takes its proxy heads and standardization from."""
    device, dtype = torch.device(cfg.device), getattr(torch, cfg.dtype)
    if cfg.quant and not cfg.lora_rank:
        raise ValueError("quantized weights are frozen: QLoRA needs --lora-rank > 0")
    if cfg.speaker and not cfg.lora_rank:
        raise ValueError("the speaker embedding trains with adapters: it needs --lora-rank > 0")
    preset = PRESETS[cfg.model]() if cfg.model else None
    # Without a user-stream loss only the agent depth steps are built (less memory and compute).
    dep_q = (preset or personaplex_7b()).codebooks_per_speaker if cfg.user_weight == 0 else None
    weights = resume / "model.safetensors" if resume and (resume / "model.safetensors").exists() else None
    if weights or cfg.init:
        quant = QuantConfig() if cfg.quant else None
        model = load_lm(weights or cfg.init, preset, device, dtype, quant, dep_q)
    else:
        if preset is None:
            raise ValueError("training from scratch (no --init) needs a --model preset")
        torch.manual_seed(cfg.seed)
        model = DuplexLM(preset if dep_q is None else dataclasses.replace(preset, dep_q=dep_q), device, dtype)
    if cfg.lora_rank:
        adapter = resume / "adapter.safetensors" if resume else None
        if adapter and adapter.exists():
            load_lora(model, adapter)
        else:
            add_lora_(model, LoRAConfig(cfg.lora_rank, cfg.lora_alpha, cfg.lora_dropout))
    if cfg.speaker and model.speaker is None:
        targets = {"attributes": data.speaker_attributes or {}, "xvector_dim": data.xvector_dim}
        speaker = attach_speaker_(model, SpeakerConfig.parse(cfg.speaker, **targets))
        if not speaker.encoder.trainable:
            speaker.standardize_(*frame_stats(data, speaker.source, speaker.encoder.warmup))
    elif cfg.speaker and SpeakerConfig.parse(cfg.speaker).spec != model.speaker.cfg.spec:
        raise ValueError(f"the run's adapter has the speaker embedding {model.speaker.cfg.spec}, not {cfg.speaker}")
    model.enable_gradient_checkpointing(cfg.grad_checkpointing)
    if cfg.compile:
        model.compile_layers()
    return model.train()


def _save(model: DuplexLM, opt, sched, step: int, rng: np.random.Generator, cfg: TrainConfig, out: Path) -> None:
    if cfg.lora_rank:
        adapter = out / f"adapter_{step:06d}.safetensors"
        save_lora(model, adapter)
        shutil.copyfile(adapter, out / "adapter.safetensors")
    else:
        save_lm(model, out / "model.safetensors")
    state = {
        "step": step,
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict(),
        "rng": rng.bit_generator.state,
    }
    torch.save(state, out / "state.pt")


def train(cfg: TrainConfig) -> DuplexLM:
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    resume = out if (out / "state.pt").exists() else None
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    torch.backends.cuda.matmul.allow_tf32 = True

    data = open_tokens(cfg.data)
    model = build_model(cfg, data, resume)
    speaker = model.speaker is not None
    source = model.speaker.source if speaker else None
    proxy = speaker and model.speaker.has_proxy
    if proxy and data.speaker_attributes is None:
        raise ValueError("the speaker embedding has proxy heads but the data no targets (`molly speaker targets`)")
    lr = cfg.lr or (1e-4 if cfg.lora_rank else 2e-6)
    offload = cfg.quant if cfg.offload_optimizer is None else cfg.offload_optimizer
    module_lr = {"speaker": cfg.speaker_lr} if speaker else None
    opt = build_optimizer(model, lr, cfg.depth_lr_scale * lr, cfg.weight_decay, offload, module_lr)
    sched = cosine_schedule(opt, cfg.steps, cfg.warmup, cfg.min_lr_ratio)
    rng = np.random.default_rng(cfg.seed)
    start = 0
    if resume:
        state = torch.load(resume / "state.pt", map_location="cpu", weights_only=False)
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        rng.bit_generator.state = state["rng"]
        start = state["step"]
        print(f"resuming from step {start}")

    weights = cfg.loss_weights()
    depth_steps = model.cfg.codebooks_per_speaker if weights.user == 0 else None
    # The speaker embedding's gradients are clipped on their own: the adapters' updates stay as without it.
    trainable = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("speaker.")]
    speaker_params = [p for p in model.speaker.parameters() if p.requires_grad] if speaker else []
    n_train = sum(p.numel() for p in trainable + speaker_params)
    print(f"{len(data)} examples ({data.num_frames / 12.5 / 3600:.1f} h), {n_train / 1e6:.1f}M trainable parameters")
    device = torch.device(cfg.device)
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    tic, frames = time.perf_counter(), 0
    for step in range(start, cfg.steps):
        metrics = torch.zeros(9 if proxy else 6, device=device)
        for _ in range(cfg.grad_accum):
            batch = data.sample(cfg.batch_size, cfg.seq_len, rng, source).to(device)
            with autocast:
                pred = model(batch.codes, batch.loss_mask, depth_steps, batch.prompt, batch.speaker)
                loss = duplex_loss(model, pred, weights)
                total = loss.loss
                if proxy:
                    t = batch.targets
                    steps = scored_steps(batch.codes[:, 0] >= 0, t["start"])  # (every real frame)
                    proxies = model.speaker.proxy_loss(pred.speaker, steps, t["labels"], t["xvector"])
                    total = total + cfg.speaker_weight * proxies.loss
            (total / cfg.grad_accum).backward()
            parts = [loss.loss.detach(), loss.text, loss.audio, loss.agent_semantic, loss.agent_acoustic, loss.user]
            if proxy:
                parts += [proxies.attributes, proxies.accuracy, proxies.identity]
            metrics += torch.stack(parts) / cfg.grad_accum
            frames += batch.loss_mask.numel()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, cfg.max_grad_norm)
        if speaker:
            speaker_norm = torch.nn.utils.clip_grad_norm_(speaker_params, cfg.max_grad_norm)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)

        if (step + 1) % cfg.log_every == 0 or step == start:
            m = metrics.tolist()  # the only host sync of the step
            dt, tic = time.perf_counter() - tic, time.perf_counter()
            mem = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
            extra = f" | speaker gnorm {speaker_norm.item():.2f}" if speaker else ""
            if proxy:
                extra += f" ce {m[6]:.3f} acc {m[7]:.3f} cos {m[8]:.3f}"
            print(
                f"step {step + 1:6d} | loss {m[0]:.4f} text {m[1]:.3f} audio {m[2]:.3f} "
                f"(sem {m[3]:.3f} ac {m[4]:.3f} user {m[5]:.3f}) | gnorm {grad_norm.item():.2f} "
                f"lr {sched.get_last_lr()[0]:.2e} | {frames / dt:.0f} frames/s | {mem:.2f} GiB{extra}",
                flush=True,
            )
            frames = 0
        if (step + 1) % cfg.save_every == 0 or step + 1 == cfg.steps:
            _save(model, opt, sched, step + 1, rng, cfg, out)
    return model
