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

`--voice <spec>` adds a voice embedding (`molly.voice.embedding`: speech-gated front end, fused
encoder, gated FiLM) that trains with the adapters, read from its `molly voice embed` cache. One
stage, from a pre-aligned encoder (`molly voice prealign`): the voice modules warm up alone for
`--lora-start` steps, then the adapters join:

    molly train --data .../voice:0.45,.../paraling:0.1,.../tailored:0.15,.../normal:0.1,.../replay:0.2 \
        --voice <spec> --voice-init runs/prealign/encoder.safetensors --lora-rank 16 --lr 3e-5 \
        --encoder-lr 1e-4 --lora-start 150 --proxy-weight 0.15 --reply-weight 3 --codebook-dropout 0.4 \
        --swap-weight 0.5 --kl-weight 0.5 --user-weight 0 ...

Rows are told apart by kind (their dataset's directory name): `--kl-kinds` get the KL to the base
model, `--dropout-kinds` lose the user's acoustic codebooks at rate `--codebook-dropout` (the voice
must then come from z), and the FiLM gates are logged for `--voice-kinds` and the others apart. The
replies to voice questions (`molly.data.Batch.reply`) get `--reply-weight` and the swap hinge. With
the user's labels in the data (`molly speaker targets`), `--proxy-weight` keeps z informative: the
encoder's attribute heads classify every update a row hears.
Every run seeds the adapters' and the voice embedding's initialization with `--seed`.
"""

from __future__ import annotations

import dataclasses
import functools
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
from .data import TokenDataset, TokenMixture, open_tokens
from .lm import DuplexLM, LMOutput
from .lora import LoRAConfig, add_lora_, load_lora, lora_disabled, save_lora
from .loss import LossWeights, chunked_cross_entropy, distill_loss, duplex_loss
from .quant import QuantConfig
from .voice.embedding import VoiceConfig, attach_voice_, load_voice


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
    voice: str | None = None  # a voice embedding's spec (`molly.voice.embedding.VoiceConfig`; "" = the default)
    voice_init: str | None = None  # start it from a checkpoint (pre-alignment's encoder, or an adapter)
    voice_lr: float = 3e-4  # the injections' (KV, FiLM, depth, input) peak lr, after `voice_warmup` steps ...
    voice_gate_lr_scale: float = 4.0  # multiplier for SpeakerKV per-head gates / null_bias / logit_scale
    encoder_lr: float = 1e-4  # ... and the encoder's (fusion, heads) ...
    voice_min_lr_ratio: float = 1 / 3  # ... cosine-decayed to this share by `lora_start` (or the end), then kept
    voice_warmup: int = 20
    voice_weight_decay: float = 0.01
    voice_max_grad_norm: float = 1.0  # its gradients are clipped on their own
    lora_start: int = 0  # steps before the adapters train (the voice embedding warms up alone)
    proxy_weight: float = 0.0  # the encoder's attribute loss on z (needs `molly speaker targets`)
    voice_kinds: str = "voice,paraling,tailored,personalize"  # kinds about the voice (their gates are logged apart)
    reply_weight: float = 1.0  # text-loss multiplier on the lexical tokens of replies to voice questions
    swap_weight: float = 0.0  # hinge: the own voice beats the batch's least similar one on those tokens ...
    swap_margin: float = 0.12  # ... by this many nats per word (the swapped CE capped at the zeroed one)
    mask_abstain_swap: bool = False  # exclude speaker-invariant abstention rows (`Batch.abstain`) from `_swap`
    null_sparsity_weight: float = 0.0  # penalize SpeakerKV speaker attention mass on `kl_kinds` (and abstention replies)
    kl_weight: float = 0.0  # forward KL(base || tuned) of text and agent semantic tokens on `kl_kinds` rows
    kl_kinds: str = "normal,replay,stereo"
    codebook_dropout: float = 0.0  # share of `dropout_kinds` rows that lose the user's acoustic codebooks
    dropout_kinds: str = "voice,paraling,tailored,personalize"
    grad_checkpointing: bool = True
    offload_optimizer: bool | None = None  # AdamW state in CPU memory; None = on for QLoRA
    compile: bool = True  # regional torch.compile of the transformer layers
    log_every: int = 10
    save_every: int = 250  # LoRA runs keep each checkpoint's adapter as well
    max_minutes: float = 0.0  # stop (and save) once training has run this long, e.g. a cloud budget; 0: no limit
    seed: int = 0
    device: str = "cuda"

    def loss_weights(self) -> LossWeights:
        return LossWeights(self.text_pad_weight, self.semantic_weight, self.acoustic_weight, self.user_weight)


def cosine_factor(total_steps: int, warmup_steps: int = 0, min_ratio: float = 0.0, start: int = 0):
    """Zero before `start`, then linear warm-up and cosine decay to `min_ratio` at `total_steps`
    (constant after)."""

    def factor(step: int) -> float:
        step -= start
        if step < 0:
            return 0.0
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - start - warmup_steps))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return factor


def cosine_schedule(optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int = 0, min_ratio: float = 0.0):
    """Linear warm-up then cosine decay to `min_ratio` of each group's base lr."""
    return torch.optim.lr_scheduler.LambdaLR(optimizer, cosine_factor(total_steps, warmup_steps, min_ratio))


def _voice_factor(total_steps: int, warmup_steps: int, min_ratio: float, lora_start: int):
    """Linear warmup, smooth cosine decay to `min_ratio` by `lora_start`, then gentle cosine anneal to `end_ratio`."""
    end_ratio = min(0.05, min_ratio)

    def factor(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        if lora_start > warmup_steps and step < lora_start:
            progress = (step - warmup_steps) / max(1, lora_start - warmup_steps)
            return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
        phase2_start = max(warmup_steps, lora_start)
        start_val = min_ratio if lora_start > warmup_steps else 1.0
        progress = min(1.0, (step - phase2_start) / max(1, total_steps - phase2_start))
        return end_ratio + (start_val - end_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return factor


def schedule(optimizer: torch.optim.Optimizer, cfg: TrainConfig) -> torch.optim.lr_scheduler.LambdaLR:
    """Per group: the voice embedding warms up, decays to `voice_min_lr_ratio` by `lora_start`, and
    smoothly anneals to the end; the adapters (or LM weights) start at `lora_start`, warm up and decay."""
    voice = _voice_factor(cfg.steps, cfg.voice_warmup, cfg.voice_min_lr_ratio, cfg.lora_start)
    lm = cosine_factor(cfg.steps, cfg.warmup, cfg.min_lr_ratio, cfg.lora_start)
    other = cosine_factor(cfg.steps, cfg.warmup, cfg.min_lr_ratio)
    kinds = [g["name"].removesuffix("_no_decay") for g in optimizer.param_groups]
    factors = [
        voice if k in ("voice", "voice_encoder", "voice_gate") else lm if k in ("default", "depth") else other
        for k in kinds
    ]
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factors)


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
                if master.grad is None:
                    master.grad = torch.zeros(p.shape, dtype=torch.float32, device="cpu", pin_memory=p.is_cuda)
                master.grad.copy_(p.grad, non_blocking=True)
            else:
                master.grad = None  # (AdamW skips it: frozen for now, e.g. adapters before `lora_start`)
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
    weight_decay: float | dict[str, float] = 0.0,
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
    """`data`: what a new voice embedding takes its standardization and its heads' vocabulary from."""
    device, dtype = torch.device(cfg.device), getattr(torch, cfg.dtype)
    if cfg.quant and not cfg.lora_rank:
        raise ValueError("quantized weights are frozen: QLoRA needs --lora-rank > 0")
    if cfg.voice is not None and not cfg.lora_rank:
        raise ValueError("the voice embedding trains with adapters: it needs --lora-rank > 0")
    if cfg.voice_init and cfg.voice is None:
        raise ValueError("--voice-init starts a voice embedding: give its --voice spec ('' for the default)")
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
            load_lora(model, adapter)  # (with its voice embedding)
        else:
            torch.manual_seed(cfg.seed)  # (the same adapters for every run of a seed, with or without voice)
            add_lora_(model, LoRAConfig(cfg.lora_rank, cfg.lora_alpha, cfg.lora_dropout))
    if cfg.voice is not None and model.voice is None:
        torch.manual_seed(cfg.seed)  # (the same voice embedding for every run of a seed)
        wanted = VoiceConfig.parse(cfg.voice)
        if cfg.voice_init:  # (with the standardization and the heads it was trained with)
            voice = load_voice(model, cfg.voice_init, wanted)
        else:
            from .voice.cache import feature_stats

            voice = attach_voice_(model, wanted, data.speaker_attributes)
            voice.encoder.standardize_(*feature_stats(data, voice.source))
        voice.requires_grad_(True)
    elif cfg.voice is not None and VoiceConfig.parse(cfg.voice) != model.voice.cfg:
        raise ValueError(f"the run's adapter has the voice embedding {model.voice.cfg.spec}, not {cfg.voice!r}")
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


def _pair(m: dict[str, float], key: str, fmt: str) -> str:
    """`voice/other` of a metric logged for the voice rows and the others."""
    nan = float("nan")
    return f"{m.get(key + '_voice', nan):{fmt}}/{m.get(key + '_other', nan):{fmt}}"


def _step_mean(values: list[torch.Tensor], steps: torch.Tensor) -> torch.Tensor:
    """Mean of the per-layer `values[i][B, T]` over `steps[B, T]` (NaN if none, or no values)."""
    n = steps.sum()
    if not values or not bool(n > 0):
        return torch.full((), float("nan"), device=steps.device)
    return (torch.stack(values, -1).float().mean(-1) * steps).sum() / n


def _swap(
    model: DuplexLM,
    pred: LMOutput,
    reply: torch.Tensor,
    margin: float,
    bank: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
):
    """The swap hinge on the replies to voice questions (`reply[B, T]`, `molly.data.Batch.reply`) that
    hear an update: per row, `relu(margin - (min(CE_swap, CE_zeroed) - CE_own))`, CE the mean over those
    tokens, swap the batch's least similar voice (`VoiceContext.dissimilar`, or least similar cached
    voice in `bank` when `batch_size == 1`), zeroed none (without gradients). Capping the swapped CE at
    the zeroed one leaves no margin to win by making the swapped voice worse than none at all. Both run
    from where the voice enters (`DuplexLM.resume_text`).
    Returns the hinge and the mean uncapped margin `CE_swap - CE_own` (detached; NaN without rows)."""
    ctx = pred.voice
    steps = reply & ctx.heard
    rows = steps.any(1)
    zero = pred.text_hidden.new_zeros((), dtype=torch.float32)
    if not bool(rows.any()):
        return zero, torch.full_like(zero, float("nan"))
    active = steps[rows]
    row_id = torch.arange(active.shape[0], device=active.device)[:, None].expand_as(active)[active]
    tgt = pred.text_target[rows][active]
    denom = active.float().sum(1).clamp(min=1)

    def ce(h: torch.Tensor) -> torch.Tensor:
        vals = torch.nn.functional.cross_entropy(model.text_head(h[active]).float(), tgt, reduction="none")
        return vals.new_zeros(active.shape[0]).scatter_add_(0, row_id, vals) / denom

    entry = ctx.entry[rows]
    own = ce(pred.text_hidden[rows])
    if ctx.z.shape[0] > 1:
        swap_ctx = ctx.swapped(ctx.dissimilar()).select(rows)
    elif bank:
        z_cur = ctx.z[0].detach().float().flatten(1)
        real_cur = ctx.real[0].float()[:, None]
        cur_mean = torch.nn.functional.normalize((z_cur * real_cur).sum(0) / real_cur.sum(0).clamp(min=1), dim=-1)
        neg_z = min(bank, key=lambda item: float((cur_mean * item[0]).sum()))[1].to(ctx.z.device, ctx.z.dtype)
        U = ctx.z.shape[1]
        idx = torch.arange(U, device=ctx.z.device).clamp(max=neg_z.shape[0] - 1)
        swap_ctx = ctx.replaced(neg_z[idx][None]).select(rows)
    else:
        return zero, torch.full_like(zero, float("nan"))
    swap = ce(model.resume_text(entry, swap_ctx))
    with torch.no_grad():
        zeroed = ce(model.resume_text(entry, ctx.zeroed().select(rows)))
    return torch.relu(margin - (torch.minimum(swap, zeroed) - own)).mean(), (swap - own).detach().mean()


def _kinds(spec: str) -> set[str]:
    return {k.strip() for k in spec.split(",") if k.strip()}


def _set_lora_trainable(model: DuplexLM, on: bool) -> None:
    for name, p in model.named_parameters():
        if ".lora." in f".{name}":
            p.requires_grad_(on)


def train(cfg: TrainConfig) -> DuplexLM:
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    resume = out if (out / "state.pt").exists() else None
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    torch.backends.cuda.matmul.allow_tf32 = True

    data = open_tokens(cfg.data)
    model = build_model(cfg, data, resume)
    voice = model.voice is not None
    voice_source = model.voice.source if voice else None
    vocab = data.speaker_attributes
    if cfg.proxy_weight > 0 and not (voice and model.voice.encoder.heads and vocab):
        raise ValueError("--proxy-weight needs a voice embedding with heads and the user's labels (`speaker targets`)")
    lr = cfg.lr or (1e-4 if cfg.lora_rank else 2e-6)
    offload = cfg.quant if cfg.offload_optimizer is None else cfg.offload_optimizer
    module_lr = (
        {"voice": cfg.voice_lr, "voice_encoder": cfg.encoder_lr, "voice_gate": cfg.voice_lr * cfg.voice_gate_lr_scale}
        if voice
        else {}
    )
    decay = {"default": cfg.weight_decay, "depth": cfg.weight_decay}
    decay["voice"] = decay["voice_encoder"] = cfg.voice_weight_decay
    decay["voice_gate"] = 0.0
    opt = build_optimizer(model, lr, cfg.depth_lr_scale * lr, decay, offload, module_lr)
    sched = schedule(opt, cfg)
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
    # The voice embedding's gradients are clipped on their own: the adapters' updates stay as without it.
    trainable = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("voice.")]
    voice_params = [p for p in model.voice.parameters() if p.requires_grad] if voice else []
    n_train = sum(p.numel() for p in trainable + voice_params)
    print(
        f"{len(data)} examples ({data.num_frames / 12.5 / 3600:.1f} h), {n_train / 1e6:.1f}M trainable parameters"
        + (f" ({sum(p.numel() for p in voice_params) / 1e6:.1f}M voice)" if voice else "")
    )
    kl_kinds, drop_kinds, voice_kinds = _kinds(cfg.kl_kinds), _kinds(cfg.dropout_kinds), _kinds(cfg.voice_kinds)
    user_acoustic = torch.tensor(list(model.cfg.user_streams)[1:])
    device = torch.device(cfg.device)
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    lora_frozen = cfg.lora_rank > 0 and start < cfg.lora_start
    if lora_frozen:
        _set_lora_trainable(model, False)

    tic, frames = time.perf_counter(), 0
    t_start = tic
    swap_bank: list[tuple[torch.Tensor, torch.Tensor]] = []
    for step in range(start, cfg.steps):
        if lora_frozen and step >= cfg.lora_start:
            _set_lora_trainable(model, True)
            lora_frozen = False
            print(f"step {step}: the adapters start training", flush=True)
        sums: dict[str, torch.Tensor] = {}
        counts: dict[str, torch.Tensor] = {}
        log = functools.partial(_log, sums, counts)

        for _ in range(cfg.grad_accum):
            batch = data.sample(cfg.batch_size, cfg.seq_len, rng, voice_source).to(device)
            B = batch.codes.shape[0]
            about_voice = batch.rows_of(voice_kinds)
            drop = None
            if cfg.codebook_dropout > 0:
                chosen = batch.rows_of(drop_kinds) & torch.from_numpy(rng.random(B) < cfg.codebook_dropout).to(device)
                drop = torch.zeros(B, model.cfg.num_streams, dtype=torch.bool, device=device)
                drop[:, user_acoustic.to(device)] = chosen[:, None]
            text_scale = 1 + (cfg.reply_weight - 1) * batch.reply.float() if cfg.reply_weight != 1.0 else None
            with autocast:
                pred = model(batch.codes, batch.loss_mask, depth_steps, batch.prompt, batch.voice, drop)
                loss = duplex_loss(model, pred, weights, text_scale=text_scale)
                total = loss.loss
                if cfg.kl_weight > 0 and bool((rows := batch.rows_of(kl_kinds)).any()):
                    with torch.no_grad(), lora_disabled(model):  # (the base hears every input stream)
                        base = model(batch.codes[rows], batch.loss_mask[rows], 1)
                    distilled = distill_loss(model, pred.select(rows), base)
                    total = total + cfg.kl_weight * distilled.loss
                    log("kl_text", distilled.text)
                    log("kl_semantic", distilled.semantic)
                if voice:
                    ctx = pred.voice
                    if cfg.proxy_weight > 0:  # (every update a row hears is its user's voice)
                        labels = model.voice.encoder.relabel(vocab, batch.labels)
                        heard = {k: v[:, None].expand_as(ctx.real)[ctx.real] for k, v in labels.items()}
                        proxy, accuracy = model.voice.encoder.attribute_loss(ctx.z[ctx.real], heard)
                        total = total + cfg.proxy_weight * proxy
                        log("proxy", proxy.detach())
                        log("proxy_accuracy", accuracy)
                    for rows, name in ((about_voice, "voice"), (~about_voice, "other")):
                        steps = ctx.heard & pred.text_valid & rows[:, None]
                        log(f"gate_{name}", _step_mean(ctx.gates, steps))
                        log(f"delta_{name}", _step_mean(ctx.deltas, steps))
                    if cfg.null_sparsity_weight > 0 and ctx.gates:
                        # Linearly ramp after `2 * voice_warmup` so `gate` opens cleanly before null-sink
                        # regularization sculpts `k_null` to shut off non-voice / abstention turns.
                        ramp_start = 2 * cfg.voice_warmup
                        if cfg.lora_start > ramp_start:
                            ramp = min(1.0, max(0.0, (step - ramp_start) / max(1, cfg.lora_start - ramp_start)))
                        else:
                            ramp = 1.0 if step >= cfg.voice_warmup else 0.0
                        non_voice = batch.rows_of(kl_kinds)
                        null_steps = ctx.heard & pred.text_valid & non_voice[:, None]
                        if cfg.mask_abstain_swap and batch.abstain is not None and batch.reply is not None:
                            null_steps = null_steps | (ctx.heard & batch.reply & batch.abstain[:, None])
                        if ramp > 0.0 and bool(null_steps.any()):
                            null_mass = _step_mean(ctx.gates, null_steps)
                            total = total + (cfg.null_sparsity_weight * ramp) * null_mass
                            log("null_mass", null_mass)
                    if cfg.swap_weight > 0:
                        swap_reply = (
                            batch.reply & ~batch.abstain[:, None]
                            if (cfg.mask_abstain_swap and batch.abstain is not None)
                            else batch.reply
                        )
                        swap, margin = _swap(model, pred, swap_reply, cfg.swap_margin, swap_bank)
                        total = total + cfg.swap_weight * swap
                        log("swap_margin", margin)
                        if B == 1 and bool(ctx.real[0].any()):
                            real_u = ctx.z[0, ctx.real[0]].detach()
                            mean_u = torch.nn.functional.normalize(real_u.float().flatten(1).mean(0), dim=-1)
                            swap_bank.append((mean_u, real_u.cpu()))
                            if len(swap_bank) > 12:
                                swap_bank.pop(0)
            (total / cfg.grad_accum).backward()
            for name in ("loss", "text", "audio", "agent_semantic", "agent_acoustic", "user"):
                log(name, getattr(loss, name))
            frames += batch.loss_mask.numel()
        grad_norm = torch.nn.utils.clip_grad_norm_([p for p in trainable if p.requires_grad], cfg.max_grad_norm)
        if voice:
            voice_norm = torch.nn.utils.clip_grad_norm_(voice_params, cfg.voice_max_grad_norm)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)

        if (step + 1) % cfg.log_every == 0 or step == start:
            m = {k: v.item() / max(counts[k].item(), 1) if counts[k].item() else float("nan") for k, v in sums.items()}
            dt, tic = time.perf_counter() - tic, time.perf_counter()
            mem = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
            extra = ""
            if voice:
                extra += (
                    f" | voice gnorm {voice_norm.item():.2f} lr {sched.get_last_lr()[_group(opt, 'voice')]:.2e}"
                    f" gate {_pair(m, 'gate', '.3f')} |dh| {_pair(m, 'delta', '.4f')}"
                )
                if "proxy" in m:
                    extra += f" | proxy {m['proxy']:.3f} acc {m['proxy_accuracy']:.3f}"
                if "swap_margin" in m:
                    extra += f" | swap {m['swap_margin']:.3f}"
                if "null_mass" in m:
                    extra += f" | nsp {m['null_mass']:.3f}"
            if "kl_text" in m:
                extra += f" | kl {m['kl_text']:.4f}/{m['kl_semantic']:.4f}"
            print(
                f"step {step + 1:6d} | loss {m['loss']:.4f} text {m['text']:.3f} audio {m['audio']:.3f} "
                f"(sem {m['agent_semantic']:.3f} ac {m['agent_acoustic']:.3f} user {m['user']:.3f}) | gnorm "
                f"{grad_norm.item():.2f} lr {sched.get_last_lr()[0]:.2e} | {frames / dt:.0f} frames/s | {mem:.2f} GiB"
                f"{extra}",
                flush=True,
            )
            frames = 0
        out_of_time = cfg.max_minutes > 0 and time.perf_counter() - t_start > 60 * cfg.max_minutes
        if (step + 1) % cfg.save_every == 0 or step + 1 == cfg.steps or out_of_time:
            _save(model, opt, sched, step + 1, rng, cfg, out)
        if out_of_time and step + 1 < cfg.steps:
            print(f"step {step + 1}: stopped after {cfg.max_minutes:g} minutes (`--max-minutes`), saved", flush=True)
            break
    return model


def _log(sums: dict, counts: dict, name: str, value: torch.Tensor) -> None:
    """Accumulate a metric on the device (NaN: not measured in this micro-batch)."""
    v = value.detach().float()
    sums[name] = sums.get(name, 0) + v.nan_to_num(0.0)
    counts[name] = counts.get(name, 0) + (~v.isnan()).float()


def _group(opt: torch.optim.Optimizer, kind: str) -> int:
    return next(i for i, g in enumerate(opt.param_groups) if g["name"].removesuffix("_no_decay") == kind)
