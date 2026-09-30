"""Fine-tuning utilities (PersonaPlex recipe: Adam, cosine decay, temporal lr 2e-6, depth lr 4e-6,
batch 32 x 2048 frames = 163.84 s, loss masked on the system prompt).

Typical single-node setup::

    model = load_lm("nvidia/personaplex-7b-v1", dtype=torch.float32, device="cuda")
    model.enable_gradient_checkpointing()
    apply_fsdp(model)                              # under torchrun, one process per GPU
    opt = build_optimizer(model)
    sched = cosine_schedule(opt, total_steps=24_576, warmup_steps=500)
    for codes, loss_mask in loader:                # from `sva.data.collate`
        out = train_step(model, codes.cuda(), loss_mask.cuda(), opt)
        sched.step()
"""

from __future__ import annotations

import math
from contextlib import nullcontext

import torch
from torch import Tensor

from .lm import DuplexLM
from .loss import LossOutput, LossWeights, duplex_loss


def build_optimizer(
    model: DuplexLM,
    lr_temporal: float = 2e-6,
    lr_depth: float = 4e-6,
    weight_decay: float = 0.0,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> torch.optim.Optimizer:
    fused = torch.cuda.is_available() and all(p.is_cuda for p in model.parameters())
    return torch.optim.AdamW(
        model.param_groups(lr_temporal, lr_depth, weight_decay),
        betas=betas,
        eps=eps,
        fused=fused or None,
    )


def cosine_schedule(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int = 0,
    min_ratio: float = 0.0,
):
    """Linear warm-up then cosine decay to `min_ratio` of each group's base lr."""

    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def apply_fsdp(
    model: DuplexLM,
    mesh=None,
    param_dtype: torch.dtype = torch.bfloat16,
    reduce_dtype: torch.dtype = torch.float32,
    reshard_after_forward: bool = True,
) -> DuplexLM:
    """FSDP2 (`fully_shard`) with one unit per transformer layer; keeps fp32 master weights when
    the model was loaded in fp32 and computes in `param_dtype`. Call after `enable_gradient_checkpointing`."""
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    kw = dict(
        mesh=mesh,
        mp_policy=MixedPrecisionPolicy(
            param_dtype=param_dtype, reduce_dtype=reduce_dtype
        ),
    )
    for layer in model.transformer.layers:
        fully_shard(layer, reshard_after_forward=reshard_after_forward, **kw)
    for layer in model.depth.transformer.layers:
        fully_shard(layer, reshard_after_forward=reshard_after_forward, **kw)
    fully_shard(model.depth, **kw)
    fully_shard(model, **kw)
    return model


def train_step(
    model: DuplexLM,
    codes: Tensor,
    loss_mask: Tensor | None,
    optimizer: torch.optim.Optimizer,
    weights: LossWeights = LossWeights(),
    max_grad_norm: float | None = 1.0,
    autocast_dtype: torch.dtype | None = None,
    grad_accum: int = 1,
    step_optimizer: bool = True,
) -> LossOutput:
    """One forward/backward (optionally one optimizer step). Use `autocast_dtype=torch.bfloat16`
    for fp32 weights without FSDP; with `apply_fsdp` the mixed-precision policy already casts.
    With `grad_accum > 1` call it with `step_optimizer=False` for all but the last micro-batch."""
    model.train()
    cpspk = model.cfg.codebooks_per_speaker
    depth_steps = (
        cpspk if weights.user == 0 else None
    )  # skip the user-stream depth steps entirely
    ctx = (
        torch.autocast(codes.device.type, dtype=autocast_dtype)
        if autocast_dtype
        else nullcontext()
    )
    with ctx:
        out = duplex_loss(
            model(codes, loss_mask, depth_steps=depth_steps), weights, cpspk
        )
    (out.loss / grad_accum).backward()
    if step_optimizer:
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return out
