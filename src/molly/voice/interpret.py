"""Mechanistic interpretability for Multi-Token SpeakerKV (`molly.voice.interpret`).

Provides two publication-grade analyses on any trained `SpeakerKV` model:

1. `attention_routing`:
   Records exact per-layer, per-head attention weights `[L, H, M + 1]` over the `M` speaker aspect
   tokens (`0:2` acoustic, `2:4` identity, `4:6` paraling/emotion/room, `6:8` shift/global) plus
   the learned null sink (slot `M`), averaged over reply words of each dataset/category.

2. `causal_aspect_ablation`:
   Teacher-forced causal token ablation on held-out dialogues: zeros out one aspect token pair at
   a time (`acoustic`, `identity`, `paraling`, `shift`, or `all`) from `first_layer` onward via
   `DuplexLM.resume_text` and measures exact reply-word NLL increase (`delta_nll`).
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from ..data import TokenDataset
from ..loss import _ce, word_steps

ASPECT_SLICES_8: dict[str, slice] = {
    "acoustic": slice(0, 2),
    "identity": slice(2, 4),
    "paraling": slice(4, 6),
    "shift": slice(6, 8),
}


@torch.no_grad()
def _layer_speaker_attn(layer_mod, h: Tensor, spk_kv) -> Tensor:
    """Recompute exact SpeakerKV attention probabilities `[B, H, T, M + 1]` for one layer."""
    k_spk, _v_spk, slot_idx, heard, null_bias, logit_scale, _gate, *rest = spk_kv
    k_null = rest[0] if rest else None
    attn = layer_mod.attn
    x = layer_mod.attn_norm(h)
    B, T, _ = x.shape
    H, Dh = attn.num_heads, x.shape[-1] // attn.num_heads
    q_raw = attn.in_proj(x).view(B, T, 3, H, Dh)[:, :, 0].transpose(1, 2)  # [B, H, T, Dh]

    M = slot_idx.shape[-1]
    H_kv = k_spk.shape[1]
    G = H // H_kv
    qn = F.rms_norm(q_raw.float(), (Dh,), eps=1e-5).view(B, H_kv, G, T, Dh)
    kn = F.rms_norm(k_spk.float(), (Dh,), eps=1e-5)[:, :, None]  # [B, H_kv, 1, N_tok, Dh]
    scale = (Dh**-0.5) * logit_scale.float().clamp(max=math.log(16.0)).exp().view(1, H_kv, G, 1, 1)
    scores_all = torch.matmul(qn, kn.transpose(-2, -1)) * scale  # [B, H_kv, G, T, N_tok]
    idx = slot_idx[:, None, None, :, :].expand(B, H_kv, G, T, M)
    scores = torch.gather(scores_all, -1, idx).reshape(B, H, T, M)
    null = null_bias.float().view(1, H, 1, 1).expand(B, H, T, 1)
    if k_null is not None:
        kn_null = k_null.float().view(1, H_kv, G, 1, Dh)
        null = null + ((qn * kn_null).sum(-1, keepdim=True) * scale).reshape(B, H, T, 1)
    probs = F.softmax(torch.cat((scores, null), dim=-1), dim=-1)  # [B, H, T, M + 1]
    # Zero out unheard positions cleanly
    return probs * heard[:, None, :, None].float()


@torch.no_grad()
def attention_routing(
    lm,
    datasets: dict[str, str | Path],
    batches: int = 24,
    batch_size: int = 2,
    seq_len: int = 1024,
    seed: int = 0,
) -> dict:
    """Measure per-layer, per-head attention distribution over speaker tokens + null sink per dataset."""
    if lm.voice is None or not lm.voice.kv:
        raise ValueError("attention_routing requires a model with SpeakerKV (`inject=kv`)")
    M = lm.voice.cfg.tokens
    kv_layers = sorted(lm.voice.cfg.kv_layer_ids)
    H = lm.cfg.temporal.num_heads
    autocast = torch.autocast(lm.device.type, torch.bfloat16, enabled=lm.device.type == "cuda")

    report: dict = {"tokens": M, "kv_layers": kv_layers, "datasets": {}}
    # Also record learned per-layer gate magnitudes |tanh(gate)|
    report["gate_abs_by_layer"] = {
        str(li): float(lm.voice.kv[str(li)].gate.detach().float().tanh().abs().mean().item()) for li in kv_layers
    }
    report["null_bias_by_layer"] = {
        str(li): float(lm.voice.kv[str(li)].null_bias.detach().float().mean().item()) for li in kv_layers
    }
    if any(lm.voice.kv[str(li)].k_null is not None for li in kv_layers):
        report["k_null_norm_by_layer"] = {
            str(li): float(lm.voice.kv[str(li)].k_null.detach().float().norm(dim=-1).mean().item())
            for li in kv_layers
            if lm.voice.kv[str(li)].k_null is not None
        }

    for name, path in datasets.items():
        ds = TokenDataset(path)
        rng = np.random.default_rng(seed)
        prob_sum = torch.zeros(len(kv_layers), H, M + 1, dtype=torch.float64)
        tok_count = 0.0
        for _ in range(batches):
            batch = ds.sample(batch_size, seq_len, rng, voice=lm.voice.source).to(lm.device)
            captured: dict[int, Tensor] = {}

            with autocast:
                pred = lm(batch.codes, batch.loss_mask, 1, batch.prompt, batch.voice)
                ctx = pred.voice
                # Re-run temporal stack from layer 0 to grab pre-layer hidden states cheaply
                B, K, T = batch.codes.shape
                from ..lm import delay_codes

                delayed = delay_codes(batch.codes, lm.delays, lm.initial)
                inputs = torch.cat((lm.initial.view(1, K, 1).expand(B, K, 1), delayed[:, :, :-1]), dim=2)
                x = lm.embed.summed(inputs.transpose(1, 2))
                x = ctx.input(x)
                pos = torch.arange(T, device=x.device)
                rope = lm.transformer._rope(pos)
                cwin = lm.transformer.cfg.context
                from ..modules.transformer import _window_mask

                mask = None if cwin is None or T <= cwin else _window_mask(pos, pos, cwin)
                for i, layer in enumerate(lm.transformer.layers):
                    x = ctx.hook(i, x)
                    spk_kv = ctx.kv(i)
                    if spk_kv is not None:
                        captured[i] = _layer_speaker_attn(layer, x, spk_kv).cpu()
                        x = layer(x, rope, mask, *spk_kv)
                    else:
                        x = layer(x, rope, mask)

            # Focus on reply lexical words for voice kinds, else all lexical words
            steps = (batch.reply if bool(batch.reply.any()) else word_steps(pred)) & ctx.heard
            steps_cpu = steps.cpu()
            n_tok = float(steps_cpu.sum().item())
            if n_tok <= 0:
                continue
            tok_count += n_tok
            for li_idx, li in enumerate(kv_layers):
                p = captured[li]  # [B, H, T, M + 1]
                # Mask over (B, T)
                masked = p * steps_cpu[:, None, :, None].float()
                prob_sum[li_idx] += masked.sum(dim=(0, 2)).double()

        if tok_count == 0:
            report["datasets"][name] = {"tokens_measured": 0}
            continue
        mean_lhm = (prob_sum / tok_count).numpy()  # [L, H, M + 1]
        mean_m = mean_lhm.mean(axis=(0, 1))  # [M + 1]
        entry = {
            "tokens_measured": int(tok_count),
            "speaker_mass_total": float(1.0 - mean_m[M]),
            "null_mass": float(mean_m[M]),
            "per_slot": [float(v) for v in mean_m],
            "by_layer_speaker_mass": {
                str(li): float(1.0 - mean_lhm[i, :, M].mean()) for i, li in enumerate(kv_layers)
            },
        }
        if M == 8:
            entry["by_aspect"] = {
                asp: float(mean_m[sl].sum()) for asp, sl in ASPECT_SLICES_8.items()
            }
            entry["by_layer_aspect"] = {
                str(li): {asp: float(mean_lhm[i, :, sl].mean(axis=0).sum()) for asp, sl in ASPECT_SLICES_8.items()}
                for i, li in enumerate(kv_layers)
            }
        report["datasets"][name] = entry
    return report


@torch.no_grad()
def causal_aspect_ablation(
    lm,
    datasets: dict[str, str | Path],
    batches: int = 24,
    batch_size: int = 2,
    seq_len: int = 1024,
    seed: int = 0,
) -> dict:
    """Causal ablation of each speaker aspect token pair (`0:2`, `2:4`, `4:6`, `6:8`, `all`)."""
    if lm.voice is None or lm.voice.cfg.tokens != 8:
        raise ValueError("causal_aspect_ablation requires an 8-token MultiTokenVoiceEncoder")
    autocast = torch.autocast(lm.device.type, torch.bfloat16, enabled=lm.device.type == "cuda")
    report = {}
    for name, path in datasets.items():
        ds = TokenDataset(path)
        rng = np.random.default_rng(seed)
        sums: dict[str, float] = defaultdict(float)
        n_tok = 0.0
        for _ in range(batches):
            batch = ds.sample(batch_size, seq_len, rng, voice=lm.voice.source).to(lm.device)
            with autocast:
                own = lm(batch.codes, batch.loss_mask, 1, batch.prompt, batch.voice)
                ctx = own.voice
                steps = (batch.reply if bool(batch.reply.any()) else word_steps(own)) & ctx.heard
                if not bool(steps.any()):
                    continue
                target = torch.where(own.text_valid, own.text_target, 0)
                ce_own = _ce(lm.text_head, own.text_hidden, target).float()
                sums["own"] += (ce_own * steps).sum().item()
                n_tok += steps.sum().item()
                for asp, sl in ASPECT_SLICES_8.items():
                    z_abl = ctx.z.clone()
                    z_abl[:, :, sl, :] = 0.0
                    h_abl = lm.resume_text(ctx.entry, ctx.replaced(z_abl))
                    ce_abl = _ce(lm.text_head, h_abl, target).float()
                    sums[asp] += (ce_abl * steps).sum().item()
                h_zero = lm.resume_text(ctx.entry, ctx.zeroed())
                sums["zero_all"] += (_ce(lm.text_head, h_zero, target).float() * steps).sum().item()
        if n_tok == 0:
            report[name] = {"tokens_measured": 0}
            continue
        base_nll = sums["own"] / n_tok
        report[name] = {
            "tokens_measured": int(n_tok),
            "nll_own": base_nll,
            "delta_nll": {
                k: (sums[k] / n_tok) - base_nll for k in (*ASPECT_SLICES_8, "zero_all")
            },
        }
    return report


def save_report(report: dict, out_path: str | Path) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(report, indent=2))
