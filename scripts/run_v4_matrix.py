"""Controlled ACL Experimental Matrix for Molly Voice-V4 (SpeakerKV v2 vs Baselines & Ablations).

All runs share the EXACT same Voice-V4 training mixture, sample weights, training horizon, and
loss weights so every architectural and algorithmic comparison is strictly controlled (closing
prior caveats D1-D7).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

DATA_V4_TRAIN = (
    "data/voice-v4/tokens/train/voice:0.28,"
    "data/voice-v4/tokens/train/paraling:0.14,"
    "data/voice-v4/tokens/train/personalize:0.28,"
    "data/voice-v4/tokens/train/normal:0.10,"
    "data/voice-v4/tokens/train/stereo:0.08,"
    "data/voice-v4/tokens/train/replay:0.12"
)
DATA_V4_DEV = (
    "data/voice-v4/tokens/dev/voice,"
    "data/voice-v4/tokens/dev/paraling,"
    "data/voice-v4/tokens/dev/personalize,"
    "data/voice-v4/tokens/dev/normal,"
    "data/voice-v4/tokens/dev/stereo,"
    "data/voice-v4/tokens/dev/replay"
)

PREALIGN_M8 = "runs/voice-v4/prealign/encoder.safetensors"
PREALIGN_M1 = "runs/voice-v4/prealign_m1/encoder.safetensors"
PREALIGN_V3 = "runs/voice-v4/prealign_v3/encoder.safetensors"

# Sharp QK-Norm attention temperature (exp(1.386) = 4.0) + null-sink default (3.0 -> 71.5% init null mass)
KV_M8_SPEC = (
    "encoder=multitoken,tokens=8,inject=kv,kv_layers=6/8/10/12/14/16/18/20/22/24/26/28,"
    "kv_heads=8,kv_null_bias=3.0,kv_logit_scale=1.386,depth=false,branch_dropout=0.10"
)
KV_M1_SPEC = (
    "encoder=multitoken,tokens=1,inject=kv,kv_layers=6/8/10/12/14/16/18/20/22/24/26/28,"
    "kv_heads=8,kv_null_bias=3.0,kv_logit_scale=1.386,depth=false,branch_dropout=0.10"
)
KV_LATE_SPEC = (
    "encoder=multitoken,tokens=8,inject=kv,kv_layers=16/20/24/28/31,"
    "kv_heads=8,kv_null_bias=3.0,kv_logit_scale=1.386,depth=false,branch_dropout=0.10"
)
KV_SSL_PHYS_SPEC = (
    "encoder=multitoken,tokens=8,inject=kv,kv_layers=6/8/10/12/14/16/18/20/22/24/26/28,"
    "kv_heads=8,kv_null_bias=3.0,kv_logit_scale=1.386,depth=false,branches=ssl+phys,branch_dropout=0.10"
)
# Round-2 Adaptive SpeakerKV+: query-conditioned zero-init null key `k_null[H, Dh]` + lower init null_bias (2.0)
# so voice/personalize queries attend strongly while non-voice/abstention queries route cleanly to the null sink.
KV_PLUS_SPEC = (
    "encoder=multitoken,tokens=8,inject=kv,kv_layers=6/8/10/12/14/16/18/20/22/24/26/28,"
    "kv_heads=8,kv_null_bias=2.0,kv_logit_scale=1.386,kv_null_key=true,depth=false,branch_dropout=0.10"
)
FILM_SPEC = "encoder=mlp,tokens=1,inject=film,film_layers=16/20/24/28/31,depth=false,branch_dropout=0.10"
INPUT_SPEC = "encoder=multitoken,tokens=1,inject=input,depth=false,branch_dropout=0.10"


@dataclass(frozen=True)
class ExpSpec:
    name: str
    voice: str | None
    voice_init: str | None
    seed: int = 0
    swap_weight: float = 0.8
    swap_margin: float = 0.25
    proxy_weight: float = 0.15
    codebook_dropout: float = 0.45
    lora_start: int = 150
    voice_lr: float = 8e-4
    voice_gate_lr_scale: float = 6.0
    voice_min_lr_ratio: float = 0.5
    encoder_lr: float = 1e-4
    lr: float = 5e-5
    kl_weight: float = 0.50
    reply_weight: float = 3.0
    null_sparsity_weight: float = 0.0
    mask_abstain_swap: bool = False


EXPERIMENTS: dict[str, ExpSpec] = {
    # Main method (3 seeds for statistical significance)
    "speaker_kv_m8_s0": ExpSpec("speaker_kv_m8_s0", KV_M8_SPEC, PREALIGN_M8, seed=0),
    "speaker_kv_m8_s1": ExpSpec("speaker_kv_m8_s1", KV_M8_SPEC, PREALIGN_M8, seed=1),
    "speaker_kv_m8_s2": ExpSpec("speaker_kv_m8_s2", KV_M8_SPEC, PREALIGN_M8, seed=2),
    # Controlled same-data baselines (identical Voice-V4 data, sample weights, steps & losses)
    "lora_only": ExpSpec(
        "lora_only", None, None, seed=0, swap_weight=0.0, proxy_weight=0.0, codebook_dropout=0.0, lora_start=0
    ),
    "gated_film": ExpSpec(
        "gated_film", FILM_SPEC, PREALIGN_V3, seed=0, voice_lr=4e-4, voice_gate_lr_scale=1.0
    ),
    "layer0_input": ExpSpec(
        "layer0_input", INPUT_SPEC, PREALIGN_M1, seed=0, voice_lr=4e-4, voice_gate_lr_scale=1.0
    ),
    # Component ablations of SpeakerKV
    "speaker_kv_m1": ExpSpec("speaker_kv_m1", KV_M1_SPEC, PREALIGN_M1, seed=0),
    "speaker_kv_no_prealign": ExpSpec("speaker_kv_no_prealign", KV_M8_SPEC, None, seed=0, encoder_lr=4e-4),
    "speaker_kv_no_swap": ExpSpec("speaker_kv_no_swap", KV_M8_SPEC, PREALIGN_M8, seed=0, swap_weight=0.0),
    "speaker_kv_late_only": ExpSpec("speaker_kv_late_only", KV_LATE_SPEC, PREALIGN_M8, seed=0),
    "speaker_kv_ssl_phys": ExpSpec("speaker_kv_ssl_phys", KV_SSL_PHYS_SPEC, None, seed=0, encoder_lr=4e-4),
    # Round-2 Breakthrough: Adaptive SpeakerKV+ (query-conditioned null key + null-sink sparsity + abstention-masked swap)
    "speaker_kv_plus_s0": ExpSpec(
        "speaker_kv_plus_s0",
        KV_PLUS_SPEC,
        PREALIGN_M8,
        seed=0,
        swap_weight=0.50,
        swap_margin=0.20,
        codebook_dropout=0.60,
        null_sparsity_weight=0.15,
        mask_abstain_swap=True,
    ),
    "speaker_kv_plus_s1": ExpSpec(
        "speaker_kv_plus_s1",
        KV_PLUS_SPEC,
        PREALIGN_M8,
        seed=1,
        swap_weight=0.50,
        swap_margin=0.20,
        codebook_dropout=0.60,
        null_sparsity_weight=0.15,
        mask_abstain_swap=True,
    ),
    "speaker_kv_plus_s2": ExpSpec(
        "speaker_kv_plus_s2",
        KV_PLUS_SPEC,
        PREALIGN_M8,
        seed=2,
        swap_weight=0.50,
        swap_margin=0.20,
        codebook_dropout=0.60,
        null_sparsity_weight=0.15,
        mask_abstain_swap=True,
    ),
    # Round-2b Calibrated Pareto Sweet-Spot: Adaptive SpeakerKV+ with gentle null-sink sparsity (lambda=0.03),
    # gentler abstention-masked swap (0.20), and standard codebook_dropout (0.45) to preserve voice mass while
    # cutting non-voice mass and general KL.
    "speaker_kv_plus_cal": ExpSpec(
        "speaker_kv_plus_cal",
        KV_PLUS_SPEC.replace("kv_null_bias=2.5", "kv_null_bias=2.0"),
        PREALIGN_M8,
        seed=0,
        swap_weight=0.20,
        swap_margin=0.15,
        codebook_dropout=0.45,
        null_sparsity_weight=0.03,
        mask_abstain_swap=True,
    ),
    # Diagnostic ablation isolating abstention-masked swap + dropout without query-conditioned null key
    "speaker_kv_mask_swap": ExpSpec(
        "speaker_kv_mask_swap",
        KV_M8_SPEC,
        PREALIGN_M8,
        seed=0,
        swap_weight=0.50,
        swap_margin=0.20,
        codebook_dropout=0.60,
        null_sparsity_weight=0.0,
        mask_abstain_swap=True,
    ),
}


def build_train_cmd(
    exp: ExpSpec,
    out_root: Path,
    profile: str,
    steps: int,
    batch_size: int | None = None,
    grad_accum: int | None = None,
    max_minutes: float = 0.0,
) -> list[str]:
    out = out_root / exp.name
    if profile == "a100":
        # B=8 x GA=1 = 8 fits easily in ~26 GiB / 40 GiB A100, runs ~30% faster than B=4 x GA=2,
        # and gives 2x harder negative speakers per microbatch for `_swap`.
        bs = batch_size or 8
        ga = grad_accum or 1
        hw = ["--batch-size", str(bs), "--grad-accum", str(ga), "--seq-len", "1024", "--dtype", "bfloat16"]
    elif profile == "local":
        bs = batch_size or 1
        ga = grad_accum or 16
        hw = ["--quant", "--batch-size", str(bs), "--grad-accum", str(ga), "--seq-len", "896"]
    else:
        raise ValueError(f"unknown profile {profile!r}")

    cmd = [
        sys.executable, "-m", "molly.cli", "train",
        "--data", DATA_V4_TRAIN,
        "--out", str(out),
        "--lora-rank", "16",
        "--lr", str(exp.lr),
        "--steps", str(steps),
        "--warmup", "50",
        "--save-every", str(min(600, steps)),
        "--log-every", "20",
        "--user-weight", "0",
        "--reply-weight", str(exp.reply_weight),
        "--kl-weight", str(exp.kl_weight),
        "--seed", str(exp.seed),
        *hw,
    ]
    if max_minutes > 0:
        cmd += ["--max-minutes", str(max_minutes)]
    if exp.voice is not None:
        cmd += [
            "--voice", exp.voice,
            "--voice-lr", str(exp.voice_lr),
            "--voice-gate-lr-scale", str(exp.voice_gate_lr_scale),
            "--voice-min-lr-ratio", str(exp.voice_min_lr_ratio),
            "--encoder-lr", str(exp.encoder_lr),
            "--lora-start", str(exp.lora_start),
            "--voice-warmup", "20",
            "--swap-weight", str(exp.swap_weight),
            "--swap-margin", str(exp.swap_margin),
            "--codebook-dropout", str(exp.codebook_dropout),
            "--proxy-weight", str(exp.proxy_weight if exp.voice_init else 0.0),
        ]
        if exp.voice_init and Path(exp.voice_init).exists():
            cmd += ["--voice-init", exp.voice_init]
        if exp.null_sparsity_weight > 0:
            cmd += ["--null-sparsity-weight", str(exp.null_sparsity_weight)]
        if exp.mask_abstain_swap:
            cmd += ["--mask-abstain-swap"]
    return cmd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=str, default="speaker_kv_m8_s0", help="Comma-separated run names or 'all' / 'core'")
    ap.add_argument("--profile", choices=("local", "a100"), default="a100")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--out-root", type=str, default="runs/voice-v4/matrix_v2")
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--skip-diagnose", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.runs == "all":
        names = list(EXPERIMENTS)
    elif args.runs == "core":
        names = ["speaker_kv_m8_s0", "gated_film", "lora_only", "layer0_input", "speaker_kv_m1"]
    else:
        names = [x.strip() for x in args.runs.split(",") if x.strip()]

    out_root = Path(args.out_root)
    for name in names:
        exp = EXPERIMENTS[name]
        cmd = build_train_cmd(
            exp, out_root, args.profile, args.steps, args.batch_size, args.grad_accum, args.max_minutes
        )
        print(f"\n=== [{name}] ===", flush=True)
        print(" ".join(cmd), flush=True)
        if args.dry_run:
            continue
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True)
        dt = time.perf_counter() - t0
        print(f"=== [{name}] finished in {dt / 60:.1f} min ===", flush=True)
        if exp.voice is not None and not args.skip_diagnose:
            # Only run diagnose once training reached `args.steps` (skip on intermediate --max-minutes stops)
            state_path = out_root / name / "state.pt"
            if state_path.exists():
                import torch
                st = torch.load(state_path, map_location="cpu", weights_only=False)
                if int(st.get("step", 0)) < args.steps:
                    print(f"[{name}] paused at step {st.get('step')}/{args.steps}; skipping diagnose until complete.", flush=True)
                    continue
            diag_out = out_root / name / "diagnose.json"
            diag_cmd = [
                sys.executable, "-m", "molly.cli", "voice", "diagnose",
                "--adapter", str(out_root / name / "adapter.safetensors"),
                "--data", DATA_V4_DEV,
                "--batches", "24",
                "--batch-size", "4" if args.profile == "a100" else "2",
                "--seq-len", "1024" if args.profile == "a100" else "896",
                "--out", str(diag_out),
            ]
            if args.profile == "local":
                diag_cmd.append("--quant")
            subprocess.run(diag_cmd, check=True)


if __name__ == "__main__":
    main()
