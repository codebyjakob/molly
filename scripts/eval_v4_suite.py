"""Unified 3-Pillar Evaluation + Mechanistic Interpretability Runner for Voice-V4 models.

Separates GPU-bound playback/diagnostics (`--mode play`, run on A100 with zero LLM wait) from
CPU-bound LLM rubric/parser scoring (`--mode score`, run locally at 0 CCU).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

from molly.checkpoint import PERSONAPLEX_REPO, load_inference_lm
from molly.llm import LLM
from molly.speaker.v4 import play_v4_eval, score_v4_eval
from molly.voice.interpret import attention_routing, causal_aspect_ablation, save_report

DATA_V4 = Path("data/voice-v4")
ROOT = Path(os.environ.get("MOLLY_CLIPS_ROOT", "data/clips_root"))
DEV_DATASETS = {
    "voice": DATA_V4 / "tokens/dev/voice",
    "paraling": DATA_V4 / "tokens/dev/paraling",
    "personalize": DATA_V4 / "tokens/dev/personalize",
    "normal": DATA_V4 / "tokens/dev/normal",
    "stereo": DATA_V4 / "tokens/dev/stereo",
    "replay": DATA_V4 / "tokens/dev/replay",
}


def run_interpret(adapter: str, out_dir: Path, quant: bool = False, batches: int = 24) -> None:
    lm = load_inference_lm(PERSONAPLEX_REPO, "cuda", quant, adapter=adapter)
    if lm.voice is None or not lm.voice.kv:
        print("Skipping interpret.py (model has no SpeakerKV).", flush=True)
        return
    ds = {k: v for k, v in DEV_DATASETS.items() if (v / "index.json").exists()}
    t0 = time.perf_counter()
    bs = 2 if quant else 4
    seq = 896 if quant else 1024
    routing = attention_routing(lm, ds, batches=batches, batch_size=bs, seq_len=seq, seed=0)
    report: dict = {"attention_routing": routing}
    if lm.voice.cfg.tokens == 8:
        report["causal_aspect_ablation"] = causal_aspect_ablation(lm, ds, batches=batches, batch_size=bs, seq_len=seq, seed=0)
    save_report(report, out_dir / "interpret.json")
    print(f"Saved {out_dir / 'interpret.json'} in {time.perf_counter() - t0:.1f}s", flush=True)
    del lm
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=str, default=None, help="Adapter path (omit for base)")
    ap.add_argument("--out", type=str, required=True, help="Output eval directory")
    ap.add_argument("--mode", choices=("play", "score", "all"), default="all")
    ap.add_argument("--pillars", type=str, default="v4,v3,interpret", help="Comma-separated: v4,v3,interpret,general")
    ap.add_argument("--v3-conditions", type=str, default="", help="Optional condition filter for voice-v3")
    ap.add_argument("--quant", action="store_true")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--llm-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pillars = {p.strip() for p in args.pillars.split(",") if p.strip()}
    variant = "finetuned" if args.adapter else "base"

    if args.mode in ("play", "all"):
        if "v4" in pillars:
            print(f"\n=== [Pillar 2: VoicePersonalize-V4 play ({variant})] ===", flush=True)
            t0 = time.perf_counter()
            play_v4_eval(
                DATA_V4 / "eval/plans.jsonl",
                DATA_V4,
                ROOT,
                DATA_V4 / "tts",
                out / "v4_replies.jsonl",
                adapter=args.adapter,
                variant=variant,
                batch_size=args.batch_size,
                quant=args.quant,
                seed=args.seed,
            )
            print(f"VoicePersonalize-V4 playback finished in {time.perf_counter() - t0:.1f}s", flush=True)

        if "v3" in pillars:
            print(f"\n=== [Pillar 1: Frozen voice-v3 play ({variant})] ===", flush=True)
            cmd = [
                sys.executable, str(Path(__file__).resolve().parent / "eval_v3_fast.py"),
                "--out", str(out / "v3"),
                "--no-score",
                "--reuse-base",
                "--seed", str(args.seed),
            ]
            if args.adapter:
                cmd += ["--adapter", args.adapter]
            if args.v3_conditions:
                cmd += ["--conditions", args.v3_conditions]
            if args.quant:
                cmd.append("--quant")
            if args.batch_size:
                cmd += ["--batch-size", str(args.batch_size)]
            if args.max_minutes:
                cmd += ["--max-minutes", str(args.max_minutes)]
            subprocess.run(cmd, check=True)

        if "interpret" in pillars and args.adapter:
            print(f"\n=== [Pillar 3b: Mechanistic Interpretability] ===", flush=True)
            run_interpret(args.adapter, out, quant=args.quant)

        if "general" in pillars:
            print(f"\n=== [Pillar 3a: General Full-Duplex Eval (no-llm)] ===", flush=True)
            dev_mix = ",".join(str(v) for k, v in DEV_DATASETS.items() if k in ("normal", "replay") and (v / "index.json").exists())
            cmd = [
                sys.executable, "-m", "molly.cli", "eval",
                "--out", str(out / "general"),
                "--tasks", "loss,qa,duplex,speech",
                "--no-llm",
                "--seed", str(args.seed),
            ]
            if args.adapter:
                cmd += ["--adapter", args.adapter]
            if dev_mix:
                cmd += ["--data", dev_mix]
            if args.batch_size:
                cmd += ["--batch-size", str(args.batch_size)]
            subprocess.run(cmd, check=True)

    if args.mode in ("score", "all"):
        if "v4" in pillars and (out / "v4_replies.jsonl").exists():
            print(f"\n=== [Score Pillar 2: VoicePersonalize-V4 ({variant})] ===", flush=True)
            llm = LLM(cache=out / "v4_llm.jsonl", workers=args.llm_workers)
            rep = score_v4_eval(
                DATA_V4 / "eval/plans.jsonl",
                out / "v4_replies.jsonl",
                DATA_V4,
                out,
                llm,
                variant=variant,
            )
            ov = rep.get("overall_personalize", {})
            sw = rep.get("causal_swap", {})
            ab = rep.get("abstention", {})
            print(
                f"  V4 [{variant}] ground={ov.get('groundedness', 0):.2f} util={ov.get('utility', 0):.2f} "
                f"nat={ov.get('naturalness', 0):.2f} pair_contrast={rep.get('pairs_correctly_contrasted_overall')} "
                f"swap_flip={sw.get('follows_swap')} abstain_f1={ab.get('calibration_f1', 0):.3f}",
                flush=True,
            )

        if "v3" in pillars and (out / "v3/replies.jsonl").exists():
            print(f"\n=== [Score Pillar 1: Frozen voice-v3 ({variant})] ===", flush=True)
            cmd = [
                sys.executable, str(Path(__file__).resolve().parent / "eval_v3_fast.py"),
                "--out", str(out / "v3"),
                "--reuse-base",
            ]
            if args.adapter:
                cmd += ["--adapter", args.adapter]
            if args.v3_conditions:
                cmd += ["--conditions", args.v3_conditions]
            subprocess.run(cmd, check=True)

        if "general" in pillars and (out / "general/general.json").exists():
            print(f"\n=== [Score Pillar 3a: General HER + Roles] ===", flush=True)
            subprocess.run(
                [sys.executable, "-m", "molly.cli", "eval", "--out", str(out / "general"), "--tasks", "her"],
                check=True,
            )


if __name__ == "__main__":
    main()
