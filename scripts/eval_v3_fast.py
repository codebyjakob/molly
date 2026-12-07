"""Play & score any adapter on the frozen `data/voice-v3/eval/plans.jsonl` (or a chosen subset of
conditions + swap/masked/swap_masked) reusing the pre-extracted `data/voice-v3/eval/tts_cache/`."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from molly.checkpoint import PERSONAPLEX_REPO, load_inference_lm, load_mimi, load_text_tokenizer
from molly.llm import LLM
from molly.speaker.channel import tts_job
from molly.speaker.evaluate import (
    TIMING,
    _read,
    _score_all,
    _swap_voices,
    condition_plans,
    play,
)
from molly.speaker.profiles import load_profiles
from molly.speaker.render import Renderer
from molly.speaker.text import TextBank
from molly.speaker.v3 import EVAL_CONDITIONS, EVAL_CORPORA
from molly.tts import cache_path

BASE_REPLIES_V3 = Path("runs/voice-v3/eval/voice/speaker/replies.jsonl")
TTS_CACHE_V3 = Path("data/voice-v3/eval/tts_cache")
DATA_V3 = Path("data/voice-v3/stage2")
ROOT = Path(os.environ.get("MOLLY_CLIPS_ROOT", "data/clips_root"))


def load_v3_eval_plans(conditions: list[str] | None = None, include_interventions: bool = True) -> list[dict]:
    frozen = _read(Path("data/voice-v3/eval/plans.jsonl"))
    if include_interventions:
        profiles = [r for r in load_profiles(DATA_V3) if r.get("corpus") in EVAL_CORPORA]
        bank = TextBank.load(DATA_V3 / "text.json")
        spec = f"{EVAL_CONDITIONS},swap:150,masked:150,swap_masked:150"
        every = condition_plans(profiles, bank, spec.split(","), 150, 0)
        assert every[: len(frozen)] == frozen, "frozen voice-v3 plans mismatch!"
        plans = every
    else:
        plans = frozen
    if conditions:
        wanted = set(conditions)
        plans = [p for p in plans if p["condition"] in wanted]
    return plans


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=str, default=None, help="Adapter path (omit for base)")
    ap.add_argument("--out", type=str, required=True, help="Output eval directory")
    ap.add_argument("--conditions", type=str, default="", help="Comma-separated condition filter (empty = all)")
    ap.add_argument("--no-interventions", action="store_true")
    ap.add_argument("--quant", action="store_true", help="Use int4 quantization for local 8GB GPU")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--max-minutes", type=float, default=None, help="Pause cleanly after N minutes (rerun resumes)")
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--reuse-base", action="store_true", help="Copy base replies from existing voice-v3 eval")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    conds = [c.strip() for c in args.conditions.split(",") if c.strip()] or None
    plans = load_v3_eval_plans(conds, include_interventions=not args.no_interventions)
    (out / "plans.jsonl").write_text("".join(json.dumps(p) + "\n" for p in plans))

    profiles = [r for r in load_profiles(DATA_V3) if r.get("corpus") in EVAL_CORPORA]
    by_clip = {r["clip"]: r for r in profiles}
    transcripts = {r["clip"]: r["transcript"] for r in load_profiles(DATA_V3)}

    replies_path = out / "replies.jsonl"
    if args.reuse_base and BASE_REPLIES_V3.exists():
        wanted_ids = {p["id"] for p in plans}
        existing = _read(replies_path)
        have_base = {r["id"] for r in existing if r["variant"] == "base"}
        add = [
            r
            for r in _read(BASE_REPLIES_V3)
            if r["variant"] == "base" and r["id"] in wanted_ids and r["id"] not in have_base
        ]
        if add:
            with replies_path.open("a") as fh:
                fh.writelines(json.dumps(r) + "\n" for r in add)
            print(f"Reused {len(add)} base replies from {BASE_REPLIES_V3}", flush=True)

    variant = "finetuned" if args.adapter else "base"
    done = {(r["variant"], r["id"]) for r in _read(replies_path)}
    todo = [p for p in plans if (variant, p["id"]) not in done]
    if todo:
        # Resolve TTS paths: jobs in voice-v3 cache were hashed with root="/data/tears"!
        tts = {}
        missing = 0
        for p in todo:
            for t in p["turns"]:
                if t.get("say"):
                    j_local = tts_job(p, t["say"], ROOT, transcripts[p["clip"]])
                    j_modal = tts_job(p, t["say"], "/data/tears", transcripts[p["clip"]])
                    path = cache_path(j_modal, TTS_CACHE_V3)
                    if not path.exists():
                        missing += 1
                    tts[j_local] = path
        if missing:
            raise FileNotFoundError(f"{missing} TTS files missing from {TTS_CACHE_V3}")
        print(f"Loaded {len(plans)} plans ({len(tts)} TTS clips ready, todo={len(todo)})", flush=True)
        t0 = time.perf_counter()
        lm = load_inference_lm(PERSONAPLEX_REPO, "cuda", args.quant, adapter=args.adapter)
        mimi = load_mimi(PERSONAPLEX_REPO, device="cuda")
        tokenizer = load_text_tokenizer(PERSONAPLEX_REPO)
        overrides = _swap_voices(lm, mimi, todo, ROOT) if lm.voice is not None else {}
        renderer = Renderer(
            lm, mimi, tokenizer, ROOT, transcripts, tts, args.batch_size, 60.0, timing=TIMING, overrides=overrides
        )
        print(f"Playing {len(todo)} plans ({variant}, batch_size={renderer.batch_size})...", flush=True)
        play(renderer, todo, variant, tokenizer, replies_path, seed=args.seed, max_minutes=args.max_minutes)
        del renderer, lm
        mimi.stop_streaming()
        torch.cuda.empty_cache()
        done_now = {(r["variant"], r["id"]) for r in _read(replies_path)}
        rem = sum(1 for p in plans if (variant, p["id"]) not in done_now)
        print(f"Playback pass finished in {time.perf_counter() - t0:.1f}s (remaining={rem})", flush=True)
        if rem > 0:
            return

    if args.no_score:
        return
    replies = {(r["variant"], r["id"]): r for r in _read(replies_path)}
    llm = LLM(cache=out / "llm.jsonl")
    score_device = "cuda" if torch.cuda.is_available() else "cpu"
    report = _score_all(plans, replies, profiles, by_clip, llm, score_device, out)
    (out / "speaker.json").write_text(json.dumps(report, indent=1, allow_nan=False))
    print(f"Scored and wrote {out / 'speaker.json'}", flush=True)
    for v in sorted({r["variant"] for r in _read(replies_path)}):
        sel = report.get(v, {}).get("selective", {})
        if sel and sel.get("all"):
            a = sel["all"]
            ac = sel.get("acoustic") or {}
            print(
                f"  [{v:9s}] all score={a['score']:+.3f} acc={a['correct']:.3f} dec={a['declined']:.3f} fail={a['failed']:.3f} | "
                f"acoustic score={ac.get('score', 0):+.3f} acc={ac.get('correct', 0):.3f} | "
                f"lat={report[v].get('latency_median_s')}s | leak={report[v].get('leakage')}"
            )


if __name__ == "__main__":
    main()
