"""End-to-end Voice-V4 dataset builder: TTS synthesis (reusing voice-v3 TTS cache where possible),
PersonaPlex rendering of `voice`, `paraling`, `personalize`, user_audio verification, speaker targets,
and voice front-end embedding across ALL 6 kinds (`voice`, `paraling`, `personalize`, `normal`,
`replay`, `stereo`). Works on both local RTX 3070 (`--quant`) and Colab A100 (bf16)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from molly.checkpoint import PERSONAPLEX_REPO, load_inference_lm, load_mimi, load_text_tokenizer
from molly.data import TokenDatasetWriter
from molly.speaker.build import voice_turns
from molly.speaker.channel import CHANNEL_VERSION, tts_job
from molly.speaker.profiles import load_profiles
from molly.speaker.render import Renderer
from molly.speaker.targets import label_ids, vocabulary
from molly.speaker.user_audio import write_user_audio
from molly.tts import cache_path, synthesize
from molly.voice.cache import write_voice_caches

DATA_V4 = Path("data/voice-v4")
ROOT = Path(os.environ.get("MOLLY_CLIPS_ROOT", "data/clips_root"))
V3_TTS_CACHE = Path("data/voice-v3/eval/tts_cache")


def load_all_v4_plans(include_eval: bool = True) -> list[dict]:
    plans = []
    for name in ("train.jsonl", "dev.jsonl"):
        p = DATA_V4 / "plans" / name
        if p.exists():
            plans.extend(json.loads(line) for line in p.read_text().splitlines() if line.strip())
    if include_eval and (DATA_V4 / "eval" / "plans.jsonl").exists():
        plans.extend(json.loads(line) for line in (DATA_V4 / "eval" / "plans.jsonl").read_text().splitlines() if line.strip())
    return plans


def stage_tts(tts_workers: int = 1, include_eval: bool = True) -> dict:
    profiles = load_profiles(DATA_V4)
    transcripts = {r["clip"]: r["transcript"] for r in profiles}
    plans = load_all_v4_plans(include_eval=include_eval)
    tts_dir = DATA_V4 / "tts"
    tts_dir.mkdir(parents=True, exist_ok=True)

    # First reuse any matching TTS files from voice-v3 cache (hashed with /data/tears)
    reused = 0
    jobs = set()
    for p in plans:
        for t in p["turns"]:
            if not t.get("say"):
                continue
            j_local = tts_job(p, t["say"], ROOT, transcripts[p["clip"]])
            jobs.add(j_local)
            dst = cache_path(j_local, tts_dir)
            if not dst.exists() and V3_TTS_CACHE.exists():
                j_modal = tts_job(p, t["say"], "/data/tears", transcripts[p["clip"]])
                src = cache_path(j_modal, V3_TTS_CACHE)
                if src.exists():
                    shutil.copyfile(src, dst)
                    reused += 1
    missing = [j for j in sorted(jobs, key=lambda x: (x.ref_audio, x.text)) if not cache_path(j, tts_dir).exists()]
    print(f"TTS jobs: {len(jobs)} total, {reused} reused from v3, {len(missing)} to synthesize", flush=True)
    t0 = time.perf_counter()
    paths = synthesize(sorted(jobs, key=lambda x: (x.ref_audio, x.text)), tts_dir, workers=tts_workers)
    print(f"TTS stage complete in {time.perf_counter() - t0:.1f}s ({len(paths)} utterances ready)", flush=True)
    return paths


def stage_render(quant: bool = False, batch_size: int | None = None, max_seconds: float = 45.0, seed: int = 0) -> None:
    profiles = load_profiles(DATA_V4)
    transcripts = {r["clip"]: r["transcript"] for r in profiles}
    clips = {r["clip"]: r for r in profiles}
    vocab = vocabulary(profiles)
    tts_dir = DATA_V4 / "tts"

    plans = []
    for split in ("train", "dev"):
        p = DATA_V4 / "plans" / f"{split}.jsonl"
        plans.extend(json.loads(line) for line in p.read_text().splitlines() if line.strip())

    # Skip individual plans that are already rendered (resumable!)
    done_ids: set[str] = set()
    for split in ("train", "dev"):
        for kind in ("voice", "paraling", "personalize"):
            idx_path = DATA_V4 / "tokens" / split / kind / "index.json"
            if idx_path.exists():
                done_ids.update(m["id"] for m in json.loads(idx_path.read_text()).get("meta", []))
    todo = [p for p in plans if p["id"] not in done_ids]
    if not todo:
        print("All voice/paraling/personalize plans already rendered, skipping render.")
        return

    jobs = {tts_job(p, t["say"], ROOT, transcripts[p["clip"]]) for p in todo for t in p["turns"] if t.get("say")}
    tts = {j: cache_path(j, tts_dir) for j in jobs}
    missing = [j for j, path in tts.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} TTS files missing; run --stage tts first")

    t0 = time.perf_counter()
    lm = load_inference_lm(PERSONAPLEX_REPO, "cuda", quant)
    mimi = load_mimi(PERSONAPLEX_REPO, device="cuda")
    tokenizer = load_text_tokenizer(PERSONAPLEX_REPO)
    renderer = Renderer(lm, mimi, tokenizer, ROOT, transcripts, tts, batch_size, max_seconds)
    print(f"Rendering {len(todo)} plans (batch_size={renderer.batch_size}, quant={quant})...", flush=True)

    rendered = 0
    with ExitStack() as stack:
        writers = {}
        for batch in renderer(todo, seed):
            for plan, prompt, sim in batch:
                split, kind = plan["id"].split("/")[:2]
                key = (split, kind)
                if key not in writers:
                    writers[key] = stack.enter_context(TokenDatasetWriter(DATA_V4 / "tokens" / split / kind, resume=True))
                meta = {
                    "id": plan["id"],
                    "turns": sim.turns,
                    "truncated": sim.truncated,
                    "unanswered": sim.unanswered,
                    "channel_version": CHANNEL_VERSION,
                    "voice_turns": [t for t in voice_turns(plan) if t < len(sim.turns)],
                }
                mask = torch.cat((torch.zeros(prompt.shape[-1], dtype=torch.bool), sim.mask))
                writers[key].add(torch.cat((prompt, sim.codes), dim=1), prompt.shape[-1], meta, mask)
                rendered += 1
            for w in writers.values():
                w.flush()
            if rendered and rendered % 100 < renderer.batch_size:
                print(f"  rendered {rendered}/{len(todo)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    del renderer, lm
    mimi.stop_streaming()
    torch.cuda.empty_cache()
    print(f"Rendered {rendered} dialogues in {time.perf_counter() - t0:.1f}s", flush=True)

    # Write speaker.npz targets for newly rendered kinds
    plans_by_id = {p["id"]: p for p in plans}
    for split in ("train", "dev"):
        for kind in ("voice", "paraling", "personalize"):
            ds_dir = DATA_V4 / "tokens" / split / kind
            if not (ds_dir / "index.json").exists():
                continue
            meta = json.loads((ds_dir / "index.json").read_text()).get("meta", [])
            labels = np.array([label_ids(plans_by_id[m["id"]], clips, vocab) for m in meta], dtype=np.int16)
            np.savez(
                ds_dir / "speaker.npz",
                labels=labels.reshape(len(meta), len(vocab)),
                attributes=np.array(json.dumps(vocab)),
            )
            print(f"  speaker.npz -> {ds_dir}: {len(meta)} examples", flush=True)


def stage_audio_and_embed(voice_spec: str = "") -> None:
    # Build user_audio for any split/kind missing user_audio.json (normal/replay/stereo already have it!)
    write_user_audio(DATA_V4, ROOT)
    write_voice_caches(DATA_V4, voice_spec)
    print("Voice-V4 user_audio and voice front-end caches ready!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("tts", "render", "embed", "all"), default="all")
    ap.add_argument("--tts-workers", type=int, default=1)
    ap.add_argument("--quant", action="store_true")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--no-eval-tts", action="store_true")
    args = ap.parse_args()

    if args.stage in ("tts", "all"):
        stage_tts(tts_workers=args.tts_workers, include_eval=not args.no_eval_tts)
    if args.stage in ("render", "all"):
        stage_render(quant=args.quant, batch_size=args.batch_size)
    if args.stage in ("embed", "all"):
        stage_audio_and_embed()


if __name__ == "__main__":
    main()
