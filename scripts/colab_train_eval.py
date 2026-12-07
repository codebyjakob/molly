"""Run controlled Voice-V4 v2 training + GPU-only evaluation (zero LLM wait) on Colab A100,
immediately syncing every finished adapter, diagnostic, interpretability report, and reply JSONL
to `hf://buckets/YOUR_HF_USER/molly-voice-v4/<results-prefix>/`."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path("/content/molly")
BUCKET = "hf://buckets/YOUR_HF_USER/molly-voice-v4"


def run(cmd: str, cwd: Path = ROOT_DIR) -> None:
    print(f"\n$ {cmd}", flush=True)
    p = subprocess.Popen(
        cmd,
        shell=True,
        cwd=str(cwd),
        env=os.environ,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise subprocess.CalledProcessError(p.returncode, cmd)


def sync_tar(prefix: str, name: str, paths: list[str]) -> None:
    existing = [p for p in paths if (ROOT_DIR / p).exists()]
    if not existing:
        return
    stage = Path("/content/stage")
    stage.mkdir(exist_ok=True)
    tar_path = stage / f"{name}.tar"
    run(f"tar -cf {tar_path} " + " ".join(existing))
    run(f"hf buckets cp {tar_path} {BUCKET}/{prefix}/{name}.tar")
    tar_path.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=str, default="", help="Comma-separated matrix run names (empty = skip training)")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--eval-pillars", type=str, default="v4,v3,interpret")
    ap.add_argument("--skip-eval", action="store_true", help="Skip eval playback after training")
    ap.add_argument("--eval-runs", type=str, default="", help="Optional explicit run names to eval (default: same as --runs)")
    ap.add_argument("--base-eval", action="store_true", help="Also play base PersonaPlex on requested pillars")
    ap.add_argument("--batch-size", type=int, default=48, help="Inference playback batch size on A100")
    ap.add_argument("--train-bs", type=int, default=8)
    ap.add_argument("--train-ga", type=int, default=1)
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--matrix-dir", type=str, default="runs/voice-v4/matrix_v2")
    ap.add_argument("--eval-dir", type=str, default="runs/voice-v4/eval_v2")
    ap.add_argument("--results-prefix", type=str, default="results_v2")
    ap.add_argument("--ensure-weights", action="store_true", default=True)
    args = ap.parse_args()

    os.environ["HF_TOKEN"] = Path("/content/.hf_token").read_text().strip()
    os.environ["MOLLY_CLIPS_ROOT"] = "data/clips_root"
    os.environ["PYTHONUNBUFFERED"] = "1"

    t0 = time.perf_counter()

    if args.ensure_weights and not (ROOT_DIR / "data/voice-v4/tokens/train/voice/sample_weights.npy").exists():
        run("python3 scripts/make_v4_sample_weights.py")

    if args.base_eval:
        print("\n================ [BASE PERSONAPLEX EVAL] ================", flush=True)
        out = f"{args.eval_dir}/base"
        base_pillars = ",".join(p for p in args.eval_pillars.split(",") if p.strip() in ("v4", "general"))
        if base_pillars:
            run(
                f"python3 scripts/eval_v4_suite.py --out {out} --mode play "
                f"--pillars {base_pillars} --batch-size {args.batch_size}"
            )
            sync_tar(args.results_prefix, "eval_base", [out])

    train_names = [x.strip() for x in args.runs.split(",") if x.strip()]
    eval_names = [] if args.skip_eval else (
        [x.strip() for x in args.eval_runs.split(",") if x.strip()] if args.eval_runs else list(train_names)
    )

    for name in train_names:
        print(f"\n================ [TRAIN: {name}] ================", flush=True)
        t_run = time.perf_counter()
        mm_flag = f" --max-minutes {args.max_minutes}" if args.max_minutes > 0 else ""
        run(
            f"python3 scripts/run_v4_matrix.py --runs {name} --profile a100 --steps {args.steps} "
            f"--batch-size {args.train_bs} --grad-accum {args.train_ga} --out-root {args.matrix_dir}{mm_flag}"
        )
        print(f"[{name}] train+diagnose elapsed: {(time.perf_counter() - t_run)/60:.1f} min", flush=True)
        sync_tar(
            args.results_prefix,
            f"train_{name}",
            [
                f"{args.matrix_dir}/{name}/adapter.safetensors",
                f"{args.matrix_dir}/{name}/config.json",
                f"{args.matrix_dir}/{name}/diagnose.json",
            ],
        )

    for name in eval_names:
        adapter = f"{args.matrix_dir}/{name}/adapter.safetensors"
        if not (ROOT_DIR / adapter).exists():
            print(f"Skipping eval for {name}: missing {adapter}", flush=True)
            continue
        print(f"\n================ [EVAL PLAY: {name}] ================", flush=True)
        t_ev = time.perf_counter()
        out = f"{args.eval_dir}/{name}"
        run(
            f"python3 scripts/eval_v4_suite.py --adapter {adapter} --out {out} "
            f"--mode play --pillars {args.eval_pillars} --batch-size {args.batch_size}"
        )
        print(f"[{name}] eval play elapsed: {(time.perf_counter() - t_ev)/60:.1f} min", flush=True)
        sync_tar(args.results_prefix, f"eval_{name}", [out])

    print(f"\n=== ALL REQUESTED JOBS FINISHED in {(time.perf_counter() - t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
