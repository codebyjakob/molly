"""Pull a trained v2 adapter from HF bucket, run GPU eval playback on Colab A100, and sync back."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/content/molly")
BUCKET = "hf://buckets/YOUR_HF_USER/molly-voice-v4"


def run(cmd: str, cwd: Path = ROOT) -> None:
    print(f"\n$ {cmd}", flush=True)
    p = subprocess.Popen(
        cmd, shell=True, cwd=str(cwd), env=os.environ,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise subprocess.CalledProcessError(p.returncode, cmd)


def main() -> None:
    os.environ["HF_TOKEN"] = Path("/content/.hf_token").read_text().strip()
    os.environ["MOLLY_CLIPS_ROOT"] = "data/clips_root"
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    spec = Path("/content/eval_spec.txt").read_text().strip().split()
    # Format: <name> <pillars> <batch_size> [max_minutes]
    name, pillars, bs = spec[0], spec[1], spec[2]
    max_minutes = spec[3] if len(spec) > 3 else None
    t0 = time.perf_counter()

    adapter = ROOT / f"runs/voice-v4/matrix_v2/{name}/adapter.safetensors"
    if not adapter.exists():
        tmp = Path(f"/content/stage/train_{name}.tar")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        run(f"hf buckets cp {BUCKET}/results_v2/train_{name}.tar {tmp}")
        run(f"tar -xf {tmp} -C {ROOT}")
        tmp.unlink(missing_ok=True)

    out = f"runs/voice-v4/eval_v2/{name}"
    tag = f"eval_{name}_{pillars.replace(',', '_')}"
    out_path = ROOT / out
    # Restore any partial checkpoint from HF bucket if local v3 replies don't exist yet
    if "v3" in pillars.split(",") and not (out_path / "v3/replies.jsonl").exists():
        resume_tar = Path(f"/content/stage/{tag}.tar")
        resume_tar.parent.mkdir(parents=True, exist_ok=True)
        rc = subprocess.run(
            f"hf buckets cp {BUCKET}/results_v2/{tag}.tar {resume_tar}",
            shell=True, cwd=str(ROOT), env=os.environ,
        ).returncode
        if rc == 0 and resume_tar.exists():
            run(f"tar -xf {resume_tar} -C {ROOT}")
            resume_tar.unlink(missing_ok=True)

    extra = f" --max-minutes {max_minutes}" if max_minutes else ""
    run(
        f"python3 scripts/eval_v4_suite.py --adapter {adapter} --out {out} "
        f"--mode play --pillars {pillars} --batch-size {bs}{extra}"
    )

    tar_path = Path(f"/content/stage/{tag}.tar")
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    run(f"tar -cf {tar_path} {out}")
    run(f"hf buckets cp {tar_path} {BUCKET}/results_v2/{tag}.tar")
    tar_path.unlink(missing_ok=True)

    if "v3" in pillars.split(",") and (out_path / "v3/replies.jsonl").exists():
        import json
        plans_f = out_path / "v3/plans.jsonl"
        total = sum(1 for ln in plans_f.read_text().splitlines() if ln.strip()) if plans_f.exists() else 2732
        done = sum(
            1 for ln in (out_path / "v3/replies.jsonl").read_text().splitlines()
            if ln.strip() and json.loads(ln).get("variant") == "finetuned"
        )
        status = "COMPLETE" if done >= total else f"PARTIAL ({done}/{total})"
        print(f"\n=== [{name}] ({pillars}) {status} in {(time.perf_counter() - t0)/60:.1f} min ===", flush=True)
    else:
        print(f"\n=== [{name}] ({pillars}) COMPLETE in {(time.perf_counter() - t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
