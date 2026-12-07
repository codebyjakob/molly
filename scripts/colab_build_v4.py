"""Run end-to-end Voice-V4 dataset build on Colab A100 and sync ready-to-train archives to HF Bucket."""

from __future__ import annotations

import json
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


def main() -> None:
    t0 = time.perf_counter()
    os.environ["HF_TOKEN"] = Path("/content/.hf_token").read_text().strip()
    os.environ["MOLLY_CLIPS_ROOT"] = "data/clips_root"
    os.environ["PYTHONUNBUFFERED"] = "1"

    # 1. Pre-warm VoxCPM2 uv script env and HF weights once before launching parallel workers
    empty = Path("/tmp/empty_tts.jsonl")
    empty.write_text("")
    run("uv run --script src/molly/tts_worker.py /tmp/empty_tts.jsonl")
    run("hf download openbmb/VoxCPM2 --quiet")

    # 2. Run full Voice-V4 dataset build: TTS (4 workers = ~26 GB on 40GB A100) -> PersonaPlex render -> user_audio -> voice caches
    run("python3 scripts/render_v4_dataset.py --stage all --tts-workers 4 --batch-size 24")

    # 3. Verify all 6 kinds x 2 splits have index.json, speaker.npz, and voice/*.json
    kinds = ("voice", "paraling", "personalize", "normal", "replay", "stereo")
    print("\n=== Verifying built Voice-V4 token datasets ===", flush=True)
    for split in ("train", "dev"):
        for kind in kinds:
            d = ROOT_DIR / "data/voice-v4/tokens" / split / kind
            idx = json.loads((d / "index.json").read_text())
            v_jsons = list((d / "voice").glob("*.json"))
            assert (d / "speaker.npz").exists(), f"Missing speaker.npz in {d}"
            assert v_jsons, f"Missing voice cache in {d}"
            v_info = json.loads(v_jsons[0].read_text())
            assert v_info["examples"] == len(idx["examples"]), f"Voice cache mismatch in {d}"
            print(
                f"  [OK] {split}/{kind:11s}: {len(idx['examples']):4d} ex, {v_info['updates']:6d} voice updates",
                flush=True,
            )

    # 4. Pack & upload ready-to-train Voice-V4 tokens (excluding huge user_audio.bin) + TTS archive to HF Bucket
    stage = Path("/content/stage")
    stage.mkdir(exist_ok=True)
    run("tar --exclude='user_audio.bin' -cf /content/stage/v4_tokens_ready.tar data/voice-v4/tokens")
    run(f"hf buckets cp /content/stage/v4_tokens_ready.tar {BUCKET}/v4_tokens_ready.tar")
    (stage / "v4_tokens_ready.tar").unlink(missing_ok=True)

    run("tar -cf /content/stage/v4_tts.tar data/voice-v4/tts")
    run(f"hf buckets cp /content/stage/v4_tts.tar {BUCKET}/v4_tts.tar")
    (stage / "v4_tts.tar").unlink(missing_ok=True)

    print(f"\n=== Voice-V4 Dataset Build & Upload COMPLETE in {(time.perf_counter() - t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
