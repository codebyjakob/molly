"""Step 2 on Colab A100: Render Voice-V4 dialogues with PersonaPlex-7B, build user_audio + voice caches,
verify integrity across all 6 kinds x 2 splits, and upload v4_tokens_ready.tar to HF Bucket."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

ROOT_DIR = Path("/content/molly")
BUCKET = "hf://buckets/YOUR_HF_USER/molly-voice-v4"


def run(cmd: str, cwd: Path = ROOT_DIR) -> None:
    print(f"\n$ {cmd}", flush=True)
    p = subprocess.Popen(
        cmd, shell=True, cwd=str(cwd), env=os.environ, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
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

    run("python3 scripts/render_v4_dataset.py --stage render --batch-size 24")
    run("python3 scripts/render_v4_dataset.py --stage embed")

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

    stage = Path("/content/stage")
    stage.mkdir(exist_ok=True)
    run("tar --exclude='user_audio.bin' -cf /content/stage/v4_tokens_ready.tar data/voice-v4/tokens")
    run(f"hf buckets cp /content/stage/v4_tokens_ready.tar {BUCKET}/v4_tokens_ready.tar")
    (stage / "v4_tokens_ready.tar").unlink(missing_ok=True)
    print(f"\n=== v4_tokens_ready.tar UPLOADED in {(time.perf_counter() - t0)/60:.1f} min! ===", flush=True)


if __name__ == "__main__":
    main()
