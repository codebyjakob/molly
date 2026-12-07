"""Step 1 on Colab A100: Finish remaining Voice-V4 TTS clips (~10 min) and upload v4_tts.tar to HF Bucket."""

from __future__ import annotations

import glob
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

    subprocess.run("pkill -9 -f tts_worker.py || true", shell=True)
    time.sleep(1)
    gpu = subprocess.check_output("nvidia-smi --query-gpu=memory.used,memory.free --format=csv", shell=True, text=True)
    print(gpu.strip(), flush=True)
    print("Existing flacs:", len(glob.glob(str(ROOT_DIR / "data/voice-v4/tts/*.flac"))), flush=True)

    run("python3 scripts/render_v4_dataset.py --stage tts --tts-workers 4")
    total = len(glob.glob(str(ROOT_DIR / "data/voice-v4/tts/*.flac")))
    print(f"TTS stage DONE! Total flacs: {total} in {(time.perf_counter() - t0)/60:.1f} min", flush=True)

    stage = Path("/content/stage")
    stage.mkdir(exist_ok=True)
    run("tar -cf /content/stage/v4_tts.tar data/voice-v4/tts")
    run(f"hf buckets cp /content/stage/v4_tts.tar {BUCKET}/v4_tts.tar")
    (stage / "v4_tts.tar").unlink(missing_ok=True)
    print(f"v4_tts.tar uploaded in {(time.perf_counter() - t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
