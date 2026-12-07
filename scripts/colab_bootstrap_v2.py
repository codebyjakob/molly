"""Fast idempotent bootstrap for a fresh Colab A100 VM from `hf://buckets/YOUR_HF_USER/molly-voice-v4`."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

BUCKET = "hf://buckets/YOUR_HF_USER/molly-voice-v4"
ROOT = Path("/content/molly")


def run(cmd: str, cwd: Path = Path("/content")) -> None:
    print(f"$ {cmd}", flush=True)
    p = subprocess.Popen(
        cmd, shell=True, cwd=str(cwd), env=os.environ,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise subprocess.CalledProcessError(p.returncode, cmd)


def fetch_and_unpack(tar_name: str, marker: Path, dest: Path = ROOT) -> None:
    if marker.exists():
        print(f"  [skip] {tar_name} already unpacked ({marker})", flush=True)
        return
    tmp = Path("/content/stage") / tar_name
    tmp.parent.mkdir(parents=True, exist_ok=True)
    run(f"hf buckets cp {BUCKET}/{tar_name} {tmp}")
    run(f"tar -xf {tmp} -C {dest}")
    tmp.unlink(missing_ok=True)


def main() -> None:
    t0 = time.perf_counter()
    os.environ["HF_TOKEN"] = Path("/content/.hf_token").read_text().strip()
    os.environ["MOLLY_CLIPS_ROOT"] = "data/clips_root"
    os.environ["PYTHONUNBUFFERED"] = "1"
    ROOT.mkdir(parents=True, exist_ok=True)

    # 1. Install lightweight deps + hf CLI + editable molly .pth (Colab runs Python 3.12)
    run(
        "pip install -q --upgrade 'huggingface-hub>=1.0,<2.0' pyloudnorm soxr silero-vad "
        "praat-parselmouth speechbrain soundfile librosa onnxruntime torchmetrics "
        "openai anthropic sentencepiece safetensors"
    )

    # 2. Always unpack latest molly_code.tar & register src/ via site-packages .pth
    tmp_code = Path("/content/stage/molly_code.tar")
    tmp_code.parent.mkdir(parents=True, exist_ok=True)
    run(f"hf buckets cp {BUCKET}/molly_code.tar {tmp_code}")
    run(f"tar -xf {tmp_code} -C {ROOT}")
    tmp_code.unlink(missing_ok=True)
    import site
    Path(site.getsitepackages()[0], "molly.pth").write_text(str(ROOT / "src") + "\n")
    run("python3 -c 'import molly, molly.voice.embedding; print(\"molly import ok:\", molly.__file__)'")

    # 3. Unpack static & ready-to-train archives (skip if already on disk)
    fetch_and_unpack("prealign_encoders.tar", ROOT / "runs/voice-v4/prealign/encoder.safetensors")
    fetch_and_unpack("v4_plans.tar", ROOT / "data/voice-v4/plans/train.jsonl")
    fetch_and_unpack("v4_eval_meta.tar", ROOT / "data/voice-v4/eval/plans.jsonl")
    fetch_and_unpack("v4_tokens_ready.tar", ROOT / "data/voice-v4/tokens/train/personalize/index.json")
    fetch_and_unpack("v4_tts.tar", ROOT / "data/voice-v4/tts")
    fetch_and_unpack("v3_eval.tar", ROOT / "runs/voice-v3/eval/voice/speaker/plans.jsonl")
    if not (ROOT / "data/clips_root").exists() or not any((ROOT / "data/clips_root").iterdir()):
        tmp_clips = Path("/content/stage/clips_root.tar")
        tmp_clips.parent.mkdir(parents=True, exist_ok=True)
        run(f"hf buckets cp {BUCKET}/clips_root.tar {tmp_clips}")
        first = subprocess.check_output(f"tar -tf {tmp_clips} | head -n 1", shell=True, text=True).strip()
        if first.startswith("data/clips_root"):
            dest_clips = ROOT
        elif first.startswith("clips_root"):
            dest_clips = ROOT / "data"
        else:
            dest_clips = ROOT / "data/clips_root"
            dest_clips.mkdir(parents=True, exist_ok=True)
        run(f"tar -xf {tmp_clips} -C {dest_clips}")
        tmp_clips.unlink(missing_ok=True)
    else:
        print("  [skip] clips_root.tar already unpacked", flush=True)

    # 4. Generate sample_weights.npy for unhearable abstention balancing
    run("python3 scripts/make_v4_sample_weights.py", cwd=ROOT)
    # Also back up sample_weights.npy to HF bucket for provenance
    run(f"hf buckets cp {ROOT}/data/voice-v4/tokens/train/voice/sample_weights.npy {BUCKET}/v4_voice_sample_weights.npy")

    # 5. Quick GPU sanity check
    run("python3 -c 'import torch; print(\"GPU:\", torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory/2**30, \"GiB\")'", cwd=ROOT)
    print(f"\n=== Bootstrap complete in {(time.perf_counter() - t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
