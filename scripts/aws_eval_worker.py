"""Self-contained AWS EC2 GPU eval worker for Molly Voice-V4 v2 models.

Pulls eval data + adapters from `hf://buckets/YOUR_HF_USER/molly-voice-v4`, runs GPU-only playback
(`v3` / `general`), uploads non-colliding result tarballs + periodic progress logs to the HF bucket,
and exits cleanly so the instance's EXIT trap shuts down & auto-terminates the EC2 instance.
"""

from __future__ import annotations

import os
import site
import subprocess
import sys
import threading
import time
from pathlib import Path

BUCKET = "hf://buckets/YOUR_HF_USER/molly-voice-v4"
ROOT = Path("/opt/molly")
STAGE = Path("/opt/stage")
LOG_PATH = Path("/var/log/molly_worker.log")


def _hf_bin() -> str:
    cand = Path(sys.executable).parent / "hf"
    return str(cand) if cand.exists() else "hf"


def upload_log(worker_id: str) -> None:
    if not LOG_PATH.exists():
        return
    try:
        subprocess.run(
            [_hf_bin(), "buckets", "cp", str(LOG_PATH), f"{BUCKET}/logs/aws_{worker_id}.log"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=60,
        )
    except Exception:
        pass


def run(cmd: str, cwd: Path = ROOT) -> None:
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


def fetch_and_unpack(bucket_rel: str, marker: Path, dest: Path = ROOT) -> None:
    if marker.exists():
        print(f"  [skip] {bucket_rel} already unpacked ({marker})", flush=True)
        return
    STAGE.mkdir(parents=True, exist_ok=True)
    tmp = STAGE / Path(bucket_rel).name
    run(f"{_hf_bin()} buckets cp {BUCKET}/{bucket_rel} {tmp}", cwd=ROOT)
    run(f"tar -xf {tmp} -C {dest}", cwd=ROOT)
    tmp.unlink(missing_ok=True)


def upload_tar(tar_path: Path, dst_rel: str) -> None:
    for attempt in range(1, 4):
        try:
            run(f"{_hf_bin()} buckets cp {tar_path} {BUCKET}/{dst_rel}", cwd=ROOT)
            return
        except subprocess.CalledProcessError as e:
            print(f"[warn] Upload attempt {attempt}/3 failed ({e}); retrying in 5s...", flush=True)
            time.sleep(5)
    raise RuntimeError(f"Failed to upload {tar_path} to {dst_rel} after 3 attempts")


def main() -> None:
    worker_id = os.environ["MOLLY_WORKER_ID"]
    specs_raw = os.environ["MOLLY_SPECS"]
    hf_token = Path("/root/.hf_token").read_text().strip()
    os.environ["HF_TOKEN"] = hf_token
    os.environ["MOLLY_CLIPS_ROOT"] = "data/clips_root"
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    # Put HF cache on root disk (120 GB gp3) under /opt/hf_cache
    os.environ["HF_HOME"] = "/opt/hf_cache"
    os.environ["TORCH_HOME"] = "/opt/hf_cache/torch"
    os.environ["PATH"] = f"{Path(sys.executable).parent}:{os.environ.get('PATH', '')}"

    stop_evt = threading.Event()

    def _heartbeat() -> None:
        while not stop_evt.wait(90.0):
            upload_log(worker_id)

    hb = threading.Thread(target=_heartbeat, daemon=True)
    hb.start()

    t_all = time.monotonic()
    try:
        print(f"=== AWS Worker [{worker_id}] starting: specs={specs_raw} ===", flush=True)
        print(f"Python: {sys.executable} ({sys.version.split()[0]})", flush=True)

        # Register src/ via site-packages .pth
        Path(site.getsitepackages()[0], "molly.pth").write_text(str(ROOT / "src") + "\n")

        # Install lightweight deps (torch + CUDA already preinstalled in AWS PyTorch DLAMI)
        run(
            f"{sys.executable} -m pip install -q --upgrade "
            "'huggingface-hub>=1.0,<2.0' pyloudnorm soxr silero-vad "
            "praat-parselmouth speechbrain soundfile librosa onnxruntime torchmetrics "
            "openai anthropic sentencepiece safetensors",
            cwd=ROOT,
        )
        run(
            f"{sys.executable} -c 'import torch, molly, molly.voice.embedding; "
            "print(\"GPU:\", torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory/2**30, 2), \"GiB\")'",
            cwd=ROOT,
        )
        upload_log(worker_id)

        jobs = []
        need_v4_tokens = False
        for item in specs_raw.split(";"):
            item = item.strip()
            if not item:
                continue
            name, pillars, bs = item.split(":")
            jobs.append((name.strip(), pillars.strip(), bs.strip()))
            if "general" in pillars or "interpret" in pillars:
                need_v4_tokens = True

        # Unpack required datasets
        fetch_and_unpack("v3_eval.tar", ROOT / "runs/voice-v3/eval/voice/speaker/plans.jsonl")
        if need_v4_tokens:
            fetch_and_unpack("v4_tokens_ready.tar", ROOT / "data/voice-v4/tokens/dev/normal/index.json")

        clips_dir = ROOT / "data/clips_root"
        if not clips_dir.exists() or not any(clips_dir.iterdir()):
            STAGE.mkdir(parents=True, exist_ok=True)
            tmp_clips = STAGE / "clips_root.tar"
            run(f"{_hf_bin()} buckets cp {BUCKET}/clips_root.tar {tmp_clips}", cwd=ROOT)
            first = subprocess.check_output(f"tar -tf {tmp_clips} | head -n 1", shell=True, text=True).strip()
            if first.startswith("data/clips_root"):
                dest_clips = ROOT
            elif first.startswith("clips_root"):
                dest_clips = ROOT / "data"
            else:
                dest_clips = clips_dir
                dest_clips.mkdir(parents=True, exist_ok=True)
            run(f"tar -xf {tmp_clips} -C {dest_clips}", cwd=ROOT)
            tmp_clips.unlink(missing_ok=True)

        print(f"=== [{worker_id}] Bootstrap complete in {(time.monotonic() - t_all)/60:.1f} min ===", flush=True)
        upload_log(worker_id)

        # Run each assigned eval job sequentially on this GPU
        for name, pillars, bs in jobs:
            t_job = time.monotonic()
            adapter = ROOT / f"runs/voice-v4/matrix_v2/{name}/adapter.safetensors"
            fetch_and_unpack(f"results_v2/train_{name}.tar", adapter)
            out = f"runs/voice-v4/eval_v2/{name}"
            run(
                f"{sys.executable} scripts/eval_v4_suite.py --adapter {adapter} --out {out} "
                f"--mode play --pillars {pillars} --batch-size {bs}",
                cwd=ROOT,
            )
            tag = f"eval_{name}_{pillars.replace(',', '_')}"
            STAGE.mkdir(parents=True, exist_ok=True)
            tar_path = STAGE / f"{tag}.tar"
            run(f"tar -cf {tar_path} {out}", cwd=ROOT)
            upload_tar(tar_path, f"results_v2/{tag}.tar")
            tar_path.unlink(missing_ok=True)
            print(
                f"=== [{worker_id}] JOB COMPLETE: {name} ({pillars}) in {(time.monotonic() - t_job)/60:.1f} min ===",
                flush=True,
            )
            upload_log(worker_id)

        print(f"=== [{worker_id}] ALL JOBS COMPLETE in {(time.monotonic() - t_all)/60:.1f} min ===", flush=True)
    finally:
        stop_evt.set()
        upload_log(worker_id)


if __name__ == "__main__":
    main()
