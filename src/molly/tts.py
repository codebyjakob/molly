"""Voice-cloning TTS for synthetic user speech: VoxCPM2 "ultimate cloning", run out of process.

VoxCPM2 pins Python < 3.13 and its own torch / transformers, so it is not imported here: it runs
as a `uv` script with inline dependencies (`tts_worker.py`, its own cached environment) on a jobs
file. Outputs are content-addressed (`<cache>/<hash>.flac`, 16 kHz), so identical requests are
synthesized once and an interrupted run resumes where it stopped.

    paths = synthesize([TTSJob("What's my accent?", "clip.flac", "transcript of clip")], cache)
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

WORKER = Path(__file__).with_name("tts_worker.py")


@dataclass(frozen=True)
class TTSJob:
    text: str
    ref_audio: str  # voice to clone (any format soundfile reads)
    ref_text: str | None = None  # its transcript: the TTS continues the clip (best similarity)
    seed: int = 0
    best_of: int = 1  # generations (seeds seed, seed + 1, ...); the one closest in F0 and pace to the clip is kept


def cache_path(job: TTSJob, cache: str | Path) -> Path:
    """Where `synthesize` keeps the output of `job` (a single generation hashes as before `best_of`)."""
    fields = asdict(job)
    if fields["best_of"] == 1:
        del fields["best_of"]
    return Path(cache) / f"{hashlib.sha1(json.dumps(fields).encode()).hexdigest()[:20]}.flac"


def synthesize(jobs: Iterable[TTSJob], cache: str | Path, workers: int = 1) -> dict[TTSJob, Path]:
    """Synthesize every job whose output is missing; returns each job's 16 kHz FLAC path.
    `workers` processes share the jobs, spread round-robin over the visible GPUs (one VoxCPM2,
    ~5 GB, per process; generation is latency-bound, so a large GPU can host several)."""
    cache = Path(cache)
    paths = {job: cache_path(job, cache) for job in jobs}
    todo = [{**asdict(job), "out": str(path)} for job, path in paths.items() if not path.exists()]
    if not todo:
        return paths
    cache.mkdir(parents=True, exist_ok=True)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpus = visible.split(",") if visible else [str(i) for i in range(max(1, torch.cuda.device_count()))]
    files, procs = [], []
    try:
        for i in range(min(workers, len(todo))):
            with tempfile.NamedTemporaryFile("w", suffix=".jsonl", dir=cache, delete=False) as f:
                f.writelines(json.dumps(job) + "\n" for job in todo[i::workers])
            files.append(Path(f.name))
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpus[i % len(gpus)]}
            procs.append(subprocess.Popen(["uv", "run", "--script", str(WORKER), f.name], env=env))
        if any(p.wait() for p in procs):
            raise RuntimeError("a TTS worker failed (its log is above)")
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
        for p in procs:
            p.wait()
        for f in files:
            f.unlink()
    return paths
