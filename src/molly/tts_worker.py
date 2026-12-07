# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["voxcpm==2.0.3", "soundfile>=0.13", "soxr>=0.5", "tqdm", "praat-parselmouth>=0.4.7"]
# ///
"""Voice-cloning TTS worker: VoxCPM2 "ultimate cloning" (the clip + its transcript as a prompt to
continue, which keeps timbre, accent and prosody). Runs in its own environment, because VoxCPM pins
Python < 3.13 and its own torch / transformers; `molly.tts` launches it as

    uv run --script tts_worker.py jobs.jsonl

Job lines: `{"text": ..., "out": "x.flac", "ref_audio": "clip.flac", "ref_text": ...}`. Outputs are
written as 16 kHz FLAC (the user channel is band-limited to 16 kHz anyway); existing outputs are
skipped, so an interrupted run resumes. A clip too long for the GPU's memory is cloned from less of
itself (`prompts`), so a small GPU gets through every job. A job with `best_of` > 1 is generated
that many times (seeds `seed`, `seed + 1`, ...) and the generation whose median F0 and speaking rate
(syllables per voiced second) are closest to the reference clip's is kept: voice cloning drifts in
pitch and pace, and picking beats warping (PSOLA degrades breathiness and HNR).
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile
import soxr
import torch
from tqdm import tqdm
from voxcpm import VoxCPM

OUT_RATE = 16_000
SHORT = (12, 6)  # seconds of a clip to clone from when the whole clip does not fit the GPU


def prompts(job: dict, tmp: Path):
    """Ways to give the model the voice, best first; the next is tried when one does not fit the
    GPU: continue the clip from its transcript, clone from the clip as an isolated reference,
    then from only its last seconds."""
    if job.get("ref_text"):
        yield {"prompt_wav_path": job["ref_audio"], "prompt_text": job["ref_text"]}
    yield {"reference_wav_path": job["ref_audio"]}
    wav, rate = soundfile.read(job["ref_audio"], dtype="float32")
    for seconds in SHORT:
        if len(wav) > seconds * rate:
            soundfile.write(tmp / f"last{seconds}.wav", wav[-seconds * rate :], rate)
            yield {"reference_wav_path": str(tmp / f"last{seconds}.wav")}


def _syllables(text: str) -> int:
    import re

    return sum(max(1, len(re.findall(r"[aeiouy]+", w))) for w in re.findall(r"[a-z']+", text.lower()))


def prosody(wav: np.ndarray, rate: int, text: str | None) -> tuple[float | None, float | None]:
    """Median F0 (Hz) and syllables per voiced second of `wav` (None where it is not voiced enough)."""
    import parselmouth

    pitch = parselmouth.Sound(wav.astype(np.float64), rate).to_pitch(time_step=0.01, pitch_floor=60, pitch_ceiling=600)
    f0 = pitch.selected_array["frequency"]
    voiced = f0[f0 > 0]
    if len(voiced) < 10:
        return None, None
    span = len(voiced) * 0.01
    pace = _syllables(text) / span if text and span >= 0.5 else None
    return float(np.median(voiced)), pace


def distance(a: tuple, b: tuple) -> float:
    """Semitones of F0 difference plus 10 x |log| pace ratio (10% off in pace ~ 1 semitone)."""
    d = 0.0
    if a[0] and b[0]:
        d += abs(12 * np.log2(a[0] / b[0]))
    if a[1] and b[1]:
        d += 10 * abs(np.log(a[1] / b[1]))
    return d


def generate(model, job: dict, kwargs: dict) -> np.ndarray:
    with tempfile.TemporaryDirectory() as scratch:
        for prompt in prompts(job, Path(scratch)):
            torch.manual_seed(job.get("seed", 0))
            try:
                return np.asarray(model.generate(**kwargs, **prompt), dtype=np.float32)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
    raise RuntimeError(f"out of GPU memory even with a {SHORT[-1]} s reference: {job['ref_audio']}")


def main(jobs_path: str) -> None:
    jobs = [json.loads(line) for line in Path(jobs_path).read_text().splitlines() if line.strip()]
    todo = [j for j in jobs if not Path(j["out"]).exists()]
    print(f"{len(jobs) - len(todo)} of {len(jobs)} done", flush=True)
    if not todo:
        return
    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
    rate = model.tts_model.sample_rate
    failed = 0
    for job in tqdm(todo, desc="tts", unit="utt", mininterval=10):
        try:
            wav = synthesize(model, job, rate)
        except Exception as e:  # (one bad job: the others still run; the exit code says so)
            print(f"failed: {job['out']} ({job['ref_audio']}): {e!r}", flush=True)
            failed += 1
            continue
        out = Path(job["out"])
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.flac")
        soundfile.write(tmp, soxr.resample(np.asarray(wav, dtype=np.float32), rate, OUT_RATE), OUT_RATE)
        tmp.rename(out)
    if failed:
        sys.exit(f"{failed} of {len(todo)} jobs failed")


def synthesize(model, job: dict, rate: int) -> np.ndarray:
    kwargs = {"text": job["text"], "cfg_value": 2.0, "inference_timesteps": 10}
    n = int(job.get("best_of", 1))
    if n <= 1:
        return generate(model, job, kwargs)
    ref, ref_rate = soundfile.read(job["ref_audio"], dtype="float32")
    target = prosody(ref if ref.ndim == 1 else ref.mean(1), ref_rate, job.get("ref_text"))
    best = None
    for k in range(n):
        cand = generate(model, {**job, "seed": job.get("seed", 0) + k}, kwargs)
        d = distance(prosody(cand, rate, job["text"]), target)
        if best is None or d < best[0]:
            best = (d, cand)
    return best[1]


if __name__ == "__main__":
    main(sys.argv[1])
