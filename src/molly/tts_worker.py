# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["voxcpm==2.0.3", "soundfile>=0.13", "soxr>=0.5", "tqdm"]
# ///
"""Voice-cloning TTS worker: VoxCPM2 "ultimate cloning" (the clip + its transcript as a prompt to
continue, which keeps timbre, accent and prosody). Runs in its own environment, because VoxCPM pins
Python < 3.13 and its own torch / transformers; `molly.tts` launches it as

    uv run --script tts_worker.py jobs.jsonl

Job lines: `{"text": ..., "out": "x.flac", "ref_audio": "clip.flac", "ref_text": ...}`. Outputs are
written as 16 kHz FLAC (the user channel is band-limited to 16 kHz anyway); existing outputs are
skipped, so an interrupted run resumes.
"""

import json
import sys
from pathlib import Path

import numpy as np
import soundfile
import soxr
import torch
from tqdm import tqdm
from voxcpm import VoxCPM

OUT_RATE = 16_000


def main(jobs_path: str) -> None:
    jobs = [json.loads(line) for line in Path(jobs_path).read_text().splitlines() if line.strip()]
    todo = [j for j in jobs if not Path(j["out"]).exists()]
    print(f"{len(jobs) - len(todo)} of {len(jobs)} done", flush=True)
    if not todo:
        return
    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
    rate = model.tts_model.sample_rate
    for job in tqdm(todo, desc="tts", unit="utt", mininterval=10):
        torch.manual_seed(job.get("seed", 0))
        # Continue the clip from its transcript; without one (or if a long clip does not fit the
        # GPU), clone from the clip as an isolated reference.
        continuation = {"prompt_wav_path": job["ref_audio"], "prompt_text": job.get("ref_text")}
        reference = {"reference_wav_path": job["ref_audio"]}
        kwargs = {"text": job["text"], "cfg_value": 2.0, "inference_timesteps": 10}
        try:
            wav = model.generate(**kwargs, **(continuation if job.get("ref_text") else reference))
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            wav = model.generate(**kwargs, **reference)
        out = Path(job["out"])
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.flac")
        soundfile.write(tmp, soxr.resample(np.asarray(wav, dtype=np.float32), rate, OUT_RATE), OUT_RATE)
        tmp.rename(out)


if __name__ == "__main__":
    main(sys.argv[1])
