"""Speech recognition (Whisper through `transformers`), text normalization and word error rate.

Transcribes the TEARS clips (syllable counts, and the transcript the voice-cloning TTS continues)
and the agent's speech (scored against the agent's own text stream).
"""

from __future__ import annotations

import re

import numpy as np
import torch

WHISPER = "openai/whisper-large-v3-turbo"
ASR_RATE = 16_000


class ASR:
    """Batched English Whisper: `asr(wavs)` maps 16 kHz mono float32 waveforms to text."""

    def __init__(self, model: str = WHISPER, device: str = "cuda", batch_size: int = 16) -> None:
        from transformers import pipeline

        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.pipe = pipeline("automatic-speech-recognition", model=model, dtype=dtype, device=device)
        self.batch_size = batch_size

    def __call__(self, wavs: list[np.ndarray]) -> list[str]:
        texts = [""] * len(wavs)
        kwargs = {"language": "en", "task": "transcribe"}
        for long in (False, True):  # Whisper's long-form mode (over 30 s): timestamps, one at a time
            idx = [i for i, w in enumerate(wavs) if (len(w) > 30 * ASR_RATE) == long]
            if not idx:
                continue
            inputs = [{"raw": wavs[i].astype(np.float32), "sampling_rate": ASR_RATE} for i in idx]
            batch = 1 if long else self.batch_size
            outs = self.pipe(inputs, batch_size=batch, generate_kwargs=kwargs, return_timestamps=long)
            for i, out in zip(idx, outs, strict=True):
                texts[i] = out["text"].strip()
        return texts


def normalize_text(text: str) -> str:
    """Lowercase words without punctuation (apostrophes kept), for WER and answer matching."""
    text = re.sub(r"[^\w\s']", " ", text.lower().replace("’", "'"))
    return " ".join(text.split())


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def wer(refs: list[str], hyps: list[str]) -> float:
    """Corpus word error rate (normalized text)."""
    pairs = [(normalize_text(r).split(), normalize_text(h).split()) for r, h in zip(refs, hyps, strict=True)]
    return sum(edit_distance(r, h) for r, h in pairs) / max(1, sum(len(r) for r, _ in pairs))
