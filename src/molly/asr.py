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
        inputs = [{"raw": w.astype(np.float32), "sampling_rate": ASR_RATE} for w in wavs]
        kwargs = {"language": "en", "task": "transcribe"}
        long = any(len(w) > 30 * ASR_RATE for w in wavs)  # Whisper's long-form mode needs timestamps
        outs = self.pipe(inputs, batch_size=self.batch_size, generate_kwargs=kwargs, return_timestamps=long)
        return [o["text"].strip() for o in outs]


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
