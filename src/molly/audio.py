"""Audio file I/O (needs the `audio` extra: soundfile + soxr)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from torch import Tensor

from .config import SAMPLE_RATE


def load_audio(path: str | Path, sample_rate: int = SAMPLE_RATE, mono: bool = True) -> np.ndarray:
    """float32 waveform at `sample_rate`: `[N]` (channels averaged) or `[C, N]` with `mono=False`."""
    import soundfile
    import soxr

    wav, sr = soundfile.read(str(path), dtype="float32", always_2d=True)  # [N, C]
    if mono:
        wav = wav.mean(axis=1, keepdims=True)
    if sr != sample_rate:
        wav = soxr.resample(wav, sr, sample_rate)
    wav = np.ascontiguousarray(wav.T, dtype=np.float32)
    return wav[0] if mono else wav


def save_audio(path: str | Path, wav: np.ndarray | Tensor, sample_rate: int = SAMPLE_RATE) -> None:
    import soundfile

    wav = wav.detach().float().cpu().numpy() if isinstance(wav, Tensor) else wav
    soundfile.write(str(path), np.asarray(wav).reshape(-1), sample_rate)
