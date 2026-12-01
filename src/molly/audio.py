"""Audio file I/O and streaming resampling (needs the `audio` extra: soundfile + soxr)."""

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


class StreamResampler:
    """Resamples a stream of `[B, n]` frames (soxr, as `load_audio` does) into frames of exactly
    `n * out_rate / in_rate` samples. The output lags the input by a constant ~80 ms: one frame's
    worth of leading silence covers soxr's block-wise output (at most 585 samples behind at 16 kHz)."""

    delay_frames = 1

    def __init__(self, batch_size: int, frame: int, in_rate: int = SAMPLE_RATE, out_rate: int = 16_000) -> None:
        import soxr

        if frame * out_rate % in_rate:
            raise ValueError(f"a {frame}-sample frame is no whole number of samples at {out_rate} Hz")
        self.size = frame * out_rate // in_rate
        self.stream = soxr.ResampleStream(in_rate, out_rate, batch_size, dtype="float32")
        self.pending = np.zeros((self.delay_frames * self.size, batch_size), np.float32)  # [samples, B]

    def __call__(self, frame: np.ndarray | Tensor) -> np.ndarray:
        """`frame[B, n]` -> `[B, n * out_rate / in_rate]` float32."""
        x = frame.detach().float().cpu().numpy() if isinstance(frame, Tensor) else np.asarray(frame, np.float32)
        out = np.concatenate((self.pending, self.stream.resample_chunk(np.ascontiguousarray(x.T))))
        self.pending = out[self.size :]
        return np.ascontiguousarray(out[: self.size].T)


def save_audio(path: str | Path, wav: np.ndarray | Tensor, sample_rate: int = SAMPLE_RATE) -> None:
    import soundfile

    wav = wav.detach().float().cpu().numpy() if isinstance(wav, Tensor) else wav
    soundfile.write(str(path), np.asarray(wav).reshape(-1), sample_rate)
