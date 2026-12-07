"""Causal speech gate of the voice front end: one speech probability per 80 ms frame of 16 kHz audio.

The user channel reaches the model as quiet as -39 LUFS, with SNR down to 5 dB and whispers among
the paralinguistic data. VAD models miss quiet speech, so the gate reads an automatically
gain-controlled *copy* of the stream: each frame is scaled towards a target level by a running peak
of the frame level (instant attack, slow release, at most `max_gain_db`). Only the gate sees that
copy; every feature downstream reads the raw audio.

    silero   Silero VAD (ONNX, `silero-vad` package), stateful over 512-sample chunks (32 ms). 1280
             samples per frame are 2.5 chunks: a frame's probability is the mean of the chunks that
             end inside it (two or three), so 160 ms always hold exactly five chunks.
    energy   the AGC'd frame level against a fixed threshold (a deterministic stand-in for tests)
    hybrid   Silero, or the frame's level `margin_db` above the noise floor: Silero rarely fires on
             whispers (no voicing), which an energy gate still hears over a stationary noise floor.
             The floor is the 10th percentile of the last `floor_seconds` of 10 ms levels (minimum
             statistics: speech always has quieter blocks between syllables), and a frame must also
             be above `absolute_db` dBFS, so breaths and reverberation tails after digital silence do
             not count as speech.
    none     every frame is speech (p = 1): the buffer becomes a blind wall-clock window, the
             ablation of the gate

Rows are independent (Silero's state is per row and its ONNX graph is batch-invariant; the floor is
per row), so a batch streamed in lockstep gets exactly the probabilities each row would get alone.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np

RATE = 16_000
FRAME = 1280  # samples per 80 ms frame
CHUNK, CONTEXT = 512, 64  # Silero's chunk and its left context, at 16 kHz
BLOCK = 160  # 10 ms
KINDS = ("silero", "energy", "hybrid", "none")


@dataclass
class VADState:
    peak: np.ndarray  # [B] running peak of the frame RMS (AGC)
    pending: np.ndarray  # [B, n < CHUNK] AGC'd samples not yet in a chunk
    rnn: np.ndarray  # [2, B, 128] Silero's recurrent state
    context: np.ndarray  # [B, CONTEXT] the samples before the next chunk
    levels: np.ndarray  # [B, blocks] the recent 10 ms levels in dBFS (NaN: none yet), a ring
    filled: int = 0  # blocks written to the ring so far


@functools.cache
def _silero_session():
    import importlib.resources

    import onnxruntime

    opts = onnxruntime.SessionOptions()
    opts.inter_op_num_threads = opts.intra_op_num_threads = 1
    path = importlib.resources.files("silero_vad") / "data" / "silero_vad.onnx"
    return onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"], sess_options=opts)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


class VAD:
    """`VAD(kind)(frames[B, 1280], state) -> [B]` speech probabilities (float32), one frame at a time."""

    def __init__(
        self,
        kind: str = "silero",
        target_db: float = -20.0,  # AGC target: frame RMS in dBFS
        max_gain_db: float = 30.0,
        release_db_per_s: float = 6.0,  # how fast the AGC's peak falls back after loud speech
        energy_threshold_db: float = -35.0,  # (`energy`) AGC'd frame level of p = 0.5
        margin_db: float = 6.0,  # (`hybrid`) level above the noise floor of p = 0.5
        floor_seconds: float = 3.0,  # (`hybrid`) history of the noise floor
        absolute_db: float = -65.0,  # (`hybrid`) raw frame level below which nothing is speech
    ) -> None:
        if kind not in KINDS:
            raise ValueError(f"unknown VAD {kind!r} ({', '.join(KINDS)})")
        self.kind = kind
        self.target = 10 ** (target_db / 20)
        self.max_gain = 10 ** (max_gain_db / 20)
        self.release = 10 ** (-release_db_per_s * FRAME / RATE / 20)
        self.energy_threshold_db = energy_threshold_db
        self.margin_db, self.absolute_db = margin_db, absolute_db
        self.blocks = int(floor_seconds * RATE / BLOCK)
        if kind in ("silero", "hybrid"):
            _silero_session()  # (load it now, not in the middle of a conversation)

    def init_state(self, batch_size: int) -> VADState:
        return VADState(
            peak=np.zeros(batch_size),
            pending=np.zeros((batch_size, 0), np.float32),
            rnn=np.zeros((2, batch_size, 128), np.float32),
            context=np.zeros((batch_size, CONTEXT), np.float32),
            levels=np.full((batch_size, self.blocks), np.nan),
        )

    def agc(self, frames: np.ndarray, state: VADState) -> np.ndarray:
        """The gain-controlled copy of `frames[B, 1280]` (advances the AGC)."""
        rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=-1))
        state.peak = np.maximum(rms, state.peak * self.release)
        gain = np.minimum(self.target / np.maximum(state.peak, 1e-9), self.max_gain)
        return (frames * gain[:, None]).astype(np.float32)

    def __call__(self, frames: np.ndarray, state: VADState) -> np.ndarray:
        frames = np.asarray(frames, np.float32)
        if self.kind == "none":
            return np.ones(len(frames), np.float32)
        x = self.agc(frames, state)
        if self.kind == "energy":
            level = 10 * np.log10(np.mean(np.square(x, dtype=np.float64), axis=-1) + 1e-12)
            return _sigmoid((level - self.energy_threshold_db) / 3).astype(np.float32)
        p = self._silero(x, state)
        if self.kind == "hybrid":
            p = np.maximum(p, self._above_floor(frames, state))
        return p.astype(np.float32)

    def _silero(self, x: np.ndarray, state: VADState) -> np.ndarray:
        x = np.concatenate((state.pending, x), axis=1)
        n = x.shape[1] // CHUNK
        session, probs = _silero_session(), []
        for c in range(n):
            chunk = np.concatenate((state.context, x[:, c * CHUNK : (c + 1) * CHUNK]), axis=1)
            p, state.rnn = session.run(None, {"input": chunk, "state": state.rnn, "sr": np.array(RATE, np.int64)})
            state.context = chunk[:, -CONTEXT:]
            probs.append(p[:, 0])
        state.pending = x[:, n * CHUNK :]
        return np.mean(probs, axis=0)

    def _above_floor(self, frames: np.ndarray, state: VADState) -> np.ndarray:
        """How surely the raw `frames` stand out of the recent noise floor (advances the floor)."""
        blocks = 10 * np.log10(np.mean(np.square(frames.reshape(len(frames), -1, BLOCK), dtype=np.float64), -1) + 1e-12)
        k = blocks.shape[1]
        slots = (state.filled + np.arange(k)) % self.blocks
        state.levels[:, slots] = blocks
        state.filled += k
        floor = np.nanpercentile(state.levels, 10, axis=1)
        level = 10 * np.log10(np.mean(np.square(frames, dtype=np.float64), -1) + 1e-12)
        return _sigmoid((level - np.maximum(floor + self.margin_db, self.absolute_db)) / 2)
