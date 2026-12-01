"""The simulated user's channel: from a conversation plan to the audio the model hears.

Per turn: the TEARS clip and / or the cloned-voice utterance (16 kHz, so every corpus and the TTS
share one bandwidth and the model cannot tell corpora apart by it), then the plan's acoustics:
optional pitch / tempo perturbation (Praat PSOLA, evaluation only), reverberation (synthetic
exponentially decaying room response, RT60 0.2-0.8 s), the user-channel level (ITU-R BS.1770,
which also sets the `loudness` label) and continuous background noise at a given SNR under the
whole conversation, gaps included. Finally resampled to Mimi's 24 kHz.
"""

from __future__ import annotations

import numpy as np

from ..config import SAMPLE_RATE
from ..prompts import normalize_loudness
from ..simulate import Conversation, Turn
from ..tts import TTSJob
from .corpora import CLIP_RATE, clip_path
from .profiles import ATTRIBUTES, voicing

LOUDNESS_RANGE = (-39.0, -15.0)  # LUFS of the user's speech
LOUDNESS_EDGES = (-31.0, -23.0)  # quiet | normal | loud
NOISE_KINDS = {"white": 0.0, "pink": 0.5, "brown": 1.0}  # spectral slope exponent
CHANNEL_VERSION = 1


def loudness_label(lufs: float) -> str:
    return ATTRIBUTES["loudness"][int(np.searchsorted(LOUDNESS_EDGES, lufs))]


def set_loudness(wav: np.ndarray, lufs: float, rate: int = CLIP_RATE) -> np.ndarray:
    """Scale to `lufs` integrated loudness (ITU-R BS.1770), then clip the rare peaks above 0 dBFS."""
    return np.clip(normalize_loudness(wav, rate, lufs), -1, 1).astype(np.float32)


def room_response(rt60: float, rng: np.random.Generator, rate: int = CLIP_RATE) -> np.ndarray:
    """Direct path plus a noise tail decaying by 60 dB over `rt60` seconds (unit energy)."""
    t = np.arange(int(rt60 * rate)) / rate
    rir = rng.standard_normal(len(t)) * np.exp(-6.9 * t / rt60) * 0.1
    rir[0] = 1.0
    return rir / np.sqrt(np.sum(rir**2))


def convolve(wav: np.ndarray, rir: np.ndarray) -> np.ndarray:
    n = len(wav) + len(rir) - 1
    size = 1 << (n - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(wav, size) * np.fft.rfft(rir, size), size)[: len(wav)]


def colored_noise(n: int, kind: str, rng: np.random.Generator, *, legacy: bool = False) -> np.ndarray:
    spectrum = np.fft.rfft(rng.standard_normal(n))
    spectrum *= np.maximum(np.fft.rfftfreq(n), 1.0 / n) ** -NOISE_KINDS[kind]
    if not legacy:
        spectrum[0] = 0
    x = np.fft.irfft(spectrum, n)
    if not legacy:
        x -= x.mean()
    std = x.std()
    return x / std if std > 0 else x


def perturb(wav: np.ndarray, semitones: float = 0.0, tempo: float = 1.0, rate: int = CLIP_RATE) -> np.ndarray:
    """Pitch shift (formants kept) and / or tempo change with Praat's PSOLA ("Change gender")."""
    import parselmouth
    from parselmouth.praat import call

    f0 = voicing(wav, rate)[0] if semitones else None
    new_median = f0 * 2 ** (semitones / 12) if f0 else 0.0
    sound = parselmouth.Sound(wav.astype(np.float64), rate)
    return call(sound, "Change gender", 50, 700, 1.0, new_median, 1.0, 1.0 / tempo).values[0].astype(np.float32)


def tts_job(plan: dict, say: str, root, transcript: str) -> TTSJob:
    """The TTS request for one utterance of `plan`: continue the plan's own clip."""
    return TTSJob(say, str(clip_path(root, plan["clip"])), transcript or None)


def conversation(
    plan: dict, root, transcript: str, tts: dict[TTSJob, object], tokenizer, *, channel_version: int = CHANNEL_VERSION
) -> Conversation:
    """Simulator input for `plan`: user audio per turn, scripted replies as tokens per word."""
    import soxr

    from ..audio import load_audio

    rng = np.random.default_rng(plan["seed"])
    clip = load_audio(clip_path(root, plan["clip"]), CLIP_RATE)
    rir = room_response(plan["rt60"], rng) if plan.get("rt60") else None
    turns, speech = [], []
    for turn in plan["turns"]:
        parts = [clip] if turn.get("clip") else []
        if turn.get("say"):
            if parts:
                parts.append(np.zeros(int(rng.uniform(0.3, 0.7) * CLIP_RATE), np.float32))
            parts.append(load_audio(tts[tts_job(plan, turn["say"], root, transcript)], CLIP_RATE))
        wav = np.concatenate(parts)
        if plan.get("perturb"):
            wav = perturb(wav, plan["perturb"].get("pitch", 0.0), plan["perturb"].get("tempo", 1.0))
        if rir is not None:
            wav = convolve(wav, rir)
        wav = set_loudness(wav, plan["lufs"])
        speech.append(wav)
        script = [tokenizer.encode(w) for w in turn["reply"].split()] if turn.get("reply") else None
        # The agent hears the clip out (a stranger's monologue it would otherwise chat along to).
        turns.append(Turn(soxr.resample(wav, CLIP_RATE, SAMPLE_RATE), script, listen=bool(turn.get("clip"))))
    background = None
    legacy = channel_version == 0
    if plan.get("noise"):
        level = np.sqrt(np.mean(np.concatenate(speech) ** 2)) / 10 ** (plan["noise"]["snr"] / 20)
        noise = (colored_noise(30 * CLIP_RATE, plan["noise"]["kind"], rng, legacy=legacy) * level).astype(np.float32)
        if legacy:
            background = soxr.resample(noise, CLIP_RATE, SAMPLE_RATE)
        else:
            # SoXR needs samples on either side of the loop seam, just like any other sample.
            pad = CLIP_RATE // 10
            trim = pad * SAMPLE_RATE // CLIP_RATE
            background = soxr.resample(np.pad(noise, pad, mode="wrap"), CLIP_RATE, SAMPLE_RATE)[trim:-trim]
    return Conversation(turns, background, seed=plan["seed"], clip_background=not legacy)
