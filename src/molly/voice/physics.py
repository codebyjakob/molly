"""Exact physical descriptors of the user's speech: what neural front ends normalize away or estimate
noisily (level, SNR, F0 in Hz, voice quality, rhythm).

Two stages, both deterministic and causal:

* `frame_descriptors`: 17 numbers per 80 ms frame of raw 16 kHz audio, computed once when the frame
  enters the front end's buffer (vectorized over any leading axes):

      kpow        K-weighted mean square (ITU-R BS.1770's filter, applied as a frequency weighting)
      rms_db x8   level of each 10 ms block, dBFS (also the amplitude envelope at 100 Hz)
      f0 x3       YIN F0 (Hz) of three 40 ms windows (hop 20 ms), 60-600 Hz
      aper x3     their YIN aperiodicity (cumulative-mean-normalized difference at the period)
      centroid    spectral centroid (Hz)
      tilt        spectral slope, dB per octave between 100 Hz and 5 kHz

* `window_stats`: the 16 statistics `u_phys` of a window of active frames (`PHYS` names them):

      level & SNR (5)   active-speech loudness (LUFS: the K-weighted level of the speech frames, gated
                        by the VAD instead of BS.1770's 400 ms blocks), mean / p90 / p90-p10 range of
                        the 10 ms levels, SNR against the noise floor of the gate's silent frames
      pitch (5)         median, IQR, p10, p90 of F0 (semitones re 100 Hz) over voiced windows (values
                        over 8 semitones from the median folded back by an octave: YIN's octave
                        errors), and the voiced share of the windows
      voice quality (3) harmonics-to-noise ratio from the YIN aperiodicity (breathy, whispered, raspy
                        voices score low), spectral centroid (kHz), spectral tilt
      rhythm (3)        envelope modulation rate (power-weighted mean frequency, 2-10 Hz: syllable
                        rate), pause share (silences between the window's active frames, each capped
                        at 1 s), and how often the user's Mimi semantic code changes between frames
"""

from __future__ import annotations

import functools

import numpy as np

from .vad import FRAME, RATE

PHYS = (
    "lufs", "rms_db", "rms_p90_db", "range_db", "snr_db",
    "f0_median_st", "f0_iqr_st", "f0_p10_st", "f0_p90_st", "voicing",
    "hnr_db", "centroid_khz", "tilt_db_octave",
    "modulation_hz", "pause_ratio", "code_rate",
)  # fmt: skip
PHYS_DIM = len(PHYS)
BLOCKS = 8  # 10 ms level blocks per frame
YIN_WINDOW, YIN_HOP, YIN_WINDOWS = 640, 320, 3
TAU_MIN, TAU_MAX = RATE // 600, RATE // 60 + 1  # F0 600 .. 60 Hz
YIN_DIP = 0.15  # YIN's absolute threshold: the first dip below it is the period
VOICED = 0.3  # aperiodicity of a voiced window
MAX_PAUSE = 12  # frames: a longer silence counts as 1 s of pause (it is a turn boundary)
OCTAVE_FOLD = 8  # semitones from the median beyond which a window's F0 is taken for an octave error


@functools.cache
def _k_weights(n: int = FRAME) -> np.ndarray:
    """Per-bin weights `[n // 2 + 1]` with `sum(|rfft(x)|^2 * w)` = the mean square of `x` after
    BS.1770's K filter (pyloudnorm's design at 16 kHz), by Parseval."""
    import pyloudnorm

    z = np.exp(-1j * 2 * np.pi * np.arange(n // 2 + 1) / n)
    gain = np.ones(n // 2 + 1)
    for f in pyloudnorm.Meter(RATE)._filters.values():
        h = (f.b[0] + f.b[1] * z + f.b[2] * z**2) / (f.a[0] + f.a[1] * z + f.a[2] * z**2)
        gain = gain * np.abs(h) ** 2
    parseval = np.full(n // 2 + 1, 2.0)
    parseval[0] = parseval[-1] = 1.0
    return gain * parseval / n**2


@functools.cache
def _spectral_axes() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    f = np.fft.rfftfreq(FRAME, 1 / RATE)
    band = (f >= 100) & (f <= 5000)
    octave = np.log2(f[band])
    w = 1 / f[band]  # equal weight per octave (linear bins crowd the high octaves)
    return f, band, octave, w / w.sum()


def _yin(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """F0 (Hz) and aperiodicity of windows `w[..., 640]` (YIN, de Cheveigne & Kawahara 2002)."""
    span = YIN_WINDOW - TAU_MAX  # integration window
    a = np.fft.rfft(w[..., :span], 1024)
    cross = np.fft.irfft(np.conj(a) * np.fft.rfft(w, 1024), 1024)[..., : TAU_MAX + 1]
    cs = np.concatenate((np.zeros((*w.shape[:-1], 1)), np.cumsum(w * w, axis=-1)), axis=-1)
    tau = np.arange(TAU_MAX + 1)
    d = np.maximum(cs[..., span : span + 1] + cs[..., tau + span] - cs[..., tau] - 2 * cross, 0.0)
    running = np.cumsum(d[..., 1:], axis=-1)
    dprime = np.ones_like(d)
    dprime[..., 1:] = d[..., 1:] * tau[1:] / np.maximum(running, 1e-12)
    inner = dprime[..., TAU_MIN : TAU_MAX - 1]
    left, right = dprime[..., TAU_MIN - 1 : TAU_MAX - 2], dprime[..., TAU_MIN + 1 : TAU_MAX]
    dip = (inner < YIN_DIP) & (inner <= left) & (inner <= right)
    best = np.where(dip.any(-1), dip.argmax(-1), inner.argmin(-1)) + TAU_MIN
    y0, y1, y2 = (np.take_along_axis(dprime, (best + k)[..., None], -1)[..., 0] for k in (-1, 0, 1))
    curve = y0 - 2 * y1 + y2
    shift = np.where(np.abs(curve) > 1e-12, 0.5 * (y0 - y2) / np.where(curve == 0, 1, curve), 0.0)
    f0 = RATE / (best + np.clip(shift, -1, 1))
    silent = cs[..., -1] < 1e-10 * YIN_WINDOW  # (digital silence: no period)
    return f0, np.where(silent, 1.0, np.clip(y1, 0, 1))


def frame_descriptors(frames: np.ndarray) -> np.ndarray:
    """`frames[..., 1280]` (16 kHz, raw) -> `[..., 17]` float64 (see the module docstring)."""
    x = np.asarray(frames, np.float64)
    lead = x.shape[:-1]
    kpow = (np.abs(np.fft.rfft(x)) ** 2 * _k_weights()).sum(-1)
    rms_db = 10 * np.log10(np.mean(x.reshape(*lead, BLOCKS, -1) ** 2, -1) + 1e-12)
    f, band, octave, w = _spectral_axes()
    power = np.abs(np.fft.rfft(x * np.hanning(FRAME))) ** 2
    centroid = (power * f).sum(-1) / np.maximum(power.sum(-1), 1e-20)
    level = 10 * np.log10(power[..., band] + 1e-12)
    mean_level = (level * w).sum(-1, keepdims=True)
    tilt = ((level - mean_level) * (octave - (octave * w).sum()) * w).sum(-1) / (
        ((octave - (octave * w).sum()) ** 2 * w).sum()
    )
    starts = range(0, FRAME - YIN_WINDOW + 1, YIN_HOP)
    f0, aper = _yin(np.stack([x[..., s : s + YIN_WINDOW] for s in starts], -2))
    return np.concatenate((kpow[..., None], rms_db, f0, aper, centroid[..., None], tilt[..., None]), -1)


def noise_floor(silent_db: np.ndarray, active_db: np.ndarray) -> float:
    """The noise level (dBFS) under the user's speech: the median 10 ms level of the gate's recent
    silent frames, or (none yet) the 5th percentile of the speech's own 10 ms levels."""
    return float(np.median(silent_db)) if silent_db.size else float(np.percentile(active_db, 5))


def window_stats(desc: np.ndarray, code0: np.ndarray, gaps: np.ndarray, noise_db: float) -> np.ndarray:
    """`u_phys` `[16]` (float32) of the active frames `desc[N, 17]` (N >= 1), their user semantic codes
    `code0[N]` and the silent frames before each (`gaps[N]`; the first is not counted)."""
    n = len(desc)
    blocks = desc[:, 1:9].ravel()
    lufs = -0.691 + 10 * np.log10(desc[:, 0].mean() + 1e-12)
    rms = 10 * np.log10(np.mean(10 ** (blocks / 10)) + 1e-12)
    p10, p90 = np.percentile(blocks, [10, 90])
    snr = np.clip(rms - noise_db, -10, 60)
    f0, aper = desc[:, 9:12].ravel(), desc[:, 12:15].ravel()
    voiced = aper < VOICED
    if voiced.any():
        st = 12 * np.log2(f0[voiced] / 100)
        median = np.median(st)  # (fold YIN's octave errors back towards the median)
        st = np.where(st - median > OCTAVE_FOLD, st - 12, np.where(median - st > OCTAVE_FOLD, st + 12, st))
        q10, q25, q50, q75, q90 = np.percentile(st, [10, 25, 50, 75, 90])
        a = np.clip(aper[voiced], 1e-4, 1 - 1e-4)
        hnr = np.clip(10 * np.log10((1 - a) / a), -10, 40).mean()
    else:
        q10 = q25 = q50 = q75 = q90 = hnr = 0.0
    envelope = 10 ** (desc[:, 1:9].ravel() / 20)
    modulation = 0.0
    if len(envelope) >= 32:
        size = max(512, 1 << (len(envelope) - 1).bit_length())
        spectrum = np.abs(np.fft.rfft((envelope - envelope.mean()) * np.hanning(len(envelope)), size)) ** 2
        freq = np.fft.rfftfreq(size, 0.01)
        band = (freq >= 2) & (freq <= 10)
        modulation = float((spectrum[band] * freq[band]).sum() / max(spectrum[band].sum(), 1e-20))
    pauses = np.minimum(gaps[1:], MAX_PAUSE).sum()
    code_rate = float(np.mean(code0[1:] != code0[:-1])) if n > 1 else 0.0
    return np.array(
        [
            lufs,
            rms,
            p90,
            p90 - p10,
            snr,
            q50,
            q75 - q25,
            q10,
            q90,
            voiced.mean(),
            hnr,
            desc[:, 15].mean() / 1000,
            desc[:, 16].mean(),
            modulation,
            pauses / (pauses + n),
            code_rate,
        ],  # fmt: skip
        np.float32,
    )
