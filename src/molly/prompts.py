"""PersonaPlex hybrid system prompt, as aligned `[17, P]` frames.

    voice prompt   text = PAD      agent = voice sample codes   user = 440 Hz sine
    silence x6     text = PAD      agent = silence              user = sine
    text prompt    text = tokens   agent = silence              user = sine   (one token per frame)
    silence x6     (same as above)

The same builder is used to prefix training dialogues (with the loss masked on the prompt) and
to prefill the model at inference, so both see exactly the same layout.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor

from .config import FRAME_RATE, SAMPLE_RATE, TEXT_PAD

# Mimi codes (8 codebooks) of one frame of digital silence / of a 440 Hz sine, from PersonaPlex.
SILENCE_TOKENS = (948, 243, 1178, 546, 1736, 1030, 1978, 2008)
SINE_TOKENS = (430, 1268, 381, 1611, 1095, 1495, 56, 472)
SPACER_FRAMES = int(0.5 * FRAME_RATE)  # 6
DEFAULT_ROLE = "You are a wise and friendly teacher. Answer questions or provide advice in a clear and engaging way."


def wrap_system_tags(text: str) -> str:
    text = text.strip()
    if text.startswith("<system>") and text.endswith("<system>"):
        return text
    return f"<system> {text} <system>"


def _segment(text: Tensor, agent: Tensor, user: Tensor) -> Tensor:
    return torch.cat((text[None], agent, user), dim=0)


def _const(tokens: Sequence[int], n: int) -> Tensor:
    return torch.tensor(tokens, dtype=torch.long)[:, None].expand(-1, n)


def voice_segment(voice_codes: Tensor) -> Tensor:
    """`voice_codes[8, V]`: Mimi codes of the (loudness-normalised) voice sample."""
    v = voice_codes.shape[-1]
    return _segment(torch.full((v,), TEXT_PAD), voice_codes.long().cpu(), _const(SINE_TOKENS, v))


def text_segment(text_tokens: Sequence[int]) -> Tensor:
    """`text_tokens`: SentencePiece ids of `wrap_system_tags(role_text)`, one per frame."""
    n = len(text_tokens)
    return _segment(
        torch.tensor(list(text_tokens), dtype=torch.long),
        _const(SILENCE_TOKENS, n),
        _const(SINE_TOKENS, n),
    )


def spacer_segment(n: int = SPACER_FRAMES) -> Tensor:
    return _segment(torch.full((n,), TEXT_PAD), _const(SILENCE_TOKENS, n), _const(SINE_TOKENS, n))


def build_system_prompt(
    voice_codes: Tensor | None = None,
    text_tokens: Sequence[int] | None = None,
    spacer_frames: int = SPACER_FRAMES,
) -> Tensor:
    """Aligned hybrid prompt `[1 + 16, P]` (long, CPU): voice, spacer, text, spacer.

    Omitted parts are skipped together with the spacer that follows them.
    """
    parts: list[Tensor] = []
    if voice_codes is not None:
        parts += [voice_segment(voice_codes), spacer_segment(spacer_frames)]
    if text_tokens:
        parts += [text_segment(text_tokens), spacer_segment(spacer_frames)]
    if not parts:
        return torch.empty(1 + len(SILENCE_TOKENS) + len(SINE_TOKENS), 0, dtype=torch.long)
    return torch.cat(parts, dim=1)


def normalize_loudness(wav: np.ndarray, sample_rate: int, target_lufs: float = -24.0) -> np.ndarray:
    """Scale a mono waveform to the given ITU-R BS.1770 loudness (PersonaPlex uses -24 LUFS). Peaks
    may end up above 0 dBFS: they are left to the caller."""
    import pyloudnorm  # optional dependency: `pip install molly[audio]`

    meter = pyloudnorm.Meter(sample_rate)
    minimum = int(meter.block_size * sample_rate) + 1
    measured = wav.astype(np.float64, copy=False)
    if len(measured) < minimum:
        measured = np.pad(measured, (0, minimum - len(measured)))
    with np.errstate(divide="ignore", invalid="ignore"):
        current = meter.integrated_loudness(measured)
    gain = 10 ** ((target_lufs - current) / 20) if np.isfinite(current) else 1.0
    return wav * gain


@torch.no_grad()
def encode_voice(mimi, wav: np.ndarray) -> Tensor:
    """Mimi codes `[8, V]` (CPU) of a 24 kHz mono voice sample, loudness-normalised to -24 LUFS."""
    wav = normalize_loudness(wav.astype(np.float64), SAMPLE_RATE).astype(np.float32)
    x = torch.from_numpy(wav).to(mimi.device).view(1, 1, -1)
    return mimi.encode(x)[0].cpu()  # voice samples are short: a single offline pass
