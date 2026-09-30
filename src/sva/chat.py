"""End-to-end full-duplex conversation: 24 kHz PCM in, 24 kHz PCM + text out, 80 ms at a time.

    lm = load_lm(device="cuda"); mimi = load_mimi(device="cuda"); tok = load_text_tokenizer()
    chat = DuplexChat(lm, mimi, tok)
    chat.start(voice=personaplex_voices() / "NATF2.pt", role="You are a wise and friendly teacher.")
    for frame in microphone_frames():          # float32 [1, 1920]
        pcm, text = chat.feed(frame)           # pcm: [1, 1920] agent audio (None during warm-up)

or offline: `agent_wav, words = chat.respond(user_wav)`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .config import FRAME_SIZE, SAMPLE_RATE, TEXT_PAD
from .generate import DuplexGenerator
from .lm import DuplexLM
from .loaders import load_voice_embeddings
from .mimi import Mimi
from .prompts import (
    build_system_prompt,
    normalize_loudness,
    spacer_segment,
    text_segment,
    wrap_system_tags,
)
from .sampling import SamplingConfig


def load_audio(path: str | Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Mono float32 waveform at `sample_rate` (needs the `audio` extra: soundfile + soxr)."""
    import soundfile
    import soxr

    wav, sr = soundfile.read(str(path), dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    return (
        soxr.resample(wav, sr, sample_rate).astype(np.float32)
        if sr != sample_rate
        else wav
    )


def save_audio(
    path: str | Path, wav: np.ndarray | Tensor, sample_rate: int = SAMPLE_RATE
) -> None:
    import soundfile

    wav = wav.detach().float().cpu().numpy() if isinstance(wav, Tensor) else wav
    soundfile.write(str(path), np.asarray(wav).reshape(-1), sample_rate)


class DuplexChat:
    def __init__(
        self,
        lm: DuplexLM,
        mimi: Mimi,
        tokenizer,
        sampling: SamplingConfig = SamplingConfig(),
        batch_size: int = 1,
        cuda_graph: bool | None = None,
    ) -> None:
        self.lm, self.mimi, self.tokenizer = lm, mimi, tokenizer
        self.generator = DuplexGenerator(lm, batch_size, sampling, cuda_graph)
        self.batch_size = batch_size
        self.device = self.generator.device

    # -------------------------------------------------------------------------------- prompt
    @torch.no_grad()
    def encode_voice(self, wav: np.ndarray) -> Tensor:
        """Mimi codes `[8, V]` of a 24 kHz mono voice sample, loudness-normalised to -24 LUFS."""
        wav = normalize_loudness(wav.astype(np.float64), SAMPLE_RATE).astype(np.float32)
        x = torch.from_numpy(wav).to(self.device).view(1, 1, -1)
        return self.mimi.encode(x)[0]

    @torch.no_grad()
    def start(
        self,
        voice: str | Path | np.ndarray | Tensor | None = None,
        role: str | None = None,
    ) -> None:
        """Reset and prefill the hybrid system prompt.

        `voice`: a PersonaPlex preset (`*.pt`), an audio file, a 24 kHz waveform, or `[8, V]` codes.
        `role`: the text prompt (wrapped in `<system>` tags automatically).
        """
        gen = self.generator
        gen.reset()
        self.mimi.stop_streaming()
        text_tokens = self.tokenizer.encode(wrap_system_tags(role)) if role else None
        if isinstance(voice, (str, Path)) and str(voice).endswith(".pt"):
            emb, row_in, row_tgt, forced = load_voice_embeddings(voice, self.lm.cfg)
            gen.prefill_embeddings(emb, row_in, row_tgt, forced)
            rest = [spacer_segment()] + (
                [text_segment(text_tokens), spacer_segment()] if text_tokens else []
            )
            gen.prefill(torch.cat(rest, dim=1))
        else:
            if isinstance(voice, (str, Path)):
                voice = load_audio(voice)
            if isinstance(voice, np.ndarray):
                voice = self.encode_voice(voice)
            gen.prefill(build_system_prompt(voice, text_tokens))
        self.mimi.start_streaming(self.batch_size)

    # ------------------------------------------------------------------------------ streaming
    @torch.no_grad()
    def feed(self, pcm: Tensor | np.ndarray) -> tuple[Tensor | None, list[str] | None]:
        """One 80 ms frame of user audio `[B, 1920]` -> (agent audio `[B, 1920]`, text pieces)."""
        pcm = torch.as_tensor(pcm, dtype=torch.float32, device=self.device).view(
            self.batch_size, 1, FRAME_SIZE
        )
        user_codes = self.mimi.encode(pcm)[:, :, 0]
        out = self.generator.step(user_codes)
        if out is None:
            return None, None
        wav = self.mimi.decode(out.audio[:, :, None])[:, 0]
        return wav, [self.piece(t) for t in out.text.tolist()]

    def piece(self, token: int) -> str:
        """Printable text of a text token ('' for PAD / EPAD / BOS / EOS)."""
        if token <= TEXT_PAD:
            return ""
        return self.tokenizer.id_to_piece(token).replace("\u2581", " ")

    @torch.no_grad()
    def respond(self, user_wav: np.ndarray | str | Path) -> tuple[np.ndarray, str]:
        """Offline: stream a whole user recording through the model (after `start`). Returns the
        agent waveform aligned with the input (same length) and the agent's text."""
        if isinstance(user_wav, (str, Path)):
            user_wav = load_audio(user_wav)
        n = len(user_wav)
        frames = (
            -(-n // FRAME_SIZE) + self.generator.M
        )  # extra frames flush the acoustic delay
        padded = np.zeros(frames * FRAME_SIZE, dtype=np.float32)
        padded[:n] = user_wav
        audio, text = [], []
        for f in range(frames):
            wav, pieces = self.feed(padded[f * FRAME_SIZE : (f + 1) * FRAME_SIZE][None])
            if wav is not None:
                audio.append(wav[0].cpu().numpy())
                text.append(pieces[0])
        return np.concatenate(audio)[:n], "".join(text).strip()
