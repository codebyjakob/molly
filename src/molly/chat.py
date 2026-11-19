"""End-to-end full-duplex conversation: 24 kHz PCM in, 24 kHz PCM + text out, 80 ms at a time.

    lm = load_lm(device="cuda", quant=QuantConfig()); mimi = load_mimi(device="cuda")
    chat = DuplexChat(lm, mimi, load_text_tokenizer())
    chat.start(voice=personaplex_voices() / "NATF2.pt", role="You are a wise and friendly teacher.")
    for frame in microphone_frames():          # float32 [1, 1920]
        pcm, text = chat.feed(frame)           # pcm: [1, 1920] agent audio (None during warm-up)

or offline: `agent_wav, text = chat.respond(user_wav)`.

Per frame this is three CUDA-graph replays (Mimi encode, LM step, Mimi decode) and one host
sync to read the tokens.

With a `listener` (`molly.ear`), the model is told what the user's voice is like as soon as the
listener can say: it hears every frame and writes notes (`molly.notes`); `chat.note` is the
latest. `start(note=...)` gives a note from the first frame on, e.g. for a user heard before.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .audio import load_audio
from .checkpoint import load_voice_embeddings
from .config import FRAME_SIZE, TEXT_PAD
from .generate import DuplexGenerator
from .lm import DuplexLM
from .mimi import Mimi
from .notes import NOTE_FRAMES
from .prompts import build_system_prompt, encode_voice, spacer_segment, text_segment, wrap_system_tags
from .sampling import SamplingConfig


def _free_gpu_bytes(lm: DuplexLM, reserve_gb: float) -> float:
    free, _ = torch.cuda.mem_get_info(lm.device)
    free += torch.cuda.memory_reserved(lm.device) - torch.cuda.memory_allocated(lm.device)  # cached, unused
    return free - reserve_gb * 2**30


def _kv_bytes_per_frame(lm: DuplexLM) -> int:
    cfg = lm.cfg.temporal
    return 2 * cfg.num_layers * cfg.dim * lm.dtype.itemsize


def fit_capacity(lm: DuplexLM, batch_size: int = 1, reserve_gb: float = 0.75) -> int:
    """Longest KV cache (in frames, at most the model context) that fits in free GPU memory."""
    context = lm.cfg.temporal.context
    if lm.device.type != "cuda":
        return context
    return max(64, min(context, int(_free_gpu_bytes(lm, reserve_gb) // (batch_size * _kv_bytes_per_frame(lm)))))


def fit_batch(lm: DuplexLM, capacity: int, reserve_gb: float = 1.25, limit: int = 32) -> int:
    """Largest batch (at most `limit`) whose KV caches of `capacity` frames fit in free GPU memory."""
    if lm.device.type != "cuda":
        return limit
    return max(1, min(limit, int(_free_gpu_bytes(lm, reserve_gb) // (capacity * _kv_bytes_per_frame(lm)))))


class DuplexChat:
    def __init__(
        self,
        lm: DuplexLM,
        mimi: Mimi,
        tokenizer,
        sampling: SamplingConfig = SamplingConfig(),
        batch_size: int = 1,
        capacity: int | None = None,
        cuda_graph: bool | None = None,
        listener=None,
        notes: bool | None = None,
    ) -> None:
        """`capacity`: KV-cache frames (default: as much of the context as fits in GPU memory).
        `listener`: writes the model notes about the user (`molly.ear.Listener`). `notes`: set a
        note slot aside (default: if the model was trained with one, or there is a listener)."""
        self.lm, self.mimi, self.tokenizer = lm, mimi, tokenizer
        self.batch_size, self.cuda_graph, self.listener = batch_size, cuda_graph, listener
        capacity = capacity or fit_capacity(lm, batch_size)
        frames = getattr(lm, "note_frames", 0)
        if notes is False:
            frames = 0
        elif not frames and (notes or listener is not None):
            frames = NOTE_FRAMES
        self.generator = DuplexGenerator(lm, batch_size, sampling, capacity, cuda_graph, frames)
        self.device = self.generator.device
        self.note: list[str | None] = [None] * batch_size

    # -------------------------------------------------------------------------------- prompt
    @torch.no_grad()
    def start(
        self,
        voice: str | Path | np.ndarray | Tensor | None = None,
        role: str | None = None,
        note: str | None = None,
    ) -> None:
        """Reset and prefill the hybrid system prompt.

        `voice`: a PersonaPlex preset (`*.pt`), an audio file, a 24 kHz waveform, or `[8, V]` codes.
        `role`: the text prompt (wrapped in `<system>` tags automatically).
        `note`: what is known of the user before they speak, e.g. "The user's voice: ..." (see
        `write_note`).
        """
        gen = self.generator
        gen.reset()
        self.note = [None] * self.batch_size
        if self.listener is not None:
            self.listener.reset([None] * self.batch_size)
        self.mimi.stop_streaming()
        text_tokens = self.tokenizer.encode(wrap_system_tags(role)) if role else None
        if isinstance(voice, (str, Path)) and str(voice).endswith(".pt"):
            emb, row_in, row_tgt, forced = load_voice_embeddings(voice, self.lm.cfg)
            gen.prefill_embeddings(emb, row_in, row_tgt, forced)
            rest = [spacer_segment()] + ([text_segment(text_tokens), spacer_segment()] if text_tokens else [])
            gen.prefill(torch.cat(rest, dim=1))
        else:
            if isinstance(voice, (str, Path)):
                voice = load_audio(voice)
            if isinstance(voice, np.ndarray):
                voice = encode_voice(self.mimi, voice)
            gen.prefill(build_system_prompt(voice, text_tokens))
        if note:  # (its slot follows the prompt)
            self.write_note(note)
        self.mimi.start_streaming(self.batch_size, self.cuda_graph)

    def write_note(self, text: str | None, row: int | None = None) -> None:
        """Tell the model `text` about row `row`'s user (default: every row's), from the next
        frame on, in place of what it was told before; None takes the note away."""
        tokens = self.tokenizer.encode(wrap_system_tags(text)) if text else None
        self.generator.write_note(tokens, row)
        for b in range(self.batch_size) if row is None else (row,):
            self.note[b] = text

    # ------------------------------------------------------------------------------ streaming
    @torch.no_grad()
    def feed(self, pcm: Tensor | np.ndarray) -> tuple[Tensor | None, list[str] | None]:
        """One 80 ms frame of user audio `[B, 1920]` -> (agent audio `[B, 1920]`, text pieces)."""
        heard = None if self.listener is None else torch.as_tensor(pcm, dtype=torch.float32).cpu().numpy()
        pcm = torch.as_tensor(pcm, dtype=torch.float32).to(self.device, non_blocking=True)
        out = self.generator.step(self.mimi.encode_frame(pcm.view(self.batch_size, 1, FRAME_SIZE)))
        if heard is not None:  # a note of the frames up to this one: the next step sees it
            self.listener.hear(heard.reshape(self.batch_size, FRAME_SIZE))
            for row, tokens in self.listener.notes().items():
                self.generator.write_note(tokens, row)
                self.note[row] = self.listener.noted[row]
        if out is None:
            return None, None
        wav = self.mimi.decode_frame(out.audio)[:, 0]
        return wav, [self.piece(t) for t in out.text.tolist()]

    def piece(self, token: int) -> str:
        """Printable text of a text token ('' for PAD / EPAD / BOS / EOS)."""
        if token <= TEXT_PAD:
            return ""
        return self.tokenizer.id_to_piece(token).replace("▁", " ")

    @torch.no_grad()
    def respond(self, user_wav: np.ndarray | str | Path) -> tuple[np.ndarray, str]:
        """Offline: stream a whole user recording through the model (after `start`). Returns the
        agent waveform aligned with the input (same length) and the agent's text."""
        if isinstance(user_wav, (str, Path)):
            user_wav = load_audio(user_wav)
        n = len(user_wav)
        frames = -(-n // FRAME_SIZE) + self.generator.M  # extra frames flush the acoustic delay
        padded = torch.zeros(frames, FRAME_SIZE)
        padded.view(-1)[:n] = torch.from_numpy(user_wav)
        padded = padded.to(self.device)
        audio, text = [], []
        for f in range(frames):
            wav, pieces = self.feed(padded[f : f + 1])
            if wav is not None:
                audio.append(wav[0])
                text.append(pieces[0])
        return torch.cat(audio).cpu().numpy()[:n], "".join(text).strip()
