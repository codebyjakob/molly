"""The ear: a listener outside the LM that hears the user and notes what their voice is like.

The LM hears the user through 8 Mimi codebooks at 12.5 Hz. They keep too little of a voice to tell
its age or accent (a probe of the codec's latents finds gender and pace, little else), and no
amount of simulated conversation would teach a 7B model to listen for more. So perception is a
specialist's job, done on the audio itself:

    user audio -> chunks of speech (energy VAD) -> frozen WavLM -> small heads: log-probabilities of
                  every attribute's classes per chunk, averaged over the chunks heard so far
               -> pitch (Praat F0, as the labels measure it) and loudness (ITU-R BS.1770)

Together they are the user's voice profile, with a probability for every value. `Listener` keeps
one per conversation of a batch, frame by frame, and words it as a note for the LM
(`molly.notes`, `speaker.text.caption`): first when it has heard a second and a half of speech,
again whenever more speech changes the wording. A class enters the note only if the ear is sure
enough of it (`EarConfig.thresholds`, set per class on speakers it has not heard), so the model
says "I can't tell" where the ear cannot, rather than guess. On a scale, it may note two
neighbouring classes as one instead ("between 26 and 45"). `OracleListener` writes the true
profile at the same moments, to tell what the LM does with a note from what the ear gets wrong.

The heads are trained on every labelled clip (`train_ear`, `molly speaker ear`), heard the way the
listener hears a user: at a random level, with the noise and reverberation of the simulated
channel, cut by the same VAD. Their accuracy on unseen speakers bounds what the model can know
about a voice; `ear.json` reports it, per attribute.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from .config import FRAME_SIZE, SAMPLE_RATE

RATE = 16_000  # what the encoder and the measures hear
BACKBONE = "microsoft/wavlm-base-plus"
FIRST = 20  # frames of speech before a listener's first chunk (1.6 s): a first impression, refined later
MEASURED_SPAN = 30  # seconds: pitch and loudness are measured on the newest speech, not all of it


@dataclass(frozen=True)
class EarConfig:
    attributes: dict[str, list[str]]  # what the heads classify: attribute -> classes
    backbone: str = BACKBONE
    layers: int = 13  # hidden states of the backbone (mixed with learned weights)
    dim: int = 768
    hidden: int = 512
    chunk: int = 32  # frames of speech per encoder pass (2.56 s)
    min_chunk: int = 12  # the least a pause may end a chunk with
    temperature: dict[str, float] = field(default_factory=dict)  # of the averaged log-probabilities
    # Least probability at which a class is worth a note, per attribute and class (default: any).
    thresholds: dict[str, dict[str, float]] = field(default_factory=dict)
    # ... and for a scale's two likeliest neighbours together, noted as one wider class (default: never)
    range_thresholds: dict[str, float] = field(default_factory=dict)
    pitch_hz: dict[str, list[float]] = field(default_factory=dict)  # gender -> low | medium | high edges
    loudness_edges: tuple[float, float] = (-31.0, -23.0)  # LUFS: quiet | normal | loud
    loudness_offset: float = 0.0  # what the measured loudness of the speech frames overshoots by


# ------------------------------------------------------------------------------------- hearing
class Chunker:
    """Cuts the speech out of one user channel, 80 ms frame by frame (24 kHz): a frame counts as
    speech when it is `margin` dB above the noise floor (the 20th percentile of the last 8 s),
    and the speech frames are handed out in chunks of `size`, or of what there is (at least
    `least`) when the user pauses. A few loud frames with nothing after them are dropped."""

    def __init__(
        self,
        size: int = 32,
        least: int = 12,
        first: int | None = None,
        margin: float = 6.0,
        pause: int = 5,
        stale: int = 25,
    ) -> None:
        """`first`: the size of the first chunk alone (a listener wants a first impression early)."""
        self.size, self.least, self.margin, self.pause, self.stale = first or size, least, margin, pause, stale
        self.later = size
        self.levels: deque[float] = deque(maxlen=100)
        self.frames: list[np.ndarray] = []
        self.quiet = 0

    def push(self, frame: np.ndarray) -> np.ndarray | None:
        """Hear one frame; returns a chunk of speech (24 kHz) when one is complete."""
        level = 10 * np.log10(float(np.mean(frame.astype(np.float64) ** 2)) + 1e-10)
        self.levels.append(level)
        if level > max(np.percentile(self.levels, 20) + self.margin, -60.0):
            self.frames.append(frame.copy())
            self.quiet = 0
        else:
            self.quiet += 1
        if len(self.frames) >= self.size or (self.quiet == self.pause and len(self.frames) >= self.least):
            chunk, self.frames, self.size = np.concatenate(self.frames), [], self.later
            return chunk
        if self.quiet >= self.stale:
            self.frames = []
        return None


def to_rate(chunk: np.ndarray) -> np.ndarray:
    import soxr

    return soxr.resample(chunk.astype(np.float32), SAMPLE_RATE, RATE)


def loudness(speech: np.ndarray, rate: int = SAMPLE_RATE) -> float | None:
    """Integrated loudness (LUFS) of concatenated speech frames; None if too short to measure."""
    import pyloudnorm

    if len(speech) < 0.5 * rate:
        return None
    value = pyloudnorm.Meter(rate).integrated_loudness(speech.astype(np.float64))
    return float(value) if np.isfinite(value) else None


class Heads(nn.Module):
    """Chunk features `[N, layers, dim]` -> the log-probabilities of every attribute's classes,
    concatenated `[N, S]`: a learned mix of the backbone's layers, one hidden layer, one linear
    classifier per attribute."""

    def __init__(self, cfg: EarConfig, dropout: float = 0.3) -> None:
        super().__init__()
        self.sizes = [len(v) for v in cfg.attributes.values()]
        self.mix = nn.Parameter(torch.zeros(cfg.layers))
        self.norm = nn.LayerNorm(cfg.dim)
        self.trunk = nn.Sequential(nn.Dropout(dropout), nn.Linear(cfg.dim, cfg.hidden), nn.GELU(), nn.Dropout(dropout))
        self.out = nn.Linear(cfg.hidden, sum(self.sizes))
        self.register_buffer("seen", torch.ones(sum(self.sizes), dtype=torch.bool))  # classes training had

    def forward(self, features: Tensor) -> list[Tensor]:
        """Logits per attribute; a class the training data lacked is ruled out."""
        x = (features.float() * self.mix.softmax(0)[:, None]).sum(-2)
        logits = self.out(self.trunk(self.norm(x))).masked_fill(~self.seen, -1e9)
        return list(logits.split(self.sizes, dim=-1))


class Ear:
    """The frozen encoder and the trained heads: chunks of speech in, attribute log-probabilities
    out, and the profile they add up to."""

    def __init__(self, cfg: EarConfig, heads: Heads | None = None, device: str | torch.device = "cuda") -> None:
        from transformers import WavLMModel

        self.cfg, self.device = cfg, torch.device(device)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.encoder = WavLMModel.from_pretrained(cfg.backbone, dtype=dtype).to(self.device).eval()
        self.heads = (heads or Heads(cfg)).to(self.device).eval()
        self.blocks = dict(zip(cfg.attributes, np.cumsum([0, *self.heads.sizes[:-1]]).tolist(), strict=True))

    # -- files --------------------------------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cuda") -> Ear:
        """The ear saved in directory `path` by `train_ear` (`ear.json`, `ear.safetensors`)."""
        from safetensors.torch import load_file

        saved = json.loads((Path(path) / "ear.json").read_text())["config"]
        cfg = EarConfig(**{**saved, "loudness_edges": tuple(saved["loudness_edges"])})
        heads = Heads(cfg)
        heads.load_state_dict(load_file(str(Path(path) / "ear.safetensors")))
        return cls(cfg, heads, device)

    def save(self, path: str | Path, report: dict | None = None) -> None:
        from safetensors.torch import save_file

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        save_file(self.heads.state_dict(), str(path / "ear.safetensors"))
        (path / "ear.json").write_text(json.dumps({"config": asdict(self.cfg), "report": report or {}}, indent=1))

    # -- chunks -------------------------------------------------------------------------------
    @torch.no_grad()
    def features(self, chunks: list[np.ndarray], batch: int = 32) -> Tensor:
        """Mean hidden state of every backbone layer per chunk of 16 kHz speech: `[N, layers, dim]`
        (float16, CPU). Chunks are normalized, so their level does not matter, and batched only
        with others of their own length, so no padding gets into the encoder."""
        out = torch.zeros(len(chunks), self.cfg.layers, self.cfg.dim, dtype=torch.float16)
        by_length: dict[int, list[int]] = {}
        for i, c in enumerate(chunks):
            by_length.setdefault(len(c), []).append(i)
        for ids in by_length.values():
            for s in range(0, len(ids), batch):
                idx = ids[s : s + batch]
                x = torch.from_numpy(np.stack([chunks[i] for i in idx])).to(self.device).float()
                x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-7)
                hidden = self.encoder(x.to(self.encoder.dtype), output_hidden_states=True).hidden_states
                out[idx] = torch.stack([h.float().mean(1) for h in hidden], 1).to(torch.float16).cpu()
        return out

    @torch.no_grad()
    def log_probs(self, features: Tensor) -> Tensor:
        """`[N, S]`: per chunk, every attribute's class log-probabilities, block after block."""
        logits = self.heads(features.to(self.device))
        return torch.cat([x.log_softmax(-1) for x in logits], dim=-1).cpu()

    # -- profiles -----------------------------------------------------------------------------
    def posteriors(self, log_probs: Tensor) -> dict[str, Tensor]:
        """The class probabilities of every attribute, from the log-probabilities of the chunks
        heard so far (`[N, S]`): their mean, sharpened or flattened by the attribute's temperature."""
        mean, out = log_probs.float().mean(0), {}
        for attribute, classes in self.cfg.attributes.items():
            start = self.blocks[attribute]
            block = mean[start : start + len(classes)] / self.cfg.temperature.get(attribute, 1.0)
            out[attribute] = block.softmax(-1)
        return out

    @torch.no_grad()
    def warm_up(self) -> None:
        """Run every part once, so the first chunk a live user is heard on costs what the others do
        (the encoder's first call and the loudness meter's are an order of magnitude slower)."""
        noise = np.random.default_rng(0).standard_normal(SAMPLE_RATE * 2).astype(np.float32) * 0.05
        for frames in (FIRST, self.cfg.chunk):
            self.log_probs(self.features([to_rate(noise[: frames * FRAME_SIZE])]))
        self.measured(noise, None)

    def measured(self, speech: np.ndarray, gender: str | None) -> dict[str, str]:
        """`pitch` and `loudness` of the speech heard so far (24 kHz, pauses cut out), measured
        as the labels are: median F0 against the tertiles of `gender`, BS.1770 loudness."""
        from .speaker.profiles import ATTRIBUTES, voicing

        out = {}
        level = loudness(speech)
        if level is not None:
            edges = np.asarray(self.cfg.loudness_edges)
            out["loudness"] = ATTRIBUTES["loudness"][int(np.searchsorted(edges, level - self.cfg.loudness_offset))]
        edges = self.cfg.pitch_hz.get(gender or "") or self.cfg.pitch_hz.get("")
        f0 = voicing(to_rate(speech), RATE)[0] if edges and len(speech) >= SAMPLE_RATE else None
        if f0 is not None:
            out["pitch"] = ATTRIBUTES["pitch"][int(np.searchsorted(edges, f0))]
        return out

    def profile(self, log_probs: Tensor, speech: np.ndarray, sure: bool = True) -> dict[str, str]:
        """The user's voice profile: the likeliest class of every classified attribute the ear
        is sure enough of (of all of them unless `sure`), or on a scale the two likeliest
        neighbours as one wider class if it is sure enough of those; and the measured ones."""
        from .speaker.profiles import RANGED, join

        profile, posteriors = {}, self.posteriors(log_probs)
        for attribute, p in posteriors.items():
            classes, top = self.cfg.attributes[attribute], int(p.argmax())
            if not sure or p[top] >= self.cfg.thresholds.get(attribute, {}).get(classes[top], 0.0):
                profile[attribute] = classes[top]
            elif attribute in RANGED and attribute in self.cfg.range_thresholds:
                near = max((i for i in (top - 1, top + 1) if 0 <= i < len(classes)), key=lambda i: float(p[i]))
                wide = join(attribute, classes[min(top, near)], classes[max(top, near)])
                if wide and p[top] + p[near] >= self.cfg.range_thresholds[attribute]:
                    profile[attribute] = wide
        return {**profile, **self.measured(speech, profile.get("gender"))}


# ----------------------------------------------------------------------------------- listening
class Listener:
    """Hears the user channels of a batch of conversations (`hear`, once per frame) and says
    which rows have a new note for the model (`notes`): the row's profile as far as the ear can
    tell it by then, in words, as text token ids. `profiles[row]` is the profile last noted."""

    def __init__(self, ear: Ear | None, tokenizer, min_heard: float = 1.5, sure: bool = True, limit: int = 120) -> None:
        self.ear, self.tokenizer, self.sure, self.limit = ear, tokenizer, sure, limit
        self.min_heard = round(min_heard * SAMPLE_RATE)
        self.reset([])

    def reset(self, context: list) -> None:
        """Start listening to `len(context)` new conversations (`context`: unused by the ear)."""
        n = len(context)
        self.context = list(context)
        size = (self.ear.cfg.chunk, self.ear.cfg.min_chunk) if self.ear else (32, 12)
        if self.ear is not None and not getattr(self.ear, "warm", False):
            self.ear.warm_up()
            self.ear.warm = True
        self.chunkers = [Chunker(*size, first=FIRST) for _ in range(n)]
        self.speech: list[list[np.ndarray]] = [[] for _ in range(n)]
        self.heard = [0] * n  # samples of speech
        self.log_probs: list[list[Tensor]] = [[] for _ in range(n)]
        self.profiles: list[dict[str, str]] = [{} for _ in range(n)]
        self.noted: list[str | None] = [None] * n
        self.pending: dict[int, list[int]] = {}

    def hear(self, frames: np.ndarray) -> None:
        """One 80 ms frame per row, `[B, 1920]` at 24 kHz (rows beyond the conversations: ignored)."""
        for row, chunker in enumerate(self.chunkers):
            chunk = chunker.push(np.asarray(frames[row], dtype=np.float32).reshape(-1)[:FRAME_SIZE])
            if chunk is not None:
                self.speech[row].append(chunk)
                self.heard[row] += len(chunk)
                self._update(row, chunk)

    def _update(self, row: int, chunk: np.ndarray) -> None:
        self.log_probs[row].append(self.ear.log_probs(self.ear.features([to_rate(chunk)]))[0])
        if self.heard[row] >= self.min_heard:
            speech = np.concatenate(self.speech[row])[-MEASURED_SPAN * SAMPLE_RATE :]
            self._note(row, self.ear.profile(torch.stack(self.log_probs[row]), speech, self.sure))

    def _note(self, row: int, profile: dict[str, str]) -> None:
        from .speaker.text import note

        text, tokens = note(profile, self.tokenizer, self.limit)
        if text != self.noted[row]:
            self.noted[row], self.profiles[row], self.pending[row] = text, profile, tokens

    def notes(self) -> dict[int, list[int]]:
        """The rows whose note changed since the last call, with the note's tokens."""
        pending, self.pending = self.pending, {}
        return pending


class OracleListener(Listener):
    """Writes each conversation's true profile (`context[row]`: a `{attribute: value}` dict) at
    the moment a listener would first have something to say: an ear that is never wrong."""

    def __init__(self, tokenizer, min_heard: float = 1.5, limit: int = 120) -> None:
        super().__init__(None, tokenizer, min_heard, limit=limit)

    def _update(self, row: int, chunk: np.ndarray) -> None:
        if self.heard[row] >= self.min_heard and self.noted[row] is None:
            self._note(row, dict(self.context[row] or {}))
