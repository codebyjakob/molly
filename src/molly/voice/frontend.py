"""The speech-gated voice front end: from the user's raw 16 kHz audio to occasional feature updates.

A wall-clock window flushes the user out while the agent talks: in the speaker-v2 data 44% of the
supervised description tokens came after the user's speech had left a 10 s window. Here only
*active* speech enters the buffer:

* every 80 ms frame goes through the gate (`molly.voice.vad`); a frame whose speech probability
  exceeds `threshold` is appended to the active buffer (`capacity` frames, 12 s, first in first out),
  with its physical descriptors (`molly.voice.physics`), the user's Mimi semantic code and the
  silence before it. Silent frames only feed the noise floor. Nothing else changes in silence, so
  the buffer and everything computed from it stay frozen while the agent replies.
* an update runs after every `stride` new active frames (0.96 s of speech), and when an utterance
  ends (`offset` silent frames, 160 ms) with at least `min_new` new frames since the last update, so
  a short utterance is encoded before the agent's first word.
* an update computes one feature vector of the whole buffer, in branches (`Layout`):

      ssl        the frozen SSL backbone's (`molly.voice.encoders.BACKBONES`) mean and standard
                 deviation of every kept hidden layer over the whole buffer (static traits) and over
                 its last `dynamic` frames (3.5 s, the current delivery)
      phys       `u_phys` of the same two windows
      duration   the buffer's active speech in seconds (how much evidence the update rests on)
      <encoder>  each `identity` encoder's embedding of the whole buffer (ReDimNet2, ECAPA)

Streaming and offline use the same state machine one frame at a time over a batch of rows, so the
cache that training reads (`molly voice embed`) holds exactly the updates a live conversation makes.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict, dataclass, field, fields
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from .encoders import BACKBONES, IDENTITY, UtteranceEncoder, load_backbone
from .physics import PHYS_DIM, frame_descriptors, noise_floor, window_stats
from .vad import FRAME, RATE, VAD

SSL_RATE = 4  # backbone frames per 80 ms frame (50 Hz)


# --------------------------------------------------------------------------------------- config
@dataclass(frozen=True)
class FrontEndConfig:
    backbone: str = "wavlm-base-plus"
    layers: str = "all"  # hidden states kept: "all", "a:b" (range) or "a/b/c" (0 = the CNN features)
    identity: str = "redimnet2+ecapa"  # "+"-joined utterance encoders (`molly.voice.encoders.IDENTITY`)
    vad: str = "hybrid"  # `molly.voice.vad`: hybrid (Silero or above the noise floor), silero, energy, none
    vad_margin: float = 6.0  # (hybrid) dB above the noise floor
    threshold: float = 0.5  # speech probability of an active frame
    capacity: int = 150  # active frames kept (12 s)
    dynamic: int = 44  # trailing active frames of the dynamic window (3.5 s)
    stride: int = 12  # new active frames between periodic updates (0.96 s)
    offset: int = 2  # silent frames that end an utterance (160 ms)
    min_new: int = 3  # new active frames an end-of-utterance update needs

    def __post_init__(self) -> None:
        if self.backbone not in BACKBONES:
            raise ValueError(f"unknown backbone {self.backbone!r} (known: {', '.join(BACKBONES)})")
        if unknown := [e for e in self.encoders if e not in IDENTITY]:
            raise ValueError(f"unknown identity encoders {unknown} (known: {', '.join(IDENTITY)})")
        if min(self.capacity, self.dynamic, self.stride, self.offset, self.min_new) < 1:
            raise ValueError("front-end window sizes and update triggers must be positive")
        if not self.min_new <= self.stride <= self.capacity:
            raise ValueError("the front end needs min_new <= stride <= capacity")
        _ = self.kept_layers  # (validates `layers`)

    @property
    def kept_layers(self) -> tuple[int, ...]:
        total = BACKBONES[self.backbone][2] + 1  # hidden states: CNN features + every layer
        if total == 0:
            return ()
        if self.layers == "all":
            return tuple(range(total))
        if ":" in self.layers:
            a, b = (int(v) for v in self.layers.split(":"))
            kept = tuple(range(a, b))
        else:
            kept = tuple(int(v) for v in self.layers.split("/"))
        if not kept or min(kept) < 0 or max(kept) >= total:
            raise ValueError(f"{self.backbone} has hidden states 0..{total - 1}, not {self.layers!r}")
        return kept

    @property
    def encoders(self) -> tuple[str, ...]:
        return tuple(e for e in self.identity.split("+") if e and e != "none")

    @property
    def layout(self) -> Layout:
        identity = tuple((e, IDENTITY[e].dim) for e in self.encoders)
        return Layout(len(self.kept_layers), BACKBONES[self.backbone][3], identity)

    @property
    def name(self) -> str:
        """The cache's file name: every option, in order."""
        return "_".join(f"{f.name}={getattr(self, f.name)}" for f in fields(self)).replace("/", "-")

    def to_json(self) -> str:
        return json.dumps(asdict(self))


@dataclass(frozen=True)
class Layout:
    """Where each branch of an update sits in its flat feature vector, in order: `ssl` (the statistics
    `[4, layers, dim]`: static mean, static std, dynamic mean, dynamic std), `phys` (`u_phys` static
    and dynamic), `duration` (1), then each identity encoder's embedding."""

    layers: int
    dim: int
    identity: tuple[tuple[str, int], ...] = ()  # (encoder, width)

    @property
    def branches(self) -> dict[str, slice]:
        sizes = (("ssl", 4 * self.layers * self.dim), ("phys", 2 * PHYS_DIM), ("duration", 1), *self.identity)
        out, at = {}, 0
        for name, size in sizes:
            out[name], at = slice(at, at + size), at + size
        return out

    @property
    def size(self) -> int:
        return next(reversed(self.branches.values())).stop


# ------------------------------------------------------------------------------------ front end
@dataclass
class _Row:
    frames: int = 0  # frames given so far
    count: int = 0  # active frames ever
    new: int = 0  # active frames since the last update
    silent: int = 0  # current run of silent frames
    gap: int = 0  # silent frames since the last active frame
    audio: deque = field(default_factory=deque)
    desc: deque = field(default_factory=deque)
    code0: deque = field(default_factory=deque)
    gaps: deque = field(default_factory=deque)
    noise: deque = field(default_factory=lambda: deque(maxlen=25))  # 10 ms levels of recent silent frames
    keep: bool = False  # keep every active frame (`FrontEnd.run(last_only=True)`), not just `capacity`
    due: tuple | None = None  # (last_only) the latest update not computed yet: (frame, count, noise)

    def at(self, count: int, noise: list, capacity: int) -> _Row:
        """The buffer as it was after `count` active frames, with the silent-frame levels `noise`."""
        lo = max(0, count - capacity)
        cut = lambda buf: deque(list(buf)[lo:count])
        return _Row(audio=cut(self.audio), desc=cut(self.desc), code0=cut(self.code0), gaps=cut(self.gaps),
                    noise=deque(noise, maxlen=25))  # fmt: skip


@dataclass
class FrontEndState:
    vad: Any
    rows: list[_Row]


@dataclass
class Update:
    frame: int  # the dialogue frame after which it was computed (it heard frames <= frame)
    features: np.ndarray  # [Layout.size] float32


class FrontEnd:
    """The state machine of the module docstring, over a batch of rows advancing in lockstep. Its
    models are frozen and kept outside any module tree (never trained, saved or moved with the LM)."""

    precision = torch.float16  # backbone weights and autocast on the GPU

    def __init__(self, cfg: FrontEndConfig, device: torch.device | str = "cpu") -> None:
        self.cfg, self.layout = cfg, cfg.layout
        self.device = torch.device(device)
        self.vad = VAD(cfg.vad, margin_db=cfg.vad_margin)
        self._backbone: nn.Module | None = None
        self.encoders: dict[str, UtteranceEncoder] = {e: IDENTITY[e]() for e in cfg.encoders}
        self._ready = False

    # -- models -------------------------------------------------------------------------------
    def prepare(self) -> None:
        """Load the frozen models (on the GPU: and run them once on the shortest and longest buffer, so
        no live update pays for their kernels' first launch)."""
        if self._ready:
            return
        self._ready = True
        if self.cfg.backbone != "none":
            dtype = self.precision if self.device.type == "cuda" else torch.float32
            self._backbone = load_backbone(self.cfg.backbone).to(self.device, dtype).eval().requires_grad_(False)
        for encoder in self.encoders.values():
            encoder.prepare(self.device)
        if self.device.type == "cuda":
            for frames in (self.cfg.min_new, self.cfg.capacity):
                self.embed(torch.zeros(1, frames * FRAME, device=self.device))

    @torch.no_grad()
    def ssl_stats(self, wav: Tensor) -> Tensor:
        """`wav[G, S]` (16 kHz, raw, S a multiple of 1280) -> `[G, 4, layers, dim]` float32."""
        self.prepare()
        x = wav.to(self.device, torch.float32)
        if BACKBONES[self.cfg.backbone][4]:  # (WavLM Large was pretrained on normalized audio)
            x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-7)
        cuda = self.device.type == "cuda"
        with torch.autocast("cuda", self.precision, enabled=cuda):
            hidden = self._backbone(input_values=x, output_hidden_states=True).hidden_states
        h = torch.stack([hidden[i] for i in self.cfg.kept_layers], 1).float()  # [G, L, T, D]
        recent = h[:, :, -min(h.shape[2], SSL_RATE * self.cfg.dynamic) :]
        return torch.stack((h.mean(2), h.std(2, correction=0), recent.mean(2), recent.std(2, correction=0)), 1)

    @torch.no_grad()
    def embed(self, wav: Tensor) -> dict[str, Tensor]:
        """The model branches of the buffers `wav[G, S]` (equally long): `ssl` `[G, 4 * layers * dim]`
        and each identity encoder's `[G, dim]`, float32."""
        self.prepare()
        wav = wav.to(self.device, torch.float32)
        out = {name: encoder(wav) for name, encoder in self.encoders.items()}
        if self._backbone is not None:
            out["ssl"] = self.ssl_stats(wav).flatten(1)
        return out

    # -- streaming ----------------------------------------------------------------------------
    def init_state(self, batch_size: int) -> FrontEndState:
        return FrontEndState(self.vad.init_state(batch_size), [_Row() for _ in range(batch_size)])

    def step(self, audio: np.ndarray, code0: np.ndarray, state: FrontEndState, alive=None) -> list[Update | None]:
        """Advance every row by one frame of raw 16 kHz `audio[B, 1280]` with its user semantic
        code `code0[B]`; rows where `alive[B]` is False are left as they are. Returns each row's
        update, if it made one."""
        cfg = self.cfg
        audio = np.asarray(audio, np.float32)
        probs = self.vad(audio, state.vad)
        desc = frame_descriptors(audio)
        due = []
        for b, row in enumerate(state.rows):
            if alive is not None and not alive[b]:
                continue
            row.frames += 1
            if probs[b] > cfg.threshold:
                for buf, value in ((row.audio, audio[b].copy()), (row.desc, desc[b]), (row.code0, int(code0[b])),
                                   (row.gaps, row.gap)):  # fmt: skip
                    buf.append(value)
                    if len(buf) > cfg.capacity and not row.keep:
                        buf.popleft()
                row.count, row.new, row.silent, row.gap = row.count + 1, row.new + 1, 0, 0
                if row.new >= cfg.stride:
                    due.append(b)
            else:
                row.noise.append(desc[b, 1:9])
                row.silent, row.gap = row.silent + 1, row.gap + 1
                if row.silent == cfg.offset and row.new >= cfg.min_new:
                    due.append(b)
        out: list[Update | None] = [None] * len(state.rows)
        deferred = [b for b in due if state.rows[b].keep]
        for b in deferred:  # (`run(last_only=True)`: remember it, compute it if it stays the last one)
            row = state.rows[b]
            row.due, row.new = (row.frames - 1, row.count, list(row.noise)), 0
        now = [b for b in due if not state.rows[b].keep]
        for b, features in zip(now, self._features([state.rows[b] for b in now]), strict=True):
            out[b] = Update(state.rows[b].frames - 1, features)
            state.rows[b].new = 0
        return out

    def _features(self, rows: list[_Row]) -> list[np.ndarray]:
        """Features of an update of each of `rows`. The models embed rows with equally long buffers
        together (no padding: WavLM Base's group norm is not padding-invariant)."""
        if not rows:
            return []
        branches, cfg = self.layout.branches, self.cfg
        out = [np.zeros(self.layout.size, np.float32) for _ in rows]
        for i, row in enumerate(rows):
            desc, code0, gaps = np.stack(row.desc), np.asarray(row.code0), np.asarray(row.gaps)
            noise = np.concatenate(list(row.noise)) if row.noise else np.zeros(0)
            floor = noise_floor(noise, desc[:, 1:9].ravel())
            recent = slice(-min(len(desc), cfg.dynamic), None)
            out[i][branches["phys"]] = np.concatenate(
                (window_stats(desc, code0, gaps, floor), window_stats(desc[recent], code0[recent], gaps[recent], floor))
            )
            out[i][branches["duration"]] = len(desc) * FRAME / RATE
        if cfg.backbone != "none" or self.encoders:
            by_length: dict[int, list[int]] = {}
            for i, row in enumerate(rows):
                by_length.setdefault(len(row.audio), []).append(i)
            for idx in by_length.values():
                wav = torch.from_numpy(np.stack([np.concatenate(rows[i].audio) for i in idx]))
                for name, values in self.embed(wav).items():
                    values = values.cpu().numpy()
                    for j, i in enumerate(idx):
                        out[i][branches[name]] = values[j]
        return out

    # -- offline ------------------------------------------------------------------------------
    def run(self, audio: list[np.ndarray], code0: list[np.ndarray], last_only: bool = False) -> list[list[Update]]:
        """The updates of whole conversations, streamed in lockstep: `audio[i]` `[N_i, 1280]` (raw
        16 kHz) and `code0[i]` `[N_i]` per conversation. `last_only`: only each conversation's last
        update, exactly as streaming makes it, with the backbone run once instead of at every update
        (e.g. a single clip, where only the update at its end matters)."""
        state = self.init_state(len(audio))
        for row in state.rows:
            row.keep = last_only
        updates: list[list[Update]] = [[] for _ in audio]
        lengths = np.array([len(a) for a in audio])
        frames = np.zeros((len(audio), FRAME), np.float32)
        codes = np.zeros(len(audio), np.int64)
        for n in range(int(lengths.max(initial=0))):
            alive = lengths > n
            for b in np.flatnonzero(alive):
                frames[b], codes[b] = audio[b][n], code0[b][n]
            frames[~alive] = 0
            for b, u in enumerate(self.step(frames, codes, state, alive)):
                if u is not None:
                    updates[b].append(u)
        if last_only:
            rows = [(b, row) for b, row in enumerate(state.rows) if row.due is not None]
            views = [row.at(row.due[1], row.due[2], self.cfg.capacity) for _, row in rows]
            for (b, row), features in zip(rows, self._features(views), strict=True):
                updates[b] = [Update(row.due[0], features)]
        return updates


def parse_options(cls, spec: str) -> dict[str, Any]:
    """`key=value,...` -> the options of the dataclass `cls` it names (values JSON where they parse;
    string fields keep the text as given)."""
    names = {f.name: f for f in fields(cls)}
    out = {}
    for item in filter(None, (part.strip() for part in spec.split(","))):
        key, sep, value = item.partition("=")
        key = key.strip().replace("-", "_")
        if not sep or key not in names:
            raise ValueError(f"{cls.__name__} has no option {key!r} (it has: {', '.join(names)})")
        kind = names[key].type if isinstance(names[key].type, str) else names[key].type.__name__
        if kind == "str":
            out[key] = value
        elif kind == "bool":
            if value.lower() not in ("true", "false", "1", "0"):
                raise ValueError(f"{key} must be true or false, not {value!r}")
            out[key] = value.lower() in ("true", "1")
        else:
            try:
                out[key] = {"int": int, "float": float}[kind](value)
            except (KeyError, ValueError) as e:
                raise ValueError(f"{key} must be a {kind}, not {value!r}") from e
    return out
