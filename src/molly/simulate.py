"""Batched full-duplex conversation simulation: synthetic user turns in, the model's side out.

Each batch row plays one conversation against a `DuplexGenerator` (all rows share one system
prompt). The user's turns stream through Mimi frame by frame, and each next turn starts a short
gap after the agent actually stops talking. The agent answers each turn either

* freely: the model talks as it would live (the target of self-distillation, and what the
  evaluations score), or
* from a script: the model narrates given text in its own voice and at its own pace. Within a
  word the tokens follow back to back; between words the model decides when to go on
  (`TEXT_SPEAK`: a sampled word token becomes the next scripted one; a pause past the limit
  forces EPAD). While the user speaks before a scripted answer, and after it, the text is PAD.

A turn can also make the agent just listen (`Turn.listen`): PAD while the user speaks, then free.

The output is the aligned dialogue token grid (text, agent and user codes) exactly as the model
saw and produced it, so it goes straight into a `TokenDataset`: no ASR alignment of the agent's
speech and no decoding / re-encoding of its audio. Every conversation opens with the agent's
own greeting, if it gives one (the user waits for it, as with PersonaPlex live). Each row's grid
ends with its own conversation, however long the batch's other rows go on.

Not every frame is worth learning from. `Simulated.mask` marks the frames to train on: it is off
where the agent was silenced against its will (a listening turn) and where it left a turn
unanswered, so fine-tuning on the grids does not teach the model to keep quiet.

A `listener` (`molly.ear`) can hear the user channel along with the model and write it notes
(`molly.notes`), e.g. the user's voice profile once it has heard enough of them; the notes are
recorded with the grid.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from torch import Tensor

from .chat import fit_batch
from .config import FRAME_RATE, FRAME_SIZE, TEXT_EPAD, TEXT_PAD
from .generate import TEXT_FORCE, TEXT_FREE, TEXT_SPEAK, DuplexGenerator
from .lm import DuplexLM
from .mimi import Mimi
from .notes import NOTE_FRAMES
from .sampling import SamplingConfig


@dataclass
class Turn:
    audio: np.ndarray  # user speech, 24 kHz mono float32
    script: list[list[int]] | None = None  # the agent's reply as text tokens per word; None = free
    listen: bool = False  # keep the agent's text PAD while the user speaks (implied by a script)


@dataclass
class Conversation:
    turns: list[Turn]
    background: np.ndarray | None = None  # 24 kHz noise under the whole user channel (looped)
    seed: int = 0  # gaps between turns


@dataclass
class Simulated:
    codes: Tensor  # [17, T] aligned dialogue (text, agent codes, user codes), CPU
    turns: list[tuple[int, int, int]] = field(default_factory=list)  # user start, user end, reply end
    truncated: bool = False  # hit the frame limit before the conversation ended
    mask: Tensor | None = None  # [T] bool: frames to train the agent's streams on
    unanswered: int = 0  # user turns the (free) agent did not reply to
    notes: list[tuple[int, list[int]]] = field(default_factory=list)  # (first frame that saw it, note tokens)


@dataclass(frozen=True)
class Timing:
    """Turn-taking of the simulated user, in seconds."""

    gap: tuple[float, float] = (0.2, 0.8)  # silence before each user turn (uniform)
    opening: float = 2.0  # the agent may greet first: the user waits this long for it to start
    max_opening: float = 8.0  # ... and starts talking after this, greeting finished or not
    # Scripted reply: starts at the latest this long after the user stops (uniform). It is the range
    # of the model's own latencies: a later forced start would teach it to wait.
    latency: tuple[float, float] = (0.24, 0.8)
    max_pause: float = 0.8  # scripted reply: longest pause between two words
    # Agent silence that ends its reply. The model pauses for longer than 0.8 s in every fourth
    # free reply, and for longer than 1.5 s in one of twelve.
    end_silence: float = 1.5
    max_wait: float = 4.0  # free reply: no answer after this -> next turn
    max_reply: float = 30.0  # the user speaks again after this, finished or not
    tail: float = 1.0  # silence after the last reply


def _frames(seconds: float) -> int:
    return max(1, round(seconds * FRAME_RATE))


GAP, USER, REPLY, TAIL, DONE = range(5)


class _Row:
    """One conversation's state machine: `next()` gives frame `t`'s input, `observe()` the agent's
    text token of frame `t`."""

    def __init__(self, conv: Conversation, timing: Timing) -> None:
        rng = np.random.default_rng(conv.seed)
        self.turns, self.background = conv.turns, conv.background
        self.audio = [np.pad(t.audio, (0, -len(t.audio) % FRAME_SIZE)).reshape(-1, FRAME_SIZE) for t in conv.turns]
        self.gaps = [_frames(rng.uniform(*timing.gap)) for _ in conv.turns]
        self.onsets = [_frames(rng.uniform(*timing.latency)) for _ in conv.turns]
        self.lim = {k: _frames(v) for k, v in asdict(timing).items() if k not in ("gap", "latency")}
        # Turn -1 is the agent's opening (PersonaPlex greets first): a free reply to nothing.
        self.t, self.turn, self.phase, self.left = 0, -1, REPLY, 0
        self.marks: list[list[int]] = []
        self.last = TEXT_PAD  # agent text token of the previous frame
        self.pos = 0  # frame within the user's turn
        self.script: list[list[int]] | None = None  # reply being narrated
        self.w = self.j = 0  # next scripted word / token within it
        self.pause = self.silent = self.elapsed = 0
        self.spoke = False
        self.train: list[bool] = []  # per frame: train on the agent's tokens
        self.unanswered = 0

    def scripted(self, i: int) -> bool:
        return 0 <= i < len(self.turns) and self.turns[i].script is not None

    def listening(self, i: int) -> bool:
        return self.scripted(i) or (0 <= i < len(self.turns) and self.turns[i].listen)

    def next(self) -> tuple[np.ndarray, int, int]:
        """User audio, text mode and text token for frame `t`."""
        pcm = self.audio[self.turn][self.pos] if self.phase == USER else np.zeros(FRAME_SIZE, np.float32)
        if self.background is not None:
            pcm = pcm + self.background.take(np.arange(self.t * FRAME_SIZE, (self.t + 1) * FRAME_SIZE), mode="wrap")
        if self.phase == DONE:
            return pcm, TEXT_FREE, TEXT_PAD
        if self.phase == REPLY and self.script is not None:
            self.train.append(True)
            return pcm, *self._script_text()
        # Quiet before and while the user speaks a listening turn, and after a scripted answer.
        listening = self.phase in (GAP, USER) and self.listening(self.turn)
        quiet = listening or (self.phase in (GAP, TAIL) and self.scripted(self.turn - 1))
        # Silence the model did not choose is not a target; stopping after a scripted answer is.
        self.train.append(not listening)
        return pcm, (TEXT_FORCE if quiet else TEXT_FREE), TEXT_PAD

    def _script_text(self) -> tuple[int, int]:
        if self.w == len(self.script):
            return TEXT_FORCE, TEXT_PAD
        word = self.script[self.w]
        if self.j > 0:
            return TEXT_FORCE, word[self.j]
        if self.last == TEXT_EPAD:
            return TEXT_FORCE, word[0]
        if self.pause >= (self.onsets[self.turn] if self.w == 0 else self.lim["max_pause"]):
            return TEXT_FORCE, TEXT_EPAD
        # The model chooses when; straight after a word it may go on without a pause.
        return TEXT_SPEAK, word[0] if self.last > TEXT_PAD else TEXT_EPAD

    def observe(self, token: int) -> None:
        if self.phase == DONE:  # the batch's other rows go on; this one is over at frame `t`
            return
        if self.phase == GAP:
            self.left -= 1
            if not self.left:
                self.phase, self.pos = USER, 0
                self.marks.append([self.t + 1])
        elif self.phase == USER:
            self.pos += 1
            if self.pos == len(self.audio[self.turn]):
                self.phase = REPLY
                self.marks[-1].append(self.t + 1)
                self.script = self.turns[self.turn].script
                self.w = self.j = self.pause = self.silent = self.elapsed = 0
                self.spoke = False
        elif self.phase == REPLY:
            self._observe_reply(token)
        elif self.phase == TAIL:
            self.left -= 1
            if not self.left:
                self.phase = DONE
        self.last = token
        self.t += 1

    def _observe_reply(self, token: int) -> None:
        if self.script is not None:
            if self.w < len(self.script) and token == self.script[self.w][self.j]:
                self.j += 1
                if self.j == len(self.script[self.w]):
                    self.w, self.j = self.w + 1, 0
            self.pause = self.pause + 1 if token == TEXT_PAD else 0
            self.spoke = self.w == len(self.script)
        else:
            self.spoke |= token > TEXT_PAD
        self.silent = 0 if token > TEXT_PAD else self.silent + 1
        self.elapsed += 1
        lim, opening = self.lim, self.turn < 0
        wait, longest = (lim["opening"], lim["max_opening"]) if opening else (lim["max_wait"], lim["max_reply"])
        if (
            (self.spoke and self.silent >= lim["end_silence"])
            or (not self.spoke and self.script is None and self.elapsed >= wait)
            or self.elapsed >= longest
        ):
            if self.turn >= 0:
                self.marks[-1].append(self.t + 1)
                if not self.spoke:  # a turn left unanswered is no example of what to do
                    self.unanswered += 1
                    self.train[self.marks[-1][1] :] = [False] * (self.t + 1 - self.marks[-1][1])
            self.turn += 1
            self.script = None
            self.phase, self.left = (GAP, self.gaps[self.turn]) if self.turn < len(self.turns) else (TAIL, lim["tail"])


class Simulator:
    """Plays batches of conversations against `lm`; `capacity` (KV-cache frames) bounds prompt +
    conversation: longer conversations are cut there (`Simulated.truncated`). `batch_size=None`
    takes as many rows as fit in free GPU memory. `listener`: hears every user frame (`hear`)
    and says which rows get a new note (`notes`), see `molly.ear.Listener`; the model then needs
    a note slot (`note_frames`, default: what it was trained with, or the standard slot)."""

    def __init__(
        self,
        lm: DuplexLM,
        mimi: Mimi,
        batch_size: int | None,
        capacity: int,
        sampling: SamplingConfig = SamplingConfig(),
        timing: Timing = Timing(),
        cuda_graph: bool | None = None,
        listener=None,
        note_frames: int | None = None,
    ) -> None:
        batch_size = batch_size or fit_batch(lm, capacity)
        if listener is not None and note_frames is None:
            note_frames = getattr(lm, "note_frames", 0) or NOTE_FRAMES
        self.generator = DuplexGenerator(lm, batch_size, sampling, capacity, cuda_graph, note_frames)
        self.mimi, self.timing, self.batch_size, self.listener = mimi, timing, batch_size, listener
        self.device = self.generator.device
        mimi.start_streaming(batch_size, cuda_graph)

    @torch.no_grad()
    def run(self, prompt: Tensor, conversations: list[Conversation], context: list | None = None) -> list[Simulated]:
        """Simulate up to `batch_size` conversations after the aligned system `prompt[17, P]`.
        `context`: what the listener should know of each conversation (e.g. its plan)."""
        B, gen = self.batch_size, self.generator
        if not 0 < len(conversations) <= B:
            raise ValueError(f"expected 1..{B} conversations, got {len(conversations)}")
        gen.reset()
        self.mimi.reset_streaming()
        gen.prefill(prompt)
        if self.listener is not None:
            self.listener.reset(context or [None] * len(conversations))
        rows = [_Row(c, self.timing) for c in conversations]
        notes: list[list[tuple[int, list[int]]]] = [[] for _ in rows]
        # Host staging buffers: refilled each frame after the previous frame's sync, so the async
        # copies out of them have completed.
        pinned = self.device.type == "cuda"
        pcm = torch.zeros(B, 1, FRAME_SIZE, pin_memory=pinned)
        mode, text = torch.zeros(2, B, dtype=torch.long, pin_memory=pinned)
        pcm_, mode_, text_ = pcm.numpy()[:, 0], mode.numpy(), text.numpy()  # cheap writes from Python
        user, agent_text, agent_audio = [], [], []
        for _ in range(gen.capacity - gen.step_idx - 1):
            if all(r.phase == DONE for r in rows):
                break
            for b, row in enumerate(rows):
                pcm_[b], mode_[b], text_[b] = row.next()
            codes = self.mimi.encode_frame(pcm.to(self.device, non_blocking=True))
            out = gen.step(
                codes, text.to(self.device, non_blocking=True), text_mode=mode.to(self.device, non_blocking=True)
            )
            user.append(codes)
            if self.listener is not None:  # a note made of frames up to this one: seen from the next on
                self.listener.hear(pcm_)
                for b, tokens in self.listener.notes().items():
                    if b < len(rows) and rows[b].phase != DONE:
                        gen.write_note(tokens, b)
                        notes[b].append((len(user), list(tokens)))
            if out is not None:
                agent_text.append(out.text)
                agent_audio.append(out.audio)
            for row, token in zip(rows, gen.last_text.tolist(), strict=False):  # the one host sync per frame
                row.observe(token)
        out = gen.step(None)  # emits the last frame's agent audio (acoustic delay)
        agent_text.append(out.text)
        agent_audio.append(out.audio)
        grid = torch.cat(
            (torch.stack(agent_text, 1)[:, None], torch.stack(agent_audio, 2), torch.stack(user, 2)), dim=1
        ).cpu()  # [B, 17, n]
        results = []
        for b, row in enumerate(rows):
            done = row.phase == DONE
            T = row.t if done else grid.shape[-1]
            marks = [tuple(m) for m in row.marks if len(m) == 3]
            mask = torch.tensor((row.train + [True] * T)[:T])
            results.append(Simulated(grid[b, :, :T].clone(), marks, not done, mask, row.unanswered, notes[b]))
        return results
