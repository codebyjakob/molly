"""Notes: system text the model is given after the conversation has begun.

PersonaPlex is steered by text in its system prompt, but the prompt is fixed before the first
frame, and some of what the model should know only turns up later: above all what the user's
voice is like, which a listener (`molly.ear`) can tell after a few seconds of their speech. A
note carries such knowledge into a running conversation the way the model already takes it in,
as system text in its prompt, without spending any of the conversation's time on it:

* Right after the system prompt, `frames` positions are set aside as a *slot*. An empty slot
  holds no keys, so the model computes as it does without one, except that its dialogue starts
  `frames` positions further from the prompt (attention is relative, RoPE): a small change, and
  exactly the one training shows it.
* Writing a note fills the slot with a second system text block (`<system> ... <system>`, one
  token per frame over a silent agent, then a spacer): where the model's own text prompt goes,
  and in its format. The block attends to the prompt before it and to nothing after it, so its
  keys can be computed at any time, in one batched pass (`DuplexGenerator.write_note`). From the
  next frame on every step can attend to it; nothing computed earlier changes, and writing again
  replaces the note.
* Training reproduces this exactly in one teacher-forced pass: the block is inserted after each
  example's prompt (`with_notes`), and an attention mask hides it from the steps before the frame
  it was written at (`attention_mask`). A note known from the start (a user heard before) is
  visible to the whole dialogue.

The slot ends in copies of the rows before it (a spacer), so the first step of the dialogue reads
what it reads without a slot. A note is plain text: the model reads it as it reads its role, and
can quote it, reason from it or adapt to it, which is what `molly.speaker` trains it to do with a
voice profile.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from .config import LMConfig
from .lm import DuplexLM, delay_codes
from .prompts import SPACER_FRAMES, spacer_segment, text_segment

NOTE_FRAMES = 128  # default slot: a note of up to 120 tokens, 10 s of the 4 min context


def note_rows(tokens: Sequence[int]) -> Tensor:
    """The rows a note makes visible, aligned `[17, len(tokens) + spacer]`."""
    return torch.cat((text_segment(tokens), spacer_segment()), dim=1)


def max_tokens(cfg: LMConfig, frames: int = NOTE_FRAMES) -> int:
    """The longest note a slot of `frames` holds."""
    return frames - SPACER_FRAMES - 1 - cfg.max_delay


def note_block(tokens: Sequence[int] | None, frames: int, before: Tensor, cfg: LMConfig) -> tuple[Tensor, int]:
    """A slot `[17, frames]` holding the note `tokens` (None: empty), to follow the rows `before`
    (`[17, P]`, the prompt), and how many of its rows the note makes visible. The rest is filler
    nobody attends to. Its last rows repeat the last of `before` (the initial tokens, if there
    are none): what the next step reads of every stream, delayed ones included, is then what it
    reads without the slot."""
    rows = note_rows(tokens) if tokens else torch.empty(cfg.num_streams, 0, dtype=torch.long)
    used, tail = rows.shape[1], 1 + cfg.max_delay
    if tokens and len(tokens) > max_tokens(cfg, frames):
        raise ValueError(f"a note of {len(tokens)} tokens does not fit a slot of {frames} frames")
    filler = spacer_segment(frames - used).clone()
    last = before[:, -tail:] if before.shape[1] >= tail else torch.tensor(cfg.initial_tokens)[:, None]
    filler[:, -tail:] = last.to(filler)
    return torch.cat((rows, filler), dim=1), used


def attention_mask(length: int, start: Tensor, frames: int, used: Tensor, written: Tensor) -> Tensor:
    """`[B, 1, T, T]` (True: the step in that row attends to the step in that column) for
    sequences of `length` steps with a slot of `frames` from step `start[B]` on: causal; the
    note's `used[B]` rows visible to the steps from `written[B]` on, the rest of the slot to
    none outside it."""
    q = torch.arange(length, device=start.device)[None, :, None]
    k = torch.arange(length, device=start.device)[None, None, :]
    start, used, written = (x[:, None, None] for x in (start, used, written))
    slot = (k >= start) & (k < start + frames)
    inside = (q >= start) & (q < start + frames)
    note = (k >= start) & (k < start + used) & (q >= written)
    return ((k <= q) & (~slot | inside | note))[:, None]


def with_notes(
    codes: Tensor,
    loss_mask: Tensor,
    prompt: Tensor,
    notes: Sequence[Sequence[int] | None],
    written: Tensor,
    cfg: LMConfig,
    frames: int = NOTE_FRAMES,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Give every example of a batch (`codes[B, K, T]`, `loss_mask[B, T]` or `[B, K, T]`) a slot
    after its `prompt[b]` frames of system prompt, holding the note `notes[b]` (None: none),
    written at its frame `written[b]` (anything up to the prompt's end: known from the start).
    Returns the new codes, the loss mask (off on the slot), the attention mask for
    `DuplexLM.forward`, and where the dialogues now start."""
    out, masks, used = [], [], []
    for b, note in enumerate(notes):
        p = int(prompt[b])
        block, n = note_block(note, frames, codes[b, :, :p].cpu(), cfg)
        out.append(torch.cat((codes[b, :, :p], block.to(codes), codes[b, :, p:]), dim=1))
        off = loss_mask.new_zeros(*loss_mask.shape[1:-1], frames)
        masks.append(torch.cat((loss_mask[b, ..., :p], off, loss_mask[b, ..., p:]), dim=-1))
        used.append(n)
    codes, start = torch.stack(out), prompt.to(codes.device)
    seen = frames + torch.maximum(written.to(codes.device), start)
    attention = attention_mask(codes.shape[-1], start, frames, torch.tensor(used, device=codes.device), seen)
    return codes, torch.stack(masks), attention, start + frames


@torch.no_grad()
def note_inputs(lm: DuplexLM, tokens: Sequence[int], first: Tensor, before: Tensor) -> Tensor:
    """What a teacher-forced pass feeds the temporal transformer on a note's visible rows:
    `[1, used, D]`. `first[K]` is the row the first of them reads (what the step after the
    prompt would read); `before[K]` holds, for the delayed streams, the tokens of the row before
    the note."""
    if lm.cfg.max_delay > 1:
        raise NotImplementedError("notes are written for stream delays of at most one step")
    rows = note_rows(tokens).to(lm.device)[None]  # [1, K, used]
    delayed = delay_codes(rows, lm.delays, before.to(lm.device))
    inputs = torch.cat((first.to(lm.device).view(1, -1, 1), delayed[:, :, :-1]), dim=2)
    return lm.embed_rows(inputs.transpose(1, 2))
