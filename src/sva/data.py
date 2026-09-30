"""Building training examples in the aligned `[17, T]` token-grid layout.

A PersonaPlex training example is `hybrid system prompt ++ dialogue`, with the loss masked on the
prompt. The dialogue has the agent's time-aligned text ("inner monologue"), the agent's Mimi codes
and the user's Mimi codes, all at 12.5 Hz.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence

import torch
from torch import Tensor

from .config import FRAME_RATE, TEXT_EPAD, TEXT_PAD, ZERO_TOKEN

Word = tuple[str, float, float]  # (word, start_sec, end_sec) of the agent's speech


def align_text(
    words: Sequence[Word],
    tokenize: Callable[[str], list[int]],
    num_frames: int,
    frame_rate: float = FRAME_RATE,
    keep_and_shift: bool = False,
) -> Tensor:
    """Place word tokens on the frame grid (port of moshi-finetune's `Interleaver`).

    A word's tokens start at the first frame that overlaps its start time and occupy consecutive
    frames; the padding frame right before a word becomes `EPAD`; everything else is `PAD`.
    With `keep_and_shift=False` a word that arrives before the previous one is fully written
    replaces the remaining tokens (reference default); `True` queues them instead.
    `tokenize` is e.g. `sentencepiece_processor.encode`.
    """
    words = sorted((w for w in words if w[1] < w[2]), key=lambda w: w[1])
    tokens = [TEXT_PAD] * num_frames
    queue: deque[int] = deque()
    i = 0
    for t in range(num_frames):
        while i < len(words) and words[i][1] * frame_rate < t + 1:
            toks = tokenize(words[i][0].strip())
            queue = deque([*queue, *toks]) if keep_and_shift else deque(toks)
            i += 1
        if queue:
            if t > 0 and tokens[t - 1] == TEXT_PAD:
                tokens[t - 1] = TEXT_EPAD
            tokens[t] = queue.popleft()
    return torch.tensor(tokens, dtype=torch.long)


def build_example(
    agent_codes: Tensor,
    user_codes: Tensor,
    agent_text: Tensor,
    prompt: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Stack one dialogue into `codes[17, P + T]` plus a `loss_mask[P + T]` that is False on the
    prompt. `agent_codes` / `user_codes` are `[8, T]` Mimi codes, `agent_text` is `[T]`.
    Use `ZERO_TOKEN` for streams that are unknown in some frames (no input, no loss)."""
    T = agent_text.shape[-1]
    if agent_codes.shape[-1] != T or user_codes.shape[-1] != T:
        raise ValueError(
            "text, agent and user streams must have the same number of frames"
        )
    dialogue = torch.cat((agent_text.view(1, T), agent_codes, user_codes)).long()
    P = 0 if prompt is None else prompt.shape[-1]
    codes = dialogue if prompt is None else torch.cat((prompt.long(), dialogue), dim=1)
    mask = torch.ones(P + T, dtype=torch.bool)
    mask[:P] = False
    return codes, mask


def collate(
    examples: Sequence[tuple[Tensor, Tensor]], length: int | None = None
) -> tuple[Tensor, Tensor]:
    """Right-pad (or crop) to a common length. Padding is `ZERO_TOKEN`: it embeds to zero, is
    never a target, and being at the end it cannot influence earlier (causal) positions."""
    length = length or max(c.shape[-1] for c, _ in examples)
    codes = torch.full(
        (len(examples), examples[0][0].shape[0], length), ZERO_TOKEN, dtype=torch.long
    )
    masks = torch.zeros(len(examples), length, dtype=torch.bool)
    for b, (c, m) in enumerate(examples):
        n = min(length, c.shape[-1])
        codes[b, :, :n], masks[b, :n] = c[:, :n], m[:n]
    return codes, masks


@torch.no_grad()
def encode_dialogue(mimi, agent_wav: Tensor, user_wav: Tensor) -> tuple[Tensor, Tensor]:
    """Mimi-encode both sides of a 24 kHz two-channel conversation in one batch -> 2 x `[8, T]`."""
    n = max(agent_wav.shape[-1], user_wav.shape[-1])
    wav = torch.zeros(2, 1, n, device=next(mimi.parameters()).device)
    wav[0, 0, : agent_wav.shape[-1]] = agent_wav.flatten()
    wav[1, 0, : user_wav.shape[-1]] = user_wav.flatten()
    codes = mimi.encode(wav)
    return codes[0], codes[1]
