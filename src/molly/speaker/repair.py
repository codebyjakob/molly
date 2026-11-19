"""Repair the token datasets of a build made before the simulator kept each conversation to itself
(`molly speaker repair`). Such a build has three flaws, all of which teach a model to stay silent:

* every example runs on until the longest conversation of its batch ended, the agent talking
  freely to a silent user (nearly half of the dialogue frames, some with made-up claims about
  the voice);
* the frames in which the agent was silenced against its will (listening turns) are trained on;
* so are the turns the base model left unanswered, and the two seconds of waiting before a
  scripted reply that had to be forced to start.

Nothing is rendered again: the plans and the turn marks in each example's metadata say where its
conversation ended and what was forced. The repaired copy is a build directory of its own: it
shares the profiles and the TTS cache with the original through links, and `molly speaker build`
can add to it.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import torch

from ..checkpoint import PERSONAPLEX_REPO, load_text_tokenizer
from ..config import TEXT_PAD
from ..data import TokenDataset, TokenDatasetWriter
from .build import write_notes
from .plan import load_plans

# The simulator's timing when those builds were made, in frames.
OLD_GAP = (0.2, 0.8)  # seconds; drawn per turn from the plan's seed
OLD_MAX_LATENCY = 25  # a scripted reply was forced to start after 2.0 s
OLD_TAIL = 12  # silence after the last reply


def _old_gaps(plan: dict) -> list[int]:
    rng = np.random.default_rng(plan["seed"])
    return [max(1, round(rng.uniform(*OLD_GAP) * 12.5)) for _ in plan["turns"]]


def repair_example(text: np.ndarray, plan: dict, meta: dict) -> tuple[int, np.ndarray, int]:
    """The dialogue's true length, its loss mask and its unanswered turns, from the agent's
    `text` stream (dialogue frames only), the plan and the recorded turn marks."""
    marks, turns, gaps = meta["turns"], plan["turns"], _old_gaps(plan)
    length = len(text) if meta["truncated"] or not marks else min(len(text), marks[-1][2] + OLD_TAIL)
    mask = np.ones(length, dtype=bool)
    unanswered = 0
    for j, turn in enumerate(turns):
        listening = bool(turn.get("clip")) or turn.get("reply") is not None
        if j >= len(marks):  # the batch ended during this turn: its marks were not kept
            if listening and j == len(marks):
                mask[marks[j - 1][2] if j else 0 :] = False
            break
        start, end, reply_end = marks[j]
        if listening:
            mask[start - gaps[j] : end] = False
        words = np.flatnonzero(text[end:reply_end] > TEXT_PAD)
        if turn.get("reply") is None and not len(words):
            unanswered += 1
            mask[end:reply_end] = False
        elif turn.get("reply") is not None and len(words) and words[0] > OLD_MAX_LATENCY:
            mask[end : end + words[0] - 1] = False  # the wait before the forced start
    return length, mask, unanswered


def repair(src: str | Path, dst: str | Path, repo: str = PERSONAPLEX_REPO) -> None:
    """Write the repaired copy of the build `src` to `dst`, with a note for every example."""
    src, dst = Path(src).resolve(), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for item in sorted(src.iterdir()):  # what a build adds to is copied, the rest is shared
        target = dst / item.name
        if item.name in ("tokens", "build.json") or target.exists():
            continue
        if item.name == "plans":
            shutil.copytree(item, target)
        elif item.name == "text.json":
            shutil.copyfile(item, target)
        else:
            target.symlink_to(item)
    plans = load_plans(src)
    for index in sorted((src / "tokens").glob("*/*/index.json")):
        data = TokenDataset(index.parent)
        out = dst / "tokens" / index.parent.relative_to(src / "tokens")
        frames = kept = trained = unanswered = 0
        with TokenDatasetWriter(out, data.num_streams) as writer:
            for i, meta in enumerate(data.meta):
                offset, total, prompt = (int(v) for v in data.examples[i])
                rows = np.asarray(data.tokens[offset : offset + total])
                length, mask, silent = repair_example(rows[prompt:, 0], plans[meta["id"]], meta)
                codes = torch.from_numpy(rows[: prompt + length].T.astype(np.int64))
                full = torch.cat((torch.zeros(prompt, dtype=torch.bool), torch.from_numpy(mask)))
                writer.add(codes, prompt, {**meta, "unanswered": silent}, full)
                frames, kept, trained = frames + total - prompt, kept + length, trained + int(mask.sum())
                unanswered += silent
        print(
            f"{out}: {len(data)} examples, {kept / max(1, frames):.0%} of the dialogue frames kept, "
            f"{trained / max(1, kept):.0%} of those trained on, {unanswered} unanswered turns",
            flush=True,
        )
    (dst / "build.json").write_text(json.dumps({"repaired_from": str(src)}, indent=1))
    write_notes(dst, load_text_tokenizer(repo))
