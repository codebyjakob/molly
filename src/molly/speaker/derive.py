"""Derive the plans of a build that fixes the voice-recitation loop from an existing build
(`molly speaker derive`), so that both share clips, questions, TTS and rendered self-distillation:

    voice   every source `voice` plan with its clip, acoustics, agent and question unchanged, but
            the answer verbalized by `natural_answer` (varied clauses; a description names 2..3
            attributes, not all of them in one order), and with probability `follow_ups` one or two
            ordinary questions after it, answered freely: the conversation goes on after the voice
            talk, as it does live
    aware   new: clip + an ordinary question whose LLM-written answer one hearable fact about the
            user shapes (`Planner.aware`), then 0..1 ordinary turns

`normal` and `replay` are not re-rendered: train on the source build's token datasets of them.
Then `molly speaker build --out <out> --train N --dev M --tts-from <src>/tts` renders the plans.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from .build import text_bank, write_aware_replies, write_plans
from .channel import loudness_label
from .plan import MixConfig, Planner
from .profiles import load_profiles
from .text import natural_answer


def derive(src: str | Path, out: str | Path, follow_ups: float = 0.7, aware: float = 0.5, seed: int = 0, llm=None) -> dict:
    """`aware`: aware plans per source voice plan. Returns plan counts per split."""
    src, out = Path(src), Path(out)
    profiles = load_profiles(src)
    by_clip = {r["clip"]: r for r in profiles}
    bank = text_bank(src, llm=False)
    counts = {}
    for split in ("train", "dev"):
        rows = [json.loads(line) for line in (src / "plans" / f"{split}.jsonl").read_text().splitlines()]
        voice = [r for r in rows if r["kind"] == "voice"]
        planner = Planner(profiles, bank, split, MixConfig(), seed)
        rng = np.random.default_rng([seed, len(split)])
        plans = []
        for r in voice:
            p = copy.deepcopy(r)
            labels = {**by_clip[p["clip"]]["labels"], "loudness": loudness_label(p["lufs"])}
            p["turns"][-1]["reply"] = natural_answer(p["turns"][-1]["ask"], labels, rng)
            if rng.random() < follow_ups:
                p["turns"] += planner._ordinary(int(rng.integers(1, 3)))
            plans.append(p)
        aware_plans = [planner.aware() for _ in range(round(aware * len(voice)))]
        for i, p in enumerate(aware_plans):
            p["id"] = f"{split}/aware/{i:06d}"
        if llm is not None:
            write_aware_replies(aware_plans, llm)
        plans += [p for p in aware_plans if p["turns"][0].get("reply")]
        write_plans(out / "plans" / f"{split}.jsonl", plans)
        counts[split] = len(plans)
    return counts
