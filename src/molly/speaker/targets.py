"""The user's labels in every example of a build (`molly speaker targets`, for `molly train --proxy-weight`).

Writes `tokens/<split>/<kind>/speaker.npz` next to every token dataset of a build, one row per example:

    labels      the user's labels as class ids in `attributes` order (-1 = unknown): the clip's
                profile, plus the conversation's `loudness`
    attributes  the label vocabulary (JSON): closed attributes in `ATTRIBUTES`' order, open ones
                (nationality, native language) the values of the training split

Training maps them to the voice encoder's heads by class name (`VoiceEncoder.relabel`), which supervise
only the traits a voice carries (`molly.voice.embedding.TRAITS`).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .channel import loudness_label
from .plan import load_plans
from .profiles import ATTRIBUTES, load_profiles


def vocabulary(profiles: list[dict]) -> dict[str, list[str]]:
    seen = defaultdict(set)
    for r in profiles:
        if r["split"] == "train":
            for k, v in r["labels"].items():
                seen[k].add(v)
    return {k: list(v) if v else sorted(seen[k]) for k, v in ATTRIBUTES.items()}


def label_ids(plan: dict, clips: dict[str, dict], vocab: dict[str, list[str]]) -> list[int]:
    """The user's labels in the conversation of `plan` as class ids in `vocab` order (-1 = unknown):
    its clip's profile (`clips`: profiles by clip), plus the conversation's `loudness`."""
    known = {**clips[plan["clip"]]["labels"], "loudness": loudness_label(plan["lufs"])}
    return [values.index(known[a]) if known.get(a) in values else -1 for a, values in vocab.items()]


def build_targets(data: str | Path) -> None:
    out = Path(data)
    profiles = load_profiles(out)
    clips = {r["clip"]: r for r in profiles}
    plans = load_plans(out)
    vocab = vocabulary(profiles)
    for index in sorted((out / "tokens").glob("*/*/index.json")):
        meta = json.loads(index.read_text()).get("meta", [])
        if not meta:
            continue
        labels = np.array([label_ids(plans[m["id"]], clips, vocab) for m in meta], dtype=np.int16)
        np.savez(index.parent / "speaker.npz", labels=labels.reshape(len(meta), len(vocab)),
                 attributes=np.array(json.dumps(vocab)))  # fmt: skip
        print(f"{index.parent}: {len(meta)} examples")
