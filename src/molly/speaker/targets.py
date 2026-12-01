"""Proxy targets of the speaker embedding (`molly speaker targets`, for `molly train --speaker`).

Writes `tokens/<split>/<kind>/speaker.npz` next to every token dataset of a build, one row per
example:

    labels      the user's labels as class ids in `attributes` order (-1 = unknown): the clip's
                profile, plus the conversation's `loudness`
    xvector     the speaker's WavLM x-vector (mean over up to `max_clips` of their clips), centered
                by the mean over the training speakers and scaled to unit length
    start       the dialogue frame from which the embedding is scored: `HEARD` seconds into the
                user's first turn, or its end if that is shorter
    attributes  the label vocabulary (JSON): closed attributes in `ATTRIBUTES`' order, open ones
                (nationality, native language) the values of the training split

The speakers' mean x-vectors are kept in `xvectors.npz` (uncentered), for reruns.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..config import FRAME_RATE
from .channel import loudness_label
from .corpora import CLIP_RATE, clip_path
from .plan import load_plans
from .profiles import ATTRIBUTES, load_profiles

HEARD = 3.0  # seconds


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


def speaker_xvectors(
    profiles: list[dict], speakers: set[str], root: str | Path, device: str = "cuda", max_clips: int = 20
) -> dict[str, np.ndarray]:
    """Mean WavLM x-vector of each speaker's first `max_clips` clips (in path order)."""
    import torch
    from tqdm import tqdm

    from ..audio import load_audio
    from ..evaluate import XVectors

    clips = defaultdict(list)
    for r in profiles:
        if r["speaker"] in speakers:
            clips[r["speaker"]].append(r["clip"])
    encoder = XVectors(device)
    out = {}
    for s in tqdm(sorted(speakers), desc="x-vectors", unit="speaker"):
        wavs = [load_audio(clip_path(root, c), CLIP_RATE) for c in sorted(clips[s])[:max_clips]]
        out[s] = torch.stack([encoder(w) for w in wavs]).mean(0).numpy()
    return out


def build_targets(data: str | Path, root: str | Path, device: str = "cuda", max_clips: int = 20) -> None:
    out = Path(data)
    profiles = load_profiles(out)
    clips = {r["clip"]: r for r in profiles}
    split = {r["speaker"]: r["split"] for r in profiles}
    plans = load_plans(out)
    indexes = sorted((out / "tokens").glob("*/*/index.json"))
    metas = {p.parent: json.loads(p.read_text()).get("meta", []) for p in indexes}
    vocab = vocabulary(profiles)
    cache = out / "xvectors.npz"
    xvectors = dict(np.load(cache)) if cache.exists() else {}
    if todo := {plans[m["id"]]["speaker"] for ms in metas.values() for m in ms} - set(xvectors):
        xvectors |= speaker_xvectors(profiles, todo, root, device, max_clips)
        np.savez(cache, **xvectors)
    train = [v for s, v in xvectors.items() if split.get(s) == "train"]
    mean = np.mean(train, axis=0) if train else 0.0
    heard = round(HEARD * FRAME_RATE)
    for path, meta in metas.items():
        if not meta:
            continue
        labels, xvector, start = [], [], []
        for m in meta:
            plan = plans[m["id"]]
            labels.append(label_ids(plan, clips, vocab))
            v = xvectors[plan["speaker"]] - mean
            xvector.append(v / max(np.linalg.norm(v), 1e-8))
            user_start, user_end, _ = m["turns"][0] if m["turns"] else (0, 0, 0)
            start.append(user_start + min(user_end - user_start, heard))
        np.savez(
            path / "speaker.npz",
            labels=np.array(labels, dtype=np.int16).reshape(len(meta), len(vocab)),
            xvector=np.array(xvector, dtype=np.float16).reshape(len(meta), -1),
            start=np.array(start, dtype=np.int32),
            attributes=np.array(json.dumps(vocab)),
        )
        print(f"{path}: {len(meta)} examples")
