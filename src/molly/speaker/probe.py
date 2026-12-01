"""What frozen speaker encoders know about the user, before any LM training (`molly speaker probe`).

Each encoder is read from its `molly speaker embed` cache. Every conversation gives the
embedding the encoder held once the user had spoken `heard` seconds. A linear classifier per
attribute is fit on the training split's speakers and scored on the dev split's (held-out)
speakers: accuracy and macro-F1, next to the training majority class's accuracy. Identity is
the equal error rate of telling the dev speakers' conversations apart by the cosine of their
embeddings. Comparable across encoders, and cheap enough to run before choosing one to train with.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..config import FRAME_RATE
from ..data import TokenDataset
from ..speaker_embedding import SpeakerConfig
from ..speaker_encoders import ENCODERS, WindowedEncoder
from .embed import token_datasets
from .plan import load_plans
from .profiles import load_profiles
from .targets import label_ids, vocabulary


def heard_frame(turns: list, frames: int) -> int | None:
    """The dialogue frame by which the user's `turns` (`[start, end, ...]`) have filled `frames`
    frames (None: they never do)."""
    done = 0
    for start, end, *_ in turns:
        if done + end - start >= frames:
            return start + frames - done - 1
        done += end - start
    return None


def _classifier(x: torch.Tensor, y: torch.Tensor, classes: int, l2: float = 1e-2):
    """Multinomial logistic regression (full-batch L-BFGS) -> predict(x)."""
    w = torch.zeros(x.shape[1], classes, requires_grad=True)
    b = torch.zeros(classes, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(x @ w + b, y) + l2 * w.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return lambda z: (z @ w + b).argmax(-1)


def macro_f1(pred: np.ndarray, true: np.ndarray) -> float:
    scores = []
    for c in np.unique(true):
        actual, said = true == c, pred == c
        tp, fp, fn = (actual & said).sum(), (~actual & said).sum(), (actual & ~said).sum()
        scores.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores))


def equal_error_rate(x: torch.Tensor, speakers: np.ndarray) -> float | None:
    """EER of same-speaker verification by the cosine of every pair of rows of `x`."""
    z = F.normalize(x, dim=-1)
    i, j = np.triu_indices(len(z), 1)
    scores, same = (z @ z.T).numpy()[i, j], speakers[i] == speakers[j]
    if same.all() or not same.any():
        return None
    same = same[np.argsort(-scores)]
    false_accept = np.cumsum(~same) / (~same).sum()
    false_reject = 1 - np.cumsum(same) / same.sum()
    k = np.argmin(np.abs(false_accept - false_reject))
    return float((false_accept[k] + false_reject[k]) / 2)


def probe(data: str | Path, specs: list[str], heard: tuple[float, ...] = (1.0, 3.0, 10.0)) -> dict:
    """`data`: a `molly speaker build` directory, embedded by every encoder of `specs`."""
    build = Path(data)
    profiles = load_profiles(build)
    clips, vocab, plans = {r["clip"]: r for r in profiles}, vocabulary(profiles), load_plans(build)
    datasets = [TokenDataset(p) for p in token_datasets(build) if p.parent.name in ("train", "dev")]
    report = {}
    for spec in specs:
        cfg = SpeakerConfig.parse(spec)
        source = f"speaker_emb/{cfg.name}"
        rows = defaultdict(list)  # (seconds, split) -> [(embedding, labels, speaker)]
        for ds in datasets:
            if not len(ds):
                continue
            try:
                ds.frames(source)
            except FileNotFoundError:
                continue
            warmup = json.loads((ds.path / f"{source}.json").read_text()).get("warmup")
            if warmup is None:  # the older cache format omitted it
                encoder = ENCODERS[cfg.encoder]
                warmup = encoder(**cfg.options).warmup if issubclass(encoder, WindowedEncoder) else encoder.warmup
            for i, meta in enumerate(ds.meta):
                plan, embeddings = plans[meta["id"]], ds.dialogue(i, source)
                for seconds in heard:
                    frame = heard_frame(meta["turns"], round(seconds * FRAME_RATE))
                    if frame is not None and frame >= warmup:
                        row = (embeddings[frame], label_ids(plan, clips, vocab), plan["speaker"])
                        rows[seconds, ds.path.parent.name].append(row)
        report[cfg.spec] = {f"{s:g}s": _scores(rows[s, "train"], rows[s, "dev"], vocab) for s in heard}
    return report


def _scores(train: list, dev: list, vocab: dict[str, list[str]]) -> dict | None:
    if not train or not dev:
        return None
    x, y, _ = (np.stack(c) for c in zip(*train, strict=True))
    xd, yd, who = (np.stack(c) for c in zip(*dev, strict=True))
    mean, std = x.mean(0), x.std(0) + 1e-6
    x, xd = (torch.from_numpy((v.astype(np.float32) - mean) / std).float() for v in (x, xd))
    attributes = {}
    for a, (name, classes) in enumerate(vocab.items()):
        known, known_dev = y[:, a] >= 0, yd[:, a] >= 0
        if len(np.unique(y[known, a])) < 2 or not known_dev.any():
            continue
        predict = _classifier(x[known], torch.from_numpy(y[known, a]).long(), len(classes))
        pred, true = predict(xd[known_dev]).numpy(), yd[known_dev, a]
        majority = np.bincount(y[known, a]).argmax()
        attributes[name] = {
            "accuracy": float((pred == true).mean()),
            "macro_f1": macro_f1(pred, true),
            "majority": float((true == majority).mean()),
        }
    mean_of = lambda key: float(np.mean([s[key] for s in attributes.values()])) if attributes else None
    return {
        "conversations": [len(train), len(dev)],
        "accuracy": mean_of("accuracy"),
        "majority": mean_of("majority"),
        "macro_f1": mean_of("macro_f1"),
        "identity_eer": equal_error_rate(xd, who),
        "attributes": attributes,
    }


def print_report(report: dict) -> None:
    for spec, by_heard in report.items():
        print(spec)
        for heard, r in by_heard.items():
            if r is None:
                print(f"  after {heard:>4}: too few conversations")
                continue
            eer = "-" if r["identity_eer"] is None else f"{r['identity_eer']:.3f}"
            metric = lambda name, row=r: "-" if row[name] is None else f"{row[name]:.3f}"
            print(
                f"  after {heard:>4}: accuracy {metric('accuracy')} (majority {metric('majority')}) "
                f"macro-F1 {metric('macro_f1')}, identity EER {eer}  [{r['conversations'][1]} dev conversations]"
            )
            for name, s in r["attributes"].items():
                print(f"      {name:16s} {s['accuracy']:.3f} ({s['majority']:.3f})  F1 {s['macro_f1']:.3f}")
