"""What the voice front end's updates, and z, know about the user, before any LM training (`molly voice
probe`).

Every conversation of a build's dialogues gives the update the front end had made once the user had
spoken `heard` seconds. A linear classifier per attribute is fit on the training split's speakers and
scored on the dev split's (held-out) speakers: accuracy and macro-F1, next to the training majority
class's accuracy. Identity is the equal error rate of telling the dev speakers' conversations apart by
cosine. Views of an update:

    phys        u_phys of the whole buffer and of its last 3.5 s, and the buffer's duration
    ssl@<l>     the whole buffer's mean and standard deviation of hidden layer `l` (early, mid, late)
    <encoder>   each identity encoder's embedding (ReDimNet2, ECAPA)
    z           the voice encoder's embedding (`--encoder`: pre-alignment's, or an adapter's)
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..config import FRAME_RATE
from ..data import TokenDataset
from .embedding import VoiceConfig


def heard_frame(turns: list, frames: int) -> int | None:
    """The dialogue frame by which the user's `turns` (`[start, end, ...]`) have filled `frames` frames
    (None: they never do)."""
    done = 0
    for start, end, *_ in turns:
        if done + end - start >= frames:
            return start + frames - done - 1
        done += end - start
    return None


def macro_f1(pred: np.ndarray, true: np.ndarray) -> float:
    scores = []
    for c in np.unique(true):
        actual, said = true == c, pred == c
        tp, fp, fn = (actual & said).sum(), (~actual & said).sum(), (actual & ~said).sum()
        scores.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores))


def equal_error_rate(x: torch.Tensor, speakers: np.ndarray) -> float | None:
    """EER of same-speaker verification by the cosine of every pair of rows of `x`."""
    z = F.normalize(x.float(), dim=-1)
    i, j = np.triu_indices(len(z), 1)
    scores, same = (z @ z.T).numpy()[i, j], speakers[i] == speakers[j]
    if same.all() or not same.any():
        return None
    same = same[np.argsort(-scores)]
    false_accept = np.cumsum(~same) / (~same).sum()
    false_reject = 1 - np.cumsum(same) / same.sum()
    k = np.argmin(np.abs(false_accept - false_reject))
    return float((false_accept[k] + false_reject[k]) / 2)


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


def scores(train: list, dev: list, vocab: dict[str, list[str]]) -> dict | None:
    """Linear-probe scores of `(features, label ids, speaker)` rows (module docstring)."""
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


def views(features: np.ndarray, cfg: VoiceConfig, encoder=None) -> dict[str, np.ndarray]:
    """The probe's views (module docstring) of update features `[N, F]`."""
    lay, branches = cfg.frontend.layout, cfg.frontend.layout.branches
    out = {"phys": features[:, branches["phys"].start : branches["duration"].stop]}
    if lay.layers:
        ssl = features[:, branches["ssl"]].reshape(len(features), 4, lay.layers, lay.dim)
        kept = cfg.frontend.kept_layers
        for i in sorted({round(f * (lay.layers - 1)) for f in (0.25, 0.5, 0.85)}):
            out[f"ssl@{kept[i]}"] = ssl[:, :2, i].reshape(len(features), -1)
    for name, _ in lay.identity:
        out[name] = features[:, branches[name]]
    if encoder is not None:
        with torch.no_grad():
            z = encoder(torch.from_numpy(features).to(encoder.mean.device)).float().cpu()
            out["z"] = encoder.pool(z).numpy()
            if encoder.cfg.tokens > 1:
                out["z_flat"] = z.flatten(1).numpy()
                if encoder.cfg.tokens >= 8:
                    out["z_id"] = encoder.aspect(z, "identity").numpy()
                    out["z_ac"] = encoder.aspect(z, "acoustic").numpy()
    return out


def probe(data: str | Path, spec: str, heard: tuple[float, ...] = (1.0, 3.0, 10.0), encoder: str | None = None) -> dict:
    """`data`: a `molly speaker build` directory whose voice / normal / replay datasets have the cache of
    the front end of `spec` (`molly voice embed`); `encoder`: a saved voice embedding to probe z of."""
    from ..speaker.plan import load_plans
    from ..speaker.profiles import load_profiles
    from ..speaker.targets import label_ids, vocabulary
    from .cache import token_datasets
    from .embedding import load_encoder, read_voice

    cfg = VoiceConfig.parse(spec)
    z = None
    if encoder is not None:
        if read_voice(encoder)[0].frontend != cfg.frontend:
            raise ValueError(f"{encoder} was trained on another front end than {spec!r}'s")
        z = load_encoder(encoder, "cuda" if torch.cuda.is_available() else "cpu")
    source = f"voice/{cfg.frontend.name}"
    build = Path(data)
    profiles = load_profiles(build)
    clips, vocab, plans = {r["clip"]: r for r in profiles}, vocabulary(profiles), load_plans(build)
    rows = defaultdict(list)  # (seconds, split) -> [(features, labels, speaker)]
    for path in token_datasets(build):
        if path.parent.name not in ("train", "dev") or path.name not in ("voice", "normal", "replay"):
            continue
        ds = TokenDataset(path)
        try:
            store, offsets, frames, store_rows = ds.voice_updates(source)
        except FileNotFoundError:
            continue
        for i, meta in enumerate(ds.meta):
            plan, (a, b) = plans[meta["id"]], (int(offsets[i]), int(offsets[i + 1]))
            for seconds in heard:
                frame = heard_frame(meta["turns"], round(seconds * FRAME_RATE))
                k = int(np.searchsorted(frames[a:b], frame, side="right")) - 1 if frame is not None else -1
                if k >= 0:
                    features = np.asarray(store[store_rows[a + k]], np.float32)
                    rows[seconds, path.parent.name].append((features, label_ids(plan, clips, vocab), plan["speaker"]))
    report = {}
    for seconds in heard:
        train, dev = rows[seconds, "train"], rows[seconds, "dev"]
        if not train or not dev:
            report[f"{seconds:g}s"] = None
            continue
        x_train, x_dev = (views(np.stack([r[0] for r in rs]), cfg, z) for rs in (train, dev))
        relabel = lambda rs, x: [(x[j], *r[1:]) for j, r in enumerate(rs)]
        report[f"{seconds:g}s"] = {
            name: scores(relabel(train, x_train[name]), relabel(dev, x_dev[name]), vocab) for name in x_train
        }
    return {cfg.frontend.name: report}


def print_report(report: dict) -> None:
    for name, by_heard in report.items():
        print(name)
        for heard, by_view in by_heard.items():
            if by_view is None:
                print(f"  after {heard:>4}: too few conversations")
                continue
            for view, r in by_view.items():
                metric = lambda key, row=r: "-" if row[key] is None else f"{row[key]:.3f}"
                eer = "-" if r["identity_eer"] is None else f"{r['identity_eer']:.3f}"
                print(
                    f"  after {heard:>4} {view:10s} accuracy {metric('accuracy')} (majority {metric('majority')}) "
                    f"macro-F1 {metric('macro_f1')}, identity EER {eer}  [{r['conversations'][1]} dev]"
                )
                for attr, s in r["attributes"].items():
                    print(f"      {attr:16s} {s['accuracy']:.3f} ({s['majority']:.3f})  F1 {s['macro_f1']:.3f}")
