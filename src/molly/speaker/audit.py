"""Human audit of the LLM that parses the models' answers (`molly speaker audit`).

Every accuracy `molly speaker eval` reports rests on an LLM reading each reply and stating the value
it gives for the attribute asked about (`parsed.jsonl`). The audit checks that reader against people:

    molly speaker audit --out runs/x/eval --sample 200     # audit.csv: one row per (reply, attribute)
    ... fill in the `human` column (a value from `options`, or `none` if the reply gives none) ...
    molly speaker audit --out runs/x/eval --score          # audit.json: agreement and Cohen's kappa

Rows are drawn at random over the scored replies (both models), stratified by attribute. Kappa is per
attribute (categories: its values and `none`) and pooled over every row (categories: attribute and
value).
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .profiles import ATTRIBUTES
from .text import DESCRIBE

FIELDS = ("id", "variant", "attribute", "options", "reply", "parser", "human")


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def export(out: str | Path, sample: int = 200, seed: int = 0) -> Path:
    out = Path(out)
    plans = {p["id"]: p for p in _read(out / "plans.jsonl")}
    replies = {(r["variant"], r["id"]): r["reply"] for r in _read(out / "replies.jsonl")}
    parsed = _read(out / "parsed.jsonl")
    if not parsed:
        raise FileNotFoundError(f"{out} has no parsed.jsonl: run `molly speaker eval` with an LLM first")
    rows = defaultdict(list)
    for row in parsed:
        key = (row["variant"], row["id"])
        if row["variant"] not in ("base", "finetuned") or not replies.get(key, "").strip():
            continue
        ask = plans[row["id"]]["turns"][-1].get("ask")
        for attr, value in row["parsed"].items():
            if ask in (attr, DESCRIBE):
                rows[attr].append({"id": row["id"], "variant": row["variant"], "attribute": attr,
                                   "reply": replies[key], "parser": value or "none"})  # fmt: skip
    rng = np.random.default_rng(seed)
    per = max(1, sample // max(1, len(rows)))
    chosen = [r for attr in sorted(rows) for r in (rng.permutation(rows[attr])[:per] if rows[attr] else [])]
    chosen = [chosen[i] for i in rng.permutation(len(chosen))]
    path = out / "audit.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        for r in chosen:
            options = ATTRIBUTES.get(r["attribute"])
            writer.writerow({**r, "options": "; ".join(options) if options else "(open)", "human": ""})
    return path


def kappa(a: list[str], b: list[str]) -> float | None:
    """Cohen's kappa of two raters' categorical labels."""
    n = len(a)
    if not n:
        return None
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[c] * cb[c] for c in ca) / n**2
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def score(out: str | Path) -> dict:
    out = Path(out)
    with (out / "audit.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["human"].strip()]
    if not rows:
        raise ValueError(f"{out / 'audit.csv'} has no `human` labels yet")
    norm = lambda v: v.strip().lower() or "none"
    by_attr = defaultdict(lambda: ([], []))
    for r in rows:
        by_attr[r["attribute"]][0].append(norm(r["parser"]))
        by_attr[r["attribute"]][1].append(norm(r["human"]))
    report = {
        attr: {
            "n": len(p),
            "agreement": float(np.mean([x == y for x, y in zip(p, h, strict=True)])),
            "kappa": kappa(p, h),
        }
        for attr, (p, h) in sorted(by_attr.items())
    }
    pooled_p = [f"{r['attribute']}={norm(r['parser'])}" for r in rows]
    pooled_h = [f"{r['attribute']}={norm(r['human'])}" for r in rows]
    report["pooled"] = {
        "n": len(rows),
        "agreement": float(np.mean([x == y for x, y in zip(pooled_p, pooled_h, strict=True)])),
        "kappa": kappa(pooled_p, pooled_h),
    }
    (out / "audit.json").write_text(json.dumps(report, indent=1))
    return report
