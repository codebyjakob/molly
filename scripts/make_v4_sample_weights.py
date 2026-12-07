"""Build `sample_weights.npy` for `data/voice-v4/tokens/train/voice` to balance unhearable abstention.

Upsamples the 80 unhearable-trait abstention dialogues (weight, height, ethnicity, education) by
`--unhearable-weight` (default 2.5x) so effective abstention share inside `voice` is ~18% (~5% of all
training steps) — eliminating `other_trait` confabulation on unhearable traits without causing refusal
spillover onto hearable attributes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

UNHEARABLE_ASKS = {"weight", "height", "ethnicity", "education"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans", type=str, default="data/voice-v4/plans/train.jsonl")
    ap.add_argument("--voice-dir", type=str, default="data/voice-v4/tokens/train/voice")
    ap.add_argument("--unhearable-weight", type=float, default=2.5)
    ap.add_argument("--degraded-weight", type=float, default=1.5)
    args = ap.parse_args()

    voice_dir = Path(args.voice_dir)
    idx = json.loads((voice_dir / "index.json").read_text())
    meta = idx.get("meta", [])
    plans = {}
    for line in Path(args.plans).read_text().splitlines():
        if line.strip():
            p = json.loads(line)
            if p.get("kind") == "voice":
                plans[p["id"]] = p

    weights = np.ones(len(meta), dtype=np.float64)
    abstain = np.zeros(len(meta), dtype=bool)
    n_unhearable = 0
    n_degraded = 0
    n_abstain_mask = 0
    for i, m in enumerate(meta):
        p = plans.get(m.get("id"))
        if not p:
            continue
        turns = p.get("turns", [])
        asks = {str(t.get("ask")) for t in turns if t.get("ask")}
        noise = p.get("noise")
        snr = noise.get("snr") if isinstance(noise, dict) else noise
        has_trim = any(t.get("trim") is not None for t in turns)
        if asks & UNHEARABLE_ASKS:
            weights[i] = args.unhearable_weight
            abstain[i] = True
            n_unhearable += 1
        elif snr is not None and float(snr) <= 0.0:
            weights[i] = args.degraded_weight
            abstain[i] = True
            n_degraded += 1
        elif (snr is not None and float(snr) <= 3.5) or has_trim:
            # Degraded abstention dialogues (SNR 0-3 dB or 0.8-1.2s trim): keep sample weight unchanged
            # for controlled comparability, but mark in `abstain_mask.npy` so `_swap` does not penalize abstaining.
            abstain[i] = True
        if abstain[i]:
            n_abstain_mask += 1

    out = voice_dir / "sample_weights.npy"
    np.save(out, weights)
    abstain_out = voice_dir / "abstain_mask.npy"
    np.save(abstain_out, abstain)
    share_u = weights[weights == args.unhearable_weight].sum() / weights.sum() if n_unhearable else 0.0
    print(
        f"Wrote {out} and {abstain_out}: n={len(weights)}, unhearable={n_unhearable} "
        f"({args.unhearable_weight}x -> {share_u:.1%} share), degraded_w={n_degraded} ({args.degraded_weight}x), "
        f"abstain_mask={n_abstain_mask}"
    )


if __name__ == "__main__":
    main()
