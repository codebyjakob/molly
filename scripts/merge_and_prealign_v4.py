"""Merge Voice-V4 pre-alignment clip shards with canonical TEARS edges, train M=8 & M=1 encoders,
and benchmark them head-to-head against the legacy voice-v3 MLP encoder on `data/speaker-v2`."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from molly.speaker.profiles import load_profiles, measure_edges
from molly.voice.clips import ClipsConfig, clip_items, facts, merge_updates, physics_targets, shift_facts
from molly.voice.embedding import VoiceConfig
from molly.voice.physics import PHYS
from molly.voice.prealign import PrealignConfig, prealign
from molly.voice.probe import probe


def merge_with_canonical_edges() -> None:
    out = Path("data/voice-v4/clips")
    if (out / "clips.json").exists() and (out / "clips.jsonl").exists():
        print(f"{out}: already merged, skipping merge")
        return
    cfg = ClipsConfig(
        data="data/voice-v4/clips_profiles",
        root=os.path.expanduser("~/xfer-v3/root"),
        out=str(out),
        shards=2,
    )
    items, _ = clip_items(cfg)
    full_profiles = load_profiles("data/voice-v3/stage2")
    edges = measure_edges(full_profiles)
    frontend_cfg = VoiceConfig.parse(cfg.voice).frontend
    store, records = merge_updates(out, frontend_cfg.name, frontend_cfg.layout.size, cfg.shards)
    by_clip = {it["clip"]: it for it in items}
    iqr = [r["u"][PHYS.index("f0_iqr_st")] for r in records if by_clip[r["clip"]]["split"] == "train"]
    edges["iqr"] = tuple(np.percentile(iqr, [100 / 3, 200 / 3]).tolist()) if iqr else (1.0, 3.0)
    rows = []
    for r in records:
        it, u = by_clip[r["clip"]], np.asarray(r["u"], np.float32)
        f = shift_facts(it, by_clip[r["aug"]["shift"]["partner"]], r["aug"], u, edges) if r["view"] == "shift" else facts(it, r["aug"], u, edges)
        rows.append(
            {
                "clip": it["clip"],
                "speaker": it["speaker"],
                "corpus": it.get("corpus"),
                "split": it["split"],
                "view": r["view"],
                "aug": r["aug"],
                "facts": f,
                "targets": physics_targets(it, r["aug"], u),
                "row": r["row"],
            }
        )
    with (out / "clips.jsonl").open("w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    info = {
        "config": {"data": cfg.data, "root": cfg.root, "shards": cfg.shards, "canonical_edges_from": "data/voice-v3/stage2"},
        "frontend": frontend_cfg.name,
        "store": os.path.relpath(store.path, out),
        "size": store.size,
        "rows": store.rows,
        "copies": len(rows),
        "edges": edges,
    }
    (out / "clips.json").write_text(json.dumps(info, indent=1))
    print(f"Merged {len(rows)} clip copies to {out} with canonical TEARS edges: {edges}", flush=True)


def run_prealign_and_probes() -> None:
    merge_with_canonical_edges()

    specs = {
        "v4_m8": (
            "runs/voice-v4/prealign",
            "encoder=multitoken,tokens=8,inject=kv,depth=false,branch_dropout=0.10",
        ),
        "v4_m1": (
            "runs/voice-v4/prealign_m1",
            "encoder=multitoken,tokens=1,inject=kv,depth=false,branch_dropout=0.10",
        ),
    }
    prealign_scores = {}
    for name, (out_dir, spec) in specs.items():
        enc_path = Path(out_dir) / "encoder.safetensors"
        shared_texts = Path("runs/voice-v4/prealign/texts.pt")
        target_texts = Path(out_dir) / "texts.pt"
        if shared_texts.exists() and not target_texts.exists() and shared_texts != target_texts:
            target_texts.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(shared_texts.resolve(), target_texts)
        if not enc_path.exists():
            print(f"\n=== Pre-aligning {name}: {spec} ===", flush=True)
            scores = prealign(
                PrealignConfig(
                    clips="data/voice-v4/clips",
                    out=out_dir,
                    voice=spec,
                    steps=4000,
                    batch_size=256,
                    lr=1e-3,
                    warmup=150,
                    phys_weight=0.30,
                    attr_weight=0.25,
                    tag_weight=0.30,
                    eval_every=1000,
                    log_every=200,
                    device="cuda",
                    seed=0,
                )
            )
            prealign_scores[name] = scores
        else:
            rep = json.loads((Path(out_dir) / "prealign.json").read_text())
            prealign_scores[name] = rep["history"][-1]

    # Head-to-head probe comparison on data/speaker-v2!
    print("\n=== Head-to-Head Linear Probes on data/speaker-v2 ===", flush=True)
    probe_results = {}
    candidates = {
        "legacy_v3_mlp": os.path.expanduser("~/xfer-v2/runs/voice-v3/prealign/encoder.safetensors"),
        "v4_m1": "runs/voice-v4/prealign_m1/encoder.safetensors",
        "v4_m8": "runs/voice-v4/prealign/encoder.safetensors",
    }
    for name, ckpt in candidates.items():
        if not Path(ckpt).exists():
            continue
        print(f"\n--- Probing {name} ({ckpt}) ---", flush=True)
        res = probe("data/speaker-v2", "", (1.0, 3.0, 10.0), ckpt)
        probe_results[name] = res

    summary = {"prealign_dev": prealign_scores, "speaker_v2_probes": probe_results}
    Path("runs/voice-v4/prealign_comparison.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved runs/voice-v4/prealign_comparison.json")


if __name__ == "__main__":
    run_prealign_and_probes()
