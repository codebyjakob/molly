"""Unit tests for Voice-V4 planning (`molly.speaker.v4`) and mechanistic interpretability (`molly.voice.interpret`)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch

from molly.config import PRESETS
from molly.lm import DuplexLM
from molly.speaker.plan import blocklist_hits
from molly.speaker.profiles import load_profiles
from molly.speaker.text import TextBank
from molly.speaker.v4 import (
    HEARABLE_ATTRS,
    PROMPTS_V4,
    UNHEARABLE_ATTRS,
    V4Planner,
    describe_v4_profile,
    plan_v4_eval,
)
from molly.voice.embedding import VoiceConfig, VoiceInput, attach_voice_
from molly.voice.interpret import ASPECT_SLICES_8, _layer_speaker_attn


def test_disjoint_prompt_banks() -> None:
    for dom, splits in PROMPTS_V4.items():
        tr, dv, te = set(splits["train"]), set(splits["dev"]), set(splits["test"])
        assert tr.isdisjoint(dv), f"{dom}: train/dev prompt overlap"
        assert tr.isdisjoint(te), f"{dom}: train/test prompt overlap"
        assert dv.isdisjoint(te), f"{dom}: dev/test prompt overlap"
    print("  [ok] disjoint prompt banks across all 8 domains")


def test_v4_planner_invariants() -> None:
    profiles = load_profiles("data/voice-v3/stage2")
    bank = TextBank.load("data/voice-v3/stage2/text.json")
    planner = V4Planner(profiles, bank, "train", seed=0)

    v = planner.voice_plans(100)
    assert len(v) == 100
    assert not blocklist_hits(v, {"expressiveness"}, kinds=("voice",))
    # Verify abstention share is cleanly bounded (~10%, never > 15%)
    abstain_n = sum(1 for p in v if p["turns"][-1].get("ask") in UNHEARABLE_ATTRS)
    assert 5 <= abstain_n <= 12, f"unexpected abstain count {abstain_n}"
    # Verify bundles never contain unhearable attributes
    for p in v:
        ask = p["turns"][-1].get("ask")
        if isinstance(ask, list):
            assert all(a in HEARABLE_ATTRS for a in ask), f"bundle mixed unhearable: {ask}"

    pa = planner.paraling_plans(60)
    assert len(pa) == 60
    assert not blocklist_hits(pa, {"expressiveness"}, kinds=("paraling",))

    per = planner.personalize_plans(30)
    assert len(per) == 60  # 30 matched pairs
    by_pair = {}
    for p in per:
        by_pair.setdefault(p["pair"], []).append(p)
        prof = p["turns"][-1]["personalize"]["profile"]
        assert describe_v4_profile(prof)
    assert all(len(g) == 2 for g in by_pair.values())
    for a, b in by_pair.values():
        assert a["turns"][-1]["say"] == b["turns"][-1]["say"], "matched pair must ask identical question"
        assert a["voice"] == b["voice"] and a["role"] == b["role"], "matched pair must share agent prompt"
    print("  [ok] V4Planner invariants (voice, paraling, personalize pairs, LAO clean)")


def test_v4_eval_suite_zero_leakage() -> None:
    profiles = load_profiles("data/voice-v3/stage2")
    train_dev_spks = {r["speaker"] for r in profiles if r["split"] != "test"}
    with tempfile.TemporaryDirectory() as td:
        plans = plan_v4_eval("data/voice-v3/stage2", td, seed=100)
        assert len(plans) == 646, len(plans)
        eval_spks = {p["speaker"] for p in plans} | {p["swap_speaker"] for p in plans if p.get("swap_speaker")}
        assert eval_spks.isdisjoint(train_dev_spks), "eval leaked train/dev speaker!"
        swaps = [p for p in plans if p["condition"] == "personalize_swap"]
        assert len(swaps) == 96, len(swaps)
        assert all(p.get("swap_clip") and p.get("swap_profile") for p in swaps)
        # Ensure unique IDs
        assert len({p["id"] for p in plans}) == len(plans)
    print("  [ok] VoicePersonalize-V4 eval suite (540 plans, 0 speaker leakage)")


def test_interpret_tiny() -> None:
    cfg = PRESETS["tiny"]()
    lm = DuplexLM(cfg)
    vcfg = VoiceConfig.parse("encoder=multitoken,tokens=8,inject=kv,kv_layers=1/3,kv_heads=2,depth=false")
    attach_voice_(lm, vcfg)
    B, T, Fdim = 2, 16, lm.voice.encoder.layout.size
    prompt = torch.zeros(B, dtype=torch.long)
    vi = VoiceInput(torch.randn(B, 2, Fdim), torch.tensor([[1, 8], [2, 10]]), torch.zeros(B, dtype=torch.long))
    ctx = lm.voice.context(vi, prompt, T, track=True)
    h = torch.randn(B, T, cfg.temporal.dim)
    probs = _layer_speaker_attn(lm.transformer.layers[1], h, ctx.kv(1))
    assert probs.shape == (B, cfg.temporal.num_heads, T, 9)
    assert torch.allclose(probs[:, :, 12, :].sum(-1), torch.ones(B, cfg.temporal.num_heads), atol=1e-5)
    assert torch.allclose(probs[:, :, 0, :].sum(-1), torch.zeros(B, cfg.temporal.num_heads), atol=1e-6)
    # Check aspect slices cover 0..8 cleanly
    covered = sorted(i for sl in ASPECT_SLICES_8.values() for i in range(*sl.indices(8)))
    assert covered == list(range(8))
    print("  [ok] interpret.py attention & aspect slices")


if __name__ == "__main__":
    test_disjoint_prompt_banks()
    test_v4_planner_invariants()
    test_v4_eval_suite_zero_leakage()
    test_interpret_tiny()
    print("ok")
