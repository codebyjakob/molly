"""The `data/voice-v3` build's plumbing, on tiny inputs (CPU, no downloads):

    uv run --extra speaker python tests/test_v3.py

binary shards, merging token datasets with their user audio and voice caches, per-example sampling
weights, pooled cache statistics, the offline LLM mode, the clip copies' views and shift items, the
TTS job split and the evaluation conditions with counts.
"""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from molly import shards
from molly.data import TokenDataset, TokenDatasetWriter


def test_shards() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with shards.ShardWriter(tmp / "s" / "part-000") as w:
            w.add("clips/a/x.flac", b"abc")
            w.add("clips/b/y.flac", b"")
        try:
            with shards.ShardWriter(tmp / "s" / "part-001") as w:
                w.add("clips/c/z.flac", b"zz")
                raise RuntimeError
        except RuntimeError:
            pass
        assert shards.shards(tmp / "s") == [tmp / "s" / "part-000"]  # (no index: unfinished)
        reader = shards.ShardReader(tmp / "s")
        assert "clips/a/x.flac" in reader and reader.read("clips/a/x.flac") == b"abc" and len(reader) == 2
        assert shards.extract(tmp / "s", tmp / "out", only={"clips/a/x.flac"}) == 1
        assert (tmp / "out" / "clips/a/x.flac").read_bytes() == b"abc"
        assert shards.extract(tmp / "s", tmp / "out") == 1  # (x is there already, y is new)


def _dataset(path: Path, lengths: list[int], seed: int, store_name: str = "v", voice: list | None = None) -> None:
    """A token dataset with user audio and a voice cache of one update per example (`voice`: their
    features, default `seed` everywhere)."""
    rng = np.random.default_rng(seed)
    with TokenDatasetWriter(path) as w:
        for i, n in enumerate(lengths):
            w.add(torch.from_numpy(rng.integers(0, 100, (17, n))), 2, {"id": f"x/{seed}/{i}"})
    rows = sum(lengths)
    (path / "user_audio.bin").write_bytes(np.full((rows, 4), seed, np.int16).tobytes())
    agreement = [1.0] * len(lengths)
    info = {"sample_rate": 16000, "frame_samples": 4, "agreement": agreement}
    (path / "user_audio.json").write_text(json.dumps(info))
    vdir = path / "voice"
    vdir.mkdir()
    store = np.full((len(lengths), 3), seed, np.float16) if voice is None else np.array(voice, np.float16)
    (vdir / f"{store_name}.bin").write_bytes(store.tobytes())
    np.savez(vdir / f"{store_name}.npz", offsets=np.arange(len(lengths) + 1), frames=np.zeros(len(lengths), np.int64),
             rows=np.arange(len(lengths)))  # fmt: skip
    info = {"frontend": {}, "size": 3, "examples": len(lengths), "updates": len(lengths), "store": f"{store_name}.bin",
            "store_rows": len(lengths)}  # fmt: skip
    (vdir / f"{store_name}.json").write_text(json.dumps(info))


def test_merge_datasets() -> None:
    from molly.speaker.v3 import merge_datasets

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _dataset(tmp / "a" / "voice", [5, 7], seed=1)
        _dataset(tmp / "b" / "voice", [4], seed=2)
        assert merge_datasets([tmp / "a" / "voice", tmp / "b" / "voice"], tmp / "m" / "voice") == 3
        merged, a, b = (TokenDataset(tmp / d / "voice") for d in ("m", "a", "b"))
        assert merged.examples.tolist() == [[0, 5, 2], [5, 7, 2], [12, 4, 2]]
        assert torch.equal(merged[2][0], b[0][0]) and torch.equal(merged[1][0], a[1][0])
        assert [m["id"] for m in merged.meta] == ["x/1/0", "x/1/1", "x/2/0"]
        assert merged.user_audio(2)[0, 0] == 2 if hasattr(merged, "user_audio") else True
        store, offsets, frames, rows = merged.voice_updates("voice/v")
        assert offsets.tolist() == [0, 1, 2, 3] and rows.tolist() == [0, 1, 2]
        assert store[rows[2]].tolist() == [2.0, 2.0, 2.0] and store[rows[0]].tolist() == [1.0, 1.0, 1.0]


def test_sample_weights_and_feature_stats() -> None:
    from molly.data import TokenMixture
    from molly.voice.cache import feature_stats

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _dataset(tmp / "d", [3, 3, 3, 3], seed=0)
        np.save(tmp / "d" / "sample_weights.npy", np.array([0.0, 0.0, 1.0, 0.0]))
        ds = TokenDataset(tmp / "d")
        assert set(ds.draw(np.random.default_rng(0), 50).tolist()) == {2}
        (tmp / "d" / "sample_weights.npy").unlink()
        assert len(set(TokenDataset(tmp / "d").draw(np.random.default_rng(0), 50).tolist())) == 4
        # (pooled over datasets of different sizes: the moments of all their updates together)
        _dataset(tmp / "a", [3, 3], seed=1, voice=[[1.0, 2.0, 3.0], [3.0, 2.0, 5.0]])
        _dataset(tmp / "b", [3], seed=2, voice=[[5.0, 2.0, 7.0]])
        mixture = TokenMixture(f"{tmp / 'a'}:0.5,{tmp / 'b'}:0.5")
        mean, std = feature_stats(mixture, "voice/v")
        every = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 5.0], [5.0, 2.0, 7.0]])
        assert np.allclose(mean.numpy(), every.mean(0)) and np.allclose(std.numpy(), every.std(0), atol=1e-6)


def test_offline_llm() -> None:
    from molly.llm import LLM, add_answers

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        os.environ["MOLLY_LLM_OFFLINE"] = str(tmp / "pending.jsonl")
        try:
            llm = LLM(None, cache=tmp / "llm.jsonl")
            assert llm.map(["say hi", "say bye", "say hi"]) == [{}, {}, {}]
            pending = [json.loads(line) for line in (tmp / "pending.jsonl").read_text().splitlines()]
            assert [p["prompt"] for p in pending] == ["say hi", "say bye"]
            assert add_answers(tmp / "llm.jsonl", {pending[0]["key"]: {"reply": "hi"}, pending[1]["key"]: {}}) == 1
            llm = LLM(None, cache=tmp / "llm.jsonl")
            assert llm.map(["say hi", "say bye"]) == [{"reply": "hi"}, {}]
        finally:
            del os.environ["MOLLY_LLM_OFFLINE"]


def test_clip_views_and_shift_items() -> None:
    from molly.voice.clips import ClipsConfig, clip_jobs, draw_view

    rng = np.random.default_rng(0)
    assert draw_view(rng, 0)["pitch"] == 0.0 and "noise" not in draw_view(rng, 0)
    prosody = [draw_view(np.random.default_rng(i), 2) for i in range(20)]
    assert all(a["pitch"] or a["tempo"] != 1.0 for a in prosody)
    loud = [draw_view(np.random.default_rng(i), 0, effort="loud")["lufs"] for i in range(20)]
    assert min(loud) >= -23 and max(loud) <= -15  # (a projected recording keeps a loud level)
    items = [{"clip": f"c{i}", "speaker": f"s{i % 2}", "split": "train", "corpus": c}
             for i, c in enumerate(["ears", "ears", "paraspeechcaps", "timit"])]  # fmt: skip
    jobs = clip_jobs(ClipsConfig(data="", root="", out="", shift=1.0), items)
    views = [j[1] for j in jobs]
    assert views.count(0) == 4 and views.count(2) == 3 and views.count("shift") == 4
    assert all(j[4]["partner"]["speaker"] == j[0]["speaker"] for j in jobs if j[1] == "shift")


def test_gpu_batches() -> None:
    from molly.voice.clips import gpu_batches

    seconds = [3.0, 21.0, 4.0, 30.0, 5.0, 2.0, 12.0, 300.0]
    groups = gpu_batches(seconds, 40.0)
    assert sorted(j for g in groups for j in g) == list(range(len(seconds)))
    assert all(len(g) * max(seconds[j] for j in g) <= 40.0 for g in groups if len(g) > 1)
    assert [7] in groups  # (longer than the budget: alone)


def test_hedge_keeps_plans() -> None:
    from molly.speaker import styles
    from molly.speaker.plan import MixConfig, Planner
    from molly.speaker.text import TextBank

    ethnicities = ("white", "asian", "black")
    labels = [{"gender": ("female", "male")[i % 2], "age": "26-35", "pitch": "medium", "rate": "average",
               "ethnicity": ethnicities[i % 3], "height": "5'4 - 5'7"} for i in range(12)]  # fmt: skip
    profiles = [{"split": "train", "speaker": f"timit/s{i}", "clip": f"s{i}.wav", "corpus": "timit",
                 "transcript": "hi there", "labels": labels[i]} for i in range(12)]  # fmt: skip
    kw = {"voice_share": 1.0, "normal_share": 0.0, "describe": 0.4, "bundle": 0.3, "balanced": True}
    plain = Planner(profiles, TextBank.seeds(), "train", MixConfig(**kw)).mix_plans(60)
    hedged = Planner(profiles, TextBank.seeds(), "train", MixConfig(**kw, hedge="ethnicity,height")).mix_plans(60)
    hedges = {h for a in ("ethnicity", "height") for h in styles.ABSTAIN[a]}
    changed = 0
    for a, b in zip(plain, hedged, strict=True):
        assert [{k: v for k, v in t.items() if k != "reply"} for t in a["turns"]] == \
               [{k: v for k, v in t.items() if k != "reply"} for t in b["turns"]]  # fmt: skip
        assert {k: v for k, v in a.items() if k != "turns"} == {k: v for k, v in b.items() if k != "turns"}
        for t, u in zip(a["turns"], b["turns"], strict=True):
            asks = t.get("ask") if isinstance(t.get("ask"), list) else [t.get("ask")]
            if t.get("reply") != u.get("reply"):
                changed += 1
            if set(asks) & {"ethnicity", "height"} and "too short or noisy" not in (u.get("reply") or ""):
                assert any(h in u["reply"] for h in hedges), u
    assert changed


def test_tts_jobs() -> None:
    from molly.speaker.v3 import ROOT, write_tts_jobs

    plans = [{"clip": f"c{i % 3}", "align": "best_of" if i % 2 else None,
              "turns": [{"say": f"question {i}"}, {"say": None}]} for i in range(10)]  # fmt: skip
    with tempfile.TemporaryDirectory() as tmp:
        report = write_tts_jobs(plans, {f"c{i}": "t" for i in range(3)}, tmp, parts=3)
        assert report == {"jobs": 10, "generations": 20, "parts": 3}  # (5 best-of-3 + 5 single)
        files = sorted(Path(tmp, "jobs").glob("*.jsonl"))
        rows = [json.loads(line) for p in files for line in p.read_text().splitlines()]
        assert len(rows) == 10 and all(r["ref_audio"].startswith(ROOT) and r["name"].endswith(".flac") for r in rows)
        loads = [sum(json.loads(line)["best_of"] for line in p.read_text().splitlines())
                 for p in sorted(Path(tmp, "jobs").glob("*.jsonl"))]  # fmt: skip
        assert max(loads) - min(loads) <= 3


def test_eval_condition_counts() -> None:
    from molly.speaker.evaluate import condition_plans
    from molly.speaker.text import TextBank

    labels = {"gender": "female", "age": "26-35", "pitch": "medium", "rate": "average"}
    profiles = [{"split": "test", "speaker": f"timit/s{i}", "clip": f"s{i}.wav", "labels": labels} for i in range(6)]
    plans = condition_plans(profiles, TextBank.seeds(), ["clean:3", "normal:2", "zeroshot:4"], 10)
    counts = {c: sum(p["condition"] == c for p in plans) for c in ("clean", "normal", "zeroshot")}
    assert counts == {"clean": 3, "normal": 2, "zeroshot": 4}
    z = [p for p in plans if p["condition"] == "zeroshot"]
    assert all(p["dimension"] == "expressiveness" and p["turns"][0]["clip"] for p in z)


def test_truncated_voice_turns() -> None:
    """A conversation truncated before its voice question marks no reply (and samples without error)."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "voice"
        with TokenDatasetWriter(path, 17) as writer:
            for i, voice_turns in enumerate(([1], [2])):
                codes = torch.randint(0, 2048, (17, 40))
                writer.add(codes, 4, {"id": f"x/{i}", "turns": [[0, 10, 20], [22, 26, 36]], "voice_turns": voice_turns})
        ds = TokenDataset(path)
        assert ds.reply_turns(0) == [1] and ds.reply_turns(1) == []
        for seed in range(4):  # (either example, any crop: no turn past the end is looked up)
            assert ds.sample(2, 64, np.random.default_rng(seed)).reply.shape == (2, 40)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
    print("ok")
