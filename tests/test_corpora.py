"""Other corpora (`molly.speaker.external`), clip facts (`molly.voice.clips`), the parser audit and
the planner's voice-aware options, on small synthetic corpora laid out as their publishers ship them.

    uv run python tests/test_corpora.py

Adapters must read each corpus's layout and labels into the manifest format (TEARS vocabulary where it
applies), the audit must keep held-out speakers out of training, imported corpora must be binned with
the TEARS edges and split by speaker, and clip facts must drop what an augmentation made untrue.
"""

import csv
import json
import tempfile
from pathlib import Path

import numpy as np

from molly.speaker import external
from molly.speaker.audit import kappa
from molly.speaker.profiles import bin_with, measure_edges


def _wav(path: Path, seconds: float = 0.5) -> None:
    import soundfile

    path.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(path, np.random.default_rng(0).standard_normal(int(seconds * 16_000)) * 0.1, 16_000)


def test_vctk() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "speaker-info.txt").write_text(
            "ID  AGE  GENDER  ACCENTS  REGION COMMENTS\np225  23  F    English    Southern  England\n"
            "p226  22  M    Scottish    Fife\np227  38  M    American\n"
        )
        for spk in ("p225", "p226", "p227"):
            _wav(root / "wav48_silence_trimmed" / spk / f"{spk}_001_mic1.flac")
            _wav(root / "wav48_silence_trimmed" / spk / f"{spk}_001_mic2.flac")
            (root / "txt" / spk).mkdir(parents=True)
            (root / "txt" / spk / f"{spk}_001.txt").write_text("Please call Stella.")
        items = list(external.vctk(root))
    assert len(items) == 3  # (one microphone)
    a, b, c = items
    assert a["labels"] == {
        "gender": "female",
        "age": "18-25",
        "nationality": "British",
        "native_language": "british english",
    }
    assert a["facts"]["accent"] == "You have an English accent." and "Southern England" in a["facts"]["region"]
    assert b["labels"]["nationality"] == "Scottish" and c["labels"]["age"] == "36-45"
    assert (
        a["clip"] == "vctk/p225/p225_001.wav"
        and a["speaker"] == "vctk/p225"
        and a["transcript"] == "Please call Stella."
    )


def test_l2arctic() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _wav(root / "LXC" / "wav" / "arctic_a0001.wav")
        (root / "LXC" / "transcript").mkdir(parents=True)
        (root / "LXC" / "transcript" / "arctic_a0001.txt").write_text("Author of the danger trail.")
        (item,) = external.l2arctic(root)
    assert item["labels"] == {"gender": "female", "native_language": "mandarin"}
    assert "Mandarin" in item["facts"]["accent"] and item["transcript"].startswith("Author")


def test_common_voice() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        header = ["client_id", "path", "sentence_id", "sentence", "sentence_domain", "up_votes", "down_votes", "age",
                  "gender", "accents", "variant", "locale", "segment"]  # fmt: skip
        rows = [
            ["a", "x1.mp3", "", "Hello there.", "", "2", "0", "twenties", "female_feminine", "United States English"],
            ["a", "x2.mp3", "", "Hi again.", "", "2", "0", "twenties", "female_feminine", "United States English"],
            ["b", "x3.mp3", "", "Teen.", "", "2", "0", "teens", "male_masculine", ""],
            ["c", "x4.mp3", "", "No gender.", "", "2", "0", "thirties", "", ""],
            ["d", "x5.mp3", "", "Mixed.", "", "2", "0", "forties", "male", "England English|Irish English"],
        ]
        with (root / "validated.tsv").open("w", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(header)
            w.writerows([r + ["", "en", ""] for r in rows])
        items = list(external.common_voice(root, max_clips=1))
    assert len(items) == 2  # (one clip of a; no teen; no unknown gender)
    a, d = items
    assert a["labels"] == {"gender": "female", "nationality": "American"} and "twenties" in a["facts"]["age"]
    assert d["labels"] == {"gender": "male"} and "accent" not in d["facts"]  # (two accents: neither is sure)
    assert a["audio"].endswith("clips/x1.mp3") and a["speaker"].startswith("commonvoice/")


def test_paraspeechcaps_and_librittsp() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        meta = root / "meta.jsonl"
        rows = [
            {"source": "ears", "relative_audio_path": "p001/emo_x.wav", "text_description": ["A man speaks warmly."],
             "speakerid": "p001", "gender": "male", "accent": None, "intrinsic_tags": ["warm", "deep"],
             "situational_tags": None, "transcription": "hi"},
            {"source": "emilia", "relative_audio_path": "EN/x.mp3", "text_description": ["A woman."],
             "speakerid": "EN_1", "gender": "female", "accent": "american", "intrinsic_tags": None,
             "situational_tags": ["whispered"], "transcription": "yo"},
            {"source": "expresso", "relative_audio_path": "e.wav", "text_description": [], "speakerid": "ex1",
             "gender": "female"},
        ]  # fmt: skip
        meta.write_text("".join(json.dumps(r) + "\n" for r in rows))
        items = list(external.paraspeechcaps(meta, {"ears": "/data/EARS", "emilia": "/data/emilia"}))
        assert [it["speaker"] for it in items] == ["ears/p001", "paraspeechcaps-emilia/EN_1"]
        assert items[0]["audio"] == "/data/EARS/p001/emo_x.wav" and items[0]["tags"] == ["warm", "deep"]
        assert items[1]["facts"]["accent"] == "You have an American accent." and items[1]["tags"] == ["whispered"]

        data = root / "data"
        data.mkdir()
        with (data / "metadata_w_style_prompt_tags_v230922.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["item_name", "spk_id", "gender", "pitch", "speaking_speed", "energy", "content_prompt",
                        "style_prompt_key", "invalid"])  # fmt: skip
            w.writerow(
                [
                    "84_121123_000007_000001",
                    "84",
                    "F",
                    "high",
                    "fast",
                    "normal",
                    "Hello.",
                    "F_p-high_s-fast_e-normal",
                    "0",
                ]
            )
            w.writerow(
                [
                    "84_121123_000008_000001",
                    "84",
                    "F",
                    "high",
                    "fast",
                    "normal",
                    "Bad.",
                    "F_p-high_s-fast_e-normal",
                    "1",
                ]
            )
        (data / "style_prompt_candidates_v230922.csv").write_text(
            "style_prompt_key,prompts\nF_p-high_s-fast_e-normal,A woman speaks fast;She talks quickly\n"
        )
        _wav(root / "LibriTTS_R" / "train-clean-100" / "84" / "121123" / "84_121123_000007_000001.wav")
        (item,) = external.librittsp(data, root / "LibriTTS_R")
    assert item["labels"] == {"gender": "female"} and set(item["facts"]) == {"pitch", "rate"}
    assert item["captions"] == ["A woman speaks fast", "She talks quickly"] and item["transcript"] == "Hello."


def test_audit_and_read_clip() -> None:
    profiles = [
        {"speaker": "ears/p001", "split": "test", "corpus": "ears"},
        {"speaker": "ears/p002", "split": "dev", "corpus": "ears"},
        {"speaker": "ears/p003", "split": "train", "corpus": "ears"},
    ]
    items = [{"speaker": s, "clip": s + "/x.wav"} for s in ("ears/p001", "ears/p002", "ears/p003", "vctk/p225")]
    kept = external.audit(items, profiles, root=None, screen=False)
    assert [(it["speaker"], it["split"]) for it in kept] == [  # (test and dev speakers dropped)
        ("ears/p003", "train"),
        ("vctk/p225", "train"),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        _wav(Path(tmp) / "a.wav", seconds=14.0)
        assert len(external.read_clip({"audio": str(Path(tmp) / "a.wav")})) == 10 * 16_000  # (at most 10 s)
        assert len(external.read_clip({"audio": str(Path(tmp) / "a.wav"), "start": 1.0, "end": 2.5})) == 24_000


def test_splits_and_bins() -> None:
    """New speakers split by speaker per corpus; pitch / rate binned with the TEARS edges, unchanged."""
    rng = np.random.default_rng(0)
    genders, f0s, rates = ["male"] * 40 + ["female"] * 40, rng.uniform(80, 250, 80), rng.uniform(3, 6, 80)
    tears = [
        {"corpus": "timit", "split": "train", "labels": {"gender": g}, "f0": float(f), "rate": float(r)}
        for g, f, r in zip(genders, f0s, rates, strict=True)
    ]
    edges = measure_edges(tears)
    new = [
        {"speaker": f"vctk/p{i}", "corpus": "vctk", "labels": {"gender": "male"}, "f0": 100.0, "rate": 9.0}
        for i in range(40)
    ]
    split = external.assign_new_splits(new, test=0.1, dev=0.05)
    assert sum(v == "test" for v in split.values()) == 4 and set(split.values()) == {"train", "dev", "test"}
    bin_with(new, edges)
    assert all(r["labels"]["rate"] == "fast" for r in new)
    assert measure_edges(tears) == edges  # (binning new clips never moves the edges)


def test_clip_facts() -> None:
    """An augmentation drops the facts it made untrue and recomputes pitch / rate (and the physical
    targets) from the shift; every fact can be said."""
    from molly.voice.clips import describe, dimensions, facts, physics_targets, sentence
    from molly.voice.physics import PHYS

    edges = {"pitch_hz": {"male": [100.0, 130.0]}, "pitch_all": [110.0, 170.0], "rate_syllables_per_s": [4.0, 5.0],
             "iqr": (1.0, 3.0)}  # fmt: skip
    item = {"clip": "ears_dataset_processed/train/p001/rainbow_01_fast_0_1.wav", "f0": 120.0, "rate": 4.5,
            "labels": {"gender": "male", "age": "26-35", "education": "Master's Degree"},
            "facts": {"accent": "You have an English accent.", "pitch": "Your voice is fairly low."},
            "tags": ["deep", "warm", "fast speed", "clean environment"],
            "captions": ["A man speaks fast."]}  # fmt: skip
    u = np.zeros(len(PHYS), np.float32)
    plain = facts(item, {"lufs": -20.0, "pitch": 0.0, "tempo": 1.0}, u, edges)
    assert plain["pitch"] == "medium" and plain["style"] == "fast" and plain["captions"]
    assert "education" not in plain  # (only what a voice carries)
    assert "pitch" not in plain["said"]  # (the measured label says it)
    shifted = facts(item, {"lufs": -20.0, "pitch": 3.0, "tempo": 1.2, "noise": {"kind": "pink", "snr": 10}}, u, edges)
    assert shifted["pitch"] == "high" and shifted["rate"] == "fast" and "style" not in shifted
    assert shifted["tags"] == ["warm"] and shifted["captions"] == []
    rng = np.random.default_rng(0)
    assert "said:accent" in dimensions(shifted) and describe(shifted, rng, edges)
    assert all(sentence(d, shifted, rng, edges) for d in dimensions(shifted))
    targets = physics_targets(item, {"lufs": -20.0, "pitch": 3.0, "tempo": 1.2}, u)
    assert abs(targets["f0_st"] - (12 * np.log2(1.2) + 3)) < 1e-6 and abs(targets["rate"] - 5.4) < 1e-6
    shift = physics_targets(item, {"lufs": -20.0, "pitch": 0.0, "tempo": 1.0, "view": "shift"}, u)
    assert shift["f0_st"] is None and shift["lufs"] is None and shift["f0_iqr_st"] == 0.0


def test_kappa() -> None:
    assert kappa(list("aabbcc"), list("aabbcc")) == 1.0
    assert abs(kappa(list("aabb"), list("abab"))) < 1e-9
    assert kappa([], []) is None


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
    print("ok")
