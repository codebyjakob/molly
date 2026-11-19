"""Voice profiles: one record per TEARS clip with normalized labels, acoustic measures and a
speaker-disjoint split (`profiles.jsonl`, written by `build_profiles`).

    labels      the corpus metadata in one vocabulary (`ATTRIBUTES`; TIMIT's race and EARS'
                ethnicity become `ethnicity`), plus `pitch` (tertile of the clip's median F0
                within its gender) and `rate` (tertile of syllables per second). `loudness` is
                drawn per example, when the user channel is rendered.
    transcript  Whisper's, which the voice-cloning TTS continues (it needs what was said)
    f0, rate    median F0 (Praat autocorrelation, two-pass range), syllables / s over the ASR
                word span
    split       by speaker: TIMIT's own test speakers, 20 EARS and 18 VoxCeleb2 speakers
                stratified by gender and age (TEARS' test clips are all in its train split)

The record keeps TEARS' `audio_path` as `clip` (`molly.speaker.corpora.clip_path` finds it).
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .corpora import CLIP_RATE, clip_path, corpus_of, extract_clips, load_tears, voxceleb2_genders

# Canonical values; tuples are ordered (ordinal attributes, scored with off-by-one accuracy too).
ATTRIBUTES: dict[str, tuple[str, ...] | None] = {
    "gender": ("male", "female", "non-binary"),
    "age": ("18-25", "26-35", "36-45", "46-55", "56-65", "66-75"),
    "ethnicity": ("white", "black", "hispanic", "asian", "american indian"),
    "nationality": None,  # open vocabulary
    "native_language": None,
    "dialect": (
        "New England",
        "Northern",
        "North Midland",
        "South Midland",
        "Southern",
        "New York City",
        "Western",
        "Army Brat",
    ),  # fmt: skip
    "height": ("< 5'", "5' - 5'3", "5'4 - 5'7", "5'8 - 5'11", "6' - 6'3", "6'4 - 6'7", "6'8 - 6'11"),
    "weight": tuple(f"{w} - {w + 20} lbs" for w in range(100, 300, 20)),
    "education": ("High School", "Associate Degree", "Bachelor's Degree", "Master's Degree", "Doctorate Degree"),
    "pitch": ("low", "medium", "high"),
    "rate": ("slow", "average", "fast"),
    "loudness": ("quiet", "normal", "loud"),
}
ORDINAL = {"age", "height", "weight", "education", "pitch", "rate", "loudness"}
MEASURED = ("pitch", "rate", "loudness")  # from the audio rather than the corpus metadata
# Scales whose neighbouring classes join into a wider one (`join`), by what separates their bounds:
# a listener unsure between two of them can still say "between 26 and 45".
RANGED = {"age": "-", "height": " - ", "weight": " - "}
# What a voice gives away for the moment rather than for good. A profile may carry these too;
# they are known where the corpus or the rendering says so (`state_labels`), never asked about
# with a template: open questions and tailored answers draw on them.
STATE: dict[str, tuple[str, ...]] = {
    "mood": ("neutral", "cheerful", "calm", "upset", "sad"),
    "manner": ("normal", "whispering"),
    "background": ("quiet", "noisy"),
    "room": ("dry", "echoey"),
}
_MOODS = {  # the emotions EARS' speakers were asked for (as its files spell them), coarsely
    "cheerful": "adoration amazement amusement cuteness desire extasy interest pride",
    "calm": "contentment relief serenity",
    "upset": "anger disgust distress fear pain",
    "sad": "sadness disappointment guilt embarassment",
    "neutral": "neutral",
}
_MOOD = {emotion: mood for mood, emotions in _MOODS.items() for emotion in emotions.split()}

_FIELDS = {"dialect_region": "dialect", "race": "ethnicity"}  # TEARS field -> attribute
_VALUES = {
    "non-binary / third gender": "non-binary",
    "white or caucasian": "white",
    "black or african american": "black",
    "hispanic or latino": "hispanic",
    "White": "white",
    "Black": "black",
    "Oriental": "asian",
    "Spanish-American": "hispanic",
    "Hispanic": "hispanic",
    "American Indian": "american indian",
    "Army Brat (moved around)": "Army Brat",
}
_MISSING = {None, "", "prefer not to answer", "Unknown"}


def normalize_labels(meta: dict) -> dict[str, str]:
    """TEARS speaker metadata -> `{attribute: canonical value}` (unknown / withheld dropped)."""
    labels = {}
    for field, value in meta.items():
        name = _FIELDS.get(field, field)
        if name in ATTRIBUTES and value not in _MISSING:
            value = _VALUES.get(value, value)
            labels[name] = value.lower() if name == "native_language" else value
    return labels


def join(attribute: str, low: str, high: str) -> str | None:
    """The class that spans the neighbouring classes `low` and `high` of a `RANGED` attribute
    ("26-35" and "36-45": "26-45"), or None where a class has no two bounds ("< 5'")."""
    sep = RANGED[attribute]
    if sep not in low or sep not in high:
        return None
    return low.split(sep)[0] + sep + high.split(sep, 1)[1]


def joined(attribute: str) -> dict[str, tuple[str, str]]:
    """Every joined class of `attribute` (`RANGED` ones; else none), with the two it spans."""
    values = ATTRIBUTES[attribute] if attribute in RANGED else ()
    pairs = {join(attribute, a, b): (a, b) for a, b in zip(values[:-1], values[1:], strict=True)}
    return {k: v for k, v in pairs.items() if k is not None}


def covers(attribute: str, said: str | None, value: str) -> bool:
    """Whether the class `said` (possibly a joined one) includes `value`."""
    return said == value or value in joined(attribute).get(said, ())


def state_labels(record: dict, plan: dict | None = None) -> dict[str, str]:
    """The `STATE` labels that are known for a clip (`record`) and, given the conversation's
    `plan`, for its channel. EARS names the emotion or style its speakers were asked for in the
    file name; TIMIT is read speech; VoxCeleb2's interviews carry no such label."""
    labels = {}
    if record["corpus"] == "ears":
        stem = Path(record["clip"]).stem
        emotion = re.match(r"emo_([a-z]+)_", stem)
        if emotion and emotion[1] in _MOOD:
            labels["mood"] = _MOOD[emotion[1]]
        elif re.search(r"_regular|freeform_speech", stem):
            labels["mood"] = "neutral"
        labels["manner"] = "whispering" if "whisper" in stem else "normal"
    elif record["corpus"] == "timit":
        labels |= {"mood": "neutral", "manner": "normal"}
    if plan is not None:
        labels["background"] = "noisy" if plan.get("noise") and plan["noise"]["snr"] < 20 else "quiet"
        labels["room"] = "echoey" if (plan.get("rt60") or 0) >= 0.4 else "dry"
    return labels


# ------------------------------------------------------------------------------------ measures
def syllables(word: str) -> int:
    """English syllable count from vowel groups (good to ~90%, plenty for rate tertiles)."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    n = len(re.findall(r"[aeiouy]+", w))
    if n > 1 and w.endswith("e") and not w.endswith(("le", "ee")):
        n -= 1  # silent final e
    return max(1, n)


def voicing(wav: np.ndarray, rate: int = CLIP_RATE) -> tuple[float | None, float]:
    """Median F0 over the voiced frames and the voiced span in seconds (first to last voiced
    frame): Praat autocorrelation pitch in two passes, the second with the speaker-adapted range
    0.75 * q15 .. 1.5 * q85 (Hirst's method). `(None, 0.0)` if barely voiced (e.g. whispered)."""
    import parselmouth

    sound = parselmouth.Sound(wav.astype(np.float64), rate)

    def track(floor: float, ceiling: float) -> np.ndarray:
        return sound.to_pitch_ac(time_step=0.01, pitch_floor=floor, pitch_ceiling=ceiling).selected_array["frequency"]

    f0 = track(50.0, 700.0)
    if (f0 > 0).sum() < 30:
        return None, 0.0
    q15, q85 = np.percentile(f0[f0 > 0], [15, 85])
    f0 = track(max(40.0, 0.75 * q15), 1.5 * q85)
    voiced = np.flatnonzero(f0 > 0)
    if len(voiced) < 30:
        return None, 0.0
    return float(np.median(f0[voiced])), (voiced[-1] - voiced[0] + 1) * 0.01


def _voicing_of(path: Path) -> tuple[float | None, float]:
    from ..audio import load_audio

    return voicing(load_audio(path, CLIP_RATE))


def measure(records: list[dict], root: Path, cache: Path, device: str = "cuda", batch: int = 256) -> None:
    """Fill `transcript`, `f0`, `rate`, `duration` of every record (cached per clip in `cache`).
    The speaking rate is the transcript's syllables over the voiced span."""
    from tqdm import tqdm

    from ..asr import ASR
    from ..audio import load_audio

    done = {}
    if cache.exists():
        done = {m["clip"]: m for m in map(json.loads, cache.read_text().splitlines())}
    todo = [r for r in records if r["clip"] not in done]
    if todo:
        asr = ASR(device=device)
        with cache.open("a") as out, ProcessPoolExecutor() as pool:
            for i in tqdm(range(0, len(todo), batch), desc="measuring clips", unit="batch"):
                chunk = todo[i : i + batch]
                paths = [clip_path(root, r["clip"]) for r in chunk]
                voicings = pool.map(_voicing_of, paths, chunksize=8)  # on the CPU, while Whisper runs
                wavs = [load_audio(p, CLIP_RATE) for p in paths]
                for r, wav, text, (f0, span) in zip(chunk, wavs, asr(wavs), voicings, strict=True):
                    words = text.split()
                    rate = sum(map(syllables, words)) / span if span >= 1.0 and len(words) >= 3 else None
                    m = {"clip": r["clip"], "transcript": text, "f0": f0, "rate": rate}
                    m["duration"] = len(wav) / CLIP_RATE
                    out.write(json.dumps(m) + "\n")
                    done[r["clip"]] = m
        del asr
    for r in records:
        r.update({k: v for k, v in done[r["clip"]].items() if k != "clip"})


# --------------------------------------------------------------------------------------- split
def _stratified(strata: dict[str, tuple], n: int, rng: np.random.Generator) -> set[str]:
    """`n` speakers with every stratum represented in proportion to its size (systematic
    sampling over the speakers ordered by stratum, shuffled within)."""
    order = sorted(strata, key=lambda s: (strata[s], rng.random()))
    return {order[i] for i in np.linspace(0, len(order) - 1, min(n, len(order))).round().astype(int)}


def assign_splits(records: list[dict], seed: int = 0, test: dict | None = None, dev_fraction: float = 0.05) -> None:
    test = test or {"ears": 20, "voxceleb2": 18}
    rng = np.random.default_rng(seed)
    speakers: dict[str, dict] = {}
    for r in records:
        speakers.setdefault(r["speaker"], {"corpus": r["corpus"], "labels": r["labels"], "test": "/test/" in r["clip"]})
    split: dict[str, str] = {}
    for corpus in sorted({s["corpus"] for s in speakers.values()}):
        group = {k: v for k, v in sorted(speakers.items()) if v["corpus"] == corpus}
        strata = {k: (v["labels"].get("gender", ""), v["labels"].get("age", "")) for k, v in group.items()}
        if corpus == "timit":  # TIMIT's own speaker-disjoint test set
            held = {k for k, v in group.items() if v["test"]}
        else:  # (at most a fifth of the speakers, for small pilot builds)
            held = _stratified(strata, min(test.get(corpus, 0), round(0.2 * len(group))), rng)
        rest = {k: strata[k] for k in group if k not in held}
        dev = _stratified(rest, max(1, round(dev_fraction * len(rest))), rng)
        split |= {k: "test" if k in held else "dev" if k in dev else "train" for k in group}
    for r in records:
        r["split"] = split[r["speaker"]]


def bin_measures(records: list[dict]) -> dict:
    """Add `pitch` / `rate` labels: tertiles over the train clips (pitch within gender, so it says
    something gender does not). Returns the thresholds."""
    train = [r for r in records if r["split"] == "train"]

    def tertiles(values: list[float]) -> list[float]:
        return np.percentile(values, [100 / 3, 200 / 3]).tolist()

    by_gender = defaultdict(list)
    for r in train:
        if r["f0"] is not None:
            by_gender[r["labels"].get("gender", "")].append(r["f0"])
    every = [f for fs in by_gender.values() for f in fs]
    pitch = {g: tertiles(fs if len(fs) >= 30 else every) for g, fs in by_gender.items()}
    rate = tertiles([r["rate"] for r in train if r["rate"] is not None])
    for r in records:
        g = r["labels"].get("gender", "")
        if r["f0"] is not None:
            r["labels"]["pitch"] = ATTRIBUTES["pitch"][int(np.searchsorted(pitch.get(g, tertiles(every)), r["f0"]))]
        if r["rate"] is not None:
            r["labels"]["rate"] = ATTRIBUTES["rate"][int(np.searchsorted(rate, r["rate"]))]
    return {"pitch_hz": pitch, "rate_syllables_per_s": rate}


# ------------------------------------------------------------------------------------- profiles
def build_profiles(
    root: str | Path,
    out: str | Path,
    max_clips: int = 40,
    max_speakers: int | None = None,
    seed: int = 0,
    device: str = "cuda",
    clips_only: bool = False,
) -> list[dict]:
    """TEARS -> `out/profiles.jsonl` (+ `profiles.meta.json`): pick up to `max_clips` clips per
    speaker (TIMIT has 10, all kept) and, for pilot runs, `max_speakers` speakers per corpus;
    extract, measure, split and bin. `clips_only`: extract and stop (nothing is written to `out`)."""
    root, out = Path(root), Path(out)
    rng = np.random.default_rng(seed)
    genders = voxceleb2_genders(root)
    by_speaker: dict[str, list[dict]] = defaultdict(list)
    for row in sorted(load_tears(), key=lambda r: r["audio_path"]):
        by_speaker[f"{corpus_of(row['audio_path'])}/{row['speaker']['id']}"].append(row)
    if max_speakers:
        chosen = []
        for corpus in sorted({s.split("/")[0] for s in by_speaker}):
            group = sorted(s for s in by_speaker if s.startswith(corpus + "/"))
            chosen += [group[i] for i in rng.choice(len(group), min(max_speakers, len(group)), replace=False)]
        by_speaker = {s: by_speaker[s] for s in chosen}
    records = []
    for speaker, rows in sorted(by_speaker.items()):
        picked = rows if len(rows) <= max_clips else [rows[i] for i in sorted(rng.choice(len(rows), max_clips, False))]
        for row in picked:
            labels = normalize_labels(row["speaker"])
            corpus = corpus_of(row["audio_path"])
            if corpus == "voxceleb2" and row["speaker"]["id"] in genders:
                labels.setdefault("gender", genders[row["speaker"]["id"]])
            records.append({"clip": row["audio_path"], "speaker": speaker, "corpus": corpus, "labels": labels})
    extract_clips(root, [r["clip"] for r in records])
    if clips_only:
        return records
    out.mkdir(parents=True, exist_ok=True)
    measure(records, root, out / "measures.jsonl", device)
    assign_splits(records, seed)
    meta = bin_measures(records)
    meta["speakers"] = dict(Counter(f"{r['corpus']}/{r['split']}" for r in {r["speaker"]: r for r in records}.values()))
    (out / "profiles.meta.json").write_text(json.dumps(meta, indent=1))
    with (out / "profiles.jsonl").open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)
    return records


def load_profiles(out: str | Path) -> list[dict]:
    return [json.loads(line) for line in (Path(out) / "profiles.jsonl").read_text().splitlines()]
