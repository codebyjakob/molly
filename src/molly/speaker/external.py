"""Other corpora for the voice data: manifests, the contamination audit, and import into a build.

TEARS is 93% American English and 90% white, and some attributes come from one corpus only (dialect
and education: TIMIT; weight and native language: EARS; nationality: VoxCeleb2), so a model can
learn the corpus instead of the voice. Other corpora break that up. Each adapter turns a corpus
directory (as its publisher ships it) into a **manifest**, JSON lines with one clip per line:

    audio       the audio file (anything soundfile reads; else ffmpeg decodes it)
    clip        the clip's id: a build keeps it at `<root>/clips/<clip>.flac` (16 kHz)
    speaker     "<corpus>/<id>"; TEARS speakers keep their TEARS id (ears/p001, voxceleb2/id00017)
    corpus      vctk, l2arctic, commonvoice, paraspeechcaps, librittsp
    labels      TEARS-vocabulary labels it verifiably carries (gender, age range, nationality,
                native_language), which voice questions ask about
    facts       verified facts in the agent's words, by dimension ({"accent": "You have a Scottish
                accent."}): pre-alignment's descriptions (`molly voice clips`)
    tags        style tags (ParaSpeechCaps, LibriTTS-P): pre-alignment's descriptions
    captions    third-person style captions: pre-alignment's descriptions (rewritten by a text LLM)
    transcript  what is said, if the corpus gives it
    start, end  seconds to keep (optional)

Adapters (`ADAPTERS`; `molly speaker manifest <corpus> --path ... --out m.jsonl`):

    vctk            VCTK 0.92: `speaker-info.txt` (ID AGE GENDER ACCENTS REGION), audio in
                    `wav48_silence_trimmed/<id>/*_mic1.flac` (or `wav48/<id>/*.wav`), text in `txt/`
    l2arctic        L2-ARCTIC: `<SPEAKER>/wav/*.wav`, `<SPEAKER>/transcript/*.txt`; L1 and gender of
                    its 24 speakers from its documentation
    commonvoice     Common Voice (English): `validated.tsv` (client_id, path, sentence, age, gender,
                    accents), `clips/*.mp3`; speakers who gave a gender and an age of 20 or more
    paraspeechcaps  ParaSpeechCaps: its parquet / CSV / JSON-lines metadata (source,
                    relative_audio_path, text_description, intrinsic_tags, situational_tags, speakerid,
                    gender, accent, transcription), audio under one directory per source
                    (`--source ears=/data/EARS ...`)
    librittsp       LibriTTS-P: `metadata_w_style_prompt_tags_v230922.csv` (+ the style prompt
                    candidates), audio from LibriTTS-R (`--audio`), found by utterance id

The corpora are not on this machine; each adapter checks the columns it reads and fails with the
file and the column it misses rather than guessing.

`audit` keeps held-out speakers out of training: a manifest speaker who is a TEARS speaker takes
their TEARS split (test: dropped); then, with the `ecapa` extra, any clip whose ECAPA embedding has
cosine > 0.65 to a TEARS test or dev speaker's mean is dropped.

`import_corpus` (`molly speaker import`) adds a manifest to a build for stage 2: clips cut and
written next to the TEARS clips, measured (Whisper transcript for the voice clone, F0, speaking
rate), split by speaker (stratified by gender and age, per corpus) and binned into pitch / rate
tertiles with the TEARS edges, which they never move. The planner then draws them like any TEARS
clip; evaluation stays on the TEARS test speakers unless told otherwise.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

from .corpora import CLIP_RATE, clip_path
from .profiles import ATTRIBUTES, TEARS_CORPORA, bin_with, load_profiles, measure_edges

MAX_SECONDS = 10.0  # longest clip kept (TEARS clips are at most 10 s)


# ------------------------------------------------------------------------------------- helpers
def _age_range(age: int) -> str | None:
    """A TEARS age range (`ATTRIBUTES["age"]`) of an age in years."""
    for value in ATTRIBUTES["age"]:
        lo, hi = (int(v) for v in value.split("-"))
        if lo <= age <= hi:
            return value
    return None


def _article(phrase: str) -> str:
    return ("an " if phrase[:1].lower() in "aeiou" else "a ") + phrase


def _need(row: dict, columns: Iterable[str], where: str) -> None:
    if missing := [c for c in columns if c not in row]:
        raise ValueError(f"{where} lacks the column(s) {', '.join(missing)} (it has: {', '.join(row)})")


def _id(*parts: str) -> str:
    return "/".join(p.strip("/") for p in parts)


def read_manifest(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_manifest(items: Iterable[dict], path: str | Path) -> int:
    n = 0
    with Path(path).open("w") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            n += 1
    return n


# ------------------------------------------------------------------------------------------ VCTK
VCTK_NATIONALITY = {
    "English": "British", "Scottish": "Scottish", "Welsh": "Welsh", "NorthernIrish": "Northern Irish",
    "Irish": "Irish", "American": "American", "Canadian": "Canadian", "SouthAfrican": "South African",
    "Australian": "Australian", "NewZealand": "New Zealander", "Indian": "Indian",
}  # fmt: skip
VCTK_ACCENT = {"NorthernIrish": "Northern Irish", "SouthAfrican": "South African", "NewZealand": "New Zealand"}
VCTK_NATIVE = {"American": "american english", **dict.fromkeys(("English", "Scottish", "Welsh"), "british english")}


def _vctk_audio(dirs: list[Path], speaker: str) -> list[Path]:
    """A VCTK speaker's recordings: the first microphone of 0.92's FLACs, else the older WAVs."""
    for d in dirs:
        for pattern in ("*_mic1.flac", "*.wav"):
            if found := sorted((d / speaker).glob(pattern)):
                return found
    return []


def vctk(path: str | Path) -> Iterator[dict]:
    root = Path(path)
    info = root / "speaker-info.txt"
    if not info.exists():
        raise FileNotFoundError(f"{info} (VCTK's speaker table) is missing")
    lines = [line.split() for line in info.read_text().splitlines() if line.strip()]
    header = [h.upper() for h in lines[0]]
    if header[:4] != ["ID", "AGE", "GENDER", "ACCENTS"]:
        raise ValueError(f"{info}: expected the columns ID AGE GENDER ACCENTS (REGION), got {lines[0]}")
    audio_dirs = [root / "wav48_silence_trimmed", root / "wav48"]
    for fields in lines[1:]:
        spk = fields[0] if fields[0].startswith("p") else f"p{fields[0]}"
        age, gender, accent, region = fields[1], fields[2].upper(), fields[3], " ".join(fields[4:]).strip("()")
        labels = {"gender": {"F": "female", "M": "male"}.get(gender)}
        if age.isdigit():
            labels["age"] = _age_range(int(age))
        labels["nationality"] = VCTK_NATIONALITY.get(accent)
        labels["native_language"] = VCTK_NATIVE.get(accent)
        labels = {k: v for k, v in labels.items() if v}
        name = VCTK_ACCENT.get(accent, accent)
        facts = {"accent": f"You have {_article(name)} accent."}
        if region and region.lower() not in ("unknown", "n/a"):
            facts["region"] = f"You sound like you might be from {region}."
        wavs = _vctk_audio(audio_dirs, spk)
        for wav in wavs:
            utt = wav.stem.removesuffix("_mic1").removesuffix("_mic2")
            text = root / "txt" / spk / f"{utt}.txt"
            item = {"audio": str(wav), "clip": _id("vctk", spk, utt + ".wav"), "speaker": _id("vctk", spk)}
            item |= {"corpus": "vctk", "labels": labels, "facts": facts}
            if text.exists():
                item["transcript"] = text.read_text().strip()
            yield item


# ------------------------------------------------------------------------------------- L2-ARCTIC
L2ARCTIC = {  # speaker: (L1, gender), from the corpus documentation
    "ABA": ("arabic", "male"), "SKA": ("arabic", "female"), "YBAA": ("arabic", "male"), "ZHAA": ("arabic", "female"),
    "BWC": ("mandarin", "male"), "LXC": ("mandarin", "female"), "NCC": ("mandarin", "female"),
    "TXHC": ("mandarin", "male"), "ASI": ("hindi", "male"), "RRBI": ("hindi", "male"), "SVBI": ("hindi", "female"),
    "TNI": ("hindi", "female"), "HJK": ("korean", "female"), "HKK": ("korean", "male"), "YDCK": ("korean", "female"),
    "YKWK": ("korean", "male"), "EBVS": ("spanish", "male"), "ERMS": ("spanish", "male"),
    "MBMPS": ("spanish", "female"), "NJS": ("spanish", "female"), "HQTV": ("vietnamese", "male"),
    "PNV": ("vietnamese", "female"), "THV": ("vietnamese", "female"), "TLV": ("vietnamese", "male"),
}  # fmt: skip


def l2arctic(path: str | Path) -> Iterator[dict]:
    root = Path(path)
    found = [s for s in L2ARCTIC if (root / s / "wav").is_dir()]
    if not found:
        raise FileNotFoundError(f"{root} has none of the L2-ARCTIC speaker folders (<SPEAKER>/wav)")
    for spk in found:
        l1, gender = L2ARCTIC[spk]
        labels = {"gender": gender, "native_language": l1}
        facts = {"accent": f"You sound like a native {l1.title()} speaker speaking English."}
        for wav in sorted((root / spk / "wav").glob("*.wav")):
            item = {"audio": str(wav), "clip": _id("l2arctic", spk, wav.name), "speaker": _id("l2arctic", spk)}
            item |= {"corpus": "l2arctic", "labels": labels, "facts": facts}
            text = root / spk / "transcript" / f"{wav.stem}.txt"
            if text.exists():
                item["transcript"] = text.read_text().strip()
            yield item


# ---------------------------------------------------------------------------------- Common Voice
CV_GENDER = {"male": "male", "male_masculine": "male", "female": "female", "female_feminine": "female"}
CV_DECADES = ("twenties", "thirties", "forties", "fifties", "sixties", "seventies", "eighties", "nineties")
CV_ACCENTS = {  # accent selection: (nationality label or None, how the agent says it)
    "United States English": ("American", "an American accent"),
    "England English": ("British", "an English accent"),
    "Canadian English": ("Canadian", "a Canadian accent"),
    "Australian English": ("Australian", "an Australian accent"),
    "Scottish English": ("Scottish", "a Scottish accent"),
    "Irish English": ("Irish", "an Irish accent"),
    "Welsh English": ("Welsh", "a Welsh accent"),
    "New Zealand English": ("New Zealander", "a New Zealand accent"),
    "India and South Asia (India, Pakistan, Sri Lanka)": (None, "a South Asian English accent"),
    "Southern African (South Africa, Zimbabwe, Namibia)": (None, "a Southern African accent"),
    "Filipino": ("Filipino", "a Filipino English accent"),
    "Hong Kong English": (None, "a Hong Kong English accent"),
    "Singaporean English": ("Singaporean", "a Singaporean English accent"),
    "Malaysian English": ("Malaysian", "a Malaysian English accent"),
    "West Indies and Bermuda (Bahamas, Bermuda, Jamaica, Trinidad)": (None, "a Caribbean accent"),
}


def common_voice(path: str | Path, max_clips: int = 20) -> Iterator[dict]:
    """Speakers who gave a gender and an age of 20 or more (teens may be minors); at most `max_clips`
    clips each. Age decades are facts only: they do not map onto the TEARS age ranges."""
    root = Path(path)
    table = root / "validated.tsv"
    if not table.exists():
        raise FileNotFoundError(f"{table} (Common Voice's validated clips) is missing")
    per_speaker: Counter = Counter()
    with table.open(newline="") as f:
        reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        for i, row in enumerate(reader):
            if i == 0:
                _need(row, ("client_id", "path", "sentence", "age", "gender", "accents"), str(table))
            gender, age = CV_GENDER.get(row["gender"] or ""), row["age"] or ""
            if gender is None or age not in CV_DECADES or per_speaker[row["client_id"]] >= max_clips:
                continue
            per_speaker[row["client_id"]] += 1
            labels, facts = {"gender": gender}, {"age": f"You sound like you're in your {age}."}
            accents = [a.strip() for a in (row["accents"] or "").split("|") if a.strip()]
            if len(accents) == 1 and accents[0] in CV_ACCENTS:
                nationality, said = CV_ACCENTS[accents[0]]
                facts["accent"] = f"You have {said}."
                if nationality:
                    labels["nationality"] = nationality
            spk = hashlib.sha1(row["client_id"].encode()).hexdigest()[:16]
            name = Path(row["path"]).name
            audio = root / "clips" / name
            item = {"audio": str(audio), "clip": _id("commonvoice", spk, Path(name).stem + ".wav")}
            item |= {"speaker": _id("commonvoice", spk), "corpus": "commonvoice", "labels": labels, "facts": facts}
            yield item | {"transcript": row["sentence"]}


# -------------------------------------------------------------------------------- ParaSpeechCaps
def _rows(path: Path) -> Iterator[dict]:
    if path.is_dir():
        for p in sorted(path.iterdir()):
            if p.suffix in (".parquet", ".csv", ".jsonl", ".json"):
                yield from _rows(p)
        return
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches(batch_size=4096):
            yield from batch.to_pylist()
    elif path.suffix == ".csv":
        with path.open(newline="") as f:
            yield from csv.DictReader(f)
    else:
        for line in path.read_text().splitlines():
            if line.strip():
                yield json.loads(line)


def _listed(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = value.strip()
        if value.startswith("["):
            return [str(v) for v in json.loads(value.replace("'", '"'))]
        return [v.strip() for v in value.split(",") if v.strip()]
    return [str(v) for v in value]


def _speaker_id(source: str, speaker: str) -> str:
    """TEARS ids for the TEARS corpora's speakers (the audit maps them to their split)."""
    source = source.lower()
    if source == "ears" and re.fullmatch(r"p\d{3}", speaker):
        return _id("ears", speaker)
    if source.startswith("voxceleb") and re.fullmatch(r"id\d{5}", speaker):
        return _id("voxceleb2", speaker)
    return _id(f"paraspeechcaps-{source}", speaker)


def paraspeechcaps(path: str | Path, sources: dict[str, str], max_clips: int = 20) -> Iterator[dict]:
    """`path`: the metadata (a file or a directory of them); `sources`: audio root per `source` value
    (rows of other sources are skipped)."""
    per_speaker: Counter = Counter()
    sources = {k.lower(): v for k, v in sources.items()}
    for i, row in enumerate(_rows(Path(path))):
        if i == 0:
            needed = ("source", "relative_audio_path", "text_description", "speakerid", "gender")
            _need(row, needed, str(path))
        source = str(row["source"]).lower()
        if source not in sources:
            continue
        speaker = _speaker_id(source, str(row["speakerid"]))
        if per_speaker[speaker] >= max_clips:
            continue
        per_speaker[speaker] += 1
        rel = str(row["relative_audio_path"])
        labels = {"gender": row["gender"]} if row.get("gender") in ("male", "female") else {}
        facts = {}
        if row.get("accent"):
            facts["accent"] = f"You have {_article(str(row['accent']).title())} accent."
        tags = _listed(row.get("intrinsic_tags")) + _listed(row.get("situational_tags"))
        item = {"audio": str(Path(sources[source]) / rel), "clip": _id("paraspeechcaps", source, rel)}
        item |= {"speaker": speaker, "corpus": "paraspeechcaps", "labels": labels, "facts": facts, "tags": tags}
        item["captions"] = _listed(row["text_description"])
        if row.get("transcription"):
            item["transcript"] = str(row["transcription"])
        yield item


# ------------------------------------------------------------------------------------ LibriTTS-P
LIBRITTSP_LEVELS = {
    "p": {"low": "Your voice is fairly low.", "high": "Your voice is fairly high."},
    "s": {"slow": "You speak slowly.", "fast": "You speak quickly."},
    "e": {"low": "You sound low-energy and calm.", "high": "You sound energetic."},
}


def librittsp(path: str | Path, audio: str | Path, max_clips: int = 20) -> Iterator[dict]:
    """`path`: LibriTTS-P's `data/` directory; `audio`: the LibriTTS-R root (utterances found by id)."""
    data = Path(path)
    meta = data / "metadata_w_style_prompt_tags_v230922.csv"
    if not meta.exists():
        raise FileNotFoundError(f"{meta} (LibriTTS-P's style metadata) is missing")
    excluded = set()
    for name in ("excluded_spk_list.txt", "unannotated_spk_list.txt"):
        if (data / name).exists():
            excluded |= {line.strip() for line in (data / name).read_text().splitlines() if line.strip()}
    prompts: dict[str, list[str]] = {}
    candidates = data / "style_prompt_candidates_v230922.csv"
    if candidates.exists():
        with candidates.open(newline="") as f:
            for row in csv.reader(f):
                if row and row[0] != "style_prompt_key":
                    prompts[row[0]] = [p.strip() for p in ";".join(row[1:]).split(";") if p.strip()]
    wavs = {p.stem: p for p in Path(audio).rglob("*.wav")}
    if not wavs:
        raise FileNotFoundError(f"{audio} has no LibriTTS-R .wav files")
    per_speaker: Counter = Counter()
    with meta.open(newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if i == 0:
                _need(row, ("item_name", "spk_id", "style_prompt_key", "invalid"), str(meta))
            spk, item_id = str(row["spk_id"]), str(row["item_name"])
            if str(row["invalid"]) == "1" or spk in excluded or item_id not in wavs or per_speaker[spk] >= max_clips:
                continue
            per_speaker[spk] += 1
            key = str(row["style_prompt_key"])  # e.g. M_p-low_s-slow_e-low
            gender, *levels = key.split("_")
            facts = {}
            for level in levels:
                dim, _, value = level.partition("-")
                if said := LIBRITTSP_LEVELS.get(dim, {}).get(value):
                    facts[{"p": "pitch", "s": "rate", "e": "energy"}[dim]] = said
            labels = {"gender": {"M": "male", "F": "female"}[gender]} if gender in ("M", "F") else {}
            item = {"audio": str(wavs[item_id]), "clip": _id("librittsp", spk, item_id + ".wav")}
            item |= {"speaker": _id("librittsp", spk), "corpus": "librittsp", "labels": labels, "facts": facts}
            item["captions"] = prompts.get(key, [])
            if row.get("content_prompt"):
                item["transcript"] = str(row["content_prompt"])
            yield item


ADAPTERS = {
    "vctk": vctk,
    "l2arctic": l2arctic,
    "commonvoice": common_voice,
    "paraspeechcaps": paraspeechcaps,
    "librittsp": librittsp,
}


# ------------------------------------------------------------------------------------------ audit
AUDIT_RECALL = 0.99  # share of same-speaker TEARS clips the calibrated screen would catch


def audit(
    items: list[dict],
    profiles: list[dict],
    root,
    device: str = "cuda",
    threshold: float | None = None,
    screen: bool = True,
    report: dict | None = None,
) -> list[dict]:
    """`items` without held-out speakers, each with its `split`: a TEARS speaker's own split (test and
    dev speakers are dropped: held-out speakers enter no other build), else train. With `screen` (needs
    the `ecapa` extra), a clip whose ECAPA embedding has cosine > `threshold` to a TEARS test or dev
    speaker's mean embedding is dropped.
    `threshold` None calibrates it on TEARS itself: the cosine of a clip to its own speaker's mean
    (of up to 5 other clips) exceeds it for `AUDIT_RECALL` of the TEARS training clips, so the screen
    would catch 99% of a held-out speaker's clips. `report` (a dict) receives the calibration."""
    import importlib.util

    split = {r["speaker"]: r["split"] for r in profiles}
    kept = []
    for it in items:
        s = split.get(it["speaker"], "train")
        if s not in ("test", "dev") or it["speaker"] not in split:
            kept.append({**it, "split": s})
    print(f"audit: {len(items) - len(kept)} clips of TEARS test / dev speakers dropped by id")
    if not screen or importlib.util.find_spec("speechbrain") is None:
        if screen:
            print("audit: no ECAPA screen (install the `ecapa` extra)")
        return kept
    import torch

    from ..audio import load_audio
    from ..voice.encoders import ECAPA

    ecapa = ECAPA()
    by_speaker: dict[str, list[str]] = defaultdict(list)
    for r in profiles:
        if r.get("corpus") in TEARS_CORPORA:
            by_speaker[r["speaker"]].append(r["clip"])

    def embed(wav: np.ndarray) -> torch.Tensor:
        return ecapa(torch.from_numpy(wav[None].astype(np.float32)).to(device))[0].cpu()

    def clip_embedding(clip: str) -> torch.Tensor:
        return embed(load_audio(clip_path(root, clip), CLIP_RATE))

    def centroid(clips: list[str]) -> torch.Tensor:
        return torch.nn.functional.normalize(torch.stack([clip_embedding(c) for c in clips]).mean(0), dim=0)

    held = [s for s in sorted(by_speaker) if split[s] in ("test", "dev")]
    centroids = torch.stack([centroid(sorted(by_speaker[s])[:5]) for s in held])
    if threshold is None:  # the TEARS same-speaker curve: a clip vs. the mean of 5 others of its speaker
        rng = np.random.default_rng(0)
        train = [s for s in sorted(by_speaker) if split[s] == "train" and len(by_speaker[s]) >= 6]
        same, other = [], []
        for s in rng.permutation(train)[:300]:
            clips = sorted(by_speaker[str(s)])
            probe, rest = clips[0], clips[1:6]
            e = clip_embedding(probe)
            same.append(float(e @ centroid(rest)))
            other.append(float((centroids @ e).max()))  # (train speakers are not the held-out ones)
        threshold = float(np.quantile(same, 1 - AUDIT_RECALL))
        if report is not None:
            report |= {"threshold": threshold, "recall": AUDIT_RECALL, "same_speaker_probes": len(same),
                       "same_cosine_quantiles": np.quantile(same, [0.01, 0.05, 0.5]).tolist(),
                       "max_cosine_other_train_to_held_out": np.quantile(other, [0.5, 0.95, 0.99]).tolist(),
                       "false_drop_rate_tears_train": float(np.mean(np.asarray(other) > threshold))}  # fmt: skip
        print(f"audit: calibrated ECAPA threshold {threshold:.3f} ({AUDIT_RECALL:.0%} same-speaker recall on TEARS)")

    def item_audio(it: dict) -> np.ndarray:
        path = clip_path(root, it["clip"])
        return load_audio(path, CLIP_RATE) if path.exists() else read_clip(it)

    out, dropped = [], Counter()
    for it in kept:
        if it["split"] == "train" and float((centroids @ embed(item_audio(it))).max()) > threshold:
            dropped[it["corpus"]] += 1
            continue
        out.append(it)
    print(f"audit: {len(kept) - len(out)} more clips dropped by ECAPA cosine > {threshold:.3f} to a held-out speaker")
    if report is not None:
        report["dropped_by_ecapa"] = dict(dropped)
        report["dropped_by_id"] = len(items) - len(kept)
    return out


# ----------------------------------------------------------------------------------------- import
def read_clip(item: dict) -> np.ndarray:
    """A manifest item's audio at 16 kHz mono, cut to `start`..`end` and at most `MAX_SECONDS`."""
    import subprocess

    from ..audio import load_audio

    try:
        wav = load_audio(item["audio"], CLIP_RATE)
    except Exception:  # (formats libsndfile cannot read: ffmpeg)
        cmd = ["ffmpeg", "-v", "error", "-i", str(item["audio"]), "-f", "f32le", "-ac", "1", "-ar", str(CLIP_RATE), "-"]
        wav = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32)
    start = int(item.get("start", 0) * CLIP_RATE)
    end = int(item["end"] * CLIP_RATE) if item.get("end") is not None else len(wav)
    return wav[start : min(end, start + int(MAX_SECONDS * CLIP_RATE))]


def _write_clip(args: tuple[dict, str]) -> None:
    from .corpora import _write

    item, root = args
    path = clip_path(root, item["clip"])
    if not path.exists():
        _write(path, read_clip(item))


def assign_new_splits(records: list[dict], test: float = 0.1, dev: float = 0.05, seed: int = 0) -> dict[str, str]:
    """Speaker-disjoint splits of new speakers, per corpus, stratified by gender and age."""
    from .profiles import _stratified

    rng = np.random.default_rng(seed)
    speakers = {r["speaker"]: r for r in records}
    split = {}
    for corpus in sorted({r["corpus"] for r in speakers.values()}):
        group = {s: r for s, r in sorted(speakers.items()) if r["corpus"] == corpus}
        strata = {s: (r["labels"].get("gender", ""), r["labels"].get("age", "")) for s, r in group.items()}
        held = _stratified(strata, round(test * len(group)), rng) if len(group) >= 5 else set()
        rest = {s: strata[s] for s in group if s not in held}
        dev_set = _stratified(rest, round(dev * len(rest)), rng) if len(rest) >= 5 else set()
        split |= {s: "test" if s in held else "dev" if s in dev_set else "train" for s in group}
    return split


def import_corpus(
    build: str | Path,
    root: str | Path,
    manifest: str | Path,
    max_clips: int = 20,
    test: float = 0.1,
    dev: float = 0.05,
    screen: bool = True,
    device: str = "cuda",
    seed: int = 0,
    workers: int | None = None,
    threshold: float | None = None,
) -> int:
    """Add the clips of `manifest` to the build `build` (profiles, clips under `root`). Returns the
    number of clips added; re-running adds nothing twice."""
    from concurrent.futures import ProcessPoolExecutor

    from tqdm import tqdm

    from .profiles import measure

    build = Path(build)
    profiles = load_profiles(build)
    known = {r["clip"] for r in profiles}
    items = [it for it in read_manifest(manifest) if it["clip"] not in known]
    if not items:
        return 0
    # New clips of TEARS speakers (e.g. recordings TEARS did not cut) take the speaker's labels and split.
    tears_labels = {
        r["speaker"]: {k: v for k, v in r["labels"].items() if k not in ("pitch", "rate", "loudness")}
        for r in profiles
        if r.get("corpus") in TEARS_CORPORA
    }
    for it in items:
        if it["speaker"].split("/")[0] in TEARS_CORPORA:
            if it["speaker"] not in tears_labels:
                raise ValueError(f"{it['clip']}: {it['speaker']} is not a speaker of the build")
            it["labels"] = {**it.get("labels", {}), **tears_labels[it["speaker"]]}
    rng = np.random.default_rng(seed)
    by_speaker = defaultdict(list)
    for it in items:
        by_speaker[it["speaker"]].append(it)
    items = []
    for _, its in sorted(by_speaker.items()):
        items += its if len(its) <= max_clips else [its[i] for i in sorted(rng.choice(len(its), max_clips, False))]
    report: dict = {}
    items = audit(items, profiles, root, device, threshold=threshold, screen=screen, report=report)
    with ProcessPoolExecutor(workers) as pool:
        jobs = [(it, str(root)) for it in items]
        list(tqdm(pool.map(_write_clip, jobs, chunksize=16), total=len(jobs), desc="writing clips", unit="clip"))
    keep = ("facts", "tags", "captions", "transcript")
    records = [
        {"clip": it["clip"], "speaker": it["speaker"], "corpus": it["corpus"], "labels": dict(it.get("labels", {}))}
        | {k: it[k] for k in keep if it.get(k)}
        for it in items
    ]
    measure(records, Path(root), build / "measures.jsonl", device)
    tears_split = {r["speaker"]: r["split"] for r in profiles if r.get("corpus") in TEARS_CORPORA}
    split = assign_new_splits([r for r in records if r["speaker"] not in tears_split], test, dev, seed)
    for r in records:
        r["split"] = tears_split.get(r["speaker"]) or split[r["speaker"]]
    bin_with(records, measure_edges(profiles))
    rows = [json.loads(line) for line in (build / "profiles.jsonl").read_text().splitlines()] + records
    tmp = build / "profiles.jsonl.tmp"
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.replace(build / "profiles.jsonl")
    meta_path = build / "profiles.meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta["speakers"] = dict(Counter(f"{r['corpus']}/{r['split']}" for r in {r["speaker"]: r for r in rows}.values()))
    meta.setdefault("imported", []).append({"manifest": str(manifest), "clips": len(records), "audit": report})
    meta_path.write_text(json.dumps(meta, indent=1))
    return len(records)


def annotate(build: str | Path, notes: dict[str, dict]) -> int:
    """Merge `notes` (clip -> `tags` / `captions` / `facts`, e.g. `sources.link_ears`) into the build's
    profile records of those clips. Returns how many records changed."""
    path = Path(build) / "profiles.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    n = 0
    for r in rows:
        if note := notes.get(r["clip"]):
            for k, v in note.items():
                if k == "facts":
                    r["facts"] = {**r.get("facts", {}), **v}
                else:
                    r[k] = list(dict.fromkeys([*r.get(k, []), *v]))
            n += 1
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.replace(path)
    return n
