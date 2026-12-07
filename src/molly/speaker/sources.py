"""Fetch the other corpora straight from their publishers into binary shards (`molly.shards`).

Each fetcher turns a corpus as published into **manifest items** (`molly.speaker.external`: `clip`,
`speaker`, `corpus`, `labels`, `facts`, `tags`, `captions`, `transcript`) and their 16 kHz mono
FLAC clips (at most `MAX_SECONDS`), written to `<out>/part-*.bin` as `clips/<clip>.flac` members, so
`molly.shards.extract(out, root)` puts them where `clip_path(root, clip)` looks. Nothing is kept
of the raw downloads, which are read in place:

    vctk            VCTK 0.92 from Edinburgh DataShare: the zip's central directory and only the
                    chosen `*_mic1.flac` members, by HTTP range requests in parallel (the server is
                    slow per connection), at most `cap` clips per speaker
    l2arctic        L2-ARCTIC (scripted) from a parquet mirror on the Hugging Face Hub
    librittsp       LibriTTS-P's style prompts (GitHub) for the original LibriTTS train-clean-100
                    (OpenSLR 60, streamed tar; not LibriTTS-R, whose restoration changes HNR / tilt)
    commonvoice     Common Voice 22.0 English (CC0) from a Hub mirror: `train.tsv`, then each audio
                    tar streamed and only the chosen clips kept
    expresso        Expresso (ParaSpeechCaps' Expresso rows), streamed from its tar
    paraspeechcaps  ParaSpeechCaps' metadata: EARS rows become captions and tags of the TEARS clips
                    cut from the same recording, or clips of their own cut from local EARS zips

A transcript is kept only when it covers the whole clip (the source was not cut): the voice clone
continues the clip from it, and the speaking rate counts its syllables. Clips without one are
transcribed when imported (`molly.speaker.profiles.measure`).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import struct
import tarfile
import time
import urllib.request
import zipfile
import zlib
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..shards import ShardWriter
from .corpora import CLIP_RATE
from .external import (
    CV_ACCENTS,
    CV_GENDER,
    L2ARCTIC,
    LIBRITTSP_LEVELS,
    VCTK_ACCENT,
    VCTK_NATIONALITY,
    VCTK_NATIVE,
    _age_range,
    _article,
    _id,
    _listed,
    _speaker_id,
)  # fmt: skip

MAX_SECONDS = 10.0
VCTK_URL = "https://datashare.ed.ac.uk/bitstream/handle/10283/3443/VCTK-Corpus-0.92.zip"
L2ARCTIC_REPO = "Piping/L2ARCTIC-Complement"
LIBRITTS_URL = "https://www.openslr.org/resources/60/train-clean-100.tar.gz"
LIBRITTSP_URL = "https://raw.githubusercontent.com/line/LibriTTS-P/main/data/"
CV_REPO = "fsicoli/common_voice_22_0"
EXPRESSO_URL = "https://dl.fbaipublicfiles.com/textless_nlp/expresso/data/expresso.tar"
PSC_REPO = "ajd12342/paraspeechcaps"
USER_AGENT = {"User-Agent": "molly-data/0.1"}


# ------------------------------------------------------------------------------------- audio
def to_clip(data: bytes | np.ndarray, rate: int | None = None) -> tuple[np.ndarray, float]:
    """16 kHz mono float32 audio of encoded `data` (or samples at `rate`), cut to `MAX_SECONDS`,
    and the source's duration in seconds."""
    import soundfile
    import soxr

    if isinstance(data, np.ndarray):
        wav = data.astype(np.float32)
    else:
        try:
            wav, rate = soundfile.read(io.BytesIO(data), dtype="float32", always_2d=True)
            wav = wav.mean(1)
        except Exception:  # (formats libsndfile cannot read: ffmpeg)
            import subprocess

            cmd = ["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", str(CLIP_RATE), "-"]
            out = subprocess.run(cmd, input=data, capture_output=True, check=True).stdout
            wav, rate = np.frombuffer(out, np.float32).copy(), CLIP_RATE
    duration = len(wav) / rate
    if rate != CLIP_RATE:
        wav = soxr.resample(wav, rate, CLIP_RATE).astype(np.float32)
    return wav[: int(MAX_SECONDS * CLIP_RATE)], duration


def flac_bytes(wav: np.ndarray) -> bytes:
    import soundfile

    buf = io.BytesIO()
    soundfile.write(buf, np.clip(wav, -1, 1), CLIP_RATE, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def clip_member(clip: str) -> str:
    """The shard member of a clip id: where `clip_path` looks for it under a root."""
    return "clips/" + str(Path(clip).with_suffix(".flac"))


class ClipSink:
    """Writes decoded clips to a shard and their manifest items to `<out>/manifest.jsonl`."""

    def __init__(self, out: str | Path, part: str = "part-000") -> None:
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.writer = ShardWriter(self.out / part)
        self.items: list[dict] = []
        self.part = part

    def add(self, item: dict, data: bytes | np.ndarray, rate: int | None = None, min_seconds: float = 1.0) -> bool:
        try:
            wav, duration = to_clip(data, rate)
        except Exception as e:  # (a broken file: skip it, say so)
            print(f"{item['clip']}: unreadable ({e})")
            return False
        if len(wav) < min_seconds * CLIP_RATE or not np.isfinite(wav).all() or np.abs(wav).max() < 1e-4:
            return False
        if duration > MAX_SECONDS + 0.05:
            item.pop("transcript", None)  # (it covers more than the clip)
        self.writer.add(clip_member(item["clip"]), flac_bytes(wav))
        self.items.append(item)
        return True

    def close(self) -> None:
        self.writer.close()
        name = "manifest.jsonl" if self.part == "part-000" else f"manifest-{self.part}.jsonl"
        (self.out / name).write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in self.items))

    def __enter__(self) -> ClipSink:
        return self

    def __exit__(self, exc_type, *exc) -> None:
        if exc_type is None:
            self.close()


def _choose(by_speaker: dict[str, list], cap: int, seed: int, salt: str) -> dict[str, list]:
    """At most `cap` items per speaker, a seeded random choice (stable across runs)."""
    out = {}
    for spk, items in sorted(by_speaker.items()):
        rng = np.random.default_rng([seed, int(hashlib.sha1(f"{salt}/{spk}".encode()).hexdigest()[:8], 16)])
        idx = sorted(rng.permutation(len(items))[:cap].tolist())
        out[spk] = [items[i] for i in idx]
    return out


# ------------------------------------------------------------------------------- HTTP helpers
def _get(url: str, start: int | None = None, end: int | None = None, attempts: int = 8, timeout: float = 120):
    headers = dict(USER_AGENT)
    if start is not None:
        headers["Range"] = f"bytes={start}-{'' if end is None else end}"
    for k in range(attempts):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as r:
                return r.read()
        except Exception:
            if k + 1 == attempts:
                raise
            time.sleep(min(60, 2**k))


def _size(url: str) -> int:
    req = urllib.request.Request(url, headers={**USER_AGENT, "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Range"].rsplit("/", 1)[1])


class RangeFile(io.RawIOBase):
    """A read-only, seekable view of a remote file through HTTP range requests (blocks cached), so
    `zipfile` reads a zip's central directory without downloading it."""

    BLOCK = 1 << 20

    def __init__(self, url: str) -> None:
        self.url, self.size, self.pos = url, _size(url), 0
        self._blocks: dict[int, bytes] = {}

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def _block(self, i: int) -> bytes:
        if i not in self._blocks:
            self._blocks[i] = _get(self.url, i * self.BLOCK, min(self.size, (i + 1) * self.BLOCK) - 1)
        return self._blocks[i]

    def read(self, n: int = -1) -> bytes:
        end = self.size if n is None or n < 0 else min(self.size, self.pos + n)
        out = bytearray()
        while self.pos < end:
            block = self._block(self.pos // self.BLOCK)
            a = self.pos % self.BLOCK
            take = block[a : a + end - self.pos]
            out += take
            self.pos += len(take)
        return bytes(out)

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def zip_member(url: str, info: zipfile.ZipInfo) -> bytes:
    """One member of a remote zip, by two range requests at most (local header, then the data)."""
    head = _get(url, info.header_offset, info.header_offset + 30 + len(info.filename.encode()) + 1024 - 1)
    sig, *_, name_len, extra_len = struct.unpack("<4s5H3I2H", head[:30])
    if sig != b"PK\x03\x04":
        raise ValueError(f"{info.filename}: no local header")
    start = info.header_offset + 30 + name_len + extra_len
    data = _get(url, start, start + info.compress_size - 1) if info.compress_size else b""
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    elif info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"{info.filename}: compression {info.compress_type} not supported")
    return data


def stream_tar(url: str, wanted: Callable[[str], bool], mode: str = "r|*") -> Iterator[tuple[str, bytes]]:
    """(name, bytes) of the members of a remote tar that `wanted` keeps, streamed once from start
    to end (nothing is stored)."""
    req = urllib.request.Request(url, headers=USER_AGENT)
    with urllib.request.urlopen(req, timeout=300) as r, tarfile.open(fileobj=r, mode=mode) as tar:
        for member in tar:
            if member.isfile() and wanted(member.name):
                f = tar.extractfile(member)
                if f is not None:
                    yield member.name, f.read()


def hf_file(repo: str, path: str, token: str | None = None) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, path, repo_type="dataset", token=token)


# ---------------------------------------------------------------------------------------- VCTK
def vctk_items(info_text: str, names: Iterable[str]) -> dict[str, list[dict]]:
    """Manifest items (without audio) per speaker, from VCTK's speaker table and member names."""
    lines = [line.split() for line in info_text.splitlines() if line.strip()]
    header = [h.upper() for h in lines[0]]
    if header[:4] != ["ID", "AGE", "GENDER", "ACCENTS"]:
        raise ValueError(f"VCTK speaker-info.txt: expected ID AGE GENDER ACCENTS (REGION), got {lines[0]}")
    audio = defaultdict(list)
    for name in names:
        if m := re.fullmatch(r"wav48_silence_trimmed/(\w+)/(\w+)_mic1\.flac", name):
            audio[m.group(1)].append((m.group(2), name))
    out = {}
    for fields in lines[1:]:
        spk = fields[0] if fields[0][:1] in ("p", "s") else f"p{fields[0]}"
        age, gender, accent = fields[1], fields[2].upper(), fields[3]
        region = re.sub(r"\(.*?(\)|$)", "", " ".join(fields[4:])).strip(" ()")  # (comments like "(text missing)")
        labels = {"gender": {"F": "female", "M": "male"}.get(gender)}
        if age.isdigit():
            labels["age"] = _age_range(int(age))
        labels["nationality"] = VCTK_NATIONALITY.get(accent)
        labels["native_language"] = VCTK_NATIVE.get(accent)
        labels = {k: v for k, v in labels.items() if v}
        facts = {"accent": f"You have {_article(VCTK_ACCENT.get(accent, accent))} accent."}
        if region and region.lower() not in ("unknown", "n/a", "") and not region.lower().startswith("comment"):
            facts["region"] = f"You sound like you might be from {region}."
        out[spk] = [
            {"member": member, "clip": _id("vctk", spk, utt + ".wav"), "speaker": _id("vctk", spk), "corpus": "vctk",
             "labels": labels, "facts": facts, "text_member": f"txt/{spk}/{utt}.txt"}
            for utt, member in sorted(audio.get(spk, []))
        ]  # fmt: skip
    return out


def fetch_vctk(out: str | Path, cap: int = 100, seed: int = 0, threads: int = 32, url: str = VCTK_URL) -> int:
    """VCTK 0.92's first-microphone clips, at most `cap` per speaker (p315 has no transcripts: those
    clips are transcribed when imported)."""
    remote = RangeFile(url)
    infos = {i.filename: i for i in zipfile.ZipFile(remote).infolist()}
    info_text = zip_member(url, infos["speaker-info.txt"]).decode("utf-8", "replace")
    chosen = _choose(vctk_items(info_text, infos), cap, seed, "vctk")
    items = [it for its in chosen.values() for it in its]

    def fetch(item: dict) -> tuple[dict, bytes]:
        data = zip_member(url, infos[item["member"]])
        text = infos.get(item["text_member"])
        if text is not None:
            item["transcript"] = zip_member(url, text).decode("utf-8", "replace").strip()
        return item, data

    with ClipSink(out) as sink, ThreadPoolExecutor(threads) as pool:
        for i, (item, data) in enumerate(pool.map(fetch, items)):
            item.pop("member"), item.pop("text_member")
            sink.add(item, data)
            if i % 1000 == 0:
                print(f"vctk: {i} / {len(items)}", flush=True)
    return len(sink.items)


VCTK_MIRROR = "sanchit-gandhi/vctk"  # VCTK 0.92 as parquet (flac bytes + speaker table), fast HF storage


def fetch_vctk_mirror(out: str | Path, cap: int = 100, seed: int = 0, repo: str = VCTK_MIRROR) -> int:
    """`fetch_vctk` from the Hugging Face parquet mirror of the same release (DataShare serves ~1 MB/s):
    the speaker table and transcripts from the metadata columns, then each shard's chosen mic-1 clips."""
    import os

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem

    files = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet"))
    fs = HfFileSystem()
    meta_cols = ["speaker_id", "file", "text", "age", "gender", "accent", "region"]
    speakers, names, texts = {}, [], {}
    for f in files:
        with fs.open(f"datasets/{repo}/{f}") as fh:
            for r in pq.read_table(fh, columns=meta_cols).to_pylist():
                m = re.search(r"wav48_silence_trimmed/(\w+)/(\w+)_mic1\.flac$", r["file"])
                if not m:
                    continue
                name = f"wav48_silence_trimmed/{m.group(1)}/{m.group(2)}_mic1.flac"
                names.append(name)
                texts[name] = (r["text"] or "").strip()
                region = (r["region"] or "").strip() or "unknown"
                who = " ".join(str(r[k] or "?") for k in ("age", "gender", "accent"))
                speakers.setdefault(m.group(1), f"{m.group(1)} {who} {region}")
    info_text = "ID AGE GENDER ACCENTS REGION\n" + "\n".join(speakers[k] for k in sorted(speakers))
    chosen = _choose(vctk_items(info_text, names), cap, seed, "vctk")
    wanted = {it["member"]: it for its in chosen.values() for it in its}
    print(f"vctk: {len(wanted)} clips of {len(chosen)} speakers chosen from {len(names)}", flush=True)
    with ClipSink(out) as sink:
        for f in files:
            path = hf_file(repo, f)
            table = pq.read_table(path, columns=["file", "audio"])
            for r in table.to_pylist():
                m = re.search(r"wav48_silence_trimmed/\w+/\w+_mic1\.flac$", r["file"])
                if not m or m.group(0) not in wanted:
                    continue
                item = dict(wanted[m.group(0)])
                item.pop("member"), item.pop("text_member")
                if texts.get(m.group(0)):
                    item["transcript"] = texts[m.group(0)]
                sink.add(item, r["audio"]["bytes"])
            del table
            os.unlink(os.path.realpath(path))  # (the shard is done: keep the disk free)
            print(f"vctk: {f} done, {len(sink.items)} clips", flush=True)
    return len(sink.items)


# ----------------------------------------------------------------------------------- L2-ARCTIC
def fetch_l2arctic(out: str | Path, cap: int = 60, seed: int = 0, token: str | None = None) -> int:
    """L2-ARCTIC's 24 speakers (scripted read speech), at most `cap` clips each."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi

    files = HfApi(token=token).list_repo_files(L2ARCTIC_REPO, repo_type="dataset")
    files = [f for f in files if f.endswith(".parquet")]
    rows = defaultdict(list)
    for f in sorted(files):
        table = pq.read_table(hf_file(L2ARCTIC_REPO, f, token), columns=["utterance_id", "speaker", "text"])
        for k, r in enumerate(table.to_pylist()):
            spk = str(r["speaker"]).upper()
            if spk in L2ARCTIC:
                rows[spk].append((f, k, r["utterance_id"], r["text"]))
    chosen = _choose(rows, cap, seed, "l2arctic")
    want = defaultdict(dict)
    for spk, its in chosen.items():
        for f, k, utt, text in its:
            want[f][k] = (spk, utt, text)
    with ClipSink(out) as sink:
        for f, rows_of in sorted(want.items()):
            table = pq.read_table(hf_file(L2ARCTIC_REPO, f, token), columns=["audio"])
            audio = table.column("audio")
            for k, (spk, utt, text) in sorted(rows_of.items()):
                l1, gender = L2ARCTIC[spk]
                item = {"clip": _id("l2arctic", spk, f"{utt}.wav"), "speaker": _id("l2arctic", spk),
                        "corpus": "l2arctic", "labels": {"gender": gender, "native_language": l1},
                        "facts": {"accent": f"You sound like a native {l1.title()} speaker speaking English."},
                        "transcript": str(text).strip()}  # fmt: skip
                sink.add(item, audio[k].as_py()["bytes"])
    return len(sink.items)


# ---------------------------------------------------------------------------------- LibriTTS-P
def librittsp_rows(meta_csv: str, candidates_csv: str, subset_speakers: set[str] | None = None):
    """(utterance id -> item without audio) of LibriTTS-P's valid annotations, and its prompts."""
    prompts: dict[str, list[str]] = {}
    for row in csv.reader(io.StringIO(candidates_csv)):
        if row and row[0] != "style_prompt_key":
            prompts[row[0]] = [p.strip() for p in ";".join(row[1:]).split(";") if p.strip()]
    items = {}
    for row in csv.DictReader(io.StringIO(meta_csv)):
        spk, utt = str(row["spk_id"]), str(row["item_name"])
        if str(row.get("invalid", "0")) == "1" or (subset_speakers is not None and spk not in subset_speakers):
            continue
        key = str(row["style_prompt_key"])
        gender, *levels = key.split("_")
        facts = {}
        for level in levels:
            dim, _, value = level.partition("-")
            if said := LIBRITTSP_LEVELS.get(dim, {}).get(value):
                facts[{"p": "pitch", "s": "rate", "e": "energy"}[dim]] = said
        labels = {"gender": {"M": "male", "F": "female"}[gender]} if gender in ("M", "F") else {}
        items[utt] = {"clip": _id("librittsp", spk, utt + ".wav"), "speaker": _id("librittsp", spk),
                      "corpus": "librittsp", "labels": labels, "facts": facts,
                      "captions": prompts.get(key, [])}  # fmt: skip
    return items


def fetch_librittsp(out: str | Path, cap: int = 40, seed: int = 0, url: str = LIBRITTS_URL) -> int:
    """LibriTTS-P's speakers of train-clean-100, at most `cap` clips each, from the original LibriTTS."""
    meta = _get(LIBRITTSP_URL + "metadata_w_style_prompt_tags_v230922.csv").decode()
    cands = _get(LIBRITTSP_URL + "style_prompt_candidates_v230922.csv").decode()
    items = librittsp_rows(meta, cands)
    by_speaker = defaultdict(list)
    for utt, it in items.items():
        by_speaker[it["speaker"]].append(utt)
    chosen = {u for us in _choose(by_speaker, cap, seed, "librittsp").values() for u in us}
    audio, text = {}, {}
    pattern = re.compile(r".*/(\d+_\d+_\d+_\d+)\.(wav|normalized\.txt)$")
    for name, data in stream_tar(url, lambda n: bool((m := pattern.match(n)) and m.group(1) in chosen)):
        m = pattern.match(name)
        (audio if m.group(2) == "wav" else text)[m.group(1)] = data
    with ClipSink(out) as sink:
        for utt in sorted(audio):
            item = dict(items[utt])
            if utt in text:
                item["transcript"] = text[utt].decode("utf-8", "replace").strip()
            sink.add(item, audio[utt])
    return len(sink.items)


LIBRITTS_MIRROR = "mythicinfinity/libritts"  # LibriTTS as parquet (train.clean.100: 18 shards)


def fetch_librittsp_mirror(out: str | Path, cap: int = 40, seed: int = 0, repo: str = LIBRITTS_MIRROR) -> int:
    """`fetch_librittsp` from the Hugging Face parquet mirror of LibriTTS train-clean-100 (OpenSLR is slow)."""
    import os

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi

    meta = _get(LIBRITTSP_URL + "metadata_w_style_prompt_tags_v230922.csv").decode()
    cands = _get(LIBRITTSP_URL + "style_prompt_candidates_v230922.csv").decode()
    items = librittsp_rows(meta, cands)
    by_speaker = defaultdict(list)
    for utt, it in items.items():
        by_speaker[it["speaker"]].append(utt)
    chosen = {u for us in _choose(by_speaker, cap, seed, "librittsp").values() for u in us}
    files = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset")
                   if f.startswith("data/train.clean.100/") and f.endswith(".parquet"))  # fmt: skip
    print(f"librittsp: {len(chosen)} clips chosen, {len(files)} shards", flush=True)
    total = 0
    for k, f in enumerate(files):  # (a part per mirror shard: an interrupted fetch resumes)
        part = f"part-{k:03d}"
        if (Path(out) / f"{part}.json").exists():
            continue
        path = hf_file(repo, f)
        with ClipSink(out, part) as sink:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["id", "audio", "text_normalized"]):
                for r in batch.to_pylist():
                    if r["id"] not in chosen:
                        continue
                    item = dict(items[r["id"]])
                    if r.get("text_normalized"):
                        item["transcript"] = r["text_normalized"].strip()
                    sink.add(item, r["audio"]["bytes"])
        os.unlink(os.path.realpath(path))
        total += len(sink.items)
        print(f"librittsp: {f} done, {len(sink.items)} clips", flush=True)
    return total


# ------------------------------------------------------------------------------- Common Voice
CV_SKIP_AGES = ("teens", "forties")  # minors; a decade that straddles the TEARS 36-45 / 46-55 ranges
CV_OLDER = ("fifties", "sixties", "seventies", "eighties", "nineties")


def _cv_accent(value: str) -> tuple[str | None, str] | None:
    """A normalized Common Voice accent: one accent that maps onto `CV_ACCENTS` (case, spacing and
    the older short names like "us" / "england" folded), else None."""
    accents = [a.strip() for a in (value or "").split("|") if a.strip()]
    if len(accents) != 1:
        return None
    a = re.sub(r"\s+", " ", accents[0]).strip().lower()
    short = {"us": "united states english", "england": "england english", "canada": "canadian english",
             "australia": "australian english", "scotland": "scottish english", "ireland": "irish english",
             "wales": "welsh english", "newzealand": "new zealand english", "indian": "india and south asia "
             "(india, pakistan, sri lanka)", "african": "southern african (south africa, zimbabwe, namibia)",
             "philippines": "filipino", "hongkong": "hong kong english", "singapore": "singaporean english",
             "malaysia": "malaysian english", "bermuda": "west indies and bermuda (bahamas, bermuda, jamaica, "
             "trinidad)"}  # fmt: skip
    a = short.get(a, a)
    for name, value in CV_ACCENTS.items():
        if name.lower() == a:
            return value
    return None


def cv_select(tsv: str | Path, cap: int = 15, speakers: int = 850, seed: int = 0) -> dict[str, dict]:
    """Common Voice clips to keep (file name -> manifest item without audio): validated by at least
    two up-votes and no down-vote, a gender and an unambiguous adult age decade; speakers with a
    non-US accent or aged fifty or more first; at most `cap` clips each."""
    rows = defaultdict(list)
    with Path(tsv).open(newline="") as f:
        for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            try:
                ok = int(row.get("up_votes") or 0) >= 2 and int(row.get("down_votes") or 0) == 0
            except ValueError:
                ok = False
            gender, age = CV_GENDER.get(row.get("gender") or ""), row.get("age") or ""
            if ok and gender and age and age not in CV_SKIP_AGES and age in CV_OLDER + ("twenties", "thirties"):
                rows[row["client_id"]].append(row)
    rng = np.random.default_rng(seed)
    scored = []
    for client, rs in rows.items():
        accent = _cv_accent(rs[0].get("accents", ""))
        foreign = accent is not None and accent[0] != "American"
        older = rs[0]["age"] in CV_OLDER
        if foreign or older:
            scored.append((-(foreign + older), rng.random(), client, accent))
    scored.sort()
    out = {}
    for _, _, client, accent in scored[:speakers]:
        rs = rows[client]
        spk = hashlib.sha1(client.encode()).hexdigest()[:16]
        for k in sorted(np.random.default_rng([seed, int(spk[:8], 16)]).permutation(len(rs))[:cap].tolist()):
            r = rs[k]
            labels, facts = {"gender": CV_GENDER[r["gender"]]}, {"age": f"You sound like you're in your {r['age']}."}
            if accent is not None:
                facts["accent"] = f"You have {accent[1]}."
                if accent[0]:
                    labels["nationality"] = accent[0]
            name = Path(r["path"]).name
            out[name] = {"clip": _id("commonvoice", spk, Path(name).stem + ".wav"), "speaker": _id("commonvoice", spk),
                         "corpus": "commonvoice", "labels": labels, "facts": facts,
                         "transcript": r["sentence"]}  # fmt: skip
    return out


def fetch_commonvoice_tar(out: str | Path, tar: str, chosen: dict[str, dict], part: str) -> int:
    """The chosen clips found in one of the mirror's audio tars (a public, ungated repository)."""
    from huggingface_hub import hf_hub_url

    url = hf_hub_url(CV_REPO, tar, repo_type="dataset")
    with ClipSink(out, part) as sink:
        for name, data in stream_tar(url, lambda n: Path(n).name in chosen):
            sink.add(dict(chosen[Path(name).name]), data)
    return len(sink.items)


# -------------------------------------------------------------------------------- ParaSpeechCaps
PSC_TAG_DROP = {"", "none"}


def psc_rows(paths: Iterable[str]) -> list[dict]:
    import pyarrow.parquet as pq

    cols = ["source", "relative_audio_path", "text_description", "transcription", "intrinsic_tags",
            "situational_tags", "speakerid", "gender", "accent", "duration"]  # fmt: skip
    return [r for p in paths for r in pq.read_table(p, columns=cols).to_pylist()]


def psc_item(row: dict, clip: str, speaker: str, corpus: str = "paraspeechcaps") -> dict:
    labels = {"gender": row["gender"]} if row.get("gender") in ("male", "female") else {}
    facts = {}
    if row.get("accent") and str(row["accent"]).lower() not in ("none", ""):
        facts["accent"] = f"You have {_article(str(row['accent']).title())} accent."
    tags = [t for t in _listed(row.get("intrinsic_tags")) + _listed(row.get("situational_tags"))
            if t.strip().lower() not in PSC_TAG_DROP]  # fmt: skip
    item = {"clip": clip, "speaker": speaker, "corpus": corpus, "labels": labels, "facts": facts, "tags": tags}
    item["captions"] = [c.strip() for c in _listed(row["text_description"]) if c.strip()]
    if row.get("transcription") and float(row.get("duration") or 99) <= MAX_SECONDS:
        item["transcript"] = str(row["transcription"]).strip()
    return item


def link_ears(rows: list[dict], profiles: list[dict]) -> dict[str, dict]:
    """ParaSpeechCaps EARS annotations of the TEARS clips cut from the same recording: TEARS clip ->
    its `tags`, `captions` (and accent fact). A TEARS EARS clip is a 10 s window of one recording,
    which is read in one style throughout, so every window of an annotated recording gets them."""
    windows = defaultdict(list)
    for r in profiles:
        m = r.get("corpus") == "ears" and re.match(r"ears_dataset_processed/\w+/(p\d+)/(.+)_\d+_\d+\.wav$", r["clip"])
        if m:
            windows[f"{m.group(1)}/{m.group(2)}.wav"].append(r["clip"])
    out = {}
    for row in rows:
        if str(row["source"]).lower() != "ears":
            continue
        for clip in windows.get(row["relative_audio_path"], []):
            item = psc_item(row, clip, "")
            out[clip] = {k: item[k] for k in ("tags", "captions", "facts") if item.get(k)}
    return out


def ears_new_items(rows: list[dict], profiles: list[dict], cap: int = 100, seed: int = 0) -> list[dict]:
    """ParaSpeechCaps EARS rows of TEARS *training* speakers whose recording TEARS did not cut, at
    most `cap` per speaker (cut from the recording's start; `ears_recording` names the zip member)."""
    split = {r["speaker"]: r["split"] for r in profiles}
    covered = set()
    for r in profiles:
        if m := re.match(r"ears_dataset_processed/\w+/(p\d+)/(.+)_\d+_\d+\.wav$", r["clip"]):
            covered.add(f"{m.group(1)}/{m.group(2)}.wav")
    by_speaker = defaultdict(list)
    for row in rows:
        spk = str(row["speakerid"])
        if str(row["source"]).lower() != "ears" or split.get(f"ears/{spk}") != "train":
            continue
        if row["relative_audio_path"] in covered:
            continue
        by_speaker[spk].append(row)
    items = []
    for spk, rs in _choose(by_speaker, cap, seed, "psc-ears").items():
        for row in rs:
            clip = _id("paraspeechcaps", "ears", row["relative_audio_path"])
            item = psc_item(row, clip, _id("ears", spk))  # (a TEARS training speaker keeps their id)
            items.append(item | {"ears_recording": row["relative_audio_path"]})
    return items


def pack_ears_local(items: list[dict], zips: str | Path, out: str | Path) -> int:
    """Cut the recordings of `ears_new_items` from local EARS zips (`<zips>/pXXX.zip`)."""
    by_zip = defaultdict(list)
    for it in items:
        by_zip[it["ears_recording"].split("/")[0]].append(it)
    with ClipSink(out) as sink:
        for spk, its in sorted(by_zip.items()):
            with zipfile.ZipFile(Path(zips) / f"{spk}.zip") as z:
                for it in its:
                    data = z.read(it["ears_recording"])
                    sink.add({k: v for k, v in it.items() if k != "ears_recording"}, data)
    return len(sink.items)


def expresso_items(rows: list[dict], cap: int = 600, seed: int = 0) -> dict[str, dict]:
    """Expresso rows of ParaSpeechCaps (4 actors), at most `cap` per actor: tar member suffix -> item."""
    by_actor = defaultdict(list)
    for row in rows:
        if str(row["source"]).lower() == "expresso":
            by_actor[str(row["speakerid"])].append(row)
    out = {}
    for actor, rs in _choose(by_actor, cap, seed, "expresso").items():
        for row in rs:
            rel = row["relative_audio_path"]
            item = psc_item(row, _id("paraspeechcaps", "expresso", rel), _speaker_id("expresso", actor))
            out[rel] = item
    return out


def fetch_expresso(out: str | Path, chosen: dict[str, dict], url: str = EXPRESSO_URL) -> int:
    """The chosen Expresso recordings, streamed once through the release's tar."""
    found = {}

    def wanted(name: str) -> bool:
        rel = name.split("/", 1)[1] if name.startswith("expresso/") else name
        return rel in chosen

    with ClipSink(out) as sink:
        for name, data in stream_tar(url, wanted, mode="r|"):
            rel = name.split("/", 1)[1] if name.startswith("expresso/") else name
            if rel not in found:
                found[rel] = True
                sink.add(dict(chosen[rel]), data)
    print(f"expresso: {len(found)} of {len(chosen)} chosen recordings found")
    return len(sink.items)


def counts(items: list[dict]) -> dict:
    return {"clips": len(items), "speakers": len({it["speaker"] for it in items}),
            "by_corpus": dict(Counter(it["corpus"] for it in items))}  # fmt: skip
