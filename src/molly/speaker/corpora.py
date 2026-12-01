"""TEARS speaker metadata (`cmu-mlsp/TEARS`) and the audio it references.

TEARS labels 71k clips of 854 speakers from three corpora, with whatever metadata each corpus has:

    EARS            106 speakers   gender, age, ethnicity, height, weight, native language
    TIMIT           630 speakers   gender, age, race, height, education, dialect region
    VoxCeleb2 test  118 speakers   age, nationality (+ gender from VoxCeleb2's own metadata)

TEARS ships metadata and relative paths only. `download` fetches the corpora (~75 GB, mostly
EARS) and `extract_clips` cuts every referenced clip the way TEARS defines it, 16 kHz mono
(EARS: 10 s windows `<file>_<start>_<end>` in 16 kHz samples), into `<root>/clips/*.flac`.

TIMIT is LDC93S1: the copy fetched here is an unofficial redistribution, so its use needs an LDC
license (CMU has one). VoxCeleb2 is CC BY 4.0, EARS CC BY-NC 4.0.
"""

from __future__ import annotations

import io
import subprocess
import tempfile
import urllib.request
import zipfile
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

TEARS_REPO = "cmu-mlsp/TEARS"
CLIP_RATE = 16_000
EARS_URL = "https://github.com/facebookresearch/ears_dataset/releases/download/dataset/p{:03d}.zip"
TIMIT_URL = "https://huggingface.co/datasets/kimetsu/Timit/resolve/main/TIMIT.zip"
VOX2_URL = "https://huggingface.co/datasets/mortal9826/VoxCeleb2-test-data/resolve/main/vox2_test_aac.zip"
VOX2_META_URL = "https://www.robots.ox.ac.uk/~vgg/data/voxceleb/meta/vox2_meta.csv"
CORPORA = {"ears_dataset_processed": "ears", "timit_dataset": "timit", "voxceleb2_dataset": "voxceleb2"}


def corpus_of(audio_path: str) -> str:
    return CORPORA[audio_path.split("/", 1)[0]]


def clip_path(root: str | Path, audio_path: str) -> Path:
    return Path(root) / "clips" / Path(audio_path).with_suffix(".flac")


def load_tears() -> list[dict]:
    """Every TEARS clip once (its test split repeats train clips): `audio_path`, `speaker`
    (the corpus metadata), `prompts`, `responses`."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    rows: dict[str, dict] = {}
    for split in ("train", "test"):
        path = hf_hub_download(TEARS_REPO, f"data/{split}-00000-of-00001.parquet", repo_type="dataset")
        for row in pq.read_table(path).to_pylist():
            rows.setdefault(row["audio_path"], row)
    return list(rows.values())


def voxceleb2_genders(root: str | Path) -> dict[str, str]:
    """VoxCeleb2 speaker id -> "male" / "female" from the official metadata (if downloaded)."""
    path = Path(root) / "voxceleb2" / "vox2_meta.csv"
    if not path.exists():
        return {}
    rows = [line.split(",") for line in path.read_text(encoding="utf-8-sig").splitlines()[1:]]
    return {r[0].strip(): {"m": "male", "f": "female"}[r[2].strip()] for r in rows if len(r) > 2}


# ------------------------------------------------------------------------------------ download
def _fetch(url: str, dest: Path) -> None:
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    urllib.request.urlretrieve(url, part)
    part.rename(dest)


def download(root: str | Path, workers: int = 4) -> None:
    """Fetch the EARS, TIMIT and VoxCeleb2-test archives into `root` (existing files are kept)."""
    root = Path(root)
    jobs = [(EARS_URL.format(i), root / "ears" / "zips" / f"p{i:03d}.zip") for i in range(1, 108)]
    jobs += [
        (TIMIT_URL, root / "timit" / "TIMIT.zip"),
        (VOX2_URL, root / "voxceleb2" / "vox2_test_aac.zip"),
        (VOX2_META_URL, root / "voxceleb2" / "vox2_meta.csv"),
    ]
    with ThreadPoolExecutor(workers) as pool:
        for f in as_completed([pool.submit(_fetch, url, dest) for url, dest in jobs]):
            f.result()


# --------------------------------------------------------------------------------- extraction
def _resample(wav: np.ndarray, rate: int) -> np.ndarray:
    import soxr

    wav = wav.mean(axis=1) if wav.ndim == 2 else wav
    return soxr.resample(wav.astype(np.float32), rate, CLIP_RATE) if rate != CLIP_RATE else wav.astype(np.float32)


def _write(path: Path, wav: np.ndarray) -> None:
    import soundfile

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.flac")
    soundfile.write(tmp, np.clip(wav, -1, 1), CLIP_RATE, subtype="PCM_16")
    tmp.rename(path)


def _read(data: bytes) -> np.ndarray:
    import soundfile

    wav, rate = soundfile.read(io.BytesIO(data), dtype="float32")
    return _resample(wav, rate)


def _extract_ears(root: Path, speaker: str, paths: list[str]) -> None:
    segments: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
    for p in paths:
        stem, start, end = Path(p).stem.rsplit("_", 2)
        segments[stem].append((p, int(start), int(end)))
    with zipfile.ZipFile(root / "ears" / "zips" / f"{speaker}.zip") as z:
        for stem, cuts in segments.items():
            wav = _read(z.read(f"{speaker}/{stem}.wav"))
            for p, start, end in cuts:
                _write(clip_path(root, p), wav[start:end])


def _extract_timit(root: Path, speaker: str, paths: list[str]) -> None:
    with zipfile.ZipFile(root / "timit" / "TIMIT.zip") as z:
        # Members look like TIMIT/.../TIMIT/TRAIN/DR1/MRWS0/SI1732.WAV; TEARS: timit_dataset/train/DR1/...
        members = {n.upper().rsplit("TIMIT/", 1)[-1]: n for n in z.namelist() if f"/{speaker}/" in n.upper()}
        for p in paths:
            _write(clip_path(root, p), _read(z.read(members[p.split("/", 1)[1].upper()])))


def _extract_voxceleb2(root: Path, speaker: str, paths: list[str]) -> None:
    with zipfile.ZipFile(root / "voxceleb2" / "vox2_test_aac.zip") as z, tempfile.TemporaryDirectory() as tmp:
        m4a = Path(tmp) / "clip.m4a"  # MP4 needs a seekable input: no pipe
        for p in paths:
            spk, video, utt = Path(p).parts[-3:]
            m4a.write_bytes(z.read(f"aac/{spk}/{video}/{Path(utt).stem}.m4a"))
            cmd = ["ffmpeg", "-v", "error", "-i", str(m4a), "-f", "f32le", "-ac", "1", "-ar", str(CLIP_RATE), "-"]
            pcm = subprocess.run(cmd, capture_output=True, check=True).stdout
            _write(clip_path(root, p), np.frombuffer(pcm, np.float32))


_EXTRACT = {"ears": _extract_ears, "timit": _extract_timit, "voxceleb2": _extract_voxceleb2}


def _speaker_dir(audio_path: str) -> str:
    parts = audio_path.split("/")
    return parts[3] if corpus_of(audio_path) == "timit" else parts[2]


def extract_clips(root: str | Path, audio_paths: Iterable[str], workers: int | None = None) -> None:
    """Write the missing `clip_path(root, p)` of every TEARS `audio_path` (one task per speaker)."""
    from tqdm import tqdm

    root = Path(root)
    tasks: dict[tuple[str, str], list[str]] = defaultdict(list)
    for p in audio_paths:
        if not clip_path(root, p).exists():
            tasks[corpus_of(p), _speaker_dir(p)].append(p)
    if not tasks:
        return
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(_EXTRACT[corpus], root, spk, paths) for (corpus, spk), paths in tasks.items()]
        for f in tqdm(as_completed(futures), total=len(futures), desc="extracting clips", unit="speaker"):
            f.result()
