"""Pre-alignment data: single clips through the voice front end (`molly voice clips`).

Every train / dev clip of a `molly speaker build` (TEARS and the corpora imported with `molly speaker
import`; test speakers never), plus an optional manifest of caption corpora (`molly.speaker.external`:
ParaSpeechCaps, LibriTTS-P) that passes the contamination audit, in three views (the caption corpora
`caption_views`):

    clean     re-levelled only (whispered / projected recordings keep a level on their side)
    channel   noise 5-30 dB SNR, reverberation RT60 0.2-0.8 s, an EQ peak, MP3 at 24-64 kb/s
    prosody   PSOLA pitch +-1-3 st and / or tempo 0.8-1.25 (a light channel sometimes)

and, for a `shift` share of the clips, a two-segment item: the clip, then another of the same speaker
with a clear delivery shift (louder, faster, higher, ... or an EARS style). Seeded by the clip id:
the same copies however the work is split.

Every fact about a copy is recomputed for what its audio now is, and dropped where the augmentation
made it untrue (`facts`):

    TEARS labels      pitch / rate tertiles from the clip's measured F0 / syllable rate times the shift,
                      loudness from the level; demographics as labelled
    EARS tags         style (dropped when a shift changes what it says) and emotion
    corpus facts      e.g. accent, region, age decade; pitch / rate facts dropped under a shift
    corpus tags       dropped when they name pitch, pace or the recording channel and those changed
    captions          the clean copy only (they describe the original recording)
    environment       from the added noise and reverberation
    expressiveness    from the measured F0 spread

Facts come from verified metadata, the augmentation and measurements only; an LLM (`--llm`) only
rephrases them (or a corpus caption) and never hears audio.

Output (`out`): `updates/<name>.bin`, the front end's update of every copy (its last: after the
utterance's end it has heard the whole clip), and `clips.jsonl`, one record per copy: its clip,
speaker, split, view and augmentation, `facts`, `targets` (F0 in semitones re 100 Hz, LUFS, syllable
rate, F0 IQR: what pre-alignment regresses) and `row` in the store; `clips.json` holds the options,
the store's shape and the tertile edges. Clips are prepared on a process pool while the GPU runs Mimi
and the front end on the previous batch; several machines embed shards (`--shard i --shards n
--stop-after embed`), then one merges them.
"""

from __future__ import annotations

import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from ..checkpoint import PERSONAPLEX_REPO
from ..config import FRAME_SIZE, SAMPLE_RATE
from ..speaker import styles
from ..speaker.text import answer
from .embedding import VoiceConfig
from .frontend import FrontEnd
from .physics import PHYS
from .vad import FRAME, RATE

TEARS_FACTS = ("gender", "age", "dialect", "native_language", "nationality", "pitch", "rate", "loudness")
TARGETS = ("f0_st", "lufs", "rate", "f0_iqr_st")  # the physical targets of a copy (`targets`)


@dataclass
class ClipsConfig:
    data: str  # `molly speaker build` directory: profiles (and their measures)
    root: str  # TEARS corpora directory (its clips/ also holds imported corpora)
    out: str
    voice: str = ""  # the voice spec whose front end embeds the clips (`VoiceConfig`; it names the store)
    max_clips: int | None = None  # per split (pilots)
    manifest: str | None = None  # caption corpora (`molly.speaker.external` manifest), audited
    audit_threshold: float = 0.65  # ECAPA cosine to a held-out speaker that drops a manifest clip
    caption_views: int = 2  # views of the caption corpora's clips (clean, channel: a prosody shift voids a caption)
    shift: float = 0.15  # share of clips that also open a two-segment item (same speaker, delivery shift)
    effort_lufs: bool = True  # whispered / projected recordings keep a level on their side
    codec: bool = True  # half the channel views go through MP3 at 24-64 kb/s (ffmpeg)
    llm: bool = False  # rephrase facts (and captions) into descriptions with a text LLM
    llm_model: str | None = None
    llm_base_url: str | None = None
    batch_size: int = 64  # clips prepared at once
    max_batch_seconds: float = 240.0  # padded audio through Mimi and the front end at once (GPU memory)
    workers: int | None = None  # processes preparing clips (default: every CPU)
    shard: int = 0  # embed only the clip copies `shard::shards` (parallel workers)
    shards: int = 1
    stop_after: str | None = None  # "embed": this shard's updates and records only; then `--stop-after none`
    repo: str = PERSONAPLEX_REPO
    device: str = "cuda"
    seed: int = 0

    def __post_init__(self) -> None:
        if self.stop_after not in (None, "embed"):
            raise ValueError(f"--stop-after must be 'embed', not {self.stop_after!r}")


# ------------------------------------------------------------------------------------ augmentation
def _peaking(wav: np.ndarray, freq: float, gain_db: float, q: float = 1.0) -> np.ndarray:
    """An RBJ peaking EQ."""
    from scipy.signal import lfilter

    a, w0 = 10 ** (gain_db / 40), 2 * np.pi * freq / RATE
    alpha = np.sin(w0) / (2 * q)
    b = [1 + alpha * a, -2 * np.cos(w0), 1 - alpha * a]
    den = [1 + alpha / a, -2 * np.cos(w0), 1 - alpha / a]
    return lfilter(b, den, wav).astype(np.float32)


CAPTION_CORPORA = ("paraspeechcaps", "librittsp")
SHIFTS = ("louder", "quieter", "faster", "slower", "higher", "lower")
SHIFT_SAID = {  # what the agent says about a delivery shift from the first segment to the second
    "louder": ("You just got a lot louder.", "That last part was much louder."),
    "quieter": ("You just got much quieter.", "You dropped your volume just now."),
    "faster": ("You sped up just now.", "You're talking faster now than a moment ago."),
    "slower": ("You slowed down just now.", "You're speaking more slowly than before."),
    "higher": ("Your voice just went up in pitch.", "You're speaking higher now than a moment ago."),
    "lower": ("Your voice just dropped lower.", "You're speaking lower now than before."),
}
STYLE_SHIFT = {"loud": "louder", "whisper": "quieter", "fast": "faster", "slow": "slower",
               "highpitch": "higher", "lowpitch": "lower"}  # fmt: skip


def _level(rng: np.random.Generator, effort: str | None) -> float:
    lo, hi = styles.EFFORT_LUFS[effort] if effort else (-39.0, -15.0)
    return round(float(rng.uniform(lo, hi)), 1)


def draw_view(rng: np.random.Generator, view: int, effort: str | None = None, codec: bool = False) -> dict:
    """The v3 views of a clip: 0 clean (re-levelled), 1 channel (noise, room, EQ, codec), 2 prosody
    (pitch and / or tempo, recomputed labels; a light channel sometimes)."""
    aug = {"lufs": _level(rng, effort), "pitch": 0.0, "tempo": 1.0, "view": view}
    if view == 1:
        if rng.random() < 0.6:
            kind = str(rng.choice(["white", "pink", "brown"]))
            aug["noise"] = {"kind": kind, "snr": round(float(rng.uniform(5, 30)), 1)}
        if rng.random() < 0.5:
            aug["rt60"] = round(float(rng.uniform(0.2, 0.8)), 2)
        if rng.random() < 0.5:
            aug["eq"] = {"freq": round(float(rng.uniform(300, 4000))), "gain": round(float(rng.uniform(-6, 6)), 1)}
        if codec and rng.random() < 0.5:
            aug["codec"] = {"format": "mp3", "kbps": int(rng.choice([24, 32, 48, 64]))}
    elif view == 2:
        which = rng.random()
        if which < 0.7:
            aug["pitch"] = round(float(rng.choice([-1, 1]) * rng.uniform(1, 3)), 2)
        if which >= 0.4:
            aug["tempo"] = round(float(rng.uniform(0.8, 1.25)), 3)
        if rng.random() < 0.2:
            kind = str(rng.choice(["white", "pink", "brown"]))
            aug["noise"] = {"kind": kind, "snr": round(float(rng.uniform(15, 30)), 1)}
    return aug


def mp3(wav: np.ndarray, kbps: int) -> np.ndarray:
    """`wav` (16 kHz) through an MP3 encoder and back (ffmpeg / LAME), same length."""
    import subprocess

    raw = ["-f", "f32le", "-ar", str(RATE), "-ac", "1"]
    cmd = ["ffmpeg", "-v", "error", *raw, "-i", "pipe:0", "-c:a", "libmp3lame", "-b:a", f"{kbps}k", "-f", "mp3",
           "pipe:1"]  # fmt: skip
    enc = subprocess.run(cmd, input=wav.astype(np.float32).tobytes(), capture_output=True, check=True)
    dec = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", *raw, "pipe:1"], input=enc.stdout,
                         capture_output=True, check=True)  # fmt: skip
    out = np.frombuffer(dec.stdout, np.float32)
    return np.pad(out, (0, max(0, len(wav) - len(out))))[: len(wav)].copy()


def segment(clip: np.ndarray, aug: dict, rng: np.random.Generator) -> np.ndarray:
    """A clip with an augmentation's pitch / tempo, room, EQ, codec and level (no padding, no noise)."""
    from ..speaker.channel import convolve, perturb, room_response, set_loudness

    wav = clip.astype(np.float32)
    if aug["pitch"] or aug["tempo"] != 1.0:
        wav = perturb(wav, aug["pitch"], aug["tempo"])
    if aug.get("rt60"):
        wav = convolve(wav, room_response(aug["rt60"], rng)).astype(np.float32)
    if aug.get("eq"):
        wav = _peaking(wav, aug["eq"]["freq"], aug["eq"]["gain"])
    if aug.get("codec"):
        wav = mp3(set_loudness(wav, -23.0), aug["codec"]["kbps"])
    return set_loudness(wav, aug["lufs"])


def augment(clip: np.ndarray, aug: dict, rng: np.random.Generator) -> np.ndarray:
    """The user's 16 kHz audio of an augmented clip: whole frames, 0.4 s of silence (or the noise)
    before and 0.5 s after, so the front end hears the utterance end."""
    from ..speaker.channel import colored_noise

    wav = segment(clip, aug, rng)
    out = np.concatenate((np.zeros(int(0.4 * RATE), np.float32), wav, np.zeros(int(0.5 * RATE), np.float32)))
    out = np.pad(out, (0, -len(out) % FRAME))
    if aug.get("noise"):
        level = np.sqrt(np.mean(wav**2)) / 10 ** (aug["noise"]["snr"] / 20)
        out = out + (colored_noise(len(out), aug["noise"]["kind"], rng) * level).astype(np.float32)
    return np.clip(out, -1, 1).astype(np.float32)


def _load(item: dict, root: str) -> np.ndarray:
    from ..audio import load_audio
    from ..speaker.corpora import CLIP_RATE, clip_path
    from ..speaker.external import read_clip

    return read_clip(item) if "audio" in item else load_audio(clip_path(root, item["clip"]), CLIP_RATE)


def _prepare(job: tuple) -> tuple[np.ndarray, dict]:
    """(item, view, seed, root, options) -> its augmented 16 kHz audio and the augmentation (a pool task;
    seeded by the clip id, so a copy is the same however the work is split). Options: `effort_lufs`,
    `codec`, and `partner` (a second clip of the speaker: a two-segment delivery shift; `view` is then
    "shift")."""
    import zlib

    item, variant, seed, root, opts = job
    salt = 99 if variant == "shift" else variant
    rng = np.random.default_rng([seed, zlib.crc32(item["clip"].encode()), salt])
    effort = styles.vocal_effort(item) if opts.get("effort_lufs") else None
    if variant == "shift":
        return _prepare_shift(item, opts["partner"], rng, root, opts)
    aug = draw_view(rng, variant, effort, opts.get("codec", False))
    return augment(_load(item, root), aug, rng), aug


def _prepare_shift(first: dict, second: dict, rng: np.random.Generator, root: str, opts: dict):
    """Two clips of one speaker back to back: the first clean, the second with a delivery shift (its own
    EARS style when it has one that the first lacks, else louder / quieter / faster / slower / higher /
    lower by a clear margin). The front end's dynamic window (3.5 s) then hears the second."""
    effort = styles.vocal_effort(first) if opts.get("effort_lufs") else None
    a = {"lufs": _level(rng, effort if effort != "loud" else None), "pitch": 0.0, "tempo": 1.0}
    a["lufs"] = float(np.clip(a["lufs"], -33, -21))  # (room to go up or down)
    style = styles.ears_tags(second["clip"]).get("style")
    first_style = styles.ears_tags(first["clip"]).get("style")
    b = {"pitch": 0.0, "tempo": 1.0}
    if style in STYLE_SHIFT and first_style in (None, "regular"):
        kind = STYLE_SHIFT[style]
        b["lufs"] = {"louder": a["lufs"] + 8, "quieter": a["lufs"] - 8}.get(kind, a["lufs"])
        b["natural"] = style
    else:
        kind = str(rng.choice(SHIFTS))
        b["lufs"] = a["lufs"]
        if kind in ("louder", "quieter"):
            b["lufs"] = a["lufs"] + (1 if kind == "louder" else -1) * float(rng.uniform(8, 12))
        elif kind in ("faster", "slower"):
            b["tempo"] = round(float(rng.uniform(1.2, 1.3) if kind == "faster" else rng.uniform(0.75, 0.83)), 3)
        else:
            b["pitch"] = round(float((1 if kind == "higher" else -1) * rng.uniform(2.5, 4)), 2)
    b["lufs"] = round(float(np.clip(b["lufs"], -42, -12)), 1)
    wav_a = segment(_load(first, root), a, rng)
    wav_b = segment(_load(second, root), b, rng)
    gap = np.zeros(int(rng.uniform(0.4, 0.8) * RATE), np.float32)
    lead, tail = np.zeros(int(0.4 * RATE), np.float32), np.zeros(int(0.5 * RATE), np.float32)
    out = np.concatenate((lead, wav_a, gap, wav_b, tail))
    out = np.pad(out, (0, -len(out) % FRAME))
    aug = {**a, "view": "shift", "shift": {"kind": kind, "partner": second["clip"], **b}}
    return np.clip(out, -1, 1).astype(np.float32), aug


# ------------------------------------------------------------------------------------------ facts
def _changed(aug: dict) -> set[str]:
    """What the augmentation changed: `pitch`, `tempo`, `channel` (noise / reverberation / EQ / codec)."""
    out = set()
    if aug["pitch"]:
        out.add("pitch")
    if aug["tempo"] != 1.0:
        out.add("tempo")
    if aug.get("noise") or aug.get("rt60") or aug.get("eq") or aug.get("codec"):
        out.add("channel")
    return out


def facts(item: dict, aug: dict, u: np.ndarray, edges: dict) -> dict:
    """The verified facts about an augmented clip (`item`: its profile record or manifest item; `u`
    its update's `u_phys`; `edges`: `molly.speaker.profiles.measure_edges` plus `iqr` tertiles)."""
    from ..speaker.channel import loudness_label

    labels = dict(item.get("labels", {}))
    changed = _changed(aug)
    out = {a: labels[a] for a in ("gender", "age", "dialect", "native_language", "nationality") if a in labels}
    pitch_edges = edges["pitch_hz"].get(labels.get("gender", "")) or edges.get("pitch_all")
    if item.get("f0") and pitch_edges:
        f0 = item["f0"] * 2 ** (aug["pitch"] / 12)
        out["pitch"] = ("low", "medium", "high")[int(np.searchsorted(pitch_edges, f0))]
    if item.get("rate") and edges["rate_syllables_per_s"]:
        rate = item["rate"] * aug["tempo"]
        out["rate"] = ("slow", "average", "fast")[int(np.searchsorted(edges["rate_syllables_per_s"], rate))]
    out["loudness"] = loudness_label(aug["lufs"])
    tags = styles.ears_tags(item.get("clip", ""))
    if tags.get("style") in ("fast", "slow") and "tempo" in changed:
        tags.pop("style")
    if tags.get("style") in ("highpitch", "lowpitch") and "pitch" in changed:
        tags.pop("style")
    out |= {k: v for k, v in tags.items() if k in ("style", "emotion")}
    said = dict(item.get("facts", {}))  # (corpus facts, in the agent's words)
    for dim, cause in (("pitch", "pitch"), ("rate", "tempo")):
        if cause in changed or dim in out:  # (untrue now, or a measured label says it)
            said.pop(dim, None)
    if "age" in out:
        said.pop("age", None)
    out["said"] = said
    out["tags"] = [  # (voice qualities only: no accent / nationality tags)
        t for t in styles.voice_tags(item.get("tags", []))
        if not any(c in t.lower() for k in changed for c in styles.TAG_CONFLICTS[k])
    ]  # fmt: skip
    out["captions"] = [] if changed else list(item.get("captions", []))
    out["environment"] = {"noise": aug.get("noise"), "rt60": aug.get("rt60")}
    out["f0_iqr_st"] = float(u[PHYS.index("f0_iqr_st")])
    if effort := styles.vocal_effort(item):  # (vocal effort, not the playback level, is what it says)
        out.pop("loudness", None)
        out["effort"] = effort
    return out


def shift_facts(first: dict, second: dict, aug: dict, u: np.ndarray, edges: dict) -> dict:
    """The facts of a two-segment item: the speaker's, the second segment's delivery (what the
    agent heard last), and the shift between them."""
    from ..speaker.channel import loudness_label

    b = aug["shift"]
    second_aug = {"lufs": b["lufs"], "pitch": b["pitch"], "tempo": b["tempo"]}
    out = facts(second, second_aug, u, edges)
    out["captions"], out["tags"] = [], []
    out["loudness"] = loudness_label(b["lufs"])
    out.pop("effort", None)
    out.pop("style", None)
    out["shift"] = b["kind"]
    return out


def dimensions(f: dict) -> list[str]:
    """The dimensions the facts `f` can say something about."""
    dims = [d for d in (*TEARS_FACTS, "style", "emotion", "shift") if d in f]
    dims += [f"said:{d}" for d in f["said"]]
    return dims + ["environment", "expressiveness"] + (["tags"] if f["tags"] else [])


def sentence(dim: str, f: dict, rng: np.random.Generator, edges: dict) -> str:
    """One spoken sentence about the dimension `dim` of `f`."""
    if dim in TEARS_FACTS:
        return answer(dim, f, rng)
    if dim in ("style", "emotion"):
        return styles.say(dim, f[dim], rng)
    if dim == "shift":
        return str(rng.choice(SHIFT_SAID[f["shift"]]))
    if dim.startswith("said:"):
        return f["said"][dim.removeprefix("said:")]
    if dim == "environment":
        return styles.environment(f["environment"]["noise"], f["environment"]["rt60"], rng)
    if dim == "expressiveness":
        return styles.expressiveness(f["f0_iqr_st"], edges["iqr"], rng)
    tags = [str(t) for t in rng.permutation(f["tags"])[:3]]
    listed = tags[0] if len(tags) == 1 else ", ".join(tags[:-1]) + " and " + tags[-1]
    return str(rng.choice([f"Your voice comes across as {listed}.", f"I'd describe your voice as {listed}."]))


def describe(f: dict, rng: np.random.Generator, edges: dict) -> str:
    """A description of 3-6 of the facts `f`, in random order."""
    dims = dimensions(f)
    chosen = rng.permutation(dims)[: int(rng.integers(3, 7))]
    return " ".join(sentence(str(d), f, rng, edges) for d in chosen)


def physics_targets(item: dict, aug: dict, u: np.ndarray) -> dict[str, float | None]:
    """What a copy's z should tell (`TARGETS`): the clip's measured F0 (semitones re 100 Hz) and syllable
    rate under the copy's pitch / tempo shift, its speech level (LUFS), and the F0 spread its update
    measured (`u`: its `u_phys`). A two-segment item has the spread only (its level, F0 and rate change
    halfway)."""
    shift = aug.get("view") == "shift"
    f0, rate = item.get("f0"), item.get("rate")
    return {
        "f0_st": None if shift or not f0 else 12 * float(np.log2(f0 / 100)) + aug["pitch"],
        "lufs": None if shift else aug["lufs"],
        "rate": None if shift or not rate else rate * aug["tempo"],
        "f0_iqr_st": float(u[PHYS.index("f0_iqr_st")]),
    }


# ------------------------------------------------------------------------------------------ build
@torch.no_grad()
def codes0(mimi, wavs16: list[np.ndarray]) -> list[np.ndarray]:
    """Mimi's semantic code of every frame of 16 kHz clips (whole frames), in one padded batch (Mimi's
    encoder is causal: the padding at the end changes nothing before it)."""
    import soxr

    frames = [len(w) // FRAME for w in wavs16]
    x = np.zeros((len(wavs16), 1, max(frames) * FRAME_SIZE), np.float32)
    for i, (w, n) in enumerate(zip(wavs16, frames, strict=True)):
        up = soxr.resample(w, RATE, SAMPLE_RATE)[: n * FRAME_SIZE]
        x[i, 0, : len(up)] = up
    codes = mimi.encode(torch.from_numpy(x).to(mimi.device))[:, 0].cpu().numpy()  # [B, T]
    return [c[:n] for c, n in zip(codes, frames, strict=True)]


def gpu_batches(seconds: list[float], budget: float) -> list[list[int]]:
    """Indices grouped by length so that each group's padded length (its size times its longest clip)
    stays within `budget` seconds (a longer clip goes alone): what bounds Mimi's and the front end's
    memory, whatever mix of short clips and two-segment shift items a batch holds."""
    groups: list[list[int]] = []
    for j in sorted(range(len(seconds)), key=lambda j: seconds[j]):
        if groups and (len(groups[-1]) + 1) * seconds[j] <= budget:
            groups[-1].append(j)
        else:
            groups.append([j])
    return groups


def clip_items(cfg: ClipsConfig) -> tuple[list[dict], list[dict]]:
    """The build's train / dev clips plus the audited manifest items; and the build's profiles."""
    from ..speaker.external import audit, read_manifest
    from ..speaker.profiles import load_profiles

    profiles = load_profiles(cfg.data)
    items = [r for r in profiles if r["split"] in ("train", "dev")]
    if cfg.manifest:
        known = {r["clip"] for r in profiles}
        extra = audit(read_manifest(cfg.manifest), profiles, cfg.root, cfg.device, cfg.audit_threshold)
        items += [it for it in extra if it["clip"] not in known]
    if cfg.max_clips:
        items = [it for split in ("train", "dev") for it in [x for x in items if x["split"] == split][: cfg.max_clips]]
    return items, profiles


def clip_jobs(cfg: ClipsConfig, items: list[dict]) -> list[tuple]:
    """Every clip copy to embed, in a fixed order: `_prepare`'s jobs `(item, view, seed, root, options)`,
    three views of each clip (the caption corpora `caption_views`), and for a `shift` share of the clips
    one two-segment item with another clip of the same speaker."""
    from collections import defaultdict

    opts = {"effort_lufs": cfg.effort_lufs, "codec": cfg.codec}
    jobs = []
    for it in items:
        n = cfg.caption_views if it.get("corpus") in CAPTION_CORPORA else 3
        jobs += [(it, v, cfg.seed, cfg.root, opts) for v in range(n)]
    by_speaker = defaultdict(list)
    for it in items:
        by_speaker[(it["split"], it["speaker"])].append(it)
    rng = np.random.default_rng([cfg.seed, 7])
    for it in items:
        peers = [q for q in by_speaker[(it["split"], it["speaker"])] if q["clip"] != it["clip"]]
        if peers and rng.random() < cfg.shift:
            jobs.append((it, "shift", cfg.seed, cfg.root, {**opts, "partner": peers[int(rng.integers(len(peers)))]}))
    return jobs


def embed_clips(cfg: ClipsConfig, jobs: list[tuple], out: Path) -> Path:
    """Mimi and the front end on this shard's clip copies (`jobs[shard::shards]`): the updates in
    `updates/<name>.part-NN.bin` and one record per copy in `records/part-NN.jsonl` (the copy's job,
    its store row and augmentation, its update's u_phys)."""
    from tqdm import tqdm

    from ..checkpoint import load_mimi
    from .cache import UpdateStore

    frontend_cfg = VoiceConfig.parse(cfg.voice).frontend
    part = f"part-{cfg.shard:02d}"
    records_path = out / "records" / f"{part}.jsonl"
    if records_path.exists():
        return records_path
    # (workers forked before CUDA starts: no forkserver re-importing the entry module, e.g. a cloud runner's)
    pool = ProcessPoolExecutor(cfg.workers, mp_context=multiprocessing.get_context("fork"))
    pool.submit(int).result()  # (a fork pool starts every worker at its first task)
    mimi = load_mimi(cfg.repo, device=cfg.device)
    frontend = FrontEnd(frontend_cfg, cfg.device)
    phys = frontend.layout.branches["phys"]
    mine = list(range(cfg.shard, len(jobs), cfg.shards))
    batches = [mine[b : b + cfg.batch_size] for b in range(0, len(mine), cfg.batch_size)]
    records, misses = [], 0
    store = UpdateStore(out / "updates" / f"{frontend_cfg.name}.{part}.bin", frontend.layout.size)
    with pool, tqdm(total=len(mine), desc=f"clips {part}", unit="clip") as bar:
        pending = [pool.map(_prepare, [jobs[k] for k in b]) for b in batches[:2]]
        for i, batch in enumerate(batches):
            prepared = list(pending[i])
            if i + 2 < len(batches):
                pending.append(pool.map(_prepare, [jobs[k] for k in batches[i + 2]]))
            wavs = [w for w, _ in prepared]
            updates = [None] * len(wavs)
            for sub in gpu_batches([len(w) / RATE for w in wavs], cfg.max_batch_seconds):
                sw = [wavs[j] for j in sub]
                ran = frontend.run([w.reshape(-1, FRAME) for w in sw], codes0(mimi, sw), last_only=True)
                for j, us in zip(sub, ran, strict=True):
                    updates[j] = us
            for k, (_, aug), us in zip(batch, prepared, updates, strict=True):
                if not us:  # (the update after the utterance's end heard the whole clip; none: no speech)
                    misses += 1
                    continue
                it, view = jobs[k][0], jobs[k][1]
                row = store.add(us[-1].features)
                u = us[-1].features[phys].astype(np.float32)
                records.append({"job": k, "clip": it["clip"], "view": view, "row": row, "aug": aug, "u": u.tolist()})
            bar.update(len(batch))
    store.close()
    print(f"{part}: {len(records)} clip copies, {misses} in which the gate heard no speech")
    records_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = records_path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in records))
    tmp.replace(records_path)
    return records_path


class _Store:  # (what `write_index` needs of a finished store)
    def __init__(self, path: Path, size: int, rows: int) -> None:
        self.path, self.size, self.rows = path, size, rows


def merge_updates(out: Path, name: str, size: int, shards: int) -> tuple[_Store, list[dict]]:
    """The shards' stores concatenated into `updates/<name>.bin` and their records with global rows."""
    path = out / "updates" / f"{name}.bin"
    records, rows = [], 0
    with path.open("wb") as fh:
        for shard in range(shards):
            part = f"part-{shard:02d}"
            src = out / "updates" / f"{name}.{part}.bin"
            recs = [json.loads(line) for line in (out / "records" / f"{part}.jsonl").read_text().splitlines()]
            data = src.read_bytes()
            n = len(data) // (2 * size)
            fh.write(data)
            records += [{**r, "row": r["row"] + rows} for r in recs]
            rows += n
    records.sort(key=lambda r: r["job"])
    return _Store(path, size, rows), records


def write_clips(cfg: ClipsConfig, items: list[dict], profiles: list[dict], out: Path) -> None:
    """Merge the shards' updates and write every copy's record (`clips.jsonl`) and the summary (`clips.json`)."""
    from ..speaker.profiles import measure_edges

    frontend_cfg = VoiceConfig.parse(cfg.voice).frontend
    store, records = merge_updates(out, frontend_cfg.name, frontend_cfg.layout.size, cfg.shards)
    by_clip = {it["clip"]: it for it in items}
    edges = measure_edges(profiles)
    iqr = [r["u"][PHYS.index("f0_iqr_st")] for r in records if by_clip[r["clip"]]["split"] == "train"]
    edges["iqr"] = tuple(np.percentile(iqr, [100 / 3, 200 / 3]).tolist()) if iqr else (1.0, 3.0)
    rows = []
    for r in records:
        it, u = by_clip[r["clip"]], np.asarray(r["u"], np.float32)
        if r["view"] == "shift":
            f = shift_facts(it, by_clip[r["aug"]["shift"]["partner"]], r["aug"], u, edges)
        else:
            f = facts(it, r["aug"], u, edges)
        rows.append({"clip": it["clip"], "speaker": it["speaker"], "corpus": it.get("corpus"), "split": it["split"],
                     "view": r["view"], "aug": r["aug"], "facts": f, "targets": physics_targets(it, r["aug"], u),
                     "row": r["row"]})  # fmt: skip
    for k, text in (_llm_descriptions(cfg, out, rows, edges) if cfg.llm else {}).items():
        rows[k]["description"] = text
    with (out / "clips.jsonl").open("w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    info = {"config": asdict(cfg), "frontend": frontend_cfg.name, "store": os.path.relpath(store.path, out),
            "size": store.size, "rows": store.rows, "copies": len(rows), "edges": edges}  # fmt: skip
    (out / "clips.json").write_text(json.dumps(info, indent=1))
    print(f"{out}: {len(rows)} clip copies")


def build_clips(cfg: ClipsConfig) -> None:
    """Embed (`shard` of `shards`) and, unless `stop_after="embed"`, merge every shard: one machine runs
    it whole; several run `--shard i --shards n --stop-after embed`, then one runs `--shards n` again
    (its embedding is already done) to merge."""
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    items, profiles = clip_items(cfg)
    jobs = clip_jobs(cfg, items)
    if cfg.shards == 1 or cfg.stop_after == "embed":
        embed_clips(cfg, jobs, out)
    if cfg.stop_after == "embed":
        return
    missing = [i for i in range(cfg.shards) if not (out / "records" / f"part-{i:02d}.jsonl").exists()]
    if missing:
        raise FileNotFoundError(f"clip shards {missing} are not embedded yet")
    write_clips(cfg, items, profiles, out)


def load_clips(path: str | Path) -> tuple[list[dict], np.ndarray, dict]:
    """A `build_clips` directory: its records, the update store `[rows, F]` (float16, memory-mapped)
    and its summary (`clips.json`)."""
    path = Path(path)
    info = json.loads((path / "clips.json").read_text())
    rows = [json.loads(line) for line in (path / "clips.jsonl").read_text().splitlines()]
    store = np.memmap(path / info["store"], dtype=np.float16, mode="r", shape=(info["rows"], info["size"]))
    return rows, store, info


_LLM_FACTS = (
    "Facts about a speaker, verified from metadata and measurements of their recording:\n{facts}\n"
    "Write 3 different ways a friendly voice assistant could describe this person's voice to them, in "
    "the second person, 2 to 4 short spoken sentences each. Use only these facts, mention 3 to 5 of them "
    "in any order, never add anything else (no appearance, no personality), and spell out all numbers. "
    'Return JSON: {{"descriptions": ["...", "...", "..."]}}'
)
_LLM_CAPTION = (
    'A recording of a speaker was described like this: "{caption}"\n'
    "Rewrite it as what a friendly voice assistant would say to that speaker about their voice: second "
    "person, 1 to 3 short spoken sentences, the same content only (nothing added, nothing about appearance "
    'or personality), numbers spelled out. Return JSON: {{"description": "..."}}'
)


def _llm_descriptions(cfg: ClipsConfig, out: Path, rows: list[dict], edges: dict) -> dict[int, str]:
    """By row: an LLM description, from a corpus caption (half the copies that keep one) or the facts."""
    from ..llm import LLM

    llm = LLM(cfg.llm_model, cache=out / "llm.jsonl", base_url=cfg.llm_base_url)
    prompts = []
    for k, row in enumerate(rows):
        f, r = row["facts"], np.random.default_rng([cfg.seed, k])
        if f["captions"] and r.random() < 0.5:
            prompts.append(_LLM_CAPTION.format(caption=str(r.choice(f["captions"]))))
        else:
            lines = [sentence(d, f, r, edges) for d in dimensions(f)]
            prompts.append(_LLM_FACTS.format(facts="\n".join(f"- {line}" for line in lines)))
    out_text = {}
    for k, reply in enumerate(llm.map(prompts)):
        options = [reply["description"]] if isinstance(reply.get("description"), str) else reply.get("descriptions", [])
        options = [d for d in options if isinstance(d, str) and d.strip()]
        if options:
            out_text[k] = str(np.random.default_rng([cfg.seed, k, 1]).choice(options))
    return out_text
