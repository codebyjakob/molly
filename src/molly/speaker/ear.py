"""Train the ear on TEARS (`molly speaker ear`): the heads that tell a user's voice profile from
chunks of their speech (`molly.ear`), and how sure they must be to say so.

    hear       every clip is played through the simulated user channel (a random level, noise and
               reverberation as in the conversations) and cut into chunks by the listener's own
               VAD; training clips several times, under a new channel each. The cloned-voice
               utterances of the build's plans are heard too: a listener hears those as well.
    features   the frozen backbone's mean hidden states per chunk (cached in `<out>/features.*`)
    fit        one classifier per attribute on the chunks of the training speakers, corpora
               weighted equally
    calibrate  on every training clip as judged by heads cross-fitted without its speaker, and
               on the dev speakers: a temperature per attribute; per class, the probability
               from which a guess of it is right `precision` of the time (its threshold for a
               note; none if it never is); on a scale, the same for its two likeliest neighbours
               together; and the offset of the measured loudness
    report     accuracy on the test speakers, per chunk and per clip, next to the majority class;
               what the thresholds keep and how right that is; the measured pitch and loudness

Labels: the clip's own (`profiles.jsonl`), the mood and manner its corpus names
(`profiles.state_labels`), and the background and room of the channel it was heard through.
TIMIT's speakers count as American native speakers of American English here (TEARS has their
dialect region only): without that, nationality is known for VoxCeleb2's celebrities alone and
native language for EARS, and the ear would guess at both for everyone else.
"""

from __future__ import annotations

import json
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..config import FRAME_SIZE, SAMPLE_RATE
from ..ear import Chunker, Ear, EarConfig, Heads, loudness, to_rate
from ..tts import cache_path
from .channel import (
    LOUDNESS_RANGE,
    NOISE_KINDS,
    colored_noise,
    convolve,
    loudness_label,
    room_response,
    set_loudness,
    tts_job,
)
from .corpora import CLIP_RATE, clip_path
from .plan import load_plans
from .profiles import ATTRIBUTES, ORDINAL, RANGED, STATE, join, load_profiles, state_labels, voicing
from .targets import vocabulary

SPEAKER = ("gender", "age", "ethnicity", "nationality", "native_language", "dialect", "height", "weight", "education")
CHANNEL = ("background", "room")  # of how a clip is heard, not of the clip
TIMIT = {"nationality": "American", "native_language": "american english"}  # what the corpus is, if not labelled


@dataclass
class EarTrainConfig:
    data: str  # `molly speaker build` directory (profiles, plans, TTS cache)
    root: str  # TEARS corpora directory
    out: str | None = None  # default: <data>/ear
    passes: int = 2  # times every training clip is heard, each under another channel
    epochs: int = 10
    folds: int = 5  # of the training speakers, for calibration
    precision: float = 0.6  # an attribute is noted from the probability at which its guesses are this often right
    range_precision: float = 0.75  # ... and two neighbouring classes as one, when the user is this often in them
    hidden: int = 512
    device: str = "cuda"
    seed: int = 0


# ------------------------------------------------------------------------------------- hearing
def channel(wav: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """`wav` (16 kHz speech) as a simulated user channel carries it (24 kHz, with a second of
    lead-in): the level, noise and reverberation are drawn as `plan.Planner` draws them.
    Returns the audio and its plan-like description (`lufs`, `noise`, `rt60`)."""
    import soxr

    how = {"lufs": float(rng.uniform(*LOUDNESS_RANGE)), "noise": None, "rt60": None}
    if rng.random() < 0.3:
        how["noise"] = {"kind": sorted(NOISE_KINDS)[int(rng.integers(3))], "snr": float(rng.uniform(5, 30))}
    if rng.random() < 0.3:
        how["rt60"] = float(rng.uniform(0.2, 0.8))
        wav = convolve(wav, room_response(how["rt60"], rng))
    wav = set_loudness(wav, how["lufs"])
    audio = np.concatenate((np.zeros(SAMPLE_RATE, np.float32), soxr.resample(wav, CLIP_RATE, SAMPLE_RATE)))
    audio = np.pad(audio, (0, -len(audio) % FRAME_SIZE + 10 * FRAME_SIZE))
    if how["noise"]:
        level = np.sqrt(np.mean(wav**2)) / 10 ** (how["noise"]["snr"] / 20)
        noise = colored_noise(len(audio) * CLIP_RATE // SAMPLE_RATE + 1, how["noise"]["kind"], rng) * level
        audio = audio + soxr.resample(noise.astype(np.float32), CLIP_RATE, SAMPLE_RATE)[: len(audio)]
    return audio.astype(np.float32), how


def _hear(job: tuple[str, int, int]) -> tuple[list[np.ndarray], dict, dict]:
    """One clip through a channel and the VAD: its chunks of speech (16 kHz), the channel, and
    the loudness and median F0 measured on the speech."""
    from ..audio import load_audio

    path, seed, size = job
    audio, how = channel(load_audio(path, CLIP_RATE), np.random.default_rng(seed))
    chunker = Chunker(size)
    chunks = [c for c in map(chunker.push, audio.reshape(-1, FRAME_SIZE)) if c is not None]
    speech = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
    f0 = voicing(to_rate(speech), CLIP_RATE)[0] if len(speech) >= SAMPLE_RATE else None
    return [to_rate(c) for c in chunks], how, {"lufs": loudness(speech), "f0": f0}


def _seed(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode())


def hear_all(cfg: EarTrainConfig, ear: Ear, out: Path) -> tuple[np.ndarray, list[dict]]:
    """Features `[N, layers, dim]` of every chunk, and one record per item heard: `chunks` (its
    rows), `split`, `speaker`, `corpus`, `labels`, and for clips `truth` (the pitch label, the
    level it was played at) and `measures` (the loudness and F0 measured). Cached in `out`."""
    cache, index = out / "features.npy", out / "features.json"
    if cache.exists() and index.exists():
        return np.load(cache, mmap_mode="r"), json.loads(index.read_text())
    from tqdm import tqdm

    profiles = load_profiles(cfg.data)
    records = {r["clip"]: r for r in profiles}
    jobs, items = [], []
    for r in profiles:
        for k in range(cfg.passes if r["split"] == "train" else 1):
            jobs.append((str(clip_path(cfg.root, r["clip"])), _seed(cfg.seed, r["clip"], k), ear.cfg.chunk))
            items.append({"clip": r["clip"], "tts": False})
    # The cloned-voice utterances the build has made: a listener hears those too. Only what
    # holds for their speaker is known of them.
    said = {
        tts_job(p, t["say"], cfg.root, records[p["clip"]]["transcript"]): p["clip"]
        for p in load_plans(cfg.data).values()
        for t in p["turns"]
        if t.get("say")
    }
    for job, clip in sorted(said.items(), key=lambda item: (item[0].ref_audio, item[0].text)):
        if (path := cache_path(job, Path(cfg.data) / "tts")).exists():
            jobs.append((str(path), _seed(cfg.seed, job.ref_audio, job.text), ear.cfg.chunk))
            items.append({"clip": clip, "tts": True})
    chunks: list[np.ndarray] = []
    with ProcessPoolExecutor() as pool:
        heard = tqdm(pool.map(_hear, jobs, chunksize=16), total=len(jobs), desc="hearing", unit="clip")
        for item, (own, how, measures) in zip(items, heard, strict=True):
            r = records[item["clip"]]
            keep = (*SPEAKER, *CHANNEL) if item["tts"] else (*SPEAKER, "rate", *STATE)
            labels = {**r["labels"], **state_labels(r, how)}
            item |= {"split": r["split"], "speaker": r["speaker"], "corpus": r["corpus"]}
            item |= {"labels": {a: v for a, v in labels.items() if a in keep}, "measures": measures}
            item["truth"] = {} if item["tts"] else {"pitch": r["labels"].get("pitch"), "lufs": how["lufs"]}
            item["chunks"] = [len(chunks), len(chunks) + len(own)]
            chunks += own
    features = np.lib.format.open_memmap(cache, "w+", np.float16, (len(chunks), ear.cfg.layers, ear.cfg.dim))
    order = np.argsort([len(c) for c in chunks], kind="stable")  # equal lengths batch together
    for s in tqdm(range(0, len(order), 256), desc="encoding", unit="batch"):
        idx = order[s : s + 256]
        features[idx] = ear.features([chunks[i] for i in idx]).numpy()
    features.flush()
    index.write_text(json.dumps(items))
    return features, items


# ------------------------------------------------------------------------------------- fitting
def _targets(items: list[dict], classes: dict[str, list[str]], rows: int) -> torch.Tensor:
    """Class ids `[rows, A]` (-1: unknown) of every chunk, from its item's labels."""
    y = torch.full((rows, len(classes)), -1, dtype=torch.long)
    for item in items:
        a, b = item["chunks"]
        for j, (attribute, values) in enumerate(classes.items()):
            if item["labels"].get(attribute) in values:
                y[a:b, j] = values.index(item["labels"][attribute])
    return y


def _scores(pred: np.ndarray, gold: np.ndarray, majority: int) -> dict[str, float]:
    f1 = []
    for c in np.unique(gold):
        tp = ((pred == c) & (gold == c)).sum()
        f1.append(2 * tp / max(1, 2 * tp + ((pred == c) & (gold != c)).sum() + ((pred != c) & (gold == c)).sum()))
    accuracy, base = float((pred == gold).mean()), float((gold == majority).mean())
    return {"n": len(gold), "accuracy": accuracy, "majority": base, "macro_f1": float(np.mean(f1))}


def _threshold(p: torch.Tensor, right: torch.Tensor, precision: float) -> float:
    """The least probability `p` from which guesses are `right` at least `precision` of the time:
    0 if all of them are, above 1 if not even the surest twentieth is."""
    order = torch.argsort(p, descending=True)
    count = torch.arange(1, len(order) + 1)
    precise = right[order].float().cumsum(0) / count >= precision  # the k surest guesses
    enough = torch.nonzero(precise & (count >= max(20, len(order) // 20)))
    k = int(enough[-1]) if len(enough) else -1
    return 1.01 if k < 0 else 0.0 if k == len(order) - 1 else float(p[order][k])


def _neighbours(probs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per row of class probabilities on a scale: the likeliest class and the likelier of its neighbours."""
    top = probs.argmax(-1)
    padded = torch.nn.functional.pad(probs, (1, 1), value=-1.0)  # column c + 1 holds class c
    below, above = padded.gather(1, top[:, None])[:, 0], padded.gather(1, top[:, None] + 2)[:, 0]
    return top, torch.where(above >= below, top + 1, top - 1)


def _fit(ear_cfg: EarConfig, X: torch.Tensor, y: torch.Tensor, items: list[dict], epochs: int, seed: int) -> Heads:
    """Heads trained on the chunks of `items`. Every corpus counts the same, every speaker the
    same within it, every chunk within the speaker; half of the chunks are averaged with another
    of their clip (the listener averages over all it has heard). A class no item has is ruled out."""
    torch.manual_seed(seed)
    heads = Heads(ear_cfg)
    rows = torch.cat([torch.arange(*i["chunks"]) for i in items])
    per_speaker = Counter(i["speaker"] for i in items for _ in range(*i["chunks"]))
    per_corpus = Counter(s.split("/")[0] for s in per_speaker)
    weight, lo, hi = torch.zeros(len(X)), torch.zeros(len(X), dtype=torch.long), torch.ones(len(X), dtype=torch.long)
    for i in items:
        own = slice(*i["chunks"])
        weight[own] = 1.0 / (per_corpus[i["corpus"]] * per_speaker[i["speaker"]])
        lo[own], hi[own] = i["chunks"][0], i["chunks"][1]
    class_weights, seen = [], []
    for j, size in enumerate(heads.sizes):
        counts = torch.bincount(y[rows, j][y[rows, j] >= 0], minlength=size).float()
        w = torch.where(counts > 0, (counts.sum() / counts.clamp(min=1)).sqrt(), 0.0)
        class_weights.append(w / w[counts > 0].mean() if (counts > 0).any() else w)
        seen.append(counts > 0)
    heads.seen.copy_(torch.cat(seen))
    opt = torch.optim.AdamW(heads.parameters(), lr=1e-3, weight_decay=0.05)
    heads.train()
    for _ in range(epochs):
        for _ in range(max(1, len(rows) // 256)):
            batch = torch.multinomial(weight, 256, replacement=True)
            other = lo[batch] + (torch.rand(256) * (hi[batch] - lo[batch])).long()
            x = torch.where(torch.rand(256, 1, 1) < 0.5, (X[batch].float() + X[other].float()) / 2, X[batch].float())
            logits = heads(x)
            loss = 0.0
            for j in range(len(heads.sizes)):
                known = y[batch, j] >= 0
                if known.any() and class_weights[j].any():
                    targets = logits[j][known], y[batch, j][known]
                    loss = loss + F.cross_entropy(*targets, weight=class_weights[j], label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return heads.eval()


@torch.no_grad()
def _clip_log_probs(heads: Heads, X: torch.Tensor, items: list[dict]) -> torch.Tensor:
    """Per item, the mean over its chunks of every attribute's class log-probabilities: `[n, S]`."""
    means = [torch.cat([z.log_softmax(-1) for z in heads(X[slice(*i["chunks"])])], -1).mean(0) for i in items]
    return torch.stack(means)


def train_ear(cfg: EarTrainConfig) -> dict:
    out = Path(cfg.out or Path(cfg.data) / "ear")
    out.mkdir(parents=True, exist_ok=True)
    profiles = load_profiles(cfg.data)
    classes = {a: v for a, v in vocabulary(profiles).items() if a not in ("pitch", "loudness")}
    classes |= {a: list(v) for a, v in STATE.items()}
    meta = json.loads((Path(cfg.data) / "profiles.meta.json").read_text())
    f0 = [r["f0"] for r in profiles if r["split"] == "train" and r["f0"] is not None]
    pitch = {**meta["pitch_hz"], "": np.percentile(f0, [100 / 3, 200 / 3]).tolist()}
    ear = Ear(EarConfig(attributes=classes, hidden=cfg.hidden, pitch_hz=pitch), device=cfg.device)
    features, items = hear_all(cfg, ear, out)
    ear.encoder.cpu()  # the heads are small enough for the CPU: the GPU is free again
    torch.cuda.empty_cache()
    X = torch.from_numpy(np.asarray(features))  # float16, in memory
    labelled = _targets(items, classes, len(X))  # by the corpora alone: what the report goes by
    for item in items:
        if item["corpus"] == "timit":
            item["labels"] = {**TIMIT, **item["labels"]}
    y = _targets(items, classes, len(X))
    items = [i for i in items if i["chunks"][1] > i["chunks"][0]]  # (a clip the VAD found no speech in)
    part = {split: [i for i in items if i["split"] == split] for split in ("train", "dev", "test")}

    # Cross-fit over the training speakers: every clip is judged by heads that never heard its
    # speaker, which makes all of them (and the dev speakers) the calibration set.
    rng = np.random.default_rng(cfg.seed)
    speakers = sorted({i["speaker"] for i in part["train"]})
    fold = dict(zip(rng.permutation(speakers).tolist(), np.arange(len(speakers)) % cfg.folds, strict=True))
    calibration, log_probs = [], []
    for k in range(cfg.folds):
        held = [i for i in part["train"] if fold[i["speaker"]] == k]
        heads = _fit(ear.cfg, X, y, [i for i in part["train"] if fold[i["speaker"]] != k], cfg.epochs, cfg.seed + k)
        calibration += held
        log_probs.append(_clip_log_probs(heads, X, held))
        print(f"fold {k + 1} of {cfg.folds}: {len(held)} clips judged", flush=True)
    ear.heads = heads = _fit(ear.cfg, X, y, part["train"], cfg.epochs, cfg.seed)
    calibration += part["dev"]
    log_probs = torch.cat((*log_probs, _clip_log_probs(heads, X, part["dev"])))
    gold = torch.stack([y[i["chunks"][0]] for i in calibration])

    def probabilities(attribute: str, log_probs: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        start = ear.blocks[attribute]
        return (log_probs[:, start : start + len(classes[attribute])] / temperature).softmax(-1)

    def guesses(attribute: str, log_probs: torch.Tensor, temperature: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
        """Per clip: the probability and the index of its likeliest class."""
        return probabilities(attribute, log_probs, temperature).max(-1)

    def wide(attribute: str, log_probs: torch.Tensor, target: torch.Tensor, temperature: float):
        """Per clip, for the two likeliest neighbouring classes of a scale: their probability
        together, whether the target is one of them, and whether the two join into a class."""
        probs = probabilities(attribute, log_probs, temperature)
        top, near = _neighbours(probs)
        both = probs.gather(1, top[:, None])[:, 0] + probs.gather(1, near[:, None])[:, 0]
        values = classes[attribute]
        pairs = zip(torch.minimum(top, near).tolist(), torch.maximum(top, near).tolist(), strict=True)
        named = torch.tensor([join(attribute, values[a], values[b]) is not None for a, b in pairs])
        return both, (target == top) | (target == near), named

    # A temperature per attribute, then the probability from which a guess is worth a note.
    temperature, thresholds, ranges, majority = {}, {}, {}, {}
    for j, attribute in enumerate(classes):
        known = gold[:, j] >= 0
        if not known.any():
            continue
        start, target = ear.blocks[attribute], gold[known, j]
        majority[attribute] = int(torch.bincount(target).argmax())
        block = log_probs[known, start : start + len(classes[attribute])]
        grid = np.geomspace(0.05, 5.0, 40)
        temperature[attribute] = float(grid[int(np.argmin([F.cross_entropy(block / t, target).item() for t in grid]))])
        p, pred = guesses(attribute, log_probs[known], temperature[attribute])
        thresholds[attribute] = {  # per class guessed; one never guessed here is never noted
            value: _threshold(p[pred == c], (pred == target)[pred == c], cfg.precision) if (pred == c).any() else 1.01
            for c, value in enumerate(classes[attribute])
        }
        if attribute in RANGED and max(thresholds[attribute].values()) > 0:
            both, within, named = wide(attribute, log_probs[known], target, temperature[attribute])
            ranges[attribute] = _threshold(both[named], within[named], cfg.range_precision)
    lufs = [i["measures"]["lufs"] - i["truth"]["lufs"] for i in calibration if i["truth"] and i["measures"]["lufs"]]
    offset = float(np.median(lufs)) if lufs else 0.0
    ear.cfg = replace(
        ear.cfg, temperature=temperature, thresholds=thresholds, range_thresholds=ranges, loudness_offset=offset
    )

    # Report on the test speakers' clips.
    test = [i for i in part["test"] if not i["tts"]]
    log_probs, gold = _clip_log_probs(heads, X, test), torch.stack([labelled[i["chunks"][0]] for i in test])
    report: dict = {"clips": {"calibration": len(calibration), "test": len(test)}, "attributes": {}}
    for j, attribute in enumerate(classes):
        known = gold[:, j] >= 0
        if not known.any():
            continue
        p, pred = guesses(attribute, log_probs[known], temperature.get(attribute, 1.0))
        floor = torch.tensor([thresholds.get(attribute, {}).get(value, 0.0) for value in classes[attribute]])
        noted = (p >= floor[pred]).numpy()
        pred, target = pred.numpy(), gold[known, j].numpy()
        r = _scores(pred, target, majority.get(attribute, 0))
        r |= {"thresholds": thresholds.get(attribute, {}), "noted": float(noted.mean())}
        r["noted_accuracy"] = float((pred == target)[noted].mean()) if noted.any() else None
        if attribute in ORDINAL:
            r["off_by_one"] = float((np.abs(pred - target) <= 1).mean())
        if attribute in ranges:  # what is not noted as one class may be noted as two neighbours
            both, within, named = wide(attribute, log_probs[known], gold[known, j], temperature[attribute])
            ranged = torch.from_numpy(~noted) & named & (both >= ranges[attribute])
            r |= {"range_threshold": ranges[attribute], "ranged": float(ranged.float().mean())}
            r["ranged_accuracy"] = float(within[ranged].float().mean()) if ranged.any() else None
        report["attributes"][attribute] = r
    loud = [
        loudness_label(i["measures"]["lufs"] - offset) == loudness_label(i["truth"]["lufs"])
        for i in test
        if i["measures"]["lufs"] is not None
    ]
    report["loudness"] = {"n": len(loud), "accuracy": float(np.mean(loud)), "offset_db": offset}
    genders = [classes["gender"][int(k)] for k in guesses("gender", log_probs)[1]]
    high = [
        ATTRIBUTES["pitch"][int(np.searchsorted(pitch.get(g) or pitch[""], i["measures"]["f0"]))] == i["truth"]["pitch"]
        for i, g in zip(test, genders, strict=True)
        if i["truth"]["pitch"] is not None and i["measures"]["f0"] is not None
    ]
    report["pitch"] = {"n": len(high), "accuracy": float(np.mean(high)) if high else None}
    report["config"] = asdict(cfg)
    ear.save(out, report)
    return report
