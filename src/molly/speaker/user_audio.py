"""The user's audio of a build's token datasets (`molly speaker audio`), for models that read audio.

The simulator records the token grid, not the audio it fed the model. That audio follows from what
the build keeps: each conversation's plan, TEARS clip and TTS utterances give its user turns
(`molly.speaker.channel`), and the example's turn marks say where they went
(`molly.simulate.user_channel`). It is rebuilt here without the model and checked against the user
codes the model was given: streaming Mimi must give back the semantic code of (nearly) every frame.
The acoustic codes differ in a few percent of the frames, from float rounding alone.

Writes next to each `tokens/<split>/<kind>/tokens.bin` of the build's kinds (`plan.KINDS`):

    user_audio.bin   int16 `[rows, 1280]`: 16 kHz mono, the 80 ms of each token row (silence on
                     the prompt rows)
    user_audio.json  the sample rate, and per example the share of its frames whose semantic code
                     Mimi gave back from the rebuilt audio (written last: then the dataset is done)

16 kHz is the channel's own bandwidth (clips, TTS and noise are made at 16 kHz and resampled to
Mimi's 24 kHz) and the rate speaker models (WavLM, ReDimNet) take. `TokenDataset.user_audio(i)`
reads it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ..checkpoint import PERSONAPLEX_REPO, load_mimi, load_text_tokenizer
from ..config import FRAME_SIZE, SAMPLE_RATE, personaplex_7b
from ..data import TokenDataset
from ..simulate import user_channel
from ..speaker_encoders import FRAME, RATE
from ..tts import cache_path
from .channel import conversation, tts_job
from .plan import KINDS, load_plans
from .profiles import load_profiles

MIN_AGREEMENT = 0.99  # a turn misplaced by a single frame costs far more


def rebuild(plan: dict, meta: dict, frames: int, root, transcript: str, tts_cache: Path, tokenizer) -> np.ndarray:
    """The 24 kHz user audio `[frames, FRAME_SIZE]` of an example's dialogue (`meta`: its index entry)."""
    tts = {}
    for turn in plan["turns"]:
        if turn.get("say"):
            job = tts_job(plan, turn["say"], root, transcript)
            if not (path := cache_path(job, tts_cache)).exists():
                raise FileNotFoundError(f"{plan['id']}: its TTS output {path} is missing")
            tts[job] = path
    conv = conversation(plan, root, transcript, tts, tokenizer, channel_version=meta.get("channel_version", 0))
    return user_channel(conv, meta["turns"], frames)


def to_16k(pcm: np.ndarray) -> np.ndarray:
    """24 kHz frames `[T, 1920]` -> int16 16 kHz frames `[T, 1280]`."""
    import soxr

    n = len(pcm) * FRAME
    wav = soxr.resample(pcm.reshape(-1), SAMPLE_RATE, RATE)[:n]
    wav = np.pad(wav, (0, n - len(wav)))
    return (np.clip(wav, -1, 1) * 32767).round().astype(np.int16).reshape(-1, FRAME)


@torch.no_grad()
def agreement(mimi, pcms: list[np.ndarray | None], codes: list[np.ndarray], batch_size: int) -> np.ndarray:
    """Per conversation: the share of its frames whose semantic code `codes[T]` streaming Mimi gives
    back from `pcms[T, 1920]` (0 for a conversation without audio). `mimi` streams `batch_size` rows."""
    T = max(len(c) for c in codes)
    x = torch.zeros(batch_size, T, FRAME_SIZE, device=mimi.device)
    for j, p in enumerate(pcms):
        if p is not None:
            x[j, : len(p)] = torch.from_numpy(p).to(mimi.device)
    mimi.reset_streaming()
    got = torch.stack([mimi.encode_frame(x[:, t, None])[:, 0] for t in range(T)], 1).cpu().numpy()
    pairs = enumerate(zip(pcms, codes, strict=True))
    return np.array([0.0 if p is None else np.mean(got[j, : len(c)] == c) for j, (p, c) in pairs])


def write_user_audio(
    data: str | Path, root: str | Path, device: str = "cuda", batch_size: int = 32, repo: str = PERSONAPLEX_REPO
) -> None:
    from tqdm import tqdm

    out = Path(data)
    transcripts = {r["clip"]: r["transcript"] for r in load_profiles(out)}
    plans = load_plans(out)
    tokenizer = load_text_tokenizer(repo)
    mimi = load_mimi(repo, device=device)
    semantic = personaplex_7b().user_streams.start
    paths = sorted(p.parent for p in (out / "tokens").glob("*/*/index.json") if p.parent.name in KINDS)
    mimi.start_streaming(batch_size)
    for path in paths:
        ds, done = TokenDataset(path), path / "user_audio.json"
        if not len(ds):
            continue
        if done.exists() and len(json.loads(done.read_text())["agreement"]) == len(ds):
            continue
        done.unlink(missing_ok=True)
        audio = np.memmap(path / "user_audio.bin", dtype=np.int16, mode="w+", shape=(len(ds.tokens), FRAME))
        audio[:] = 0
        scores = np.zeros(len(ds))
        order = np.argsort(ds.examples[:, 2] - ds.examples[:, 1], kind="stable")  # longest dialogue first
        with tqdm(total=len(ds), desc=str(path.relative_to(out)), unit="conv") as bar:
            for b in range(0, len(ds), batch_size):
                idx = order[b : b + batch_size]
                pcms, codes = [], []
                for i in idx:
                    offset, length, prompt = (int(v) for v in ds.examples[i])
                    plan, meta = plans[ds.meta[i]["id"]], ds.meta[i]
                    transcript = transcripts.get(plan["clip"], "")
                    try:
                        pcm = rebuild(plan, meta, length - prompt, root, transcript, out / "tts", tokenizer)
                    except ValueError as e:  # (the example keeps silence and scores 0)
                        print(f"{meta['id']}: {e}")
                        pcm = None
                    else:
                        audio[offset + prompt : offset + length] = to_16k(pcm)
                    pcms.append(pcm)
                    codes.append(np.asarray(ds.tokens[offset + prompt : offset + length, semantic]))
                scores[idx] = agreement(mimi, pcms, codes, batch_size)
                bar.update(len(idx))
        audio.flush()
        del audio
        info = {"sample_rate": RATE, "frame_samples": FRAME, "agreement": [round(float(s), 4) for s in scores]}
        done.write_text(json.dumps(info))
        bad = np.flatnonzero(scores < MIN_AGREEMENT)
        print(f"{path}: {len(ds)} examples, semantic codes given back: min {scores.min():.4f} mean {scores.mean():.4f}")
        if len(bad):
            worst = ", ".join(f"{ds.meta[i]['id']} {scores[i]:.3f}" for i in bad[np.argsort(scores[bad])][:5])
            print(f"  {len(bad)} below {MIN_AGREEMENT} (their audio is not what the model heard): {worst}")
    mimi.stop_streaming()
