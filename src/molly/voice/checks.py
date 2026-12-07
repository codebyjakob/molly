"""Phase-0 and causal checks of the voice embedding (`molly voice vad-check | diagnose | bench`).

vad-check   recall of the speech gate on TEARS clips made quiet (-39 LUFS), noisy (5 dB SNR) and
            whispered (EARS `whisper` clips), and its false alarms on the silence / noise around
            them, per threshold. Reference speech: the clean clip's frames within 30 dB of its
            loud frames (95th percentile level); `audible_recall` counts only those whose speech is
            at least as strong as the noise added to them (no gate can hear the rest).
diagnose    teacher-forced interventions on held-out dialogues: text NLL with the model's own
            voice, with none (zeroed: z = 0), with another speaker's (swap: each update takes z of the
            previous row's update of the same rank; swap_far: of the least similar row's), and with
            the user's acoustic codebooks 1..7 removed from the LM's input (masked: the voice can only
            come from z), alone and with the swap; on the lexical tokens of replies to voice questions,
            on every word and on all text; the base model's NLL (drift: fine-tuned minus base); how
            open the FiLM gates are on replies and elsewhere; and staleness: the share of reply tokens
            that hear no update made since their question began (`stale`), and that hear none at all
            (`unheard`).
bench       per-frame latency of the whole streaming loop (Mimi encode, front end, voice encoder, LM
            step, Mimi decode) on real or synthetic user audio: P50 / P95 / P99 over all frames and
            over the frames that made a voice update; `--frontend-only` times the front end alone.
"""

from __future__ import annotations

import functools
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from ..config import FRAME_SIZE, SAMPLE_RATE
from .embedding import VoiceConfig
from .frontend import FrontEnd
from .vad import FRAME, RATE, VAD


# ------------------------------------------------------------------------------------- VAD check
def _reference(clip: np.ndarray) -> np.ndarray:
    level = 10 * np.log10(np.mean(clip.reshape(-1, FRAME) ** 2, -1) + 1e-12)
    return level >= max(np.percentile(level, 95) - 30, -70)


def vad_check(
    data: str | Path,
    root: str | Path,
    kind: str = "hybrid",
    thresholds: tuple[float, ...] = (0.2, 0.3, 0.4, 0.5, 0.6),
    clips: int = 200,
    seed: int = 0,
    margin_db: float = 6.0,
) -> dict:
    from ..audio import load_audio
    from ..speaker.channel import colored_noise, set_loudness
    from ..speaker.corpora import CLIP_RATE, clip_path
    from ..speaker.profiles import load_profiles

    rng = np.random.default_rng(seed)
    profiles = [r for r in load_profiles(data) if r["split"] != "test"]
    whispers = [r for r in profiles if "_whisper" in r["clip"]]
    normal = [profiles[i] for i in rng.permutation(len(profiles))[:clips]]
    whispers = [whispers[i] for i in rng.permutation(len(whispers))[:clips]]
    conditions = {  # name: (records, LUFS, SNR or None)
        "clean -24 LUFS": (normal, -24.0, None),
        "quiet -39 LUFS": (normal, -39.0, None),
        "quiet -39 LUFS, 5 dB SNR": (normal, -39.0, 5.0),
        "whisper -39 LUFS": (whispers, -39.0, None),
        "whisper -39 LUFS, 10 dB SNR": (whispers, -39.0, 10.0),
    }
    vad = VAD(kind, margin_db=margin_db)
    pad = RATE // FRAME * FRAME  # 1 s of silence (or noise) around each clip, in whole frames
    report = {}
    for name, (records, lufs, snr) in conditions.items():
        hits, speech, alarms, quiet, heard, audible = (np.zeros(len(thresholds)) for _ in range(6))
        for r in records:
            clip = load_audio(clip_path(root, r["clip"]), CLIP_RATE)
            clip = np.pad(clip, (0, -len(clip) % FRAME))
            ref = np.concatenate((np.zeros(pad // FRAME, bool), _reference(clip), np.zeros(pad // FRAME, bool)))
            wav = np.concatenate((np.zeros(pad), set_loudness(clip, lufs), np.zeros(pad))).astype(np.float32)
            clear = ref.copy()
            if snr is not None:
                speech_rms = np.sqrt(np.mean(wav[pad:-pad] ** 2))
                noise = colored_noise(len(wav), ["white", "pink"][int(rng.integers(2))], rng)
                noise = noise * speech_rms / 10 ** (snr / 20)
                power = lambda x: np.mean(x.reshape(-1, FRAME) ** 2, -1)
                clear &= power(wav) >= power(noise)
                wav = (wav + noise).astype(np.float32)
            state = vad.init_state(1)
            probs = np.array([vad(f[None], state)[0] for f in wav.reshape(-1, FRAME)])
            for j, tau in enumerate(thresholds):
                active = probs > tau
                hits[j] += (active & ref).sum()
                speech[j] += ref.sum()
                outside = np.ones_like(ref)
                outside[pad // FRAME : -pad // FRAME] = False
                alarms[j] += (active & outside).sum()
                quiet[j] += outside.sum()
                heard[j] += (active & clear).sum()
                audible[j] += clear.sum()
        report[name] = {
            f"{tau:g}": {
                "recall": hits[j] / max(1, speech[j]),
                "audible_recall": heard[j] / max(1, audible[j]),
                "false_alarms": alarms[j] / max(1, quiet[j]),
            }
            for j, tau in enumerate(thresholds)
        } | {"clips": len(records)}
    return report


# ------------------------------------------------------------------------------------- diagnose
@torch.no_grad()
def diagnose(
    lm, data: str, batches: int = 32, batch_size: int = 4, seq_len: int = 1024, seed: int = 0, tokenizer=None
) -> dict:
    """`data`: comma-separated token datasets (e.g. the dev voice, normal and replay sets), each
    scored on its own. Parts: `reply` (the words of replies to voice questions), `words` (every
    trained word token) and `text` (every text target, PAD included). The interventions run from the
    first layer that hears the voice (`DuplexLM.resume_text`).

    Where a swapped voice scores worse than no voice at all, `swap_excess` tells why: per word step,
    `CE(swap_far) - CE(zeroed)` on the words the own voice changes by more than 0.1 nat (`informative`:
    a confident answer about the wrong voice) and on the others (`plain`: excess there is the voice
    spoiling words it says nothing about). `top_excess` lists the words that carry most of it
    (decoded with `tokenizer`, if given)."""
    from ..data import TokenDataset
    from ..lora import lora_disabled
    from ..loss import _ce

    if lm.voice is None:
        raise ValueError("diagnose needs a model with a voice embedding")
    report = {}
    acoustic = torch.tensor(list(lm.cfg.user_streams)[1:], device=lm.device)
    autocast = torch.autocast(lm.device.type, torch.bfloat16, enabled=lm.device.type == "cuda")
    for path in (p.split(":")[0] for p in data.split(",") if p):
        ds = TokenDataset(path)
        rng = np.random.default_rng(seed)
        sums: dict[str, float] = defaultdict(float)
        excess_by: dict[int, list[float]] = defaultdict(lambda: [0.0, 0])
        for _ in range(batches):
            batch = ds.sample(batch_size, seq_len, rng, voice=lm.voice.source).to(lm.device)
            B = batch.codes.shape[0]
            drop = torch.zeros(B, lm.cfg.num_streams, dtype=torch.bool, device=lm.device)
            drop[:, acoustic] = True
            order = torch.roll(torch.arange(B, device=lm.device), 1)
            parts = functools.partial(_parts, reply=batch.reply)
            with autocast:
                with lora_disabled(lm):
                    base = lm(batch.codes, batch.loss_mask, 1)
                own = lm(batch.codes, batch.loss_mask, 1, batch.prompt, batch.voice)
                masked = lm(batch.codes, batch.loss_mask, 1, batch.prompt, batch.voice, drop)
                ctx, mctx = own.voice, masked.voice
                hidden = {
                    "base": base.text_hidden,
                    "own": own.text_hidden,
                    "zeroed": lm.resume_text(ctx.entry, ctx.zeroed()),
                    "swap": lm.resume_text(ctx.entry, ctx.swapped(order)),
                    "swap_far": lm.resume_text(ctx.entry, ctx.swapped(ctx.dissimilar())),
                    "masked": masked.text_hidden,
                    "masked_swap": lm.resume_text(mctx.entry, mctx.swapped(order)),
                }
                target = torch.where(own.text_valid, own.text_target, 0)
                ce = {name: _ce(lm.text_head, h, target).float() for name, h in hidden.items()}
            for name, values in ce.items():
                for part, mask in parts(own):
                    sums[f"{name}/{part}"] += (values * mask).sum().item()
                    sums[f"{name}/{part}_n"] += mask.sum().item()
            made = batch.voice.frames.gather(1, ctx.index.clamp(min=0))  # the frame of the update each step hears
            reply = batch.reply & (batch.reply_start >= 0)
            sums["stale"] += (reply & (~ctx.heard | (made < batch.reply_start))).sum().item()
            sums["unheard"] += (reply & ~ctx.heard).sum().item()
            sums["stale_n"] = sums["unheard_n"] = sums["stale_n"] + reply.sum().item()
            if ctx.gates:  # (FiLM: how open the gates are where the voice is heard)
                gate = torch.stack(ctx.gates, -1).float().mean(-1)
                for part, mask in parts(own):
                    heard = mask & ctx.heard
                    sums[f"gate_{part}"] += (gate * heard).sum().item()
                    sums[f"gate_{part}_n"] += heard.sum().item()
            words = parts(own)[1][1]
            informative = words & ((ce["own"] - ce["zeroed"]).abs() > 0.1)
            excess = ce["swap_far"] - ce["zeroed"]
            for part, mask in (("informative", informative), ("plain", words & ~informative)):
                sums[f"excess_{part}"] += (excess * mask).sum().item()
                sums[f"excess_{part}_n"] += mask.sum().item()
            sums["informative"] += informative.sum().item()
            sums["informative_n"] += words.sum().item()
            for token, e in zip(own.text_target[words].tolist(), excess[words].tolist(), strict=True):
                excess_by[token][0] += e
                excess_by[token][1] += 1
        mean = functools.partial(_ratio, sums)
        r = {f"nll_{key}": mean(key) for key in sorted({k.removesuffix("_n") for k in sums if "/" in k})}
        for name in ("zeroed", "swap", "swap_far", "masked", "masked_swap"):
            for part in ("reply", "words", "text"):
                own_nll, other = r.get(f"nll_own/{part}"), r.get(f"nll_{name}/{part}")
                r[f"delta_{name}/{part}"] = None if own_nll is None or other is None else other - own_nll
        for part in ("reply", "words", "text"):
            own_nll, base_nll = r.get(f"nll_own/{part}"), r.get(f"nll_base/{part}")
            r[f"drift/{part}"] = None if own_nll is None or base_nll is None else own_nll - base_nll
            r[f"gate/{part}"] = mean(f"gate_{part}") if f"gate_{part}_n" in sums else None
        r["stale"], r["unheard"] = mean("stale"), mean("unheard")
        r["swap_excess/informative"], r["swap_excess/plain"] = mean("excess_informative"), mean("excess_plain")
        r["informative_share"] = mean("informative")
        top = sorted(excess_by.items(), key=lambda kv: -kv[1][0])[:15]
        name = (lambda t: tokenizer.id_to_piece(t)) if tokenizer is not None else str
        r["top_excess"] = [[name(t), n, total / n] for t, (total, n) in top]
        report[Path(path).name] = r
    return report


def _parts(out, reply: torch.Tensor) -> tuple[tuple[str, torch.Tensor], ...]:
    from ..loss import word_steps

    return ("reply", out.text_valid & reply), ("words", word_steps(out)), ("text", out.text_valid)


def _ratio(sums: dict[str, float], key: str) -> float | None:
    return sums[key] / sums[f"{key}_n"] if sums[f"{key}_n"] else None


# ---------------------------------------------------------------------------------------- bench
def _percentiles(ms: list[float]) -> dict:
    if not ms:
        return {"frames": 0}
    p50, p95, p99 = np.percentile(ms, [50, 95, 99])
    return {"frames": len(ms), "p50_ms": p50, "p95_ms": p95, "p99_ms": p99, "max_ms": max(ms)}


def _user_audio(audio: str | None, seconds: float) -> np.ndarray:
    """24 kHz user audio: a file, or speech-like bursts (harmonics at 140 Hz, 1.5 s on, 1 s off)."""
    if audio:
        from ..audio import load_audio

        return load_audio(audio)
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    voiced = sum(np.sin(2 * np.pi * 140 * k * t) / k for k in range(1, 12)) * 0.05
    envelope = (np.sin(2 * np.pi * 4 * t) > -0.3) * ((t % 2.5) < 1.5)
    return (voiced * envelope).astype(np.float32)


@torch.no_grad()
def frontend_bench(spec: str, device: str = "cuda", seconds: float = 60.0, audio: str | None = None) -> dict:
    """The front end alone (gate, descriptors, and the backbone on update frames)."""
    from ..speaker.user_audio import to_16k

    fe = FrontEnd(VoiceConfig.parse(spec).frontend, device)
    fe.prepare()
    wav = _user_audio(audio, seconds)
    frames = to_16k(np.pad(wav, (0, -len(wav) % FRAME_SIZE)).reshape(-1, FRAME_SIZE)).astype(np.float32) / 32767
    state = fe.init_state(1)
    every, updates = [], []
    for n, frame in enumerate(frames):
        sync = torch.cuda.synchronize if fe.device.type == "cuda" else (lambda: None)
        sync()
        tic = time.perf_counter()
        made = fe.step(frame[None], np.array([n % 2048]), state)[0]
        sync()
        ms = (time.perf_counter() - tic) * 1e3
        every.append(ms)
        if made is not None:
            updates.append(ms)
    return {"all": _percentiles(every[10:]), "updates": _percentiles(updates)}


@torch.no_grad()
def bench(
    adapter: str | None,
    repo: str,
    device: str = "cuda",
    seconds: float = 60.0,
    audio: str | None = None,
    quant=None,
    voice: str | None = None,
) -> dict:
    """`adapter` with a voice embedding, or a fresh one of the spec `voice` (zero-initialized: it computes
    exactly as a trained one does)."""
    from ..chat import DuplexChat
    from ..checkpoint import load_inference_lm, load_mimi, load_text_tokenizer, personaplex_voices
    from .embedding import attach_voice_

    lm = load_inference_lm(repo, device, quant, adapter)
    if voice is not None:
        attach_voice_(lm, VoiceConfig.parse(voice))
        lm.voice.prepare()
    if lm.voice is None:
        raise ValueError("bench needs a voice embedding: an --adapter with one, or --voice")
    mimi, tokenizer = load_mimi(repo, device=device), load_text_tokenizer(repo)
    capacity = int(seconds * 12.5) + 256
    chat = DuplexChat(lm, mimi, tokenizer, capacity=capacity)
    chat.start(voice=personaplex_voices(repo) / "NATF2.pt", role="You are a helpful assistant.")
    wav = _user_audio(audio, seconds)
    frames = torch.from_numpy(np.pad(wav, (0, -len(wav) % FRAME_SIZE)).reshape(-1, FRAME_SIZE))
    gen = chat.generator
    every, updates = [], []
    for n in range(min(len(frames), capacity - gen.step_idx - gen.M - 1)):
        before = gen.voice_state.latest
        torch.cuda.synchronize()
        tic = time.perf_counter()
        chat.feed(frames[n : n + 1])
        torch.cuda.synchronize()
        ms = (time.perf_counter() - tic) * 1e3
        every.append(ms)
        if gen.voice_state.latest is not before:
            updates.append(ms)
    return {"all": _percentiles(every[25:]), "updates": _percentiles(updates)}


def dump(report: dict, out: str | None) -> None:
    text = json.dumps(report, indent=1, default=float)
    print(text)
    if out:
        Path(out).write_text(text)
