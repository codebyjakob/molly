"""Build the speaker-awareness training data (`molly speaker build`), in resumable stages:

    profiles   TEARS clips -> profiles.jsonl            (extract, Whisper + Praat, split)
    text       text.json                                 (LLM paraphrases, ordinary questions)
    plans      plans/{train,dev}.jsonl                   (`molly.speaker.plan`: the mix)
               plans/{train,dev}.extras.jsonl            (--voice-cf / --open / --tailored, answers by an LLM)
    tts        tts/*.flac                                (cloned-voice user utterances)
    tokens     tokens/{train,dev}/<kind>/                (PersonaPlex plays every plan)
    notes      tokens/{train,dev}/<kind>/notes.json      (the note about the user's voice of every example)

Every stage skips what exists, so re-running the command continues an interrupted build, or one
ended early with `--stop-after clips` (only the clips cut from the corpora) or `--stop-after tts`
(before rendering), e.g. to run the GPU stages on a bigger machine. Re-running with more extras
adds them to a finished build. Train on the mixture, e.g. with QLoRA on an 8 GB GPU:

    T=out/tokens/train
    molly train --data $T/voice:0.2,$T/voice_cf:0.2,$T/open:0.15,$T/tailored:0.2,$T/normal:0.1,$T/replay:0.15 \
        --out runs/speaker --quant --lora-rank 16 --seq-len 1024 --user-weight 0
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch

from ..checkpoint import PERSONAPLEX_REPO, load_inference_lm, load_mimi, load_text_tokenizer
from ..config import FRAME_RATE, personaplex_7b
from ..data import TokenDataset, TokenDatasetWriter
from ..notes import NOTE_FRAMES, max_tokens
from ..tts import synthesize
from .channel import tts_job
from .plan import EXTRAS, MixConfig, Planner, fill_replies, load_plans, profile_of
from .profiles import build_profiles, load_profiles
from .render import Renderer
from .targets import vocabulary
from .text import TextBank, note


@dataclass
class BuildConfig:
    root: str  # TEARS corpora directory (`molly speaker download`)
    out: str  # build directory
    train: int = 12_000  # training conversations of the mix
    dev: int = 300  # held-out-speaker conversations (validation loss)
    voice_cf: int = 0  # more training conversations: voice ones again, with random profiles
    open: int = 0  # ... open questions about the voice, answered from the note
    tailored: int = 0  # ... ordinary requests, answered to suit the user (dev gets a tenth of each)
    max_clips: int = 40  # clips per speaker
    max_speakers: int | None = None  # per corpus, for pilot builds (default: all)
    voice_share: float = 0.5  # conversation mix (see `molly.speaker.plan.MixConfig`)
    normal_share: float = 0.25
    replay_share: float = 0.25
    multi_turn: float = 0.3
    describe: float = 0.3
    noise: float = 0.3
    reverb: float = 0.3
    replay_reuse: int = 2
    llm: bool = True  # generate question paraphrases etc. (False: built-in seeds only)
    llm_model: str | None = None  # default: see `molly.llm.ENDPOINTS`
    llm_base_url: str | None = None  # default: the API key's endpoint
    tts_workers: int = 1  # TTS processes (round-robin over the visible GPUs)
    batch_size: int | None = None  # conversations played at once (default: as many as fit)
    max_seconds: float = 60.0  # longest conversation (KV cache: 0.5 MB per frame and row)
    stop_after: str | None = None  # "clips": end after extracting them; "tts": end before rendering
    repo: str = PERSONAPLEX_REPO
    device: str = "cuda"
    seed: int = 0

    def mix(self) -> MixConfig:
        return MixConfig(**{f.name: getattr(self, f.name) for f in fields(MixConfig)})


def _jsonl(path: Path, make) -> list[dict]:
    if path.exists():
        return [json.loads(line) for line in path.read_text().splitlines()]
    rows = make()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    return rows


def text_bank(out: Path, llm: bool = True, model: str | None = None, base_url: str | None = None) -> TextBank:
    """The build's text bank; with `llm`, written on first use, and an older bank is given the
    parts it lacks (open questions, tailored requests)."""
    path = out / "text.json"
    client = None
    if llm:
        from ..llm import LLM

        client = LLM(model, cache=out / "llm.jsonl", base_url=base_url)
    if not path.exists():
        (TextBank.generate(client) if llm else TextBank.seeds()).save(path)
    bank = TextBank.load(path)
    if llm and bank.extend(client):
        bank.save(path)
    return bank


def write_notes(out: str | Path, tokenizer, heard: tuple[float, float] = (2.0, 5.0), seed: int = 0) -> None:
    """`notes.json` next to every token dataset of a build: per example, the note about the
    user's voice a listener would have written (`plan.profile_of`, worded by `text.caption`) and
    the frame from which the model sees it. Three in four are written `heard` seconds into the
    user's first turn (uniform; at the latest when the turn ends), as by a listener that has
    just heard the user; one in four is known from the start, as for a user heard before. One
    ordinary conversation in seven has no note: the model also meets users nothing is known of."""
    out = Path(out)
    records = {r["clip"]: r for r in load_profiles(out)}
    plans = load_plans(out)
    limit = max_tokens(personaplex_7b(), NOTE_FRAMES)
    for index in sorted((out / "tokens").glob("*/*/index.json")):
        data = TokenDataset(index.parent)
        text, tokens, written = [], [], []
        for i, meta in enumerate(data.meta):
            plan = plans[meta["id"]]
            rng = np.random.default_rng([seed, plan["seed"]])
            said, ids = note(profile_of(plan, records[plan["clip"]]), tokenizer, limit)
            start, end, _ = meta["turns"][0] if meta["turns"] else (0, 0, 0)
            late = int(data.examples[i, 2]) + min(end, start + round(rng.uniform(*heard) * FRAME_RATE))
            unknown = plan["kind"] in ("normal", "replay") and rng.random() < 1 / 7
            text.append(None if unknown else said)
            tokens.append(None if unknown else ids)
            written.append(0 if rng.random() < 0.25 else late)
        (index.parent / "notes.json").write_text(json.dumps({"text": text, "tokens": tokens, "written": written}))


def synthesize_plans(plans: list[dict], root: str, transcripts: dict[str, str], out: Path, workers: int = 1) -> dict:
    jobs = {tts_job(p, t["say"], root, transcripts[p["clip"]]) for p in plans for t in p["turns"] if t.get("say")}
    return synthesize(sorted(jobs, key=lambda j: (j.ref_audio, j.text)), out / "tts", workers)


def plan_extras(cfg: BuildConfig, out: Path, split: str, profiles: list[dict], bank: TextBank, mix: list[dict]):
    """The split's `EXTRAS` plans (`plans/<split>.extras.jsonl`): those planned before, plus
    what `cfg` asks for beyond them, their answers written by the LLM."""
    path = out / "plans" / f"{split}.extras.jsonl"
    plans = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    share = 1.0 if split == "train" else 0.1
    want = {k: 2 * round(getattr(cfg, k) * share / 2) for k in EXTRAS}  # even: the truth, then its counterfactual
    have = {k: max([0, *(2 * (int(p["id"][-6:]) // 2 + 1) for p in plans if p["kind"] == k)]) for k in EXTRAS}
    more = {k: want[k] - have[k] for k in EXTRAS if want[k] > have[k]}
    if not more:
        return plans
    planner = Planner(profiles, bank, split, cfg.mix(), cfg.seed + 1 + sum(have.values()))
    new = planner.extras([p for p in mix if p["kind"] == "voice"], vocabulary(profiles), more, have)
    if any(t.get("write") for p in new for t in p["turns"]):
        if not cfg.llm:
            raise ValueError("--open and --tailored conversations need an LLM to write their answers")
        from ..llm import LLM

        llm = LLM(cfg.llm_model, cache=out / "llm.jsonl", base_url=cfg.llm_base_url)
        new = fill_replies(new, {r["clip"]: r for r in profiles}, llm)
    with path.open("a") as f:
        f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in new)
    return plans + new


def build(cfg: BuildConfig) -> None:
    from tqdm import tqdm

    if cfg.stop_after not in (None, "clips", "tts"):
        raise ValueError(f"--stop-after must be 'clips' or 'tts', not {cfg.stop_after!r}")
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "build.json").write_text(json.dumps(vars(cfg), indent=1))
    if (out / "profiles.jsonl").exists():
        profiles = load_profiles(out)
    else:
        clips_only = cfg.stop_after == "clips"
        profiles = build_profiles(cfg.root, out, cfg.max_clips, cfg.max_speakers, cfg.seed, cfg.device, clips_only)
        torch.cuda.empty_cache()  # Whisper is gone; the TTS runs in its own process next
    if cfg.stop_after == "clips":
        return
    bank = text_bank(out, cfg.llm, cfg.llm_model, cfg.llm_base_url)
    plans = {}
    for split, n in (("train", cfg.train), ("dev", cfg.dev)):
        planner = Planner(profiles, bank, split, cfg.mix(), cfg.seed)
        mix = _jsonl(out / "plans" / f"{split}.jsonl", lambda p=planner, n=n: p.mix_plans(n))
        plans[split] = mix + plan_extras(cfg, out, split, profiles, bank, mix)
    transcripts = {r["clip"]: r["transcript"] for r in profiles}
    tts = synthesize_plans([p for ps in plans.values() for p in ps], cfg.root, transcripts, out, cfg.tts_workers)
    if cfg.stop_after == "tts":
        return

    tokenizer = load_text_tokenizer(cfg.repo)
    rendered = {m["id"] for i in (out / "tokens").glob("*/*/index.json") for m in json.loads(i.read_text())["meta"]}
    if any(p["id"] not in rendered for ps in plans.values() for p in ps):
        lm, mimi = load_inference_lm(cfg.repo, cfg.device), load_mimi(cfg.repo, device=cfg.device)
        size, limit = cfg.batch_size, cfg.max_seconds
        render = Renderer(lm, mimi, tokenizer, cfg.root, transcripts, tts, size, limit, repo=cfg.repo)
        for split, split_plans in plans.items():
            todo = [p for p in split_plans if p["id"] not in rendered]
            kinds = sorted({p["kind"] for p in todo})
            writers = {k: TokenDatasetWriter(out / "tokens" / split / k, resume=True) for k in kinds}
            print(f"{split}: {len(split_plans) - len(todo)} conversations rendered, {len(todo)} to go", flush=True)
            with tqdm(total=len(todo), desc=f"rendering {split}", unit="conv") as bar:
                for batch in render(todo, cfg.seed):
                    for plan, prompt, sim in batch:  # (a truncated conversation is still a valid prefix)
                        meta = {"id": plan["id"], "turns": sim.turns, "truncated": sim.truncated}
                        meta["unanswered"] = sim.unanswered
                        mask = torch.cat((torch.zeros(prompt.shape[-1], dtype=torch.bool), sim.mask))
                        writers[plan["kind"]].add(torch.cat((prompt, sim.codes), dim=1), prompt.shape[-1], meta, mask)
                    for w in writers.values():
                        w.flush()
                    bar.update(len(batch))
            for w in writers.values():
                w.close()
    write_notes(out, tokenizer, seed=cfg.seed)
