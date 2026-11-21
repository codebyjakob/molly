"""Build the speaker-awareness training data (`molly speaker build`), in resumable stages:

    profiles   TEARS clips -> profiles.jsonl            (extract, Whisper + Praat, split)
    text       text.json                                 (LLM paraphrases, ordinary questions)
    plans      plans/{train,dev}.jsonl                   (`molly.speaker.plan`)
    tts        tts/*.flac                                (cloned-voice user utterances)
    tokens     tokens/{train,dev}/{voice,normal,replay}/ (PersonaPlex plays every plan)

Every stage skips what exists, so re-running the command continues an interrupted build, or one
ended early with `--stop-after clips` (only the clips cut from the corpora) or `--stop-after tts`
(before rendering), e.g. to run the GPU stages on a bigger machine. Each example keeps the
simulator's loss mask (`Simulated.mask`) and its turn marks. Train on the mixture, e.g. with QLoRA
on an 8 GB GPU:

    molly train --data out/tokens/train/voice:0.5,out/tokens/train/normal:0.25,out/tokens/train/replay:0.25 \
        --out runs/speaker --quant --lora-rank 16 --seq-len 1024 --user-weight 0
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

import torch

from ..checkpoint import PERSONAPLEX_REPO, load_inference_lm, load_mimi, load_text_tokenizer
from ..data import TokenDatasetWriter
from ..tts import synthesize
from .channel import tts_job
from .plan import KINDS, MixConfig, Planner
from .profiles import build_profiles, load_profiles
from .render import Renderer
from .text import TextBank


@dataclass
class BuildConfig:
    root: str  # TEARS corpora directory (`molly speaker download`)
    out: str  # build directory
    train: int = 12_000  # training conversations
    dev: int = 300  # held-out-speaker conversations (validation loss)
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
    path = out / "text.json"
    if not path.exists():
        if llm:
            from ..llm import LLM

            bank = TextBank.generate(LLM(model, cache=out / "llm.jsonl", base_url=base_url))
        else:
            bank = TextBank.seeds()
        bank.save(path)
    return TextBank.load(path)


def synthesize_plans(plans: list[dict], root: str, transcripts: dict[str, str], out: Path, workers: int = 1) -> dict:
    jobs = {tts_job(p, t["say"], root, transcripts[p["clip"]]) for p in plans for t in p["turns"] if t.get("say")}
    return synthesize(sorted(jobs, key=lambda j: (j.ref_audio, j.text)), out / "tts", workers)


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
        plans[split] = _jsonl(out / "plans" / f"{split}.jsonl", lambda p=planner, n=n: p.mix_plans(n))
    transcripts = {r["clip"]: r["transcript"] for r in profiles}
    tts = synthesize_plans([p for ps in plans.values() for p in ps], cfg.root, transcripts, out, cfg.tts_workers)
    if cfg.stop_after == "tts":
        return

    indexes = (out / "tokens").glob("*/*/index.json")
    done = {m["id"] for index in indexes for m in json.loads(index.read_text()).get("meta", [])}
    todo = {split: [p for p in ps if p["id"] not in done] for split, ps in plans.items()}
    if not any(todo.values()):
        return
    lm = load_inference_lm(cfg.repo, cfg.device)
    mimi, tokenizer = load_mimi(cfg.repo, device=cfg.device), load_text_tokenizer(cfg.repo)
    renderer = Renderer(lm, mimi, tokenizer, cfg.root, transcripts, tts, cfg.batch_size, cfg.max_seconds, repo=cfg.repo)
    for split, split_todo in todo.items():
        writers = {k: TokenDatasetWriter(out / "tokens" / split / k, resume=True) for k in KINDS}
        print(f"{split}: {len(plans[split]) - len(split_todo)} conversations rendered, {len(split_todo)} to go")
        with tqdm(total=len(split_todo), desc=f"rendering {split}", unit="conv") as bar:
            for batch in renderer(split_todo, cfg.seed):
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
