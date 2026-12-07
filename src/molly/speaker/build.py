"""Build the speaker-awareness training data (`molly speaker build`), in resumable stages:

    profiles   TEARS clips -> profiles.jsonl            (extract, Whisper + Praat, split)
    text       text.json                                 (LLM paraphrases, ordinary questions)
    plans      plans/{train,dev}.jsonl                   (`molly.speaker.plan`)
    tts        tts/*.flac                                (cloned-voice user utterances)
    tokens     tokens/{train,dev}/{voice,normal,replay}/ (PersonaPlex plays every plan)

Stages reuse existing work, and larger plan counts append conversations. Re-running the command
continues an interrupted build or one ended early with `--stop-after clips` (only the clips cut
from the corpora) or `--stop-after tts`
(before rendering), e.g. to run the GPU stages on a bigger machine. Each example keeps the
simulator's loss mask (`Simulated.mask`) and its turn marks. Train on the mixture, e.g. with QLoRA
on an 8 GB GPU:

    molly train --data out/tokens/train/voice:0.5,out/tokens/train/normal:0.25,out/tokens/train/replay:0.25 \
        --out runs/speaker --quant --lora-rank 16 --seq-len 1024 --user-weight 0
"""

from __future__ import annotations

import json
import tempfile
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, fields
from pathlib import Path

import torch

from ..checkpoint import PERSONAPLEX_REPO, load_inference_lm, load_mimi, load_text_tokenizer
from ..data import TokenDatasetWriter
from ..tts import synthesize
from .channel import CHANNEL_VERSION, tts_job
from .plan import KINDS, MixConfig, Planner, fill_tailored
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
    paraling_share: float = 0.0  # the voice-aware kinds (`molly.speaker.plan`)
    tailored_share: float = 0.0
    stereo_share: float = 0.0
    balanced: bool = False
    bundle: float = 0.0
    perturbed: float = 0.0
    abstain: str = ""
    degraded: float = 0.0
    align: bool = False
    varied: bool = False
    invert: float = 0.5
    exclude: str = ""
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


def write_plans(path: Path, rows: list[dict]) -> None:
    """Publish a complete plan file so an interrupted write leaves the previous plans intact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory) / path.name
        with tmp.open("w", encoding="utf-8") as f:
            # (ASCII: readers split lines with `str.splitlines`, which also breaks at U+2028 and the like)
            f.writelines(json.dumps(r) + "\n" for r in rows)
        tmp.replace(path)


def text_bank(
    out: Path, llm: bool = True, model: str | None = None, base_url: str | None = None, extra: bool = False
) -> TextBank:
    """The build's text bank (made once). `extra`: also LLM-written tailored requests and
    anti-stereotype questions (added to an existing bank that lacks them)."""
    path = out / "text.json"
    client = None
    if llm:
        from ..llm import LLM

        client = LLM(model, cache=out / "llm.jsonl", base_url=base_url)
    if not path.exists():
        bank = TextBank.generate(client) if client else TextBank.seeds()
        if extra and client:
            bank = bank.generate_extra(client)
        bank.save(path)
    elif extra and client and "tailored_requests" not in json.loads(path.read_text()):
        TextBank.load(path).generate_extra(client).save(path)
    return TextBank.load(path)


def synthesize_plans(plans: list[dict], root: str, transcripts: dict[str, str], out: Path, workers: int = 1) -> dict:
    jobs = {tts_job(p, t["say"], root, transcripts[p["clip"]]) for p in plans for t in p["turns"] if t.get("say")}
    return synthesize(sorted(jobs, key=lambda j: (j.ref_audio, j.text)), out / "tts", workers)


def voice_turns(plan: dict) -> list[int]:
    """The turns of `plan` whose replies answer a question about the voice (`molly.data.Batch.reply`)."""
    return [i for i, t in enumerate(plan["turns"]) if t.get("reply") and (t.get("ask") or t.get("voice"))]


def build(cfg: BuildConfig) -> None:
    from tqdm import tqdm

    if cfg.stop_after not in (None, "clips", "tts"):
        raise ValueError(f"--stop-after must be 'clips' or 'tts', not {cfg.stop_after!r}")
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "profiles.jsonl").exists():
        profiles = load_profiles(out)
    else:
        clips_only = cfg.stop_after == "clips"
        profiles = build_profiles(cfg.root, out, cfg.max_clips, cfg.max_speakers, cfg.seed, cfg.device, clips_only)
        torch.cuda.empty_cache()  # Whisper is gone; the TTS runs in its own process next
    if cfg.stop_after == "clips":
        (out / "build.json").write_text(json.dumps(vars(cfg), indent=1))
        return
    splits = {r["split"] for r in profiles}
    if cfg.train and "train" not in splits:
        raise ValueError("the build has no training speakers")
    voice_aware = cfg.paraling_share or cfg.tailored_share or cfg.stereo_share
    bank = text_bank(out, cfg.llm, cfg.llm_model, cfg.llm_base_url, extra=bool(voice_aware))
    plans = {}
    for split, n in (("train", cfg.train), ("dev", cfg.dev)):
        path = out / "plans" / f"{split}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        if n > len(rows) and split not in splits:
            print(f"{split}: no eligible speakers, skipping new conversations")
        elif n > len(rows):
            planner = Planner(profiles, bank, split, cfg.mix(), cfg.seed + len(rows))
            next_id = Counter()  # after the highest index of each kind: a file with gaps keeps its ids
            for p in rows:
                next_id[p["kind"]] = max(next_id[p["kind"]], int(p["id"].rsplit("/", 1)[1]) + 1)
            for plan in planner.mix_plans(n - len(rows)):
                kind = plan["kind"]
                plan["id"] = f"{split}/{kind}/{next_id[kind]:06d}"
                next_id[kind] += 1
                rows.append(plan)
            write_plans(path, rows)
        if any(t.get("tailor") and not t.get("reply") for p in rows for t in p["turns"]):
            client = None
            if cfg.llm:
                from ..llm import LLM

                client = LLM(cfg.llm_model, cache=out / "llm.jsonl", base_url=cfg.llm_base_url)
            print(f"{split}: wrote {fill_tailored(rows, client)} tailored replies")
            write_plans(path, rows)
        plans[split] = rows
    (out / "build.json").write_text(json.dumps(vars(cfg), indent=1))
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
        if not split_todo:
            continue
        print(f"{split}: {len(plans[split]) - len(split_todo)} conversations rendered, {len(split_todo)} to go")
        with ExitStack() as stack, tqdm(total=len(split_todo), desc=f"rendering {split}", unit="conv") as bar:
            kinds = {p["kind"] for p in split_todo}
            writers = {
                k: stack.enter_context(TokenDatasetWriter(out / "tokens" / split / k, resume=True))
                for k in KINDS
                if k in kinds
            }
            for batch in renderer(split_todo, cfg.seed):
                for plan, prompt, sim in batch:  # (a truncated conversation is still a valid prefix)
                    meta = {
                        "id": plan["id"], "turns": sim.turns, "truncated": sim.truncated,
                        "unanswered": sim.unanswered, "channel_version": CHANNEL_VERSION,
                        "voice_turns": [t for t in voice_turns(plan) if t < len(sim.turns)],
                    }  # fmt: skip
                    mask = torch.cat((torch.zeros(prompt.shape[-1], dtype=torch.bool), sim.mask))
                    writers[plan["kind"]].add(torch.cat((prompt, sim.codes), dim=1), prompt.shape[-1], meta, mask)
                for w in writers.values():
                    w.flush()
                bar.update(len(batch))
