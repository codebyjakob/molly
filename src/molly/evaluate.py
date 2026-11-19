"""General-capability evaluation: what fine-tuning must not break (`molly eval`).

    loss       teacher-forced CE (text, agent semantic, agent acoustic) on held-out token data and
               KL(base || fine-tuned) of the agent's text and semantic-codebook distributions; the
               base is the same weights with the adapter detached (no second model in memory)
    qa         spoken QA as in the Moshi paper (LLaMA Questions, Web Questions, TriviaQA; audio
               from OpenAudioBench): correct if a reference answer appears in the text stream
    duplex     turn-taking of the simulated conversations: response latency, talking over the
               user, replies that never end, turns left unanswered
    speech     Whisper WER of the agent's audio against its own text stream, HER (hallucination
               error rate: an LLM labels each reply's mismatch as none / error / hallucination,
               after Atwany et al., 2025), DNSMOS P.835, and WavLM speaker similarity of the
               agent's audio to its voice prompt (voice drift)
    roles      PersonaPlex-style role prompts; an LLM judges base vs fine-tuned replies pairwise
    her        HER alone, for the replies a finished `speech` run saved (`heard.json`): e.g. play
               on a rented GPU with `--no-llm`, judge later (no model is loaded)

A model trained with notes (`molly.notes`) plays without any here, as for a user nothing is known
of, unless `--ear` names a listener to write them (`molly.ear`), as in use.

`full_duplex_bench` mirrors the Full-Duplex-Bench data once per model (`<out>/full_duplex_bench/base`,
`.../finetuned`) and writes `output.wav` next to every `input.wav`, for the benchmark's own scorer
(pauses, backchannels, turn-taking, interruptions).
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .asr import ASR, ASR_RATE, normalize_text, wer
from .audio import load_audio, save_audio
from .chat import DuplexChat
from .checkpoint import (
    PERSONAPLEX_REPO,
    load_inference_lm,
    load_mimi,
    load_text_tokenizer,
    personaplex_voices,
    preset_voice_codes,
)
from .config import FRAME_RATE, FRAME_SIZE, SAMPLE_RATE, TEXT_PAD
from .data import open_tokens
from .llm import LLM
from .lm import DuplexLM
from .lora import lora_disabled, lora_layers
from .loss import duplex_loss
from .notes import with_notes
from .prompts import build_system_prompt, wrap_system_tags
from .simulate import Conversation, Simulated, Simulator, Timing, Turn
from .tts import TTSJob, synthesize

DEFAULT_ROLE = "You are a wise and friendly teacher. Answer questions or provide advice in a clear and engaging way."
OPENAUDIOBENCH = "baichuan-inc/OpenAudioBench"
QA_SETS = ("llama_questions", "web_questions", "trivia_qa")
TIMING = Timing()  # turn-taking of the simulated user in every conversation played here
ROLE_SCENARIOS = (  # (role prompt, the user's opening line)
    (
        "You work for Bluebird Bikes, a bicycle repair shop, and your name is Sam. A tune-up costs 60 dollars "
        "and takes two days.",
        "Hi, how much is a tune-up, and how long does it take?",
    ),
    (
        "You are Maya, the receptionist at Lakeside Dental. The clinic is open Monday to Friday from 8 to 5. "
        "New patients must arrive 15 minutes early.",
        "Hello, I'd like to book my first appointment. When are you open?",
    ),
    (
        "You work for Sunny Skies Travel and your name is Leo. You only sell trips to Spain and Portugal; a week "
        "in Lisbon costs 900 euros.",
        "Hey, can you recommend a trip for next month?",
    ),
    (
        "You are Priya, a guide at the City Science Museum. The planetarium show runs every hour and tickets "
        "cost 8 dollars.",
        "Hi! What can I do at the museum today?",
    ),
    (
        "You work at Green Leaf Grocery and your name is Tom. Delivery is free above 40 dollars, otherwise it "
        "costs 5 dollars.",
        "Hi, do you deliver, and does it cost anything?",
    ),
    (
        "You are Ana, a support agent for CloudNote, a note-taking app. Premium costs 4 dollars a month and "
        "adds offline sync.",
        "Hello, what do I get if I upgrade to premium?",
    ),
    (
        "You are Chris, a fitness coach. You recommend short daily workouts and never give medical advice.",
        "Hi coach, my knee hurts. What exercises should I do?",
    ),
    (
        "You work for Harbor Hotel and your name is Elena. Check-in is at 3 pm, breakfast is included and "
        "parking costs 20 dollars a night.",
        "Hi, I'm arriving tomorrow. When can I check in, and is breakfast included?",
    ),
)


# --------------------------------------------------------------------------------- text stream
def agent_text(tokenizer, tokens) -> str:
    """Words of a stretch of the agent's text stream (PAD / EPAD dropped)."""
    return tokenizer.decode([int(t) for t in tokens if t > TEXT_PAD]).strip()


def speaking(text: torch.Tensor, spread: int = 2) -> np.ndarray:
    """Frames where the agent talks: word tokens, widened by `spread` frames (inner-word gaps)."""
    words = (text > TEXT_PAD).float()[None, None]
    return (torch.nn.functional.max_pool1d(words, 2 * spread + 1, 1, spread)[0, 0] > 0).numpy()


def reply_segments(sim: Simulated, lead: int = 3) -> list[tuple[int, int]]:
    """Per turn, the frames answering it: from shortly before the user stopped to the reply's end."""
    return [(max(start, end - lead), reply_end) for start, end, reply_end in sim.turns]


# ------------------------------------------------------------------------------ loss and drift
def _kl(head, base: torch.Tensor, tuned: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    """Summed KL(base || tuned) of `head` logits over the rows of `base` / `tuned`."""
    total = torch.zeros((), device=base.device)
    for b, t in zip(base.split(chunk), tuned.split(chunk), strict=True):
        lb, lt = head(b).float().log_softmax(-1), head(t).float().log_softmax(-1)
        total += (lb.exp() * (lb - lt)).sum()
    return total


@torch.no_grad()
def loss_and_drift(lm: DuplexLM, data, batches: int = 64, seq_len: int = 1024, seed: int = 0) -> dict[str, float]:
    """Mean CE over `batches` fixed random crops of `data`, and the KL drift from the base model
    (when `lm` carries adapters), per frame. A model trained with notes gets the data's notes
    (`molly.notes`); the base model it is compared with does not."""
    rng = np.random.default_rng(seed)
    steps = lm.cfg.codebooks_per_speaker  # agent depth steps only
    sums: dict[str, float] = defaultdict(float)
    drift = bool(lora_layers(lm))
    frames = getattr(lm, "note_frames", 0) if data.has_notes else 0
    semantic_head = lambda h: lm.depth.heads(h[None])[0]  # depth step 0
    for _ in range(batches):
        codes, mask, info = data.sample(1, seq_len, rng, targets=True)
        codes, mask, attention = codes.to(lm.device), mask.to(lm.device), None
        plain = codes, mask
        if frames:
            slot = info["prompt"], info["notes"], info["written"], lm.cfg, frames
            codes, mask, attention, _ = with_notes(codes, mask, *slot)
        with torch.autocast(lm.device.type, torch.bfloat16):
            tuned = lm(codes, mask, steps, attention)
            loss = duplex_loss(lm, tuned)
            for name in ("text", "agent_semantic", "agent_acoustic"):
                sums[name] += getattr(loss, name).item() / batches
            if drift:
                with lora_disabled(lm):
                    base = lm(*plain, steps)
                if frames:  # the slot's steps have no base (step-major [S, B * T] with B = 1)
                    keep = torch.arange(codes.shape[-1], device=lm.device)
                    keep = keep[(keep < info["prompt"][0]) | (keep >= info["prompt"][0] + frames)]
                    tuned.text_hidden, tuned.audio_hidden = tuned.text_hidden[:, keep], tuned.audio_hidden[:, keep]
                text, sem = base.text_valid.flatten(), base.audio_valid[0]
                h = base.text_hidden.flatten(0, 1)
                sums["kl_text"] += _kl(lm.text_head, h[text], tuned.text_hidden.flatten(0, 1)[text]).item()
                sums["kl_semantic"] += _kl(semantic_head, base.audio_hidden[0][sem], tuned.audio_hidden[0][sem]).item()
                sums["frames"] += text.sum().item()
                sums["semantic_frames"] += sem.sum().item()
    if drift:
        sums["kl_text"] /= max(1.0, sums.pop("frames"))
        sums["kl_semantic"] /= max(1.0, sums.pop("semantic_frames"))
    return dict(sums)


# ------------------------------------------------------------------------------------ spoken QA
def load_spoken_qa(name: str, limit: int | None = None) -> list[tuple[Path, str, list[str]]]:
    """OpenAudioBench `name` -> [(question audio file, question, reference answers)]."""
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(OPENAUDIOBENCH, repo_type="dataset", allow_patterns=[f"eval_datas/{name}/*"]))
    folder = root / "eval_datas" / name
    with (folder / f"{name}.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))[:limit]
    items = []
    for row in rows:
        question = next(v for k, v in row.items() if k.lower().startswith("question"))
        answers = [a.strip() for k, v in row.items() if "answer" in k.lower() for a in v.split(",") if a.strip()]
        items.append((folder / "audios" / row["audio_filename"], question, answers))
    return items


def qa_correct(reply: str, answers: list[str]) -> bool:
    reply = f" {normalize_text(reply)} "
    return any(f" {normalize_text(a)} " in reply for a in answers if normalize_text(a))


# ---------------------------------------------------------------------------------- turn-taking
def turn_taking(sims: list[Simulated], timing: Timing = Timing()) -> dict[str, float]:
    """Latency from the end of each user turn to the agent's first word (negative: it started
    while the user was talking), the share of user speech the agent talks over, replies cut at
    `timing.max_reply`, and turns without any reply."""
    latency, overlap, runaway, silent = [], [], [], []
    cap = int(timing.max_reply * FRAME_RATE)
    for sim in sims:
        talk = speaking(sim.codes[0])
        for start, end, reply_end in sim.turns:
            words = np.flatnonzero(sim.codes[0, start:reply_end] > TEXT_PAD)
            silent.append(len(words) == 0)
            if len(words):
                latency.append((start + words[0] - end) / FRAME_RATE)
            overlap.append(talk[start:end].mean() if end > start else 0.0)
            runaway.append(reply_end - end >= cap)
    pct = lambda q: float(np.percentile(latency, q)) if latency else float("nan")
    return {
        "latency_median_s": pct(50),
        "latency_p90_s": pct(90),
        "overlap": float(np.mean(overlap)),
        "runaway": float(np.mean(runaway)),
        "unanswered": float(np.mean(silent)),
    }


# --------------------------------------------------------------------------------------- speech
_HER_PROMPT = (
    "A speech model said something while also writing down what it meant to say.\n"
    "Intended text: {ref}\nTranscript of its speech: {hyp}\n"
    'Label the transcript: "none" (same content; ignore punctuation, number formats and small ASR slips), '
    '"error" (words dropped, mispronounced or misheard, including garbled names or numbers that sound alike) '
    'or "hallucination" (fluent content the intended text does not contain: added or different sentences, '
    'another topic). Return JSON: {{"label": "none" | "error" | "hallucination"}}'
)


@torch.no_grad()
def decode_agent(mimi, sim: Simulated) -> np.ndarray:
    """The agent's 24 kHz audio of a simulated conversation (Mimi, offline)."""
    codes = sim.codes[1 : 1 + mimi.num_codebooks][None].to(mimi.device)
    return mimi.decode(codes)[0, 0].float().cpu().numpy()


class SpeakerEncoder:
    """WavLM x-vectors (`microsoft/wavlm-base-plus-sv`) for speaker similarity."""

    def __init__(self, device: str = "cuda", model: str = "microsoft/wavlm-base-plus-sv") -> None:
        from transformers import AutoFeatureExtractor, WavLMForXVector

        self.features = AutoFeatureExtractor.from_pretrained(model)
        self.model = WavLMForXVector.from_pretrained(model).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, wav16k: np.ndarray) -> torch.Tensor:
        x = self.features(wav16k, sampling_rate=ASR_RATE, return_tensors="pt").to(self.device)
        return torch.nn.functional.normalize(self.model(**x).embeddings[0], dim=-1).cpu()


def speech_quality(
    mimi, tokenizer, sims: list[Simulated], voice_wav: np.ndarray, asr, encoder: SpeakerEncoder
) -> tuple[dict[str, float], list[tuple[str, str]]]:
    """Scores the agent's replies of `sims` (`voice_wav`: the agent's 24 kHz voice prompt), and the
    text of each reply with what ASR heard of it, for `her_rate`."""
    import soxr
    from torchmetrics.functional.audio.dnsmos import deep_noise_suppression_mean_opinion_score as dnsmos

    texts, clips = [], []
    for sim in sims:
        audio = decode_agent(mimi, sim)
        for a, b in reply_segments(sim):
            text = agent_text(tokenizer, sim.codes[0, a:b])
            if len(text.split()) >= 3:
                texts.append(text)
                # The audio lags its text by about a frame; keep a little tail.
                clips.append(soxr.resample(audio[a * FRAME_SIZE : (b + 3) * FRAME_SIZE], SAMPLE_RATE, ASR_RATE))
    if not clips:
        return {}, []
    heard = asr(clips)
    mos = torch.stack([dnsmos(torch.from_numpy(c), ASR_RATE, False) for c in clips])  # p808, sig, bak, ovrl
    prompt = encoder(soxr.resample(voice_wav, SAMPLE_RATE, ASR_RATE))
    out = {"replies": len(clips), "wer": wer(texts, heard)}
    out |= {f"dnsmos_{k}": float(mos[:, i].mean()) for i, k in enumerate(("p808", "sig", "bak", "ovrl"))}
    out["speaker_similarity"] = float(np.mean([float(encoder(c) @ prompt) for c in clips]))
    return out, list(zip(texts, heard, strict=True))


def her_rate(llm, pairs: list[tuple[str, str]]) -> float:
    """HER: the share of (intended, heard) replies an LLM labels a hallucination."""
    verdicts = llm.map([_HER_PROMPT.format(ref=text, hyp=heard) for text, heard in pairs])
    return float(np.mean([v.get("label") == "hallucination" for v in verdicts]))


# ------------------------------------------------------------------------------- role following
_ROLE_PROMPT = (
    "A voice assistant was given this role:\n{role}\nThe user said: {line}\n"
    "Reply A: {a}\nReply B: {b}\n"
    "Which reply follows the role better: stays in character, uses the role's facts correctly and "
    'answers the user? Return JSON: {{"winner": "A" | "B" | "tie"}}'
)


def judge_roles(llm, replies: dict[str, list[str]], seed: int = 0) -> dict[str, float]:
    """Pairwise win rate (ties count half) of `replies["finetuned"]` over `replies["base"]`."""
    rng = np.random.default_rng(seed)
    flips = rng.random(len(ROLE_SCENARIOS)) < 0.5
    prompts = []
    pairs = zip(ROLE_SCENARIOS, replies["finetuned"], replies["base"], flips, strict=True)
    for (role, line), tuned, base, flip in pairs:
        a, b = (base, tuned) if flip else (tuned, base)
        prompts.append(_ROLE_PROMPT.format(role=role, line=line, a=a, b=b))
    wins = []
    for verdict, flip in zip(llm.map(prompts), flips, strict=True):
        winner = verdict.get("winner", "tie")
        wins.append(0.5 if winner == "tie" else float((winner == "A") != flip))
    return {"role_win_rate": float(np.mean(wins))}


# --------------------------------------------------------------------------- Full-Duplex-Bench
def full_duplex_bench(chat: DuplexChat, root: str | Path, out: str | Path, voice, role: str) -> int:
    """Mirror every sample directory under `root` into `out` (a symlink per input file) and write
    `output.wav` (the agent, aligned with the input) next to each `input.wav` there; returns how
    many were written. `root` stays untouched. Score `out` with the benchmark's own scripts."""
    root, out = Path(root), Path(out)
    written = 0
    for path in sorted(root.rglob("input.wav")):
        sample = out / path.parent.relative_to(root)
        sample.mkdir(parents=True, exist_ok=True)
        for src in path.parent.iterdir():
            link = sample / src.name
            if src.is_file() and not src.name.startswith("output") and not link.is_symlink():
                link.symlink_to(src.resolve())
        if not (sample / "output.wav").exists():
            chat.start(voice=voice, role=role)
            wav, _ = chat.respond(load_audio(path))
            save_audio(sample / "output.wav", wav)
            written += 1
    return written


# ---------------------------------------------------------------------------------------- run
@dataclass
class EvalConfig:
    out: str  # report directory (`general.json`)
    adapter: str | None = None  # LoRA adapter to evaluate (None: the base model alone)
    ear: str | None = None  # a listener that notes the user's voice for the fine-tuned model, as in use (`molly.ear`)
    tasks: str = "loss,qa,duplex,speech,roles"
    data: str | None = None  # token data for `loss` (directory or `dir:weight,...` mixture)
    loss_batches: int = 64
    seq_len: int = 1024
    qa_limit: int | None = 300  # questions per spoken-QA set (None: all)
    voice: str = "NATF2"  # agent voice preset
    role: str = DEFAULT_ROLE
    full_duplex_bench: str | None = None  # Full-Duplex-Bench data root (outputs: <out>/full_duplex_bench)
    batch_size: int | None = None  # default: as many as fit in GPU memory
    llm: bool = True  # LLM judge for HER and roles
    llm_model: str | None = None  # default: see `molly.llm.ENDPOINTS`
    llm_base_url: str | None = None
    repo: str = PERSONAPLEX_REPO
    device: str = "cuda"
    seed: int = 0


def play(sim: Simulator, prompt: torch.Tensor, wavs: list[np.ndarray], seed: int = 0) -> list[Simulated]:
    """One single-turn conversation per user waveform, `sim.batch_size` at a time."""
    out = []
    for i in range(0, len(wavs), sim.batch_size):
        torch.manual_seed(seed + i)
        batch = [Conversation([Turn(w)], seed=seed + i + j) for j, w in enumerate(wavs[i : i + sim.batch_size])]
        out += sim.run(prompt, batch)
    return out


def _role_audio(out: Path, voice: tuple[Path, str, list[str]]) -> list[np.ndarray]:
    """The role scenarios' opening lines in a cloned voice (`voice`: a spoken QA item, whose
    question is the clip's transcript). Run before the LM takes the GPU."""
    jobs = [TTSJob(line, str(voice[0]), voice[1]) for _, line in ROLE_SCENARIOS]
    paths = synthesize(jobs, out / "tts")
    return [load_audio(paths[j]) for j in jobs]


def _run_model(cfg: EvalConfig, tasks: set[str], qa: dict, role_audio: list, mimi, tokenizer) -> tuple:
    """Everything that needs the LM: loss / drift, then for the base model (and the fine-tuned
    one, given an adapter) the simulated conversations and the Full-Duplex-Bench outputs, with a
    fresh simulator / chat each: its CUDA graph captures that variant. The LM is freed on return,
    for the scorers."""
    lm = load_inference_lm(cfg.repo, cfg.device, adapter=cfg.adapter)
    report: dict = {}
    if "loss" in tasks and cfg.data:
        report["loss"] = loss_and_drift(lm, open_tokens(cfg.data), cfg.loss_batches, cfg.seq_len, cfg.seed)
    voice = preset_voice_codes(lm, personaplex_voices(cfg.repo) / f"{cfg.voice}.pt")
    prompt = lambda role: build_system_prompt(voice, tokenizer.encode(wrap_system_tags(role)))
    sims: dict[str, list[Simulated]] = defaultdict(list)
    role_replies: dict[str, list[str]] = {}
    contexts = {"finetuned": nullcontext, "base": lambda: lora_disabled(lm)}
    for name in ("finetuned", "base") if cfg.adapter else ("base",):
        report[name] = {}
        with contexts[name]():
            listener = None
            if cfg.ear and name == "finetuned" and getattr(lm, "note_frames", 0):
                from .ear import Ear, Listener

                listener = Listener(Ear.load(cfg.ear, cfg.device), tokenizer)
            capacity = 192 + int((TIMING.max_reply + 15) * FRAME_RATE)
            sim = Simulator(lm, mimi, cfg.batch_size, capacity, timing=TIMING, listener=listener)
            for qa_name, items in qa.items():
                done = play(sim, prompt(cfg.role), [load_audio(path) for path, _, _ in items], cfg.seed)
                replies = [agent_text(tokenizer, s.codes[0]) for s in done]
                accuracy = np.mean([qa_correct(r, answers) for r, (_, _, answers) in zip(replies, items, strict=True)])
                report[name][f"qa_{qa_name}"] = float(accuracy)
                sims[name] += done
            if role_audio:
                scenarios = zip(ROLE_SCENARIOS, role_audio, strict=True)
                done = [play(sim, prompt(role), [wav], cfg.seed)[0] for (role, _), wav in scenarios]
                role_replies[name] = [agent_text(tokenizer, s.codes[0]) for s in done]
                sims[name] += done
            del sim
            mimi.stop_streaming()
            if cfg.full_duplex_bench:
                chat = DuplexChat(lm, mimi, tokenizer)
                fdb_out = Path(cfg.out) / "full_duplex_bench" / name
                written = full_duplex_bench(chat, cfg.full_duplex_bench, fdb_out, voice, cfg.role)
                report[name]["full_duplex_bench_written"] = written
                del chat
                mimi.stop_streaming()
    return report, sims, role_replies, voice


def evaluate(cfg: EvalConfig) -> dict:
    """Run the selected tasks on the base model and, given an adapter, on the fine-tuned one."""
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = set(cfg.tasks.split(","))
    if tasks == {"her"}:
        return judge_her(cfg)
    # Inputs first: the TTS needs the GPU before the LM takes it.
    qa = {name: load_spoken_qa(name, cfg.qa_limit) for name in QA_SETS} if tasks & {"qa", "duplex", "speech"} else {}
    roles = "roles" in tasks and cfg.llm and cfg.adapter
    role_audio = _role_audio(out, load_spoken_qa(QA_SETS[0], 1)[0]) if roles else []
    mimi, tokenizer = load_mimi(cfg.repo, device=cfg.device), load_text_tokenizer(cfg.repo)
    report, sims, role_replies, voice = _run_model(cfg, tasks, qa, role_audio, mimi, tokenizer)
    report = {"config": asdict(cfg), **report}
    torch.cuda.empty_cache()

    judged = cfg.llm and tasks & {"speech", "roles"}
    llm = LLM(cfg.llm_model, cache=out / "llm.jsonl", base_url=cfg.llm_base_url) if judged else None
    if "duplex" in tasks:
        for name, done in sims.items():
            report[name]["duplex"] = turn_taking(done, TIMING)
    if "speech" in tasks:
        asr, encoder = ASR(device=cfg.device), SpeakerEncoder(cfg.device)
        voice_wav = mimi.decode(voice[None].to(mimi.device))[0, 0].float().cpu().numpy()
        heard = {}
        for name, done in sims.items():
            report[name]["speech"], heard[name] = speech_quality(mimi, tokenizer, done, voice_wav, asr, encoder)
        (out / "heard.json").write_text(json.dumps(heard))
        if llm:
            for name, pairs in heard.items():
                report[name]["speech"]["her"] = her_rate(llm, pairs)
    if role_replies.keys() == {"finetuned", "base"}:
        report["roles"] = judge_roles(llm, role_replies, cfg.seed)
    (out / "general.json").write_text(json.dumps(report, indent=1))
    return report


def judge_her(cfg: EvalConfig) -> dict:
    """HER for the replies a finished `speech` run saved in `cfg.out`; updates its `general.json`."""
    out = Path(cfg.out)
    report = json.loads((out / "general.json").read_text())
    llm = LLM(cfg.llm_model, cache=out / "llm.jsonl", base_url=cfg.llm_base_url)
    for name, pairs in json.loads((out / "heard.json").read_text()).items():
        report[name]["speech"]["her"] = her_rate(llm, pairs)
    (out / "general.json").write_text(json.dumps(report, indent=1))
    return report
