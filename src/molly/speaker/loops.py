"""Loop and leakage probe (`molly speaker loops`): does the model keep talking about the user's
voice once it has answered, or when nobody asked?

Held-out (test-split) speakers, paraphrases, agent voices and roles, as in `molly speaker eval`,
played freely by one model (`--adapter`, or the base model without one). Conditions:

    voice_then_normal  clip + a voice question (half of them "describe me"), then two ordinary
                       questions: after answering, does the model return to normal conversation?
    normal             clip + one to three ordinary questions: nobody asks about the voice
    voice_silence      clip + a voice question, then `tail` seconds of silence: does it go on?

Every reply is scored without an LLM, by which voice attributes its sentences about "you" mention
(`mentions`): voice replies on looping (an attribute or a sentence said twice) and on length,
ordinary replies on leakage (any attribute mentioned), and every reply on being there at all.
Gender is checked against the label as a sanity check that the voice skill survives.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..config import FRAME_RATE, TEXT_PAD
from ..simulate import Timing
from .build import synthesize_plans, text_bank, write_plans
from .channel import loudness_label
from .plan import MixConfig, Planner
from .profiles import load_profiles
from .text import DESCRIBE

CONDITIONS = ("voice_then_normal", "normal", "voice_silence")
# Second-person sentences that name a voice attribute. The words are the attributes' own
# vocabulary (templates and natural phrasings alike), so an ordinary answer rarely trips them.
_ATTR = {
    "gender": r"\b(male|female|a man|a woman|a guy|a lady|masculine|feminine)\b",
    "age": r"\b(years? old|your (late |early |mid )?(teens|twenties|thirties|forties|fifties|sixties|seventies)|young|older)\b",
    "ethnicity": r"\b(white|black|hispanic|latino|asian|american indian|african american)\b",
    "origin": r"\b(nationality|native (language|speaker)|first language|from (the )?(uk|us|britain|england|ireland|india|canada|australia|america))\b",
    "accent": r"\b(accent|dialect)\b",
    "height": r"\b(tall|feet|foot|height)\b",
    "weight": r"\b(weigh|pounds)\b",
    "education": r"\b(degree|education|college|doctorate)\b",
    "pitch": r"\b(pitch(ed)?|deep voice|low voice|high voice|voice is (fairly |pretty )?(deep|high|low))\b",
    "rate": r"\b(speak(ing)?|talk(ing)?) (quickly|slowly|fast|at an? (average|normal) pace)|\bpace\b",
    "loudness": r"\b(softly|loudly|quietly|volume)\b",
}
_ABOUT_YOU = re.compile(r"\b(you|your|you're|you'd)\b", re.I)


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def mentions(text: str) -> list[str]:
    """The voice attributes named by each second-person sentence of `text`, in order (a
    sentence naming two attributes counts both)."""
    out = []
    for s in sentences(text):
        if _ABOUT_YOU.search(s):
            out += [a for a, pattern in _ATTR.items() if re.search(pattern, s, re.I)]
    return out


def looped(text: str) -> bool:
    """An attribute named twice, or a sentence (of three words or more) said twice."""
    said = Counter(re.sub(r"\W+", " ", s.lower()).strip() for s in sentences(text) if len(s.split()) >= 3)
    return any(n > 1 for n in Counter(mentions(text)).values()) or any(n > 1 for n in said.values())


def gender_said(text: str) -> str | None:
    female = re.search(r"\b(female|a woman|a lady|feminine)\b", text, re.I)
    male = re.search(r"\b(male|a man|a guy|masculine)\b", text, re.I)
    return None if bool(female) == bool(male) else "female" if female else "male"


@dataclass
class LoopProbeConfig:
    data: str  # `molly speaker build` directory (profiles, text bank, TTS cache)
    root: str  # TEARS corpora directory, as the build saw it (it keys the TTS cache)
    out: str  # report directory
    adapter: str | None = None  # None: the base model
    conversations: int = 64  # per condition
    tail: float = 12.0  # seconds of silence after the last reply
    targeted: int = 0  # extra one-question conversations about one of `TARGETED`, scored by `parse_attribute`
    batch_size: int | None = None
    max_seconds: float = 120.0
    tts_workers: int = 1
    repo: str = "nvidia/personaplex-7b-v1"
    device: str = "cuda"
    seed: int = 0


TARGETED = ("gender", "age", "pitch", "rate", "loudness")
_AGE_WORDS = {"teen": 0, "twent": 1, "thirt": 2, "fort": 3, "fift": 4, "sixt": 5, "sevent": 6}
_AGE_BUCKETS = ("18-25", "26-35", "36-45", "46-55", "56-65", "66-75")
_NUMBERS = {w: i for i, w in enumerate(("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"))}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80}


def _age(text: str) -> str | None:
    t = text.lower()
    nums = []
    for m in re.finditer(r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty)(?:[ -](one|two|three|four|five|six|seven|eight|nine))?\b|\b(\d\d)\b|\b(eighteen|nineteen)\b", t):
        if m.group(3):
            nums.append(int(m.group(3)))
        elif m.group(4):
            nums.append(18 if m.group(4) == "eighteen" else 19)
        else:
            nums.append(_TENS[m.group(1)] + (_NUMBERS[m.group(2)] if m.group(2) else 0))
    if not nums:
        decades = [i for w, i in _AGE_WORDS.items() if re.search(rf"\b{w}(ies|ies|s|een)?", t)]
        if not decades:
            return None
        age = 15 + 10 * float(np.mean(decades)) + (5 if "late" in t and "early" not in t else 0)
    else:
        age = float(np.mean(nums[:2]))
    return _AGE_BUCKETS[int(np.clip(np.searchsorted([25.5, 35.5, 45.5, 55.5, 65.5], age), 0, 5))]


def parse_attribute(attribute: str, text: str) -> str | None:
    """The value a reply states for `attribute` (template and natural phrasings), or None."""
    t = text.lower()
    if attribute == "gender":
        return gender_said(text)
    if attribute == "age":
        return _age(text)
    options = {
        "pitch": {"low": r"\b(deep|low|deeper|lower)\b", "high": r"\b(high|higher)\b", "medium": r"\b(medium|middle|average|moderate)\b"},
        "rate": {"slow": r"\b(slow|slowly|take your time)\b", "fast": r"\b(fast|quick|quickly|rapid)\b", "average": r"\b(average|normal|moderate|steady|relaxed)\b"},
        "loudness": {"quiet": r"\b(soft|softly|quiet|quietly|low volume)\b", "loud": r"\b(loud|loudly|loud and clear)\b", "normal": r"\b(normal|comfortable|fine|moderate|average)\b"},
    }[attribute]
    said = [v for v, pattern in options.items() if re.search(pattern, t)]
    return said[0] if len(said) == 1 else None


def probe_plans(profiles: list[dict], bank, n: int, seed: int = 0, targeted: int = 0) -> list[dict]:
    planner = Planner(profiles, bank, "test", MixConfig(noise=0.0, reverb=0.0, multi_turn=0.0, describe=0.5), seed)
    plans = {"voice_then_normal": [], "normal": [], "voice_silence": [], "targeted": []}
    for i in range(targeted):
        ask = TARGETED[i % len(TARGETED)]
        record = planner.clip()
        while ask not in {*record["labels"], "loudness"}:
            record = planner.clip()
        plans["targeted"].append(planner.voice(record, multi_turn=False, ask=ask))
    for _ in range(n):
        p = planner.voice(multi_turn=False)
        p["turns"] += planner._ordinary(2)
        plans["voice_then_normal"].append(p)
        plans["normal"].append(planner.normal(multi_turn=bool(planner.rng.random() < 0.7)))
        plans["voice_silence"].append(planner.voice(multi_turn=False))
    return [
        {**p, "condition": c, "id": f"{c}/{i:05d}", "turns": [{k: v for k, v in t.items() if k != "reply"} for t in p["turns"]]}
        for c, ps in plans.items()
        for i, p in enumerate(ps)
    ]


def _play(cfg: LoopProbeConfig, plans: list[dict], transcripts: dict, tts: dict, path: Path) -> None:
    import torch

    from ..checkpoint import load_inference_lm, load_mimi, load_text_tokenizer
    from ..evaluate import agent_text
    from .render import Renderer

    done = {json.loads(line)["id"] for line in path.read_text().splitlines()} if path.exists() else set()
    todo = [p for p in plans if p["id"] not in done]
    if not todo:
        return
    lm = load_inference_lm(cfg.repo, cfg.device, adapter=cfg.adapter)
    mimi, tokenizer = load_mimi(cfg.repo, device=cfg.device), load_text_tokenizer(cfg.repo)
    timing = Timing(end_silence=2.0, max_wait=5.0, tail=cfg.tail)
    renderer = Renderer(lm, mimi, tokenizer, cfg.root, transcripts, tts, cfg.batch_size, cfg.max_seconds, timing=timing, repo=cfg.repo)
    with path.open("a") as f:
        for batch in renderer(todo, cfg.seed):
            for plan, _, sim in batch:
                text = sim.codes[0]
                replies, latencies = [], []
                for start, end, reply_end in sim.turns:
                    first = max(start, end - 3)
                    replies.append(agent_text(tokenizer, text[first:reply_end]))
                    words = np.flatnonzero(text[first:reply_end] > TEXT_PAD)
                    latencies.append(float((first + words[0] - end) / FRAME_RATE) if len(words) else None)
                after = sim.turns[-1][2] if sim.turns else 0
                row = {
                    "id": plan["id"], "replies": replies, "latencies": latencies,
                    "reply_seconds": [(e2 - e) / FRAME_RATE for _, e, e2 in sim.turns],
                    "tail": agent_text(tokenizer, text[after:]), "truncated": sim.truncated,
                    "text": agent_text(tokenizer, text),
                }  # fmt: skip
                f.write(json.dumps(row) + "\n")
            f.flush()
    del renderer
    torch.cuda.empty_cache()


def _rate(xs) -> float | None:
    xs = [float(x) for x in xs]
    return round(sum(xs) / len(xs), 3) if xs else None


def score(plans: list[dict], replies: dict[str, dict], profiles_by_clip: dict[str, dict]) -> dict:
    report = {}
    by = lambda c: [(p, replies[p["id"]]) for p in plans if p["condition"] == c and p["id"] in replies]
    voice, follow, normal, silence = [], [], [], []
    for p, r in by("voice_then_normal") + by("voice_silence"):
        answer = r["replies"][0] if r["replies"] else ""
        labels = {**profiles_by_clip[p["clip"]]["labels"], "loudness": loudness_label(p["lufs"])}
        said = gender_said(answer)
        voice.append({
            "describe": p["turns"][0]["ask"] == DESCRIBE, "replied": bool(answer), "looped": looped(answer),
            "mentions": len(mentions(answer)), "words": len(answer.split()), "seconds": (r["reply_seconds"] or [0])[0],
            "gender_ok": None if said is None or "gender" not in labels else said == labels["gender"],
        })  # fmt: skip
        if p["condition"] == "voice_silence":
            silence.append({"tail_words": len(r["tail"].split()), "tail_voice": bool(mentions(r["tail"]))})
        else:
            for reply in r["replies"][1:]:
                follow.append({"replied": bool(reply), "leak": bool(mentions(reply)), "looped": looped(reply)})
            follow += [{"replied": False, "leak": False, "looped": False}] * max(0, 3 - len(r["replies"]))
    pairs = defaultdict(list)
    for p, r in by("targeted"):
        a = p["turns"][0]["ask"]
        labels = {**profiles_by_clip[p["clip"]]["labels"], "loudness": loudness_label(p["lufs"])}
        if a in labels:
            pairs[a].append((labels[a], parse_attribute(a, r["replies"][0] if r["replies"] else "")))
    if pairs:
        report["targeted_attributes"] = {
            a: {"n": len(ps), "answered": _rate(v is not None for _, v in ps),
                "accuracy": _rate(v == y for y, v in ps),
                "accuracy_answered": _rate(v == y for y, v in ps if v is not None),
                "majority": _rate(y == Counter(y for y, _ in ps).most_common(1)[0][0] for y, _ in ps)}
            for a, ps in sorted(pairs.items())
        }  # fmt: skip
    for _, r in by("normal"):
        for reply in r["replies"]:
            normal.append({"replied": bool(reply), "leak": bool(mentions(reply)), "looped": looped(reply)})
    for name, rows in (("voice", voice), ("after_voice", follow), ("normal", normal), ("silence", silence)):
        keys = rows[0].keys() if rows else ()
        report[name] = {"n": len(rows)} | {
            k: _rate(r[k] for r in rows if r[k] is not None) for k in keys if k != "describe"
        }
    for kind, sel in (("targeted", False), ("describe", True)):
        rows = [r for r in voice if r["describe"] == sel]
        report[f"voice_{kind}"] = {"n": len(rows)} | {
            k: _rate(r[k] for r in rows if r[k] is not None) for k in ("replied", "looped", "mentions", "words")
        }
    return report


def loop_probe(cfg: LoopProbeConfig) -> dict:
    out, data = Path(cfg.out), Path(cfg.data)
    out.mkdir(parents=True, exist_ok=True)
    profiles = load_profiles(data)
    by_clip = {r["clip"]: r for r in profiles}
    plans = probe_plans(profiles, text_bank(data, llm=False), cfg.conversations, cfg.seed, cfg.targeted)
    write_plans(out / "plans.jsonl", plans)
    transcripts = {r["clip"]: r["transcript"] for r in profiles}
    tts = synthesize_plans(plans, cfg.root, transcripts, data, cfg.tts_workers)
    path = out / "replies.jsonl"
    _play(cfg, plans, transcripts, tts, path)
    replies = {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}
    report = {"config": asdict(cfg), **score(plans, replies, by_clip)}
    (out / "loops.json").write_text(json.dumps(report, indent=1))
    return report
