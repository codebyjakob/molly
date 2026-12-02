"""Conversation plans: who the user is, what they say, what the agent must answer and how the user
channel sounds. A plan is one JSON object:

    {"id", "kind", "split", "speaker", "clip",           # TEARS clip: the user's voice evidence
     "voice", "role",                                    # the agent's system prompt
     "lufs", "noise": {"kind", "snr"} | null, "rt60",    # user-channel acoustics
     "perturb": {"pitch": semitones, "tempo": x} | null, # evaluation probes only
     "seed",
     "turns": [{"say": text | null, "clip": bool,        # the clip opens the first turn
                "ask": attribute | null,                 # voice question about `ask`
                "reply": text | null}]}                  # scripted answer; null = free

Kinds (`MixConfig`, default 50 / 25 / 25):

    voice    clip + a question about the speaker's voice in the same (cloned) voice; the agent
             narrates the answer verbalized from the labels. `multi_turn` of them open with
             one or two ordinary questions and ask about the voice last.
    normal   clip + ordinary question(s) in the same voice, answered freely by the base model:
             the model must not start describing voices nobody asked about.
             In both, the agent hears the clip turn out (`listen`) and then answers.
    replay   a general multi-turn conversation in a TEARS voice, answered freely by the base
             model: replays its own conversational behaviour (self-distillation).

Corpora are drawn uniformly (then speaker, then clip), so EARS, TIMIT and VoxCeleb2, which
carry different attributes, are equally represented.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .channel import LOUDNESS_RANGE, NOISE_KINDS, loudness_label
from .text import DESCRIBE, ROLES, VOICES, TextBank, answer, natural_answer

KINDS = ("voice", "normal", "replay", "aware")
# Facts an `aware` answer may use, minus the values that would not change a reply (or that it
# should not act on: ethnicity, weight, education and gender stay out).
AWARE = {
    "age": (),
    "loudness": ("normal",),
    "rate": ("average",),
    "dialect": (),
    "nationality": ("American",),
    "native_language": ("american english",),
}


def load_plans(build: str | Path) -> dict[str, dict]:
    """Every plan of a build directory (`plans/*.jsonl`), by id."""
    plans = {}
    for path in sorted((Path(build) / "plans").glob("*.jsonl")):
        for line in path.read_text().splitlines():
            plan = json.loads(line)
            plans[plan["id"]] = plan
    return plans


@dataclass(frozen=True)
class MixConfig:
    voice_share: float = 0.5
    normal_share: float = 0.25
    replay_share: float = 0.25
    multi_turn: float = 0.3  # voice / normal conversations with ordinary turns first
    describe: float = 0.3  # voice questions asking for a full description
    noise: float = 0.3  # background noise, SNR uniform in 5..30 dB (CoLMbo-style augmentation)
    reverb: float = 0.3  # reverberation, RT60 uniform in 0.2..0.8 s
    replay_reuse: int = 2  # each replay user side is answered under this many agent prompts
    # Against the voice-recitation loop (all off: the `speaker-v2` recipe):
    follow_ups: float = 0.0  # voice conversations that go on with 1..2 ordinary, freely answered turns
    natural: bool = False  # `natural_answer` (varied clauses, 2..3 attributes per description), not `answer`
    aware_share: float = 0.0  # ordinary questions answered in a way the user's voice shapes (`aware`)


class Planner:
    def __init__(self, profiles: list[dict], bank: TextBank, split: str, mix: MixConfig = MixConfig(), seed: int = 0):
        self.bank, self.split, self.mix = bank, split, mix
        self.rng = np.random.default_rng([seed, ("train", "dev", "test").index(split)])
        self.clips: dict[str, list[dict]] = defaultdict(list)
        for r in profiles:
            if r["split"] == split:
                self.clips[r["speaker"]].append(r)
        self.speakers: dict[str, list[str]] = defaultdict(list)
        for s in sorted(self.clips):
            self.speakers[s.split("/")[0]].append(s)
        pool = "test" if split == "test" else "train"
        self.voices, self.roles = VOICES[pool], ROLES[pool]

    def _pick(self, items):
        return items[int(self.rng.integers(len(items)))]

    def clip(self) -> dict:
        speakers = self.speakers[self._pick(sorted(self.speakers))]
        return self._pick(self.clips[self._pick(speakers)])

    def _plan(self, kind: str, record: dict) -> dict:
        rng, mix = self.rng, self.mix
        noise = {"kind": self._pick(sorted(NOISE_KINDS)), "snr": round(float(rng.uniform(5, 30)), 1)}
        rt60 = round(float(rng.uniform(0.2, 0.8)), 2)
        return {
            "kind": kind,
            "split": self.split,
            "speaker": record["speaker"],
            "clip": record["clip"],
            "voice": self._pick(self.voices),
            "role": self._pick(self.roles),
            "lufs": round(float(rng.uniform(*LOUDNESS_RANGE)), 1),
            "noise": noise if rng.random() < mix.noise else None,
            "rt60": rt60 if rng.random() < mix.reverb else None,
            "perturb": None,
            "seed": int(rng.integers(2**31)),
            "turns": [],
        }

    def _ordinary(self, n: int) -> list[dict]:
        return [{"say": self._pick(self.bank.normal(self.split)), "reply": None} for _ in range(n)]

    def voice(self, record: dict | None = None, multi_turn: bool | None = None, ask: str | None = None) -> dict:
        record = record or self.clip()
        plan = self._plan("voice", record)
        labels = {**record["labels"], "loudness": loudness_label(plan["lufs"])}
        if ask is None:
            ask = DESCRIBE if self.rng.random() < self.mix.describe else self._pick(sorted(labels))
        multi = self.rng.random() < self.mix.multi_turn if multi_turn is None else multi_turn
        question = {"say": self._pick(self.bank.questions(ask, self.split)), "ask": ask}
        question["reply"] = (natural_answer if self.mix.natural else answer)(ask, labels, self.rng)
        after = self._ordinary(int(self.rng.integers(1, 3))) if self.rng.random() < self.mix.follow_ups else []
        plan["turns"] = [*self._ordinary(int(self.rng.integers(1, 3)) if multi else 0), question, *after]
        plan["turns"][0]["clip"] = True
        return plan

    def normal(self, record: dict | None = None, multi_turn: bool | None = None) -> dict:
        plan = self._plan("normal", record or self.clip())
        multi = self.rng.random() < self.mix.multi_turn if multi_turn is None else multi_turn
        plan["turns"] = self._ordinary(int(self.rng.integers(2, 4)) if multi else 1)
        plan["turns"][0]["clip"] = True
        return plan

    def aware(self, record: dict | None = None) -> dict:
        """Clip + an ordinary question whose answer an LLM writes (`write_aware_replies`) so that
        one hearable fact about the user shapes it naturally, then 0..1 ordinary turns, free."""
        record = record or self.clip()
        plan = self._plan("aware", record)
        labels = {**record["labels"], "loudness": loudness_label(plan["lufs"])}
        facts = {a: labels[a] for a in AWARE if a in labels and labels[a] not in AWARE[a]}
        if plan["noise"] and plan["noise"]["snr"] < 15:
            facts["background"] = "noisy"
        use = self._pick(sorted(facts)) if facts else "age"
        first = {"say": self._pick(self.bank.normal(self.split)), "reply": None, "use": use, "fact": facts.get(use, labels.get("age")), "write": True}
        plan["turns"] = [first, *self._ordinary(int(self.rng.integers(0, 2)))]
        plan["turns"][0]["clip"] = True
        return plan

    def replay(self, record: dict | None = None, conversation: list[str] | None = None) -> dict:
        plan = self._plan("replay", record or self.clip())
        conversation = conversation or self._pick(self.bank.conversations(self.split))
        plan["turns"] = [{"say": say, "reply": None} for say in conversation]
        return plan

    def mix_plans(self, n: int) -> list[dict]:
        """`n` plans in the configured proportions (ids `<split>/<kind>/<index>`)."""
        mix = self.mix
        weights = np.array([mix.voice_share, mix.normal_share, mix.replay_share, mix.aware_share])
        counts = np.floor(n * weights / weights.sum()).astype(int)
        counts[0] += n - counts.sum()
        plans = [self.voice() for _ in range(counts[0])] + [self.normal() for _ in range(counts[1])]
        plans += [self.aware() for _ in range(counts[3])]
        reuse = max(1, mix.replay_reuse)
        sides = [(self.clip(), self._pick(self.bank.conversations(self.split))) for _ in range(-(-counts[2] // reuse))]
        plans += [self.replay(*sides[i // reuse]) for i in range(counts[2])]
        for kind in KINDS:
            for i, p in enumerate(p for p in plans if p["kind"] == kind):
                p["id"] = f"{self.split}/{kind}/{i:06d}"
        return plans
