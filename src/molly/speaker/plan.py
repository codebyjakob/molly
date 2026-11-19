"""Conversation plans: who the user is, what they say, what the agent must answer and how the user
channel sounds. A plan is one JSON object:

    {"id", "kind", "split", "speaker", "clip",           # TEARS clip: the user's voice evidence
     "profile": {attribute: value} | absent,             # what the agent's note says (default: the truth)
     "voice", "role",                                    # the agent's system prompt
     "lufs", "noise": {"kind", "snr"} | null, "rt60",    # user-channel acoustics
     "perturb": {"pitch": semitones, "tempo": x} | null, # evaluation probes only
     "seed",
     "turns": [{"say": text | null, "clip": bool,        # the clip opens the first turn
                "ask": attribute | null,                 # voice question about `ask`
                "reply": text | null,                    # scripted answer; null = free
                "write": true | absent}]}                # the answer is written from the note (`fill_replies`)

Kinds (`MixConfig`, default 50 / 25 / 25):

    voice    clip + a question about the speaker's voice in the same (cloned) voice; the agent
             narrates the answer verbalized from the labels. `multi_turn` of them open with
             one or two ordinary questions and ask about the voice last.
    normal   clip + ordinary question(s) in the same voice, answered freely by the base model:
             the model must not start describing voices nobody asked about.
             In both, the agent hears the clip turn out (`listen`) and then answers.
    replay   a general multi-turn conversation in a TEARS voice, answered freely by the base
             model: replays its own conversational behaviour (self-distillation).

On top of the mix (`Planner.extras`), for a model that is given a note about the user's voice
(`molly.notes`): in every other one of these the note is the truth, in the rest the same user
is met with a random profile (`text.random_profile`), so the model learns to go by its note,
whatever it hears, and every value is talked about equally often.

    voice_cf a voice conversation of the mix again, with a random profile and its answer
    open     clip + an open question about the voice ("do I sound tired?"), answered from the note
             in free words, or with an honest "I can't tell that from your voice"
    tailored clip + an ordinary request for which a good answer depends on who is asking,
             answered to suit the user of the note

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
from .profiles import state_labels
from .text import DESCRIBE, OPEN, ROLES, VOICES, TextBank, answer, caption, random_profile, write_replies

KINDS = ("voice", "normal", "replay")
EXTRAS = ("voice_cf", "open", "tailored")


def load_plans(build: str | Path) -> dict[str, dict]:
    """Every plan of a build directory (`plans/*.jsonl`), by id."""
    plans = {}
    for path in sorted((Path(build) / "plans").glob("*.jsonl")):
        for line in path.read_text().splitlines():
            plan = json.loads(line)
            plans[plan["id"]] = plan
    return plans


def profile_of(plan: dict, record: dict) -> dict[str, str]:
    """What the agent's note says about the user of `plan`, whose clip has the profile `record`:
    the plan's own profile if it has one (counterfactual plans), else the truth: the clip's
    labels, the loudness the conversation is rendered at and what is known of the user's state."""
    if plan.get("profile") is not None:
        return plan["profile"]
    return {**record["labels"], "loudness": loudness_label(plan["lufs"]), **state_labels(record, plan)}


def counterfactual(plan: dict, vocabulary: dict[str, list[str]], rng: np.random.Generator, index: int) -> dict:
    """`plan` again with a random profile: the same user side (clip and questions, so no new
    TTS) under a new seed. A template answer is rewritten for the profile (a description covers
    what the profile has); a written one is left to `fill_replies`. One targeted question in
    five asks for what the profile lacks: the agent then says that it cannot tell."""
    last = plan["turns"][-1]
    ask = last.get("ask")
    # (a description needs something to describe)
    include = ("gender", "pitch") if ask == DESCRIBE else () if ask in (None, OPEN) else (ask,)
    profile = random_profile(vocabulary, rng, include)
    if include == (ask,) and rng.random() < 0.2:
        del profile[ask]
    reply = None if last.get("write") else answer(ask, profile, rng)
    kind = "voice_cf" if plan["kind"] == "voice" else plan["kind"]
    return {
        **plan,
        "id": f"{plan['split']}/{kind}/{index:06d}",
        "kind": kind,
        "of": plan["id"],
        "profile": profile,
        "seed": int(rng.integers(2**31)),
        "turns": [*({**t} for t in plan["turns"][:-1]), {**last, "reply": reply}],
    }


def fill_replies(plans: list[dict], records: dict[str, dict], llm) -> list[dict]:
    """Have an LLM write the answers the plans leave to it (turns marked `write`), from each
    plan's note and what the user says. Plans it finds no usable answer for are dropped."""
    todo = [(p, t) for p in plans for t in p["turns"] if t.get("write") and not t.get("reply")]
    cases = [(caption(profile_of(p, records[p["clip"]])), t["say"]) for p, t in todo]
    failed = set()
    for (plan, turn), reply in zip(todo, write_replies(llm, cases), strict=True):
        if reply is None:
            failed.add(plan["id"])
        turn["reply"] = reply
    return [p for p in plans if p["id"] not in failed]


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
        question["reply"] = answer(ask, labels, self.rng)
        plan["turns"] = [*self._ordinary(int(self.rng.integers(1, 3)) if multi else 0), question]
        plan["turns"][0]["clip"] = True
        return plan

    def normal(self, record: dict | None = None, multi_turn: bool | None = None) -> dict:
        plan = self._plan("normal", record or self.clip())
        multi = self.rng.random() < self.mix.multi_turn if multi_turn is None else multi_turn
        plan["turns"] = self._ordinary(int(self.rng.integers(2, 4)) if multi else 1)
        plan["turns"][0]["clip"] = True
        return plan

    def written(self, kind: str, record: dict | None = None, multi_turn: bool | None = None) -> dict:
        """An `open` or `tailored` plan: the clip, then (after one or two ordinary turns, if
        `multi_turn`) a request whose answer is written from the agent's note."""
        plan = self._plan(kind, record or self.clip())
        multi = self.rng.random() < self.mix.multi_turn if multi_turn is None else multi_turn
        said = self._pick(self.bank.open(self.split) if kind == "open" else self.bank.tailored(self.split))
        request = {"say": said, "ask": OPEN if kind == "open" else None, "reply": None, "write": True}
        plan["turns"] = [*self._ordinary(int(self.rng.integers(1, 3)) if multi else 0), request]
        plan["turns"][0]["clip"] = True
        return plan

    def extras(
        self,
        voice: list[dict],
        vocabulary: dict[str, list[str]],
        counts: dict[str, int],
        start: dict[str, int] | None = None,
    ) -> list[dict]:
        """`counts[kind]` plans of each of the `EXTRAS` (see the module's docstring), with ids
        `<split>/<kind>/<index>` from `start[kind]` (even) on. `voice`: the mix's voice plans,
        for their counterfactual copies."""
        plans, start = [], start or {}
        order = self.rng.permutation(len(voice))
        first = start.get("voice_cf", 0)
        for i in range(first, first + (counts.get("voice_cf", 0) if voice else 0)):
            plans.append(counterfactual(voice[order[i % len(voice)]], vocabulary, self.rng, i))
        for kind in ("open", "tailored"):
            first = start.get(kind, 0)
            for i in range(first, first + counts.get(kind, 0)):
                if i % 2 == 0:  # the truth, then the same user under a random profile
                    plans.append({**self.written(kind), "id": f"{self.split}/{kind}/{i:06d}"})
                else:
                    plans.append(counterfactual(plans[-1], vocabulary, self.rng, i))
        return plans

    def replay(self, record: dict | None = None, conversation: list[str] | None = None) -> dict:
        plan = self._plan("replay", record or self.clip())
        conversation = conversation or self._pick(self.bank.conversations(self.split))
        plan["turns"] = [{"say": say, "reply": None} for say in conversation]
        return plan

    def mix_plans(self, n: int) -> list[dict]:
        """`n` plans in the configured proportions (ids `<split>/<kind>/<index>`)."""
        mix = self.mix
        weights = np.array([mix.voice_share, mix.normal_share, mix.replay_share])
        counts = np.floor(n * weights / weights.sum()).astype(int)
        counts[0] += n - counts.sum()
        plans = [self.voice() for _ in range(counts[0])] + [self.normal() for _ in range(counts[1])]
        reuse = max(1, mix.replay_reuse)
        sides = [(self.clip(), self._pick(self.bank.conversations(self.split))) for _ in range(-(-counts[2] // reuse))]
        plans += [self.replay(*sides[i // reuse]) for i in range(counts[2])]
        for kind in KINDS:
            for i, p in enumerate(p for p in plans if p["kind"] == kind):
                p["id"] = f"{self.split}/{kind}/{i:06d}"
        return plans
