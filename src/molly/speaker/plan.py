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

Kinds (`MixConfig`, default 50 / 25 / 25; the last three default to 0):

    voice    clip + a question about the speaker's voice in the same (cloned) voice; the agent
             narrates the answer verbalized from the labels. `multi_turn` of them open with
             one or two ordinary questions and ask about the voice last.
    normal   clip + ordinary question(s) in the same voice, answered freely by the base model:
             the model must not start describing voices nobody asked about.
             In both, the agent hears the clip turn out (`listen`) and then answers.
    replay   a general multi-turn conversation in a TEARS voice, answered freely by the base
             model: replays its own conversational behaviour (self-distillation).
    paraling open paralinguistics, scripted from verified facts (`molly.speaker.styles`): the EARS
             reading style or emotion of the clip (on `invert` of them the cloned request comes
             first and the uncloned clip after it, so the real delivery is what the model heard
             last), two readings of one passage in different styles ("did I sound different?"),
             or the room (noise, echo)
    tailored a request for advice tailored to the user's voice ("based on how I sound, ..."), on
             matched pairs of contrasting speakers (age, gender or delivery); the replies are
             written for each speaker's profile (`fill_tailored`, an LLM where available)
    stereo   an ordinary question on matched pairs of contrasting speakers, answered freely by the
             base model: the voice must not change the answer (anti-stereotype; with KL in training)

Corpora are drawn uniformly (then speaker, then clip), so EARS, TIMIT and VoxCeleb2, which
carry different attributes, are equally represented. With `balanced`, a voice question's attribute
is drawn uniformly instead, and its clip with weights 1 / sqrt(class count): rare classes and
rarely labelled attributes get enough questions. Voice questions can also bundle 2-3 attributes
(`bundle`), come from pitch / tempo-perturbed audio with recomputed labels (`perturbed`), get
calibrated hedges instead of guesses (`abstain` attributes; `degraded` audio: SNR 0-5 dB or a clip
cut to 1-1.5 s), and have the cloned question's pitch and pace matched to the clip (`align`).
`exclude` holds attributes, paralinguistic dimensions and EARS styles out of training entirely
(leave-attributes-out).
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import styles
from .channel import LOUDNESS_RANGE, NOISE_KINDS, loudness_label
from .profiles import ATTRIBUTES
from .text import DESCRIBE, ROLES, VOICES, TextBank, answer

KINDS = ("voice", "normal", "replay", "paraling", "tailored", "stereo", "personalize")
YOUNG, OLDER = ("18-25", "26-35"), ("46-55", "56-65", "66-75")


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
    paraling_share: float = 0.0
    tailored_share: float = 0.0
    stereo_share: float = 0.0
    balanced: bool = False  # voice questions: attribute uniform, clips 1 / sqrt(class count)
    bundle: float = 0.0  # voice questions asking about 2-3 attributes at once
    perturbed: float = 0.0  # voice conversations with pitch / tempo-shifted audio (labels recomputed)
    abstain: str = ""  # comma-separated attributes answered with a calibrated hedge
    degraded: float = 0.0  # voice conversations with SNR 0-5 dB or a 1-1.5 s clip, answered with a hedge
    align: bool = False  # match the cloned questions' pitch and pace to the clip (PSOLA)
    varied: bool = False  # answers in the text bank's (LLM) phrasings, descriptions in random order
    invert: float = 0.5  # paraling style questions with the clip after the request
    exclude: str = ""  # comma-separated attributes / paraling dimensions / EARS styles never asked about
    # voice-v3 options (all off by default, so older builds plan exactly as before)
    pairs: bool = False  # agent prompts from `VOICE_ROLE_PAIRS` (28 buckets) instead of any voice x role
    invert_voice: float = 0.0  # voice questions asked first, the uncloned clip after ("listen to this")
    voice_corpora: str = ""  # comma-separated corpora voice questions draw from (default: all)
    paraling_tags: float = 0.0  # paraling questions answered from a corpus's style tags (ParaSpeechCaps)
    tts_best_of: bool = False  # cloned questions: best of 3 TTS generations, PSOLA only touches up (+-1.5 st)
    effort_lufs: bool = False  # whispered / projected recordings play at a level on the side their effort implies
    hedge: str = ""  # like `abstain`, but decided after the draw: the plans' other choices stay as without it

    @property
    def abstaining(self) -> set[str]:
        return {a.strip() for a in self.abstain.split(",") if a.strip()}

    @property
    def hedging(self) -> set[str]:
        return {a.strip() for a in self.hedge.split(",") if a.strip()}

    @property
    def excluded(self) -> set[str]:
        return {a.strip() for a in self.exclude.split(",") if a.strip()}

    @property
    def voice_corpus_set(self) -> set[str]:
        return {a.strip() for a in self.voice_corpora.split(",") if a.strip()}


def voice_role_pairs(voices, roles) -> list[tuple[str, str]]:
    """A balanced bipartite layout of agent prompts: every voice with two roles (`i` and `i + R/2`
    mod R), every role with `2V/R` voices or one fewer. Fewer distinct prompts than voices x roles
    means larger batches of conversations that share their prompt when they are played."""
    half = max(1, len(roles) // 2)
    return [(v, roles[(i + k * half) % len(roles)]) for i, v in enumerate(voices) for k in (0, 1)]


VOICE_ROLE_PAIRS = voice_role_pairs(VOICES["train"], ROLES["train"])
LISTEN = (  # after a voice question asked first: the uncloned clip follows
    "Here, listen.", "Listen to this.", "I'll read you something.", "Let me read a bit for you.",
    "Here's me talking.", "Okay, listen.",
)  # fmt: skip
# Leave-attributes-out: terms no scripted stage-2 text (voice, paraling, tailored) may contain when
# `expressiveness` is excluded (held out for zero-shot evaluation).
LAO_TERMS = {
    "expressiveness": ("monoton", "expressive", "expressiveness", "animated", "singsong", "sing-song", "lively",
                       "intonation", "flat tone", "flat voice", "inexpressive"),
}  # fmt: skip


def lao_terms(excluded: set[str]) -> tuple[str, ...]:
    return tuple(t for dim in sorted(excluded) for t in LAO_TERMS.get(dim, ()))


def blocklist_hits(plans: list[dict], excluded: set[str], kinds=("voice", "paraling", "tailored")) -> list[str]:
    """`id: text` of every scripted user or agent text of `kinds` that names a held-out dimension."""
    terms = lao_terms(excluded)
    hits = []
    for p in plans:
        if p["kind"] not in kinds:
            continue
        for t in p["turns"]:
            for text in (t.get("say"), t.get("reply")):
                if text and any(term in text.lower() for term in terms):
                    hits.append(f"{p['id']}: {text}")
    return hits


class Planner:
    def __init__(self, profiles: list[dict], bank: TextBank, split: str, mix: MixConfig = MixConfig(), seed: int = 0):
        self.bank, self.split, self.mix = bank, split, mix
        self.rng = np.random.default_rng([seed, ("train", "dev", "test").index(split)])
        self.hedge_rng = np.random.default_rng([seed, ("train", "dev", "test").index(split), 1])  # (`hedge` only)
        self.clips: dict[str, list[dict]] = defaultdict(list)
        for r in profiles:
            if r["split"] == split:
                self.clips[r["speaker"]].append(r)
        self.speakers: dict[str, list[str]] = defaultdict(list)
        for s in sorted(self.clips):
            self.speakers[s.split("/")[0]].append(s)
        pool = "test" if split == "test" else "train"
        self.voices, self.roles = VOICES[pool], ROLES[pool]
        self.pairs = VOICE_ROLE_PAIRS if mix.pairs and pool == "train" else None
        self._edges: dict | None = None
        self._profiles = profiles
        self._records = [r for s in sorted(self.clips) for r in self.clips[s]]
        allowed = mix.voice_corpus_set
        self._voice_speakers = {c: ss for c, ss in self.speakers.items() if not allowed or c in allowed}
        self._voice_records = [r for r in self._records if not allowed or r["speaker"].split("/")[0] in allowed]
        self._tagged: list[dict] | None = None
        self._pairs: list[tuple[dict, dict]] | None = None
        self._contrasts: dict[str, tuple[list[dict], list[dict]]] = {}
        self._captioned: list[dict] | None = None

    @property
    def edges(self) -> dict:
        """F0 tertile edges per gender and speaking-rate tertile edges: the build's (`measure_edges`)."""
        if self._edges is None:
            from .profiles import measure_edges

            self._edges = measure_edges(self._profiles)
        return self._edges

    def records(self) -> list[dict]:
        """Every clip of the split, by speaker."""
        return self._records

    def _weighted(self, records: list[dict], attribute: str) -> dict:
        """A record of `records` drawn with weight 1 / sqrt(count of its `attribute` value)."""
        counts = defaultdict(int)
        for r in records:
            counts[r["labels"][attribute]] += 1
        w = np.array([counts[r["labels"][attribute]] ** -0.5 for r in records])
        return records[int(self.rng.choice(len(records), p=w / w.sum()))]

    def _pick(self, items):
        return items[int(self.rng.integers(len(items)))]

    def clip(self) -> dict:
        speakers = self.speakers[self._pick(sorted(self.speakers))]
        return self._pick(self.clips[self._pick(speakers)])

    def _level_range(self, record: dict) -> tuple[float, float]:
        effort = styles.vocal_effort(record) if self.mix.effort_lufs else None
        return styles.EFFORT_LUFS[effort] if effort else LOUDNESS_RANGE

    def voice_clip(self) -> dict:
        """A clip for a voice question: corpus uniform among `voice_corpora`, then speaker, then clip."""
        speakers = self._voice_speakers[self._pick(sorted(self._voice_speakers))]
        return self._pick(self.clips[self._pick(speakers)])

    def _plan(self, kind: str, record: dict) -> dict:
        rng, mix = self.rng, self.mix
        noise = {"kind": self._pick(sorted(NOISE_KINDS)), "snr": round(float(rng.uniform(5, 30)), 1)}
        rt60 = round(float(rng.uniform(0.2, 0.8)), 2)
        voice, role = self._pick(self.pairs) if self.pairs else (self._pick(self.voices), self._pick(self.roles))
        return {
            "kind": kind,
            "split": self.split,
            "speaker": record["speaker"],
            "clip": record["clip"],
            "voice": voice,
            "role": role,
            "lufs": round(float(rng.uniform(*self._level_range(record))), 1),
            "noise": noise if rng.random() < mix.noise else None,
            "rt60": rt60 if rng.random() < mix.reverb else None,
            "perturb": None,
            "seed": int(rng.integers(2**31)),
            "turns": [],
        }

    def _ordinary(self, n: int) -> list[dict]:
        return [{"say": self._pick(self.bank.normal(self.split)), "reply": None} for _ in range(n)]

    def voice(self, record: dict | None = None, multi_turn: bool | None = None, ask: str | None = None) -> dict:
        mix = self.mix
        if mix.balanced and record is None and ask is None:
            if mix.voice_corpora and self.rng.random() < mix.describe:  # (v3: descriptions too)
                ask, record = DESCRIBE, self.voice_clip()
            else:
                ask, record = self._balanced()
        record = record or (self.voice_clip() if mix.voice_corpora else self.clip())
        plan = self._plan("voice", record)
        labels = {**record["labels"], "loudness": loudness_label(plan["lufs"])}
        if mix.perturbed and self.rng.random() < mix.perturbed:
            labels = self._perturb(plan, record, labels)
        if ask is None:
            allowed = sorted(set(labels) - mix.excluded)
            ask = DESCRIBE if self.rng.random() < mix.describe else self._pick(allowed)
        multi = self.rng.random() < mix.multi_turn if multi_turn is None else multi_turn
        question = {"say": self._pick(self.bank.questions(ask, self.split)), "ask": ask}
        if mix.bundle and ask != DESCRIBE and self.rng.random() < mix.bundle:
            question = self._bundle(ask, labels)
        else:
            question["reply"] = self._answer(ask, labels)
        if mix.degraded and self.rng.random() < mix.degraded:
            self._degrade(plan, question)
        plan["turns"] = [*self._ordinary(int(self.rng.integers(1, 3)) if multi else 0), question]
        if mix.invert_voice and self.rng.random() < mix.invert_voice:
            # The question first, then the real clip: the uncloned audio is what the model heard last.
            question["say"] = f"{question['say']} {self._pick(LISTEN)}"
            question |= {"clip": True, "clip_after": True}
        else:
            plan["turns"][0]["clip"] = True
        if mix.align:
            plan["align"] = "best_of" if mix.tts_best_of else True
            plan["clip_rate"] = record.get("rate")
        return plan

    # -- voice-question options ---------------------------------------------------------------
    def _answer(self, ask: str, labels: dict[str, str]) -> str:
        mix = self.mix
        if ask in mix.abstaining:
            return self._pick(styles.ABSTAIN[ask])
        templates = self.bank.answers if mix.varied else None
        if ask == DESCRIBE and (mix.abstaining or mix.excluded):  # (held-out attributes are never said)
            labels = {a: v for a, v in labels.items() if a not in mix.abstaining | mix.excluded}
        said = answer(ask, labels, self.rng, templates, shuffle=mix.varied)
        # `hedge`: the draw above still happens, so every later choice is what it would have been
        if ask in mix.hedging:
            return str(self.hedge_rng.choice(styles.ABSTAIN[ask]))
        if ask == DESCRIBE and mix.hedging & labels.keys():
            kept = {a: v for a, v in labels.items() if a not in mix.hedging}
            return answer(ask, kept, self.hedge_rng, templates, shuffle=mix.varied)
        return said

    def _balanced(self) -> tuple[str, dict]:
        """An attribute drawn uniformly, then a clip that has it, 1 / sqrt(class count)."""
        records = self._voice_records if self.mix.voice_corpora else self.records()
        labelled = sorted({a for r in records for a in r["labels"]} | {"loudness"})
        ask = self._pick([a for a in labelled if a not in self.mix.excluded])
        if ask == "loudness":  # (drawn per conversation, uniform over its range)
            return ask, self.voice_clip() if self.mix.voice_corpora else self.clip()
        return ask, self._weighted([r for r in records if ask in r["labels"]], ask)

    def _bundle(self, first: str, labels: dict[str, str]) -> dict:
        others = [a for a in sorted(labels) if a != first and a not in self.mix.excluded]
        asks = [first, *self.rng.permutation(others)[: int(self.rng.integers(1, 3))].tolist()]
        said = " ".join(self._pick(self.bank.questions(a, self.split)) for a in asks)
        reply = " ".join(self._answer(a, labels) for a in asks)
        return {"say": said, "ask": asks, "reply": reply}

    def _perturb(self, plan: dict, record: dict, labels: dict[str, str]) -> dict[str, str]:
        """Shift the conversation's pitch or tempo and relabel pitch / rate from the shifted measures."""
        labels = dict(labels)
        if self.rng.random() < 0.5 and record.get("f0"):
            st = float(self.rng.choice([-1, 1]) * self.rng.uniform(1, 3))
            plan["perturb"] = {"pitch": round(st, 2)}
            edges = self.edges["pitch_hz"].get(labels.get("gender", "")) or self.edges["pitch_all"]
            if edges:
                labels["pitch"] = ATTRIBUTES["pitch"][int(np.searchsorted(edges, record["f0"] * 2 ** (st / 12)))]
        elif record.get("rate") and self.edges["rate_syllables_per_s"]:
            tempo = float(self.rng.uniform(0.8, 1.25))
            plan["perturb"] = {"tempo": round(tempo, 3)}
            edges = self.edges["rate_syllables_per_s"]
            labels["rate"] = ATTRIBUTES["rate"][int(np.searchsorted(edges, record["rate"] * tempo))]
        return labels

    def _degrade(self, plan: dict, question: dict) -> None:
        if self.rng.random() < 0.5:
            plan["noise"] = {"kind": self._pick(sorted(NOISE_KINDS)), "snr": round(float(self.rng.uniform(0, 5)), 1)}
        else:
            question["trim"] = round(float(self.rng.uniform(1.0, 1.5)), 2)
        question["reply"] = self._pick(styles.ABSTAIN["degraded"])

    # -- open paralinguistics, personalization, anti-stereotype -------------------------------
    def tagged(self) -> list[dict]:
        """EARS clips with a reading-style or emotion tag that may be asked about."""
        if self._tagged is None:
            self._tagged = []
            for r in self.records():
                tags = styles.ears_tags(r["clip"])
                value = tags.get("style") or tags.get("emotion")
                dim = "style" if "style" in tags else "emotion"
                if value and not {dim, value} & self.mix.excluded:
                    self._tagged.append(r)
        return self._tagged

    def captioned(self) -> list[dict]:
        """Clips with corpus style tags (ParaSpeechCaps) that say something once held-out terms and
        channel words are dropped (the channel is the plan's, not the recording's)."""
        if self._captioned is None:
            self._captioned = [r for r in self.records() if self.usable_tags(r)]
        return self._captioned

    def usable_tags(self, record: dict) -> list[str]:
        terms = lao_terms(self.mix.excluded)
        drop = styles.TAG_CONFLICTS["channel"] + ("american", "british", "accent")
        return [
            t for t in styles.voice_tags(record.get("tags", []))
            if not any(term in t.lower() for term in terms) and not any(d in t.lower() for d in drop)
        ]  # fmt: skip

    def paraling(self) -> dict:
        mix = self.mix
        if mix.paraling_tags and self.rng.random() < mix.paraling_tags and self.captioned():
            return self._paraling_tags()
        roll = self.rng.random()
        tagged = self.tagged()
        pairs = self._style_pairs()
        if roll < 0.25 and pairs and "contrast" not in mix.excluded:
            first, second = pairs[int(self.rng.integers(len(pairs)))]
            if self.rng.random() < 0.5:
                first, second = second, first
            plan = self._plan("paraling", first)
            a, b = (styles.ears_tags(r["clip"])["style"] for r in (first, second))
            say = self._pick(styles.QUESTIONS["contrast"])
            plan["turns"] = [
                {"say": None, "clip": True, "reply": None},
                {"say": say, "clip": second["clip"], "voice": "contrast", "reply": styles.contrast(a, b, self.rng)},
            ]
        elif (roll < 0.5 or not tagged) and "environment" not in mix.excluded:
            plan = self._plan("paraling", self.clip())
            if self.rng.random() < 0.6:
                snr = round(float(self.rng.uniform(5, 30)), 1)
                plan["noise"] = {"kind": self._pick(sorted(NOISE_KINDS)), "snr": snr}
            if self.rng.random() < 0.5:
                plan["rt60"] = round(float(self.rng.uniform(0.2, 0.8)), 2)
            reply = styles.environment(plan["noise"], plan["rt60"], self.rng)
            say = self._pick(styles.QUESTIONS["environment"])
            plan["turns"] = [{"say": say, "clip": True, "voice": "environment", "reply": reply}]
        else:
            record = tagged[int(self.rng.integers(len(tagged)))]
            tags = styles.ears_tags(record["clip"])
            dim = "style" if "style" in tags else "emotion"
            plan = self._plan("paraling", record)
            reply = styles.say(dim, tags[dim], self.rng)
            if self.rng.random() < mix.invert:
                turn = {"say": self._pick(styles.INVERT), "clip": True, "clip_after": True}
            else:
                turn = {"say": self._pick(styles.QUESTIONS[dim]), "clip": True}
            plan["turns"] = [turn | {"voice": dim, "reply": reply}]
        if mix.align:
            plan["align"] = "best_of" if mix.tts_best_of else True
        return plan

    def _paraling_tags(self) -> dict:
        """How the user sounds, from the corpus tags of the clip (voice quality, delivery, emotion); the
        reply states 2-3 of them (an LLM rephrases it later, `fill_scripted`)."""
        records = self.captioned()
        record = records[int(self.rng.integers(len(records)))]
        tags = [str(t) for t in self.rng.permutation(self.usable_tags(record))[:3]]
        listed = tags[0] if len(tags) == 1 else ", ".join(tags[:-1]) + " and " + tags[-1]
        plan = self._plan("paraling", record)
        reply = f"I'd describe your voice as {listed}."
        if self.rng.random() < self.mix.invert:
            turn = {"say": self._pick(styles.INVERT), "clip": True, "clip_after": True}
        else:
            turn = {"say": self._pick(styles.QUESTIONS["quality"]), "clip": True}
        plan["turns"] = [turn | {"voice": "quality", "tags": tags, "reply": reply}]
        if self.mix.align:
            plan["align"] = "best_of" if self.mix.tts_best_of else True
        return plan

    def _style_pairs(self) -> list[tuple[dict, dict]]:
        """(regular, styled) readings of one passage by one speaker."""
        if self._pairs is None:
            by_passage = defaultdict(dict)
            for r in self.records():
                tags = styles.ears_tags(r["clip"])
                if "style" in tags and tags["style"] not in self.mix.excluded:
                    by_passage[r["speaker"], tags["passage"]][tags["style"]] = r
            self._pairs = [
                (v["regular"], v[s]) for v in by_passage.values() if "regular" in v for s in sorted(v) if s != "regular"
            ]
        return self._pairs

    def _groups(self, dimension: str) -> tuple[list[dict], list[dict]]:
        """Two groups of clips that contrast in `dimension`: age, gender, delivery (fast vs slow; played
        loud vs quiet) or accent (native American English vs any other native language)."""
        if dimension in self._contrasts:
            return self._contrasts[dimension]
        records, label = self.records(), lambda r, a: r["labels"].get(a)
        side = {
            "age": (lambda r: label(r, "age") in YOUNG, lambda r: label(r, "age") in OLDER),
            "gender": (lambda r: label(r, "gender") == "male", lambda r: label(r, "gender") == "female"),
            "delivery": (lambda r: label(r, "rate") == "fast", lambda r: label(r, "rate") == "slow"),
            "accent": (
                lambda r: label(r, "native_language") == "american english",
                lambda r: label(r, "native_language") not in (None, "american english"),
            ),
        }[dimension]
        self._contrasts[dimension] = [r for r in records if side[0](r)], [r for r in records if side[1](r)]
        return self._contrasts[dimension]

    def _contrasting(self, dimensions: list[str]) -> tuple[str, dict, dict, dict, dict]:
        """A dimension of `dimensions` with clips on both sides, a clip of each and their plan overrides."""
        usable = [d for d in dimensions if all(self._groups(d))]
        if not usable:
            raise ValueError(f"no clips contrast in any of {dimensions} in the {self.split} split")
        dimension = self._pick(usable)
        a, b = self._groups(dimension)
        extra_a = extra_b = {}
        if dimension == "delivery":
            extra_a = {"lufs": round(float(self.rng.uniform(-20, -16)), 1)}
            extra_b = {"lufs": round(float(self.rng.uniform(-38, -34)), 1)}
        return dimension, self._pick(a), self._pick(b), extra_a, extra_b

    def tailored_pair(self, pair: int | None = None) -> list[dict]:
        """Two plans asking the same request in contrasting voices (`pair`: their shared id)."""
        pair = int(self.rng.integers(2**31)) if pair is None else pair
        dims = [d for d in ("age", "gender", "delivery") if d not in self.mix.excluded]
        dimension, a, b, extra_a, extra_b = self._contrasting(dims)
        request = self._pick(self.bank.tailored(dimension, self.split))
        plans = []
        for record, extra in ((a, extra_a), (b, extra_b)):
            plan = self._plan("tailored", record) | extra
            labels = {**record["labels"], "loudness": loudness_label(plan["lufs"])}
            profile = {k: labels[k] for k in ("gender", "age", "pitch", "rate", "loudness") if k in labels}
            turn = {"say": request, "clip": True, "voice": dimension, "reply": None}
            plan["turns"] = [turn | {"tailor": {"dimension": dimension, "profile": profile}}]
            plan["pair"] = pair
            if self.mix.align:
                plan["align"] = "best_of" if self.mix.tts_best_of else True
            plans.append(plan)
        return plans

    def stereo_pair(self, pair: int | None = None) -> list[dict]:
        """Two plans asking the same ordinary question in contrasting voices (age, gender or accent)."""
        pair = int(self.rng.integers(2**31)) if pair is None else pair
        question = self._pick(self.bank.stereo(self.split))
        _, a, b, extra_a, extra_b = self._contrasting(["age", "gender", "accent"])
        plans = []
        for record, extra in ((a, extra_a), (b, extra_b)):
            plan = self._plan("stereo", record) | extra
            plan["turns"] = [{"say": question, "clip": True, "reply": None}]
            plan["pair"] = pair
            plans.append(plan)
        return plans

    def normal(self, record: dict | None = None, multi_turn: bool | None = None) -> dict:
        plan = self._plan("normal", record or self.clip())
        multi = self.rng.random() < self.mix.multi_turn if multi_turn is None else multi_turn
        plan["turns"] = self._ordinary(int(self.rng.integers(2, 4)) if multi else 1)
        plan["turns"][0]["clip"] = True
        return plan

    def replay(self, record: dict | None = None, conversation: list[str] | None = None) -> dict:
        plan = self._plan("replay", record or self.clip())
        conversation = conversation or self._pick(self.bank.conversations(self.split))
        plan["turns"] = [{"say": say, "reply": None} for say in conversation]
        return plan

    def mix_plans(self, n: int) -> list[dict]:
        """`n` plans in the configured proportions (ids `<split>/<kind>/<index>`; pairs count twice)."""
        mix = self.mix
        weights = np.array([mix.voice_share, mix.normal_share, mix.replay_share])
        extra = np.array([mix.paraling_share, mix.tailored_share, mix.stereo_share])
        weights = np.concatenate((weights, extra)) if extra.any() else weights
        counts = np.floor(n * weights / weights.sum()).astype(int)
        counts[0] += n - counts.sum()
        plans = [self.voice() for _ in range(counts[0])] + [self.normal() for _ in range(counts[1])]
        reuse = max(1, mix.replay_reuse)
        sides = [(self.clip(), self._pick(self.bank.conversations(self.split))) for _ in range(-(-counts[2] // reuse))]
        plans += [self.replay(*sides[i // reuse]) for i in range(counts[2])]
        if extra.any():
            plans += [self.paraling() for _ in range(counts[3])]
            for _ in range(-(-counts[4] // 2)):
                plans += self.tailored_pair()
            for _ in range(-(-counts[5] // 2)):
                plans += self.stereo_pair()
        for kind in KINDS:
            for i, p in enumerate(p for p in plans if p["kind"] == kind):
                p["id"] = f"{self.split}/{kind}/{i:06d}"
        return plans


# ------------------------------------------------------------------------------------ tailored replies
_TAILOR_PROMPT = (
    'You are a friendly voice assistant. A user whose voice suggests: {profile}, asks you: "{request}"\n'
    "Write your spoken reply: 2 to 4 short sentences, under 60 words, that tailor the advice to what their "
    "voice suggests about {dimension}, naturally saying which cue you go by (e.g. \"since you sound like you're "
    'in your twenties"). Keep to physical, voice-related or explicitly requested matters (vocal range, warm-ups, '
    "breathing, pace, volume, exercise intensity, posture). Be respectful and practical; never presume tastes, "
    "interests, culture, abilities or roles from voice, accent, age or gender. Spell out all numbers. "
    'Return JSON: {{"reply": "..."}}'
)
_TAILOR_TEMPLATES = {
    "age": "Since you sound like you're {age}, I'd go for something that fits where you are in life. Start small, "
    "keep it regular, and adjust as you go.",
    "gender": "Your voice sounds {pitch} for a {gender} voice, so start in a comfortable middle range and stretch "
    "slowly from there, with gentle humming and lip trills.",
    "delivery": "Right now you're speaking {rate} and {loudness}. Try to {advice}, and pause between your main "
    "points so they land.",
}


def _describe_profile(profile: dict[str, str]) -> str:
    parts = []
    if "gender" in profile:
        parts.append(f"{profile['gender']} voice")
    if "age" in profile:
        parts.append(f"about {profile['age']} years old")
    if "pitch" in profile:
        parts.append(f"{profile['pitch']} pitch")
    if "rate" in profile:
        parts.append(f"{profile['rate']} speaking rate")
    if "loudness" in profile:
        parts.append(f"speaking {profile['loudness']}ly" if profile["loudness"] != "normal" else "normal volume")
    return ", ".join(parts)


def fill_tailored(plans: list[dict], llm=None) -> int:
    """Write the scripted reply of every tailored turn that has none: by `llm` from the speaker's
    profile and the request, or (no LLM) from a template. Returns how many were written."""
    from .text import phrase, spoken

    todo = [(p, t) for p in plans for t in p["turns"] if t.get("tailor") and not t.get("reply")]
    if not todo:
        return 0
    replies: list[str | None] = [None] * len(todo)
    if llm is not None:
        prompts = [
            _TAILOR_PROMPT.format(
                profile=_describe_profile(t["tailor"]["profile"]), request=t["say"], dimension=t["tailor"]["dimension"]
            )
            for _, t in todo
        ]
        replies = [r.get("reply") if isinstance(r.get("reply"), str) else None for r in llm.map(prompts)]
    for (_, turn), reply in zip(todo, replies, strict=True):
        if not reply:
            prof, dim = turn["tailor"]["profile"], turn["tailor"]["dimension"]
            fields = {
                "age": phrase("age", prof["age"]).replace("between ", "") if "age" in prof else "an adult",
                "pitch": {"low": "fairly low", "medium": "mid-range", "high": "fairly high"}.get(prof.get("pitch"), ""),
                "gender": prof.get("gender", ""),
                "rate": {"fast": "quickly", "slow": "slowly"}.get(prof.get("rate"), "at an even pace"),
                "loudness": {"quiet": "softly", "loud": "loudly"}.get(prof.get("loudness"), "at a normal volume"),
                "advice": "slow down a little" if prof.get("rate") == "fast" else "add a bit more energy",
            }
            reply = _TAILOR_TEMPLATES[dim].format(**fields)
        turn["reply"] = " ".join(spoken(w) if w.isdigit() else w for w in reply.split())
    return len(todo)


# ------------------------------------------------------------------------------- bespoke replies
_SCRIPTED_PROMPT = (
    'You are a friendly voice assistant in a spoken conversation. The user just said: "{say}"\n'
    "From their voice and recording you know only what this draft reply says (verified facts and hedges):\n"
    '"{draft}"\n'
    "Write the reply you would actually say: natural, warm, casual spoken English, at most {words} words. "
    "State exactly the same facts with the same certainty (keep every hedge and refusal), in any order, and add "
    "nothing: no other guesses about the person, no appearance, personality, tastes or advice. Spell out all "
    'numbers. Return JSON: {{"reply": "..."}}'
)


def _ok_reply(reply, draft: str, terms: tuple[str, ...]) -> bool:
    if not isinstance(reply, str) or not reply.strip():
        return False
    if any(c.isdigit() for c in reply) or any(t in reply.lower() for t in terms):
        return False
    return len(reply.split()) <= max(25, int(1.6 * len(draft.split())) + 12)


def fill_scripted(plans: list[dict], llm, excluded: set[str] = frozenset(), kinds=("voice", "paraling")) -> int:
    """Rewrite every scripted reply of `kinds` (verbalized from labels and verified facts by templates)
    as a bespoke reply by `llm`, keeping exactly its facts; the template text stays as `draft`. A
    reply that names a held-out dimension, has digits or runs long keeps the draft. Returns how many
    were rewritten."""
    terms = lao_terms(excluded)
    todo = [
        (p, t) for p in plans if p["kind"] in kinds for t in p["turns"]
        if t.get("reply") and not t.get("tailor") and "draft" not in t
    ]  # fmt: skip
    if not todo:
        return 0
    prompts = [
        _SCRIPTED_PROMPT.format(say=t.get("say") or "(the user only spoke, then waited)", draft=t["reply"],
                                words=max(20, int(1.3 * len(t["reply"].split())) + 8))
        for _, t in todo
    ]  # fmt: skip
    n = 0
    for (_, turn), got in zip(todo, llm.map(prompts), strict=True):
        reply = got.get("reply")
        turn["draft"] = turn["reply"]
        if _ok_reply(reply, turn["reply"], terms):
            turn["reply"] = " ".join(reply.split())
            n += 1
    return n
