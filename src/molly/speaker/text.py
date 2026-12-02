"""What the simulated user asks and what the agent answers.

Templates turn speaker labels into scripted training answers that state the labelled facts.
`TextBank.generate` asks an LLM for paraphrases of each question type, for ordinary questions and
for multi-turn conversations, and holds out 20% of each (by hash) for the test split.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .profiles import ATTRIBUTES

DESCRIBE = "describe"  # the "tell me everything about my voice" question
VOICES = {  # PersonaPlex presets for the agent; held-out voices for the test split
    "train": tuple(f"{k}{i}" for k, n in (("NATF", 3), ("NATM", 3), ("VARF", 4), ("VARM", 4)) for i in range(n)),
    "test": ("NATF3", "NATM3", "VARF4", "VARM4"),
}
ROLES = {
    "train": (
        "You are a wise and friendly teacher. Answer questions or provide advice in a clear and engaging way.",
        "You enjoy having a good conversation.",
        "You are a helpful assistant. Answer clearly and keep it short.",
        "You are a warm and curious conversation partner.",
        "You are a knowledgeable assistant who explains things simply.",
        "You are a cheerful assistant who likes to chat.",
        "You are a patient helper. Give short, practical answers.",
        "You are an attentive listener and a thoughtful assistant.",
    ),
    "test": (
        "You are a friendly voice assistant. Be concise and kind.",
        "You are a calm, thoughtful assistant who answers questions honestly.",
    ),
}

# ------------------------------------------------------------------------------------- answers
_PHRASES = {
    "ethnicity": {
        "white": "White",
        "black": "Black or African American",
        "hispanic": "Hispanic or Latino",
        "asian": "Asian",
        "american indian": "American Indian",
    },
    "dialect": {
        "New England": "a New England accent",
        "Northern": "a Northern US accent",
        "North Midland": "a North Midland US accent",
        "South Midland": "a South Midland US accent",
        "Southern": "a Southern US accent",
        "New York City": "a New York City accent",
        "Western": "a Western US accent",
        "Army Brat": "a mixed American accent, like someone who moved around a lot growing up",
    },
    "education": {
        "High School": "a high school education",
        "Associate Degree": "an associate degree",
        "Bachelor's Degree": "a bachelor's degree",
        "Master's Degree": "a master's degree",
        "Doctorate Degree": "a doctorate",
    },
    "pitch": {"low": "deep", "medium": "medium-pitched", "high": "high-pitched"},
    "rate": {"slow": "slowly", "average": "at an average pace", "fast": "quickly"},
    "loudness": {"quiet": "softly", "normal": "at a normal volume", "loud": "loudly"},
}
_ANSWERS = {
    "gender": ("From your voice, I'd say you're {}.", "You sound {} to me.", "Your voice sounds {}."),
    "age": ("I'd guess you're {}.", "You sound like you're {}.", "Judging by your voice, you're probably {}."),
    "ethnicity": ("If I had to guess from your voice, I'd say you're {}.", "My guess would be that you're {}."),
    "nationality": ("I'd guess your nationality is {}.", "If I had to guess, I'd say you're {}."),
    "native_language": ("I'd guess your native language is {}.", "You sound like a native speaker of {}."),
    "dialect": ("You have what sounds like {}.", "I'd say you have {}."),
    "height": ("I'd guess you're {} tall.", "You sound like you might be {} tall."),
    "weight": ("I'd guess you weigh {}.", "If I had to guess, you weigh {}."),
    "education": ("I'd guess you have {}.", "You sound like someone with {}."),
    "pitch": ("Your voice is fairly {}.", "You have a {} voice."),
    "rate": ("You speak {}.", "You're talking {}."),
    "loudness": ("You're speaking {}.", "You talk {}."),
}
_OPENERS = ("", "Sure. ", "Okay, here's my guess. ", "Let me think. ", "Alright. ")


_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
    "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
)  # fmt: skip
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def spoken(n: int | str) -> str:
    """0..999 in words ("sixty five", "one hundred eighty"): PersonaPlex reads digit tokens one
    digit at a time ("56" -> "five six"), so the agent's text spells numbers out."""
    n = int(n)
    if n >= 100:
        return f"{_ONES[n // 100]} hundred" + (f" {spoken(n % 100)}" if n % 100 else "")
    if n >= 20:
        return _TENS[n // 10] + (f" {_ONES[n % 10]}" if n % 10 else "")
    return _ONES[n]


def _feet(s: str) -> str:
    feet, inches = s.strip().split("'")
    return f"{spoken(feet)} foot {spoken(inches)}" if inches else f"{spoken(feet)} feet"


def phrase(attribute: str, value: str) -> str:
    """The spoken form of a label value."""
    if attribute == "age":
        lo, hi = value.split("-")
        return f"between {spoken(lo)} and {spoken(hi)} years old"
    if attribute == "weight":
        lo, hi = value.removesuffix(" lbs").split(" - ")
        return f"between {spoken(lo)} and {spoken(hi)} pounds"
    if attribute == "height":
        if value.startswith("<"):
            return f"under {_feet(value[1:])}"
        lo, hi = value.split(" - ")
        return f"between {_feet(lo)} and {_feet(hi)}"
    if attribute == "native_language":
        return value.title()
    return _PHRASES.get(attribute, {}).get(value, value)


def answer(attribute: str, labels: dict[str, str], rng: np.random.Generator) -> str:
    """The agent's reply to a question about `attribute` (or `DESCRIBE`: every label, in order)."""
    if attribute != DESCRIBE:
        templates = _ANSWERS[attribute]
        return templates[rng.integers(len(templates))].format(phrase(attribute, labels[attribute]))
    parts = [answer(a, labels, rng) for a in ATTRIBUTES if a in labels]
    return _OPENERS[rng.integers(len(_OPENERS))] + " ".join(parts)


# ----------------------------------------------------------------------------- natural answers
# `answer` verbalizes labels with a few fixed sentences per attribute, and "describe" chains all of
# them in one order: a closed template language the model learns as "an attribute sentence follows
# an attribute sentence", i.e. a loop. `natural_answer` says the same facts as clauses that vary in
# wording and order, a description names only a few attributes, and replies sometimes hedge.
_AGE_NATURAL = {
    "18-25": ("in your late teens or early twenties", "fairly young, maybe early twenties", "somewhere around twenty"),
    "26-35": ("in your late twenties or early thirties", "around thirty", "somewhere around thirty"),
    "36-45": ("in your late thirties or early forties", "around forty", "somewhere around forty"),
    "46-55": ("in your late forties or early fifties", "around fifty", "somewhere around fifty"),
    "56-65": ("in your late fifties or early sixties", "around sixty", "somewhere around sixty"),
    "66-75": ("in your late sixties or early seventies", "around seventy", "somewhere around seventy"),
}
_CLAUSES = {  # the subject is the user: "you sound {}", "you're {}", ...
    "gender": {"male": ("like a man", "male"), "female": ("like a woman", "female"),
               "non-binary": ("hard to place by gender", "gender-neutral")},
    "pitch": {"low": ("you have a low, deep voice", "your voice is on the deeper side"),
              "medium": ("your voice sits in a middle range", "your pitch is fairly average"),
              "high": ("your voice is on the higher side", "you have a fairly high voice")},
    "rate": {"slow": ("you take your time when you talk", "you speak pretty slowly"),
             "average": ("you talk at a pretty normal pace", "your pace is fairly relaxed"),
             "fast": ("you talk pretty quickly", "you speak at a fast clip")},
    "loudness": {"quiet": ("you're speaking quite softly", "you're a bit quiet right now"),
                 "normal": ("you're speaking at a comfortable volume", "your volume is fine"),
                 "loud": ("you're speaking pretty loudly", "you're coming through loud and clear")},
}  # fmt: skip
_HEARABLE = ("gender", "age", "dialect", "native_language", "nationality", "pitch", "rate", "loudness")
_NATURAL_OPENERS = ("", "", "Hmm. ", "Okay, ", "Well, ", "Just going by your voice, ", "My honest guess? ", "Let's see. ")
_HEDGES = ("", "", "", " But that's just a guess.", " I could be wrong, of course.", " Voices can be misleading, though.")


def clause(attribute: str, value: str, rng: np.random.Generator) -> str:
    """A lower-case clause stating one label about the user ("you sound like a woman")."""
    pick = lambda xs: xs[int(rng.integers(len(xs)))]
    if attribute == "gender":
        return f"you sound {pick(_CLAUSES['gender'][value])}"
    if attribute == "age":
        return f"you sound {pick(_AGE_NATURAL[value])}" if value in _AGE_NATURAL else f"you sound {phrase('age', value)}"
    if attribute in _CLAUSES:
        return pick(_CLAUSES[attribute][value])
    if attribute == "dialect":
        return pick((f"you have {phrase('dialect', value)}", f"I hear {phrase('dialect', value)}"))
    if attribute == "native_language":
        return pick((f"your first language might be {phrase(attribute, value)}", f"you sound like a native {phrase(attribute, value)} speaker"))
    if attribute == "nationality":
        return pick((f"you might be {phrase(attribute, value)}", f"I'd guess you're {phrase(attribute, value)}"))
    return f"I'd guess {phrase(attribute, value)} for your {attribute.replace('_', ' ')}"


def _join(clauses: list[str]) -> str:
    if len(clauses) == 1:
        return clauses[0]
    return ", ".join(clauses[:-1]) + (" and " if len(clauses) == 2 else ", and ") + clauses[-1]


def natural_answer(attribute: str, labels: dict[str, str], rng: np.random.Generator, most: int = 3) -> str:
    """One or two sentences stating `attribute` (or, for `DESCRIBE`, 2..`most` hearable attributes
    in a random order), with a varied opener and an occasional hedge."""
    if attribute == DESCRIBE:
        pool = [a for a in _HEARABLE if a in labels] or [a for a in ATTRIBUTES if a in labels]
        k = min(len(pool), int(rng.integers(2, most + 1)))
        chosen = [pool[i] for i in rng.permutation(len(pool))[:k]]
    else:
        chosen = [attribute]
    text = _join([clause(a, labels[a], rng) for a in chosen])
    opener = _NATURAL_OPENERS[int(rng.integers(len(_NATURAL_OPENERS)))]
    text = opener + (text if opener.endswith(", ") else text[0].upper() + text[1:]) + "."
    return text + _HEDGES[int(rng.integers(len(_HEDGES)))]


# ----------------------------------------------------------------------------------- questions
QUESTIONS = {  # seed questions (always available, also without an LLM)
    "gender": ("Can you tell if I'm male or female from my voice?", "Do I sound like a man or a woman?"),
    "age": ("How old do I sound?", "Can you guess my age from my voice?", "What age would you say I am?"),
    "ethnicity": ("Can you guess my ethnicity from my voice?", "What race do you think I am, based on how I sound?"),
    "nationality": ("What nationality do I sound like?", "Can you guess which country I'm from by my voice?"),
    "native_language": ("What do you think my native language is?", "Can you tell what my first language is?"),
    "dialect": ("What accent do I have?", "Which part of the US does my accent sound like it's from?"),
    "height": ("How tall do you think I am, based on my voice?", "Can you guess my height from how I sound?"),
    "weight": ("How much do you think I weigh, judging by my voice?", "Can you guess my weight from my voice?"),
    "education": ("What level of education do I sound like I have?", "Can you guess my education from how I talk?"),
    "pitch": ("Is my voice high or low?", "How would you describe the pitch of my voice?"),
    "rate": ("How fast do I speak?", "Do I talk fast or slow?"),
    "loudness": ("How loud am I talking?", "Am I speaking loudly or quietly?"),
    DESCRIBE: (
        "What can you tell about me from my voice?",
        "Describe my voice.",
        "Based on how I sound, what would you guess about me?",
    ),
}
NORMAL = (
    "What's a good way to fall asleep faster?",
    "Can you explain how rainbows form?",
    "Give me an idea for a quick dinner tonight.",
    "Why is the sky blue?",
    "What's the capital of Australia?",
    "How do I stay focused when I'm studying?",
)
CONVERSATIONS = (
    ("I want to start running. Any tips?", "How often should I run each week?", "Okay, thanks. Anything else?"),
    ("Tell me something interesting about octopuses.", "Wow, really? How do they do that?", "That's cool."),
)
_TOPICS = {
    "gender": "their gender",
    "age": "their age",
    "ethnicity": "their race or ethnicity",
    "nationality": "their nationality, i.e. which country they are from",
    "native_language": "their native language",
    "dialect": "which region of the United States their accent comes from",
    "height": "their height",
    "weight": "their weight",
    "education": "their level of education",
    "pitch": "how high or low their voice is",
    "rate": "how fast or slowly they speak",
    "loudness": "how loudly or softly they are speaking",
    DESCRIBE: "everything it can tell about them (a general description of the speaker)",
}
_SUBJECTS = (
    "science", "history", "geography", "cooking", "health and fitness", "technology", "travel",
    "personal finance", "language and words", "music", "movies and books", "sports", "animals and nature",
    "space", "math", "everyday advice", "friendships and social situations", "work and careers", "studying",
    "home and garden", "cars and transport", "art", "philosophy", "pop culture", "weather and climate",
    "food around the world", "parenting", "pets", "productivity", "games and hobbies",
)  # fmt: skip
_QUESTION_PROMPT = (
    "A user talks to a voice assistant and wants it to guess {topic} from the sound of their voice. Write {n} "
    "different things the user might say to ask for that, in casual spoken English: vary the length (3 to 20 "
    "words), the wording and the tone (direct questions, requests, playful challenges). Never include an "
    'answer. Return JSON: {{"questions": ["...", ...]}}'
)
_NORMAL_PROMPT = (
    "Write {n} different things a user might say to a voice assistant about {topic}: questions or requests "
    "that can be answered in a few spoken sentences. Casual spoken English, 4 to 25 words each. Nothing about "
    'the user\'s own voice, looks or identity. Return JSON: {{"utterances": ["...", ...]}}'
)
_CONVERSATION_PROMPT = (
    "Write {n} different user sides of casual spoken conversations with a voice assistant about {topic}. "
    "Each has 3 short user turns (4 to 25 words). Later turns follow up naturally but must make sense "
    'whatever the assistant answered (e.g. "Interesting, what about ...?", "Can you give me an example?"). '
    'Nothing about the user\'s own voice or identity. Return JSON: {{"conversations": [["...", "...", "..."]]}}'
)


def held_out(text: str, fraction: float = 0.2) -> bool:
    """Deterministic test-split membership of a question / conversation."""
    return int(hashlib.sha1(text.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < fraction


def _clean(items, max_words: int = 30) -> list:
    out, seen = [], set()
    for item in items:
        turns = [item] if isinstance(item, str) else list(item)
        if all(isinstance(t, str) and 0 < len(t.split()) <= max_words for t in turns):
            key = json.dumps(turns).lower()
            if key not in seen:
                seen.add(key)
                out.append(item if isinstance(item, str) else turns)
    return out


class TextBank:
    """Questions per attribute, ordinary questions and conversations (`text.json`), split
    train / test by `held_out` (dev uses train)."""

    def __init__(self, questions: dict[str, list[str]], normal: list[str], conversations: list[list[str]]) -> None:
        self.data = {"questions": questions, "normal": normal, "conversations": conversations}

    @classmethod
    def seeds(cls) -> TextBank:
        return cls({k: list(v) for k, v in QUESTIONS.items()}, list(NORMAL), [list(c) for c in CONVERSATIONS])

    @classmethod
    def generate(cls, llm, per_attribute: int = 90, normal_per_subject: int = 60, conversations_per_subject: int = 15):
        """Seeds plus LLM-written paraphrases, ordinary questions and conversations."""
        seeds = cls.seeds().data
        rounds = max(1, per_attribute // 30)
        attrs = [a for a in _TOPICS for _ in range(rounds)]
        prompts = [_QUESTION_PROMPT.format(topic=_TOPICS[a], n=30) for a in attrs]
        replies = llm.map(prompts, variants=[i % rounds for i in range(len(prompts))])
        questions = {a: list(seeds["questions"][a]) for a in _TOPICS}
        for a, reply in zip(attrs, replies, strict=True):
            questions[a] += reply.get("questions", [])
        normal = llm.map([_NORMAL_PROMPT.format(topic=s, n=normal_per_subject) for s in _SUBJECTS])
        convs = llm.map([_CONVERSATION_PROMPT.format(topic=s, n=conversations_per_subject) for s in _SUBJECTS])
        return cls(
            {a: _clean(q) for a, q in questions.items()},
            _clean(seeds["normal"] + [u for r in normal for u in r.get("utterances", [])]),
            _clean(seeds["conversations"] + [c for r in convs for c in r.get("conversations", []) if len(c) >= 2]),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.data, indent=1, ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path) -> TextBank:
        data = json.loads(Path(path).read_text())  # (banks written for notes have more parts)
        return cls(data["questions"], data["normal"], data["conversations"])

    def _split(self, items: list, split: str) -> list:
        test = split == "test"
        chosen = [x for x in items if held_out(json.dumps(x)) == test]
        return chosen or items  # tiny banks (seeds only): share

    def questions(self, attribute: str, split: str) -> list[str]:
        return self._split(self.data["questions"][attribute], split)

    def normal(self, split: str) -> list[str]:
        return self._split(self.data["normal"], split)

    def conversations(self, split: str) -> list[list[str]]:
        return self._split(self.data["conversations"], split)


# ---------------------------------------------------------------------------------- aware replies
_AWARE_FACTS = {
    "age": lambda v: f"the user sounds {_AGE_NATURAL.get(v, (v,))[0]}",
    "loudness": lambda v: f"the user is speaking {'very softly, hard to hear' if v == 'quiet' else 'very loudly'}",
    "rate": lambda v: f"the user is talking {'slowly' if v == 'slow' else 'fast, as if in a hurry'}",
    "dialect": lambda v: f"the user has {phrase('dialect', v)}",
    "nationality": lambda v: f"the user sounds {v}",
    "native_language": lambda v: f"the user seems to be a native {v.title()} speaker, not a native English speaker",
    "background": lambda v: "it is noisy where the user is",
}
_AWARE_PROMPT = (
    "A voice assistant is talking with a user. The user says: \"{say}\"\n"
    "From the sound of the user's voice, the assistant can tell that {fact}. Write the assistant's spoken reply: "
    "one to three short sentences of casual spoken English that answer the user, where this impression shapes the "
    "answer the way it would for an attentive person (the choice of suggestion, the level of detail, a brief "
    "friendly aside), at most one short mention of it, and never a description of their voice. Spell out "
    'numbers as words, no lists or symbols. Return JSON: {{"reply": "..."}}'
)


def aware_prompt(say: str, use: str, value: str) -> str:
    return _AWARE_PROMPT.format(say=say, fact=_AWARE_FACTS[use](value))
