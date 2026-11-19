"""What the simulated user asks, what the agent is told about them and what it answers.

A question about one labelled attribute is answered with a template, never by an LLM, so the
answer states exactly the labelled fact (and the evaluation can parse it back). Questions vary a
lot more: `TextBank.generate` asks an LLM for paraphrases of each question type, for ordinary
questions and for multi-turn conversations, and holds out 20% of each (by hash) for the test split.

`caption` words a voice profile as the note the agent is given (`molly.notes`). Everything else
the agent may say about a voice or because of it is written from that note alone, by an LLM
(`write_replies`): answers to open questions about the voice ("do I sound tired?"), and answers
to ordinary requests that fit who is asking.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .profiles import ATTRIBUTES, STATE, joined

DESCRIBE = "describe"  # the "tell me everything about my voice" question
OPEN = "open"  # any other question about the user's own voice, answered from the note in free words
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
_UNKNOWN = (  # the agent's note does not say: it does not guess
    "I can't really tell {} from your voice.",
    "Honestly, I can't hear {} in your voice.",
    "I'm not sure about {}. Your voice doesn't give that away.",
)
_YOUR = {
    "gender": "your gender",
    "age": "your age",
    "ethnicity": "your ethnicity",
    "nationality": "your nationality",
    "native_language": "your native language",
    "dialect": "where your accent is from",
    "height": "your height",
    "weight": "your weight",
    "education": "your education",
    "pitch": "the pitch of your voice",
    "rate": "how fast you speak",
    "loudness": "how loud you are",
}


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


# --------------------------------------------------------------------------------------- notes
_NOTED = {  # how a note words each attribute, most telling first; None: only worth a word if unusual
    "gender": "sounds {}",
    "age": "{}",
    "pitch": "a {} voice",
    "rate": "speaks {}",
    "loudness": "talks {}",
    "mood": "mood: {}",
    "manner": {"whispering": "is whispering"},
    "dialect": "{}",
    "nationality": "nationality: {}",
    "native_language": "native language: {}",
    "background": {"noisy": "a noisy background", "quiet": "a quiet background"},
    "room": {"echoey": "an echoey room"},
    "ethnicity": "{}",
    "height": "{} tall",
    "weight": "weighs {}",
    "education": "{}",
}
_SHORT = {"Army Brat": "a mixed American accent"}  # the answers' wordier phrases, shortened for a note


def caption(profile: dict[str, str], max_words: int = 75) -> str:
    """A voice profile as the note the agent is given: "The user's voice: sounds male, between
    twenty six and thirty five years old, a deep voice, speaks quickly, ...". Numbers are in
    words, as the agent will say them. A profile too long for `max_words` loses its last fields."""
    parts = []
    for attribute, wording in _NOTED.items():
        value = profile.get(attribute)
        if value is None:
            continue
        if isinstance(wording, dict):
            parts += [wording[value]] if value in wording else []
        else:
            parts.append(wording.format(_SHORT.get(value) or phrase(attribute, value)))
    while parts and len(" ".join(parts).split()) > max_words:
        parts.pop()
    return "The user's voice: " + ", ".join(parts) + "." if parts else "The user's voice: nothing is known yet."


def note(profile: dict[str, str], tokenizer, limit: int) -> tuple[str, list[int]]:
    """A profile's note for the agent (`caption`, in system tags) and its text token ids. A note
    of more than `limit` tokens loses the profile's least telling fields until it fits."""
    from ..prompts import wrap_system_tags

    words = 75
    while True:
        text = caption(profile, words)
        tokens = tokenizer.encode(wrap_system_tags(text))
        if len(tokens) <= limit or words <= 5:
            return text, tokens
        words -= 5


def random_profile(vocabulary: dict[str, list[str]], rng: np.random.Generator, include: tuple[str, ...] = ()) -> dict:
    """A profile no voice was heard for: every attribute of `include`, each other one with
    probability 1/2, values drawn uniformly; a scale with joined classes gives one of those half
    the time (a listener in two minds). For counterfactual conversations, in which the agent must
    go by its note whatever the user sounds like."""
    known = {**vocabulary, **{a: list(v) for a, v in STATE.items()}}
    profile = {}
    for a, values in known.items():
        if values and (a in include or rng.random() < 0.5):
            wide = sorted(joined(a)) if a in ATTRIBUTES else []
            values = wide if wide and rng.random() < 0.5 else values
            profile[a] = values[int(rng.integers(len(values)))]
    return profile


def answer(attribute: str, labels: dict[str, str], rng: np.random.Generator) -> str:
    """The agent's reply to a question about `attribute` (or `DESCRIBE`: every label, in order).
    An attribute without a label is one the agent cannot tell."""
    if attribute != DESCRIBE and attribute not in labels:
        return _UNKNOWN[rng.integers(len(_UNKNOWN))].format(_YOUR[attribute])
    if attribute != DESCRIBE:
        templates = _ANSWERS[attribute]
        return templates[rng.integers(len(templates))].format(phrase(attribute, labels[attribute]))
    parts = [answer(a, labels, rng) for a in ATTRIBUTES if a in labels]
    return _OPENERS[rng.integers(len(_OPENERS))] + " ".join(parts)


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
OPEN_QUESTIONS = (
    "Do I sound tired to you?",
    "How do I come across when I talk?",
    "Would my voice work on the radio?",
    "Can you tell what kind of mood I'm in?",
    "Do I sound confident?",
    "Can you hear where I am right now?",
)
TAILORED = (
    "Can you suggest a workout I could start this week?",
    "What should I watch tonight?",
    "I can't sleep, any advice?",
    "Recommend me some music for the evening.",
    "How should I prepare for a job interview?",
    "What's a nice way to treat myself this weekend?",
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
_OPEN_PROMPT = (
    "A user talks to a voice assistant and asks it something about how their own voice sounds, right now or in "
    "general: for example whether they sound tired, confident, nervous, friendly, upset, bored or sick, what "
    "their voice is like, whether it would suit radio, singing or public speaking, how they come across on a "
    "call, whether the assistant can hear where they are or how good their microphone is. Write {n} different "
    "such questions in casual spoken English (4 to 20 words), varied in topic and tone. Not a plain request for "
    'their age, gender, height or accent. Return JSON: {{"questions": ["...", ...]}}'
)
_TAILORED_PROMPT = (
    "Write {n} different things a user might say to a voice assistant about {topic}, for which a good answer "
    "depends on who is asking: on their age, their mood, how they speak, where they are from or where they are "
    "right now. Requests for advice, recommendations or explanations in casual spoken English, 5 to 25 words "
    'each. Nothing about the user\'s own voice, looks or identity. Return JSON: {{"utterances": ["...", ...]}}'
)
_REPLY_PROMPT = (
    "Write what a friendly voice assistant says next in each case below. In every case it has heard the user "
    "and holds a note about their voice, and the user has just said something.\n"
    "Rules:\n"
    "- The note is all the assistant knows about the user. Never state anything else about them or their voice.\n"
    "- If the user asks about their own voice, answer from the note in plain words. If the note does not cover "
    "what they ask, say honestly that you cannot tell that from their voice, and offer the closest thing the "
    "note does say.\n"
    "- If the user asks about anything else, give a good, direct answer that suits this user: their age group, "
    "mood, pace, way of speaking, accent or surroundings may change what is useful to say and how. Do not "
    "recite the note, and do not bring up their gender, ethnicity, height, weight or education.\n"
    "- One to three short sentences, at most 45 words, natural spoken English. No lists, no digits (write "
    "numbers as words), no emojis, no stage directions.\n\n"
    "{cases}\n\n"
    'Return JSON: {{"replies": ["...", ...]}} with one reply per case, in order.'
)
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
    """Questions per attribute, open questions about the voice, ordinary questions, ordinary
    requests whose best answer depends on who asks (`tailored`) and conversations (`text.json`),
    split train / test by `held_out` (dev uses train)."""

    def __init__(
        self,
        questions: dict[str, list[str]],
        normal: list[str],
        conversations: list[list[str]],
        open: list[str] | None = None,  # noqa: A002 - the bank's own word for these questions
        tailored: list[str] | None = None,
    ) -> None:
        self.data = {"questions": questions, "normal": normal, "conversations": conversations}
        self.data |= {"open": open or list(OPEN_QUESTIONS), "tailored": tailored or list(TAILORED)}

    @classmethod
    def seeds(cls) -> TextBank:
        return cls({k: list(v) for k, v in QUESTIONS.items()}, list(NORMAL), [list(c) for c in CONVERSATIONS])

    def extend(self, llm, open_questions: int = 150, tailored_per_subject: int = 10) -> bool:
        """Have an LLM write the open questions and the tailored requests of a bank that has
        only their seeds (one made before they existed). True if the bank changed."""
        if len(self.data["open"]) > len(OPEN_QUESTIONS) and len(self.data["tailored"]) > len(TAILORED):
            return False
        rounds = max(1, open_questions // 30)
        opened = llm.map([_OPEN_PROMPT.format(n=30)] * rounds, variants=list(range(rounds)))
        tailored = llm.map([_TAILORED_PROMPT.format(topic=s, n=tailored_per_subject) for s in _SUBJECTS])
        self.data["open"] = _clean([*OPEN_QUESTIONS, *(q for r in opened for q in r.get("questions", []))])
        self.data["tailored"] = _clean([*TAILORED, *(u for r in tailored for u in r.get("utterances", []))])
        return True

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
        bank = cls(
            {a: _clean(q) for a, q in questions.items()},
            _clean(seeds["normal"] + [u for r in normal for u in r.get("utterances", [])]),
            _clean(seeds["conversations"] + [c for r in convs for c in r.get("conversations", []) if len(c) >= 2]),
        )
        bank.extend(llm)
        return bank

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.data, indent=1, ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path) -> TextBank:
        return cls(**json.loads(Path(path).read_text()))

    def _split(self, items: list, split: str) -> list:
        test = split == "test"
        chosen = [x for x in items if held_out(json.dumps(x)) == test]
        return chosen or items  # tiny banks (seeds only): share

    def questions(self, attribute: str, split: str) -> list[str]:
        return self._split(self.data["questions"][attribute], split)

    def normal(self, split: str) -> list[str]:
        return self._split(self.data["normal"], split)

    def open(self, split: str) -> list[str]:
        return self._split(self.data["open"], split)

    def tailored(self, split: str) -> list[str]:
        return self._split(self.data["tailored"], split)

    def conversations(self, split: str) -> list[list[str]]:
        return self._split(self.data["conversations"], split)


# ------------------------------------------------------------------------------ written replies
def write_replies(llm, cases: list[tuple[str, str]], batch: int = 8) -> list[str | None]:
    """What the agent says in each `(note, what the user said)` case, written by an LLM from the
    note alone (`_REPLY_PROMPT`). None where it gave no usable reply: empty, too long for a
    spoken answer, or with digits (the agent reads those one by one)."""
    groups = [cases[i : i + batch] for i in range(0, len(cases), batch)]
    prompts = [
        _REPLY_PROMPT.format(cases="\n".join(f"Case {i + 1}. Note: {n} User: {said}" for i, (n, said) in enumerate(g)))
        for g in groups
    ]
    replies: list[str | None] = []
    for group, answer_ in zip(groups, llm.map(prompts), strict=True):
        given = answer_.get("replies", [])
        given = given if isinstance(given, list) and len(given) == len(group) else [None] * len(group)
        for reply in given:
            ok = isinstance(reply, str) and 0 < len(reply.split()) <= 60 and not any(c.isdigit() for c in reply)
            replies.append(" ".join(reply.split()) if ok else None)
    return replies
