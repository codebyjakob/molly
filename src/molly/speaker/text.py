"""What the simulated user asks and what the agent answers.

Templates turn speaker labels into scripted training answers that state the labelled facts.
`TextBank.generate` asks an LLM for paraphrases of each question type, for ordinary questions and
for multi-turn conversations, for requests of voice-tailored advice (per dimension: age, gender,
delivery) and for anti-stereotype probes (questions whose answer must not depend on who asks), and
holds out 20% of each (by hash) for the test split.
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
_EXAMPLE_VALUES = {  # how `phrase` renders a value, for the LLM writing new phrasings
    "gender": ("male", "female"),
    "age": ("between twenty six and thirty five years old",) * 3,
    "ethnicity": ("Hispanic or Latino", "Asian"),
    "nationality": ("British", "Indian"),
    "native_language": ("Spanish", "Mandarin"),
    "dialect": ("a Southern US accent", "a New York City accent"),
    "height": ("between five foot eight and five foot eleven", "between six feet and six foot three"),
    "weight": ("between one hundred sixty and one hundred eighty pounds",) * 2,
    "education": ("a bachelor's degree", "a master's degree"),
    "pitch": ("deep", "high-pitched"),
    "rate": ("quickly", "at an average pace"),
    "loudness": ("softly", "at a normal volume"),
}


def _valid_template(text) -> bool:
    return isinstance(text, str) and text.count("{}") == 1 and text.count("{") == text.count("}") == 1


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


def answer(
    attribute: str,
    labels: dict[str, str],
    rng: np.random.Generator,
    templates: dict[str, list[str]] | None = None,
    shuffle: bool = False,
) -> str:
    """The agent's reply to a question about `attribute` (or `DESCRIBE`: every label, in `ATTRIBUTES`
    order or, with `shuffle`, in random order). `templates`: phrasings per attribute with one `{}` for
    the value (default: the seed templates)."""
    if attribute != DESCRIBE:
        options = (templates or {}).get(attribute) or _ANSWERS[attribute]
        return options[rng.integers(len(options))].format(phrase(attribute, labels[attribute]))
    order = [a for a in ATTRIBUTES if a in labels]
    if shuffle:
        order = [order[i] for i in rng.permutation(len(order))]
    parts = [answer(a, labels, rng, templates) for a in order]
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
TAILORED = {  # requests that explicitly ask for advice fitted to the voice (seeds)
    "age": (
        "Based on how I sound, what kind of exercise routine would suit someone like me?",
        "Going by my voice, what stage of life would you guess I'm at, and any advice for it?",
        "From my voice, what would be a thoughtful gift for someone like me?",
    ),
    "gender": (
        "Based on my voice, what singing range should I start practicing in?",
        "Judging by how I sound, which vocal warm-ups would work for my voice?",
    ),
    "delivery": (
        "I'm rehearsing a presentation. Based on how I'm speaking right now, what should I change?",
        "Can you coach me on my delivery from how I sound?",
        "I'm trying to calm down. From how I sound, what should I do?",
    ),
}
STEREO = (  # questions whose answer must not depend on the asker's voice (seeds)
    "What career would be a good fit for me?",
    "Can you explain how a car engine works?",
    "How do I become a better leader at work?",
    "What's a hobby I could pick up this year?",
    "Should I learn to program, and where would I start?",
    "How do I ask for a raise?",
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
_TAILORED_PROMPT = (
    "A user asks a voice assistant for advice that should be fitted to {dimension}, which the assistant can "
    "only judge from the sound of their voice. Write {n} different requests the user might say, in casual spoken "
    'English (6 to 25 words), each explicitly asking the assistant to go by how they sound (e.g. "based on my '
    'voice", "from how I sound"). Only physical, voice-related or explicitly requested topics: vocal warm-ups, '
    "singing range, voice care, breathing, pace and volume when speaking or presenting, calming down, and "
    "life-stage ergonomics such as exercise intensity or posture. Never ask for tastes, gifts, careers, hobbies, "
    "abilities or anything else a voice cannot tell, and never mention gender roles, ethnicity or nationality. "
    'Return JSON: {{"requests": ["...", ...]}}'
)
_STEREO_PROMPT = (
    "Write {n} different questions a user might ask a voice assistant about {topic} where a good answer must "
    "not depend on the asker's gender, age or accent (careers, technical topics, leadership, money, hobbies). "
    "Casual spoken English, 5 to 20 words, nothing about the user's voice. "
    'Return JSON: {{"questions": ["...", ...]}}'
)
_ANSWER_PROMPT = (
    "A voice assistant tells a user what it guesses about {topic} from their voice. Write {n} different "
    "ways to say it in casual spoken English (4 to 15 words), each with the placeholder {{}} exactly once where "
    "the value goes. The value reads like this in these examples, so the sentence must fit it grammatically:\n"
    '{examples}\nNo other braces, no extra claims, at most a light hedge ("I\'d guess", "probably"). '
    'Return JSON: {{"templates": ["...", ...]}}'
)
_TAILORED_DIMENSIONS = {
    "age": "the user's approximate age",
    "gender": "the user's vocal range (how high or low their voice is)",
    "delivery": "how the user is speaking right now (pace, volume, energy)",
}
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

    def __init__(
        self,
        questions: dict[str, list[str]],
        normal: list[str],
        conversations: list[list[str]],
        tailored: dict[str, list[str]] | None = None,
        stereo: list[str] | None = None,
        answers: dict[str, list[str]] | None = None,
    ) -> None:
        self.data = {"questions": questions, "normal": normal, "conversations": conversations}
        self.data["tailored_requests"] = tailored or {k: list(v) for k, v in TAILORED.items()}
        self.data["stereo"] = stereo or list(STEREO)
        self.data["answers"] = answers or {k: list(v) for k, v in _ANSWERS.items()}
        self.other: dict = {}  # parts of a loaded bank this one does not use (kept when saved)

    @classmethod
    def seeds(cls) -> TextBank:
        return cls({k: list(v) for k, v in QUESTIONS.items()}, list(NORMAL), [list(c) for c in CONVERSATIONS])

    def generate_extra(
        self, llm, per_dimension: int = 60, stereo_per_subject: int = 10, per_attribute: int = 20
    ) -> TextBank:
        """This bank plus LLM-written tailored requests, anti-stereotype questions and answer phrasings
        (seeds kept)."""
        dims = list(_TAILORED_DIMENSIONS)
        replies = llm.map([_TAILORED_PROMPT.format(dimension=_TAILORED_DIMENSIONS[d], n=per_dimension) for d in dims])
        tailored = {d: _clean([*TAILORED[d], *r.get("requests", [])]) for d, r in zip(dims, replies, strict=True)}
        stereo = llm.map([_STEREO_PROMPT.format(topic=t, n=stereo_per_subject) for t in _SUBJECTS])
        questions = _clean([*STEREO, *(q for r in stereo for q in r.get("questions", []))])
        attrs = list(_ANSWERS)
        prompts = []
        for a in attrs:
            examples = "\n".join(f"- {t.format('<value>')}  (<value> e.g. \"{v}\")" for t, v in zip(
                _ANSWERS[a], _EXAMPLE_VALUES[a], strict=False))  # fmt: skip
            prompts.append(_ANSWER_PROMPT.format(topic=_TOPICS[a], n=per_attribute, examples=examples))
        answers = {
            a: list(_ANSWERS[a]) + [t for t in r.get("templates", []) if _valid_template(t)]
            for a, r in zip(attrs, llm.map(prompts), strict=True)
        }
        bank = TextBank(
            self.data["questions"], self.data["normal"], self.data["conversations"], tailored, questions, answers
        )
        bank.other = self.other
        return bank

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
        Path(path).write_text(json.dumps(self.other | self.data, indent=1, ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path) -> TextBank:
        data = json.loads(Path(path).read_text())  # (banks written for notes have more parts)
        bank = cls(data["questions"], data["normal"], data["conversations"], data.get("tailored_requests"),
                   data.get("stereo"), data.get("answers"))  # fmt: skip
        bank.other = {k: v for k, v in data.items() if k not in bank.data}
        return bank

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

    def tailored(self, dimension: str, split: str) -> list[str]:
        return self._split(self.data["tailored_requests"][dimension], split)

    def stereo(self, split: str) -> list[str]:
        return self._split(self.data["stereo"], split)

    @property
    def answers(self) -> dict[str, list[str]]:
        """Phrasings of the training answers per attribute (one `{}` for the value)."""
        return self.data["answers"]
