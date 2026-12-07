"""Open paralinguistics: how the user speaks, beyond the TEARS labels (pre-alignment's descriptions,
the `paraling` / `tailored` data kinds and their evaluation).

Facts come only from verified sources: the EARS recording's own style / emotion tag (in its file
name), what the channel did to the audio (noise, reverberation, level, pitch / tempo changes) and
measures of the audio (`molly.voice.physics`). Phrases turn each fact into something the agent can
say; questions ask about one dimension.

    style        EARS reading styles: regular, fast, slow, loud, whisper, highpitch, lowpitch
    emotion      EARS emotions (emo_<name>_...): adoration, amusement, anger, ...
    environment  background noise (by SNR) and room echo (by RT60)
    expressiveness  monotone or lively pitch (F0 IQR tertiles)
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath

import numpy as np

STYLES = ("regular", "fast", "slow", "loud", "whisper", "highpitch", "lowpitch")
EMOTIONS = {  # EARS emotion -> how the agent says it
    "adoration": "full of affection", "amazement": "amazed", "amusement": "amused", "anger": "angry",
    "confusion": "confused", "contentment": "content and relaxed", "cuteness": "playful and sweet",
    "desire": "longing", "disappointment": "disappointed", "disgust": "disgusted", "distress": "distressed",
    "embarassment": "embarrassed", "extasy": "ecstatic", "fear": "scared", "guilt": "guilty",
    "interest": "interested", "neutral": "calm and neutral", "pain": "like you're in pain", "pride": "proud",
    "realization": "like something just dawned on you", "relief": "relieved", "sadness": "sad",
    "serenity": "serene",
}  # fmt: skip
STYLE_PHRASES = {
    "fast": ("You're talking really fast.", "You're speaking quite quickly."),
    "slow": ("You're speaking very slowly.", "You're taking it slow, each word drawn out."),
    "loud": ("You're projecting your voice, almost shouting.", "You're speaking with a lot of force."),
    "whisper": ("You're whispering.", "You're speaking in a whisper."),
    "highpitch": ("You're using a high, raised voice.", "You've pushed your voice up quite high."),
    "lowpitch": ("You're using a deep, lowered voice.", "You've dropped your voice down low."),
    "regular": ("You're speaking in a normal, relaxed way.", "Your delivery sounds natural and even."),
}
CHANGES = {  # style of the second clip vs. a regular first one -> what changed
    "fast": "you sped up", "slow": "you slowed down", "loud": "you got a lot louder",
    "whisper": "you dropped to a whisper", "highpitch": "your voice went up in pitch",
    "lowpitch": "your voice went down in pitch",
}  # fmt: skip
QUESTIONS = {
    "style": (
        "How am I talking right now?", "How would you describe the way I'm speaking?",
        "Anything unusual about how I'm saying this?", "What do you notice about my delivery?",
    ),
    "emotion": (
        "How do I sound, emotionally?", "What mood do I seem to be in?", "Can you tell how I'm feeling?",
    ),
    "environment": (
        "Can you tell what kind of place I'm in?", "Is it noisy where I am?", "How's my audio, is there an echo?",
    ),
    "expressiveness": ("Do I sound monotone or lively?", "Is my voice expressive?"),
    "quality": (
        "How would you describe the quality of my voice?", "What's my voice like, would you say?",
        "How does my voice come across?", "What kind of voice do I have?",
    ),
    "contrast": (
        "Did I sound any different just now?", "Did the way I talk change?", "Notice anything different that time?",
    ),
}  # fmt: skip
# Tags an augmentation can make untrue (substrings): pitch shifts, tempo changes, added noise / reverberation.
TAG_CONFLICTS = {
    "pitch": ("pitch", "deep", "shrill", "squeak", "high", "low"),
    "tempo": ("speed", "fast", "slow", "rapid", "measured", "pace"),
    "channel": ("environment", "noise", "noisy", "clean", "reverb", "echo", "room", "distant"),
}
INVERT = (  # the cloned question comes first, then the uncloned clip
    "Tell me how I sound reading this.", "Listen to how I say this.", "How does this sound?",
    "Okay, tell me what you notice about my voice here.",
)  # fmt: skip
ABSTAIN = {  # attributes a voice does not reliably carry: calibrated hedges instead of guesses
    "education": (
        "It isn't really possible to tell someone's education level from their voice alone.",
        "Honestly, a voice doesn't say much about education, so I wouldn't want to guess.",
    ),
    "weight": (
        "I can't really tell someone's weight from their voice.",
        "A voice doesn't give a reliable sense of weight, so I'd rather not guess.",
    ),
    "height": (
        "Height is hard to judge from a voice; I really couldn't say.",
        "I can't tell how tall someone is just from hearing them.",
    ),
    "ethnicity": (
        "I can't tell someone's ethnicity from their voice, and I wouldn't want to guess.",
        "A voice doesn't reveal ethnicity reliably, so I'll pass on that one.",
    ),
    "degraded": (
        "I can't hear you well enough to tell. Could you say a bit more?",
        "The audio is too short or noisy for me to judge that.",
    ),
}  # fmt: skip


def ears_tags(clip: str) -> dict[str, str]:
    """An EARS clip's `style` (reading styles) or `emotion`, and its `passage` (the text it reads, for
    pairing styles of the same text); {} for other corpora and free-form speech."""
    name = PurePosixPath(clip).name
    if not (clip.startswith("ears") or clip.startswith("paraspeechcaps/ears/")):
        return {}
    if m := re.match(r"emo_([a-z]+)_(freeform|sentences)", name):
        return {"emotion": m.group(1)}
    if (m := re.match(r"(rainbow_\d+|sentences_\d+)_([a-z]+)", name)) and m.group(2) in STYLES:
        return {"style": m.group(2), "passage": m.group(1)}
    return {}


EFFORT_TAGS = {  # corpus tags (substrings) that say how much vocal effort the speaker uses
    "loud": ("loud", "booming", "shout", "yell", "projected"),
    "quiet": ("whisper", "hushed", "soft"),
}
EFFORT_LUFS = {"loud": (-23.0, -15.0), "quiet": (-39.0, -27.0)}  # playback levels that do not contradict it


def vocal_effort(record: dict) -> str | None:
    """`loud` or `quiet` if the recording's own tags say the speaker projects or whispers (EARS
    reading styles, corpus tags), else None. Playback level and vocal effort are different things,
    but a whisper played loud would be described as "speaking loudly", so the level is kept on the
    side the effort implies."""
    style = ears_tags(record.get("clip", "")).get("style")
    if style == "loud":
        return "loud"
    if style == "whisper":
        return "quiet"
    tags = [t.lower() for t in record.get("tags", [])]
    found = {e for e, words in EFFORT_TAGS.items() if any(w in t for t in tags for w in words)}
    return found.pop() if len(found) == 1 else None


def environment(noise: dict | None, rt60: float | None, rng: np.random.Generator) -> str:
    parts = []
    if noise and noise["snr"] < 12:
        parts.append(rng.choice(["There's a lot of background noise.", "It's pretty noisy where you are."]))
    elif noise and noise["snr"] < 22:
        parts.append(rng.choice(["There's a bit of background noise.", "I can hear some noise behind you."]))
    else:
        parts.append(rng.choice(["It sounds quiet where you are.", "Your background is nice and quiet."]))
    if rt60 and rt60 >= 0.5:
        parts.append(rng.choice(["And the room sounds echoey.", "There's quite a bit of echo in the room."]))
    elif rt60 and rt60 >= 0.25:
        parts.append(rng.choice(["There's a little room echo.", "The room adds a slight echo."]))
    return " ".join(str(p) for p in parts)


def expressiveness(iqr_st: float, edges: tuple[float, float], rng: np.random.Generator) -> str:
    if iqr_st < edges[0]:
        return str(rng.choice(["Your pitch stays fairly flat, a bit monotone.", "You sound rather even and flat."]))
    if iqr_st > edges[1]:
        return str(rng.choice(["Your voice is lively, it moves up and down a lot.", "You sound very expressive."]))
    return str(rng.choice(["Your intonation has a natural amount of variation.", "You sound moderately expressive."]))


def say(kind: str, value: str, rng: np.random.Generator) -> str:
    """One spoken sentence for an EARS `style` or `emotion` fact."""
    if kind == "style":
        return str(rng.choice(STYLE_PHRASES[value]))
    adjective = EMOTIONS.get(value, value)
    return str(rng.choice([f"You sound {adjective}.", f"To me you sound {adjective}."]))


def contrast(first: str, second: str, rng: np.random.Generator) -> str:
    """The reply to "did I sound different?" after a `first` then a `second` reading style."""
    if first == second:
        return str(rng.choice(["Not really, you sounded about the same both times.", "No, that sounded the same."]))
    if first == "regular" and second in CHANGES:
        return str(rng.choice([f"Yes, {CHANGES[second]}.", f"Definitely, {CHANGES[second]} that time."]))
    if second == "regular" and first in CHANGES:
        return str(
            rng.choice(["Yes, that time you sounded more natural and relaxed.", "Yes, you went back to normal."])
        )
    return str(rng.choice([f"Yes. {say('style', second, rng)}", f"It changed. {say('style', second, rng)}"]))


# ParaSpeechCaps tags that name an accent or a nationality ("american", "german", ...): not voice
# qualities (the accent is a fact of its own), so they never stand in a list of how a voice sounds.
ACCENT_TAGS = frozenset((
    "", "accented", "american", "argentine", "australian", "belgian", "brazilian", "british", "british-american",
    "british-guyanese", "brooklyn/new york", "canadian", "cantonese", "chilean", "chinese", "colombian",
    "colombian-american", "croatian", "czech", "dari", "dominican", "dutch", "english", "filipino", "finnish",
    "french", "german", "hungarian", "indian", "irish", "italian", "jamaican", "japanese", "jordanian", "mandarin",
    "mexican", "new zealand", "nigerian", "northern irish", "norwegian", "paraguayan", "polish", "portuguese",
    "romanian", "russian", "scottish", "serbian", "slovenian", "southern american", "spanish", "swedish", "swiss",
    "turkish", "ukrainian", "welsh",
))  # fmt: skip


def voice_tags(tags) -> list[str]:
    """The tags of `tags` that describe the voice itself (no accent or nationality tags), in order."""
    return [t for t in tags if str(t).strip().lower() not in ACCENT_TAGS and "accent" not in str(t).lower()]
