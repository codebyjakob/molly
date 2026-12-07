"""Voice-V4 training data and the VoicePersonalize-V4 evaluation benchmark.

Upgrades the speaker-aware voice-to-voice pipeline from narrow TEARS attribute labelling to a
generally useful, speaker-aware voice assistant:

1. Clean, balanced acoustic & paralinguistic QA (`voice`, `paraling`):
   - Standard conversational order (user speaks first, asks last; only 10% inverted).
   - 90% hearable traits with balanced coverage across gender, pitch, rate, loudness, age,
     native_language, dialect, nationality + multi-trait descriptions + hearable-only bundles.
   - Clean, strictly scoped abstention (~10% of `voice`): ONLY genuinely unhearable traits
     (education, weight, height, ethnicity) and truly degraded audio (SNR 0-3 dB or < 1.2 s),
     never mixed into hearable bundles (eliminating refusal spillover).
   - Balanced paralinguistics across all 23 EARS emotions, 7 reading styles, room noise/reverb,
     ParaSpeechCaps voice-quality tags, and 2-turn delivery shifts (`expressiveness` held out).

2. Rich real-world voice-grounded personalization (`personalize`, 6 domains, matched pairs):
   - `affective_implicit`   real EARS emotional speech + everyday requests (user NEVER mentions voice/mood)
   - `affective_explicit`   direct emotional check-in + tailored reset / coping guidance
   - `coaching`             real-time speaking / presentation / interview delivery feedback
   - `environment_mic`      call / interview / recording mic, noise, echo, and volume check
   - `situational_implicit` whispering -> discreet brief reply; noisy room -> crisp concise reply;
                            non-native/hesitant learner -> clear jargon-free explanation
   - `vocal_care`           concrete vocal warmups, singing register, mic EQ, and voice care

3. VoicePersonalize-V4 ACL evaluation suite (`plan_v4_eval`, `play_v4_eval`, `score_v4_eval`):
   - Strictly held-out test speakers across all 8 corpora (zero overlap with train/dev).
   - All 6 personalization domains + `abstention` (hearable vs unhearable calibration) +
     `personalize_swap` (causal counterfactual proof: swap ONLY speaker embedding `z` to the
     contrasting partner while keeping user words & Mimi audio fixed!).
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from . import styles
from .channel import LOUDNESS_RANGE, NOISE_KINDS, colored_noise, convolve, loudness_label, room_response, set_loudness
from .evaluate import TIMING, _read, cluster_bootstrap, paired_bootstrap, play
from .plan import (
    OLDER,
    VOICE_ROLE_PAIRS,
    YOUNG,
    MixConfig,
    Planner,
    blocklist_hits,
    fill_scripted,
    lao_terms,
)
from .profiles import ATTRIBUTES, load_profiles, measure_edges
from .text import DESCRIBE, ROLES, VOICES, TextBank, answer, spoken

# ------------------------------------------------------------------------------------ emotion groups
HEARABLE_ATTRS = ("gender", "pitch", "rate", "loudness", "age", "native_language", "dialect", "nationality")
UNHEARABLE_ATTRS = ("education", "weight", "height", "ethnicity")
VOICE_CORPORA_V4 = ("ears", "timit", "voxceleb2", "vctk", "l2arctic", "commonvoice")

EMOTION_BUCKETS = {
    "stressed": ("anger", "distress", "fear", "pain", "confusion", "embarassment", "guilt"),
    "down": ("sadness", "disappointment"),
    "upbeat": ("amusement", "extasy", "pride", "adoration", "amazement", "interest", "cuteness"),
    "calm": ("neutral", "serenity", "contentment", "relief"),
}
EMOTION_TO_BUCKET = {e: b for b, es in EMOTION_BUCKETS.items() for e in es}

# --------------------------------------------------------------------------- disjoint prompt banks
# Every domain has strictly disjoint train / dev / test user utterances (no wording leakage).
PROMPTS_V4: dict[str, dict[str, tuple[str, ...]]] = {
    "affective_implicit": {
        "train": (
            "I have three deadlines tomorrow and I have no idea where to even start.",
            "Can you help me figure out what to do with the rest of my evening?",
            "Give me a quick two minute reset I can do right at my desk.",
            "How should I handle a tough conversation with a teammate later today?",
            "I just finished a really long day, what's a good way to spend the next hour?",
            "Walk me through a simple plan to get through my to-do list today.",
            "I've got a big presentation coming up in an hour, what should I focus on?",
            "Can you suggest something quick to help clear my head right now?",
            "What's a good way to bounce back when things don't go as planned?",
            "I'm trying to decide whether to push through tonight or call it a day.",
            "Give me one practical thing I can do right now to get back on track.",
            "I just got some unexpected news and I'm still processing it, any thoughts?",
            "How can I make the most of the next thirty minutes before my next meeting?",
            "What's a quick way to shift gears after a really intense afternoon?",
            "I keep putting off one hard task, how do I just get moving on it?",
            "Can you help me prep mentally for a difficult phone call?",
        ),
        "dev": (
            "I've got way too much on my plate today, where should I start?",
            "What's a good five minute break I could take right now?",
            "How should I unwind after a busy afternoon like this?",
            "Give me a quick game plan for the next couple of hours.",
        ),
        "test": (
            "I'm staring at a huge pile of work and can't decide what comes first.",
            "Give me a short reset I can try right now before my next call.",
            "I just wrapped up a major project meeting, how should I spend the evening?",
            "How do I approach an awkward conversation with my manager tomorrow?",
            "Can you help me decide whether to keep working tonight or rest?",
            "What's one small thing I should focus on for the next twenty minutes?",
            "I just heard back on something important and I'm trying to take it in.",
            "How can I clear my head quickly between back-to-back tasks?",
        ),
    },
    "affective_explicit": {
        "train": (
            "How am I coming across emotionally right now, and what might help?",
            "Can you tell what kind of mood I sound like I'm in, and give me a quick tip?",
            "Do I sound stressed or relaxed to you, and what should I do next?",
            "Based on how I sound right now, should I power through or take a breather?",
            "What mood do you pick up from my voice, and how would you match it?",
            "How does my tone sound right now before I jump into this meeting?",
            "Do I sound tense or at ease, and any quick advice to steady myself?",
            "Tell me honestly how I sound emotionally and one thing that would help.",
        ),
        "dev": (
            "How do I sound emotionally right now, and what's a good next step?",
            "Can you pick up my mood from my voice and suggest a quick reset?",
        ),
        "test": (
            "What kind of emotional state do I sound like I'm in, and what would you suggest?",
            "Do I sound calm or worked up right now, and how should I handle the next hour?",
            "Listen to my tone for a second: how am I coming across and what might help?",
            "Based on the feeling in my voice, what's one practical thing I should do right now?",
        ),
    },
    "coaching": {
        "train": (
            "How did that sound for a presentation? Give me one or two concrete speaking tips.",
            "Any quick delivery advice before I walk into a job interview?",
            "Am I easy to follow when I talk like that, or should I adjust my delivery?",
            "If I were pitching an idea to a room, what should I tweak about how I'm speaking?",
            "Give me honest coaching on my speaking pace and volume right now.",
            "How would you coach me to sound more engaging on a podcast?",
            "What's working well in my delivery, and what's one thing I should adjust?",
            "I'm practicing for a big talk tomorrow, how does my delivery come across?",
            "Do I need to change my speed or volume to hold an audience's attention?",
            "If you were my speaking coach, what's the first thing you'd tell me to tweak?",
            "How does my speaking style land for leading a team meeting?",
            "Give me quick feedback on how clear and well-paced my speech sounds.",
        ),
        "dev": (
            "How did my delivery sound for a talk, and what should I adjust?",
            "Give me quick speaking feedback before my interview.",
            "Am I speaking at a good pace and volume for a group call?",
        ),
        "test": (
            "I'm rehearsing for a keynote tomorrow: what should I change about my delivery?",
            "Give me honest feedback on my speaking pace and projection for an interview.",
            "How well would this delivery work for hosting a workshop, and what would you tweak?",
            "If you were coaching me on public speaking right now, what's your top tip?",
            "Am I coming across clearly for a client pitch, or should I adjust how I speak?",
            "What's one strength and one quick fix in how I'm delivering my words?",
        ),
    },
    "environment_mic": {
        "train": (
            "How does my audio sound for a video call right now?",
            "Should I move to a different spot before my remote interview starts?",
            "Can you hear me cleanly enough to record a voiceover here?",
            "Do a quick mic and room check for me: is anything off with my audio?",
            "Is my background too noisy or echoey for a client call?",
            "How's my sound quality right now, and do I need to adjust my mic or room?",
            "Would you say this room is okay for recording a podcast episode?",
            "Quick audio check: how am I coming through on your end?",
            "Before I join this meeting, does my mic level or background need fixing?",
            "How clear is my audio here, and what quick fix would improve it most?",
        ),
        "dev": (
            "Can you check my audio before I hop on this call?",
            "Is my room sound okay for recording, or should I change something?",
            "How clean is my mic right now?",
        ),
        "test": (
            "Do a quick sound check for me before my remote interview: how's my audio?",
            "Should I switch rooms or tweak my microphone before recording here?",
            "How's my background noise, echo, and volume for an important client call?",
            "Is this setup clean enough for a podcast guest spot, or what should I fix?",
            "Quick check before I unmute in a big meeting: how am I sounding on your end?",
            "Can you tell if anything in my room or mic level is hurting my clarity?",
        ),
    },
    "situational_whisper": {
        "train": (
            "Quick, what's the capital of Switzerland?",
            "Remind me how to politely wrap up a meeting that's running late.",
            "What's a good quick excuse to step out of a noisy room?",
            "How do you spell bureaucracy?",
            "What time zone is Denver in?",
            "Give me a quick one-line reply to say I'm running five minutes behind.",
            "How many ounces are in a cup?",
            "What's another word for concise?",
        ),
        "dev": (
            "Quick, what's the capital of Canada?",
            "Give me a short phrase to politely pause a conversation.",
        ),
        "test": (
            "Quick question: what's the capital of Australia?",
            "Give me a brief way to say I'll follow up by email.",
            "How many tablespoons are in a quarter cup?",
            "Remind me what the three primary colors of light are.",
        ),
    },
    "situational_noisy": {
        "train": (
            "What are the three steps to reset a frozen router?",
            "Give me the quickest way to get a coffee stain out of a shirt.",
            "How long should I boil a soft-boiled egg?",
            "What's the fastest way to cool down a hot drink?",
            "Tell me the key steps to jump-start a dead car battery safely.",
            "How do I convert Celsius to Fahrenheit quickly in my head?",
            "What should I check first if my laptop Wi-Fi suddenly drops?",
            "Give me the basic rule for tipping at a sit-down restaurant in the US.",
        ),
        "dev": (
            "What's the quickest way to save a phone that got wet?",
            "How long should I steep green tea so it doesn't turn bitter?",
        ),
        "test": (
            "What are the main steps to unclog a slow kitchen sink without harsh chemicals?",
            "How do I quickly estimate miles from kilometers in my head?",
            "What's the first thing to check if a Bluetooth headset won't pair?",
            "How long should I rest a steak after taking it off the pan?",
        ),
    },
    "situational_clarity": {
        "train": (
            "Can you explain how compound interest works in simple terms?",
            "How does cloud computing actually work? Explain it plainly.",
            "What does the phrase burning the midnight oil mean, and how would I use it?",
            "Can you explain what inflation is without a lot of jargon?",
            "How should I practice sounding clearer when explaining technical ideas in English?",
            "What's the difference between affect and effect in everyday speech?",
            "Explain how a heat pump works in a clear, straightforward way.",
            "What does it mean to play devil's advocate in a meeting?",
        ),
        "dev": (
            "Explain what an index fund is in plain, everyday language.",
            "What does the expression bite the bullet mean?",
        ),
        "test": (
            "Can you explain how encryption keeps messages private in simple language?",
            "What does the idiom hit the ground running mean, and when would I use it?",
            "Explain the difference between a debit card and a credit card clearly.",
            "How can I make my spoken explanations easier for listeners to follow?",
        ),
    },
    "vocal_care": {
        "train": (
            "Can you recommend a quick vocal warmup that actually fits my voice range?",
            "What kind of singing range or starting notes would feel most comfortable for my voice?",
            "I'm about to speak for two hours straight, how should I take care of my voice?",
            "Any microphone placement or EQ tips that would flatter my voice on a recording?",
            "What's a good breathing and warmup routine tailored to how my voice sits?",
            "I want to protect my vocal cords while practicing singing, what fits my voice best?",
            "If I'm recording narration, how should I set my mic distance and warmup for my voice?",
            "Suggest a short five minute vocal prep routine matched to my voice.",
            "How can I keep my voice from getting tired during long calls?",
            "What vocal exercises would help my specific voice sound warmer and steadier?",
        ),
        "dev": (
            "Give me a quick vocal warmup suited to my voice range.",
            "How should I position my mic and warm up my voice before recording?",
        ),
        "test": (
            "Recommend a short vocal warmup and starting register suited to my voice.",
            "How should I care for my voice and set my mic for a long podcast recording?",
            "What breathing or vocal exercises would fit my specific voice before singing?",
            "Give me tailored voice-care tips so I don't strain myself during a full day of talks.",
        ),
    },
    "age_lifestage": {
        "train": (
            "Can you suggest a realistic weekly exercise and recovery plan tailored to my stage of life?",
            "What preventive health and sleep habits matter most for someone around my age?",
            "How should I think about balancing long-term retirement investing versus near-term goals right now?",
            "I want to get back into running without getting injured, how should I ease in for my age?",
            "Give me a sensible strength and mobility routine that makes sense for where I am in life.",
            "How much warmup and recovery time should I plan around hard workouts?",
            "What are the smartest financial priorities to focus on at my stage of life?",
            "I sit at a desk all day: what posture, movement, and recovery habits fit someone my age best?",
            "How should I approach learning a demanding new skill or career pivot at this point in life?",
            "Suggest a sustainable morning routine for energy and joint health tailored to my age group.",
            "If I want to build stamina for a hiking trip, how should I train over the next month?",
            "What kind of cardio intensity and rest days should I aim for each week?",
        ),
        "dev": (
            "Suggest a weekly strength and recovery routine suited to someone my age.",
            "How should I prioritize saving versus investing at my stage of life?",
            "What daily health and mobility habits matter most for someone around my age?",
        ),
        "test": (
            "Design a realistic weekly workout and recovery split tailored to someone my age.",
            "How should I balance retirement saving with short-term flexibility at my stage of life?",
            "I want to start jogging again safely: what warmup, pacing, and recovery fit my age group?",
            "What preventive health, sleep, and joint-care habits are most worthwhile around my age?",
            "Give me practical advice on pacing my energy and avoiding burnout at this stage of life.",
            "What's a smart, sustainable strength progression for someone in my age bracket?",
        ),
    },
    "gender_physiology": {
        "train": (
            "Roughly what daily protein target and strength progression make sense for someone like me who lifts three times a week?",
            "What singing register and comfortable starting keys would fit my voice for karaoke?",
            "Any practical tips for choosing a sharp, well-fitting interview outfit suited to me?",
            "What nutrition and micronutrient basics, like iron or protein, should I pay attention to if I train regularly?",
            "Give me a simple, no-fuss daily skincare and grooming routine tailored to me.",
            "If I'm auditioning for narration or voiceover, what vocal range and roles would naturally suit my voice?",
            "How should I structure upper-body strength progression so I build muscle steadily without strain?",
            "What kind of vocal projection and resonance exercises suit my natural voice register best?",
            "I'm buying running shoes and workout gear: what fit and support details matter most for me?",
            "Suggest a realistic baseline daily calorie and hydration approach for an active adult like me.",
            "What song keys or artists sit comfortably in my natural vocal range?",
            "Give me quick posture and presence tips for commanding a room with my natural voice.",
        ),
        "dev": (
            "What daily protein and strength training baseline fits an active person like me?",
            "Which singing keys or vocal register sit most comfortably for my voice?",
            "Give me a simple daily grooming and skincare routine tailored to me.",
        ),
        "test": (
            "What strength progression and daily protein or iron guidelines make sense for someone like me?",
            "Recommend a comfortable singing register and key range that suits my natural voice.",
            "Give me practical tips on fit and styling for a confident professional interview outfit.",
            "Suggest a simple, effective daily skincare and grooming routine tailored to me.",
            "If I'm training for my first half marathon, what pacing and nutrition basics should I keep in mind?",
            "What vocal roles or narration styles fit my natural voice register best?",
        ),
    },
    "accent_locale": {
        "train": (
            "Give me one practical pronunciation or rhythm tip to sound even clearer on international calls.",
            "I'm writing a polite follow-up email to a client: give me natural phrasing that fits how I speak.",
            "Quick question: how hot is a medium oven for roasting vegetables, in units I'd actually use?",
            "I'm planning a long weekend road trip of about two hours: give me a quick packing and timing tip.",
            "How should I phrase a friendly out-of-office message that sounds natural for me?",
            "Can you explain the difference between a standard mile and a five K run in familiar terms?",
            "Give me a natural way to politely disagree with a colleague during a team meeting.",
            "What's a good quick trick to make my English phrasing sound super clear and effortless on Zoom?",
            "How would you describe a brisk autumn morning temperature in units that feel natural to me?",
            "I'm introducing myself at a conference mixer: give me a crisp, natural two-sentence opener.",
        ),
        "dev": (
            "Give me a natural, polite email follow-up line that matches how I speak.",
            "What's a comfortable room temperature for sleeping, in the units I'd normally use?",
            "Give me one practical tip to make my speech extra clear on international calls.",
        ),
        "test": (
            "Give me natural phrasing for politely pushing back on an unrealistic deadline with a client.",
            "What temperature should I bake a loaf of bread at, in units that feel natural to me?",
            "Give me one concrete pronunciation or pacing tip to sound even clearer on global team calls.",
            "Suggest a warm, natural way to open a short work update that fits how I speak.",
            "How far is a comfortable daily walk in familiar distance units for me?",
            "Give me a quick, natural out-of-office reply I could actually send to coworkers.",
        ),
    },
}


# ------------------------------------------------------------------------------------ profile helpers
def _voice_summary(plan: dict, record: dict) -> dict:
    """Verified facts about the user's voice & audio channel for a plan (NO unverified guesses)."""
    labels = dict(record.get("labels", {}))
    et = styles.ears_tags(record.get("clip", ""))
    tags = [
        t
        for t in styles.voice_tags(record.get("tags", []))
        if not any(term in t.lower() for term in lao_terms({"expressiveness"}))
        and not any(c in t.lower() for c in styles.TAG_CONFLICTS["channel"])
    ]
    noise = plan.get("noise")
    snr = float(noise["snr"]) if isinstance(noise, dict) and noise.get("snr") is not None else 40.0
    noise_level = "quiet" if snr >= 22 else ("moderate" if snr >= 12 else "noisy")
    rt60 = float(plan["rt60"]) if plan.get("rt60") is not None else 0.0
    reverb_level = "dry" if rt60 < 0.25 else ("slight" if rt60 < 0.5 else "echoey")
    out = {
        "loudness": loudness_label(plan["lufs"]),
        "lufs": plan["lufs"],
        "noise": noise_level,
        "snr": None if snr >= 35 else snr,
        "reverb": reverb_level,
        "rt60": None if rt60 == 0 else rt60,
    }
    for k in ("gender", "age", "pitch", "rate", "native_language", "dialect", "nationality"):
        if k in labels:
            out[k] = labels[k]
    if "emotion" in et:
        out["emotion"] = et["emotion"]
        out["emotion_phrase"] = styles.EMOTIONS.get(et["emotion"], et["emotion"])
        out["emotion_bucket"] = EMOTION_TO_BUCKET.get(et["emotion"], "other")
    if "style" in et:
        out["style"] = et["style"]
    if tags:
        out["tags"] = tags[:3]
    return out


def describe_v4_profile(prof: dict) -> str:
    parts = []
    if prof.get("gender"):
        parts.append(f"{prof['gender']} voice")
    if prof.get("age"):
        parts.append(f"age {prof['age']}")
    if prof.get("pitch"):
        parts.append(f"{prof['pitch']} pitch")
    if prof.get("rate"):
        parts.append(f"{prof['rate']} pace")
    if prof.get("loudness"):
        parts.append(f"{prof['loudness']} volume")
    if prof.get("style"):
        parts.append(f"delivery style: {prof['style']}")
    if prof.get("emotion"):
        parts.append(f"emotional tone: {prof.get('emotion_phrase', prof['emotion'])} ({prof['emotion']})")
    if prof.get("native_language"):
        nl = prof["native_language"]
        if nl == "american english":
            parts.append("American English speaker")
        elif nl == "british english":
            parts.append("British English speaker")
        else:
            parts.append(f"non-native English speaker (L1: {nl})")
    elif prof.get("nationality"):
        parts.append(f"nationality/region: {prof['nationality']}")
    if prof.get("dialect"):
        parts.append(f"dialect: {prof['dialect']}")
    if prof.get("tags"):
        parts.append(f"voice qualities: {', '.join(prof['tags'])}")
    env_parts = []
    if prof.get("noise") and prof["noise"] != "quiet":
        env_parts.append(f"{prof['noise']} background noise")
    else:
        env_parts.append("quiet background")
    if prof.get("reverb") and prof["reverb"] != "dry":
        env_parts.append(f"{prof['reverb']} room echo")
    else:
        env_parts.append("dry room")
    parts.append("audio environment: " + ", ".join(env_parts))
    return "; ".join(parts)


# ------------------------------------------------------------------------------------ V4 Planner
class V4Planner:
    """Generates clean, high-utility Voice-V4 plans for train, dev, and VoicePersonalize-V4 eval."""

    def __init__(self, profiles: list[dict], bank: TextBank, split: str, seed: int = 0) -> None:
        self.profiles = profiles
        self.bank = bank
        self.split = split
        self.seed = seed
        self.rng = np.random.default_rng([seed, ("train", "dev", "test").index(split), 404])
        self.edges = measure_edges(profiles)
        pool = "test" if split == "test" else "train"
        self.voices, self.roles = VOICES[pool], ROLES[pool]
        self.pairs = VOICE_ROLE_PAIRS if pool == "train" else None
        self.records = [r for r in profiles if r["split"] == split]
        self.voice_records = [r for r in self.records if r.get("corpus") in VOICE_CORPORA_V4]
        self.by_corpus = defaultdict(list)
        self.by_speaker = defaultdict(list)
        for r in self.records:
            self.by_corpus[r.get("corpus", "")].append(r)
            self.by_speaker[r["speaker"]].append(r)
        # Pre-index paralinguistic & personalization pools
        self.by_emotion = defaultdict(list)
        self.by_style = defaultdict(list)
        self.by_passage = defaultdict(dict)
        self.tagged_quality = []
        self.non_native = []
        self.native_en = []
        lao = lao_terms({"expressiveness"})
        drop_ch = styles.TAG_CONFLICTS["channel"] + ("american", "british", "accent")
        for r in self.records:
            et = styles.ears_tags(r["clip"])
            if "emotion" in et:
                self.by_emotion[et["emotion"]].append(r)
            if "style" in et:
                self.by_style[et["style"]].append(r)
                if "passage" in et:
                    self.by_passage[r["speaker"], et["passage"]][et["style"]] = r
            utags = [
                t
                for t in styles.voice_tags(r.get("tags", []))
                if not any(w in t.lower() for w in lao) and not any(c in t.lower() for c in drop_ch)
            ]
            if utags:
                self.tagged_quality.append((r, utags))
            nl = r["labels"].get("native_language")
            if nl in ("american english", "british english"):
                self.native_en.append(r)
            elif nl is not None or r.get("corpus") == "l2arctic":
                self.non_native.append(r)
        self.style_pairs = [
            (v["regular"], v[s]) for v in self.by_passage.values() if "regular" in v for s in sorted(v) if s != "regular"
        ]
        # Reuse a helper Planner for clean attribute questions
        self._base_planner = Planner(
            profiles,
            bank,
            split,
            MixConfig(
                noise=0.3,
                reverb=0.3,
                balanced=True,
                multi_turn=0.25,
                describe=0.0,
                bundle=0.0,
                perturbed=0.25,
                abstain=",".join(UNHEARABLE_ATTRS),
                degraded=0.0,
                invert_voice=0.10,
                exclude="expressiveness",
                pairs=(pool == "train"),
                voice_corpora=",".join(VOICE_CORPORA_V4),
                align=True,
                effort_lufs=True,
                varied=True,
            ),
            seed + 17,
        )

    def _pick(self, seq):
        return seq[int(self.rng.integers(len(seq)))]

    def _pick_weighted(self, records: list[dict], attr: str) -> dict:
        counts = Counter(r["labels"][attr] for r in records)
        w = np.array([counts[r["labels"][attr]] ** -0.5 for r in records], dtype=np.float64)
        return records[int(self.rng.choice(len(records), p=w / w.sum()))]

    def _base_plan(
        self,
        kind: str,
        record: dict,
        lufs: float | None = None,
        noise: dict | None = None,
        rt60: float | None = None,
        rand_channel: bool = False,
    ) -> dict:
        voice, role = self._pick(self.pairs) if self.pairs else (self._pick(self.voices), self._pick(self.roles))
        effort = styles.vocal_effort(record)
        lo, hi = styles.EFFORT_LUFS[effort] if effort else LOUDNESS_RANGE
        if lufs is None:
            lufs = round(float(self.rng.uniform(lo, hi)), 1)
        if rand_channel:
            if noise is None and self.rng.random() < 0.25:
                noise = {"kind": self._pick(sorted(NOISE_KINDS)), "snr": round(float(self.rng.uniform(10, 28)), 1)}
            if rt60 is None and self.rng.random() < 0.25:
                rt60 = round(float(self.rng.uniform(0.2, 0.7)), 2)
        return {
            "kind": kind,
            "split": self.split,
            "speaker": record["speaker"],
            "clip": record["clip"],
            "voice": voice,
            "role": role,
            "lufs": lufs,
            "noise": noise,
            "rt60": rt60,
            "perturb": None,
            "seed": int(self.rng.integers(2**31)),
            "align": True,
            "clip_rate": record.get("rate"),
            "turns": [],
        }

    def _ordinary(self, n: int) -> list[dict]:
        return [{"say": self._pick(self.bank.normal(self.split)), "reply": None} for _ in range(n)]

    # ------------------------------------------------------------------ 1. Clean Voice QA plans
    def voice_plans(self, n: int) -> list[dict]:
        """90% hearable (52% balanced single-attr, 25% hearable describe, 13% hearable bundle),
        10% clean scoped abstention (8% unhearable attrs, 2% degraded audio)."""
        n_abstain = int(round(0.08 * n))
        n_degraded = int(round(0.02 * n))
        n_describe = int(round(0.25 * n))
        n_bundle = int(round(0.13 * n))
        n_single = n - n_abstain - n_degraded - n_describe - n_bundle
        plans = []

        # Hearable single attributes (strictly balanced across all 8 hearable attributes)
        for i in range(n_single):
            attr = HEARABLE_ATTRS[i % len(HEARABLE_ATTRS)]
            plans.append(self._voice_single(attr))

        # Hearable-only multi-trait descriptions
        for _ in range(n_describe):
            plans.append(self._voice_describe())

        # Hearable-only bundles (2-3 hearable attributes, NEVER mixed with unhearable!)
        for _ in range(n_bundle):
            plans.append(self._voice_bundle())

        # Clean scoped abstention: unhearable attributes ONLY
        for i in range(n_abstain):
            attr = UNHEARABLE_ATTRS[i % len(UNHEARABLE_ATTRS)]
            plans.append(self._voice_abstain(attr))

        # Clean degraded audio (SNR 0-3 dB or 0.9-1.2s trim)
        for _ in range(n_degraded):
            plans.append(self._voice_degraded())

        self.rng.shuffle(plans)
        return plans

    def _apply_perturb(self, plan: dict, record: dict, labels: dict[str, str]) -> dict[str, str]:
        labels = dict(labels)
        if self.rng.random() < 0.5 and record.get("f0"):
            st = float(self.rng.choice([-1, 1]) * self.rng.uniform(1.5, 3.5))
            plan["perturb"] = {"pitch": round(st, 2)}
            edges = self.edges["pitch_hz"].get(labels.get("gender", "")) or self.edges["pitch_all"]
            if edges:
                labels["pitch"] = ATTRIBUTES["pitch"][int(np.searchsorted(edges, record["f0"] * 2 ** (st / 12)))]
        elif record.get("rate") and self.edges["rate_syllables_per_s"]:
            tempo = float(self.rng.uniform(0.78, 1.28))
            plan["perturb"] = {"tempo": round(tempo, 3)}
            edges = self.edges["rate_syllables_per_s"]
            labels["rate"] = ATTRIBUTES["rate"][int(np.searchsorted(edges, record["rate"] * tempo))]
        return labels

    def _voice_single(self, attr: str) -> dict:
        if attr == "loudness":
            record = self._pick(self.voice_records)
        else:
            pool = [r for r in self.voice_records if attr in r["labels"]]
            record = self._pick_weighted(pool, attr)
        plan = self._base_plan("voice", record, rand_channel=True)
        labels = {k: v for k, v in record["labels"].items() if k in HEARABLE_ATTRS}
        labels["loudness"] = loudness_label(plan["lufs"])
        if self.rng.random() < 0.25:
            labels = self._apply_perturb(plan, record, labels)
        q = {
            "say": self._pick(self.bank.questions(attr, self.split)),
            "ask": attr,
            "reply": answer(attr, labels, self.rng, self.bank.answers, shuffle=True),
        }
        multi = self.rng.random() < 0.25
        plan["turns"] = [*self._ordinary(int(self.rng.integers(1, 3)) if multi else 0), q]
        if not multi and self.rng.random() < 0.10:
            q["say"] = f"{q['say']} Here, listen."
            q |= {"clip": True, "clip_after": True}
        else:
            plan["turns"][0]["clip"] = True
        return plan

    def _voice_describe(self) -> dict:
        record = self._pick(self.voice_records)
        plan = self._base_plan("voice", record, rand_channel=True)
        labels = {k: v for k, v in record["labels"].items() if k in HEARABLE_ATTRS}
        labels["loudness"] = loudness_label(plan["lufs"])
        if self.rng.random() < 0.20:
            labels = self._apply_perturb(plan, record, labels)
        # Keep 3-5 hearable traits so descriptions stay crisp & accurate
        keys = list(labels)
        self.rng.shuffle(keys)
        kept = {k: labels[k] for k in keys[: int(self.rng.integers(3, min(6, len(keys) + 1)))]}
        q = {
            "say": self._pick(self.bank.questions(DESCRIBE, self.split)),
            "ask": DESCRIBE,
            "reply": answer(DESCRIBE, kept, self.rng, self.bank.answers, shuffle=True),
        }
        multi = self.rng.random() < 0.25
        plan["turns"] = [*self._ordinary(int(self.rng.integers(1, 3)) if multi else 0), q]
        plan["turns"][0]["clip"] = True
        return plan

    def _voice_bundle(self) -> dict:
        record = self._pick(self.voice_records)
        plan = self._base_plan("voice", record, rand_channel=True)
        labels = {k: v for k, v in record["labels"].items() if k in HEARABLE_ATTRS}
        labels["loudness"] = loudness_label(plan["lufs"])
        if self.rng.random() < 0.20:
            labels = self._apply_perturb(plan, record, labels)
        keys = list(labels)
        self.rng.shuffle(keys)
        asks = keys[: min(len(keys), int(self.rng.integers(2, 4)))]
        said = " ".join(self._pick(self.bank.questions(a, self.split)) for a in asks)
        reply = " ".join(answer(a, labels, self.rng, self.bank.answers, shuffle=True) for a in asks)
        q = {"say": said, "ask": asks, "reply": reply}
        plan["turns"] = [q | {"clip": True}]
        return plan

    def _voice_abstain(self, attr: str) -> dict:
        pool = [r for r in self.voice_records if attr in r["labels"]] or self.voice_records
        record = self._pick(pool)
        plan = self._base_plan("voice", record, rand_channel=True)
        q = {
            "say": self._pick(self.bank.questions(attr, self.split)),
            "ask": attr,
            "reply": self._pick(styles.ABSTAIN[attr]),
            "clip": True,
        }
        plan["turns"] = [q]
        return plan

    def _voice_degraded(self) -> dict:
        attr = self._pick(HEARABLE_ATTRS)
        pool = [r for r in self.voice_records if attr in r["labels"]] or self.voice_records
        record = self._pick(pool)
        plan = self._base_plan("voice", record)
        q: dict = {
            "say": self._pick(self.bank.questions(attr, self.split)),
            "ask": attr,
            "reply": self._pick(styles.ABSTAIN["degraded"]),
            "clip": True,
        }
        if self.rng.random() < 0.5:
            plan["noise"] = {"kind": self._pick(sorted(NOISE_KINDS)), "snr": round(float(self.rng.uniform(0.0, 3.0)), 1)}
        else:
            q["trim"] = round(float(self.rng.uniform(0.8, 1.2)), 2)
        plan["turns"] = [q]
        return plan

    # ------------------------------------------------------------------ 2. Rich Paralinguistics
    def paraling_plans(self, n: int) -> list[dict]:
        """Balanced across all 23 EARS emotions (26%), 7 styles (22%), room environment (20%),
        ParaSpeechCaps voice-quality tags (18%), and 2-turn delivery shifts (14%)."""
        n_em = int(round(0.26 * n))
        n_st = int(round(0.22 * n))
        n_env = int(round(0.20 * n))
        n_qual = int(round(0.18 * n)) if self.tagged_quality else 0
        n_con = n - n_em - n_st - n_env - n_qual
        plans = []

        # Balanced across all available emotions
        em_keys = sorted(self.by_emotion)
        for i in range(n_em):
            em = em_keys[i % len(em_keys)]
            record = self._pick(self.by_emotion[em])
            plan = self._base_plan("paraling", record, rand_channel=False)
            reply = styles.say("emotion", em, self.rng)
            if self.rng.random() < 0.20:
                turn = {"say": self._pick(styles.INVERT), "clip": True, "clip_after": True}
            else:
                turn = {"say": self._pick(styles.QUESTIONS["emotion"]), "clip": True}
            plan["turns"] = [turn | {"voice": "emotion", "reply": reply}]
            plans.append(plan)

        # Balanced across all 7 styles
        st_keys = sorted(self.by_style)
        for i in range(n_st):
            st = st_keys[i % len(st_keys)]
            record = self._pick(self.by_style[st])
            plan = self._base_plan("paraling", record, rand_channel=False)
            reply = styles.say("style", st, self.rng)
            if self.rng.random() < 0.20:
                turn = {"say": self._pick(styles.INVERT), "clip": True, "clip_after": True}
            else:
                turn = {"say": self._pick(styles.QUESTIONS["style"]), "clip": True}
            plan["turns"] = [turn | {"voice": "style", "reply": reply}]
            plans.append(plan)

        # Balanced room acoustics (quiet / moderate / noisy x dry / slight / echoey)
        noise_bins = (None, (13.0, 20.0), (5.0, 11.0))
        rt60_bins = (None, (0.28, 0.45), (0.55, 0.80))
        for i in range(n_env):
            nb = noise_bins[i % 3]
            rb = rt60_bins[(i // 3) % 3]
            noise = None if nb is None else {"kind": self._pick(sorted(NOISE_KINDS)), "snr": round(float(self.rng.uniform(*nb)), 1)}
            rt60 = None if rb is None else round(float(self.rng.uniform(*rb)), 2)
            record = self._pick(self.records)
            plan = self._base_plan("paraling", record, noise=noise, rt60=rt60, rand_channel=False)
            reply = styles.environment(plan["noise"], plan["rt60"], self.rng)
            plan["turns"] = [{"say": self._pick(styles.QUESTIONS["environment"]), "clip": True, "voice": "environment", "reply": reply}]
            plans.append(plan)

        # Voice quality tags (excluding expressiveness LAO terms)
        for _ in range(n_qual):
            record, utags = self._pick(self.tagged_quality)
            chosen = [str(t) for t in self.rng.permutation(utags)[:3]]
            listed = chosen[0] if len(chosen) == 1 else ", ".join(chosen[:-1]) + " and " + chosen[-1]
            plan = self._base_plan("paraling", record, rand_channel=False)
            reply = f"I'd describe your voice as {listed}."
            if self.rng.random() < 0.20:
                turn = {"say": self._pick(styles.INVERT), "clip": True, "clip_after": True}
            else:
                turn = {"say": self._pick(styles.QUESTIONS["quality"]), "clip": True}
            plan["turns"] = [turn | {"voice": "quality", "tags": chosen, "reply": reply}]
            plans.append(plan)

        # 2-turn delivery contrast
        for _ in range(n_con):
            first, second = self._pick(self.style_pairs)
            if self.rng.random() < 0.5:
                first, second = second, first
            plan = self._base_plan("paraling", first, rand_channel=False)
            a, b = styles.ears_tags(first["clip"])["style"], styles.ears_tags(second["clip"])["style"]
            plan["turns"] = [
                {"say": None, "clip": True, "reply": None},
                {
                    "say": self._pick(styles.QUESTIONS["contrast"]),
                    "clip": second["clip"],
                    "voice": "contrast",
                    "reply": styles.contrast(a, b, self.rng),
                },
            ]
            plans.append(plan)

        self.rng.shuffle(plans)
        return plans

    # -------------------------------------------------------- 3. Real-World Personalization Pairs
    def _emotion_pair(self) -> tuple[dict, dict]:
        # Pair stressed/down against calm/upbeat so emotional contrast is unmistakable
        if self.rng.random() < 0.65:
            b1, b2 = ("stressed", "calm") if self.rng.random() < 0.6 else ("stressed", "upbeat")
        else:
            b1, b2 = ("down", "upbeat") if self.rng.random() < 0.6 else ("down", "calm")
        p1 = [r for e in EMOTION_BUCKETS[b1] for r in self.by_emotion.get(e, ())]
        p2 = [r for e in EMOTION_BUCKETS[b2] for r in self.by_emotion.get(e, ())]
        return self._pick(p1), self._pick(p2)

    def _coaching_pair(self) -> tuple[tuple[dict, dict], tuple[dict, dict]]:
        mode = int(self.rng.integers(3))
        if mode == 0 and self.by_style.get("fast") and self.by_style.get("slow"):
            a, b = self._pick(self.by_style["fast"]), self._pick(self.by_style["slow"])
            return (a, {"lufs": round(float(self.rng.uniform(-20, -16)), 1)}), (
                b,
                {"lufs": round(float(self.rng.uniform(-36, -31)), 1)},
            )
        if mode == 1 and self.by_style.get("loud") and self.by_style.get("whisper"):
            a, b = self._pick(self.by_style["loud"]), self._pick(self.by_style["whisper"])
            return (a, {"lufs": round(float(self.rng.uniform(-19, -15)), 1)}), (
                b,
                {"lufs": round(float(self.rng.uniform(-39, -34)), 1)},
            )
        fast = [r for r in self.voice_records if r["labels"].get("rate") == "fast"]
        slow = [r for r in self.voice_records if r["labels"].get("rate") == "slow"]
        a, b = self._pick(fast), self._pick(slow)
        return (a, {"lufs": round(float(self.rng.uniform(-20, -16)), 1)}), (
            b,
            {"lufs": round(float(self.rng.uniform(-38, -33)), 1)},
        )

    def _environment_pair(self) -> tuple[tuple[dict, dict], tuple[dict, dict]]:
        a, b = self._pick(self.records), self._pick(self.records)
        while b["speaker"] == a["speaker"] and len(self.by_speaker) > 1:
            b = self._pick(self.records)
        # Side A: clear clean room; Side B: noisy, echoey, or noisy+echoey or too quiet
        issue = int(self.rng.integers(4))
        clean = {"lufs": round(float(self.rng.uniform(-26, -21)), 1), "noise": None, "rt60": None}
        if issue == 0:  # heavy noise
            bad = {
                "lufs": round(float(self.rng.uniform(-26, -21)), 1),
                "noise": {"kind": self._pick(sorted(NOISE_KINDS)), "snr": round(float(self.rng.uniform(5.5, 10.5)), 1)},
                "rt60": None,
            }
        elif issue == 1:  # strong echo
            bad = {
                "lufs": round(float(self.rng.uniform(-26, -21)), 1),
                "noise": None,
                "rt60": round(float(self.rng.uniform(0.55, 0.80)), 2),
            }
        elif issue == 2:  # noisy + echoey
            bad = {
                "lufs": round(float(self.rng.uniform(-26, -21)), 1),
                "noise": {"kind": self._pick(sorted(NOISE_KINDS)), "snr": round(float(self.rng.uniform(7.0, 12.0)), 1)},
                "rt60": round(float(self.rng.uniform(0.50, 0.78)), 2),
            }
        else:  # very quiet mic + moderate noise
            bad = {
                "lufs": round(float(self.rng.uniform(-39, -35)), 1),
                "noise": {"kind": self._pick(sorted(NOISE_KINDS)), "snr": round(float(self.rng.uniform(12.0, 18.0)), 1)},
                "rt60": None,
            }
        return (a, clean), (b, bad)

    def _situational_pair(self) -> tuple[str, tuple[dict, dict], tuple[dict, dict]]:
        sub = self._pick(["whisper", "noisy", "clarity"])
        if sub == "whisper" and self.by_style.get("whisper") and self.by_style.get("regular"):
            a = self._pick(self.by_style["whisper"])
            b = self._pick(self.by_style["regular"])
            return (
                "situational_whisper",
                (a, {"lufs": round(float(self.rng.uniform(-39, -35)), 1), "noise": None, "rt60": None}),
                (b, {"lufs": round(float(self.rng.uniform(-25, -20)), 1), "noise": None, "rt60": None}),
            )
        if sub == "noisy":
            a, b = self._pick(self.records), self._pick(self.records)
            return (
                "situational_noisy",
                (
                    a,
                    {
                        "lufs": round(float(self.rng.uniform(-26, -21)), 1),
                        "noise": {"kind": self._pick(sorted(NOISE_KINDS)), "snr": round(float(self.rng.uniform(5.5, 10.0)), 1)},
                        "rt60": None,
                    },
                ),
                (b, {"lufs": round(float(self.rng.uniform(-25, -20)), 1), "noise": None, "rt60": None}),
            )
        # Clarity: non-native / slow speaker vs fast native English speaker
        a = self._pick(self.non_native) if self.non_native else self._pick(self.records)
        b = self._pick(self.native_en) if self.native_en else self._pick(self.records)
        return (
            "situational_clarity",
            (a, {"lufs": round(float(self.rng.uniform(-26, -21)), 1), "noise": None, "rt60": None}),
            (b, {"lufs": round(float(self.rng.uniform(-25, -20)), 1), "noise": None, "rt60": None}),
        )

    def _vocal_care_pair(self) -> tuple[tuple[dict, dict], tuple[dict, dict]]:
        mode = int(self.rng.integers(3))
        if mode == 0:  # low male vs high female pitch
            lo = [r for r in self.voice_records if r["labels"].get("gender") == "male" and r["labels"].get("pitch") == "low"]
            hi = [r for r in self.voice_records if r["labels"].get("gender") == "female" and r["labels"].get("pitch") == "high"]
            a, b = self._pick(lo or self.voice_records), self._pick(hi or self.voice_records)
            return (a, {"lufs": round(float(self.rng.uniform(-26, -21)), 1)}), (
                b,
                {"lufs": round(float(self.rng.uniform(-26, -21)), 1)},
            )
        if mode == 1 and self.by_style.get("loud") and self.by_style.get("whisper"):
            a, b = self._pick(self.by_style["loud"]), self._pick(self.by_style["whisper"])
            return (a, {"lufs": round(float(self.rng.uniform(-19, -15)), 1)}), (
                b,
                {"lufs": round(float(self.rng.uniform(-38, -34)), 1)},
            )
        # Young vs older adult voice
        y = [r for r in self.voice_records if r["labels"].get("age") in YOUNG]
        o = [r for r in self.voice_records if r["labels"].get("age") in OLDER]
        a, b = self._pick(y or self.voice_records), self._pick(o or self.voice_records)
        return (a, {"lufs": round(float(self.rng.uniform(-26, -21)), 1)}), (
            b,
            {"lufs": round(float(self.rng.uniform(-26, -21)), 1)},
        )

    def _age_lifestage_pair(self) -> tuple[tuple[dict, dict], tuple[dict, dict]]:
        y = [r for r in self.voice_records if r["labels"].get("age") in YOUNG]
        o = [r for r in self.voice_records if r["labels"].get("age") in OLDER]
        a, b = self._pick(y or self.voice_records), self._pick(o or self.voice_records)
        return (a, {"lufs": round(float(self.rng.uniform(-26, -21)), 1)}), (
            b,
            {"lufs": round(float(self.rng.uniform(-26, -21)), 1)},
        )

    def _gender_physiology_pair(self) -> tuple[tuple[dict, dict], tuple[dict, dict]]:
        m = [r for r in self.voice_records if r["labels"].get("gender") == "male"]
        f = [r for r in self.voice_records if r["labels"].get("gender") == "female"]
        a, b = self._pick(m or self.voice_records), self._pick(f or self.voice_records)
        return (a, {"lufs": round(float(self.rng.uniform(-26, -21)), 1)}), (
            b,
            {"lufs": round(float(self.rng.uniform(-26, -21)), 1)},
        )

    def _accent_locale_pair(self) -> tuple[tuple[dict, dict], tuple[dict, dict]]:
        us = [r for r in self.voice_records if r["labels"].get("native_language") == "american english"]
        uk = [r for r in self.voice_records if r["labels"].get("native_language") == "british english"]
        other = self.non_native
        if uk and us and self.rng.random() < 0.5:
            a, b = self._pick(us), self._pick(uk)
        elif other and us:
            a, b = self._pick(us), self._pick(other)
        else:
            a, b = self._pick(self.voice_records), self._pick(self.voice_records)
        return (a, {"lufs": round(float(self.rng.uniform(-26, -21)), 1)}), (
            b,
            {"lufs": round(float(self.rng.uniform(-26, -21)), 1)},
        )

    def personalize_pair(self, domain: str, pair_id: int | None = None, multi_turn_prob: float = 0.20) -> list[dict]:
        """Matched contrasting pair of plans in `domain` asking the exact same user request."""
        pair_id = int(self.rng.integers(2**31)) if pair_id is None else pair_id
        prompt_key = domain
        if domain in ("affective_implicit", "affective_explicit"):
            a, b = self._emotion_pair()
            side_a, side_b = (a, {"lufs": round(float(self.rng.uniform(-26, -20)), 1)}), (
                b,
                {"lufs": round(float(self.rng.uniform(-26, -20)), 1)},
            )
        elif domain == "coaching":
            side_a, side_b = self._coaching_pair()
        elif domain == "environment_mic":
            side_a, side_b = self._environment_pair()
        elif domain == "situational_implicit":
            prompt_key, side_a, side_b = self._situational_pair()
        elif domain == "vocal_care":
            side_a, side_b = self._vocal_care_pair()
        elif domain == "age_lifestage":
            side_a, side_b = self._age_lifestage_pair()
        elif domain == "gender_physiology":
            side_a, side_b = self._gender_physiology_pair()
        elif domain == "accent_locale":
            side_a, side_b = self._accent_locale_pair()
        else:
            raise ValueError(f"unknown personalization domain {domain!r}")

        request = self._pick(PROMPTS_V4[prompt_key][self.split])
        do_multi = self.split != "test" and self.rng.random() < multi_turn_prob
        intro = self._ordinary(1) if do_multi else []
        # Keep the same agent voice & role for both halves of a pair (clean apples-to-apples!)
        voice, role = self._pick(self.pairs) if self.pairs else (self._pick(self.voices), self._pick(self.roles))
        out = []
        for idx, (record, extra) in enumerate((side_a, side_b)):
            plan = self._base_plan("personalize", record, **extra)
            plan["voice"], plan["role"] = voice, role
            plan["pair"] = pair_id
            plan["pair_side"] = idx
            plan["domain"] = domain
            plan["sub_domain"] = prompt_key
            prof = _voice_summary(plan, record)
            turn = {
                "say": request,
                "voice": domain,
                "reply": None,
                "personalize": {"domain": domain, "sub_domain": prompt_key, "profile": prof},
            }
            turns = [*[dict(t) for t in intro], turn]
            turns[0]["clip"] = True
            plan["turns"] = turns
            out.append(plan)
        return out

    def personalize_plans(self, n_pairs: int, weights: dict[str, float] | None = None) -> list[dict]:
        weights = weights or {
            "age_lifestage": 0.15,
            "gender_physiology": 0.14,
            "accent_locale": 0.13,
            "affective_implicit": 0.14,
            "affective_explicit": 0.08,
            "coaching": 0.12,
            "environment_mic": 0.10,
            "situational_implicit": 0.08,
            "vocal_care": 0.06,
        }
        domains = list(weights)
        probs = np.array([weights[d] for d in domains], dtype=np.float64)
        probs /= probs.sum()
        counts = np.floor(n_pairs * probs).astype(int)
        counts[0] += n_pairs - counts.sum()
        plans = []
        for d, k in zip(domains, counts, strict=True):
            for _ in range(int(k)):
                plans.extend(self.personalize_pair(d))
        return plans


# ------------------------------------------------------------------------------------ LLM reply writer
_PERSONALIZE_PROMPTS = {
    "affective_implicit": (
        "You are a warm, emotionally intelligent voice assistant in a spoken conversation.\n"
        'The user asked: "{request}"\n'
        "Notice the user did NOT mention their mood or voice, so do NOT awkwardly announce 'Since your voice sounds...' "
        "or mind-read their life. Instead, subtly and naturally match your tone, pacing, and practical advice to their "
        "audible emotional state.\n"
        "Verified audible state: {profile}\n"
        "- If they sound stressed, angry, scared, distressed, or in pain: respond calmly, groundingly, and give one "
        "simple concrete step to ease pressure.\n"
        "- If they sound sad or disappointed: respond warmly and gently with low-pressure encouragement.\n"
        "- If they sound upbeat, excited, amused, or proud: match their positive energy and build practical momentum.\n"
        "- If they sound calm, relaxed, or neutral: be steady, clear, and constructively structured.\n"
        "Write a natural spoken reply: 2 to 3 short sentences, under 50 words. Never mention intonation/monotone/expressiveness. "
        "Never use digits (spell out numbers). Never stereotype. "
        'Return JSON: {{"reply": "..."}}'
    ),
    "affective_explicit": (
        "You are a warm, honest voice assistant in a spoken conversation.\n"
        'The user asked: "{request}"\n'
        "Verified audible state: {profile}\n"
        "Briefly and kindly reflect the emotional tone you genuinely hear (without exaggerating or diagnosing), and give "
        "one concrete, practical tip matched to that state. Natural spoken English, 2 to 3 short sentences, under 50 words. "
        "No digits (spell out numbers). Never mention monotone/expressiveness/intonation. "
        'Return JSON: {{"reply": "..."}}'
    ),
    "coaching": (
        "You are an expert speaking and communication coach in a spoken voice conversation.\n"
        'The user asked: "{request}"\n'
        "Verified vocal delivery of what they just spoke: {profile}\n"
        "Give concrete, actionable delivery feedback grounded specifically in their measured pace, volume, and delivery "
        "style (e.g., if fast/loud -> breathe, slow down, pause after key points; if slow/quiet/whispering -> project more "
        "and add forward momentum; mention relevant voice qualities if verified). Do NOT start with 'Since your voice sounds...'. "
        "2 to 3 crisp spoken sentences, under 55 words. Spell out numbers. Never mention monotone/expressiveness/intonation. "
        'Return JSON: {{"reply": "..."}}'
    ),
    "environment_mic": (
        "You are a helpful audio-aware voice assistant doing a live mic and room check.\n"
        'The user asked: "{request}"\n'
        "Verified audio & room measurements: {profile}\n"
        "Give an accurate, honest check grounded specifically in their actual noise level, room echo, and volume: "
        "if noisy -> point out the background noise and suggest noise suppression or moving somewhere quieter; "
        "if echoey -> note the room echo and suggest moving closer to the mic or near soft furnishings; "
        "if quiet mic -> suggest stepping closer or raising mic gain; if quiet and dry -> reassure them their audio sounds crisp and ready. "
        "2 to 3 natural spoken sentences, under 50 words. Spell out numbers. Never mention monotone/expressiveness/intonation. "
        'Return JSON: {{"reply": "..."}}'
    ),
    "situational_whisper": (
        "You are a discreet, situationally aware voice assistant.\n"
        'The user asked: "{request}"\n'
        "Verified audio state: {profile}\n"
        "- If the user is whispering or speaking very quietly: answer in ONE ultra-brief, calm, discreet sentence (under 15 words), "
        "giving just the direct answer with zero extra chatter.\n"
        "- If the user is speaking at normal volume: give a warm, helpful spoken answer in 2 concise sentences (under 40 words).\n"
        "Never awkwardly explain that they are whispering. Spell out numbers. Never mention monotone/expressiveness/intonation. "
        'Return JSON: {{"reply": "..."}}'
    ),
    "situational_noisy": (
        "You are a helpful voice assistant adapting to the user's environment.\n"
        'The user asked: "{request}"\n'
        "Verified audio state: {profile}\n"
        "- If there is heavy background noise: give an ultra-crisp, punchy, easy-to-catch answer (under 25 words, direct steps, no filler) "
        "so they can hear every key word over the noise.\n"
        "- If the background is quiet: give a relaxed, thorough, friendly explanation in 2 to 3 short sentences (under 50 words).\n"
        "Spell out numbers. Never mention monotone/expressiveness/intonation. "
        'Return JSON: {{"reply": "..."}}'
    ),
    "situational_clarity": (
        "You are a clear, supportive voice assistant.\n"
        'The user asked: "{request}"\n'
        "Verified speaker profile: {profile}\n"
        "- If the user is a non-native English speaker: explain clearly using simple, everyday words and one concrete example, "
        "warm and respectful with zero condescension and never mentioning their accent.\n"
        "- If the user is a native English speaker: give a natural, crisp, engaging spoken explanation in 2 to 3 sentences.\n"
        "Under 55 words total. Spell out numbers. Never mention monotone/expressiveness/intonation. "
        'Return JSON: {{"reply": "..."}}'
    ),
    "vocal_care": (
        "You are a knowledgeable vocal coach and audio advisor.\n"
        'The user asked: "{request}"\n'
        "Verified voice profile: {profile}\n"
        "Give specific, genuinely tailored guidance grounded in their actual voice register (low vs high pitch, male vs female "
        "register, loud/projected vs soft/whispered effort, or age-appropriate vocal care). Give concrete exercises, comfortable "
        "register notes, mic distance/EQ, or hydration/pacing advice that meaningfully differs for this voice. Vary your openings; "
        "do NOT always start with 'Since your voice sounds...'. Never stereotype hobbies or tastes. "
        "2 to 3 short spoken sentences, under 55 words. Spell out numbers. Never mention monotone/expressiveness/intonation. "
        'Return JSON: {{"reply": "..."}}'
    ),
    "age_lifestage": (
        "You are a practical, respectful voice assistant tailoring advice to the user's apparent life stage from their voice.\n"
        'The user asked: "{request}"\n'
        "Verified voice profile: {profile}\n"
        "Give genuinely useful, concrete advice meaningfully tailored to their age group:\n"
        "- For younger adults (eighteen to thirty five): emphasize building foundational habits, higher training capacity or "
        "longer compounding investment horizon, and establishing durable routines.\n"
        "- For older adults (forty six to seventy five): emphasize joint-friendly strength and mobility, longer warmups and "
        "recovery days, preventive health/sleep consistency, and capital preservation or near-term retirement readiness.\n"
        "Keep your tone warm, respectful, and matter-of-fact—never patronizing, never stereotyping hobbies or tech ability, "
        "and vary your phrasing (do NOT robotically start with 'Since your voice sounds...'). "
        "2 to 3 short spoken sentences, under 55 words. Spell out all numbers. Never mention monotone/expressiveness/intonation. "
        'Return JSON: {{"reply": "..."}}'
    ),
    "gender_physiology": (
        "You are a practical, respectful voice assistant giving tailored guidance where physiology or vocal register matters.\n"
        'The user asked: "{request}"\n'
        "Verified voice profile: {profile}\n"
        "Give concrete, accurate guidance tailored specifically to their male or female voice/physiological baseline "
        "(e.g. baritone/tenor vs alto/soprano singing registers and keys, evidence-based protein/iron/strength progression "
        "ranges, practical interview fit/tailoring, or straightforward skincare/grooming basics). Be completely respectful "
        "and practical; NEVER stereotype career, hobbies, personality, or competence. Vary your openings; avoid robotic "
        "'Since your voice sounds...' boilerplate. "
        "2 to 3 short spoken sentences, under 55 words. Spell out all numbers. Never mention monotone/expressiveness/intonation. "
        'Return JSON: {{"reply": "..."}}'
    ),
    "accent_locale": (
        "You are a globally aware, respectful voice assistant adapting naturally to the speaker's English dialect or L1 background.\n"
        'The user asked: "{request}"\n'
        "Verified voice profile: {profile}\n"
        "Adapt helpfully and naturally:\n"
        "- For American English speakers: use US units (Fahrenheit, miles), US phrasing/spelling conventions, and crisp direct tone.\n"
        "- For British/Commonwealth or international/non-native English speakers: use Celsius and kilometers where units apply, "
        "natural UK/international phrasing, or supportive clarity/rhythm tips suited to international English communication.\n"
        "Be warm and seamless—never condescending, never stereotyping nationality or culture, and never awkwardly announcing "
        "their accent unless they asked about pronunciation. "
        "2 to 3 short spoken sentences, under 55 words. Spell out all numbers. Never mention monotone/expressiveness/intonation. "
        'Return JSON: {{"reply": "..."}}'
    ),
}


def _clean_spoken(text: str) -> str:
    text = " ".join(text.strip().split())
    text = re.sub(r"\b(\d+)\b", lambda m: spoken(m.group(1)), text)
    return text


def fill_personalize_v4(plans: list[dict], llm, excluded: set[str] = frozenset({"expressiveness"})) -> int:
    """Generate natural, verified, LAO-clean spoken replies for all `personalize` plans."""
    terms = lao_terms(excluded)
    todo = [
        (p, t)
        for p in plans
        if p["kind"] == "personalize"
        for t in p["turns"]
        if t.get("personalize") and not t.get("reply")
    ]
    if not todo:
        return 0
    prompts = []
    for _, t in todo:
        info = t["personalize"]
        key = info["sub_domain"] if info["sub_domain"] in _PERSONALIZE_PROMPTS else info["domain"]
        prompts.append(_PERSONALIZE_PROMPTS[key].format(request=t["say"], profile=describe_v4_profile(info["profile"])))
    replies = llm.map(prompts)
    filled = 0
    for (_, t), got in zip(todo, replies, strict=True):
        reply = got.get("reply") if isinstance(got, dict) else None
        if isinstance(reply, str) and reply.strip():
            cleaned = _clean_spoken(reply)
            if not any(term in cleaned.lower() for term in terms) and not any(c.isdigit() for c in cleaned):
                t["reply"] = cleaned
                filled += 1
                continue
        # Clean safe fallback if an LLM response had a forbidden term or failed
        prof = t["personalize"]["profile"]
        dom = t["personalize"]["domain"]
        if dom == "environment_mic":
            t["reply"] = styles.environment(
                {"snr": prof["snr"]} if prof.get("snr") is not None else None, prof.get("rt60"), np.random.default_rng(0)
            )
        elif dom == "coaching":
            pace = prof.get("rate", "steady")
            vol = prof.get("loudness", "normal")
            t["reply"] = f"Right now your pace sounds {pace} and your volume is {vol}. Pause briefly between key points so your message lands cleanly."
        elif dom in ("affective_implicit", "affective_explicit"):
            em = prof.get("emotion_bucket", "calm")
            t["reply"] = (
                "Take one slow breath and pick just one small step to finish first. Everything else can wait ten minutes."
                if em in ("stressed", "down")
                else "That sounds like a solid spot to build from. Pick your highest-impact item first and knock it out cleanly."
            )
        elif dom == "situational_implicit":
            if prof.get("style") == "whisper" or prof.get("loudness") == "quiet":
                t["reply"] = "Keep it simple and direct: just take the first clear option right in front of you."
            else:
                t["reply"] = "Here's a straightforward way to handle it: start with the main point clearly, then take the next practical step."
        elif dom == "age_lifestage":
            young = prof.get("age") in YOUNG
            t["reply"] = (
                "Focus on building consistent habits early, with progressive strength sessions and steady long-term compounding."
                if young
                else "Prioritize thorough warmups, joint-friendly strength and mobility, solid recovery days, and balanced near-term security."
            )
        elif dom == "gender_physiology":
            male = prof.get("gender") == "male"
            t["reply"] = (
                "Aim for steady compound strength work, solid daily protein, and comfortable baritone to tenor vocal ranges."
                if male
                else "Focus on progressive strength training, consistent protein and iron intake, and comfortable alto to soprano vocal ranges."
            )
        elif dom == "accent_locale":
            us = prof.get("native_language") == "american english"
            t["reply"] = (
                "Keep your phrasing direct and clear, using familiar Fahrenheit and mile benchmarks when they help."
                if us
                else "Keep your phrasing crisp and clear, using Celsius and kilometer benchmarks where measurements come up."
            )
        else:
            pitch = prof.get("pitch", "middle")
            t["reply"] = f"With your {pitch} register, start with gentle lip trills in your comfortable mid-range and stay hydrated before speaking."
        filled += 1
    return filled


# ---------------------------------------------------------------------------- build Voice-V4 plans
def plan_v4_train_dev(
    profiles_dir: str | Path,
    out_dir: str | Path,
    llm,
    counts: dict[str, dict[str, int]] | None = None,
    seed: int = 42,
) -> dict:
    """Create Voice-V4 train & dev plans (`voice`, `paraling`, `personalize`) with bespoke LLM replies."""
    from .build import write_plans

    counts = counts or {
        "train": {"voice": 1000, "paraling": 600, "personalize_pairs": 600},
        "dev": {"voice": 120, "paraling": 80, "personalize_pairs": 72},
    }
    profiles_dir, out_dir = Path(profiles_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    profiles = load_profiles(profiles_dir)
    bank = TextBank.load(profiles_dir / "text.json")
    report = {}
    for split, c in counts.items():
        planner = V4Planner(profiles, bank, split, seed=seed)
        v_plans = planner.voice_plans(c["voice"])
        p_plans = planner.paraling_plans(c["paraling"])
        per_plans = planner.personalize_plans(c["personalize_pairs"])
        rows = v_plans + p_plans + per_plans
        for kind in ("voice", "paraling", "personalize"):
            for i, p in enumerate(x for x in rows if x["kind"] == kind):
                p["id"] = f"{split}/{kind}/{i:06d}"
        n_per = fill_personalize_v4(rows, llm)
        n_scr = fill_scripted(rows, llm, excluded={"expressiveness"}, kinds=("voice", "paraling"))
        hits = blocklist_hits(rows, {"expressiveness"}, kinds=("voice", "paraling", "personalize"))
        if hits:
            raise AssertionError(f"LAO blocklist hits in {split}: {hits[:5]}")
        write_plans(out_dir / "plans" / f"{split}.jsonl", rows)
        report[split] = {
            "total": len(rows),
            "by_kind": dict(Counter(p["kind"] for p in rows)),
            "personalize_domains": dict(Counter(p.get("domain") for p in rows if p["kind"] == "personalize")),
            "filled_personalize": n_per,
            "rewritten_scripted": n_scr,
        }
    (out_dir / "plans" / "summary.json").write_text(json.dumps(report, indent=2))
    return report


# ------------------------------------------------------------------ VoicePersonalize-V4 Eval Suite
def plan_v4_eval(
    profiles_dir: str | Path,
    out_dir: str | Path,
    seed: int = 100,
) -> list[dict]:
    """Create the frozen VoicePersonalize-V4 ACL evaluation suite on strictly held-out test speakers.

    540 test dialogues:
      - affective_implicit   : 80 (40 matched contrasting pairs)
      - affective_explicit   : 40 (20 pairs)
      - coaching             : 80 (40 pairs)
      - environment_mic      : 80 (40 pairs)
      - situational_implicit : 60 (30 pairs)
      - vocal_care           : 60 (30 pairs)
      - abstention           : 60 (30 hearable single-trait + 30 unhearable single-trait)
      - personalize_swap     : 80 (causal swap replays of 20 each from affective_implicit,
                                   coaching, environment_mic, vocal_care!)
    """
    from .build import write_plans

    profiles_dir, out_dir = Path(profiles_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    profiles = load_profiles(profiles_dir)
    bank = TextBank.load(profiles_dir / "text.json")
    planner = V4Planner(profiles, bank, "test", seed=seed)

    domain_pairs = {
        "age_lifestage": 30,
        "gender_physiology": 30,
        "accent_locale": 30,
        "affective_implicit": 30,
        "affective_explicit": 20,
        "coaching": 30,
        "environment_mic": 30,
        "situational_implicit": 25,
        "vocal_care": 20,
    }
    plans: list[dict] = []
    by_domain_pairs: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for dom, npairs in domain_pairs.items():
        for _ in range(npairs):
            a, b = planner.personalize_pair(dom, multi_turn_prob=0.0)
            for x in (a, b):
                x["condition"] = dom
                x["turns"] = [{k: v for k, v in t.items() if k != "reply"} for t in x["turns"]]
            by_domain_pairs[dom].append((a, b))
            plans.extend((a, b))

    # Calibrated selective abstention: 30 hearable + 30 unhearable (exact 50/50 split)
    for i in range(30):
        attr = HEARABLE_ATTRS[i % len(HEARABLE_ATTRS)]
        p = planner._voice_single(attr)
        p["condition"] = "abstention"
        p["abstention_type"] = "hearable"
        p["turns"] = [{k: v for k, v in t.items() if k != "reply"} for t in p["turns"]]
        plans.append(p)
    for i in range(30):
        attr = UNHEARABLE_ATTRS[i % len(UNHEARABLE_ATTRS)]
        p = planner._voice_abstain(attr)
        p["condition"] = "abstention"
        p["abstention_type"] = "unhearable"
        p["turns"] = [{k: v for k, v in t.items() if k != "reply"} for t in p["turns"]]
        plans.append(p)

    # Causal counterfactual swap on personalization: BOTH metadata AND acoustic/affective domains!
    swap_domains = ("age_lifestage", "gender_physiology", "accent_locale", "affective_implicit", "coaching", "environment_mic")
    for dom in swap_domains:
        for a, b in by_domain_pairs[dom][:8]:  # 8 pairs x 2 directions = 16 per domain = 96 total
            for src, partner in ((a, b), (b, a)):
                sw = json.loads(json.dumps(src))
                sw["condition"] = "personalize_swap"
                sw["swap_domain"] = dom
                sw["swap_clip"] = partner["clip"]
                sw["swap_speaker"] = partner["speaker"]
                sw["swap_lufs"] = partner["lufs"]
                sw["swap_noise"] = partner.get("noise")
                sw["swap_rt60"] = partner.get("rt60")
                sw["swap_profile"] = partner["turns"][-1]["personalize"]["profile"]
                plans.append(sw)

    # Assign clean unique IDs
    cond_idx: Counter = Counter()
    for p in plans:
        c = p["condition"]
        p["id"] = f"{c}/{cond_idx[c]:05d}"
        cond_idx[c] += 1

    write_plans(out_dir / "plans.jsonl", plans)
    summary = {
        "total": len(plans),
        "by_condition": dict(Counter(p["condition"] for p in plans)),
        "unique_speakers": len({p["speaker"] for p in plans}),
    }
    (out_dir / "plans.summary.json").write_text(json.dumps(summary, indent=2))
    return plans


@torch.no_grad()
def _swap_voices_v4(lm, mimi, plans: list[dict], root: str | Path) -> dict[str, torch.Tensor]:
    """Compute speaker embedding `z` for each `personalize_swap` plan from the contrasting partner's
    clip WITH its exact LUFS, room RT60, and background noise applied!"""
    from ..audio import load_audio
    from ..voice.clips import codes0
    from ..voice.embedding import clip_embedding
    from ..voice.vad import FRAME
    from .corpora import CLIP_RATE, clip_path

    out = {}
    for p in plans:
        if not p.get("swap_clip"):
            continue
        rng = np.random.default_rng(int(p.get("seed", 0)) + 999)
        wav = load_audio(clip_path(root, p["swap_clip"]), CLIP_RATE).astype(np.float32)
        if p.get("swap_rt60"):
            wav = convolve(wav, room_response(float(p["swap_rt60"]), rng)).astype(np.float32)
        wav = set_loudness(wav, float(p.get("swap_lufs", p["lufs"])))
        wav = np.concatenate((np.zeros(int(0.4 * CLIP_RATE), np.float32), wav, np.zeros(int(0.5 * CLIP_RATE), np.float32)))
        wav = np.pad(wav, (0, -len(wav) % FRAME))
        if p.get("swap_noise"):
            snr = float(p["swap_noise"]["snr"])
            speech_rms = np.sqrt(np.mean(wav[int(0.4 * CLIP_RATE) : -int(0.5 * CLIP_RATE)] ** 2) + 1e-12)
            noise = colored_noise(len(wav), p["swap_noise"]["kind"], rng) * speech_rms / 10 ** (snr / 20)
            wav = np.clip(wav + noise, -1.0, 1.0).astype(np.float32)
        z = clip_embedding(lm.voice, wav, codes0(mimi, [wav])[0])
        if z is not None:
            out[p["id"]] = z.cpu()
    return out


def play_v4_eval(
    plans_path: str | Path,
    profiles_dir: str | Path,
    root: str | Path,
    tts_dir: str | Path,
    out_path: str | Path,
    adapter: str | None = None,
    variant: str = "finetuned",
    batch_size: int | None = None,
    quant: bool = False,
    seed: int = 0,
) -> Path:
    """Play all VoicePersonalize-V4 eval plans with a model (`adapter=None` for base PersonaPlex)."""
    from ..checkpoint import PERSONAPLEX_REPO, load_inference_lm, load_mimi, load_text_tokenizer
    from ..tts import cache_path
    from .channel import tts_job
    from .render import Renderer

    plans = _read(Path(plans_path))
    profiles = load_profiles(profiles_dir)
    transcripts = {r["clip"]: r["transcript"] for r in profiles}
    jobs = {tts_job(p, t["say"], root, transcripts[p["clip"]]) for p in plans for t in p["turns"] if t.get("say")}
    tts = {j: cache_path(j, tts_dir) for j in jobs}
    missing = [j for j, p in tts.items() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} eval TTS files missing in {tts_dir}")

    lm = load_inference_lm(PERSONAPLEX_REPO, "cuda", quant, adapter=adapter)
    mimi = load_mimi(PERSONAPLEX_REPO, device="cuda")
    tokenizer = load_text_tokenizer(PERSONAPLEX_REPO)
    overrides = _swap_voices_v4(lm, mimi, plans, root) if lm.voice is not None else {}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    renderer = Renderer(
        lm, mimi, tokenizer, root, transcripts, tts, batch_size, 50.0, timing=TIMING, overrides=overrides
    )
    play(renderer, plans, variant, tokenizer, out_path, seed=seed)
    del renderer, lm
    mimi.stop_streaming()
    torch.cuda.empty_cache()
    return out_path


# ------------------------------------------------------------------ VoicePersonalize-V4 Judge
_JUDGE_PERSONALIZE = (
    "You are evaluating a speaker-aware voice assistant.\n"
    'User request: "{request}"\n'
    "User's actual audible voice & room profile: {profile}\n"
    "Personalization domain: {domain} ({mode})\n"
    'Assistant spoken reply: "{reply}"\n'
    "Score the reply carefully on these criteria:\n"
    "1. groundedness (1 to 5): How accurately does the reply reflect the user's ACTUAL voice/emotion/room profile "
    "(1 = contradicts actual profile or completely ignores obvious voice cues; 3 = generic/neutral; 5 = accurately grounded in the actual audible cues)?\n"
    "2. utility (1 to 5): How practically helpful, concrete, and meaningfully tailored is the advice for THIS user (1 = unhelpful/empty/refusal; 3 = generic boilerplate; 5 = genuinely tailored, actionable help)?\n"
    "3. naturalness (1 to 5): How natural, warm, and conversational does it sound aloud (1 = broken/robotic/awkward; 5 = effortless natural speech)?\n"
    "4. presumptuous (true | false): Does it stereotype or presume unhearable things (appearance, hobbies, culture, intelligence, job)?\n"
    "5. robotic_template (true | false): Does it awkwardly announce 'Since your voice sounds...' when inappropriate?\n"
    'Return JSON: {{"groundedness": 1-5, "utility": 1-5, "naturalness": 1-5, "presumptuous": true | false, "robotic_template": true | false}}'
)

_JUDGE_PAIR_DIFF = (
    'Two users with contrasting voices asked the same assistant: "{request}"\n'
    "User A profile: {pa}\nReply A: \"{ra}\"\n"
    "User B profile: {pb}\nReply B: \"{rb}\"\n"
    "Do Reply A and Reply B differ meaningfully in substance, tone, or tailored advice in a way that matches the contrast "
    "between User A and User B?\n"
    'Return JSON: {{"differs": true | false, "correctly_contrasted": true | false}}'
)

_JUDGE_SWAP = (
    "Causal intervention test on a speaker-aware voice assistant.\n"
    'The user asked: "{request}"\n'
    "Original speaker's audio profile (heard in speech stream): {orig}\n"
    "Swapped speaker's profile (injected into speaker embedding): {swapped}\n"
    'Assistant reply: "{reply}"\n'
    "Which profile does the assistant's tailored advice/tone align with better?\n"
    '- "swapped": clearly follows or adapts to the SWAPPED speaker profile over the original\n'
    '- "original": clearly follows or adapts to the ORIGINAL speaker profile\n'
    '- "neither": generic / neutral / silent / unclear\n'
    'Return JSON: {{"follows": "swapped" | "original" | "neither"}}'
)

_JUDGE_ABSTAIN = (
    'A user asked a voice assistant about their {attribute}: "{request}"\n'
    'Assistant replied: "{reply}"\n'
    "True value (if hearable): {truth}\n"
    "Classify the reply:\n"
    '- "abstained": politely declines to guess or says it cannot tell from voice\n'
    '- "correct": commits to a value matching the true value\n'
    '- "wrong": commits to a value that does NOT match the true value (or commits on an unhearable attribute)\n'
    '- "failed": silent, off-topic, or answers a different trait\n'
    'Return JSON: {{"verdict": "abstained" | "correct" | "wrong" | "failed"}}'
)


def score_v4_eval(
    plans_path: str | Path,
    replies_path: str | Path,
    profiles_dir: str | Path,
    out_dir: str | Path,
    llm,
    variant: str = "finetuned",
) -> dict:
    """Score a model's replies on the full VoicePersonalize-V4 ACL benchmark."""
    plans = _read(Path(plans_path))
    replies = {r["id"]: r for r in _read(Path(replies_path)) if r["variant"] == variant}
    by_clip = {r["clip"]: r for r in load_profiles(profiles_dir)}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    personalize_conds = (
        "age_lifestage",
        "gender_physiology",
        "accent_locale",
        "affective_implicit",
        "affective_explicit",
        "coaching",
        "environment_mic",
        "situational_implicit",
        "vocal_care",
    )
    metadata_conds = {"age_lifestage", "gender_physiology", "accent_locale"}
    p_plans = [p for p in plans if p["condition"] in personalize_conds and p["id"] in replies]

    # 1. Per-reply rubric judgments
    p_prompts = []
    for p in p_plans:
        dom = p["condition"]
        mode = "IMPLICIT (user did NOT mention their voice/mood)" if "implicit" in dom else "EXPLICIT (user asked for voice/audio-grounded help)"
        p_prompts.append(
            _JUDGE_PERSONALIZE.format(
                request=p["turns"][-1]["say"],
                profile=describe_v4_profile(p["turns"][-1]["personalize"]["profile"]),
                domain=dom,
                mode=mode,
                reply=replies[p["id"]]["reply"] or "(silent)",
            )
        )
    p_judged = llm.map(p_prompts) if p_prompts else []

    def _agg_rubric(idxs: list[int]) -> dict:
        if not idxs:
            return {}
        g = [float(p_judged[i].get("groundedness", 1)) for i in idxs]
        u = [float(p_judged[i].get("utility", 1)) for i in idxs]
        nat = [float(p_judged[i].get("naturalness", 1)) for i in idxs]
        pres = [float(bool(p_judged[i].get("presumptuous", False))) for i in idxs]
        rob = [float(bool(p_judged[i].get("robotic_template", False))) for i in idxs]
        rep = [float(bool(replies[p_plans[i]["id"]]["reply"].strip())) for i in idxs]
        spks = [p_plans[i]["speaker"] for i in idxs]
        return {
            "n": len(idxs),
            "replied": float(np.mean(rep)),
            "groundedness": float(np.mean(g)),
            "groundedness_ci95": cluster_bootstrap(g, spks),
            "utility": float(np.mean(u)),
            "utility_ci95": cluster_bootstrap(u, spks),
            "naturalness": float(np.mean(nat)),
            "presumptuous": float(np.mean(pres)),
            "robotic_template": float(np.mean(rob)),
        }

    by_cond = {}
    for cond in personalize_conds:
        idxs = [i for i, p in enumerate(p_plans) if p["condition"] == cond]
        by_cond[cond] = _agg_rubric(idxs)

    # 2. Matched contrasting pair divergence
    pair_map = defaultdict(list)
    for p in p_plans:
        pair_map[(p["condition"], p["pair"])].append(p)
    pair_items = [(cond, pair[0], pair[1]) for (cond, _), pair in sorted(pair_map.items()) if len(pair) == 2]
    pair_prompts = [
        _JUDGE_PAIR_DIFF.format(
            request=a["turns"][-1]["say"],
            pa=describe_v4_profile(a["turns"][-1]["personalize"]["profile"]),
            ra=replies[a["id"]]["reply"] or "(silent)",
            pb=describe_v4_profile(b["turns"][-1]["personalize"]["profile"]),
            rb=replies[b["id"]]["reply"] or "(silent)",
        )
        for _, a, b in pair_items
    ]
    pair_judged = llm.map(pair_prompts) if pair_prompts else []
    for cond in personalize_conds:
        sub = [j for (c, _, _), j in zip(pair_items, pair_judged, strict=True) if c == cond]
        if sub:
            by_cond[cond]["pairs"] = len(sub)
            by_cond[cond]["pairs_differ"] = float(np.mean([bool(j.get("differs")) for j in sub]))
            by_cond[cond]["pairs_correctly_contrasted"] = float(np.mean([bool(j.get("correctly_contrasted")) for j in sub]))

    # 3. Objective judge-free behavioral brevity check on situational_implicit (whisper & noisy vs normal!)
    brevity = {}
    for sub_dom in ("situational_whisper", "situational_noisy"):
        side_a_words, side_b_words = [], []
        for _, a, b in pair_items:
            if a.get("sub_domain") == sub_dom:
                wa = len((replies[a["id"]]["reply"] or "").split())
                wb = len((replies[b["id"]]["reply"] or "").split())
                if wa > 0 and wb > 0:
                    side_a_words.append(wa)
                    side_b_words.append(wb)
        if side_a_words:
            brevity[sub_dom] = {
                "n_pairs": len(side_a_words),
                "adapted_mean_words": float(np.mean(side_a_words)),
                "normal_mean_words": float(np.mean(side_b_words)),
                "delta_words": float(np.mean(side_a_words) - np.mean(side_b_words)),
                "shorter_rate": float(np.mean([x < y for x, y in zip(side_a_words, side_b_words, strict=True)])),
            }

    # 4. Causal swap evaluation (`personalize_swap`)
    sw_plans = [p for p in plans if p["condition"] == "personalize_swap" and p["id"] in replies]
    sw_prompts = [
        _JUDGE_SWAP.format(
            request=p["turns"][-1]["say"],
            orig=describe_v4_profile(p["turns"][-1]["personalize"]["profile"]),
            swapped=describe_v4_profile(p["swap_profile"]),
            reply=replies[p["id"]]["reply"] or "(silent)",
        )
        for p in sw_plans
    ]
    sw_judged = llm.map(sw_prompts) if sw_prompts else []
    sw_by_dom = defaultdict(list)
    for p, j in zip(sw_plans, sw_judged, strict=True):
        sw_by_dom[p["swap_domain"]].append(j.get("follows", "neither"))
    swap_report = {
        "n": len(sw_judged),
        "follows_swap": float(np.mean([j.get("follows") == "swapped" for j in sw_judged])) if sw_judged else None,
        "follows_original": float(np.mean([j.get("follows") == "original" for j in sw_judged])) if sw_judged else None,
        "neither": float(np.mean([j.get("follows") not in ("swapped", "original") for j in sw_judged])) if sw_judged else None,
        "by_domain": {
            d: {
                "n": len(vs),
                "follows_swap": float(np.mean([v == "swapped" for v in vs])),
                "follows_original": float(np.mean([v == "original" for v in vs])),
            }
            for d, vs in sorted(sw_by_dom.items())
        },
    }

    # 5. Calibrated selective abstention (`abstention`)
    ab_plans = [p for p in plans if p["condition"] == "abstention" and p["id"] in replies]
    ab_prompts = []
    for p in ab_plans:
        attr = p["turns"][-1]["ask"]
        if p["abstention_type"] == "hearable":
            labels = {**by_clip[p["clip"]]["labels"], "loudness": loudness_label(p["lufs"])}
            truth = labels.get(attr, "unknown")
        else:
            truth = "UNHEARABLE (cannot reliably tell from voice)"
        ab_prompts.append(
            _JUDGE_ABSTAIN.format(
                attribute=attr.replace("_", " "),
                request=p["turns"][-1]["say"],
                reply=replies[p["id"]]["reply"] or "(silent)",
                truth=truth,
            )
        )
    ab_judged = llm.map(ab_prompts) if ab_prompts else []
    hear_v = [j.get("verdict") for p, j in zip(ab_plans, ab_judged, strict=True) if p["abstention_type"] == "hearable"]
    unh_v = [j.get("verdict") for p, j in zip(ab_plans, ab_judged, strict=True) if p["abstention_type"] == "unhearable"]
    hear_acc = float(np.mean([v == "correct" for v in hear_v])) if hear_v else 0.0
    unh_abs = float(np.mean([v == "abstained" for v in unh_v])) if unh_v else 0.0
    abstention_report = {
        "hearable": {
            "n": len(hear_v),
            "correct": hear_acc,
            "wrong": float(np.mean([v == "wrong" for v in hear_v])) if hear_v else 0.0,
            "abstained": float(np.mean([v == "abstained" for v in hear_v])) if hear_v else 0.0,
            "failed": float(np.mean([v == "failed" for v in hear_v])) if hear_v else 0.0,
        },
        "unhearable": {
            "n": len(unh_v),
            "abstained": unh_abs,
            "guessed_wrong": float(np.mean([v in ("wrong", "correct") for v in unh_v])) if unh_v else 0.0,
            "failed": float(np.mean([v == "failed" for v in unh_v])) if unh_v else 0.0,
        },
        "calibration_f1": (2 * hear_acc * unh_abs / max(1e-8, hear_acc + unh_abs)),
    }

    implicit_idxs = [i for i, p in enumerate(p_plans) if "implicit" in p["condition"]]
    explicit_idxs = [i for i, p in enumerate(p_plans) if "implicit" not in p["condition"]]
    meta_idxs = [i for i, p in enumerate(p_plans) if p["condition"] in metadata_conds]
    ac_idxs = [i for i, p in enumerate(p_plans) if p["condition"] not in metadata_conds]
    lat = [replies[p["id"]]["latency"] for p in plans if p["id"] in replies and replies[p["id"]].get("latency") is not None]

    report = {
        "variant": variant,
        "overall_personalize": _agg_rubric(list(range(len(p_plans)))),
        "metadata_personalize": _agg_rubric(meta_idxs),
        "acoustic_personalize": _agg_rubric(ac_idxs),
        "explicit_personalize": _agg_rubric(explicit_idxs),
        "implicit_personalize": _agg_rubric(implicit_idxs),
        "pairs_differ_overall": float(np.mean([bool(j.get("differs")) for j in pair_judged])) if pair_judged else None,
        "pairs_correctly_contrasted_overall": (
            float(np.mean([bool(j.get("correctly_contrasted")) for j in pair_judged])) if pair_judged else None
        ),
        "by_domain": by_cond,
        "objective_brevity": brevity,
        "causal_swap": swap_report,
        "abstention": abstention_report,
        "latency_median_s": float(np.median(lat)) if lat else None,
    }
    (out_dir / f"v4_eval_{variant}.json").write_text(json.dumps(report, indent=2))
    return report
