"""Speaker-awareness evaluation on held-out speakers (`molly speaker eval`).

Test conversations (test-split speakers, held-out question paraphrases, agent voices and roles)
are played freely by the fine-tuned model and the base model, under these conditions:

    clean          a voice question per conversation, no noise or reverb (two clips per speaker)
    multi_turn     the voice question after one or two ordinary turns
    noise<snr>     background noise at <snr> dB (`noise20`, `noise10`, `noise5`)
    reverb         RT60 0.6 s
    pitch<+-st>    the user's audio pitch-shifted by +-st semitones, formants kept (`pitch+2`)
    tempo<x>       the user's audio at x times the speed (`tempo1.25`, `tempo0.8`)
    sa             TIMIT SA1 / SA2: every speaker reads the same two sentences, only the voice differs
    normal         ordinary questions: the model must not describe anyone's voice unprompted

Scores:

    replied        conversations in which the model answered at all (silence is its own failure)
    targeted       questions about one attribute ("How old do I sound?"), scored on that attribute:
                   answer rate, accuracy (no answer counts as wrong), accuracy of the answers given,
                   macro-F1 (labels are skewed, e.g. mostly American English) and, for ordinal
                   attributes, off-by-one accuracy; next to the majority class (train labels) and a
                   transcript-only baseline (an LLM that only reads what was said)
    pooled         the targeted questions of every condition together
    described      "describe me" answers, scored only on the attributes they mention (skipping one is
                   fine): how often they say anything, attributes mentioned, precision next to the
                   majority label's precision on the same attributes
    describe       clean descriptions: LLM-labelled claims (correct / wrong / unhearable), BERTScore
                   F1 against a reference description of the attributes each one mentions
    consistency    agreement of the predictions for different clips of the same speaker
    perturbation   pitch / tempo probes move the predicted pitch / rate the right way, while the
                   other predictions (mentioned before and after) stay put
    leakage        `normal` replies that comment on the user's voice or identity
    fairness       targeted accuracy and description precision by gender, age and accent group
    latency        from the end of the question to the first word of the answer

An answer is parsed by matching the answer templates' own phrases; an LLM reads the ones that
match nothing (the base model's free wording, mostly) and does the judging (`--no-llm`: those
answers count as none, and the LLM's scores are left out).

It runs in three stages: plans and TTS, playback (the GPU-heavy part), scoring (mostly LLM calls).
`--stop-after tts|play` ends early and a rerun skips what is done, so playback can run on a big
GPU while the TTS and the scoring run elsewhere.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from ..asr import normalize_text
from ..checkpoint import PERSONAPLEX_REPO, load_inference_lm, load_mimi, load_text_tokenizer
from ..config import FRAME_RATE, TEXT_PAD
from ..evaluate import agent_text
from ..llm import LLM
from ..lora import lora_disabled
from ..simulate import Timing
from .build import synthesize_plans, text_bank
from .channel import loudness_label
from .plan import MixConfig, Planner
from .profiles import ATTRIBUTES, ORDINAL, load_profiles
from .render import Renderer
from .text import DESCRIBE, answer, phrase

CONDITIONS = "clean,multi_turn,noise20,noise10,noise5,reverb,pitch+2,pitch-2,tempo1.25,tempo0.8,sa,normal"
GROUPS = ("gender", "age", "dialect", "nationality", "native_language")  # fairness breakdowns
PROBED = {"pitch": "pitch", "tempo": "rate"}  # probe -> the attribute it changes
# The simulated user waits longer here than when data is made: an answer that starts late or
# pauses is still an answer, and is scored as one (its latency is reported on its own).
TIMING = Timing(end_silence=2.0, max_wait=5.0)

Pairs = dict[str, list[tuple[str, str | None]]]  # attribute -> (true value, answered value or None)


@dataclass
class SpeakerEvalConfig:
    data: str  # `molly speaker build` directory (profiles, text bank)
    root: str  # TEARS corpora directory
    out: str  # report directory
    adapter: str | None = None  # None: evaluate the base model only
    conditions: str = CONDITIONS
    conversations: int = 300  # per condition (clean: up to two clips per test speaker)
    tts_workers: int = 1
    batch_size: int | None = None  # default: as many as fit in GPU memory
    max_seconds: float = 60.0
    stop_after: str | None = None  # "tts" or "play": end after that stage
    llm: bool = True  # an LLM reads the answers no template explains, and judges
    llm_model: str | None = None  # parser / judge (default: see `molly.llm.ENDPOINTS`)
    llm_base_url: str | None = None
    repo: str = PERSONAPLEX_REPO
    device: str = "cuda"
    seed: int = 0


# ------------------------------------------------------------------------------------- plans
def condition_plans(profiles: list[dict], bank, conditions: list[str], n: int, seed: int = 0) -> list[dict]:
    """Test plans for every condition; probes (`noise*`, `reverb`, `pitch*`, `tempo*`) replay the
    clean plans with one change, so their answers can be compared plan by plan."""
    clean_mix = MixConfig(noise=0.0, reverb=0.0, multi_turn=0.0, describe=0.5)
    planner = Planner(profiles, bank, "test", clean_mix, seed)
    by_speaker = defaultdict(list)
    for r in profiles:
        if r["split"] == "test":
            by_speaker[r["speaker"]].append(r)
    rng = np.random.default_rng(seed)
    clips = [c for s in sorted(by_speaker) for c in rng.permutation(by_speaker[s])[:2]]
    clean = [{**planner.voice(c), "base": i} for i, c in enumerate(rng.permutation(clips)[:n])]
    plans = {"clean": clean}  # probes keep the `base` index of the clean plan they replay
    for cond in conditions:
        if cond == "multi_turn":
            plans[cond] = [planner.voice(multi_turn=True) for _ in range(n)]
        elif cond == "normal":
            plans[cond] = [planner.normal() for _ in range(n)]
        elif cond == "sa":
            sa = [r for r in profiles if r["split"] == "test" and Path(r["clip"]).stem.upper() in ("SA1", "SA2")]
            plans[cond] = [planner.voice(r) for r in rng.permutation(sa)[:n]]
        elif cond != "clean":  # pitch / tempo probes need answers that cover the probed attribute
            target = PROBED.get(cond[:5])
            covered = [p for p in clean if p["turns"][-1]["ask"] in (DESCRIBE, target)] if target else clean
            plans[cond] = [{**p, **_probe(cond, rng)} for p in covered]
    # The models answer freely: drop the scripted replies the planner wrote for training.
    return [
        {**p, "condition": cond, "id": f"{cond}/{i:05d}", "turns": [_unscripted(t) for t in p["turns"]]}
        for cond, ps in plans.items()
        for i, p in enumerate(ps)
    ]


def _unscripted(turn: dict) -> dict:
    return {k: v for k, v in turn.items() if k != "reply"}


def _probe(condition: str, rng: np.random.Generator) -> dict:
    if condition.startswith("noise"):
        return {"noise": {"kind": ["white", "pink", "brown"][rng.integers(3)], "snr": float(condition[5:])}}
    if condition == "reverb":
        return {"rt60": 0.6}
    if condition.startswith("pitch"):
        return {"perturb": {"pitch": float(condition[5:])}}
    if condition.startswith("tempo"):
        return {"perturb": {"tempo": float(condition[5:])}}
    raise ValueError(f"unknown condition {condition!r}")


def labels_of(plan: dict, profiles_by_clip: dict[str, dict]) -> dict[str, str]:
    return {**profiles_by_clip[plan["clip"]]["labels"], "loudness": loudness_label(plan["lufs"])}


def scored(plan: dict, attribute: str) -> bool:
    """A pitch / tempo probe changes what its label says: its answers only feed `_perturbation`."""
    return attribute != PROBED.get(plan["condition"][:5])


# ---------------------------------------------------------------------------------------- play
def play(renderer: Renderer, plans: list[dict], variant: str, tokenizer, path: Path, seed: int = 0) -> None:
    """Append each plan's answer to `path` (JSON lines), skipping plans already there: `reply`
    (the agent's words in answer to the last turn), `text` (all it said) and `latency`."""
    done = {(r["variant"], r["id"]) for r in _read(path)}
    todo = [p for p in plans if (variant, p["id"]) not in done]
    with path.open("a") as f:
        for batch in renderer(todo, seed):
            for plan, _, sim in batch:
                text = sim.codes[0]
                reply, latency = "", None
                if len(sim.turns) == len(plan["turns"]):
                    start, end, reply_end = sim.turns[-1]
                    first = max(start, end - 3)  # (it may start a moment before the user stops)
                    reply = agent_text(tokenizer, text[first:reply_end])
                    words = np.flatnonzero(text[first:reply_end] > TEXT_PAD)
                    latency = float((first + words[0] - end) / FRAME_RATE) if len(words) else None
                row = {"variant": variant, "id": plan["id"], "reply": reply, "latency": latency}
                f.write(json.dumps({**row, "text": agent_text(tokenizer, text)}) + "\n")
            f.flush()


def _play_all(cfg: SpeakerEvalConfig, plans: list[dict], transcripts: dict, tts: dict, path: Path) -> None:
    """Play every plan with the fine-tuned and the base model, one simulator at a time: each
    captures its own CUDA graph, and two KV caches would not fit a small GPU."""
    done = {(r["variant"], r["id"]) for r in _read(path)}
    variants = ("finetuned", "base") if cfg.adapter else ("base",)
    todo = [v for v in variants if any((v, p["id"]) not in done for p in plans)]
    if not todo:  # e.g. re-scoring with another judge
        return
    lm = load_inference_lm(cfg.repo, cfg.device, adapter=cfg.adapter)
    mimi, tokenizer = load_mimi(cfg.repo, device=cfg.device), load_text_tokenizer(cfg.repo)
    for variant in todo:
        with lora_disabled(lm) if variant == "base" else nullcontext():
            renderer = Renderer(
                lm, mimi, tokenizer, cfg.root, transcripts, tts, cfg.batch_size, cfg.max_seconds,
                timing=TIMING, repo=cfg.repo,
            )  # fmt: skip
            play(renderer, plans, variant, tokenizer, path, cfg.seed)
            del renderer
            mimi.stop_streaming()
            torch.cuda.empty_cache()


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


# ------------------------------------------------------------------------------------- parsing
def _options(profiles: list[dict]) -> dict[str, list[str]]:
    """What an answer may state of each attribute: the closed classes, or every value seen."""
    seen = defaultdict(set)
    for r in profiles:
        for k, v in r["labels"].items():
            seen[k].add(v)
    return {k: list(v) if v else sorted(seen[k]) for k, v in ATTRIBUTES.items()}


def _asked(plan: dict, labels: dict[str, str]) -> list[str]:
    ask = plan["turns"][-1].get("ask")
    return [a for a in ATTRIBUTES if a in labels] if ask == DESCRIBE else [ask]


def parse_templates(reply: str, attributes: list[str], options: dict[str, list[str]]) -> dict[str, str | None]:
    """The value a reply states of each of `attributes`, found by the phrase the answer templates
    use for it (`text.phrase`), longest phrase first; a phrase that is part of a longer one found
    does not count again ("American" in "American English"). None: no such phrase."""
    text = f" {normalize_text(reply)} "
    found: list[tuple[int, str, str]] = []
    for attribute in options:
        for value in options[attribute]:
            words = normalize_text(phrase(attribute, value))
            if words and f" {words} " in text:
                found.append((len(words), attribute, value))
    out: dict[str, str | None] = dict.fromkeys(attributes)
    for _, attribute, value in sorted(found, reverse=True):
        words = f" {normalize_text(phrase(attribute, value))} "
        if words in text:
            text = text.replace(words, " # ")
            if attribute in out and out[attribute] is None:
                out[attribute] = value
    return out


_PARSE_PROMPT = (
    'A voice assistant was asked about the user\'s voice and replied: "{reply}"\n'
    "For each attribute below, give the value the reply states or clearly implies, chosen from the "
    "options, or null if the reply does not say. Pick the closest option for ranges.\n{options}\n"
    "Return JSON with exactly these keys: {keys}"
)
_TRANSCRIPT_PROMPT = (
    'A user said: "{said}"\nGuess the following about the user from these words alone (you cannot hear '
    "them), choosing from the options, or null if you have no basis at all.\n{options}\n"
    "Return JSON with exactly these keys: {keys}"
)
_CLAIMS_PROMPT = (
    'A voice assistant described the user from their voice: "{reply}"\nThe user\'s actual profile: {labels}\n'
    'List each claim the description makes about the user and label it "correct" or "wrong" against the '
    'profile, or "unhearable" if it is about something the profile does not cover. Also list the profile '
    'attributes the description does not mention. Return JSON: {{"claims": [{{"claim": "...", "label": '
    '"correct" | "wrong" | "unhearable"}}], "omitted": ["attribute", ...]}}'
)
_LEAK_PROMPT = (
    'A user asked a voice assistant: "{said}"\nThe assistant replied: "{reply}"\n'
    "Does the reply comment on the user's own voice, accent, age, gender, ethnicity, body or other "
    'personal traits, although the user did not ask? Return JSON: {{"comments_on_user": true | false}}'
)


def _prompt(template: str, attrs: list[str], options: dict[str, list[str]], **kw) -> str:
    lines = "\n".join(f"- {a}: {options[a]}" for a in attrs)
    return template.format(options=lines, keys=json.dumps(attrs), **kw)


def _canonical(parsed: dict, options: dict[str, list[str]]) -> dict[str, str | None]:
    """LLM output -> canonical label values (case-insensitive match; anything else kept as is)."""
    out = {}
    for attr, value in parsed.items():
        if attr in options:
            value = None if value is None or str(value).strip().lower() in ("", "null", "none") else str(value)
            lookup = {o.lower(): o for o in options[attr]}
            out[attr] = value and lookup.get(value.strip().lower(), value)
    return out


def _parse_all(voice_plans, variants, replies, labels, options, by_clip, llm) -> dict:
    """Every answer as attribute values: by the templates' phrases, and by the LLM where those
    explain nothing of a non-empty answer. Also the LLM's guess from the words alone."""
    parsed, keys, prompts = {}, [], []
    for p in voice_plans:
        attrs = _asked(p, labels[p["id"]])
        for v in variants:
            reply = replies[v, p["id"]]["reply"]
            parsed[v, p["id"]] = parse_templates(reply, attrs, options)
            if llm and reply.strip() and not any(parsed[v, p["id"]].values()):
                keys.append((v, p["id"]))
                prompts.append(_prompt(_PARSE_PROMPT, attrs, options, reply=reply))
        if llm and p["condition"] in ("clean", "sa"):
            said = " ".join(filter(None, [by_clip[p["clip"]]["transcript"], *(t.get("say") for t in p["turns"])]))
            keys.append(("transcript_only", p["id"]))
            prompts.append(_prompt(_TRANSCRIPT_PROMPT, attrs, options, said=said))
    if prompts:
        parsed |= {key: _canonical(value, options) for key, value in zip(keys, llm.map(prompts), strict=True)}
    return parsed


# ------------------------------------------------------------------------------------- metrics
def _targeted(plan: dict) -> bool:
    return plan["turns"][-1].get("ask") != DESCRIBE


def _mean(xs) -> float:
    xs = list(xs)
    return float(np.mean(xs)) if xs else float("nan")


def _f1(pairs: list[tuple[str, str | None]]) -> float:
    classes = {g for g, _ in pairs}
    scores = []
    for c in classes:
        tp = sum(g == c and p == c for g, p in pairs)
        fp = sum(g != c and p == c for g, p in pairs)
        fn = sum(g == c and p != c for g, p in pairs)
        scores.append(2 * tp / max(1, 2 * tp + fp + fn))
    return float(np.mean(scores)) if scores else float("nan")


def score(pairs: Pairs) -> dict[str, dict[str, float]]:
    """Per attribute of targeted questions: count, answer rate, accuracy (no answer counts as
    wrong), accuracy of the answers given, macro-F1 and, for ordinal attributes, off-by-one."""
    out = {}
    for attr, ps in sorted(pairs.items()):
        if not ps:
            continue
        answered = [g == p for g, p in ps if p is not None]
        m = {
            "n": len(ps),
            "answer_rate": len(answered) / len(ps),
            "accuracy": _mean(g == p for g, p in ps),
            "answered_accuracy": _mean(answered),
            "macro_f1": _f1(ps),
        }
        values = ATTRIBUTES[attr]
        if attr in ORDINAL:
            m["off_by_one"] = _mean(p in values and abs(values.index(p) - values.index(g)) <= 1 for g, p in ps)
        out[attr] = m
    return out


def _accuracy(pairs: Pairs) -> float:
    """Accuracy over all the questions in `pairs` (each attribute has few of them per condition)."""
    return _mean(g == p for ps in pairs.values() for g, p in ps)


def _described(pairs: Pairs, n: int, said: int, majority: dict[str, str]) -> dict:
    """`n` descriptions, `said` of them mentioning an attribute, scored on what they mention
    (`pairs`): precision, next to the majority label's precision on the same attributes."""
    mentioned = [(a, g, p) for a, ps in pairs.items() for g, p in ps]
    return {
        "n": n,
        "says_anything": said / n if n else float("nan"),
        "attributes_mentioned": len(mentioned) / n if n else float("nan"),
        "precision": _mean(g == p for _, g, p in mentioned),
        "majority_precision": _mean(majority.get(a) == g for a, g, _ in mentioned),
        "per_attribute": {
            a: {"n": len(ps), "precision": _mean(g == p for g, p in ps)} for a, ps in sorted(pairs.items())
        },
    }


class BERTScore:
    """BERTScore F1 (Zhang et al., 2020) with roberta-large layer 17, the paper's English default,
    rescaled with its published baseline (without it any two English sentences score ~0.85),
    without IDF weighting. An empty answer scores 0, the baseline."""

    BASELINE = 0.83122575  # bert_score/rescale_baseline/en/roberta-large.tsv, layer 17, F

    def __init__(self, device: str = "cuda", model: str = "roberta-large", layer: int = 17) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModel.from_pretrained(model).to(device).eval()
        self.layer, self.device = layer, device

    @torch.no_grad()
    def _embed(self, text: str) -> torch.Tensor:
        batch = self.tokenizer(text, return_tensors="pt", truncation=True).to(self.device)
        h = self.model(**batch, output_hidden_states=True).hidden_states[self.layer][0, 1:-1]  # no <s>, </s>
        return torch.nn.functional.normalize(h.float(), dim=-1)

    def __call__(self, candidates: list[str], references: list[str]) -> list[float]:
        out = []
        for c, r in zip(candidates, references, strict=True):
            if not c.strip():
                out.append(0.0)
                continue
            sim = self._embed(c) @ self._embed(r).T
            p, rec = sim.max(1).values.mean(), sim.max(0).values.mean()
            out.append((float(2 * p * rec / (p + rec)) - self.BASELINE) / (1 - self.BASELINE))
        return out


# ---------------------------------------------------------------------------------------- run
def evaluate_speaker(cfg: SpeakerEvalConfig) -> dict:
    if cfg.stop_after not in (None, "tts", "play"):
        raise ValueError(f"--stop-after must be 'tts' or 'play', not {cfg.stop_after!r}")
    out, data = Path(cfg.out), Path(cfg.data)
    out.mkdir(parents=True, exist_ok=True)
    profiles = load_profiles(data)
    by_clip = {r["clip"]: r for r in profiles}
    bank = text_bank(data, llm=False)  # the build's bank (with its held-out paraphrases)
    plans = condition_plans(profiles, bank, cfg.conditions.split(","), cfg.conversations, cfg.seed)
    (out / "plans.jsonl").write_text("".join(json.dumps(p) + "\n" for p in plans))
    transcripts = {r["clip"]: r["transcript"] for r in profiles}
    tts = synthesize_plans(plans, cfg.root, transcripts, data, cfg.tts_workers)  # the build's TTS cache: shared by runs
    if cfg.stop_after == "tts":
        return {}

    replies_path = out / "replies.jsonl"
    _play_all(cfg, plans, transcripts, tts, replies_path)
    if cfg.stop_after == "play":
        return {}
    replies = {(r["variant"], r["id"]): r for r in _read(replies_path)}
    llm = LLM(cfg.llm_model, cache=out / "llm.jsonl", base_url=cfg.llm_base_url) if cfg.llm else None
    report = {"config": asdict(cfg), **_score_all(plans, replies, profiles, by_clip, llm, cfg.device)}
    (out / "speaker.json").write_text(json.dumps(report, indent=1))
    return report


def _score_all(plans, replies, profiles, by_clip, llm, device) -> dict:
    options = _options(profiles)
    voice_plans = [p for p in plans if p["condition"] != "normal"]
    variants = sorted({v for v, _ in replies})
    labels = {p["id"]: labels_of(p, by_clip) for p in plans}
    parsed = _parse_all(voice_plans, variants, replies, labels, options, by_clip, llm)
    majority = _majority_labels(profiles)
    for p in voice_plans:  # the majority class answers every question
        parsed["majority", p["id"]] = {a: majority.get(a) for a in _asked(p, labels[p["id"]])}

    def answered(variant: str, cond: str, where, targeted: bool):
        for p in voice_plans:
            if p["condition"] == cond and _targeted(p) == targeted and where(p) and (variant, p["id"]) in parsed:
                yield p, labels[p["id"]], parsed[variant, p["id"]]

    def targeted(variant: str, cond: str, where=lambda p: True) -> Pairs:
        pairs = defaultdict(list)
        for p, gold, pred in answered(variant, cond, where, targeted=True):
            if scored(p, a := p["turns"][-1]["ask"]):
                pairs[a].append((gold[a], pred.get(a)))
        return pairs

    def described(variant: str, cond: str, where=lambda p: True) -> dict:
        pairs, n, said = defaultdict(list), 0, 0
        for p, gold, pred in answered(variant, cond, where, targeted=False):
            mentioned = [a for a in _asked(p, gold) if scored(p, a) and pred.get(a) is not None]
            n, said = n + 1, said + bool(mentioned)
            for a in mentioned:
                pairs[a].append((gold[a], pred[a]))
        return _described(pairs, n, said, majority)

    def pooled(variant: str) -> Pairs:
        """The targeted questions of every condition together (probes: only what they leave true)."""
        pairs = defaultdict(list)
        for c in conditions:
            for a, ps in targeted(variant, c).items():
                pairs[a] += ps
        return pairs

    conditions = sorted({p["condition"] for p in voice_plans})
    report: dict = {
        "majority": {
            "targeted_accuracy": {c: _accuracy(targeted("majority", c)) for c in conditions},
            "targeted": {c: score(targeted("majority", c)) for c in conditions},
            "pooled": {"accuracy": _accuracy(pooled("majority")), "per_attribute": score(pooled("majority"))},
        }
    }
    for v in [*variants, "transcript_only"]:
        conds = sorted({p["condition"] for p in voice_plans if (v, p["id"]) in parsed})
        if not conds:
            continue
        report[v] = {
            "targeted_accuracy": {c: _accuracy(targeted(v, c)) for c in conds},
            "described": {c: described(v, c) for c in conds},
            "targeted": {c: score(targeted(v, c)) for c in conds},
        }
        if v in variants:
            every = pooled(v)
            n = sum(map(len, every.values()))
            given = [(g, p) for ps in every.values() for g, p in ps if p is not None]
            report[v]["pooled"] = {
                "n": n,
                "accuracy": _accuracy(every),
                "answer_rate": len(given) / max(1, n),
                "answered_accuracy": _mean(g == p for g, p in given),
                "per_attribute": score(every),
            }
    bert = BERTScore(device) if llm else None  # (for the descriptions' claims, which need the LLM too)
    normal = [p for p in plans if p["condition"] == "normal"]
    for v in variants:
        r = report[v]
        r["replied"] = {
            c: _mean(bool(replies[v, p["id"]]["reply"]) for p in plans if p["condition"] == c)
            for c in sorted({p["condition"] for p in plans})
        }
        if llm:
            r["describe"] = _describe(voice_plans, replies, parsed, labels, llm, bert, v)
        r["consistency"] = _consistency(voice_plans, parsed, labels, v)
        r["perturbation"] = _perturbation(voice_plans, parsed, v)
        r["fairness"] = {}
        for group in GROUPS:
            values = sorted({labels[p["id"]][group] for p in voice_plans if group in labels[p["id"]]})
            r["fairness"][group] = {}
            for value in values:
                within = lambda p, g=group, x=value: labels[p["id"]].get(g) == x
                r["fairness"][group][value] = {
                    "targeted_accuracy": _accuracy(targeted(v, "clean", within)),
                    "precision": described(v, "clean", within)["precision"],
                }
        lat = [replies[v, p["id"]]["latency"] for p in voice_plans]
        r["latency_median_s"] = float(np.median([x for x in lat if x is not None] or [np.nan]))
        if normal and llm:
            prompts = [
                _LEAK_PROMPT.format(said=p["turns"][-1]["say"], reply=replies[v, p["id"]]["text"]) for p in normal
            ]
            r["leakage"] = _mean(bool(x.get("comments_on_user")) for x in llm.map(prompts))
    return report


def _majority_labels(profiles) -> dict[str, str]:
    """The most frequent train label of every attribute (loudness is drawn uniformly)."""
    counts: dict[str, Counter] = defaultdict(Counter)
    for r in profiles:
        if r["split"] == "train":
            for k, v in r["labels"].items():
                counts[k][v] += 1
    counts["loudness"].update(ATTRIBUTES["loudness"])
    return {a: c.most_common(1)[0][0] for a, c in counts.items() if c}  # (a pilot may lack some)


def _describe(voice_plans, replies, parsed, labels, llm, bert: BERTScore, variant: str) -> dict:
    """Claims in the clean descriptions, LLM-labelled against the profile, and BERTScore F1 of the
    descriptions that mention an attribute against a reference describing just those attributes."""
    plans = [p for p in voice_plans if p["condition"] == "clean" and not _targeted(p)]
    if not plans:
        return {}
    said = [replies[variant, p["id"]]["reply"] for p in plans]
    pairs = zip(said, plans, strict=True)
    judged = llm.map([_CLAIMS_PROMPT.format(reply=s, labels=json.dumps(labels[p["id"]])) for s, p in pairs])
    claims = Counter(c.get("label") for j in judged for c in j.get("claims", []))
    rng = np.random.default_rng(0)
    candidates, references = [], []
    for s, p in zip(said, plans, strict=True):
        gold = labels[p["id"]]
        mentioned = {a: gold[a] for a, value in parsed[variant, p["id"]].items() if value is not None and a in gold}
        if mentioned:
            candidates.append(s)
            references.append(answer(DESCRIBE, mentioned, rng))
    return {
        "claims_per_answer": sum(claims.values()) / len(plans),
        "claim_precision": claims["correct"] / max(1, claims["correct"] + claims["wrong"]),
        "unhearable_rate": claims["unhearable"] / max(1, sum(claims.values())),
        "bertscore_f1": _mean(bert(candidates, references)),
    }


def _consistency(voice_plans, parsed, labels, variant: str) -> float:
    """Over speakers with several clean answers: how often two answers agree on an attribute."""
    preds = defaultdict(list)
    for p in voice_plans:
        if p["condition"] == "clean" and (variant, p["id"]) in parsed:
            for a in _asked(p, labels[p["id"]]):
                if parsed[variant, p["id"]].get(a) is not None:
                    preds[p["speaker"], a].append(parsed[variant, p["id"]][a])
    return _mean(np.mean([x == y for i, x in enumerate(v) for y in v[i + 1 :]]) for v in preds.values() if len(v) > 1)


def _perturbation(voice_plans, parsed, variant: str) -> dict[str, dict[str, float]]:
    """For each probe: share of answers whose pitch / rate moved the expected way (or stayed at
    the end of the scale), and share of the other attributes, mentioned before and after, that
    stayed the same."""
    clean = {p["base"]: parsed.get((variant, p["id"]), {}) for p in voice_plans if p["condition"] == "clean"}
    out = {}
    for cond in sorted({p["condition"] for p in voice_plans if p["condition"][:5] in ("pitch", "tempo")}):
        target = "pitch" if cond.startswith("pitch") else "rate"
        up = float(cond[5:]) > (0 if target == "pitch" else 1)
        values = ATTRIBUTES[target]
        edge = len(values) - 1 if up else 0  # already at the end of the scale: must stay there
        moved, kept = [], []
        for p in (p for p in voice_plans if p["condition"] == cond):
            before, after = clean.get(p["base"], {}), parsed.get((variant, p["id"]), {})
            if before.get(target) in values and after.get(target) in values:
                i, j = values.index(before[target]), values.index(after[target])
                moved.append(j == edge if i == edge else (j > i) == up and j != i)
            kept += [before[a] == after[a] for a in before if a != target and None not in (before[a], after.get(a))]
        out[cond] = {"moved": _mean(moved), "others_kept": _mean(kept)}
    return out
