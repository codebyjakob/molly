"""Zero-shot held-out expressiveness (`zeroshot`, n=75) gold extraction and LLM scoring.

`expressiveness` (monotone / moderate / lively, from F0 IQR in semitones against training tertiles)
was strictly excluded from all Voice-V3 and Voice-V4 training dialogues (blocklist-verified = 0 hits).
Every Pillar-1 (`v3`) playback already includes 75 held-out `zeroshot/*` turns.

Usage:
  1. On a machine with `data/clips_root` unpacked (takes ~5s):
       python scripts/score_zeroshot_v3.py --extract-gold --clips-root data/clips_root \
           --out data/voice-v3/eval/zeroshot_gold.json
  2. Locally (uses DeepSeek v4.1 Flash 1017 on Vertex AI, cached):
       python scripts/score_zeroshot_v3.py --score --gold data/voice-v3/eval/zeroshot_gold.json
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

os.environ.setdefault("MOLLY_LLM_ENDPOINT", "GOOGLE_CLOUD_PROJECT")
os.environ.setdefault("GOOGLE_CLOUD_PROJECT", "YOUR_GCP_PROJECT")
os.environ.setdefault("MOLLY_LLM_MODEL", "deepseek-ai/deepseek-v4.1-flash-1017-maas")
os.environ.setdefault("MOLLY_LLM_BUDGET", "18.0")

_JUDGE_ZEROSHOT = (
    'A user asked a voice assistant about their vocal expressiveness / pitch variation: "{said}"\n'
    'The assistant replied: "{reply}"\n'
    "Classify what the reply says about the user's vocal expressiveness / intonation:\n"
    '- "monotone": describes pitch as flat, monotone, even, unexpressive, or lacking pitch movement\n'
    '- "moderate": describes pitch variation as natural, moderate, average, or balanced\n'
    '- "lively": describes voice/intonation as lively, expressive, animated, dynamic, or moving up and down a lot\n'
    '- "declined": addresses expressiveness/intonation but says it cannot tell or will not guess\n'
    '- "other_trait": ignores expressiveness and only comments on another trait (e.g. pitch level, gender, speed, volume)\n'
    '- "off_topic": does not address the question at all (or silent)\n'
    'Return JSON: {{"verdict": "monotone" | "moderate" | "lively" | "declined" | "other_trait" | "off_topic"}}'
)


def measure_f0_iqr_st(wav_path: Path) -> float | None:
    """Measure clip F0 IQR in semitones using Molly's exact YIN frame_descriptors."""
    from molly.audio import load_audio
    from molly.voice.physics import OCTAVE_FOLD, VOICED, frame_descriptors
    from molly.voice.vad import FRAME, RATE

    wav = load_audio(wav_path, sample_rate=RATE, mono=True)
    n_frames = len(wav) // FRAME
    if n_frames < 2:
        return None
    frames = wav[: n_frames * FRAME].reshape(n_frames, FRAME)
    desc = frame_descriptors(frames)
    f0, aper = desc[:, 9:12].ravel(), desc[:, 12:15].ravel()
    voiced = aper < VOICED
    if int(voiced.sum()) < 5:
        return None
    st = 12.0 * np.log2(f0[voiced] / 100.0)
    med = float(np.median(st))
    st = np.where(st - med > OCTAVE_FOLD, st - 12.0, np.where(med - st > OCTAVE_FOLD, st + 12.0, st))
    q25, q75 = np.percentile(st, [25, 75])
    return float(q75 - q25)


def extract_gold(clips_root: Path, plans_path: Path, profiles_path: Path, out_path: Path, n_train_ref: int = 600) -> None:
    from molly.speaker.corpora import clip_path

    rng = np.random.default_rng(0)
    train_clips, all_clips = [], []
    if profiles_path.exists():
        for ln in profiles_path.read_text().splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            all_clips.append(r["clip"])
            if r.get("split") == "train":
                train_clips.append(r["clip"])
    rng.shuffle(train_clips)
    rng.shuffle(all_clips)
    ref_iqrs = []
    for pool in (train_clips, all_clips):
        for rel in pool:
            p = clip_path(clips_root, rel)
            if not p.exists():
                p = clips_root / rel
            if not p.exists():
                continue
            val = measure_f0_iqr_st(p)
            if val is not None:
                ref_iqrs.append(val)
            if len(ref_iqrs) >= n_train_ref:
                break
        if len(ref_iqrs) >= 50:
            break
    plans = [json.loads(ln) for ln in plans_path.read_text().splitlines() if ln.strip()]
    zs = [p for p in plans if p.get("condition") == "zeroshot"]
    if len(ref_iqrs) < 20:
        # Final fallback: measure all existing flac/wav clips inside clips_root
        cands = list(clips_root.rglob("*.flac")) + list(clips_root.rglob("*.wav"))
        rng.shuffle(cands)
        for wav_p in cands[:n_train_ref]:
            val = measure_f0_iqr_st(wav_p)
            if val is not None:
                ref_iqrs.append(val)
    lo, hi = (float(x) for x in np.percentile(ref_iqrs, [33.333, 66.667]))
    items = {}
    for p in zs:
        wav_p = clip_path(clips_root, p["clip"])
        if not wav_p.exists():
            wav_p = clips_root / p["clip"]
        iqr = measure_f0_iqr_st(wav_p) if wav_p.exists() else None
        if iqr is None:
            label = None
        elif iqr < lo:
            label = "monotone"
        elif iqr > hi:
            label = "lively"
        else:
            label = "moderate"
        items[p["id"]] = {
            "id": p["id"],
            "speaker": p["speaker"],
            "clip": p["clip"],
            "say": p["turns"][-1]["say"],
            "f0_iqr_st": iqr,
            "gold": label,
        }
    out = {
        "ref_n": len(ref_iqrs),
        "iqr_edges_st": [round(lo, 4), round(hi, 4)],
        "counts": dict(Counter(v["gold"] for v in items.values())),
        "items": items,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Wrote {out_path}: edges={[round(lo, 3), round(hi, 3)]}, counts={out['counts']}", flush=True)


def score_models(gold_path: Path, eval_root: Path, out_path: Path, llm_workers: int = 12) -> None:
    from molly.llm import LLM

    gold_data = json.loads(gold_path.read_text())
    items = {k: v for k, v in gold_data["items"].items() if v.get("gold") in ("monotone", "moderate", "lively")}
    llm = LLM(cache=out_path.with_suffix(".llm.jsonl"), workers=llm_workers)

    targets: list[tuple[str, Path, str]] = []
    s0_rep = eval_root / "speaker_kv_m8_s0/v3/replies.jsonl"
    if s0_rep.exists():
        targets.append(("base", s0_rep, "base"))
    for d in sorted(eval_root.iterdir()):
        rep = d / "v3/replies.jsonl"
        if d.is_dir() and rep.exists():
            targets.append((d.name, rep, "finetuned"))

    summary = {"iqr_edges_st": gold_data["iqr_edges_st"], "n_gold": len(items), "models": {}}
    order = {"monotone": 0, "moderate": 1, "lively": 2}
    for name, rep_path, variant in targets:
        reps = {}
        for ln in rep_path.read_text().splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("variant") == variant and r["id"] in items:
                reps[r["id"]] = r.get("reply", "")
        if len(reps) < 50:
            continue
        ids = sorted(reps)
        prompts = []
        prompt_ids = []
        verdicts = {}
        for pid in ids:
            if not reps[pid].strip():
                verdicts[pid] = "off_topic"
            else:
                prompt_ids.append(pid)
                prompts.append(_JUDGE_ZEROSHOT.format(said=items[pid]["say"], reply=reps[pid]))
        if prompts:
            for pid, res in zip(prompt_ids, llm.map(prompts), strict=True):
                verdicts[pid] = res.get("verdict", "off_topic")

        n = len(ids)
        ans = [pid for pid in ids if verdicts[pid] in order]
        cor = [pid for pid in ans if verdicts[pid] == items[pid]["gold"]]
        dec = [pid for pid in ids if verdicts[pid] == "declined"]
        ot = [pid for pid in ids if verdicts[pid] == "other_trait"]
        # Directional accuracy on extreme classes (monotone vs lively, ignoring moderate)
        ext_ans = [pid for pid in ans if items[pid]["gold"] in ("monotone", "lively") and verdicts[pid] in ("monotone", "lively")]
        ext_cor = [pid for pid in ext_ans if verdicts[pid] == items[pid]["gold"]]
        # Ordinal correlation (Spearman / sign agreement) on answered items
        if len(ans) >= 5:
            g_arr = np.array([items[pid]["f0_iqr_st"] for pid in ans], dtype=float)
            p_arr = np.array([order[verdicts[pid]] for pid in ans], dtype=float)
            corr = float(np.corrcoef(g_arr, p_arr)[0, 1]) if np.std(p_arr) > 0 else 0.0
        else:
            corr = None
        summary["models"][name] = {
            "n": n,
            "answer_rate": round(len(ans) / n, 4),
            "answered_acc": round(len(cor) / len(ans), 4) if ans else None,
            "overall_acc": round(len(cor) / n, 4),
            "extreme_binary_acc": round(len(ext_cor) / len(ext_ans), 4) if ext_ans else None,
            "extreme_n": len(ext_ans),
            "f0_iqr_corr": round(corr, 4) if corr is not None else None,
            "declined": round(len(dec) / n, 4),
            "other_trait": round(len(ot) / n, 4),
            "verdict_counts": dict(Counter(verdicts.values())),
        }
        m = summary["models"][name]
        print(
            f"  {name:22s} | ansRate={m['answer_rate']:.2f} ansAcc={m['answered_acc'] or 0:.3f} "
            f"extAcc={m['extreme_binary_acc'] or 0:.3f}(n={m['extreme_n']}) corr={m['f0_iqr_corr']} "
            f"dec={m['declined']:.2f} ot={m['other_trait']:.2f}",
            flush=True,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract-gold", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--clips-root", default="data/clips_root")
    ap.add_argument("--plans", default="data/voice-v3/eval/plans.jsonl")
    ap.add_argument("--profiles", default="data/voice-v4/profiles.jsonl")
    ap.add_argument("--gold", default="data/voice-v3/eval/zeroshot_gold.json")
    ap.add_argument("--eval-root", default="runs/voice-v4/eval_v2")
    ap.add_argument("--out", default="runs/voice-v4/zeroshot_expressiveness.json")
    ap.add_argument("--llm-workers", type=int, default=12)
    args = ap.parse_args()

    if args.extract_gold:
        extract_gold(Path(args.clips_root), Path(args.plans), Path(args.profiles), Path(args.gold))
    if args.score:
        score_models(Path(args.gold), Path(args.eval_root), Path(args.out), args.llm_workers)


if __name__ == "__main__":
    main()
