"""ACL-grade statistical analysis, speaker-clustered paired bootstrap CIs & p-values,
mechanistic routing summaries, teacher-forced diagnostics, and qualitative side-by-side
transcripts for Molly Voice-V4 (0 LLM API calls — reads cached judgments directly)."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from molly.speaker.channel import loudness_label
from molly.speaker.profiles import load_profiles
from molly.speaker.v4 import (
    _JUDGE_ABSTAIN,
    _JUDGE_PAIR_DIFF,
    _JUDGE_PERSONALIZE,
    _JUDGE_SWAP,
    describe_v4_profile,
)

EVAL_V2 = Path("runs/voice-v4/eval_v2")
EVAL_V1 = Path("runs/voice-v4/eval")
MATRIX_V2 = Path("runs/voice-v4/matrix_v2")
DATA_V4 = Path("data/voice-v4")
V4_PLANS = DATA_V4 / "eval/plans.jsonl"

ACOUSTIC_ATTRS = {"gender", "pitch", "rate", "loudness"}
NON_INTERVENTION_CONDS = {
    "clean", "balanced", "sa", "multi_turn",
    "lufs-18", "lufs-27", "lufs-36", "pitch+2", "pitch-2",
    "noise5", "noise10", "noise20", "reverb",
}
PERSONALIZE_CONDS = (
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
METADATA_CONDS = {"age_lifestage", "gender_physiology", "accent_locale"}
JUDGE_MODELS = (
    "deepseek-ai/deepseek-v4.1-flash-1017-maas",
    "deepseek-ai/deepseek-v4.1-flash-maas",
)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def _llm_key(model: str, prompt: str, system: str | None = None, temp: float | None = None, variant: int = 0) -> str:
    return hashlib.sha1(json.dumps([model, system, prompt, temp, variant]).encode()).hexdigest()


def _lookup_cache(cache: dict[str, dict], prompt: str) -> dict:
    for model in JUDGE_MODELS:
        k = _llm_key(model, prompt)
        if k in cache:
            return cache[k]
    return {}


def _v3_row_score(outcome: str) -> float:
    if outcome == "correct":
        return 1.0
    if outcome == "declined":
        return 0.0
    return -1.0


def load_v3_outcomes(path: Path, variant: str = "finetuned") -> dict[str, dict]:
    out = {}
    for r in _read_jsonl(path):
        if r.get("variant") == variant and r.get("condition") in NON_INTERVENTION_CONDS:
            out[f"{r['id']}::{r['attribute']}"] = r
    return out


def speaker_clustered_paired_bootstrap(
    rows_a: dict[str, dict],
    rows_b: dict[str, dict],
    score_fn,
    cluster_key: str = "speaker",
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """Two-sided cluster-paired bootstrap for delta = mean(A) - mean(B)."""
    keys = sorted(set(rows_a) & set(rows_b))
    by_cl: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for k in keys:
        cl = str(rows_a[k][cluster_key])
        by_cl[cl].append((float(score_fn(rows_a[k])), float(score_fn(rows_b[k]))))
    clusters = sorted(by_cl)
    if not clusters:
        return {"n": 0, "n_clusters": 0, "mean_a": None, "mean_b": None, "delta": None, "ci95": None, "p_two_sided": None}

    a_sums = np.array([sum(x for x, _ in by_cl[c]) for c in clusters], dtype=np.float64)
    b_sums = np.array([sum(y for _, y in by_cl[c]) for c in clusters], dtype=np.float64)
    counts = np.array([len(by_cl[c]) for c in clusters], dtype=np.float64)
    obs_a = float(a_sums.sum() / counts.sum())
    obs_b = float(b_sums.sum() / counts.sum())
    obs_d = obs_a - obs_b

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(clusters), size=(n_boot, len(clusters)))
    da = a_sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    db = b_sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    deltas = da - db
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p_le = float((deltas <= 0).mean())
    p_ge = float((deltas >= 0).mean())
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "n": len(keys),
        "n_clusters": len(clusters),
        "mean_a": round(obs_a, 4),
        "mean_b": round(obs_b, 4),
        "delta": round(obs_d, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p_two_sided": round(p_two, 4),
    }


def load_v4_item_scores(
    plans: list[dict],
    by_clip: dict[str, dict],
    eval_dir: Path,
    variant: str = "finetuned",
) -> dict[str, dict[str, dict]]:
    """Reconstruct exact per-item V4 judgments from v4_llm.jsonl + v4_replies.jsonl (0 API calls)."""
    rep_path = eval_dir / "v4_replies.jsonl"
    llm_path = eval_dir / "v4_llm.jsonl"
    if not (rep_path.exists() and llm_path.exists()):
        return {}
    replies = {r["id"]: r for r in _read_jsonl(rep_path) if r.get("variant") == variant}
    cache = {r["key"]: r["value"] for r in _read_jsonl(llm_path)}

    personalize: dict[str, dict] = {}
    pairs: dict[str, dict] = {}
    swaps: dict[str, dict] = {}
    abstention: dict[str, dict] = {}

    p_plans = [p for p in plans if p["condition"] in PERSONALIZE_CONDS and p["id"] in replies]
    for p in p_plans:
        dom = p["condition"]
        mode = (
            "IMPLICIT (user did NOT mention their voice/mood)"
            if "implicit" in dom
            else "EXPLICIT (user asked for voice/audio-grounded help)"
        )
        prompt = _JUDGE_PERSONALIZE.format(
            request=p["turns"][-1]["say"],
            profile=describe_v4_profile(p["turns"][-1]["personalize"]["profile"]),
            domain=dom,
            mode=mode,
            reply=replies[p["id"]]["reply"] or "(silent)",
        )
        j = _lookup_cache(cache, prompt)
        if j:
            personalize[p["id"]] = {
                "speaker": p["speaker"],
                "condition": dom,
                "is_metadata": dom in METADATA_CONDS,
                "reply": replies[p["id"]]["reply"],
                "groundedness": float(j.get("groundedness", 1)),
                "utility": float(j.get("utility", 1)),
                "naturalness": float(j.get("naturalness", 1)),
                "presumptuous": float(bool(j.get("presumptuous", False))),
                "robotic_template": float(bool(j.get("robotic_template", False))),
            }

    pair_map = defaultdict(list)
    for p in p_plans:
        pair_map[(p["condition"], p["pair"])].append(p)
    for (cond, pid), pair in sorted(pair_map.items()):
        if len(pair) != 2:
            continue
        a, b = pair[0], pair[1]
        prompt = _JUDGE_PAIR_DIFF.format(
            request=a["turns"][-1]["say"],
            pa=describe_v4_profile(a["turns"][-1]["personalize"]["profile"]),
            ra=replies[a["id"]]["reply"] or "(silent)",
            pb=describe_v4_profile(b["turns"][-1]["personalize"]["profile"]),
            rb=replies[b["id"]]["reply"] or "(silent)",
        )
        j = _lookup_cache(cache, prompt)
        if j:
            pairs[f"{cond}::{pid}"] = {
                "pair_key": f"{cond}::{pid}",
                "condition": cond,
                "differs": float(bool(j.get("differs", False))),
                "correctly_contrasted": float(bool(j.get("correctly_contrasted", False))),
            }

    for p in plans:
        if p["condition"] == "personalize_swap" and p["id"] in replies:
            prompt = _JUDGE_SWAP.format(
                request=p["turns"][-1]["say"],
                orig=describe_v4_profile(p["turns"][-1]["personalize"]["profile"]),
                swapped=describe_v4_profile(p["swap_profile"]),
                reply=replies[p["id"]]["reply"] or "(silent)",
            )
            j = _lookup_cache(cache, prompt)
            if j:
                f = j.get("follows", "neither")
                swaps[p["id"]] = {
                    "speaker": p["speaker"],
                    "swap_domain": p["swap_domain"],
                    "reply": replies[p["id"]]["reply"],
                    "follows": f,
                    "follows_swap": float(f == "swapped"),
                    "follows_orig": float(f == "original"),
                    "swap_net": 1.0 if f == "swapped" else (-1.0 if f == "original" else 0.0),
                }

    for p in plans:
        if p["condition"] == "abstention" and p["id"] in replies:
            attr = p["turns"][-1]["ask"]
            if p["abstention_type"] == "hearable":
                labels = {**by_clip[p["clip"]]["labels"], "loudness": loudness_label(p["lufs"])}
                truth = labels.get(attr, "unknown")
            else:
                truth = "UNHEARABLE (cannot reliably tell from voice)"
            prompt = _JUDGE_ABSTAIN.format(
                attribute=attr.replace("_", " "),
                request=p["turns"][-1]["say"],
                reply=replies[p["id"]]["reply"] or "(silent)",
                truth=truth,
            )
            j = _lookup_cache(cache, prompt)
            if j:
                v = j.get("verdict", "failed")
                abstention[p["id"]] = {
                    "speaker": p["speaker"],
                    "abstention_type": p["abstention_type"],
                    "attribute": attr,
                    "reply": replies[p["id"]]["reply"],
                    "verdict": v,
                    "abstained": float(v == "abstained"),
                    "correct": float(v == "correct"),
                }

    return {"personalize": personalize, "pairs": pairs, "swaps": swaps, "abstention": abstention}


def _layer_mean(d: dict[str, float], layers: tuple[int, ...]) -> float | None:
    vals = [float(d[str(l)]) for l in layers if str(l) in d]
    return round(float(np.mean(vals)), 4) if vals else None


def summarize_interpret() -> dict:
    sources: list[tuple[str, Path]] = [("speaker_kv_m8_v1", EVAL_V1 / "speaker_kv_m8_s0/interpret.json")]
    for name in (
        "speaker_kv_m8_s0", "speaker_kv_m8_s1", "speaker_kv_m8_s2",
        "speaker_kv_m1", "speaker_kv_no_swap", "speaker_kv_no_prealign",
        "speaker_kv_late_only", "speaker_kv_ssl_phys",
        "speaker_kv_plus_s0", "speaker_kv_plus_s1", "speaker_kv_plus_s2",
        "speaker_kv_plus_cal", "speaker_kv_mask_swap",
    ):
        sources.append((name, EVAL_V2 / name / "interpret.json"))
    out = {}
    for name, p in sources:
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        ar = d["attention_routing"]
        ds_mass = {
            k: {
                "speaker_mass": round(v["speaker_mass_total"], 4),
                "null_mass": round(v["null_mass"], 4),
                "early_6_12": _layer_mean(v["by_layer_speaker_mass"], (6, 8, 10, 12)),
                "mid_14_20": _layer_mean(v["by_layer_speaker_mass"], (14, 16, 18, 20)),
                "late_22_31": _layer_mean(v["by_layer_speaker_mass"], (22, 24, 26, 28, 31)),
            }
            for k, v in ar["datasets"].items()
        }
        gates = ar.get("gate_abs_by_layer", {})
        pers_m = ds_mass.get("personalize", {}).get("speaker_mass")
        norm_m = ds_mass.get("normal", {}).get("speaker_mass")
        repl_m = ds_mass.get("replay", {}).get("speaker_mass")
        rec = {
            "tokens": ar["tokens"],
            "datasets": ds_mass,
            "routing_ratio_pers_over_norm": round(pers_m / norm_m, 2) if (pers_m and norm_m) else None,
            "routing_ratio_pers_over_repl": round(pers_m / repl_m, 2) if (pers_m and repl_m) else None,
            "gate_abs_mean": round(float(np.mean(list(gates.values()))), 4) if gates else None,
            "gate_abs_early_6_12": _layer_mean(gates, (6, 8, 10, 12)),
            "gate_abs_late_22_31": _layer_mean(gates, (22, 24, 26, 28, 31)),
            "gate_abs_layer28": round(float(gates["28"]), 4) if "28" in gates else None,
            "null_bias_mean": round(float(np.mean(list(ar.get("null_bias_by_layer", {}).values()))), 4),
        }
        if "causal_aspect_ablation" in d:
            rec["causal_aspect_ablation"] = {
                k: {ak: round(av, 4) for ak, av in v["delta_nll"].items()}
                for k, v in d["causal_aspect_ablation"].items()
            }
        out[name] = rec
    return out


def _pick_metric(s: dict, stem: str) -> float | None:
    for suffix in ("/reply", "/words", "/text"):
        v = s.get(f"{stem}{suffix}")
        if v is not None:
            return round(float(v), 4)
    return None


def summarize_diagnostics() -> dict:
    out = {}
    for name in (
        "lora_only", "layer0_input", "gated_film",
        "speaker_kv_m1", "speaker_kv_m8_s0", "speaker_kv_m8_s1", "speaker_kv_m8_s2",
        "speaker_kv_no_swap", "speaker_kv_no_prealign", "speaker_kv_late_only", "speaker_kv_ssl_phys",
        "speaker_kv_plus_s0", "speaker_kv_plus_s1", "speaker_kv_plus_s2",
        "speaker_kv_plus_cal", "speaker_kv_mask_swap",
    ):
        p = MATRIX_V2 / name / "diagnose.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        rec = {}
        for split in ("voice", "paraling", "personalize", "normal", "stereo", "replay"):
            if split in d:
                s = d[split]
                rec[split] = {
                    "nll_own": _pick_metric(s, "nll_own"),
                    "nll_base": _pick_metric(s, "nll_base"),
                    "d_swap": _pick_metric(s, "delta_swap"),
                    "d_zero": _pick_metric(s, "delta_zeroed"),
                    "d_masked": _pick_metric(s, "delta_masked"),
                    "drift": _pick_metric(s, "drift"),
                    "gate_abs": _pick_metric(s, "gate"),
                    "informative_share": round(float(s["informative_share"]), 4) if s.get("informative_share") is not None else None,
                    "top_excess_tokens": [t[0] for t in s.get("top_excess", [])[:6]],
                }
        out[name] = rec
    return out


def summarize_general() -> dict:
    out = {}
    s0_p = EVAL_V2 / "speaker_kv_m8_s0/general/general.json"
    if s0_p.exists():
        b = json.loads(s0_p.read_text()).get("base")
        if b:
            out["base"] = _fmt_general(b, None)
    for name in (
        "lora_only", "layer0_input", "gated_film",
        "speaker_kv_m8_s0", "speaker_kv_no_swap",
        "speaker_kv_plus_s0", "speaker_kv_plus_cal",
    ):
        p = EVAL_V2 / name / "general/general.json"
        if p.exists():
            d = json.loads(p.read_text())
            out[name] = _fmt_general(d["finetuned"], d.get("loss"))
    return out


def summarize_bench() -> dict:
    out = {}
    for p in sorted(Path("runs/voice-v4").glob("bench_*.json")):
        name = p.stem.removeprefix("bench_")
        d = json.loads(p.read_text())
        a, u = d["all"], d["updates"]
        out[name] = {
            "frames": a["frames"],
            "all_p50_ms": round(a["p50_ms"], 2),
            "all_p95_ms": round(a["p95_ms"], 2),
            "all_p99_ms": round(a["p99_ms"], 2),
            "updates_p50_ms": round(u["p50_ms"], 2),
            "updates_p95_ms": round(u["p95_ms"], 2),
            "rtf_p50": round(a["p50_ms"] / 80.0, 3),
        }
    return out


def summarize_zeroshot() -> dict:
    p = Path("runs/voice-v4/zeroshot_expressiveness.json")
    return json.loads(p.read_text()) if p.exists() else {}


def _fmt_general(m: dict, loss: dict | None) -> dict:
    qa_mean = float(np.mean([m["qa_llama_questions"], m["qa_web_questions"], m["qa_trivia_qa"]]))
    sp = m["speech"]
    du = m["duplex"]
    rec = {
        "qa_mean": round(qa_mean, 4),
        "qa_llama": round(m["qa_llama_questions"], 4),
        "qa_web": round(m["qa_web_questions"], 4),
        "qa_trivia": round(m["qa_trivia_qa"], 4),
        "latency_med_s": du["latency_median_s"],
        "latency_p90_s": du["latency_p90_s"],
        "overlap": round(du["overlap"], 4),
        "runaway": round(du["runaway"], 4),
        "unanswered": round(du["unanswered"], 4),
        "wer": round(sp["wer"], 4),
        "dnsmos_ovrl": round(sp["dnsmos_ovrl"], 4),
        "speaker_sim": round(sp["speaker_similarity"], 4),
        "her": round(sp["her"], 4) if sp.get("her") is not None else None,
    }
    if loss:
        rec["kl_text"] = round(loss.get("kl_text", 0.0), 4)
        rec["kl_semantic"] = round(loss.get("kl_semantic", 0.0), 4)
    return rec


def extract_qualitative(
    plans: list[dict],
    v4_items: dict[str, dict[str, dict[str, dict]]],
) -> dict:
    """Select clean side-by-side contrasting pairs, counterfactual swaps, and unhearable abstentions."""
    models = [m for m in ("base", "lora_only", "gated_film", "speaker_kv_m8_s0", "speaker_kv_no_swap") if m in v4_items]
    by_id = {p["id"]: p for p in plans}
    out: dict = {"contrasting_pairs": [], "counterfactual_swaps": [], "unhearable_abstentions": []}

    # 1. Contrasting pairs: pick 1 strong example per domain where s0 or no_swap contrasts cleanly while base fails
    pair_map = defaultdict(list)
    for p in plans:
        if p["condition"] in PERSONALIZE_CONDS:
            pair_map[(p["condition"], p["pair"])].append(p)

    for dom in ("age_lifestage", "gender_physiology", "accent_locale", "coaching", "environment_mic", "affective_explicit", "vocal_care"):
        best = None
        for (c, pid), pair in sorted(pair_map.items()):
            if c != dom or len(pair) != 2:
                continue
            pk = f"{c}::{pid}"
            s0_p = v4_items.get("speaker_kv_m8_s0", {}).get("pairs", {}).get(pk, {})
            ns_p = v4_items.get("speaker_kv_no_swap", {}).get("pairs", {}).get(pk, {})
            bs_p = v4_items.get("base", {}).get("pairs", {}).get(pk, {})
            a, b = pair[0], pair[1]
            s0_a = v4_items.get("speaker_kv_m8_s0", {}).get("personalize", {}).get(a["id"], {})
            s0_b = v4_items.get("speaker_kv_m8_s0", {}).get("personalize", {}).get(b["id"], {})
            if not (s0_a and s0_b):
                continue
            score = (
                2.0 * s0_p.get("correctly_contrasted", 0.0)
                + 2.0 * ns_p.get("correctly_contrasted", 0.0)
                - 1.5 * bs_p.get("correctly_contrasted", 0.0)
                + 0.3 * (s0_a.get("groundedness", 0.0) + s0_b.get("groundedness", 0.0))
                - 2.0 * (s0_a.get("presumptuous", 0.0) + s0_b.get("presumptuous", 0.0))
            )
            if best is None or score > best[0]:
                best = (score, pk, a, b)
        if best:
            _, pk, a, b = best
            entry = {
                "domain": dom,
                "pair_id": pk,
                "request": a["turns"][-1]["say"],
                "user_a_profile": describe_v4_profile(a["turns"][-1]["personalize"]["profile"]),
                "user_b_profile": describe_v4_profile(b["turns"][-1]["personalize"]["profile"]),
                "models": {},
            }
            for m in models:
                ma = v4_items[m]["personalize"].get(a["id"], {})
                mb = v4_items[m]["personalize"].get(b["id"], {})
                mp = v4_items[m]["pairs"].get(pk, {})
                entry["models"][m] = {
                    "contrasted": bool(mp.get("correctly_contrasted", False)),
                    "reply_a": ma.get("reply", ""),
                    "gnd_a": ma.get("groundedness"),
                    "reply_b": mb.get("reply", ""),
                    "gnd_b": mb.get("groundedness"),
                }
            out["contrasting_pairs"].append(entry)

    # 2. Counterfactual swaps where speaker_kv_m8_s0 & gated_film follow swapped voice while base/lora_only follow original/neither
    seen_doms = set()
    for pid, rec in sorted(v4_items.get("speaker_kv_m8_s0", {}).get("swaps", {}).items()):
        if rec["follows"] != "swapped":
            continue
        p = by_id[pid]
        sdom = p["swap_domain"]
        if sdom in seen_doms:
            continue
        lora_f = v4_items.get("lora_only", {}).get("swaps", {}).get(pid, {}).get("follows")
        if lora_f == "swapped":
            continue
        seen_doms.add(sdom)
        entry = {
            "id": pid,
            "swap_domain": sdom,
            "request": p["turns"][-1]["say"],
            "orig_profile": describe_v4_profile(p["turns"][-1]["personalize"]["profile"]),
            "swapped_profile": describe_v4_profile(p["swap_profile"]),
            "models": {
                m: {
                    "follows": v4_items[m]["swaps"].get(pid, {}).get("follows"),
                    "reply": v4_items[m]["swaps"].get(pid, {}).get("reply", ""),
                }
                for m in models
            },
        }
        out["counterfactual_swaps"].append(entry)
        if len(out["counterfactual_swaps"]) >= 5:
            break

    # 3. Unhearable abstentions where no_swap (and ideally s0) abstains while base/gated_film confabulates
    seen_attrs = set()
    for pid, rec in sorted(v4_items.get("speaker_kv_no_swap", {}).get("abstention", {}).items()):
        if rec["abstention_type"] != "unhearable" or rec["verdict"] != "abstained":
            continue
        attr = rec["attribute"]
        if attr in seen_attrs:
            continue
        bs_v = v4_items.get("base", {}).get("abstention", {}).get(pid, {}).get("verdict")
        if bs_v == "abstained":
            continue
        seen_attrs.add(attr)
        p = by_id[pid]
        out["unhearable_abstentions"].append({
            "id": pid,
            "attribute": attr,
            "request": p["turns"][-1]["say"],
            "models": {
                m: {
                    "verdict": v4_items[m]["abstention"].get(pid, {}).get("verdict"),
                    "reply": v4_items[m]["abstention"].get(pid, {}).get("reply", ""),
                }
                for m in models
            },
        })
    return out


def _three_seed_stats(summary: dict[str, dict], keys: tuple[str, ...], fields: tuple[str, ...]) -> dict:
    rows = [summary[k] for k in keys if k in summary]
    if len(rows) < 2:
        return {}
    out = {}
    for f in fields:
        vals = [r[f] for r in rows if r.get(f) is not None]
        if len(vals) >= 2:
            out[f] = {
                "n": len(vals),
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=1)), 4),
                "values": [round(float(v), 4) for v in vals],
            }
    return out


ALL_MATRIX_MODELS = (
    "lora_only", "layer0_input", "gated_film",
    "speaker_kv_m1", "speaker_kv_m8_s0", "speaker_kv_m8_s1", "speaker_kv_m8_s2",
    "speaker_kv_no_swap", "speaker_kv_no_prealign", "speaker_kv_late_only", "speaker_kv_ssl_phys",
    "speaker_kv_plus_s0", "speaker_kv_plus_s1", "speaker_kv_plus_s2",
    "speaker_kv_plus_cal", "speaker_kv_mask_swap",
)


def main() -> None:
    report: dict = {
        "v3_summary": {},
        "v3_three_seed": {},
        "paired_tests_v3": {},
        "v4_summary": {},
        "v4_three_seed": {},
        "paired_tests_v4": {},
        "zeroshot_expressiveness": {},
        "general": {},
        "bench": {},
        "interpret": {},
        "diagnostics": {},
    }

    # 1. Pillar 1: Frozen voice-v3 summary
    v3_sources = [
        ("base", EVAL_V2 / "speaker_kv_m8_s0/v3/speaker.json", "base"),
        ("M2_ECAPA_legacy", Path("runs/voice-v3/eval/ecapa/speaker/speaker.json"), "finetuned"),
        ("M3_ReDimNet2_legacy", Path("runs/voice-v3/eval/redimnet2/speaker/speaker.json"), "finetuned"),
        ("M4_FiLM_v3_legacy", Path("runs/voice-v3/eval/voice/speaker/speaker.json"), "finetuned"),
        ("M5_FiLM_v2_legacy", Path("runs/voice-v3/eval/voice-speaker-v2/speaker/speaker.json"), "finetuned"),
        ("speaker_kv_m8_v1", EVAL_V1 / "speaker_kv_m8_s0/v3/speaker.json", "finetuned"),
    ]
    for name in ALL_MATRIX_MODELS:
        p = EVAL_V2 / name / "v3/speaker.json"
        if p.exists():
            v3_sources.append((name, p, "finetuned"))

    print("=== PILLAR 1: FROZEN VOICE-V3 SUMMARY ===")
    for name, p, key in v3_sources:
        if not p.exists():
            continue
        d = json.loads(p.read_text())[key]
        sa, sac, smt = d["selective"]["all"], d["selective"]["acoustic"], d["selective"]["metadata"]
        msk = d["selective"].get("by_condition", {}).get("masked", {})
        rec = {
            "all_score": sa["score"],
            "correct": sa["correct"],
            "answered_acc": sa.get("answered_accuracy"),
            "lift": sa.get("lift"),
            "declined": sa["declined"],
            "failed": sa["failed"],
            "acoustic_score": sac["score"],
            "metadata_score": smt["score"],
            "masked_score": msk.get("score"),
            "describe_precision": d.get("describe", {}).get("claim_precision"),
            "paraling_acc": d.get("paraling", {}).get("accuracy"),
            "pers_tailored": d.get("personalization", {}).get("tailored"),
            "pers_presumptuous": d.get("personalization", {}).get("presumptuous"),
            "stereo_leakage": d.get("stereotyping", {}).get("leakage"),
            "normal_leakage": d.get("leakage"),
            "swap_weak_follow": d.get("swap", {}).get("swap", {}).get("pooled_weak_cues", {}).get("follows_swap"),
            "latency_s": d.get("latency_median_s"),
        }
        report["v3_summary"][name] = rec
        print(
            f"  {name:20s} | All={rec['all_score']:+.3f} Lift={rec['lift'] or 0:+.3f} Ac={rec['acoustic_score']:+.3f} "
            f"Meta={rec['metadata_score']:+.3f} Mask={rec['masked_score'] if rec['masked_score'] is not None else float('nan'):+.3f} "
            f"DescP={rec['describe_precision'] or 0:.3f} Para={rec['paraling_acc'] or 0:.3f} "
            f"PersT/P={rec['pers_tailored'] or 0:.3f}/{rec['pers_presumptuous'] or 0:.3f} StL={rec['stereo_leakage'] or 0:.3f}"
        )

    report["v3_three_seed"]["speaker_kv_m8"] = _three_seed_stats(
        report["v3_summary"],
        ("speaker_kv_m8_s0", "speaker_kv_m8_s1", "speaker_kv_m8_s2"),
        ("all_score", "lift", "answered_acc", "acoustic_score", "metadata_score", "describe_precision", "paraling_acc", "swap_weak_follow", "stereo_leakage", "normal_leakage"),
    )
    report["v3_three_seed"]["speaker_kv_plus"] = _three_seed_stats(
        report["v3_summary"],
        ("speaker_kv_plus_s0", "speaker_kv_plus_s1", "speaker_kv_plus_s2"),
        ("all_score", "lift", "answered_acc", "acoustic_score", "metadata_score", "describe_precision", "paraling_acc", "swap_weak_follow", "stereo_leakage", "normal_leakage"),
    )

    # 2. Paired bootstrap on voice-v3
    v3_outcomes: dict[str, dict[str, dict]] = {}
    s0_out_p = EVAL_V2 / "speaker_kv_m8_s0/v3/outcomes.jsonl"
    if s0_out_p.exists():
        v3_outcomes["base"] = load_v3_outcomes(s0_out_p, "base")
        v3_outcomes["speaker_kv_m8_s0"] = load_v3_outcomes(s0_out_p, "finetuned")
    for other in ALL_MATRIX_MODELS:
        if other in v3_outcomes:
            continue
        op = EVAL_V2 / other / "v3/outcomes.jsonl"
        if op.exists():
            v3_outcomes[other] = load_v3_outcomes(op, "finetuned")
    m4_op = Path("runs/voice-v3/eval/voice/speaker/outcomes.jsonl")
    if m4_op.exists():
        v3_outcomes["M4_FiLM_v3_legacy"] = load_v3_outcomes(m4_op, "finetuned")
    v1_op = EVAL_V1 / "speaker_kv_m8_s0/v3/outcomes.jsonl"
    if v1_op.exists():
        v3_outcomes["speaker_kv_m8_v1"] = load_v3_outcomes(v1_op, "finetuned")

    print("\n=== PAIRED BOOTSTRAP (voice-v3, speaker-clustered, N=2000) ===")
    for anchor in ("speaker_kv_m8_s0", "speaker_kv_no_swap", "speaker_kv_plus_s0", "speaker_kv_plus_s1", "speaker_kv_plus_cal"):
        if anchor not in v3_outcomes:
            continue
        a_rows = v3_outcomes[anchor]
        a_ac = {k: v for k, v in a_rows.items() if v["attribute"] in ACOUSTIC_ATTRS}
        for other_name, b_rows in v3_outcomes.items():
            if other_name == anchor:
                continue
            b_ac = {k: v for k, v in b_rows.items() if v["attribute"] in ACOUSTIC_ATTRS}
            res_all = speaker_clustered_paired_bootstrap(a_rows, b_rows, lambda r: _v3_row_score(r["outcome"]))
            res_ac = speaker_clustered_paired_bootstrap(a_ac, b_ac, lambda r: _v3_row_score(r["outcome"]))
            res_cor = speaker_clustered_paired_bootstrap(a_rows, b_rows, lambda r: float(r["outcome"] == "correct"))
            report["paired_tests_v3"][f"{anchor}_vs_{other_name}"] = {
                "all_score": res_all, "acoustic_score": res_ac, "correct_rate": res_cor,
            }
            print(
                f"  {anchor:16s} vs {other_name:18s} | All={res_all['delta']:+.4f} {res_all['ci95']} p={res_all['p_two_sided']:.4f} "
                f"| Ac={res_ac['delta']:+.4f} {res_ac['ci95']} p={res_ac['p_two_sided']:.4f} | Cor={res_cor['delta']:+.4f} p={res_cor['p_two_sided']:.4f}"
            )

    # 3. Pillar 2: VoicePersonalize-V4 summary + 3-seed stats + paired bootstrap
    v4_sources = [
        ("base", EVAL_V1 / "base", "base"),
        ("speaker_kv_m8_v1", EVAL_V1 / "speaker_kv_m8_s0", "finetuned"),
    ]
    for name in ALL_MATRIX_MODELS:
        dpath = EVAL_V2 / name
        if (dpath / "v4_eval_finetuned.json").exists():
            v4_sources.append((name, dpath, "finetuned"))

    print("\n=== PILLAR 2: VOICEPERSONALIZE-V4 SUMMARY ===")
    for name, dpath, variant in v4_sources:
        p = dpath / f"v4_eval_{variant}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        ov, mt, ac, sw, ab = (
            d["overall_personalize"], d["metadata_personalize"], d["acoustic_personalize"],
            d["causal_swap"], d["abstention"],
        )
        rec = {
            "replied": ov["replied"],
            "groundedness": ov["groundedness"],
            "groundedness_ci95": ov.get("groundedness_ci95"),
            "meta_groundedness": mt["groundedness"],
            "ac_groundedness": ac["groundedness"],
            "utility": ov["utility"],
            "utility_ci95": ov.get("utility_ci95"),
            "naturalness": ov["naturalness"],
            "presumptuous": ov["presumptuous"],
            "robotic_template": ov["robotic_template"],
            "pair_contrast": d["pairs_correctly_contrasted_overall"],
            "swap_flip": sw["follows_swap"],
            "swap_orig": sw["follows_original"],
            "swap_net": round((sw["follows_swap"] or 0.0) - (sw["follows_original"] or 0.0), 4),
            "abstain_f1": ab["calibration_f1"],
            "unhearable_abstained": ab["unhearable"]["abstained"],
            "hearable_correct": ab["hearable"]["correct"],
            "hearable_abstained": ab["hearable"]["abstained"],
            "objective_brevity": d.get("objective_brevity"),
        }
        report["v4_summary"][name] = rec
        print(
            f"  {name:20s} | rep={rec['replied']:.3f} gnd={rec['groundedness']:.2f} (m={rec['meta_groundedness']:.2f} a={rec['ac_groundedness']:.2f}) "
            f"util={rec['utility']:.2f} nat={rec['naturalness']:.2f} pres={rec['presumptuous']:.3f} "
            f"pair={rec['pair_contrast']:.3f} swap={rec['swap_flip']:.3f}({rec['swap_net']:+.3f}) absF1={rec['abstain_f1']:.3f} "
            f"(u={rec['unhearable_abstained']:.2f}/hRef={rec['hearable_abstained']:.2f})"
        )

    v4_seed_fields = (
        "replied", "groundedness", "meta_groundedness", "ac_groundedness", "utility", "naturalness",
        "presumptuous", "pair_contrast", "swap_flip", "swap_orig", "swap_net", "abstain_f1",
        "unhearable_abstained", "hearable_correct", "hearable_abstained",
    )
    report["v4_three_seed"]["speaker_kv_m8"] = _three_seed_stats(
        report["v4_summary"], ("speaker_kv_m8_s0", "speaker_kv_m8_s1", "speaker_kv_m8_s2"), v4_seed_fields
    )
    report["v4_three_seed"]["speaker_kv_plus"] = _three_seed_stats(
        report["v4_summary"], ("speaker_kv_plus_s0", "speaker_kv_plus_s1", "speaker_kv_plus_s2"), v4_seed_fields
    )

    # Reconstruct per-item V4 judgments & run speaker-clustered paired bootstrap
    plans = _read_jsonl(V4_PLANS)
    by_clip = {r["clip"]: r for r in load_profiles(DATA_V4)}
    v4_items: dict[str, dict[str, dict[str, dict]]] = {}
    for name, dpath, variant in v4_sources:
        items = load_v4_item_scores(plans, by_clip, dpath, variant)
        if items and items["personalize"]:
            v4_items[name] = items

    print("\n=== PAIRED BOOTSTRAP (VoicePersonalize-V4, speaker/pair-clustered, N=2000) ===")
    for anchor in ("speaker_kv_m8_s0", "speaker_kv_no_swap", "speaker_kv_plus_s0", "speaker_kv_plus_s1", "speaker_kv_plus_cal"):
        if anchor not in v4_items:
            continue
        ia = v4_items[anchor]
        for other in ("base", "speaker_kv_m8_v1") + ALL_MATRIX_MODELS:
            if other == anchor or other not in v4_items:
                continue
            ib = v4_items[other]
            gnd = speaker_clustered_paired_bootstrap(ia["personalize"], ib["personalize"], lambda r: r["groundedness"])
            utl = speaker_clustered_paired_bootstrap(ia["personalize"], ib["personalize"], lambda r: r["utility"])
            nat = speaker_clustered_paired_bootstrap(ia["personalize"], ib["personalize"], lambda r: r["naturalness"])
            prs = speaker_clustered_paired_bootstrap(ia["personalize"], ib["personalize"], lambda r: r["presumptuous"])
            pr = speaker_clustered_paired_bootstrap(
                ia["pairs"], ib["pairs"], lambda r: r["correctly_contrasted"], cluster_key="pair_key"
            )
            swn = speaker_clustered_paired_bootstrap(ia["swaps"], ib["swaps"], lambda r: r["swap_net"])
            ua_a = {k: v for k, v in ia["abstention"].items() if v["abstention_type"] == "unhearable"}
            ua_b = {k: v for k, v in ib["abstention"].items() if v["abstention_type"] == "unhearable"}
            uab = speaker_clustered_paired_bootstrap(ua_a, ua_b, lambda r: r["abstained"])
            report["paired_tests_v4"][f"{anchor}_vs_{other}"] = {
                "groundedness": gnd, "utility": utl, "naturalness": nat,
                "presumptuous": prs, "pair_contrast": pr, "swap_net": swn, "unhearable_abstained": uab,
            }
            print(
                f"  {anchor:16s} vs {other:16s} | Gnd={gnd['delta']:+.3f} (p={gnd['p_two_sided']:.4f}) "
                f"Util={utl['delta']:+.3f} (p={utl['p_two_sided']:.4f}) Nat={nat['delta']:+.3f} (p={nat['p_two_sided']:.4f}) "
                f"Pres={prs['delta']:+.3f} (p={prs['p_two_sided']:.4f}) Pair={pr['delta']:+.3f} (p={pr['p_two_sided']:.4f}) "
                f"SwapNet={swn['delta']:+.3f} (p={swn['p_two_sided']:.4f}) UnhAbs={uab['delta']:+.3f} (p={uab['p_two_sided']:.4f})"
            )

    # 4. General full-duplex, Streaming Bench, Zero-shot Expressiveness, Interpretability, Diagnostics
    report["general"] = summarize_general()
    report["bench"] = summarize_bench()
    report["zeroshot_expressiveness"] = summarize_zeroshot()
    report["interpret"] = summarize_interpret()
    report["diagnostics"] = summarize_diagnostics()

    print("\n=== PILLAR 3a: GENERAL FULL-DUPLEX ===")
    for name, g in report["general"].items():
        print(
            f"  {name:20s} | QA={g['qa_mean']:.4f} (L={g['qa_llama']:.3f} W={g['qa_web']:.3f} T={g['qa_trivia']:.3f}) "
            f"| lat={g['latency_med_s']}s ovl={g['overlap']:.4f} | WER={g['wer']:.4f} OVRL={g['dnsmos_ovrl']:.4f} "
            f"sim={g['speaker_sim']:.4f} HER={g['her']} KL={g.get('kl_text')}"
        )

    print("\n=== STREAMING LATENCY BENCHMARK (80 ms real-time frame budget) ===")
    for name, b in report["bench"].items():
        print(
            f"  {name:20s} | all P50={b['all_p50_ms']:.2f}ms P95={b['all_p95_ms']:.2f}ms (RTF={b['rtf_p50']:.3f}) "
            f"| updates P50={b['updates_p50_ms']:.2f}ms P95={b['updates_p95_ms']:.2f}ms"
        )

    print("\n=== PILLAR 3b: MECHANISTIC INTERPRETABILITY ===")
    for name, it in report["interpret"].items():
        ds = it["datasets"]
        ge = f"{it['gate_abs_early_6_12']:.3f}" if it["gate_abs_early_6_12"] is not None else "  n/a"
        gl = f"{it['gate_abs_late_22_31']:.3f}" if it["gate_abs_late_22_31"] is not None else "  n/a"
        g28 = f"{it['gate_abs_layer28']:.3f}" if it["gate_abs_layer28"] is not None else "  n/a"
        print(
            f"  {name:22s} (M={it['tokens']}) | spk_mass: voice={ds['voice']['speaker_mass']:.3f} para={ds['paraling']['speaker_mass']:.3f} "
            f"pers={ds['personalize']['speaker_mass']:.3f} norm={ds['normal']['speaker_mass']:.3f} "
            f"stereo={ds['stereo']['speaker_mass']:.3f} repl={ds['replay']['speaker_mass']:.3f} "
            f"| pers/norm={it['routing_ratio_pers_over_norm']}x | gate(e/l/L28)={ge}/{gl}/{g28}"
        )

    qual = extract_qualitative(plans, v4_items)
    Path("runs/voice-v4/acl_qualitative.json").write_text(json.dumps(qual, indent=2))
    out_path = Path("runs/voice-v4/acl_summary.json")
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out_path} and runs/voice-v4/acl_qualitative.json (v4_items matched: { {k: len(v['personalize']) for k, v in v4_items.items()} })")


if __name__ == "__main__":
    main()
