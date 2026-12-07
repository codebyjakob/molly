"""Score all ready Voice-V4 (Pillar 2), Voice-V3 (Pillar 1), and General HER (Pillar 3a) playbacks
with DeepSeek v4.1 Flash 1017 on Vertex AI, sharing base-reply LLM caches across v3 runs and
syncing all caches & score JSONs to HF bucket."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("MOLLY_LLM_ENDPOINT", "GOOGLE_CLOUD_PROJECT")
os.environ.setdefault("GOOGLE_CLOUD_PROJECT", "YOUR_GCP_PROJECT")
os.environ.setdefault("MOLLY_LLM_MODEL", "deepseek-ai/deepseek-v4.1-flash-1017-maas")
os.environ.setdefault("MOLLY_LLM_BUDGET", "18.0")

BUCKET = "hf://buckets/YOUR_HF_USER/molly-voice-v4"
EVAL_V2 = Path("runs/voice-v4/eval_v2")
EVAL_V1 = Path("runs/voice-v4/eval")


def count_variant(path: Path, variant: str) -> int:
    if not path.exists():
        return 0
    n = 0
    for ln in path.read_text().splitlines():
        if ln.strip():
            try:
                if json.loads(ln).get("variant") == variant:
                    n += 1
            except Exception:
                pass
    return n


def merge_llm_cache(src: Path, dst: Path) -> int:
    """Copy unseen cached LLM judgments from `src` into `dst` (avoids paying twice for base replies)."""
    if not src.exists():
        return 0
    have = set()
    if dst.exists():
        for ln in dst.read_text().splitlines():
            if ln.strip():
                try:
                    have.add(json.loads(ln)["key"])
                except Exception:
                    pass
    added = 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("a") as out:
        for ln in src.read_text().splitlines():
            if not ln.strip():
                continue
            try:
                k = json.loads(ln)["key"]
            except Exception:
                continue
            if k not in have:
                have.add(k)
                out.write(ln + "\n")
                added += 1
    return added


def run_cmd(cmd: list[str], label: str) -> None:
    print(f"\n=== [{label}] ===\n$ {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True, env=os.environ)
    print(f"=== [{label}] DONE in {time.perf_counter() - t0:.1f}s ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pillars", default="v4,v3,general")
    ap.add_argument("--models", default="", help="Optional comma-separated model filter")
    ap.add_argument("--llm-workers", type=int, default=12)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--sync-hf", action="store_true", default=True)
    args = ap.parse_args()

    pillars = {p.strip() for p in args.pillars.split(",") if p.strip()}
    wanted = {m.strip() for m in args.models.split(",") if m.strip()} or None
    py = sys.executable

    # Discover all eval dirs (v1 base + v1 s0 + all eval_v2/*)
    targets: list[tuple[str, Path, str | None]] = []
    if (EVAL_V1 / "base/v4_replies.jsonl").exists():
        targets.append(("base", EVAL_V1 / "base", None))
    if (EVAL_V1 / "speaker_kv_m8_s0").exists():
        targets.append(("speaker_kv_m8_v1", EVAL_V1 / "speaker_kv_m8_s0", "dummy"))
    if EVAL_V2.exists():
        for d in sorted(EVAL_V2.iterdir()):
            if d.is_dir():
                targets.append((d.name, d, "dummy"))

    if wanted:
        targets = [t for t in targets if t[0] in wanted]

    # 1. Pillar 2: VoicePersonalize-V4
    if "v4" in pillars:
        for name, dpath, adapter_flag in targets:
            rep = dpath / "v4_replies.jsonl"
            variant = "finetuned" if adapter_flag else "base"
            out_json = dpath / f"v4_eval_{variant}.json"
            if not rep.exists() or count_variant(rep, variant) < 600:
                continue
            if out_json.exists() and not args.force:
                print(f"[skip] v4 {name}: {out_json} already exists", flush=True)
                continue
            cmd = [
                py, "scripts/eval_v4_suite.py",
                "--out", str(dpath),
                "--mode", "score",
                "--pillars", "v4",
                "--llm-workers", str(args.llm_workers),
            ]
            if adapter_flag:
                cmd += ["--adapter", f"runs/voice-v4/matrix_v2/{name}/adapter.safetensors"]
            run_cmd(cmd, f"V4 score: {name}")

    # 2. Pillar 1: Frozen voice-v3 (share base cache across models!)
    if "v3" in pillars:
        shared_cache = Path("runs/voice-v4/shared_v3_llm.jsonl")
        for name, dpath, adapter_flag in targets:
            if not adapter_flag:
                continue
            rep = dpath / "v3/replies.jsonl"
            out_json = dpath / "v3/speaker.json"
            n_ft = count_variant(rep, "finetuned")
            if n_ft < 2732:
                if rep.exists():
                    print(f"[wait] v3 {name}: only {n_ft}/2732 finetuned replies", flush=True)
                continue
            if out_json.exists() and not args.force:
                # Still absorb into shared cache for downstream models
                merge_llm_cache(dpath / "v3/llm.jsonl", shared_cache)
                print(f"[skip] v3 {name}: {out_json} already exists", flush=True)
                continue
            if shared_cache.exists():
                n_add = merge_llm_cache(shared_cache, dpath / "v3/llm.jsonl")
                print(f"  [cache] seeded {dpath / 'v3/llm.jsonl'} with {n_add} cached entries", flush=True)
            cmd = [
                py, "scripts/eval_v4_suite.py",
                "--out", str(dpath),
                "--mode", "score",
                "--pillars", "v3",
                "--adapter", f"runs/voice-v4/matrix_v2/{name}/adapter.safetensors",
            ]
            run_cmd(cmd, f"V3 score: {name}")
            merge_llm_cache(dpath / "v3/llm.jsonl", shared_cache)

    # 3. Pillar 3a: General HER
    if "general" in pillars:
        shared_her = Path("runs/voice-v4/shared_her_llm.jsonl")
        for name, dpath, adapter_flag in targets:
            if not adapter_flag:
                continue
            gen_json = dpath / "general/general.json"
            if not gen_json.exists():
                continue
            data = json.loads(gen_json.read_text())
            if data.get("finetuned", {}).get("speech", {}).get("her") is not None and not args.force:
                merge_llm_cache(dpath / "general/llm.jsonl", shared_her)
                print(f"[skip] general HER {name}: already scored", flush=True)
                continue
            if shared_her.exists():
                merge_llm_cache(shared_her, dpath / "general/llm.jsonl")
            cmd = [
                py, "scripts/eval_v4_suite.py",
                "--out", str(dpath),
                "--mode", "score",
                "--pillars", "general",
                "--adapter", f"runs/voice-v4/matrix_v2/{name}/adapter.safetensors",
            ]
            run_cmd(cmd, f"General HER score: {name}")
            merge_llm_cache(dpath / "general/llm.jsonl", shared_her)

    # 4. Sync all scored JSONs & LLM caches to HF bucket for disaster recovery
    if args.sync_hf:
        stage = Path("/tmp/molly_scores_v2.tar.gz")
        paths = []
        for root in (EVAL_V1, EVAL_V2, Path("runs/voice-v4/matrix_v2")):
            if not root.exists():
                continue
            for p in root.rglob("*"):
                if p.is_file() and (
                    p.name
                    in (
                        "v4_eval_base.json",
                        "v4_eval_finetuned.json",
                        "v4_llm.jsonl",
                        "speaker.json",
                        "outcomes.jsonl",
                        "llm.jsonl",
                        "general.json",
                        "interpret.json",
                        "diagnose.json",
                        "config.json",
                    )
                    or p.name.startswith("bench_")
                ):
                    paths.append(str(p))
        for extra in (
            Path("runs/voice-v4/aws_spend_ledger.jsonl"),
            Path("runs/voice-v4/acl_summary.json"),
            Path("runs/voice-v4/acl_qualitative.json"),
            Path("runs/voice-v4/shared_v3_llm.jsonl"),
            Path("runs/voice-v4/shared_her_llm.jsonl"),
            Path("molly-context.txt"),
        ):
            if extra.exists():
                paths.append(str(extra))
        if paths:
            subprocess.run(["tar", "-czf", str(stage), *paths], check=True)
            subprocess.run(["hf", "buckets", "cp", str(stage), f"{BUCKET}/scores_v2/all_scores_and_caches.tar.gz"], check=True)
            stage.unlink(missing_ok=True)
            print(f"Backed up {len(paths)} score/cache files to {BUCKET}/scores_v2/all_scores_and_caches.tar.gz", flush=True)


if __name__ == "__main__":
    main()
