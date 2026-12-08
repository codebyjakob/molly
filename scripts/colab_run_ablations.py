"""Self-contained Colab A100 training + fast eval (`v4,interpret[,general]`) runner for `colab run`.

Usage:
    colab run --gpu A100 --timeout 0 --env HF_TOKEN=... scripts/colab_run_ablations.py \
        --runs speaker_kv_no_prealign,speaker_kv_late_only,speaker_kv_ssl_phys \
        --eval-pillars v4,interpret --steps 1200

Immediately syncs every trained adapter (`results_v2/train_<name>.tar`) and every eval playback
(`results_v2/eval_<name>_<pillars>.tar`) to `hf://buckets/YOUR_HF_USER/molly-voice-v4/`.
"""

from __future__ import annotations

import argparse
import os
import site
import subprocess
import sys
import time
from pathlib import Path

BUCKET = "hf://buckets/YOUR_HF_USER/molly-voice-v4"
ROOT = Path("/content/molly")
STAGE = Path("/content/stage")


def run(cmd: str, cwd: Path = Path("/content")) -> None:
    print(f"\n$ {cmd}", flush=True)
    p = subprocess.Popen(
        cmd,
        shell=True,
        cwd=str(cwd),
        env=os.environ,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise subprocess.CalledProcessError(p.returncode, cmd)


def fetch_and_unpack(tar_name: str, marker: Path, dest: Path = ROOT) -> None:
    if marker.exists():
        print(f"  [skip] {tar_name} already unpacked ({marker})", flush=True)
        return
    STAGE.mkdir(parents=True, exist_ok=True)
    tmp = STAGE / Path(tar_name).name
    run(f"hf buckets cp {BUCKET}/{tar_name} {tmp}")
    run(f"tar -xf {tmp} -C {dest}")
    tmp.unlink(missing_ok=True)


def upload_tar(tar_path: Path, dst_rel: str) -> None:
    for attempt in range(1, 4):
        try:
            run(f"hf buckets cp {tar_path} {BUCKET}/{dst_rel}")
            return
        except subprocess.CalledProcessError as e:
            print(f"[warn] upload attempt {attempt}/3 failed ({e}); retrying in 5s...", flush=True)
            time.sleep(5)
    raise RuntimeError(f"Failed uploading {tar_path} -> {dst_rel}")


def bootstrap() -> None:
    t0 = time.perf_counter()
    hf_token = os.environ.get("HF_TOKEN") or Path("/content/.hf_token").read_text().strip()
    Path("/content/.hf_token").write_text(hf_token)
    os.chmod("/content/.hf_token", 0o600)
    os.environ["HF_TOKEN"] = hf_token
    os.environ["MOLLY_CLIPS_ROOT"] = "data/clips_root"
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    ROOT.mkdir(parents=True, exist_ok=True)

    run(
        "pip install -q --upgrade 'huggingface-hub>=1.0,<2.0' 'transformers>=5.0' pyarrow scipy "
        "pyloudnorm soxr silero-vad praat-parselmouth speechbrain soundfile librosa "
        "onnxruntime torchmetrics openai anthropic sentencepiece safetensors"
    )

    STAGE.mkdir(parents=True, exist_ok=True)
    tmp_code = STAGE / "molly_code.tar"
    run(f"hf buckets cp {BUCKET}/molly_code.tar {tmp_code}")
    run(f"tar -xf {tmp_code} -C {ROOT}")
    tmp_code.unlink(missing_ok=True)
    Path(site.getsitepackages()[0], "molly.pth").write_text(str(ROOT / "src") + "\n")
    run(
        "python3 -c 'import torch, transformers, molly, molly.voice.embedding; "
        "print(\"GPU:\", torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory/2**30, 2), \"GiB\")'"
    )

    fetch_and_unpack("prealign_encoders.tar", ROOT / "runs/voice-v4/prealign/encoder.safetensors")
    fetch_and_unpack("v4_plans.tar", ROOT / "data/voice-v4/plans/train.jsonl")
    fetch_and_unpack("v4_eval_meta.tar", ROOT / "data/voice-v4/eval/plans.jsonl")
    fetch_and_unpack("v4_tokens_ready.tar", ROOT / "data/voice-v4/tokens/train/personalize/index.json")
    fetch_and_unpack("v4_tts.tar", ROOT / "data/voice-v4/tts")
    fetch_and_unpack("v3_eval.tar", ROOT / "runs/voice-v3/eval/voice/speaker/plans.jsonl")

    clips_dir = ROOT / "data/clips_root"
    if not clips_dir.exists() or not any(clips_dir.iterdir()):
        tmp_clips = STAGE / "clips_root.tar"
        run(f"hf buckets cp {BUCKET}/clips_root.tar {tmp_clips}")
        first = subprocess.check_output(f"tar -tf {tmp_clips} | head -n 1", shell=True, text=True).strip()
        if first.startswith("data/clips_root"):
            dest_clips = ROOT
        elif first.startswith("clips_root"):
            dest_clips = ROOT / "data"
        else:
            dest_clips = clips_dir
            dest_clips.mkdir(parents=True, exist_ok=True)
        run(f"tar -xf {tmp_clips} -C {dest_clips}")
        tmp_clips.unlink(missing_ok=True)

    # Always generate sample_weights.npy and abstain_mask.npy from plans/train.jsonl
    run("python3 scripts/make_v4_sample_weights.py", cwd=ROOT)
    # Extract zero-shot held-out expressiveness gold F0 IQR labels (~5s, once)
    zs_gold = ROOT / "data/voice-v3/eval/zeroshot_gold.json"
    zs_plans = next(
        (
            p
            for p in (
                ROOT / "runs/voice-v3/eval/voice/speaker/plans.jsonl",
                ROOT / "data/voice-v3/eval/plans.jsonl",
            )
            if p.exists()
        ),
        None,
    )
    if not zs_gold.exists() and zs_plans is not None:
        try:
            run(
                f"python3 scripts/score_zeroshot_v3.py --extract-gold --clips-root data/clips_root "
                f"--plans {zs_plans} --profiles data/voice-v4/profiles.jsonl --gold data/voice-v3/eval/zeroshot_gold.json",
                cwd=ROOT,
            )
            upload_tar(zs_gold, "v3_zeroshot_gold.json")
        except Exception as e:
            print(f"[warn] zeroshot gold extraction skipped: {e}", flush=True)
    print(f"=== Colab bootstrap complete in {(time.perf_counter() - t0)/60:.1f} min ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="", help="Comma-separated run names in run_v4_matrix.py")
    ap.add_argument("--eval-specs", default="", help="Semicolon-separated name:pillars specs (auto-skips if on HF)")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--train-bs", type=int, default=8)
    ap.add_argument("--train-ga", type=int, default=1)
    ap.add_argument("--eval-pillars", type=str, default="v4,interpret")
    ap.add_argument("--eval-bs", type=int, default=32)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=0.0, help="Pause & upload resumable ckpt after N min")
    ap.add_argument("--results-prefix", type=str, default="results_v2")
    args = ap.parse_args()

    t_all = time.perf_counter()
    bootstrap()

    if args.eval_specs:
        existing_hf = subprocess.check_output(
            f"hf buckets list {BUCKET.removeprefix('hf://buckets/')}/{args.results_prefix}",
            shell=True,
            text=True,
        )
        for spec in [s.strip() for s in args.eval_specs.split(";") if s.strip()]:
            name, pil_str = spec.split(":", 1)
            adapter = ROOT / f"runs/voice-v4/matrix_v2/{name}/adapter.safetensors"
            out = f"runs/voice-v4/eval_v2/{name}"
            for pillar in [p.strip() for p in pil_str.split(",") if p.strip()]:
                tag = f"eval_{name}_{pillar}"
                if f"{tag}.tar" in existing_hf:
                    print(f"  [skip] {tag}.tar already on HF", flush=True)
                    continue
                if not adapter.exists():
                    fetch_and_unpack(f"{args.results_prefix}/train_{name}.tar", adapter)
                if pillar == "v3":
                    part_tar = STAGE / f"partial_{tag}.tar"
                    if f"partial_{tag}.tar" in existing_hf:
                        rc_p = subprocess.run(
                            f"hf buckets cp {BUCKET}/{args.results_prefix}/partial_{tag}.tar {part_tar}",
                            shell=True,
                            cwd=str(ROOT),
                            env=os.environ,
                        ).returncode
                        if rc_p == 0 and part_tar.exists():
                            run(f"tar -xf {part_tar} -C {ROOT}", cwd=ROOT)
                            part_tar.unlink(missing_ok=True)
                t_ev = time.perf_counter()
                mm_flag = f" --max-minutes {args.max_minutes}" if (pillar == "v3" and args.max_minutes > 0) else ""
                run(
                    f"python3 scripts/eval_v4_suite.py --adapter {adapter} --out {out} "
                    f"--mode play --pillars {pillar} --batch-size {args.eval_bs}{mm_flag}",
                    cwd=ROOT,
                )
                is_partial = False
                if pillar == "v3":
                    rep_f = ROOT / out / "v3/replies.jsonl"
                    n_ft = 0
                    if rep_f.exists():
                        import json as _json
                        n_ft = sum(1 for ln in rep_f.read_text().splitlines() if ln.strip() and _json.loads(ln).get("variant") == "finetuned")
                    if n_ft < 2732:
                        is_partial = True
                        tar_path = STAGE / f"partial_{tag}.tar"
                        run(f"tar -cf {tar_path} {out}", cwd=ROOT)
                        upload_tar(tar_path, f"{args.results_prefix}/partial_{tag}.tar")
                        tar_path.unlink(missing_ok=True)
                        print(f"=== [{name}] EVAL (v3) PAUSED AT {n_ft}/2732 & UPLOADED PARTIAL in {(time.perf_counter() - t_ev)/60:.1f} min ===", flush=True)
                if not is_partial:
                    tar_path = STAGE / f"{tag}.tar"
                    run(f"tar -cf {tar_path} {out}", cwd=ROOT)
                    upload_tar(tar_path, f"{args.results_prefix}/{tag}.tar")
                    tar_path.unlink(missing_ok=True)
                    print(f"=== [{name}] EVAL ({pillar}) DONE in {(time.perf_counter() - t_ev)/60:.1f} min ===", flush=True)

    names = [x.strip() for x in args.runs.split(",") if x.strip()]
    for name in names:
        t_run = time.perf_counter()
        if not args.skip_train:
            print(f"\n================ [COLAB TRAIN: {name}] ================", flush=True)
            # Auto-resume from resumable checkpoint on HF bucket if one exists
            ckpt_tar = STAGE / f"ckpt_{name}.tar"
            rc_ck = subprocess.run(
                f"hf buckets cp {BUCKET}/{args.results_prefix}/ckpt_{name}.tar {ckpt_tar}",
                shell=True,
                cwd=str(ROOT),
                env=os.environ,
            ).returncode
            if rc_ck == 0 and ckpt_tar.exists():
                run(f"tar -xf {ckpt_tar} -C {ROOT}", cwd=ROOT)
                ckpt_tar.unlink(missing_ok=True)
            mm_flag = f" --max-minutes {args.max_minutes}" if args.max_minutes > 0 else ""
            run(
                f"python3 scripts/run_v4_matrix.py --runs {name} --profile a100 --steps {args.steps} "
                f"--batch-size {args.train_bs} --grad-accum {args.train_ga} --out-root runs/voice-v4/matrix_v2{mm_flag}",
                cwd=ROOT,
            )
            run_dir = ROOT / f"runs/voice-v4/matrix_v2/{name}"
            import torch as _t
            cur_step = int(_t.load(run_dir / "state.pt", map_location="cpu", weights_only=False).get("step", 0)) if (run_dir / "state.pt").exists() else args.steps
            if cur_step < args.steps:
                ck_paths = [
                    f"runs/voice-v4/matrix_v2/{name}/adapter.safetensors",
                    f"runs/voice-v4/matrix_v2/{name}/config.json",
                    f"runs/voice-v4/matrix_v2/{name}/state.pt",
                ]
                ck_existing = [p for p in ck_paths if (ROOT / p).exists()]
                run(f"tar -cf {ckpt_tar} " + " ".join(ck_existing), cwd=ROOT)
                upload_tar(ckpt_tar, f"{args.results_prefix}/ckpt_{name}.tar")
                ckpt_tar.unlink(missing_ok=True)
                print(f"=== [{name}] PAUSED AT STEP {cur_step}/{args.steps} & UPLOADED RESUMABLE CKPT ===", flush=True)
                continue
            paths = [
                f"runs/voice-v4/matrix_v2/{name}/adapter.safetensors",
                f"runs/voice-v4/matrix_v2/{name}/config.json",
                f"runs/voice-v4/matrix_v2/{name}/diagnose.json",
            ]
            existing = [p for p in paths if (ROOT / p).exists()]
            tar_path = STAGE / f"train_{name}.tar"
            run(f"tar -cf {tar_path} " + " ".join(existing), cwd=ROOT)
            upload_tar(tar_path, f"{args.results_prefix}/train_{name}.tar")
            tar_path.unlink(missing_ok=True)
            print(f"=== [{name}] TRAIN+UPLOAD DONE in {(time.perf_counter() - t_run)/60:.1f} min ===", flush=True)

        if args.eval_pillars:
            adapter = ROOT / f"runs/voice-v4/matrix_v2/{name}/adapter.safetensors"
            if not adapter.exists():
                fetch_and_unpack(f"{args.results_prefix}/train_{name}.tar", adapter)
            out = f"runs/voice-v4/eval_v2/{name}"
            for pillar in [p.strip() for p in args.eval_pillars.split(",") if p.strip()]:
                t_ev = time.perf_counter()
                run(
                    f"python3 scripts/eval_v4_suite.py --adapter {adapter} --out {out} "
                    f"--mode play --pillars {pillar} --batch-size {args.eval_bs}",
                    cwd=ROOT,
                )
                tag = f"eval_{name}_{pillar}"
                tar_path = STAGE / f"{tag}.tar"
                run(f"tar -cf {tar_path} {out}", cwd=ROOT)
                upload_tar(tar_path, f"{args.results_prefix}/{tag}.tar")
                tar_path.unlink(missing_ok=True)
                print(f"=== [{name}] EVAL ({pillar}) DONE in {(time.perf_counter() - t_ev)/60:.1f} min ===", flush=True)

    print(f"\n=== ALL COLAB JOBS DONE in {(time.perf_counter() - t_all)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
