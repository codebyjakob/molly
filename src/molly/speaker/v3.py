"""The `data/voice-v3` build, step by step, as the cloud jobs (`modal_data.py`) run it.

Every step reads its inputs from the persistent volume, works on fast local disk and writes its
outputs as a few large files (binary shards, token datasets) into a directory of its own, so the
volume's commits stay fast and parallel workers never write the same file. Layout (under `data`):

    corpora/<corpus>/   part-*.bin / .json (16 kHz FLAC clips as `clips/<clip>.flac`) + manifest*.jsonl
    stage2/             the speaker build: profiles (TEARS + imported corpora), text bank, plans,
                        tts/ (shards of the cloned utterances), tokens/<split>/<kind>/
    clips/              pre-alignment's clip copies: clips.jsonl / clips.json and the front end's
                        update store (`molly.voice.clips`), prealign/ (the pre-aligned voice encoder)
    eval/               plans.jsonl, replies.jsonl (base playback), user_audio.bin + index

Local paths inside a container: the corpora are unpacked to `ROOT/clips/...` (`clip_path`), and a
step's build directory is a local copy (`LOCAL_BUILD`) of the files it needs.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path

from .. import shards
from . import sources

ROOT = "/data/tears"  # local: every corpus clip, unpacked from the shards
LOCAL_BUILD = "/data/build"
CORPORA = ("vctk", "l2arctic", "commonvoice", "librittsp", "paraspeechcaps-ears", "expresso")
VOICE_CORPORA = "ears,timit,voxceleb2,vctk,l2arctic,commonvoice"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------- wave 0
def preflight() -> dict:
    """Every download this build makes answers (size of each remote file, or the error)."""
    from huggingface_hub import HfApi

    out = {}
    urls = {
        "vctk": sources.VCTK_URL, "librispeech": sources.LIBRITTS_URL, "expresso": sources.EXPRESSO_URL,
        "librittsp_meta": sources.LIBRITTSP_URL + "metadata_w_style_prompt_tags_v230922.csv",
    }  # fmt: skip
    for name, url in urls.items():
        try:
            out[name] = sources._size(url)
        except Exception as e:
            out[name] = f"error: {e}"
    api = HfApi()
    for repo in (sources.L2ARCTIC_REPO, sources.CV_REPO, sources.PSC_REPO):
        try:
            out[repo] = len(api.list_repo_files(repo, repo_type="dataset"))
        except Exception as e:
            out[repo] = f"error: {e}"
    out["hf_token"] = "set" if os.environ.get("HF_TOKEN") else "missing"
    return out


def warm_models() -> None:
    """Fetch every model the build runs into the Hugging Face cache and torch.hub's directory (the
    `molly-hf` volume)."""
    from huggingface_hub import snapshot_download

    from ..asr import WHISPER
    from ..checkpoint import PERSONAPLEX_REPO
    from ..voice.encoders import BACKBONES, ECAPA, ReDimNet2, WavLMSV
    from ..voice.prealign import TEXT_MODEL

    for repo, revision in (
        (PERSONAPLEX_REPO, None),
        (WHISPER, None),
        BACKBONES["wavlm-base-plus"][:2],
        (ECAPA.CHECKPOINT, ECAPA.REVISION),
        (WavLMSV.CHECKPOINT, WavLMSV.REVISION),
        TEXT_MODEL,
    ):
        log(f"fetching {repo}")
        snapshot_download(repo, revision=revision)
    log(f"fetching {ReDimNet2.REPO}")
    ReDimNet2().load()


# ---------------------------------------------------------------------------------------- wave 1
def fetch(corpus: str, data: str | Path) -> int:
    out = Path(data) / "corpora" / corpus
    if (out / "manifest.jsonl").exists() and corpus != "librittsp":  # (librittsp: resumes part by part)
        return len((out / "manifest.jsonl").read_text().splitlines())
    if corpus == "vctk":
        return sources.fetch_vctk_mirror(out, cap=100)
    if corpus == "l2arctic":
        return sources.fetch_l2arctic(out, cap=60)
    if corpus == "librittsp":
        return sources.fetch_librittsp_mirror(out, cap=40)
    if corpus == "expresso":
        rows = sources.psc_rows([sources.hf_file(sources.PSC_REPO, f"data/{s}-00000-of-00001.parquet")
                                 for s in ("train_base", "dev")])  # fmt: skip
        return sources.fetch_expresso(out, sources.expresso_items(rows, cap=600))
    raise ValueError(f"unknown corpus {corpus!r}")


def cv_select(data: str | Path, cap: int = 15, speakers: int = 850) -> list[str]:
    """Choose the Common Voice clips (`chosen.json`); returns the mirror's audio tars to stream."""
    from huggingface_hub import HfApi

    out = Path(data) / "corpora" / "commonvoice"
    out.mkdir(parents=True, exist_ok=True)
    chosen_path = out / "chosen.json"
    if not chosen_path.exists():
        tsv = sources.hf_file(sources.CV_REPO, "transcript/en/train.tsv")
        chosen = sources.cv_select(tsv, cap=cap, speakers=speakers)
        chosen_path.write_text(json.dumps(chosen))
        log(f"common voice: {len(chosen)} clips of {len({c['speaker'] for c in chosen.values()})} speakers chosen")
    files = HfApi().list_repo_files(sources.CV_REPO, repo_type="dataset")
    return sorted(f for f in files if f.startswith("audio/en/train/") and f.endswith(".tar"))


def cv_tar(data: str | Path, tar: str) -> int:
    out = Path(data) / "corpora" / "commonvoice"
    part = "part-" + Path(tar).stem.rsplit("_", 1)[-1].zfill(3)
    if (out / f"{part}.json").exists():
        return -1
    chosen = json.loads((out / "chosen.json").read_text())
    for attempt in range(4):  # (the mirror's CDN cuts long streams now and then: start the tar again)
        try:
            return sources.fetch_commonvoice_tar(out, tar, chosen, part)
        except Exception as e:
            log(f"{tar}: attempt {attempt + 1} failed: {e!r}")
            time.sleep(30 * (attempt + 1))
    raise RuntimeError(f"{tar}: every attempt failed")


def manifest_items(corpus_dir: Path) -> list[dict]:
    items = []
    for path in sorted(corpus_dir.glob("manifest*.jsonl")):
        items += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return items


def materialize(data: str | Path, root: str | Path = ROOT, corpora=("tears", *CORPORA)) -> int:
    """Unpack the clips of `corpora` from their shards to local disk (`<root>/clips/...`)."""
    n = 0
    for corpus in corpora:
        path = Path(data) / "corpora" / corpus
        if path.exists():
            k = shards.extract(path, root)
            log(f"{corpus}: {k} clips unpacked")
            n += k
    return n


def import_corpora(data: str | Path, device: str = "cuda", root: str | Path = ROOT,
                   build: str | Path = LOCAL_BUILD) -> dict:  # fmt: skip
    """The stage-2 build's profiles: TEARS (`stage2/profiles.tears.jsonl`), the ParaSpeechCaps EARS
    captions on the TEARS clips, and every corpus audited, measured, split and binned with the TEARS
    edges (`molly.speaker.external.import_corpus`). Writes `stage2/profiles.jsonl` + meta + measures."""
    from .external import annotate, import_corpus, write_manifest

    data, build = Path(data), Path(build)
    stage2 = data / "stage2"
    build.mkdir(parents=True, exist_ok=True)
    shutil.copy(stage2 / "profiles.tears.jsonl", build / "profiles.jsonl")
    shutil.copy(stage2 / "profiles.meta.tears.json", build / "profiles.meta.json")
    if (stage2 / "measures.jsonl").exists():
        shutil.copy(stage2 / "measures.jsonl", build / "measures.jsonl")
    materialize(data, root)
    links = json.loads((data / "corpora" / "paraspeechcaps-ears" / "ears_links.json").read_text())
    report = {"annotated_tears_clips": annotate(build, links), "imported": {}}
    for corpus in CORPORA:
        items = manifest_items(data / "corpora" / corpus)
        if not items:
            log(f"{corpus}: no manifest, skipped")
            continue
        manifest = build / f"manifest-{corpus}.jsonl"
        write_manifest(items, manifest)
        n = import_corpus(build, root, manifest, max_clips=10**6, test=0.1, dev=0.05, device=device, workers=8)
        report["imported"][corpus] = {"manifest": len(items), "added": n}
        log(f"{corpus}: {n} of {len(items)} clips imported")
    meta = json.loads((build / "profiles.meta.json").read_text())
    report["speakers"] = meta.get("speakers")
    report["audits"] = [m.get("audit") for m in meta.get("imported", [])]
    for name in ("profiles.jsonl", "profiles.meta.json", "measures.jsonl"):
        shutil.copy(build / name, stage2 / name)
    rows = [json.loads(line) for line in (build / "profiles.jsonl").read_text().splitlines()]
    report["clips"] = dict(Counter(f"{r['corpus']}/{r['split']}" for r in rows))
    (stage2 / "import_report.json").write_text(json.dumps(report, indent=1))
    return report


# --------------------------------------------------------------------------- wave 2: clip copies
def _clips_config(build: Path, out: Path, **kw):
    from ..voice.clips import ClipsConfig

    return ClipsConfig(data=str(build), root=ROOT, out=str(out), **kw)


def clips_embed(data: str | Path, shards: list[int], total: int, workers: int = 8,
                gpu_seconds: float = 240.0) -> list[dict]:  # fmt: skip
    """Shards `shards` (of `total`) of the clip copies through Mimi and the front end
    (`clips/updates/*.part-NN.bin`, `clips/records/part-NN.jsonl`): every train / dev clip of the
    build, 3 views + shift items. Each shard runs as a `molly voice clips` process of its own on this
    container's GPU: one process's frame loop holds one CPU core and leaves most of the GPU idle. The
    processes share the CPUs (`workers` preparing clips in all) and `gpu_seconds` of padded audio."""
    import subprocess
    import sys

    data = Path(data)
    build, out = Path(LOCAL_BUILD), Path("/data/clips")
    todo = [s for s in shards if not (data / "clips" / "records" / f"part-{s:02d}.jsonl").exists()]
    if not todo:
        return [{"shard": s, "skipped": True} for s in shards]
    build.mkdir(parents=True, exist_ok=True)
    for name in ("profiles.jsonl", "profiles.meta.json"):
        shutil.copy(data / "stage2" / name, build / name)
    materialize(data, ROOT)
    t0, n = time.time(), len(todo)
    threads = str(max(1, (os.cpu_count() or n) // n))  # (os.cpu_count follows the container's PYTHON_CPU_COUNT)
    env = {**os.environ, "OMP_NUM_THREADS": threads, "PYTHON_CPU_COUNT": threads}
    args = ["--data", str(build), "--root", ROOT, "--out", str(out), "--shards", str(total), "--stop-after", "embed",
            "--workers", str(max(1, workers // n)), "--max-batch-seconds", str(gpu_seconds / n)]  # fmt: skip
    cli = [sys.executable, "-c", "from molly import main; main()", "voice", "clips", *args]
    procs = {s: subprocess.Popen([*cli, "--shard", str(s)], env=env) for s in todo}
    failed = [s for s, p in procs.items() if p.wait()]
    done = []
    for s in todo:
        records = out / "records" / f"part-{s:02d}.jsonl"
        if s in failed:
            continue
        for path in [*(out / "updates").glob(f"*.part-{s:02d}.bin"), records]:
            target = data / "clips" / path.relative_to(out)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(path, target.with_suffix(".tmp"))
            target.with_suffix(".tmp").replace(target)
        done.append({"shard": s, "copies": len(records.read_text().splitlines()), "seconds": round(time.time() - t0)})
    if failed:
        raise RuntimeError(f"clip shards {failed} failed (finished and kept: {[d['shard'] for d in done]})")
    return done


def clips_merge(data: str | Path, shards: int, llm: bool = False) -> dict:
    """The embedded shards merged into `clips/`: `clips.jsonl`, `clips.json` and the update store
    (`llm`: with the descriptions of a text LLM, cached in `clips/llm.jsonl`)."""
    from ..voice.clips import build_clips

    data = Path(data)
    out = Path("/data/clips")
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(data / "clips" / "records", out / "records")
    shutil.copytree(data / "clips" / "updates", out / "updates")
    if llm and (data / "clips" / "llm.jsonl").exists():
        shutil.copy(data / "clips" / "llm.jsonl", out / "llm.jsonl")
    build_clips(_clips_config(data / "stage2", out, shards=shards, llm=llm))
    info = json.loads((out / "clips.json").read_text())
    for path in [out / "clips.jsonl", out / "clips.json", out / info["store"], *out.glob("llm.jsonl")]:
        shutil.copy(path, data / "clips" / path.relative_to(out))
    return {"copies": info["copies"], "rows": info["rows"], "store": info["store"]}


# ------------------------------------------------------------------------- wave 2: TTS (stage 2)
def write_tts_jobs(plans: list[dict], transcripts: dict[str, str], tts_dir: str | Path, parts: int) -> dict:
    """The TTS jobs of `plans` as `parts` balanced job files
    `<tts_dir>/jobs/part-NNN.jsonl` (best-of-3 jobs count three times). Hashed with the cloud's clip
    root (`ROOT`), so planning can run anywhere."""
    from dataclasses import asdict

    from ..tts import cache_path
    from .channel import tts_job

    jobs = {tts_job(p, t["say"], ROOT, transcripts[p["clip"]]) for p in plans for t in p["turns"] if t.get("say")}
    order = sorted(jobs, key=lambda j: (-j.best_of, j.ref_audio, j.text))
    load = [0] * parts
    buckets: list[list] = [[] for _ in range(parts)]
    for job in order:
        k = min(range(parts), key=load.__getitem__)
        buckets[k].append(job)
        load[k] += job.best_of * (1 + len(job.text) / 60)
    out = Path(tts_dir) / "jobs"
    out.mkdir(parents=True, exist_ok=True)
    for k, bucket in enumerate(buckets):
        rows = [{**asdict(j), "name": cache_path(j, "").name} for j in bucket]
        (out / f"part-{k:03d}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return {"jobs": len(jobs), "generations": sum(j.best_of for j in jobs), "parts": parts}


# ------------------------------------------------------------------------- wave 3: render a part
def render_part(data: str | Path, part: str, max_seconds: float = 40.0, batch_size: int | None = None,
                verify: bool = True, embed: bool = True, voice: str = "") -> dict:  # fmt: skip
    """PersonaPlex plays the plans of `stage2/plans/parts/<part>.jsonl` (cloned user speech from the
    TTS shards), then (`verify`) the user audio is rebuilt and checked against the codes it played
    (`molly speaker audio`) and (`embed`) the voice front end caches every update (`molly voice embed`).
    Writes `stage2/parts/<part>/tokens/<split>/<kind>/`."""
    from contextlib import ExitStack

    import torch

    from ..checkpoint import PERSONAPLEX_REPO, load_inference_lm, load_mimi, load_text_tokenizer
    from ..data import TokenDatasetWriter
    from ..tts import cache_path
    from .build import voice_turns, write_plans
    from .channel import CHANNEL_VERSION, tts_job
    from .plan import KINDS
    from .profiles import load_profiles
    from .render import Renderer

    data = Path(data)
    stage2 = data / "stage2"
    done = stage2 / "parts" / part / "done.json"
    if done.exists():
        return json.loads(done.read_text())
    t0 = time.time()
    build = Path(LOCAL_BUILD) / part
    if build.exists():
        shutil.rmtree(build)
    build.mkdir(parents=True)
    for name in ("profiles.jsonl", "profiles.meta.json"):
        shutil.copy(stage2 / name, build / name)
    plans = [json.loads(line) for line in (stage2 / "plans" / "parts" / f"{part}.jsonl").read_text().splitlines()]
    write_plans(build / "plans" / f"{part}.jsonl", plans)
    transcripts = {r["clip"]: r["transcript"] for r in load_profiles(build)}
    clips = {p["clip"] for p in plans}
    clips |= {t["clip"] for p in plans for t in p["turns"] if isinstance(t.get("clip"), str)}
    from .corpora import clip_path

    wanted = {clip_path("", c).as_posix() for c in clips}
    for corpus in sorted((data / "corpora").iterdir()):
        shards.extract(corpus, ROOT, only=wanted)
    jobs = {tts_job(p, t["say"], ROOT, transcripts[p["clip"]]) for p in plans for t in p["turns"] if t.get("say")}
    tts = {j: cache_path(j, build / "tts") for j in jobs}
    shards.extract(stage2 / "tts", build / "tts", only={p.name for p in tts.values()})
    missing = [j for j, p in tts.items() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(tts)} TTS outputs are in no shard, e.g. {missing[0]}")
    log(f"{part}: {len(plans)} plans, {len(clips)} clips, {len(tts)} utterances ready ({time.time() - t0:.0f} s)")

    lm = load_inference_lm(PERSONAPLEX_REPO, "cuda")
    mimi, tokenizer = load_mimi(PERSONAPLEX_REPO, device="cuda"), load_text_tokenizer(PERSONAPLEX_REPO)
    renderer = Renderer(lm, mimi, tokenizer, ROOT, transcripts, tts, batch_size, max_seconds)
    log(f"{part}: batch size {renderer.batch_size}")
    rendered = 0
    with ExitStack() as stack:
        writers = {}
        for batch in renderer(plans, 0):
            for plan, prompt, sim in batch:
                key = (plan["id"].split("/")[0], plan["kind"])
                if key not in writers:
                    writers[key] = stack.enter_context(TokenDatasetWriter(build / "tokens" / key[0] / key[1]))
                meta = {"id": plan["id"], "turns": sim.turns, "truncated": sim.truncated,
                        "unanswered": sim.unanswered, "channel_version": CHANNEL_VERSION,
                        "voice_turns": [t for t in voice_turns(plan) if t < len(sim.turns)]}  # fmt: skip
                mask = torch.cat((torch.zeros(prompt.shape[-1], dtype=torch.bool), sim.mask))
                writers[key].add(torch.cat((prompt, sim.codes), dim=1), prompt.shape[-1], meta, mask)
                rendered += 1
            if rendered and rendered % 200 < renderer.batch_size:
                log(f"{part}: {rendered} of {len(plans)} rendered ({time.time() - t0:.0f} s)")
    t_render = time.time() - t0
    del renderer, lm
    torch.cuda.empty_cache()
    report = {"part": part, "plans": len(plans), "rendered": rendered, "render_seconds": round(t_render)}
    assert all(k in KINDS for _, k in writers)
    if verify:
        from .user_audio import write_user_audio

        write_user_audio(build, ROOT)
        scores = []
        for info in build.glob("tokens/*/*/user_audio.json"):
            scores += json.loads(info.read_text())["agreement"]
        report["agreement"] = {"min": min(scores), "mean": sum(scores) / len(scores),
                               "below_0.999": sum(s < 0.999 for s in scores)}  # fmt: skip
    if embed:
        from ..voice.cache import write_voice_caches

        write_voice_caches(build, voice)
    dest = stage2 / "parts" / part
    shutil.copytree(build / "tokens", dest / "tokens", dirs_exist_ok=True)
    report["seconds"] = round(time.time() - t0)
    done.write_text(json.dumps(report))
    return report


def merge_datasets(parts: list[Path], out: Path) -> int:
    """Concatenate token datasets (tokens, index, user audio, voice caches) into `out`."""
    import numpy as np

    out.mkdir(parents=True, exist_ok=True)
    examples, meta, masks, agreement = [], [], [], []
    rows = 0
    voice: dict[str, dict] = {}
    with (out / "tokens.bin").open("wb") as tok, (out / "user_audio.bin").open("wb") as aud:
        for part in parts:
            index = json.loads((part / "index.json").read_text())
            k = index["num_streams"]
            n = len(index["examples"])
            examples += [[o + rows, length, p] for o, length, p in index["examples"]]
            meta += index.get("meta", [{}] * n)
            masks += index.get("masks") or [[] for _ in range(n)]
            tok.write((part / "tokens.bin").read_bytes())
            info = part / "user_audio.json"
            if info.exists():
                ua = json.loads(info.read_text())
                aud.write((part / "user_audio.bin").read_bytes())
                agreement += ua["agreement"]
                frame_samples = ua["frame_samples"]
                sample_rate = ua["sample_rate"]
            for vjson in (part / "voice").glob("*.json"):
                name = vjson.stem
                v = json.loads(vjson.read_text())
                npz = np.load(vjson.with_suffix(".npz"))
                acc = voice.setdefault(name, {"info": v, "offsets": [np.zeros(1, np.int64)], "frames": [], "rows": [],
                                              "entries": 0, "store_rows": 0, "stores": []})  # fmt: skip
                acc["offsets"].append(npz["offsets"][1:] + acc["entries"])
                acc["frames"].append(npz["frames"])
                acc["rows"].append(npz["rows"] + acc["store_rows"])
                acc["entries"] += int(npz["offsets"][-1])
                acc["store_rows"] += v["store_rows"]
                acc["stores"].append(vjson.parent / v["store"])
            rows += sum(length for _, length, _ in index["examples"])
    if not agreement:
        (out / "user_audio.bin").unlink()
    index = {"num_streams": k, "examples": examples, "meta": meta}
    if any(masks):
        index["masks"] = masks
    (out / "index.json").write_text(json.dumps(index))
    if agreement:
        if len(agreement) != len(examples):
            raise ValueError(f"{out}: user audio of {len(agreement)} examples for {len(examples)}")
        info = {"sample_rate": sample_rate, "frame_samples": frame_samples, "agreement": agreement}
        (out / "user_audio.json").write_text(json.dumps(info))
    for name, acc in voice.items():
        vdir = out / "voice"
        vdir.mkdir(exist_ok=True)
        with (vdir / f"{name}.bin").open("wb") as fh:
            for store in acc["stores"]:
                fh.write(store.read_bytes())
        np.savez(vdir / f"{name}.npz", offsets=np.concatenate(acc["offsets"]), frames=np.concatenate(acc["frames"]),
                 rows=np.concatenate(acc["rows"]))  # fmt: skip
        info = acc["info"] | {"examples": len(examples), "updates": acc["entries"], "store": f"{name}.bin",
                              "store_rows": acc["store_rows"]}  # fmt: skip
        (vdir / f"{name}.json").write_text(json.dumps(info))
    return len(examples)


def merge_parts(data: str | Path) -> dict:
    """Every rendered part's datasets merged into `stage2/tokens/<split>/<kind>/`."""
    from collections import defaultdict

    stage2 = Path(data) / "stage2"
    groups = defaultdict(list)
    for index in sorted(stage2.glob("parts/*/tokens/*/*/index.json")):
        ds = index.parent
        if index.parents[3].name.startswith("shootout"):
            continue  # (the GPU shootout's renders are not training data)
        groups[(ds.parent.name, ds.name)].append(ds)
    out = {}
    for (split, kind), parts in sorted(groups.items()):
        dest = Path("/data/merge") / split / kind
        if dest.exists():
            shutil.rmtree(dest)
        out[f"{split}/{kind}"] = merge_datasets(parts, dest)
        final = stage2 / "tokens" / split / kind
        if final.exists():
            shutil.rmtree(final)
        shutil.copytree(dest, final)
    return out


# ------------------------------------------------------------------------------- stage-2 planning
MIX = {  # train 3000 = voice 900, paraling 450, tailored 600 (300 pairs), normal 240, stereo 300 (150 pairs),
    # replay 510
    "voice_share": 0.30, "paraling_share": 0.15, "tailored_share": 0.20, "normal_share": 0.08, "stereo_share": 0.10,
    "replay_share": 0.17, "replay_reuse": 4, "multi_turn": 0.3, "describe": 0.3, "bundle": 0.2, "noise": 0.3,
    "reverb": 0.3, "balanced": True, "perturbed": 0.2, "abstain": "education,weight", "hedge": "height,ethnicity",
    "degraded": 0.1,
    "invert": 0.55, "invert_voice": 0.5, "exclude": "expressiveness", "pairs": True, "voice_corpora": VOICE_CORPORA,
    "paraling_tags": 0.3, "align": True, "tts_best_of": False, "effort_lufs": True, "varied": True,
}  # fmt: skip
COUNTS = {"train": 3000, "dev": 450}
EVAL_CORPORA = ("ears", "timit", "voxceleb2")  # the frozen suite: TEARS test speakers (206)
EVAL_CONDITIONS = (  # (half the proposal's counts: VoxCPM2 TTS and playback cost more than planned)
    "clean:150,multi_turn:75,noise20:75,noise10:75,noise5:75,reverb:75,pitch+2:75,pitch-2:75,tempo1.25:75,"
    "tempo0.8:75,sa:75,normal:75,balanced:150,lufs-36:50,lufs-27:50,lufs-18:50,paraling:100,tailored:75,"
    "stereo:75,zeroshot:75"
)  # (swap / masked need the fine-tuned model's voice embedding: they replay `clean` at evaluation time)


def plan_stage2(build: str | Path, llm=None, parts: int = 6, replay_parts: int = 2, tts_parts: int = 7,
                seed: int = 0, made: set[str] = frozenset()) -> dict:  # fmt: skip
    """The stage-2 plans (`plans/{train,dev}.jsonl`) with their scripted replies (`llm`: the tailored
    and the rewritten voice / paraling replies; offline mode collects its prompts), the frozen eval
    plans (`eval/plans.jsonl`), and the render parts: whole (voice, role) buckets per part
    (`plans/parts/part-N.jsonl`, 40 s; replay in `replay-N.jsonl`, 60 s). Asserts that no scripted
    text names the held-out dimension before anything is rendered. `made`: TTS outputs (cache names)
    already synthesized as best of three: a plan whose questions all have one keeps `"best_of"`."""
    from collections import defaultdict

    from .build import write_plans
    from .evaluate import condition_plans
    from .plan import MixConfig, Planner, blocklist_hits, fill_scripted, fill_tailored
    from .profiles import load_profiles
    from .text import TextBank

    build = Path(build)
    profiles = load_profiles(build)
    bank = TextBank.load(build / "text.json")
    mix = MixConfig(**MIX)
    plans = {}
    for split, n in COUNTS.items():
        rows = Planner(profiles, bank, split, mix, seed).mix_plans(n)
        for p in rows:
            p["id"] = f"{split}/" + p["id"].split("/", 1)[1]
        fill_tailored(rows, llm)
        if llm is not None:
            fill_scripted(rows, llm, mix.excluded, kinds=("voice", "paraling"))
        plans[split] = rows
    every = [p for ps in plans.values() for p in ps]
    transcripts = {r["clip"]: r["transcript"] for r in profiles}
    if made:
        from ..tts import cache_path
        from .channel import tts_job

        for p in every:
            best = {**p, "align": "best_of"}
            says = [t["say"] for t in p["turns"] if t.get("say")]
            if (
                p.get("align") is True
                and says
                and all(cache_path(tts_job(best, s, ROOT, transcripts[p["clip"]]), "").name in made for s in says)
            ):
                p["align"] = "best_of"
    hits = blocklist_hits(every, mix.excluded)
    report = {"plans": {s: dict(Counter(p["kind"] for p in ps)) for s, ps in plans.items()},
              "blocklist_hits": hits[:20]}  # fmt: skip
    from ..llm import spent

    if llm is not None and getattr(llm, "offline", None) and spent().get("unanswered"):
        report["unanswered"] = spent()["unanswered"]
        return report  # (offline: the prompts are collected; plan again once they are answered)
    if hits:
        raise AssertionError(f"{len(hits)} scripted texts name a held-out dimension, e.g. {hits[:3]}")
    for split, rows in plans.items():
        write_plans(build / "plans" / f"{split}.jsonl", rows)

    test = [r for r in profiles if r.get("corpus") in EVAL_CORPORA]
    evals = condition_plans(test, bank, EVAL_CONDITIONS.split(","), 150, seed)
    write_plans(build / "eval" / "plans.jsonl", evals)
    report["eval"] = dict(Counter(p["condition"] for p in evals))
    report["eval_speakers"] = len({p["speaker"] for p in evals})

    # render parts: whole (voice, role) buckets, balanced by planned words
    def weight(p):
        return 1 + sum(len((t.get("say") or "").split()) + len((t.get("reply") or "").split()) for t in p["turns"]) / 40

    out = build / "plans" / "parts"
    if out.exists():
        shutil.rmtree(out)
    report["parts"] = {}
    for name, k, keep in (("part", parts, lambda p: p["kind"] != "replay"),
                          ("replay", replay_parts, lambda p: p["kind"] == "replay")):  # fmt: skip
        buckets = defaultdict(list)
        for p in every:
            if keep(p):
                buckets[p["voice"], p["role"]].append(p)
        load, assigned = [0.0] * k, [[] for _ in range(k)]
        for _, group in sorted(buckets.items(), key=lambda kv: -sum(map(weight, kv[1]))):
            i = min(range(k), key=load.__getitem__)
            assigned[i] += group
            load[i] += sum(map(weight, group))
        for i, group in enumerate(assigned):
            write_plans(out / f"{name}-{i}.jsonl", group)
            report["parts"][f"{name}-{i}"] = len(group)
    report["tts"] = write_tts_jobs([*every, *evals], transcripts, build / "tts", tts_parts)
    return report


# ------------------------------------------------------------------------------------ eval: playback
def eval_playback(data: str | Path, part: int, parts: int, batch_size: int | None = None, adapter: str | None = None,
                  out: str | Path | None = None, extra: str | None = None) -> dict:  # fmt: skip
    """One model's answers to the eval plans `part::parts` (`<out>/replies/part-N.jsonl`, default
    `out`: `eval/`), `molly.speaker.evaluate.play` with its timing: the base model ("base"), or
    `adapter` ("finetuned", with its voice embedding's swap interventions). `extra`: conditions
    after the frozen suite (`eval/plans.jsonl`) that replay its `clean` plans, e.g.
    `swap:150,masked:150,swap_masked:150`; part 0 then writes all plans to `<out>/plans.jsonl`.
    Merge both variants' parts into one `replies.jsonl` next to the plans to score them with `molly
    speaker eval` (`--data <data>/stage2 --root ROOT`, the same conditions, 150 conversations)."""
    import torch

    from ..checkpoint import PERSONAPLEX_REPO, load_inference_lm, load_mimi, load_text_tokenizer
    from ..tts import cache_path
    from .build import text_bank, write_plans
    from .channel import tts_job
    from .corpora import clip_path
    from .evaluate import TIMING, _swap_voices, condition_plans, play
    from .profiles import load_profiles
    from .render import Renderer

    data = Path(data)
    stage2 = data / "stage2"
    out = Path(out) if out else data / "eval"
    plans = [json.loads(line) for line in (data / "eval" / "plans.jsonl").read_text().splitlines()]
    if extra:  # (the frozen plans come first: their answers stay comparable)
        test = [r for r in load_profiles(stage2) if r.get("corpus") in EVAL_CORPORA]
        every = condition_plans(test, text_bank(stage2, llm=False), f"{EVAL_CONDITIONS},{extra}".split(","), 150, 0)
        if every[: len(plans)] != plans:
            raise ValueError("the eval plans no longer match the frozen eval/plans.jsonl")
        plans = every
        if part == 0:
            out.mkdir(parents=True, exist_ok=True)
            write_plans(out / "plans.jsonl", plans)
    plans = plans[part::parts]
    dest = out / "replies" / f"part-{part}.jsonl"
    local = Path(LOCAL_BUILD) / f"eval-{hashlib.sha1(str(out).encode()).hexdigest()[:8]}-{part}.jsonl"
    local.parent.mkdir(parents=True, exist_ok=True)
    local.unlink(missing_ok=True)  # (a warm container may have run another model's part)
    if dest.exists():
        shutil.copy(dest, local)
    profiles = map(json.loads, (stage2 / "profiles.jsonl").read_text().splitlines())
    transcripts = {r["clip"]: r["transcript"] for r in profiles}
    clips = {p["clip"] for p in plans} | {p["swap_clip"] for p in plans if p.get("swap_clip")}
    clips |= {t["clip"] for p in plans for t in p["turns"] if isinstance(t.get("clip"), str)}
    wanted = {clip_path("", c).as_posix() for c in clips}
    for corpus in sorted((data / "corpora").iterdir()):
        shards.extract(corpus, ROOT, only=wanted)
    jobs = {tts_job(p, t["say"], ROOT, transcripts[p["clip"]]) for p in plans for t in p["turns"] if t.get("say")}
    tts_dir = Path(LOCAL_BUILD) / "eval-tts"
    tts = {j: cache_path(j, tts_dir) for j in jobs}
    shards.extract(stage2 / "tts", tts_dir, only={p.name for p in tts.values()})
    missing = [j for j, p in tts.items() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(tts)} eval TTS outputs are in no shard")
    t0 = time.time()
    lm = load_inference_lm(PERSONAPLEX_REPO, "cuda", adapter=adapter)
    mimi, tokenizer = load_mimi(PERSONAPLEX_REPO, device="cuda"), load_text_tokenizer(PERSONAPLEX_REPO)
    overrides = _swap_voices(lm, mimi, plans, ROOT) if adapter and lm.voice is not None else None
    renderer = Renderer(lm, mimi, tokenizer, ROOT, transcripts, tts, batch_size, 60.0, timing=TIMING,
                        overrides=overrides)  # fmt: skip
    play(renderer, plans, "finetuned" if adapter else "base", tokenizer, local)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(local, dest)
    n = len(local.read_text().splitlines())
    del renderer, lm
    torch.cuda.empty_cache()
    return {"out": str(out), "part": part, "plans": len(plans), "replies": n, "seconds": round(time.time() - t0)}
