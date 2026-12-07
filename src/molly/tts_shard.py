"""One shard of voice-cloning jobs on a cloud GPU (`modal_data.py::tts`, the VoxCPM2 image).

Runs where the `molly` package cannot be imported (VoxCPM pins Python 3.12 and its own torch), so
it imports its two neighbours as plain modules: `shards` and `tts_worker`. A jobs file
(`stage2/tts/jobs/<part>.jsonl`, written by `molly.speaker.v3.write_tts_jobs`) holds `TTSJob`
fields plus `name`, the job's content-addressed cache file (`molly.tts.cache_path`). The run

  1. unpacks the reference clips the jobs clone from (`<root>/clips/...`, the same absolute paths
     the jobs were hashed with) out of the corpus shards,
  2. starts `procs` worker processes on the GPU (one VoxCPM2, ~5 GB, each),
  3. packs finished outputs into `stage2/tts/<part>-kNN` shards every `every` seconds and at the
     end, committing the volume each time: a container that dies keeps what it packed, and a
     rerun only does the jobs no shard has yet.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import shards


def _pack(cache: Path, prefix: Path, names: list[str], done: set[str]) -> int:
    ready = [n for n in names if n not in done and (cache / n).exists()]
    if not ready:
        return 0
    with shards.ShardWriter(prefix) as w:
        for n in ready:
            w.add_file(n, cache / n)
    done.update(ready)
    return len(ready)


def run(data: str, part: str, procs: int = 3, root: str = "/data/tears", cache: str = "/data/tts",
        every: float = 600.0, commit=None, limit: int | None = None, best_of: int | None = None) -> dict:  # fmt: skip
    """`limit`: only the first that many unpacked jobs (e.g. a speed test); `best_of`: cap every job's
    generations (the job keeps its name: its output stands in for the best of three)."""
    data_dir, cache_dir = Path(data), Path(cache)
    tts_dir = data_dir / "stage2" / "tts"
    rows = [json.loads(line) for line in (tts_dir / "jobs" / f"{part}.jsonl").read_text().splitlines() if line]
    have = shards.ShardReader(tts_dir)
    todo = [r for r in rows if r["name"] not in have][:limit]
    if best_of is not None:
        todo = [{**r, "best_of": min(r["best_of"], best_of)} for r in todo]
    print(f"{part}: {len(rows) - len(todo)} of {len(rows)} jobs already packed", flush=True)
    if not todo:
        return {"part": part, "jobs": len(rows), "done": 0, "missing": 0}
    t0 = time.time()
    wanted = {Path(r["ref_audio"]).relative_to(root).as_posix() for r in todo}
    unpacked = sum(shards.extract(c, root, only=wanted) for c in sorted((data_dir / "corpora").iterdir()))
    absent = [w for w in wanted if not (Path(root) / w).exists()]
    if absent:
        raise FileNotFoundError(f"{len(absent)} reference clips are in no corpus shard, e.g. {absent[:3]}")
    print(f"{part}: {unpacked} reference clips unpacked in {time.time() - t0:.0f} s", flush=True)

    cache_dir.mkdir(parents=True, exist_ok=True)
    work = Path("/tmp/tts-jobs")
    work.mkdir(exist_ok=True)
    workers = []
    for i in range(min(procs, len(todo))):
        path = work / f"{part}-{i}.jsonl"
        path.write_text("".join(json.dumps({**r, "out": str(cache_dir / r["name"])}) + "\n" for r in todo[i::procs]))
        log = (work / f"{part}-{i}.log").open("w")
        worker = Path(__file__).with_name("tts_worker.py")
        workers.append((subprocess.Popen([sys.executable, str(worker), str(path)], stdout=log, stderr=log), log))

    names = [r["name"] for r in todo]
    done: set[str] = set()
    k = len([p for p in shards.shards(tts_dir) if p.name.startswith(f"{part}-k")])
    last = time.time()
    while any(p.poll() is None for p, _ in workers):
        time.sleep(15)
        if time.time() - last >= every:
            n = _pack(cache_dir, tts_dir / f"{part}-k{k:02d}", names, done)
            if n:
                k += 1
                if commit:
                    commit()
            last = time.time()
            rate = len(done) / max(1e-9, time.time() - t0)
            print(f"{part}: {len(done)} of {len(todo)} packed ({rate * 60:.1f}/min)", flush=True)
    if _pack(cache_dir, tts_dir / f"{part}-k{k:02d}", names, done) and commit:
        commit()
    failed = []
    for i, (p, log) in enumerate(workers):
        log.close()
        if p.returncode:
            failed.append(i)
            print(f"--- worker {i} exited {p.returncode}:\n" + (work / f"{part}-{i}.log").read_text()[-3000:])
        elif limit:  # (a speed test: the decoder's steps per second)
            print(f"--- worker {i}: " + (work / f"{part}-{i}.log").read_text()[-200:].replace("\r", " | "))
    missing = len(todo) - len(done)
    return {"part": part, "jobs": len(rows), "done": len(done), "missing": missing, "failed_workers": failed,
            "seconds": round(time.time() - t0)}  # fmt: skip
