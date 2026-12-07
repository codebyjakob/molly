"""Binary shards: many small files packed back to back into one `.bin`, with a JSON index.

A Modal volume (or any network file system) commits and reads thousands of small files slowly;
one large file is fast. Workers therefore write a shard per job, and readers either read members
in place (`ShardReader.read`) or unpack them to fast local disk (`extract`) before running code
that wants file paths (the TTS cache, the corpus clips):

    <prefix>.bin    the members' bytes, back to back (each member exactly as its file was)
    <prefix>.json   {"version": 1, "files": [[name, offset, size], ...]}, written last: a shard
                    without its index is unfinished and ignored

    with ShardWriter("corpora/vctk/part-000") as w:
        w.add("clips/vctk/p225/p225_001.flac", Path("p225_001.flac").read_bytes())
    extract("corpora/vctk", "/data/tears")     # every finished shard under the directory
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path


class ShardWriter:
    def __init__(self, prefix: str | Path) -> None:
        self.prefix = Path(prefix)
        self.prefix.parent.mkdir(parents=True, exist_ok=True)
        self.index_path = self.prefix.with_name(self.prefix.name + ".json")
        self.index_path.unlink(missing_ok=True)
        self._file = self.prefix.with_name(self.prefix.name + ".bin").open("wb")
        self.files: list[list] = []
        self._names: set[str] = set()
        self.offset = 0

    def add(self, name: str, data: bytes) -> None:
        if name in self._names:
            raise ValueError(f"{name} is already in {self.prefix}")
        self._names.add(name)
        self._file.write(data)
        self.files.append([name, self.offset, len(data)])
        self.offset += len(data)

    def add_file(self, name: str, path: str | Path) -> None:
        self.add(name, Path(path).read_bytes())

    def close(self) -> None:
        if self._file.closed:
            return
        self._file.close()
        tmp = self.index_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"version": 1, "files": self.files}))
        tmp.replace(self.index_path)

    def __enter__(self) -> ShardWriter:
        return self

    def __exit__(self, exc_type, *exc) -> None:
        if exc_type is None:
            self.close()
        else:  # (no index: the shard stays unfinished)
            self._file.close()


def shards(path: str | Path) -> list[Path]:
    """The finished shards (their prefixes) of a directory, or the one shard `path` names."""
    path = Path(path)
    if path.with_name(path.name + ".json").exists() and path.with_name(path.name + ".bin").exists():
        return [path]
    if not path.is_dir():
        return []
    return sorted(p.with_suffix("") for p in path.rglob("*.json") if p.with_suffix(".bin").exists())


class ShardReader:
    """Random access to the members of one or more shards (a directory of them, or one prefix)."""

    def __init__(self, path: str | Path) -> None:
        self.members: dict[str, tuple[Path, int, int]] = {}
        for prefix in shards(path):
            index = json.loads(prefix.with_name(prefix.name + ".json").read_text())
            data = prefix.with_name(prefix.name + ".bin")
            for name, offset, size in index["files"]:
                self.members[name] = (data, offset, size)

    def __contains__(self, name: str) -> bool:
        return name in self.members

    def __len__(self) -> int:
        return len(self.members)

    def __iter__(self) -> Iterator[str]:
        return iter(self.members)

    def read(self, name: str) -> bytes:
        data, offset, size = self.members[name]
        with data.open("rb") as f:
            f.seek(offset)
            return f.read(size)


def extract(path: str | Path, dest: str | Path, only=None) -> int:
    """Unpack every member of the shards under `path` (or the names in `only`) to `dest/<name>`,
    skipping files that already have the right size. Returns how many files were written."""
    dest = Path(dest)
    wanted = None if only is None else set(only)
    written = 0
    for prefix in shards(path):
        index = json.loads(prefix.with_name(prefix.name + ".json").read_text())
        with prefix.with_name(prefix.name + ".bin").open("rb") as f:
            for name, offset, size in index["files"]:
                if wanted is not None and name not in wanted:
                    continue
                out = dest / name
                if out.exists() and out.stat().st_size == size:
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                f.seek(offset)
                tmp = out.with_name(out.name + f".{os.getpid()}.tmp")
                tmp.write_bytes(f.read(size))
                tmp.replace(out)
                written += 1
    return written


def pack_dir(src: str | Path, prefix: str | Path, under: str = "", pattern: str = "*") -> int:
    """Pack every file under `src` matching `pattern` as `<under>/<path relative to src>`."""
    src = Path(src)
    n = 0
    with ShardWriter(prefix) as w:
        for path in sorted(p for p in src.rglob(pattern) if p.is_file()):
            rel = path.relative_to(src).as_posix()
            w.add_file(f"{under}/{rel}" if under else rel, path)
            n += 1
    return n
