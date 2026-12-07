"""The voice front end's updates of token datasets (`molly voice embed`), and their statistics.

Training never runs the front end: it reads every update from here. A cache has two parts:

    a store    float16 `[rows, F]`: update features (`molly.voice.frontend.Layout`), appended as they
               are made, so no build holds them in memory (an update of WavLM Large is 200 KB)
    an index   per token dataset, `voice/<name>.npz`: `offsets[examples + 1]` (each example's first
               entry), and per entry its `frames` (the dialogue frame after which the update was made)
               and `rows` (its row in the store); `voice/<name>.json` holds the front end's options, F,
               the counts and the store's path relative to it (written last: the cache is then done)

A dataset's own store is `voice/<name>.bin` (`molly voice embed`); `<name>` is the front end's
options (`FrontEndConfig.name`), so each setting has its own cache. The front end streams the
examples' dialogues in lockstep batches, frame by frame, exactly as it would live; the user's
semantic codes come from the token grid.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

from ..data import TokenDataset, TokenMixture
from .frontend import FrontEnd, FrontEndConfig


def token_datasets(data: str | Path) -> list[Path]:
    """The token datasets of a `molly speaker build` directory, or `data` itself if it is one."""
    data = Path(data)
    return [data] if (data / "index.json").exists() else sorted(p.parent for p in data.glob("tokens/*/*/index.json"))


class UpdateStore:
    """An append-only file of update features (float16 rows of `size`)."""

    def __init__(self, path: Path, size: int) -> None:
        self.path, self.size, self.rows = Path(path), size, 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("wb")

    def add(self, features: np.ndarray) -> int:
        """Append one update's features; returns its row."""
        if features.shape != (self.size,):
            raise ValueError(f"expected {self.size} features, got {features.shape}")
        self._file.write(np.asarray(features, np.float16).tobytes())
        self.rows += 1
        return self.rows - 1

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> UpdateStore:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def write_index(dataset: Path, cfg: FrontEndConfig, entries: list[list[tuple[int, int]]], store: UpdateStore) -> None:
    """The index of a token dataset's cache: `entries[example]` = its updates as (frame, store row)."""
    out = Path(dataset) / "voice"
    out.mkdir(parents=True, exist_ok=True)
    name = cfg.name
    done = out / f"{name}.json"
    done.unlink(missing_ok=True)
    flat = [e for es in entries for e in es]
    offsets = np.concatenate(([0], np.cumsum([len(es) for es in entries]))).astype(np.int64)
    frames = np.array([f for f, _ in flat], np.int64)
    rows = np.array([r for _, r in flat], np.int64)
    np.savez(out / f"{name}.npz", offsets=offsets, frames=frames, rows=rows)
    info = {"frontend": json.loads(cfg.to_json()), "size": store.size, "examples": len(entries)}
    info |= {"updates": len(flat), "store": os.path.relpath(store.path, out), "store_rows": store.rows}
    done.write_text(json.dumps(info))


@torch.no_grad()
def embed_dataset(ds: TokenDataset, frontend: FrontEnd, batch_size: int = 16) -> None:
    from tqdm import tqdm

    if not len(ds):
        return
    cfg = frontend.cfg
    done = ds.path / "voice" / f"{cfg.name}.json"
    if done.exists() and json.loads(done.read_text())["examples"] == len(ds):
        return
    ds.frames("user_audio")  # (raises if the dataset lacks it)
    order = np.argsort(ds.examples[:, 2] - ds.examples[:, 1], kind="stable")  # longest dialogue first
    entries: list[list[tuple[int, int]]] = [[] for _ in range(len(ds))]
    with UpdateStore(ds.path / "voice" / f"{cfg.name}.bin", cfg.layout.size) as store:
        for b in tqdm(range(0, len(ds), batch_size), desc=str(ds.path), unit="batch"):
            idx = [int(i) for i in order[b : b + batch_size]]
            audio = [ds.dialogue(i, "user_audio").astype(np.float32) / 32767 for i in idx]
            code0 = [ds.dialogue(i, "user_codes")[:, 0].astype(np.int64) for i in idx]
            for i, us in zip(idx, frontend.run(audio, code0), strict=True):
                entries[i] = [(u.frame, store.add(u.features)) for u in us]
    write_index(ds.path, cfg, entries, store)


def write_voice_caches(data: str | Path, spec: str, device: str = "cuda", batch_size: int = 16) -> None:
    """The cache of the front end of the voice spec `spec` (`VoiceConfig`) for every token dataset of `data`."""
    from .embedding import VoiceConfig

    cfg = VoiceConfig.parse(spec).frontend
    frontend = FrontEnd(cfg, device)
    print(f"voice front end -> voice/{cfg.name}")
    for path in token_datasets(data):
        try:
            embed_dataset(TokenDataset(path), frontend, batch_size)
        except FileNotFoundError as e:
            print(f"skipped: {e}")


def store_stats(store: np.ndarray, rows: np.ndarray, chunk_values: int = 2**24) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and standard deviation of every feature over the update rows `rows` of `store` (each once),
    `chunk_values` values at a time (float64: 128 MB)."""
    rows = np.unique(rows)
    if not len(rows):
        raise ValueError("no updates to standardize by")
    total = square = 0.0
    chunk = max(1, chunk_values // max(1, store.shape[-1]))
    for a in range(0, len(rows), chunk):
        x = torch.from_numpy(np.asarray(store[rows[a : a + chunk]], np.float32)).double()
        total, square = total + x.sum(0), square + x.square().sum(0)
    mean = total / len(rows)
    return mean.float(), (square / len(rows) - mean.square()).clamp(min=0).sqrt().float()


def feature_stats(data: TokenDataset | TokenMixture, source: str) -> tuple[torch.Tensor, torch.Tensor]:
    """`store_stats` of the cache `source` over all updates of `data` (`VoiceEncoder.standardize_`'s
    arguments, for an encoder trained without pre-alignment)."""
    moments, n = [], []
    for d in getattr(data, "datasets", [data]):
        store, _, _, rows = d.voice_updates(source)
        if len(rows):
            moments.append(store_stats(store, rows))
            n.append(len(np.unique(rows)))
    if not n:
        raise ValueError(f"{source} holds no updates")
    w = torch.tensor(n, dtype=torch.float64)[:, None] / sum(n)
    mean = sum(wi * m.double() for wi, (m, _) in zip(w, moments, strict=True))
    second = sum(wi * (s.double().square() + m.double().square()) for wi, (m, s) in zip(w, moments, strict=True))
    return mean.float(), (second - mean.square()).clamp(min=0).sqrt().float()
