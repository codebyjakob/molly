"""A frozen speaker encoder's embeddings of a build's token datasets (`molly speaker embed`).

Training never runs a frozen encoder (`molly.speaker_encoders`). It reads the encoder's
embeddings, written here once. They go next to each token dataset that has what the encoder
reads: the user's codes, or their audio (`molly speaker audio`).

    speaker_emb/<name>.bin   float16 `[rows, E]`, one embedding per token row: that of dialogue
                             frame n, after the encoder heard frames 0..n (zero on the prompt rows)
    speaker_emb/<name>.json  the encoder's spec, E, warmup and the number of examples (written last)

`<name>` is the encoder's canonical spec as a file name (`SpeakerConfig.name`), so every setting of
its options has a cache of its own.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ..data import TokenDataset, stack_frames
from ..speaker_embedding import SpeakerConfig
from ..speaker_encoders import ENCODERS, SpeakerEncoder


def token_datasets(data: str | Path) -> list[Path]:
    """The token datasets of a `molly speaker build` directory, or `data` itself if it is one."""
    data = Path(data)
    return [data] if (data / "index.json").exists() else sorted(p.parent for p in data.glob("tokens/*/*/index.json"))


@torch.no_grad()
def embed_dataset(ds: TokenDataset, cfg: SpeakerConfig, encoder: SpeakerEncoder, device, batch_size: int = 8) -> None:
    """Write the embeddings by `encoder` (built from `cfg`, on `device`) of every example of `ds`."""
    from tqdm import tqdm

    if not len(ds):
        return
    source, out = f"user_{encoder.reads}", ds.path / "speaker_emb"
    done = out / f"{cfg.name}.json"
    if done.exists():
        info = json.loads(done.read_text())
        if info["examples"] == len(ds):
            if "warmup" not in info:
                done.write_text(json.dumps({**info, "warmup": encoder.warmup}))
            return
    ds.frames(source)  # (raises if the dataset lacks it)
    out.mkdir(exist_ok=True)
    done.unlink(missing_ok=True)
    rows = np.memmap(out / f"{cfg.name}.bin", dtype=np.float16, mode="w+", shape=(len(ds.tokens), encoder.dim))
    order = np.argsort(ds.examples[:, 2] - ds.examples[:, 1], kind="stable")  # longest dialogue first
    for b in tqdm(range(0, len(ds), batch_size), desc=str(ds.path), unit="batch"):
        idx = [int(i) for i in order[b : b + batch_size]]
        x = stack_frames([ds.dialogue(i, source) for i in idx], source)
        embeddings = encoder(x.to(device)).float().cpu().numpy()
        for e, i in zip(embeddings, idx, strict=True):
            offset, length, prompt = (int(v) for v in ds.examples[i])
            rows[offset + prompt : offset + length] = e[: length - prompt]
    rows.flush()
    del rows
    done.write_text(json.dumps({"spec": cfg.spec, "dim": encoder.dim, "examples": len(ds), "warmup": encoder.warmup}))


def write_embeddings(data: str | Path, spec: str, device: str = "cuda", batch_size: int = 8) -> None:
    cfg = SpeakerConfig.parse(spec)
    if ENCODERS[cfg.encoder].trainable:
        raise ValueError(f"{cfg.encoder} trains with the LM: it has no fixed embeddings to compute")
    encoder = ENCODERS[cfg.encoder](**cfg.options).to(device).eval()
    print(f"{cfg.spec} -> speaker_emb/{cfg.name}")
    for path in token_datasets(data):
        try:
            embed_dataset(TokenDataset(path), cfg, encoder, device, batch_size)
        except FileNotFoundError as e:
            print(f"skipped: {e}")
