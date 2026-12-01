"""Training data in the aligned `[17, T]` token-grid layout.

A PersonaPlex training example is `hybrid system prompt ++ dialogue`, with the loss masked on the
prompt. The dialogue has the agent's time-aligned text ("inner monologue"), the agent's Mimi codes
and the user's Mimi codes, all at 12.5 Hz.

Audio is tokenized once (`prepare_dataset`, GPU Mimi) into a memory-mapped int16 token file, so a
training step reads ~70 KB per example and never touches audio: data loading costs nothing.

Manifest (JSON lines) consumed by `prepare_dataset`, one dialogue per line::

    {"audio": "dialog.wav",                    # stereo: channel 0 = agent, 1 = user
     "words": [["Hello", 0.42, 0.71], ...],    # agent words with start / end seconds
     "role": "You are a helpful assistant.",   # optional text prompt
     "voice": "voice.wav"}                     # optional voice-prompt sample of the agent

(`"agent"` / `"user"` mono files may replace `"audio"`.) Relative paths are resolved against the
manifest's directory.
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .config import FRAME_RATE, TEXT_EPAD, TEXT_PAD, ZERO_TOKEN
from .speaker_embedding import SpeakerInput

Word = tuple[str, float, float]  # (word, start_sec, end_sec) of the agent's speech


def align_text(
    words: Sequence[Word],
    tokenize: Callable[[str], list[int]],
    num_frames: int,
    frame_rate: float = FRAME_RATE,
) -> Tensor:
    """Place word tokens on the frame grid (port of moshi-finetune's `Interleaver`).

    A word's tokens start at the first frame that overlaps its start time and occupy consecutive
    frames; the padding frame right before a word becomes `EPAD`; everything else is `PAD`. A
    word that starts before the previous one is fully written replaces its remaining tokens.
    `tokenize` is e.g. `sentencepiece_processor.encode`.
    """
    words = sorted((w for w in words if w[1] < w[2]), key=lambda w: w[1])
    tokens = [TEXT_PAD] * num_frames
    queue: deque[int] = deque()
    i = 0
    for t in range(num_frames):
        while i < len(words) and words[i][1] * frame_rate < t + 1:
            queue = deque(tokenize(words[i][0].strip()))
            i += 1
        if queue:
            if t > 0 and tokens[t - 1] == TEXT_PAD:
                tokens[t - 1] = TEXT_EPAD
            tokens[t] = queue.popleft()
    return torch.tensor(tokens, dtype=torch.long)


def build_example(
    agent_codes: Tensor,
    user_codes: Tensor,
    agent_text: Tensor,
    prompt: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Stack one dialogue into `codes[17, P + T]` plus a `loss_mask[P + T]` that is False on the
    prompt. `agent_codes` / `user_codes` are `[8, T]` Mimi codes, `agent_text` is `[T]`.
    Use `ZERO_TOKEN` for streams that are unknown in some frames (no input, no loss)."""
    T = agent_text.shape[-1]
    if agent_codes.shape[-1] != T or user_codes.shape[-1] != T:
        raise ValueError("text, agent and user streams must have the same number of frames")
    dialogue = torch.cat((agent_text.view(1, T), agent_codes, user_codes)).long()
    P = 0 if prompt is None else prompt.shape[-1]
    codes = dialogue if prompt is None else torch.cat((prompt.long(), dialogue), dim=1)
    mask = torch.ones(P + T, dtype=torch.bool)
    mask[:P] = False
    return codes, mask


def collate(examples: Sequence[tuple[Tensor, Tensor]], length: int | None = None) -> tuple[Tensor, Tensor]:
    """Right-pad (or crop) to a common length. Padding is `ZERO_TOKEN`: it embeds to zero, is
    never a target, and being at the end it cannot influence earlier (causal) positions."""
    length = length or max(c.shape[-1] for c, _ in examples)
    codes = torch.full((len(examples), examples[0][0].shape[0], length), ZERO_TOKEN, dtype=torch.long)
    masks = torch.zeros(len(examples), length, dtype=torch.bool)
    for b, (c, m) in enumerate(examples):
        n = min(length, c.shape[-1])
        codes[b, :, :n], masks[b, :n] = c[:, :n], m[:n]
    return codes, masks


# ----------------------------------------------------------------------------- token datasets
@dataclass
class Batch:
    """Examples cropped to at most one length and padded to the longest (`TokenDataset.sample`)."""

    codes: Tensor  # [B, K, T], padded with `ZERO_TOKEN`
    loss_mask: Tensor  # [B, T] bool
    prompt: Tensor  # [B] system-prompt frames of each example
    speaker: SpeakerInput | None = None  # the speaker embedding's input, if asked for (`sample`)
    # The speaker embedding's proxy targets, if every example has them (`molly speaker targets`):
    # `labels[B, A]` class ids (-1 = unknown), `xvector[B, X]` and `start[B]`, the frame of the
    # crop from which the embedding is scored.
    targets: dict[str, Tensor] | None = None

    def to(self, device: str | torch.device) -> Batch:
        device = torch.device(device)
        move = lambda t: t.to(device, non_blocking=True)
        codes = self.codes.pin_memory() if device.type == "cuda" else self.codes
        speaker = None if self.speaker is None else self.speaker.to(device)
        targets = None if self.targets is None else {k: move(v) for k, v in self.targets.items()}
        return Batch(move(codes), move(self.loss_mask), move(self.prompt), speaker, targets)


Crop = tuple["TokenDataset", int, tuple[Tensor, Tensor, int]]  # dataset, example, `TokenDataset.crop` of it


class TokenDataset:
    """Prepared examples: `tokens.bin` (int16, `[frames, streams]`, all examples back to back)
    and `index.json`:

        num_streams   K
        examples      [[offset, length, prompt_frames], ...]
        meta          optional, per example: what its writer stored (e.g. an id)
        masks         optional, per example: the `[start, end)` frame ranges after the prompt that
                      are not trained on, e.g. where a simulated agent was silenced against its will

    An optional `speaker.npz` next to them holds the speaker embedding's proxy targets of every
    example (`molly speaker targets`): `labels`, `xvector`, `start` and the `attributes` vocabulary.
    An optional `user_audio.bin` + `.json` holds the user's 16 kHz audio of every token row
    (`molly speaker audio`; `user_audio(i)`), and `speaker_emb/` the embeddings of every token row
    by frozen speaker encoders (`molly speaker embed`). `frames` reads them all.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = path = Path(path)
        index = json.loads((path / "index.json").read_text())
        self.num_streams = index["num_streams"]
        self.examples = np.asarray(index["examples"], dtype=np.int64).reshape(-1, 3)
        self.meta = index.get("meta", [])
        self.masks = index.get("masks") or [[] for _ in self.examples]
        self.tokens = (
            np.memmap(path / "tokens.bin", dtype=np.int16, mode="r").reshape(-1, self.num_streams)
            if len(self.examples)
            else np.empty((0, self.num_streams), dtype=np.int16)
        )
        targets = path / "speaker.npz"
        self.targets = dict(np.load(targets)) if targets.exists() else None
        if self.targets is not None and len(self.targets["start"]) != len(self.examples):
            self.targets = None  # the dataset grew after its targets were computed
        audio = path / "user_audio.json"
        info = json.loads(audio.read_text()) if audio.exists() else None
        self._user_audio = self.audio_agreement = None
        if info and 0 < len(info["agreement"]) == len(self.examples):  # (not a dataset that grew since)
            self.audio_agreement = np.asarray(info["agreement"])  # per example: see `molly.speaker.user_audio`
            frames = np.memmap(path / "user_audio.bin", dtype=np.int16, mode="r")
            self._user_audio = frames.reshape(len(self.tokens), info["frame_samples"])
        self._embeddings: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.examples)

    @property
    def num_frames(self) -> int:
        return int(self.examples[:, 1].sum())

    @property
    def speaker_attributes(self) -> dict[str, list[str]] | None:
        """Label vocabulary of the speaker targets (attribute -> class names), if any."""
        return None if self.targets is None else json.loads(str(self.targets["attributes"]))

    @property
    def xvector_dim(self) -> int:
        """Width of the speaker targets' x-vectors (0 without targets)."""
        return 0 if self.targets is None else int(self.targets["xvector"].shape[-1])

    def frames(self, source: str) -> np.ndarray:
        """A per-row array `[rows, ...]` aligned with the tokens:

        user_codes        the user's Mimi codes `[rows, 8]`
        user_audio        the user's 16 kHz audio `[rows, 1280]` int16 (`molly speaker audio`)
        speaker_emb/<n>   a frozen speaker encoder's embeddings `[rows, E]` float16 (`molly speaker embed`)
        """
        if source == "user_codes":
            return self.tokens[:, 1 + (self.num_streams - 1) // 2 :]
        if source == "user_audio":
            if self._user_audio is None:
                raise FileNotFoundError(f"{self.path} has no user audio: run `molly speaker audio`")
            return self._user_audio
        if source not in self._embeddings:
            info = self.path / f"{source}.json"
            meta = json.loads(info.read_text()) if info.exists() else None
            if meta is None or meta["examples"] != len(self):  # (none, or not finished)
                raise FileNotFoundError(f"{self.path} has no {source}: run `molly speaker embed`")
            rows = np.memmap(self.path / f"{source}.bin", dtype=np.float16, mode="r")
            self._embeddings[source] = rows.reshape(len(self.tokens), meta["dim"])
        return self._embeddings[source]

    def dialogue(self, i: int, source: str, frames: int | None = None) -> np.ndarray:
        """`source` rows of example `i`'s dialogue: its first `frames` frames (None: all of them)."""
        offset, length, prompt = (int(v) for v in self.examples[i])
        end = offset + length if frames is None else offset + prompt + frames
        return self.frames(source)[offset + prompt : end]

    def __getitem__(self, i: int) -> tuple[Tensor, Tensor]:
        """Whole example `i`: `(codes[K, T], loss_mask[T])`."""
        offset, length, _ = (int(v) for v in self.examples[i])
        codes = torch.from_numpy(self.tokens[offset : offset + length].T.astype(np.int64))
        return codes, self._mask(i, 0, length)

    def user_audio(self, i: int) -> np.ndarray | None:
        """The user's audio of example `i`, int16 `[length, 1280]` at 16 kHz: one 80 ms frame per token
        row, silence on the prompt rows (None without `molly speaker audio`)."""
        if self._user_audio is None:
            return None
        offset, length, _ = (int(v) for v in self.examples[i])
        return self._user_audio[offset : offset + length]

    def _mask(self, i: int, skip: int, length: int) -> Tensor:
        """Loss mask of example `i` once `skip` dialogue frames are cut out after its prompt."""
        prompt = int(self.examples[i, 2])
        mask = np.arange(length) >= min(prompt, length)
        for a, b in self.masks[i]:
            mask[max(prompt, a - skip) : max(prompt, b - skip)] = False
        return torch.from_numpy(mask)

    def crop(self, i: int, length: int, rng: np.random.Generator) -> tuple[Tensor, Tensor, int]:
        """Example `i` cut to at most `length` frames: the full prompt, then a random window of
        the dialogue (a fresh start position every time it is drawn). Returns its codes, its loss
        mask and how many dialogue frames the window skips."""
        offset, total, prompt = (int(v) for v in self.examples[i])
        window = min(total - prompt, max(0, length - prompt))
        skip = int(rng.integers(0, total - prompt - window + 1))
        start = offset + prompt + skip
        rows = np.concatenate((self.tokens[offset : offset + min(prompt, length)], self.tokens[start : start + window]))
        return torch.from_numpy(rows.T.astype(np.int64)), self._mask(i, skip, len(rows)), skip

    def sample(self, batch_size: int, length: int, rng: np.random.Generator, speaker: str | None = None) -> Batch:
        """A random batch of examples cropped to `length` frames and padded with `ZERO_TOKEN` to
        the longest of them (`T <= length`): no compute is spent on padding beyond what it needs.
        `speaker`: the `frames` source the speaker embedding reads (`SpeakerEmbedding.source`)."""
        examples = (int(i) for i in rng.integers(0, len(self), batch_size))
        return _batch([(self, i, self.crop(i, length, rng)) for i in examples], speaker)


class TokenMixture:
    """Several `TokenDataset`s drawn with fixed probabilities, from a spec such as
    `"data/voice:0.5,data/normal:0.25,data/replay:0.25"` (a missing weight means: in proportion to
    the dataset's frames, as if the datasets were concatenated)."""

    def __init__(self, spec: str) -> None:
        parts = [p.rsplit(":", 1) if ":" in p else (p, None) for p in spec.split(",")]
        self.datasets = [TokenDataset(path) for path, _ in parts]
        weights = np.array([float(w) if w else d.num_frames for (_, w), d in zip(parts, self.datasets, strict=True)])
        self.weights = weights / weights.sum()
        self.num_streams = self.datasets[0].num_streams

    def __len__(self) -> int:
        return sum(len(d) for d in self.datasets)

    @property
    def num_frames(self) -> int:
        return sum(d.num_frames for d in self.datasets)

    @property
    def speaker_attributes(self) -> dict[str, list[str]] | None:
        return self._same("speaker_attributes", "label vocabularies")

    @property
    def xvector_dim(self) -> int:
        return self._same("xvector_dim", "x-vector widths")

    def _same(self, name: str, what: str):
        values = [getattr(d, name) for d in self.datasets]
        if any(v != values[0] for v in values):
            raise ValueError(f"the datasets' speaker targets have different {what}")
        return values[0]

    def sample(self, batch_size: int, length: int, rng: np.random.Generator, speaker: str | None = None) -> Batch:
        crops = []
        for d in [self.datasets[w] for w in rng.choice(len(self.datasets), batch_size, p=self.weights)]:
            i = int(rng.integers(0, len(d)))
            crops.append((d, i, d.crop(i, length, rng)))
        return _batch(crops, speaker)


def stack_frames(rows: Sequence[np.ndarray], source: str) -> Tensor:
    """Per-example `TokenDataset.frames` rows -> one batch `[B, N, ...]`, zero-padded at the end, as
    the speaker embedding takes it: codes long, audio float in [-1, 1], embeddings float."""
    out = np.zeros((len(rows), max(1, max(len(r) for r in rows)), *rows[0].shape[1:]), rows[0].dtype)
    for b, r in enumerate(rows):
        out[b, : len(r)] = r
    if source == "user_codes":
        return torch.from_numpy(out.astype(np.int64))
    if source == "user_audio":
        return torch.from_numpy(out.astype(np.float32) / 32767)  # (as `molly speaker audio` wrote it)
    return torch.from_numpy(out.astype(np.float32))


def frame_stats(data: TokenDataset | TokenMixture, source: str, start: int = 0) -> tuple[Tensor, Tensor]:
    """Mean and standard deviation per dimension of `source` over every example's dialogue frames
    from frame `start` on."""
    total = square = 0.0
    n = 0
    for d in getattr(data, "datasets", [data]):
        for i in range(len(d)):
            x = d.dialogue(i, source)[start:].astype(np.float64)
            total, square, n = total + x.sum(0), square + np.square(x).sum(0), n + len(x)
    mean = total / n
    return torch.from_numpy(mean).float(), torch.from_numpy(np.sqrt(np.maximum(square / n - mean**2, 0))).float()


def _batch(crops: list[Crop], speaker: str | None = None) -> Batch:
    codes, mask = collate([(c, m) for _, _, (c, m, _) in crops])
    prompt = torch.tensor([min(int(d.examples[i, 2]), c.shape[-1]) for d, i, (c, _, _) in crops])
    skips = [s for _, _, (_, _, s) in crops]
    inputs = None
    if speaker is not None:  # each dialogue from its first frame through the window's end
        ends = [s + c.shape[-1] - p for (_, _, (c, _, s)), p in zip(crops, prompt.tolist(), strict=True)]
        rows = [d.dialogue(i, speaker, end) for (d, i, _), end in zip(crops, ends, strict=True)]
        inputs = SpeakerInput(stack_frames(rows, speaker), torch.tensor(skips))
    if not all(d.targets is not None for d, _, _ in crops):
        return Batch(codes, mask, prompt, inputs)
    targets = lambda key, dtype: torch.from_numpy(np.stack([d.targets[key][i] for d, i, _ in crops]).astype(dtype))
    # (`start` counts dialogue frames of the whole example)
    start = [max(0, int(d.targets["start"][i]) - s) for (d, i, _), s in zip(crops, skips, strict=True)]
    found = {"labels": targets("labels", np.int64), "xvector": targets("xvector", np.float32)}
    return Batch(codes, mask, prompt, inputs, found | {"start": prompt + torch.tensor(start)})


def open_tokens(spec: str | Path) -> TokenDataset | TokenMixture:
    """A `TokenDataset` directory, or a `TokenMixture` spec (comma-separated `path[:weight]`)."""
    spec = str(spec)
    return TokenMixture(spec) if "," in spec or ":" in spec else TokenDataset(spec)


def off_ranges(mask: np.ndarray, start: int = 0) -> list[list[int]]:
    """The `[a, b)` runs of False in `mask[start:]`, in `mask`'s own coordinates."""
    off = np.concatenate(([False], ~np.asarray(mask[start:], dtype=bool), [False]))
    edges = np.flatnonzero(off[1:] != off[:-1]) + start
    return edges.reshape(-1, 2).tolist()


class TokenDatasetWriter:
    """Append examples to a `TokenDataset` directory (`with TokenDatasetWriter(path) as w: ...`).

    `resume=True` appends to an existing dataset; `flush()` makes everything added so far durable
    (an interrupted writer then resumes from there). Optional per-example `meta` (e.g. an id) is
    kept in the index as `meta`, and a per-frame `mask` (False: no loss on that frame) as the
    frame ranges it switches off."""

    def __init__(self, path: str | Path, num_streams: int = 17, resume: bool = False) -> None:
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.num_streams = num_streams
        self.examples: list[list[int]] = []
        self.meta: list = []
        self.masks: list[list[list[int]]] = []
        index = self.path / "index.json"
        if resume and index.exists():
            saved = json.loads(index.read_text())
            self.examples, self.meta = saved["examples"], saved.get("meta", [])
            self.masks = saved.get("masks") or [[] for _ in self.examples]
        self.offset = sum(n for _, n, _ in self.examples)
        self._file = open(self.path / "tokens.bin", "r+b" if self.examples else "wb")  # noqa: SIM115
        self._file.truncate(self.offset * num_streams * 2)  # drop rows written after the last flush
        self._file.seek(0, 2)

    def add(self, codes: Tensor, prompt_frames: int = 0, meta=None, mask: Tensor | None = None) -> None:
        """`mask[T]` covers the whole example; the prompt is never trained on, whatever it says."""
        if codes.shape[0] != self.num_streams:
            raise ValueError(f"expected {self.num_streams} streams, got {codes.shape[0]}")
        if codes.min() < -1 or codes.max() > np.iinfo(np.int16).max:
            raise ValueError("token ids must fit int16 (and be >= ZERO_TOKEN)")
        rows = codes.T.to(torch.int16).contiguous().numpy()
        self._file.write(rows.tobytes())
        self.examples.append([self.offset, rows.shape[0], prompt_frames])
        self.masks.append([] if mask is None else off_ranges(mask.numpy(), prompt_frames))
        if meta is not None:
            self.meta.append(meta)
        self.offset += rows.shape[0]

    def flush(self) -> None:
        self._file.flush()
        index = {"num_streams": self.num_streams, "examples": self.examples}
        if self.meta:
            index["meta"] = self.meta
        if any(self.masks):
            index["masks"] = self.masks
        tmp = self.path / "index.json.tmp"
        tmp.write_text(json.dumps(index))
        tmp.rename(self.path / "index.json")

    def close(self) -> None:
        try:
            self.flush()
        finally:
            self._file.close()

    def __enter__(self) -> TokenDatasetWriter:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ------------------------------------------------------------------------- audio -> token grid
@torch.no_grad()
def encode_dialogue(mimi, agent_wav: Tensor, user_wav: Tensor, chunk_frames: int = 250) -> tuple[Tensor, Tensor]:
    """Mimi-encode both sides of a 24 kHz two-channel conversation in one batch (in chunks, so any
    length fits in memory) -> 2 x `[8, T]`."""
    n = max(agent_wav.shape[-1], user_wav.shape[-1])
    wav = torch.zeros(2, 1, n, device=mimi.device)
    wav[0, 0, : agent_wav.shape[-1]] = agent_wav.flatten()
    wav[1, 0, : user_wav.shape[-1]] = user_wav.flatten()
    codes = mimi.encode_chunked(wav, chunk_frames)
    return codes[0], codes[1]


def prepare_dataset(manifest: str | Path, out: str | Path, mimi, tokenizer, max_frames: int | None = None) -> None:
    """Tokenize every dialogue of a JSONL `manifest` (format: module docstring) into `out`."""
    from tqdm import tqdm

    from .audio import load_audio
    from .prompts import build_system_prompt, encode_voice, wrap_system_tags

    manifest = Path(manifest)
    lines = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]

    def resolve(p: str) -> Path:
        return Path(p) if Path(p).is_absolute() else manifest.parent / p

    with TokenDatasetWriter(out) as writer:
        for item in tqdm(lines, desc="tokenizing", unit="dialogue"):
            if "audio" in item:
                agent, user = load_audio(resolve(item["audio"]), mono=False)[:2]
            else:
                agent, user = load_audio(resolve(item["agent"])), load_audio(resolve(item["user"]))
            agent_codes, user_codes = encode_dialogue(mimi, torch.from_numpy(agent), torch.from_numpy(user))
            T = agent_codes.shape[-1]
            text = align_text([tuple(w) for w in item["words"]], tokenizer.encode, T)
            voice = encode_voice(mimi, load_audio(resolve(item["voice"]))) if item.get("voice") else None
            role = tokenizer.encode(wrap_system_tags(item["role"])) if item.get("role") else None
            prompt = build_system_prompt(voice, role)
            codes, _ = build_example(agent_codes.cpu(), user_codes.cpu(), text, prompt)
            writer.add(codes[:, :max_frames] if max_frames else codes, prompt.shape[-1])
