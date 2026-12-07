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
from .voice.embedding import NEVER, VoiceInput

# Kinds of data (a token dataset's directory name) whose last user turn asks about the voice, by default
# (`molly.speaker.plan`): their reply is what `Batch.reply` marks.
VOICE_KINDS = ("voice", "paraling", "tailored", "personalize")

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
    # The user's labels, if every example has them (`molly speaker targets`): class ids `[B, A]` in the
    # order of `TokenDataset.speaker_attributes` (-1 = unknown)
    labels: Tensor | None = None
    voice: VoiceInput | None = None  # the voice embedding's front-end updates, if asked for (`sample`)
    kinds: tuple[str, ...] = ()  # each row's kind of data (its dataset's directory name)
    # [B, T] bool: the agent's lexical text tokens in replies to voice questions (`TokenDataset.reply_turns`),
    # but the first of each reply (its timing is the base model's turn-taking)
    reply: Tensor | None = None
    # [B, T] long: on those tokens, the dialogue frame where the user's question turn began (-1 elsewhere)
    reply_start: Tensor | None = None
    # [B] bool: True for examples whose target reply is a speaker-invariant abstention (e.g. unhearable trait / degraded audio)
    abstain: Tensor | None = None

    def to(self, device: str | torch.device) -> Batch:
        device = torch.device(device)
        move = lambda t: t.to(device, non_blocking=True)
        codes = self.codes.pin_memory() if device.type == "cuda" else self.codes
        labels, reply, start, abstain = (
            None if t is None else move(t) for t in (self.labels, self.reply, self.reply_start, self.abstain)
        )
        voice = None if self.voice is None else self.voice.to(device)
        return Batch(
            move(codes), move(self.loss_mask), move(self.prompt), labels, voice, self.kinds, reply, start, abstain
        )

    def rows_of(self, kinds) -> Tensor:
        """`[B]` bool: the rows whose kind is one of `kinds`."""
        return torch.tensor([k in kinds for k in self.kinds], dtype=torch.bool, device=self.codes.device)


Crop = tuple["TokenDataset", int, tuple[Tensor, Tensor, int]]  # dataset, example, `TokenDataset.crop` of it


class TokenDataset:
    """Prepared examples: `tokens.bin` (int16, `[frames, streams]`, all examples back to back)
    and `index.json`:

        num_streams   K
        examples      [[offset, length, prompt_frames], ...]
        meta          optional, per example: what its writer stored (e.g. an id)
        masks         optional, per example: the `[start, end)` frame ranges after the prompt that
                      are not trained on, e.g. where a simulated agent was silenced against its will

    An optional `speaker.npz` next to them holds the user's labels in every example (`molly speaker
    targets`): `labels` and their `attributes` vocabulary. An optional `user_audio.bin` + `.json` holds
    the user's 16 kHz audio of every token row (`molly speaker audio`; `user_audio(i)`, `frames`).
    `voice/` holds the voice front end's updates of every example (`molly voice embed`; `voice_updates`).

    The directory's name is the examples' kind (`voice`, `normal`, `replay`, ...: `Batch.kinds`).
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
        if self.targets is not None and len(self.targets["labels"]) != len(self.examples):
            self.targets = None  # the dataset grew after its targets were computed
        audio = path / "user_audio.json"
        info = json.loads(audio.read_text()) if audio.exists() else None
        self._user_audio = self.audio_agreement = None
        if info and (path / "user_audio.bin").exists() and 0 < len(info["agreement"]) == len(self.examples):  # (not a dataset that grew since)
            self.audio_agreement = np.asarray(info["agreement"])  # per example: see `molly.speaker.user_audio`
            frames = np.memmap(path / "user_audio.bin", dtype=np.int16, mode="r")
            self._user_audio = frames.reshape(len(self.tokens), info["frame_samples"])
        self._voice: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self.kind = path.name
        weights = path / "sample_weights.npy"  # (optional: how often each example is drawn, e.g. speaker-balanced)
        self.p = None
        if weights.exists():
            w = np.load(weights).astype(np.float64)
            if len(w) == len(self.examples) and w.sum() > 0:
                self.p = w / w.sum()
        abstain_file = path / "abstain_mask.npy"  # (optional: speaker-invariant abstention examples, masked from _swap)
        self.abstain: np.ndarray | None = None
        if abstain_file.exists():
            a = np.load(abstain_file).astype(bool)
            if len(a) == len(self.examples):
                self.abstain = a

    def __len__(self) -> int:
        return len(self.examples)

    @property
    def num_frames(self) -> int:
        return int(self.examples[:, 1].sum())

    @property
    def speaker_attributes(self) -> dict[str, list[str]] | None:
        """Label vocabulary of the speaker targets (attribute -> class names), if any."""
        return None if self.targets is None else json.loads(str(self.targets["attributes"]))

    def frames(self, source: str) -> np.ndarray:
        """A per-row array `[rows, ...]` aligned with the tokens:

        user_codes        the user's Mimi codes `[rows, 8]`
        user_audio        the user's 16 kHz audio `[rows, 1280]` int16 (`molly speaker audio`)
        """
        if source == "user_codes":
            return self.tokens[:, 1 + (self.num_streams - 1) // 2 :]
        if source == "user_audio":
            if self._user_audio is None:
                raise FileNotFoundError(f"{self.path} has no user audio: run `molly speaker audio`")
            return self._user_audio
        raise ValueError(f"unknown frame source {source!r}")

    def voice_updates(self, source: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """A voice front end's cache `voice/<name>` (`molly.voice.cache`): its store of update features
        `[rows, F]` float16 (memory-mapped), each example's first entry `offsets[examples + 1]`, and per
        entry the dialogue frame of its update `frames[E]` and its row in the store `rows[E]`."""
        if source not in self._voice:
            info = self.path / f"{source}.json"
            meta = json.loads(info.read_text()) if info.exists() else None
            if meta is None or meta["examples"] != len(self):
                raise FileNotFoundError(f"{self.path} has no {source}: run `molly voice embed`")
            path = info.parent / meta["store"]
            if meta["store_rows"]:
                store = np.memmap(path, dtype=np.float16, mode="r", shape=(meta["store_rows"], meta["size"]))
            else:
                store = np.zeros((0, meta["size"]), np.float16)
            index = np.load(info.with_suffix(".npz"))
            self._voice[source] = (store, index["offsets"], index["frames"], index["rows"])
        return self._voice[source]

    def reply_turns(self, i: int) -> list[int]:
        """The user turns of example `i` whose replies answer a question about the voice: as its writer
        stored them (`voice_turns`), else the last turn of a voice kind (`VOICE_KINDS`)."""
        meta = self.meta[i] if i < len(self.meta) else {}
        turns = meta.get("turns", [])
        if "voice_turns" in meta:  # (a truncated conversation may end before its voice question)
            return [t for t in meta["voice_turns"] if t < len(turns)]
        return [len(turns) - 1] if turns and self.kind in VOICE_KINDS else []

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

    def sample(self, batch_size: int, length: int, rng: np.random.Generator, voice: str | None = None) -> Batch:
        """A random batch of examples cropped to `length` frames and padded with `ZERO_TOKEN` to
        the longest of them (`T <= length`): no compute is spent on padding beyond what it needs.
        `voice`: the cache the voice embedding reads (`VoiceEmbedding.source`)."""
        examples = (int(i) for i in self.draw(rng, batch_size))
        return _batch([(self, i, self.crop(i, length, rng)) for i in examples], voice)

    def draw(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """`n` example indices: uniform, or by `sample_weights.npy` when the dataset has one."""
        if self.p is None:
            return rng.integers(0, len(self), n)
        return rng.choice(len(self), n, p=self.p)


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
        values = [d.speaker_attributes for d in self.datasets]
        if any(v != values[0] for v in values):
            raise ValueError("the datasets' speaker targets have different label vocabularies")
        return values[0]

    def sample(self, batch_size: int, length: int, rng: np.random.Generator, voice: str | None = None) -> Batch:
        crops = []
        for d in [self.datasets[w] for w in rng.choice(len(self.datasets), batch_size, p=self.weights)]:
            i = int(d.draw(rng, 1)[0])
            crops.append((d, i, d.crop(i, length, rng)))
        return _batch(crops, voice)


def voice_input(crops: list[Crop], prompt: list[int], source: str, margin: int = 8) -> VoiceInput:
    """Each crop's updates of the voice cache `source`: those its window can hear (made before the
    window's last frame), from the last one made at least `margin` frames (> the voice embedding's lag)
    before the window's first frame on. Padded with updates made `NEVER`."""
    chosen = []
    for (d, i, (c, _, skip)), p in zip(crops, prompt, strict=True):
        store, offsets, frames, rows = d.voice_updates(source)
        a, b = int(offsets[i]), int(offsets[i + 1])
        f = frames[a:b]
        first = max(0, int(np.searchsorted(f, skip - margin, side="right")) - 1)
        last = int(np.searchsorted(f, skip + c.shape[-1] - p, side="left"))
        chosen.append((store[rows[a + first : a + last]], f[first:last]))
    U = max(1, max(len(f) for _, f in chosen))
    size = chosen[0][0].shape[-1]
    features = np.zeros((len(crops), U, size), np.float16)
    frames = np.full((len(crops), U), NEVER, np.int64)
    for b, (r, f) in enumerate(chosen):
        features[b, : len(f)], frames[b, : len(f)] = r, f
    skips = torch.tensor([s for _, _, (_, _, s) in crops])
    return VoiceInput(torch.from_numpy(features), torch.from_numpy(frames), skips)


def reply_regions(crops: list[Crop], prompt: list[int], length: int) -> tuple[Tensor, Tensor]:
    """`Batch.reply` and `Batch.reply_start` of the crops (padded to `length`)."""
    mask = torch.zeros(len(crops), length, dtype=torch.bool)
    start = torch.full((len(crops), length), -1, dtype=torch.long)
    for b, ((d, i, (c, _, skip)), p) in enumerate(zip(crops, prompt, strict=True)):
        meta = d.meta[i] if i < len(d.meta) else {}
        text = c[0]
        for turn in d.reply_turns(i):
            begin, end, reply_end = meta["turns"][turn][:3]
            lo, hi = max(p, p + end - skip), min(c.shape[-1], p + reply_end - skip)
            lexical = [t for t in range(lo, hi) if int(text[t]) not in (TEXT_PAD, TEXT_EPAD, ZERO_TOKEN)]
            starts_here = end - skip >= 0  # (a reply cut by the window's start lost its first token already)
            chosen = lexical[1:] if starts_here else lexical
            mask[b, chosen] = True
            start[b, chosen] = begin
    return mask, start


def _batch(crops: list[Crop], voice: str | None = None) -> Batch:
    codes, mask = collate([(c, m) for _, _, (c, m, _) in crops])
    prompt = torch.tensor([min(int(d.examples[i, 2]), c.shape[-1]) for d, i, (c, _, _) in crops])
    labels = None
    if all(d.targets is not None for d, _, _ in crops):
        labels = torch.from_numpy(np.stack([d.targets["labels"][i] for d, i, _ in crops]).astype(np.int64))
    reply, reply_start = reply_regions(crops, prompt.tolist(), codes.shape[-1])
    updates = None if voice is None else voice_input(crops, prompt.tolist(), voice)
    abstain = (
        torch.tensor([bool(d.abstain[i]) if d.abstain is not None else False for d, i, _ in crops], dtype=torch.bool)
        if any(d.abstain is not None for d, _, _ in crops)
        else None
    )
    return Batch(codes, mask, prompt, labels, updates, tuple(d.kind for d, _, _ in crops), reply, reply_start, abstain)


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
