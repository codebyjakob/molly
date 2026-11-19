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
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .config import FRAME_RATE, TEXT_EPAD, TEXT_PAD, ZERO_TOKEN

Word = tuple[str, float, float]  # (word, start_sec, end_sec) of the agent's speech


def align_text(
    words: Sequence[Word],
    tokenize: Callable[[str], list[int]],
    num_frames: int,
    frame_rate: float = FRAME_RATE,
    keep_and_shift: bool = False,
) -> Tensor:
    """Place word tokens on the frame grid (port of moshi-finetune's `Interleaver`).

    A word's tokens start at the first frame that overlaps its start time and occupy consecutive
    frames; the padding frame right before a word becomes `EPAD`; everything else is `PAD`.
    With `keep_and_shift=False` a word that arrives before the previous one is fully written
    replaces the remaining tokens (reference default); `True` queues them instead.
    `tokenize` is e.g. `sentencepiece_processor.encode`.
    """
    words = sorted((w for w in words if w[1] < w[2]), key=lambda w: w[1])
    tokens = [TEXT_PAD] * num_frames
    queue: deque[int] = deque()
    i = 0
    for t in range(num_frames):
        while i < len(words) and words[i][1] * frame_rate < t + 1:
            toks = tokenize(words[i][0].strip())
            queue = deque([*queue, *toks]) if keep_and_shift else deque(toks)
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
class TokenDataset:
    """Prepared examples: `tokens.bin` (int16, `[frames, streams]`, all examples back to back)
    and `index.json` (`{"num_streams": K, "examples": [[offset, length, prompt_frames], ...]}`,
    plus optional `"masks"`: per example, the `[start, end)` frame ranges after the prompt that
    are not trained on, e.g. where a simulated agent was silenced against its will).
    Optional files next to them say more about every example: `notes.json` the note the model is
    given with it (`molly.notes`: `{"text": [...], "tokens": [[ids] | null, ...], "written":
    [frame, ...]}`, the frame of the example from which the note is seen, 0 = throughout), and
    `speaker.npz` the proxy targets of a speaker embedding (`molly speaker targets`): `labels`,
    `xvector`, `start` and the `attributes` vocabulary."""

    def __init__(self, path: str | Path) -> None:
        path = Path(path)
        meta = json.loads((path / "index.json").read_text())
        self.num_streams = meta["num_streams"]
        self.examples = np.asarray(meta["examples"], dtype=np.int64).reshape(-1, 3)
        self.meta = meta.get("meta", [])  # per-example metadata, if the writer stored any
        self.masks = meta.get("masks") or [[] for _ in self.examples]
        self.tokens = np.memmap(path / "tokens.bin", dtype=np.int16, mode="r").reshape(-1, self.num_streams)
        targets, notes = path / "speaker.npz", path / "notes.json"
        self.speaker = dict(np.load(targets)) if targets.exists() else None
        self.notes = json.loads(notes.read_text()) if notes.exists() else None

    @property
    def speaker_attributes(self) -> dict[str, list[str]] | None:
        """Label vocabulary of the speaker targets (attribute -> class names), if any."""
        return None if self.speaker is None else json.loads(str(self.speaker["attributes"]))

    def __len__(self) -> int:
        return len(self.examples)

    @property
    def has_notes(self) -> bool:
        return self.notes is not None

    @property
    def num_frames(self) -> int:
        return int(self.examples[:, 1].sum())

    def __getitem__(self, i: int) -> tuple[Tensor, Tensor]:
        """Whole example `i`: `(codes[K, T], loss_mask[T])`."""
        offset, length, prompt = self.examples[i]
        codes = torch.from_numpy(self.tokens[offset : offset + length].T.astype(np.int64))
        return codes, torch.from_numpy(self._mask(i, 0, int(length)))

    def _mask(self, i: int, skip: int, length: int) -> np.ndarray:
        """Loss mask of example `i` once `skip` dialogue frames are cut out after its prompt."""
        prompt = int(self.examples[i, 2])
        mask = np.arange(length) >= min(prompt, length)
        for a, b in self.masks[i]:
            mask[max(prompt, a - skip) : max(prompt, b - skip)] = False
        return mask

    def crop(self, i: int, length: int, rng: np.random.Generator) -> tuple[Tensor, Tensor, int]:
        """Example `i` cut to at most `length` frames: the full prompt, then a random window of
        the dialogue (a fresh start position every time it is drawn). Also returns how many
        dialogue frames the window skips."""
        offset, total, prompt = (int(v) for v in self.examples[i])
        window = min(total - prompt, max(0, length - prompt))
        start = offset + prompt + int(rng.integers(0, total - prompt - window + 1))
        rows = np.concatenate((self.tokens[offset : offset + min(prompt, length)], self.tokens[start : start + window]))
        skip = start - offset - prompt
        return torch.from_numpy(rows.T.astype(np.int64)), torch.from_numpy(self._mask(i, skip, len(rows))), skip

    def sample(self, batch_size: int, length: int, rng: np.random.Generator, targets: bool = False):
        """A random batch `(codes[B, K, T], loss_mask[B, T])` of examples cropped to `length`
        frames, padded with `ZERO_TOKEN` to the longest one (`T <= length`): no compute is spent
        on padding beyond what the batch needs. With `targets`, also what else is known of the
        examples (see `example_info`)."""
        idx = rng.integers(0, len(self), batch_size)
        return _batch([(self, int(i), self.crop(int(i), length, rng)) for i in idx], targets)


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
    def has_notes(self) -> bool:
        return any(d.has_notes for d in self.datasets)

    @property
    def speaker_attributes(self) -> dict[str, list[str]] | None:
        vocabularies = [d.speaker_attributes for d in self.datasets]
        if any(v != vocabularies[0] for v in vocabularies):
            raise ValueError("the datasets' speaker targets use different label vocabularies")
        return vocabularies[0]

    def sample(self, batch_size: int, length: int, rng: np.random.Generator, targets: bool = False):
        which = rng.choice(len(self.datasets), batch_size, p=self.weights)
        picks = []
        for d in (self.datasets[w] for w in which):
            i = int(rng.integers(0, len(d)))
            picks.append((d, i, d.crop(i, length, rng)))
        return _batch(picks, targets)


def _batch(picks: list[tuple[TokenDataset, int, tuple[Tensor, Tensor, int]]], targets: bool):
    codes, mask = collate([crop[:2] for _, _, crop in picks])
    return (codes, mask, example_info(picks)) if targets else (codes, mask)


def example_info(picks: list[tuple[TokenDataset, int, tuple[Tensor, Tensor, int]]]) -> dict:
    """What is known of `(dataset, example, crop)` picks besides their tokens:

        prompt[B]   the frames of system prompt before each dialogue
        notes       each example's note as text token ids, or None (if any dataset has notes)
        written[B]  the frame of the crop from which its note is seen (0: throughout)
        labels[B, A], xvector[B, X], start[B]
                    speaker-embedding targets, if every dataset has them: class ids (-1 =
                    unknown), the x-vector, the first dialogue frame of the crop to score
    """
    prompts = [min(int(d.examples[i, 2]), crop[0].shape[-1]) for d, i, crop in picks]
    info: dict = {"prompt": torch.tensor(prompts)}
    if any(d.notes is not None for d, _, _ in picks):
        notes, written = [], []
        for (d, i, crop), prompt in zip(picks, prompts, strict=True):
            notes.append(d.notes["tokens"][i] if d.notes else None)
            at = int(d.notes["written"][i]) if d.notes else 0
            # Written before the crop's window: seen from its first dialogue frame on.
            written.append(max(prompt, at - crop[2]) if at > 0 else 0)
        info |= {"notes": notes, "written": torch.tensor(written)}
    if all(d.speaker is not None for d, _, _ in picks):
        info |= {
            "labels": torch.from_numpy(np.stack([d.speaker["labels"][i] for d, i, _ in picks]).astype(np.int64)),
            "xvector": torch.from_numpy(np.stack([d.speaker["xvector"][i] for d, i, _ in picks]).astype(np.float32)),
            "start": torch.tensor([max(0, int(d.speaker["start"][i]) - crop[2]) for d, i, crop in picks]),
        }
    return info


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
        self.flush()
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
