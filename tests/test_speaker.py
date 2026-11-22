"""The bookkeeping of the speaker-aware data and evaluation, on the CPU, without any model or data.

    uv run python tests/test_speaker.py

Token datasets with loss masks (`molly.data`), the simulator's per-conversation state machine
(`molly.simulate._Row`), template answers and their parsing (`molly.speaker`) and the repair of old
builds (`molly.speaker.repair`).
"""

import json
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from molly.config import FRAME_RATE, FRAME_SIZE, TEXT_EPAD, TEXT_PAD
from molly.data import TokenDataset, TokenDatasetWriter, TokenMixture, _batch, off_ranges
from molly.generate import TEXT_FORCE, TEXT_FREE, TEXT_SPEAK
from molly.simulate import DONE, REPLY, Conversation, Timing, Turn, _Row, user_channel
from molly.speaker.evaluate import parse_templates
from molly.speaker.profiles import ATTRIBUTES
from molly.speaker.repair import OLD_MAX_LATENCY, OLD_TAIL, _old_gaps, repair_example
from molly.speaker.text import DESCRIBE, answer

K, P, T = 3, 4, 24  # streams, prompt frames and frames of the token datasets' examples
WORD = 100  # any text token above PAD is a word
OPEN = {"nationality": ["American", "British", "Indian"], "native_language": ["american english", "british english"]}
OPTIONS = {a: list(v) for a, v in ATTRIBUTES.items() if v} | OPEN  # as `evaluate._options` makes it


# -------------------------------------------------------------------------------- token datasets
def _write(path: Path, masks: list) -> list[torch.Tensor]:
    """A dataset of one example per mask (None: no mask); returns their codes."""
    codes = [torch.randint(0, 2048, (K, T)) for _ in masks]
    with TokenDatasetWriter(path, K) as writer:
        for c, mask in zip(codes, masks, strict=True):
            writer.add(c, P, mask=mask)
    return codes


class _At:
    """An `rng` whose `integers` always draws `value`: a crop window where the test wants it."""

    def __init__(self, value: int) -> None:
        self.value = value

    def integers(self, low: int, high: int) -> int:
        assert low <= self.value < high
        return self.value


def test_off_ranges() -> None:
    """The `[a, b)` runs of False from `start` on, in the mask's own coordinates."""
    mask = np.array([0, 0, 1, 0, 0, 1, 1, 0], dtype=bool)
    assert off_ranges(mask) == [[0, 2], [3, 5], [7, 8]]
    assert off_ranges(mask, 1) == [[1, 2], [3, 5], [7, 8]]
    assert off_ranges(np.ones(5, bool)) == [] and off_ranges(np.zeros(5, bool), 2) == [[2, 5]]


def test_masks_round_trip() -> None:
    """A per-frame mask is stored as the ranges it turns off after the prompt and read back as given,
    the prompt always off."""
    mask = torch.ones(T, dtype=torch.bool)
    mask[1] = False  # (in the prompt: off anyway)
    mask[8:11] = False
    mask[15:17] = False
    with tempfile.TemporaryDirectory() as tmp:
        codes = _write(Path(tmp), [mask, None, torch.ones(T, dtype=torch.bool)])
        ds = TokenDataset(tmp)
        assert ds.masks == [[[8, 11], [15, 17]], [], []]
        assert all(torch.equal(ds[i][0], c) for i, c in enumerate(codes))
        expected = mask.clone()
        expected[:P] = False
        assert torch.equal(ds[0][1], expected)
        assert torch.equal(ds[1][1], torch.arange(T) >= P) and torch.equal(ds[2][1], ds[1][1])
        _write(Path(tmp) / "plain", [None])  # no mask at all: no `masks` in the index
        assert "masks" not in json.loads((Path(tmp) / "plain" / "index.json").read_text())


def test_crop_shifts_masks() -> None:
    """A crop is the prompt and a window of the dialogue, its mask the full one sliced by the skip it reports."""
    mask = torch.ones(T, dtype=torch.bool)
    mask[6:9] = False
    mask[14:20] = False
    with tempfile.TemporaryDirectory() as tmp:
        _write(Path(tmp), [mask])
        ds = TokenDataset(tmp)
        codes, full = ds[0]
        for skip in range(T - P - 7 + 1):
            c, m, s = ds.crop(0, P + 7, _At(skip))
            window = slice(P + skip, P + skip + 7)
            assert s == skip and torch.equal(c, torch.cat((codes[:, :P], codes[:, window]), 1))
            assert torch.equal(m, torch.cat((full[:P], full[window])))
        c, m, s = ds.crop(0, 100, np.random.default_rng(0))  # longer than the example: all of it
        assert s == 0 and torch.equal(c, codes) and torch.equal(m, full)


def test_batch() -> None:
    """A batch holds each crop's prompt length, and the frame its speaker targets are scored from: the
    example's dialogue frame `start`, less the frames the crop skips, counted from the crop's start."""
    with tempfile.TemporaryDirectory() as tmp:
        codes = _write(Path(tmp), [None] * 3)
        targets = {"labels": np.arange(6).reshape(3, 2), "xvector": np.ones((3, 4)), "start": np.array([0, 5, 12])}
        np.savez(Path(tmp) / "speaker.npz", **targets, attributes=json.dumps({"gender": ["male", "female"]}))
        _write(Path(tmp) / "plain", [None])
        ds, skip = TokenDataset(tmp), 6
        batch = _batch([(ds, i, ds.crop(i, P + 8, _At(skip))) for i in range(3)])
        assert batch.codes.shape == (3, K, P + 8) and batch.prompt.tolist() == [P] * 3
        assert torch.equal(batch.codes[2, :, P:], codes[2][:, P + skip : P + skip + 8])
        assert batch.targets["start"].tolist() == [P, P, P + 12 - skip]
        assert torch.equal(batch.targets["labels"], torch.from_numpy(targets["labels"]))
        mixed = TokenMixture(f"{tmp}:1,{tmp}/plain:1").sample(4, P + 8, np.random.default_rng(0))
        assert mixed.codes.shape == (4, K, P + 8) and mixed.targets is None  # (not every example has targets)


# ---------------------------------------------------------------------------------- simulation
F = 1 / FRAME_RATE  # seconds per frame
QUICK = Timing(  # the simulated user's turn-taking, in a few frames
    gap=(2 * F, 2 * F),
    opening=1 * F,
    max_opening=2 * F,
    latency=(3 * F, 3 * F),
    max_pause=2 * F,
    end_silence=2 * F,
    max_wait=4 * F,
    max_reply=10 * F,
    tail=2 * F,
)


def _speech(frames: int) -> np.ndarray:
    return np.full(frames * FRAME_SIZE, 0.1, np.float32)


def _play(row: _Row, says=lambda: TEXT_PAD, fed: list | None = None) -> list[tuple[int, int]]:
    """Play `row` to its end against an agent that would say `says()`, the way `DuplexGenerator.step`
    takes it: a forced token is the token; with `TEXT_SPEAK` a word becomes the given one. Returns
    the text mode and token `next()` gave in every frame (and appends its audio to `fed`)."""
    frames = []
    while row.phase != DONE:
        assert len(frames) < 500, "the conversation never ended"
        pcm, mode, text = row.next()
        if fed is not None:
            fed.append(pcm)
        choice = says()
        spoken = mode == TEXT_FORCE or (mode == TEXT_SPEAK and choice not in (TEXT_PAD, TEXT_EPAD))
        row.observe(text if spoken else choice)
        frames.append((mode, text))
    return frames


def test_row_stops_when_done() -> None:
    """Once a conversation is over, its frame count and train mask stay put, however long the batch goes on."""
    row = _Row(Conversation([Turn(_speech(3))]), QUICK)
    _play(row)
    t = row.t
    assert len(row.train) == t
    for _ in range(20):
        assert row.next()[1:] == (TEXT_FREE, TEXT_PAD)
        row.observe(WORD)
    assert row.t == t and len(row.train) == t


def test_listening_turn_masked() -> None:
    """The gap before a listening turn and the user's speech (the agent kept quiet) are not trained on;
    the free reply after them is."""
    row = _Row(Conversation([Turn(_speech(3), listen=True)]), QUICK)
    frames = _play(row, lambda: WORD if row.phase == REPLY and row.turn == 0 and row.elapsed < 2 else TEXT_PAD)
    assert row.marks == [[3, 6, 10]] and row.unanswered == 0  # opening 1 + gap 2, 3 frames of speech
    start, end, _ = row.marks[0]
    quiet = start - row.gaps[0]
    assert row.train == [True] * quiet + [False] * (end - quiet) + [True] * (len(row.train) - end)
    assert frames[quiet:end] == [(TEXT_FORCE, TEXT_PAD)] * (end - quiet) and frames[end][0] == TEXT_FREE


def test_unanswered_turn_masked() -> None:
    """A free turn without a word for `max_wait` frames counts as unanswered and its wait is not trained
    on; an answered free turn is trained on throughout."""
    row = _Row(Conversation([Turn(_speech(3)), Turn(_speech(2))]), QUICK)
    _play(row, lambda: WORD if row.phase == REPLY and row.turn == 0 and row.elapsed == 0 else TEXT_PAD)
    _, (_, end, reply_end) = row.marks
    assert row.unanswered == 1 and reply_end - end == row.lim["max_wait"]
    assert row.train == [True] * end + [False] * (reply_end - end) + [True] * (len(row.train) - reply_end)


def test_scripted_reply_onset() -> None:
    """A scripted reply is the model's to start (`TEXT_SPEAK`) until it has stayed PAD for its onset after
    the user stopped; then EPAD and the word are forced. Between words the limit is `max_pause`."""
    script = [[WORD, WORD + 1], [WORD + 2]]
    row = _Row(Conversation([Turn(_speech(3), script=script)]), QUICK)
    frames = _play(row)
    end, onset, pause = row.marks[0][1], row.onsets[0], row.lim["max_pause"]
    assert onset == 3 and pause == 2
    assert frames[end : end + onset] == [(TEXT_SPEAK, TEXT_EPAD)] * onset
    word = end + onset
    assert frames[word : word + 3] == [(TEXT_FORCE, TEXT_EPAD), (TEXT_FORCE, WORD), (TEXT_FORCE, WORD + 1)]
    after = [(TEXT_SPEAK, WORD + 2), (TEXT_SPEAK, TEXT_EPAD), (TEXT_FORCE, TEXT_EPAD), (TEXT_FORCE, WORD + 2)]
    assert frames[word + 3 : word + 7] == after  # straight after a word it may go on at once
    eager = _Row(Conversation([Turn(_speech(3), script=script)]), QUICK)  # starts as soon as it may
    frames = _play(eager, lambda: WORD if eager.phase == REPLY and eager.turn == 0 else TEXT_PAD)
    end = eager.marks[0][1]
    assert frames[end : end + 3] == [(TEXT_SPEAK, TEXT_EPAD), (TEXT_FORCE, WORD), (TEXT_FORCE, WORD + 1)]


def test_user_channel() -> None:
    """The user audio rebuilt from the recorded turns is what `_Row` fed the model, frame for frame. A
    turn the frame limit cut off (not recorded) starts its gap, drawn from the seed, after the last reply."""
    rng, timing = np.random.default_rng(0), replace(QUICK, gap=(1 * F, 6 * F))
    turns = [Turn(rng.standard_normal(n * FRAME_SIZE - 7).astype(np.float32)) for n in (3, 2, 4)]
    conv = Conversation(turns, rng.standard_normal(5 * FRAME_SIZE + 3).astype(np.float32), seed=1)
    fed: list[np.ndarray] = []
    row = _Row(conv, timing)
    _play(row, fed=fed)
    fed, recorded = np.stack(fed), [tuple(m) for m in row.marks]
    assert len(recorded) == 3 and len(set(row.gaps)) > 1
    assert np.array_equal(user_channel(conv, recorded, len(fed), timing), fed)
    cut = recorded[2][0] + 2  # two frames into the last turn
    assert np.array_equal(user_channel(conv, recorded[:2], cut, timing), fed[:cut])
    try:  # the recording of another conversation
        user_channel(Conversation(turns[::-1], seed=1), recorded, len(fed), timing)
    except ValueError:
        pass
    else:
        raise AssertionError("turns of other lengths went unnoticed")


# ---------------------------------------------------------------------------------- evaluation
def test_parse_templates() -> None:
    """Every template answer about an attribute with closed classes parses back to its value."""
    for attribute in (a for a, classes in ATTRIBUTES.items() if classes):
        for value in OPTIONS[attribute]:
            for seed in range(8):  # (every template)
                said = answer(attribute, {attribute: value}, np.random.default_rng(seed))
                assert parse_templates(said, [attribute], OPTIONS) == {attribute: value}, (said, value)


def test_parse_overlapping_phrases() -> None:
    """A phrase within a longer one that was found does not count again; "female" is not "male"."""
    rng, both = np.random.default_rng(0), ["nationality", "native_language"]
    said = answer("native_language", {"native_language": "american english"}, rng)
    assert parse_templates(said, both, OPTIONS) == {"nationality": None, "native_language": "american english"}
    said = answer("nationality", {"nationality": "American"}, rng)
    assert parse_templates(said, both, OPTIONS) == {"nationality": "American", "native_language": None}
    assert parse_templates("Your voice sounds female.", ["gender"], OPTIONS) == {"gender": "female"}
    # ("Black or African American", "British English": no nationality)
    labels = {"gender": "female", "age": "36-45", "ethnicity": "black", "native_language": "british english"}
    labels |= {"height": "5'4 - 5'7", "pitch": "high", "rate": "fast", "loudness": "quiet"}
    described = answer(DESCRIBE, labels, rng)
    assert parse_templates(described, [*labels, "nationality"], OPTIONS) == {**labels, "nationality": None}


# -------------------------------------------------------------------------------------- repair
def test_repair_example() -> None:
    """An old example ends 12 frames after its last reply; the listening turns' gap and speech, an
    unanswered free turn and the wait before a forced scripted start are masked."""
    plan = {
        "seed": 3,
        "turns": [
            {"say": "Hello.", "clip": True, "reply": None},  # the clip, listened to, then answered freely
            {"say": "And?", "reply": None},  # left unanswered
            {"say": "How old do I sound?", "reply": "I'd guess ..."},  # scripted
        ],
    }
    gaps = _old_gaps(plan)
    for late in (OLD_MAX_LATENCY, OLD_MAX_LATENCY + 5):  # the scripted reply's first word: chosen, forced
        text, marks, at = np.full(400, TEXT_PAD), [], 5  # (after the agent's opening)
        for j, (speech, first, reply) in enumerate(((20, 3, 15), (10, None, 50), (10, late, 60))):
            start = at + gaps[j]
            end, at = start + speech, start + speech + reply
            if first is not None:
                text[end + first : end + first + 5] = WORD
            marks.append([start, end, at])
        text[at + 20 :] = WORD  # the batch went on: the agent talking to nobody
        (s0, e0, _), (_, e1, r1), (s2, e2, r2) = marks
        expected = np.ones(r2 + OLD_TAIL, bool)
        expected[s0 - gaps[0] : e0] = False
        expected[e1:r1] = False
        expected[s2 - gaps[2] : e2] = False
        if late > OLD_MAX_LATENCY:
            expected[e2 : e2 + late - 1] = False  # PAD until the forced EPAD
        length, mask, unanswered = repair_example(text, plan, {"turns": marks, "truncated": False})
        assert length == r2 + OLD_TAIL and unanswered == 1 and np.array_equal(mask, expected)
    # Cut off during a listening turn: its marks were not kept, and nothing from the last reply's end on counts.
    length, mask, unanswered = repair_example(text, plan, {"turns": marks[:2], "truncated": True})
    assert length == len(text) and unanswered == 1
    assert np.array_equal(mask[:r1], expected[:r1]) and not mask[r1:].any()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
    print("ok")
