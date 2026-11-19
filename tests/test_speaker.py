"""The bookkeeping of the speaker-aware data and evaluation, on the CPU, without any model or data.

    uv run python tests/test_speaker.py

Token datasets with loss masks and notes (`molly.data`), the simulator's per-conversation state
machine (`molly.simulate._Row`), voice profiles, notes, answers and their parsing
(`molly.speaker`), the repair of old builds (`molly.speaker.repair`), the ear's chunker
(`molly.ear.Chunker`) and the note slot (`molly.notes`).
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from molly.config import FRAME_RATE, FRAME_SIZE, TEXT_EPAD, TEXT_PAD, tiny
from molly.data import TokenDataset, TokenDatasetWriter, example_info, off_ranges
from molly.ear import Chunker
from molly.generate import TEXT_FORCE, TEXT_FREE, TEXT_SPEAK
from molly.notes import attention_mask, max_tokens, note_block, note_rows, with_notes
from molly.prompts import SPACER_FRAMES, spacer_segment
from molly.simulate import DONE, REPLY, Conversation, Timing, Turn, _Row
from molly.speaker.evaluate import contrast, parse_templates
from molly.speaker.profiles import ATTRIBUTES, STATE, covers, join, joined, state_labels
from molly.speaker.repair import OLD_MAX_LATENCY, OLD_TAIL, _old_gaps, repair_example
from molly.speaker.text import DESCRIBE, answer, caption, random_profile

K, P, T = 3, 4, 24  # streams, prompt frames and frames of the token datasets' examples
WORD = 100  # any text token above PAD is a word
CFG = tiny(dep_q=8)
OPEN = {"nationality": ["American", "British", "Indian"], "native_language": ["american english", "british english"]}
VOCAB = {a: list(v) for a, v in ATTRIBUTES.items() if v} | OPEN  # as `targets.vocabulary` makes it
OPTIONS = {a: [*v, *sorted(joined(a))] for a, v in VOCAB.items()}  # as `evaluate._options` makes it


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


def test_example_info_notes() -> None:
    """A crop's `written`: 0 stays 0, a note written before its window is seen from the prompt's end on,
    one written inside it moves with the skip; a dataset without notes has none."""
    with tempfile.TemporaryDirectory() as tmp:
        _write(Path(tmp), [None] * 4)
        notes = {"text": ["a", "b", "c", None], "tokens": [[10, 11], [12], [13, 14], None], "written": [0, 7, 13, 0]}
        (Path(tmp) / "notes.json").write_text(json.dumps(notes))
        _write(Path(tmp) / "plain", [None])
        ds, plain = TokenDataset(tmp), TokenDataset(Path(tmp) / "plain")
        skip = 6  # the window: the example's frames 10 .. 17
        picks = [(ds, i, ds.crop(i, P + 8, _At(skip))) for i in range(4)] + [(plain, 0, plain.crop(0, P + 8, _At(0)))]
        info = example_info(picks)
        assert info["prompt"].tolist() == [P] * 5 and info["notes"] == [*notes["tokens"], None]
        assert info["written"].tolist() == [0, P, 13 - skip, 0, 0]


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


def _play(row: _Row, says=lambda: TEXT_PAD) -> list[tuple[int, int]]:
    """Play `row` to its end against an agent that would say `says()`, the way `DuplexGenerator.step`
    takes it: a forced token is the token; with `TEXT_SPEAK` a word becomes the given one. Returns
    the text mode and token `next()` gave in every frame."""
    frames = []
    while row.phase != DONE:
        assert len(frames) < 500, "the conversation never ended"
        _, mode, text = row.next()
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


# ------------------------------------------------------------------------------------ profiles
def test_join_and_cover() -> None:
    """Neighbouring classes of a scale join into the class spanning both ("< 5'" joins with nothing),
    and a joined class covers the two it spans."""
    assert join("age", "26-35", "36-45") == "26-45"
    assert join("height", "5'4 - 5'7", "5'8 - 5'11") == "5'4 - 5'11"
    assert join("weight", "100 - 120 lbs", "120 - 140 lbs") == "100 - 140 lbs"
    assert join("height", "< 5'", "5' - 5'3") is None
    assert joined("age")["26-45"] == ("26-35", "36-45") and len(joined("age")) == len(ATTRIBUTES["age"]) - 1
    assert len(joined("height")) == len(ATTRIBUTES["height"]) - 2 and "< 5'" not in str(joined("height"))
    assert joined("gender") == joined("pitch") == {}
    assert covers("age", "26-45", "36-45") and covers("age", "26-45", "26-35") and covers("age", "36-45", "36-45")
    assert not covers("age", "26-45", "46-55") and not covers("age", None, "36-45")


def test_state_labels() -> None:
    """Mood and manner from EARS' file names, read speech for TIMIT, none for VoxCeleb2; the channel from a plan."""
    ears = "ears_dataset_processed/train/p001/{}_0_160000.wav"

    def labels(corpus: str, clip: str, plan: dict | None = None) -> dict:
        return state_labels({"corpus": corpus, "clip": clip}, plan)

    assert labels("ears", ears.format("emo_anger_sentences")) == {"mood": "upset", "manner": "normal"}
    assert labels("ears", ears.format("emo_contentment_freeform")) == {"mood": "calm", "manner": "normal"}
    assert labels("ears", ears.format("sentences_02_regular")) == {"mood": "neutral", "manner": "normal"}
    assert labels("ears", ears.format("rainbow_01_whisper")) == {"manner": "whispering"}
    assert labels("timit", "timit_dataset/train/DR6/MABC0/SA1.WAV") == {"mood": "neutral", "manner": "normal"}
    vox = "voxceleb2_dataset/test/id00017/7t6lfzvVaTM/00005.wav"
    assert labels("voxceleb2", vox) == {}
    assert labels("voxceleb2", vox, {"noise": None, "rt60": None}) == {"background": "quiet", "room": "dry"}
    noisy = {"noise": {"kind": "pink", "snr": 10.0}, "rt60": 0.4}
    assert labels("voxceleb2", vox, noisy) == {"background": "noisy", "room": "echoey"}
    faint = {"noise": {"kind": "pink", "snr": 25.0}, "rt60": 0.3}
    whisper = {"manner": "whispering", "background": "quiet", "room": "dry"}
    assert labels("ears", ears.format("rainbow_01_whisper"), faint) == whisper


# ---------------------------------------------------------------------------------------- text
def test_caption() -> None:
    """A note words a profile in `_NOTED`'s order, skips what it does not know or what goes without saying,
    words a joined age as a range and drops its last fields first when it is too long."""
    profile = {"pitch": "low", "age": "26-35", "gender": "male", "colour": "blue", "manner": "normal", "room": "dry"}
    first = "The user's voice: sounds male, between twenty six and thirty five years old"
    assert caption(profile) == first + ", a deep voice."
    assert caption(profile, max_words=10) == first + "."
    assert caption(profile, max_words=9) == "The user's voice: sounds male."
    assert caption({"room": "echoey", "background": "quiet", "manner": "whispering"}) == (
        "The user's voice: is whispering, a quiet background, an echoey room."
    )
    assert caption({"age": "26-45"}) == "The user's voice: between twenty six and forty five years old."
    assert caption({"height": "< 5'", "dialect": "Army Brat"}) == (
        "The user's voice: a mixed American accent, under five feet tall."
    )
    assert caption({}) == caption({"manner": "normal"}) == "The user's voice: nothing is known yet."


def test_cannot_tell() -> None:
    """Asked about an attribute its labels lack, the agent says it cannot tell and names no value."""
    labels = {"gender": "female", "age": "36-45", "pitch": "high", "nationality": "British"}
    for attribute in ATTRIBUTES:
        known = {a: v for a, v in labels.items() if a != attribute}
        for seed in range(6):
            said = answer(attribute, known, np.random.default_rng(seed))
            assert "can't" in said or "not sure" in said, said
            assert not any(parse_templates(said, list(ATTRIBUTES), OPTIONS).values()), said


def test_random_profile() -> None:
    """A random profile holds every attribute of `include`, and only values a note can state, joined
    classes as well as plain ones."""
    valid = {a: {*v, *joined(a)} for a, v in VOCAB.items()} | {a: set(v) for a, v in STATE.items()}
    include, ages = ("age", "mood", "native_language"), set()
    for seed in range(200):
        profile = random_profile(VOCAB, np.random.default_rng(seed), include)
        assert set(include) <= profile.keys() and all(v in valid[a] for a, v in profile.items()), profile
        ages.add(profile["age"])
    assert ages == valid["age"]


# ---------------------------------------------------------------------------------- evaluation
def test_parse_templates() -> None:
    """Every template answer about an attribute with closed classes parses back to its value, joined ones too."""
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
    wide = "You sound like you're between twenty six and forty five years old."
    assert parse_templates(wide, ["age"], OPTIONS) == {"age": "26-45"}
    # ("Black or African American", "British English": no nationality)
    labels = {"gender": "female", "age": "36-45", "ethnicity": "black", "native_language": "british english"}
    labels |= {"height": "5'4 - 5'7", "pitch": "high", "rate": "fast", "loudness": "quiet"}
    described = answer(DESCRIBE, labels, rng)
    assert parse_templates(described, [*labels, "nationality"], OPTIONS) == {**labels, "nationality": None}


def test_contrast() -> None:
    """A contrasting user differs in every attribute it states, and states nothing the profile lacks."""
    for seed in range(100):
        rng = np.random.default_rng(seed)
        profile = random_profile(VOCAB, rng)
        other = contrast(profile, VOCAB, rng)
        assert other.keys() <= profile.keys() and all(other[a] != profile[a] for a in other), (profile, other)
    other = contrast({"gender": "male", "age": "26-35", "pitch": "high"}, VOCAB, np.random.default_rng(0))
    assert other == {"gender": "female", "age": "66-75", "pitch": "low"}  # the far end of each scale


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


# ----------------------------------------------------------------------------------------- ear
def _silence(n: int) -> list[np.ndarray]:
    return [np.zeros(FRAME_SIZE, np.float32) for _ in range(n)]


def _noise(n: int, level: float, rng: np.random.Generator) -> list[np.ndarray]:
    return [(level * rng.standard_normal(FRAME_SIZE)).astype(np.float32) for _ in range(n)]


def _chunks(chunker: Chunker, frames: list[np.ndarray]) -> list[tuple[int, int]]:
    """The chunks `frames` make: the frame that completed each, and its length in frames."""
    out = [(i, chunker.push(f)) for i, f in enumerate(frames)]
    return [(i, len(c) // FRAME_SIZE) for i, c in out if c is not None]


def test_chunker_sizes() -> None:
    """Speech comes out in chunks of `size` frames; `first` sizes the first chunk alone."""
    rng = np.random.default_rng(0)
    speech = _noise(16, 0.1, rng)
    chunker = Chunker(size=8, least=4)
    chunks = [c for c in map(chunker.push, _silence(10) + speech) if c is not None]
    assert [len(c) for c in chunks] == [8 * FRAME_SIZE] * 2 and np.array_equal(chunks[0], np.concatenate(speech[:8]))
    assert _chunks(Chunker(size=8, least=4, first=3), _silence(10) + speech) == [(12, 3), (20, 8)]


def test_chunker_pause() -> None:
    """A pause of `pause` quiet frames hands out the speech so far if it has `least` frames; less waits
    for more speech."""
    rng = np.random.default_rng(1)
    chunker = Chunker(size=8, least=4, pause=3, stale=10)
    assert _chunks(chunker, _silence(10) + _noise(5, 0.1, rng) + _silence(3)) == [(17, 5)]
    assert _chunks(chunker, _noise(3, 0.1, rng) + _silence(4) + _noise(5, 0.1, rng)) == [(11, 8)]


def test_chunker_drops_stray_frames() -> None:
    """A few loud frames and then `stale` quiet ones are dropped: they are in no chunk."""
    rng = np.random.default_rng(2)
    later = _noise(8, 0.1, rng)
    chunker = Chunker(size=8, least=4, pause=3, stale=10)
    chunks = [c for c in map(chunker.push, _silence(10) + _noise(2, 0.1, rng) + _silence(12) + later) if c is not None]
    assert len(chunks) == 1 and np.array_equal(chunks[0], np.concatenate(later))


def test_chunker_noise_floor() -> None:
    """Over a constant noise floor only what rises above it is speech: the floor alone makes no chunk."""
    rng = np.random.default_rng(3)
    chunker = Chunker(size=8, least=4, pause=3, stale=10)
    assert _chunks(chunker, _noise(150, 0.001, rng)) == []
    talk = [f + s for f, s in zip(_noise(8, 0.001, rng), _noise(8, 0.1, rng), strict=True)]
    assert _chunks(chunker, talk + _noise(150, 0.001, rng)) == [(7, 8)]


# --------------------------------------------------------------------------------------- notes
def test_note_block() -> None:
    """A slot holds the note's rows, then filler ending in copies of the rows before it (the initial tokens
    if there are too few); a note too long for it is refused."""
    frames, tail = 20, 1 + CFG.max_delay
    before = torch.randint(0, 2048, (CFG.num_streams, 5))
    tokens = list(range(10, 10 + max_tokens(CFG, frames)))
    block, used = note_block(tokens, frames, before, CFG)
    assert block.shape == (CFG.num_streams, frames) and used == len(tokens) + SPACER_FRAMES
    assert torch.equal(block[:, :used], note_rows(tokens)) and torch.equal(block[:, used:], before[:, -tail:])
    empty, used = note_block(None, frames, before, CFG)
    assert used == 0 and torch.equal(empty[:, :-tail], spacer_segment(frames - tail))
    assert torch.equal(empty[:, -tail:], before[:, -tail:])
    initial = torch.tensor(CFG.initial_tokens)[:, None].expand(-1, tail)
    for few in (0, tail - 1):
        assert torch.equal(note_block([10, 11], frames, before[:, :few], CFG)[0][:, -tail:], initial)
    try:
        note_block([*tokens, 10], frames, before, CFG)
    except ValueError:
        pass
    else:
        raise AssertionError("a note longer than its slot was accepted")


def test_attention_mask() -> None:
    """Causal; the slot's keys hidden from the steps outside it, except the note's rows from `written` on."""
    mask = attention_mask(8, torch.tensor([2]), 3, torch.tensor([2]), torch.tensor([6]))
    assert ["".join(str(int(x)) for x in row) for row in mask[0, 0]] == [
        "10000000",
        "11000000",
        "11100000",  # the slot (steps 2 .. 4) sees the prompt and itself
        "11110000",
        "11111000",
        "11000100",  # after it, before the note is written: none of it
        "11110110",  # from `written` on: the note's two rows, never the filler
        "11110111",
    ]
    start, used, written = torch.tensor([0, 3, 5]), torch.tensor([4, 0, 2]), torch.tensor([20, 0, 9])
    mask = attention_mask(16, start, 6, used, written)[:, 0]
    assert mask.shape == (3, 16, 16) and mask.any(-1).all() and not mask.triu(1).any()


def test_with_notes() -> None:
    """Every example gets a slot after its prompt: codes and loss mask move along, the loss is off on the
    slot, and the note is seen from the step its `written` frame moved to."""
    B, L, frames = 2, 12, 20
    codes = torch.randint(0, 2048, (B, CFG.num_streams, L))
    loss = torch.rand(B, L) < 0.7
    prompt, written, notes = torch.tensor([3, 0]), torch.tensor([5, 0]), [[10, 11, 12], None]
    out, out_loss, attention, start = with_notes(codes, loss, prompt, notes, written, CFG, frames)
    n = L + frames
    assert out.shape == (B, CFG.num_streams, n) and out_loss.shape == (B, n) and attention.shape == (B, 1, n, n)
    assert start.tolist() == [3 + frames, frames]
    for b, p in enumerate(prompt.tolist()):
        assert torch.equal(out[b, :, :p], codes[b, :, :p]) and torch.equal(out[b, :, p + frames :], codes[b, :, p:])
        assert torch.equal(out[b, :, p : p + frames], note_block(notes[b], frames, codes[b, :, :p], CFG)[0])
        assert not out_loss[b, p : p + frames].any()
        assert torch.equal(out_loss[b, :p], loss[b, :p]) and torch.equal(out_loss[b, p + frames :], loss[b, p:])
    note = slice(3, 3 + 3 + SPACER_FRAMES)  # row 0's note: hidden from frame 4's step, seen from frame 5's
    assert not attention[0, 0, 4 + frames, note].any() and attention[0, 0, 5 + frames, note].all()
    per_stream = loss[:, None].expand(-1, CFG.num_streams, -1)
    _, out_loss, _, _ = with_notes(codes, per_stream, prompt, notes, written, CFG, frames)
    assert out_loss.shape == (B, CFG.num_streams, n) and not out_loss[0, :, 3 : 3 + frames].any()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
    print("ok")
