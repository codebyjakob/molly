"""A note written into a running conversation is exactly what training shows the model.

    uv run python tests/test_notes.py [cuda]

On a small random model: the temporal states of a stream that prefills a prompt, steps through a
dialogue and is given notes on the way (`DuplexGenerator.write_note`) equal those of one
teacher-forced pass over the same tokens with the note in its slot and hidden by the attention
mask until it was written (`molly.notes.with_notes`).
"""

import sys

import torch

from molly.config import tiny
from molly.generate import DuplexGenerator
from molly.lm import DuplexLM, delay_codes
from molly.notes import NOTE_FRAMES, with_notes
from molly.prompts import build_system_prompt
from molly.sampling import SamplingConfig

N = NOTE_FRAMES


def _model(device: str) -> DuplexLM:
    torch.manual_seed(0)
    return DuplexLM(tiny(dep_q=8), device=device, dtype=torch.float32).eval()


def _codes(lm: DuplexLM, batch: int, frames: int) -> torch.Tensor:
    text = torch.randint(0, lm.cfg.text_card, (batch, 1, frames))
    audio = torch.randint(0, lm.cfg.card, (batch, lm.cfg.num_streams - 1, frames))
    return torch.cat((text, audio), 1).to(lm.device)


def _stream(lm, prompt, dialogue, notes, written, one_by_one=()):
    """Temporal states of the dialogue steps when `prompt[K, P]` is prefilled and `dialogue[B, K, T]`
    streamed, row b's note written before dialogue step `written[b]` (0: right after the prompt)."""
    (B, K, T), P = dialogue.shape, prompt.shape[-1]
    gen = DuplexGenerator(lm, B, capacity=P + T + 8, cuda_graph=False, note_frames=N)
    gen.prefill(prompt)
    codes = torch.cat((prompt[None].expand(B, K, P), dialogue), 2)
    delayed = delay_codes(codes, lm.delays, lm.initial)
    inputs = torch.cat((lm.initial.view(1, K, 1).expand(B, K, 1), delayed[:, :, :-1]), 2).transpose(1, 2)[:, P:]
    if P:  # the row the first dialogue step reads is the one the generator holds after the prefill
        assert torch.equal(inputs[:, 0], gen.window[:, :, gen.M])
    gen._set_slot()
    cuts = sorted({0, T, *(w for w in written if 0 < w < T), *one_by_one, *(c + 1 for c in one_by_one)})
    states = []
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        for row, (note, at) in enumerate(zip(notes, written, strict=True)):
            if note is not None and at == a:
                gen.write_note(note, row)
        states.append(lm.temporal_step(inputs[:, a:b], gen.cache))  # one frame at a time around `one_by_one`
    return torch.cat(states, 1)


@torch.no_grad()
def test_streamed_notes_match_training(device: str = "cpu") -> None:
    lm = _model(device)
    cfg, K, T = lm.cfg, lm.cfg.num_streams, 60
    dialogue = _codes(lm, 2, T)
    note_a = torch.randint(4, cfg.text_card, (23,)).tolist()
    note_b = torch.randint(4, cfg.text_card, (40,)).tolist()
    voice = torch.randint(0, cfg.card, (8, 9))
    for prompt in (build_system_prompt(voice, [5, 6, 7, 8, 9]).to(device), _codes(lm, 1, 0)[0]):
        P = prompt.shape[-1]
        codes = torch.cat((prompt[None].expand(2, K, P), dialogue), 2)
        mask = torch.ones(2, P + T, dtype=torch.bool, device=device)
        mask[:, :P] = False
        prompts = torch.tensor([P, P])

        # No note: the slot only moves the dialogue `N` steps away from the prompt.
        empty, loss_mask, attention, start = with_notes(codes, mask, prompts, [None, None], torch.tensor([0, 0]), cfg)
        assert int(start[0]) == P + N and not loss_mask[:, : P + N].any() and loss_mask[:, P + N :].all()
        plain = lm(empty, loss_mask, attention=attention).text_hidden[:, P + N :]
        assert torch.allclose(plain, _stream(lm, prompt, dialogue, [None, None], [0, 0], (3, 4)), atol=2e-4)
        if P == 0:  # nothing before the slot: nothing changes at all
            assert torch.allclose(plain, lm(codes, mask).text_hidden, atol=2e-4)

        # Notes written from the start, mid-stream, or not at all, per row.
        for notes, written in (([note_a, note_b], [0, 25]), ([None, note_b], [0, 41]), ([note_a, None], [17, 0])):
            noted, loss_mask, attention, _ = with_notes(codes, mask, prompts, notes, P + torch.tensor(written), cfg)
            trained = lm(noted, loss_mask, attention=attention).text_hidden[:, P + N :]
            streamed = _stream(lm, prompt, dialogue, notes, written, one_by_one=(26, 27, 45))
            assert torch.allclose(trained, streamed, atol=2e-4), (trained - streamed).abs().max()
            differs = (trained - plain).abs().amax(-1) > 1e-3  # a note matters from where it was written on, only
            for b, (note, at) in enumerate(zip(notes, written, strict=True)):
                first = int(differs[b].float().argmax()) if differs[b].any() else None
                assert first == (None if note is None else at), (first, at)


@torch.no_grad()
def test_rewrite_and_clear(device: str = "cpu") -> None:
    lm = _model(device)
    prompt = build_system_prompt(torch.randint(0, lm.cfg.card, (8, 9)), [5, 6, 7]).to(device)
    gen = DuplexGenerator(lm, 1, capacity=200, cuda_graph=False, note_frames=N)
    gen.prefill(prompt)
    gen.write_note(list(range(10, 50)))
    P = gen._slot
    assert int(gen.cache.keep[0, P : P + N].sum()) == 40 + 6  # the note and its spacer
    gen.write_note(list(range(10, 33)))  # a shorter one: the longer note's tail is gone
    assert int(gen.cache.keep[0, P : P + N].sum()) == 23 + 6
    gen.write_note(None)
    assert not gen.cache.keep[0, P : P + N].any() and gen.cache.keep[0, :P].all()
    try:
        gen.write_note(list(range(10, 10 + N)))
    except ValueError:
        pass
    else:
        raise AssertionError("a note longer than its slot was accepted")


@torch.no_grad()
def test_frame_graph_reads_notes() -> None:
    """The CUDA-graph step: an empty slot behind no prompt changes no token; a note changes some."""
    lm = _model("cuda")
    dialogue = _codes(lm, 1, 30)
    out = []
    for frames, note in ((0, None), (N, None), (N, list(range(10, 40)))):
        torch.manual_seed(1)
        gen = DuplexGenerator(lm, 1, SamplingConfig.greedy(), 64, None, frames)
        if note:
            gen.write_note(note)
        steps = [gen.step(dialogue[:, 9:, t]) for t in range(30)]
        out.append(torch.stack([torch.cat((o.text, o.audio[0])) for o in steps if o is not None]))
    assert (out[0] == out[1]).float().mean() > 0.98
    assert (out[1] == out[2]).float().mean() < 0.9


if __name__ == "__main__":
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    test_streamed_notes_match_training(device)
    test_rewrite_and_clear(device)
    if device == "cuda":
        test_frame_graph_reads_notes()
    print("ok")
