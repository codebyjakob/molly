"""The voice front end, the voice embedding (fusion encoder, gated FiLM, depth bias), pre-alignment and
their training plumbing, on small random models: a random WavLM, a stand-in identity encoder (no
download) and the energy gate where a test needs exact speech / silence.

    uv run python tests/test_voice.py          # CPU
    uv run python tests/test_voice.py cuda     # also the GPU and the CUDA-graph step

The front end must stream exactly what it computes offline; dialogue step `t` must hear z of the latest
update made by frame `t - lag` in teacher forcing, in streaming and through the generator; z = 0 and a
fresh embedding must leave the base model untouched; counterfactual passes resumed where the voice
enters must equal full passes; caches, batches, adapters, pre-alignment and a short training run (KL,
codebook dropout, reply weights, swap hinge, proxy loss, the adapters' late start) must work end to end.
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from molly.config import FRAME_SIZE, LMConfig, TransformerConfig
from molly.data import TokenDataset, TokenDatasetWriter, _batch
from molly.generate import DuplexGenerator
from molly.lm import DuplexLM
from molly.lora import LoRAConfig, add_lora_, load_lora, lora_disabled, save_lora
from molly.prompts import build_system_prompt
from molly.sampling import SamplingConfig
from molly.voice.cache import embed_dataset, feature_stats
from molly.voice.embedding import (
    NEVER,
    VoiceConfig,
    VoiceContext,
    VoiceEncoder,
    VoiceInput,
    attach_voice_,
    load_encoder,
    load_voice,
    save_voice,
)
from molly.voice.encoders import IDENTITY, UtteranceEncoder
from molly.voice.frontend import FrontEnd
from molly.voice.physics import PHYS, frame_descriptors, window_stats
from molly.voice.vad import FRAME, VAD


class Toy(UtteranceEncoder):
    """A stand-in identity encoder: log energies of 8 fixed random filters (8-d, unit length)."""

    dim = 8

    def load(self) -> nn.Module:
        conv = nn.Conv1d(1, 8, 160, stride=80, bias=False)
        conv.weight.data = torch.randn(8, 1, 160, generator=torch.Generator().manual_seed(0)) / 13
        return conv

    def embed(self, model: nn.Module, wav: torch.Tensor) -> torch.Tensor:
        return model(wav[:, None]).square().mean(-1).add(1e-6).log()


IDENTITY["toy"] = Toy
FRONT = "backbone=tiny,identity=toy,vad=energy,stride=6,min_new=2,dynamic=8,capacity=20"
SPEC = f"{FRONT},branches=ssl+phys+toy,dim=32,hidden=64,film_layers=2/5/7,film_rank=8"
INPUT = SPEC.replace("film_layers=2/5/7", "inject=input")


def _speech(pattern: str, seed: int = 0, rate: int = 16_000) -> np.ndarray:
    """Audio `[frames, samples]` from a pattern of 80 ms frames: `#` loud noise (speech to the energy
    gate), `.` digital silence."""
    n = FRAME if rate == 16_000 else FRAME_SIZE
    rng = np.random.default_rng(seed)
    out = np.zeros((len(pattern), n), np.float32)
    for i, c in enumerate(pattern):
        if c == "#":
            out[i] = rng.standard_normal(n) * 0.1
    return out


def tiny(dep_q: int = 8) -> LMConfig:
    """A smaller stand-in for `molly.config.tiny` (8 temporal layers, ~10M parameters): fits next to
    other jobs on a small GPU."""
    return LMConfig(
        dep_q=dep_q,
        temporal=TransformerConfig(dim=128, num_heads=4, num_layers=8, ffn_hidden=352, context=3000),
        depth=TransformerConfig(dim=64, num_heads=2, num_layers=2, ffn_hidden=176, rope=False),
    )


def _model(device: str, spec: str = SPEC, live: bool = True) -> DuplexLM:
    """The tiny LM with a voice embedding; `live`: its zero-initialized injections made nonzero."""
    torch.manual_seed(0)
    lm = DuplexLM(tiny(dep_q=8), device=device, dtype=torch.float32).eval()
    voice = attach_voice_(lm, VoiceConfig.parse(spec))
    if live:
        with torch.no_grad():
            for film in voice.film.values():
                film.up.weight.normal_(std=0.05)
            for proj in (voice.inject, voice.depth_proj):
                if proj is not None:
                    proj.weight.normal_(std=0.05)
    return lm


# ---------------------------------------------------------------------------------------- physics
def test_physics() -> None:
    import pyloudnorm

    t = np.arange(16_000 * 4) / 16_000
    sine = np.sin(2 * np.pi * 997 * t)
    d = frame_descriptors(sine.reshape(-1, FRAME))
    lufs = window_stats(d, np.zeros(len(d), int), np.zeros(len(d), int), -90.0)[PHYS.index("lufs")]
    assert abs(lufs - pyloudnorm.Meter(16_000).integrated_loudness(sine)) < 0.1, lufs
    for f0 in (90.0, 220.0, 410.0):
        voiced = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 6)) * 0.1
        u = window_stats(frame_descriptors(voiced.reshape(-1, FRAME)), np.zeros(50, int), np.zeros(50, int), -90)
        assert abs(100 * 2 ** (u[PHYS.index("f0_median_st")] / 12) - f0) < 1, (f0, u)
        assert u[PHYS.index("voicing")] > 0.95
    noise = np.random.default_rng(0).standard_normal(16_000 * 2) * 0.1
    u = window_stats(frame_descriptors(noise.reshape(-1, FRAME)), np.zeros(25, int), np.zeros(25, int), -90)
    assert u[PHYS.index("voicing")] < 0.2 and u[PHYS.index("hnr_db")] < 5


# -------------------------------------------------------------------------------------------- VAD
def test_vad() -> None:
    """Silero ignores silence; rows streamed together get exactly what each gets alone; `none` hears
    every frame (the ablation without a gate)."""
    vad = VAD("silero")
    audio = np.stack([_speech("#" * 6 + "." * 4, seed=s).reshape(-1) for s in range(3)]).reshape(3, 10, FRAME)
    audio[1] = 0
    state = vad.init_state(3)
    together = np.stack([vad(audio[:, n], state) for n in range(10)], 1)
    alone = []
    for b in range(3):
        s = vad.init_state(1)
        alone.append([vad(audio[b : b + 1, n], s)[0] for n in range(10)])
    assert np.array_equal(together, np.array(alone, np.float32))
    assert together[1].max() < 0.1
    ungated = VAD("none")
    assert (ungated(audio[:, 0], ungated.init_state(3)) == 1).all()


def test_hybrid_vad() -> None:
    """The hybrid gate hears noise-like speech over a quiet floor that Silero misses, never digital
    silence or a level below its absolute floor, and keeps rows independent."""
    vad = VAD("hybrid")
    rng = np.random.default_rng(0)
    quiet_noise = rng.standard_normal((1, 30, FRAME)).astype(np.float32) * 1e-3  # -60 dBFS floor
    burst = quiet_noise.copy()
    burst[0, 15:25] += rng.standard_normal((10, FRAME)).astype(np.float32) * 0.03  # +30 dB, unvoiced
    audio = np.concatenate((burst, quiet_noise * 0, quiet_noise * 1e-3))  # rows: burst, silence, -120 dBFS
    state = vad.init_state(3)
    probs = np.stack([vad(audio[:, n], state) for n in range(30)], 1)
    assert (probs[0, 16:25] > 0.5).all() and (probs[0, :14] < 0.5).all(), probs[0]
    assert probs[1].max() < 0.5 and probs[2].max() < 0.5
    alone = vad.init_state(1)
    assert np.array_equal(np.array([vad(audio[:1, n], alone)[0] for n in range(30)]), probs[0])


# -------------------------------------------------------------------------------------- front end
def test_triggers() -> None:
    """Updates after every `stride` active frames and at an utterance's end (with `min_new` new
    frames); nothing in silence; the buffer keeps the newest `capacity` active frames."""
    cfg = VoiceConfig.parse(SPEC).frontend
    fe = FrontEnd(cfg)
    pattern = "...######...#......" + "#" * 25 + "...."
    updates = fe.run([_speech(pattern)], [np.arange(len(pattern))])[0]
    frames = [u.frame for u in updates]
    # active frames 3-8: stride update after frame 8; frame 12 alone is < min_new at its offset;
    # frames 19..43: periodic updates after 5 new (12 + 19..23) ... then the offset after frame 43
    first = 8
    second = 19 + (cfg.stride - 1 - 1)  # the burst at 12 counts towards the next update
    assert frames[0] == first and frames[1] == second, frames
    assert frames[-1] == 45, frames  # 2 silent frames after the last active one (43)
    assert all(b - a >= 1 for a, b in zip(frames, frames[1:], strict=False))
    state = fe.init_state(1)
    for n, frame in enumerate(_speech("#" * 30)):
        fe.step(frame[None], np.array([n]), state)
    assert len(state.rows[0].audio) == cfg.capacity and state.rows[0].count == 30


def test_frontend_offline_is_streaming() -> None:
    """A batch run in lockstep gives every row's updates as streaming it alone does; every branch sits
    where the layout says (the duration in seconds of buffered speech, unit identity embeddings)."""
    fe = FrontEnd(VoiceConfig.parse(SPEC).frontend)
    patterns = ["..#######....####.", "#############.....#####...", "......"]
    audio = [_speech(p, seed=i) for i, p in enumerate(patterns)]
    codes = [np.random.default_rng(i).integers(0, 2048, len(p)) for i, p in enumerate(patterns)]
    together = fe.run(audio, codes)
    for a, c, us in zip(audio, codes, together, strict=True):
        alone = fe.run([a], [c])[0]
        assert [u.frame for u in alone] == [u.frame for u in us]
        for x, y in zip(alone, us, strict=True):
            assert np.allclose(x.features, y.features, atol=1e-5)
    assert not together[2]
    branches = fe.layout.branches
    assert list(branches) == ["ssl", "phys", "duration", "toy"] and branches["toy"].stop == fe.layout.size
    first = together[0][0]  # (after `stride` = 6 active frames)
    assert abs(first.features[branches["duration"]][0] - 6 * 0.08) < 1e-6
    assert abs(np.linalg.norm(first.features[branches["toy"]]) - 1) < 1e-5
    # The last update alone (the backbone run once) is the last update of the full run, also past `capacity`.
    longer = ["#" * 30 + "...." + "#####.", "....###.##########..#", "......"]
    audio = [_speech(p, seed=i) for i, p in enumerate(longer)]
    codes = [np.arange(len(p)) for p in longer]
    full, last = fe.run(audio, codes), fe.run(audio, codes, last_only=True)
    for f, lst in zip(full, last, strict=True):
        assert len(lst) == min(1, len(f)) and (not f or (lst[0].frame == f[-1].frame))
        assert not f or np.allclose(lst[0].features, f[-1].features, atol=1e-5)
    assert abs(last[0][0].features[branches["duration"]][0] - 20 * 0.08) < 1e-6  # (`capacity` frames)


# ---------------------------------------------------------------------------------------- encoder
def test_spec() -> None:
    """Every option round-trips through the canonical spec; bad values fail."""
    cfg = VoiceConfig.parse(f"{FRONT},branches=phys+toy,threshold=0.4,inject=input,depth=false")
    assert VoiceConfig.parse(cfg.spec) == cfg and cfg.branch_names == ("phys", "toy") and cfg.threshold == 0.4
    assert cfg.film_layer_ids == () and not cfg.depth
    assert VoiceConfig().frontend.encoders == ("redimnet2", "ecapa")  # (the default: the proposal's branches)
    bad = ("inject=cross", "branches=ssl+eyes", f"{FRONT},branches=ssl+redimnet2", "backbone=none,branches=ssl",
           "branch_dropout=1", "stride=fast", "nope=1", "backbone=wav2vec", "identity=xvector",
           "stride=500")  # fmt: skip
    for spec in bad:
        try:
            VoiceConfig.parse(spec)
        except ValueError:
            continue
        raise AssertionError(f"{spec!r} parsed")
    try:
        attach_voice_(DuplexLM(tiny(), dtype=torch.float32), VoiceConfig.parse(SPEC.replace("2/5/7", "2/8")))
        raise AssertionError("a FiLM layer the LM lacks")
    except ValueError:
        pass


def test_encoder() -> None:
    """Every branch enters the fusion at about unit norm; branch dropout never drops all of them (nor
    the duration) and is off in evaluation; the heads cover the traits a voice carries and take
    another vocabulary's labels by class name."""
    torch.manual_seed(0)
    cfg = VoiceConfig.parse(SPEC.replace("branches=ssl+phys+toy", "branches=phys+toy,branch_dropout=0.5"))
    vocab = {"gender": ["female", "male"], "age": ["18-25", "26-35", "36-45"], "height": ["short", "tall"],
             "loudness": ["quiet"]}  # fmt: skip
    encoder = VoiceEncoder(cfg, vocab)
    assert list(encoder.heads) == ["gender", "age"]  # (height says nothing of a voice; one class is no class)
    x = torch.randn(4096, encoder.layout.size)
    parts = encoder.branches(x)
    for name in ("phys", "toy"):
        assert abs(parts[name].norm(dim=-1).square().mean().item() - 1) < 0.05, name
    seen = []
    hook = encoder.inp.register_forward_hook(lambda m, inp, out: seen.append(inp[0]))
    encoder.train()(x)
    encoder.eval()(x)
    hook.remove()
    phys, toy = (encoder.layout.branches[b].stop - encoder.layout.branches[b].start for b in ("phys", "toy"))
    dropped = seen[0][:, :phys].abs().sum(-1) == 0, seen[0][:, phys : phys + toy].abs().sum(-1) == 0
    assert not (dropped[0] & dropped[1]).any() and 0.2 < dropped[0].float().mean() < 0.3  # (p (1 - p))
    assert torch.equal(seen[0][:, -1], seen[1][:, -1]) and torch.equal(
        seen[1][:, :-1], torch.cat(list(parts.values())[:2], -1)
    )
    data_vocab = {"height": ["short", "tall"], "gender": ["male", "female", "nonbinary"]}
    labels = encoder.relabel(data_vocab, torch.tensor([[0, 0], [1, 1], [-1, 2], [1, -1]]))
    assert list(labels) == ["gender"] and labels["gender"].tolist() == [1, 0, -1, -1]
    z = torch.randn(4, cfg.dim, requires_grad=True)
    loss, accuracy = encoder.attribute_loss(z, labels)
    loss.backward()
    assert loss.item() > 0 and 0 <= accuracy.item() <= 1 and z.grad[2:].abs().sum() == 0
    loss, accuracy = encoder.attribute_loss(z, {"gender": torch.full((4,), -1)})
    assert loss.item() == 0 and accuracy.isnan()


# -------------------------------------------------------------------------------------- injection
@torch.no_grad()
def test_zero_init() -> None:
    """A fresh embedding is exactly the base model (text and depth decoder); so are rows that hear no
    update, and z = 0; a row starts hearing its first update `lag` steps after it was made."""
    codes = torch.randint(0, 2048, (2, 17, 30))
    prompt = torch.tensor([4, 4])
    for spec in (SPEC, INPUT):
        lm = _model("cpu", spec, live=False)
        x = VoiceInput(torch.randn(2, 2, lm.voice.encoder.layout.size), torch.tensor([[3, 9], [NEVER, NEVER]]),
                       torch.zeros(2, dtype=torch.long))  # fmt: skip
        out = lm(codes, prompt=prompt, voice=x)
        with lora_disabled(lm):
            base = lm(codes, prompt=prompt)
        assert torch.equal(out.text_hidden, base.text_hidden) and torch.equal(out.audio_hidden, base.audio_hidden)
        lm = _model("cpu", spec)
        out = lm(codes, prompt=prompt, voice=x)
        B, T = 2, codes.shape[-1]
        audio, base_audio = (h.view(h.shape[0], B, T, -1) for h in (out.audio_hidden, base.audio_hidden))
        assert torch.equal(out.text_hidden[1], base.text_hidden[1]) and torch.equal(audio[:, 1], base_audio[:, 1])
        assert not torch.allclose(out.text_hidden[0], base.text_hidden[0])
        assert not torch.allclose(audio[:, 0], base_audio[:, 0])  # (the depth decoder hears z too)
        first = 4 + 3 + lm.voice.lag  # prompt + the first update's frame + lag
        assert out.voice.heard[0].nonzero()[0].item() == first and not out.voice.heard[1].any()
        heard = out.voice.heard[0]
        assert torch.equal(out.text_hidden[0, ~heard], base.text_hidden[0, ~heard]) if spec == SPEC else True
        zeroed = lm.resume_text(out.voice.entry, out.voice.zeroed())
        assert torch.allclose(zeroed, base.text_hidden, atol=1e-6)


def _recorder(fe: FrontEnd) -> tuple[list[list], callable]:
    """Make `fe.step` record every update it makes (per row); returns them and the undo."""
    made: list[list] = []
    step = fe.step

    def recording(audio, code0, st, alive=None):
        out = step(audio, code0, st, alive)
        while len(made) < len(out):
            made.append([])
        for b, u in enumerate(out):
            if u is not None:
                made[b].append(u)
        return out

    fe.step = recording
    return made, lambda: setattr(fe, "step", step)


def _voice_input(made: list[list], device) -> VoiceInput:
    U = max(1, max(len(us) for us in made))
    size = next(u.features.shape[0] for us in made for u in us)
    features = torch.zeros(len(made), U, size)
    frames = torch.full((len(made), U), NEVER)
    for b, us in enumerate(made):
        for j, u in enumerate(us):
            features[b, j], frames[b, j] = torch.from_numpy(u.features), u.frame
    return VoiceInput(features, frames, torch.zeros(len(made), dtype=torch.long)).to(device)


@torch.no_grad()
def test_streamed_z(device: str) -> None:
    """Streaming hears, at every step, the z teacher forcing gives it from the same updates; the
    offline front end over the offline-resampled audio makes the same updates at the same frames."""
    from molly.speaker.user_audio import to_16k

    lm = _model(device)
    patterns = ["...########.....######" + "." * 8, "#" * 14 + "....." + "###" + "." * 8]
    pcm = np.stack([_speech(p, seed=i, rate=24_000) for i, p in enumerate(patterns)])
    codes = torch.randint(0, 2048, (2, pcm.shape[1], 8))
    state = lm.voice.init_state(2)
    made, undo = _recorder(lm.voice.frontend())
    try:
        heard = [lm.voice.step(codes[:, n].to(device), pcm[:, n], state) for n in range(pcm.shape[1])]
    finally:
        undo()
    ctx = lm.voice.context(_voice_input(made, device), torch.zeros(2, dtype=torch.long, device=device), pcm.shape[1])
    for n, z in enumerate(heard):
        assert torch.allclose(z, ctx.steps[:, n], atol=1e-5), n
        assert torch.equal((z != 0).any(-1), ctx.heard[:, n]), n
    assert ctx.heard.any(1).all()
    fe = FrontEnd(lm.voice.cfg.frontend)
    offline = fe.run([to_16k(p).astype(np.float32) / 32767 for p in pcm], [c[:, 0].numpy() for c in codes])
    phys = fe.layout.branches["phys"]
    for b in range(2):
        assert [u.frame for u in offline[b]] == [u.frame for u in made[b]], b
        for u, v in zip(offline[b], made[b], strict=True):
            assert np.allclose(u.features[phys], v.features[phys], atol=0.05, rtol=0.02), (b, u.frame)
            assert np.allclose(u.features, v.features, atol=0.1), (b, u.frame)


@torch.no_grad()
def _generate(lm: DuplexLM, prompt: torch.Tensor, codes: torch.Tensor, pcm: np.ndarray, graph: bool):
    B, T, _ = codes.shape
    gen = DuplexGenerator(lm, B, SamplingConfig.greedy(), prompt.shape[-1] + T + 4, graph)
    gen.prefill(prompt)
    made, undo = _recorder(lm.voice.frontend())
    try:
        user = codes.to(lm.device)
        out = [gen.step(user[:, t], user_pcm=pcm[:, t]) for t in range(T)] + [gen.step(None)]
    finally:
        undo()
    agent = [o for o in out if o is not None]
    text = torch.stack([o.text for o in agent], 1)[:, None]
    return torch.cat((text, torch.stack([o.audio for o in agent], 2), user.transpose(1, 2)), 1), made


@torch.no_grad()
def _generate_base(lm: DuplexLM, prompt: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    B, T, _ = codes.shape
    gen = DuplexGenerator(lm, B, SamplingConfig.greedy(), prompt.shape[-1] + T + 4, False)
    gen.prefill(prompt)
    user = codes.to(lm.device)
    out = [o for o in [gen.step(user[:, t]) for t in range(T)] + [gen.step(None)] if o is not None]
    text = torch.stack([o.text for o in out], 1)[:, None]
    return torch.cat((text, torch.stack([o.audio for o in out], 2), user.transpose(1, 2)), 1)


@torch.no_grad()
def test_generator(device: str) -> None:
    """With a voice embedding, every token greedy streaming emits is the argmax of the teacher-forced
    pass over the grid it made, given the updates it made; the voice changes what it emits."""
    for spec in (SPEC, INPUT, f"{SPEC},depth=false"):
        lm = _model(device, spec)
        prompt = build_system_prompt(torch.randint(0, 2048, (8, 9)), [5, 6, 7, 8, 9]).to(device)
        patterns = ["..##########....#####" + "." * 9, "#" * 18 + "." * 12]
        pcm = np.stack([_speech(p, seed=i, rate=24_000) for i, p in enumerate(patterns)])
        codes = torch.randint(0, 2048, (2, pcm.shape[1], 8))
        grid, made = _generate(lm, prompt, codes, pcm, graph=False)
        P = prompt.shape[-1]
        teacher = torch.cat((prompt[None].expand(2, -1, -1), grid), 2)
        out = lm(teacher, depth_steps=8, prompt=torch.full((2,), P, device=device), voice=_voice_input(made, device))
        text = lm.text_logits(out).argmax(-1)[:, P:]
        assert (text == grid[:, 0]).float().mean() > 0.99, spec
        audio = lm.audio_logits(out).argmax(-1)[:, P:]
        for s, d in enumerate(lm.cfg.delays[1:9]):
            assert (audio[:, d:, s] == grid[:, 1 + s, : grid.shape[-1] - d]).float().mean() > 0.99, (spec, s)
        if device == "cuda":
            assert (_generate(lm, prompt, codes, pcm, graph=True)[0] == grid).float().mean() > 0.99, spec
        with lora_disabled(lm):
            assert (_generate_base(lm, prompt, codes) != grid).any(), spec


@torch.no_grad()
def test_masked_codebooks() -> None:
    """Dropping the user's acoustic codebooks in teacher forcing is what streaming does when it hides
    them (ZERO_TOKEN) from the dialogue's first frame on: the prompt keeps them."""
    lm = _model("cpu")
    lm.voice = None
    prompt = build_system_prompt(torch.randint(0, 2048, (8, 9)), [5, 6, 7, 8, 9])
    codes = torch.randint(0, 2048, (2, 25, 8))
    hidden = codes.clone()
    hidden[:, :, 1:] = -1
    grid = _generate_base(lm, prompt, hidden)
    P = prompt.shape[-1]
    real = grid.clone()
    real[:, 9:] = codes.transpose(1, 2)
    teacher = torch.cat((prompt[None].expand(2, -1, -1), real), 2)
    drop = torch.zeros(2, 17, dtype=torch.bool)
    drop[:, 10:] = True
    out = lm(teacher, depth_steps=8, prompt=torch.full((2,), P), drop_streams=drop)
    assert (lm.text_logits(out).argmax(-1)[:, P:] == grid[:, 0]).float().mean() > 0.99
    assert not torch.equal(lm(teacher, depth_steps=8, prompt=torch.full((2,), P)).text_hidden, out.text_hidden)
    assert torch.equal(out.text_hidden[:, :P], lm(teacher, depth_steps=8).text_hidden[:, :P])


@torch.no_grad()
def test_bf16_stream() -> None:
    """A bf16 LM streams with its float32 voice modules (no autocast at inference), for either injection."""
    for spec in (SPEC, INPUT):
        torch.manual_seed(0)
        lm = DuplexLM(tiny(dep_q=8), dtype=torch.bfloat16).eval()
        attach_voice_(lm, VoiceConfig.parse(spec))
        gen = DuplexGenerator(lm, 1, SamplingConfig.greedy(), 64, False)
        pcm = _speech("#" * 16 + "...", rate=24_000)
        for n in range(len(pcm)):
            gen.step(torch.randint(0, 2048, (1, 8)), user_pcm=pcm[n : n + 1])
        assert gen._voice.abs().sum() > 0, spec


@torch.no_grad()
def test_override() -> None:
    """`voice_override` makes the chosen rows hear another z whenever they hear their own."""
    lm = _model("cpu")
    gen = DuplexGenerator(lm, 2, SamplingConfig.greedy(), 64, False)
    pcm = np.stack([_speech("#" * 10 + "....", seed=i, rate=24_000) for i in range(2)])
    gen.voice_override = torch.full((2, lm.voice.cfg.dim), 0.5)
    gen.voice_override_rows = torch.tensor([True, False])
    heard = []
    for t in range(pcm.shape[1]):
        gen.step(torch.randint(0, 2048, (2, 8)), user_pcm=pcm[:, t])
        z = gen._voice
        heard.append(bool((z[0] != 0).any()))
        assert torch.equal(z[0], gen.voice_override[0]) or not heard[-1]
        assert not torch.equal(z[1], gen.voice_override[1])
    assert not heard[0] and heard[-1] and (gen._voice[1] != 0).any()


@torch.no_grad()
def test_simulator_interventions() -> None:
    """The simulator pins a swapped-in z on the rows that ask for it and hides the user's acoustic
    codebooks from the LM on masked rows, while the grid keeps the codes Mimi made."""
    from types import SimpleNamespace

    from molly.simulate import Conversation, Simulator, Timing, Turn

    lm = _model("cpu")
    sim = Simulator.__new__(Simulator)
    sim.generator = DuplexGenerator(lm, 2, SamplingConfig.greedy(), 120, False)
    sim.timing, sim.batch_size, sim.device = Timing(opening=0.0, max_opening=0.0), 2, torch.device("cpu")
    made = []
    sim.mimi = SimpleNamespace(
        reset_streaming=lambda: None,
        encode_frame=lambda pcm: made.append(torch.randint(1, 2048, (2, 8))) or made[-1],
    )
    seen = []
    step = sim.generator.step

    def recording(codes, *args, **kwargs):
        seen.append(None if codes is None else codes.clone())
        return step(codes, *args, **kwargs)

    sim.generator.step = recording
    speech = _speech("#" * 15, rate=24_000).reshape(-1)
    override = torch.full((lm.voice.cfg.dim,), 0.25)
    results = sim.run(
        torch.empty(17, 0, dtype=torch.long), [Conversation([Turn(speech)])] * 2, [override, None], [True, False]
    )
    assert sim.generator.voice_override_rows.tolist() == [True, False]
    heard = [c for c in seen if c is not None]
    assert all((c[0, 1:] == -1).all() and (c[0, 0] >= 0) and (c[1] >= 0).all() for c in heard)
    assert torch.equal(results[0].codes[9:, 0], made[0][0])  # (the grid keeps the real codes)
    assert torch.equal(sim.generator._voice[0], override)


# ----------------------------------------------------------------------------- caches and batches
LABELS = {"gender": ["female", "male"], "age": ["18-25", "26-35"], "height": ["short", "tall"]}


def _dataset(path: Path, patterns: list[str], prompt: int, labels: list[list[int]] | None = None) -> None:
    """A token dataset with the user's 16 kHz audio and turn marks, as `molly speaker build` writes it,
    and with `labels` (in `LABELS` order) as `molly speaker targets` writes them."""
    audio = []
    with TokenDatasetWriter(path, 17) as writer:
        for i, p in enumerate(patterns):
            n = prompt + len(p)
            codes = torch.randint(0, 2048, (17, n))
            codes[0, prompt:] = 3  # PAD
            codes[0, prompt + len(p) // 2 : prompt + len(p) // 2 + 4] = torch.tensor([100, 3, 200, 300])
            meta = {"id": f"x/{i}", "turns": [[0, len(p) // 2, len(p)]]}
            writer.add(codes, prompt, meta)
            wav = np.zeros((n, FRAME), np.int16)
            wav[prompt:] = (_speech(p, seed=i) * 32767).astype(np.int16)
            audio.append(wav)
    np.concatenate(audio).tofile(path / "user_audio.bin")
    info = {"sample_rate": 16_000, "frame_samples": FRAME, "agreement": [1.0] * len(patterns)}
    (path / "user_audio.json").write_text(json.dumps(info))
    if labels is not None:
        np.savez(path / "speaker.npz", labels=np.array(labels, np.int16), attributes=json.dumps(LABELS))


class _At:
    def __init__(self, value: int) -> None:
        self.value = value

    def integers(self, low: int, high: int) -> int:
        return min(self.value, high - 1)


@torch.no_grad()
def test_cache_and_batch() -> None:
    """The cache holds the front end's updates of every dialogue and standardizes by their moments; a
    batch carries the ones a crop can hear, and every step of a crop hears the z it would hear on the
    whole example."""
    P = 4
    lm = _model("cpu")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "voice"
        patterns = ["..#########....####......", "#" * 30 + ".." + "#####....", "....##....."]
        _dataset(path, patterns, P)
        ds = TokenDataset(path)
        fe = FrontEnd(lm.voice.cfg.frontend)
        embed_dataset(ds, fe, batch_size=2)
        source = lm.voice.source
        store, offsets, frames, rows = ds.voice_updates(source)
        for i in range(len(patterns)):
            audio = ds.dialogue(i, "user_audio").astype(np.float32) / 32767
            us = fe.run([audio], [ds.dialogue(i, "user_codes")[:, 0]])[0]
            a, b = offsets[i], offsets[i + 1]
            assert frames[a:b].tolist() == [u.frame for u in us]
            for u, r in zip(us, rows[a:b], strict=True):
                assert np.allclose(store[r], u.features.astype(np.float16), atol=1e-3)
        mean, std = feature_stats(ds, source)
        every = np.asarray(store[rows], np.float64)
        assert np.allclose(mean, every.mean(0), atol=1e-4) and np.allclose(std, every.std(0), atol=1e-3)
        lm.voice.encoder.standardize_(mean, std)
        whole = _batch([(ds, i, ds.crop(i, 100, _At(0))) for i in range(3)], voice=source)
        full = lm.voice.context(whole.voice, whole.prompt, whole.codes.shape[-1])
        for skip in (0, 7, 13):
            crops = [(ds, i, ds.crop(i, P + 12, _At(skip))) for i in range(3)]
            batch = _batch(crops, voice=source)
            ctx = lm.voice.context(batch.voice, batch.prompt, batch.codes.shape[-1])
            for b, (_, _, (c, _, s)) in enumerate(crops):
                t = torch.arange(P, c.shape[-1])
                assert torch.equal(ctx.heard[b, t], full.heard[b, t + s]), (skip, b)
                assert torch.allclose(ctx.steps[b, t], full.steps[b, t + s], atol=1e-5), (skip, b)
        assert whole.kinds == ("voice",) * 3 and whole.labels is None
        # replies: the lexical tokens after the user's turn, but the first
        reply = whole.reply[0].nonzero()[:, 0].tolist()
        assert reply == [P + len(patterns[0]) // 2 + 2, P + len(patterns[0]) // 2 + 3], reply


@torch.no_grad()
def test_diagnose() -> None:
    """At initialization nothing the voice does changes the NLL and the model is the base; masking the
    user's acoustic codebooks does; the gates and staleness are reported."""
    from molly.voice.checks import diagnose

    P = 4
    lm = _model("cpu", live=False)
    add_lora_(lm, LoRAConfig(rank=4))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "voice"
        _dataset(path, ["..#########....####......", "#" * 30 + "....."], P)
        embed_dataset(TokenDataset(path), FrontEnd(lm.voice.cfg.frontend), batch_size=2)
        report = diagnose(lm, str(path), batches=2, batch_size=2, seq_len=64)["voice"]
    for key in ("delta_zeroed/text", "delta_swap/text", "delta_swap_far/text", "delta_zeroed/words", "drift/text"):
        assert abs(report[key]) < 1e-5, (key, report[key])
    assert abs(report["delta_masked/text"]) > 1e-4 and 0 <= report["stale"] <= 1
    assert abs(report["gate/text"] - 0.5) < 1e-6  # (a zero gate vector: sigmoid(0) everywhere)


@torch.no_grad()
def test_counterfactuals() -> None:
    """A pass resumed where the voice enters equals the full pass with the same context, for its own,
    zeroed and swapped voices and either injection; swaps keep each row's timing and take the other
    row's k-th update; `dissimilar` pairs opposite voices and leaves rows without updates alone."""
    codes = torch.randint(0, 2048, (3, 17, 30))
    codes[2, :, 25:] = -1  # (right padding: ZERO_TOKEN)
    prompt = torch.tensor([4, 4, 4])
    frames = torch.tensor([[3, 9], [NEVER, NEVER], [0, NEVER]])
    for spec in (SPEC, INPUT):
        lm = _model("cpu", spec)
        x = VoiceInput(torch.randn(3, 2, lm.voice.encoder.layout.size), frames, torch.zeros(3, dtype=torch.long))
        own = lm(codes, prompt=prompt, voice=x)
        ctx = own.voice
        order = torch.tensor([1, 2, 0])
        for variant in (ctx.replaced(ctx.z), ctx.zeroed(), ctx.swapped(order), ctx.swapped(ctx.dissimilar())):
            lm.voice.context = lambda *args, v=variant, **kw: v.replaced(v.z)
            try:
                full = lm(codes, prompt=prompt, voice=x).text_hidden
            finally:
                del lm.voice.context
            assert torch.allclose(lm.resume_text(ctx.entry, variant.replaced(variant.z)), full, atol=1e-5), spec
        assert torch.allclose(lm.resume_text(ctx.entry, ctx.replaced(ctx.z)), own.text_hidden, atol=1e-5)
    z = torch.arange(3 * 2 * 4, dtype=torch.float32).view(3, 2, 4) + 1
    swap = VoiceContext(lm.voice, z, torch.zeros(3, 5, dtype=torch.long), frames != NEVER).swapped(order)
    assert torch.equal(swap.z[0], torch.zeros(2, 4))  # (row 1 has no update to give)
    assert torch.equal(swap.z[1], z[2, [0, 0]]) and torch.equal(swap.z[2], z[0])  # (its last, if it has fewer)
    e = torch.eye(4)
    z = torch.stack([e[0], -e[0], e[1], e[2]])[:, None].expand(4, 2, 4)
    real = torch.tensor([[True, False], [True, True], [True, False], [False, False]])
    pairs = VoiceContext(lm.voice, z, torch.zeros(4, 5, dtype=torch.long), real).dissimilar()
    assert pairs.tolist() == [1, 0, 0, 3], pairs


@torch.no_grad()
def test_adapter() -> None:
    """The voice embedding is saved with the adapter and loads back with it; a pre-aligned encoder
    alone loads into a fresh embedding (its injections at zero: the base model) of the same encoder
    options, and into nothing else."""
    lm = _model("cpu")
    add_lora_(lm, LoRAConfig(rank=4))
    for p in lm.voice.parameters():
        p.normal_(std=0.1)
    x = VoiceInput(torch.randn(2, 2, lm.voice.encoder.layout.size), torch.tensor([[0, 5], [3, NEVER]]),
                   torch.zeros(2, dtype=torch.long))  # fmt: skip
    codes = torch.randint(0, 2048, (2, 17, 24))
    prompt = torch.zeros(2, dtype=torch.long)
    before = lm(codes, prompt=prompt, voice=x)
    with tempfile.TemporaryDirectory() as tmp:
        save_lora(lm, Path(tmp) / "adapter.safetensors")
        save_voice(lm.voice.encoder, Path(tmp) / "encoder.safetensors")
        torch.manual_seed(0)  # (the same base model as `_model`)
        fresh = load_lora(DuplexLM(tiny(dep_q=8), dtype=torch.float32).eval(), Path(tmp) / "adapter.safetensors")
        torch.manual_seed(0)
        alone = DuplexLM(tiny(dep_q=8), dtype=torch.float32).eval()
        load_voice(alone, Path(tmp) / "encoder.safetensors", VoiceConfig.parse(f"{SPEC},film_layers=3/7,depth=false"))
        encoder = load_encoder(Path(tmp) / "encoder.safetensors")
        for other in (f"{SPEC},dim=16", f"{SPEC},vad=hybrid", SPEC.replace("ssl+phys+toy", "ssl+phys")):
            try:
                load_voice(DuplexLM(tiny(dep_q=8), dtype=torch.float32), Path(tmp) / "encoder.safetensors",
                           VoiceConfig.parse(other))  # fmt: skip
                raise AssertionError(f"{other} took another encoder's weights")
            except ValueError:
                pass
    assert fresh.voice.cfg == lm.voice.cfg and fresh.voice.encoder.vocab == lm.voice.encoder.vocab
    after = fresh(codes, prompt=prompt, voice=x)
    assert torch.allclose(after.text_hidden, before.text_hidden, atol=1e-5)
    assert torch.allclose(after.audio_hidden, before.audio_hidden, atol=1e-5)
    for loaded in (alone.voice.encoder, encoder):
        assert all(torch.equal(a, b) for a, b in zip(loaded.state_dict().values(),
                                                    lm.voice.encoder.state_dict().values(), strict=True))  # fmt: skip
    assert alone.voice.cfg.film_layer_ids == (3, 7) and alone.voice.depth_proj is None
    plain = alone(codes, prompt=prompt, voice=x).text_hidden
    with lora_disabled(alone):
        assert torch.equal(plain, alone(codes, prompt=prompt).text_hidden)


# ------------------------------------------------------------------------------------------ train
def test_train() -> None:
    """A few steps on a tiny model: voice embedding from a pre-aligned encoder, KL on normal rows,
    codebook dropout, reply weights, the swap hinge, the proxy loss, adapters that start late; a
    resumed run picks up where it stopped."""
    from dataclasses import asdict

    from molly.train import TrainConfig, train

    P = 4
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _dataset(root / "voice", ["..#########....####......", "#" * 30 + "....."], P, [[0, 1, -1], [1, -1, 0]])
        _dataset(root / "normal", ["....######.......", "###....##########...."], P, [[1, 0, 1], [0, 0, 0]])
        from molly.voice.cache import write_voice_caches

        for kind in ("voice", "normal"):
            write_voice_caches(root / kind, SPEC, device="cpu", batch_size=2)
        data = f"{root / 'voice'}:0.5,{root / 'normal'}:0.5"
        cfg = VoiceConfig.parse(SPEC)
        encoder = VoiceEncoder(cfg, LABELS)
        encoder.standardize_(*feature_stats(TokenDataset(root / "voice"), f"voice/{cfg.frontend.name}"))
        save_voice(encoder, root / "encoder.safetensors")
        common = {"init": None, "model": "tiny", "dtype": "float32", "device": "cpu", "compile": False}
        common |= {"seq_len": 32, "batch_size": 2, "grad_accum": 1, "log_every": 1, "save_every": 4, "warmup": 1}
        run = TrainConfig(
            data=data, out=str(root / "run"), lora_rank=4, steps=4, voice=SPEC,
            voice_init=str(root / "encoder.safetensors"), lora_start=2, kl_weight=0.5, codebook_dropout=1.0,
            reply_weight=2.0, swap_weight=0.5, proxy_weight=0.15, voice_warmup=1, user_weight=0.0, **common,
        )  # fmt: skip
        model = train(run)
        lora = [p for n, p in model.named_parameters() if ".lora." in f".{n}" and n.endswith(".b")]
        assert any(p.abs().sum() > 0 for p in lora)  # (B starts at 0: trained after `lora_start`)
        voice = model.voice
        assert all(f.up.weight.abs().sum() > 0 for f in voice.film.values()) and voice.depth_proj.weight.abs().sum() > 0
        assert torch.equal(voice.encoder.mean, encoder.mean) and list(voice.encoder.heads) == ["gender", "age"]
        assert not torch.equal(voice.encoder.out.weight, encoder.out.weight)
        assert (root / "run" / "adapter.safetensors").exists()
        resumed = train(TrainConfig(**{**asdict(run), "steps": 5}))
        assert torch.equal(resumed.voice.encoder.mean, encoder.mean)
        scratch = TrainConfig(**{**asdict(run), "out": str(root / "scratch"), "voice_init": None, "steps": 1})
        assert train(scratch).voice.encoder.mean.abs().sum() > 0  # (standardized by the training data)
        try:  # (an initialization without a voice embedding to start is a mistake, not a LoRA-only run)
            train(TrainConfig(**{**asdict(run), "out": str(root / "none"), "voice": None}))
            raise AssertionError("--voice-init without --voice trained")
        except ValueError:
            pass
        assert VoiceConfig.parse("") == VoiceConfig()  # (`--voice ""`: the default embedding)


# -------------------------------------------------------------------------------- pre-alignment
def _clips(out: Path, spec: str, speakers: int = 8, copies: int = 6) -> None:
    """A `molly voice clips` directory of random updates whose first features tell the speaker's gender."""
    from molly.voice.clips import facts, physics_targets

    edges = {"pitch_hz": {"male": [100.0, 130.0], "female": [180.0, 220.0]}, "pitch_all": [110.0, 170.0],
             "rate_syllables_per_s": [4.0, 5.0], "iqr": (1.0, 3.0)}  # fmt: skip
    layout = VoiceConfig.parse(spec).frontend.layout
    rng = np.random.default_rng(0)
    rows, store = [], []
    for s in range(speakers):
        gender = ("female", "male")[s % 2]
        item = {"clip": f"timit/s{s}.wav", "speaker": f"timit/s{s}", "f0": 120.0 + 80 * (s % 2 == 0), "rate": 4.5,
                "labels": {"gender": gender, "age": ("18-25", "26-35")[s // 4 % 2]}}  # fmt: skip
        for k in range(copies):
            aug = {"lufs": float(rng.uniform(-35, -18)), "pitch": 0.0 if k < 3 else 2.0, "tempo": 1.0}
            u = rng.standard_normal(len(PHYS)).astype(np.float32)
            x = rng.standard_normal(layout.size).astype(np.float32)
            x[:4] += 3 * (s % 2)
            rows.append({"clip": item["clip"], "speaker": item["speaker"], "corpus": "timit",
                         "split": "train" if s < speakers - 2 else "dev", "view": k % 3, "aug": aug,
                         "facts": facts(item, aug, u, edges), "targets": physics_targets(item, aug, u),
                         "row": len(store)})  # fmt: skip
            store.append(x)
    out.mkdir(parents=True)
    np.asarray(store, np.float16).tofile(out / "updates.bin")
    (out / "clips.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    info = {"frontend": VoiceConfig.parse(spec).frontend.name, "store": "updates.bin", "size": layout.size,
            "rows": len(store), "copies": len(rows), "edges": edges}  # fmt: skip
    (out / "clips.json").write_text(json.dumps(info))


def test_prealign() -> None:
    """Pre-alignment trains the encoder alone on clip copies (the text embeddings from their cache: no
    download) and saves what `--voice-init` loads; the probe reads its z next to the branches."""
    from molly.voice.clips import load_clips
    from molly.voice.prealign import PrealignConfig, copy_texts, prealign
    from molly.voice.probe import scores, views

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _clips(root / "clips", SPEC)
        cfg = PrealignConfig(clips=str(root / "clips"), out=str(root / "prealign"), voice=SPEC, steps=30,
                             batch_size=16, warmup=5, eval_every=15, log_every=10, min_class=4,
                             device="cpu")  # fmt: skip
        rows, store, info = load_clips(cfg.clips)
        texts, _ = copy_texts(rows, info["edges"], cfg.templates, cfg.seed)
        emb = torch.nn.functional.normalize(torch.randn(len(texts), 16), dim=-1).half()
        (root / "prealign").mkdir()
        torch.save({"model": [cfg.text_model, cfg.text_revision], "texts": texts, "embeddings": emb},
                   root / "prealign" / "texts.pt")  # fmt: skip
        last = prealign(cfg)
        assert {"accuracy/gender", "majority/gender", "r2/lufs", "identity_eer", "text_to_voice_r@1"} <= set(last)
        report = json.loads((root / "prealign" / "prealign.json").read_text())
        assert [h["step"] for h in report["history"]] == [15, 30] and report["vocab"]["gender"] == ["male", "female"]
        encoder = load_encoder(root / "prealign" / "encoder.safetensors")
        assert not encoder.training and encoder.mean.abs().sum() > 0
        lm = DuplexLM(tiny(dep_q=8), dtype=torch.float32)
        load_voice(lm, root / "prealign" / "encoder.safetensors", VoiceConfig.parse(SPEC))
        x = views(np.asarray(store, np.float32), VoiceConfig.parse(SPEC), encoder)
        assert set(x) == {"phys", "ssl@0", "ssl@1", "ssl@2", "toy", "z"} and x["z"].shape == (len(rows), 32)
        gender = [LABELS["gender"].index(r["facts"]["gender"]) for r in rows]
        split = lambda name, part: [(x[name][k], np.array([gender[k]]), r["speaker"])
                                    for k, r in enumerate(rows) if r["split"] == part]  # fmt: skip
        probed = scores(split("z", "train"), split("z", "dev"), {"gender": LABELS["gender"]})
        assert probed["conversations"] == [36, 12] and 0 <= probed["accuracy"] <= 1


# ------------------------------------------------------------------------------ data and evaluation
def _profiles() -> list[dict]:
    """Synthetic profiles: EARS speakers with styled readings of one passage, plus TIMIT speakers."""
    out = []
    for i, (gender, age) in enumerate((("male", "18-25"), ("female", "56-65"), ("male", "46-55"), ("female", "26-35"))):
        labels = {
            "gender": gender,
            "age": age,
            "pitch": "low",
            "rate": ["slow", "fast"][i % 2],
            "education": "Bachelor's Degree",
        }
        for style in ("regular", "fast", "whisper"):
            clip = f"ears_dataset_processed/train/p00{i}/rainbow_01_{style}_0_1.wav"
            out.append({"clip": clip, "speaker": f"ears/p00{i}", "corpus": "ears", "labels": dict(labels),
                        "f0": 110.0 + 60 * (gender == "female"), "rate": 3.0 + i, "split": "train"})  # fmt: skip
        clip = f"ears_dataset_processed/train/p00{i}/emo_anger_sentences_0_1.wav"
        out.append({"clip": clip, "speaker": f"ears/p00{i}", "corpus": "ears", "labels": dict(labels),
                    "f0": 120.0, "rate": 4.0, "split": "train"})  # fmt: skip
    return out


def test_planner() -> None:
    """The voice-aware kinds make well-formed plans; the defaults plan exactly as before."""
    from molly.speaker.build import voice_turns
    from molly.speaker.plan import MixConfig, Planner, fill_tailored
    from molly.speaker.styles import contrast, ears_tags
    from molly.speaker.text import TextBank

    assert ears_tags("ears_dataset_processed/train/p001/rainbow_08_whisper_0_1.wav") == {
        "style": "whisper", "passage": "rainbow_08"}  # fmt: skip
    assert ears_tags("ears_dataset_processed/train/p001/emo_anger_freeform_0_1.wav") == {"emotion": "anger"}
    assert ears_tags("timit_dataset/train/dr1/x/sa1.wav") == {}
    assert "sped up" in contrast("regular", "fast", np.random.default_rng(0))
    profiles, bank = _profiles(), TextBank.seeds()
    plain = Planner(profiles, bank, "train", MixConfig(), 0).mix_plans(12)
    assert {p["kind"] for p in plain} <= {"voice", "normal", "replay"}
    assert not any(k in p for p in plain for k in ("align", "pair", "clip_rate"))
    mix = MixConfig(voice_share=0.3, normal_share=0.0, replay_share=0.1, paraling_share=0.2, tailored_share=0.2,
                    stereo_share=0.2, balanced=True, bundle=0.5, perturbed=0.5, abstain="education", align=True,
                    exclude="whisper")  # fmt: skip
    plans = Planner(profiles, bank, "train", mix, 0).mix_plans(60)
    kinds = {p["kind"] for p in plans}
    assert kinds == {"voice", "replay", "paraling", "tailored", "stereo"}, kinds
    for p in plans:
        assert p["turns"] and (p["kind"] == "replay" or p["turns"][0].get("clip")), p
        if p["kind"] == "voice":
            ask = p["turns"][-1]["ask"]
            assert p["turns"][-1]["reply"] and p["align"]
            if ask == "education":
                assert "education" in p["turns"][-1]["reply"].lower()
        if p["kind"] == "paraling":
            last = p["turns"][-1]
            assert last["voice"] and last["reply"]
            clips = [p["clip"]] + [t["clip"] for t in p["turns"] if isinstance(t.get("clip"), str)]
            assert last["voice"] == "environment" or not any("whisper" in c for c in clips), p  # (excluded)
            assert voice_turns(p) == [len(p["turns"]) - 1]
    varied = Planner(profiles, bank, "train", MixConfig(varied=True, describe=1.0, exclude="age"), 0)
    for _ in range(10):
        reply = varied.voice()["turns"][-1]["reply"]
        assert "years old" not in reply, reply  # (held-out attributes are never said, not even in descriptions)
    pairs = [p for p in plans if p["kind"] in ("tailored", "stereo")]
    by_pair = {}
    for p in pairs:
        by_pair.setdefault((p["kind"], p["pair"]), []).append(p)
    assert all(len(v) == 2 and v[0]["turns"][0]["say"] == v[1]["turns"][0]["say"] for v in by_pair.values())
    assert fill_tailored(plans) == sum(p["kind"] == "tailored" for p in plans)
    assert all(t["reply"] for p in plans if p["kind"] == "tailored" for t in p["turns"])


def test_statistics() -> None:
    from molly.speaker.evaluate import cluster_bootstrap, paired_bootstrap

    lo, hi = cluster_bootstrap([True, True, False, False], ["a", "a", "b", "b"])
    assert lo == 0.0 and hi == 1.0
    better = paired_bootstrap([1.0] * 10 + [0.0] * 10, [str(i) for i in range(20)])
    assert better["mean"] == 0.5 and better["ci95"][0] > 0 and better["p"] < 0.01
    assert paired_bootstrap([1.0, -1.0] * 10, [str(i) for i in range(20)])["p"] > 0.5


if __name__ == "__main__":
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    test_spec()
    test_physics()
    test_vad()
    test_hybrid_vad()
    test_triggers()
    test_frontend_offline_is_streaming()
    test_encoder()
    test_zero_init()
    test_streamed_z(device)
    test_generator(device)
    test_bf16_stream()
    test_masked_codebooks()
    test_override()
    test_simulator_interventions()
    test_cache_and_batch()
    test_diagnose()
    test_counterfactuals()
    test_adapter()
    test_train()
    test_prealign()
    test_planner()
    test_statistics()
    print("ok")
