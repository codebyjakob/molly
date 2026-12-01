"""Every speaker encoder, and the speaker embedding around it, on small random models.

    uv run python tests/test_speaker_embedding.py              # CPU
    uv run python tests/test_speaker_embedding.py cuda         # the GPU, also through the CUDA-graph step
    uv run python tests/test_speaker_embedding.py cuda pretrained   # also `PRETRAINED` (downloads)
    uv run --extra ecapa python tests/test_speaker_embedding.py cuda pretrained   # with `ecapa`
    uv run --extra redimnet2 python tests/test_speaker_embedding.py cuda pretrained   # with `redimnet2`

An encoder must be causal and stream exactly what its parallel pass computes. The embedding must
give dialogue step `t` the frame `t - 1 - max_delay`, in teacher forcing, in streaming and through
the generator. Caches, batches and adapters must round-trip. Every check runs for every encoder, so
a new encoder needs only its spec added to `SPECS` (or `PRETRAINED`, if it loads a pretrained model).
"""

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from molly.audio import StreamResampler
from molly.config import FRAME_SIZE, tiny
from molly.data import TokenDataset, TokenDatasetWriter, _batch, frame_stats, stack_frames
from molly.generate import DuplexGenerator
from molly.lm import DuplexLM
from molly.lora import LoRAConfig, add_lora_, load_lora, save_lora
from molly.modules.linear import Linear
from molly.prompts import build_system_prompt
from molly.sampling import SamplingConfig
from molly.speaker.embed import embed_dataset
from molly.speaker_embedding import SpeakerConfig, SpeakerEmbedding, SpeakerInput, attach_speaker_
from molly.speaker_encoders import CARD, ENCODERS, FRAME, MimiLatents, WindowedEncoder, register


@register("toy")
class Toy(WindowedEncoder):
    """A stand-in for a pretrained utterance model: statistics of the window's 10 ms log-energies,
    randomly projected."""

    def __init__(self, stride: int = 3, window: int = 7) -> None:
        super().__init__(16, stride, window)

    def load(self) -> torch.nn.Module:
        torch.manual_seed(0)
        return Linear(3, 16)

    def embed(self, model: torch.nn.Module, wav: torch.Tensor) -> torch.Tensor:
        energy = wav.unflatten(-1, (-1, 160)).square().mean(-1).add(1e-4).log()
        return model(torch.stack((energy.mean(-1), energy.std(-1), energy.amax(-1)), -1))


SPECS = ["mimi:dim=64,layers=2,repo=null", "mimi-mean:repo=null", "toy"]
PRETRAINED = (
    ["wavlm:stride=12,window=25"]
    + (["ecapa:stride=12,window=25"] if importlib.util.find_spec("speechbrain") else [])  # the `ecapa` extra
    + (  # the `redimnet2` extra
        ["redimnet2:stride=12,window=25"]
        if importlib.util.find_spec("torchaudio") and importlib.util.find_spec("scipy")
        else []
    )
)


def _user(batch: int, frames: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Random user codes `[B, N, 8]` and 24 kHz audio `[B, N, 1920]`."""
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 2048, (batch, frames, 8), generator=g)
    return codes, torch.randn(batch, frames, FRAME_SIZE, generator=g) / 10


def _input(reads: str, frames: int, seed: int = 0) -> torch.Tensor:
    """Random input for an encoder that `reads` codes or audio: `[2, frames, ...]`."""
    codes, pcm = _user(2, frames, seed)
    return codes if reads == "codes" else _to_16k(pcm)


def _zeros(device: str) -> torch.Tensor:
    return torch.zeros(2, dtype=torch.long, device=device)


def _to_16k(pcm: torch.Tensor) -> torch.Tensor:
    """Use the same offline 16 kHz resampling as the cached training audio."""
    from molly.speaker.user_audio import to_16k

    return torch.stack([torch.from_numpy(to_16k(row.numpy())).float() / 32767 for row in pcm])


def _frames(speaker: SpeakerEmbedding, codes: torch.Tensor, pcm: torch.Tensor) -> torch.Tensor:
    """What a batch carries for `speaker`: its encoder's input, or a frozen encoder's embeddings."""
    device = speaker.empty.device
    x = codes if speaker.encoder.reads == "codes" else _to_16k(pcm)
    x = x.to(device)
    return x if speaker.encoder.trainable else speaker.encoder(x)


def _model(device: str) -> DuplexLM:
    torch.manual_seed(0)
    return DuplexLM(tiny(dep_q=8), device=device, dtype=torch.float32).eval()


def _attach(lm: DuplexLM, spec: str) -> SpeakerEmbedding:
    """A speaker embedding of `spec` that matters: random injection and standardization."""
    speaker = attach_speaker_(lm, SpeakerConfig.parse(spec))
    with torch.no_grad():
        speaker.inject.weight.normal_(std=speaker.encoder.dim**-0.5)
        speaker.standardize_(torch.randn(speaker.encoder.dim) / 10, torch.rand(speaker.encoder.dim) + 0.5)
    return speaker


# --------------------------------------------------------------------------------------- specs
def test_spec() -> None:
    """A spec takes the encoder's defaults for the options it leaves out; the canonical spec
    round-trips; a cache's name is a plain file name."""
    cfg = SpeakerConfig.parse("toy:window=9")
    assert cfg.options == {"stride": 3, "window": 9} and cfg.spec == "toy:stride=3,window=9"
    assert SpeakerConfig.parse(cfg.spec) == cfg
    assert SpeakerConfig.parse("mimi:repo=null").options["repo"] is None
    assert SpeakerConfig.parse("mimi-mean").name == "mimi-mean_repo=nvidia_personaplex-7b-v1"
    for bad in ("nope", "toy:size=3"):
        try:
            SpeakerConfig.parse(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} parsed")


# ------------------------------------------------------------------------------------ encoders
def test_invalid_mimi_codes() -> None:
    latents = MimiLatents(None)
    codes = torch.full((2, 8), CARD)
    codes[0, ::2] = -1
    codes[1, 4] = 17
    assert torch.equal(latents(codes)[0], torch.zeros_like(latents.table[0]))
    assert torch.equal(latents(codes)[1], latents.table[4 * CARD + 17])


@torch.no_grad()
def test_encoders(device: str, specs: list[str]) -> None:
    """Each encoder is causal, and stepping it frame by frame gives its parallel pass."""
    for spec in specs:
        cfg = SpeakerConfig.parse(spec)
        encoder = ENCODERS[cfg.encoder](**cfg.options).to(device).eval()
        x, other = _input(encoder.reads, 40).to(device), _input(encoder.reads, 40, seed=1).to(device)
        y = encoder(x)
        assert y.shape == (2, 40, encoder.dim) and y.isfinite().all(), spec
        cut = 25  # (the future does not change the past)
        assert torch.equal(encoder(torch.cat((x[:, :cut], other[:, cut:]), 1))[:, :cut], y[:, :cut]), spec
        state = encoder.init_state(2, 40, torch.device(device))
        streamed = torch.stack([encoder.step(x[:, n], state) for n in range(40)], 1)
        assert torch.allclose(streamed, y, atol=1e-4), (spec, (streamed - y).abs().max())


# -------------------------------------------------------------------------------------- timing
@torch.no_grad()
def test_timing(device: str) -> None:
    """Dialogue step `t` hears frame `skip + t - prompt - lag`: the `empty` embedding before the
    encoder's warmup, nothing on the prompt."""
    speaker = SpeakerEmbedding(SpeakerConfig.parse("toy"), 8, lag=2, device=device)
    frames = torch.randn(2, 20, speaker.encoder.dim, device=device)
    prompt, skip, steps = torch.tensor([4, 6], device=device), torch.tensor([0, 3], device=device), 16
    out = speaker(SpeakerInput(frames, skip), prompt, steps)
    normed = speaker._normed(frames)
    for b in range(2):
        for t in range(steps):
            frame = int(skip[b] + t - prompt[b]) - 2
            if t < prompt[b]:
                expected = torch.zeros_like(speaker.empty)
            else:
                expected = normed[b, frame] if frame >= speaker.encoder.warmup else speaker.empty
            assert torch.equal(out[b, t], expected), (b, t)


@torch.no_grad()
def test_streamed_embedding(device: str, specs: list[str]) -> None:
    """Streaming a conversation through the embedding gives its teacher-forced embeddings."""
    for spec in specs:
        lm = _model(device)
        speaker = _attach(lm, spec)
        codes, pcm = _user(2, 24)
        teacher = speaker(SpeakerInput(_frames(speaker, codes, pcm), _zeros(device)), _zeros(device), 24)
        state = speaker.init_state(2, 24)
        streamed = torch.cat([speaker.step(codes[:, n].to(device), pcm[:, n], state) for n in range(24)], 1)
        tol = 5e-4 if speaker.encoder.reads == "audio" else 1e-4  # the offline cache is int16
        assert torch.allclose(streamed, teacher, atol=tol), (spec, (streamed - teacher).abs().max())


@torch.no_grad()
def _generate(lm: DuplexLM, prompt: torch.Tensor, codes: torch.Tensor, pcm: torch.Tensor, graph: bool) -> torch.Tensor:
    """Greedy streaming over the user's `codes[B, T, 8]` and `pcm[B, T, 1920]`: the grid `[B, 17, T]`."""
    B, T, _ = codes.shape
    gen = DuplexGenerator(lm, B, SamplingConfig.greedy(), prompt.shape[-1] + T + 4, graph)
    gen.prefill(prompt)
    user = codes.to(lm.device)
    out = [gen.step(user[:, t], user_pcm=pcm[:, t]) for t in range(T)] + [gen.step(None)]
    agent = [o for o in out if o is not None]
    text = torch.stack([o.text for o in agent], 1)[:, None]
    return torch.cat((text, torch.stack([o.audio for o in agent], 2), user.transpose(1, 2)), 1)


@torch.no_grad()
def test_generator(device: str, specs: list[str]) -> None:
    """With a speaker embedding, every token greedy streaming emits is the argmax of the
    teacher-forced pass over the grid it made (and the embedding changes what it emits)."""
    for spec in specs:
        lm = _model(device)
        speaker = _attach(lm, spec)
        prompt = build_system_prompt(torch.randint(0, 2048, (8, 9)), [5, 6, 7, 8, 9]).to(device)
        codes, pcm = _user(2, 30)
        grid = _generate(lm, prompt, codes, pcm, graph=False)
        P = prompt.shape[-1]
        x = SpeakerInput(_frames(speaker, codes, pcm), _zeros(device))
        teacher = torch.cat((prompt[None].expand(2, -1, -1), grid), 2)
        out = lm(teacher, depth_steps=8, prompt=torch.full((2,), P, device=device), speaker=x)
        text = lm.text_logits(out).argmax(-1)[:, P:]
        assert (text == grid[:, 0]).float().mean() > 0.99, spec
        audio = lm.audio_logits(out).argmax(-1)[:, P:]
        for s, d in enumerate(lm.cfg.delays[1:9]):
            assert (audio[:, d:, s] == grid[:, 1 + s, : grid.shape[-1] - d]).float().mean() > 0.99, (spec, s)
        if device == "cuda":
            assert (_generate(lm, prompt, codes, pcm, graph=True) == grid).float().mean() > 0.99, spec
        lm.speaker = None
        assert (_generate(lm, prompt, codes, pcm, graph=False) != grid).any(), spec


# ------------------------------------------------------------------------- caches and batches
def _dataset(path: Path, lengths: list[int], prompt: int) -> list[np.ndarray]:
    """A token dataset with the user's 16 kHz audio (`molly speaker audio`'s layout); returns it per example."""
    audio = []
    with TokenDatasetWriter(path, 17) as writer:
        for n in lengths:
            writer.add(torch.randint(0, 2048, (17, n)), prompt)
            wav = np.zeros((n, FRAME), np.int16)
            wav[prompt:] = np.random.default_rng(n).integers(-3000, 3000, (n - prompt, FRAME))
            audio.append(wav)
    np.concatenate(audio).tofile(path / "user_audio.bin")
    info = {"sample_rate": 16_000, "frame_samples": FRAME, "agreement": [1.0] * len(lengths)}
    (path / "user_audio.json").write_text(json.dumps(info))
    return audio


class _At:
    """An `rng` whose `integers` always draws `value`: a crop window where the test wants it."""

    def __init__(self, value: int) -> None:
        self.value = value

    def integers(self, low: int, high: int) -> int:
        return min(self.value, high - 1)


@torch.no_grad()
def test_cache_and_batch() -> None:
    """A frozen encoder's cache holds its embeddings of every dialogue frame (none on the prompt);
    a batch carries each source from its dialogue's first frame through the crop's window, with
    the frames the window skips; `frame_stats` standardizes over the dialogue frames."""
    P = 4
    with tempfile.TemporaryDirectory() as tmp:
        audio = _dataset(Path(tmp), [20, 26, 15], P)
        ds, cfg = TokenDataset(tmp), SpeakerConfig.parse("toy")
        encoder = ENCODERS[cfg.encoder](**cfg.options)
        embed_dataset(ds, cfg, encoder, "cpu", batch_size=2)
        source = f"speaker_emb/{cfg.name}"
        for i, wav in enumerate(audio):
            expected = encoder(torch.from_numpy(wav[P:].astype(np.float32) / 32767)[None])[0]
            assert torch.allclose(torch.from_numpy(ds.dialogue(i, source).astype(np.float32)), expected, atol=1e-2)
            offset = int(ds.examples[i, 0])
            assert not ds.frames(source)[offset : offset + P].any()
        for name in ("user_codes", "user_audio", source):
            crops = [(ds, i, ds.crop(i, P + 8, _At(5))) for i in range(3)]
            batch = _batch(crops, name)
            skips = [s for _, _, (_, _, s) in crops]
            assert batch.speaker.skip.tolist() == skips == [5, 5, 3]
            rows = [ds.dialogue(i, name, s + 8) for i, s in enumerate(skips)]
            assert torch.equal(batch.speaker.frames, stack_frames(rows, name)), name
        offset, length, _ = (int(v) for v in ds.examples[1])
        assert np.array_equal(ds.dialogue(1, "user_codes"), ds.tokens[offset + P : offset + length, 9:])
        frames = np.concatenate([ds.dialogue(i, source)[encoder.warmup :] for i in range(3)]).astype(np.float64)
        mean, std = frame_stats(ds, source, encoder.warmup)
        assert torch.allclose(mean.double(), torch.from_numpy(frames.mean(0)), atol=1e-4)
        assert torch.allclose(std.double(), torch.from_numpy(frames.std(0)), atol=1e-4)


# -------------------------------------------------------------------------------------- adapter
@torch.no_grad()
def test_adapter(device: str, specs: list[str]) -> None:
    """A speaker embedding is saved and loaded with its adapter: a trainable encoder with it, a frozen
    one by its spec alone (its pretrained weights are not in the file)."""
    from safetensors import safe_open

    for spec in specs:
        lm = _model(device)
        add_lora_(lm, LoRAConfig(rank=4))
        speaker = _attach(lm, spec)
        for p in speaker.parameters():
            p.normal_(std=0.3)
        codes, pcm = _user(2, 24)
        x = SpeakerInput(_frames(speaker, codes, pcm), _zeros(device))
        grid = torch.randint(0, 2048, (2, 17, 24), device=device)
        before = lm(grid, prompt=_zeros(device), speaker=x).text_hidden
        with tempfile.TemporaryDirectory() as tmp:
            save_lora(lm, Path(tmp) / "adapter.safetensors")
            with safe_open(str(Path(tmp) / "adapter.safetensors"), "pt") as f:
                saved = [k for k in f.keys() if k.startswith("speaker.encoder.")]  # noqa: SIM118
            fresh = load_lora(_model(device), Path(tmp) / "adapter.safetensors")
        assert bool(saved) == speaker.encoder.trainable and not any("latents" in k for k in saved), spec
        assert fresh.speaker.cfg == speaker.cfg
        assert torch.allclose(fresh(grid, prompt=_zeros(device), speaker=x).text_hidden, before, atol=1e-5), spec


def test_stream_resampler() -> None:
    """Streamed 80 ms frames come out exactly 1280 samples long, and as offline resampling would make
    them, a constant lag later."""
    import soxr

    t = np.arange(400 * FRAME_SIZE) / 24_000
    wav = (np.sin(2 * np.pi * (200 + 300 * t) * t) * 0.5).astype(np.float32)  # a sweep up to ~2.6 kHz
    resample = StreamResampler(1, FRAME_SIZE)
    streamed = np.concatenate([resample(f[None])[0] for f in wav.reshape(-1, FRAME_SIZE)])
    assert len(streamed) == 400 * FRAME
    offline = soxr.resample(wav, 24_000, 16_000)
    lag = int(np.argmax([offline[: 300 * FRAME] @ streamed[k : k + 300 * FRAME] for k in range(2 * FRAME)]))
    assert np.abs(streamed[lag : lag + 300 * FRAME] - offline[: 300 * FRAME]).max() < 1e-3, lag
    assert lag == FRAME * resample.delay_frames, lag


if __name__ == "__main__":
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    specs = SPECS + (PRETRAINED if "pretrained" in sys.argv[2:] else [])
    test_spec()
    test_invalid_mimi_codes()
    test_stream_resampler()
    test_encoders(device, specs)
    test_timing(device)
    test_streamed_embedding(device, specs)
    test_generator(device, specs)
    test_cache_and_batch()
    test_adapter(device, specs)
    print("ok")
