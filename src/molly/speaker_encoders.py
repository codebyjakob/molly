"""Speaker encoders: the swappable part of the speaker embedding (`molly.speaker_embedding`).

An encoder is a causal map from the user's dialogue frames to one embedding per frame: the
embedding of frame `n` may depend on frames `0..n` only. It reads, from the dialogue's first
frame on, either

    "codes"  the user's Mimi codes, long `[B, N, 8]`
    "audio"  the user's 16 kHz audio, float `[B, N, 1280]` in [-1, 1] (80 ms per frame)

and runs in parallel (`forward`) or one frame at a time (`init_state`, `step`), with the same
result. The embeddings of the frames before `warmup` carry nothing (the speaker embedding
replaces them).

A *trainable* encoder trains with the LM's adapters and is saved with them. A *frozen* one is a
fixed function of the audio: `molly speaker embed` computes its embeddings of a dataset once, so
training never runs it. Its pretrained weights are never trained or saved, and they load only
when it runs.

To add a model, subclass `SpeakerEncoder` (or `WindowedEncoder`, for a model that embeds a
whole utterance) and `register` it. Its constructor's keyword arguments are its options in a
spec, e.g. `wavlm:stride=12,window=125`.

    mimi       a small causal transformer over the Mimi latents (trainable)
    mimi-mean  the running mean of the Mimi latents (frozen; a baseline that needs no training)
    wavlm      WavLM x-vectors (`microsoft/wavlm-base-plus-sv`) of a sliding window (frozen)
    ecapa      ECAPA-TDNN embeddings (SpeechBrain, VoxCeleb) of a sliding window (frozen; needs
               the `ecapa` extra)
    redimnet2  ReDimNet2 embeddings (VoxCeleb2) of a sliding window (frozen; needs the `redimnet2`
               extra)
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .checkpoint import PERSONAPLEX_REPO
from .config import FRAME_SIZE, SAMPLE_RATE, TransformerConfig
from .modules.layers import RMSNorm
from .modules.linear import Linear
from .modules.transformer import KVCache, Transformer

RATE = 16_000  # the audio encoders' sample rate
FRAME = RATE * FRAME_SIZE // SAMPLE_RATE  # 1280 samples per 80 ms frame
CODEBOOKS, CARD, MIMI_DIM = 8, 2048, 512

ENCODERS: dict[str, type[SpeakerEncoder]] = {}


def register(name: str):
    """Class decorator: make an encoder available under `name` in specs."""

    def add(cls: type[SpeakerEncoder]) -> type[SpeakerEncoder]:
        cls.name = name
        ENCODERS[name] = cls
        return cls

    return add


class SpeakerEncoder(nn.Module):
    """A causal map from the user's dialogue frames to one embedding per frame (see the module docstring)."""

    name: ClassVar[str]
    reads: ClassVar[Literal["codes", "audio"]]
    trainable: ClassVar[bool] = False
    dim: int  # embedding width
    warmup: int = 0  # frames before the first embedding that carries anything

    def forward(self, x: Tensor) -> Tensor:
        """The input `x[B, N, ...]` of every frame -> its embedding `[B, N, dim]`."""
        raise NotImplementedError

    def prepare(self, device: torch.device) -> None:
        """Load what streaming needs beyond training (a frozen model's weights), e.g. before GPU memory
        is planned around it."""

    def init_state(self, batch_size: int, capacity: int, device: torch.device) -> Any:
        """Streaming state for `batch_size` rows of at most `capacity` frames."""
        raise NotImplementedError

    def step(self, frame: Tensor, state: Any) -> Tensor:
        """The next frame's input `[B, ...]` -> its embedding `[B, dim]`."""
        raise NotImplementedError


# ----------------------------------------------------------------------------------- Mimi latents
@functools.cache
def mimi_latent_table(repo: str | None) -> Tensor:
    """`[8 * 2048, 512]`: the Mimi latent of every code of every user codebook, from the codec of
    `repo` (None: random, for tests). `sum_k table[2048 k + code_k]` is exactly the quantizer's
    decoding of the codes, since the RVQ sum and its output projection are linear."""
    if repo is None:
        return torch.randn(CODEBOOKS * CARD, MIMI_DIM, generator=torch.Generator().manual_seed(0))
    from .checkpoint import load_mimi

    q = load_mimi(repo).quantizer
    with torch.no_grad():
        first = q.first.output_proj(q.first.codebooks[0].float())
        rest = [q.rest.output_proj(cb.float()) for cb in q.rest.codebooks[: CODEBOOKS - 1]]
    return torch.cat((first, *rest))


class MimiLatents(nn.Module):
    """User codes `[..., 8]` -> their Mimi latents `[..., 512]`: the codec's frame vectors, looked
    up in frozen tables (no audio needed)."""

    def __init__(self, repo: str | None) -> None:
        super().__init__()
        self.register_buffer("table", mimi_latent_table(repo).clone(), persistent=False)
        self.register_buffer("offsets", torch.arange(CODEBOOKS) * CARD, persistent=False)

    def forward(self, codes: Tensor) -> Tensor:
        valid = (codes >= 0) & (codes < CARD)
        latents = F.embedding(codes.clamp(0, CARD - 1) + self.offsets, self.table)
        return (latents * valid[..., None]).sum(-2)


@register("mimi")
class MimiTransformer(SpeakerEncoder):
    """A small causal transformer over the user's Mimi latents, with its own KV cache when streaming."""

    reads, trainable = "codes", True

    def __init__(self, dim: int = 256, layers: int = 4, context: int = 3000, repo: str | None = PERSONAPLEX_REPO):
        super().__init__()
        heads = dim // 64
        if heads < 1 or dim % (2 * heads):
            raise ValueError(f"MimiTransformer dim must be at least 64 and give an even head dimension (got {dim})")
        self.dim = dim
        self.latents = MimiLatents(repo)
        self.in_norm = RMSNorm(MIMI_DIM, 1e-5)
        self.in_proj = Linear(MIMI_DIM, dim)
        cfg = TransformerConfig(dim, heads, layers, dim * 11 // 4, norm_eps=1e-5, context=context)
        self.transformer = Transformer(cfg)

    def _inputs(self, codes: Tensor) -> Tensor:
        return self.in_proj(self.in_norm(self.latents(codes)))

    def forward(self, codes: Tensor) -> Tensor:
        return self.transformer(self._inputs(codes))

    def init_state(self, batch_size: int, capacity: int, device: torch.device) -> KVCache:
        return self.transformer.init_cache(batch_size, capacity)

    def step(self, frame: Tensor, cache: KVCache) -> Tensor:
        return self.transformer.step(self._inputs(frame[:, None]), cache)[:, 0]


@dataclass
class _Sum:
    total: Tensor  # [B, dim]
    count: int = 0


@register("mimi-mean")
class MimiMean(SpeakerEncoder):
    """The running mean of the user's Mimi latents since the dialogue began."""

    reads, dim = "codes", MIMI_DIM

    def __init__(self, repo: str | None = PERSONAPLEX_REPO):
        super().__init__()
        self.latents = MimiLatents(repo)

    def forward(self, codes: Tensor) -> Tensor:
        count = torch.arange(1, codes.shape[1] + 1, device=codes.device)
        return self.latents(codes).cumsum(1) / count[:, None]

    def init_state(self, batch_size: int, capacity: int, device: torch.device) -> _Sum:
        return _Sum(torch.zeros(batch_size, self.dim, device=device))

    def step(self, frame: Tensor, state: _Sum) -> Tensor:
        state.total += self.latents(frame)
        state.count += 1
        return state.total / state.count


# ----------------------------------------------------------------------------- utterance models
@dataclass
class _Window:
    frames: Tensor  # [B, window, FRAME]: the newest frames, frame n in slot n % window
    held: Tensor  # [B, dim]: the embedding of the latest update
    count: int = 0  # frames seen


class WindowedEncoder(SpeakerEncoder):
    """An utterance-level audio model on a sliding window. After every `stride` frames it embeds
    the last `window` frames (fewer at the start) and holds that embedding until its next update.
    `forward` and `step` embed the same windows, so they agree by construction.

    Subclasses implement `load` (the pretrained model, loaded by `prepare` or when it first runs)
    and `embed`, and may run it at a lower `precision` on the GPU (its weights, and autocast)."""

    reads = "audio"
    precision: ClassVar[torch.dtype] = torch.float32

    def __init__(self, dim: int, stride: int, window: int) -> None:
        super().__init__()
        if min(stride, window) < 1:
            raise ValueError("encoder stride and window must be positive")
        self.dim, self.stride, self.window, self.warmup = dim, stride, window, stride - 1
        self._model: list[nn.Module] = []  # (outside the module tree: never trained, saved or moved)

    def load(self) -> nn.Module:
        """The pretrained model."""
        raise NotImplementedError

    def embed(self, model: nn.Module, wav: Tensor) -> Tensor:
        """`model`'s embeddings `[B, dim]` of the clips `wav[B, S]` (16 kHz)."""
        raise NotImplementedError

    def prepare(self, device: torch.device) -> None:
        if not self._model:
            dtype = self.precision if device.type == "cuda" else torch.float32
            self._model.append(self.load().to(device, dtype).eval().requires_grad_(False))

    def embed_clips(self, wav: Tensor) -> Tensor:
        """Embeddings `[B, dim]` (float32) of whole clips `wav[B, S]` (16 kHz)."""
        self.prepare(wav.device)
        with torch.autocast("cuda", self.precision, enabled=wav.is_cuda and self.precision != torch.float32):
            return self.embed(self._model[0], wav).float()

    def forward(self, audio: Tensor) -> Tensor:
        B, N, _ = audio.shape
        out = audio.new_zeros(B, N, self.dim)
        for end in range(self.stride, N + 1, self.stride):  # an update after frame `end - 1`
            window = audio[:, max(0, end - self.window) : end]
            out[:, end - 1 : end - 1 + self.stride] = self.embed_clips(window.flatten(1))[:, None]
        return out

    def init_state(self, batch_size: int, capacity: int, device: torch.device) -> _Window:
        self.prepare(device)  # now, not in the middle of a conversation
        frames = torch.zeros(batch_size, self.window, FRAME, device=device)
        return _Window(frames, torch.zeros(batch_size, self.dim, device=device))

    def step(self, frame: Tensor, state: _Window) -> Tensor:
        state.frames[:, state.count % self.window] = frame
        state.count += 1
        if state.count % self.stride == 0:
            n = min(state.count, self.window)
            order = torch.arange(state.count - n, state.count, device=frame.device) % self.window
            state.held = self.embed_clips(state.frames[:, order].flatten(1))
        return state.held


@register("wavlm")
class WavLM(WindowedEncoder):
    """WavLM x-vectors (`microsoft/wavlm-base-plus-sv`, unit length) of the last `window` frames."""

    CHECKPOINT, REVISION = "microsoft/wavlm-base-plus-sv", "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e"
    MIN_FRAMES = 5  # its x-vector pooling needs 0.4 s (shorter clips give NaN or fail)
    precision = torch.float16  # 2.3x float32's speed, half its memory; cosine to its embeddings >= 0.9999

    def __init__(self, stride: int = 12, window: int = 125) -> None:
        if min(stride, window) < self.MIN_FRAMES:
            raise ValueError(f"WavLM embeds windows of at least {self.MIN_FRAMES} frames (stride and window)")
        super().__init__(512, stride, window)

    def load(self) -> nn.Module:
        from transformers import WavLMForXVector

        return WavLMForXVector.from_pretrained(self.CHECKPOINT, revision=self.REVISION)

    def embed(self, model: nn.Module, wav: Tensor) -> Tensor:
        return F.normalize(model(input_values=wav).embeddings, dim=-1)  # (its features take raw audio)


@register("ecapa")
class ECAPA(WindowedEncoder):
    """ECAPA-TDNN speaker embeddings (`speechbrain/spkrec-ecapa-voxceleb`; 192-d, unit length) of the
    last `window` frames. Needs the `ecapa` extra (speechbrain, which brings torchaudio):
    `uv sync --extra speaker --extra ecapa`, or `uv run --with speechbrain ...`.

    `load` builds the two parts `embed` needs from the pinned config, the fbank front end and the
    TDNN, and downloads only the TDNN's weights at the pinned revision, instead of using
    SpeechBrain's `from_hparams` (which guesses a device, fetches the files its config lists at
    `main` and links them into the snapshot, and loads a classifier head nothing uses). Its fbank
    keeps its STFT window and filter matrix on the CPU (plain tensors, not buffers), so on the GPU
    each update copies them over: about 0.6 ms per update."""

    CHECKPOINT, REVISION = "speechbrain/spkrec-ecapa-voxceleb", "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
    MIN_FRAMES = 1  # one 80 ms frame (9 fbank frames) covers the TDNN's widest padding

    def __init__(self, stride: int = 12, window: int = 125) -> None:
        if min(stride, window) < self.MIN_FRAMES:
            raise ValueError(f"ECAPA embeds windows of at least {self.MIN_FRAMES} frame (stride and window)")
        super().__init__(192, stride, window)

    def load(self) -> nn.Module:
        from huggingface_hub import hf_hub_download

        tf32 = torch.backends.cuda.matmul.allow_tf32
        from speechbrain.lobes.features import Fbank  # (importing SpeechBrain turns on TF32 globally)
        from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN

        torch.backends.cuda.matmul.allow_tf32 = tf32
        tdnn = ECAPA_TDNN(  # the pinned hyperparams.yaml
            80,
            channels=[1024, 1024, 1024, 1024, 3072],
            kernel_sizes=[5, 3, 3, 3, 1],
            dilations=[1, 2, 3, 4, 1],
            attention_channels=128,
            lin_neurons=192,
        )
        path = hf_hub_download(self.CHECKPOINT, "embedding_model.ckpt", revision=self.REVISION)
        tdnn.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return nn.ModuleDict({"fbank": Fbank(n_mels=80), "tdnn": tdnn})

    def embed(self, model: nn.Module, wav: Tensor) -> Tensor:
        feats = model.fbank(wav)
        feats = feats - feats.mean(1, keepdim=True)  # the config's per-clip mean normalization (no std)
        return F.normalize(model.tdnn(feats).squeeze(1), dim=-1)


@register("redimnet2")
class ReDimNet2(WindowedEncoder):
    """ReDimNet2 speaker embeddings (`PalabraAI/redimnet2`, trained on VoxCeleb2; 192-d, unit length)
    of the last `window` frames. `model` is its size (`b0` to `b6`), `train_type` its training stage
    (`ptn` pretraining, `lm` large-margin fine-tuning). Needs the `redimnet2` extra (torchaudio and
    scipy, which its code imports): `uv sync --extra speaker --extra redimnet2`.

    The repo is not a package: torch.hub loads its code at the pinned commit, and that code loads
    its weights from the repo's v1.0.0 release (a pickle, `weights_only=False`). Both are cached in
    torch.hub's directory, so it loads offline after the first time. It embeds clips of any length
    from one frame on."""

    REPO, COMMIT = "PalabraAI/redimnet2", "c5bbe0b76e37df698c403f8844e41304ceab6307"

    def __init__(self, model: str = "b2", train_type: str = "lm", stride: int = 12, window: int = 125) -> None:
        super().__init__(192, stride, window)
        self.hub = {"model_name": model, "train_type": train_type}

    def load(self) -> nn.Module:
        repo = f"{self.REPO}:{self.COMMIT}"
        return torch.hub.load(repo, "redimnet2", skip_validation=True, trust_repo=True, verbose=False, **self.hub)

    def embed(self, model: nn.Module, wav: Tensor) -> Tensor:
        return F.normalize(model(wav), dim=-1)  # (its mel front end takes raw audio)
