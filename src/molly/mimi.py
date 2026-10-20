"""Mimi neural audio codec (24 kHz <-> 12.5 Hz x 8..32 codebooks of 2048), inference only.

Architecture: causal SEANet conv encoder (hop 960, 25 Hz) -> 8-layer transformer -> learnt
stride-2 conv to 12.5 Hz -> split RVQ (1 semantic + N acoustic codebooks), mirrored for decoding.
Every conv is causal and supports chunked streaming, so `encode` / `decode` work both on whole
files and on frame multiples inside `with mimi.streaming(batch_size):`.

Streaming state is preallocated and updated in place, so one-frame `encode_frame` /
`decode_frame` calls are replayed as CUDA graphs (~10x faster than launching their ~300 small
kernels one by one).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import FRAME_RATE, FRAME_SIZE, SAMPLE_RATE, TransformerConfig
from .modules.transformer import KVCache, Transformer


# ----------------------------------------------------------------------------- streaming convs
class StreamingConv1d(nn.Module):
    """Causal Conv1d. Offline: left pad + right pad to a full last window. Streaming: carries
    the `kernel - stride` input samples the next chunk still needs (chunks must be multiples of
    the stride, e.g. whole 80 ms frames)."""

    def __init__(self, cin, cout, kernel_size, stride=1, dilation=1, groups=1, bias=True, pad_mode="constant"):
        super().__init__()
        self.conv = nn.Conv1d(cin, cout, kernel_size, stride, dilation=dilation, groups=groups, bias=bias)
        self.stride = stride
        self.kernel = (kernel_size - 1) * dilation + 1  # effective kernel size
        self.padding = self.kernel - stride
        self.pad_mode = pad_mode
        self.state: Tensor | None = None  # [B, cin, padding] while streaming
        self.first: Tensor | None = None  # replicate padding needs the first sample of the stream

    def start_streaming(self, batch_size: int) -> None:
        w = self.conv.weight
        self.state = w.new_zeros(batch_size, self.conv.in_channels, self.padding)
        self.first = torch.ones((), dtype=torch.bool, device=w.device)

    def reset_streaming(self) -> None:
        self.state.zero_()
        self.first.fill_(True)

    def forward(self, x: Tensor) -> Tensor:
        if self.state is None:
            length = x.shape[-1]
            n_frames = (length - self.kernel + self.padding) / self.stride + 1
            ideal = (math.ceil(n_frames) - 1) * self.stride + (self.kernel - self.padding)
            return self.conv(F.pad(x, (self.padding, ideal - length), mode=self.pad_mode))
        if self.padding == 0:
            return self.conv(x)
        if self.pad_mode == "replicate":
            self.state.copy_(torch.where(self.first, x[..., :1].expand_as(self.state), self.state))
            self.first.fill_(False)
        x = torch.cat((self.state, x), dim=-1)
        self.state.copy_(x[..., -self.padding :])
        return self.conv(x)


class StreamingConvTranspose1d(nn.Module):
    """Causal ConvTranspose1d; the `kernel - stride` right overlap is carried to the next chunk."""

    def __init__(self, cin, cout, kernel_size, stride=1, groups=1, bias=True):
        super().__init__()
        self.convtr = nn.ConvTranspose1d(cin, cout, kernel_size, stride, groups=groups, bias=bias)
        self.overlap = kernel_size - stride
        self.state: Tensor | None = None  # [B, cout, overlap]: pending overlap, without bias

    def start_streaming(self, batch_size: int) -> None:
        self.state = self.convtr.weight.new_zeros(batch_size, self.convtr.out_channels, self.overlap)

    def reset_streaming(self) -> None:
        self.state.zero_()

    def forward(self, x: Tensor) -> Tensor:
        y = self.convtr(x)
        n = self.overlap
        if self.state is not None and n:
            y = torch.cat((y[..., :n] + self.state, y[..., n:]), dim=-1)
            tail = y[..., -n:]
            self.state.copy_(tail if self.convtr.bias is None else tail - self.convtr.bias[:, None])
        return y[..., : y.shape[-1] - n]


# ------------------------------------------------------------------------------------- SEANet
class ResBlock(nn.Module):
    def __init__(self, dim: int, kernel: int, dilation: int, compress: int = 2):
        super().__init__()
        hidden = dim // compress
        self.block = nn.Sequential(  # indices 1 / 3 match the reference checkpoint keys
            nn.ELU(),
            StreamingConv1d(dim, hidden, kernel, dilation=dilation),
            nn.ELU(),
            StreamingConv1d(hidden, dim, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.block(x)  # stride-1 causal convs keep the length, also when streaming


@dataclass(frozen=True)
class SEANetConfig:
    channels: int = 1
    dimension: int = 512
    n_filters: int = 64
    ratios: tuple[int, ...] = (8, 6, 5, 4)  # decoder order; the encoder uses the reverse
    kernel_size: int = 7
    last_kernel_size: int = 3
    residual_kernel_size: int = 3
    n_residual_layers: int = 1
    dilation_base: int = 2
    compress: int = 2

    @property
    def hop_length(self) -> int:
        return math.prod(self.ratios)


class SEANet(nn.Module):
    """Holds the conv stack as `.model` (the reference checkpoint's key prefix)."""

    def __init__(self, layers: list[nn.Module]):
        super().__init__()
        self.model = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.model(x)


def seanet_encoder(c: SEANetConfig) -> SEANet:
    layers: list[nn.Module] = [StreamingConv1d(c.channels, c.n_filters, c.kernel_size)]
    mult = 1
    for ratio in reversed(c.ratios):
        dim = mult * c.n_filters
        layers += [
            ResBlock(dim, c.residual_kernel_size, c.dilation_base**j, c.compress) for j in range(c.n_residual_layers)
        ]
        layers += [nn.ELU(), StreamingConv1d(dim, 2 * dim, 2 * ratio, stride=ratio)]
        mult *= 2
    layers += [nn.ELU(), StreamingConv1d(mult * c.n_filters, c.dimension, c.last_kernel_size)]
    return SEANet(layers)


def seanet_decoder(c: SEANetConfig) -> SEANet:
    mult = 2 ** len(c.ratios)
    layers: list[nn.Module] = [StreamingConv1d(c.dimension, mult * c.n_filters, c.kernel_size)]
    for ratio in c.ratios:
        dim = mult * c.n_filters
        layers += [nn.ELU(), StreamingConvTranspose1d(dim, dim // 2, 2 * ratio, stride=ratio)]
        layers += [
            ResBlock(dim // 2, c.residual_kernel_size, c.dilation_base**j, c.compress)
            for j in range(c.n_residual_layers)
        ]
        mult //= 2
    layers += [nn.ELU(), StreamingConv1d(c.n_filters, c.channels, c.last_kernel_size)]
    return SEANet(layers)


# ------------------------------------------------------------------------------------ quantizer
class RVQ(nn.Module):
    """Residual VQ with input/output projections; codebooks are fixed (inference only)."""

    def __init__(self, n_q: int, bins: int, dim: int, io_dim: int):
        super().__init__()
        self.input_proj = nn.Linear(io_dim, dim, bias=False)
        self.output_proj = nn.Linear(dim, io_dim, bias=False)
        self.register_buffer("codebooks", torch.zeros(n_q, bins, dim))

    def encode(self, x: Tensor, n_q: int) -> Tensor:
        """`x[B, T, io_dim] -> codes[B, n_q, T]` (nearest centroid, residual, in float32)."""
        residual = self.input_proj(x).float()
        codes = []
        for cb in self.codebooks[:n_q].float():
            # argmin ||r - c||^2 == argmin (||c||^2 - 2 r.c); one GEMM per level.
            idx = (cb.square().sum(-1) - 2 * residual @ cb.T).argmin(-1)
            residual = residual - F.embedding(idx, cb)
            codes.append(idx)
        return torch.stack(codes, dim=1)

    def decode(self, codes: Tensor) -> Tensor:
        """`codes[B, K, T] -> [B, T, io_dim]`."""
        q = sum(F.embedding(codes[:, i], self.codebooks[i]) for i in range(codes.shape[1]))
        return self.output_proj(q)


class SplitRVQ(nn.Module):
    """1 semantic codebook + `n_q - 1` acoustic codebooks, quantizing the same input independently."""

    def __init__(self, n_q: int = 32, bins: int = 2048, dim: int = 256, io_dim: int = 512):
        super().__init__()
        self.first = RVQ(1, bins, dim, io_dim)
        self.rest = RVQ(n_q - 1, bins, dim, io_dim)

    def encode(self, x: Tensor, n_q: int) -> Tensor:
        codes = self.first.encode(x, 1)
        return torch.cat((codes, self.rest.encode(x, n_q - 1)), dim=1) if n_q > 1 else codes

    def decode(self, codes: Tensor) -> Tensor:
        out = self.first.decode(codes[:, :1])
        return out + self.rest.decode(codes[:, 1:]) if codes.shape[1] > 1 else out


# ----------------------------------------------------------------------------------------- Mimi
def _mimi_transformer() -> TransformerConfig:
    return TransformerConfig(
        dim=512,
        num_heads=8,
        num_layers=8,
        ffn_hidden=2048,
        ffn="gelu",
        norm="layer_norm",
        norm_eps=1e-5,
        layer_scale=0.01,
        context=250,
    )


class Mimi(nn.Module):
    sample_rate = SAMPLE_RATE
    frame_rate = FRAME_RATE
    frame_size = FRAME_SIZE

    def __init__(self, seanet: SEANetConfig = SEANetConfig(), num_codebooks: int = 8):
        super().__init__()
        dim = seanet.dimension
        self.encoder = seanet_encoder(seanet)
        self.encoder_transformer = Transformer(_mimi_transformer())
        self.downsample = StreamingConv1d(dim, dim, 4, stride=2, bias=False, pad_mode="replicate")
        self.quantizer = SplitRVQ(n_q=num_codebooks, io_dim=dim)  # only the codebooks in use
        self.upsample = StreamingConvTranspose1d(dim, dim, 4, stride=2, groups=dim, bias=False)
        self.decoder_transformer = Transformer(_mimi_transformer())
        self.decoder = seanet_decoder(seanet)
        self.num_codebooks = num_codebooks
        self._caches: tuple[KVCache, KVCache] | None = None
        self._graphs: dict[str, _Graphed] = {}

    @property
    def device(self) -> torch.device:
        return self.downsample.conv.weight.device

    # -- offline + chunked streaming ----------------------------------------------------------
    def encode(self, wav: Tensor, num_codebooks: int | None = None) -> Tensor:
        """`wav[B, 1, N]` (24 kHz) -> `codes[B, K, ceil(N / 1920)]`."""
        emb = self.encoder(wav).transpose(1, 2)
        emb = self._run_transformer(self.encoder_transformer, emb, 0)
        emb = self.downsample(emb.transpose(1, 2)).transpose(1, 2)
        return self.quantizer.encode(emb, num_codebooks or self.num_codebooks)

    def decode(self, codes: Tensor) -> Tensor:
        """`codes[B, K, T]` -> `wav[B, 1, T * 1920]`."""
        emb = self.upsample(self.quantizer.decode(codes).transpose(1, 2)).transpose(1, 2)
        emb = self._run_transformer(self.decoder_transformer, emb, 1)
        return self.decoder(emb.transpose(1, 2))

    def _run_transformer(self, tr: Transformer, x: Tensor, which: int) -> Tensor:
        if self._caches is None:
            return tr(x)
        return tr.step(x, self._caches[which]) if x.shape[1] else x

    @torch.no_grad()
    def encode_chunked(self, wav: Tensor, chunk_frames: int = 250) -> Tensor:
        """Encode a long `wav[B, 1, N]` in streaming chunks (bounded memory); same frames as
        `encode` except that the tail is zero-padded to a whole frame."""
        n = -(-wav.shape[-1] // FRAME_SIZE)
        wav = F.pad(wav, (0, n * FRAME_SIZE - wav.shape[-1]))
        step = chunk_frames * FRAME_SIZE
        with self.streaming(wav.shape[0], cuda_graph=False):
            return torch.cat([self.encode(wav[..., i : i + step]) for i in range(0, wav.shape[-1], step)], dim=-1)

    # -- frame-by-frame streaming -------------------------------------------------------------
    @contextmanager
    def streaming(self, batch_size: int = 1, cuda_graph: bool | None = None) -> Iterator[Mimi]:
        """Streaming mode: feed multiples of `frame_size` samples to `encode`, frames to
        `decode`, or single frames to `encode_frame` / `decode_frame` (CUDA graphs)."""
        self.start_streaming(batch_size, cuda_graph)
        try:
            yield self
        finally:
            self.stop_streaming()

    def start_streaming(self, batch_size: int = 1, cuda_graph: bool | None = None) -> None:
        self.stop_streaming()
        self._caches = (
            self.encoder_transformer.init_cache(batch_size),
            self.decoder_transformer.init_cache(batch_size),
        )
        for m in self._convs():
            m.start_streaming(batch_size)
        self.reset_streaming()
        if (self.device.type == "cuda") if cuda_graph is None else cuda_graph:
            k = self.num_codebooks
            self._graphs = {
                "encode": _Graphed(
                    self, self._encode_frame, torch.zeros(batch_size, 1, FRAME_SIZE, device=self.device)
                ),
                "decode": _Graphed(
                    self, self._decode_frame, torch.zeros(batch_size, k, dtype=torch.long, device=self.device)
                ),
            }

    def reset_streaming(self) -> None:
        for m in self._convs():
            m.reset_streaming()
        for c in self._caches or ():
            c.reset()

    def stop_streaming(self) -> None:
        for m in self._convs():
            m.state = None
        self._caches = None
        self._graphs = {}

    @torch.no_grad()
    def encode_frame(self, pcm: Tensor) -> Tensor:
        """One 80 ms frame `pcm[B, 1, 1920]` -> `codes[B, K]` (streaming mode)."""
        g = self._graphs.get("encode")
        return g(pcm) if g else self._encode_frame(pcm)

    @torch.no_grad()
    def decode_frame(self, codes: Tensor) -> Tensor:
        """`codes[B, K]` of one frame -> `pcm[B, 1, 1920]` (streaming mode)."""
        g = self._graphs.get("decode")
        return g(codes) if g else self._decode_frame(codes)

    def _encode_frame(self, pcm: Tensor) -> Tensor:
        return self.encode(pcm)[:, :, 0]

    def _decode_frame(self, codes: Tensor) -> Tensor:
        return self.decode(codes[:, :, None])

    def _convs(self) -> Iterator[StreamingConv1d | StreamingConvTranspose1d]:
        return (m for m in self.modules() if isinstance(m, (StreamingConv1d, StreamingConvTranspose1d)))

    def _state_tensors(self) -> list[Tensor]:
        convs = [t for m in self._convs() for t in (m.state, getattr(m, "first", None)) if t is not None]
        return convs + [t for c in self._caches for t in (c.k, c.v, c.pos, c.offset)]


class _Graphed:
    """Replays `fn(static_input)` as a CUDA graph; captured right away from a snapshot of the
    streaming state, which is restored afterwards (warm-up runs advance it)."""

    def __init__(self, mimi: Mimi, fn: Callable[[Tensor], Tensor], example: Tensor) -> None:
        state = [t.clone() for t in mimi._state_tensors()]
        self.input = example.clone()
        with torch.no_grad():
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):
                    fn(self.input)
            torch.cuda.current_stream().wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.output = fn(self.input)
        for dst, src in zip(mimi._state_tensors(), state, strict=True):
            dst.copy_(src)

    def __call__(self, x: Tensor) -> Tensor:
        self.input.copy_(x)
        self.graph.replay()
        return self.output.clone()
