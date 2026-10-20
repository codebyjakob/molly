"""Configurations, stream layout and special token ids for Moshi / PersonaPlex.

Stream layout of the multi-stream token grid `codes[B, K, T]` with `K = 1 + n_q`:

    index 0        agent text (inner monologue)
    index 1 .. 8   agent audio, Mimi codebooks 0..7 (codebook 0 is semantic)
    index 9 .. 16  user audio, Mimi codebooks 0..7

The grid is *aligned*: column `t` holds everything that happens during the 80 ms frame `t`.
The acoustic delays are applied inside the model, never by the caller.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal

SAMPLE_RATE = 24_000
FRAME_RATE = 12.5
FRAME_SIZE = 1920  # audio samples per 80 ms frame

# Text vocabulary specials of `tokenizer_spm_32k_3.model`.
TEXT_EPAD = 0  # end-of-padding: the last padding step right before a word starts
TEXT_BOS = 1
TEXT_EOS = 2
TEXT_PAD = 3
# Grid value meaning "nothing here": embeds to exactly zero and is never a training target.
ZERO_TOKEN = -1

NormType = Literal["rms_f32", "layer_norm"]
FFNType = Literal["swiglu", "gelu"]


@dataclass(frozen=True)
class TransformerConfig:
    dim: int
    num_heads: int
    num_layers: int
    ffn_hidden: int  # hidden width of the FFN (per branch for SwiGLU)
    ffn: FFNType = "swiglu"
    norm: NormType = "rms_f32"
    norm_eps: float = 1e-8
    layer_scale: float | None = None
    rope: bool = True
    max_period: float = 10_000.0
    context: int | None = None  # causal attention window, in positions; None = unbounded

    @property
    def head_dim(self) -> int:
        return self.dim // self.num_heads


def _temporal_default() -> TransformerConfig:
    # Helium-7B backbone: SwiGLU hidden = 2/3 * int(4.125 * 4096) = 11264.
    return TransformerConfig(dim=4096, num_heads=32, num_layers=32, ffn_hidden=11264, context=3000)


def _depth_default() -> TransformerConfig:
    # Depformer: one weight set per codebook step, no positional embedding, hidden 2/3 * 4224.
    return TransformerConfig(dim=1024, num_heads=16, num_layers=6, ffn_hidden=2816, rope=False)


def _personaplex_delays() -> tuple[int, ...]:
    return (0, *([0] + [1] * 7), *([0] + [1] * 7))


@dataclass(frozen=True)
class LMConfig:
    """Multi-stream LM: temporal transformer over frames + depth transformer over codebooks."""

    text_card: int = 32_000
    card: int = 2048  # Mimi codebook size
    n_q: int = 16  # audio codebooks in the input (agent + user)
    dep_q: int = 16  # codebooks predicted by the depth transformer (16 = agent + user)
    delays: tuple[int, ...] = field(default_factory=_personaplex_delays)
    temporal: TransformerConfig = field(default_factory=_temporal_default)
    depth: TransformerConfig = field(default_factory=_depth_default)

    def __post_init__(self) -> None:
        if len(self.delays) != self.num_streams:
            raise ValueError(f"expected {self.num_streams} delays, got {len(self.delays)}")
        if not 1 <= self.dep_q <= self.n_q:
            raise ValueError("dep_q must be in [1, n_q]")
        if self.n_q % 2:
            raise ValueError("n_q must split evenly into agent and user streams")

    @property
    def num_streams(self) -> int:
        return 1 + self.n_q

    @property
    def codebooks_per_speaker(self) -> int:
        return self.n_q // 2

    @property
    def max_delay(self) -> int:
        return max(self.delays)

    @property
    def initial_tokens(self) -> tuple[int, ...]:
        """Per-stream token read before a stream starts (one past each vocabulary)."""
        return (self.text_card, *(self.card,) * self.n_q)

    @property
    def agent_streams(self) -> range:
        return range(1, 1 + self.codebooks_per_speaker)

    @property
    def user_streams(self) -> range:
        return range(1 + self.codebooks_per_speaker, self.num_streams)

    # -- serialization (stored in checkpoints) --------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LMConfig:
        d = dict(d)
        d["delays"] = tuple(d["delays"])
        d["temporal"] = TransformerConfig(**d["temporal"])
        d["depth"] = TransformerConfig(**d["depth"])
        return cls(**d)


def personaplex_7b(dep_q: int = 16) -> LMConfig:
    """nvidia/personaplex-7b-v1 (8,371,408,896 parameters with all 16 depth steps).

    `dep_q=8` keeps only the agent depth steps: identical agent outputs at inference, ~0.7B fewer
    parameters (user codebooks are always given, never sampled).
    """
    return replace(LMConfig(), dep_q=dep_q)


def moshiko_7b() -> LMConfig:
    """kyutai/moshiko-pytorch-bf16 (7,687,729,152 parameters, 8 depth steps: agent audio only).

    To initialise a 16-step duplex model from Moshiko, load it with `personaplex_7b()` instead.
    """
    return replace(LMConfig(), dep_q=8)


def tiny(dep_q: int = 16) -> LMConfig:
    """~100M-parameter duplex model with the PersonaPlex stream layout and vocabularies, for
    training from scratch, ablations and fast end-to-end tests on a single consumer GPU."""
    return LMConfig(
        dep_q=dep_q,
        temporal=TransformerConfig(dim=512, num_heads=8, num_layers=8, ffn_hidden=1408, context=3000),
        depth=TransformerConfig(dim=256, num_heads=4, num_layers=2, ffn_hidden=704, rope=False),
    )


PRESETS = {"personaplex_7b": personaplex_7b, "moshiko_7b": moshiko_7b, "tiny": tiny}
