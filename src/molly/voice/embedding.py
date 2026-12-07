"""The voice embedding: speaker representation (`z` or `M` multi-aspect speaker tokens `S`) fused from
the front end's branches, conditioning the temporal transformer (and optionally depth decoder) of a
`DuplexLM` (`lm.voice`).

Encoder (`VoiceEncoder`, pre-aligned alone by `molly.voice.prealign`):

    mlp          (legacy) single-vector fusion: standardize -> 1 softmax SSL layer mix -> unit scaling
                 -> branch dropout -> Linear -> RMSNorm -> SiLU -> Linear -> z in R^dim
    multitoken   multi-aspect speaker encoder: standardize -> 4-band learned SSL layer mixtures
                 (static, dynamic, and explicit dynamic-static delta) + dedicated physics (+ delta)
                 and identity branch projections -> Perceiver cross-attention + self-attention token
                 mixer -> M structured speaker tokens S in R^{M x dim} (acoustics/physics, identity/
                 demographics, paralinguistics/emotion/room, dynamic shift/global context)
    heads        attribute classifiers (`TRAITS`, aspect-routed for multitoken) and optional multi-label
                 voice-quality tag head, for pre-alignment and LM proxy supervision

Injection (`VoiceEmbedding`; `inject`):

    kv           zero-initialized gated Prefix-KV directly inside the temporal transformer's native
                 self-attention at `kv_layers`, reusing PersonaPlex's own pre-RoPE queries Q and output
                 projection W_O with GQA speaker KV heads, QK-RMSNorm, per-head null logit, and a
                 zero-initialized tanh(alpha) gate
    film         (legacy) zero-initialized context-gated FiLM before `film_layers`
    input        (ablation) projected z added at the temporal transformer's input
    depth        (`depth`, optional) per-step projection of pooled z added to the depth decoder

Every injection is bias-free and starts at zero: z = 0 (no update heard yet; the system prompt) is
exactly the base model, and so is a fresh module.

Timing: dialogue step `t` hears the update made after dialogue frame `t - lag` (`lag = 1 +
max_delay`: the newest frame the LM's input holds completely), until the next update.
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import asdict, dataclass, fields
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..audio import StreamResampler
from ..config import FRAME_SIZE
from ..modules.layers import RMSNorm
from ..modules.linear import Linear
from ..modules.transformer import SpeakerKV
from .frontend import FrontEnd, FrontEndConfig, FrontEndState, parse_options
from .vad import FRAME, RATE

NEVER = 2**31 - 1  # the frame of a padding update (never heard)
# Traits z is supervised on: what a voice & acoustic environment genuinely carry (never height, weight,
# ethnicity, education or nationality).
TRAITS = (
    "gender",
    "age",
    "dialect",
    "native_language",
    "pitch",
    "rate",
    "loudness",
    "style",
    "emotion",
    "noise",
    "reverb",
    "expressiveness",
    "shift",
)
ASPECT_FOR_TRAIT = {
    "pitch": "acoustic",
    "rate": "acoustic",
    "loudness": "acoustic",
    "expressiveness": "acoustic",
    "gender": "identity",
    "age": "identity",
    "dialect": "identity",
    "native_language": "identity",
    "style": "paraling",
    "emotion": "paraling",
    "noise": "paraling",
    "reverb": "paraling",
    "shift": "dynamic",
}
ASPECT_SLICES = {
    "acoustic": slice(0, 2),
    "identity": slice(2, 4),
    "paraling": slice(4, 6),
    "dynamic": slice(6, 8),
}
HEAD_WIDTH, HEAD_DROPOUT, LABEL_SMOOTHING = 256, 0.1, 0.1


# --------------------------------------------------------------------------------------- config
@dataclass(frozen=True)
class VoiceConfig(FrontEndConfig):
    """The front end's options (`FrontEndConfig`, which name its cache) plus the model's."""

    branches: str = "ssl+phys+redimnet2+ecapa"  # "+"-joined: ssl, phys and the front end's identity encoders
    encoder: str = "mlp"  # "mlp" (legacy single vector) or "multitoken" (multi-aspect speaker tokens)
    tokens: int = 1  # number of speaker tokens M (1 for mlp; 8 recommended for multitoken)
    dim: int = 512  # width of z / each speaker token
    hidden: int = 1024  # fusion MLP / token-mixer FFN width
    branch_dropout: float = 0.15
    inject: str = "film"  # "film", "input", or "kv"
    film_layers: str = "16/20/24/28/31"
    film_rank: int = 128
    kv_layers: str = "6/8/10/12/14/16/18/20/22/24/26/28"
    kv_heads: int = 8  # GQA speaker KV heads (must divide temporal num_heads)
    kv_null_bias: float = 0.0  # initial per-head null logit
    kv_logit_scale: float = 0.0  # initial per-head log attention temperature (e.g. 1.386 -> 4x)
    kv_null_key: bool = False  # query-conditioned zero-init null key k_null[H, Dh] for adaptive routing
    depth: bool = True  # pooled z also enters the depth decoder

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.encoder not in ("mlp", "multitoken"):
            raise ValueError(f"encoder must be mlp or multitoken, not {self.encoder!r}")
        if self.tokens < 1:
            raise ValueError(f"tokens must be >= 1, not {self.tokens}")
        if self.encoder == "mlp" and self.tokens != 1:
            raise ValueError("encoder=mlp produces 1 vector; use encoder=multitoken for tokens > 1")
        if self.inject not in ("film", "input", "kv"):
            raise ValueError(f"inject must be film, input or kv, not {self.inject!r}")
        if self.kv_heads < 1:
            raise ValueError(f"kv_heads must be >= 1, not {self.kv_heads}")
        known = ("ssl", "phys", *self.encoders)
        if not self.branch_names or any(b not in known for b in self.branch_names):
            raise ValueError(f"voice branches must be among {'+'.join(known)}, not {self.branches!r}")
        if "ssl" in self.branch_names and self.backbone == "none":
            raise ValueError("the ssl branch needs an SSL backbone")
        if not 0 <= self.branch_dropout < 1:
            raise ValueError("branch dropout must be in [0, 1)")

    @classmethod
    def parse(cls, spec: str) -> VoiceConfig:
        """`key=value,...` over the fields (list values joined by "/" or "+"), e.g.
        `encoder=multitoken,tokens=8,inject=kv,depth=false`."""
        return cls(**parse_options(cls, spec))

    @property
    def frontend(self) -> FrontEndConfig:
        return FrontEndConfig(**{f.name: getattr(self, f.name) for f in fields(FrontEndConfig)})

    @property
    def branch_names(self) -> tuple[str, ...]:
        return tuple(b for b in self.branches.split("+") if b)

    @property
    def film_layer_ids(self) -> tuple[int, ...]:
        return tuple(int(v) for v in self.film_layers.split("/") if v) if self.inject == "film" else ()

    @property
    def kv_layer_ids(self) -> tuple[int, ...]:
        return tuple(int(v) for v in self.kv_layers.split("/") if v) if self.inject == "kv" else ()

    @property
    def encoder_options(self) -> dict[str, Any]:
        """What makes two encoders interchangeable: the front end and the encoder's shape."""
        keep = {f.name for f in fields(FrontEndConfig)} | {"branches", "encoder", "tokens", "dim", "hidden"}
        return {k: v for k, v in asdict(self).items() if k in keep}

    @property
    def spec(self) -> str:
        """The canonical spec (every option; `parse` round-trips it)."""
        return ",".join(f"{k}={str(v).lower() if isinstance(v, bool) else v}" for k, v in asdict(self).items())


# ---------------------------------------------------------------------------------------- input
@dataclass
class VoiceInput:
    """A teacher-forced batch's front-end updates (`molly.data.Batch.voice`)."""

    features: Tensor  # [B, U, F] each row's updates (padding: any values)
    frames: Tensor  # [B, U] long: the dialogue frame after which each was made, ascending (`NEVER`: padding)
    skip: Tensor  # [B] dialogue frames the batch's window leaves out after the prompt

    def to(self, device: torch.device) -> VoiceInput:
        move = lambda t: t.to(device, non_blocking=True)
        return VoiceInput(move(self.features), move(self.frames), move(self.skip))

    @property
    def real(self) -> Tensor:
        return self.frames != NEVER


# -------------------------------------------------------------------------------------- encoder
class _TokenBlock(nn.Module):
    """Lightweight pre-norm multi-head (cross or self) attention + SwiGLU FFN over small token sets."""

    def __init__(self, dim: int, hidden: int, num_heads: int, cross: bool = False, device=None) -> None:
        super().__init__()
        kw = {"device": device, "dtype": torch.float32}
        self.num_heads, self.cross = num_heads, cross
        self.q_norm = RMSNorm(dim, 1e-5, **kw)
        self.kv_norm = RMSNorm(dim, 1e-5, **kw) if cross else None
        self.q_proj = Linear(dim, dim, **kw)
        self.kv_proj = Linear(dim, 2 * dim, **kw)
        self.out_proj = Linear(dim, dim, **kw)
        self.ffn_norm = RMSNorm(dim, 1e-5, **kw)
        self.ffn_in = Linear(dim, 2 * hidden, **kw)
        self.ffn_out = Linear(hidden, dim, **kw)

    def forward(self, x: Tensor, ctx: Tensor | None = None) -> Tensor:
        B, M, D = x.shape
        qn = self.q_norm(x)
        kvn = self.kv_norm(ctx) if self.cross else qn
        q = self.q_proj(qn).view(B, M, self.num_heads, -1).transpose(1, 2)
        k, v = self.kv_proj(kvn).view(B, -1, 2, self.num_heads, D // self.num_heads).permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, M, D)
        x = x + self.out_proj(a)
        g, u = self.ffn_in(self.ffn_norm(x)).chunk(2, dim=-1)
        return x + self.ffn_out(F.silu(g) * u)


def _band_init(num_bands: int, num_layers: int, device=None) -> Tensor:
    """Smooth Gaussian initialization centering each band across `0..num_layers-1`."""
    if num_bands == 1 or num_layers <= 1:
        return torch.zeros(num_bands, num_layers, device=device, dtype=torch.float32)
    layers = torch.arange(num_layers, device=device, dtype=torch.float32)
    centers = torch.linspace(0.0, num_layers - 1.0, num_bands, device=device, dtype=torch.float32)
    sigma = max(1.0, num_layers / (1.8 * num_bands))
    return -0.5 * ((layers[None, :] - centers[:, None]) / sigma).square()


class VoiceEncoder(nn.Module):
    """Update features `[..., F]` -> speaker representation (`[..., dim]` if `tokens == 1`, else
    `[..., tokens, dim]`), plus aspect-routed attribute heads (`vocab`: trait -> class names) and an
    optional multi-label voice-quality tag head (`tags`)."""

    def __init__(
        self,
        cfg: VoiceConfig,
        vocab: dict[str, list[str]] | None = None,
        device=None,
        tags: list[str] | None = None,
    ) -> None:
        super().__init__()
        kw = {"device": device, "dtype": torch.float32}
        self.cfg, self.layout = cfg, cfg.frontend.layout
        self.vocab = {k: list(v) for k, v in (vocab or {}).items() if k in TRAITS and len(v) > 1}
        self.tags = list(tags or [])
        branches = self.layout.branches
        self.register_buffer("mean", torch.zeros(self.layout.size, **kw))
        self.register_buffer("std", torch.ones(self.layout.size, **kw))

        if cfg.encoder == "mlp":
            widths = {b: branches[b].stop - branches[b].start for b in cfg.branch_names}
            if "ssl" in cfg.branch_names:
                self.mix = nn.Parameter(torch.zeros(2, self.layout.layers, **kw))
                widths["ssl"] = 4 * self.layout.dim
            self.inp = Linear(sum(widths.values()) + 1, cfg.hidden, **kw)
            self.norm = RMSNorm(cfg.hidden, 1e-5, **kw)
            self.out = Linear(cfg.hidden, cfg.dim, **kw)
        else:
            # Multi-aspect branch tokenizers -> Perceiver cross-attention -> self-attention mixer.
            D = cfg.dim
            self.n_bands = min(4, max(1, self.layout.layers)) if "ssl" in cfg.branch_names else 0
            if "ssl" in cfg.branch_names:
                init = _band_init(self.n_bands, self.layout.layers, device)
                self.mix_stat = nn.Parameter(init.clone())
                self.mix_dyn = nn.Parameter(init.clone())
                self.mix_delta = nn.Parameter(torch.zeros(self.layout.layers, **kw))
                ssl_w = 2 * self.layout.dim
                self.ssl_stat_proj = Linear(ssl_w, D, **kw)
                self.ssl_dyn_proj = Linear(ssl_w, D, **kw)
                self.ssl_delta_proj = Linear(ssl_w, D, **kw)
                self.ssl_band_emb = nn.Parameter(torch.randn(2 * self.n_bands + 1, D, **kw) * 0.02)
            if "phys" in cfg.branch_names:
                phys_half = (branches["phys"].stop - branches["phys"].start) // 2
                # [phys_stat, phys_dyn, phys_dyn - phys_stat, duration] -> 2 dedicated acoustic tokens
                self.phys_in = Linear(3 * phys_half + 1, max(64, D // 2), **kw)
                self.phys_norm = RMSNorm(max(64, D // 2), 1e-5, **kw)
                self.phys_out = Linear(max(64, D // 2), 2 * D, **kw)
                self.phys_tok_emb = nn.Parameter(torch.randn(2, D, **kw) * 0.02)
            self.id_projs = nn.ModuleDict()
            for name in cfg.branch_names:
                if name not in ("ssl", "phys"):
                    w = branches[name].stop - branches[name].start
                    self.id_projs[name] = Linear(w, D, **kw)
            self.dur_proj = Linear(1, D, **kw)
            self.branch_norm = RMSNorm(D, 1e-5, **kw)
            self.queries = nn.Parameter(torch.randn(cfg.tokens, D, **kw) * 0.02)
            heads = next(h for h in (8, 4, 2, 1) if D % h == 0)
            self.cross_block = _TokenBlock(D, cfg.hidden, heads, cross=True, device=device)
            self.self_block = _TokenBlock(D, cfg.hidden, heads, cross=False, device=device)
            self.final_norm = RMSNorm(D, 1e-5, **kw)

        self.heads = nn.ModuleDict({
            trait: nn.Sequential(nn.Linear(cfg.dim, HEAD_WIDTH, **kw), nn.SiLU(), nn.Dropout(HEAD_DROPOUT),
                                 nn.Linear(HEAD_WIDTH, len(classes), **kw))
            for trait, classes in self.vocab.items()
        })  # fmt: skip
        self.tags_head = (
            nn.Sequential(nn.Linear(cfg.dim, HEAD_WIDTH, **kw), nn.SiLU(), nn.Dropout(HEAD_DROPOUT),
                          nn.Linear(HEAD_WIDTH, len(self.tags), **kw))
            if self.tags
            else None
        )  # fmt: skip

    @torch.no_grad()
    def standardize_(self, mean: Tensor, std: Tensor) -> None:
        self.mean.copy_(mean)
        self.std.copy_(std.clamp(min=1e-4))

    def pool(self, z: Tensor) -> Tensor:
        """Global single-vector summary `[..., dim]` (identity when `tokens == 1`, mean pool otherwise)."""
        return z.mean(-2) if self.cfg.tokens > 1 else z

    def aspect(self, z: Tensor, name: str) -> Tensor:
        """Aspect-specific vector `[..., dim]` for `acoustic`, `identity`, `paraling`, `dynamic` or `global`."""
        if self.cfg.tokens >= 8 and name in ASPECT_SLICES:
            return z[..., ASPECT_SLICES[name], :].mean(-2)
        return self.pool(z)

    def branches(self, features: Tensor) -> dict[str, Tensor]:
        """(Legacy `encoder=mlp`) Each branch of `features[..., F]` standardized, mixed and unit-scaled."""
        x = (features.float() - self.mean) / self.std
        out = {}
        for name in (*self.cfg.branch_names, "duration"):
            v = x[..., self.layout.branches[name]]
            if name == "ssl":
                v = v.unflatten(-1, (2, 2, self.layout.layers, self.layout.dim))
                v = torch.einsum("...wsld,wl->...wsd", v, self.mix.softmax(-1)).flatten(-3)
            out[name] = v if name == "duration" else v / math.sqrt(v.shape[-1])
        return out

    def _forward_multitoken(self, features: Tensor) -> Tensor:
        lead = features.shape[:-1]
        flat = features.reshape(-1, features.shape[-1])
        N = flat.shape[0]
        x = (flat.float() - self.mean) / self.std
        b_slices = self.layout.branches
        dur = x[:, b_slices["duration"]]  # [N, 1]

        # Build per-branch token groups so branch dropout zeroes a whole branch cleanly.
        groups: list[Tensor] = []  # each [N, k_b, D]
        for name in self.cfg.branch_names:
            if name == "ssl":
                ssl = x[:, b_slices["ssl"]].unflatten(-1, (2, 2, self.layout.layers, self.layout.dim))
                # ssl: [N, 2(stat/dyn), 2(mean/std), L, D_ssl]
                s_stat = torch.einsum("nsld,bl->nbsd", ssl[:, 0], self.mix_stat.softmax(-1)).flatten(-2)
                s_dyn = torch.einsum("nsld,bl->nbsd", ssl[:, 1], self.mix_dyn.softmax(-1)).flatten(-2)
                w_d = self.mix_delta.softmax(-1)
                s_delta = torch.einsum("nsld,l->nsd", ssl[:, 1] - ssl[:, 0], w_d).flatten(-2)
                scale = 1.0 / math.sqrt(s_delta.shape[-1])
                t_stat = self.ssl_stat_proj(s_stat * scale)
                t_dyn = self.ssl_dyn_proj(s_dyn * scale)
                t_del = self.ssl_delta_proj(s_delta * scale)[:, None, :]
                toks = torch.cat((t_stat, t_dyn, t_del), dim=1) + self.ssl_band_emb[None]
                groups.append(toks)
            elif name == "phys":
                p = x[:, b_slices["phys"]]
                p_stat, p_dyn = p.chunk(2, dim=-1)
                p_in = torch.cat((p_stat, p_dyn, p_dyn - p_stat, dur), dim=-1) / math.sqrt(3 * p_stat.shape[-1] + 1)
                p_tok = self.phys_out(F.silu(self.phys_norm(self.phys_in(p_in)))).view(N, 2, self.cfg.dim)
                groups.append(p_tok + self.phys_tok_emb[None])
            else:
                v = x[:, b_slices[name]]
                v = v / math.sqrt(v.shape[-1])
                groups.append(self.id_projs[name](v)[:, None, :])

        if self.training and self.cfg.branch_dropout > 0 and len(groups) > 1:
            keep = torch.rand(N, len(groups), device=features.device) >= self.cfg.branch_dropout
            keep |= ~keep.any(-1, keepdim=True)
            groups = [g * keep[:, i, None, None] for i, g in enumerate(groups)]

        dur_tok = self.dur_proj(dur)[:, None, :]
        branch_tokens = self.branch_norm(torch.cat((*groups, dur_tok), dim=1))  # [N, K, D]
        q = self.queries[None].expand(N, -1, -1)
        s = self.cross_block(q, branch_tokens)
        s = self.final_norm(self.self_block(s))  # [N, M, D]
        if self.cfg.tokens == 1:
            return s[:, 0].reshape(*lead, self.cfg.dim)
        return s.reshape(*lead, self.cfg.tokens, self.cfg.dim)

    def forward(self, features: Tensor) -> Tensor:
        if self.cfg.encoder == "multitoken":
            return self._forward_multitoken(features)
        parts = self.branches(features)
        duration = parts.pop("duration")
        values = list(parts.values())
        if self.training and self.cfg.branch_dropout > 0:
            keep = torch.rand(*features.shape[:-1], len(values), device=features.device) >= self.cfg.branch_dropout
            keep |= ~keep.any(-1, keepdim=True)
            values = [v * keep[..., i, None] for i, v in enumerate(values)]
        return self.out(F.silu(self.norm(self.inp(torch.cat((*values, duration), -1)))))

    def logits(self, z: Tensor) -> dict[str, Tensor]:
        return {trait: head(self.aspect(z, ASPECT_FOR_TRAIT.get(trait, "global"))) for trait, head in self.heads.items()}

    def tag_logits(self, z: Tensor) -> Tensor | None:
        return None if self.tags_head is None else self.tags_head(self.aspect(z, "paraling"))

    def relabel(self, vocab: dict[str, list[str]], labels: Tensor) -> dict[str, Tensor]:
        """Class ids `labels[B, A]` of another vocabulary (columns in `vocab`'s order, -1 unknown) as the
        heads' class ids `[B]` per trait they share (-1: unknown, or a class the heads do not have)."""
        out = {}
        for j, (trait, classes) in enumerate(vocab.items()):
            if trait in self.vocab:
                ids = [self.vocab[trait].index(c) if c in self.vocab[trait] else -1 for c in classes]
                out[trait] = torch.tensor([*ids, -1], device=labels.device)[labels[:, j].long()]
        return out

    def attribute_loss(self, z: Tensor, labels: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        """Mean cross-entropy (label smoothing) of the heads on `z[N, ...]` against `labels[trait][N]`
        (-1 unknown), over the traits and rows that have one; and the accuracy (detached)."""
        losses, hits, n = [], z.new_zeros(()), z.new_zeros(())
        for trait, logits in self.logits(z).items():
            y = labels.get(trait)
            if y is None or not bool((known := y >= 0).any()):
                continue
            losses.append(F.cross_entropy(logits[known].float(), y[known], label_smoothing=LABEL_SMOOTHING))
            hits, n = hits + (logits[known].argmax(-1) == y[known]).sum(), n + known.sum()
        if not losses:
            return z.new_zeros(()), z.new_full((), float("nan"))
        return torch.stack(losses).mean(), (hits / n).detach()


# ------------------------------------------------------------------------------------ injection
class GatedFiLM(nn.Module):
    """One layer's context-gated FiLM: `dim` the LM's width, `cond` z's."""

    def __init__(self, dim: int, cond: int, rank: int, device=None) -> None:
        super().__init__()
        kw = {"device": device, "dtype": torch.float32}
        self.down = Linear(cond, rank, **kw)
        self.up = Linear(rank, 2 * dim, **kw)
        nn.init.zeros_(self.up.weight)
        self.gate = nn.Parameter(torch.zeros(dim, **kw))

    def forward(self, h: Tensor, z: Tensor) -> tuple[Tensor, Tensor]:
        n = F.rms_norm(h.float(), (h.shape[-1],), eps=1e-5)
        gate = torch.sigmoid(n @ self.gate)
        gamma, beta = self.up(self.down(z.float())).float().chunk(2, -1)
        return (gate[..., None] * (gamma * n + beta)).to(h.dtype), gate


class GatedSpeakerKV(nn.Module):
    """One temporal layer's zero-initialized GQA Prefix-KV projection from speaker tokens `S[..., M, cond]`.

    Bias-free `k_proj` / `v_proj` + zero-init per-head `gate` (`tanh(gate) = 0` at init) guarantee exact
    base-model equivalence at step 0 and whenever `S = 0` or no user speech has been heard yet.
    """

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        cond: int,
        kv_heads: int,
        null_bias: float = 0.0,
        logit_scale: float = 0.0,
        null_key: bool = False,
        device=None,
    ) -> None:
        super().__init__()
        if num_heads % kv_heads != 0:
            raise ValueError(f"kv_heads ({kv_heads}) must divide temporal num_heads ({num_heads})")
        kw = {"device": device, "dtype": torch.float32}
        self.num_heads, self.kv_heads, self.head_dim = num_heads, kv_heads, head_dim
        self.k_proj = Linear(cond, kv_heads * head_dim, **kw)
        self.v_proj = Linear(cond, kv_heads * head_dim, **kw)
        self.null_bias = nn.Parameter(torch.full((num_heads,), null_bias, **kw))
        self.logit_scale = nn.Parameter(torch.full((num_heads,), logit_scale, **kw))
        self.gate = nn.Parameter(torch.zeros(num_heads, **kw))
        if null_key:
            self.k_null: nn.Parameter | None = nn.Parameter(torch.zeros(num_heads, head_dim, **kw))
        else:
            self.register_parameter("k_null", None)

    def project(self, tokens: Tensor) -> tuple[Tensor, Tensor]:
        """`tokens[B, N, cond]` -> `k_spk, v_spk [B, H_kv, N, Dh]` (float32)."""
        B, N, _ = tokens.shape
        x = tokens.float()
        k = self.k_proj(x).view(B, N, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, N, self.kv_heads, self.head_dim).transpose(1, 2)
        return k, v


class VoiceContext:
    """The voice of one pass: the update each step hears (`index[B, T]`, -1: none), the speaker embedding
    of every update (`z[B, U, dim]` or `[B, U, M, dim]`), and the hooks / KV providers that apply it."""

    def __init__(
        self,
        voice: VoiceEmbedding,
        z: Tensor,
        index: Tensor,
        real: Tensor,
        track: bool = False,
        streaming: bool = False,
    ) -> None:
        self.voice, self.z, self.index, self.real, self.track = voice, z, index, real, track
        self.streaming = streaming
        z_pool = voice.encoder.pool(z)  # [B, U, dim]
        rows = torch.arange(z.shape[0], device=z.device)[:, None]
        self.steps = z_pool[rows, index.clamp(min=0)] * (index >= 0)[..., None]  # [B, T, dim]
        self.z_tokens = z[:, :, None, :] if voice.cfg.tokens == 1 else z  # [B, U, M, dim]
        M = self.z_tokens.shape[2]
        self.slot_idx: Tensor | None = (
            None if streaming else index.clamp(min=0)[..., None] * M + torch.arange(M, device=z.device)
        )
        self.entry: Tensor | None = None  # the input of the first layer that hears the voice
        self.gates: list[Tensor] = []  # per injected layer [B, T]: FiLM gate or SpeakerKV attention mass
        self.deltas: list[Tensor] = []  # per injected layer [B, T]: |update| / |h|

    @property
    def heard(self) -> Tensor:
        return self.index >= 0

    def hook(self, layer: int, h: Tensor) -> Tensor:
        if self.entry is None and layer == self.voice.first_layer and self.voice.inject is None:
            self.entry = h
        film = self.voice.film[str(layer)] if str(layer) in self.voice.film else None  # noqa: SIM401
        if film is None:
            return h
        delta, gate = film(h, self.steps)
        if self.track:
            norm = lambda t: t.detach().float().norm(dim=-1)
            self.gates.append(gate.detach())
            self.deltas.append(norm(delta) / norm(h).clamp(min=1e-6))
        return h + delta

    def kv(self, layer: int) -> SpeakerKV | None:
        mod = self.voice.kv[str(layer)] if str(layer) in self.voice.kv else None  # noqa: SIM401
        if mod is None:
            return None
        B = self.z_tokens.shape[0]
        tokens = self.z_tokens[:, 0] if self.streaming else self.z_tokens.flatten(1, 2)  # [B, M or U*M, dim]
        k_spk, v_spk = mod.project(tokens)
        return (k_spk, v_spk, self.slot_idx, self.heard, mod.null_bias, mod.logit_scale, mod.gate, mod.k_null)

    def record_kv(self, mass: Tensor, rel: Tensor) -> None:
        if self.track:
            self.gates.append(mass)
            self.deltas.append(rel)

    def input(self, x: Tensor) -> Tensor:
        if self.voice.inject is None:
            return x
        self.entry = x
        return x + (self.voice.inject(self.steps) * self.voice.inject_scale).to(x.dtype)

    def depth(self, num_steps: int) -> Tensor | None:
        """The depth decoder's conditioning `[k, B * T, Dd]` of its first `k <= num_steps` steps."""
        proj = self.voice.depth_proj
        if proj is None:
            return None
        z = self.steps.flatten(0, 1)
        return proj(z.expand(min(num_steps, proj.num_steps), *z.shape))

    # -- counterfactuals ----------------------------------------------------------------------
    def replaced(self, z: Tensor) -> VoiceContext:
        """The same timing, other z per update."""
        return VoiceContext(self.voice, z, self.index, self.real)

    def select(self, rows: Tensor) -> VoiceContext:
        """The context of the batch rows `rows[B]` only."""
        return VoiceContext(self.voice, self.z[rows], self.index[rows], self.real[rows])

    def zeroed(self) -> VoiceContext:
        return self.replaced(torch.zeros_like(self.z))

    def swapped(self, order: Tensor) -> VoiceContext:
        """Each row keeps its updates' timing but hears, at its k-th update, row `order[b]`'s k-th (its
        last if it has fewer; nothing if it has none)."""
        counts = self.real.sum(1)[order]
        k = torch.arange(self.z.shape[1], device=self.z.device)[None]
        src = torch.minimum(k, (counts - 1).clamp(min=0)[:, None])
        mask = (counts > 0).view(-1, *(1,) * (self.z.dim() - 1))
        return self.replaced(self.z[order[:, None], src] * mask)

    def dissimilar(self) -> Tensor:
        """`order[B]` for `swapped`: each row's least similar row of the batch (cosine of its updates'
        mean pooled z). Rows without updates pair with themselves."""
        z_flat = self.z.detach().float().flatten(2)  # [B, U, M*dim]
        real = self.real.float()[..., None]
        mean = F.normalize((z_flat * real).sum(1) / real.sum(1).clamp(min=1), dim=-1)
        has = self.real.any(1)
        sim = (mean @ mean.T).masked_fill(~has[None, :], float("inf"))
        sim.fill_diagonal_(float("inf"))
        rows = torch.arange(len(has), device=has.device)
        return torch.where(has & (has.sum() > 1), sim.argmin(1), rows)


@dataclass
class VoiceStream:
    """Streaming state of a `VoiceEmbedding`."""

    frontend: FrontEndState
    resampler: StreamResampler
    latest: Tensor  # [B, *embed_shape] speaker embedding after newest processed frame (zeros: none yet)
    history: deque  # (frame, z) after each processed frame, oldest first
    code0: np.ndarray | None = None
    calls: int = 0


class VoiceEmbedding(nn.Module):
    """The encoder and the injections attached to a `DuplexLM` (module docstring)."""

    def __init__(
        self,
        cfg: VoiceConfig,
        lm_dim: int,
        lm_layers: int,
        depth_dim: int,
        agent_steps: int,
        lag: int,
        vocab: dict[str, list[str]] | None = None,
        device=None,
        lm_heads: int = 32,
        tags: list[str] | None = None,
    ) -> None:
        super().__init__()
        if lag < StreamResampler.delay_frames:
            raise ValueError("the voice embedding's lag must cover the streaming resampler's delay")
        if bad := [layer for layer in (*cfg.film_layer_ids, *cfg.kv_layer_ids) if not 0 <= layer < lm_layers]:
            raise ValueError(f"the LM has layers 0..{lm_layers - 1}, not {bad}")
        kw = {"device": device, "dtype": torch.float32}
        self.cfg, self.lag = cfg, lag
        self.encoder = VoiceEncoder(cfg, vocab, device, tags=tags)
        self.film = nn.ModuleDict(
            {str(layer): GatedFiLM(lm_dim, cfg.dim, cfg.film_rank, device) for layer in cfg.film_layer_ids}
        )
        head_dim = lm_dim // lm_heads
        self.kv = nn.ModuleDict(
            {
                str(layer): GatedSpeakerKV(
                    lm_heads,
                    head_dim,
                    cfg.dim,
                    cfg.kv_heads,
                    cfg.kv_null_bias,
                    cfg.kv_logit_scale,
                    cfg.kv_null_key,
                    device,
                )
                for layer in cfg.kv_layer_ids
            }
        )
        self.inject = self.depth_proj = None
        if cfg.inject == "input":
            self.inject = Linear(cfg.dim, lm_dim, **kw)
            nn.init.zeros_(self.inject.weight)
            self.register_buffer("inject_scale", torch.ones((), **kw))
        if cfg.depth:
            self.depth_proj = Linear(cfg.dim, depth_dim, num_steps=agent_steps, **kw)
            nn.init.zeros_(self.depth_proj.weight)
        self._frontend: list[FrontEnd] = []  # (outside the module tree)

    @property
    def embed_shape(self) -> tuple[int, ...]:
        return (self.cfg.dim,) if self.cfg.tokens == 1 else (self.cfg.tokens, self.cfg.dim)

    @property
    def source(self) -> str:
        """The cache a teacher-forced batch reads (`molly.data.TokenDataset.voice_updates`)."""
        return f"voice/{self.cfg.frontend.name}"

    @property
    def device(self) -> torch.device:
        return self.encoder.mean.device

    @property
    def first_layer(self) -> int:
        """The first temporal layer whose input or attention the voice changes."""
        return min(self.cfg.kv_layer_ids or self.cfg.film_layer_ids, default=0)

    def frontend(self) -> FrontEnd:
        if not self._frontend:
            self._frontend.append(FrontEnd(self.cfg.frontend, self.device))
        return self._frontend[0]

    def prepare(self) -> None:
        """Load the frozen front-end models now (e.g. before GPU memory is planned around them)."""
        self.frontend().prepare()

    # -- teacher forcing ----------------------------------------------------------------------
    def context(self, x: VoiceInput, prompt: Tensor, steps: int, track: bool = False) -> VoiceContext:
        """The context of a teacher-forced pass of `steps` steps over rows whose dialogue starts at
        step `prompt[B]`."""
        t = torch.arange(steps, device=prompt.device)
        heard = x.skip[:, None] + t - prompt[:, None] - self.lag  # [B, T] the dialogue frame step t hears
        index = (x.frames[:, None, :] <= heard[..., None]).sum(-1) - 1
        index = torch.where(t >= prompt[:, None], index, -1)
        return VoiceContext(self, self.encoder(x.features), index, x.real, track)

    def stream_context(self, z: Tensor) -> VoiceContext:
        """The context of one streamed step that hears `z[B, *embed_shape]` (zeros: nothing)."""
        heard = (z.flatten(1) != 0).any(-1)[:, None]  # [B, 1] bool
        index = torch.where(heard, 0, -1)
        return VoiceContext(self, z[:, None], index, heard, streaming=True)

    # -- streaming ----------------------------------------------------------------------------
    def init_state(self, batch_size: int) -> VoiceStream:
        fe = self.frontend()
        fe.prepare()
        resampler = StreamResampler(batch_size, FRAME_SIZE, out_rate=RATE)
        latest = torch.zeros(batch_size, *self.embed_shape, device=self.device)
        return VoiceStream(fe.init_state(batch_size), resampler, latest, deque())

    @torch.no_grad()
    def step(self, codes: Tensor, pcm: np.ndarray | Tensor | None, state: VoiceStream) -> Tensor:
        """Speaker embedding `[B, *embed_shape]` for the LM step that consumes the next user frame."""
        B = codes.shape[0]
        t, state.calls = state.calls, state.calls + 1
        audio = state.resampler(np.zeros((B, FRAME_SIZE), np.float32) if pcm is None else pcm)
        code0 = codes[:, 0].cpu().numpy()
        frame = t - state.resampler.delay_frames
        if frame >= 0:
            updates = self.frontend().step(audio, state.code0, state.frontend)
            if rows := [b for b, u in enumerate(updates) if u is not None]:
                features = torch.from_numpy(np.stack([updates[b].features for b in rows])).to(self.device)
                state.latest = state.latest.clone()
                state.latest[rows] = self.encoder(features)
            state.history.append((frame, state.latest))
        state.code0 = code0
        heard = t - self.lag
        while len(state.history) > 1 and state.history[1][0] <= heard:
            state.history.popleft()
        if not state.history or state.history[0][0] > heard:
            return torch.zeros_like(state.latest)
        return state.history[0][1]

    # -- saving -------------------------------------------------------------------------------
    def metadata(self) -> dict[str, str]:
        return voice_metadata(self.cfg, self.encoder.vocab, self.encoder.tags)


@torch.no_grad()
def clip_embedding(voice: VoiceEmbedding, wav16: np.ndarray, code0: np.ndarray) -> Tensor | None:
    """Speaker embedding `[*embed_shape]` after hearing the 16 kHz clip `wav16`."""
    updates = voice.frontend().run([wav16.reshape(-1, FRAME)], [code0], last_only=True)[0]
    if not updates:
        return None
    return voice.encoder(torch.from_numpy(updates[-1].features).to(voice.device)[None])[0]


def attach_voice_(
    lm: nn.Module, cfg: VoiceConfig, vocab: dict[str, list[str]] | None = None, tags: list[str] | None = None
) -> VoiceEmbedding:
    """Give the `DuplexLM` `lm` a new voice embedding of `cfg` (on its device, eval mode as the LM)."""
    lag = 1 + lm.cfg.max_delay
    voice = VoiceEmbedding(
        cfg,
        lm.cfg.temporal.dim,
        lm.cfg.temporal.num_layers,
        lm.cfg.depth.dim,
        lm.cfg.codebooks_per_speaker,
        lag,
        vocab,
        lm.device,
        lm_heads=lm.cfg.temporal.num_heads,
        tags=tags,
    )
    if voice.inject is not None:
        emb = lm.embed.weight.detach()
        voice.inject_scale.fill_((sum(c.float().square().sum() for c in emb.split(8192)) / emb.numel()).sqrt())
    lm.voice = voice.train(lm.training)
    return voice


# --------------------------------------------------------------------------------------- saving
def voice_metadata(cfg: VoiceConfig, vocab: dict[str, list[str]], tags: list[str] | None = None) -> dict[str, str]:
    meta = {"voice_config": json.dumps(asdict(cfg)), "voice_vocab": json.dumps(vocab)}
    if tags:
        meta["voice_tags"] = json.dumps(tags)
    return meta


def read_voice(path) -> tuple[VoiceConfig, dict[str, list[str]], dict[str, Tensor], list[str]]:
    """The voice embedding saved in `path`: its config, heads vocabulary, tensors and optional tags."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata() or {}
        tensors = {k.removeprefix("voice."): f.get_tensor(k) for k in f.keys() if k.startswith("voice.")}  # noqa: SIM118
    if "voice_config" not in meta:
        raise ValueError(f"{path} holds no voice embedding")
    return (
        VoiceConfig(**json.loads(meta["voice_config"])),
        json.loads(meta.get("voice_vocab", "{}")),
        tensors,
        json.loads(meta.get("voice_tags", "[]")),
    )


def save_voice(module: VoiceEmbedding | VoiceEncoder, path) -> None:
    """A voice embedding, or an encoder alone (pre-alignment), under the `voice.` prefix."""
    from safetensors.torch import save_file

    prefix = "voice." if isinstance(module, VoiceEmbedding) else "voice.encoder."
    encoder = module if isinstance(module, VoiceEncoder) else module.encoder
    tensors = {prefix + k: v.detach().contiguous() for k, v in module.state_dict().items()}
    save_file(tensors, str(path), voice_metadata(module.cfg, encoder.vocab, encoder.tags))


def load_encoder(path, device=None) -> VoiceEncoder:
    """The encoder of a saved voice embedding (e.g. to probe or plot z without the LM)."""
    cfg, vocab, tensors, tags = read_voice(path)
    encoder = VoiceEncoder(cfg, vocab, device, tags=tags)
    encoder.load_state_dict({k.removeprefix("encoder."): v for k, v in tensors.items() if k.startswith("encoder.")})
    return encoder.eval()


def load_voice(lm: nn.Module, path, cfg: VoiceConfig | None = None) -> VoiceEmbedding:
    """Attach the voice embedding saved in `path` to `lm` (a new one of `cfg`, default the saved one)."""
    saved, vocab, tensors, tags = read_voice(path)
    cfg = cfg or saved
    if cfg.encoder_options != saved.encoder_options:
        raise ValueError(f"{path} holds the voice encoder {saved.spec}, which does not fit {cfg.spec}")
    voice = attach_voice_(lm, cfg, vocab, tags=tags)
    missing, unexpected = voice.load_state_dict(tensors, strict=False)
    if unexpected or any(k.startswith("encoder.") for k in missing):
        raise KeyError(f"{path} does not fit the voice embedding: {sorted(unexpected or missing)[:4]}")
    return voice
