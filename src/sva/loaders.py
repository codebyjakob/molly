"""Load (and export) original Moshi / PersonaPlex checkpoints.

The reference checkpoints store one tensor per codebook step / per embedding table; this code
base stacks them (`MultiLinear`, `MultiEmbedding`) so every per-step op is one batched kernel.
`convert_lm_state_dict` maps reference -> ours, `export_lm_state_dict` maps back so a model
fine-tuned here can be served by the official PersonaPlex / Moshi server.

Depth steps are reconciled automatically: loading the 8-step Moshiko checkpoint into a 16-step
model copies step `k` to `k + 8` (as the PersonaPlex loader does); loading PersonaPlex into an
8-step model drops the user-stream steps (saves ~0.7B parameters for inference).
"""

from __future__ import annotations

import re
import tarfile
from collections.abc import Mapping
from pathlib import Path

import torch
from torch import Tensor

from .config import LMConfig, personaplex_7b
from .lm import DuplexLM
from .mimi import Mimi

PERSONAPLEX_REPO = "nvidia/personaplex-7b-v1"
MOSHIKO_REPO = "kyutai/moshiko-pytorch-bf16"
LM_FILE = "model.safetensors"
MIMI_FILE = "tokenizer-e351c8d8-checkpoint125.safetensors"
TEXT_TOKENIZER_FILE = "tokenizer_spm_32k_3.model"


def resolve_file(path_or_repo: str | Path, filename: str) -> Path:
    """A local file, a file inside a local directory, or a file downloaded from a HF repo.

    PersonaPlex is gated: accept the license on its HF page and set `HF_TOKEN` first.
    """
    p = Path(path_or_repo)
    if p.is_file():
        return p
    if p.is_dir():
        return p / filename
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(str(path_or_repo), filename))


class _LazySafetensors(Mapping):
    """Read-on-access view of an open safetensors file (keeps peak memory at ~1 model)."""

    def __init__(self, handle) -> None:
        self._f = handle
        self._keys = set(handle.keys())

    def __getitem__(self, key: str) -> Tensor:
        return self._f.get_tensor(key)

    def __iter__(self):
        return iter(self._keys)

    def __len__(self) -> int:
        return len(self._keys)


# ------------------------------------------------------------------------------------ LM keys
def _steps(weights: list[Tensor] | Tensor, n: int) -> Tensor:
    """Stack per-step weights and fit them to `n` steps (step k reuses step k mod n_src)."""
    w = torch.stack(weights) if isinstance(weights, list) else weights
    return w if w.shape[0] == n else w[torch.arange(n, device=w.device) % w.shape[0]]


def convert_lm_state_dict(
    src: Mapping[str, Tensor], cfg: LMConfig, dtype: torch.dtype | None = None
) -> dict[str, Tensor]:
    """Reference `LMModel` state dict -> `DuplexLM` state dict."""
    used: set[str] = set()

    def get(key: str) -> Tensor:
        used.add(key)
        t = src[key]
        return t if dtype is None else t.to(dtype)

    S, n_q, Dd = cfg.dep_q, cfg.n_q, cfg.depth.dim
    s_src = sum(1 for k in src if re.fullmatch(r"linears\.\d+\.weight", k))
    out: dict[str, Tensor] = {
        "embed.weight": torch.cat(
            [get("text_emb.weight")] + [get(f"emb.{k}.weight") for k in range(n_q)]
        ),
        "out_norm.weight": get("out_norm.alpha").flatten(),
        "text_head.weight": get("text_linear.weight"),
        "depth.in_proj.weight": _steps(
            [get(f"depformer_in.{k}.weight") for k in range(s_src)], S
        ),
        "depth.heads.weight": _steps(
            [get(f"linears.{k}.weight") for k in range(s_src)], S
        ),
    }
    # Depth embedding tables: table 0 = text, table j = audio stream j. A missing stream j reuses
    # stream j mod s_src; stream 8 of a Moshiko checkpoint has no analogue and reuses stream 7.
    tables = [get("depformer_text_emb.weight")]
    for j in range(1, S):
        src_j = j % s_src or s_src - 1
        tables.append(get(f"depformer_emb.{src_j - 1}.weight"))
    out["depth.embed.weight"] = torch.cat(tables)

    for i in range(cfg.temporal.num_layers):
        a, b = f"transformer.layers.{i}.", f"transformer.layers.{i}."
        out |= {
            b + "attn_norm.weight": get(a + "norm1.alpha").flatten(),
            b + "attn.in_proj.weight": get(a + "self_attn.in_proj_weight"),
            b + "attn.out_proj.weight": get(a + "self_attn.out_proj.weight"),
            b + "ffn_norm.weight": get(a + "norm2.alpha").flatten(),
            b + "ffn.linear_in.weight": get(a + "gating.linear_in.weight"),
            b + "ffn.linear_out.weight": get(a + "gating.linear_out.weight"),
        }
    for i in range(cfg.depth.num_layers):
        a, b = f"depformer.layers.{i}.", f"depth.transformer.layers.{i}."
        out |= {
            b + "attn_norm.weight": get(a + "norm1.alpha").flatten(),
            b + "ffn_norm.weight": get(a + "norm2.alpha").flatten(),
            b + "attn.in_proj.weight": _steps(
                get(a + "self_attn.in_proj_weight").view(s_src, 3 * Dd, Dd), S
            ),
            b + "attn.out_proj.weight": _steps(
                get(a + "self_attn.out_proj.weight").view(s_src, Dd, Dd), S
            ),
            b + "ffn.linear_in.weight": _steps(
                [get(a + f"gating.{k}.linear_in.weight") for k in range(s_src)], S
            ),
            b + "ffn.linear_out.weight": _steps(
                [get(a + f"gating.{k}.linear_out.weight") for k in range(s_src)], S
            ),
        }
    unused = sorted(set(src) - used)
    if s_src > S:  # intentionally dropped depth steps
        unused = [
            k
            for k in unused
            if not re.search(r"(linears|depformer_in|depformer_emb|gating)\.\d+\.", k)
        ]
    if unused:
        raise KeyError(
            f"checkpoint keys not understood: {unused[:8]}{' ...' if len(unused) > 8 else ''}"
        )
    return out


def export_lm_state_dict(model: DuplexLM) -> dict[str, Tensor]:
    """`DuplexLM` -> reference `LMModel` key layout (for the official PersonaPlex server)."""
    cfg, sd = model.cfg, {k: v.detach() for k, v in model.state_dict().items()}
    Dd = cfg.depth.dim
    text, *audio = sd["embed.weight"].split(list(model.embed.cards))
    d_text, *d_audio = sd["depth.embed.weight"].split(list(model.depth.embed.cards))
    out = {
        "text_emb.weight": text,
        "text_linear.weight": sd["text_head.weight"],
        "out_norm.alpha": sd["out_norm.weight"].view(1, 1, -1),
        "depformer_text_emb.weight": d_text,
    }
    out |= {f"emb.{k}.weight": t for k, t in enumerate(audio)}
    out |= {f"depformer_emb.{k}.weight": t for k, t in enumerate(d_audio)}
    out |= {
        f"depformer_in.{k}.weight": t for k, t in enumerate(sd["depth.in_proj.weight"])
    }
    out |= {f"linears.{k}.weight": t for k, t in enumerate(sd["depth.heads.weight"])}
    for i in range(cfg.temporal.num_layers):
        a, b = f"transformer.layers.{i}.", f"transformer.layers.{i}."
        out |= {
            a + "norm1.alpha": sd[b + "attn_norm.weight"].view(1, 1, -1),
            a + "norm2.alpha": sd[b + "ffn_norm.weight"].view(1, 1, -1),
            a + "self_attn.in_proj_weight": sd[b + "attn.in_proj.weight"],
            a + "self_attn.out_proj.weight": sd[b + "attn.out_proj.weight"],
            a + "gating.linear_in.weight": sd[b + "ffn.linear_in.weight"],
            a + "gating.linear_out.weight": sd[b + "ffn.linear_out.weight"],
        }
    for i in range(cfg.depth.num_layers):
        a, b = f"depformer.layers.{i}.", f"depth.transformer.layers.{i}."
        out |= {
            a + "norm1.alpha": sd[b + "attn_norm.weight"].view(1, 1, -1),
            a + "norm2.alpha": sd[b + "ffn_norm.weight"].view(1, 1, -1),
            a + "self_attn.in_proj_weight": sd[b + "attn.in_proj.weight"].reshape(
                -1, Dd
            ),
            a + "self_attn.out_proj.weight": sd[b + "attn.out_proj.weight"].reshape(
                -1, Dd
            ),
        }
        out |= {
            a + f"gating.{k}.linear_in.weight": t
            for k, t in enumerate(sd[b + "ffn.linear_in.weight"])
        }
        out |= {
            a + f"gating.{k}.linear_out.weight": t
            for k, t in enumerate(sd[b + "ffn.linear_out.weight"])
        }
    return {k: v.contiguous() for k, v in out.items()}


def _safetensors_device(device: torch.device) -> str:
    if device.type == "cuda":
        return f"cuda:{device.index if device.index is not None else torch.cuda.current_device()}"
    return str(device)


def load_lm(
    path_or_repo: str | Path = PERSONAPLEX_REPO,
    cfg: LMConfig | None = None,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    filename: str = LM_FILE,
) -> DuplexLM:
    """Build a `DuplexLM` directly from a reference checkpoint (no random init, no double copy).

    `cfg` defaults to PersonaPlex-7B; use `sva.config.moshiko_7b()` for 8-step inference-only
    models, or keep 16 steps to initialise a duplex model from Moshiko.
    """
    from safetensors import safe_open

    cfg = cfg or personaplex_7b()
    device = torch.device(device)
    path = resolve_file(path_or_repo, filename)
    with torch.device("meta"):
        model = DuplexLM(cfg, dtype=dtype)
    with safe_open(str(path), framework="pt", device=_safetensors_device(device)) as f:
        state = convert_lm_state_dict(_LazySafetensors(f), cfg, dtype=dtype)
    model.load_state_dict(state, strict=True, assign=True)
    model.init_non_persistent_buffers()
    return model.eval()


# ---------------------------------------------------------------------------------- Mimi keys
_MIMI_RENAMES = (
    ("_transformer.transformer.", "_transformer."),
    (".norm1.", ".attn_norm."),
    (".norm2.", ".ffn_norm."),
    (".self_attn.in_proj_weight", ".attn.in_proj.weight"),
    (".self_attn.out_proj.", ".attn.out_proj."),
    (".linear1.", ".ffn.linear_in."),
    (".linear2.", ".ffn.linear_out."),
    (".layer_scale_1.", ".attn_scale."),
    (".layer_scale_2.", ".ffn_scale."),
    ("quantizer.rvq_first.", "quantizer.first."),
    ("quantizer.rvq_rest.", "quantizer.rest."),
)


def convert_mimi_state_dict(src: Mapping[str, Tensor]) -> dict[str, Tensor]:
    out: dict[str, Tensor] = {}
    for key, value in src.items():
        if "._codebook." in key:
            continue
        name = re.sub(r"(conv\.)+", "conv.", re.sub(r"(convtr\.)+", "convtr.", key))
        for old, new in _MIMI_RENAMES:
            name = name.replace(old, new)
        if name.endswith(("input_proj.weight", "output_proj.weight")):
            value = value.squeeze(-1)  # 1x1 Conv1d -> Linear
        out[name] = value
    for part in ("first", "rest"):
        books, i = [], 0
        while (
            prefix := f"quantizer.rvq_{part}.vq.layers.{i}._codebook."
        ) + "embedding_sum" in src:
            usage = src[prefix + "cluster_usage"].clamp(
                min=1e-5
            )  # EMA centroids = sum / usage
            books.append(src[prefix + "embedding_sum"] / usage[:, None])
            i += 1
        out[f"quantizer.{part}.codebooks"] = torch.stack(books)
    return out


def load_mimi(
    path_or_repo: str | Path = PERSONAPLEX_REPO,
    device: str | torch.device = "cpu",
    num_codebooks: int = 8,
    filename: str = MIMI_FILE,
) -> Mimi:
    from safetensors.torch import load_file

    model = Mimi(num_codebooks=num_codebooks)
    model.load_state_dict(
        convert_mimi_state_dict(load_file(str(resolve_file(path_or_repo, filename)))),
        strict=True,
    )
    return model.to(device).eval().requires_grad_(False)


# ------------------------------------------------------------------------------ text & voices
def load_text_tokenizer(
    path_or_repo: str | Path = PERSONAPLEX_REPO, filename: str = TEXT_TOKENIZER_FILE
):
    import sentencepiece

    return sentencepiece.SentencePieceProcessor(
        model_file=str(resolve_file(path_or_repo, filename))
    )


def personaplex_voices(repo: str = PERSONAPLEX_REPO) -> Path:
    """Download and extract PersonaPlex's voice presets (NATF0..3, NATM0..3, VARF0..4, VARM0..4)."""
    archive = resolve_file(repo, "voices.tgz")
    target = archive.parent / "voices"
    if not target.exists():
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(archive.parent, filter="data")
    return target


def load_voice_embeddings(
    path: str | Path, cfg: LMConfig | None = None
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Read a PersonaPlex `voices/*.pt` preset for `DuplexGenerator.prefill_embeddings`.

    The file holds the temporal-transformer input embeddings of the voice-prompt steps
    (`[N, 1, 1, D]`) and the reference generator's token ring (`[1, K, R]`) after them.
    Returns `(embeddings[N, D], input_row[K], target_row[K], target_forced[K])`.
    """
    cfg = cfg or personaplex_7b()
    state = torch.load(path, map_location="cpu", weights_only=True)
    emb = state["embeddings"]
    emb = emb.reshape(emb.shape[0], -1, emb.shape[-1])[:, 0]
    ring = state["cache"][0]
    n, r = emb.shape[0], ring.shape[-1]
    # Reference offset after the prompt is n + 1: its next step reads slot n % r as input and
    # slot (n + 1) % r as target, where only the delayed streams were already written.
    forced = torch.tensor(cfg.delays) > 0
    return emb, ring[:, n % r].clone(), ring[:, (n + 1) % r].clone(), forced
