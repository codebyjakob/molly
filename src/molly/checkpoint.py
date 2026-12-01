"""Load, save and export checkpoints: reference Moshi / PersonaPlex files and molly's own.

The reference checkpoints store one tensor per codebook step / per embedding table; molly stacks
them (per-step `Linear`, `MultiEmbedding`) so every per-step op is one batched kernel.
`convert_lm_state_dict` maps reference -> molly, `export_lm_state_dict` maps back so a model
fine-tuned here can be served by the official PersonaPlex / Moshi server.

`load_lm` streams tensors one at a time into a model built on the meta device, optionally
quantizing each linear as it arrives: the dense 7B model never has to fit in (GPU) memory.

Depth steps are reconciled automatically: loading the 8-step Moshiko checkpoint into a 16-step
model copies step `k` to `k + 8` (as the PersonaPlex loader does); loading PersonaPlex into an
8-step model drops the user-stream steps (saves ~0.7B parameters for inference).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tarfile
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path

import torch
from torch import Tensor, nn

from .config import LMConfig, personaplex_7b
from .lm import DuplexLM
from .mimi import Mimi
from .modules.linear import Linear
from .quant import Int4Weight, QuantConfig

PERSONAPLEX_REPO = "nvidia/personaplex-7b-v1"
LM_FILE = "model.safetensors"
MIMI_FILE = "tokenizer-e351c8d8-checkpoint125.safetensors"
TEXT_TOKENIZER_FILE = "tokenizer_spm_32k_3.model"

Thunks = dict[str, Callable[[], Tensor]]  # tensor name -> loader, so tensors stream one by one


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


# ------------------------------------------------------------------------- reference LM layout
def _steps(weights: list[Tensor] | Tensor, n: int) -> Tensor:
    """Stack per-step weights and fit them to `n` steps (step k reuses step k mod n_src)."""
    w = torch.stack(weights) if isinstance(weights, list) else weights
    return w if w.shape[0] == n else w[torch.arange(n, device=w.device) % w.shape[0]]


def reference_lm_tensors(src: Mapping[str, Tensor], cfg: LMConfig) -> Thunks:
    """Lazy reference `LMModel` -> `DuplexLM` mapping (each value reads only what it needs)."""
    S, n_q, Dd = cfg.dep_q, cfg.n_q, cfg.depth.dim
    keys = set(src)
    s_src = sum(1 for k in keys if re.fullmatch(r"linears\.\d+\.weight", k))
    used: set[str] = set()

    def get(key: str) -> Callable[[], Tensor]:
        used.add(key)
        return lambda: src[key]

    def norm(key: str) -> Callable[[], Tensor]:
        g = get(key)
        return lambda: g().flatten()

    def stacked(fmt: str) -> Callable[[], Tensor]:  # one tensor per step -> [S, ...]
        gs = [get(fmt.format(k)) for k in range(s_src)]
        return lambda: _steps([g() for g in gs], S)

    def packed(key: str, rows: int) -> Callable[[], Tensor]:  # steps packed along dim 0
        g = get(key)
        return lambda: _steps(g().view(s_src, rows, Dd), S)

    def cat(*gs: Callable[[], Tensor]) -> Callable[[], Tensor]:
        return lambda: torch.cat([g() for g in gs])

    out: Thunks = {
        "embed.weight": cat(get("text_emb.weight"), *(get(f"emb.{k}.weight") for k in range(n_q))),
        "out_norm.weight": norm("out_norm.alpha"),
        "text_head.weight": get("text_linear.weight"),
        "depth.in_proj.weight": stacked("depformer_in.{}.weight"),
        "depth.heads.weight": stacked("linears.{}.weight"),
        # Depth embedding tables: table 0 = text, table j = audio stream j. A missing stream j
        # reuses stream j mod s_src; stream 8 of a Moshiko checkpoint has no analogue: stream 7.
        "depth.embed.weight": cat(
            get("depformer_text_emb.weight"),
            *(get(f"depformer_emb.{(j % s_src or s_src - 1) - 1}.weight") for j in range(1, S)),
        ),
    }
    for i in range(cfg.temporal.num_layers):
        a = b = f"transformer.layers.{i}."
        out |= {
            b + "attn_norm.weight": norm(a + "norm1.alpha"),
            b + "attn.in_proj.weight": get(a + "self_attn.in_proj_weight"),
            b + "attn.out_proj.weight": get(a + "self_attn.out_proj.weight"),
            b + "ffn_norm.weight": norm(a + "norm2.alpha"),
            b + "ffn.linear_in.weight": get(a + "gating.linear_in.weight"),
            b + "ffn.linear_out.weight": get(a + "gating.linear_out.weight"),
        }
    for i in range(cfg.depth.num_layers):
        a, b = f"depformer.layers.{i}.", f"depth.transformer.layers.{i}."
        out |= {
            b + "attn_norm.weight": norm(a + "norm1.alpha"),
            b + "ffn_norm.weight": norm(a + "norm2.alpha"),
            b + "attn.in_proj.weight": packed(a + "self_attn.in_proj_weight", 3 * Dd),
            b + "attn.out_proj.weight": packed(a + "self_attn.out_proj.weight", Dd),
            b + "ffn.linear_in.weight": stacked(a + "gating.{}.linear_in.weight"),
            b + "ffn.linear_out.weight": stacked(a + "gating.{}.linear_out.weight"),
        }
    unused = sorted(keys - used)
    if s_src > S:  # intentionally dropped depth steps
        unused = [k for k in unused if not re.search(r"(linears|depformer_in|depformer_emb|gating)\.\d+\.", k)]
    if unused:
        raise KeyError(f"checkpoint keys not understood: {unused[:8]}{' ...' if len(unused) > 8 else ''}")
    return out


def convert_lm_state_dict(
    src: Mapping[str, Tensor], cfg: LMConfig, dtype: torch.dtype | None = None
) -> dict[str, Tensor]:
    """Reference `LMModel` state dict -> `DuplexLM` state dict (eager version)."""
    return {k: f() if dtype is None else f().to(dtype) for k, f in reference_lm_tensors(src, cfg).items()}


def export_lm_state_dict(model: DuplexLM) -> dict[str, Tensor]:
    """`DuplexLM` -> reference `LMModel` key layout (for the official PersonaPlex server).
    Merge adapters first (`molly.lora.merge_lora_`); quantized models cannot be exported."""
    if any(isinstance(m, Linear) and (m.quantized or m.lora is not None) for m in model.modules()):
        raise ValueError("export needs a dense model without adapters (merge them first)")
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
    out |= {f"depformer_in.{k}.weight": t for k, t in enumerate(sd["depth.in_proj.weight"])}
    out |= {f"linears.{k}.weight": t for k, t in enumerate(sd["depth.heads.weight"])}
    for i in range(cfg.temporal.num_layers):
        a = b = f"transformer.layers.{i}."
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
            a + "self_attn.in_proj_weight": sd[b + "attn.in_proj.weight"].reshape(-1, Dd),
            a + "self_attn.out_proj.weight": sd[b + "attn.out_proj.weight"].reshape(-1, Dd),
        }
        out |= {a + f"gating.{k}.linear_in.weight": t for k, t in enumerate(sd[b + "ffn.linear_in.weight"])}
        out |= {a + f"gating.{k}.linear_out.weight": t for k, t in enumerate(sd[b + "ffn.linear_out.weight"])}
    return {k: v.contiguous() for k, v in out.items()}


# ---------------------------------------------------------------------------- molly LM layout
_STEP_TENSOR = re.compile(r"depth\.(in_proj|heads|transformer\.layers\.\d+\.(attn|ffn)\.\w+)\.weight(\.\w+)?")


def _molly_tensors(f, saved: LMConfig, cfg: LMConfig) -> Thunks:
    """Tensors of a `save_lm` file; per-step tensors are cut to `cfg.dep_q` steps."""
    if cfg.dep_q > saved.dep_q:
        raise ValueError(f"checkpoint has {saved.dep_q} depth steps, cannot load {cfg.dep_q}")
    rows = sum(([saved.text_card + 1] + [saved.card + 1] * (saved.dep_q - 1))[: cfg.dep_q])

    def get(key: str) -> Callable[[], Tensor]:
        if key == "depth.embed.weight":
            return lambda: f.get_slice(key)[:rows]
        if _STEP_TENSOR.fullmatch(key):
            return lambda: f.get_slice(key)[: cfg.dep_q]
        return lambda: f.get_tensor(key)

    return {k: get(k) for k in f.keys()}  # noqa: SIM118


def save_lm(model: DuplexLM, path: str | Path) -> None:
    """Save `model` (dense or int4) with its config, for `load_lm`. Adapters are not included
    (see `molly.lora.save_lora`)."""
    from safetensors.torch import save_file

    sd = {k: v.contiguous() for k, v in model.state_dict().items() if ".lora." not in f".{k}"}
    save_file(sd, str(path), {"format": "molly", "lm_config": json.dumps(model.cfg.to_dict())})


# ------------------------------------------------------------------------------------- loading
def _safetensors_device(device: torch.device) -> str:
    if device.type == "cuda":
        return f"cuda:{device.index if device.index is not None else torch.cuda.current_device()}"
    return str(device)


def _set_tensor(model: nn.Module, name: str, value: Tensor) -> None:
    module_name, attr = name.rsplit(".", 1)
    module = model.get_submodule(module_name)
    if attr in module._parameters:
        module._parameters[attr] = nn.Parameter(value, requires_grad=value.is_floating_point())
    elif attr in module._buffers:
        module._buffers[attr] = value
    else:
        raise KeyError(f"unexpected tensor {name}")


def _materialize(
    cfg: LMConfig,
    tensors: Thunks,
    device: torch.device,
    dtype: torch.dtype,
    quant: QuantConfig | None,
) -> DuplexLM:
    with torch.device("meta"):
        model = DuplexLM(cfg, dtype=dtype)
    linears = {n: m for n, m in model.named_modules() if isinstance(m, Linear)}
    # Pre-quantized linears in the file: `<name>.weight.{qweight,scales,zeros}`.
    for name in {k.rsplit(".", 2)[0] for k in tensors if k.endswith(".weight.qweight")}:
        layer = linears[name]
        parts = {p: tensors.pop(f"{name}.weight.{p}")().to(device) for p in ("qweight", "scales", "zeros")}
        layer.replace_weight(Int4Weight(**parts, shape=layer.weight.shape))
    for name, load in tensors.items():
        t = load().to(device)
        layer = linears.get(name.removesuffix(".weight")) if name.endswith(".weight") else None
        if layer is not None and quant is not None and quant.wants(name[: -len(".weight")], layer.in_features):
            layer.replace_weight(Int4Weight.from_dense(t, quant.group_size, quant.clip_search))
        else:
            _set_tensor(model, name, t.to(dtype) if t.is_floating_point() else t)
        del t
    model.reset_buffers(device)
    missing = [n for n, t in (*model.named_parameters(), *model.named_buffers()) if t.is_meta]
    if missing:
        raise KeyError(f"checkpoint lacks {missing[:8]}")
    return model.eval()


def load_lm(
    path_or_repo: str | Path = PERSONAPLEX_REPO,
    cfg: LMConfig | None = None,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    quant: QuantConfig | None = None,
    dep_q: int | None = None,
    filename: str = LM_FILE,
) -> DuplexLM:
    """Build a `DuplexLM` from a reference or molly checkpoint (no random init, no double copy).

    `cfg` defaults to the file's own config (molly files) or PersonaPlex-7B (`moshiko_7b()` for
    Moshiko). `dep_q` overrides its depth steps: 8 drops the user-stream steps, which inference
    never runs. `quant=QuantConfig()` quantizes every linear to int4 while loading (~4.5 GB for
    the 7B LM).
    """
    from safetensors import safe_open

    device = torch.device(device)
    path = resolve_file(path_or_repo, filename)
    with safe_open(str(path), framework="pt", device=_safetensors_device(device)) as f:
        meta = f.metadata() or {}
        molly = meta.get("format") == "molly"
        saved = LMConfig.from_dict(json.loads(meta["lm_config"])) if molly else None
        cfg = cfg or saved or personaplex_7b()
        cfg = cfg if dep_q is None else replace(cfg, dep_q=dep_q)
        tensors = _molly_tensors(f, saved, cfg) if molly else reference_lm_tensors(_LazyFile(f), cfg)
        return _materialize(cfg, tensors, device, dtype, quant)


def cache_file(source: Path, name: str, *settings) -> Path:
    """Where `$MOLLY_CACHE` (default `~/.cache/molly`) keeps what was derived from the file
    `source` with `settings`; `name` is a pattern for the file name, e.g. `"lm-int4-{}.safetensors"`.
    The name changes whenever the source file or the settings do."""
    source = source.resolve()
    stat = source.stat()
    key = "|".join(map(str, (source, stat.st_size, stat.st_mtime_ns, *settings)))
    root = Path(os.environ.get("MOLLY_CACHE", "~/.cache/molly")).expanduser()
    return root / name.format(hashlib.sha1(key.encode()).hexdigest()[:16])


def load_lm_int4_cached(
    path_or_repo: str | Path = PERSONAPLEX_REPO,
    device: str | torch.device = "cuda",
    dep_q: int | None = None,
    quant: QuantConfig = QuantConfig(),
    filename: str = LM_FILE,
) -> DuplexLM:
    """`load_lm(..., quant=quant)` through an int4 copy in `$MOLLY_CACHE`: the first call
    quantizes and saves it (~4.5 GB for the 7B LM), later calls load in a couple of seconds
    instead of re-reading and re-quantizing 16.7 GB."""
    from safetensors import safe_open

    src = resolve_file(path_or_repo, filename)
    with safe_open(str(src), framework="pt") as f:
        if any(k.endswith(".weight.qweight") for k in f.keys()):  # noqa: SIM118 - already int4
            return load_lm(src, device=device, dep_q=dep_q)
    cache = cache_file(src, "lm-int4-{}.safetensors", quant, dep_q)
    if cache.exists():
        return load_lm(cache, device=device)
    lm = load_lm(src, device=device, quant=quant, dep_q=dep_q)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache.parent, prefix=cache.stem + ".", suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
    try:
        save_lm(lm, tmp)
        # The temporary file and safetensors' own writes are private (0600): open the cache up as
        # any new file, so a `$MOLLY_CACHE` shared by several users serves all of them.
        umask = os.umask(0)
        os.umask(umask)
        tmp.chmod(0o666 & ~umask)
        tmp.replace(cache)
    finally:
        tmp.unlink(missing_ok=True)
    return lm


def load_inference_lm(
    path_or_repo: str | Path = PERSONAPLEX_REPO,
    device: str | torch.device = "cuda",
    quant: bool | None = None,
    adapter: str | Path | None = None,
    cache: bool = True,
) -> DuplexLM:
    """The LM as inference runs it: the 8 agent depth steps only, int4 weights (cached on disk)
    when `quant` or, by default, when the GPU has less than 24 GB, plus an optional LoRA adapter."""
    device = torch.device(device)
    if quant is None:
        quant = device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory < 24 * 2**30
    if quant and cache:
        lm = load_lm_int4_cached(path_or_repo, device, dep_q=8)
    else:
        lm = load_lm(path_or_repo, device=device, quant=QuantConfig() if quant else None, dep_q=8)
    if adapter:
        from .lora import load_lora

        load_lora(lm, adapter)
        if lm.speaker is not None:  # (its streaming weights, before anything fits itself to free memory)
            lm.speaker.encoder.prepare(lm.device)
    return lm


class _LazyFile(Mapping):
    """Read-on-access mapping view of an open safetensors file."""

    def __init__(self, handle) -> None:
        self._f = handle
        self._keys = list(handle.keys())

    def __getitem__(self, key: str) -> Tensor:
        return self._f.get_tensor(key)

    def __iter__(self):
        return iter(self._keys)

    def __len__(self) -> int:
        return len(self._keys)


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


def convert_mimi_state_dict(src: Mapping[str, Tensor], num_codebooks: int = 32) -> dict[str, Tensor]:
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
    for part, n in (("first", 1), ("rest", num_codebooks - 1)):
        books = []
        for i in range(n):
            prefix = f"quantizer.rvq_{part}.vq.layers.{i}._codebook."
            usage = src[prefix + "cluster_usage"].clamp(min=1e-5)  # EMA centroids = sum / usage
            books.append(src[prefix + "embedding_sum"] / usage[:, None])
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
    src = load_file(str(resolve_file(path_or_repo, filename)))
    model.load_state_dict(convert_mimi_state_dict(src, num_codebooks), strict=True)
    return model.to(device).eval().requires_grad_(False)


# ------------------------------------------------------------------------------ text & voices
def load_text_tokenizer(path_or_repo: str | Path = PERSONAPLEX_REPO, filename: str = TEXT_TOKENIZER_FILE):
    import sentencepiece

    return sentencepiece.SentencePieceProcessor(model_file=str(resolve_file(path_or_repo, filename)))


def personaplex_voices(repo: str = PERSONAPLEX_REPO) -> Path:
    """Download and extract PersonaPlex's voice presets (NATF0..3, NATM0..3, VARF0..4, VARM0..4)."""
    archive = resolve_file(repo, "voices.tgz")
    target = archive.parent / "voices"
    if not target.exists():
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(archive.parent, filter="data")
    return target


def load_voice_embeddings(path: str | Path, cfg: LMConfig | None = None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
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


@torch.no_grad()
def preset_voice_codes(
    lm: DuplexLM, path: str | Path, max_restarts: int = 500, seed: int = 0, cache: bool = True
) -> Tensor:
    """Aligned agent Mimi codes `[8, V]` of a PersonaPlex `voices/*.pt` preset, recovered from its
    embeddings, so the preset can prefix training data (`build_system_prompt` takes codes).

    Each step's embedding is a sum of one row per embedding table: coordinate ascent over the
    tables finds the tokens, and frames stuck in a local optimum restart from a random point
    until every residual is at bf16 rounding level. The last frames come from the token ring.
    The codes are kept in `$MOLLY_CACHE` (`cache`): recovering them takes a float32 copy of the
    embedding tables, 1 GB that a small GPU may not have to spare next to the model.
    """
    kept = cache_file(Path(path), "voices/{}.pt", seed)
    if cache and kept.exists():
        return torch.load(kept, weights_only=True)
    codes = _invert_voice(lm, path, max_restarts, seed)
    if cache:
        kept.parent.mkdir(parents=True, exist_ok=True)
        torch.save(codes, kept)
    return codes


def _invert_voice(lm: DuplexLM, path: str | Path, max_restarts: int, seed: int) -> Tensor:
    emb, input_row, target_row, _ = load_voice_embeddings(path, lm.cfg)
    tables = lm.embed.weight.float().split(list(lm.embed.cards))
    norms = [(t * t).sum(-1) for t in tables]
    x = emb.to(lm.device).float()
    N, K = x.shape[0], len(tables)
    gen = torch.Generator(lm.device).manual_seed(seed)

    def ascend(tok: Tensor) -> tuple[Tensor, Tensor]:
        res = x - sum(t[tok[:, s]] for s, t in enumerate(tables))
        for _ in range(4):
            for s, t in enumerate(tables):
                res += t[tok[:, s]]
                tok[:, s] = (2 * res @ t.T - norms[s]).argmax(-1)
                res -= t[tok[:, s]]
        return tok, res.norm(dim=-1) / x.norm(dim=-1)

    best, err = ascend(torch.zeros(N, K, dtype=torch.long, device=lm.device))
    for _ in range(max_restarts):
        stuck = err > 0.02
        if not stuck.any():
            break
        tok = best.clone()
        kick = stuck[:, None] & (torch.rand(N, K, device=lm.device, generator=gen) < 0.3)
        tok[kick] = torch.randint(0, lm.cfg.card, (int(kick.sum()),), device=lm.device, generator=gen)
        tok, e = ascend(tok)
        better = e < err
        best[better], err[better] = tok[better], e[better]
    if (err > 0.02).any():
        raise RuntimeError(f"{path}: could not invert {int((err > 0.02).sum())} of {N} prompt steps")
    # Step t reads stream s of frame t - 1 - d_s; the ring holds the input and target rows of step N.
    rows = torch.cat((best.cpu(), input_row[None], target_row[None]))  # steps 0 .. N + 1
    delays = torch.tensor(lm.cfg.delays)
    agent = list(lm.cfg.agent_streams)
    frames = torch.arange(N)[:, None] + 1 + delays[agent][None, :]  # [V = N, 8]
    return rows[frames, torch.tensor(agent)[None, :]].T.contiguous()
