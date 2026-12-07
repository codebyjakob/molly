"""Pre-alignment of the voice encoder (`molly voice prealign`): the encoder alone, on single clips,
before it ever conditions the LM. No LM and no audio: the front end's update of every clip copy comes
from `molly voice clips`, so it takes minutes on one GPU.

Every training copy's speaker representation `z` (`VoiceEncoder`, single vector or `M` multi-aspect
speaker tokens) is trained by

    L = InfoNCE(z_global, text) + phys_weight * (L_phys + L_id) + attr_weight * (L_attr + L_tags)

    InfoNCE  symmetric, against frozen sentence embeddings (`text_model`, mean-pooled, unit length) of a
             description of the copy, drawn anew each time it is seen.
    L_phys   masked MSE of a linear read-out of `aspect(z, "acoustic")` against standardized physical
             targets (F0, LUFS, syllable rate, F0 IQR, plus SNR and RT60 when present).
    L_id     1 - cosine of linear read-out(s) of `aspect(z, "identity")` to the speaker's clean
             identity centroid(s) (ReDimNet2 and, when present, ECAPA), centered by train mean.
    L_attr   aspect-routed attribute heads (`TRAITS`, incl. derived noise, reverb, expressiveness, shift).
    L_tags   (when tags exist) multi-label BCE on `aspect(z, "paraling")` for voice-quality tags.

The throwaway read-outs are discarded; `encoder.safetensors` keeps the encoder, heads, tag head, and
standardization, loaded by `molly train --voice-init`.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..speaker.profiles import ATTRIBUTES
from .cache import store_stats
from .clips import TARGETS, describe, load_clips
from .embedding import TRAITS, VoiceConfig, VoiceEncoder, save_voice
from .probe import equal_error_rate

TEXT_MODEL = ("sentence-transformers/all-mpnet-base-v2", "e8c3b32edf5434bc2275fc9bab85f82640a19130")
PHYS_TARGETS = (*TARGETS, "snr_db", "rt60")


@dataclass
class PrealignConfig:
    clips: str  # `molly voice clips` directory
    out: str
    voice: str = ""  # the voice spec: its front end must be the clips', its encoder options are trained
    text_model: str = TEXT_MODEL[0]
    text_revision: str | None = TEXT_MODEL[1]
    templates: int = 4  # fact-template descriptions per copy
    min_class: int = 20  # training copies a trait value needs to be a class of the heads
    steps: int = 3000
    batch_size: int = 256
    lr: float = 1e-3
    warmup: int = 100
    weight_decay: float = 0.01
    phys_weight: float = 0.2
    attr_weight: float = 0.15
    tag_weight: float = 0.25  # weight on multi-label voice-quality tag BCE (when tags exist)
    eval_every: int = 500
    retrieval: int = 1000  # dev copies of the retrieval pool
    log_every: int = 50
    device: str = "cuda"
    seed: int = 0


# ------------------------------------------------------------------------------------------ texts
def copy_texts(rows: list[dict], edges: dict, templates: int, seed: int) -> tuple[list[str], list[list[int]]]:
    """Every distinct description and, per copy, the ids of its own: `templates` fact templates (the
    first is the dev copies' retrieval query), then its captions and LLM description."""
    texts: dict[str, int] = {}
    ids = []
    for k, r in enumerate(rows):
        f = r["facts"]
        own = [describe(f, np.random.default_rng([seed, k, t]), edges) for t in range(templates)]
        own += [*f.get("captions", []), *([r["description"]] if r.get("description") else [])]
        ids.append([texts.setdefault(t, len(texts)) for t in own])
    return list(texts), ids


@torch.no_grad()
def embed_texts(texts: list[str], model: str, revision: str | None, device, cache: Path, batch: int = 256) -> Tensor:
    """Unit sentence embeddings `[N, E]` (float16, on `device`) by `model` (mean pooling over tokens),
    cached in `cache` for the same texts."""
    if cache.exists():
        saved = torch.load(cache, map_location="cpu")
        if saved["model"] == [model, revision] and saved["texts"] == texts:
            return saved["embeddings"].to(device)
    from tqdm import tqdm
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    encoder = AutoModel.from_pretrained(model, revision=revision).to(device).eval()
    out = []
    order = np.argsort([len(t) for t in texts])
    for a in tqdm(range(0, len(texts), batch), desc="texts", unit="batch"):
        tokens = tokenizer([texts[i] for i in order[a : a + batch]], padding=True, truncation=True, max_length=256,
                           return_tensors="pt").to(device)  # fmt: skip
        with torch.autocast("cuda", torch.float16, enabled=torch.device(device).type == "cuda"):
            hidden = encoder(**tokens).last_hidden_state.float()
        mask = tokens["attention_mask"][..., None].float()
        out.append(F.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1).half())
    embeddings = torch.empty(len(texts), out[0].shape[-1], dtype=torch.float16, device=device)
    embeddings[torch.from_numpy(order).to(device)] = torch.cat(out)
    torch.save({"model": [model, revision], "texts": texts, "embeddings": embeddings.cpu()}, cache)
    return embeddings


# ---------------------------------------------------------------------------------------- targets
def derived_traits(row: dict, edges: dict) -> dict[str, str]:
    """Verified traits from `row["facts"]`, including derived environment (`noise`, `reverb`),
    `expressiveness` (from `f0_iqr_st` and `edges["iqr"]`), and `shift`."""
    f = row["facts"]
    out = {t: f[t] for t in TRAITS if isinstance(f.get(t), str)}
    env = f.get("environment")
    if isinstance(env, dict):
        noise = env.get("noise")
        snr = float(noise["snr"]) if isinstance(noise, dict) and noise.get("snr") is not None else 40.0
        out["noise"] = "quiet" if snr >= 22.0 else ("moderate" if snr >= 12.0 else "noisy")
        rt60 = float(env["rt60"]) if env.get("rt60") is not None else 0.0
        out["reverb"] = "dry" if rt60 < 0.25 else ("slight" if rt60 < 0.5 else "echoey")
    iqr = f.get("f0_iqr_st")
    iqr_edges = edges.get("iqr")
    if iqr is not None and iqr_edges and len(iqr_edges) == 2:
        out["expressiveness"] = "monotone" if iqr < iqr_edges[0] else ("lively" if iqr > iqr_edges[1] else "moderate")
    if "shift" not in out:
        out["shift"] = "none"
    return out


def trait_vocab(rows: list[dict], min_class: int, edges: dict | None = None) -> dict[str, list[str]]:
    """Per trait, the values of at least `min_class` training copies (closed attributes in their
    canonical order, the others sorted)."""
    edges = edges or {}
    counts: dict[str, Counter] = {t: Counter() for t in TRAITS}
    for r in rows:
        for t, val in derived_traits(r, edges).items():
            counts[t][val] += 1
    vocab = {}
    fixed_order = {
        **ATTRIBUTES,
        "noise": ("quiet", "moderate", "noisy"),
        "reverb": ("dry", "slight", "echoey"),
        "expressiveness": ("monotone", "moderate", "lively"),
    }
    for trait, n in counts.items():
        keep = [v for v, c in n.items() if c >= min_class]
        order = fixed_order.get(trait)
        vocab[trait] = [v for v in order if v in keep] if order else sorted(keep)
    return {t: v for t, v in vocab.items() if len(v) > 1}


def tag_vocab(rows: list[dict], min_class: int, max_tags: int = 40) -> list[str]:
    """Most frequent normalized voice-quality tags with at least `min_class` training copies."""
    counts = Counter(str(t).strip().lower() for r in rows for t in r["facts"].get("tags", []) if str(t).strip())
    return sorted(t for t, c in counts.most_common(max_tags) if c >= min_class)


def identity_targets(rows: list[dict], store: np.ndarray, branch: slice, train: set[str]) -> dict[str, np.ndarray]:
    """Per speaker: the mean of its clean copies' identity embeddings (`branch` of the store), centered
    by the training speakers' mean and scaled to unit length."""
    from collections import defaultdict

    by_speaker = defaultdict(list)
    for r in rows:
        if r["view"] == 0:
            by_speaker[r["speaker"]].append(r["row"])
    means = {}
    for speaker, idx in by_speaker.items():
        e = np.asarray(store[np.sort(idx)][:, branch], np.float32)
        means[speaker] = (e / np.linalg.norm(e, axis=-1, keepdims=True).clip(1e-8)).mean(0)
    center = np.mean([v for s, v in means.items() if s in train], axis=0)
    return {s: (v - center) / max(np.linalg.norm(v - center), 1e-8) for s, v in means.items()}


@dataclass
class Targets:
    """Every copy's training targets, as tensors on the device (rows: copies)."""

    texts: list[list[int]]
    labels: dict[str, Tensor]
    phys: Tensor  # [N, P] standardized (NaN unknown)
    identities: list[Tensor]  # per identity branch: [N, E_k] (zeros: unknown)
    tags: Tensor | None  # [N, T] float32 multi-hot (None if no tag vocab)
    has_tags: Tensor | None  # [N] bool: copy has annotated tags (clean/tagged corpus)


def _phys_row(r: dict) -> list[float]:
    base = [np.nan if r["targets"].get(k) is None else float(r["targets"][k]) for k in TARGETS]
    env = r["facts"].get("environment")
    if isinstance(env, dict) and r.get("view") != "shift":
        noise = env.get("noise")
        snr = float(noise["snr"]) if isinstance(noise, dict) and noise.get("snr") is not None else 35.0
        rt60 = float(env["rt60"]) if env.get("rt60") is not None else 0.0
        base += [min(snr, 35.0), rt60]
    else:
        base += [np.nan, np.nan]
    return base


def build_targets(
    rows: list[dict],
    store: np.ndarray,
    encoder: VoiceEncoder,
    text_ids: list[list[int]],
    train: np.ndarray,
    device,
    edges: dict | None = None,
) -> tuple[Targets, dict]:
    """Every copy's `Targets`, and the physical targets' training mean and standard deviation."""
    edges = edges or {}
    vocab = encoder.vocab
    row_traits = [derived_traits(r, edges) for r in rows]
    labels = {
        t: torch.tensor([vocab[t].index(tr[t]) if tr.get(t) in vocab[t] else -1 for tr in row_traits])
        for t in vocab
    }
    phys = np.array([_phys_row(r) for r in rows], dtype=np.float64)
    mean = np.nan_to_num(np.nanmean(phys[train], 0), nan=0.0)
    std = np.nan_to_num(np.nanstd(phys[train], 0), nan=1.0) + 1e-6
    identities: list[Tensor] = []
    train_speakers = {rows[i]["speaker"] for i in train}
    for name, width in encoder.layout.identity:
        centroids = identity_targets(rows, store, encoder.layout.branches[name], train_speakers)
        arr = np.stack([centroids.get(r["speaker"], np.zeros(width, np.float32)) for r in rows])
        identities.append(torch.tensor(arr, dtype=torch.float32, device=device))

    tags_t = has_tags_t = None
    if encoder.tags:
        idx_map = {t: j for j, t in enumerate(encoder.tags)}
        mat = np.zeros((len(rows), len(encoder.tags)), np.float32)
        has = np.zeros(len(rows), bool)
        for i, r in enumerate(rows):
            rtags = [str(t).strip().lower() for t in r["facts"].get("tags", [])]
            hits = [idx_map[t] for t in rtags if t in idx_map]
            if hits:
                mat[i, hits] = 1.0
                has[i] = True
        tags_t = torch.tensor(mat, dtype=torch.float32, device=device)
        has_tags_t = torch.tensor(has, dtype=torch.bool, device=device)

    targets = Targets(
        text_ids,
        {t: v.to(device) for t, v in labels.items()},
        torch.tensor((phys - mean) / std, dtype=torch.float32, device=device),
        identities,
        tags_t,
        has_tags_t,
    )
    return targets, {"phys_names": list(PHYS_TARGETS), "phys_mean": mean.tolist(), "phys_std": std.tolist()}


# ---------------------------------------------------------------------------------------- training
class Readouts(nn.Module):
    """The throwaway parts: z into text space (and the temperature), physics and identity read-outs."""

    def __init__(self, dim: int, text_dim: int, identity_dims: list[int], phys_dim: int = len(PHYS_TARGETS)) -> None:
        super().__init__()
        self.text = nn.Linear(dim, text_dim, bias=False)
        self.log_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        self.phys = nn.Linear(dim, phys_dim)
        self.identities = nn.ModuleList(nn.Linear(dim, d, bias=False) for d in identity_dims)

    def logits(self, z: Tensor, texts: Tensor) -> Tensor:
        return self.log_scale.clamp(max=math.log(100)).exp() * F.normalize(self.text(z), dim=-1) @ texts.T


def contrastive_loss(logits: Tensor, which: Tensor) -> Tensor:
    voice_to_text = F.cross_entropy(logits, which)
    positives = F.one_hot(which, logits.shape[1]).T.float()
    text_to_voice = -(positives / positives.sum(1, keepdim=True) * logits.T.log_softmax(-1)).sum(1).mean()
    return (voice_to_text + text_to_voice) / 2


def _features(store: np.ndarray, idx: np.ndarray, device) -> Tensor:
    order = np.argsort(idx)
    x = np.empty((len(idx), store.shape[1]), np.float16)
    x[order] = store[idx[order]]
    return torch.from_numpy(x).to(device, non_blocking=True)


def losses(
    encoder: VoiceEncoder,
    readouts: Readouts,
    x: Tensor,
    idx: np.ndarray,
    targets: Targets,
    text_emb: Tensor,
    rng: np.random.Generator,
) -> dict[str, Tensor]:
    z = encoder(x)
    z_global = encoder.pool(z)
    z_ac = encoder.aspect(z, "acoustic")
    z_id = encoder.aspect(z, "identity")
    drawn = np.array([targets.texts[i][int(rng.integers(len(targets.texts[i])))] for i in idx])
    distinct, which = np.unique(drawn, return_inverse=True)
    device = z.device
    nce = contrastive_loss(
        readouts.logits(z_global, text_emb[torch.from_numpy(distinct).to(device)].float()),
        torch.from_numpy(which).to(device),
    )
    rows = torch.from_numpy(idx).to(device)
    y = targets.phys[rows]
    known = ~y.isnan()
    phys = ((readouts.phys(z_ac) - y.nan_to_num()).square() * known).sum() / known.sum().clamp(min=1)

    id_losses = []
    for head, e_all in zip(readouts.identities, targets.identities, strict=True):
        e = e_all[rows]
        has = e.abs().sum(-1) > 0
        if bool(has.any()):
            cos = F.cosine_similarity(head(z_id), e, dim=-1)
            id_losses.append(((1 - cos) * has).sum() / has.sum().clamp(min=1))
    identity = torch.stack(id_losses).mean() if id_losses else z.new_zeros(())

    attr, accuracy = encoder.attribute_loss(z, {t: v[rows] for t, v in targets.labels.items()})
    tag_loss = z.new_zeros(())
    if targets.tags is not None and (t_logits := encoder.tag_logits(z)) is not None:
        has_t = targets.has_tags[rows]
        if bool(has_t.any()):
            tag_loss = F.binary_cross_entropy_with_logits(t_logits[has_t].float(), targets.tags[rows][has_t])
    return {"nce": nce, "phys": phys, "identity": identity, "attr": attr, "tags": tag_loss, "accuracy": accuracy}


@torch.no_grad()
def evaluate(
    encoder: VoiceEncoder,
    readouts: Readouts,
    store: np.ndarray,
    rows: list[dict],
    dev: np.ndarray,
    targets: Targets,
    text_emb: Tensor,
    majority: dict[str, int],
    retrieval: int,
) -> dict:
    encoder.eval()
    device = text_emb.device
    store_rows = np.array([rows[k]["row"] for k in dev])
    z = torch.cat([encoder(_features(store, store_rows[a : a + 1024], device)) for a in range(0, len(dev), 1024)])
    z_global = encoder.pool(z)
    z_ac = encoder.aspect(z, "acoustic")
    z_id = encoder.aspect(z, "identity")
    at = torch.from_numpy(dev).to(device)
    out = {}
    logits = encoder.logits(z)
    for trait, labels in targets.labels.items():
        y = labels[at]
        if bool((known := y >= 0).any()):
            out[f"accuracy/{trait}"] = (logits[trait][known].argmax(-1) == y[known]).float().mean().item()
            out[f"majority/{trait}"] = (y[known] == majority[trait]).float().mean().item()
    y, pred = targets.phys[at], readouts.phys(z_ac)
    for k, name in enumerate(PHYS_TARGETS):
        known = ~y[:, k].isnan()
        if not bool(known.any()):
            continue
        total = (y[known, k] - y[known, k].mean()).square().sum()
        if bool(total > 0):
            out[f"r2/{name}"] = (1 - (pred[known, k] - y[known, k]).square().sum() / total).item()
    speakers = np.array([rows[k]["speaker"] for k in dev])
    pick = np.random.default_rng(0).permutation(len(dev))[:2000]
    out["identity_eer"] = equal_error_rate(z_id[torch.from_numpy(pick).to(device)].float().cpu(), speakers[pick])
    if targets.tags is not None and (t_logits := encoder.tag_logits(z)) is not None:
        has_t = targets.has_tags[at]
        if bool(has_t.any()):
            p = torch.sigmoid(t_logits[has_t]).cpu().numpy()
            yt = targets.tags[at][has_t].cpu().numpy()
            # Micro-F1 at threshold 0.35
            pred_t = p >= 0.35
            tp = float((pred_t & (yt > 0.5)).sum())
            fp = float((pred_t & (yt <= 0.5)).sum())
            fn = float((~pred_t & (yt > 0.5)).sum())
            out["tags_micro_f1"] = (2 * tp) / max(1.0, 2 * tp + fp + fn)
    pool = np.random.default_rng(1).permutation(len(dev))[:retrieval]
    query = np.array([targets.texts[k][0] for k in dev[pool]])
    sims = F.normalize(readouts.text(z_global[torch.from_numpy(pool).to(device)]), dim=-1) @ text_emb[query].float().T
    ranked = sims.T.argsort(-1, descending=True).cpu().numpy()
    hit = query[ranked] == query[:, None]
    for k in (1, 10):
        out[f"text_to_voice_r@{k}"] = float(hit[:, :k].any(1).mean())
    encoder.train()
    return out


def prealign(cfg: PrealignConfig) -> dict:
    """Train and save the encoder (module docstring); returns the last dev scores."""
    device = torch.device(cfg.device)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, store, info = load_clips(cfg.clips)
    voice = VoiceConfig.parse(cfg.voice)
    if voice.frontend.name != info["frontend"]:
        raise ValueError(f"the clips were embedded by the front end {info['frontend']}, not {voice.frontend.name}")
    train = np.array([k for k, r in enumerate(rows) if r["split"] == "train"])
    dev = np.array([k for k, r in enumerate(rows) if r["split"] == "dev"])
    texts, text_ids = copy_texts(rows, info["edges"], cfg.templates, cfg.seed)
    print(f"{len(train)} training / {len(dev)} dev copies, {len(texts)} distinct descriptions")
    text_emb = embed_texts(texts, cfg.text_model, cfg.text_revision, device, out / "texts.pt")

    torch.manual_seed(cfg.seed)
    train_rows = [rows[k] for k in train]
    vocab = trait_vocab(train_rows, cfg.min_class, info["edges"])
    tags = tag_vocab(train_rows, cfg.min_class)
    encoder = VoiceEncoder(voice, vocab, device, tags=tags)
    encoder.standardize_(*(t.to(device) for t in store_stats(store, np.array([rows[k]["row"] for k in train]))))
    targets, phys_stats = build_targets(rows, store, encoder, text_ids, train, device, info["edges"])
    identity_dims = [e.shape[-1] for e in targets.identities]
    readouts = Readouts(voice.dim, text_emb.shape[-1], identity_dims, phys_dim=len(PHYS_TARGETS)).to(device)
    params = [*encoder.parameters(), *readouts.parameters()]
    groups = [
        {"params": [p for p in params if p.dim() >= 2], "weight_decay": cfg.weight_decay},
        {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=cfg.lr)
    warm = lambda s: min(1.0, (s + 1) / cfg.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / cfg.steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warm)
    store_rows = np.array([r["row"] for r in rows])
    at = torch.from_numpy(train).to(device)
    majority = {t: int(torch.bincount(v[at][v[at] >= 0]).argmax()) for t, v in targets.labels.items()}
    rng = np.random.default_rng(cfg.seed)
    history, sums, tic = [], {}, time.perf_counter()
    encoder.train()
    for step in range(cfg.steps):
        idx = rng.choice(train, cfg.batch_size, replace=len(train) < cfg.batch_size)
        x = _features(store, store_rows[idx], device)
        parts = losses(encoder, readouts, x, idx, targets, text_emb, rng)
        loss = (
            parts["nce"]
            + cfg.phys_weight * (parts["phys"] + parts["identity"])
            + cfg.attr_weight * parts["attr"]
            + cfg.tag_weight * parts["tags"]
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        for k, v in parts.items():
            sums[k] = sums.get(k, 0.0) + v.detach()
        if (step + 1) % cfg.log_every == 0:
            m = {k: v.item() / cfg.log_every for k, v in sums.items()}
            print(
                f"step {step + 1:5d} | nce {m['nce']:.3f} phys {m['phys']:.3f} id {m['identity']:.3f} "
                f"attr {m['attr']:.3f} acc {m['accuracy']:.3f} tags {m['tags']:.3f} | "
                f"1/T {readouts.log_scale.exp().item():.1f} | {(time.perf_counter() - tic) / (step + 1):.3f} s/step",
                flush=True,
            )
            sums = {}
        if len(dev) and ((step + 1) % cfg.eval_every == 0 or step + 1 == cfg.steps):
            scores = evaluate(encoder, readouts, store, rows, dev, targets, text_emb, majority, cfg.retrieval)
            history.append({"step": step + 1, **scores})
            print(json.dumps(history[-1]), flush=True)
    save_voice(encoder.eval(), out / "encoder.safetensors")
    report = {"config": asdict(cfg), "vocab": encoder.vocab, "tags": encoder.tags, "physics": phys_stats, "history": history}
    (out / "prealign.json").write_text(json.dumps(report, indent=1))
    return history[-1] if history else {}
