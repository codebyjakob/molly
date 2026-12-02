"""What the LM itself knows about the user's voice (`molly speaker lm-probe`): linear probes of
PersonaPlex's temporal hidden states, scored exactly like `molly speaker probe` scores frozen
speaker encoders (train-split speakers fit, dev-split held-out speakers scored).

If the LM's own states already separate the attributes as well as ECAPA / ReDimNet embeddings do,
a speaker embedding adds little that LoRA alone could not read out; if they do not, the embedding
carries information the LM never computes from its Mimi tokens.

Step `t` of the LM reads text frame `t - 1` and acoustic frame `t - 2`, so the state that has
heard dialogue frame `f` is that of step `prompt + f + 2`.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from ..config import FRAME_RATE
from ..data import TokenDataset
from ..lm import delay_codes
from .embed import token_datasets
from .plan import load_plans
from .probe import _scores, heard_frame
from .profiles import load_profiles
from .targets import label_ids, vocabulary


@torch.no_grad()
def lm_probe(
    data: str | Path,
    layers: tuple[int, ...] = (4, 8, 16, 24, 32),
    heard: tuple[float, ...] = (1.0, 3.0, 10.0),
    adapter: str | None = None,
    kinds: tuple[str, ...] = ("voice", "normal", "replay"),
    repo: str = "nvidia/personaplex-7b-v1",
    device: str = "cuda",
    pca: int = 192,  # project the states to this many principal directions (the encoders' width); 0: all
) -> dict:
    from tqdm import tqdm

    from ..checkpoint import load_lm

    build = Path(data)
    profiles = load_profiles(build)
    clips, vocab, plans = {r["clip"]: r for r in profiles}, vocabulary(profiles), load_plans(build)
    lm = load_lm(repo, device=device, dep_q=8)
    if adapter:
        from ..lora import load_lora

        load_lora(lm, adapter)
    if lm.speaker is not None:
        raise ValueError("probe an LM without a speaker embedding (its states would include it)")
    lm.eval()
    captured: dict[int, torch.Tensor] = {}
    hooks = [
        lm.transformer.layers[i - 1].register_forward_hook(lambda _m, _i, out, i=i: captured.__setitem__(i, out))
        for i in layers
    ]
    rows = defaultdict(list)  # (layer, seconds, split) -> [(state, labels, speaker)]
    datasets = [p for p in token_datasets(build) if p.parent.name in ("train", "dev") and p.name in kinds]
    for path in datasets:
        ds = TokenDataset(path)
        for i in tqdm(range(len(ds)), desc=str(path), unit="conv"):
            meta, prompt = ds.meta[i], int(ds.examples[i, 2])
            frames = {s: heard_frame(meta["turns"], round(s * FRAME_RATE)) for s in heard}
            steps = {s: prompt + f + 2 for s, f in frames.items() if f is not None}
            if not steps:
                continue
            codes = ds[i][0][None].to(device)
            T = max(steps.values()) + 1
            codes = codes[:, :, :T]
            delayed = delay_codes(codes, lm.delays, lm.initial)
            inputs = torch.cat((lm.initial.view(1, -1, 1).expand(1, -1, 1), delayed[:, :, :-1]), dim=2)
            lm.transformer(lm.embed.summed(inputs.transpose(1, 2)))
            plan = plans[meta["id"]]
            labels = label_ids(plan, clips, vocab)
            for layer in layers:
                h = captured[layer][0].float()
                for s, t in steps.items():
                    rows[layer, s, path.parent.name].append((h[t].cpu().numpy(), labels, plan["speaker"]))
    for hook in hooks:
        hook.remove()
    if pca:
        for layer in layers:
            for sec in heard:
                train, dev = rows[layer, sec, "train"], rows[layer, sec, "dev"]
                if not train:
                    continue
                x = np.stack([r[0] for r in train])
                mean = x.mean(0)
                basis = np.linalg.svd(x - mean, full_matrices=False)[2][:pca]  # top `pca` directions
                for split, rs in (("train", train), ("dev", dev)):
                    rows[layer, sec, split] = [((r[0] - mean) @ basis.T, *r[1:]) for r in rs]
    name = f"lm{'+' + Path(adapter).parent.name if adapter else ''}"
    return {
        f"{name}:layer={layer}": {f"{s:g}s": _scores(rows[layer, s, "train"], rows[layer, s, "dev"], vocab) for s in heard}
        for layer in layers
    }
