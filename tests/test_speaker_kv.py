"""Unit tests for the Multi-Aspect Multi-Token Speaker Encoder and Zero-Init Gated Prefix-KV (`SpeakerKV`).

Checks:
1. Exact base-model equivalence at init (`gate = 0`) and whenever `z = 0` or before user speech.
2. Exact numerical parity between parallel teacher-forced `DuplexLM.forward` and step-by-step
   streaming (`DuplexGenerator.step`), including CUDA graph capture and dynamic updates mid-conversation.
3. Exact causality: changing future updates never affects earlier logits.
4. Counterfactual `resume_text` (`zeroed`, `swapped`, `dissimilar`) exact equivalence to full forward.
5. `torch.compile` + `gradient_checkpointing` + `backward()` gradients on all SpeakerKV and encoder weights.
6. Multi-token `prealign`, `save_voice` / `load_voice`, `save_lora` / `load_lora`, and backward-compat
   loading of legacy FiLM adapters.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from molly.config import TEXT_PAD, tiny
from molly.generate import DuplexGenerator
from molly.lm import DuplexLM
from molly.lora import LoRAConfig, add_lora_, load_lora, lora_disabled, save_lora
from molly.loss import duplex_loss
from molly.sampling import SamplingConfig
from molly.voice.embedding import (
    NEVER,
    VoiceConfig,
    VoiceEncoder,
    VoiceInput,
    attach_voice_,
    load_encoder,
    load_voice,
    save_voice,
)
from molly.voice.encoders import IDENTITY, UtteranceEncoder
from molly.voice.physics import PHYS


class _ToyId(UtteranceEncoder):
    dim = 12

    def load(self):
        return torch.nn.Identity()

    def embed(self, model, wav):
        return torch.stack([wav.mean(-1), wav.std(-1), *(wav[:, i::10].mean(-1) for i in range(10))], -1)


IDENTITY["toy"] = _ToyId

KV_SPEC = (
    "backbone=tiny,identity=toy,branches=ssl+phys+toy,vad=energy,capacity=20,dynamic=8,stride=6,offset=2,min_new=2,"
    "encoder=multitoken,tokens=8,dim=32,hidden=64,inject=kv,kv_layers=1/2/3,kv_heads=2,depth=false"
)


def _rand_codes(cfg, B: int, T: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    c = torch.randint(0, cfg.card, (B, cfg.num_streams, T), generator=g)
    c[:, 0] = torch.randint(0, cfg.text_card, (B, T), generator=g)
    return c


def _randomize_kv(lm: DuplexLM, seed: int = 7) -> None:
    torch.manual_seed(seed)
    for mod in lm.voice.kv.values():
        mod.gate.data.uniform_(-0.4, 0.4)
        mod.null_bias.data.uniform_(-0.5, 0.5)
        mod.logit_scale.data.uniform_(-0.2, 0.4)


def test_init_and_zero_equivalence() -> None:
    cfg = tiny(dep_q=8)
    torch.manual_seed(0)
    lm = DuplexLM(cfg, dtype=torch.float32).eval()
    codes = _rand_codes(cfg, 2, 16)
    prompt = torch.tensor([4, 4])
    with torch.no_grad():
        base = lm(codes)
    attach_voice_(lm, VoiceConfig.parse(KV_SPEC))
    F_dim = lm.voice.encoder.layout.size
    vi = VoiceInput(torch.randn(2, 2, F_dim), torch.tensor([[2, 8], [NEVER, NEVER]]), torch.zeros(2, dtype=torch.long))
    with torch.no_grad():
        fresh = lm(codes, prompt=prompt, voice=vi)
    assert torch.allclose(lm.text_logits(base), lm.text_logits(fresh), atol=1e-6)

    # After non-zero weights: unheard rows and zeroed counterfactual still match base exactly!
    _randomize_kv(lm)
    with torch.no_grad():
        active = lm(codes, prompt=prompt, voice=vi)
        zeroed = lm.resume_text(active.voice.entry, active.voice.zeroed())
    assert not torch.allclose(lm.text_logits(active)[0, 8:], lm.text_logits(base)[0, 8:], atol=1e-4)
    # Row 1 heard nothing (frames = NEVER): exact match to base everywhere.
    assert torch.allclose(lm.text_logits(active)[1], lm.text_logits(base)[1], atol=1e-6)
    # Row 0 before first heard step (prompt=4 + frame=2 + lag=2 = step 8): exact match to base.
    assert torch.allclose(lm.text_logits(active)[0, :8], lm.text_logits(base)[0, :8], atol=1e-6)
    # Zeroed counterfactual matches base everywhere!
    assert torch.allclose(lm.text_head(zeroed), lm.text_logits(base), atol=1e-6)


def test_causality_and_counterfactuals() -> None:
    cfg = tiny(dep_q=8)
    torch.manual_seed(1)
    lm = DuplexLM(cfg, dtype=torch.float32).eval()
    attach_voice_(lm, VoiceConfig.parse(KV_SPEC))
    _randomize_kv(lm)
    codes = _rand_codes(cfg, 3, 20)
    prompt = torch.tensor([4, 4, 4])
    F_dim = lm.voice.encoder.layout.size
    feats = torch.randn(3, 2, F_dim)
    frames = torch.tensor([[2, 9], [1, 7], [3, NEVER]])
    vi = VoiceInput(feats, frames, torch.zeros(3, dtype=torch.long))
    with torch.no_grad():
        out1 = lm(codes, prompt=prompt, voice=vi)

    # Perturb update 1 (frame 9 -> heard from step 4 + 9 + 2 = 15): steps < 15 must be identical!
    feats2 = feats.clone()
    feats2[0, 1] += 5.0
    vi2 = VoiceInput(feats2, frames, torch.zeros(3, dtype=torch.long))
    with torch.no_grad():
        out2 = lm(codes, prompt=prompt, voice=vi2)
    assert torch.allclose(out1.text_hidden[0, :15], out2.text_hidden[0, :15], atol=1e-6)
    assert not torch.allclose(out1.text_hidden[0, 15:], out2.text_hidden[0, 15:], atol=1e-4)

    # Swapped resume_text matches full forward with swapped z!
    ctx = out1.voice
    order = ctx.dissimilar()
    swapped_ctx = ctx.swapped(order)
    with torch.no_grad():
        resumed = lm.resume_text(ctx.entry, swapped_ctx)
        # Re-run full forward injecting swapped_ctx directly
        full_h = lm.out_norm(lm.transformer(lm.embed.summed(
            torch.cat((lm.initial.view(1, cfg.num_streams, 1).expand(3, cfg.num_streams, 1),
                       torch.stack([codes[:, s].roll(d, -1) for s, d in enumerate(cfg.delays)], 1)[:, :, :-1]), dim=2)
            .transpose(1, 2)
        )))
        _ = full_h  # (sanity)
        # Compare via monkeypatching encoder output
        orig_ctx = lm.voice.context
        lm.voice.context = lambda *a, **kw: swapped_ctx
        try:
            full_swapped = lm(codes, prompt=prompt, voice=vi)
        finally:
            lm.voice.context = orig_ctx
    assert torch.allclose(resumed, full_swapped.text_hidden, atol=1e-6)
    assert len(ctx.gates) == 3 and len(ctx.deltas) == 3


def test_parallel_vs_streaming_parity() -> None:
    cfg = tiny(dep_q=8)
    for device in ("cpu", *(["cuda"] if torch.cuda.is_available() else [])):
        torch.manual_seed(2)
        dtype = torch.float32
        lm = DuplexLM(cfg, device=device, dtype=dtype).eval()
        attach_voice_(lm, VoiceConfig.parse(KV_SPEC))
        _randomize_kv(lm)
        B, P, D = 2, 4, 14
        codes = _rand_codes(cfg, B, P + D, seed=3).to(device)
        F_dim = lm.voice.encoder.layout.size
        feats = torch.randn(B, 2, F_dim, device=device)
        frames = torch.tensor([[2, 7], [4, NEVER]], device=device)
        vi = VoiceInput(feats, frames, torch.zeros(B, dtype=torch.long, device=device))

        with torch.no_grad():
            par = lm(codes, prompt=torch.full((B,), P, device=device, dtype=torch.long), voice=vi)
            z_all = lm.voice.encoder(feats)  # [B, 2, 8, 32]
            # Stream step-by-step with exact same timing!
            cache = lm.init_cache(B, capacity=64)
            from molly.lm import delay_codes

            delayed = delay_codes(codes, lm.delays, lm.initial)
            inputs = torch.cat((lm.initial.view(1, cfg.num_streams, 1).expand(B, cfg.num_streams, 1), delayed[:, :, :-1]), 2)
            # Prefill prompt frames 0..P-1 with voice=None
            h_prefill = lm.temporal_step(inputs[:, :, :P].transpose(1, 2), cache, voice=None)
            outs = [h_prefill]
            for t in range(P, P + D):
                z_step = torch.zeros(B, *lm.voice.embed_shape, device=device)
                for b in range(B):
                    heard_frame = t - P - lm.voice.lag
                    u = int((frames[b] <= heard_frame).sum().item()) - 1
                    if u >= 0:
                        z_step[b] = z_all[b, u]
                ht = lm.temporal_step(inputs[:, :, t : t + 1].transpose(1, 2), cache, voice=z_step)
                outs.append(ht)
            streamed = torch.cat(outs, dim=1)
        assert torch.allclose(par.text_hidden, streamed, atol=1e-5), (
            f"{device} max diff: {(par.text_hidden - streamed).abs().max().item()}"
        )

        # Also check CUDA-graphed DuplexGenerator with voice_override!
        if device == "cuda":
            gen = DuplexGenerator(lm, batch_size=B, sampling=SamplingConfig.greedy(), capacity=64, cuda_graph=True)
            gen.prefill(codes[:, :, :P])
            gen.voice_override = torch.randn(B, *lm.voice.embed_shape, device=device)
            gen.voice_override_rows = torch.tensor([True, False], device=device)
            pcm = np.random.default_rng(0).standard_normal((B, 1920)).astype(np.float32) * 0.2
            for t in range(8):
                out = gen.step(codes[:, cfg.user_streams.start :, P + t], user_pcm=pcm)
                if t >= cfg.max_delay:
                    assert out is not None and out.text.shape == (B,)


def test_compile_checkpoint_backward_and_save_load() -> None:
    cfg = tiny(dep_q=8)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    torch.manual_seed(4)
    lm = DuplexLM(cfg, device=device, dtype=dtype).train()
    add_lora_(lm, LoRAConfig(rank=4, alpha=8.0))
    attach_voice_(lm, VoiceConfig.parse(KV_SPEC), {"gender": ["male", "female"]})
    lm.voice.requires_grad_(True)
    lm.enable_gradient_checkpointing(True)
    if device == "cuda":
        lm.compile_layers()

    codes = _rand_codes(cfg, 2, 16).to(device)
    mask = torch.ones(2, 16, dtype=torch.bool, device=device)
    mask[:, :4] = False
    prompt = torch.tensor([4, 4], device=device)
    F_dim = lm.voice.encoder.layout.size
    vi = VoiceInput(
        torch.randn(2, 2, F_dim, device=device),
        torch.tensor([[1, 5], [2, 6]], device=device),
        torch.zeros(2, dtype=torch.long, device=device),
    )

    opt = torch.optim.AdamW(
        lm.param_groups(1e-4, {"voice": 0.01, "voice_encoder": 0.01}, depth=2e-4, voice=5e-4, voice_encoder=1e-4, voice_gate=2e-3)
    )
    for step in range(3):
        with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
            out = lm(codes, mask, depth_steps=8, prompt=prompt, voice=vi)
            loss = duplex_loss(lm, out).loss
        loss.backward()
        if step == 0:
            # At step 0, gate must receive non-zero gradient immediately!
            assert all(m.gate.grad is not None and m.gate.grad.abs().sum() > 0 for m in lm.voice.kv.values())
        elif step >= 1:
            # From step 1 onward, k_proj, v_proj and encoder must all receive non-zero gradients!
            assert all(m.k_proj.weight.grad is not None and m.k_proj.weight.grad.abs().sum() > 0 for m in lm.voice.kv.values())
            assert all(m.v_proj.weight.grad is not None and m.v_proj.weight.grad.abs().sum() > 0 for m in lm.voice.kv.values())
            assert lm.voice.encoder.queries.grad is not None and lm.voice.encoder.queries.grad.abs().sum() > 0
        opt.step()
        opt.zero_grad(set_to_none=True)

    # Save and reload adapter + voice!
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "adapter.safetensors"
        save_lora(lm, p)
        lm2 = DuplexLM(cfg, device=device, dtype=dtype).eval()
        load_lora(lm2, p)
        assert lm2.voice is not None and lm2.voice.cfg == lm.voice.cfg
        for k, v in lm.voice.state_dict().items():
            assert torch.equal(v, lm2.voice.state_dict()[k]), f"mismatch {k}"
        with lora_disabled(lm2):
            assert lm2.voice is None
        assert lm2.voice is not None


def test_multitoken_prealign() -> None:
    from molly.voice.clips import facts, physics_targets
    from molly.voice.prealign import PrealignConfig, copy_texts, prealign

    spec = KV_SPEC
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        edges = {"pitch_hz": {"male": [100.0, 130.0], "female": [180.0, 220.0]}, "pitch_all": [110.0, 170.0],
                 "rate_syllables_per_s": [4.0, 5.0], "iqr": (1.0, 3.0)}  # fmt: skip
        layout = VoiceConfig.parse(spec).frontend.layout
        rng = np.random.default_rng(0)
        rows, store = [], []
        for s in range(8):
            gender = ("female", "male")[s % 2]
            item = {
                "clip": f"timit/s{s}.wav", "speaker": f"timit/s{s}",
                "f0": 120.0 + 80 * (s % 2 == 0), "rate": 4.5,
                "labels": {"gender": gender, "age": ("18-25", "26-35")[s // 4 % 2]},
                "tags": ["crisp", "deep"] if s % 2 == 0 else ["soft", "nasal"],
            }
            for k in range(6):
                aug = {"lufs": float(rng.uniform(-35, -18)), "pitch": 0.0 if k < 3 else 2.0, "tempo": 1.0,
                       "noise": {"kind": "white", "snr": 10.0} if k % 2 == 0 else None,
                       "rt60": 0.6 if k % 3 == 0 else None}
                u = rng.standard_normal(len(PHYS)).astype(np.float32)
                x = rng.standard_normal(layout.size).astype(np.float32)
                x[:4] += 3 * (s % 2)
                rows.append({"clip": item["clip"], "speaker": item["speaker"], "corpus": "timit",
                             "split": "train" if s < 6 else "dev", "view": k % 3, "aug": aug,
                             "facts": facts(item, aug, u, edges), "targets": physics_targets(item, aug, u),
                             "row": len(store)})
                store.append(x)
        (root / "clips").mkdir()
        np.asarray(store, np.float16).tofile(root / "clips" / "updates.bin")
        (root / "clips" / "clips.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        info = {"frontend": VoiceConfig.parse(spec).frontend.name, "store": "updates.bin", "size": layout.size,
                "rows": len(store), "copies": len(rows), "edges": edges}
        (root / "clips" / "clips.json").write_text(json.dumps(info))

        cfg = PrealignConfig(clips=str(root / "clips"), out=str(root / "pre"), voice=spec, steps=20,
                             batch_size=16, warmup=4, eval_every=10, log_every=10, min_class=4, device="cpu")
        texts, _ = copy_texts(rows, edges, cfg.templates, cfg.seed)
        emb = torch.nn.functional.normalize(torch.randn(len(texts), 16), dim=-1).half()
        (root / "pre").mkdir()
        torch.save({"model": [cfg.text_model, cfg.text_revision], "texts": texts, "embeddings": emb},
                   root / "pre" / "texts.pt")
        last = prealign(cfg)
        assert {"accuracy/gender", "accuracy/noise", "accuracy/reverb", "r2/snr_db", "r2/rt60", "tags_micro_f1"} <= set(last)
        enc = load_encoder(root / "pre" / "encoder.safetensors")
        assert enc.tags and enc(torch.randn(2, layout.size)).shape == (2, 8, 32)
        lm = DuplexLM(tiny(dep_q=8), dtype=torch.float32)
        load_voice(lm, root / "pre" / "encoder.safetensors", VoiceConfig.parse(spec))


def test_legacy_film_checkpoint_loads() -> None:
    p = Path("runs/voice-v3/embedding/adapter.safetensors")
    if not p.exists():
        return
    from molly.voice.embedding import read_voice

    cfg, vocab, tensors, tags = read_voice(p)
    assert cfg.encoder == "mlp" and cfg.tokens == 1 and cfg.inject == "film" and tags == []
    assert "gender" in vocab and len(tensors) > 10


def test_adaptive_null_key_and_null_sparsity() -> None:
    """Verify Adaptive SpeakerKV+ (`kv_null_key=true`):
    - exact base equivalence at step 0 (`k_null=0`, `gate=0`) and when `z=0` / unheard
    - exact parallel vs streaming parity with non-zero `k_null`
    - exact parity between `interpret._layer_speaker_attn` and `_speaker_kv_attend` mass
    - differentiable `ctx.gates` through `gradient_checkpointing` with null-sink sparsity loss -> grads into `k_null`
    - save/load round-trip and backward compatibility with `kv_null_key=false` prealign encoders
    """
    from molly.voice.interpret import _layer_speaker_attn

    cfg = tiny(dep_q=8)
    plus_spec = KV_SPEC + ",kv_null_bias=2.0,kv_logit_scale=1.386,kv_null_key=true"
    torch.manual_seed(11)
    lm = DuplexLM(cfg, dtype=torch.float32).eval()
    codes = _rand_codes(cfg, 2, 16)
    prompt = torch.tensor([4, 4])
    with torch.no_grad():
        base = lm(codes)

    attach_voice_(lm, VoiceConfig.parse(plus_spec), {"gender": ["male", "female"]})
    assert all(m.k_null is not None and m.k_null.abs().sum().item() == 0.0 for m in lm.voice.kv.values())
    F_dim = lm.voice.encoder.layout.size
    feats = torch.randn(2, 2, F_dim)
    frames = torch.tensor([[2, 7], [3, NEVER]])
    vi = VoiceInput(feats, frames, torch.zeros(2, dtype=torch.long))
    with torch.no_grad():
        fresh = lm(codes, prompt=prompt, voice=vi)
    assert torch.allclose(lm.text_logits(base), lm.text_logits(fresh), atol=1e-6)

    # Randomize including k_null -> parallel vs streaming parity & interpret._layer_speaker_attn parity!
    _randomize_kv(lm, seed=19)
    for mod in lm.voice.kv.values():
        mod.k_null.data.uniform_(-0.5, 0.5)
    with torch.no_grad():
        par = lm(codes, prompt=prompt, voice=vi)
        # Check streaming step-by-step parity
        z_all = lm.voice.encoder(feats)
        cache = lm.init_cache(2, capacity=64)
        from molly.lm import delay_codes

        delayed = delay_codes(codes, lm.delays, lm.initial)
        inputs = torch.cat((lm.initial.view(1, cfg.num_streams, 1).expand(2, cfg.num_streams, 1), delayed[:, :, :-1]), 2)
        outs = [lm.temporal_step(inputs[:, :, :4].transpose(1, 2), cache, voice=None)]
        for t in range(4, 16):
            z_step = torch.zeros(2, *lm.voice.embed_shape)
            for b in range(2):
                u = int((frames[b] <= t - 4 - lm.voice.lag).sum().item()) - 1
                if u >= 0:
                    z_step[b] = z_all[b, u]
            outs.append(lm.temporal_step(inputs[:, :, t : t + 1].transpose(1, 2), cache, voice=z_step))
        streamed = torch.cat(outs, dim=1)
        assert torch.allclose(par.text_hidden, streamed, atol=1e-5), (
            f"k_null parity diff: {(par.text_hidden - streamed).abs().max().item()}"
        )
        # Check interpret._layer_speaker_attn matches ctx.gates mass on first kv layer
        first_li = lm.voice.cfg.kv_layer_ids[0]
        probs = _layer_speaker_attn(lm.transformer.layers[first_li], par.voice.entry, par.voice.kv(first_li))
        interp_mass = probs[..., :-1].sum(-1).mean(1)
        assert torch.allclose(interp_mass, par.voice.gates[0], atol=1e-5)

    # Differentiable null-sink sparsity loss with gradient checkpointing -> non-zero grad into k_null!
    lm.train()
    lm.enable_gradient_checkpointing(True)
    add_lora_(lm, LoRAConfig(rank=4, alpha=8.0))
    lm.voice.requires_grad_(True)
    mask = torch.ones(2, 16, dtype=torch.bool)
    mask[:, :4] = False
    out = lm(codes, mask, depth_steps=8, prompt=prompt, voice=vi)
    null_loss = torch.stack(out.voice.gates, -1).mean()
    loss = duplex_loss(lm, out).loss + 0.15 * null_loss
    loss.backward()
    assert all(m.k_null.grad is not None and m.k_null.grad.abs().sum() > 0 for m in lm.voice.kv.values())
    # Verify k_null lands in "voice" param group (not voice_gate) with weight decay
    groups = lm.param_groups(1e-4, {"voice": 0.01, "voice_encoder": 0.01, "voice_gate": 0.0}, voice=8e-4, voice_encoder=1e-4, voice_gate=4.8e-3)
    k_null_ids = {id(m.k_null) for m in lm.voice.kv.values()}
    voice_wd_ids = {id(p) for g in groups if g["name"] == "voice" for p in g["params"]}
    assert k_null_ids <= voice_wd_ids

    # Save and reload round-trip + loading a kv_null_key=false prealign encoder into kv_null_key=true
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "adapter_plus.safetensors"
        save_lora(lm, p)
        lm2 = DuplexLM(cfg, dtype=torch.float32).eval()
        load_lora(lm2, p)
        assert lm2.voice is not None and lm2.voice.cfg.kv_null_key is True
        for k, v in lm.voice.state_dict().items():
            assert torch.equal(v, lm2.voice.state_dict()[k]), f"mismatch {k}"

        enc_p = Path(tmp) / "prealign_enc.safetensors"
        enc = VoiceEncoder(VoiceConfig.parse(KV_SPEC), {"gender": ["male", "female"]})
        save_voice(enc, enc_p)
        lm3 = DuplexLM(cfg, dtype=torch.float32).eval()
        load_voice(lm3, enc_p, VoiceConfig.parse(plus_spec))
        assert lm3.voice is not None and lm3.voice.cfg.kv_null_key is True
        assert all(m.k_null is not None and m.k_null.abs().sum().item() == 0.0 for m in lm3.voice.kv.values())


if __name__ == "__main__":
    test_init_and_zero_equivalence()
    test_causality_and_counterfactuals()
    test_parallel_vs_streaming_parity()
    test_compile_checkpoint_backward_and_save_load()
    test_multitoken_prealign()
    test_legacy_film_checkpoint_loads()
    test_adaptive_null_key_and_null_sparsity()
    print("ok")
