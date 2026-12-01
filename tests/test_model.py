"""The model's parallel and streaming paths agree, on a small random model.

    uv run python tests/test_model.py           # CPU
    uv run python tests/test_model.py cuda      # also the int4 kernels and the CUDA-graph step

Streaming (`DuplexGenerator`) must produce exactly what one teacher-forced pass (`DuplexLM.forward`)
predicts for the same tokens: that checks the delays, the KV cache, the depth loop and the prompt
prefill together. The adapters, the int4 weights and the checkpoint conversion are checked against
their dense equivalents.
"""

import sys
import tempfile
from itertools import pairwise
from pathlib import Path

import torch

from molly.checkpoint import convert_lm_state_dict, export_lm_state_dict
from molly.config import TEXT_PAD, tiny
from molly.generate import DuplexGenerator
from molly.lm import DuplexLM, delay_codes
from molly.lora import LoRAConfig, add_lora_, load_lora, lora_disabled, merge_lora_, save_lora
from molly.loss import duplex_loss
from molly.prompts import build_system_prompt
from molly.quant import QuantConfig, quantize_
from molly.sampling import SamplingConfig


def _model(device: str, dep_q: int = 8, dtype=torch.float32) -> DuplexLM:
    torch.manual_seed(0)
    return DuplexLM(tiny(dep_q=dep_q), device=device, dtype=dtype).eval()


def _codes(lm: DuplexLM, batch: int, frames: int) -> torch.Tensor:
    text = torch.randint(0, lm.cfg.text_card, (batch, 1, frames))
    audio = torch.randint(0, lm.cfg.card, (batch, lm.cfg.num_streams - 1, frames))
    return torch.cat((text, audio), 1).to(lm.device)


def _prompt(lm: DuplexLM) -> torch.Tensor:
    voice = torch.randint(0, lm.cfg.card, (8, 9))
    return build_system_prompt(voice, [5, 6, 7, 8, 9]).to(lm.device)


@torch.no_grad()
def test_streamed_states_match_forward(device: str = "cpu") -> None:
    """Prefilling a prompt and streaming a dialogue in chunks of any size gives the temporal states of
    one parallel pass over the whole sequence."""
    lm = _model(device)
    prompt, dialogue = _prompt(lm), _codes(lm, 2, 40)
    (B, K, T), P = dialogue.shape, prompt.shape[-1]
    codes = torch.cat((prompt[None].expand(B, K, P), dialogue), 2)
    parallel = lm(codes).text_hidden[:, P:]
    gen = DuplexGenerator(lm, B, capacity=P + T, cuda_graph=False)
    gen.prefill(prompt)
    delayed = delay_codes(codes, lm.delays, lm.initial)
    inputs = torch.cat((lm.initial.view(1, K, 1).expand(B, K, 1), delayed[:, :, :-1]), 2).transpose(1, 2)[:, P:]
    assert torch.equal(inputs[:, 0], gen.window[:, :, gen.M])  # what the first dialogue step reads
    cuts = (0, 1, 2, 9, 10, 25, T)
    streamed = torch.cat([lm.temporal_step(inputs[:, a:b], gen.cache) for a, b in pairwise(cuts)], 1)
    assert torch.allclose(parallel, streamed, atol=1e-4), (parallel - streamed).abs().max()


@torch.no_grad()
def _generate(lm: DuplexLM, prompt: torch.Tensor, user: torch.Tensor, cuda_graph: bool) -> torch.Tensor:
    """Greedy streaming over `user[B, 8, T]`: the aligned grid `[B, 17, T]` it made."""
    B, _, T = user.shape
    gen = DuplexGenerator(lm, B, SamplingConfig.greedy(), prompt.shape[-1] + T + 4, cuda_graph)
    gen.prefill(prompt)
    out = [gen.step(user[:, :, t]) for t in range(T)] + [gen.step(None)]
    agent = [o for o in out if o is not None]
    text = torch.stack([o.text for o in agent], 1)[:, None]
    return torch.cat((text, torch.stack([o.audio for o in agent], 2), user), 1)


@torch.no_grad()
def test_greedy_stream_is_forward_argmax(device: str = "cpu") -> None:
    """Every token greedy streaming emits is the argmax of the teacher-forced pass over the grid it made:
    text, then each agent codebook in turn."""
    lm = _model(device)
    prompt, user = _prompt(lm), _codes(lm, 2, 30)[:, 9:]
    grid = _generate(lm, prompt, user, cuda_graph=False)
    P = prompt.shape[-1]
    codes = torch.cat((prompt[None].expand(2, -1, -1), grid), 2)
    out = lm(codes, depth_steps=8)
    text = lm.text_logits(out).argmax(-1)[:, P:]  # step t predicts text of frame t
    audio = lm.audio_logits(out).argmax(-1)[:, P:]  # [B, T, 8], step t: stream s of frame t - d_s
    assert (text == grid[:, 0]).float().mean() > 0.99
    delays = lm.cfg.delays[1:9]
    for s, d in enumerate(delays):
        predicted, made = audio[:, d:, s], grid[:, 1 + s, : grid.shape[-1] - d]
        assert (predicted == made).float().mean() > 0.99, s


@torch.no_grad()
def test_cuda_graph_step() -> None:
    """The CUDA-graph step emits what the eager step does."""
    lm = _model("cuda")
    prompt, user = _prompt(lm), _codes(lm, 2, 30)[:, 9:]
    eager = _generate(lm, prompt, user, cuda_graph=False)
    graphed = _generate(lm, prompt, user, cuda_graph=True)
    assert (eager == graphed).float().mean() > 0.99


@torch.no_grad()
def test_text_steering(device: str = "cpu") -> None:
    """A forced text token is the emitted one; one spoken by `TEXT_SPEAK` replaces a sampled word only."""
    from molly.generate import TEXT_FORCE, TEXT_SPEAK

    lm = _model(device)
    gen = DuplexGenerator(lm, 2, SamplingConfig.greedy(), 64, cuda_graph=False)
    gen.prefill(_prompt(lm))
    word = torch.tensor([123, 123], device=device)
    gen.step(None, word, text_mode=torch.tensor([TEXT_FORCE, TEXT_FORCE], device=device))
    assert gen.last_text.tolist() == [123, 123]
    for _ in range(20):
        gen.step(None, word, text_mode=torch.tensor([TEXT_SPEAK, TEXT_SPEAK], device=device))
        assert all(t in (123, 0, TEXT_PAD) for t in gen.last_text.tolist())


def test_lora(device: str = "cpu") -> None:
    """Fresh adapters change nothing; trained ones survive a save / load round trip, are detached by
    `lora_disabled` and merge into weights that compute the same."""
    lm = _model(device, dep_q=16)
    codes = _codes(lm, 2, 24)
    with torch.no_grad():
        base = lm(codes).text_hidden
    add_lora_(lm, LoRAConfig(rank=4))
    assert all(".lora." in n for n, p in lm.named_parameters() if p.requires_grad)
    out = lm(codes)
    assert torch.allclose(out.text_hidden, base)
    duplex_loss(lm, out).loss.backward()
    with torch.no_grad():
        for name, p in lm.named_parameters():
            if name.endswith(".b"):
                p.normal_(std=0.02)
        tuned = lm(codes)
        with lora_disabled(lm):
            assert torch.allclose(lm(codes).text_hidden, base)
        with tempfile.TemporaryDirectory() as tmp:
            save_lora(lm, Path(tmp) / "adapter.safetensors")
            fresh = load_lora(_model(device, dep_q=16), Path(tmp) / "adapter.safetensors")
        assert torch.allclose(fresh(codes).text_hidden, tuned.text_hidden, atol=1e-5)
        merged = merge_lora_(fresh)(codes)
        assert torch.allclose(merged.text_hidden, tuned.text_hidden, atol=1e-4)
        assert torch.allclose(merged.audio_hidden, tuned.audio_hidden, atol=1e-4)


@torch.no_grad()
def test_checkpoint_round_trip(device: str = "cpu") -> None:
    """Exporting to the reference layout and converting back gives the same tensors."""
    lm = _model(device, dep_q=16)
    back = convert_lm_state_dict(export_lm_state_dict(lm), lm.cfg)
    state = lm.state_dict()
    assert back.keys() == state.keys() and all(torch.equal(back[k], state[k]) for k in state)


def test_int4() -> None:
    """The int4 kernels (one row, a few rows, many rows, gradients) match the dequantized weights, and an
    int4 model predicts what its dense twin does."""
    from molly.kernels import dequantize_reference, int4_dequantize, int4_matmul
    from molly.quant import quantize_int4

    torch.manual_seed(0)
    w = torch.randn(3, 256, 512, device="cuda", dtype=torch.bfloat16) * 0.02
    q, s, z = quantize_int4(w)
    dense = int4_dequantize(q, s, z)  # [S, K, N]
    assert torch.equal(dense, dequantize_reference(q, s, z))
    assert (dense.mT.float() - w.float()).norm() < 0.12 * w.float().norm()  # 4 bits: ~20 dB
    for rows in (1, 5, 32, 100):
        x = torch.randn(3, rows, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        y = int4_matmul(x, q, s, z)
        ref = torch.bmm(x.float(), dense.float())
        assert torch.allclose(y.float(), ref, atol=0.02, rtol=0.02), rows
        y.float().sum().backward()
        assert torch.allclose(x.grad.float(), dense.float().sum(-1)[:, None].expand_as(x), atol=0.02, rtol=0.02)
    lm = _model("cuda", dtype=torch.bfloat16)
    codes = _codes(lm, 1, 16)
    dequantized = _model("cuda", dtype=torch.bfloat16)
    quantize_(lm, QuantConfig(group_size=64))
    with torch.no_grad():
        twins = dict(dequantized.named_modules())
        for name, layer in lm.named_modules():
            if getattr(layer, "quantized", False):
                twins[name].weight.copy_(layer.weight.dequantize())
        x, y = lm(codes).text_hidden.float(), dequantized(codes).text_hidden.float()
    assert torch.allclose(x, y, atol=0.05, rtol=0.05), (x - y).abs().max()


if __name__ == "__main__":
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    test_streamed_states_match_forward(device)
    test_greedy_stream_is_forward_argmax(device)
    test_text_steering(device)
    test_lora(device)
    test_checkpoint_round_trip(device)
    if device == "cuda":
        test_cuda_graph_step()
        test_int4()
    print("ok")
