# molly

A clean, efficient re-implementation of the Moshi / PersonaPlex full-duplex speech model:
inference, fine-tuning (full, LoRA, QLoRA) and training from scratch, fast enough to run and train
the 7B model on an 8 GB consumer GPU.

```bash
uv sync --extra audio
```

## On a small GPU (RTX 3070, 8 GB)

```bash
# Talk to PersonaPlex live (headphones!); int4 weights are picked automatically below 24 GB.
molly live --voice NATF2.pt --role "You enjoy having a good conversation."
molly live --list-devices                       # then --input-device / --output-device
molly live --record conversation.wav            # stereo: agent left, user right

# Or offline, on a recording of the user.
molly chat --input question.wav --output answer.wav --voice NATF2.pt

# Fine-tune with QLoRA: tokenize the dialogues once, then train adapters.
molly prepare --manifest dialogues.jsonl --out data/
molly train --data data/ --out runs/qlora --quant --lora-rank 16 --seq-len 512
molly train --data data/ --out runs/qlora8 --quant --lora-rank 16 --seq-len 1024 --user-weight 0
molly chat --adapter runs/qlora/adapter.safetensors --input question.wav --output answer.wav

# Serve with the official PersonaPlex server: merge the adapter into a reference checkpoint.
molly export --adapter runs/qlora/adapter.safetensors --out model.safetensors
```

The first `live` / `chat` run quantizes the 16.7 GB checkpoint and keeps the int4 copy (4.5 GB) in
`~/.cache/molly` (`$MOLLY_CACHE`, `--no-cache` to skip); later runs start in ~5 s. Voices: `NATF0-3`,
`NATM0-3` (natural), `VARF0-4`, `VARM0-4` (varied). The model has no echo cancellation, so use
headphones. A Bluetooth headset's microphone switches it to its low-quality call profile, so a
separate microphone (set as the default input) sounds better.

PersonaPlex is gated: accept its license on Hugging Face and log in (`hf auth login`). The manifest format
is documented in `molly/data.py`, and every `TrainConfig` field is a `molly train` flag
(`molly train --help`). Re-running a `molly train` command resumes it.

Measured on an RTX 3070 with ~6 GB free (the desktop uses the rest):

| | |
|---|---|
| int4 7B LM weights | 4.24 GiB (bf16: 16.7 GB); vs bf16: 100% text / 92-98% audio top-1 agreement |
| LM step / Mimi encode + decode / whole 80 ms frame | 16.1 / 4.2 / 20.3 ms (4x real time) |
| QLoRA, all 16 depth steps, 512 frames | 341 frames/s, 5.6 GiB peak |
| QLoRA, agent steps only (`--user-weight 0`), 1024 frames | 508 frames/s, 5.5 GiB peak |

## Python

```python
from molly import DuplexChat, QuantConfig, load_lm, load_mimi, load_text_tokenizer, personaplex_voices

lm = load_lm(device="cuda", quant=QuantConfig(), dep_q=8)  # streamed in, quantized on the fly
chat = DuplexChat(lm, load_mimi(device="cuda"), load_text_tokenizer())
chat.start(voice=personaplex_voices() / "NATF2.pt", role="You are a wise and friendly teacher.")
pcm, text = chat.feed(frame)  # 80 ms in, 80 ms out
```

Training pieces compose the same way: `out = lm(codes, loss_mask)` then
`duplex_loss(lm, out).loss.backward()`, with `add_lora_`, `quantize_` and
`lm.enable_gradient_checkpointing()` / `lm.compile_layers()` as needed (see `molly/train.py`).

## Layout

| module | |
|---|---|
| `config.py` | stream layout, special tokens, `LMConfig` presets (`personaplex_7b`, `moshiko_7b`, `tiny`) |
| `lm.py` | `DuplexLM`: temporal transformer, depth transformer, delay bookkeeping |
| `modules/` | `Linear` (dense / int4, per-step, LoRA), norms, FFN, embeddings, transformers + KV cache |
| `kernels.py`, `quant.py` | int4 Triton kernels (decode GEMV, dequantize) and quantization |
| `lora.py` | adapters, merge, save / load |
| `loss.py` | PersonaPlex-weighted loss with chunked, checkpointed output heads |
| `generate.py`, `sampling.py` | streaming decoder; one CUDA graph per frame |
| `mimi.py` | Mimi codec with static streaming state (CUDA-graphed frames) |
| `checkpoint.py` | reference / molly checkpoints, streaming load, export |
| `data.py`, `prompts.py` | text alignment, system prompts, memory-mapped token datasets |
| `chat.py`, `live.py` | PCM-in / PCM-out conversation; live microphone / headphone loop |
| `train.py`, `cli.py` | training loop, `molly` command |

What makes it fast:

- **int4 weights** with a fused Triton GEMV for decoding (300+ GB/s effective on a 3070), and
  dequantize + cuBLAS for prefill and training, whose backward makes QLoRA possible.
- **One CUDA graph per frame** for the LM step (placing inputs, temporal step, sampling, 8 depth
  steps, output bookkeeping) and for Mimi's streaming encode / decode.
- **Step-major depth transformer**: the per-codebook weights run as plain batched GEMMs.
- **Prompt prefill in one pass**, and only the 8 agent depth steps at inference.
- **Training**: chunked cross-entropy (logits never fully materialized), per-layer
  checkpointing, regional `torch.compile`, CPU-offloaded AdamW for adapters, and a memory-mapped
  token dataset (no audio decoding while training).
