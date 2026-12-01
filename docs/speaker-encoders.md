# Adding a Speaker Encoder

The speaker embedding module (`src/molly/speaker_embedding.py`) gives the language model a running summary of the user's voice. Its underlying encoder is designed to be swappable: any encoder just needs to take the user's dialogue (split into 80 ms frames) and causally produce one embedding per frame.

A shared wrapper handles everything else automatically so every encoder behaves the same way:

- **Timing & alignment:** Step `t` sees the embedding from frame `t - 2`. Prompt tokens see nothing, and any frames before the encoder's `warmup` period receive a learned `empty` embedding.
- **Training & integration:** Standardization, zero-initialized injection into the LM, and proxy losses.
- **Runtime:** Streaming state management.

Encoders are selected using a spec string formatted as `name:option=value,...` (for example, `wavlm:stride=12,window=125`).

---

## 1. Implement the encoder

Add your encoder class to `src/molly/speaker_encoders.py`. Molly inspects this file automatically whenever it parses a spec string or loads an adapter. Depending on what you are adding, you will subclass either `WindowedEncoder` or `SpeakerEncoder`.

### Option A: Wrapping a pretrained utterance model (`WindowedEncoder`)

If you are integrating an off-the-shelf speaker-verification or x-vector model, subclass `WindowedEncoder`. Every `stride` frames, it extracts an embedding from the most recent `window` frames of 16 kHz user audio and holds that embedding constant until the next update.

Here is a complete example, the repo's ReDimNet2 encoder (docstring shortened):

```python
@register("redimnet2")
class ReDimNet2(WindowedEncoder):
    """ReDimNet2 speaker embeddings (192-d, unit length) over the last `window` frames."""

    # Pins its code, which names its weights (the repo's v1.0.0 release)
    REPO, COMMIT = "PalabraAI/redimnet2", "c5bbe0b76e37df698c403f8844e41304ceab6307"

    def __init__(self, model: str = "b2", train_type: str = "lm", stride: int = 12, window: int = 125) -> None:
        super().__init__(192, stride, window)  # (embedding dim, stride, window)
        self.hub = {"model_name": model, "train_type": train_type}

    def load(self) -> nn.Module:
        repo = f"{self.REPO}:{self.COMMIT}"
        return torch.hub.load(repo, "redimnet2", skip_validation=True, trust_repo=True, verbose=False, **self.hub)

    def embed(self, model: nn.Module, wav: Tensor) -> Tensor:
        return F.normalize(model(wav), dim=-1)

```

> Its code imports `torchaudio` and `scipy`, which aren't core Molly dependencies, so they are declared as the `redimnet2` extra (`uv sync --extra speaker --extra redimnet2`), and its pretrained test runs only when both are installed.
>
> `ecapa` is included the same way: its dependency (speechbrain, which brings `torchaudio`) is declared as `molly[ecapa]` (`uv sync --extra speaker --extra ecapa`), and its pretrained test runs only when speechbrain is installed. An encoder whose model needs more packages can follow the same pattern.

A few practical details to keep in mind when implementing a `WindowedEncoder`:

- **Spec options:** Every keyword argument in `__init__` becomes a configurable option in the spec string (e.g., `redimnet2:model=b0,window=60`). Give every parameter a JSON-serializable default value. Omitted options fall back to their defaults, and unrecognized options are rejected.
- **Audio shapes in `embed()`:** `wav` arrives as 16 kHz audio shaped `[B, S]` with values in `[-1, 1]`, and `embed()` should return `[B, dim]`. Clips contain between `stride` and `window` frames (1,280 samples per frame), and are only shorter right at the beginning of a dialogue.
- **Minimum clip lengths:** Validate `stride` and `window` in `__init__` if your model breaks on short audio. WavLM, for example, outputs `NaN` on inputs shorter than 5 frames.
- **Lazy, isolated loading in `load()`:** Import model-specific packages inside `load()` and always pin a specific commit or revision. Molly loads the model lazily on first use and keeps it outside the PyTorch module tree, ensuring it is never accidentally trained or saved inside adapter files.
- **Manual cache invalidation:** Precomputed caches are keyed strictly by the spec string. If you change an encoder's code or weights without changing its spec, delete its old `speaker_emb/<name>.*` files—otherwise `molly speaker embed` will silently reuse stale embeddings.
- **Half precision (optional):** You can set `precision = torch.float16` to run inference in half precision on GPU. Always benchmark accuracy against `float32` first: WavLM maintains 0.9999 cosine similarity in `fp16`, for instance, but drops to 0.98 in `bf16`.

### Option B: Writing a custom encoder (`SpeakerEncoder`)

For anything other than a frozen windowed audio model, subclass `SpeakerEncoder` directly. You can look at `MimiTransformer` (trainable) and `MimiMean` (frozen) for reference implementations.

Define these attributes on your class:

- `reads`: Either `"codes"` (the user's Mimi tokens, `[B, N, 8]`) or `"audio"` (16 kHz waveform frames, `[B, N, 1280]`).
- `trainable`: Whether weights update during training.
- `dim`: Output embedding width.
- `warmup` _(optional)_: Number of initial frames before the encoder's output is used.

Then implement three methods:

- `forward(x) -> [B, N, dim]`: Causally embeds an entire dialogue in one pass.
- `init_state(batch_size, capacity, device)`: Allocates and returns the initial state for streaming inference.
- `step(frame, state) -> [B, dim]`: Embeds a single incoming frame during streaming. Its output must match what `forward` produces for that exact frame.

If you set `trainable = True`, the encoder trains alongside the LoRA adapters using `--speaker-lr` and is saved directly into the adapter checkpoint. Keep trainable encoders lightweight, since they run live on every training batch.

---

## 2. Run the test suite

Add your new encoder's spec to `SPECS` in `tests/test_speaker_embedding.py`—or to `PRETRAINED` if it downloads external weights—and run:

```sh
uv run python tests/test_speaker_embedding.py cuda pretrained

```

The test suite verifies five invariants for every encoder:

1. **Causality:** Past embeddings never depend on future frames.
2. **Streaming parity:** Frame-by-frame `step()` matches full-sequence `forward()`.
3. **Timing:** Warmup, prompt masking, and the `t - 2` delay align properly.
4. **Generation parity:** The streaming generator (including CUDA graphs) produces the same outputs as teacher forcing.
5. **Serialization:** Caches, batches, and adapter checkpoints save and reload cleanly.

---

## 3. Benchmark frozen encoders before training

Before spending GPU hours on a full LM training run, evaluate frozen encoders cheaply with linear probes:

```sh
molly speaker audio --data data/speaker-v2 --root ~/datasets/tears   # Run once to extract 16 kHz user audio
molly speaker embed --data data/speaker-v2 --speaker redimnet2       # Run once per encoder spec
molly speaker probe --data data/speaker-v2 --speaker redimnet2 --speaker wavlm --out probe.json

```

- **`molly speaker embed`** precomputes embeddings and writes `speaker_emb/<name>.bin` next to each token dataset across every split, automatically skipping datasets that are already done.
- **`molly speaker probe`** fits linear probes on training-split speakers and evaluates held-out dev speakers after 1, 3, and 10 seconds of speech. It reports **macro-F1** for each voice attribute (compared against the majority-class baseline) and **identity EER** (lower is better).

This step is fast enough to make quick comparisons worthwhile: on an RTX 3070, embedding `speaker-v2` takes about 10 minutes with WavLM and 6 minutes with ReDimNet2. Just avoid reading too much into tiny score gaps, as the `speaker-v2` dev split only contains 32 speakers.

---

## 4. Train with your encoder

Once your frozen encoder's embeddings are cached (or your trainable encoder is ready), kick off a training run:

```sh
molly speaker targets --data data/speaker-v2 --root ~/datasets/tears   # Optional: generates targets for proxy losses

molly train \
    --data data/speaker-v2/tokens/train/voice:0.5,data/speaker-v2/tokens/train/normal:0.25,data/speaker-v2/tokens/train/replay:0.25 \
    --out runs/redimnet2 --quant --lora-rank 16 --seq-len 1024 --user-weight 0 --speaker redimnet2

```

- **Prerequisites:** Speaker embeddings always train alongside LoRA adapters, so `--lora-rank` is required. Frozen encoders read from disk caches, meaning every dataset listed in `--data` must already be embedded. Trainable encoders compute embeddings on the fly from each batch's codes or audio.
- **Proxy losses:** If target files are present in your dataset, proxy losses are enabled automatically. Tune them with `--speaker-weight` (default `1.0`, relative to the LM loss) and `--speaker-lr` (default `1e-3`).
- **Resuming runs:** When resuming a checkpoint, you must pass the exact same `--speaker` spec stored in that run's adapter.

---

## 5. Run inference and evaluation

Training saves the latest checkpoint to `adapter.safetensors` and step-specific snapshots to `adapter_<step>.safetensors`. Because the adapter file stores both the encoder spec and the trained weights, you don't need to pass `--speaker` again—frozen encoder weights will also load automatically alongside the LM.

```sh
molly chat --adapter runs/redimnet2/adapter.safetensors --input user.wav --output agent.wav
molly speaker eval --data data/speaker-v2 --root ~/datasets/tears --adapter runs/redimnet2/adapter.safetensors --out runs/redimnet2/eval
molly eval --tasks loss --adapter runs/redimnet2/adapter.safetensors --data data/speaker-v2/tokens/dev/voice --out runs/redimnet2/dev

```

**Streaming latency note:** During live chat, the speaker encoder runs eagerly right before each CUDA-graph step, sharing the same 80 ms frame budget. Keep in mind that a `WindowedEncoder` concentrates its entire compute cost onto the single update frame out of every `stride` frames rather than spreading it evenly.
