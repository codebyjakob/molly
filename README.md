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

## Browser API

`molly.api.create_app(chat, voice=..., role=...)` wraps an already loaded, batch-size-one
`DuplexChat` in a FastAPI ASGI app. A Modal web function can return this app. Install the
optional web dependencies and run its CPU-only checks with:

```bash
uv sync --extra api
uv run --extra api python tests/test_api.py
```

During server startup, after loading the model, codec and tokenizer:

```python
from molly.api import create_app
from molly.chat import DuplexChat

chat = DuplexChat(lm, mimi, tokenizer)
web = create_app(
    chat,
    voice="/path/to/NATF2.pt",
    role="You are a wise and friendly teacher. Answer questions or provide advice in a clear and engaging way.",
)
# Return web from the Modal ASGI function.
```

`GET /` serves the basic demo page, and `/static/` serves its JavaScript. The page checks
`GET /health` and displays server availability. Start unlocks Web Audio, opens `/ws/audio`,
and waits for the backend's `ready` message before requesting microphone permission. Once
permission is granted, the page shows Listening and a live microphone level meter, streams
audio to the model, plays its replies, and displays incremental assistant text. Microphone
capture continues while the agent speaks. The browser requests automatic gain control,
noise suppression and echo cancellation off to preserve voice characteristics; browser
and device support can vary. Use headphones.

Stop cancels playing and scheduled speech, releases the microphone and audio context, and
closes the connection; it also works while connecting, preparing or waiting for microphone
permission. A permission response
that arrives after Stop has its stream released immediately. The page reports busy sessions,
connection errors, microphone failures and preparation timeouts. Opening the page does not
open a voice session or request microphone permission.

Run from the repository root. For development, serve each model in a separate terminal:

```bash
MOLLY_MODEL=base modal serve modal_voice.py
MOLLY_MODEL=redimnet2 modal serve modal_voice.py
```

Open the `voice_api` URL printed by each command (at `/`). The shared Modal image includes
the page and JavaScript because it copies `src/`. The first page load can wait for the GPU
model to load. Serving requires the `huggingface` Modal secret containing `HF_TOKEN` and
access to the gated PersonaPlex repository.

`modal_voice.py` owns the browser deployment and its `MOLLY_MODEL`, `MODELS`, `VOICE` and
`ROLE` settings. `MOLLY_MODEL` defaults to `base`; unknown values are rejected at import time.
Each selection has its own app name (`molly-voice-<MOLLY_MODEL>`) and endpoint label (the
selected model name). Checkpoint paths in `MODELS` refer to files in the shared `molly`
volume, mounted at `/work`:

| `MOLLY_MODEL` | Weights |
| --- | --- |
| `base` | Released PersonaPlex base model; no local checkpoint required |
| `mimi` | PersonaPlex plus `/work/runs/speaker/adapter.safetensors` |
| `ecapa` | PersonaPlex plus `/work/runs/ecapa/adapter.safetensors` |
| `redimnet2` | PersonaPlex plus `/work/runs/redimnet2/adapter.safetensors` |
| `custom` | Full model at `/work/runs/full/model.safetensors` |

The adapter and custom choices require their trained checkpoints to be present. All choices
use the configured `VOICE` and `ROLE`; the default role is NVIDIA's assistant-role prompt
above. Start a new session after changing `ROLE` so the new prompt is prefilled. The current
voice service uses at most one H100 container per model app, with quantization disabled.

For a persistent deployment, select the model in the same way:

```bash
MOLLY_MODEL=redimnet2 modal deploy modal_voice.py
```

`modal_app.py` retains the batch-job app (`molly`), its command runner and optional judge;
`modal run modal_app.py --cmd "..."` works as before. Both import the image and the same
`molly` and `molly-hf` volumes from `modal_runtime.py`, which is explicitly included in
their containers. The TEARS clips volume, `.env` handling and judge settings belong to
the batch app. GPU and serving limits stay beside each function.

`GET /health` checks that the web app is responding. A browser connects to `/ws/audio` by
WebSocket and waits for the JSON `ready` message, which specifies `sample_rate: 24000`,
`frame_size: 1920`, `channels: 1` and `sample_format: "float32le"`.

- **Microphone in:** each binary message contains exactly 1920 mono, little-endian float32
  samples in [-1, 1] (80 ms). The browser resamples to 24 kHz, buffers whole frames and keeps
  sending silence as well as speech, including while the agent speaks.
- **Agent out:** binary messages contain audio in the same format; JSON messages shaped
  `{"type": "text", "text": "..."}` contain text to append. Warm-up may produce no output.
- **Sessions:** one active conversation per app. A second connection closes with 1013;
  malformed audio closes with 1003 and model errors with 1011. Each accepted conversation
  resets the model state, and disconnect cleanup stops the codec. Model work runs on one
  dedicated thread so HTTP requests remain responsive.

The connection lifecycle is in `src/molly/web/session.js`; `app.js` connects it to the UI.
`audio.js` owns the microphone's resources, and `capture-worklet.js` reads mono samples on
the audio thread. `audio-utils.js` converts the context's actual sample rate to 24 kHz with
a stateful low-pass resampler, buffers exact 1920-sample frames and encodes little-endian
float32. The meter uses those samples' RMS level on a visual -60 to 0 dBFS scale. Silence is
sent continuously. Excessive unsent audio ends the session with a retry message, rather
than allowing an increasing delay. Capture never routes microphone audio to the speakers.

`session.js` routes binary replies to `playback.js`. The playback queue decodes each
little-endian float32 frame, creates a mono 24 kHz `AudioBuffer`, and schedules it on the
same audio context used by capture. It starts with 160 ms of buffering and schedules each
80 ms frame directly after the preceding one. An underrun starts a fresh short buffer.
If scheduling a frame would put playback more than one second ahead, the queue skips
speech that has not started yet and buffers the newest received audio, letting any playing
frame finish. This can skip words during a network stall, but keeps the conversation running
with bounded playback delay. Web Audio converts the 24 kHz buffer to the output device's rate.
Stop cancels all active and future sources before closing the context, and old-session
audio is ignored. A suspended audio
context or invalid frame ends the session cleanly so stale audio cannot resume later.

Run the dependency-free JavaScript checks with:

```bash
node --test tests/test_web_*.mjs
```

The tests use fake chats, sockets and browser audio devices; they do not download models,
use a GPU or ask for microphone permission. They cover sample rates and anti-aliasing,
frame encoding, worklet buffer transfer, late permission results, playback scheduling and
underruns, recovery from delayed audio bursts, queue limits, cleanup and page wiring.
Passing these checks does not validate a GPU deployment or a real microphone session;
check the deployed demo separately in Chrome and Safari with headphones.

## Speaker-aware fine-tuning

Teach the model to answer questions about the user's own voice ("How old do I sound?", "Describe
my voice") from TEARS (`cmu-mlsp/TEARS`: EARS, TIMIT and VoxCeleb2 speakers with gender, age,
accent, ethnicity, height, weight, education and nationality labels), without losing anything else.

```bash
uv sync --extra speaker
molly speaker download --root ~/datasets/tears                       # ~75 GB of corpus archives
echo NVIDIA_API_KEY=... > .env   # or OPENAI_API_KEY (+ OPENAI_BASE_URL); MOLLY_LLM_MODEL overrides the model
                                 # NVIDIA_API_KEY_1, NVIDIA_API_KEY_2, ...: the keys share the requests
                                 # paid ones only when named: MOLLY_LLM_ENDPOINT=GOOGLE_CLOUD_PROJECT (Vertex AI,
                                 # gcloud credentials), AWS_BEARER_TOKEN_BEDROCK, GEMINI_API_KEY; MOLLY_LLM_BUDGET caps the spend
molly speaker build --root ~/datasets/tears --out data/speaker        # resumable; --max-speakers 3 for a pilot
molly train --data data/speaker/tokens/train/voice:0.5,data/speaker/tokens/train/normal:0.25,data/speaker/tokens/train/replay:0.25 \
    --out runs/speaker --quant --lora-rank 16 --seq-len 1024 --user-weight 0    # keeps adapter_<step>.safetensors
molly eval --tasks loss --adapter runs/speaker/adapter_000500.safetensors --data data/speaker/tokens/dev/voice --out runs/speaker/dev500
molly speaker targets --data data/speaker --root ~/datasets/tears      # optional: proxy targets for --speaker
molly speaker audio --data data/speaker --root ~/datasets/tears        # optional: the user's 16 kHz audio of every example
molly speaker embed --data data/speaker --speaker wavlm                # a frozen speaker encoder's embeddings, once
molly speaker probe --data data/speaker --speaker wavlm --speaker mimi-mean   # what they say about held-out speakers
molly train --data ... --out runs/speaker-emb --lora-rank 16 --user-weight 0 --speaker wavlm   # + a speaker embedding
molly speaker eval --data data/speaker --root ~/datasets/tears --out runs/speaker/eval   # the base model alone, before training
molly speaker eval --data data/speaker --root ~/datasets/tears --adapter runs/speaker/adapter.safetensors --out runs/speaker/eval
molly eval --adapter runs/speaker/adapter.safetensors --data data/speaker/tokens/dev/replay --out runs/speaker/eval \
    --full-duplex-bench ~/datasets/full-duplex-bench
```

On a small GPU, rent the heavy steps: `modal_app.py` runs any of these commands on a Modal H100
(`modal run modal_app.py --cmd "train ..."`) with `data/` and `runs/` in a volume. Build locally
with `--stop-after tts`, upload, render, train and play there (`molly speaker eval --stop-after
play`), then score locally; its docstring lists the commands.

How the data is made (`molly.speaker`):

- **Profiles**: every TEARS clip is cut from its corpus at 16 kHz (one bandwidth for all corpora,
  so the model cannot tell them apart by it). Labels are normalized, and pitch (F0 tertile
  within gender, Praat) and speaking rate (syllables per second) are measured. TEARS' own test
  split repeats its train clips, so the split is redone by speaker: TIMIT's test speakers, plus
  20 EARS and 18 VoxCeleb2 speakers stratified by gender and age.
- **User channel**: the TEARS clip, then the question in the *same* voice: VoxCPM2 "ultimate
  cloning" continues the clip from its transcript, keeping timbre and accent. It runs in its own
  `uv` environment (`tts_worker.py`). The level is random (it sets the `loudness` label), with
  CoLMbo-style background noise and reverberation on 30% each.
- **Agent channel**: PersonaPlex itself plays every conversation (`molly.simulate`). For a voice
  question it narrates the template answer (the facts are exact and parseable) in its own voice
  and at its own pace: within a word its tokens are forced, and between words the model decides
  when to go on. Ordinary questions (25%) and general multi-turn conversations (25%) are answered
  freely by the base model, i.e. self-distillation. The token grid is recorded as generated: no
  ASR alignment, no audio re-encoding. The agent's voices are the PersonaPlex presets, inverted
  to their exact Mimi codes (`preset_voice_codes`).
- **What is trained on**: each conversation ends with itself, whatever its batch goes on to do,
  and the loss skips the frames in which the agent was silenced against its will or left a turn
  unanswered (`Simulated.mask`), so the model is not taught to keep quiet. `molly speaker repair`
  applies both to a build made before the simulator did.
- **Held out for test**: the speakers, 20% of the question paraphrases, four agent voices and
  two role prompts.

With `--speaker <spec>`, the adapters train together with a speaker embedding (`speaker_embedding.py`).
Its encoder is swappable (`speaker_encoders.py`), and everything around it is the same for every
encoder. Step `t` of the dialogue hears the encoder's embedding of frame `t - 2`, the newest frame
the LM's input holds completely. That embedding is standardized and added to the temporal
transformer's input through a zero-initialized projection, so training starts from the base
model. The encoders:

- `mimi:dim=256,layers=4`: a causal transformer over the user's Mimi latents, i.e. the codec's
  frame vectors looked up from the user codes, trained with the adapters;
- `wavlm:stride=12,window=125`: WavLM x-vectors of the last 10 s of the user's audio, updated
  every second (frozen);
- `ecapa:stride=12,window=125`: ECAPA-TDNN embeddings (SpeechBrain, VoxCeleb) of the same window
  (frozen; needs the `ecapa` extra, i.e. speechbrain and torchaudio:
  `uv sync --extra speaker --extra ecapa`);
- `redimnet2:model=b2,train_type=lm,stride=12,window=125`: ReDimNet2 embeddings (VoxCeleb2) of
  the same window (frozen; needs the `redimnet2` extra, i.e. torchaudio and scipy:
  `uv sync --extra speaker --extra redimnet2`);
- `mimi-mean`: the running mean of the Mimi latents (frozen; a baseline).

A frozen encoder never runs in training. `molly speaker embed` stores its embedding of every token
row once, and `molly speaker probe` scores those embeddings with linear probes on the dev split's
held-out speakers before any LM run. [docs/speaker-encoders.md](docs/speaker-encoders.md) shows
how to add an encoder, test and compare it, and train with it. With targets from `molly speaker
targets`, proxy losses tie the embedding to the user's profile and identity: one linear classifier
per label, and the cosine to the speaker's WavLM x-vector, centered over the training speakers.
When streaming, the encoder runs eagerly before each CUDA-graph step. The embedding is saved with
the adapter; a frozen encoder is saved by its spec alone.

On the RTX 3070, the TTS takes ~3 s per utterance (`--tts-workers` shards it across processes
and GPUs). Rendering plays 2 conversations at a time (the batch fits itself to free memory), at
~8 s per conversation. QLoRA on the mixture runs at 554 frames/s with a 5.7 GiB peak. A full
12k-conversation build therefore takes about 40 h here, and a few hours on a datacenter GPU.
TIMIT is LDC93S1: `download` fetches an unofficial copy, so its use needs an LDC license.

`molly speaker eval` plays held-out conversations with the fine-tuned and the base model under
these conditions: clean, multi-turn, noise, reverb, pitch / tempo probes, TIMIT SA1/SA2 and
ordinary questions. An LLM parses every nonempty answer to a voice question. With `--no-llm`,
the report keeps reply rates, latency and the majority-class baseline. Questions about one attribute
are scored on it (answer rate, accuracy, accuracy of the answers given, macro-F1, off-by-one)
against majority-class and transcript-only baselines. Descriptions are scored on the attributes they mention
(precision, against the majority label on the same attributes), so skipping one is fine. It also
reports how often the model answers at all, claims and BERTScore on descriptions, consistency across
clips, whether the probes move the right attribute, unprompted voice comments, fairness by group,
and latency. `molly eval` covers what
must not break: CE and KL drift from the base, spoken QA, turn-taking, WER, HER, DNSMOS, speaker
similarity, role following, and Full-Duplex-Bench outputs. Given an adapter, both commands play the
base model too, at the same precision. `molly speaker eval` skips the answers already in `--out`,
so a fine-tuned run in the baseline's directory only plays and judges the new model.
Full-Duplex-Bench data is mirrored per model into `<out>/full_duplex_bench/{base,finetuned}`, for
the benchmark's own scripts.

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
| `speaker_embedding.py` | optional voice embedding of the user added to the temporal input: timing, injection, proxy losses |
| `speaker_encoders.py` | its swappable encoders (Mimi transformer, WavLM, ...) and their registry |
| `loss.py` | PersonaPlex-weighted loss with chunked, checkpointed output heads |
| `generate.py`, `sampling.py` | streaming decoder; one CUDA graph per frame |
| `mimi.py` | Mimi codec with static streaming state (CUDA-graphed frames) |
| `checkpoint.py` | reference / molly checkpoints, streaming load, export |
| `data.py`, `prompts.py` | text alignment, system prompts, memory-mapped token datasets |
| `chat.py`, `live.py` | PCM-in / PCM-out conversation; live microphone / headphone loop |
| `train.py`, `cli.py` | training loop, `molly` command |
| `simulate.py` | batched simulated conversations: free or script-following agent turns |
| `evaluate.py`, `asr.py`, `llm.py`, `tts.py` | general evaluation; Whisper, OpenAI-compatible LLM, VoxCPM2 TTS |
| `speaker/` | TEARS corpora, profiles, questions, plans, user channel, rendering, build, evaluation |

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
