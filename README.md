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

## Voice profiles

Let the model know what the user's voice is like, so it can answer questions about it ("How old do
I sound?", "Do I sound tired?") and fit ordinary answers to who is asking, without losing anything
else. The model itself hears the user through 8 codec tokens per frame, which keep gender and pace
and little more, so the hearing is done next to it:

- **The ear** (`molly.ear`) listens to the user's audio: a frozen WavLM with small heads for
  the traits TEARS labels (`cmu-mlsp/TEARS`: gender, age, accent, ethnicity, height, weight,
  education, nationality of EARS, TIMIT and VoxCeleb2 speakers) and for mood, whispering, noise
  and reverberation; Praat for pitch, ITU-R BS.1770 for loudness. It notes only what it is right
  about often enough on speakers it has never heard, and a wider range ("between 26 and 45") where
  it is unsure between two neighbours.
- **A note** (`molly.notes`) carries that profile into the running conversation as system text:
  "The user's voice: sounds female, a high-pitched voice, speaks quickly, ...". It goes into a slot
  set aside after the system prompt, so it costs none of the conversation's time, changes nothing
  computed before it, and can be rewritten as the ear hears more. Training reproduces this exactly
  with an attention mask. A note can also be given by hand (`--note`), e.g. for a user heard before.
- **The adapter** learns to go by its note: to state it when asked, to say "I can't tell" where it
  is silent, to answer open questions from it and to fit ordinary answers to it. Half of those
  conversations give it a random profile instead of the speaker's own, so it follows the note and
  not its own impression of the voice.

```bash
uv sync --extra speaker
molly speaker download --root ~/datasets/tears                       # ~75 GB of corpus archives
echo NVIDIA_API_KEY=... > .env   # or OPENAI_API_KEY (+ OPENAI_BASE_URL); MOLLY_LLM_MODEL overrides the model
                                 # NVIDIA_API_KEY_1, NVIDIA_API_KEY_2, ...: the keys share the requests
                                 # paid ones only when named: MOLLY_LLM_ENDPOINT=GOOGLE_CLOUD_PROJECT (Vertex AI,
                                 # gcloud credentials), AWS_BEARER_TOKEN_BEDROCK, GEMINI_API_KEY; MOLLY_LLM_BUDGET caps the spend
molly speaker build --root ~/datasets/tears --out data/speaker --train 1000 --dev 100 \
    --voice-cf 600 --open 200 --tailored 300                          # resumable; --max-speakers 3 for a pilot
molly speaker ear --data data/speaker --root ~/datasets/tears         # the listener -> data/speaker/ear (accuracy: ear.json)
T=data/speaker/tokens/train
molly train --data $T/voice:0.2,$T/voice_cf:0.2,$T/open:0.15,$T/tailored:0.2,$T/normal:0.1,$T/replay:0.15 \
    --out runs/speaker --quant --lora-rank 16 --seq-len 1024 --user-weight 0    # keeps adapter_<step>.safetensors
molly speaker eval --data data/speaker --root ~/datasets/tears --adapter runs/speaker/adapter.safetensors --out runs/speaker/eval
molly eval --adapter runs/speaker/adapter.safetensors --ear data/speaker/ear --data data/speaker/tokens/dev/replay \
    --out runs/speaker/general --full-duplex-bench ~/datasets/full-duplex-bench
molly live --adapter runs/speaker/adapter.safetensors --ear data/speaker/ear    # prints the note when the ear writes one
molly chat --adapter runs/speaker/adapter.safetensors --note "The user's voice: sounds male, speaks slowly." ...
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
  20 EARS and 18 VoxCeleb2 speakers stratified by gender and age. Mood and whispering come from
  what EARS asked its speakers for; noise and reverberation from how the conversation is rendered.
- **User channel**: the TEARS clip, then the question in the *same* voice: VoxCPM2 "ultimate
  cloning" continues the clip from its transcript, keeping timbre and accent. It runs in its own
  `uv` environment (`tts_worker.py`). The level is random (it sets the `loudness` label), with
  CoLMbo-style background noise and reverberation on 30% each.
- **Agent channel**: PersonaPlex itself plays every conversation (`molly.simulate`). It narrates
  a scripted answer in its own voice and at its own pace: within a word its tokens are forced, and
  between words the model decides when to go on. A question about one labelled trait gets a
  template answer (exact and parseable); open questions and tailored answers are written by an
  LLM from the note alone. Ordinary questions and general multi-turn conversations are answered
  freely by the base model, i.e. self-distillation. The token grid is recorded as generated: no
  ASR alignment, no audio re-encoding. The agent's voices are the PersonaPlex presets, inverted
  to their exact Mimi codes (`preset_voice_codes`).
- **What is trained on**: each conversation ends with itself, whatever its batch goes on to do,
  and the loss skips the frames in which the agent was silenced against its will or left a turn
  unanswered (`Simulated.mask`), so the model is not taught to keep quiet. `molly speaker repair`
  applies both to a build made before the simulator did.
- **Held out for test**: the speakers, 20% of the question paraphrases, four agent voices and
  two role prompts.

`--speaker-dim` is the earlier, learned alternative to the ear: a 4-layer causal transformer over
the user's Mimi latents, added to the temporal transformer's input and trained with the adapters
under proxy losses (`speaker_embedding.py`, targets from `molly speaker targets`). It finds gender
and pace in the codec's latents, but not age or accent.

On the RTX 3070, the TTS takes ~3 s per utterance (`--tts-workers` shards it across processes
and GPUs). Rendering plays 2 conversations at a time (the batch fits itself to free memory).
QLoRA with notes runs at 500 frames/s with a 5.8 GiB peak.
TIMIT is LDC93S1: `download` fetches an unofficial copy, so its use needs an LDC license.

`molly speaker eval` plays held-out conversations with the adapter and the ear (`finetuned`),
with the adapter and notes that state the truth (`oracle`: what the model does with a note,
apart from what the ear gets wrong) and with the base model, under these conditions: clean,
multi-turn, noise, reverb, pitch / tempo probes, TIMIT SA1/SA2, ordinary questions, open questions
about the voice and requests that call for a tailored answer. Answers are parsed by the templates'
own phrases; an LLM reads the ones those do not explain. Questions about one attribute are scored
on it (answer rate, accuracy, accuracy of the answers given, macro-F1, off-by-one, and whether a
stated range includes the truth), against majority-class and transcript-only baselines;
descriptions are scored only on the attributes they mention. It also reports what the ear had
noted and how right it was, whether the answers agree with the note or invent what it leaves out,
the claims in open answers, whether a judge can tell from a tailored answer whom it was for,
consistency across clips, whether the probes move the right attribute, unprompted voice comments,
fairness by group, and latency. `molly eval` covers what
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
| `notes.py` | notes: system text given to a running conversation, in a slot after the prompt |
| `ear.py` | the listener: voice profile from the user's audio (WavLM heads, pitch, loudness), written as notes |
| `speaker_embedding.py` | optional voice embedding of the user added to the temporal input, with proxy losses |
| `loss.py` | PersonaPlex-weighted loss with chunked, checkpointed output heads |
| `generate.py`, `sampling.py` | streaming decoder; one CUDA graph per frame |
| `mimi.py` | Mimi codec with static streaming state (CUDA-graphed frames) |
| `checkpoint.py` | reference / molly checkpoints, streaming load, export |
| `data.py`, `prompts.py` | text alignment, system prompts, memory-mapped token datasets |
| `chat.py`, `live.py` | PCM-in / PCM-out conversation; live microphone / headphone loop |
| `train.py`, `cli.py` | training loop, `molly` command |
| `simulate.py` | batched simulated conversations: free or script-following agent turns |
| `evaluate.py`, `asr.py`, `llm.py`, `tts.py` | general evaluation; Whisper, OpenAI-compatible LLM, VoxCPM2 TTS |
| `speaker/` | TEARS corpora, profiles, questions, plans, user channel, rendering, build, ear training, evaluation |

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
