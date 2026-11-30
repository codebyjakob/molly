"""Serve the browser voice demo on Modal.

Run from the repository root in separate terminals for development:

    MODEL=base modal serve modal_voice.py
    MODEL=redimnet2 modal serve modal_voice.py

Use `modal deploy` instead of `modal serve` to deploy. Open each printed `voice_api`
URL at `/`; the browser streams audio over `/ws/audio`.

The `MODEL` environment variable selects `base` (default), `mimi`, `ecapa`, `redimnet2`,
or `custom`. Each model has its own app name and endpoint label. See `MODELS` for
checkpoint paths inside the shared `molly` volume. Adapters require a trained checkpoint.
"""

import os

import modal

from modal_runtime import HF, WORK, make_image

MODEL = os.environ.get("MODEL", "base")
app = modal.App(f"molly-voice-{MODEL}")
MODELS = {
    "base": {},
    "mimi": {"adapter": "/work/runs/speaker/adapter.safetensors"},
    "ecapa": {"adapter": "/work/runs/ecapa/adapter.safetensors"},
    "redimnet2": {"adapter": "/work/runs/redimnet2/adapter.safetensors"},
    "custom": {"lm": "/work/runs/full/model.safetensors"},
}
VOICE = "NATF2.pt"
ROLE = "You are a wise and friendly teacher. Answer questions or provide advice in a clear and engaging way."


@app.function(
    image=make_image({"MODEL": MODEL}),
    gpu="H100",
    cpu=8,
    memory=32768,
    timeout=2 * 3600,
    startup_timeout=1200,
    volumes={"/work": WORK, "/hf": HF},
    secrets=[modal.Secret.from_name("huggingface")],
    min_containers=0,
    max_containers=1,
    scaledown_window=600,
)
@modal.concurrent(max_inputs=8)
@modal.asgi_app(label=MODEL)
def voice_api():
    """Serve `molly.api.create_app` for `MODEL` (`base`, `mimi`, `ecapa`, `redimnet2`, or `custom`).

    `modal serve` / `modal deploy` prints the endpoint URL; the browser connects to `/ws/audio`.
    """
    from molly.api import create_app
    from molly.chat import DuplexChat
    from molly.checkpoint import (
        PERSONAPLEX_REPO,
        load_inference_lm,
        load_mimi,
        load_text_tokenizer,
        personaplex_voices,
    )

    spec = MODELS[MODEL]
    repo = spec.get("repo", PERSONAPLEX_REPO)
    lm = load_inference_lm(spec.get("lm", repo), device="cuda", quant=False, adapter=spec.get("adapter"))
    mimi = load_mimi(repo, device="cuda")
    tokenizer = load_text_tokenizer(repo)
    chat = DuplexChat(lm, mimi, tokenizer)
    return create_app(chat, voice=personaplex_voices(repo) / VOICE, role=ROLE)
