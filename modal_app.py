"""Run any `molly` command on a Modal H100, for the GPU-heavy steps (rendering, training, playback).

It runs in a `molly` volume, so the relative paths of local commands work unchanged (`data/...`,
`runs/...`). The TEARS clips live in a `molly-tears` volume: a command's `--root` (the local
corpus path) is linked to it, so the TTS outputs, which are cached by clip path, still match.
Run from the repository root (the image is built from `pyproject.toml` and `uv.lock`):

    modal secret create huggingface HF_TOKEN=...       # PersonaPlex is gated
    modal volume put molly-tears ~/datasets/tears/clips clips    # after `molly speaker build --stop-after clips`
    modal volume put molly-tears ~/datasets/tears/voxceleb2/vox2_meta.csv voxceleb2/vox2_meta.csv
    modal volume put molly data/speaker data/speaker    # e.g. a text bank made locally
    modal run modal_app.py --cmd "speaker build --root $HOME/datasets/tears --out data/speaker ..."
    modal volume get molly runs/speaker runs/speaker

API keys in `.env` go along as a secret, for LLM calls (the text bank, `molly eval`'s judge). When
hosted free tiers throttle, `judge` serves an open LLM judge instead (see its docstring).

`modal serve modal_app.py` also serves the browser audio API (`voice_api`, `/ws/audio`); set `MODEL`
to `base`, `mimi`, `ecapa`, or `custom` to choose the model, and see `MODELS` for its adapter paths.
"""

import os
import shlex
from pathlib import Path

import modal

app = modal.App("molly")
image = (
    modal.Image.debian_slim(python_version="3.14")
    .apt_install("build-essential")  # Triton compiles its launchers (torch.compile)
    .uv_sync(extras=["speaker", "ecapa", "api"])
    .env({"PYTHONPATH": "/root/src", "HF_HOME": "/hf", "PYTHON_CPU_COUNT": "8"})  # process pools: 8 cores
    .add_local_dir("src", "/root/src")
)
WORK = modal.Volume.from_name("molly", create_if_missing=True)  # data/ and runs/
CLIPS = modal.Volume.from_name("molly-tears", create_if_missing=True)  # the TEARS clips/
HF = modal.Volume.from_name("molly-hf", create_if_missing=True)  # Hugging Face cache
JUDGE = "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8"
judge_image = modal.Image.debian_slim(python_version="3.12").uv_pip_install("vllm==0.11.0").env({"HF_HOME": "/hf"})


def dotenv(path: str = ".env") -> dict[str, str]:
    """`KEY=value` lines of `.env` (API keys), read as `molly.cli.load_dotenv` reads them."""
    lines = Path(path).read_text().splitlines() if Path(path).is_file() else []
    pairs = (line.strip().partition("=") for line in lines)
    return {k.removeprefix("export ").strip(): v.strip().strip("'\"") for k, sep, v in pairs if sep and k[:1] != "#"}


@app.function(
    image=image,
    gpu="H100",
    cpu=8,
    memory=32768,
    timeout=2 * 3600,  # caps a runaway job at ~$9
    volumes={"/work": WORK, "/tears": CLIPS, "/hf": HF},
    secrets=[modal.Secret.from_name("huggingface"), modal.Secret.from_dict(dotenv())],
)
def run_molly(cmd: str) -> None:
    import os
    import sys

    from molly.cli import main

    args = shlex.split(cmd)
    if "--root" in args:
        root = Path(args[args.index("--root") + 1])
        root.parent.mkdir(parents=True, exist_ok=True)
        if not root.exists():
            root.symlink_to("/tears")
    os.chdir("/work")
    sys.argv = ["molly", *args]
    try:
        main()
    finally:
        WORK.commit()
        HF.commit()


@app.local_entrypoint()
def run(cmd: str) -> None:
    run_molly.remote(cmd)


MODEL = "base"
MODELS = {
    "base": {},
    "mimi": {"adapter": "/work/runs/speaker/adapter.safetensors"},
    "ecapa": {"adapter": "/work/runs/ecapa/adapter.safetensors"},
    "custom": {"lm": "/work/runs/full/model.safetensors"},
}
VOICE = "NATF2.pt"
ROLE = "You are a wise and friendly teacher. Answer questions or provide advice in a clear and engaging way."


@app.function(
    image=image,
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
@modal.asgi_app(label="voice")
def voice_api():
    """Serve `molly.api.create_app` for `MODEL` (`base`, `mimi`, `ecapa`, or `custom`).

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
    lm = load_inference_lm(spec.get("lm", repo), device="cuda", adapter=spec.get("adapter"))
    mimi = load_mimi(repo, device="cuda")
    tokenizer = load_text_tokenizer(repo)
    chat = DuplexChat(lm, mimi, tokenizer)
    return create_app(chat, voice=personaplex_voices(repo) / VOICE, role=ROLE)


if os.environ.get("MOLLY_JUDGE_KEY"):  # defined only when served: its endpoint is public

    @app.function(
        image=judge_image,
        gpu="H100",
        volumes={"/hf": HF},
        max_containers=1,
        scaledown_window=120,
        secrets=[modal.Secret.from_dict({"MOLLY_JUDGE_KEY": os.environ["MOLLY_JUDGE_KEY"]})],
    )
    @modal.concurrent(max_inputs=64)
    @modal.web_server(port=8000, startup_timeout=1200)
    def judge() -> None:
        """An OpenAI-compatible LLM judge (vLLM). `MOLLY_JUDGE_KEY=... modal serve modal_app.py` prints
        its URL; then run the scoring with `OPENAI_BASE_URL=<url>/v1 OPENAI_API_KEY=$MOLLY_JUDGE_KEY` and
        `--llm-model` set to `JUDGE`."""
        import subprocess

        key = os.environ["MOLLY_JUDGE_KEY"]
        subprocess.Popen(["vllm", "serve", JUDGE, "--port", "8000", "--api-key", key, "--max-model-len", "8192"])
