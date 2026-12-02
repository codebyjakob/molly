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
"""

import os
import shlex
from pathlib import Path

import modal

from modal_runtime import HF, WORK, make_image

app = modal.App("molly")
CLIPS = modal.Volume.from_name("molly-tears", create_if_missing=True)  # the TEARS clips/
JUDGE = "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8"
judge_image = (
    modal.Image.debian_slim(python_version="3.12")
    # vLLM 0.11 uses tokenizer attributes removed in Transformers 5.
    .uv_pip_install("vllm==0.11.0", "transformers==4.57.3")
    .env({"HF_HOME": "/hf"})
    .add_local_python_source("modal_runtime")
)


def dotenv(path: str = ".env") -> dict[str, str]:
    """`KEY=value` lines of `.env` (API keys), read as `molly.cli.load_dotenv` reads them."""
    lines = Path(path).read_text().splitlines() if Path(path).is_file() else []
    pairs = (line.strip().partition("=") for line in lines)
    return {
        key: value.strip().strip("'\"")
        for raw, sep, value in pairs
        if sep and (key := raw.removeprefix("export ").strip()) and not key.startswith("#")
    }


@app.function(
    image=make_image(),
    gpu="H100",
    cpu=8,
    memory=32768,
    timeout=2 * 3600,  # caps a runaway job at ~$9
    volumes={"/work": WORK, "/tears": CLIPS, "/hf": HF},
    secrets=[modal.Secret.from_name("huggingface"), modal.Secret.from_dict(dotenv())],
)
def run_molly(cmd: str) -> None:
    import sys

    from molly.cli import main

    args = shlex.split(cmd)
    os.chdir("/work")
    roots = []
    for i, arg in enumerate(args):
        if arg == "--":
            break
        if arg.startswith("--root="):
            roots.append(arg.partition("=")[2])
        elif arg == "--root" and i + 1 < len(args) and not args[i + 1].startswith("--"):
            roots.append(args[i + 1])
    if roots and roots[-1]:
        root = Path(roots[-1])
        root.parent.mkdir(parents=True, exist_ok=True)
        if not root.exists():
            if root.is_symlink():
                root.unlink()
            root.symlink_to("/tears")
    sys.argv = ["molly", *args]
    try:
        main()
    finally:
        WORK.commit()
        HF.commit()


@app.local_entrypoint()
def run(cmd: str) -> None:
    run_molly.remote(cmd)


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
