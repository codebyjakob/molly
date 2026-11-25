"""Shared Modal image and persistent storage for the batch and voice apps."""

import modal

image = (
    modal.Image.debian_slim(python_version="3.14")
    .apt_install("build-essential")  # Triton compiles its launchers (torch.compile)
    .uv_sync(extras=["speaker", "ecapa", "redimnet2", "api"])
    .env({"PYTHONPATH": "/root/src", "HF_HOME": "/hf", "PYTHON_CPU_COUNT": "8"})  # process pools: 8 cores
    .add_local_dir("src", "/root/src")
    .add_local_python_source("modal_runtime")  # Both entrypoint modules import this inside their containers.
)
WORK = modal.Volume.from_name("molly", create_if_missing=True)  # data/ and runs/
HF = modal.Volume.from_name("molly-hf", create_if_missing=True)  # Hugging Face cache
