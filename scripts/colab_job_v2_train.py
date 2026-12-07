"""Colab runner wrapper for v2 training / eval steps with line-buffered stdout."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

os.environ["HF_TOKEN"] = Path("/content/.hf_token").read_text().strip()
os.environ["MOLLY_CLIPS_ROOT"] = "data/clips_root"
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

args = Path("/content/job_args.txt").read_text().strip()
cmd = f"python3 scripts/colab_train_eval.py {args}"
print("$", cmd, flush=True)
p = subprocess.Popen(
    cmd, shell=True, cwd="/content/molly", env=os.environ,
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
)
assert p.stdout is not None
for line in p.stdout:
    print(line, end="", flush=True)
if p.wait() != 0:
    sys.exit(p.returncode)
