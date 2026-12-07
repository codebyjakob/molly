import os, subprocess, sys
from pathlib import Path

os.environ["HF_TOKEN"] = Path("/content/.hf_token").read_text().strip()
os.environ["MOLLY_CLIPS_ROOT"] = "data/clips_root"
os.environ["PYTHONUNBUFFERED"] = "1"

cmd = (
    "python3 scripts/colab_train_eval.py "
    "--eval-runs speaker_kv_m8_s0 --eval-pillars v4,v3,interpret "
    "--base-eval --batch-size 24"
)
print("$", cmd, flush=True)
p = subprocess.Popen(
    cmd, shell=True, cwd="/content/molly", env=os.environ,
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
)
for line in p.stdout:
    print(line, end="", flush=True)
if p.wait() != 0:
    sys.exit(p.returncode)
