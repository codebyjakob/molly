"""Launch auto-terminating AWS EC2 GPU eval workers in `us-east-2` with strict spend tracking."""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

REGION = "us-east-2"
AMI_ID = "ami-0e45ee37fe14b82c1"  # Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.14 (Ubuntu 26.04)
SUBNET_BY_AZ = {
    "us-east-2a": "YOUR_SUBNET_ID_A",
    "us-east-2b": "YOUR_SUBNET_ID_B",
    "us-east-2c": "YOUR_SUBNET_ID_C",
}
SG_ID = "YOUR_SECURITY_GROUP_ID"  # default VPC SG (outbound all, zero public inbound)
BUCKET = "hf://buckets/YOUR_HF_USER/molly-voice-v4"
LEDGER = Path("runs/voice-v4/aws_spend_ledger.jsonl")
HARD_CAP_USD = 40.00
HOURLY_RATE_CONSERVATIVE = {
    ("g6e.xlarge", "ondemand"): 1.88,
    ("g6e.xlarge", "spot"): 1.45,
    ("g6e.2xlarge", "ondemand"): 2.24,
    ("g6e.2xlarge", "spot"): 1.65,
    ("g6.xlarge", "ondemand"): 0.81,
    ("g6.xlarge", "spot"): 0.62,
    ("g6.2xlarge", "ondemand"): 0.98,
    ("g6.2xlarge", "spot"): 0.55,
    ("g5.xlarge", "ondemand"): 1.03,
    ("g5.xlarge", "spot"): 0.60,
    ("g5.2xlarge", "ondemand"): 1.21,
    ("g5.2xlarge", "spot"): 0.68,
}


def build_user_data(worker_id: str, specs: str, hf_token: str, max_minutes: int) -> str:
    tok_b64 = base64.b64encode(hf_token.encode()).decode()
    return f"""#!/bin/bash
set -euo pipefail
exec > /var/log/molly_worker.log 2>&1

# Triple-layer safety: hard OS poweroff timer + EXIT trap -> AWS InstanceInitiatedShutdownBehavior=terminate
shutdown -h +{max_minutes} "Molly hard runtime safety cap reached"
cleanup() {{
  rc=$?
  echo "=== [$(date -u)] Worker {worker_id} exiting (rc=$rc) -> uploading final log & terminating EC2 ==="
  if command -v hf >/dev/null 2>&1 && [ -f /root/.hf_token ]; then
    HF_TOKEN="$(cat /root/.hf_token)" hf buckets cp /var/log/molly_worker.log {BUCKET}/logs/aws_{worker_id}.log >/dev/null 2>&1 || true
  fi
  sync
  shutdown -h now
}}
trap cleanup EXIT

echo "=== [$(date -u)] Bootstrapping AWS worker {worker_id} ==="
# Add 24 GiB swapfile when host RAM < 28 GiB (needed for g5.xlarge 16 GiB RAM to mmap PersonaPlex-7B)
RAM_KB=$(awk '/MemTotal/ {{print $2}}' /proc/meminfo)
if [ "$RAM_KB" -lt 28000000 ] && [ ! -f /swapfile ]; then
  fallocate -l 24G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
  echo "Enabled 24G swapfile for safetensors mmap (RAM_KB=$RAM_KB)"
fi
umask 077
printf '%s' "{tok_b64}" | base64 -d > /root/.hf_token
chmod 600 /root/.hf_token
umask 022

# Detect the DLAMI CUDA-enabled PyTorch Python interpreter
PY=""
for cand in /opt/pytorch/bin/python /opt/conda/envs/pytorch/bin/python /opt/conda/bin/python $(which python3); do
  if [ -x "$cand" ] && "$cand" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    PY="$cand"
    break
  fi
done
if [ -z "$PY" ]; then
  echo "FATAL: No CUDA-enabled PyTorch python found!"
  exit 1
fi
echo "Selected Python: $PY"
export PATH="$(dirname "$PY"):$PATH"
export HF_TOKEN="$(cat /root/.hf_token)"

"$PY" -m pip install -q --upgrade 'huggingface-hub>=1.0,<2.0'
mkdir -p /opt/molly /opt/stage
hf buckets cp {BUCKET}/molly_code.tar /opt/stage/molly_code.tar
tar -xf /opt/stage/molly_code.tar -C /opt/molly
rm -f /opt/stage/molly_code.tar

export MOLLY_WORKER_ID="{worker_id}"
export MOLLY_SPECS="{specs}"
"$PY" /opt/molly/scripts/aws_eval_worker.py
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-id", required=True)
    ap.add_argument("--specs", required=True, help="Semicolon-separated name:pillars:bs")
    ap.add_argument("--instance-type", default="g6e.xlarge")
    ap.add_argument("--market", choices=("ondemand", "spot"), default="ondemand")
    ap.add_argument("--az", default="us-east-2a")
    ap.add_argument("--max-minutes", type=int, default=180)
    args = ap.parse_args()

    rate = HOURLY_RATE_CONSERVATIVE[(args.instance_type, args.market)]
    max_cost = rate * (args.max_minutes / 60.0)
    prev_max = 0.0
    if LEDGER.exists():
        for ln in LEDGER.read_text().splitlines():
            if ln.strip():
                prev_max += float(json.loads(ln).get("max_cost_usd", 0.0))
    if prev_max + max_cost > HARD_CAP_USD:
        raise SystemExit(
            f"REFUSING launch: worst-case cumulative cap ${prev_max + max_cost:.2f} > ${HARD_CAP_USD:.2f}!"
        )

    hf_token = (Path.home() / ".cache/huggingface/token").read_text().strip()
    ud = build_user_data(args.worker_id, args.specs, hf_token, args.max_minutes)
    ud_file = Path(f"/tmp/aws_ud_{args.worker_id}.sh")
    ud_file.write_text(ud)
    ud_file.chmod(0o600)

    bdm = json.dumps([
        {
            "DeviceName": "/dev/sda1",
            "Ebs": {"VolumeSize": 120, "VolumeType": "gp3", "DeleteOnTermination": True},
        }
    ])
    tags = json.dumps([
        {
            "ResourceType": "instance",
            "Tags": [
                {"Key": "Name", "Value": f"molly-v4-{args.worker_id}"},
                {"Key": "Project", "Value": "molly-voice-v4"},
                {"Key": "WorkerId", "Value": args.worker_id},
            ],
        }
    ])

    cmd = [
        "aws", "ec2", "run-instances",
        "--region", REGION,
        "--image-id", AMI_ID,
        "--instance-type", args.instance_type,
        "--subnet-id", SUBNET_BY_AZ[args.az],
        "--security-group-ids", SG_ID,
        "--instance-initiated-shutdown-behavior", "terminate",
        "--block-device-mappings", bdm,
        "--tag-specifications", tags,
        "--user-data", f"file://{ud_file}",
        "--query", "Instances[0].{ID:InstanceId,Type:InstanceType,AZ:Placement.AvailabilityZone,State:State.Name}",
        "--output", "json",
    ]
    if args.market == "spot":
        cmd += [
            "--instance-market-options",
            json.dumps({"MarketType": "spot", "SpotOptions": {"SpotInstanceType": "one-time", "InstanceInterruptionBehavior": "terminate"}}),
        ]

    try:
        out = subprocess.check_output(cmd, text=True)
    finally:
        ud_file.unlink(missing_ok=True)

    info = json.loads(out)
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "worker_id": args.worker_id,
        "instance_id": info["ID"],
        "instance_type": args.instance_type,
        "market": args.market,
        "az": info["AZ"],
        "specs": args.specs,
        "max_minutes": args.max_minutes,
        "hourly_rate_est": rate,
        "max_cost_usd": round(max_cost, 2),
    }
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    print(f"LAUNCHED {info['ID']} ({args.instance_type} {args.market} in {info['AZ']}) | specs={args.specs} | worst-case=${max_cost:.2f} (cum worst-case=${prev_max + max_cost:.2f} / ${HARD_CAP_USD:.2f})")


if __name__ == "__main__":
    main()
