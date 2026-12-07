"""Host-side safety guard: automatically stops any Colab GPU session that stays IDLE with no active
local `colab exec`/`colab run` for 5 consecutive minutes (e.g. if the agent stops or runs out of
quota). Tracks each session independently so BUSY sessions are never interrupted."""

from __future__ import annotations

import datetime as dt
import re
import subprocess
import time
from pathlib import Path

LOG = Path("logs/colab_guard.log")
IDLE_LIMIT = 5  # 5 checks x 60s = 5 minutes idle -> auto-stop that session


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{dt.datetime.now().isoformat(timespec='seconds')}] {msg}\n"
    with LOG.open("a") as f:
        f.write(line)
    print(line, end="", flush=True)


def list_sessions() -> list[str]:
    s = subprocess.run(["colab", "sessions"], capture_output=True, text=True)
    out = (s.stdout or "") + (s.stderr or "")
    if "No active sessions" in out or s.returncode != 0:
        return []
    return re.findall(r"^\[([^\]]+)\]", out, flags=re.MULTILINE)


def has_local_job_for(sess: str) -> bool:
    r = subprocess.run(["pgrep", "-f", rf"colab (exec|run).*-s {re.escape(sess)}\b"], capture_output=True)
    return r.returncode == 0


def session_status(sess: str) -> str:
    st = subprocess.run(["colab", "status", "-s", sess], capture_output=True, text=True)
    out = (st.stdout or "") + (st.stderr or "")
    if "Status: BUSY" in out:
        return "BUSY"
    if "Status: IDLE" in out:
        return "IDLE"
    return "UNKNOWN"


def main() -> None:
    log("Colab multi-session idle auto-stop guard started (idle limit = 5 min/session).")
    streaks: dict[str, int] = {}
    while True:
        time.sleep(60)
        sessions = list_sessions()
        for dead in list(streaks):
            if dead not in sessions:
                streaks.pop(dead, None)
        for sess in sessions:
            if has_local_job_for(sess):
                streaks[sess] = 0
                continue
            status = session_status(sess)
            if status == "IDLE":
                streaks[sess] = streaks.get(sess, 0) + 1
                log(f"Session [{sess}] IDLE with no local job ({streaks[sess]}/{IDLE_LIMIT}).")
                if streaks[sess] >= IDLE_LIMIT:
                    log(f"Idle limit reached for [{sess}] -> calling `colab stop -s {sess}`!")
                    r = subprocess.run(["colab", "stop", "-s", sess], capture_output=True, text=True)
                    log(f"colab stop -s {sess} rc={r.returncode}: {(r.stdout + r.stderr).strip()}")
                    u = subprocess.run(["colab", "usage"], capture_output=True, text=True)
                    log(f"Usage after stop: {(u.stdout + u.stderr).strip().replace(chr(10), ' | ')}")
                    streaks[sess] = 0
            else:
                streaks[sess] = 0


if __name__ == "__main__":
    main()
