"""Live full-duplex voice chat through a microphone and speakers (`molly live`).

A PortAudio stream exchanges 80 ms blocks at 24 kHz with two queues; the main thread turns each
microphone frame into one agent frame (~20 ms of GPU time for the int4 7B model on an RTX 3070,
so it keeps up with a few blocks of mouth-to-ear delay). If the GPU ever falls behind, the
oldest frames are dropped instead of letting the delay grow.

Use headphones: the model has no echo cancellation and would hear (and answer) itself through
speakers.
"""

from __future__ import annotations

import queue
import sys
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .chat import DuplexChat
from .config import FRAME_SIZE, SAMPLE_RATE

PAUSE_FRAMES = 12  # ~1 s without agent text ends the printed line


def list_devices() -> str:
    import sounddevice

    return str(sounddevice.query_devices())


def run_live(
    chat: DuplexChat,
    input_device: int | str | None = None,
    output_device: int | str | None = None,
    record: str | Path | None = None,
    max_lag_frames: int = 3,
    write: Callable[[str], None] = sys.stdout.write,
) -> None:
    """Talk to `chat` (already `start`ed) until Ctrl+C. With `record`, writes a stereo WAV with
    the agent on channel 0 and the user on channel 1, time-aligned as the model saw them (the
    layout `molly prepare` reads)."""
    import sounddevice
    import soundfile

    mic: queue.Queue[np.ndarray] = queue.Queue()
    speaker: deque[np.ndarray] = deque()
    stats = {"underruns": 0, "dropped": 0, "playing": False}

    def callback(indata, outdata, frames, _time, status) -> None:
        mic.put(indata[:, 0].copy())
        if speaker:
            outdata[:, 0] = speaker.popleft()
        else:
            outdata.fill(0)
            stats["underruns"] += stats["playing"]

    recorder = soundfile.SoundFile(str(record), "w", SAMPLE_RATE, 2) if record else None
    pending_user: deque[np.ndarray] = deque()  # the agent answers frame n one step later
    silent, line_open, note = 0, False, chat.note[0]
    stream = sounddevice.Stream(
        samplerate=SAMPLE_RATE,
        blocksize=FRAME_SIZE,
        channels=1,
        dtype="float32",
        latency="low",
        device=(input_device, output_device),
        callback=callback,
    )
    write("Listening; speak whenever you like (Ctrl+C to stop).\n")
    started = time.perf_counter()
    try:
        with stream:
            while True:
                frame = mic.get()
                while mic.qsize() > max_lag_frames:  # fell behind: catch up by skipping input
                    frame = mic.get()
                    stats["dropped"] += 1
                pcm, pieces = chat.feed(frame[None])
                pending_user.append(frame)
                if chat.note[0] != note:  # the listener has made up its mind, or changed it
                    note = chat.note[0]
                    write(("\n" if line_open else "") + f"[note] {note}\n")
                    line_open = False
                if pcm is None:
                    continue
                agent = pcm[0].cpu().numpy()
                speaker.append(agent)
                stats["playing"] = True
                while len(speaker) > max_lag_frames:
                    speaker.popleft()
                if recorder is not None:
                    recorder.write(np.stack((agent, pending_user.popleft()), axis=1))
                text = pieces[0]
                if text:
                    write(text.lstrip() if not line_open else text)
                    silent, line_open = 0, True
                elif line_open and (silent := silent + 1) >= PAUSE_FRAMES:
                    write("\n")
                    line_open = False
                sys.stdout.flush()
    except KeyboardInterrupt:
        pass
    finally:
        if recorder is not None:
            recorder.close()
        minutes = (time.perf_counter() - started) / 60
        write(
            f"\n{minutes:.1f} min; {stats['dropped']} input frames dropped (GPU too slow), "
            f"{stats['underruns']} output underruns" + (f"; recorded to {record}" if record else "") + "\n"
        )
