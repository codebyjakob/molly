"""Browser audio transport around an already loaded, batch-size-one `DuplexChat`.

`create_app(chat, voice=..., role=...)` returns an ASGI app for Modal or Uvicorn. It
owns one conversation at a time; the caller loads the model and codec before calling it.

Protocol at `/ws/audio`: the server sends a `ready` JSON message after resetting the
conversation. Each client binary message is exactly one mono, 24 kHz, 80 ms frame
(1920 little-endian float32 samples in [-1, 1]). Send silence too, including while
the agent speaks. Agent audio uses the same binary format; JSON `text` messages
contain incremental assistant text. The browser handles resampling and playback.
"""

from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path

import numpy as np
from anyio import CancelScope
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .chat import DuplexChat
from .config import FRAME_SIZE, SAMPLE_RATE

log = logging.getLogger(__name__)
PCM = np.dtype("<f4")
WEB_DIR = Path(__file__).with_name("web")


class InvalidAudio(ValueError):
    """A client message does not match the audio protocol."""


async def receive_frames(ws: WebSocket):
    """Validate client messages and yield writable `[1, FRAME_SIZE]` PCM frames."""
    while True:
        message = await ws.receive()
        if message["type"] == "websocket.disconnect":
            return
        payload = message.get("bytes")
        if payload is None or len(payload) != FRAME_SIZE * PCM.itemsize:
            raise InvalidAudio(f"Send binary frames of {FRAME_SIZE} float32 samples")
        frame = np.frombuffer(payload, dtype=PCM)
        if not np.isfinite(frame).all() or (np.abs(frame) > 1).any():
            raise InvalidAudio("Audio samples must be finite and in [-1, 1]")
        yield frame.copy().reshape(1, FRAME_SIZE)


def _feed(chat: DuplexChat, frame: np.ndarray) -> tuple[bytes | None, list[str] | None]:
    """Keep inference and the GPU-to-host audio copy on the model worker."""
    audio, text = chat.feed(frame)
    pcm = None if audio is None else audio[0].detach().float().cpu().numpy().astype(PCM).tobytes()
    return pcm, text


async def send_result(ws: WebSocket, audio: bytes | None, text: list[str] | None) -> None:
    """Send already serialized audio and optional text for the single conversation."""
    if audio is not None:
        await ws.send_bytes(audio)
    if text and text[0]:
        await ws.send_json({"type": "text", "text": text[0]})


def create_app(chat: DuplexChat, *, voice: str | Path | None = None, role: str | None = None) -> FastAPI:
    """Register routes using a loaded chat; reuse weights and reset state per connection."""
    if chat.batch_size != 1:
        raise ValueError("The browser API requires a batch-size-one chat")
    busy = asyncio.Lock()
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="molly-api")

    async def run_model(fn, *args, **kwargs):
        return await asyncio.get_running_loop().run_in_executor(worker, partial(fn, *args, **kwargs))

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            worker.shutdown(wait=True, cancel_futures=True)

    web = FastAPI(lifespan=lifespan)
    web.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @web.get("/", response_class=FileResponse, include_in_schema=False)
    async def index():
        return FileResponse(WEB_DIR / "index.html", media_type="text/html")

    @web.get("/health")
    async def health():
        return {"status": "ok"}

    @web.websocket("/ws/audio")
    async def stream(ws: WebSocket):
        await ws.accept()
        if busy.locked():
            await ws.close(code=1013, reason="A conversation is already active")
            return
        async with busy:
            try:
                await run_model(chat.start, voice=voice, role=role)
                await ws.send_json(
                    {
                        "type": "ready",
                        "sample_rate": SAMPLE_RATE,
                        "frame_size": FRAME_SIZE,
                        "channels": 1,
                        "sample_format": "float32le",
                    }
                )
                async for frame in receive_frames(ws):
                    audio, text = await run_model(_feed, chat, frame)
                    await send_result(ws, audio, text)
            except WebSocketDisconnect:
                pass
            except InvalidAudio as exc:
                await ws.close(code=1003, reason=str(exc))
            except Exception:
                log.exception("Voice session failed")
                await ws.close(code=1011, reason="Voice session failed")
            finally:
                # The same worker finishes any in-flight frame before stopping the codec.
                with CancelScope(shield=True):
                    await run_model(chat.mimi.stop_streaming)

    return web
