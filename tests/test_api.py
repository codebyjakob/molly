"""CPU-only API protocol and session checks: `uv run --extra api python tests/test_api.py`."""

import threading
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch
from fastapi.testclient import TestClient

from molly.api import create_app
from molly.config import FRAME_SIZE, SAMPLE_RATE


class FakeChat:
    batch_size = 1

    def __init__(self):
        self.starts, self.stops, self.frames = [], 0, []
        self.threads = set()
        self.mimi = SimpleNamespace(stop_streaming=self.stop)

    def start(self, **kwargs):
        self.starts.append(kwargs)
        self.count = 0
        self.threads.add(threading.get_ident())

    def feed(self, frame):
        self.threads.add(threading.get_ident())
        self.frames.append(frame.copy())
        self.count += 1
        if self.count == 1:
            return None, None  # codec/model warm-up
        return torch.from_numpy(frame.copy()) * 0.5, [" hello"]

    def stop(self):
        self.threads.add(threading.get_ident())
        self.stops += 1


def ready(ws):
    assert ws.receive_json() == {
        "type": "ready",
        "sample_rate": SAMPLE_RATE,
        "frame_size": FRAME_SIZE,
        "channels": 1,
        "sample_format": "float32le",
    }


def test_page_and_static_assets():
    chat = FakeChat()
    with TestClient(create_app(chat)) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert page.headers["content-type"].startswith("text/html")
        assert 'src="/static/app.js"' in page.text
        script = client.get("/static/app.js")
        assert script.status_code == 200 and "javascript" in script.headers["content-type"]
        session_script = client.get("/static/session.js")
        assert session_script.status_code == 200 and "javascript" in session_script.headers["content-type"]
        assert client.get("/health").json() == {"status": "ok"}
    assert not chat.starts and chat.stops == 0


def test_stream_and_reconnect():
    chat = FakeChat()
    frame = np.linspace(-1, 1, FRAME_SIZE, dtype="<f4")
    web = create_app(chat, voice="NATF2.pt", role="Be helpful.")
    main_thread = threading.get_ident()
    with TestClient(web) as client:
        assert client.get("/health").json() == {"status": "ok"}
        for _ in range(2):
            with client.websocket_connect("/ws/audio") as ws:
                ready(ws)
                ws.send_bytes(frame.tobytes())  # warm-up emits no messages
                ws.send_bytes(frame.tobytes())
                actual = np.frombuffer(ws.receive_bytes(), dtype="<f4")
                np.testing.assert_array_equal(actual, frame * 0.5)
                assert ws.receive_json() == {"type": "text", "text": " hello"}
    assert chat.starts == [{"voice": "NATF2.pt", "role": "Be helpful."}] * 2
    assert chat.stops == 2
    assert len(chat.frames) == 4
    np.testing.assert_array_equal(chat.frames[0], frame[None])
    assert len(chat.threads) == 1 and main_thread not in chat.threads


def test_busy_session():
    chat = FakeChat()
    with TestClient(create_app(chat)) as client, client.websocket_connect("/ws/audio") as first:
        ready(first)
        with client.websocket_connect("/ws/audio") as second:
            message = second.receive()
            assert message["type"] == "websocket.close" and message["code"] == 1013
        assert len(chat.starts) == 1 and chat.stops == 0
        assert client.get("/health").status_code == 200
    assert chat.stops == 1


def test_bad_frames():
    invalid = [
        b"short",
        np.zeros(FRAME_SIZE + 1, dtype="<f4").tobytes(),
        np.full(FRAME_SIZE, np.nan, dtype="<f4").tobytes(),
        np.full(FRAME_SIZE, np.inf, dtype="<f4").tobytes(),
        np.full(FRAME_SIZE, 1.1, dtype="<f4").tobytes(),
        "text instead of audio",
    ]
    chat = FakeChat()
    with TestClient(create_app(chat)) as client:
        for payload in invalid:
            with client.websocket_connect("/ws/audio") as ws:
                ready(ws)
                if isinstance(payload, str):
                    ws.send_text(payload)
                else:
                    ws.send_bytes(payload)
                message = ws.receive()
                assert message["type"] == "websocket.close" and message["code"] == 1003
    assert not chat.frames and chat.stops == len(invalid)


def test_model_error_releases_session():
    class BrokenChat(FakeChat):
        def feed(self, frame):
            raise RuntimeError("fake inference failure")

    chat = BrokenChat()
    with TestCase().assertLogs("molly.api", level="ERROR"), TestClient(create_app(chat)) as client:
        for _ in range(2):
            with client.websocket_connect("/ws/audio") as ws:
                ready(ws)
                ws.send_bytes(np.zeros(FRAME_SIZE, dtype="<f4").tobytes())
                message = ws.receive()
                assert message["type"] == "websocket.close" and message["code"] == 1011
                assert message["reason"] == "Voice session failed"
    assert len(chat.starts) == chat.stops == 2


def test_server_responds_during_inference():
    entered, release = threading.Event(), threading.Event()

    class SlowChat(FakeChat):
        def feed(self, frame):
            entered.set()
            assert release.wait(5), "test did not release inference"
            return torch.from_numpy(frame.copy()), [""]

    chat = SlowChat()
    with TestClient(create_app(chat)) as client, client.websocket_connect("/ws/audio") as ws:
        ready(ws)
        ws.send_bytes(np.zeros(FRAME_SIZE, dtype="<f4").tobytes())
        assert entered.wait(5), "inference did not start"
        try:
            assert client.get("/health").status_code == 200
            with client.websocket_connect("/ws/audio") as second:
                assert second.receive()["code"] == 1013
        finally:
            release.set()
        assert len(ws.receive_bytes()) == FRAME_SIZE * 4
    assert chat.stops == 1


def test_disconnect_during_inference():
    entered, release = threading.Event(), threading.Event()

    class SlowChat(FakeChat):
        def feed(self, frame):
            entered.set()
            assert release.wait(5), "test did not release inference"
            return torch.from_numpy(frame.copy()), [""]

    chat = SlowChat()
    # Allow a frame to finish shortly after the client cancels its connection.
    finish_frame = threading.Timer(0.1, release.set)
    with TestClient(create_app(chat)) as client:
        try:
            with client.websocket_connect("/ws/audio") as ws:
                ready(ws)
                ws.send_bytes(np.zeros(FRAME_SIZE, dtype="<f4").tobytes())
                assert entered.wait(5), "inference did not start"
                finish_frame.start()
        finally:
            release.set()
            if finish_frame.ident is not None:
                finish_frame.join()
        assert chat.stops == 1


if __name__ == "__main__":
    test_page_and_static_assets()
    test_stream_and_reconnect()
    test_busy_session()
    test_bad_frames()
    test_model_error_releases_session()
    test_server_responds_during_inference()
    test_disconnect_during_inference()
    print("API checks passed (CPU; no model downloads).")
