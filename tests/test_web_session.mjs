// Run with: node --test tests/test_web_session.mjs (no packages or GPU needed).
import assert from "node:assert/strict";
import { test } from "node:test";
import { VoiceSession } from "../src/molly/web/session.js";
import { FRAME_BYTES } from "../src/molly/web/audio-utils.js";
import { fakeAudio, installGlobals } from "./web_audio_fakes.mjs";

class FakeSocket {
  constructor(url) {
    this.url = url;
    this.readyState = 0;
    this.handlers = new Map();
    this.closes = [];
    this.sent = [];
    this.bufferedAmount = 0;
  }
  addEventListener(type, handler) {
    const handlers = this.handlers.get(type) || [];
    handlers.push(handler);
    this.handlers.set(type, handlers);
  }
  emit(type, event = {}) {
    for (const handler of this.handlers.get(type) || []) handler(event);
  }
  open() {
    this.readyState = 1;
    this.emit("open");
  }
  ready() {
    this.emit("message", { data: JSON.stringify({ type: "ready", sample_rate: 24000, frame_size: 1920, channels: 1, sample_format: "float32le" }) });
  }
  send(pcm) {
    this.sent.push(pcm);
  }
  close(code, reason) {
    this.readyState = 2;
    this.closes.push({ code, reason });
  }
  serverClose(code = 1000) {
    this.readyState = 3;
    this.emit("close", { code });
  }
}

function setup(t, pageURL = "https://demo.example/") {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const sockets = [], changes = [], audioFrames = [];
  const session = new VoiceSession({
    pageURL,
    onChange: (change) => changes.push(change),
    onAudio: (pcm) => audioFrames.push(pcm),
    makeSocket: (url) => {
      const socket = new FakeSocket(url);
      sockets.push(socket);
      return socket;
    },
  });
  t.after(() => session.dispose());
  return { session, sockets, changes, audioFrames };
}

test("Start waits for the server ready message; duplicate Start is ignored", (t) => {
  const { session, sockets, changes } = setup(t);
  session.start();
  session.start();
  assert.equal(sockets.length, 1);
  assert.equal(sockets[0].url, "wss://demo.example/ws/audio");
  assert.equal(session.state, "connecting");
  sockets[0].open();
  assert.equal(session.state, "preparing");
  sockets[0].ready();
  assert.equal(session.state, "ready");
  t.mock.timers.tick(120000);
  assert.equal(session.state, "ready", "ready clears the preparation timeout");
  assert.deepEqual(changes.map(({ state }) => state), ["disconnected", "connecting", "preparing", "ready"]);
});

test("localhost uses an unencrypted WebSocket on the same port", (t) => {
  const { session, sockets } = setup(t, "http://localhost:8000/?ignored=true#fragment");
  session.start();
  assert.equal(sockets[0].url, "ws://localhost:8000/ws/audio");
});

for (const phase of ["connecting", "preparing", "ready"]) {
  test(`Stop works during ${phase} and permits a fresh Start after close`, (t) => {
    const { session, sockets } = setup(t);
    session.start();
    const first = sockets[0];
    if (phase !== "connecting") first.open();
    if (phase === "ready") first.ready();
    session.stop();
    session.stop();
    session.start();
    assert.equal(session.state, "stopping");
    assert.equal(first.closes.length, 1);
    assert.equal(sockets.length, 1, "no replacement socket while closing");
    first.emit("error"); // browsers may report an error when aborting a handshake
    first.ready();
    assert.equal(session.state, "stopping");
    first.serverClose(1006);
    assert.equal(session.state, "disconnected");
    session.start();
    sockets[1].open();
    first.ready();
    first.emit("error");
    first.serverClose(1011);
    assert.equal(session.state, "preparing", "stale events cannot affect the new session");
    sockets[1].ready();
    assert.equal(session.state, "ready");
  });
}

for (const [code, message] of [[1013, /another conversation/i], [1011, /failed on the server/i], [1006, /unexpectedly/i]]) {
  test(`server close ${code} reports a useful error and allows retry`, (t) => {
    const { session, sockets, changes } = setup(t);
    session.start();
    sockets[0].open();
    sockets[0].serverClose(code);
    assert.equal(session.state, "error");
    assert.match(changes.at(-1).message, message);
    session.start();
    assert.equal(sockets.length, 2);
  });
}

test("network errors are recoverable and late ready messages are ignored", (t) => {
  const { session, sockets } = setup(t);
  session.start();
  sockets[0].emit("error");
  assert.equal(session.state, "error");
  sockets[0].open();
  sockets[0].ready();
  assert.equal(session.state, "error");
  session.start();
  assert.equal(sockets.length, 2);
});

for (const opened of [false, true]) {
  test(`timeout covers ${opened ? "model preparation" : "connection establishment"}`, (t) => {
    const { session, sockets } = setup(t);
    session.start();
    if (opened) sockets[0].open();
    t.mock.timers.tick(120000);
    assert.equal(session.state, "error");
    assert.equal(sockets[0].closes.length, 1);
    sockets[0].ready();
    assert.equal(session.state, "error");
  });
}

test("a missing close event cannot leave the UI stuck in Stopping", (t) => {
  const { session, sockets } = setup(t);
  session.start();
  session.stop();
  t.mock.timers.tick(5000);
  assert.equal(session.state, "error");
  session.start();
  assert.equal(sockets.length, 2);
});

test("malformed initialization responses close the socket and allow retry", (t) => {
  const { session, sockets } = setup(t);
  session.start();
  sockets[0].open();
  sockets[0].emit("message", { data: "not JSON" });
  assert.equal(session.state, "error");
  assert.equal(sockets[0].closes.length, 1);
});

test("socket construction failures leave Start available", () => {
  const changes = [];
  const session = new VoiceSession({
    pageURL: "https://demo.example/",
    onChange: (change) => changes.push(change),
    makeSocket: () => { throw new Error("connection unavailable"); },
  });
  session.start();
  assert.equal(session.state, "error");
  assert.equal(session.socket, null);
  assert.match(changes.at(-1).message, /could not open/i);
});

test("leaving the page closes the socket and cancels pending timeouts", (t) => {
  const { session, sockets } = setup(t);
  session.start();
  session.dispose();
  assert.equal(sockets[0].closes.length, 1);
  t.mock.timers.tick(120000);
  sockets[0].open();
  sockets[0].ready();
  assert.equal(session.state, "disconnected");
});

test("microphone frames are sent only on a ready socket and excessive backlog ends the session", (t) => {
  const { session, sockets } = setup(t);
  const pcm = new ArrayBuffer(FRAME_BYTES);
  assert.equal(session.sendFrame(pcm), false);
  session.start();
  sockets[0].open();
  assert.equal(session.sendFrame(pcm), false);
  sockets[0].ready();
  assert.equal(session.sendFrame(pcm), true);
  assert.deepEqual(sockets[0].sent, [pcm]);
  sockets[0].bufferedAmount = FRAME_BYTES * 12;
  assert.equal(session.sendFrame(pcm), false);
  assert.equal(session.state, "error");
  assert.equal(sockets[0].sent.length, 1);
});

test("an incompatible server format is rejected before capture", (t) => {
  const { session, sockets } = setup(t);
  session.start();
  sockets[0].open();
  sockets[0].emit("message", { data: JSON.stringify({ type: "ready", sample_rate: 48000 }) });
  assert.equal(session.state, "error");
});

test("binary audio is delivered only for the current ready session", (t) => {
  const { session, sockets, audioFrames } = setup(t);
  const pcm = new ArrayBuffer(FRAME_BYTES);
  session.start();
  sockets[0].open();
  sockets[0].emit("message", { data: pcm });
  assert.equal(audioFrames.length, 0);
  sockets[0].ready();
  sockets[0].emit("message", { data: pcm });
  assert.equal(audioFrames.length, 1);
  session.stop();
  sockets[0].emit("message", { data: pcm });
  sockets[0].serverClose();
  session.start();
  sockets[1].open();
  sockets[1].ready();
  sockets[0].emit("message", { data: pcm });
  assert.equal(audioFrames.length, 1);
  sockets[1].emit("message", { data: pcm });
  assert.equal(audioFrames.length, 2);
});

test("the page buttons and separate status labels follow the session lifecycle", async (t) => {
  class Element extends EventTarget {
    disabled = false;
    dataset = {};
    childNodes = [];
    clientHeight = 110;
    scrollOffset = 0;
    get textContent() { return this.childNodes.map((node) => node.textContent).join(""); }
    set textContent(text) { this.childNodes = text ? [{ textContent: String(text) }] : []; }
    append(text) { this.childNodes.push({ textContent: String(text) }); }
    // Synthetic content height lets the page test exercise scrolling without layout.
    get scrollHeight() { return Math.max(this.clientHeight, this.textContent.length * 10); }
    get scrollTop() { return this.scrollOffset; }
    set scrollTop(value) {
      this.scrollOffset = Math.max(0, Math.min(value, this.scrollHeight - this.clientHeight));
    }
    value = 0;
    classList = { add() {}, remove() {} };
    click() { if (!this.disabled) this.dispatchEvent(new Event("click")); }
  }
  const ids = ["server-status", "server-detail", "check-server", "start", "stop", "session-status", "session-detail", "microphone-level", "microphone-status", "transcript"];
  const elements = Object.fromEntries(ids.map((id) => [id, new Element()]));
  const page = new EventTarget();
  page.location = { href: "https://demo.example/" };
  const sockets = [];
  const audio = fakeAudio();
  installGlobals(t, {
    document: { querySelector: (selector) => elements[selector.slice(1)] },
    window: page,
    WebSocket: class extends FakeSocket {
      constructor(url) { super(url); sockets.push(this); }
    },
    fetch: async () => ({ ok: true, json: async () => ({ status: "ok" }) }),
    AudioContext: audio.Context,
    AudioWorkletNode: audio.Node,
    navigator: { mediaDevices: { getUserMedia: audio.getMedia } },
  });
  t.after(() => page.dispatchEvent(new Event("pagehide")));

  await import("../src/molly/web/app.js");
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(elements.start.disabled, false);
  assert.equal(elements.stop.disabled, true);
  assert.equal(elements["server-status"].textContent, "Server available");
  elements.start.click();
  assert.equal(elements.start.disabled, true);
  assert.equal(elements.stop.disabled, false);
  assert.equal(elements["session-status"].textContent, "Connecting…");
  sockets[0].open();
  assert.equal(elements["session-status"].textContent, "Preparing conversation…");
  sockets[0].ready();
  assert.equal(elements["session-status"].textContent, "Session ready");
  assert.equal(elements["server-status"].textContent, "Server available");
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(elements["session-status"].textContent, "Listening");
  audio.nodes[0].frame(new ArrayBuffer(FRAME_BYTES), 0.6);
  assert.equal(sockets[0].sent.length, 1);
  assert.equal(elements["microphone-level"].value, 0.6);
  sockets[0].emit("message", { data: JSON.stringify({ type: "text", text: "Hello" }) });
  assert.equal(elements.transcript.textContent, "Hello");
  const firstTextNode = elements.transcript.childNodes[0];
  const history = " word".repeat(30);
  sockets[0].emit("message", { data: JSON.stringify({ type: "text", text: history }) });
  assert.equal(elements.transcript.textContent, `Hello${history}`);
  assert.equal(elements.transcript.childNodes[0], firstTextNode, "new text preserves existing text nodes");
  assert.equal(elements.transcript.scrollTop, elements.transcript.scrollHeight - elements.transcript.clientHeight,
    "new text follows the bottom as the transcript grows");
  elements.transcript.scrollTop = 0;
  sockets[0].emit("message", { data: JSON.stringify({ type: "text", text: " more" }) });
  assert.equal(elements.transcript.scrollTop, 0, "reading older text is not interrupted");
  elements.transcript.scrollTop = elements.transcript.scrollHeight - elements.transcript.clientHeight;
  sockets[0].emit("message", { data: JSON.stringify({ type: "text", text: " latest" }) });
  assert.equal(elements.transcript.scrollTop, elements.transcript.scrollHeight - elements.transcript.clientHeight,
    "returning to the bottom resumes following new text");
  sockets[0].emit("message", { data: new ArrayBuffer(FRAME_BYTES) });
  assert.equal(audio.contexts[0].playbackSources.length, 1);
  assert.equal(audio.contexts[0].playbackSources[0].buffer.sampleRate, 24000);
  // A stalled downlink delivers a burst; recovery must leave capture and the socket live.
  audio.contexts[0].currentTime = 0.88;
  audio.contexts[0].playbackSources[0].end();
  for (let i = 0; i < 11; i++) {
    sockets[0].emit("message", { data: new ArrayBuffer(FRAME_BYTES) });
  }
  const burst = audio.contexts[0].playbackSources.slice(1);
  assert.ok(burst.slice(0, -1).every((source) => source.stops === 1));
  assert.equal(burst.at(-1).stops, 0);
  assert.equal(elements["session-status"].textContent, "Listening");
  assert.equal(elements.start.disabled, true);
  assert.equal(elements.stop.disabled, false);
  assert.equal(sockets[0].closes.length, 0);
  assert.equal(audio.contexts[0].closes, 0);
  assert.equal(audio.streams[0].getTracks()[0].stops, 0);
  audio.nodes[0].frame(new ArrayBuffer(FRAME_BYTES), 0.5);
  assert.equal(sockets[0].sent.length, 2, "microphone frames still reach the server after recovery");
  sockets[0].emit("message", { data: JSON.stringify({ type: "text", text: " again" }) });
  assert.equal(elements.transcript.textContent, `Hello${history} more latest again`);
  elements.stop.click();
  assert.equal(elements.start.disabled, true);
  assert.equal(elements.stop.disabled, true);
  assert.equal(elements["microphone-level"].value, 0);
  assert.equal(audio.streams[0].getTracks()[0].stops, 1);
  assert.equal(audio.contexts[0].playbackSources[0].stops, 0, "the completed frame is already released");
  assert.deepEqual(audio.contexts[0].stopCountsAtClose, [0, ...Array(11).fill(1)],
    "cancel recovered speech before closing the audio context");
  sockets[0].serverClose();
  assert.equal(elements.start.disabled, false);
  assert.equal(elements.stop.disabled, true);
  assert.equal(elements["session-status"].textContent, "Disconnected");
  elements.start.click();
  assert.equal(elements.transcript.textContent, "Waiting for Molly’s words…");
  assert.equal(elements.transcript.scrollTop, 0, "a new session resets the transcript scroll position");
  sockets[1].open();
  sockets[1].ready();
  await new Promise((resolve) => setImmediate(resolve));
  sockets[0].emit("message", { data: new ArrayBuffer(FRAME_BYTES) });
  assert.equal(audio.contexts[1].playbackSources.length, 0, "the old session cannot speak after restart");
  sockets[1].emit("message", { data: new ArrayBuffer(FRAME_BYTES) });
  assert.equal(audio.contexts[1].playbackSources.length, 1);
  elements.stop.click();
  sockets[1].serverClose();
  assert.ok(audio.contexts.every((context) => context.closes === 1));
});
