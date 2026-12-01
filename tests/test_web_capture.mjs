import assert from "node:assert/strict";
import { test } from "node:test";
import { MicrophoneCapture } from "../src/molly/web/audio.js";
import { FRAME_BYTES } from "../src/molly/web/audio-utils.js";
import { deferred, fakeAudio } from "./web_audio_fakes.mjs";

function setup(t) {
  const audio = fakeAudio();
  const frames = [], levels = [], states = [], errors = [];
  const capture = new MicrophoneCapture({
    onFrame: (frame) => frames.push(frame),
    onLevel: (level) => levels.push(level),
    onState: (state) => states.push(state),
    onError: (message) => errors.push(message),
    createContext: () => new audio.Context(),
    createNode: (...args) => new audio.Node(...args),
    getMedia: (options) => audio.getMedia(options),
  });
  t.after(() => capture.stop());
  return { audio, capture, frames, levels, states, errors };
}

test("prepare unlocks audio; start alone requests permission and forwards worklet frames", async (t) => {
  const { audio, capture, frames, levels, states } = setup(t);
  await capture.prepare();
  assert.equal(audio.requests.length, 0, "no microphone request before the conversation is ready");
  assert.match(audio.contexts[0].moduleURL.href, /capture-worklet\.js$/);
  await capture.start();
  assert.equal(audio.requests.length, 1);
  assert.equal(audio.requests[0].audio.autoGainControl, false);
  assert.equal(audio.nodes[0].options.channelCount, 1);
  assert.equal(audio.nodes[0].name, "molly-capture");
  assert.equal(states.at(-1), "active");
  const pcm = new ArrayBuffer(FRAME_BYTES);
  audio.nodes[0].frame(pcm, 0.4);
  assert.deepEqual(frames, [pcm]);
  assert.equal(levels.at(-1), 0.4);
  const staleHandler = audio.nodes[0].port.onmessage;
  capture.stop();
  assert.equal(audio.streams[0].getTracks()[0].stops, 1);
  assert.equal(audio.contexts[0].closes, 1);
  assert.equal(audio.contexts[0].sources[0].disconnects, 1);
  assert.equal(audio.nodes[0].disconnects, 1);
  assert.equal(levels.at(-1), 0);
  staleHandler({ data: { pcm, level: 1 } });
  assert.equal(frames.length, 1, "late worklet messages cannot send after Stop");
});

test("permission granted after Stop immediately releases the late microphone stream", async (t) => {
  const { audio, capture, states, frames } = setup(t);
  const permission = deferred();
  audio.getMedia = () => permission.promise;
  await capture.prepare();
  const starting = capture.start();
  await Promise.resolve();
  assert.equal(states.at(-1), "requesting");
  capture.stop();
  const stream = audio.makeStream();
  permission.resolve(stream);
  await starting;
  assert.equal(stream.getTracks()[0].stops, 1);
  assert.equal(audio.nodes.length, 0);
  assert.equal(frames.length, 0);
  assert.equal(states.at(-1), "off");
});

test("an old permission response cannot take over a restarted capture", async (t) => {
  const { audio, capture, states } = setup(t);
  const oldPermission = deferred();
  audio.getMedia = () => oldPermission.promise;
  await capture.prepare();
  const oldStart = capture.start();
  await Promise.resolve();
  capture.stop();
  audio.getMedia = async () => audio.makeStream();
  await capture.prepare();
  await capture.start();
  const current = audio.streams[0];
  const old = audio.makeStream();
  oldPermission.resolve(old);
  await oldStart;
  assert.equal(old.getTracks()[0].stops, 1);
  assert.equal(current.getTracks()[0].stops, 0);
  assert.equal(states.at(-1), "active");
  assert.equal(audio.nodes.length, 1);
});

test("Stop while the worklet loads prevents a later microphone request", async (t) => {
  const { audio, capture } = setup(t);
  const module = deferred();
  audio.moduleReady = module.promise;
  const prepared = capture.prepare();
  const starting = capture.start();
  capture.stop();
  module.resolve();
  await Promise.all([prepared, starting]);
  assert.equal(audio.requests.length, 0);
  assert.equal(audio.nodes.length, 0);
});

for (const name of ["NotAllowedError", "NotFoundError", "NotReadableError"]) {
  test(`${name} releases audio resources and reports a useful message`, async (t) => {
    const { audio, capture, errors, states } = setup(t);
    audio.getMedia = async () => { throw new DOMException("test", name); };
    await capture.prepare();
    await capture.start();
    assert.equal(states.at(-1), "off");
    assert.equal(errors.length, 1);
    assert.match(errors[0], /microphone/i);
    assert.equal(audio.contexts[0].closes, 1);
  });
}

test("a failed processor or unplugged microphone stops capture", async (t) => {
  const { audio, capture, errors } = setup(t);
  await capture.prepare();
  await capture.start();
  audio.nodes[0].dispatchEvent(new Event("processorerror"));
  assert.equal(audio.streams[0].getTracks()[0].stops, 1);
  await capture.prepare();
  await capture.start();
  audio.streams[1].getTracks()[0].dispatchEvent(new Event("ended"));
  assert.equal(audio.streams[1].getTracks()[0].stops, 1);
  assert.equal(errors.length, 2);
});
