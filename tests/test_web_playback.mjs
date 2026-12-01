// Deterministic playback checks using an audio clock, without speakers or a GPU.
import assert from "node:assert/strict";
import { test } from "node:test";
import { decodePCM, encodePCM, FRAME_BYTES, FRAME_SIZE } from "../src/molly/web/audio-utils.js";
import { PlaybackQueue } from "../src/molly/web/playback.js";
import { fakeAudio } from "./web_audio_fakes.mjs";

const silence = () => new ArrayBuffer(FRAME_BYTES);
const closeTo = (actual, expected) => assert.ok(Math.abs(actual - expected) < 1e-8, `${actual} != ${expected}`);

function setup(t, options = {}) {
  const audio = fakeAudio();
  const context = new audio.Context();
  context.state = "running";
  const errors = [];
  const playback = new PlaybackQueue(context, { ...options, onError: (message) => errors.push(message) });
  t.after(() => playback.stop());
  return { context, playback, errors };
}

test("PCM decoding reads little-endian samples and bounds codec overshoots", () => {
  const pcm = silence();
  const view = new DataView(pcm);
  view.setFloat32(0, 0.5, true);
  view.setFloat32(4, -0.25, true);
  view.setFloat32(8, 1.1, true);
  view.setFloat32(12, -1.1, true);
  assert.deepEqual([...decodePCM(pcm).slice(0, 4)], [0.5, -0.25, 1, -1]);
});

test("jittery arrivals are scheduled consecutively after the initial buffer", (t) => {
  const { context, playback } = setup(t);
  context.currentTime = 10;
  assert.equal(playback.enqueue(silence()), true);
  context.currentTime = 10.03;
  playback.enqueue(silence());
  context.currentTime = 10.13;
  playback.enqueue(silence());
  context.playbackSources.forEach((source, i) => closeTo(source.when, 10.16 + i * 0.08));
});

test("24 kHz buffers keep the correct duration on a 48 kHz context", (t) => {
  const { context, playback } = setup(t);
  playback.enqueue(encodePCM(new Float32Array(FRAME_SIZE).fill(0.25)));
  const buffer = context.buffers[0];
  assert.equal(context.sampleRate, 48000);
  assert.equal(buffer.sampleRate, 24000);
  assert.equal(buffer.numberOfChannels, 1);
  assert.equal(buffer.length, FRAME_SIZE);
  assert.equal(buffer.duration, 0.08);
  assert.equal(buffer.getChannelData(0)[0], 0.25);
  assert.equal(context.playbackSources[0].destination, context.destination);
});

test("an underrun starts a new short buffer and completed sources are released", (t) => {
  const { context, playback } = setup(t);
  playback.enqueue(silence());
  const first = context.playbackSources[0];
  context.currentTime = 1;
  first.end();
  playback.enqueue(silence());
  closeTo(context.playbackSources[1].when, 1.16);
  assert.equal(first.disconnects, 1);
  playback.stop();
  assert.equal(first.stops, 0, "finished sources are no longer retained in the queue");
});

test("Stop cancels both playing and future sources, and late frames stay silent", (t) => {
  const { context, playback } = setup(t);
  playback.enqueue(silence());
  playback.enqueue(silence());
  context.currentTime = 0.2;
  playback.stop();
  playback.stop();
  assert.ok(context.playbackSources.every((source) => source.stops === 1 && source.disconnects === 1));
  assert.equal(playback.enqueue(silence()), false);
  assert.equal(context.playbackSources.length, 2);
  assert.equal(context.closes, 0, "the capture owner closes the shared context");
});

test("a steady stream recovers from an 880 ms stall and an eleven-frame burst", (t) => {
  const { context, playback, errors } = setup(t);
  for (let i = 0; i < 38; i++) {
    context.currentTime = i * 0.08;
    assert.equal(playback.enqueue(silence()), true);
    for (const source of context.playbackSources) {
      if (source.onended && source.when + source.buffer.duration <= context.currentTime) source.end();
    }
  }
  context.currentTime += 0.88;
  const burstStart = context.playbackSources.length;
  for (let i = 0; i < 11; i++) {
    assert.equal(playback.enqueue(encodePCM(new Float32Array(FRAME_SIZE).fill(i / 16))), true);
  }
  const burst = context.playbackSources.slice(burstStart);
  assert.ok(burst.slice(0, -1).every((source) => source.stops === 1 && source.disconnects === 1));
  const newest = burst.at(-1);
  assert.equal(newest.stops, 0);
  assert.equal(newest.buffer.getChannelData(0)[0], 10 / 16);
  closeTo(newest.when, context.currentTime + 0.16);
  assert.ok(playback.nextStartTime - context.currentTime <= 1);
  assert.equal(playback.sources.size, 1, "finished and cancelled sources are released");
  context.currentTime += 0.08;
  assert.equal(playback.enqueue(silence()), true);
  closeTo(context.playbackSources.at(-1).when, newest.when + 0.08);
  assert.equal(playback.stopped, false);
  assert.deepEqual(errors, []);
});

test("recovery preserves the playing frame and Stop cancels the recovered queue", (t) => {
  const { context, playback, errors } = setup(t);
  for (let i = 0; i < 10; i++) playback.enqueue(silence());
  const [playing, ...stale] = context.playbackSources;
  context.currentTime = 0.2; // The first frame plays from 0.16 to 0.24.
  for (let i = 0; i < 4; i++) assert.equal(playback.enqueue(silence()), true);
  assert.equal(playing.stops, 0);
  assert.equal(playing.disconnects, 0);
  assert.ok(stale.every((source) => source.stops === 1 && source.disconnects === 1));
  assert.equal(context.closes, 0);
  assert.deepEqual(errors, []);
  playing.end();
  assert.equal(playing.disconnects, 1);
  playback.stop();
  playback.stop();
  assert.equal(playing.stops, 0, "the completed frame is not stopped again");
  assert.ok(context.playbackSources.slice(1).every((source) => source.stops === 1 && source.disconnects === 1));
  assert.equal(playback.sources.size, 0);
  assert.equal(playback.enqueue(silence()), false);
});

test("recovery waits for the playing frame even with a shorter jitter buffer", (t) => {
  const { context, playback, errors } = setup(t, { bufferSeconds: 0.01, maxQueueSeconds: 0.2 });
  playback.enqueue(silence());
  playback.enqueue(silence());
  context.currentTime = 0.02;
  assert.equal(playback.enqueue(silence()), true);
  const [playing, stale, newest] = context.playbackSources;
  assert.equal(playing.stops, 0);
  assert.equal(stale.stops, 1);
  closeTo(newest.when, playing.when + playing.buffer.duration);
  assert.ok(playback.nextStartTime - context.currentTime <= 0.2);
  assert.deepEqual(errors, []);
  playback.stop();
  assert.ok(context.playbackSources.every((source) => source.stops === 1 && source.disconnects === 1));
  assert.equal(playback.enqueue(silence()), false);
});

test("repeated overflows keep playback bounded and accept later audio", (t) => {
  const { context, playback, errors } = setup(t);
  for (let stall = 0; stall < 3; stall++) {
    context.currentTime += 2;
    for (const source of context.playbackSources) {
      if (source.onended && source.when + source.buffer.duration <= context.currentTime) source.end();
    }
    for (let i = 0; i < 35; i++) {
      assert.equal(playback.enqueue(silence()), true);
      assert.ok(playback.nextStartTime - context.currentTime <= 1);
      assert.ok(playback.sources.size <= 10);
    }
  }
  assert.equal(playback.stopped, false);
  assert.deepEqual(errors, []);
  assert.ok(context.playbackSources.some((source) => source.stops === 1));
  assert.equal(context.playbackSources.at(-1).stops, 0);
});

for (const invalid of [() => new ArrayBuffer(3), () => encodePCM([]), () => {
  const pcm = silence();
  new DataView(pcm).setFloat32(0, NaN, true);
  return pcm;
}]) {
  test("invalid audio cancels queued sources and surfaces an error", (t) => {
    const { context, playback, errors } = setup(t);
    playback.enqueue(silence());
    assert.equal(playback.enqueue(invalid()), false);
    assert.match(errors[0], /invalid audio/i);
    assert.equal(context.playbackSources[0].stops, 1);
  });
}

test("a suspended context does not accumulate speech that plays unexpectedly later", (t) => {
  const { context, playback, errors } = setup(t);
  playback.enqueue(silence());
  context.state = "suspended";
  assert.equal(playback.enqueue(silence()), false);
  assert.match(errors[0], /paused/i);
  context.state = "running";
  assert.equal(playback.enqueue(silence()), false);
  assert.equal(context.playbackSources[0].stops, 1);
});

test("a browser playback failure clears earlier scheduled sources", (t) => {
  const { context, playback, errors } = setup(t);
  playback.enqueue(silence());
  context.createBufferSource = () => { throw new Error("audio output unavailable"); };
  assert.equal(playback.enqueue(silence()), false);
  assert.match(errors[0], /could not be played/i);
  assert.equal(context.playbackSources[0].stops, 1);
});
