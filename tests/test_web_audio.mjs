// Pure signal-processing and worklet checks: node --test tests/test_web_audio.mjs
import assert from "node:assert/strict";
import { test } from "node:test";
import { AudioFrameEncoder, encodePCM, FRAME_BYTES, FRAME_SIZE, microphoneLevel } from "../src/molly/web/audio-utils.js";

function decode(pcm) {
  const view = new DataView(pcm);
  return Float32Array.from({ length: pcm.byteLength / 4 }, (_, i) => view.getFloat32(i * 4, true));
}

function encode(rate, samples, chunks = [samples.length]) {
  const frames = [];
  const encoder = new AudioFrameEncoder(rate, ({ pcm }) => frames.push(decode(pcm)));
  let offset = 0, chunk = 0;
  while (offset < samples.length) {
    const end = Math.min(samples.length, offset + chunks[chunk++ % chunks.length]);
    encoder.push(samples.subarray(offset, end));
    offset = end;
  }
  const output = new Float32Array(frames.length * FRAME_SIZE);
  frames.forEach((frame, i) => output.set(frame, i * FRAME_SIZE));
  return output;
}

function tone(rate, frequency) {
  return Float32Array.from({ length: rate * 0.8 }, (_, i) => 0.5 * Math.sin(2 * Math.PI * frequency * i / rate));
}

function rms(samples) {
  return Math.sqrt(samples.reduce((sum, x) => sum + x * x, 0) / samples.length);
}

test("PCM is little-endian float32, with finite samples bounded to [-1, 1]", () => {
  const pcm = encodePCM([0.5, -1, 2, -2, NaN, Infinity]);
  assert.deepEqual([...new Uint8Array(pcm).slice(0, 4)], [0, 0, 0, 63]);
  assert.deepEqual([...decode(pcm)], [0.5, -1, 1, -1, 0, 0]);
});

for (const rate of [16000, 24000, 44100, 48000]) {
  test(`${rate} Hz input produces ten exact 80 ms frames, independent of block boundaries`, () => {
    const input = tone(rate, 1000);
    const whole = encode(rate, input);
    const chunked = encode(rate, input, [1, 127, 128, 17, 383]);
    assert.equal(whole.length, FRAME_SIZE * 10);
    assert.deepEqual(chunked, whole);
    assert.ok(Math.abs(rms(chunked.subarray(100)) - 0.5 / Math.sqrt(2)) < 0.01);
  });
}

test("the 24 kHz path preserves samples exactly", () => {
  const input = tone(24000, 1000);
  assert.deepEqual(encode(24000, input), input);
});

test("downsampling suppresses high-frequency aliasing", () => {
  const output = encode(48000, tone(48000, 18000));
  assert.ok(rms(output.subarray(100)) < 0.005, "an 18 kHz tone must not alias into the 24 kHz audio");
});

test("silence is transmitted and the microphone level increases with signal strength", () => {
  const frames = [];
  const encoder = new AudioFrameEncoder(48000, (frame) => frames.push(frame));
  encoder.push(new Float32Array(3840));
  assert.equal(frames.length, 1);
  assert.equal(frames[0].pcm.byteLength, FRAME_BYTES);
  assert.equal(frames[0].level, 0);
  assert.equal(microphoneLevel(new Float32Array(100)), 0);
  assert.ok(microphoneLevel([0.1]) > microphoneLevel([0.01]));
  assert.equal(microphoneLevel([1]), 1);
});

test("the actual worklet transfers complete frames and leaves speaker output silent", async (t) => {
  const messages = [];
  let Processor;
  const previous = Object.fromEntries(["AudioWorkletProcessor", "registerProcessor", "sampleRate"].map((key) => [key, Object.getOwnPropertyDescriptor(globalThis, key)]));
  globalThis.sampleRate = 48000;
  globalThis.AudioWorkletProcessor = class {
    port = { postMessage: (message, transfer) => messages.push(structuredClone(message, { transfer })) };
  };
  globalThis.registerProcessor = (name, constructor) => {
    assert.equal(name, "molly-capture");
    Processor = constructor;
  };
  t.after(() => {
    for (const [key, descriptor] of Object.entries(previous)) {
      if (descriptor) Object.defineProperty(globalThis, key, descriptor);
      else delete globalThis[key];
    }
  });
  await import("../src/molly/web/capture-worklet.js");
  const processor = new Processor();
  const output = new Float32Array(128);
  for (let i = 0; i < 60; i++) {
    assert.equal(processor.process([[new Float32Array(128)]], [[output]]), true);
  }
  assert.equal(messages.length, 2, "capture continues after transferring the first frame's buffer");
  assert.ok(messages.every(({ pcm, level }) => pcm.byteLength === FRAME_BYTES && level === 0));
  assert.ok(output.every((sample) => sample === 0), "microphone input must not be played locally");
});
