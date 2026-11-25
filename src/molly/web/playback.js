import { decodePCM, SAMPLE_RATE } from "./audio-utils.js";

export class PlaybackQueue {
  constructor(context, { bufferSeconds = 0.16, maxQueueSeconds = 1, onError = () => {} } = {}) {
    Object.assign(this, { context, bufferSeconds, maxQueueSeconds, onError });
    this.nextStartTime = null;
    this.sources = new Set();
    this.stopped = false;
  }

  enqueue(pcm) {
    if (this.stopped) return false;
    if (this.context.state !== "running") {
      return this.fail("Audio playback was paused by the browser. Please try Start again.");
    }
    let samples;
    try {
      samples = decodePCM(pcm);
    } catch {
      return this.fail("The server sent invalid audio. Please try Start again.");
    }

    const now = this.context.currentTime;
    const duration = samples.length / SAMPLE_RATE;
    // Only add the jitter buffer initially or after playback actually runs out.
    const startAt = this.nextStartTime === null || this.nextStartTime <= now
      ? now + this.bufferSeconds
      : this.nextStartTime;
    if (startAt + duration - now > this.maxQueueSeconds) {
      return this.fail("Audio playback is falling behind. Please try Start again.");
    }

    let source;
    try {
      // The model sends 24 kHz PCM. Web Audio handles the device's output rate.
      const buffer = this.context.createBuffer(1, samples.length, SAMPLE_RATE);
      buffer.copyToChannel(samples, 0);
      source = this.context.createBufferSource();
      source.buffer = buffer;
      source.connect(this.context.destination);
      source.onended = () => {
        source.disconnect();
        this.sources.delete(source);
      };
      source.start(startAt);
      this.sources.add(source);
      this.nextStartTime = startAt + duration;
      return true;
    } catch {
      if (source) {
        source.onended = null;
        source.disconnect();
      }
      return this.fail("Audio could not be played. Please try Start again.");
    }
  }

  fail(message) {
    this.stop();
    this.onError(message);
    return false;
  }

  stop() {
    if (this.stopped) return;
    this.stopped = true;
    for (const source of this.sources) {
      source.onended = null;
      // stop() also cancels sources scheduled to begin in the future.
      try { source.stop(); } catch { /* The browser may have already ended it. */ }
      source.disconnect();
    }
    this.sources.clear();
    this.nextStartTime = null;
  }
}
