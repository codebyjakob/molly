import { decodePCM, SAMPLE_RATE } from "./audio-utils.js";

export class PlaybackQueue {
  constructor(context, { bufferSeconds = 0.16, maxQueueSeconds = 1, onError = () => {} } = {}) {
    Object.assign(this, { context, bufferSeconds, maxQueueSeconds, onError });
    this.nextStartTime = null;
    this.sources = new Map();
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
    let startAt = this.nextStartTime === null || this.nextStartTime <= now
      ? now + this.bufferSeconds
      : this.nextStartTime;
    if (startAt + duration - now > this.maxQueueSeconds) {
      startAt = this.recover(now);
    }

    let source;
    try {
      // The model sends 24 kHz PCM. Web Audio handles the device's output rate.
      const buffer = this.context.createBuffer(1, samples.length, SAMPLE_RATE);
      buffer.copyToChannel(samples, 0);
      source = this.context.createBufferSource();
      source.buffer = buffer;
      source.connect(this.context.destination);
      source.onended = () => this.release(source);
      source.start(startAt);
      this.sources.set(source, { start: startAt, end: startAt + duration });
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

  recover(now) {
    let startAt = now + this.bufferSeconds;
    for (const [source, { start, end }] of this.sources) {
      if (start <= now && end > now) {
        // Finish the audible frame, but skip speech that has not started yet.
        startAt = Math.max(startAt, end);
      } else {
        this.release(source, end > now);
      }
    }
    this.nextStartTime = startAt;
    return startAt;
  }

  release(source, cancel = false) {
    source.onended = null;
    if (cancel) {
      // stop() also cancels sources scheduled to begin in the future.
      try { source.stop(); } catch { /* The browser may have already ended it. */ }
    }
    source.disconnect();
    this.sources.delete(source);
  }

  fail(message) {
    this.stop();
    this.onError(message);
    return false;
  }

  stop() {
    if (this.stopped) return;
    this.stopped = true;
    for (const source of this.sources.keys()) this.release(source, true);
    this.nextStartTime = null;
  }
}
