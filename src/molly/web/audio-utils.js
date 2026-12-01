// The wire format expected by molly.api.receive_frames.
export const SAMPLE_RATE = 24000;
export const FRAME_SIZE = 1920;
export const FRAME_BYTES = FRAME_SIZE * 4;

const TAPS = 64;
const PHASES = 256;

function clampSample(value) {
  return Number.isFinite(value) ? Math.max(-1, Math.min(1, value)) : 0;
}

export function encodePCM(samples) {
  const pcm = new ArrayBuffer(samples.length * 4);
  const view = new DataView(pcm);
  for (let i = 0; i < samples.length; i++) view.setFloat32(i * 4, clampSample(samples[i]), true);
  return pcm;
}

export function decodePCM(pcm) {
  if (!(pcm instanceof ArrayBuffer) || pcm.byteLength !== FRAME_BYTES) {
    throw new Error("Invalid audio frame size");
  }
  const samples = new Float32Array(FRAME_SIZE);
  const view = new DataView(pcm);
  for (let i = 0; i < samples.length; i++) {
    const sample = view.getFloat32(i * 4, true);
    if (!Number.isFinite(sample)) throw new Error("Invalid audio sample");
    samples[i] = clampSample(sample);
  }
  return samples;
}

export function microphoneLevel(samples) {
  let energy = 0;
  for (const sample of samples) energy += sample * sample;
  const rms = Math.sqrt(energy / Math.max(1, samples.length));
  // A visual scale from -60 dBFS to 0 dBFS, not a calibrated loudness measurement.
  return Math.max(0, Math.min(1, (20 * Math.log10(Math.max(rms, 1e-8)) + 60) / 60));
}

export class AudioFrameEncoder {
  constructor(inputRate, onFrame) {
    if (!Number.isFinite(inputRate) || inputRate < 8000 || inputRate > 192000) {
      throw new Error("Unsupported microphone sample rate");
    }
    this.inputRate = inputRate;
    this.onFrame = onFrame;
    this.frame = new Float32Array(FRAME_SIZE);
    this.offset = 0;
    this.inputCount = 0;
    this.outputCount = 0;
    this.history = new Float32Array(TAPS);
    this.filters = inputRate === SAMPLE_RATE ? null : this.makeFilters();
  }

  makeFilters() {
    // Windowed-sinc interpolation also removes frequencies that would alias when
    // downsampling. The causal filter delays audio by 32 input samples (< 5 ms).
    const filters = new Float32Array(PHASES * TAPS);
    const radius = TAPS / 2;
    const cutoff = 0.45 * Math.min(1, SAMPLE_RATE / this.inputRate);
    for (let phase = 0; phase < PHASES; phase++) {
      const fraction = phase / (PHASES - 1);
      let total = 0;
      for (let tap = 0; tap < TAPS; tap++) {
        const x = radius - tap - fraction;
        const sinc = Math.abs(x) < 1e-10 ? 2 * cutoff : Math.sin(2 * Math.PI * cutoff * x) / (Math.PI * x);
        const window = 0.5 + 0.5 * Math.cos(Math.PI * x / radius);
        const value = Math.abs(x) > radius ? 0 : sinc * window;
        filters[phase * TAPS + tap] = value;
        total += value;
      }
      for (let tap = 0; tap < TAPS; tap++) filters[phase * TAPS + tap] /= total;
    }
    return filters;
  }

  append(sample) {
    this.frame[this.offset++] = clampSample(sample);
    if (this.offset === FRAME_SIZE) {
      this.onFrame({ pcm: encodePCM(this.frame), level: microphoneLevel(this.frame) });
      this.offset = 0;
    }
  }

  push(samples) {
    if (!this.filters) {
      for (const sample of samples) this.append(sample);
      return;
    }
    for (const sample of samples) {
      const n = this.inputCount++;
      this.history[n % TAPS] = clampSample(sample);
      // Integer sample counts keep the resampling clock continuous across blocks.
      while (this.outputCount * this.inputRate < this.inputCount * SAMPLE_RATE) {
        const fraction = this.outputCount * this.inputRate / SAMPLE_RATE - n;
        const phase = Math.max(0, Math.min(PHASES - 1, Math.round(fraction * (PHASES - 1))));
        let value = 0;
        for (let tap = 0; tap < TAPS; tap++) {
          value += this.history[(n - tap) & (TAPS - 1)] * this.filters[phase * TAPS + tap];
        }
        this.append(value);
        this.outputCount++;
      }
    }
  }
}
