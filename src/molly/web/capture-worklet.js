import { AudioFrameEncoder } from "./audio-utils.js";

class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.encoder = new AudioFrameEncoder(sampleRate, ({ pcm, level }) => {
      this.port.postMessage({ pcm, level }, [pcm]);
    });
  }

  process(inputs) {
    const mono = inputs[0]?.[0];
    if (mono) this.encoder.push(mono);
    // Output channels stay zero: keep the graph running without microphone echo.
    return true;
  }
}

registerProcessor("molly-capture", CaptureProcessor);
