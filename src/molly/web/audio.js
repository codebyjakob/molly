export function microphoneError(error) {
  if (error?.name === "NotAllowedError") {
    return "Microphone access was denied. Allow it in your browser and try Start again.";
  }
  if (error?.name === "NotFoundError") return "No microphone was found. Connect one and try Start again.";
  if (error?.name === "NotReadableError") return "The microphone could not be opened. Check that it is available.";
  return "Microphone setup failed. Refresh the page and try Start again.";
}

export class MicrophoneCapture {
  constructor({
    onFrame,
    onLevel,
    onState,
    onError,
    createContext = () => new AudioContext({ latencyHint: "interactive" }),
    createNode = (context, name, options) => new AudioWorkletNode(context, name, options),
    getMedia = (options) => navigator.mediaDevices.getUserMedia(options),
  }) {
    Object.assign(this, { onFrame, onLevel, onState, onError, createContext, createNode, getMedia });
    this.resources = null;
  }

  get context() {
    return this.resources?.context ?? null;
  }

  prepare() {
    // Called directly from the Start click, so the browser can resume Web Audio.
    this.stop();
    const context = this.createContext();
    const resources = { context, stream: null, source: null, node: null, started: false };
    this.resources = resources;
    resources.prepared = Promise.all([
      context.resume(),
      context.audioWorklet.addModule(new URL("./capture-worklet.js", import.meta.url)),
    ]);
    this.onState("waiting");
    return resources.prepared;
  }

  async start() {
    const resources = this.resources;
    if (!resources || resources.started) return;
    resources.started = true;
    const isCurrent = () => this.resources === resources;
    try {
      await resources.prepared;
      if (!isCurrent()) return;
      this.onState("requesting");
      const stream = await this.getMedia({
        audio: { channelCount: 1, autoGainControl: false, noiseSuppression: false, echoCancellation: false },
        video: false,
      });
      // Permission may be granted after Stop, or after a different session starts.
      if (!isCurrent()) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      resources.stream = stream;
      await resources.context.resume();
      if (!isCurrent()) return;
      const source = resources.source = resources.context.createMediaStreamSource(stream);
      const node = resources.node = this.createNode(resources.context, "molly-capture", {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [1],
        channelCount: 1,
        channelCountMode: "explicit",
      });
      node.port.onmessage = ({ data }) => {
        if (!isCurrent()) return;
        this.onLevel(data.level);
        this.onFrame(data.pcm);
      };
      node.addEventListener("processorerror", () => {
        if (isCurrent()) this.fail("Microphone processing stopped. Please try Start again.");
      });
      for (const track of stream.getTracks()) {
        track.addEventListener("ended", () => {
          if (isCurrent()) this.fail("The microphone disconnected. Reconnect it and try Start again.");
        });
      }
      source.connect(node);
      node.connect(resources.context.destination);
      this.onState("active");
    } catch (error) {
      if (isCurrent()) this.fail(microphoneError(error));
    }
  }

  fail(message) {
    this.stop();
    this.onError(message);
  }

  stop() {
    const resources = this.resources;
    this.resources = null;
    if (resources) {
      if (resources.node) resources.node.port.onmessage = null;
      resources.source?.disconnect();
      resources.node?.disconnect();
      resources.stream?.getTracks().forEach((track) => track.stop());
      void resources.context.close().catch(() => {});
    }
    this.onLevel(0);
    this.onState("off");
  }
}
