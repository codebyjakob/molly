// Browser audio stand-ins shared by capture and page-wiring tests.
export function fakeAudio() {
  const audio = { contexts: [], nodes: [], streams: [], requests: [], moduleReady: Promise.resolve() };
  audio.makeStream = () => {
    const track = new EventTarget();
    track.stops = 0;
    track.stop = () => track.stops++;
    const stream = { getTracks: () => [track] };
    audio.streams.push(stream);
    return stream;
  };
  audio.getMedia = async (options) => {
    audio.requests.push(options);
    return audio.makeStream();
  };
  audio.Context = class {
    constructor() {
      this.destination = {};
      this.state = "suspended";
      this.closes = 0;
      this.sampleRate = 48000;
      this.currentTime = 0;
      this.sources = [];
      this.buffers = [];
      this.playbackSources = [];
      this.audioWorklet = { addModule: (url) => {
        this.moduleURL = url;
        return audio.moduleReady;
      } };
      audio.contexts.push(this);
    }
    resume() { this.state = "running"; return Promise.resolve(); }
    close() {
      this.stopCountsAtClose = this.playbackSources.map((source) => source.stops);
      this.state = "closed";
      this.closes++;
      return Promise.resolve();
    }
    createBuffer(channels, length, sampleRate) {
      const data = Array.from({ length: channels }, () => new Float32Array(length));
      const buffer = {
        length, sampleRate, numberOfChannels: channels, duration: length / sampleRate,
        copyToChannel(samples, channel) { data[channel].set(samples); },
        getChannelData(channel) { return data[channel]; },
      };
      this.buffers.push(buffer);
      return buffer;
    }
    createBufferSource() {
      const source = {
        stops: 0, disconnects: 0, onended: null,
        connect(destination) { this.destination = destination; },
        start(when) { this.when = when; },
        stop() { this.stops++; },
        disconnect() { this.disconnects++; },
        end() { this.onended?.(); },
      };
      this.playbackSources.push(source);
      return source;
    }
    createMediaStreamSource(stream) {
      const source = {
        stream, disconnects: 0,
        connect(node) { this.destination = node; },
        disconnect() { this.disconnects++; },
      };
      this.sources.push(source);
      return source;
    }
  };
  audio.Node = class extends EventTarget {
    constructor(context, name, options) {
      super();
      Object.assign(this, { context, name, options, disconnects: 0, port: { onmessage: null } });
      audio.nodes.push(this);
    }
    connect(destination) { this.destination = destination; }
    disconnect() { this.disconnects++; }
    frame(pcm, level) { this.port.onmessage?.({ data: { pcm, level } }); }
  };
  return audio;
}

export function deferred() {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

export function installGlobals(t, values) {
  const previous = Object.fromEntries(Object.keys(values).map((key) => [key, Object.getOwnPropertyDescriptor(globalThis, key)]));
  for (const [key, value] of Object.entries(values)) {
    Object.defineProperty(globalThis, key, { value, configurable: true, writable: true });
  }
  t.after(() => {
    for (const [key, descriptor] of Object.entries(previous)) {
      if (descriptor) Object.defineProperty(globalThis, key, descriptor);
      else delete globalThis[key];
    }
  });
}
