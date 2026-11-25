import { FRAME_BYTES, FRAME_SIZE, SAMPLE_RATE } from "./audio-utils.js";

// Own one socket at a time. The page supplies the function that displays state.
export class VoiceSession {
  constructor({
    pageURL,
    onChange,
    onText = () => {},
    onAudio = () => {},
    makeSocket = (url) => new WebSocket(url),
    timeoutMs = 120000,
    closeTimeoutMs = 5000,
  }) {
    const url = new URL("/ws/audio", pageURL);
    url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
    this.url = url.href;
    this.onChange = onChange;
    this.onText = onText;
    this.onAudio = onAudio;
    this.makeSocket = makeSocket;
    this.timeoutMs = timeoutMs;
    this.closeTimeoutMs = closeTimeoutMs;
    this.socket = null;
    this.timer = null;
    this.update("disconnected");
  }

  update(state, message = "") {
    this.state = state;
    this.onChange({ state, message });
  }

  clearTimer() {
    clearTimeout(this.timer);
    this.timer = null;
  }

  // Detach first, so late events from the old socket cannot change a new session.
  finish(state, message = "") {
    const socket = this.socket;
    this.socket = null;
    this.clearTimer();
    if (socket && socket.readyState < 2) {
      socket.close(1000, "Session ended");
    }
    this.update(state, message);
  }

  start() {
    if (this.socket) return;
    this.update("connecting");

    let socket;
    try {
      socket = this.makeSocket(this.url);
    } catch {
      this.update("error", "Could not open a connection. Please try Start again.");
      return;
    }
    this.socket = socket;
    socket.binaryType = "arraybuffer";

    // Each handler checks ownership before it touches the current UI state.
    const isCurrent = () => this.socket === socket;
    socket.addEventListener("open", () => {
      if (isCurrent() && this.state === "connecting") this.update("preparing");
    });

    socket.addEventListener("message", (event) => {
      if (!isCurrent() || this.state === "stopping") return;
      if (event.data instanceof ArrayBuffer) {
        if (this.state === "ready") this.onAudio(event.data);
        return;
      }
      if (typeof event.data !== "string") return;
      let message;
      try {
        message = JSON.parse(event.data);
      } catch {
        this.finish("error", "The server sent an invalid response. Please try Start again.");
        return;
      }
      if (message?.type === "ready" && this.state === "preparing") {
        if (message.sample_rate !== SAMPLE_RATE || message.frame_size !== FRAME_SIZE ||
            message.channels !== 1 || message.sample_format !== "float32le") {
          this.finish("error", "The server uses an unsupported audio format. Refresh the page and try again.");
          return;
        }
        this.clearTimer();
        this.update("ready");
      } else if (message?.type === "text" && this.state === "ready" && typeof message.text === "string") {
        this.onText(message.text);
      }
    });

    socket.addEventListener("error", () => {
      if (!isCurrent() || this.state === "stopping") return;
      this.finish("error", "The connection failed. Check the server and try Start again.");
    });

    socket.addEventListener("close", (event) => {
      if (!isCurrent()) return;
      if (this.state === "stopping") {
        this.finish("disconnected", "Conversation stopped. You can start a new session.");
      } else if (event.code === 1013) {
        this.finish("error", "Another conversation is active. Stop it in the other tab, or try again shortly.");
      } else if (event.code === 1011) {
        this.finish("error", "The conversation failed on the server. Please try Start again.");
      } else if (event.code === 1000 && this.state === "ready") {
        this.finish("disconnected", "The conversation ended. You can start a new session.");
      } else {
        this.finish("error", "The connection closed unexpectedly. Please try Start again.");
      }
    });

    this.timer = setTimeout(() => {
      if (isCurrent()) {
        this.finish("error", "The conversation took too long to prepare. Stop any other session and try again.");
      }
    }, this.timeoutMs);
  }

  sendFrame(pcm) {
    const socket = this.socket;
    if (!socket || this.state !== "ready" || socket.readyState !== 1) return false;
    if (!(pcm instanceof ArrayBuffer) || pcm.byteLength !== FRAME_BYTES) {
      this.finish("error", "The microphone produced an invalid audio frame. Please try Start again.");
      return false;
    }
    // Bound unsent audio to about one second instead of accumulating a long delay.
    if (socket.bufferedAmount + pcm.byteLength > FRAME_BYTES * 12) {
      this.finish("error", "The connection is falling behind. Check your network and try Start again.");
      return false;
    }
    try {
      socket.send(pcm);
      return true;
    } catch {
      this.finish("error", "Audio could not be sent. Please try Start again.");
      return false;
    }
  }

  stop() {
    const socket = this.socket;
    if (!socket || this.state === "stopping") return;
    this.clearTimer();
    this.update("stopping");
    // Stay in Stopping until the close event, rather than racing a second Start.
    this.timer = setTimeout(() => {
      if (this.socket === socket) {
        this.finish("error", "The connection took too long to close. Please try Start again.");
      }
    }, this.closeTimeoutMs);
    socket.close(1000, "User stopped conversation");
  }

  dispose() {
    // Leaving the page does not need to wait for a closing animation or timer.
    this.finish("disconnected");
  }
}
