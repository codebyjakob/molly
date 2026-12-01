import { VoiceSession } from "./session.js";
import { MicrophoneCapture, microphoneError } from "./audio.js";
import { PlaybackQueue } from "./playback.js";

// HTTP availability and the conversation connection have separate indicators.
const status = document.querySelector("#server-status");
const detail = document.querySelector("#server-detail");
const checkButton = document.querySelector("#check-server");
const startButton = document.querySelector("#start");
const stopButton = document.querySelector("#stop");
const sessionStatus = document.querySelector("#session-status");
const sessionDetail = document.querySelector("#session-detail");
const meter = document.querySelector("#microphone-level");
const microphoneStatus = document.querySelector("#microphone-status");
const transcript = document.querySelector("#transcript");

let capture = null;
let playback = null;
let micState = "off";
let hasText = false;
let lastSession = { state: "disconnected", message: "" };

const states = {
  disconnected: ["Disconnected", "Start to connect and enable your microphone. Use headphones for a clear conversation."],
  connecting: ["Connecting…", "Opening a connection to the voice server. You can stop at any time."],
  preparing: ["Preparing conversation…", "The model is preparing a fresh conversation. You can stop at any time."],
  ready: ["Session ready", "Starting microphone capture…"],
  stopping: ["Stopping…", "Closing the conversation connection."],
  error: ["Connection problem", "Please try Start again."],
};

function showSession({ state, message }) {
  const [label, description] = states[state];
  sessionStatus.textContent = label;
  sessionStatus.dataset.state = state;
  sessionDetail.textContent = message || description;
  startButton.disabled = ["connecting", "preparing", "ready", "stopping"].includes(state);
  stopButton.disabled = !["connecting", "preparing", "ready"].includes(state);
  if (state === "ready" && micState === "requesting") {
    sessionStatus.textContent = "Allow microphone access";
    sessionDetail.textContent = "Allow access in your browser, or press Stop to cancel this session.";
  } else if (state === "ready" && micState === "active") {
    sessionStatus.textContent = "Listening";
    sessionDetail.textContent = "Speak naturally and listen to Molly’s replies. You can interrupt or press Stop at any time.";
  }
}

function onSessionChange(change) {
  lastSession = change;
  if (!["connecting", "preparing", "ready"].includes(change.state)) {
    // Cancel playing and scheduled speech before closing the shared audio context.
    const previousPlayback = playback;
    playback = null;
    previousPlayback?.stop();
    const previous = capture;
    capture = null;
    previous?.stop();
    micState = "off";
    meter.value = 0;
    microphoneStatus.textContent = "Microphone off";
  }
  showSession(change);
  if (change.state === "ready") void capture?.start();
}

function appendText(text) {
  if (!text) return;
  // Follow new words unless the reader has scrolled back through the transcript.
  const follow = !hasText || transcript.scrollHeight - transcript.scrollTop - transcript.clientHeight <= 24;
  if (!hasText) {
    transcript.textContent = "";
    transcript.classList.remove("empty");
    hasText = true;
  }
  transcript.append(text);
  if (follow) transcript.scrollTop = transcript.scrollHeight;
}

const session = new VoiceSession({
  pageURL: window.location.href,
  onChange: onSessionChange,
  onText: appendText,
  onAudio: (pcm) => playback?.enqueue(pcm),
});

async function startConversation() {
  if (capture || session.socket) return;
  const current = new MicrophoneCapture({
    onFrame: (pcm) => { if (capture === current) session.sendFrame(pcm); },
    onLevel: (level) => {
      if (capture === current) meter.value = Math.max(level, meter.value * 0.8);
    },
    onState: (state) => {
      if (capture !== current) return;
      micState = state;
      microphoneStatus.textContent = {
        off: "Microphone off",
        waiting: "Waiting for conversation",
        requesting: "Waiting for microphone permission",
        active: "Microphone live",
      }[state];
      showSession(lastSession);
    },
    onError: (message) => { if (capture === current) session.finish("error", message); },
  });
  capture = current;
  hasText = false;
  transcript.textContent = "Waiting for Molly’s words…";
  transcript.classList.add("empty");
  transcript.scrollTop = 0;
  try {
    // Start Web Audio inside the click; microphone permission waits for server ready.
    const prepared = current.prepare();
    playback = new PlaybackQueue(current.context, {
      onError: (message) => { if (capture === current) session.finish("error", message); },
    });
    session.start();
    await prepared;
  } catch (error) {
    if (capture === current) session.finish("error", microphoneError(error));
  }
}

startButton.addEventListener("click", () => { void startConversation(); });
stopButton.addEventListener("click", () => session.stop());
window.addEventListener("pagehide", () => session.dispose());

async function checkServer() {
  checkButton.disabled = true;
  status.dataset.state = "checking";
  status.textContent = "Checking server…";
  detail.textContent = "Checking the connection to this demo’s server.";

  try {
    const response = await fetch("/health", {
      cache: "no-store",
      signal: AbortSignal.timeout(10000),
    });
    if (!response.ok || (await response.json()).status !== "ok") {
      throw new Error("Health check failed");
    }
    status.dataset.state = "available";
    status.textContent = "Server available";
    detail.textContent = "The demo server is responding.";
  } catch {
    status.dataset.state = "unavailable";
    status.textContent = "Server unavailable";
    detail.textContent = "Could not reach the server. Try checking again in a moment.";
  } finally {
    checkButton.disabled = false;
  }
}

checkButton.addEventListener("click", checkServer);
checkServer();
