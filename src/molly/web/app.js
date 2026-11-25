import { VoiceSession } from "./session.js";

// HTTP availability and the conversation connection have separate indicators.
const status = document.querySelector("#server-status");
const detail = document.querySelector("#server-detail");
const checkButton = document.querySelector("#check-server");
const startButton = document.querySelector("#start");
const stopButton = document.querySelector("#stop");
const sessionStatus = document.querySelector("#session-status");
const sessionDetail = document.querySelector("#session-detail");

const states = {
  disconnected: ["Disconnected", "Start to prepare a conversation. Microphone capture and playback are coming next."],
  connecting: ["Connecting…", "Opening a connection to the voice server. You can stop at any time."],
  preparing: ["Preparing conversation…", "The model is preparing a fresh conversation. You can stop at any time."],
  ready: ["Session ready", "Your session is ready. Microphone capture and playback are coming next."],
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
}

const session = new VoiceSession({ pageURL: window.location.href, onChange: showSession });
startButton.addEventListener("click", () => session.start());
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
