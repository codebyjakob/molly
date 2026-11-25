// Loading this page checks HTTP availability without opening a voice session.
const status = document.querySelector("#server-status");
const detail = document.querySelector("#server-detail");
const checkButton = document.querySelector("#check-server");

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
    detail.textContent = "Connection checked. Voice controls are coming next.";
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
