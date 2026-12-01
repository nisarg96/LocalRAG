// Model download progress card. Polls the progress endpoint and renders it with textContent only.
import { api, initToken, ApiError } from "./api.js";

export const POLL_ACTIVE_MS = 1000;   // queued | downloading | verifying | loading
export const POLL_IDLE_MS = 5000;     // idle | ready | error | fetch failure
export const ACTIVE_STATES = ["queued", "downloading", "verifying", "loading"];

const UNITS = ["B", "KB", "MB", "GB", "TB"];

// Base 1000, three significant digits: "0 B", "1.2 KB", "840 MB", "1.74 GB".
export function formatBytes(n) {
  if (!Number.isFinite(n) || n <= 0) return "0 B";
  if (n < 1000) return `${Math.round(n)} B`;
  let value = n;
  let idx = 0;
  while (value >= 1000 && idx < UNITS.length - 1) {
    value /= 1000;
    idx += 1;
  }
  let rounded = parseFloat(value.toPrecision(3));
  if (rounded >= 1000 && idx < UNITS.length - 1) {
    value /= 1000;
    idx += 1;
    rounded = parseFloat(value.toPrecision(3));
  }
  return `${rounded} ${UNITS[idx]}`;
}

// Delay until the next poll, or null when the page is hidden (polling stops).
export function nextDelay(snapshot, hidden) {
  if (hidden) return null;
  return ACTIVE_STATES.includes(snapshot?.state) ? POLL_ACTIVE_MS : POLL_IDLE_MS;
}

export function statusText(snapshot) {
  const state = snapshot?.state;
  if (state === "error") {
    return "Model download failed: " + (snapshot.error || "unknown error");
  }
  if (state === "ready" || state === "idle") return "";
  if (snapshot.percent == null) return snapshot.message || "";
  if (state === "downloading" && snapshot.current_file && snapshot.bytes_total != null) {
    const pct = Math.round(snapshot.percent);
    return `Downloading ${snapshot.current_file}: ${formatBytes(snapshot.bytes_done)} of ${formatBytes(snapshot.bytes_total)} (${pct}%)`;
  }
  return snapshot.message || "";
}

const parts = new WeakMap();

function build(root) {
  root.classList.add("dl-progress");

  const title = document.createElement("p");
  title.className = "dl-progress-title";
  title.id = "dl-progress-title";
  title.textContent = "Model download";

  const bar = document.createElement("div");
  bar.className = "dl-progress-bar";
  bar.setAttribute("role", "progressbar");
  bar.setAttribute("aria-labelledby", "dl-progress-title");
  bar.setAttribute("aria-valuemin", "0");
  bar.setAttribute("aria-valuemax", "100");
  const fill = document.createElement("div");
  fill.className = "dl-progress-fill";
  bar.appendChild(fill);

  const status = document.createElement("p");
  status.className = "dl-progress-status";
  status.setAttribute("role", "status");
  status.setAttribute("aria-live", "polite");

  const retry = document.createElement("button");
  retry.className = "btn btn-small dl-progress-retry";
  retry.type = "button";
  retry.textContent = "Retry";
  retry.hidden = true;

  const ref = { bar, fill, status, retry, title, lastKey: null, onRetry: null };
  retry.addEventListener("click", () => {
    if (ref.onRetry) ref.onRetry();
  });

  root.replaceChildren(title, bar, status, retry);
  parts.set(root, ref);
  return ref;
}

export function renderProgress(root, snapshot, { onRetry } = {}) {
  const ref = parts.get(root) || build(root);
  if (onRetry) ref.onRetry = onRetry;
  const state = snapshot.state;
  const percent = snapshot.percent;

  root.hidden = !(ACTIVE_STATES.includes(state) || state === "error");
  root.classList.toggle("dl-progress--error", state === "error");
  ref.retry.hidden = state !== "error";

  if (percent == null) {
    ref.bar.removeAttribute("aria-valuenow");
    ref.bar.classList.add("dl-progress--indeterminate");
    ref.fill.style.width = "";
  } else {
    ref.bar.classList.remove("dl-progress--indeterminate");
    ref.bar.setAttribute("aria-valuenow", String(Math.round(percent)));
    ref.fill.style.width = percent + "%";
  }

  const text = statusText(snapshot);
  ref.bar.setAttribute("aria-valuetext", text);

  // Live region spam guard: announce only on state, file or each 10% step.
  const key = [state, snapshot.current_file || "", percent == null ? "n" : Math.floor(percent / 10)].join("|");
  if (key !== ref.lastKey) {
    ref.lastKey = key;
    ref.status.textContent = text;
  }
}

export function initDownloadProgress(root = document.getElementById("download-progress")) {
  if (!root) return null;
  initToken();
  let timer = null;
  let stopped = false;

  const onRetry = async () => {
    try {
      await api("/models/progress/retry", { method: "POST" });
    } catch (err) {
      const status = root.querySelector(".dl-progress-status");
      const msg = err instanceof ApiError ? err.message : "Retry failed";
      if (status) status.textContent = msg;
    }
    tick();
  };

  function schedule(delay) {
    clearTimeout(timer);
    timer = null;
    if (stopped || delay == null) return;
    timer = setTimeout(tick, delay);
  }

  async function refresh() {
    try {
      const snap = await api("/models/progress");
      renderProgress(root, snap, { onRetry });
      return nextDelay(snap, document.hidden);
    } catch {
      // Keep the last render; retry after the idle interval.
      return document.hidden ? null : POLL_IDLE_MS;
    }
  }

  async function tick() {
    const delay = await refresh();
    if (document.hidden) {
      schedule(null);
    } else {
      schedule(delay);
    }
  }

  document.addEventListener("visibilitychange", () => {
    if (stopped) return;
    if (document.hidden) {
      clearTimeout(timer);
      timer = null;
    } else {
      tick();
    }
  });

  tick();

  return {
    stop() {
      stopped = true;
      clearTimeout(timer);
      timer = null;
    },
    refresh() {
      return tick();
    },
  };
}

if (typeof document !== "undefined" && document.getElementById("download-progress")) {
  initDownloadProgress();
}
