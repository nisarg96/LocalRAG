// App entry: token handling, model status pill, wiring the panels together.
import { api, initToken } from "./api.js";
import { initAgent } from "./agent.js";
import { initChat, onChatsChanged, onFeedbackChanged, refreshChatList, setReady } from "./chat.js";
import { refreshTraining } from "./train.js";
import { initSources, onSourcesChanged, refreshSources, trackJob } from "./sources.js";
import { initTraining, onTrainingChanged } from "./train.js";
import { initUsage, refreshUsage } from "./usage.js";
import { initWeb, refreshWeb } from "./web.js";
import { errorMessage, toast } from "./ui.js";

const pill = document.getElementById("model-pill");
const modelSelect = document.getElementById("model-select");
let modelsLoaded = false;

async function loadModels() {
  try {
    const data = await api("/models");
    modelSelect.replaceChildren(...data.options.map((m) => {
      const note = m.cached ? "" : " (downloads on select)";
      return new Option(`${m.label}${note}`, m.id, false, m.id === data.current);
    }));
    modelsLoaded = true;
  } catch (err) {
    toast(errorMessage(err), { ms: 6000 });
  }
}

modelSelect.addEventListener("change", async () => {
  const id = modelSelect.value;
  modelSelect.disabled = true;
  try {
    const out = await api("/models/select", { method: "POST", body: { model_id: id } });
    toast(out.changed ? `Loading ${id.split("/").pop()}…` : "Model already loaded", { ms: 4000 });
    setReady(false);
  } catch (err) {
    toast(errorMessage(err), { ms: 6000 });
    await loadModels();
  } finally {
    modelSelect.disabled = false;
  }
});

const LABELS = {
  downloading: ["Downloading model", "pill-warn"],
  loading: ["Loading model", "pill-warn"],
  ready: ["Model ready", "pill-ok"],
  unloaded: ["Model unloaded", "pill-muted"],
  error: ["Model error", "pill-error"],
};

let lastState = null;

async function pollHealth() {
  let delay = 2000;
  try {
    const health = await api("/health");
    const m = health.model;
    const [label, cls] = LABELS[m.state] || [m.state, "pill-muted"];
    pill.textContent = label;
    pill.className = `pill ${cls}`;
    pill.title = m.error || (m.adapter ? `adapter ${m.adapter}` : m.id);
    if (!modelsLoaded || m.state === "ready") loadModels().catch(() => {});
    setReady(m.state === "ready");
    // Resume showing progress for an index job that is running (for example after a page reload).
    if (health.busy && health.busy.job_id) trackJob(health.busy.job_id);
    if (m.state === "ready") delay = 15000;
    if (m.state !== lastState) {
      lastState = m.state;
      if (m.state === "error") toast(`Model failed to load: ${m.error || "unknown error"}`, { ms: 8000 });
    }
  } catch (err) {
    pill.textContent = "Offline";
    pill.className = "pill pill-error";
    pill.title = errorMessage(err);
    setReady(false);
    delay = 5000;
  }
  setTimeout(pollHealth, delay);
}

// Right-pane sections remember whether they were open.
function initCards() {
  for (const card of document.querySelectorAll("details.card[data-card]")) {
    const key = `lrag.card.${card.dataset.card}`;
    try {
      const saved = localStorage.getItem(key);
      if (saved !== null) card.open = saved === "1";
      card.addEventListener("toggle", () => localStorage.setItem(key, card.open ? "1" : "0"));
    } catch (_) {
      // storage unavailable (private mode): keep the default state
    }
  }
}

function boot() {
  initToken();
  initCards();
  initSources();
  initChat();
  initAgent();
  initTraining();
  onTrainingChanged(() => {});
  initUsage();
  initWeb();
  // onChatsChanged keeps one listener: register it once, or a later call silently replaces it.
  onChatsChanged(() => { refreshUsage(); refreshWeb().catch(() => {}); });
  onFeedbackChanged(() => refreshTraining().catch(() => {}));
  setInterval(() => refreshTraining().catch(() => {}), 15000);
  onSourcesChanged(() => {});
  pollHealth();
  refreshSources().catch(() => {});
  refreshChatList().catch(() => {});
}

boot();
