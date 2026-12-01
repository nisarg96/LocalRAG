// Training panel: summary, start/cancel, progress, adapter list with activate and delete.
import { api } from "./api.js";
import { el, errorMessage, toast } from "./ui.js";

const els = {
  summary: document.getElementById("train-summary"),
  start: document.getElementById("train-btn"),
  cancel: document.getElementById("train-cancel"),
  adapters: document.getElementById("adapters"),
};

let pollTimer = 0;
let lastRunning = false;
let onChanged = () => {};
export function onTrainingChanged(fn) { onChanged = fn; }

const fmt = (v) => (typeof v === "number" ? v.toFixed(2) : "–");

export async function refreshTraining() {
  let preview, status, adapters;
  try {
    [preview, status, adapters] = await Promise.all([
      api("/train/preview"), api("/train/status"), api("/adapters"),
    ]);
  } catch (err) {
    // A failed poll must not stop a run that is still going; keep polling while the last known state was running.
    if (lastRunning) {
      clearTimeout(pollTimer);
      pollTimer = setTimeout(() => refreshTraining().catch(() => {}), 2000);
    }
    throw err;
  }
  lastRunning = Boolean(status.running);
  renderSummary(preview, status);
  renderAdapters(adapters);
  clearTimeout(pollTimer);
  if (status.running) pollTimer = setTimeout(() => refreshTraining().catch(() => {}), 2000);
  return status;
}

function renderSummary(preview, status) {
  let text;
  if (status.running) {
    text = `Training ${status.version}: ${status.state}, iteration ${status.iter ?? 0} of ${status.total_iters ?? "?"}, ` +
      `validation ${fmt(status.val_loss)}`;
  } else if (status.version && status.state && status.state !== "idle") {
    text = `Last run ${status.version}: ${status.state}${status.gate ? ` (${status.gate})` : ""}` +
      (status.error ? ` · ${status.error}` : "");
  } else {
    const c = preview.counts;
    const dropped = c.dropped_too_long ? ` ${c.dropped_too_long} example(s) dropped for length.` : "";
    const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
    text = `${plural(c.style_corrections, "correction")}, ${plural(c.thumbs_up_used, "thumbs-up example")}.${dropped} ` +
      (preview.ready ? "Ready to train." : preview.reasons.join("; "));
  }
  els.summary.textContent = text;
  els.summary.hidden = false;
  els.start.disabled = status.running || !preview.ready;
  els.cancel.hidden = !status.running;
}

function renderAdapters(data) {
  const rows = data.items.map((a) => {
    const pillClass = { ready: "pill-ok", rejected: "pill-warn", failed: "pill-error", training: "pill-warn" }[a.status] || "pill-muted";
    const m = a.metrics || {};
    const details = m.base_val_loss !== undefined && m.best_val_loss !== undefined && m.best_val_loss !== null
      ? `val ${fmt(m.base_val_loss)} → ${fmt(m.best_val_loss)}` : (a.error || "");
    const actions = el("div", { class: "row-actions" },
      !a.active && (a.version === "v000" || a.status === "ready" || a.status === "rejected")
        ? el("button", { class: "btn btn-small", type: "button", text: "Activate",
            onclick: () => activate(a.version === "v000" ? null : a.version) })
        : null,
      a.version !== "v000" && !a.active && a.status !== "training" && a.status !== "evaluating"
        ? el("button", { class: "btn btn-small", type: "button", text: "Delete",
            onclick: () => remove(a.version) })
        : null,
    );
    return el("li", { class: a.active ? "active" : "" },
      el("div", { class: "row-title", text: `${a.version}${a.active ? " · in use" : ""}` }),
      el("div", { class: "row-meta" },
        el("span", { class: `pill ${a.version === "v000" ? "pill-muted" : pillClass}`, text: a.status }),
        details ? el("span", { text: details }) : null,
        a.version !== "v000" && m.gate ? el("span", { text: m.gate }) : null,
      ),
      actions,
    );
  });
  els.adapters.replaceChildren(...rows);
}

async function activate(version) {
  try {
    await api("/adapters/activate", { method: "POST", body: { version } });
    toast(version ? `Using adapter ${version}` : "Using base model");
  } catch (err) {
    toast(errorMessage(err), { ms: 6000 });
  }
  await refreshTraining().catch(() => {});
  onChanged();
}

async function remove(version) {
  if (!window.confirm(`Delete adapter ${version}? Its training files are removed.`)) return;
  try {
    await api(`/adapters/${version}`, { method: "DELETE" });
  } catch (err) {
    toast(errorMessage(err), { ms: 6000 });
  }
  await refreshTraining().catch(() => {});
}

async function startTraining() {
  try {
    const out = await api("/train", { method: "POST", body: {} });
    toast(`Training ${out.version} started`);
  } catch (err) {
    toast(errorMessage(err), { ms: 6000 });
  }
  await refreshTraining().catch(() => {});
}

async function cancelTraining() {
  try {
    await api("/train/cancel", { method: "POST" });
  } catch (err) {
    toast(errorMessage(err));
  }
  await refreshTraining().catch(() => {});
}

export function initTraining() {
  els.start.addEventListener("click", startTraining);
  els.cancel.addEventListener("click", cancelTraining);
  refreshTraining().catch(() => {});
}
