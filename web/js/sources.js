// Sources panel: add, list, reindex, remove, and indexing progress.
import { api } from "./api.js";
import { el, errorMessage, toast } from "./ui.js";

const els = {
  form: document.getElementById("add-source"),
  path: document.getElementById("source-path"),
  list: document.getElementById("sources"),
  empty: document.getElementById("sources-empty"),
  job: document.getElementById("job-status"),
  jobText: document.getElementById("job-text"),
  jobPause: document.getElementById("job-pause"),
  jobCancel: document.getElementById("job-cancel"),
  topProgress: document.getElementById("top-progress"),
  topFill: document.getElementById("top-progress-fill"),
};

let pollTimer = 0;
let trackedJobId = null;
let onChanged = () => {};

export function onSourcesChanged(fn) {
  onChanged = fn;
}

async function refreshCorrections() {
  try {
    const data = await api("/corrections");
    document.getElementById("corrections-count").textContent = String(data.count);
    document.getElementById("corrections").hidden = data.items.length === 0;
    document.getElementById("corrections-list").replaceChildren(...data.items.map((c) =>
      el("li", {}, el("div", { class: "row-title", text: c.question || "(question)" }),
        el("div", { class: "row-meta", text: c.excluded ? `excluded: ${c.correction}` : c.correction }))));
  } catch (_) {
    // informational view; never block the sources list on it
  }
}

export async function refreshSources() {
  refreshCorrections();
  const sources = await api("/sources");
  els.list.replaceChildren(...sources.map(sourceRow));
  els.empty.hidden = sources.length > 0;
  return sources;
}

function sourceRow(s) {
  const stateClass = { ready: "pill-ok", indexing: "pill-warn", unavailable: "pill-error", error: "pill-error" }[s.state] || "pill-muted";
  const meta = el("div", { class: "row-meta" },
    el("span", { class: `pill ${stateClass}`, text: s.state }),
    el("span", { text: `${s.doc_count} files · ${s.chunk_count} chunks` }),
    s.error_count ? el("span", { class: "error-text", text: `${s.error_count} errors` }) : null,
  );
  const actions = el("div", { class: "row-actions" },
    el("button", { class: "btn btn-small", type: "button", text: "Reindex", onclick: () => reindex(s.id) }),
    el("button", { class: "btn btn-small", type: "button", text: "Remove", onclick: () => removeSource(s) }),
  );
  return el("li", { title: s.path },
    el("div", { class: "row-title", text: s.path.split("/").pop() || s.path }),
    meta,
    actions,
  );
}

async function addSource(event) {
  event.preventDefault();
  const path = els.path.value.trim();
  if (!path) return;
  try {
    const out = await api("/sources", { method: "POST", body: { path, index_now: true } });
    els.path.value = "";
    if (out.job_id) trackJob(out.job_id);
    await refreshSources();
    onChanged();
  } catch (err) {
    toast(errorMessage(err));
  }
}

async function reindex(sourceId) {
  try {
    const out = await api("/index", { method: "POST", body: { source_ids: [sourceId] } });
    trackJob(out.job_id);
  } catch (err) {
    toast(errorMessage(err));
  }
}

async function removeSource(source) {
  const ok = window.confirm(`Remove ${source.path} from LocalRAG?\n\nThe files on disk are not deleted.`);
  if (!ok) return;
  try {
    await api(`/sources/${source.id}`, { method: "DELETE" });
    await refreshSources();
    onChanged();
  } catch (err) {
    toast(errorMessage(err));
  }
}

// One line of job status from the live progress the server reports.
function progressText(p) {
  if (!p) return "Indexing…";
  if (p.phase === "scanning") return `Scanning… ${p.found || 0} files found`;
  if (p.phase === "pruning") return `Finishing: ${p.total} files checked`;
  const state = p.state === "paused" ? "Paused" : p.state === "waiting_for_chat" ? "Waiting for chat" : "Indexing";
  const counts = p.unchanged ? ` (${p.indexed} new or changed, ${p.unchanged} unchanged)` : "";
  const pct = p.total > 0 ? Math.round((100 * p.done) / p.total) : 0;
  return `${state} ${p.done} of ${p.total} (${pct}%)${counts}: ${p.current ?? ""}`;
}

// Thin bar across the top of the window: it fills as files are done, and sweeps while the total is not known yet.
function setTopProgress(p) {
  els.topProgress.hidden = false;
  if (!p || !(p.total > 0)) {
    els.topProgress.classList.add("indeterminate");
    return;
  }
  els.topProgress.classList.remove("indeterminate");
  const pct = Math.min(100, Math.round((100 * p.done) / p.total));
  els.topFill.style.width = `${pct}%`;
}

function clearTopProgress() {
  els.topProgress.hidden = true;
  els.topProgress.classList.remove("indeterminate");
  els.topFill.style.width = "0%";
}

function showJob(job) {
  const p = job.live_progress;
  els.jobText.textContent = progressText(p);
  els.jobPause.hidden = !p || p.phase !== "indexing";
  els.jobPause.textContent = p && p.state === "paused" ? "Resume" : "Pause";
  els.jobCancel.hidden = false;
  setTopProgress(p);
}

// Ask the server to stop the running job. The poll loop shows the final status once the job has stopped.
async function cancelJob() {
  if (trackedJobId === null) return;
  els.jobCancel.disabled = true;
  els.jobCancel.textContent = "Cancelling…";
  try {
    await api(`/jobs/${trackedJobId}/cancel`, { method: "POST" });
  } catch (err) {
    els.jobCancel.disabled = false;
    els.jobCancel.textContent = "Cancel";
    toast(errorMessage(err));
  }
}

async function togglePause() {
  if (trackedJobId === null) return;
  const action = els.jobPause.textContent === "Resume" ? "resume" : "pause";
  els.jobPause.disabled = true;
  try {
    await api(`/jobs/${trackedJobId}/${action}`, { method: "POST" });
    els.jobPause.textContent = action === "pause" ? "Resume" : "Pause";
  } catch (err) {
    toast(errorMessage(err));
  } finally {
    els.jobPause.disabled = false;
  }
}

// Poll one job until it finishes. The server has no job list endpoint yet, so track jobs we started.
export function trackJob(jobId) {
  if (trackedJobId === jobId) return;
  clearTimeout(pollTimer);
  trackedJobId = jobId;
  els.job.hidden = false;
  els.jobText.textContent = "Starting indexing…";
  els.jobPause.hidden = true;
  els.jobCancel.hidden = false;  // a queued job can be cancelled too
  els.jobCancel.disabled = false;
  els.jobCancel.textContent = "Cancel";
  setTopProgress(null);
  // One poll at a time: the next tick is scheduled only after this one finishes, and a tick for a job that is no longer tracked does nothing.
  const tick = async () => {
    let job;
    try {
      job = await api(`/jobs/${jobId}`);
    } catch (err) {
      if (trackedJobId !== jobId) return;
      trackedJobId = null;
      els.job.hidden = true;
      clearTopProgress();
      onChanged();
      toast(errorMessage(err));
      return;
    }
    if (trackedJobId !== jobId) return;
    if (job.status === "queued" || job.status === "running") {
      showJob(job);
      await refreshSources().catch(() => {});
      if (trackedJobId === jobId) pollTimer = setTimeout(tick, 800);
      return;
    }
    trackedJobId = null;
    els.job.hidden = true;
    clearTopProgress();
    await refreshSources().catch(() => {});
    onChanged();
    if (job.status === "succeeded") toast("Indexing finished");
    else if (job.status === "failed") toast(`Indexing failed: ${job.error || "unknown error"}`, { ms: 6000 });
    else toast(`Indexing ${job.status}`);
  };
  pollTimer = setTimeout(tick, 800);
}

// Ask the server to open the native folder or file chooser; the path comes back as a real absolute path.
async function pickAndAdd(kind, button) {
  button.disabled = true;
  try {
    const out = await api(`/pick?kind=${kind}`, { method: "POST" });
    if (!out.path) return;
    els.path.value = out.path;
    els.form.requestSubmit();
  } catch (err) {
    toast(errorMessage(err), { ms: 6000 });
  } finally {
    button.disabled = false;
  }
}

export function initSources() {
  els.form.addEventListener("submit", addSource);
  els.jobPause.addEventListener("click", togglePause);
  els.jobCancel.addEventListener("click", cancelJob);
  document.getElementById("pick-folder").addEventListener("click", (e) => pickAndAdd("folder", e.currentTarget));
  document.getElementById("pick-file").addEventListener("click", (e) => pickAndAdd("file", e.currentTarget));
  refreshSources().catch((err) => toast(errorMessage(err)));
}
