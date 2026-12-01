// Agent panel controller: tabs, run form, live event stream, approvals, undo, history and shortcuts.
import { api, streamAgentEvents } from "./api.js";
import { EVENT_RENDERERS, initialState, reduce, renderApproval, summarize } from "./agent_view.js";
import { el, errorMessage, toast } from "./ui.js";

const $ = (id) => document.getElementById(id);
const BACKOFF_MS = [1000, 2000, 5000];
const MAX_RECONNECTS = 8;
const ANNOUNCE = new Set(["approval_required", "edit_applied", "stopped", "error"]);
const MODE_HELP = {
  plan: "Plan: the agent reads files and proposes a plan without applying edits.",
  manual: "Manual: every edit and command waits for your approval.",
  auto: "Auto: edits are checked and applied without asking; commands outside the allow list still ask.",
};

let view = initialState();
let runId = null;
let abort = null;
let attempt = 0;
let quiet = false;
let thinkingNode = null;
let thinkingChars = 0;
let settingsLoaded = false;
const toolDetails = new Map();
const touched = new Set();
const openers = new Map();

function setStatus(text) {
  $("agent-status").textContent = text;
}

function announce(text) {
  const live = $("agent-live");
  live.textContent = "";
  live.textContent = text;
}

function updateControls() {
  const live = view.live;
  $("agent-run").disabled = live;
  $("agent-stop").hidden = !live;
  $("agent-undo").disabled = live || !runId;
}

function resetView() {
  if (abort) abort.abort();
  abort = null;
  attempt = 0;
  view = initialState();
  toolDetails.clear();
  touched.clear();
  thinkingNode = null;
  thinkingChars = 0;
  $("agent-timeline").replaceChildren();
  $("agent-approvals-list").replaceChildren();
  renderSubagents();
  setStatus("Idle.");
  updateControls();
}

function renderSubagents() {
  const list = $("agent-subagents");
  const rows = Object.values(view.subagents);
  list.replaceChildren(...rows.map((s) =>
    el("li", { class: "tl-subagent-row", text: `${s.agent_id}: ${s.goal || ""} (${s.state})` })));
  list.hidden = rows.length === 0;
}

// ---- tabs -------------------------------------------------------------------

function showTab(name) {
  const isAgent = name === "agent";
  const chat = $("tab-chat");
  const agent = $("tab-agent");
  chat.setAttribute("aria-selected", String(!isAgent));
  agent.setAttribute("aria-selected", String(isAgent));
  chat.tabIndex = isAgent ? -1 : 0;
  agent.tabIndex = isAgent ? 0 : -1;
  $("panel-chat").hidden = isAgent;
  $("panel-agent").hidden = !isAgent;
  if (isAgent && !settingsLoaded) loadSettings();
  if (isAgent) refreshHistory();
}

function wireTabs() {
  const tabs = [$("tab-chat"), $("tab-agent")];
  tabs[0].addEventListener("click", () => showTab("chat"));
  tabs[1].addEventListener("click", () => showTab("agent"));
  $("tab-chat").closest('[role="tablist"]').addEventListener("keydown", (e) => {
    const i = tabs.indexOf(document.activeElement);
    if (i === -1) return;
    let next = null;
    if (e.key === "ArrowRight") next = (i + 1) % tabs.length;
    else if (e.key === "ArrowLeft") next = (i - 1 + tabs.length) % tabs.length;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = tabs.length - 1;
    if (next === null) return;
    e.preventDefault();
    showTab(next === 0 ? "chat" : "agent");
    tabs[next].focus();
  });
}

// ---- settings and mode ------------------------------------------------------

function updateModeHelp(mode) {
  $("agent-mode-help").textContent = MODE_HELP[mode] || "";
}

async function loadSettings() {
  try {
    const s = await api("/agent/settings");
    const modes = Array.isArray(s.modes) && s.modes.length ? s.modes : ["plan", "manual", "auto"];
    $("agent-mode").replaceChildren(...modes.map((m) =>
      new Option(m.charAt(0).toUpperCase() + m.slice(1), m, false, m === s.default_mode)));
    updateModeHelp($("agent-mode").value);
    settingsLoaded = true;
  } catch (err) {
    toast(errorMessage(err), { ms: 6000 });
  }
}

async function onModeChange() {
  const mode = $("agent-mode").value;
  updateModeHelp(mode);
  if (!runId || !view.live) return;
  try {
    const out = await api(`/agent/runs/${runId}/mode`, { method: "POST", body: { mode } });
    view = { ...view, mode: out.mode };
    toast(`Mode set to ${out.mode}.`, { ms: 2500 });
  } catch (err) {
    toast(errorMessage(err), { ms: 6000 });
  }
}

// ---- event handling ---------------------------------------------------------

function findCard(actionId) {
  return [...$("agent-approvals-list").children].find((c) => c.dataset.actionId === actionId) || null;
}

function focusAfterCard(card) {
  const cards = [...$("agent-approvals-list").children];
  const i = cards.indexOf(card);
  const next = cards[i + 1] || cards[i - 1];
  if (next && next !== card) {
    next.querySelector("h3").focus();
    return;
  }
  const last = $("agent-timeline").lastElementChild;
  if (last) last.focus();
  else $("agent-status").focus();
}

function addApprovalCard(ev) {
  const list = $("agent-approvals-list");
  if (findCard(ev.action_id)) return;
  const card = renderApproval(ev, { onDecide: decide });
  list.append(card);
  const active = document.activeElement;
  if (!active || active === document.body || $("agent-timeline").contains(active)) {
    card.querySelector("h3").focus();
  }
}

function removeApprovalCard(actionId) {
  const card = findCard(actionId);
  if (!card) return;
  if (card.contains(document.activeElement)) focusAfterCard(card);
  card.remove();
}

function clearApprovalCards() {
  $("agent-approvals-list").replaceChildren();
}

function handleEvent(ev) {
  if (typeof ev.seq === "number" && ev.seq <= view.lastSeq) return; // already shown
  view = reduce(view, ev);

  if (ev.type === "model_delta") {
    thinkingChars += String(ev.text ?? "").length;
    if (!thinkingNode) {
      thinkingNode = el("li", { class: "tl-item tl-thinking", tabindex: "-1" });
      $("agent-timeline").append(thinkingNode);
    }
    thinkingNode.textContent = `Thinking. (${thinkingChars} characters so far)`;
    updateControls();
    return;
  }
  if (thinkingNode) {
    thinkingNode.remove();
    thinkingNode = null;
    thinkingChars = 0;
  }

  if (ev.type === "tool_result" && toolDetails.has(ev.call_id)) {
    toolDetails.get(ev.call_id).append(el("pre", { class: "tl-pre", text: `${ev.ok ? "ok" : "failed"}: ${ev.preview ?? ""}` }));
  } else {
    const renderer = EVENT_RENDERERS[ev.type];
    const node = renderer ? renderer(ev) : null;
    if (node) {
      node.tabIndex = -1;
      $("agent-timeline").append(node);
      if (ev.type === "tool_call") {
        const details = node.querySelector("details");
        if (details) toolDetails.set(ev.call_id, details);
      }
    }
  }

  if (ev.type === "approval_required") addApprovalCard(ev);
  if (ev.type === "approval_resolved") removeApprovalCard(ev.action_id);
  if (ev.type === "edit_applied") touched.add(ev.path);
  if (ev.type === "subagent_started" || ev.type === "subagent_finished") renderSubagents();
  if (ev.type === "mode_changed" && $("agent-mode").querySelector(`option[value="${ev.mode}"]`)) {
    $("agent-mode").value = ev.mode;
    updateModeHelp(ev.mode);
  }

  setStatus(summarize(ev));
  if (!quiet && ANNOUNCE.has(ev.type)) announce(summarize(ev));
  if (ev.type === "stopped") finishRun();

  const last = $("agent-timeline").lastElementChild;
  if (last) last.scrollIntoView({ block: "nearest" });
  updateControls();
}

function finishRun() {
  thinkingNode = null;
  clearApprovalCards();
  view = { ...view, live: false };
  updateControls();
  refreshHistory();
}

// ---- live stream ------------------------------------------------------------

async function follow() {
  const id = runId;
  if (!id) return;
  const ctrl = new AbortController();
  if (abort) abort.abort();
  abort = ctrl;
  try {
    for await (const ev of streamAgentEvents(id, view.lastSeq, ctrl.signal)) {
      if (id !== runId) return;
      attempt = 0;
      handleEvent(ev);
    }
  } catch (err) {
    if (ctrl.signal.aborted || id !== runId) return;
    toast(errorMessage(err), { ms: 6000 });
  }
  if (ctrl.signal.aborted || id !== runId || view.status === "finished") return;
  if (attempt >= MAX_RECONNECTS) {
    setStatus("Connection lost. Open the run from History to follow it again.");
    announce("Connection lost.");
    view = { ...view, live: false };
    updateControls();
    return;
  }
  const delay = BACKOFF_MS[Math.min(attempt, BACKOFF_MS.length - 1)];
  attempt += 1;
  setTimeout(() => {
    if (id === runId && view.status !== "finished") follow();
  }, delay);
}

// ---- run actions ------------------------------------------------------------

async function startRun() {
  const task = $("agent-task").value.trim();
  if (!task) {
    toast("Describe the task first.", { ms: 3000 });
    return;
  }
  const mode = $("agent-mode").value;
  resetView();
  try {
    const out = await api("/agent/runs", { method: "POST", body: { task, ...(mode ? { mode } : {}) } });
    runId = out.run_id;
    view = { ...initialState(), status: "running", live: true, mode: out.mode || mode || null };
    updateControls();
    setStatus("Starting.");
    $("agent-status").focus();
    announce("Run started.");
    follow();
  } catch (err) {
    toast(errorMessage(err), { ms: 6000 });
  }
}

async function stopRun() {
  if (!runId || !view.live) return;
  try {
    await api(`/agent/runs/${runId}/cancel`, { method: "POST" });
    setStatus("Stopping.");
    announce("Stopping the run.");
  } catch (err) {
    toast(errorMessage(err), { ms: 6000 });
  }
}

// The decision body carries only these four keys. The server uses the stored payload for everything else.
async function decide(actionId, choice, hunks, note) {
  const decision = { action_id: actionId, choice, hunks, note: note || undefined };
  const card = findCard(actionId);
  try {
    await api(`/agent/runs/${runId}/decisions`, { method: "POST", body: decision });
    if (card) focusAfterCard(card);
  } catch (err) {
    toast(errorMessage(err), { ms: 6000 });
  }
}

// ---- history ----------------------------------------------------------------

function runRow(run) {
  const label = run.task ? String(run.task) : run.run_id;
  const actions = el("div", { class: "row-actions" },
    el("button", { class: "btn btn-small", type: "button", "data-action": "open", text: "Open" }));
  if (run.status === "interrupted") {
    actions.append(
      el("button", { class: "btn btn-small", type: "button", "data-action": "resume", text: "Resume" }),
      el("button", { class: "btn btn-small", type: "button", "data-action": "discard", text: "Discard" }),
    );
  }
  return el("li", { "data-run-id": run.run_id, class: run.run_id === runId ? "active" : null },
    el("div", { class: "row-title", text: label }),
    el("div", { class: "row-meta", text: `${run.mode || ""} ${run.status || ""}`.trim() }),
    actions);
}

async function refreshHistory() {
  const list = $("agent-runs");
  try {
    const data = await api("/agent/runs?limit=50");
    const runs = Array.isArray(data.runs) ? data.runs : [];
    list.replaceChildren(...(runs.length ? runs.map(runRow) : [el("li", { class: "empty-note", text: "No runs yet." })]));
  } catch (_) {
    list.replaceChildren(el("li", { class: "empty-note", text: "History is not available." }));
  }
}

async function openRun(id, { follow: forceFollow = false } = {}) {
  let detail;
  try {
    detail = await api(`/agent/runs/${id}`);
  } catch (err) {
    toast(errorMessage(err), { ms: 6000 });
    return;
  }
  resetView();
  runId = id;
  quiet = true;
  try {
    const page = await api(`/agent/runs/${id}/events?after=0&follow=0`);
    for (const ev of page.events || []) handleEvent(ev);
  } catch (err) {
    toast(errorMessage(err), { ms: 6000 });
  } finally {
    quiet = false;
  }
  if ((detail.live || forceFollow) && view.status !== "finished") {
    view = { ...view, status: "running", live: true };
    updateControls();
    follow();
  }
  updateControls();
}

async function resumeRun(id) {
  try {
    await api(`/agent/runs/${id}/resume`, { method: "POST" });
  } catch (err) {
    toast(errorMessage(err), { ms: 6000 });
    return;
  }
  await openRun(id, { follow: true });
}

async function discardRun(id) {
  try {
    await api(`/agent/runs/${id}/discard`, { method: "POST" });
    if (id === runId) {
      runId = null;
      resetView();
    }
    toast("Run discarded.", { ms: 2500 });
    refreshHistory();
  } catch (err) {
    toast(errorMessage(err), { ms: 6000 });
  }
}

// ---- undo -------------------------------------------------------------------

function openDialog(dialog) {
  openers.set(dialog, document.activeElement);
  dialog.showModal();
}

function openUndo() {
  if (!runId || view.live) return;
  $("agent-undo-text").textContent = touched.size
    ? `These files will be restored to their state before the run: ${[...touched].join(", ")}.`
    : "Files changed by this run will be restored to their state before the run.";
  $("agent-undo-conflicts").replaceChildren();
  $("agent-undo-force-label").hidden = true;
  $("agent-undo-force").checked = false;
  openDialog($("agent-undo-dialog"));
}

async function confirmUndo() {
  const force = $("agent-undo-force").checked;
  try {
    const out = await api(`/agent/runs/${runId}/undo`, { method: "POST", body: { force } });
    $("agent-undo-dialog").close();
    toast("Run undone.", { ms: 2500 });
    announce(`Undo finished: ${out.restored ?? 0} restored, ${out.removed ?? 0} removed.`);
    refreshHistory();
  } catch (err) {
    if (err.code === "UNDO_CONFLICT") {
      const conflicts = Array.isArray(err.details?.conflicts) ? err.details.conflicts : [];
      $("agent-undo-conflicts").replaceChildren(...conflicts.map((c) =>
        el("li", { text: typeof c === "string" ? c : (c.path || JSON.stringify(c)) })));
      $("agent-undo-force-label").hidden = false;
      setStatus("Undo stopped: some files changed since the run. Review them, then tick Force to overwrite.");
    } else {
      toast(errorMessage(err), { ms: 6000 });
    }
  }
}

// ---- keyboard ---------------------------------------------------------------

function focusedCard() {
  return [...$("agent-approvals-list").children].find((c) => c.contains(document.activeElement)) || null;
}

function moveCard(step) {
  const cards = [...$("agent-approvals-list").children];
  if (!cards.length) return;
  const current = focusedCard();
  const i = current ? cards.indexOf(current) + step : (step > 0 ? 0 : cards.length - 1);
  const target = cards[(i + cards.length) % cards.length];
  target.querySelector("h3").focus();
}

function onKeydown(e) {
  if (e.defaultPrevented || e.altKey || $("panel-agent").hidden) return;
  if (document.querySelector("dialog[open]")) return;
  const target = e.target;
  if (target instanceof HTMLElement && target.matches("input, textarea, select, [contenteditable]")) return;
  const mod = e.ctrlKey || e.metaKey;
  if (mod && e.key === ".") {
    e.preventDefault();
    stopRun();
    return;
  }
  if (mod) return;
  switch (e.key) {
    case "j": moveCard(1); break;
    case "k": moveCard(-1); break;
    case "a": {
      const card = focusedCard();
      if (!card) { toast("Focus an approval card first.", { ms: 2500 }); return; }
      card.querySelector('[data-shortcut="accept"]')?.click();
      break;
    }
    case "r": {
      const card = focusedCard();
      if (!card) { toast("Focus an approval card first.", { ms: 2500 }); return; }
      card.querySelector('[data-shortcut="reject"]')?.click();
      break;
    }
    case "u": openUndo(); break;
    case "?": openDialog($("agent-shortcuts")); break;
    default: return;
  }
  e.preventDefault();
}

// ---- wiring -----------------------------------------------------------------

export function initAgent() {
  wireTabs();
  $("agent-form").addEventListener("submit", (e) => {
    e.preventDefault();
    startRun();
  });
  $("agent-task").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      $("agent-form").requestSubmit();
    }
  });
  $("agent-mode").addEventListener("change", onModeChange);
  $("agent-stop").addEventListener("click", stopRun);
  $("agent-undo").addEventListener("click", openUndo);
  $("agent-undo-confirm").addEventListener("click", confirmUndo);
  $("agent-shortcuts-btn").addEventListener("click", () => openDialog($("agent-shortcuts")));
  $("agent-runs").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-action]");
    if (!btn) return;
    const id = btn.closest("li")?.dataset.runId;
    if (!id) return;
    if (btn.dataset.action === "open") openRun(id);
    else if (btn.dataset.action === "resume") resumeRun(id);
    else if (btn.dataset.action === "discard") discardRun(id);
  });
  for (const dialog of document.querySelectorAll("dialog#agent-shortcuts, dialog#agent-undo-dialog")) {
    dialog.querySelectorAll("[data-close]").forEach((b) => b.addEventListener("click", () => dialog.close()));
    dialog.addEventListener("close", () => {
      const opener = openers.get(dialog);
      openers.delete(dialog);
      if (opener && opener.isConnected) opener.focus();
    });
  }
  document.addEventListener("keydown", onKeydown);
  updateControls();
  renderSubagents();

  // Re-attach to a run that is still live (for example after a page reload).
  api("/agent/runs?limit=20")
    .then((data) => {
      const live = (data.runs || []).find((r) => r.live === true || r.status === "running");
      if (live) openRun(live.run_id);
    })
    .catch(() => {});
}
