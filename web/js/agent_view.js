// Pure rendering for the agent panel: builds DOM from agent events. No fetch, no globals.
// Server strings go in through textContent (the `text` prop of el), never innerHTML.
import { el } from "./ui.js";

const TERMINAL_OR_META = new Set(["stopped", "error", "final", "undo", "mode_changed"]);

function item(cls, ...children) {
  return el("li", { class: `tl-item ${cls}` }, ...children);
}

function pre(text, cls = "tl-pre") {
  return el("pre", { class: cls, text: String(text ?? "") });
}

function count(value) {
  return Array.isArray(value) ? value.length : value;
}

export function argvText(argv) {
  return Array.isArray(argv) ? argv.join(" ") : String(argv ?? "");
}

function argsHint(args) {
  if (!args || typeof args !== "object") return "";
  const text = JSON.stringify(args);
  return text === "{}" ? "" : ` ${text.length > 80 ? `${text.slice(0, 77)}...` : text}`;
}

function toolDetails(ev) {
  return el("details", { class: "tl-tool", "data-call-id": ev.call_id },
    el("summary", { text: `${ev.tool}${argsHint(ev.args)}` }),
    pre(JSON.stringify(ev.args ?? {}, null, 2)));
}

// One-line text used by the status line, the timeline and the live announcer.
export function summarize(ev) {
  switch (ev.type) {
    case "run_started": return `Run started in ${ev.mode} mode.`;
    case "step": return `Step ${ev.step} of ${ev.max_steps}.`;
    case "model_delta": return "Thinking.";
    case "model_reply": return `Reply received (${ev.tokens} tokens).`;
    case "repair": return `Repairing the reply: ${ev.message}`;
    case "tool_call": return `Tool ${ev.tool}${argsHint(ev.args)}`;
    case "tool_result": return `${ev.tool} ${ev.ok ? "ok" : "failed"}: ${ev.preview}`;
    case "context": return `Context ${ev.used_tokens} of ${ev.budget_tokens} tokens.`;
    case "approval_required":
      return ev.kind === "edit"
        ? `Edit to ${ev.path} needs approval.`
        : `Command needs approval: ${argvText(ev.argv)}`;
    case "approval_resolved": return `Approval ${ev.choice} by ${ev.by}.`;
    case "edit_rejected": return `Edit to ${ev.path} rejected: ${ev.reason}`;
    case "verify_started": return `Verifying ${ev.path}.`;
    case "verify_result": return `Verification ${ev.ok ? "passed" : "failed"} for ${ev.path}.`;
    case "edit_applied": return `Edit applied to ${ev.path}.`;
    case "command_started": return `Command started: ${argvText(ev.argv)}`;
    case "command_result": return `Command finished with exit code ${ev.exit_code}.`;
    case "skill_loaded": return `Skill loaded: ${ev.name}.`;
    case "subagent_started": return `Helper started: ${ev.goal}`;
    case "subagent_finished": return `Helper ${ev.ok ? "finished" : "failed"}.`;
    case "notice": return String(ev.message ?? "");
    case "mode_changed": return `Mode is now ${ev.mode}.`;
    case "final": return "The run produced a final answer.";
    case "error": return `Error: ${ev.message}`;
    case "stopped": return `Run ${ev.status}: ${ev.reason}.`;
    case "undo": return `Run undone: ${count(ev.restored)} restored, ${count(ev.removed)} removed.`;
    default: return String(ev.type || "event");
  }
}

// Every event type in the SSE schema has a renderer. Null means the event shows only in the status line.
export const EVENT_RENDERERS = {
  run_started: (ev) => item("tl-run", summarize(ev)),
  step: (ev) => item("tl-step", summarize(ev)),
  model_delta: () => null,
  model_reply: (ev) => item("tl-reply", summarize(ev), ev.text ? pre(ev.text) : null),
  repair: (ev) => item("tl-repair", summarize(ev)),
  tool_call: (ev) => item("tl-tool-call", toolDetails(ev)),
  tool_result: (ev) => item("tl-tool-result", summarize(ev)),
  context: () => null,
  approval_required: (ev) => item("tl-approval", summarize(ev)),
  approval_resolved: (ev) => item("tl-approval-resolved", summarize(ev)),
  edit_rejected: (ev) => item("tl-edit-rejected", summarize(ev)),
  verify_started: (ev) => item("tl-verify", summarize(ev), pre(argvText(ev.argv), "tl-pre tl-argv")),
  verify_result: (ev) => item("tl-verify", summarize(ev), ev.preview ? pre(ev.preview) : null),
  edit_applied: (ev) => item("tl-edit", summarize(ev), ev.diff ? renderDiff(ev.diff) : null),
  command_started: (ev) => item("tl-command", summarize(ev), el("span", { class: "tl-tier", text: ` (${ev.tier})` })),
  command_result: (ev) => item("tl-command", summarize(ev), ev.preview ? pre(ev.preview) : null),
  skill_loaded: (ev) => item("tl-skill", summarize(ev)),
  subagent_started: (ev) => item("tl-subagent", summarize(ev)),
  subagent_finished: (ev) => item("tl-subagent", summarize(ev), ev.summary ? pre(ev.summary) : null),
  notice: (ev) => item("tl-notice", summarize(ev)),
  mode_changed: (ev) => item("tl-mode", summarize(ev)),
  final: (ev) => item("tl-final", summarize(ev), pre(ev.text)),
  error: (ev) => item("tl-error", summarize(ev)),
  stopped: (ev) => item("tl-stopped", summarize(ev)),
  undo: (ev) => item("tl-undo", summarize(ev)),
};

// Splits a unified diff into kinded lines. The leading +, - or space stays in the text,
// so meaning never depends on colour.
export function parseUnifiedDiff(text) {
  const out = [];
  for (const line of String(text ?? "").split("\n")) {
    if (line.startsWith("+++") || line.startsWith("---") || line.startsWith("@@")
        || line.startsWith("diff ") || line.startsWith("index ")) {
      out.push({ kind: "meta", text: line });
    } else if (line.startsWith("+")) {
      out.push({ kind: "add", text: line });
    } else if (line.startsWith("-")) {
      out.push({ kind: "del", text: line });
    } else {
      out.push({ kind: "ctx", text: line });
    }
  }
  if (out.length && out[out.length - 1].kind === "ctx" && out[out.length - 1].text === "") out.pop();
  return out;
}

export function renderDiff(text) {
  const lines = parseUnifiedDiff(text);
  return el("pre", { class: "diff" },
    ...lines.map((l) => el("span", { class: `diff-line diff-${l.kind}`, text: l.text })));
}

// Approval card for an edit (one checkbox per hunk) or a command. onDecide(actionId, choice, hunks, note).
export function renderApproval(ev, { onDecide }) {
  const id = `approval-${ev.action_id}`;
  const heading = el("h3", {
    id: `${id}-h`,
    tabindex: "-1",
    class: "agent-h approval-h",
    text: ev.kind === "edit" ? `Edit to ${ev.path}` : "Command approval",
  });
  const parts = [];
  if (ev.reason) parts.push(el("p", { class: "empty-note", text: `Why approval is needed: ${ev.reason}` }));
  const note = el("input", { type: "text", class: "agent-note", maxlength: "500", "aria-label": "Note for the agent" });
  const buttons = [];
  let hunkBoxes = [];
  let allIndexes = [];

  if (ev.kind === "edit") {
    if (ev.explanation) parts.push(el("p", { text: ev.explanation }));
    if (ev.review) {
      parts.push(el("p", { class: "empty-note", text: `Reviewer: ${ev.review.verdict}` }));
      for (const n of Array.isArray(ev.review.notes) ? ev.review.notes : []) {
        parts.push(el("p", { class: "empty-note", text: String(n) }));
      }
    }
    const hunks = Array.isArray(ev.hunks) ? ev.hunks : [];
    allIndexes = hunks.map((h) => h.index);
    hunkBoxes = hunks.map((h) => {
      const box = el("input", { type: "checkbox", id: `${id}-hunk-${h.index}`, checked: true });
      return { index: h.index, box, node: el("fieldset", { class: "approval-hunk" },
        el("legend", { text: `Hunk ${h.index}` }),
        el("label", { for: `${id}-hunk-${h.index}` }, box, ` Accept hunk ${h.index}`),
        renderDiff(h.diff)) };
    });
    parts.push(...hunkBoxes.map((h) => h.node));
    buttons.push(
      el("button", { class: "btn", type: "button", "data-choice": "selected",
        onclick: () => onDecide(ev.action_id, "approve",
          hunkBoxes.filter((h) => h.box.checked).map((h) => h.index),
          note.value.trim() || undefined) }, "Accept selected"),
      el("button", { class: "btn btn-primary", type: "button", "data-shortcut": "accept", "data-choice": "all",
        onclick: () => onDecide(ev.action_id, "approve", allIndexes, note.value.trim() || undefined) }, "Accept all"),
    );
  } else {
    const argv = Array.isArray(ev.argv) ? ev.argv : [String(ev.argv ?? "")];
    parts.push(el("p", {}, "Command: ", ...argv.flatMap((t, i) => [i ? " " : null, el("code", { text: String(t) })])));
    const tier = ev.tier ? `Tier: ${ev.tier}` : "";
    const timeout = ev.timeout_s ? `, timeout ${ev.timeout_s} s` : "";
    if (tier) parts.push(el("p", { class: "empty-note", text: `${tier}${timeout}` }));
    buttons.push(
      el("button", { class: "btn btn-primary", type: "button", "data-shortcut": "accept",
        onclick: () => onDecide(ev.action_id, "approve", undefined, note.value.trim() || undefined) }, "Approve"),
    );
  }
  buttons.push(
    el("button", { class: "btn btn-danger", type: "button", "data-shortcut": "reject",
      onclick: () => onDecide(ev.action_id, "reject", undefined, note.value.trim() || undefined) }, "Reject"),
  );

  return el("section", { class: "approval-card", "data-action-id": ev.action_id, "aria-labelledby": `${id}-h` },
    heading, ...parts, note, el("div", { class: "agent-actions" }, ...buttons));
}

// Pure state reducer. Tracks status, pending approvals by action_id, helpers by agent_id, and the last persisted seq.
export function initialState() {
  return { status: "idle", live: false, mode: null, pending: {}, subagents: {}, lastSeq: 0 };
}

export function reduce(state, ev) {
  const next = { ...state, pending: { ...state.pending }, subagents: { ...state.subagents } };
  if (typeof ev.seq === "number" && ev.seq > next.lastSeq) next.lastSeq = ev.seq;

  if (ev.type === "stopped") {
    next.status = "finished";
    next.live = false;
    next.pending = {};
    return next;
  }
  // Any activity after a stop re-opens the view (for example after a resume).
  // A replayed old stopped event followed by more events therefore does not end the view.
  if (!TERMINAL_OR_META.has(ev.type)) next.status = "running";
  else if (ev.type === "mode_changed" && next.status === "running") next.mode = ev.mode;

  switch (ev.type) {
    case "run_started":
      next.status = "running";
      next.mode = ev.mode;
      break;
    case "notice":
      if (ev.code === "RESUMED") next.status = "running";
      break;
    case "approval_required":
      next.pending[ev.action_id] = ev;
      break;
    case "approval_resolved":
      delete next.pending[ev.action_id];
      break;
    case "subagent_started":
      next.subagents[ev.agent_id] = { agent_id: ev.agent_id, goal: ev.goal, state: "running" };
      break;
    case "subagent_finished":
      next.subagents[ev.agent_id] = {
        ...(next.subagents[ev.agent_id] || { agent_id: ev.agent_id, goal: "" }),
        state: ev.ok ? "done" : "failed",
        summary: ev.summary,
      };
      break;
    default:
      break;
  }
  next.live = next.status === "running";
  return next;
}
