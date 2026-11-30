// Token usage panel: totals, per-kind breakdown, daily bars, chat efficiency and the heaviest chats.
import { api } from "./api.js";
import { el, errorMessage } from "./ui.js";

const panel = document.getElementById("usage");
const body = document.getElementById("usage-body");
const windowSel = document.getElementById("usage-days");

const fmt = (n) => (n === null || n === undefined ? "–" : Number(n).toLocaleString());
const KIND_LABEL = { chat: "Chat answers", train: "Training", probe: "Quality probe", anchor: "Self-anchors" };

export async function refreshUsage() {
  if (!panel || !panel.open) return;
  try {
    render(await api(`/usage?days=${windowSel.value}`));
  } catch (err) {
    body.replaceChildren(el("p", { class: "error-text", text: errorMessage(err) }));
  }
}

function render(u) {
  const t = u.totals;
  const cards = el("div", { class: "usage-cards" },
    card("Calls", fmt(t.calls)), card("Tokens in", fmt(t.tokens_in)),
    card("Tokens out", fmt(t.tokens_out)), card("Total", fmt(t.tokens_total)));

  const kinds = el("table", { class: "usage-table" },
    el("tr", {}, el("th", { text: "Source" }), el("th", { text: "Calls" }), el("th", { text: "In" }), el("th", { text: "Out" })),
    ...Object.entries(u.by_kind).map(([k, v]) =>
      el("tr", {}, el("td", { text: KIND_LABEL[k] || k }), el("td", { text: fmt(v.calls) }),
        el("td", { text: fmt(v.tokens_in) }), el("td", { text: fmt(v.tokens_out) }))));

  const max = Math.max(1, ...u.by_day.map((d) => d.tokens_in + d.tokens_out));
  const days = u.by_day.length
    ? el("div", { class: "usage-days" }, ...u.by_day.map((d) => {
        const total = d.tokens_in + d.tokens_out;
        return el("div", { class: "usage-day", title: `${d.day}: ${fmt(total)} tokens, ${d.calls} calls` },
          el("div", { class: "usage-bar", style: `height:${Math.max(4, Math.round(100 * total / max))}%` }),
          el("div", { class: "usage-label", text: d.day.slice(5) }));
      }))
    : el("p", { class: "empty-note", text: "No usage in this window yet." });

  const c = u.chat;
  const eff = el("ul", { class: "usage-facts" },
    el("li", {}, `Answers: ${fmt(c.answers)}${c.cancelled ? ` (${c.cancelled} cancelled)` : ""}`),
    el("li", {}, `Avg prompt: ${fmt(c.avg_prompt_tokens)} tokens of ${fmt(c.context_window)} (${c.avg_context_used_pct ?? "–"}%)`),
    el("li", {}, `Largest prompt: ${fmt(c.max_prompt_tokens)} tokens (${c.max_context_used_pct ?? "–"}% of context)`),
    el("li", {}, `Avg answer: ${fmt(c.avg_output_tokens)} tokens`),
    el("li", {}, `Speed: ${c.avg_gen_tokens_per_s ?? "–"} tokens/s, latency ${c.avg_latency_ms ?? "–"} ms`));

  const heavy = u.heaviest_chats.length
    ? el("ol", { class: "usage-facts" }, ...u.heaviest_chats.map((h) =>
        el("li", {}, `${h.title || "Untitled"}: ${fmt(h.tokens)} tokens in ${h.calls} calls`)))
    : el("p", { class: "empty-note", text: "No chats in this window." });

  const training = u.training.length
    ? el("ul", { class: "usage-facts" }, ...u.training.map((r) =>
        el("li", {}, `${r.version}: ${fmt(r.trained_tokens)} trained tokens, ${r.status}`)))
    : el("p", { class: "empty-note", text: "No training runs in this window." });

  body.replaceChildren(
    cards,
    el("h3", { class: "usage-h", text: "By source" }), kinds,
    el("h3", { class: "usage-h", text: "Per day (in + out)" }), days,
    el("h3", { class: "usage-h", text: "Chat efficiency" }), eff,
    el("h3", { class: "usage-h", text: "Heaviest chats" }), heavy,
    el("h3", { class: "usage-h", text: "Training" }), training,
  );
}

function card(label, value) {
  return el("div", { class: "usage-card" }, el("div", { class: "usage-value", text: value }), el("div", { class: "usage-label", text: label }));
}

export function initUsage() {
  if (!panel) return;
  panel.addEventListener("toggle", () => refreshUsage());
  windowSel.addEventListener("change", () => refreshUsage());
  setInterval(refreshUsage, 30000);
  refreshUsage();  // the section may already be open from the saved state
}

