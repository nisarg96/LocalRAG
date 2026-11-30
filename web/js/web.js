// Web access: the permission dialog, the policy setting, and the log of requests sent to the web.
import { api } from "./api.js";
import { el, errorMessage, toast } from "./ui.js";

const els = {
  dialog: document.getElementById("web-dialog"),
  query: document.getElementById("web-dialog-query"),
  reason: document.getElementById("web-dialog-reason"),
  panel: document.getElementById("web-panel"),
  policy: document.getElementById("web-policy"),
  revoke: document.getElementById("web-revoke"),
  state: document.getElementById("web-state"),
  log: document.getElementById("web-log"),
  logEmpty: document.getElementById("web-log-empty"),
};

// Show the exact query the server will send, and resolve with once | session | always | deny.
// Closing the dialog with Escape counts as deny.
export function askWebPermission({ query, reason }) {
  return new Promise((resolve) => {
    els.query.textContent = query;
    els.reason.textContent = reason ? `Asked because ${reason}.` : "";
    const ac = new AbortController();
    const finish = (decision) => {
      ac.abort();
      if (els.dialog.open) els.dialog.close();
      resolve(decision);
      refreshWeb().catch(() => {});
    };
    for (const btn of els.dialog.querySelectorAll("button[data-decision]")) {
      btn.addEventListener("click", () => finish(btn.dataset.decision), { signal: ac.signal });
    }
    els.dialog.addEventListener("cancel", (event) => { event.preventDefault(); finish("deny"); }, { signal: ac.signal });
    els.dialog.showModal();
    els.dialog.querySelector('button[data-decision="deny"]').focus();
  });
}

const POLICY_NOTES = {
  ask: "Asks before each web search.",
  always: "Searches without asking. Revoke to be asked again.",
  never: "No web search is ever made, even when requested for a message.",
};

export async function refreshWeb() {
  const s = await api("/web/settings");
  els.policy.value = s.policy;
  els.revoke.disabled = !(s.policy === "always" || s.session_granted);
  els.state.textContent = s.session_granted && s.policy === "ask"
    ? "Allowed for this session (until the app restarts)."
    : POLICY_NOTES[s.policy] || "";
  if (!els.panel.open) return;
  const log = await api("/web/log");
  els.logEmpty.hidden = log.length > 0;
  els.log.replaceChildren(...log.map((r) => el("li", {},
    el("div", { class: "row-title", text: r.query, title: r.query }),
    el("div", { class: "row-meta",
      text: `${r.created_at.replace("T", " ").slice(0, 16)} · ${r.decision} · ${r.status} · ${r.result_count} results` }),
  )));
}

export function initWeb() {
  els.policy.addEventListener("change", async () => {
    try {
      await api("/web/settings", { method: "PUT", body: { policy: els.policy.value } });
    } catch (err) {
      toast(errorMessage(err), { ms: 6000 });
    }
    refreshWeb().catch(() => {});
  });
  els.revoke.addEventListener("click", async () => {
    try {
      await api("/web/permission", { method: "DELETE" });
      toast("Web permission revoked. You will be asked again.");
    } catch (err) {
      toast(errorMessage(err), { ms: 6000 });
    }
    refreshWeb().catch(() => {});
  });
  els.panel.addEventListener("toggle", () => refreshWeb().catch(() => {}));
  refreshWeb().catch(() => {});
}
