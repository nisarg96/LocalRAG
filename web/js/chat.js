// Chat panel: message list, streaming render, sources and citations, stop, chat history.
import { api, streamChat } from "./api.js";
import { copyText, el, errorMessage, toast } from "./ui.js";
import { askWebPermission } from "./web.js";

const els = {
  messages: document.getElementById("messages"),
  form: document.getElementById("composer"),
  input: document.getElementById("input"),
  send: document.getElementById("send"),
  stop: document.getElementById("stop"),
  chats: document.getElementById("chats"),
  newChat: document.getElementById("new-chat"),
  chatSearch: document.getElementById("chat-search"),
  chatsEmpty: document.getElementById("chats-empty"),
  webMode: document.getElementById("web-mode"),
};

const state = {
  chatId: null,
  ready: false,      // model ready (set by app.js)
  active: null,      // in-flight generation
};

let listeners = { onChatsChanged: () => {}, onFeedbackChanged: () => {} };
export function onChatsChanged(fn) { listeners.onChatsChanged = fn; }
export function onFeedbackChanged(fn) { listeners.onFeedbackChanged = fn; }

export function setReady(ready) {
  state.ready = ready;
  updateComposer();
}

function updateComposer() {
  const busy = !!state.active;
  els.send.hidden = busy;
  els.stop.hidden = !busy;
  els.input.disabled = !state.ready;
  els.send.disabled = !state.ready;
  els.input.placeholder = state.ready
    ? "Ask a question about your sources…"
    : "Model is loading. You can add sources meanwhile.";
}

// ---- rendering -------------------------------------------------------------

function inner() {
  let node = els.messages.querySelector(".messages-inner");
  if (!node) {
    node = el("div", { class: "messages-inner" });
    els.messages.replaceChildren(node);
  }
  return node;
}

function clearWelcome() {
  inner();
}

function scrollToBottom() {
  els.messages.scrollTop = els.messages.scrollHeight;
}

// Turn [n] citations into links that point at the source entry. Done before markdown parsing.
function withCitationLinks(text) {
  return text.replace(/\[(\d+)\](?!\()/g, "[$1](#src-$1)");
}

function renderMarkdown(text) {
  const html = window.marked.parse(withCitationLinks(text), { gfm: true, breaks: true });
  return window.DOMPurify.sanitize(html, { ADD_ATTR: ["target"] });
}

// A copy button that flips to "Copied" (or "Copy failed") for a moment after it is clicked.
function copyButton(label, getText) {
  const btn = el("button", { class: "btn copy-btn", type: "button", text: label });
  let timer = 0;
  btn.addEventListener("click", async () => {
    const ok = await copyText(getText());
    clearTimeout(timer);
    btn.textContent = ok ? "Copied" : "Copy failed";
    btn.classList.toggle("copied", ok);
    btn.classList.toggle("failed", !ok);
    timer = setTimeout(() => {
      btn.textContent = label;
      btn.classList.remove("copied", "failed");
    }, 1600);
  });
  return btn;
}

// Copy and Copy-answer actions under a finished answer. The answer is copied as the Markdown it was written in.
function actionBar(markdown) {
  return el("div", { class: "msg-actions" }, copyButton("Copy answer", () => markdown));
}

// Wrap each code block in a container that carries its own Copy button.
function decorateCode(body) {
  for (const pre of body.querySelectorAll("pre")) {
    if (pre.parentElement && pre.parentElement.classList.contains("code-wrap")) continue;
    const wrap = el("div", { class: "code-wrap" });
    pre.replaceWith(wrap);
    wrap.append(pre, copyButton("Copy", () => pre.textContent));
  }
}

function sourcesBlock(sources, msgId) {
  if (!sources || !sources.length) return null;
  return el("details", { class: "sources", "data-msg": msgId },
    el("summary", { text: `Sources (${sources.length})` }),
    el("ol", {},
      sources.map((s) => el("li", { id: `${msgId}-src-${s.n}` },
        s.url
          ? el("div", { class: "src-label" }, `[${s.n}] `,
            el("a", { href: s.url, target: "_blank", rel: "noopener noreferrer", text: s.label }))
          : el("div", { class: "src-label", text: `[${s.n}] ${s.label}` }),
        el("div", { class: "src-snippet", text: s.snippet }),
      )),
    ),
  );
}

// Thumbs and optional correction under a completed answer. Feedback is stored per message.
function feedbackBar(msgId, fb) {
  const bar = el("div", { class: "feedback" });
  const draw = () => {
    bar.replaceChildren();
    bar.append(
      el("button", { class: `btn btn-small${fb && fb.rating === 1 ? " active" : ""}`, type: "button",
        text: "Helpful", onclick: () => save(msgId, 1, null, bar) }),
      el("button", { class: `btn btn-small${fb && fb.rating === -1 ? " active" : ""}`, type: "button",
        text: "Not helpful", onclick: () => correction(msgId, bar) }),
    );
    if (fb) {
      bar.append(el("button", { class: "btn btn-small btn-ghost", type: "button", text: "Clear",
        onclick: () => clear(msgId, bar) }));
      if (fb.correction) bar.append(el("span", { text: "Correction saved" }));
    }
  };
  draw();
  bar.redraw = (next) => { fb = next; draw(); };
  return bar;
}

async function save(msgId, rating, text, bar) {
  try {
    const out = await api(`/messages/${msgId}/feedback`, { method: "PUT", body: { rating, correction: text } });
    const fb = out.feedback;
    bar.redraw({ rating: fb.rating, correction: fb.correction });
    listeners.onFeedbackChanged();
    if (fb.correction) {
      const how = fb.kind === "style" ? "will be used to tune the adapter"
        : fb.kind === "knowledge" ? "added to retrieval"
        : "saved, but too short to train on (write at least five words that are not in the question)";
      toast(`Correction saved: ${how}`, { ms: 5000 });
    } else {
      toast("Thanks for the feedback");
    }
  } catch (err) {
    toast(errorMessage(err), { ms: 6000 });
  }
}

function correction(msgId, bar) {
  const box = el("textarea", { placeholder: "What should the answer say? Leave empty to only mark it not helpful." });
  bar.replaceChildren(
    box,
    el("button", { class: "btn btn-small btn-primary", type: "button", text: "Save",
      onclick: () => save(msgId, -1, box.value.trim() || null, bar) }),
    el("button", { class: "btn btn-small btn-ghost", type: "button", text: "Cancel",
      onclick: () => save(msgId, -1, null, bar) }),
  );
  box.focus();
}

async function clear(msgId, bar) {
  try {
    await api(`/messages/${msgId}/feedback`, { method: "DELETE" });
    bar.redraw(null);
    listeners.onFeedbackChanged();
  } catch (err) {
    toast(errorMessage(err));
  }
}

function userBubble(text) {
  return el("div", { class: "msg msg-user" },
    el("div", { class: "bubble", text }),
  );
}

function assistantShell(msgId) {
  const body = el("div", { class: "bubble" });
  const status = el("div", { class: "status-line" },
    el("span", { class: "dots", text: "Reading sources" }),
  );
  const node = el("div", { class: "msg msg-assistant", "data-id": msgId || "" }, body, status);
  return { node, body, status };
}

function setBubbleMarkdown(parts, text) {
  parts.body.innerHTML = renderMarkdown(text);
}

function appendSources(node, sources, msgId) {
  const existing = node.querySelector("details.sources");
  if (existing) existing.remove();
  const block = sourcesBlock(sources, msgId);
  if (block) node.append(block);
}

// Click on a citation: open the sources list and highlight the matching entry.
function onMessagesClick(event) {
  const link = event.target.closest("a");
  if (!link) return;
  const href = link.getAttribute("href") || "";
  if (href.startsWith("#src-")) {
    event.preventDefault();
    const n = href.slice(5);
    const msg = link.closest(".msg");
    const details = msg && msg.querySelector("details.sources");
    if (!details) return;
    details.open = true;
    const item = details.querySelector(`li[id$="-src-${n}"]`);
    if (item) {
      item.scrollIntoView({ block: "nearest", behavior: "smooth" });
      item.classList.add("flash");
      setTimeout(() => item.classList.remove("flash"), 1200);
    }
    return;
  }
  if (href.startsWith("http")) {
    link.setAttribute("target", "_blank");
    link.setAttribute("rel", "noopener noreferrer");
  }
}

// ---- chat history ----------------------------------------------------------

export async function refreshChatList() {
  const q = els.chatSearch.value.trim();
  const chats = await api(`/chats/search?q=${encodeURIComponent(q)}`);
  els.chatsEmpty.hidden = chats.length > 0 || !q;
  els.chats.replaceChildren(...chats.map((c) =>
    el("li", {
      class: `clickable${c.id === state.chatId ? " active" : ""}`,
      onclick: () => openChat(c.id).catch((e) => toast(errorMessage(e))),
    },
      el("div", { class: "row-title", text: c.title || "Untitled" }),
      el("div", { class: "row-meta", text: `${c.message_count} messages` }),
      el("div", { class: "row-actions", onclick: (e) => e.stopPropagation() },
        el("button", { class: "btn btn-small", type: "button", text: "Rename", onclick: () => renameChat(c) }),
        el("button", { class: "btn btn-small", type: "button", text: "Delete", onclick: () => deleteChat(c) }),
      ),
    )));
  return chats;
}

async function renameChat(chat) {
  const title = window.prompt("Chat name", chat.title || "");
  if (title === null || !title.trim()) return;
  try {
    await api(`/chats/${chat.id}`, { method: "PATCH", body: { title: title.trim() } });
    await refreshChatList();
  } catch (err) {
    toast(errorMessage(err), { ms: 6000 });
  }
}

async function deleteChat(chat) {
  if (!window.confirm(`Delete "${chat.title || "Untitled"}"? Its messages are removed. Feedback you gave in it is kept for training.`)) return;
  try {
    await api(`/chats/${chat.id}`, { method: "DELETE" });
    if (state.chatId === chat.id) newChat();
    await refreshChatList();
  } catch (err) {
    toast(errorMessage(err), { ms: 6000 });
  }
}

export async function openChat(chatId) {
  if (state.active) return;
  const chat = await api(`/chats/${chatId}`);
  state.chatId = chat.id;
  const box = inner();
  box.replaceChildren();
  for (const m of chat.messages) {
    if (m.role === "user") {
      box.append(userBubble(m.content));
    } else {
      const a = assistantShell(m.id);
      a.status.remove();
      setBubbleMarkdown(a, m.content);
      decorateCode(a.body);
      appendSources(a.node, m.sources, m.id);
      if (m.status === "complete") a.node.append(actionBar(m.content), feedbackBar(m.id, m.feedback));
      box.append(a.node);
    }
  }
  await refreshChatList();
  scrollToBottom();
}

export function newChat() {
  if (state.active) return;
  state.chatId = null;
  els.messages.replaceChildren(welcomeNode());
  refreshChatList().catch(() => {});
}

function welcomeNode() {
  return el("div", { class: "welcome" },
    el("h1", { text: "Ask your documents" }),
    el("p", { text: "Answers come from the sources you add and cite where they came from. Nothing leaves this "
      + "machine unless you allow a web search for a question." }),
  );
}

// One line under an answer saying what happened with the web for it.
function webNote(web) {
  if (!web) return null;
  const q = web.query ? ` for "${web.query}"` : "";
  const text = {
    ok: `Searched the web (DuckDuckGo)${q}: ${web.result_count} results. Only the result snippets were used.`,
    no_results: `Web search${q} returned no results.`,
    error: `Web search${q} failed.`,
    timeout: `Web search${q} timed out.`,
    denied: "Web search denied. Answered from your sources only.",
    off: "Web search off for this message.",
    disabled: "Web search is set to Never. Answered from your sources only.",
    ask_location: "Nothing was sent to the web.",
  }[web.status];
  return text ? el("div", { class: "web-note", text }) : null;
}

// Per-message web choice: "" = auto, "on" = search (still asks), "off" = never. Resets after each send.
function takeWebOptions() {
  const mode = els.webMode.value;
  els.webMode.value = "";
  if (mode === "on") return { web: true };
  if (mode === "off") return { web: false };
  return {};
}

// ---- sending and streaming -------------------------------------------------

let frame = 0;
function scheduleRender(a) {
  if (frame) return;
  frame = requestAnimationFrame(() => {
    frame = 0;
    setBubbleMarkdown(a.parts, a.buf);
    scrollToBottom();
  });
}

async function send(text) {
  if (state.active || !state.ready) return;
  clearWelcome();
  const box = inner();
  box.append(userBubble(text));
  const parts = assistantShell(null);
  box.append(parts.node);
  scrollToBottom();

  const controller = new AbortController();
  const active = { controller, assistantId: null, buf: "", parts, sources: [], failed: false, web: null };
  state.active = active;
  updateComposer();
  const options = takeWebOptions();
  const dots = parts.status.querySelector(".dots");

  try {
    // A web_permission event means nothing was saved: ask, then send the same message again with the decision.
    let decision = null;
    for (let attempt = 0; attempt < 2; attempt += 1) {
      let asked = null;
      const body = { chat_id: state.chatId, message: text,
        options: decision ? { ...options, web_decision: decision } : options };
      for await (const ev of streamChat(body, controller.signal)) {
        if (ev.event === "web_permission") {
          asked = ev.data;
        } else if (ev.event === "meta") {
          state.chatId = ev.data.chat_id;
          active.assistantId = ev.data.assistant_message_id;
          active.sources = ev.data.sources || [];
          active.web = ev.data.web || null;
          parts.node.dataset.id = active.assistantId;
          dots.textContent = "Writing";
        } else if (ev.event === "token") {
          active.buf += ev.data.t;
          parts.status.hidden = true;
          scheduleRender(active);
        } else if (ev.event === "done") {
          const finish = ev.data.finish_reason || "";
          active.fixed = finish === "ask_location" || finish.startsWith("web_");
        } else if (ev.event === "error") {
          fail(active, ev.data.message || "Generation failed.");
        }
      }
      if (!asked) break;
      if (decision) { fail(active, "The server asked for web permission again."); break; }
      dots.textContent = "Waiting for your choice";
      decision = await askWebPermission(asked);
      dots.textContent = decision === "deny" ? "Reading sources" : "Searching the web";
    }
  } catch (err) {
    fail(active, errorMessage(err));
  } finally {
    if (frame) { cancelAnimationFrame(frame); frame = 0; }
    if (!active.failed) {
      setBubbleMarkdown(parts, active.buf);
      decorateCode(parts.body);
    }
    parts.status.remove();
    if (!active.failed && active.buf === "") {
      parts.body.append(el("div", { class: "status-line", text: "No answer." }));
    }
    appendSources(parts.node, active.sources, active.assistantId);
    const note = webNote(active.web);
    if (note) parts.node.append(note);
    if (!active.failed && active.assistantId && active.buf !== "") {
      parts.node.append(actionBar(active.buf));
      // Fixed replies (asking for a city, failed web search) are not model answers: no feedback.
      if (!active.fixed) parts.node.append(feedbackBar(active.assistantId, null));
    }
    state.active = null;
    updateComposer();
    scrollToBottom();
    listeners.onChatsChanged();
    refreshChatList().catch(() => {});
  }
}

function fail(active, message) {
  active.failed = true;
  active.parts.status.hidden = true;
  active.parts.body.replaceChildren(el("div", { class: "error-text", text: message }));
}

async function stop() {
  const active = state.active;
  if (!active || !active.assistantId) return;
  // Ask the server to stop. The stream then ends with a `done` event (finish_reason cancelled).
  try {
    await api(`/chat/${active.assistantId}/cancel`, { method: "POST" });
  } catch (err) {
    toast(errorMessage(err));
  }
}

export function initChat() {
  els.messages.addEventListener("click", onMessagesClick);
  els.form.addEventListener("submit", (event) => {
    event.preventDefault();
    const text = els.input.value.trim();
    if (!text) return;
    els.input.value = "";
    autosize();
    send(text);
  });
  els.input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      els.form.requestSubmit();
    }
  });
  els.input.addEventListener("input", autosize);
  els.stop.addEventListener("click", stop);
  els.newChat.addEventListener("click", newChat);
  let searchTimer = 0;
  els.chatSearch.addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => refreshChatList().catch(() => {}), 200);
  });
  updateComposer();
  refreshChatList().catch(() => {});
}

function autosize() {
  els.input.style.height = "auto";
  els.input.style.height = `${Math.min(els.input.scrollHeight, 200)}px`;
}
