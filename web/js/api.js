// HTTP and SSE client. Every /api request carries the per-launch token.
const TOKEN_KEY = "localrag.token";

// The launcher opens http://127.0.0.1:PORT/#t=TOKEN. Keep the token in sessionStorage
// and remove it from the address bar so it is not left in history.
export function initToken() {
  const m = location.hash.match(/(?:^#|&)t=([^&]+)/);
  if (m) {
    sessionStorage.setItem(TOKEN_KEY, decodeURIComponent(m[1]));
    history.replaceState(null, "", location.pathname + location.search);
  }
}

function token() {
  return sessionStorage.getItem(TOKEN_KEY) || "";
}

export class ApiError extends Error {
  constructor(status, code, message, details = null) {
    super(message);
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

async function toApiError(res) {
  let code = "HTTP";
  let message = res.statusText || `HTTP ${res.status}`;
  let details = null;
  try {
    const body = await res.json();
    if (body && body.error) {
      code = body.error.code || code;
      message = body.error.message || message;
      details = body.error.details || null;
    }
  } catch (_) {
    // non-JSON error body; keep defaults
  }
  return new ApiError(res.status, code, message, details);
}

function headers(hasBody) {
  const h = { "X-LocalRAG-Token": token() };
  if (hasBody) h["Content-Type"] = "application/json";
  return h;
}

export async function api(path, { method = "GET", body, signal } = {}) {
  const res = await fetch(`/api${path}`, {
    method,
    headers: headers(body !== undefined),
    body: body !== undefined ? JSON.stringify(body) : undefined,
    signal,
  });
  if (!res.ok) throw await toApiError(res);
  if (res.status === 204) return null;
  return res.json();
}

function parseBlock(block) {
  let event = "message";
  const data = [];
  for (const line of block.split("\n")) {
    if (line.startsWith("event:")) event = line.slice(6).trim();
    else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
  }
  if (!data.length) return null;
  return { event, data: JSON.parse(data.join("\n")) };
}

// Shared SSE reader. EventSource cannot POST (and cannot send the token header), so the stream is parsed by hand.
// sse-starlette uses CRLF line endings; normalise the whole buffer on every chunk so a split CRLF is safe.
// Yields {event, data} for each block.
export async function* streamSSE(url, { method = "POST", body, signal, headers: extra = {} } = {}) {
  const h = { ...headers(body !== undefined), ...extra };
  const res = await fetch(url, {
    method,
    headers: h,
    body: body !== undefined ? JSON.stringify(body) : undefined,
    signal,
  });
  if (!res.ok) throw await toApiError(res);

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf = (buf + decoder.decode(value, { stream: true })).replace(/\r\n/g, "\n");
    let idx;
    while ((idx = buf.indexOf("\n\n")) !== -1) {
      const block = buf.slice(0, idx);
      buf = buf.slice(idx + 2);
      const ev = parseBlock(block);
      if (ev) yield ev;
    }
  }
  buf = (buf + decoder.decode()).replace(/\r\n/g, "\n");
  if (buf.trim()) {
    const ev = parseBlock(buf);
    if (ev) yield ev;
  }
}

// POST /api/chat returns text/event-stream.
export async function* streamChat(body, signal) {
  yield* streamSSE("/api/chat", { method: "POST", body, signal });
}

// Follow one agent run from event `after` (exclusive). Yields the event objects themselves
// (each carries `type`, and `seq` when persisted) until the server sends `stopped` and closes.
export async function* streamAgentEvents(runId, after, signal) {
  const n = Math.max(0, Number(after) || 0);
  const url = `/api/agent/runs/${runId}/events?after=${n}&follow=1`;
  for await (const { data } of streamSSE(url, { method: "GET", signal })) {
    yield data;
  }
}
