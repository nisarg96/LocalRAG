# Web lookup

## Web lookup

The app is local-first. A web search happens only for a question that needs live information, and only after
you allow it for that question.

**When it triggers.** A fixed keyword check (`localrag/web/intent.py`) looks at the message text only. It triggers
on: weather, forecast, temperature, rain, news, latest, today, current, price, stock, exchange rate, score,
who won, breaking. It never triggers when the message refers to your own material ("my files", "my documents",
"the sources", "the document", "according to", "the attached", "this PDF", and similar). The check is
conservative and will miss some live questions and flag some local ones. There is no per-message switch: when a
question needs live information, the permission dialog asks you at that point.

**Permission.** Before any request is sent, the app shows a dialog with the exact search text that will be sent,
and the reason it asked. The choices:

![Permission dialog showing the exact search text](screenshots/web-dialog.png)

| Choice | Effect |
|---|---|
| Once | Search for this message only. |
| This session | Search without asking until the server restarts (kept in memory only). |
| Always | Sets the web policy to *Always allow* (stored in `data/app.db`). Revocable. |
| Deny | No search. The answer uses your sources only. |

The **Web access** panel in the right-hand column sets the policy: *Ask* (default), *Always allow*, or *Never*. Under
*Never* no web request is made at all, even for a question that would otherwise ask. **Revoke permission**
sets *Always allow* back to *Ask* and ends a session permission. Changing the policy also ends a session
permission.

**What is sent.** One HTTPS GET to `https://html.duckduckgo.com/html/` with a single parameter, `q`, holding the
search text (at most 200 characters, cut from your message). Nothing else: no document content, no source
snippets, no chat history, no location, no cookies. The server builds the search text itself from your message;
it does not accept one from the browser. DuckDuckGo sees your IP address, as with any web request, so it can
estimate your rough location from it.

**Weather.** Weather uses the same search. If a weather question names no place, the app does not guess and
does not search. It replies in the chat asking which city (without calling the model). Your next message is
taken as the city if it is short and is not itself a question, and the search text becomes
`<city> weather <time>` (for example `Lyon weather tomorrow`). Your location is never detected or stored.

**How answers use results.** Up to 5 results are parsed from the result page. Their titles, links and snippets
are added to the prompt as numbered sources labelled `web: <title> (<url>)`, ahead of your local sources, and
the model is told to cite them. Only the search-result snippets are used; the result pages are never opened.
If the search fails, times out, or finds no results, the reply says so and the model is not asked to answer.

**Audit log.** Every search request is recorded in the local `web_requests` table before it is sent: time, chat,
search text, how it was allowed (once, session, always), result count and status. The **Web access** panel shows
the last 100; the same list is at `GET /api/web/log`. The log stays on this machine. Deleting a chat keeps its
log entries.

**API.** `GET /api/web/settings`, `PUT /api/web/settings` with `{"policy": "ask" | "always" | "never"}`,
`DELETE /api/web/permission` (revoke), `GET /api/web/log`. All require the per-launch token.
`POST /api/chat` accepts `options.web` (`true`, `false`, or absent for auto) and `options.web_decision`
(`once`, `session`, `always`, `deny`). When permission is needed, it returns a single `web_permission`
event `{query, reason}` and saves nothing.
