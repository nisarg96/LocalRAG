# Usage

## The window

- **Left:** chat history. Use **Search chats…** to find a chat by its title or any message text. **New chat** starts
  a fresh one. **Rename** and **Delete** are under each chat.
- **Middle:** the conversation. The composer has the model selector above the message box, with the model status
  beside it. Answers show **Copy answer**, **Helpful** / **Not helpful**, and the numbered sources.
- **Right:** **Sources**, **Training**, **Token usage** and **Web access**. Click a heading to collapse it. The
  window remembers which sections were open.

On a narrow window the right-hand panels move below the conversation.

![The right-hand panels: sources, training, token usage](screenshots/right-panel.png)

## Adding sources

Use **Choose folder…** or **Choose file…** in the **Sources** panel on the right, or paste a path and press **Add**.

- Hidden files and dependency folders (`node_modules`, `.git`, `.venv`, `build`, and similar) are skipped.
- `.gitignore` in the source root is respected.
- Zip and tar archives are indexed member by member. Archives inside archives are expanded one level.
- Each source can be **Reindexed** or **Removed**. Removing a source never deletes files on disk.
- Changes to files are picked up on reindex. Unchanged files are skipped.
- Indexing runs in the background so the Mac stays responsive. It uses a lower-priority thread, works at most half
  the time (`ingest.index_duty` in `config.yaml`; 1.0 = full speed), and waits while a chat answer is being
  generated. **Pause**, **Resume** and **Cancel** appear under the Sources list, and a thin bar across the top of
  the window shows the progress. A cancelled or interrupted run resumes where it stopped, because files already
  indexed are skipped.

![Indexing with the progress bar across the top and Cancel under Sources](screenshots/indexing.png)

## Token usage

Every model call is recorded with the model's own counts. Nothing is estimated for real calls.

- **Chat answers:** prompt tokens, answer tokens, latency, generation speed, peak memory, and status.
- **Training:** tokens trained on, per run, with duration and speed.
- **Quality probe and self-anchors:** prompt and generated tokens of the generations used in training.

The **Token usage** panel shows 24 h, 7-day or 30-day totals, the split by source, a per-day chart, chat
efficiency (average prompt size against the context window), the heaviest chats, and recent training runs.
The same data is available as JSON at `GET /api/usage?days=N`.
