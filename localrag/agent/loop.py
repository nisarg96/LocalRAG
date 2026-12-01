"""The agent loop: ask the model for one action, run it, feed the result back, repeat until a final answer.

Events (dicts with a "type" key) are yielded as they happen so the UI can stream the run:
    step, tool_call, tool_result, repair, final, stopped, error
"""
from __future__ import annotations

import asyncio
import enum
import json
from collections.abc import AsyncIterator
from typing import Any

from localrag.agent.backend import Backend, BackendError
from localrag.agent.protocol import Final, ProtocolError, ToolCall, parse_reply
from localrag.agent.sandbox import Workspace
from localrag.agent.tools import TOOLS, ToolError, run_tool

MAX_PROTOCOL_FAILURES = 2      # consecutive malformed replies before the run stops
PREVIEW_CHARS = 400            # tool output shown in the event stream (the model gets the full output)
MAX_CONTEXT_CHARS = 20_000     # total tool output kept in the prompt; stops the run before the window overflows


class Mode(str, enum.Enum):
    PLAN = "plan"        # read-only: investigate, then return a written plan
    MANUAL = "manual"    # every edit and command waits for approval (next phase)
    AUTO = "auto"        # edits and allowlisted commands run without a prompt (next phase)


AVAILABLE_MODES = {Mode.PLAN}


def unavailable_message(mode: Mode) -> str:
    return f"the '{mode.value}' mode is not available yet; plan mode is the only mode for now"


def _tool_help() -> str:
    lines = []
    for tool in TOOLS.values():
        schema = json.dumps(tool.args.model_json_schema()["properties"], separators=(",", ":"))
        lines.append(f"- {tool.name}: {tool.description}\n  args: {schema}")
    return "\n".join(lines)


def system_prompt(mode: Mode) -> str:
    return f"""You are a careful coding assistant working inside one project folder. Mode: {mode.value}.

You can read the project with these tools:
{_tool_help()}

Reply format. Every reply is exactly ONE JSON object and nothing else:
- To use a tool: {{"tool": "<name>", "args": {{...}}}}
- To finish: {{"final": "<your answer>"}}

Rules:
- Look before you conclude. Use the tools to find the real files and code; do not guess file names.
- Use the smallest reads that answer the question. Prefer grep to find things, then read_file for the lines.
- Never ask for secret files or files outside the project.
- In plan mode you cannot change files or run commands. Your final answer is a plan with these headings:
  Goal, Steps (numbered; each names the file to change), Files, Commands to run later, Risks, Open questions.
- If a tool returns an error, adjust the call or try another way. Do not repeat the same failing call.
"""


async def run(task: str, backend: Backend, workspace: Workspace, *, mode: Mode = Mode.PLAN,
              max_steps: int = 10, max_tokens: int = 900, temperature: float = 0.1,
              cancel: asyncio.Event | None = None) -> AsyncIterator[dict[str, Any]]:
    if mode not in AVAILABLE_MODES:
        yield {"type": "error", "code": "MODE_NOT_AVAILABLE", "message": unavailable_message(mode)}
        return

    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt(mode)},
        {"role": "user", "content": task},
    ]
    failures = 0
    context_used = 0
    for step in range(1, max_steps + 1):
        if cancel is not None and cancel.is_set():
            yield {"type": "stopped", "reason": "cancelled"}
            return
        yield {"type": "step", "step": step, "max_steps": max_steps}
        try:
            reply = await backend.complete(messages, max_tokens=max_tokens, temperature=temperature)
        except BackendError as exc:
            yield {"type": "error", "code": exc.code, "message": exc.message}
            return
        messages.append({"role": "assistant", "content": reply})

        try:
            action = parse_reply(reply)
        except ProtocolError as exc:
            failures += 1
            if failures > MAX_PROTOCOL_FAILURES:
                yield {"type": "error", "code": "PROTOCOL_FAILED",
                       "message": f"the model did not return a valid action: {exc}"}
                return
            yield {"type": "repair", "message": str(exc)}
            messages.append({"role": "user", "content": f"Your reply was not valid: {exc}. "
                                                        "Reply with exactly one JSON object as described."})
            continue
        failures = 0

        if isinstance(action, Final):
            yield {"type": "final", "text": action.text}
            return

        assert isinstance(action, ToolCall)
        yield {"type": "tool_call", "tool": action.tool, "args": action.args}
        try:
            output = await asyncio.to_thread(run_tool, action.tool, action.args, workspace)
            ok = True
        except ToolError as exc:
            output = f"ERROR: {exc}"
            ok = False
        yield {"type": "tool_result", "tool": action.tool, "ok": ok, "preview": output[:PREVIEW_CHARS]}
        messages.append({"role": "user", "content": f"Result of {action.tool}:\n{output}"})
        context_used += len(output)
        if context_used > MAX_CONTEXT_CHARS:
            yield {"type": "stopped", "reason": "context_budget"}
            return

    yield {"type": "stopped", "reason": "max_steps"}
