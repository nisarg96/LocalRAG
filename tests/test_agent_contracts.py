from __future__ import annotations

import pytest

from localrag.agent import contracts
from localrag.agent.contracts import (
    ERROR_STATUS,
    LIVE_STATUSES,
    STOP_CHECK_ORDER,
    STOP_STATUS,
    TERMINAL_STATUSES,
    RunStatus,
    StopReason,
    make_event,
)


def test_make_event_adds_type_and_keeps_fields():
    assert make_event("final", text="x", extra=1) == {"type": "final", "text": "x", "extra": 1}


def test_make_event_rejects_unknown_type():
    with pytest.raises(ValueError):
        make_event("no_such_event", text="x")


def test_make_event_rejects_missing_required_field():
    with pytest.raises(ValueError, match="status"):
        make_event("stopped", reason="completed")


def test_every_stop_reason_maps_to_a_status():
    assert set(STOP_STATUS) == set(StopReason)
    assert all(isinstance(v, RunStatus) for v in STOP_STATUS.values())


def test_stop_check_order_is_deterministic():
    assert STOP_CHECK_ORDER[0] is StopReason.CANCELLED
    assert len(set(STOP_CHECK_ORDER)) == len(STOP_CHECK_ORDER)
    assert set(STOP_CHECK_ORDER) <= set(StopReason)


def test_error_status_covers_route_codes():
    expected = {
        "RUN_NOT_FOUND": 404, "ACTION_NOT_FOUND": 404, "NO_CHECKPOINT": 404, "SKILL_NOT_FOUND": 404,
        "ACTION_RESOLVED": 409, "RUN_FINISHED": 409, "UNDO_ROOT_MISMATCH": 409, "RUN_LIVE": 409,
        "RUN_NOT_RESUMABLE": 409, "AGENT_BUSY": 409, "UNDO_CONFLICT": 409, "ALREADY_UNDONE": 409,
        "MODEL_BORROWED": 409, "BAD_HUNKS": 400, "BAD_MODE": 400, "WORKSPACE_INVALID": 400,
        "BACKEND_NOT_LOCAL": 400, "BACKEND_CONFIG": 400, "AGENT_PAUSED_TRAINING": 423,
        "MODEL_NOT_READY": 503, "COMMAND_SANDBOX_UNAVAILABLE": 503,
    }
    assert ERROR_STATUS == expected


def test_terminal_and_live_statuses_disjoint():
    assert TERMINAL_STATUSES.isdisjoint(LIVE_STATUSES)
    assert RunStatus.INTERRUPTED not in TERMINAL_STATUSES
    assert RunStatus.INTERRUPTED not in LIVE_STATUSES
    assert contracts.EPHEMERAL_EVENTS == frozenset({"model_delta"})
