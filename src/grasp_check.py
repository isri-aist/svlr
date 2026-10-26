"""Decide from the gripper state whether an object is actually held.

The state comes from the robot bridge (``GET /gripper``) and mirrors the
Robotiq registers: ``position`` (0 open .. ``closed_position`` fully closed) and
``object_status`` (the OBJ register).  The object status is the criterion, not
the width: a thin object leaves the fingers almost closed but stopped on it.
"""

from __future__ import annotations

import time
from typing import Callable, Optional

GripperState = dict

# Robotiq OBJ register.
OBJ_MOVING = 0
OBJ_STOPPED_OUTER_OBJECT = 1
OBJ_STOPPED_INNER_OBJECT = 2
OBJ_AT_DESTINATION = 3  # reached the requested position: nothing in between

HOLDING = "holding"
EMPTY = "empty"
MOVING = "moving"
UNKNOWN = "unknown"


def evaluate_grasp(state: Optional[GripperState]) -> str:
    """Classify a gripper state read after a close command."""
    if not isinstance(state, dict):
        return UNKNOWN
    try:
        object_status = int(state["object_status"])
    except (KeyError, TypeError, ValueError):
        return UNKNOWN
    if object_status in (OBJ_STOPPED_OUTER_OBJECT, OBJ_STOPPED_INNER_OBJECT):
        return HOLDING
    if object_status == OBJ_AT_DESTINATION:
        return EMPTY
    if object_status == OBJ_MOVING:
        return MOVING
    return UNKNOWN


def read_grasp(
    get_state: Optional[Callable[[], Optional[GripperState]]],
    *,
    attempts: int = 10,
    delay_s: float = 0.2,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[str, Optional[GripperState]]:
    """Read the gripper until it stops moving.

    Returns ``(UNKNOWN, None)`` when there is no provider or it returns nothing,
    so callers can skip the check for robots without a readable gripper.
    """
    if get_state is None:
        return UNKNOWN, None

    state = None
    for attempt in range(max(1, attempts)):
        state = get_state()
        verdict = evaluate_grasp(state)
        if verdict != MOVING:
            return verdict, state
        if attempt + 1 < attempts:
            sleep(delay_s)
    return MOVING, state


def width_text(state: Optional[GripperState]) -> str:
    """Human-readable gripper position for log messages."""
    if not isinstance(state, dict) or state.get("position") is None:
        return "unknown position"
    closed = state.get("closed_position")
    if closed is None:
        return f"position {state['position']}"
    return f"position {state['position']}/{closed}"
