"""Small helpers for robust REST action transport.

The WebRobotController can be called repeatedly while SVLR waits for the
robot server to report that an action has ended. These helpers normalize action
payloads and provide a small duplicate-send gate so identical REST commands are
not posted repeatedly to the Panda server.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


def normalize_action_payload(action: Any) -> dict[str, Any] | None:
    """Return the REST payload dictionary expected by /send_action.

    Existing SVLR call sites may pass a single dict, a list containing the dict,
    or a JSON string. This keeps WebRobotController behavior compatible while
    making duplicate detection independent from the input representation.
    """
    if action is None:
        return None

    payload = action
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            print(f"Warning: Failed to parse action string as JSON: {action}")
            return None

    if isinstance(payload, list):
        if not payload:
            return None
        payload = payload[0]

    if not isinstance(payload, dict):
        print(f"Warning: Unexpected action type: {type(action)}")
        return None

    return payload


def payload_key(payload: dict[str, Any]) -> str:
    """Return a stable comparable key for a REST action payload."""
    try:
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    except Exception:
        return repr(payload)


@dataclass
class ActionSendGate:
    """Block consecutive duplicate REST action payloads until cleared."""

    last_payload_key: str | None = None

    def is_duplicate(self, payload: dict[str, Any]) -> bool:
        return self.last_payload_key == payload_key(payload)

    def mark_sent(self, payload: dict[str, Any]) -> None:
        self.last_payload_key = payload_key(payload)

    def clear(self) -> None:
        self.last_payload_key = None
