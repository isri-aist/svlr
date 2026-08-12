import sys
import threading

import pytest

from controller.action_transport import ActionSendGate
from controller.web_controller import WebRobotController
from main import (
    RMBENCH_DEFAULT_BATCH_TIMEOUT_SECONDS,
    RMBENCH_DEFAULT_MAX_CYCLES,
    SVLR,
    parser_args,
)
from src.world_memory import WorldMemory


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class _EmptyResponse(_Response):
    def json(self):
        raise ValueError("empty response")


class _Memory:
    def __init__(self):
        self.arrangement = {}
        self.completed_batch_history = []
        self.rejected_plans = []
        self.visible_objects = None

    def to_prompt_json(self, _objects):
        return {
            "current_arrangement": dict(self.arrangement),
            "rejected_plans": list(self.rejected_plans),
            "visible_objects": list(
                self.arrangement
                if self.visible_objects is None
                else self.visible_objects
            ),
        }

    trial_arrangement_after = staticmethod(WorldMemory.trial_arrangement_after)

    def record_latest_batch_outcome(
        self,
        outcome,
        *,
        cycle=None,
        observed_arrangement=None,
    ):
        if not self.completed_batch_history:
            return False
        latest = self.completed_batch_history[-1]
        latest["external_outcome"] = outcome
        latest["cycle"] = cycle
        if observed_arrangement is not None:
            latest["observed_arrangement_after"] = dict(observed_arrangement)
        return True


class _Controller:
    def __init__(self):
        self.action_count = 0
        self.world_memory = _Memory()

    def action_counter(self):
        return self.action_count, 0

    def get_readable_actions(self):
        return "actions"


class _RobotController:
    robot_is_idle = True
    perception_pipeline_has_run = True
    language_pipeline_has_run = False


class _CameraController:
    def __init__(self):
        self.stop_calls = 0

    def get_episode_status(self):
        return {"episode_id": 7, "done": False, "success": False}

    def request_episode_stop(self):
        self.stop_calls += 1
        return {"ok": True}


def _svlr(max_cycles=3, batch_timeout_seconds=1.0):
    instance = SVLR.__new__(SVLR)
    instance.session_episode_id = 1
    instance.rmbench_max_cycles = max_cycles
    instance.rmbench_batch_timeout_seconds = batch_timeout_seconds
    instance._rmbench_loop_lock = threading.Lock()
    instance._rmbench_batch_event = threading.Event()
    instance._rmbench_reasoning_cycles = 0
    instance._rmbench_rejected_outputs = []
    instance._depth_history = []
    instance.objects_found = []
    instance.llm_output = ""
    instance.controller = _Controller()
    instance.robot_controller = _RobotController()
    instance.camera_controller = _CameraController()
    return instance


def test_active_batch_reobserves_and_replans_with_completed_history():
    instance = _svlr()
    prompts = []
    outcomes = iter(["batch_completed", "episode_ended"])

    def plan(prompt):
        prompts.append(prompt)
        instance.controller.action_count = 1
        instance.llm_output = f"plan-{len(prompts)}"
        return instance.llm_output, "actions"

    def perceive():
        instance.controller.world_memory.arrangement = {
            "blue cube": "red cube initial position"
        }
        return True

    instance._process_llm_once = plan
    instance._process_vlm_core = perceive
    def wait_for_batch(*_):
        outcome = next(outcomes)
        if outcome == "batch_completed":
            instance.controller.world_memory.completed_batch_history.append(
                {
                    "actions": [{"action": "press", "target": "button"}],
                    "arrangement_after": {
                        "blue cube": "red cube initial position"
                    },
                    "external_outcome": "pending",
                }
            )
        return outcome

    instance._wait_for_rmbench_batch = wait_for_batch

    result = instance._process_rmbench_episode("rank the cubes")

    assert result == ("plan-2", "actions")
    assert len(prompts) == 2
    assert "active_after_previous_cycle" in prompts[1]
    assert "blue cube" in prompts[1]
    assert instance.controller.world_memory.completed_batch_history[-1][
        "external_outcome"
    ] == "episode_active"
    assert instance.camera_controller.stop_calls == 0


def test_success_during_first_batch_does_not_start_a_second_cycle():
    instance = _svlr()
    calls = []

    def plan(prompt):
        calls.append(prompt)
        instance.controller.action_count = 1
        instance.llm_output = "plan"
        return "plan", "actions"

    instance._process_llm_once = plan
    instance._wait_for_rmbench_batch = lambda *_: "episode_ended"
    instance._process_vlm_core = lambda: (_ for _ in ()).throw(
        AssertionError("VLM must not run after success")
    )

    instance._process_rmbench_episode("press the button")

    assert len(calls) == 1
    assert calls[0].startswith("press the button\n\nIterative execution facts:")
    assert instance.camera_controller.stop_calls == 0


def test_single_cycle_mode_keeps_the_original_single_pass_path():
    instance = _svlr(max_cycles=1)
    instance.rmbench_closed_loop = False
    calls = []

    def run_once(prompt):
        calls.append(prompt)
        return "plan", "actions"

    instance._process_llm_once = run_once
    instance._process_rmbench_episode = lambda _prompt: (_ for _ in ()).throw(
        AssertionError("closed-loop orchestration must stay disabled")
    )

    assert instance.process_llm_command("press the button") == ("plan", "actions")
    assert calls == ["press the button"]


def test_no_executable_plan_retries_configured_cycles_then_stops():
    instance = _svlr(max_cycles=3)
    calls = []

    def reject(prompt):
        calls.append(prompt)
        instance.controller.action_count = 0
        instance.llm_output = f"invalid-{len(calls)}"
        return instance.llm_output, ""

    instance._process_llm_once = reject

    instance._process_rmbench_episode("do the task")

    assert len(calls) == 3
    assert "invalid-1" in calls[1]
    assert instance.camera_controller.stop_calls == 1


def test_cycle_prompt_keeps_task_semantics_with_the_llm():
    instance = _svlr(max_cycles=12)

    prompt = instance._rmbench_cycle_prompt("try the task", 1)

    assert '"external_episode": "active_before_first_cycle"' in prompt
    assert "There is no required confirmation action" in prompt
    assert "whether, when, or how often to use press" in prompt
    assert "not ended after that batch" in prompt
    assert "failed_arrangements" not in prompt
    assert "never retry an arrangement" not in prompt.lower()


def test_world_memory_serializes_bounded_batch_outcomes():
    memory = WorldMemory()
    for cycle in range(1, 14):
        memory.record_completed_batch(
            [{"action": "press", "target": f"button_{cycle}"}]
        )
        memory.record_latest_batch_outcome("episode_active", cycle=cycle)

    batches = memory.to_prompt_json()["completed_batch_history"]

    assert len(batches) == 12
    assert batches[0]["cycle"] == 2
    assert batches[-1]["cycle"] == 13


def test_rmbench_cycles_have_no_fixed_upper_bound(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["main.py", "--rmbench-max-cycles", "13"],
    )
    assert parser_args().rmbench_max_cycles == 13


def test_reset_generation_stops_waiting_for_an_old_episode():
    instance = _svlr()
    instance.session_episode_id = 2

    assert instance._wait_for_rmbench_batch(1, 7) == "episode_replaced"


def test_reset_that_wakes_batch_wait_cannot_complete_the_old_episode():
    instance = _svlr()

    def reset_episode():
        instance.session_episode_id = 2
        instance._rmbench_batch_event.set()

    timer = threading.Timer(0.01, reset_episode)
    timer.start()
    try:
        outcome = instance._wait_for_rmbench_batch(1, 7)
    finally:
        timer.join(timeout=1.0)

    assert outcome == "episode_replaced"


def test_remote_episode_change_on_batch_wakeup_is_not_a_completion():
    instance = _svlr()
    statuses = iter(
        [
            {"episode_id": 7, "done": False, "success": False},
            {"episode_id": 8, "done": False, "success": False},
        ]
    )
    instance.camera_controller.get_episode_status = lambda: next(statuses)
    instance._rmbench_batch_event.set()

    assert instance._wait_for_rmbench_batch(1, 7) == "episode_replaced"


def test_batch_wait_timeout_stops_a_stalled_episode():
    instance = _svlr(batch_timeout_seconds=0.01)

    assert instance._wait_for_rmbench_batch(1, 7) == "batch_timeout"


def test_rmbench_cycle_cli_is_configurable(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--rmbench-max-cycles",
            "4",
            "--rmbench-batch-timeout-seconds",
            "2.5",
        ],
    )

    args = parser_args()

    assert args.rmbench_max_cycles == 4
    assert args.rmbench_batch_timeout_seconds == 2.5


def test_rmbench_cycle_environment_and_safe_defaults(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main.py"])
    monkeypatch.setenv("SVLR_RMBENCH_MAX_CYCLES", "5")
    monkeypatch.setenv("SVLR_RMBENCH_BATCH_TIMEOUT_SECONDS", "7.5")

    args = parser_args()

    assert args.rmbench_max_cycles == 5
    assert args.rmbench_batch_timeout_seconds == 7.5
    assert RMBENCH_DEFAULT_MAX_CYCLES == 12
    assert RMBENCH_DEFAULT_BATCH_TIMEOUT_SECONDS == 300.0


def test_rmbench_cycles_must_be_positive(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["main.py", "--rmbench-max-cycles", "0"],
    )

    with pytest.raises(SystemExit):
        parser_args()


@pytest.mark.parametrize("invalid_timeout", ["0", "nan", "inf", "-1"])
def test_rmbench_batch_timeout_must_be_positive_and_finite(
    monkeypatch,
    invalid_timeout,
):
    monkeypatch.setattr(
        sys,
        "argv",
        ["main.py", "--rmbench-batch-timeout-seconds", invalid_timeout],
    )

    with pytest.raises(SystemExit):
        parser_args()


def test_web_actions_are_bound_to_the_observed_remote_episode(monkeypatch):
    controller = WebRobotController.__new__(WebRobotController)
    controller.base_url = "http://127.0.0.1:65500"
    controller._action_send_gate = ActionSendGate()
    controller._remote_episode_id = None
    posted = []

    monkeypatch.setattr(
        "controller.web_controller.requests.get",
        lambda *_args, **_kwargs: _Response(
            {"episode_id": 9, "done": False, "success": False}
        ),
    )

    def post(_url, json, timeout):
        posted.append((json, timeout))
        return _Response({"ok": True})

    monkeypatch.setattr("controller.web_controller.requests.post", post)
    original_action = {"gripper": 1.0}

    controller.get_episode_status()
    result = controller.send_actions(original_action)

    assert result == {"ok": True, "duplicate_skipped": False}
    assert posted == [({"gripper": 1.0, "episode_id": 9}, 1.0)]
    assert original_action == {"gripper": 1.0}


def test_web_actions_accept_legacy_empty_success_response(monkeypatch):
    controller = WebRobotController.__new__(WebRobotController)
    controller.base_url = "http://127.0.0.1:65500"
    controller._action_send_gate = ActionSendGate()
    controller._remote_episode_id = None

    monkeypatch.setattr(
        "controller.web_controller.requests.post",
        lambda *_args, **_kwargs: _EmptyResponse(None),
    )

    assert controller.send_actions({"gripper": 1.0}) == {
        "ok": True,
        "duplicate_skipped": False,
    }
