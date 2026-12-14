"""Cancel Remaining Actions: the move in flight finishes, the rest is dropped.

The real ``Controller.control`` loop runs in a thread against a fake robot whose
acknowledgements the test releases one by one, so what is checked is what the
robot would actually receive.
"""

import threading
import time
import types

import pytest

from controller.controller import Controller


class _Actions:
    """Queue of low-level commands with the counters the loop reads."""

    def __init__(self, commands):
        self.commands = list(commands)
        self.current_action_step = 0
        self.action_step = len(self.commands)
        self.all_actions_finished = False

    def current_action(self):
        if self.all_actions_finished or self.current_action_step >= len(self.commands):
            return None
        return self.commands[self.current_action_step]

    def action_step_success(self):
        self.current_action_step += 1
        if self.current_action_step >= self.action_step:
            self.reset_actions()
            return True
        return False

    def reset_actions(self):
        self.commands = []
        self.current_action_step = 0
        self.action_step = 0
        self.all_actions_finished = True


class _ControlLoop:
    def __init__(self, commands):
        robot_actions = _Actions(commands)
        self.notifications = []
        self.committed = 0
        self.action = types.SimpleNamespace(
            robot_action_class=robot_actions,
            pending_memory_updates=["batch effect"],
            world_memory=types.SimpleNamespace(held_object=None),
            notify=self.notifications.append,
            gripper_state_provider=None,
        )
        self.perception = types.SimpleNamespace(reset_all_session=lambda: None)

    def action_counter(self):
        robot_actions = self.action.robot_action_class
        return robot_actions.action_step, robot_actions.current_action_step

    def action_step_success(self):
        done = self.action.robot_action_class.action_step_success()
        if done:
            self.committed += 1
        return done

    def get_current_action(self):
        return self.action.robot_action_class.current_action()

    def get_readable_current_low_level_action(self):
        return ""

    def action_tracking(self, objects):
        return True, objects

    def set_robot_pose(self, _pose):
        return None


class _Robot:
    """Sends are recorded; each acknowledgement is released by the test."""

    def __init__(self):
        self.sent = []
        self._acks = 0
        self._lock = threading.Lock()

    def ack(self):
        with self._lock:
            self._acks += 1

    def end_action_received(self):
        with self._lock:
            if self._acks:
                self._acks -= 1
                return True
            return False

    def send_actions(self, action):
        if action is not None and (not self.sent or self.sent[-1] != action):
            self.sent.append(action)

    def reset_end_action(self):
        return None

    def get_robot_pose(self, timeout_sec=0.1):
        return None

    def get_gripper_state(self):
        return None


def _wait_until(condition, timeout_s=2.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.002)
    return False


@pytest.fixture
def running():
    """A loop holding a three-command batch, ready to send the first one."""
    loop = _ControlLoop(["move 1", "move 2", "move 3"])
    robot = _Robot()
    controller = Controller(loop, robot_controller=robot)
    controller.time_step = 0.001
    controller.language_pipeline_has_run = True
    controller.end_action_received = True
    controller.robot_is_idle = True
    thread = threading.Thread(target=controller.control, daemon=True)
    thread.start()
    yield controller, loop, robot
    controller.user_prompt = "stop"
    thread.join(timeout=2.0)


def test_cancel_lets_the_move_in_flight_finish_and_drops_the_rest(running):
    controller, loop, robot = running
    assert _wait_until(lambda: robot.sent == ["move 1"])

    message = controller.request_cancel()
    time.sleep(0.05)
    # Nothing is sent or reset until the robot reports the move finished.
    assert robot.sent == ["move 1"]
    assert controller.language_pipeline_has_run
    assert "current move finishes" in message

    robot.ack()

    assert _wait_until(lambda: not controller.language_pipeline_has_run)
    time.sleep(0.05)
    assert robot.sent == ["move 1"]
    assert controller.robot_is_idle
    assert not controller.perception_pipeline_has_run
    assert loop.action.robot_action_class.current_action() is None
    assert loop.action.pending_memory_updates == []
    assert loop.committed == 0
    assert loop.notifications == [
        "Cancelled: 1 of 3 actions done. World memory was not updated; "
        "re-run perception before the next command."
    ]


def test_cancel_before_the_first_send_sends_nothing():
    loop = _ControlLoop(["move 1", "move 2"])
    robot = _Robot()
    controller = Controller(loop, robot_controller=robot)
    controller.language_pipeline_has_run = True
    controller.end_action_received = True
    controller.robot_is_idle = True
    controller.request_cancel()

    controller.time_step = 0.001
    controller.user_prompt = ""
    thread = threading.Thread(target=controller.control, daemon=True)
    thread.start()
    try:
        assert _wait_until(lambda: not controller.language_pipeline_has_run)
        assert robot.sent == []
        assert "0 of 2" in loop.notifications[0]
    finally:
        controller.user_prompt = "stop"
        thread.join(timeout=2.0)


def test_cancel_with_no_batch_is_a_no_op():
    loop = _ControlLoop([])
    controller = Controller(loop, robot_controller=_Robot())

    message = controller.request_cancel()

    assert "Nothing to cancel" in message
    assert not controller.cancel_requested


def test_a_batch_that_finishes_normally_is_still_committed(running):
    controller, loop, robot = running
    for expected in (["move 1"], ["move 1", "move 2"], ["move 1", "move 2", "move 3"]):
        assert _wait_until(lambda expected=expected: robot.sent == expected)
        robot.ack()

    assert _wait_until(lambda: not controller.language_pipeline_has_run)
    assert loop.committed == 1
    assert loop.notifications == []
