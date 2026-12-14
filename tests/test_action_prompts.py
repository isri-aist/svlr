"""The LLM prompt follows the robot's action list; unavailable actions are retried.

Nothing here names a robot or an action.  Robots come from ``actions/*_action.json``,
actions from their ``actions`` lists and the per-action prompt text from
``actions/prompts/<action name>.md``, so adding or renaming an action in a config
file keeps these tests valid.

Expected design (implemented after these tests are approved):

* ``actions/prompts/<action>.md`` holds the planning rules and examples of one
  action.  ``PromptGenerator`` inserts the files of the actions the robot
  declares and no others.  ``llm_prompt.json`` stays action-agnostic.
* ``ActionManager.unavailable_actions(llm_output)`` returns the action names the
  LLM used that the robot does not offer (judged on the raw name, before the
  fuzzy ``most_similar`` mapping).
* ``src.action_retry.run_llm_with_retry(ask, prompt, action_manager)`` asks the LLM,
  and when it used an unavailable action asks once more with the valid actions
  spelled out.  It notifies the user through ``action_manager.notify`` and
  returns an object with ``output`` and ``executable``.
* ``ActionManager.run(..., clear_notifications=True)`` only clears the
  notifications when asked to, so the retry message survives.
* The GUI shows the notifications in a box labelled "Notification", directly under
  the "Language Reasoning" controls.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from actions.call_actions import call_robot_class
from src.action import ActionManager
from src.action_retry import run_llm_with_retry
from src.entity import Entity
from src.prompt_generator import PromptGenerator
from src.world_memory import WorldMemory
from tools.read_json import read_robot_json

ROOT = Path(__file__).resolve().parent.parent
ACTIONS_DIR = ROOT / "actions"
ACTION_PROMPT_DIR = ACTIONS_DIR / "prompts"

ROBOTS = sorted(
    path.name[: -len("_action.json")] for path in ACTIONS_DIR.glob("*_action.json")
)


def declared_actions(robot: str) -> list[str]:
    return [action["name"] for action in read_robot_json(robot)["actions"]]


ALL_ACTIONS = sorted({name for robot in ROBOTS for name in declared_actions(robot)})


def unavailable_action_for(robot: str) -> str:
    """An action some other robot offers and this one does not."""
    others = [name for name in ALL_ACTIONS if name not in declared_actions(robot)]
    if not others:
        pytest.skip(f"{robot} declares every action that exists")
    return others[0]


def prompt_file_text(action: str) -> str:
    return (ACTION_PROMPT_DIR / f"{action}.md").read_text(encoding="utf-8").strip()


def build_prompt(robot: str) -> str:
    entity = Entity("cube_1", None)
    entity.robot_frame_pos = [0.0, -0.1, 0.82]
    entity.found = True
    generator = PromptGenerator(
        robot_info=read_robot_json(robot),
        perception=None,
        world_memory=WorldMemory(),
    )
    return generator.run("do the thing", [entity])


def llm_answer(action: str, parameters=()) -> str:
    return json.dumps([{"action": action, "parameters": list(parameters)}])


def make_manager(robot: str) -> ActionManager:
    robot_class = call_robot_class(robot)
    manager = ActionManager.__new__(ActionManager)
    manager.robot_action_class = robot_class
    manager.robot_info = robot_class.robot_info
    manager.robot_actions_name = declared_actions(robot)
    manager.world_memory = WorldMemory()
    manager.pending_memory_updates = []
    manager.notifications = []
    manager.gripper_state_provider = None
    manager.similarity_model = None
    manager.robot_actions_embedding = None
    return manager


# ---------------------------------------------------------------------------
# Per-action prompt files


@pytest.mark.parametrize("action", ALL_ACTIONS)
def test_every_declared_action_has_a_prompt_file(action):
    path = ACTION_PROMPT_DIR / f"{action}.md"

    assert path.is_file(), f"missing {path.relative_to(ROOT)}"
    assert path.read_text(encoding="utf-8").strip()


def test_every_prompt_file_belongs_to_a_declared_action():
    files = {path.stem for path in ACTION_PROMPT_DIR.glob("*.md")}

    assert files <= set(ALL_ACTIONS)


# ---------------------------------------------------------------------------
# The prompt only talks about the robot's own actions


@pytest.mark.parametrize("robot", ROBOTS)
def test_prompt_contains_the_rules_of_every_declared_action(robot):
    prompt = build_prompt(robot)

    for action in declared_actions(robot):
        assert prompt_file_text(action) in prompt


@pytest.mark.parametrize("robot", ROBOTS)
def test_prompt_leaves_out_the_rules_of_undeclared_actions(robot):
    prompt = build_prompt(robot)
    declared_text = "\n".join(prompt_file_text(a) for a in declared_actions(robot))

    for action in ALL_ACTIONS:
        if action in declared_actions(robot):
            continue
        # Lines that another declared action repeats are legitimately present.
        for line in prompt_file_text(action).splitlines():
            line = line.strip()
            if len(line) > 20 and line not in declared_text:
                assert line not in prompt, f"{robot} prompt leaks {action}: {line}"


@pytest.mark.parametrize("robot", ROBOTS)
def test_prompt_does_not_name_undeclared_actions(robot):
    prompt = build_prompt(robot)

    # Snake_case names only: a plain word such as "press" is normal prose.
    for action in ALL_ACTIONS:
        if "_" in action and action not in declared_actions(robot):
            assert not re.search(rf"(?<!\w){re.escape(action)}(?!\w)", prompt), (
                f"{robot} prompt mentions {action}"
            )


def test_the_shared_system_prompt_names_no_specific_action():
    system_prompt = json.loads((ROOT / "llm_prompt.json").read_text("utf-8"))["default"]

    for action in ALL_ACTIONS:
        if "_" in action:
            assert not re.search(rf"(?<!\w){re.escape(action)}(?!\w)", system_prompt)


# ---------------------------------------------------------------------------
# Detecting an unavailable action


@pytest.mark.parametrize("robot", ROBOTS)
def test_an_action_of_another_robot_is_unavailable(robot):
    manager = make_manager(robot)
    unavailable = unavailable_action_for(robot)

    assert manager.unavailable_actions(llm_answer(unavailable, ["a", "b"])) == [
        unavailable
    ]


# ---------------------------------------------------------------------------
# Retry


class ScriptedLLM:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.answers.pop(0)


@pytest.mark.parametrize("robot", ROBOTS)
def test_one_bad_step_in_a_plan_triggers_the_retry(robot):
    manager = make_manager(robot)
    unavailable = unavailable_action_for(robot)
    valid_action = declared_actions(robot)[0]
    mixed = json.dumps(
        [
            {"action": valid_action, "parameters": []},
            {"action": unavailable, "parameters": []},
        ]
    )
    ask = ScriptedLLM(mixed, llm_answer(valid_action))

    result = run_llm_with_retry(ask, "PROMPT", manager)

    assert len(ask.prompts) == 2
    assert result.executable


@pytest.mark.parametrize("robot", ROBOTS)
def test_a_valid_answer_is_not_retried(robot):
    manager = make_manager(robot)
    ask = ScriptedLLM(llm_answer(declared_actions(robot)[0]))

    result = run_llm_with_retry(ask, "PROMPT", manager)

    assert len(ask.prompts) == 1
    assert result.executable
    assert manager.notifications == []


@pytest.mark.parametrize("robot", ROBOTS)
def test_the_retry_tells_the_llm_and_the_user(robot):
    manager = make_manager(robot)
    unavailable = unavailable_action_for(robot)
    ask = ScriptedLLM(llm_answer(unavailable), llm_answer(declared_actions(robot)[0]))

    run_llm_with_retry(ask, "PROMPT", manager)

    retry_prompt = ask.prompts[1]
    assert "PROMPT" in retry_prompt
    assert unavailable in retry_prompt
    for action in declared_actions(robot):
        assert action in retry_prompt
    assert len(manager.notifications) == 1
    assert unavailable in manager.notifications[0]


@pytest.mark.parametrize("robot", ROBOTS)
def test_a_second_unavailable_answer_is_not_executed_nor_retried_again(robot):
    manager = make_manager(robot)
    unavailable = unavailable_action_for(robot)
    ask = ScriptedLLM(llm_answer(unavailable), llm_answer(unavailable))

    result = run_llm_with_retry(ask, "PROMPT", manager)

    assert len(ask.prompts) == 2
    assert not result.executable
    assert manager.notifications


# ---------------------------------------------------------------------------
# Notifications survive the plan being built


@pytest.mark.parametrize("robot", ROBOTS)
def test_run_keeps_notifications_only_when_asked_to(robot):
    manager = make_manager(robot)
    manager.notifications.append("retry notice")

    manager.run("[]", [], clear_notifications=False)
    assert manager.notifications == ["retry notice"]

    manager.run("[]", [])
    assert manager.notifications == []


# ---------------------------------------------------------------------------
# Invalid JSON from the LLM


@pytest.mark.parametrize("robot", ROBOTS)
def test_valid_output_has_no_json_problem(robot):
    manager = make_manager(robot)
    action = declared_actions(robot)[0]

    assert manager.invalid_action_json(llm_answer(action)) is None
    assert manager.invalid_action_json("[]") is None
    assert manager.invalid_action_json(f"```json\n{llm_answer(action)}\n```") is None


@pytest.mark.parametrize(
    "bad_output",
    [
        "not json at all",
        '[{"action": "x", "parameters": ["a"]',  # truncated
        '{"action": "x", "parameters": []}',  # an object, not a list
        '[{"parameters": []}]',  # no action
        '["x"]',  # entry is not an object
        "",
    ],
)
@pytest.mark.parametrize("robot", ROBOTS)
def test_malformed_output_is_reported(robot, bad_output):
    manager = make_manager(robot)

    assert manager.invalid_action_json(bad_output)


@pytest.mark.parametrize("robot", ROBOTS)
def test_invalid_json_is_retried_once(robot):
    manager = make_manager(robot)
    valid = llm_answer(declared_actions(robot)[0])
    ask = ScriptedLLM('[{"action": ', valid)

    result = run_llm_with_retry(ask, "PROMPT", manager)

    assert len(ask.prompts) == 2
    assert "PROMPT" in ask.prompts[1]
    assert "JSON" in ask.prompts[1]
    for action in declared_actions(robot):
        assert action in ask.prompts[1]
    assert result.executable
    assert result.output == valid
    assert len(manager.notifications) == 1
    assert "JSON" in manager.notifications[0]


@pytest.mark.parametrize("robot", ROBOTS)
def test_invalid_json_twice_is_not_executed(robot):
    manager = make_manager(robot)
    ask = ScriptedLLM("oops", "still oops")

    result = run_llm_with_retry(ask, "PROMPT", manager)

    assert len(ask.prompts) == 2
    assert not result.executable
    assert len(manager.notifications) == 2


@pytest.mark.parametrize("robot", ROBOTS)
def test_a_retry_that_fixes_the_json_but_uses_an_unavailable_action_is_not_executed(
    robot,
):
    manager = make_manager(robot)
    ask = ScriptedLLM("oops", llm_answer(unavailable_action_for(robot)))

    result = run_llm_with_retry(ask, "PROMPT", manager)

    assert len(ask.prompts) == 2
    assert not result.executable


# ---------------------------------------------------------------------------
# Retry can be turned off


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("bad_output", ["oops", None])
def test_with_retry_off_a_bad_answer_is_asked_once_and_reported(robot, bad_output):
    manager = make_manager(robot)
    if bad_output is None:  # an unavailable action instead of bad JSON
        bad_output = llm_answer(unavailable_action_for(robot))
    ask = ScriptedLLM(bad_output)

    result = run_llm_with_retry(ask, "PROMPT", manager, retry=False)

    assert len(ask.prompts) == 1
    assert not result.executable
    assert len(manager.notifications) == 1


@pytest.mark.parametrize("robot", ROBOTS)
def test_with_retry_off_a_valid_answer_still_runs(robot):
    manager = make_manager(robot)
    valid = llm_answer(declared_actions(robot)[0])
    ask = ScriptedLLM(valid)

    result = run_llm_with_retry(ask, "PROMPT", manager, retry=False)

    assert result.executable
    assert result.output == valid
    assert manager.notifications == []


def test_the_retry_flag_is_a_command_line_option_that_defaults_off():
    source = (ROOT / "main.py").read_text(encoding="utf-8")

    assert '"--enable-llm-retry"' in source
    assert 'getattr(args, "enable_llm_retry", False)' in (
        ROOT / "control_loop.py"
    ).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# "Never invent actions such as ..." hint


def invented_action_hint(prompt: str) -> list[str]:
    match = re.search(r"never invent actions such as ([^.\n]+)\.", prompt)
    assert match, "the prompt lost its 'never invent actions such as ...' hint"
    return re.split(r",\s*(?:or\s+)?|\s+or\s+", match.group(1).strip())


@pytest.mark.parametrize("robot", ROBOTS)
def test_the_invented_action_hint_never_names_a_declared_action(robot):
    words = invented_action_hint(build_prompt(robot))
    declared_words = {
        token for action in declared_actions(robot) for token in action.split("_")
    } | set(declared_actions(robot))

    assert words
    assert not set(words) & declared_words


def test_the_invented_action_hint_differs_between_robots_with_different_actions():
    hints = {robot: invented_action_hint(build_prompt(robot)) for robot in ROBOTS}
    declared = {robot: set(declared_actions(robot)) for robot in ROBOTS}

    for a in ROBOTS:
        for b in ROBOTS:
            if declared[a] != declared[b]:
                # Every word kept for one robot but dropped for the other must
                # come from an action only the other robot declares.
                dropped = set(hints[a]) - set(hints[b])
                other_only = declared[b] - declared[a]
                tokens = {t for action in other_only for t in action.split("_")}
                assert dropped <= tokens
