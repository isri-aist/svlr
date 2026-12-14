#!/usr/bin/env python3
"""Compare two LLM answers by replaying both through the deployment pipeline.

Diffing the answer JSON against a golden scores wording as failure: the prompt
tells the model to use an object's ``action_alias``, and the deployment resolver
in ``src/action.py`` accepts it, but the strings differ. What actually decides
whether the robot does the right thing is the plan that comes out of that
resolver, so that is what this module compares.

Both the expected answer and the model answer go through the very same path the
robot takes -- ``ActionManager.run`` on the scene the prompt was generated from:
``parse_action_text`` -> action-name matching (the real sentence-similarity
model when it is installed) -> ``_match_entity_parameter`` -> planned-effect
propagation -> ``_validate_executable_plan`` -> queued robot actions. The two
runs are then compared on the robot commands that come out the far end.

Comparing the readable plan instead would be wrong in one specific way: the
resolver names a symbolic destination after the wording the model used, so
"center of the 4 pads" and "center of the 4 blue pads" resolve to the same
coordinates under two different labels. The command sequence is what the robot
executes, so that is the verdict; the readable plans are kept for the report.

Each replay gets fresh entities and a fresh WorldMemory -- the same reset
``ControlLoop.reset_session`` performs between episodes -- so the two answers
cannot influence each other.
"""

from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass

from scripts.prompt_scene import (
    PromptScene,
    SceneReconstructionError,
    parse_prompt_scene,
)
from src.action import ActionManager
from src.world_memory import WorldMemory


# Robot commands are compared at micrometre resolution: both replays run the
# same code on the same scene, so this only guards against float noise.
COMMAND_PRECISION = 6


@dataclass(frozen=True)
class ResolvedPlan:
    """What the deployment pipeline made of one LLM answer."""

    # ``robot_action_class.get_readable_actions()``: the resolved plan exactly as
    # ControlLoop reports it, with every parameter bound to a real object.
    actions: str
    # The queued low-level commands -- end-effector poses and gripper states --
    # that the robot would execute. This is the verdict.
    commands: tuple = ()
    # High-level action names, in order. Compared alongside the commands so two
    # different primitives can never agree purely by coincident waypoints.
    action_names: tuple[str, ...] = ()
    # Non-empty when _validate_executable_plan refused the plan; deployment then
    # executes nothing and feeds these errors back to the LLM.
    rejected_actions: tuple[tuple[str, tuple[str, ...]], ...] = ()
    errors: tuple[str, ...] = ()
    log: str = ""

    @property
    def rejected(self) -> bool:
        return bool(self.errors)

    @property
    def empty(self) -> bool:
        """No executable action came out of the answer at all."""

        return not self.commands and not self.rejected

    def signature(self) -> tuple:
        """What has to agree for two answers to drive the robot identically."""

        if self.rejected:
            return ("rejected", self.rejected_actions, self.errors)
        return ("accepted", self.action_names, self.commands)


def _freeze_commands(robot_actions) -> tuple:
    """Make the queued low-level commands hashable and float-noise proof."""

    frozen = []
    for step in robot_actions or []:
        for command in step if isinstance(step, list) else [step]:
            if not isinstance(command, dict):
                frozen.append(("raw", str(command)))
                continue
            entry = []
            for key in sorted(command):
                value = command[key]
                if isinstance(value, (list, tuple)):
                    entry.append(
                        (
                            key,
                            tuple(
                                round(float(item), COMMAND_PRECISION) for item in value
                            ),
                        )
                    )
                elif isinstance(value, (int, float)) and not isinstance(value, bool):
                    entry.append((key, round(float(value), COMMAND_PRECISION)))
                else:
                    entry.append((key, str(value)))
            frozen.append(tuple(entry))
    return tuple(frozen)


class DeploymentReplay:
    """Runs LLM answers through the real ActionManager.

    One ActionManager is built per robot profile and reused, which is what
    deployment does: the manager is constructed once per session and its world
    memory is reset between episodes. Building it per case would reload the
    sentence-similarity model every time.
    """

    def __init__(self) -> None:
        self._managers: dict[str, ActionManager] = {}
        self._scenes: dict[str, PromptScene] = {}

    def scene(self, prompt_text: str) -> PromptScene:
        """Reconstruct (and cache) the scene one prompt was generated from."""

        key = prompt_text
        scene = self._scenes.get(key)
        if scene is None:
            scene = parse_prompt_scene(prompt_text)
            self._scenes[key] = scene
        return scene

    def _manager(self, scene: PromptScene) -> ActionManager:
        manager = self._managers.get(scene.robot_name)
        if manager is None:
            manager = ActionManager(
                robot_info=scene.robot_info,
                # Only forwarded to the robot action class as runtime context;
                # nothing on this path reads a live camera.
                perception=None,
                world_memory=WorldMemory(),
            )
            self._managers[scene.robot_name] = manager
        return manager

    def replay(self, scene: PromptScene, llm_output_text: str) -> ResolvedPlan:
        """Resolve one LLM answer against ``scene`` and report the outcome."""

        manager = self._manager(scene)
        # The per-episode reset ControlLoop.reset_session performs.
        manager.world_memory = WorldMemory()
        manager.pending_memory_updates = []
        manager.robot_action_class.reset_actions()

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            manager.run(llm_output_text, scene.build_entities())

        rejected = manager.world_memory.rejected_plans
        rejected_actions: tuple[tuple[str, tuple[str, ...]], ...] = ()
        errors: tuple[str, ...] = ()
        if rejected:
            latest = rejected[-1]
            rejected_actions = tuple(
                (str(item.get("action", "")), tuple(item.get("parameters", []) or []))
                for item in latest.get("actions", []) or []
            )
            errors = tuple(str(error) for error in latest.get("errors", []) or [])

        return ResolvedPlan(
            actions=manager.robot_action_class.get_readable_actions(),
            commands=_freeze_commands(manager.robot_action_class.robot_actions),
            action_names=tuple(manager.robot_action_class.action_names or ()),
            rejected_actions=rejected_actions,
            errors=errors,
            log=buffer.getvalue(),
        )


@dataclass(frozen=True)
class DeploymentComparison:
    """The verdict on one (expected answer, model answer) pair."""

    matched: bool
    reason: str
    expected: ResolvedPlan | None = None
    actual: ResolvedPlan | None = None

    def report(self) -> str:
        """Inspectable record of both replays, written next to the eval output."""

        parts = [
            f"verdict: {'MATCH' if self.matched else 'MISMATCH'} ({self.reason})",
            "",
        ]
        if self.expected is not None and self.actual is not None:
            parts.append(
                f"low-level robot commands: {len(self.expected.commands)} expected, "
                f"{len(self.actual.commands)} actual"
            )
            parts.append("")
        for label, plan in (("expected", self.expected), ("actual", self.actual)):
            parts.append(f"===== {label}: resolved plan =====")
            if plan is None:
                parts.extend(["<not resolved>", ""])
                continue
            parts.append(plan.actions or "<no executable action>")
            if plan.rejected:
                parts.append("")
                parts.append(f"{label}: plan rejected before execution")
                for action, params in plan.rejected_actions:
                    parts.append(f"  {action}({', '.join(params)})")
                for error in plan.errors:
                    parts.append(f"  error: {error}")
            parts.append("")
        for label, plan in (("expected", self.expected), ("actual", self.actual)):
            if plan is not None and plan.log:
                parts.extend(
                    [f"===== {label}: deployment log =====", plan.log.strip(), ""]
                )
        return "\n".join(parts)


def compare_answers(
    prompt_text: str,
    expected_text: str,
    actual_text: str,
    replay: DeploymentReplay,
) -> DeploymentComparison:
    """Replay both answers on one reconstructed scene and compare the plans.

    Raises SceneReconstructionError when the prompt cannot be turned back into a
    scene; the caller should surface that rather than silently downgrade to a
    weaker comparison.
    """

    scene = replay.scene(prompt_text)
    expected = replay.replay(scene, expected_text)

    # A golden the deployment resolver cannot execute means the reconstruction or
    # the golden is wrong; scoring the model against it would be meaningless.
    if expected.rejected:
        return DeploymentComparison(
            False,
            "expected plan was rejected by the deployment resolver",
            expected,
            None,
        )
    if expected.empty:
        return DeploymentComparison(
            False, "expected answer produced no executable action", expected, None
        )

    actual = replay.replay(scene, actual_text)
    if actual.rejected:
        return DeploymentComparison(
            False,
            "model plan was rejected by the deployment resolver",
            expected,
            actual,
        )
    if actual.empty:
        return DeploymentComparison(
            False, "model answer produced no executable action", expected, actual
        )
    if actual.signature() == expected.signature():
        # Same robot commands under a different symbolic label: the resolver
        # names a symbolic destination after the model's own wording.
        reason = (
            "same robot commands"
            if actual.actions != expected.actions
            else "same resolved plan"
        )
        return DeploymentComparison(True, reason, expected, actual)
    return DeploymentComparison(False, "different robot commands", expected, actual)


__all__ = [
    "DeploymentComparison",
    "DeploymentReplay",
    "ResolvedPlan",
    "SceneReconstructionError",
    "compare_answers",
    "parse_prompt_scene",
]
