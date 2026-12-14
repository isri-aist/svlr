"""Unit tests for scripts/llm_deployment_match.py.

These exercise the real deployment resolver (``src.action.ActionManager``) on
scenes rebuilt from real prompts, which is the whole point of the module: an
answer is judged by the robot plan it produces, not by its wording.
"""

from __future__ import annotations

import json

import pytest

from scripts.llm_deployment_match import (
    DeploymentReplay,
    ResolvedPlan,
    compare_answers,
)
from tests.test_prompt_scene import build_prompt, make_entity


@pytest.fixture(scope="module")
def replay() -> DeploymentReplay:
    # Module-scoped: building an ActionManager loads the sentence-similarity
    # model, exactly as a deployment session does once at start-up.
    return DeploymentReplay()


def answer(*steps) -> str:
    return json.dumps(
        [{"action": action, "parameters": list(params)} for action, params in steps]
    )


@pytest.fixture
def numbercard_prompt() -> str:
    """cover_blocks-style scene: three aliased cards and three plain cubes."""

    entities = [
        make_entity(
            f"{role} numbercard 1",
            base_name="numbercard",
            image_position=role,
            alias=f"{role} numbercard",
            pixel_x=100.0 + 60.0 * index,
            attributes={"numeric_value": 1},
        )
        for index, role in enumerate(("left", "middle", "right"))
    ] + [
        make_entity(colour + " cube", base_name="cube", pixel_x=300.0 + 60.0 * index)
        for index, colour in enumerate(("blue", "green", "red"))
    ]
    return build_prompt(entities, "cover the blocks and uncover them again")


@pytest.fixture
def indexed_prompt() -> str:
    """swap_blocks-style scene: underscored names carrying spatial aliases."""

    entities = [
        make_entity(
            f"breadbasket_{index + 1}",
            base_name="breadbasket",
            image_position=role,
            alias=f"{role} breadbasket",
            pixel_x=100.0 + 80.0 * index,
        )
        for index, role in enumerate(("left", "middle", "right"))
    ] + [
        make_entity(
            f"red_cube_{index + 1}",
            base_name="cube",
            source_name="red cube",
            image_position=role,
            alias=f"{role} red cube",
            pixel_x=150.0 + 200.0 * index,
        )
        for index, role in enumerate(("left", "right"))
    ]
    return build_prompt(entities, "swap the two blocks")


COVER_EXPECTED = answer(
    ("pick_and_place", ["left numbercard 1", "blue cube"]),
    ("pick_and_place", ["middle numbercard 1", "green cube"]),
    ("pick_and_place", ["right numbercard 1", "red cube"]),
    ("pick_and_place", ["right numbercard 1", "right numbercard 1 initial position"]),
    ("pick_and_place", ["middle numbercard 1", "middle numbercard 1 initial position"]),
    ("pick_and_place", ["left numbercard 1", "left numbercard 1 initial position"]),
)


# --------------------------------------------------------------------------
# Replaying one answer
# --------------------------------------------------------------------------


def test_replay_resolves_every_parameter_to_a_named_object(replay, numbercard_prompt):
    plan = replay.replay(replay.scene(numbercard_prompt), COVER_EXPECTED)
    assert not plan.rejected
    assert not plan.empty
    assert plan.actions.splitlines()[0] == (
        "Action 1: pick_and_place with params: [left numbercard 1,blue cube]"
    )
    assert len(plan.actions.splitlines()) == 6
    # The resolver log is kept so a verdict can be audited afterwards.
    assert "Actions found in the LLM Response" in plan.log


def test_replay_resolves_an_alias_to_the_same_object(replay, numbercard_prompt):
    scene = replay.scene(numbercard_prompt)
    aliased = answer(("pick_up", ["left numbercard"]))
    executable = answer(("pick_up", ["left numbercard 1"]))
    assert (
        replay.replay(scene, aliased).actions
        == replay.replay(scene, executable).actions
    )


def test_replay_is_independent_between_calls(replay, numbercard_prompt):
    """The first answer's planned moves must not leak into the second."""

    scene = replay.scene(numbercard_prompt)
    first = replay.replay(scene, COVER_EXPECTED)
    replay.replay(scene, answer(("pick_and_place", ["blue cube", "red cube"])))
    assert replay.replay(scene, COVER_EXPECTED).actions == first.actions


def test_replay_reports_an_answer_with_no_usable_action(replay, numbercard_prompt):
    plan = replay.replay(replay.scene(numbercard_prompt), "not json at all")
    assert plan.empty
    assert plan.actions == ""


def test_replay_reports_a_plan_the_resolver_refuses(replay, numbercard_prompt):
    # Placing an object onto itself is rejected by _validate_executable_plan.
    plan = replay.replay(
        replay.scene(numbercard_prompt),
        answer(("pick_and_place", ["blue cube", "blue cube"])),
    )
    assert plan.rejected
    assert any("onto itself" in error for error in plan.errors)
    assert plan.actions == ""


def test_an_object_the_scene_does_not_contain_never_executes(replay, numbercard_prompt):
    """An invented object cannot reach the robot.

    ``_match_entity_parameter`` falls back to sentence similarity, so a name
    nobody declared lands on its nearest visible object -- here the same "blue
    cube" that is already the destination. ``_validate_executable_plan`` then
    refuses the plan, which is why the queue stays empty. Pinning the outcome
    rather than the mechanism keeps this honest about what deployment does.
    """

    plan = replay.replay(
        replay.scene(numbercard_prompt),
        answer(("pick_and_place", ["purple teapot", "blue cube"])),
    )
    assert plan.rejected
    assert plan.actions == ""


# --------------------------------------------------------------------------
# Comparing two answers
# --------------------------------------------------------------------------


def test_alias_wording_matches_the_golden(replay, numbercard_prompt):
    aliased = answer(
        ("pick_and_place", ["left numbercard", "blue cube"]),
        ("pick_and_place", ["middle numbercard", "green cube"]),
        ("pick_and_place", ["right numbercard", "red cube"]),
        ("pick_and_place", ["right numbercard", "right numbercard 1 initial position"]),
        (
            "pick_and_place",
            ["middle numbercard", "middle numbercard 1 initial position"],
        ),
        ("pick_and_place", ["left numbercard", "left numbercard 1 initial position"]),
    )
    comparison = compare_answers(numbercard_prompt, COVER_EXPECTED, aliased, replay)
    assert comparison.matched, comparison.reason
    assert comparison.reason == "same resolved plan"
    assert comparison.expected.actions == comparison.actual.actions
    assert comparison.expected.commands == comparison.actual.commands


def test_alias_inside_a_symbolic_slot_matches(replay, numbercard_prompt):
    expected = answer(
        ("pick_and_place", ["left numbercard 1", "left numbercard 1 initial position"]),
    )
    aliased = answer(
        ("pick_and_place", ["left numbercard", "left numbercard initial position"]),
    )
    assert compare_answers(numbercard_prompt, expected, aliased, replay).matched


def test_underscored_names_and_aliases_are_the_same_objects(replay, indexed_prompt):
    expected = answer(
        ("pick_and_place", ["red_cube_1", "breadbasket_3"]),
        ("pick_and_place", ["red_cube_2", "red_cube_1 initial position"]),
        ("pick_and_place", ["red_cube_1", "red_cube_2 initial position"]),
    )
    aliased = answer(
        ("pick_and_place", ["left red cube", "right breadbasket"]),
        ("pick_and_place", ["right red cube", "left red cube initial position"]),
        ("pick_and_place", ["left red cube", "right red cube initial position"]),
    )
    assert compare_answers(indexed_prompt, expected, aliased, replay).matched


def test_a_different_instance_is_not_a_match(replay, indexed_prompt):
    expected = answer(("pick_up", ["red_cube_1"]))
    other = answer(("pick_up", ["red_cube_2"]))
    comparison = compare_answers(indexed_prompt, expected, other, replay)
    assert not comparison.matched
    assert comparison.reason == "different robot commands"


def test_a_different_spatial_role_is_not_a_match(replay, indexed_prompt):
    expected = answer(("pick_up", ["left red cube"]))
    other = answer(("pick_up", ["right red cube"]))
    assert not compare_answers(indexed_prompt, expected, other, replay).matched


def test_a_reordered_plan_is_not_a_match(replay, numbercard_prompt):
    reordered = json.dumps(list(reversed(json.loads(COVER_EXPECTED))))
    assert not compare_answers(
        numbercard_prompt, COVER_EXPECTED, reordered, replay
    ).matched


def test_a_missing_step_is_not_a_match(replay, numbercard_prompt):
    shorter = json.dumps(json.loads(COVER_EXPECTED)[:-1])
    assert not compare_answers(
        numbercard_prompt, COVER_EXPECTED, shorter, replay
    ).matched


def test_a_slot_is_not_the_object_itself(replay, numbercard_prompt):
    expected = answer(
        ("pick_and_place", ["left numbercard 1", "blue cube"]),
        ("pick_and_place", ["left numbercard 1", "left numbercard 1 initial position"]),
    )
    onto_object = answer(
        ("pick_and_place", ["left numbercard 1", "blue cube"]),
        ("pick_and_place", ["left numbercard 1", "green cube"]),
    )
    assert not compare_answers(numbercard_prompt, expected, onto_object, replay).matched


def test_a_different_action_is_not_a_match(replay, numbercard_prompt):
    expected = answer(("pick_up", ["blue cube"]))
    other = answer(("pick_and_place", ["blue cube", "red cube"]))
    assert not compare_answers(numbercard_prompt, expected, other, replay).matched


def test_an_unparseable_answer_is_not_a_match(replay, numbercard_prompt):
    comparison = compare_answers(
        numbercard_prompt, COVER_EXPECTED, "sorry, I cannot", replay
    )
    assert not comparison.matched
    assert "no executable action" in comparison.reason


def test_a_rejected_model_plan_is_not_a_match(replay, numbercard_prompt):
    rejected = answer(("pick_and_place", ["blue cube", "blue cube"]))
    comparison = compare_answers(numbercard_prompt, COVER_EXPECTED, rejected, replay)
    assert not comparison.matched
    assert "rejected" in comparison.reason


def test_comparison_report_shows_both_resolved_plans(replay, numbercard_prompt):
    other = answer(("pick_up", ["red cube"]))
    report = compare_answers(numbercard_prompt, COVER_EXPECTED, other, replay).report()
    assert "verdict: MISMATCH" in report
    assert "expected: resolved plan" in report
    assert "actual: resolved plan" in report
    assert "left numbercard 1,blue cube" in report
    assert "pick_up with params: [red cube]" in report


def test_scene_is_cached_per_prompt(replay, numbercard_prompt):
    assert replay.scene(numbercard_prompt) is replay.scene(numbercard_prompt)


def test_resolved_plan_signature_separates_acceptance_from_rejection():
    commands = ((("gripper", 0.0),),)
    accepted = ResolvedPlan(
        actions="Action 1: press with params: [red button]",
        commands=commands,
        action_names=("press",),
    )
    rejected = ResolvedPlan(
        actions="",
        rejected_actions=(("press", ("red button",)),),
        errors=("step 1: unresolved",),
    )
    assert accepted.signature() != rejected.signature()
    assert not accepted.rejected and rejected.rejected
    assert accepted.empty is False and rejected.empty is False
    assert ResolvedPlan(actions="").empty is True

    # The verdict rides on the commands, not on the readable label the resolver
    # derived from the model's wording.
    relabelled = ResolvedPlan(
        actions="Action 1: press with params: [the red button]",
        commands=commands,
        action_names=("press",),
    )
    assert relabelled.signature() == accepted.signature()

    # A different primitive never matches on coincident waypoints alone.
    other_action = ResolvedPlan(
        actions=accepted.actions, commands=commands, action_names=("pick_up",)
    )
    assert other_action.signature() != accepted.signature()


# --------------------------------------------------------------------------
# Symbolic destinations: the label is the model's wording, the target is not
# --------------------------------------------------------------------------


@pytest.fixture
def pad_prompt() -> str:
    """put_back_block-style scene: four pads whose centre is a destination."""

    entities = (
        [make_entity("red button", base_name="button", pixel_x=500.0)]
        + [
            make_entity(
                f"blue_pad_{index + 1}",
                base_name="pad",
                source_name="blue pad",
                pixel_x=100.0 + 40.0 * index,
            )
            for index in range(4)
        ]
        + [make_entity("red cube", base_name="cube", pixel_x=300.0)]
    )
    return build_prompt(
        entities, "put the block in the centre, press the button, put it back"
    )


PAD_EXPECTED = answer(
    ("pick_and_place", ["red cube", "center of the 4 blue pads"]),
    ("press", ["red button"]),
    ("pick_and_place", ["red cube", "red cube initial position"]),
)


def test_a_relabelled_group_center_is_the_same_destination(replay, pad_prompt):
    """The resolver names a group centre after the model's own wording.

    "center of the 4 pads" and "center of the 4 blue pads" select the same four
    pads and compute the same coordinates, so the robot executes the same
    motion; only the label the resolver printed differs.
    """

    dropped_colour = answer(
        ("pick_and_place", ["red cube", "center of the 4 pads"]),
        ("press", ["red button"]),
        ("pick_and_place", ["red cube", "red cube initial position"]),
    )
    comparison = compare_answers(pad_prompt, PAD_EXPECTED, dropped_colour, replay)
    assert comparison.matched
    assert comparison.reason == "same robot commands"
    # The labels genuinely differ; the executed commands do not.
    assert comparison.expected.actions != comparison.actual.actions
    assert comparison.expected.commands == comparison.actual.commands


def test_a_spelled_out_count_is_refused_by_the_resolver(replay, pad_prompt):
    """ "center of the four blue pads" does not reach the robot.

    ``_parse_group_center_text`` only reads a digit as the count, so "four"
    stays part of the group text and then matches no object. The plan is
    refused before execution. Text-level matching would call this the same
    answer; deployment does not, and deployment is what runs.
    """

    spelled_out = answer(
        ("pick_and_place", ["red cube", "center of the four blue pads"]),
        ("press", ["red button"]),
        ("pick_and_place", ["red cube", "red cube initial position"]),
    )
    comparison = compare_answers(pad_prompt, PAD_EXPECTED, spelled_out, replay)
    assert not comparison.matched
    assert "rejected" in comparison.reason
    assert any("unresolved parameter" in error for error in comparison.actual.errors)


def test_one_pad_is_not_the_center_of_four(replay, pad_prompt):
    single_pad = answer(
        ("pick_and_place", ["red cube", "blue_pad_1"]),
        ("press", ["red button"]),
        ("pick_and_place", ["red cube", "red cube initial position"]),
    )
    comparison = compare_answers(pad_prompt, PAD_EXPECTED, single_pad, replay)
    assert not comparison.matched
    assert comparison.reason == "different robot commands"


def test_dropping_the_press_is_not_a_match(replay, pad_prompt):
    without_press = answer(
        ("pick_and_place", ["red cube", "center of the 4 blue pads"]),
        ("pick_and_place", ["red cube", "red cube initial position"]),
    )
    assert not compare_answers(pad_prompt, PAD_EXPECTED, without_press, replay).matched
