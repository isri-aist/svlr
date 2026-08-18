"""Unit tests for scripts/llm_sentence_match.py.

The prompt fixtures below are trimmed copies of real llm_input files from
prompt_extract/ (cover_blocks, swap_blocks, put_back_block, press_button), so
the vocabulary parser is exercised against the layout src/prompt_generator.py
actually emits rather than an idealised one.
"""

from __future__ import annotations

import pytest

from scripts.llm_sentence_match import (
    Vocabulary,
    build_vocabulary,
    canonical_phrase,
    canonical_tokens,
    normalize_text,
    phrases_match,
    plans_match,
    split_position_suffix,
)


NUMBERCARD_PROMPT = """Rules:
- Use only action names listed in the prompt.
- Do not include explanations, markdown, comments, or extra text.

Environment Description:

- left numbercard 1 (type: numbercard; image_position: left)
  action_alias: left numbercard
- middle numbercard 1 (type: numbercard; image_position: middle)
  action_alias: middle numbercard
- right numbercard 1 (type: numbercard; image_position: right)
  action_alias: right numbercard
- blue cube (type: cube)
- green cube (type: cube)
- red cube (type: cube)

Image x-order by category (left to right):
- cube: blue cube -> green cube -> red cube
- numbercard: left numbercard -> middle numbercard -> right numbercard

Observed object attributes:
- executable_name: left numbercard 1
  action_alias: left numbercard
  numeric_value: 1
- executable_name: middle numbercard 1
  action_alias: middle numbercard
  numeric_value: 1
- executable_name: right numbercard 1
  action_alias: right numbercard
  numeric_value: 1

Scene graph:
None
"""

BREADBASKET_PROMPT = """Environment Description:

- left breadbasket (type: breadbasket; image_position: left)
  action_alias: left breadbasket
- middle breadbasket (type: breadbasket; image_position: middle)
  action_alias: middle breadbasket
- right breadbasket (type: breadbasket; image_position: right)
  action_alias: right breadbasket
- red_cube_1 (type: cube; image_position: left; vlm: red cube)
  action_alias: left red cube
- red_cube_2 (type: cube; image_position: right; vlm: red cube)
  action_alias: right red cube
- red button

Image x-order by category (left to right):
- breadbasket: left breadbasket -> middle breadbasket -> right breadbasket
- cube: left red cube -> right red cube

Scene graph:
None
"""

PAD_PROMPT = """Environment Description:

- red button
- blue_pad_3 (type: pad; vlm: blue pad)
- red cube (type: cube)
- blue_pad_2 (type: pad; vlm: blue pad)
- blue_pad_1 (type: pad; vlm: blue pad)
- blue_pad_4 (type: pad; vlm: blue pad)

Image x-order by category (left to right):
- pad: blue_pad_1 -> blue_pad_2 -> blue_pad_3 -> blue_pad_4

Scene graph:
None
"""

COVER_PROMPT = """Environment Description:

- left cover (type: cover; image_position: left)
  action_alias: left cover
- middle cover (type: cover; image_position: middle)
  action_alias: middle cover
- right cover (type: cover; image_position: right)
  action_alias: right cover
- red cube (type: cube)
- green cube (type: cube)
- blue cube (type: cube)

Scene graph:
None
"""


@pytest.fixture
def numbercards() -> Vocabulary:
    return build_vocabulary(NUMBERCARD_PROMPT)


@pytest.fixture
def breadbaskets() -> Vocabulary:
    return build_vocabulary(BREADBASKET_PROMPT)


@pytest.fixture
def pads() -> Vocabulary:
    return build_vocabulary(PAD_PROMPT)


@pytest.fixture
def covers() -> Vocabulary:
    return build_vocabulary(COVER_PROMPT)


# --------------------------------------------------------------------------
# Text normalisation
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("red_cube_1", "red cube 1"),
        ("  Left  Red Cube ", "left red cube"),
        ("blue-pad-2", "blue pad 2"),
        ("'free workspace position'", "free workspace position"),
        ("center of the 4 blue pads.", "center of the 4 blue pads"),
        ("", ""),
    ],
)
def test_normalize_text(raw, expected):
    assert normalize_text(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("four blue pads", ["4", "blue", "pad"]),
        ("center of the 4 blue pads", ["center", "4", "blue", "pad"]),
        ("the three red cubes", ["3", "red", "cube"]),
        ("red_cube_1", ["red", "cube", "1"]),
        ("boxes", ["box"]),
        ("glass", ["glass"]),
    ],
)
def test_canonical_tokens_folds_counts_and_plurals(raw, expected):
    assert canonical_tokens(raw) == expected


def test_count_word_and_plural_agree_on_both_spellings():
    assert canonical_tokens("center of the four blue pads") == canonical_tokens(
        "center of the 4 blue pad"
    )


@pytest.mark.parametrize(
    ("raw", "base", "suffix"),
    [
        ("red_cube_1 initial position", "red cube 1", "initial position"),
        ("left breadbasket final position", "left breadbasket", "final position"),
        ("blue cube current position", "blue cube", "current position"),
        ("green cube previous position", "green cube", "previous position"),
        ("free workspace position", "free workspace position", ""),
        ("blue cube", "blue cube", ""),
    ],
)
def test_split_position_suffix(raw, base, suffix):
    assert split_position_suffix(raw) == (base, suffix)


# --------------------------------------------------------------------------
# Vocabulary extraction
# --------------------------------------------------------------------------


def test_vocabulary_reads_names_and_aliases(numbercards):
    assert numbercards.resolve("left numbercard") == "left numbercard 1"
    assert numbercards.resolve("left numbercard 1") == "left numbercard 1"
    assert numbercards.resolve("blue cube") == "blue cube"


def test_vocabulary_reads_underscored_executable_names(breadbaskets):
    assert breadbaskets.resolve("red cube 1") == "red cube 1"
    assert breadbaskets.resolve("left red cube") == "red cube 1"
    assert breadbaskets.resolve("right red cube") == "red cube 2"
    assert breadbaskets.resolve("red button") == "red button"


def test_vocabulary_ignores_rule_bullets_outside_the_object_blocks(numbercards):
    assert numbercards.resolve("use only action name listed in the prompt") is None
    # The x-order line is a summary of aliases, not an object declaration.
    assert numbercards.resolve("cube blue cube green cube red cube") is None


def test_vocabulary_counts_ambiguity_for_a_dropped_word(pads):
    assert pads.ambiguity({"pad"}) == 4
    assert pads.ambiguity({"blue", "pad", "1"}) == 1
    assert pads.ambiguity({"cube"}) == 1


# --------------------------------------------------------------------------
# Phrase matching: wording differences that must be accepted
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        # action_alias in place of the executable name (the dominant real case).
        ("left numbercard", "left numbercard 1"),
        ("middle numbercard", "middle numbercard 1"),
        ("right numbercard", "right numbercard 1"),
        # ... and the reverse direction.
        ("left numbercard 1", "left numbercard"),
        # Alias inside a symbolic slot string.
        ("left numbercard initial position", "left numbercard 1 initial position"),
        # Pure spelling noise.
        ("Blue Cube", "blue cube"),
        ("blue  cube", "blue cube"),
    ],
)
def test_alias_wording_matches_numbercards(numbercards, actual, expected):
    assert phrases_match(actual, expected, numbercards)


@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        ("left red cube", "red_cube_1"),
        ("right red cube", "red_cube_2"),
        ("left red cube initial position", "red_cube_1 initial position"),
        ("red cube 1", "red_cube_1"),
        ("left breadbasket", "left breadbasket"),
    ],
)
def test_alias_wording_matches_underscored_names(breadbaskets, actual, expected):
    assert phrases_match(actual, expected, breadbaskets)


@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        # Deliberately more permissive than the runtime: src/action.py reads only
        # a digit as the group count, so it refuses the spelled-out forms below.
        # tests/test_llm_deployment_match.py pins that stricter behaviour.
        ("center of the four blue pads", "center of the 4 blue pads"),
        ("center of the 4 blue pad", "center of the 4 blue pads"),
        ("center of the four blue pad", "center of the 4 blue pads"),
        # A dropped colour word: "pad" alone still names only pads here.
        ("center of the 4 pads", "center of the 4 blue pads"),
        ("center of the four pads", "center of the 4 blue pads"),
    ],
)
def test_group_center_destination_wording(pads, actual, expected):
    assert phrases_match(actual, expected, pads)


# --------------------------------------------------------------------------
# Phrase matching: differences that must stay failures
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        # Different instance of the same category.
        ("red_cube_2", "red_cube_1"),
        ("left red cube", "red_cube_2"),
        ("right red cube", "left red cube"),
    ],
)
def test_instance_index_is_never_forgiven(breadbaskets, actual, expected):
    assert not phrases_match(actual, expected, breadbaskets)


@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        ("middle cover", "left cover"),
        ("right cover", "middle cover"),
        ("left cover", "right cover"),
        ("cover", "left cover"),
        ("middle cover initial position", "left cover initial position"),
    ],
)
def test_spatial_role_is_never_forgiven(covers, actual, expected):
    assert not phrases_match(actual, expected, covers)


@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        ("green cube", "red cube"),
        ("blue cube", "green cube"),
        ("red cube", "blue cube"),
        # Neither cube may absorb the other's colour by dropping the word.
        ("cube", "red cube"),
        ("cubes", "blue cube"),
    ],
)
def test_colour_is_never_forgiven_when_it_disambiguates(covers, actual, expected):
    assert not phrases_match(actual, expected, covers)


@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        # A slot is not the object, and one slot is not another.
        ("blue cube initial position", "blue cube"),
        ("green cube", "green cube initial position"),
        ("left breadbasket initial position", "left breadbasket"),
        ("red_cube_1 initial position", "red_cube_1 final position"),
        ("red_cube_1 current position", "red_cube_2 current position"),
        # A different destination entirely.
        ("free workspace position", "blue cube"),
        ("right breadbasket", "red_cube_2 initial position"),
    ],
)
def test_symbolic_slot_suffix_is_significant(breadbaskets, actual, expected):
    assert not phrases_match(actual, expected, breadbaskets)


def test_dropped_word_rejected_when_it_leaves_the_phrase_ambiguous(pads):
    # Four blue pads are on the table, so "blue pad" names no single one.
    assert not phrases_match("blue pad", "blue_pad_1", pads)
    assert not phrases_match("pad", "blue_pad_3", pads)


def test_matching_still_works_without_a_vocabulary():
    assert phrases_match("Red_Cube_1", "red cube 1")
    assert phrases_match("center of the four blue pads", "center of the 4 blue pads")
    # Without the prompt there is no alias table, so an alias cannot resolve.
    assert not phrases_match("left numbercard", "left numbercard 1")


# --------------------------------------------------------------------------
# Whole-plan matching
# --------------------------------------------------------------------------


COVER_EXPECTED_PLAN = [
    {"action": "pick_and_place", "parameters": ["left numbercard 1", "blue cube"]},
    {"action": "pick_and_place", "parameters": ["middle numbercard 1", "green cube"]},
    {"action": "pick_and_place", "parameters": ["right numbercard 1", "red cube"]},
    {"action": "pick_and_place", "parameters": ["right numbercard 1", "right numbercard 1 initial position"]},
    {"action": "pick_and_place", "parameters": ["middle numbercard 1", "middle numbercard 1 initial position"]},
    {"action": "pick_and_place", "parameters": ["left numbercard 1", "left numbercard 1 initial position"]},
]

# Verbatim from ollama_eval_results_qwen38_thinking/cover_blocks/qwen3.8_27b/
# case_ep026_01: only the alias spelling differs, so this plan is correct.
COVER_ACTUAL_PLAN = [
    {"action": "pick_and_place", "parameters": ["left numbercard", "blue cube"]},
    {"action": "pick_and_place", "parameters": ["middle numbercard", "green cube"]},
    {"action": "pick_and_place", "parameters": ["right numbercard", "red cube"]},
    {"action": "pick_and_place", "parameters": ["right numbercard", "right numbercard 1 initial position"]},
    {"action": "pick_and_place", "parameters": ["middle numbercard", "middle numbercard 1 initial position"]},
    {"action": "pick_and_place", "parameters": ["left numbercard", "left numbercard 1 initial position"]},
]


def test_plan_matches_when_only_the_alias_spelling_differs(numbercards):
    assert plans_match(COVER_ACTUAL_PLAN, COVER_EXPECTED_PLAN, numbercards)


def test_plan_matches_itself_without_a_vocabulary():
    assert plans_match(COVER_EXPECTED_PLAN, COVER_EXPECTED_PLAN)


def test_plan_rejects_a_reordered_uncover_sequence(numbercards):
    reordered = list(COVER_ACTUAL_PLAN)
    reordered[3], reordered[5] = reordered[5], reordered[3]
    assert not plans_match(reordered, COVER_EXPECTED_PLAN, numbercards)


def test_plan_rejects_a_missing_action(numbercards):
    assert not plans_match(COVER_ACTUAL_PLAN[:-1], COVER_EXPECTED_PLAN, numbercards)


def test_plan_rejects_a_different_action_name(numbercards):
    wrong = [dict(step) for step in COVER_ACTUAL_PLAN]
    wrong[0]["action"] = "pick_up"
    assert not plans_match(wrong, COVER_EXPECTED_PLAN, numbercards)


def test_plan_forgives_action_name_casing(numbercards):
    loud = [dict(step) for step in COVER_ACTUAL_PLAN]
    loud[0]["action"] = "Pick_And_Place"
    assert plans_match(loud, COVER_EXPECTED_PLAN, numbercards)


def test_plan_rejects_swapped_pick_and_destination(covers):
    expected = [
        {"action": "pick_and_place", "parameters": ["left cover", "red cube"]},
    ]
    swapped = [
        {"action": "pick_and_place", "parameters": ["red cube", "left cover"]},
    ]
    assert not plans_match(swapped, expected, covers)


def test_plan_rejects_extra_parameter(numbercards):
    wrong = [dict(step) for step in COVER_ACTUAL_PLAN]
    wrong[0] = {"action": "pick_and_place", "parameters": ["left numbercard", "blue cube", "red cube"]}
    assert not plans_match(wrong, COVER_EXPECTED_PLAN, numbercards)


def test_plan_rejects_a_non_list_answer(numbercards):
    assert not plans_match(COVER_ACTUAL_PLAN[0], COVER_EXPECTED_PLAN, numbercards)


def test_plan_matches_underscored_alias_swap(breadbaskets):
    expected = [
        {"action": "pick_and_place", "parameters": ["red_cube_1", "right breadbasket"]},
        {"action": "pick_and_place", "parameters": ["red_cube_2", "red_cube_1 initial position"]},
        {"action": "pick_and_place", "parameters": ["red_cube_1", "red_cube_2 initial position"]},
    ]
    actual = [
        {"action": "pick_and_place", "parameters": ["left red cube", "right breadbasket"]},
        {"action": "pick_and_place", "parameters": ["right red cube", "left red cube initial position"]},
        {"action": "pick_and_place", "parameters": ["left red cube", "right red cube initial position"]},
    ]
    assert plans_match(actual, expected, breadbaskets)


def test_plan_rejects_wrong_temporary_destination(breadbaskets):
    expected = [
        {"action": "pick_and_place", "parameters": ["red_cube_1", "right breadbasket"]},
    ]
    actual = [
        {"action": "pick_and_place", "parameters": ["left red cube", "middle breadbasket"]},
    ]
    assert not plans_match(actual, expected, breadbaskets)


# --------------------------------------------------------------------------
# Further real prompt layouts: indexed supports and a categorised button
# --------------------------------------------------------------------------


INDEXED_BREADBASKET_PROMPT = """Environment Description:

- breadbasket_1 (type: breadbasket; image_position: left)
  action_alias: left breadbasket
- breadbasket_3 (type: breadbasket; image_position: right)
  action_alias: right breadbasket
- breadbasket_2 (type: breadbasket; image_position: middle)
  action_alias: middle breadbasket
- red_cube_1 (type: cube; image_position: left; vlm: red cube)
  action_alias: left red cube
- red_cube_2 (type: cube; image_position: right; vlm: red cube)
  action_alias: right red cube
- red button

Scene graph:
None
"""

BUTTON_PROMPT = """Environment Description:

- left numbercard 5 (type: numbercard; image_position: left)
  action_alias: left numbercard
- right numbercard 2 (type: numbercard; image_position: right)
  action_alias: right numbercard
- left red button (type: red button; image_position: left)
  action_alias: left red button
- middle red button (type: red button; image_position: middle)
  action_alias: middle red button
- right red button (type: red button; image_position: right)
  action_alias: right red button

Observed object attributes:
- executable_name: left numbercard 5
  action_alias: left numbercard
  numeric_value: 5
- executable_name: right numbercard 2
  action_alias: right numbercard
  numeric_value: 2

Scene graph:
None
"""


@pytest.fixture
def indexed_breadbaskets() -> Vocabulary:
    return build_vocabulary(INDEXED_BREADBASKET_PROMPT)


@pytest.fixture
def buttons() -> Vocabulary:
    return build_vocabulary(BUTTON_PROMPT)


@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        ("left breadbasket", "breadbasket_1"),
        ("middle breadbasket", "breadbasket_2"),
        ("right breadbasket", "breadbasket_3"),
        ("left breadbasket initial position", "breadbasket_1 initial position"),
    ],
)
def test_indexed_support_alias_matches(indexed_breadbaskets, actual, expected):
    assert phrases_match(actual, expected, indexed_breadbaskets)


@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        # The index is opaque; only the alias says where a basket is.
        ("left breadbasket", "breadbasket_2"),
        ("breadbasket_2", "breadbasket_1"),
        ("middle breadbasket", "right breadbasket"),
        ("breadbasket", "breadbasket_1"),
    ],
)
def test_indexed_support_index_and_role_stay_significant(indexed_breadbaskets, actual, expected):
    assert not phrases_match(actual, expected, indexed_breadbaskets)


def test_button_category_word_may_be_dropped(buttons):
    # "left button" still names only one object, so the category word is noise.
    assert phrases_match("left button", "left red button", buttons)
    assert phrases_match("middle button", "middle red button", buttons)


def test_button_side_still_decides(buttons):
    assert not phrases_match("left button", "middle red button", buttons)
    assert not phrases_match("red button", "left red button", buttons)


def test_numbercard_alias_ignores_the_numeric_value(buttons):
    # The suffix is the card's printed value, not a spatial index; the alias is
    # the only thing that says which card is on the left.
    assert phrases_match("left numbercard", "left numbercard 5", buttons)
    assert not phrases_match("left numbercard", "right numbercard 2", buttons)
    assert not phrases_match("numbercard 2", "left numbercard 5", buttons)


def test_press_plan_matches_by_alias(buttons):
    expected = [
        {"action": "press", "parameters": ["left red button"]},
        {"action": "press", "parameters": ["right red button"]},
    ]
    actual = [
        {"action": "press", "parameters": ["left button"]},
        {"action": "press", "parameters": ["right button"]},
    ]
    assert plans_match(actual, expected, buttons)
    assert not plans_match(list(reversed(actual)), expected, buttons)


# --------------------------------------------------------------------------
# Wiring into the Ollama eval
# --------------------------------------------------------------------------


def test_eval_script_sentence_mode_classifies_matches():
    """--match-mode sentence routes through this module; exact mode does not."""

    from scripts.eval_ollama_llm_json_match import compare_answers_by_mode

    wrong = [dict(step) for step in COVER_ACTUAL_PLAN]
    wrong[0] = {"action": "pick_and_place", "parameters": ["middle numbercard", "blue cube"]}

    def classify(mode, actual):
        return compare_answers_by_mode(
            mode,
            actual_json=actual,
            expected_json=COVER_EXPECTED_PLAN,
            prompt_text=NUMBERCARD_PROMPT,
            expected_text="",
            actual_text="",
            replay=None,
        ).kind

    assert classify("sentence", COVER_EXPECTED_PLAN) == "exact"
    assert classify("sentence", COVER_ACTUAL_PLAN) == "sentence"
    assert classify("sentence", wrong) == ""
    # --match-mode exact accepts nothing but byte-identical JSON.
    assert classify("exact", COVER_EXPECTED_PLAN) == "exact"
    assert classify("exact", COVER_ACTUAL_PLAN) == ""
