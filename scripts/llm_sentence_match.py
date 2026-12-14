#!/usr/bin/env python3
"""Sentence matching between an LLM action plan and the expected plan.

Models routinely answer with a different *wording* of the right object: the
``action_alias`` the prompt itself told them to use ("left red cube" for
"red_cube_1"), a spelled-out count ("center of the four blue pads" for
"center of the 4 blue pads"), a singular where the prompt used a plural, or a
dropped colour word ("center of the 4 pads"). Byte-exact JSON comparison scores
all of those as failures even though the runtime resolver in ``src/action.py``
accepts them, which makes the Ollama eval understate every model.

This module canonicalises each parameter string against the vocabulary declared
in the llm_input prompt, then compares the canonical forms. What it must never
forgive is a genuine planning error, so three things are always significant:

- instance indices (``red_cube_1`` never matches ``red_cube_2``),
- spatial roles (``left cover`` never matches ``middle cover``),
- symbolic slot suffixes (``blue cube`` never matches
  ``blue cube initial position``).

This is a text-level approximation of what the runtime accepts, and it is
knowingly more permissive in one place: it folds spelled-out counts, while
``_parse_group_center_text`` in src/action.py reads only a digit, so the runtime
refuses "center of the four blue pads" as an unresolved parameter. Use
``--match-mode deployment`` (scripts/llm_deployment_match.py) when the answer has
to be judged by what the robot would actually do; this module is the lighter
option that needs no torch and no scene reconstruction.

Deliberately stdlib-only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# Spelled-out counts show up in group-centre destinations such as
# "center of the four blue pads". Only small counts occur in these scenes.
NUMBER_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
}

# Carry no identity, so they are dropped from both sides.
STOPWORDS = {"a", "an", "the", "of"}

# Never droppable: these are the words that separate one instance from another,
# so tolerating their absence would hide real planning errors.
SPATIAL_WORDS = {
    "left",
    "right",
    "middle",
    "center",
    "centre",
    "top",
    "bottom",
    "upper",
    "lower",
    "front",
    "back",
    "near",
    "far",
    "first",
    "second",
    "third",
    "fourth",
    "last",
}

# The symbolic destinations src/prompt_generator.py allows. A parameter keeps
# its suffix through canonicalisation so a slot can never match a bare object.
POSITION_SUFFIXES = (
    "initial position",
    "previous position",
    "current position",
    "final position",
)


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation and underscores, collapse whitespace.

    Mirrors ``ActionClass._normalize_match_text`` in src/action.py; keep the two
    in step so this eval accepts exactly what the runtime would resolve.
    """

    lowered = str(text or "").strip().lower()
    lowered = re.sub(r"[_\-]+", " ", lowered)
    lowered = re.sub(r"[^a-z0-9 ]+", " ", lowered)
    return re.sub(r"\s+", " ", lowered).strip()


def _singularize(token: str) -> str:
    if len(token) > 4 and token.endswith("es") and token[-3] in "sxzho":
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def canonical_tokens(text: str) -> list[str]:
    """Normalised, number-folded, singularised, stopword-free tokens."""

    tokens: list[str] = []
    for raw in normalize_text(text).split():
        token = _singularize(NUMBER_WORDS.get(raw, raw))
        if token in STOPWORDS:
            continue
        tokens.append(token)
    return tokens


def split_position_suffix(text: str) -> tuple[str, str]:
    """Split "<object> initial position" into its object part and its suffix."""

    normalized = normalize_text(text)
    for suffix in POSITION_SUFFIXES:
        if normalized.endswith(" " + suffix):
            return normalized[: -len(suffix) - 1].strip(), suffix
    return normalized, ""


@dataclass
class Vocabulary:
    """The object names one llm_input prompt declared.

    ``canonical_by_key`` maps every declared spelling -- executable name and
    ``action_alias`` alike -- onto the canonical key of the executable name.
    A spelling claimed by two different objects is dropped instead of being
    resolved arbitrarily.
    """

    canonical_by_key: dict[str, str] = field(default_factory=dict)
    tokens_by_canonical: dict[str, frozenset[str]] = field(default_factory=dict)
    ambiguous_keys: set[str] = field(default_factory=set)

    def register(self, spelling: str, canonical: str) -> None:
        key = " ".join(canonical_tokens(spelling))
        canonical_key = " ".join(canonical_tokens(canonical))
        if not key or not canonical_key:
            return
        self.tokens_by_canonical.setdefault(
            canonical_key, frozenset(canonical_key.split())
        )
        if key in self.ambiguous_keys:
            return
        existing = self.canonical_by_key.get(key)
        if existing is not None and existing != canonical_key:
            self.ambiguous_keys.add(key)
            del self.canonical_by_key[key]
            return
        self.canonical_by_key[key] = canonical_key

    def resolve(self, key: str) -> str | None:
        return self.canonical_by_key.get(key)

    def ambiguity(self, tokens: set[str]) -> int:
        """How many declared objects this token set could stand for."""

        return sum(
            1 for declared in self.tokens_by_canonical.values() if tokens <= declared
        )


# "Environment Description:" lists one bullet per object; "Observed object
# attributes:" repeats the same names as executable_name/action_alias pairs.
# Every other section of the prompt also uses "- " bullets, hence the gating.
_ENTRY_BLOCKS = ("environment description:", "observed object attributes:")
_HEADER_RE = re.compile(r"^\S.*:\s*$")
_ENTRY_RE = re.compile(r"^-\s+(?P<name>.+?)\s*(?:\([^()]*\))?\s*$")
_ALIAS_RE = re.compile(r"^-?\s*action_alias:\s*(?P<alias>.+?)\s*$")
_EXECUTABLE_RE = re.compile(r"^-?\s*executable_name:\s*(?P<name>.+?)\s*$")


def build_vocabulary(prompt_text: str) -> Vocabulary:
    """Collect executable names and their aliases from an llm_input prompt."""

    vocabulary = Vocabulary()
    current: str | None = None
    in_block = False

    for line in str(prompt_text or "").splitlines():
        stripped = line.strip()
        if _HEADER_RE.match(line) and not stripped.startswith("-"):
            in_block = stripped.lower() in _ENTRY_BLOCKS
            current = None
            continue
        if not in_block or not stripped:
            continue

        alias_match = _ALIAS_RE.match(stripped)
        if alias_match:
            if current:
                vocabulary.register(alias_match.group("alias"), current)
            continue

        executable_match = _EXECUTABLE_RE.match(stripped)
        if executable_match:
            current = executable_match.group("name")
            vocabulary.register(current, current)
            continue

        if stripped.startswith("-"):
            entry_match = _ENTRY_RE.match(stripped)
            if entry_match:
                current = entry_match.group("name")
                vocabulary.register(current, current)
            continue

        # Any other indented attribute line (numeric_value, ...) is not a name.

    return vocabulary


def canonical_phrase(text: str, vocabulary: Vocabulary | None = None) -> str:
    """Canonical comparison key for one action parameter."""

    base, suffix = split_position_suffix(text)
    key = " ".join(canonical_tokens(base))
    if vocabulary is not None:
        key = vocabulary.resolve(key) or key
    return f"{key} {suffix}".strip() if suffix else key


def phrases_match(
    actual: str, expected: str, vocabulary: Vocabulary | None = None
) -> bool:
    """True when two parameter strings name the same thing."""

    actual_key = canonical_phrase(actual, vocabulary)
    expected_key = canonical_phrase(expected, vocabulary)
    if actual_key == expected_key:
        return True
    return _loose_match(actual_key, expected_key, vocabulary)


def _loose_match(
    actual_key: str, expected_key: str, vocabulary: Vocabulary | None
) -> bool:
    """Forgive a dropped descriptive word, nothing else.

    Only reached for phrases the vocabulary could not resolve -- chiefly the
    symbolic group-centre destination "center of the <count> <label>", which no
    object declares.
    """

    actual_base, actual_suffix = split_position_suffix(actual_key)
    expected_base, expected_suffix = split_position_suffix(expected_key)
    if actual_suffix != expected_suffix:
        return False

    actual_tokens = set(actual_base.split())
    expected_tokens = set(expected_base.split())
    if not actual_tokens or not expected_tokens:
        return False
    if actual_tokens == expected_tokens:
        return True

    if actual_tokens < expected_tokens:
        shorter, extra = actual_tokens, expected_tokens - actual_tokens
    elif expected_tokens < actual_tokens:
        shorter, extra = expected_tokens, actual_tokens - expected_tokens
    else:
        return False

    if any(token.isdigit() or token in SPATIAL_WORDS for token in extra):
        return False

    # Dropping a word is only safe while the shorter phrase still names at most
    # one declared object: "cube" must not match "red cube" when the table also
    # holds a blue one.
    if vocabulary is not None and vocabulary.ambiguity(shorter) > 1:
        return False
    return True


def plans_match(
    actual: Any, expected: Any, vocabulary: Vocabulary | None = None
) -> bool:
    """Compare two parsed action plans, matching parameter strings by sentence.

    Structure stays strict: same number of actions, in the same order, with the
    same keys and the same parameter count.
    """

    if actual == expected:
        return True
    return _values_match(actual, expected, vocabulary, None)


def _values_match(
    actual: Any, expected: Any, vocabulary: Vocabulary | None, key: str | None
) -> bool:
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return False
        return all(
            _values_match(a, e, vocabulary, key)
            for a, e in zip(actual, expected, strict=False)
        )
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            return False
        return all(
            _values_match(actual[k], expected[k], vocabulary, k) for k in expected
        )
    if isinstance(expected, str) and isinstance(actual, str):
        if key == "action":
            # A closed vocabulary the prompt lists verbatim: forgive case and
            # underscore noise only, never a different action.
            return normalize_text(actual) == normalize_text(expected)
        return phrases_match(actual, expected, vocabulary)
    return actual == expected
