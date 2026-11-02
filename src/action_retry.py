"""Ask the LLM again when its answer cannot be executed as given."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional


@dataclass
class RetryResult:
    output: str
    executable: bool


def _problem(output: str, action_manager) -> Optional[str]:
    """Describe what is wrong with the LLM output, or None when it is usable."""
    json_problem = action_manager.invalid_action_json(output)
    if json_problem:
        return f"The LLM answer is not a valid action list: {json_problem}"
    unavailable = action_manager.unavailable_actions(output)
    if unavailable:
        return f"The LLM used unavailable action(s): {', '.join(unavailable)}"
    return None


def run_llm_with_retry(
    ask: Callable[[str], str], prompt: str, action_manager, retry: bool = True
) -> RetryResult:
    """Run ``ask(prompt)``; retry once if the answer is unusable.

    With ``retry=False`` the LLM is asked once; an unusable answer is reported
    and not executed.

    Unusable means invalid JSON (including a malformed offset) or an action the
    robot does not offer. Every problem is reported through
    ``action_manager.notify`` so the operator sees it in the UI. A second unusable
    answer is not executed: guessing on a real arm is worse than stopping.
    """
    output = ask(prompt)
    problem = _problem(output, action_manager)
    if problem is None:
        return RetryResult(output, True)

    if not retry:
        action_manager.notify(f"{problem}. Retry is off; nothing was executed.")
        return RetryResult(output, False)

    available = ", ".join(action_manager.robot_actions_name)
    action_manager.notify(f"{problem}. Retrying (available actions: {available}).")
    retry_prompt = (
        f"{prompt}\n\nYour previous answer was rejected. {problem}. "
        "Answer again with only one valid JSON array of objects with an "
        f'"action" and a "parameters" list, using only these action names: {available}.'
    )
    output = ask(retry_prompt)
    problem = _problem(output, action_manager)
    if problem is None:
        return RetryResult(output, True)

    action_manager.notify(
        f"Retry failed. {problem}. Nothing was executed; rephrase the command."
    )
    return RetryResult(output, False)
