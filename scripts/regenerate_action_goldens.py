"""Rewrite tests/goldens/action_sequences.json from the current source.

Run this ONLY from a commit that explicitly declares the behaviour change, and
say in the commit message which robot and which action moved. A golden edited by
a commit that did not declare the delta is a regression, not a re-baseline.

    python scripts/regenerate_action_goldens.py
    git diff tests/goldens/action_sequences.json   # review every changed number
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tests.fixed_calibration import use_test_calibration  # noqa: E402

use_test_calibration()

from tests.golden_actions import GOLDEN_PATH, collect_all  # noqa: E402


def main() -> None:
    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN_PATH.write_text(json.dumps(collect_all(), indent=2, sort_keys=True) + "\n")
    print(f"wrote {GOLDEN_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
