"""Make ``pytest`` runnable without the pixi activation PYTHONPATH.

The suite imports repo modules as ``src.*`` / ``actions.*`` / ``tools.*`` and a
few perception backends import ``sam2`` from the vendored Grounded-SAM-2 tree.
Both paths are inserted here so bare ``pytest`` behaves like the documented
``PYTHONPATH="third_party/Grounded-SAM-2:$PWD" python -m pytest`` invocation.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
GROUNDED_SAM2 = REPO_ROOT / "third_party" / "Grounded-SAM-2"

for path in (GROUNDED_SAM2, REPO_ROOT):
    entry = str(path)
    if path.exists() and entry not in sys.path:
        sys.path.insert(0, entry)

# Tests use a fixed camera/tool calibration, not the demo robot's live one
# (see tests/fixed_calibration.py).
from tests.fixed_calibration import use_test_calibration  # noqa: E402

use_test_calibration()
