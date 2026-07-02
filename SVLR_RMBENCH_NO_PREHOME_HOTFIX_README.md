# SVLR RMBench no-prehome hotfix

Purpose: keep real Panda calibration untouched, but make the `RMBENCH` simulation profile return to the actual RMBench start pose instead of a high fake home pose.

Changes:
- `actions/RMBENCH_action.json` init pose set to approximately RMBench Franka start: `[0.0, -0.2096, 0.9852, ...]`.
- Added `z_max: 1.08` for safe waypoints, separate from init pose.
- `actions/RMBENCH_actions.py` reads `z_max` from JSON when present.

Run:

```bash
cd ~/svlr-pr6
bash run_svlr_rmbench.sh
```
