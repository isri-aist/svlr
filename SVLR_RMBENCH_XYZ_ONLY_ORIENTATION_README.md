# SVLR RMBench XYZ-only work orientation patch

This patch keeps the RMBench init pose as a full 7D pose for reset/go_init, but makes normal work waypoints send XYZ only:

- press / pick / place / move_to: `pos_end_effector = [x, y, z]`
- go_init: `pos_end_effector = [x, y, z, qw, qx, qy, qz]`

The RMBench bridge preserves the current wrist quaternion when only XYZ is provided. This avoids forcing the init camera quaternion while pressing/picking, while still returning to the calibrated init pose at the end.

`press_position_offset_m` is added to `actions/RMBENCH_action.json` for small visual-servo style tuning of the press target in RMBench world coordinates. It defaults to `[0, 0, 0]`.

`eye_to_hand` remains in the JSON only as a legacy fallback. When `world_xyz_npy_b64` is provided by RMBench, object positions come from the simulation camera per-pixel world XYZ map and `eye_to_hand` is not used.
