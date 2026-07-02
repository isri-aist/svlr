# SVLR RMBench top-down press orientation patch

This patch fixes the press primitive orientation for RMBench.

Problem observed in the SAPIEN viewer:
- The gripper was parallel to the table during `press`.
- The previous `work_quaternion` was not a top-down press orientation.
- `xyz-only` kept the initial wrist orientation, which also left the gripper in the wrong pose.

What changes:
- Work waypoints (`go_high`, `go_press_contact`, `go_press_down`, pick/place waypoints) send XYZ + a top-down right-arm quaternion.
- `go_init` still sends the measured full init pose, so the wrist-camera view returns to the correct start/end pose.
- The top-down quaternion is RMBench's right-arm `top_down_little_left` convention:
  `[-0.353523, 0.61239, -0.353524, -0.61239]`.

Apply from the SVLR repo root:

```bash
cd ~/svlr-pr6
unzip -o ~/Downloads/svlr_rmbench_topdown_press_orientation_patch.zip
```

Expected RMBench log for work moves:

```text
SVLR action: {'pos_end_effector': [x, y, z, -0.353523, 0.61239, -0.353524, -0.61239]}
```

Expected final return:

```text
SVLR action: {'pos_end_effector': [0.0, -0.209626218, 0.985244835, 0.531253938, -0.466658865, 0.46663937, 0.531268722], 'gripper': 1.0}
```
