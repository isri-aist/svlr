# SVLR RMBENCH good init patch

This patch restores final return-to-init for RMBench while using a measured RMBench neutral pose instead of the old real-Panda or identity-quaternion init.

Changes:
- `actions/RMBENCH_action.json` init pose is the measured RMBench step0 wrist-camera pose.
- `return_to_init_after_press=true`.
- `return_to_init_after_pick_and_place=true`.
- `z_max` is set to the neutral camera height to avoid flying out of the wrist-camera frame during `go_high`.

Neutral pose:
`[0.0, -0.209626218, 0.985244835, 0.531253938, -0.466658865, 0.466639370, 0.531268722]`
