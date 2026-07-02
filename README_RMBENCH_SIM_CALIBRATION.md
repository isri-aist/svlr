# SVLR ↔ RMBench simulation calibration patch

This patch keeps the real Panda/RealSense calibration untouched and adds a separate
`RMBENCH` robot profile for simulation.

Key idea:

- real robot: SVLR keeps using the normal `PANDA_action.json` + wrist-camera calibration.
- RMBench sim: the RMBench bridge sends `world_xyz_npy_b64`, a dense HxWx3 per-pixel
  point image already expressed in the SAPIEN/RMBench world frame.
- SVLR uses that dense world XYZ only when it is present. Otherwise it falls back to
  the old RGB-D intrinsics + `eye_to_hand` path.

Files changed:

- `controller/camera.py`: decodes optional `world_xyz_npy_b64` from `/camera/rgbd`.
- `main.py`: exposes the decoded world XYZ image to `RobotCamera` through `args`.
- `tools/robot_tool.py`: adds `pixel_to_sim_world_robot_pose(...)`.
- `src/entity.py`: uses the sim world pose when available; old path unchanged otherwise.
- `actions/RMBENCH_action.json`: simulation motion limits/home/gripper values.
- `actions/RMBENCH_actions.py`: same high-level primitives as Panda, but reading RMBENCH JSON.
- `run_svlr_rmbench.sh`: launches with `--robot_name RMBENCH`.

Run:

```bash
cd ~/svlr-pr6
bash run_svlr_rmbench.sh
```

In another terminal:

```bash
cd ~/RMBench/RMBench
bash script/run_eval_svlr.sh
```

Expected important logs:

- SVLR should use `robot_name RMBENCH`.
- RMBench `/camera/rgbd` should include `world_xyz_npy_b64`.
- SVLR low-level targets should have RMBench-scale z values around `0.9–1.3`, not `0.14`.
