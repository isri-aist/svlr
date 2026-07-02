# SVLR RMBench hybrid orientation patch

This patch keeps the final return-to-init behavior, but separates two orientations:

- `init_pose` quaternion: used only by `go_init`, so the robot/camera returns to the measured RMBench start pose.
- `work_quaternion`: used by all press/pick/place work waypoints, because the measured init quaternion is not reachable/stable near the button target in RMBench.

Why this is needed:

The previous good-init patch reused the init quaternion for every waypoint. In the logs, targets around `[x≈0.00048, y≈-0.1509, z=0.82]` stayed stuck at `ee_error≈0.073m` until max substeps. The old fixed RMBench work quaternion reached the same XYZ targets.

Apply from the SVLR repo root:

```bash
unzip -o ~/Downloads/svlr_rmbench_hybrid_orientation_patch.zip
```

Then run RMBench as before.
