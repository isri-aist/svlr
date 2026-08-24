# Noop SVLR robot server

A complete, runnable implementation of [../ROBOT_SERVER_API.md](../ROBOT_SERVER_API.md)
with every hardware call replaced by a no-op. Two uses:

* **Run SVLR without a robot** — perception, LLM planning and action execution all run;
  the arm just never moves.
* **Start a new robot integration** — copy this directory, fill in the four methods
  marked `NOOP` in `NoopRobotService`, and the API contract is already satisfied.

## Run it

```bash
pixi run serve                          # http://0.0.0.0:65500
pixi run serve --action-duration 0.0    # no simulated motion time
python noop_robot_server.py --port 8000 --width 1280 --height 720 --no-depth
```

Then point SVLR at it from the repository root:

```bash
pixi run python main.py --robot_name PANDA --http_server 127.0.0.1 --port 65500
```

## Check a server against the contract

`smoke_test.py` exercises a server the way SVLR does and reports which rule was broken,
rather than failing somewhere deep in the SVLR pipeline. It works against *any*
implementation, not just this one:

```bash
pixi run smoke                                              # the noop server
python smoke_test.py --base-url http://192.168.0.100:65500  # your robot server
```

```
GET /robot_pose
  ok    pose has 7 values [x,y,z,qx,qy,qz,qw] (got 7)
  ok    quaternion is normalised (|q| = 1.0000)
POST /send_action -> GET /end_action -> POST /reset_end_action
  ok    /send_action returned without waiting for the motion
  ok    end_action turned true within 30s
GET /camera/rgbd
  ok    depth is in metres, not millimetres (median 0.500)
  ok    fx/fy look like real focal lengths in pixels (fx=640.0, fy=640.0)
```

Exit code is `0` when every check passes, `1` on a contract violation, `2` when the
server is unreachable.

## What "noop" replaces

| Method | Noop behaviour | Replace with |
|---|---|---|
| `execute_pose` | sleeps `--action-duration`, stores the pose | the motion command + a wait until the position error converges |
| `execute_gripper` | sleeps `--gripper-duration`, stores the width | open/close + a wait until the width stabilises (a grasped object stops the fingers early) |
| `robot_pose` | echoes the last commanded pose | a fresh read of the measured TCP pose |
| `synthetic_frame` | a BGR gradient + a flat depth plane | the newest frame from a background camera grab thread |

Everything else — the busy/`end_action` state machine, JSON encodings, quaternion
ordering, the intrinsics payload — is what a real server needs and should be kept.

The pieces that are wrong on purpose and *must* change for real hardware:

* `intrinsics` are invented (`fx = fy = image width`). Real metric geometry needs the
  actual colour-stream intrinsics.
* `control_metadata` is empty, which claims the commanded frame is the TCP. Publish the
  measured offset when your controller accepts a different frame (the flange, for
  instance).
* The synthetic frame contains nothing a VLM can identify, so object detection finds no
  entities. That is expected without a camera.

## Why a separate pixi environment

A robot server runs on the robot's machine, whose environment (ROS 2, vendor SDKs, a
different Python) has nothing to do with SVLR's. The only contract between the two is
HTTP, so this directory carries its own minimal `pixi.toml`
(`fastapi`, `uvicorn`, `numpy`, `opencv`, `requests`) rather than the repository
environment. [../pixi_panda_ros2/](../pixi_panda_ros2/) does the same for ROS 2 Jazzy.
