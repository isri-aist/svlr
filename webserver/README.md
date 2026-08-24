# webserver

Robot-side HTTP servers that SVLR drives, and the API contract between them.

SVLR never talks to hardware directly: it speaks one small HTTP API, and anything that
implements it can be controlled. That keeps the robot's environment (ROS 2, vendor SDKs)
out of the SVLR environment entirely.

```
SVLR (repository root)                       robot machine
  main.py --http_server <ip> --port <port>
  controller/web_controller.py     --HTTP--> webserver/<your server>.py
  controller/camera.py                       hardware / ROS 2 / SDK
```

| Path | What it is |
|---|---|
| [ROBOT_SERVER_API.md](ROBOT_SERVER_API.md) | **The contract.** Every endpoint, payload and gotcha. Read this first. |
| [noop_server/](noop_server/) | Runnable reference implementation with no hardware, plus `smoke_test.py` to validate any server against the contract. |
| [pixi_panda_ros2/](pixi_panda_ros2/) | ROS 2 Jazzy + CRISP controllers environment for a real Franka Panda, and `crisp_panda_webserver.py`, the production implementation. |

## Bringing up a new robot

1. Read [ROBOT_SERVER_API.md](ROBOT_SERVER_API.md) — in particular that commands carry
   the quaternion as **wxyz** while `/robot_pose` publishes **xyzw**, and that
   `end_action` may only turn true once motion *and* gripper have settled.
2. Copy [noop_server/](noop_server/) and replace the four methods marked `NOOP`.
3. Validate: `python noop_server/smoke_test.py --base-url http://<robot>:<port>`.
4. Add an `actions/<ROBOT>_action.json` profile (init pose, gripper widths, clearances)
   and run `pixi run python main.py --robot_name <ROBOT> --http_server <ip> --port <port>`.
