# SVLR robot server HTTP API

This document is the contract between SVLR and any robot server. Implement it and
SVLR drives your robot without a single change on the SVLR side.

The client is [controller/web_controller.py](../controller/web_controller.py)
(`WebRobotController`) plus the RGB-D reader
[controller/camera.py](../controller/camera.py) (`RemoteRGBDFrameSource`). Those two
files are the normative reference; this document describes what they require.

Known implementations of this API:

| Server | Hardware | File |
|---|---|---|
| CRISP Panda | real Franka Panda + RealSense, ROS 2 Jazzy | [webserver/pixi_panda_ros2/crisp_panda_webserver.py](pixi_panda_ros2/crisp_panda_webserver.py) |
| Noop | none — reference skeleton | [webserver/noop_server/noop_robot_server.py](noop_server/noop_robot_server.py) |
| LeRobot / mock | SO-100 arm or a simulated one | [lerobot_webserver.py](../lerobot_webserver.py) |
| RMBench sim bridge | SAPIEN simulation | [benchmark/RMBENCH/policy/SVLR/deploy_policy.py](../benchmark/RMBENCH/policy/SVLR/deploy_policy.py) |

## Connecting SVLR to a server

```bash
pixi run python main.py --robot_name PANDA --http_server 192.168.0.100 --port 65500
```

`--http_server` + `--port` form the base URL (`http://<host>:<port>`). Every endpoint
below is relative to it. The camera defaults to `<base_url>/camera/rgbd`; point it at a
different machine with `--remote_rgbd_server http://<other-host>:8000/camera/rgbd`
(or `SVLR_REMOTE_RGBD_SERVER`) when the depth camera is not served by the arm server.

## Endpoint summary

| Method | Path | Required | Purpose |
|---|---|---|---|
| `POST` | `/send_action` | **yes** | Execute one waypoint / gripper command |
| `GET` | `/end_action` | **yes** | Has the last action finished? |
| `POST` | `/reset_end_action` | **yes** | Clear the completion flag |
| `GET` | `/robot_pose` | **yes** | Measured TCP pose |
| `GET` | `/camera/rgbd` | **yes**\* | Latest RGB(-D) frame |
| `GET` | `/status` | recommended | Debug snapshot + episode tracking |
| `POST` | `/stop` | recommended | Stop the episode / shut down |
| `GET` | `/instruction` | optional | Task string, benchmark harnesses only |
| `POST` | `/segment_entity` | legacy | Not called by the current client |

\* Not required when SVLR runs with `--use_camera_without_ros` (it then opens a local
`/dev/videoX` or RealSense device itself), or when `--remote_rgbd_server` points
elsewhere.

SVLR tolerates unknown extra JSON keys everywhere, so returning a richer payload than
specified is safe.

---

## POST /send_action

One action per request. SVLR sends a JSON **object** (the controller unwraps
single-element lists and JSON strings before posting — see
[controller/action_transport.py](../controller/action_transport.py)).

```json
{
  "pos_end_effector": [0.35, 0.0, 0.58, 1.0, 0.0, 0.0, 0.0],
  "gripper": 0.08
}
```

| Field | Type | Meaning |
|---|---|---|
| `pos_end_effector` | `[x, y, z, qw, qx, qy, qz]` | Target pose in the robot base frame. Metres, **quaternion is wxyz**. Optional. |
| `gripper` | float | Target opening in metres (`0.08` open / `0.0` closed for the Panda profile, from `actions/<ROBOT>_action.json`). Optional. |
| `episode_id` | int | Echoed from `/status` when the server publishes one. Ignore it if you do not run episodes. |

> **Quaternion order is not the same in both directions.** Commands carry **wxyz**;
> `/robot_pose` returns **xyzw**. This is deliberate and long-standing (see
> [tools/robot_tool.py:58](../tools/robot_tool.py#L58)); a server must not "fix" one
> side silently or every deprojected point rotates.

Either field may be absent:

* pose only — a motion waypoint, leave the gripper untouched;
* `gripper` only — open/close in place, **do not move the arm**;
* both — move, then actuate the gripper.

**Response**: any 2xx. `{"ok": true}` is the convention. An empty body is accepted for
backwards compatibility. Returning `{"ok": false, "detail": "..."}` (still 2xx) makes
SVLR treat the command as rejected and clear its duplicate-send gate, which is the right
answer for "busy executing a previous action".

**Semantics**

* Return immediately — execute asynchronously. SVLR polls `/end_action` for completion,
  and holds a 1 s HTTP timeout on this call.
* On accepting an action, set `end_action = false`; set it to `true` when the motion
  *and* the gripper have settled.
* SVLR suppresses byte-identical consecutive payloads, so a server never sees the same
  command twice in a row unless SVLR deliberately cleared the gate (manual UI moves).

## GET /end_action

```json
{"end_action": true}
```

`false` while executing, `true` once the last accepted action has fully settled. SVLR
polls this every 100 ms with a 1 s timeout, and treats any transport error as `false`.

Completion must mean *physically settled*: the CRISP server waits for the position error
to converge and for the gripper width to stabilise before flipping the flag, otherwise
the next waypoint is issued while the fingers are still moving.

## POST /reset_end_action

```json
{"ok": true}
```

Clears the flag. SVLR calls this after consuming a completion, and after a timeout, so a
stale `true` cannot make the following action look already finished.

## GET /robot_pose

```json
{"pose": [0.35, 0.0, 0.58, 0.0, 0.0, 0.0, 1.0]}
```

Exactly **seven finite floats** `[x, y, z, qx, qy, qz, qw]` — the *measured* TCP pose,
**quaternion xyzw**. Anything else (wrong length, `null`, non-finite) is rejected by
[controller/controller.py:93](../controller/controller.py#L93) and the perception step is
skipped.

This matters more than it looks: the camera is eye-in-hand, so this pose is what every
pixel is deprojected against. Serve the frame the calibration was done in
(`panda_hand_tcp` for the Panda profile), not the flange.

Called with a 0.2–1.0 s timeout before each observation.

## GET /camera/rgbd

The heaviest endpoint. One JSON object per frame:

```json
{
  "ok": true,
  "color_bgr_jpeg_b64": "...",
  "depth_npy_b64": "...",
  "world_xyz_npy_b64": null,
  "intrinsics": {"width": 640, "height": 480, "fx": 615.0, "fy": 615.0,
                 "ppx": 320.0, "ppy": 240.0, "model": "none",
                 "coeffs": [0.0, 0.0, 0.0, 0.0, 0.0]},
  "control_metadata": {},
  "camera_name": "panda_realsense",
  "timestamp_s": 1750000000.0
}
```

| Field | Required | Notes |
|---|---|---|
| `color_bgr_jpeg_b64` | **yes** | base64 JPEG, **BGR** channel order (what `cv2.imencode` produces). `rgb_jpeg_b64` is accepted as an alias. Missing ⇒ the read fails. |
| `depth_npy_b64` | strongly recommended | base64 of a `numpy.save` buffer holding an `HxW` float32 array **in metres**, aligned to the colour image. Millimetres are auto-detected (median > 10) and converted, but send metres. |
| `world_xyz_npy_b64` | optional | base64 `.npy` of `HxWx3` float32 world points, when the server can produce them more accurately than deprojection. |
| `intrinsics` | strongly recommended | Colour-stream intrinsics. Missing keys fall back to image size, `fx=fy=1.0`, principal point at the centre — which silently ruins metric geometry. |
| `vlm_color_bgr_jpeg_b64` | optional | Alternative render shown to the VLM only; geometry always uses `color_bgr_jpeg_b64`. |
| `control_metadata` | optional | Runtime control-frame geometry, see below. |
| `camera_name` | optional | Free-form label. |
| `ok` | optional | `false` makes the client raise and keep its previous frame; pair it with `detail`. |
| `placeholder` | optional | `true` marks a bootstrap frame that must never be cached — the client keeps polling and prefers any earlier real frame. |

Non-2xx or `ok: false` is not fatal: the client warns (at most every 2 s) and reuses the
last good frame. It also rate-limits itself to one HTTP read per `min_interval_s`
(0.12 s default), so serving frames from a background grab thread is enough.

### `control_metadata`

Use it when the pose your server *accepts* is not the TCP the geometry reasons about:

```json
{
  "command_frame": "panda_link8",
  "target_frame": "tcp",
  "command_to_tcp_local_m": [0.0, 0.0, 0.1034]
}
```

`command_to_tcp_local_m` is the TCP offset expressed in the command frame. SVLR subtracts
the rotated offset when building waypoints
([actions/shared_geometry_actions.py:270](../actions/shared_geometry_actions.py#L270)),
so the arm reaches the point that was seen. Omit the field (or send `{}`) when the
commanded frame *is* the TCP — the robot JSON's `command_to_tcp_local_m` is then used.

## GET /status

```json
{
  "ok": true,
  "mode": "my_robot",
  "end_action": false,
  "busy": false,
  "pose": [0.35, 0.0, 0.58, 0.0, 0.0, 0.0, 1.0],
  "action_count": 12,
  "last_error": ""
}
```

Free-form apart from the keys SVLR reads. A 1 s timeout applies; failures are non-fatal.

Episode-driven servers (benchmarks) additionally publish:

| Field | Effect on SVLR |
|---|---|
| `episode_id` (int) | Stamped onto every subsequent `/send_action` payload. A change mid-batch means "episode replaced" and the current batch is abandoned. |
| `done` / `success` / `stop_requested` (bool) | Any of them `true` ends the reasoning loop for the current episode. |
| `instruction` (str) | Task string, mirrored by `GET /instruction`. |

Omit all four on a plain robot server; SVLR then simply never stamps `episode_id`.

## POST /stop

```json
{"ok": true, "message": "shutting down"}
```

Called from the SVLR UI. A real-hardware server should stop motion, release resources and
exit; a benchmark bridge should end the current episode instead. Answer *before* tearing
down (the LeRobot server schedules the shutdown 100 ms later) or the client sees a
transport error.

## GET /instruction, POST /segment_entity

`GET /instruction` → `{"instruction": "put the red block in the box"}`, read only by
benchmark harnesses.

`POST /segment_entity` with `{"name": "red block"}` → `{"found": true, "name": "red block"}`
is legacy: perception now runs entirely inside SVLR and `WebRobotController` never calls
it. Implement it only for compatibility with older tooling.

---

## Implementation checklist

1. `/send_action` returns immediately; a worker thread executes and flips `end_action`
   **after** motion *and* gripper have settled.
2. Commands are wxyz, `/robot_pose` is xyzw.
3. Depth is float32 metres, `HxW`, aligned to the colour image, `numpy.save`-encoded.
4. Real intrinsics — the fallback silently produces wrong metric geometry.
5. Colour JPEG is BGR.
6. Grab camera frames in a background thread; `/camera/rgbd` only serves the newest one.
7. Reject a second action while busy with `{"ok": false, ...}` rather than queuing it.
8. Bind `0.0.0.0` when SVLR runs on another machine.

The noop server in [noop_server/](noop_server/) is a runnable skeleton of all of the
above with every hardware call replaced by a no-op.
