# Adding a robot

A **robot profile** is everything specific to one arm + gripper + camera combination. Adding a robot means writing a new robot profile. This guide covers the SVLR side:

- a robot JSON, `actions/<NAME>_action.json`,
- an Actions class, `actions/<NAME>_actions.py`,
- the camera calibration (`eye_in_hand` in the robot JSON),
- the prompt files for the actions the robot declares.

The robot side is a server that executes SVLR's commands. SVLR talks to it over HTTP; the contract is [webserver/ROBOT_SERVER_API.md](../webserver/ROBOT_SERVER_API.md). For the **example robot profile** (UR7e + Robotiq gripper + RealSense), that server is the bridge of [mc_svlr](https://github.com/isri-aist/mc_svlr), which forwards the commands to an mc_rtc controller. If you also use mc_svlr, read its [Adding a robot](https://github.com/isri-aist/mc_svlr/blob/main/docs/adding-a-robot.md) guide for the controller side.

Start from the UR7e profile (`actions/UR7e_action.json`, `actions/UR7e_actions.py`): it is the only one tested on hardware. The others are listed in the [README](../README.md#robot-profiles).

## How SVLR loads a profile

`--robot_name <NAME>` selects the profile. For loading, the name is case-sensitive and used as-is:

| What | Where | Loaded by |
| --- | --- | --- |
| Robot JSON | `actions/<NAME>_action.json` | `tools/read_json.py` (`read_robot_json`) |
| Actions class | class `<NAME>Actions` in module `actions/<NAME>_actions.py` | `actions/call_actions.py` (`call_robot_class`), with `importlib` |

There is no registry: adding the two files is enough. If the import fails, `call_robot_class` prints an error and returns `None`.

Avoid the names `RMBENCH` and `PANDA` in any letter case: some code paths check for them (see [Special cases](#special-cases-rmbench-and-panda)).

## Robot JSON

### Minimal set

The SO100 and UR10 profiles use only these fields. They are enough for a robot whose Actions class extends the plain `RobotActions` base (see [Actions class](#actions-class)):

```json
{
  "robot_name": "MYARM",
  "description": "Short description of the robot",
  "init_pose": {
    "pos_end_effector": [0.33, 0.6, 0.47, 0.01, 0.78, -0.63, 0.01],
    "gripper": 220
  },
  "gripper": {"open": 30, "close": 220},
  "eye_to_hand": {"dx": 0.0, "dy": 0.0, "dz": 0.0, "depth": 0.62},
  "actions": [
    {
      "name": "pick_and_place",
      "program": "MYARM_pick_place",
      "description": "Picks up an object and places it next to another one.",
      "parameters": [
        {
          "type": "array of two strings",
          "description": "[object to pick name, destination object name]",
          "required": true
        }
      ]
    }
  ]
}
```

| Field | Meaning |
| --- | --- |
| `robot_name` | Must equal `<NAME>`. |
| `description` | Free text. |
| `init_pose.pos_end_effector` | Home pose of the commanded frame in the robot base frame: `[x, y, z, qw, qx, qy, qz]` in metres. The quaternion is **wxyz**, like every command sent to the robot server (`GET /robot_pose` returns xyzw; see `webserver/ROBOT_SERVER_API.md`). The camera image taken here is the home view, in which directions in user commands (`left`, `forward`, ...) are read. |
| `init_pose.gripper` | Gripper command at the home pose. |
| `gripper.open`, `gripper.close` | Gripper commands, in whatever unit your robot server expects (metres of opening for UR7e, raw Robotiq counts for UR10). |
| `eye_to_hand.depth` | Fallback camera-to-table distance in metres, used only when no depth image is available. `dx`, `dy` and `dz` are not read by the current code. |
| `actions` | The actions the LLM may use. `name` is the method called on the Actions class and the name of the prompt file. `description` and `parameters` are shown to the LLM, so write them for it. `program` is not read by the current code. |

`rot_mat` (in SO100, PANDA and RMBENCH) is not read by the current code either.

### Full set

The UR7e profile adds the fields below. All of them are optional: the column "Default" is the value used when the field is missing. The command frame, geometry and motion policy fields are read by `SharedGeometryActions._load_common_config` (`actions/shared_geometry_actions.py`), so they only apply to profiles built on it. The camera and placement fields are read by `tools/robot_tool.py` and `src/action.py` for every profile.

**Camera and depth**

| Field | Default | Meaning |
| --- | --- | --- |
| `eye_in_hand` | none | Camera calibration, see [`eye_in_hand`](#eye_in_hand). Without it, objects cannot be placed in the robot frame from a wrist camera. |
| `depth_world_xyz.enabled` | `false` | Reproject the depth image into robot-base XYZ, one point per pixel. Needs `eye_in_hand` and a depth camera. |
| `depth_world_xyz.min_range_m`, `max_range_m` | `0.05`, `1.5` | Depth outside this range is ignored. |

**Command frame and reach**

| Field | Default | Meaning |
| --- | --- | --- |
| `command_to_tcp_local_m` | `[0, 0, 0]` | Position of the TCP (between the fingertips) in the commanded frame. SVLR plans TCP positions and converts them to commanded positions with this vector. UR7e: `[0, 0, 0.22]`. A value in the robot server's runtime control metadata overrides this one. |
| `high_z_m` | `z_max`, else `init_pose` z | Height of the "high" waypoints above an object. |
| `command_z_bounds_m.min`, `.max` | no clamping | Every commanded z is clamped to this range. `max` defaults to the `init_pose` z. |

**Pick, place and press geometry** (metres)

| Field | Default | Meaning |
| --- | --- | --- |
| `place_approach_height_m` | `0.08` | Approach height above a placement point. |
| `pick_tcp_clearance_m` | `0.0` | Extra TCP height at the low grasp waypoint. |
| `place_tcp_clearance_m` | `0.0` | Extra TCP height at the release point. |
| `affordance_place_clearance_m` | `0.003` | Gap between a held object and the surface it is released on. |
| `affordance_transport_clearance_m` | `0.03` | Gap above obstacles while carrying an object. |
| `press_contact_offset_m` | `0.020` | Height above a button where pressing starts. |
| `press_depth_m` | `0.035` | How far a press goes down. |
| `press_position_offset_m` | `[0, 0, 0]` | Fixed correction added to a button position. |
| `grasp_affordance_geometry` | none | Finger geometry (`max_opening_m`, `finger_closing_thickness_m`, `finger_tangent_width_m`, `finger_length_m`, `tcp_to_fingertip_m`) used to score grasp points on the depth image. Read by `src/grasp_affordance.py`. |

**Placement** (read by `src/action.py`)

| Field | Default | Meaning |
| --- | --- | --- |
| `default_offset_cm` | none | Distance used for vague amounts ("a bit"). Without it, such commands are refused. |
| `obstacle_clearance_m.left_right`, `.forward_back` | `0.025` | Minimum gap between a placed object and every other object. |
| `workspace_bounds_m` | the RMBench table | `{"x": [min, max], "y": [min, max]}` in the robot base frame: where objects may be placed. Set it for a real robot; the default is the RMBench simulated table. |
| `table_depth_tolerance_m` | `0.01` | How far the depth at a placement point may be from the expected table height before the placement is refused. |

**Motion policy** (booleans)

| Field | Default | Meaning |
| --- | --- | --- |
| `open_gripper_before_pick` | `false` | Open the gripper before descending on an object. |
| `hold_after_pick_up` | `false` | `pick_up` keeps holding the object, and a later `place` releases it. UR7e uses this. |
| `return_to_init_after_press` | `false` | Go home after `press`. |
| `return_to_init_after_pick_and_place` | `false` | Go home after `pick_and_place`. |
| `return_to_init_end_of_batch` | `false` | Go home once after the whole action batch. The UR7e profile leaves it `false`, because mc_svlr returns home itself at the end of a batch. |
| `press_open_gripper_at_contact` | `false` | Open the gripper at contact during a press (simulation only). |
| `validate_place_release_z` | `false` | Before any motion, refuse a pick and place when the picked object has no reliable height or the release height is outside `command_z_bounds_m`. |
| `use_symbolic_placement_surface_z` | `true` | When placing on a remembered object pose, set the release height from that object's recorded support surface plus the held object's height. |

## Actions class

The class turns each action of the LLM plan into commands for the robot server. Two bases exist:

- **`SharedGeometryActions`** (`actions/shared_geometry_actions.py`), used by UR7e, PANDA and RMBENCH. It implements `pick_up`, `place`, `pick_and_place` and `press` with depth-based placement geometry, and reads every tunable from the robot JSON. A new profile on this base is usually just the constructor:

  ```python
  from tools.read_json import read_robot_json
  from actions.shared_geometry_actions import SharedGeometryActions


  class MYARMActions(SharedGeometryActions):
      def __init__(self):
          super().__init__()
          self.robot_name = "MYARM"
          self._load_common_config(read_robot_json("MYARM"))
  ```

- **`RobotActions`** (`actions/robot_actions.py`), used by SO100 and UR10. You write every action and waypoint yourself, with the minimal JSON. See `actions/UR10_actions.py`.

How an action runs (`RobotActions.execute`):

1. The LLM outputs `{"action": "<name>", "parameters": [...]}`. SVLR checks that `<name>` is in the JSON `actions` list and that the class has a method `<name>`.
2. The method is called with the detected objects (`src.entity.Entity`, with `robot_frame_pos` in the robot base frame) named in `parameters`. It returns a list of steps, each `{"function": "<f>", "params": [...]}`.
3. Each step calls `low_level_<f>(*params)`, which returns the commands sent to the robot server: a list of dicts with `pos_end_effector` (`[x, y, z, qw, qx, qy, qz]`, omit it for a gripper-only command) and/or `gripper`. See `webserver/ROBOT_SERVER_API.md` for the payload the server receives.

To add an action: add it to the JSON `actions` list, add a method with the same name, and add a prompt file (next section). `pick_up` and `place` are also handled in `src/action.py` (held object, offsets), so reuse those names only with the same meaning.

## `eye_in_hand`

The camera is mounted on the arm. `eye_in_hand` gives the pose of the camera optical frame in the frame of the pose returned by the robot server's `GET /robot_pose` (the flange or tool frame). SVLR computes `T_base_camera = T_base_tool @ T_tool_camera` from the live pose (`tools/robot_tool.py`, `_base_from_camera_matrix`).

```json
"eye_in_hand": {
  "camera_frame": "camera_color_optical_frame",
  "translation": {"x": 0.01449, "y": 0.06966, "z": 0.01872},
  "rotation": {"x": 0.017431, "y": -0.011319, "z": 0.999784, "w": 0.000988},
  "offset": {"x": 0.0, "y": 0.0, "z": 0.0}
}
```

| Field | Meaning |
| --- | --- |
| `translation` | Camera position in the tool frame, metres. |
| `rotation` | Camera orientation in the tool frame, quaternion with named components. |
| `offset` | Manual correction added in the robot base frame after the transform, for a small systematic error. Keep it zero if the calibration is good. |
| `camera_frame` | Name of the camera frame, for reference. |

Use any hand-eye calibration tool (for example [easy_handeye2](https://github.com/marcoesposito1988/easy_handeye2) or OpenCV's `calibrateHandEye`) and write its camera-to-tool result here. The tool frame must be the one `GET /robot_pose` reports.

The camera intrinsics come from the camera at runtime when it provides them (RealSense), else from `calibration.yaml` at the repository root.

## Prompt files

| File | Used for |
| --- | --- |
| `actions/prompts/<action name>.md` | Planning rules and examples for one action, added to the LLM prompt for each action the robot declares, in declared order. Missing file: only the JSON `description` is used. Existing files: `pick_and_place.md`, `pick_up.md`, `place.md`, `press.md`. |
| `llm_prompt.json` | LLM system prompt per `--llm_name`; the `default` entry is used for any other model. |
| `--candidate-refinement-prompt-file` | Optional VLM prompt for candidate region refinement. mc_svlr's UR7e launch script passes `config/ur7e_candidate_region_prompt.txt`. |
| `--vlm_candidate_objects_file`, `--vlm_candidate_guidance_file` | Optional object list and guidance for the VLM. Off by default (`--vlm_object_preset none`). |

## Special cases: RMBENCH and PANDA

Some code paths check the profile name directly, mostly ignoring letter case (`rmbench` also matches). They are listed here as they stand; a new profile does not trigger them unless it uses one of these names.

`robot_name == "RMBENCH"`:

- `main.py`: closed-loop mode, where SVLR repeats VLM, LLM and actions up to `--rmbench-max-cycles` times in one episode and waits for each batch up to `--rmbench-batch-timeout-seconds`.
- `control_loop.py`: `--vlm_object_preset auto` selects the RMBench object list and guidance (`config/rmbench_vlm_objects.txt`, `config/rmbench_vlm_guidance.txt`).
- `src/perception_backends.py`: the `auto` segmentation backend selects Grounded-SAM-2 (also with `--simulation`).
- `src/perception.py`: the pick marker drawn in the UI uses the grasp affordance point.
- The bridge sends a dense world-XYZ image instead of a depth image, so RMBENCH needs no `eye_in_hand`.

Not name-checked, but RMBench-specific: when `workspace_bounds_m` is missing, every profile gets the RMBench table as its workspace, and the Gradio endpoints `reset_episode` and `configure_perception_labo` exist for the RMBench driver.

`robot_name == "PANDA"`:

- `src/perception.py`: the pick marker drawn in the UI is clamped to `z_min` (default `-0.07`) and skips the top-surface adjustment.

## Checklist

1. Copy `actions/UR7e_action.json` to `actions/<NAME>_action.json` and set `robot_name`, `init_pose`, `gripper`, `eye_in_hand`, `command_to_tcp_local_m`, `command_z_bounds_m` and `workspace_bounds_m`.
2. Copy `actions/UR7e_actions.py` to `actions/<NAME>_actions.py`, rename the class to `<NAME>Actions`, and change the two `"UR7e"` strings.
3. Write or reuse a robot server that implements `webserver/ROBOT_SERVER_API.md` (mc_svlr for an mc_rtc controller).
4. Run `python main.py --robot_name <NAME> --http_server <server-ip> --port <port>` and test the actions one at a time, from the home pose.
