import argparse
import json
import math
import os
import queue
import threading
import time
import warnings

from controller.controller import Controller

os.environ["TORCH_CUDNN_SDPA_ENABLED"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import cv2
import gradio as gr
import numpy as np

from control_loop import ControlLoop

from transformers import logging

logging.set_verbosity_error()

RMBENCH_DEFAULT_MAX_CYCLES = 12
RMBENCH_DEFAULT_BATCH_TIMEOUT_SECONDS = 300.0

# Manual (non-LLM) moves driven from the Gradio UI. A clicked point sits on the
# surface of whatever the operator aimed at, so the TCP is sent above it by
# default rather than into it; the offset is editable in the interface.
MANUAL_MOVE_DEFAULT_Z_OFFSET_M = 0.05
MANUAL_MOVE_TIMEOUT_SECONDS = 30.0

# Middle mouse click = Run SVLR, a backup for the USB microphone's MUTE button
# (src/mic_button.py). Run by the browser on page load; also stops the middle
# button's autoscroll, paste and open-in-new-tab.
MIDDLE_CLICK_RUN_JS = """
() => {
  if (window.svlrMiddleClickInstalled) return;
  window.svlrMiddleClickInstalled = true;
  const block = (e) => {
    if (e.button === 1) e.preventDefault();
  };
  document.addEventListener("mousedown", block, true);
  document.addEventListener("auxclick", block, true);
  document.addEventListener("mouseup", (e) => {
    if (e.button !== 1) return;
    e.preventDefault();
    document.querySelector("#run-svlr-btn")?.click();
  }, true);
  console.info("[svlr] middle click = Run SVLR");
}
"""


class SVLR:
    """Scalable Visual Language Robotics (SVLR) Interface"""

    def __init__(self, args):
        self.args = args
        self.camera_device = args.camera_device

        self.perception_pipeline_is_running = False
        self.frequency = 40.0  # Hz
        self.time_step = 1.0 / self.frequency

        self.user_prompt = ""
        self.last_user_prompt = ""
        self.llm_output = ""
        self.final_action = []
        self.last_final_action = {}
        self.vlm_output = ""
        self.objects_found = ""
        self.camera_frame = None
        self.vlm_camera_frame = None
        self.frame_with_masks_and_centers = None
        self.depth_image_m = None
        self.depth_frame = None
        self.camera_intrinsics = None
        self.camera_world_xyz_image_m = None
        self.camera_control_metadata = {}
        self.action_progress = ""
        self.demo = None
        self.perception_debug = []
        self.depth_temporal_window = 5
        self._depth_history = []
        self.session_episode_id = 0
        self.debug_rgbd_perception = bool(
            getattr(self.args, "debug_rgbd_perception", False)
        )
        self.manual_control_enabled = bool(
            getattr(self.args, "enable_manual_control", False)
        )
        self.voice_command_enabled = bool(
            getattr(self.args, "enable_voice_command", False)
        )
        self.voice_auto_run = bool(getattr(self.args, "voice_auto_run", False))
        self.speech_transcriber = None
        if self.voice_command_enabled:
            from src.speech import SpeechTranscriber

            self.speech_transcriber = SpeechTranscriber(
                model_size=getattr(self.args, "voice_model", "medium"),
                language=getattr(self.args, "voice_language", None),
                translate=bool(getattr(self.args, "voice_translate", False)),
            )
        # USB microphone MUTE button (src/mic_button.py): the listener thread
        # emits events, _mic_event_loop transcribes them, and the Gradio timer
        # (poll_mic_events) shows the results.
        self.mic_listener = None
        self._mic_ui_events = queue.Queue()
        self._mic_status = "idle"
        self._mic_transcript_pending = False
        if self.voice_command_enabled and getattr(self.args, "voice_mic_button", False):
            from src.mic_button import MicButtonListener

            self.mic_listener = MicButtonListener(self.args.voice_mic_device)
            self.mic_listener.start()
            threading.Thread(
                target=self._mic_event_loop, name="mic-events", daemon=True
            ).start()
        self.rmbench_max_cycles = int(
            getattr(
                self.args,
                "rmbench_max_cycles",
                RMBENCH_DEFAULT_MAX_CYCLES,
            )
        )
        self.rmbench_batch_timeout_seconds = float(
            getattr(
                self.args,
                "rmbench_batch_timeout_seconds",
                RMBENCH_DEFAULT_BATCH_TIMEOUT_SECONDS,
            )
        )
        self.rmbench_closed_loop = (
            str(getattr(self.args, "robot_name", "")).upper() == "RMBENCH"
            and getattr(self.args, "http_server", None) is not None
            and self.rmbench_max_cycles > 1
        )
        self._rmbench_batch_event = threading.Event()
        self._rmbench_loop_lock = threading.Lock()
        self._rmbench_reasoning_cycles = 0
        self._rmbench_rejected_outputs = []

        self.simulation_mode = False
        self.ros_controller_mode = False
        self.web_controller_mode = False
        self._simulation_depth_probe = None

        # Which lateral action-point estimator this run uses. Printed at startup
        # because the choice is invisible in the rest of the log yet changes
        # every action point, so an ablation log has to say which one produced
        # it. The depth band falls back to the top band per estimate when no
        # band is found; that fallback warns separately.
        if getattr(self.args, "depth_histogram_action_point", False):
            print(
                "[action point] estimator: depth histogram (default; "
                "--no-depth-histogram-action-point for top band)"
            )
        else:
            print(
                "[action point] estimator: top band "
                "(SVLR_DEPTH_HISTOGRAM_ACTION_POINT=0)"
            )

        # Manual control lets the operator command the arm outside the planner,
        # so a run's log has to say whether that was even possible.
        if self.manual_control_enabled:
            print(
                "[manual control] click-to-move and home reset enabled "
                "(SVLR_ENABLE_MANUAL_CONTROL=1)"
            )

        if self.args.simulation:
            self.simulation_mode = True
        elif self.args.ros_publisher and self.args.ros_subscriber:
            self.ros_controller_mode = True
        elif self.args.http_server is not None:
            self.web_controller_mode = True
        else:
            print("""
            Please provide either:
            --simulation to run in simulation mode, or
            --server to run in web server mode, or
            --ros_publisher and --ros_subscriber to run with ROS2.
            """)
            return

        self.node = None
        repo_root = os.path.dirname(os.path.abspath(__file__))
        simulation_image_path = os.path.join(
            repo_root,
            "pictures",
            self.args.simulation_image_file,
        )
        simulation_depth_path = (
            os.path.join(repo_root, "pictures", self.args.simulation_depth_file)
            if self.args.simulation_depth_file
            else ""
        )

        if self.simulation_mode:
            from controller.simulation_controller import SimulationController

            print("Running in simulation mode")
            robot_controller = SimulationController(
                camera_device=self.args.camera_device,
                camera_width=self.args.camera_width,
                camera_height=self.args.camera_height,
                use_camera=self.args.use_camera_in_simulation,
                use_depth_camera=self.args.use_depth_camera,
                realsense_serial=self.args.realsense_serial,
                simulation_image_path=simulation_image_path,
                simulation_depth_path=simulation_depth_path,
                simulation_intrinsics=_parse_simulation_intrinsics(
                    self.args.simulation_intrinsics
                ),
                calibration_path=os.path.join(repo_root, "calibration.yaml"),
            )
        elif self.ros_controller_mode:
            from controller.ros_controller import RosRobotController

            print("Running in ROS2 controller mode")
            robot_controller = RosRobotController(
                pub_topic=self.args.ros_publisher,
                sub_topic=self.args.ros_subscriber,
                camera_topic=self.args.camera_topic,
                robot_name=self.args.robot_name,
                camera_device=self.args.camera_device,
                camera_width=self.args.camera_width,
                camera_height=self.args.camera_height,
                use_camera_without_ros=self.args.use_camera_without_ros,
                use_depth_camera=self.args.use_depth_camera,
                realsense_serial=self.args.realsense_serial,
            )
            self.node = robot_controller
        elif self.web_controller_mode:
            from controller.web_controller import WebRobotController

            print("Running in web controller mode")
            robot_controller = WebRobotController(
                base_url=f"http://{self.args.http_server}:{self.args.port}",
                camera_device=self.args.camera_device,
                camera_width=self.args.camera_width,
                camera_height=self.args.camera_height,
                use_local_camera=self.args.use_camera_without_ros,
                use_depth_camera=self.args.use_depth_camera,
                realsense_serial=self.args.realsense_serial,
                remote_rgbd_server=self.args.remote_rgbd_server,
                remote_rgbd_timeout=self.args.remote_rgbd_timeout,
                remote_rgbd_min_interval=self.args.remote_rgbd_min_interval,
            )
        else:
            print(
                "Please provide either --simulation or --server or --ros_publisher and --ros_subscriber arguments"
            )
            return

        self.camera_controller = robot_controller

        # Init ControlLoop
        self.controller = ControlLoop(self.args, node=self.node)

        if self.args.disable_startup_init_pose:
            print("Startup init_pose disabled by --disable-startup-init-pose")
        else:
            self._send_init_pose_on_startup(robot_controller)

        self.robot_controller = Controller(
            self.controller,
            robot_controller=robot_controller,
            batch_completion_callback=(
                self._rmbench_batch_event.set if self.rmbench_closed_loop else None
            ),
        )
        if self.rmbench_closed_loop:
            print(
                "[closed-loop] RMBench enabled "
                f"max_cycles={self.rmbench_max_cycles} "
                f"batch_timeout={self.rmbench_batch_timeout_seconds:.1f}s"
            )

    # -------------------------
    # Backend functions
    # -------------------------

    def _build_init_pose_action(self):
        """Build the startup init action from the selected robot JSON."""
        robot_info = self.controller.robot_info
        init_pose = robot_info.get("init_pose", {})
        pos_end_effector = init_pose.get("pos_end_effector")

        if pos_end_effector is None:
            print("No init_pose.pos_end_effector found in robot JSON; skipping init.")
            return None

        action = {"pos_end_effector": list(pos_end_effector)}

        if "gripper" in init_pose:
            action["gripper"] = init_pose["gripper"]
        elif "open" in robot_info.get("gripper", {}):
            action["gripper"] = robot_info["gripper"]["open"]

        return [action]

    def _spin_robot_controller_once(self, robot_controller, timeout_sec: float):
        """Give transport-specific controllers a chance to receive end_action."""
        if self.ros_controller_mode:
            try:
                import rclpy

                rclpy.spin_once(robot_controller, timeout_sec=timeout_sec)
                return
            except Exception as exc:
                print(f"ROS spin during startup init failed: {exc}")

        time.sleep(timeout_sec)

    def _wait_for_end_action(
        self, robot_controller, description, timeout_s: float = 30.0
    ):
        """Consume one completion signal so it cannot leak into the next action.

        Used by every command SVLR sends outside the control loop (the startup
        init pose and the manual UI moves). The flag is reset on timeout too:
        a stale True would otherwise make the following action look finished
        before the robot has moved.
        """
        deadline = time.monotonic() + timeout_s
        poll_interval_s = 0.1

        while time.monotonic() < deadline:
            if robot_controller.end_action_received():
                robot_controller.reset_end_action()
                print(f"{description} completed")
                return True
            self._spin_robot_controller_once(robot_controller, poll_interval_s)

        robot_controller.reset_end_action()
        print(f"{description} completion not received before timeout; continuing")
        return False

    def _wait_for_startup_init_done(self, robot_controller, timeout_s: float = 30.0):
        """Consume the startup init completion signal before normal actions start."""
        return self._wait_for_end_action(
            robot_controller, "Startup init_pose", timeout_s=timeout_s
        )

    def _send_init_pose_on_startup(self, robot_controller):
        """Send the configured init pose once when SVLR starts.

        The command is built from the active robot JSON, so this remains generic
        across UR10, SO100, PANDA, and future robots with an init_pose entry.
        The completion signal is consumed here so the first user action cannot
        accidentally reuse the startup /end_action flag.
        """
        if self.simulation_mode:
            return

        init_action = self._build_init_pose_action()
        if init_action is None:
            return

        print(f"Sending {self.args.robot_name} init_pose on SVLR startup")
        try:
            robot_controller.reset_end_action()
            result = robot_controller.send_actions(init_action)
            if isinstance(result, dict) and result.get("ok") is False:
                print(f"Failed to send startup init_pose: {result.get('error')}")
                robot_controller.reset_end_action()
                return
            self._wait_for_startup_init_done(robot_controller)
        except Exception as exc:
            robot_controller.reset_end_action()
            print(f"Failed to send startup init_pose: {exc}")

    # -------------------------
    # Manual robot control (Gradio click-to-move and home button)
    # -------------------------

    def _manual_control_blocked_reason(self):
        """Why a manual command must not be sent right now, or None."""
        if not self.manual_control_enabled:
            # Checked here as well as in the layout so no code path can command
            # the arm on a deployment that never asked for manual control.
            return "manual control is disabled (--enable-manual-control)"
        if self.perception_pipeline_is_running:
            return "perception is running"
        if self.robot_controller.language_pipeline_has_run:
            return "an LLM action batch is still running"
        if not self.robot_controller.robot_is_idle:
            return "the robot is busy"
        return None

    def _robot_action_class(self):
        action_manager = getattr(self.controller, "action", None)
        return getattr(action_manager, "robot_action_class", None)

    def _depth_at_pixel(self, pixel, radius: int = 3):
        """Median valid depth in a small window, in metres, or None."""
        depth = self.depth_image_m
        if depth is None:
            return None
        depth = np.asarray(depth, dtype=np.float32)
        if depth.ndim != 2 or depth.size == 0:
            return None
        height, width = depth.shape
        u, v = int(round(float(pixel[0]))), int(round(float(pixel[1])))
        if not (0 <= u < width and 0 <= v < height):
            return None
        window = depth[
            max(0, v - radius) : min(height, v + radius + 1),
            max(0, u - radius) : min(width, u + radius + 1),
        ]
        valid = window[np.isfinite(window) & (window > 0.0)]
        if valid.size == 0:
            return None
        return float(np.median(valid))

    def _world_point_at_pixel(self, pixel):
        """Robot-frame XYZ under an RGB pixel, plus the estimator that found it.

        The dense world-XYZ path is the same one perception uses for action
        points, so a clicked point and a detected object are placed by identical
        geometry. Single-pixel deprojection is the fallback for setups without
        a dense cloud; it carries the usual perspective bias.
        """
        camera = getattr(self.controller.perception, "robot_camera", None)
        if camera is None:
            return None, "camera geometry is unavailable"

        try:
            pose = camera.pixel_to_sim_world_robot_pose(list(pixel))
        except Exception as exc:
            print(f"[click-to-move] dense world XYZ failed: {exc}")
            pose = None
        if pose is not None:
            values = [float(value) for value in pose[:3]]
            if np.isfinite(values).all():
                return values, "dense world XYZ"

        depth_m = self._depth_at_pixel(pixel)
        if depth_m is None:
            return None, "no valid depth under this pixel"
        try:
            pose = camera.pixel_to_robot(list(pixel), projection_depth_m=depth_m)
        except Exception as exc:
            return None, f"deprojection failed ({type(exc).__name__}: {exc})"
        values = [float(value) for value in pose[:3]]
        if not np.isfinite(values).all():
            return None, "deprojection produced a non-finite point"
        return values, f"single-pixel depth {depth_m:.3f} m"

    def _manual_move_action(self, world_xyz, z_offset_m):
        """Waypoint for a manual move, using the robot's own command geometry."""
        robot_actions = self._robot_action_class()
        builder = getattr(robot_actions, "low_level_go_world_point", None)
        if callable(builder):
            return builder(world_xyz, tcp_z_offset_m=z_offset_m)

        # Robot profiles without the shared geometry (UR10, SO100) have no
        # command-frame conversion, so the clicked point is commanded directly
        # with the calibrated orientation.
        init_pose = self.controller.robot_info["init_pose"]["pos_end_effector"]
        return [
            {
                "pos_end_effector": [
                    float(world_xyz[0]),
                    float(world_xyz[1]),
                    float(world_xyz[2]) + float(z_offset_m),
                    *[float(value) for value in init_pose[3:]],
                ]
            }
        ]

    def _send_manual_action(self, action, description):
        """Send one action outside the control loop and wait for its completion."""
        clear_gate = getattr(self.camera_controller, "clear_action_send_gate", None)
        if callable(clear_gate):
            # Two identical manual commands in a row are a legitimate request
            # (click the same point twice), not the duplicate resend the gate
            # exists to suppress.
            clear_gate()

        try:
            self.camera_controller.reset_end_action()
            result = self.camera_controller.send_actions(action)
        except Exception as exc:
            self.camera_controller.reset_end_action()
            return False, f"{type(exc).__name__}: {exc}"

        if isinstance(result, dict) and result.get("ok") is False:
            self.camera_controller.reset_end_action()
            return False, str(result.get("error", "robot rejected the command"))

        completed = self._wait_for_end_action(
            self.camera_controller,
            description,
            timeout_s=MANUAL_MOVE_TIMEOUT_SECONDS,
        )
        return True, "completed" if completed else "sent (no completion signal)"

    def _prepare_manual_observation(self):
        """Refresh the pose and frame a click is interpreted against."""
        if not self.simulation_mode and not self.robot_controller.refresh_robot_pose(
            timeout_sec=1.0
        ):
            # The camera is eye-in-hand: without the current TCP pose every
            # pixel would be projected from wherever the arm was last seen.
            return "a fresh robot pose could not be obtained"
        if not self._refresh_camera_frame_once():
            return "no camera frame is available"
        return None

    def move_to_clicked_pixel(self, enabled, z_offset_m, evt: gr.SelectData):
        """Send the TCP to the 3D point under a clicked RGB pixel."""
        if not enabled:
            return "Click-to-move is disabled. Tick the checkbox to arm it."

        pixel = getattr(evt, "index", None)
        if pixel is None or len(pixel) < 2:
            return "No pixel coordinates in this click."

        blocked = self._manual_control_blocked_reason()
        if blocked:
            return f"Click-to-move refused: {blocked}."

        try:
            offset_m = float(z_offset_m)
        except (TypeError, ValueError):
            offset_m = MANUAL_MOVE_DEFAULT_Z_OFFSET_M
        if not math.isfinite(offset_m):
            offset_m = MANUAL_MOVE_DEFAULT_Z_OFFSET_M

        observation_error = self._prepare_manual_observation()
        if observation_error:
            return f"Click-to-move refused: {observation_error}."

        world_xyz, source = self._world_point_at_pixel(pixel)
        if world_xyz is None:
            return (
                f"No 3D point for pixel ({int(pixel[0])}, {int(pixel[1])}): {source}."
            )

        action = self._manual_move_action(world_xyz, offset_m)
        command = action[0].get("pos_end_effector", [])
        print(
            f"[click-to-move] pixel=({int(pixel[0])}, {int(pixel[1])}) "
            f"source={source} "
            f"world={[round(value, 4) for value in world_xyz]} "
            f"command={[round(float(value), 4) for value in command[:3]]}"
        )
        ok, status = self._send_manual_action(action, "Click-to-move")
        prefix = "Moved" if ok else "Failed"
        return (
            f"{prefix} to pixel ({int(pixel[0])}, {int(pixel[1])})\n"
            f"point: {[round(value, 4) for value in world_xyz]} m ({source})\n"
            f"command: {[round(float(value), 4) for value in command[:3]]} m "
            f"(Z offset {offset_m:+.3f} m)\n"
            f"{status}"
        )

    def reset_to_home(self):
        """Send the robot back to the init pose from the robot JSON."""
        blocked = self._manual_control_blocked_reason()
        if blocked:
            return f"Home reset refused: {blocked}."

        robot_actions = self._robot_action_class()
        builder = getattr(robot_actions, "low_level_go_init", None)
        action = builder() if callable(builder) else self._build_init_pose_action()
        if not action:
            return "Home reset refused: no init_pose in the robot configuration."

        ok, status = self._send_manual_action(action, "Home reset")
        pose = action[0].get("pos_end_effector", [])
        prefix = "Home pose" if ok else "Home reset failed"
        return f"{prefix}: {[round(float(value), 4) for value in pose[:3]]} m\n{status}"

    def cancel_remaining_actions(self):
        """Let the move in flight finish, then drop the rest of the batch."""
        message = self.robot_controller.request_cancel()
        # The Notification box exists with or without manual control.
        self.controller.action.notify(message)
        return message

    def open_gripper(self):
        """Open the gripper to the configured width and forget any held object."""
        blocked = self._manual_control_blocked_reason()
        if blocked:
            return f"Open gripper refused: {blocked}."

        gripper = self.controller.robot_info.get("gripper") or {}
        width = gripper.get("open") if isinstance(gripper, dict) else None
        if width is None:
            return "Open gripper refused: no gripper.open in the robot configuration."

        ok, status = self._send_manual_action(
            [{"gripper": float(width)}], "Open gripper"
        )
        if not ok:
            return f"Open gripper failed: {status}"

        action_manager = getattr(self.controller, "action", None)
        world_memory = getattr(action_manager, "world_memory", None)
        held_name = getattr(world_memory, "held_object", None)
        if held_name:
            world_memory.release_held_object()
            action_manager.notify(f"Released {held_name}: the gripper was opened.")
        return f"Gripper opened to {float(width):g} m\n{status}"

    def _run_svlr_outputs(self, llm_output="", final_command=""):
        return (
            llm_output,
            final_command,
            self.vlm_output,
            self.objects_found,
            self._current_perception_display_frame(),
            self._current_perception_debug_records(),
        )

    def run_svlr(self, prompt):
        """One button: VLM if it has not run yet, then LLM on ``prompt``.

        A generator, so Gradio shows the perception overlay before the LLM
        answers.
        """
        # An early exit still yields once: Gradio expects a value per output,
        # and gr.skip() leaves each component as it is.
        unchanged = tuple(gr.skip() for _ in range(6))
        if not (prompt or "").strip():
            yield unchanged
            return
        if not self.robot_controller.robot_is_idle:
            print("Robot is busy, please wait until the current actions are done")
            yield unchanged
            return
        if not self.robot_controller.perception_pipeline_has_run:
            if not self._process_vlm_core():
                print("[run_svlr] perception failed; the LLM was not run")
                yield unchanged
                return
            yield self._run_svlr_outputs()
        llm_output, final_command = self.process_llm_command(prompt)
        yield self._run_svlr_outputs(llm_output, final_command)

    def transcribe_voice(self, audio_path):
        """Transcript box text and English command box text for a recording."""
        if audio_path is None or self.speech_transcriber is None:
            return "", ""
        transcript = self.speech_transcriber.transcribe(audio_path)
        print(
            f"[voice] {transcript.language}: {transcript.original!r} "
            f"-> {transcript.command!r}"
        )
        return f"[{transcript.language}] {transcript.original}", transcript.command

    MIC_STATUS_TEXT = {
        "idle": "🎙️ USB mic: idle. Press MUTE (green) to talk.",
        "listening": "🟢 USB mic: listening. Press MUTE (red) to send.",
        "transcribing": "⏳ USB mic: transcribing...",
        "needs_mute": (
            "⚠️ USB mic: still live (green) but not recording. Press MUTE (red) "
            "first, then MUTE (green) to talk again."
        ),
    }

    def _mic_event_loop(self):
        while True:
            self._handle_mic_event(self.mic_listener.events.get())

    def _handle_mic_event(self, event):
        """Runs on the mic-events thread: Whisper never blocks the UI."""
        if event.kind == "start":
            self._mic_status = "listening"
        elif event.kind == "needs_mute":
            self._mic_status = "needs_mute"
        elif event.kind == "ready":
            self._mic_status = "idle"
        elif event.kind == "run":
            self._mic_status = "idle"
            self._mic_ui_events.put(("run",))
        elif event.kind == "transcribe":
            self._mic_status = "transcribing"
            try:
                display, command = self.transcribe_voice(event.path)
                self._mic_ui_events.put(("transcript", display, command))
            except Exception as error:  # noqa: BLE001 - keep the listener alive
                print(f"[mic button] transcription failed: {error}")
            finally:
                self._mic_status = "idle"
                try:
                    os.remove(event.path)
                except OSError:
                    pass

    def poll_mic_events(self, run_token):
        """Gradio timer tick: status, transcript and prompt boxes, run token.

        A transcript runs SVLR right away with auto-run. Without it, a quick
        MUTE double press runs SVLR, once per transcript. Bumping ``run_token``
        (a gr.State) is what starts the run.
        """
        transcript = prompt = gr.skip()
        run = False
        while True:
            try:
                event = self._mic_ui_events.get_nowait()
            except queue.Empty:
                break
            if event[0] == "transcript":
                transcript, prompt = event[1], event[2]
                has_command = bool(prompt.strip())
                if self.voice_auto_run:
                    run = run or has_command
                else:
                    self._mic_transcript_pending = has_command
            elif event[0] == "run" and not self.voice_auto_run:
                if self._mic_transcript_pending:
                    self._mic_transcript_pending = False
                    run = True
        status = self.MIC_STATUS_TEXT[self._mic_status]
        return status, transcript, prompt, run_token + 1 if run else gr.skip()

    def process_llm_command(self, prompt):
        if self.rmbench_closed_loop:
            return self._process_rmbench_episode(prompt)
        return self._process_llm_once(prompt)

    def _process_llm_once(self, prompt):
        self.user_prompt = prompt
        skip_action_generation = False

        if not self.robot_controller.robot_is_idle:
            print("Robot is busy, please wait until the current actions are done")
            self.robot_controller.user_entered_prompt = False
            return self.llm_output, self.controller.get_current_action()

        if self.user_prompt.strip() == "":
            self.robot_controller.user_entered_prompt = False
            return "", ""

        if self.robot_controller.perception_pipeline_has_run is False:
            print("Please run the perception pipeline (VLM) first")
            self.robot_controller.user_entered_prompt = False
            return "", ""

        if (
            self.user_prompt == self.last_user_prompt
            and self.robot_controller.user_entered_prompt
        ):
            print("User prompt unchanged, skipping LLM processing")
            skip_action_generation = True

        self.last_user_prompt = self.user_prompt
        self.robot_controller.user_entered_prompt = True

        if not skip_action_generation:
            self.final_action, self.llm_output = self.controller.language_run(
                self.user_prompt, self.objects_found
            )
        else:
            self.controller.action_run(
                self.llm_output,
                self.objects_found,
            )

        action_size, _ = self.controller.action_counter()
        self.robot_controller.language_pipeline_has_run = bool(action_size > 0)
        if action_size > 0:
            print("LLM processing done")
        else:
            print("LLM processing produced no executable actions")
        return self.llm_output, self.controller.get_readable_actions()

    def _rmbench_episode_status(self):
        try:
            return self.camera_controller.get_episode_status()
        except Exception:
            return None

    @staticmethod
    def _rmbench_episode_ended(status):
        return isinstance(status, dict) and any(
            status.get(key) is True for key in ("done", "success", "stop_requested")
        )

    def _wait_for_rmbench_batch(self, episode_id, remote_episode_id):
        timeout_seconds = float(
            getattr(
                self,
                "rmbench_batch_timeout_seconds",
                RMBENCH_DEFAULT_BATCH_TIMEOUT_SECONDS,
            )
        )
        deadline = time.monotonic() + timeout_seconds
        while episode_id == self.session_episode_id:
            status = self._rmbench_episode_status()
            if isinstance(status, dict):
                current_remote_id = status.get("episode_id")
                if (
                    remote_episode_id is not None
                    and current_remote_id is not None
                    and current_remote_id != remote_episode_id
                ):
                    return "episode_replaced"
                if self._rmbench_episode_ended(status):
                    return "episode_ended"
            remaining_seconds = deadline - time.monotonic()
            if remaining_seconds <= 0.0:
                return "batch_timeout"
            if self._rmbench_batch_event.wait(min(0.2, remaining_seconds)):
                if episode_id != self.session_episode_id:
                    return "episode_replaced"
                status = self._rmbench_episode_status()
                if isinstance(status, dict):
                    current_remote_id = status.get("episode_id")
                    if (
                        remote_episode_id is not None
                        and current_remote_id is not None
                        and current_remote_id != remote_episode_id
                    ):
                        return "episode_replaced"
                if self._rmbench_episode_ended(status):
                    return "episode_ended"
                if episode_id != self.session_episode_id:
                    return "episode_replaced"
                return "batch_completed"
        return "episode_replaced"

    def _rmbench_cycle_prompt(self, prompt, cycle):
        memory = self.controller.world_memory
        prompt_memory = memory.to_prompt_json(self.objects_found)
        previous_cycles = [
            {
                "cycle": batch.get("cycle"),
                "actions": batch.get("actions", []),
                "state_after": memory.trial_arrangement_after(batch),
                "external_result": batch.get("external_outcome"),
            }
            for batch in memory.completed_batch_history
        ]
        current_state = prompt_memory.get("current_arrangement", {})
        rejected_plans = prompt_memory.get("rejected_plans", [])
        last_rejection = rejected_plans[-1] if rejected_plans else None
        validator_errors = (
            last_rejection.get("errors", []) if isinstance(last_rejection, dict) else []
        )
        facts = {
            "cycle": cycle,
            "maximum_cycles": self.rmbench_max_cycles,
            "external_episode": (
                "active_after_previous_cycle"
                if previous_cycles
                else "active_before_first_cycle"
            ),
            "current_state": current_state,
            "previous_cycles": previous_cycles,
            "last_validator_rejection": last_rejection,
            "rejected_outputs": self._rmbench_rejected_outputs,
        }
        return (
            f"{prompt}\n\nIterative execution facts:\n"
            f"{json.dumps(facts, ensure_ascii=False)}\n"
            "Execution contract for this reasoning cycle:\n"
            "- Use previous_cycles and completed_batch_history as factual same-episode "
            "history: they contain prior actions, resulting states, and external results.\n"
            "- external_result='episode_active' means only that the external episode had "
            "not ended after that batch. Do not infer by itself that the actions or final "
            "state were wrong. Decide what to do next from the User Command, the fresh "
            "current observation, and the full history.\n"
            "- Choose the task-appropriate action batch yourself, including whether, when, "
            "or how often to use press. There is no required confirmation action. If a "
            "later decision depends on external feedback, end this batch at that decision "
            "boundary; otherwise include the actions needed for the task.\n"
            "- If the validator rejected a plan, correct its exact physical or parameter "
            f"errors before retrying: {json.dumps(validator_errors, ensure_ascii=False)}.\n"
            "- Silently simulate physical feasibility and slot occupancy after every "
            "proposed action. Never place into an occupied single-occupancy slot; first "
            "move its current occupant. Use 'free workspace position' as a temporary "
            "buffer when needed, never as an unrequested final destination. Read occupied "
            "slots from current_state rather than assuming an object is still at its own "
            "initial position.\n"
            "- Use the fresh scene and the full history to decide the next batch, and "
            "return JSON actions only."
        )

    def _record_rmbench_batch_outcome(self, cycle, outcome, *, observed=False):
        memory = self.controller.world_memory
        prompt_memory = memory.to_prompt_json(self.objects_found)
        arrangement = prompt_memory.get("current_arrangement", {})
        if observed:
            visible_names = set(prompt_memory.get("visible_objects", []))
            arrangement = {
                name: slot
                for name, slot in arrangement.items()
                if name in visible_names
            }
        memory.record_latest_batch_outcome(
            outcome,
            cycle=cycle,
            observed_arrangement=arrangement if observed else None,
        )

    def _claim_rmbench_reasoning_cycle(self):
        completed = int(getattr(self, "_rmbench_reasoning_cycles", 0))
        if completed >= self.rmbench_max_cycles:
            return None
        completed += 1
        self._rmbench_reasoning_cycles = completed
        return completed

    def _stop_rmbench_episode(self, reason):
        self.robot_controller.language_pipeline_has_run = False
        print(f"[closed-loop] stop reason={reason}")
        try:
            self.camera_controller.request_episode_stop()
        except Exception:
            pass

    def _process_rmbench_episode(self, prompt):
        if not self._rmbench_loop_lock.acquire(blocking=False):
            return self.llm_output, self.controller.get_readable_actions()
        try:
            if (
                not str(prompt or "").strip()
                or not self.robot_controller.robot_is_idle
                or not self.robot_controller.perception_pipeline_has_run
            ):
                return self._process_llm_once(prompt)
            episode_id = self.session_episode_id
            status = self._rmbench_episode_status()
            if self._rmbench_episode_ended(status):
                return self.llm_output, self.controller.get_readable_actions()
            remote_episode_id = (
                status.get("episode_id") if isinstance(status, dict) else None
            )
            result = (self.llm_output, self.controller.get_readable_actions())

            while True:
                if episode_id != self.session_episode_id:
                    break
                cycle = self._claim_rmbench_reasoning_cycle()
                if cycle is None:
                    self._stop_rmbench_episode("maximum_cycles_reached")
                    break
                print(f"[closed-loop] cycle={cycle}/{self.rmbench_max_cycles}")
                self._rmbench_batch_event.clear()
                completed_batches_before = len(
                    self.controller.world_memory.completed_batch_history
                )
                result = self._process_llm_once(
                    self._rmbench_cycle_prompt(prompt, cycle)
                )
                action_count, _ = self.controller.action_counter()

                if episode_id != self.session_episode_id:
                    break
                if action_count <= 0:
                    rejected = " ".join(str(self.llm_output or "").split())[:1000]
                    if rejected and rejected not in self._rmbench_rejected_outputs:
                        self._rmbench_rejected_outputs.append(rejected)
                    if cycle == self.rmbench_max_cycles:
                        self._stop_rmbench_episode("maximum_cycles_reached")
                        break
                    continue

                outcome = self._wait_for_rmbench_batch(episode_id, remote_episode_id)
                if outcome != "batch_completed":
                    self.robot_controller.language_pipeline_has_run = False
                    if outcome == "episode_ended":
                        status = self._rmbench_episode_status()
                        if isinstance(status, dict) and status.get("success") is True:
                            if (
                                len(
                                    self.controller.world_memory.completed_batch_history
                                )
                                <= completed_batches_before
                            ):
                                self.controller.action.commit_completed_actions()
                            if (
                                len(
                                    self.controller.world_memory.completed_batch_history
                                )
                                > completed_batches_before
                            ):
                                self._record_rmbench_batch_outcome(cycle, "success")
                    if outcome == "batch_timeout":
                        self._stop_rmbench_episode(outcome)
                    else:
                        print(f"[closed-loop] stop reason={outcome}")
                    break
                if episode_id != self.session_episode_id:
                    self.robot_controller.language_pipeline_has_run = False
                    break
                if (
                    len(self.controller.world_memory.completed_batch_history)
                    > completed_batches_before
                ):
                    # This is a lifecycle fact, not a task-level failure verdict.
                    self._record_rmbench_batch_outcome(cycle, "episode_active")
                self._depth_history = []
                if not self._process_vlm_core():
                    self._stop_rmbench_episode("fresh_observation_failed")
                    break
                if (
                    len(self.controller.world_memory.completed_batch_history)
                    > completed_batches_before
                ):
                    self._record_rmbench_batch_outcome(
                        cycle,
                        "episode_active",
                        observed=True,
                    )
                if cycle == self.rmbench_max_cycles:
                    self._stop_rmbench_episode("maximum_cycles_reached")
                    break
            return result
        finally:
            self._rmbench_loop_lock.release()

    def continue_llm_command(self, prompt):
        """Generate another memory-aware action batch without rerunning the VLM."""
        if not self.rmbench_closed_loop:
            return self._continue_llm_command_once(prompt)
        if not self._rmbench_loop_lock.acquire(blocking=False):
            return {"ok": False, "reason": "closed_loop_active"}
        try:
            return self._continue_llm_command_once(prompt)
        finally:
            self._rmbench_loop_lock.release()

    def _continue_llm_command_once(self, prompt):
        if not self.robot_controller.robot_is_idle:
            return {"ok": False, "reason": "robot_busy"}
        if self.robot_controller.language_pipeline_has_run:
            return {"ok": False, "reason": "actions_pending"}
        if not self.objects_found:
            return {"ok": False, "reason": "no_perception_objects"}

        if not self.robot_controller.perception_pipeline_has_run:
            self.controller.sync_environment_positions_from_memory(self.objects_found)
            self.robot_controller.perception_pipeline_has_run = True
        else:
            print("Using fresh VLM positions for memory-aware continuation")
        if self.rmbench_closed_loop:
            cycle = self._claim_rmbench_reasoning_cycle()
            if cycle is None:
                self._stop_rmbench_episode("maximum_cycles_reached")
                return {
                    "ok": False,
                    "reason": "maximum_cycles_reached",
                    "action_size": 0,
                    "llm_output": "",
                    "actions": "",
                }
            prompt = self._rmbench_cycle_prompt(prompt, cycle)
        self.last_user_prompt = ""
        llm_output, readable_actions = self._process_llm_once(prompt)
        action_size, _ = self.controller.action_counter()
        return {
            "ok": bool(action_size > 0),
            "reason": "actions_generated" if action_size > 0 else "plan_rejected",
            "action_size": int(action_size),
            "llm_output": llm_output,
            "actions": readable_actions,
        }

    def continuation_status(self):
        """Read-only synchronization state for the RMBench conditional driver."""
        return {
            "robot_idle": bool(self.robot_controller.robot_is_idle),
            "actions_finished": bool(self.controller.all_actions_finished()),
            "language_pipeline_active": bool(
                self.robot_controller.language_pipeline_has_run
            ),
            "perception_objects": len(self.objects_found),
        }

    def process_by_pass_llm_command(self, prompt):
        self.user_prompt = prompt
        self.llm_output = prompt

        self.controller.action_run(self.llm_output, self.objects_found)
        self.final_action = self.controller.get_actions()
        self.robot_controller.language_pipeline_has_run = True
        return self.llm_output, self.controller.get_readable_actions()

    def _reset_session_state(self, reason: str = "manual"):
        """Reset all per-episode SVLR state without restarting Gradio."""
        self.session_episode_id += 1
        self._rmbench_batch_event.set()
        self._rmbench_reasoning_cycles = 0
        self._rmbench_rejected_outputs = []
        print(
            f"Resetting SVLR session state "
            f"(episode_id={self.session_episode_id}, reason={reason})"
        )
        self.robot_controller.language_pipeline_has_run = False
        self.robot_controller.robot_is_idle = True
        self.robot_controller.end_action_received = False
        self.robot_controller.final_action = None
        self.controller.reset_session()

        self.user_prompt = ""
        self.last_user_prompt = ""
        self.llm_output = ""
        self.final_action = []
        self.last_final_action = {}
        self.vlm_output = ""
        self.objects_found = []
        self.frame_with_masks_and_centers = None
        self.action_progress = ""
        self.perception_debug = []
        self._depth_history = []

        self.robot_controller.user_prompt = ""
        self.robot_controller.language_pipeline_has_run = False
        self.robot_controller.perception_pipeline_has_run = False
        self.robot_controller.end_action_received = False
        self.robot_controller.robot_is_idle = True
        self.robot_controller.robot_searching_for_entity = False
        self.robot_controller.entity_to_find = None
        self.robot_controller.counter_try_to_find_entity = 0
        self.robot_controller.objects_found = []
        self.robot_controller.final_action = None
        self.robot_controller.action_size = 0
        self.robot_controller.action_counter = 0
        self.robot_controller.action_progress = ""
        self.robot_controller.user_entered_prompt = False

    def reset_session(self):
        """Safe UI reset: refuse while a visible robot/perception action is busy."""
        if self.perception_pipeline_is_running:
            print("Reset requested while perception is running; ignoring")
            return (
                self.get_robot_state(),
                self.llm_output,
                self.controller.get_readable_actions(),
                self.vlm_output,
                self.objects_found,
                self._current_perception_display_frame(),
                self.perception_debug,
            )
        if (
            not self.robot_controller.robot_is_idle
            and not self.controller.all_actions_finished()
        ):
            print("Reset requested while robot is busy; ignoring")
            return (
                self.get_robot_state(),
                self.llm_output,
                self.controller.get_readable_actions(),
                self.vlm_output,
                self.objects_found,
                self._current_perception_display_frame(),
                self.perception_debug,
            )

        self._reset_session_state(reason="ui")
        return "SVLR session reset", "", "", "", "", None, []

    def reset_episode(self):
        """RMBench API reset: clear stale per-episode state before new perception."""
        if self.perception_pipeline_is_running:
            print("Episode reset requested while perception is running; retry later")
            return {
                "ok": False,
                "episode_id": self.session_episode_id,
                "reason": "perception_running",
            }

        self._reset_session_state(reason="rmbench")
        return {
            "ok": True,
            "episode_id": self.session_episode_id,
            "reason": "reset",
        }

    def configure_perception_labo(self, enabled=False, context_json=""):
        """Configure exact per-episode perception capture for RMBench."""
        try:
            context = json.loads(str(context_json or "{}"))
            if not isinstance(context, dict):
                raise ValueError("context_json must decode to an object")
            return self.controller.perception.configure_labo_capture(
                bool(enabled), context
            )
        except Exception as exc:
            print(f"[perception lab] configuration failed: {exc}")
            return {
                "ok": False,
                "enabled": bool(enabled),
                "reason": f"{type(exc).__name__}: {exc}",
            }

    def _refresh_camera_frame_once(self, timeout_sec: float | None = None) -> bool:
        """Fetch one frame explicitly before a programmatic VLM call.

        In the normal Gradio UI, demo.load streams frames continuously. When RMBench
        drives SVLR through gradio_client, no browser has to be open, so the stream may
        not have populated self.camera_frame yet. This keeps automation reliable without
        changing the perception pipeline itself.
        """
        timeout = self.args.remote_rgbd_timeout if timeout_sec is None else timeout_sec
        try:
            camera_frame = self.camera_controller.get_last_frame(timeout_sec=timeout)
        except Exception as exc:
            print(f"Failed to refresh camera frame before VLM: {exc}")
            return False

        self._copy_camera_state(camera_frame)
        if self.camera_frame is None:
            print("No camera frame available before VLM")
            return False
        return True

    def _current_perception_display_frame(self):
        """Return the latest RGB frame shown in Gradio, including perception overlays.

        The public /process_vlm API is used by the RMBench driver and must keep
        returning only text/object outputs. The Gradio button wrappers can call
        this helper to also refresh the image component with the bbox/mask
        overlay produced by perception.run().
        """
        frame = self.frame_with_masks_and_centers
        if frame is None and self.camera_frame is not None:
            frame = cv2.cvtColor(self.camera_frame, cv2.COLOR_BGR2RGB)
        if frame is None:
            return None

        frame = np.asarray(frame)
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        frame = frame.copy()

        # Always persist the last overlay so debugging does not depend on
        # Gradio's live stream refresh timing.
        try:
            debug_path = (
                getattr(self.args, "perception_overlay_debug_path", "")
                or "/tmp/svlr_last_perception_overlay.png"
            )
            # cv2.imwrite expects BGR. The UI frame is RGB in normal Gradio paths.
            cv2.imwrite(debug_path, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        except Exception as exc:
            if self.debug_rgbd_perception:
                print(f"[gradio overlay] failed to save debug overlay: {exc}")
        return frame

    def _current_perception_debug_records(self):
        perception = getattr(getattr(self, "controller", None), "perception", None)
        if perception is None:
            return []
        return [
            self._compact_perception_debug_record(record)
            for record in list(getattr(perception, "debug_records", []) or [])
        ]

    @staticmethod
    def _round_sequence(values, digits=3):
        if values is None:
            return None
        return [round(float(value), digits) for value in values]

    @classmethod
    def _compact_perception_debug_record(cls, record):
        bbox = record.get("bbox")
        if bbox is not None:
            bbox = [round(float(value), 1) for value in bbox]

        score = record.get("score")
        distance_m = record.get("distance_m")
        return {
            "name": record.get("name"),
            "backend": record.get("backend"),
            "prompt": record.get("prompt"),
            "label": record.get("label"),
            "score": round(float(score), 3) if score is not None else None,
            "bbox": bbox,
            "pixel": record.get("pixel"),
            "distance_m": (
                round(float(distance_m), 4) if distance_m is not None else None
            ),
            "distance_valid": record.get("distance_valid"),
            "robot_xyz": cls._round_sequence(record.get("robot_xyz"), digits=4),
            "mask_pixels": record.get("mask_pixels"),
        }

    def _process_vlm_core(self):
        self.perception_pipeline_is_running = True
        try:
            if (
                not self.simulation_mode
                and not self.robot_controller.refresh_robot_pose(timeout_sec=1.0)
            ):
                print(
                    "[perception] VLM aborted because a fresh robot pose "
                    "could not be obtained"
                )
                return False
            if not self._refresh_camera_frame_once():
                return False
            depth_for_perception = self._temporal_median_depth_for_perception()
            self.objects_found, self.vlm_output, self.frame_with_masks_and_centers = (
                self.controller.perception_run(
                    self.camera_frame,
                    depth_image_m=depth_for_perception,
                    vlm_image=self.vlm_camera_frame,
                )
            )
            self.perception_debug = self._current_perception_debug_records()
            self.robot_controller.perception_pipeline_has_run = True
            print("VLM processing done")
            return True
        finally:
            self.perception_pipeline_is_running = False

    def process_vlm(self):
        """Public API used by RMBench gradio_client.

        Keep this signature unchanged: RMBench expects /process_vlm to return
        only the VLM raw output and the object list.
        """
        if not self._process_vlm_core():
            return "", []
        return self.vlm_output, self.objects_found

    def process_vlm_for_display_rgb(self):
        """UI-only VLM run that also refreshes the RGB image overlay."""
        if not self._process_vlm_core():
            return (
                "",
                [],
                self._current_perception_display_frame(),
                self._current_perception_debug_records(),
            )
        return (
            self.vlm_output,
            self.objects_found,
            self._current_perception_display_frame(),
            self._current_perception_debug_records(),
        )

    def process_vlm_for_display_rgbd(self):
        """UI-only VLM run that refreshes RGB bbox/mask overlay and depth view."""
        if not self._process_vlm_core():
            return (
                "",
                [],
                self._current_perception_display_frame(),
                self._depth_to_display_image(self.depth_image_m),
                self._current_perception_debug_records(),
            )
        return (
            self.vlm_output,
            self.objects_found,
            self._current_perception_display_frame(),
            self._depth_to_display_image(self.depth_image_m),
            self._current_perception_debug_records(),
        )

    # -------------------------
    # Camera generator
    # -------------------------
    def _normalize_depth_for_history(self, depth_image_m):
        if depth_image_m is None:
            return None

        depth = np.asarray(depth_image_m, dtype=np.float32)
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[:, :, 0]
        if depth.ndim != 2:
            return None
        return depth.copy()

    def _update_depth_history(self, depth_image_m):
        depth = self._normalize_depth_for_history(depth_image_m)
        if depth is None:
            return

        if self._depth_history and self._depth_history[-1].shape != depth.shape:
            self._depth_history.clear()

        self._depth_history.append(depth)
        if len(self._depth_history) > self.depth_temporal_window:
            self._depth_history = self._depth_history[-self.depth_temporal_window :]

    def _temporal_median_depth_for_perception(self):
        current_depth = self._normalize_depth_for_history(self.depth_image_m)
        if current_depth is None:
            return self.depth_image_m

        compatible_depths = [
            depth for depth in self._depth_history if depth.shape == current_depth.shape
        ]
        if len(compatible_depths) < 2:
            return self.depth_image_m

        stack = np.stack(compatible_depths, axis=0).astype(np.float32)
        valid = np.isfinite(stack) & (stack > 0.0)
        valid_count = np.sum(valid, axis=0)
        stack = np.where(valid, stack, np.nan)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            depth_median = np.nanmedian(stack, axis=0).astype(np.float32)

        depth_median[valid_count == 0] = 0.0

        if self.debug_rgbd_perception:
            print(
                f"[RGBD temporal] using median depth over {len(compatible_depths)} "
                "recent frames for perception"
            )
        return depth_median

    def _depth_to_display_image(self, depth_image_m):
        if depth_image_m is None:
            return None

        depth = np.asarray(depth_image_m, dtype=np.float32)
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[:, :, 0]
        if depth.ndim != 2:
            return None

        valid_mask = np.isfinite(depth) & (depth > 0.0)
        if not np.any(valid_mask):
            return np.zeros((depth.shape[0], depth.shape[1], 3), dtype=np.uint8)

        valid_depth = depth[valid_mask]
        near = float(np.percentile(valid_depth, 2))
        far = float(np.percentile(valid_depth, 98))
        if not np.isfinite(near) or not np.isfinite(far) or far <= near:
            near = float(np.min(valid_depth))
            far = float(np.max(valid_depth))
        if far <= near:
            far = near + 1e-3

        normalized = np.zeros(depth.shape, dtype=np.uint8)
        normalized_float = (depth - near) * (255.0 / (far - near))
        normalized[valid_mask] = np.clip(normalized_float[valid_mask], 0, 255).astype(
            np.uint8
        )

        color_map = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
        depth_bgr = cv2.applyColorMap(normalized, color_map)
        depth_bgr[~valid_mask] = (0, 0, 0)
        return cv2.cvtColor(depth_bgr, cv2.COLOR_BGR2RGB)

    def _copy_camera_state(self, camera_frame):
        self.camera_frame = camera_frame.color_bgr
        self.vlm_camera_frame = getattr(camera_frame, "vlm_color_bgr", None)
        self.depth_image_m = camera_frame.depth_image_m
        self.depth_frame = camera_frame.depth_frame
        self.camera_intrinsics = camera_frame.intrinsics
        self.camera_world_xyz_image_m = getattr(camera_frame, "world_xyz_image_m", None)
        self.camera_control_metadata = (
            getattr(camera_frame, "control_metadata", None) or {}
        )
        self._update_depth_history(self.depth_image_m)

        # Keep the argparse object visible to downstream code without changing
        # perception/control logic in this PR.
        setattr(self.args, "color_image_bgr", self.camera_frame)
        setattr(self.args, "depth_image_m", self.depth_image_m)
        setattr(self.args, "depth_frame", self.depth_frame)
        setattr(self.args, "camera_intrinsics", self.camera_intrinsics)
        setattr(self.args, "camera_world_xyz_image_m", self.camera_world_xyz_image_m)
        setattr(self.args, "camera_control_metadata", self.camera_control_metadata)

    def _simulation_depth_available(self):
        """True when the replayed simulation frame carries a usable depth map.

        Probed once against the real source so a depth file that was rejected
        (missing, or shaped differently from the RGB) does not add an empty
        panel. The static source caches its images, so this costs one decode.
        """
        if not self.simulation_mode or self.args.use_camera_in_simulation:
            return False
        if self._simulation_depth_probe is None:
            camera_frame = self.camera_controller.get_last_frame(timeout_sec=0.1)
            self._simulation_depth_probe = bool(
                camera_frame is not None and camera_frame.depth_image_m is not None
            )
        return self._simulation_depth_probe

    def _show_depth_camera(self):
        return bool(
            self.args.use_depth_camera
            or self.args.remote_rgbd_server
            or (self.web_controller_mode and not self.args.use_camera_without_ros)
            or self._simulation_depth_available()
        )

    def generate_rgb_frames(self):
        for rgb_frame, _depth_frame in self.generate_frames():
            yield rgb_frame

    def generate_frames(self):
        while True:
            camera_frame = self.camera_controller.get_last_frame(timeout_sec=0.1)
            self._copy_camera_state(camera_frame)

            if self.camera_frame is None:
                print("Failed to get image. Skipping iteration.")
                time.sleep(0.1)
                continue

            if (
                self.robot_controller.perception_pipeline_has_run is False
                or self.perception_pipeline_is_running
            ):
                self.frame_with_masks_and_centers = cv2.cvtColor(
                    self.camera_frame, cv2.COLOR_BGR2RGB
                )
            elif (
                self.robot_controller.perception_pipeline_has_run is True
            ):  # and not (self.simulation_mode and not self.args.use_camera_in_simulation):
                self.objects_found, self.frame_with_masks_and_centers = (
                    self.controller.perception.update_trackers(
                        self.camera_frame, depth_image_m=self.depth_image_m
                    )
                )

            yield (
                self.frame_with_masks_and_centers,
                self._depth_to_display_image(self.depth_image_m),
            )

    def get_notifications(self):
        """Operator messages from the action layer, e.g. a failed grasp."""
        notifications = self.controller.action.notifications
        return "\n".join(notifications) if notifications else "No notifications"

    def get_robot_state(self):
        if (
            self.robot_controller.end_action_received
            and not self.robot_controller.perception_pipeline_has_run
        ):
            return "Waiting for running perception pipeline..."
        if (
            not self.robot_controller.language_pipeline_has_run
            and self.robot_controller.perception_pipeline_has_run
        ):
            return "Waiting for user command..."
        if not self.controller.all_actions_finished():
            return f"Robot action in progress: {self.action_progress}"
        if not self.robot_controller.end_action_received:
            return f"Robot executing actions = {self.final_action}"
        return "Idle"

    # -------------------------
    # Build Gradio layout
    # -------------------------
    def gradio_interface(self):
        with gr.Blocks(title="Scalable Visual Language Robotics (SVLR)") as demo:
            timer = gr.Timer()

            gr.Markdown("# Scalable Visual Language Robotics (SVLR)")

            with gr.Row():
                # --- LEFT SIDE (LLM) ---
                with gr.Column(scale=1):
                    gr.Markdown("### 🧠 Language Reasoning")
                    self.user_prompt = gr.Textbox(
                        label="User Command",
                        placeholder='e.g., Pick up the red cup / [{"action": "press", "parameters": ["red button"]}]',
                    )
                    voice_input = None
                    voice_transcript = None
                    # The browser recorder is left out with --voice-mic-button:
                    # SVLR then holds the USB microphone, and the status line
                    # below follows its MUTE light.
                    browser_voice = (
                        self.voice_command_enabled and self.mic_listener is None
                    )
                    if browser_voice:
                        voice_input = gr.Audio(
                            sources=["microphone"],
                            type="filepath",
                            label="Voice Command",
                        )
                    if self.voice_command_enabled:
                        voice_transcript = gr.Textbox(
                            label="Transcript (original language)",
                            interactive=False,
                        )
                    mic_status = None
                    if self.mic_listener is not None:
                        mic_status = gr.Markdown(self.MIC_STATUS_TEXT["idle"])
                    run_svlr_button = gr.Button(
                        "Run SVLR ▶️", variant="primary", elem_id="run-svlr-btn"
                    )
                    run_llm_button = gr.Button("Run LLM 🔄")
                    by_pass_button = gr.Button(
                        "Bypass LLM ⏭️ (user command = llm output)"
                    )
                    llm_output = gr.Textbox(
                        label="LLM Output", interactive=False, lines=3
                    )
                    final_command = gr.Textbox(
                        label="System Final Command", interactive=False, lines=3
                    )
                    self.robot_notifications = gr.Textbox(
                        label="Notification",
                        interactive=False,
                        value=self.get_notifications,
                        every=timer,
                        lines=2,
                    )
                    gr.Markdown("### 🤖 Robot Control")
                    reset_session_button = gr.Button("Reset Session")
                    cancel_actions_button = gr.Button(
                        "Cancel Remaining Actions ⏹️", variant="stop"
                    )
                    reset_home_button = None
                    open_gripper_button = None
                    click_to_move_enabled = None
                    click_to_move_z_offset = None
                    manual_move_status = None
                    if self.manual_control_enabled:
                        reset_home_button = gr.Button("Reset to Home Position 🏠")
                        open_gripper_button = gr.Button("Open Gripper ✋")
                        # Armed explicitly: a stray click on the live camera
                        # image would otherwise move a real arm.
                        click_to_move_enabled = gr.Checkbox(
                            label="Enable click-to-move (click the camera image)",
                            value=False,
                        )
                        click_to_move_z_offset = gr.Number(
                            label="Click-to-move Z offset above the clicked point (m)",
                            value=MANUAL_MOVE_DEFAULT_Z_OFFSET_M,
                            step=0.01,
                        )
                        manual_move_status = gr.Textbox(
                            label="Manual move", interactive=False, lines=4
                        )
                    self.robot_state = gr.Textbox(
                        label="robot action state",
                        interactive=False,
                        value=self.get_robot_state,
                        every=timer,
                        lines=3,
                    )

                # --- RIGHT SIDE (VLM) ---
                with gr.Column(scale=1):
                    gr.Markdown("### 👁️ Visual Perception")
                    if self._show_depth_camera():
                        with gr.Row():
                            video_display = gr.Image(label="RGB Camera", streaming=True)
                            depth_display = gr.Image(
                                label="Depth Camera", streaming=True
                            )
                    else:
                        video_display = gr.Image(label="Live Camera", streaming=True)
                        depth_display = None
                    run_vlm_button = gr.Button("Run VLM 🔍")
                    perception_overlay_display = gr.Image(
                        label="Last Perception Overlay (bbox / masks / PICK TCP)",
                        interactive=False,
                    )
                    perception_debug_display = gr.JSON(
                        label="Perception Detections",
                        value=[],
                    )
                    vlm_output = gr.Textbox(
                        label="VLM Output", interactive=False, lines=3
                    )
                    env_objects = gr.Textbox(
                        label="Detected Objects", interactive=False, lines=3
                    )

            # ---- FUNCTIONAL CONNECTIONS ----
            run_svlr_outputs = [
                llm_output,
                final_command,
                vlm_output,
                env_objects,
                perception_overlay_display,
                perception_debug_display,
            ]
            run_svlr_button.click(
                fn=self.run_svlr,
                inputs=self.user_prompt,
                outputs=run_svlr_outputs,
                api_name="run_svlr",
                show_progress=True,
            )
            self.user_prompt.submit(
                fn=self.run_svlr,
                inputs=self.user_prompt,
                outputs=run_svlr_outputs,
                show_progress=True,
            )
            if browser_voice:
                transcribed = voice_input.stop_recording(
                    fn=self.transcribe_voice,
                    inputs=voice_input,
                    outputs=[voice_transcript, self.user_prompt],
                    show_progress=True,
                )
                if self.voice_auto_run:
                    transcribed.then(
                        fn=self.run_svlr,
                        inputs=self.user_prompt,
                        outputs=run_svlr_outputs,
                        show_progress=True,
                    )
            if self.mic_listener is not None:
                mic_run_token = gr.State(0)
                gr.Timer(0.25).tick(
                    fn=self.poll_mic_events,
                    inputs=mic_run_token,
                    outputs=[
                        mic_status,
                        voice_transcript,
                        self.user_prompt,
                        mic_run_token,
                    ],
                    show_progress="hidden",
                )
                mic_run_token.change(
                    fn=self.run_svlr,
                    inputs=self.user_prompt,
                    outputs=run_svlr_outputs,
                    show_progress=True,
                )

            run_llm_button.click(
                fn=self.process_llm_command,
                inputs=self.user_prompt,
                outputs=[llm_output, final_command],
                show_progress=True,
            )

            by_pass_button.click(
                fn=self.process_by_pass_llm_command,
                inputs=self.user_prompt,
                outputs=[llm_output, final_command],
                show_progress=True,
            )
            reset_session_button.click(
                fn=self.reset_session,
                inputs=None,
                outputs=[
                    self.robot_state,
                    llm_output,
                    final_command,
                    vlm_output,
                    env_objects,
                    perception_overlay_display,
                    perception_debug_display,
                ],
                api_name="reset_session",
                show_progress=True,
            )

            cancel_actions_button.click(
                fn=self.cancel_remaining_actions,
                inputs=None,
                outputs=None,
                api_name="cancel_remaining_actions",
            )

            if self.manual_control_enabled:
                reset_home_button.click(
                    fn=self.reset_to_home,
                    inputs=None,
                    outputs=[manual_move_status],
                    api_name="reset_to_home",
                    show_progress=True,
                )
                open_gripper_button.click(
                    fn=self.open_gripper,
                    inputs=None,
                    outputs=[manual_move_status],
                    api_name="open_gripper",
                    show_progress=True,
                )

                # Both RGB views are the full-resolution camera frame, so a
                # click on either one carries the same pixel coordinates. The
                # depth view is deliberately not clickable: it can have its own
                # resolution.
                for clickable_image in (video_display, perception_overlay_display):
                    clickable_image.select(
                        fn=self.move_to_clicked_pixel,
                        inputs=[click_to_move_enabled, click_to_move_z_offset],
                        outputs=[manual_move_status],
                        show_progress=True,
                    )

            # The visible Gradio button updates both text outputs and the image
            # component, so bbox/mask overlays appear immediately after VLM.
            # A hidden event preserves the original /process_vlm API used by
            # RMBench's gradio_client driver, which expects only two outputs.
            api_vlm_button = gr.Button(visible=False)
            api_reset_episode_button = gr.Button(visible=False)
            api_configure_labo_button = gr.Button(visible=False)
            api_continue_llm_button = gr.Button(visible=False)
            api_continuation_status_button = gr.Button(visible=False)
            api_continue_llm_prompt = gr.Textbox(visible=False)
            reset_episode_status = gr.JSON(visible=False)
            configure_labo_enabled = gr.Checkbox(value=False, visible=False)
            configure_labo_context = gr.Textbox(value="", visible=False)
            configure_labo_status = gr.JSON(visible=False)
            continue_llm_status = gr.JSON(visible=False)
            continuation_sync_status = gr.JSON(visible=False)
            # Do not write perception overlays into the live streaming camera widget:
            # Gradio's demo.load generator refreshes that widget continuously and can
            # immediately overwrite click outputs. Use a dedicated static overlay widget.
            run_vlm_button.click(
                fn=self.process_vlm_for_display_rgb,
                inputs=None,
                outputs=[
                    vlm_output,
                    env_objects,
                    perception_overlay_display,
                    perception_debug_display,
                ],
                show_progress=True,
            )
            api_vlm_button.click(
                fn=self.process_vlm,
                inputs=None,
                outputs=[vlm_output, env_objects],
                api_name="process_vlm",
                show_progress=True,
            )
            api_reset_episode_button.click(
                fn=self.reset_episode,
                inputs=None,
                outputs=[reset_episode_status],
                api_name="reset_episode",
                show_progress=False,
            )
            api_configure_labo_button.click(
                fn=self.configure_perception_labo,
                inputs=[configure_labo_enabled, configure_labo_context],
                outputs=[configure_labo_status],
                api_name="configure_perception_labo",
                show_progress=False,
            )
            api_continue_llm_button.click(
                fn=self.continue_llm_command,
                inputs=[api_continue_llm_prompt],
                outputs=[continue_llm_status],
                api_name="continue_llm_command",
                show_progress=True,
            )
            api_continuation_status_button.click(
                fn=self.continuation_status,
                inputs=None,
                outputs=[continuation_sync_status],
                api_name="continuation_status",
                show_progress=False,
            )
            # timer = gr.Timer(0.5, True, True)
            # demo.load(fn=self.get_robot_state, inputs=None, outputs=self.robot_state, every=timer)
            # Stream camera
            if self._show_depth_camera():
                demo.load(self.generate_frames, None, [video_display, depth_display])
            else:
                demo.load(self.generate_rgb_frames, None, video_display)
            # Middle click = Run SVLR. A JS-only load event: launch(js=...)
            # did not run in the browser with Gradio 6.20.
            if self.voice_command_enabled:
                demo.load(fn=None, js=MIDDLE_CLICK_RUN_JS)

        self.demo = demo
        demo.launch(
            server_name=self.args.gradio_server_name,
            server_port=self.args.gradio_port,
            prevent_thread_lock=True,
        )

    def run(self):
        print("Starting SVLR...")
        try:
            self.robot_controller.control()
        finally:
            demo = self.demo
            self.demo = None
            if demo is not None:
                try:
                    demo.close()
                    print("Gradio interface shut down.")
                except Exception as exc:
                    print(f"Gradio shutdown warning: {exc}")


def _parse_simulation_intrinsics(value: str):
    """Parse 'fx,fy,ppx,ppy' into a SimpleIntrinsics, or None when unset."""
    text = str(value or "").strip()
    if not text:
        return None

    from controller.camera import SimpleIntrinsics

    try:
        fx, fy, ppx, ppy = [float(part) for part in text.split(",")]
    except ValueError:
        print(f"Ignoring --simulation_intrinsics {value!r}: expected 'fx,fy,ppx,ppy'")
        return None
    # Width/height are filled in by the frame source from the loaded image.
    return SimpleIntrinsics(width=0, height=0, fx=fx, fy=fy, ppx=ppx, ppy=ppy)


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _bool_arg(value: str) -> bool:
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "on"}:
        return True
    if normalized in {"false", "0", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"expected true or false, got {value!r}")


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("expected a positive integer") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return parsed


def _positive_float(value: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("expected a positive number") from exc
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("expected a positive number")
    return parsed


def parser_args():
    # Parse arguments
    parser = argparse.ArgumentParser(description="Run the SVLR control loop")

    parser.add_argument(
        "--robot_name", type=str, default="UR10", help="Name of the robot"
    )

    # ROS topics
    parser.add_argument(
        "--ros_publisher",
        type=str,
        default="",
        help="Name of the ros2 topic to publish SVLR actions",
    )
    parser.add_argument(
        "--ros_subscriber",
        type=str,
        default="",
        help="Name of the subscriber ros2 topic to handle of actions",
    )

    # Camera
    parser.add_argument(
        "--camera_topic",
        type=str,
        default="/camera/camera/color/image_raw",
        help="Camera ros2 topic",
    )
    parser.add_argument(
        "--camera_device",
        type=str,
        default="/dev/video0",
        help="Camera device, you can also use video file path",
    )
    parser.add_argument("--camera_width", type=int, default=640, help="Camera width")
    parser.add_argument("--camera_height", type=int, default=480, help="Camera height")
    parser.add_argument(
        "--realsense_serial",
        type=str,
        default=os.environ.get("REALSENSE_SERIAL", ""),
        help="Optional Intel RealSense serial number for local RGB-D capture",
    )
    parser.add_argument(
        "--remote_rgbd_server",
        type=str,
        default=os.environ.get("SVLR_REMOTE_RGBD_SERVER", ""),
        help=(
            "Optional RGB-D REST endpoint, for example "
            "http://192.168.0.100:8000/camera/rgbd. WebRobotController uses "
            "the robot web server /camera/rgbd endpoint by default when running "
            "with --http_server."
        ),
    )
    parser.add_argument(
        "--remote_rgbd_timeout",
        type=float,
        default=float(os.environ.get("SVLR_REMOTE_RGBD_TIMEOUT", "10.0")),
        help="HTTP timeout in seconds for remote RGB-D camera reads",
    )
    parser.add_argument(
        "--remote_rgbd_min_interval",
        type=float,
        default=float(os.environ.get("SVLR_REMOTE_RGBD_MIN_INTERVAL", "0.12")),
        help="Minimum interval between remote RGB-D HTTP reads",
    )

    # LLM
    parser.add_argument(
        "--llm_name",
        type=str,
        default="gemma3n:e4b",
        help="LLM name",
    )
    parser.add_argument(
        "--llm_provider",
        type=str,
        default="Ollama",
        help="LLM provider: Ollama, HuggingFace or OpenAI",
    )
    parser.add_argument(
        "--llm_temperature",
        type=float,
        default=0.0,
        help="LLM temperature: float between 0.0 and 1.0",
    )
    parser.add_argument(
        "--llm_thinking",
        "--llm-thinking",
        action=argparse.BooleanOptionalAction,
        default=_env_flag("SVLR_LLM_THINKING", False),
        help=(
            "Enable Ollama LLM thinking/reasoning when supported. "
            "Use --no-llm_thinking, --no-llm-thinking, or "
            "SVLR_LLM_THINKING=0 to disable it for faster responses."
        ),
    )
    parser.add_argument(
        "--llm_is_chat", action="store_true", help="The LLM is a Chat model"
    )

    # VLM
    parser.add_argument(
        "--vlm_name",
        type=str,
        default="granite3.2-vision",
        help="VLM name",
    )
    parser.add_argument(
        "--vlm_provider",
        type=str,
        default="Ollama",
        help="VLM provider: Only Ollama for now",
    )
    parser.add_argument(
        "--vlm_object_preset",
        type=str,
        default="none",
        choices=["none", "auto", "rmbench"],
        help=(
            "Optional candidate-object list injected into the VLM prompt. "
            "Use 'rmbench' for RMBench labels, 'auto' to enable it only when "
            "--robot_name RMBENCH, or 'none' for open-vocabulary detection."
        ),
    )
    parser.add_argument(
        "--vlm_candidate_objects",
        type=str,
        default="",
        help="Optional comma-separated object labels to append to the VLM prompt.",
    )
    parser.add_argument(
        "--vlm_candidate_objects_file",
        type=str,
        default="",
        help=(
            "Optional .txt or .json file containing candidate object labels for "
            "the VLM prompt. Text files use one label per line."
        ),
    )
    parser.add_argument(
        "--vlm_candidate_guidance_file",
        type=str,
        default="",
        help="Optional text file with extra visual naming guidance for the VLM.",
    )
    parser.add_argument(
        "--disable_vlm_object_hints",
        action="store_true",
        help="Disable all VLM object-label hints even if a preset/file/list is provided.",
    )
    parser.add_argument(
        "--enable-vlm-known-object-context",
        action=argparse.BooleanOptionalAction,
        default=_env_flag("SVLR_ENABLE_VLM_KNOWN_OBJECT_CONTEXT", False),
        help=(
            "From the second perception observation onward, add previously "
            "observed object names to the VLM prompt as canonical naming hints. "
            "Known but hidden objects are not forced into the output."
        ),
    )

    # Simulation
    parser.add_argument(
        "--simulation", action="store_true", help="Run in simulation mode"
    )

    parser.add_argument(
        "--use_camera_in_simulation",
        action="store_true",
        help="Use camera in simulation mode instead of a static image",
    )
    parser.add_argument(
        "--use_camera_without_ros",
        action="store_true",
        help="Force using camera device instead of ROS2 topic / web camera endpoint",
    )
    parser.add_argument(
        "--use_depth_camera",
        action="store_true",
        help="Use a local Intel RealSense RGB-D camera for local capture and display depth when available",
    )

    parser.add_argument(
        "--simulation_image_file",
        type=str,
        default="test_rgb.png",
        help="Simulation RGB image file, relative to pictures/",
    )
    parser.add_argument(
        "--simulation_depth_file",
        type=str,
        default="test_depth.npy",
        help=(
            "Simulation depth .npy (HxW, metres or millimetres), relative to "
            "pictures/. Must match the RGB resolution. Empty string disables "
            "depth and falls back to the fixed eye_to_hand projection plane."
        ),
    )
    parser.add_argument(
        "--simulation_intrinsics",
        type=str,
        default="",
        help=(
            "Override simulation camera intrinsics as 'fx,fy,ppx,ppy'. "
            "Defaults to calibration.yaml rescaled to the image resolution."
        ),
    )
    parser.add_argument(
        "--http_server", type=str, default=None, help="Robot server address"
    )
    parser.add_argument("--port", type=int, default=65500, help="Robot server port")
    parser.add_argument(
        "--rmbench-max-cycles",
        type=_positive_int,
        default=os.environ.get(
            "SVLR_RMBENCH_MAX_CYCLES",
            str(RMBENCH_DEFAULT_MAX_CYCLES),
        ),
        help=(
            "Maximum VLM/LLM/action cycles in one RMBench episode. "
            "The default is 12; set 1 to preserve single-pass behavior. "
            "Environment: "
            "SVLR_RMBENCH_MAX_CYCLES."
        ),
    )
    parser.add_argument(
        "--rmbench-batch-timeout-seconds",
        type=_positive_float,
        default=os.environ.get(
            "SVLR_RMBENCH_BATCH_TIMEOUT_SECONDS",
            str(RMBENCH_DEFAULT_BATCH_TIMEOUT_SECONDS),
        ),
        help=(
            "Maximum time to wait for one RMBench action batch. "
            "Environment: SVLR_RMBENCH_BATCH_TIMEOUT_SECONDS."
        ),
    )
    parser.add_argument(
        "--gradio-server-name",
        type=str,
        default=os.environ.get("SVLR_GRADIO_SERVER_NAME", "127.0.0.1"),
        help="Address used by the SVLR Gradio API server.",
    )
    parser.add_argument(
        "--gradio-port",
        type=int,
        default=int(os.environ.get("SVLR_GRADIO_PORT", "7860")),
        help="Port used by the SVLR Gradio API server.",
    )
    parser.add_argument(
        "--disable-startup-init-pose",
        action="store_true",
        help="Disable sending the configured robot init_pose when SVLR starts.",
    )
    parser.add_argument(
        "--enable-manual-control",
        action=argparse.BooleanOptionalAction,
        default=_env_flag("SVLR_ENABLE_MANUAL_CONTROL", False),
        help=(
            "Add the operator controls to the Gradio interface: click an RGB "
            "camera image to send the TCP to the 3D point under that pixel, and "
            "a button that returns the robot to its configured init_pose. Off "
            "by default so an unattended or benchmark run cannot be moved by a "
            "stray click; SVLR_ENABLE_MANUAL_CONTROL=1 also enables it."
        ),
    )
    parser.add_argument(
        "--enable-llm-retry",
        action=argparse.BooleanOptionalAction,
        default=_env_flag("SVLR_ENABLE_LLM_RETRY", False),
        help=(
            "Ask the LLM once more when its answer is invalid JSON or uses an "
            "action the robot does not have, and show the problem in the "
            "Notification box. Off by default: the LLM is asked once, the problem "
            "is reported and nothing is executed. SVLR_ENABLE_LLM_RETRY=1 "
            "also enables it."
        ),
    )
    parser.add_argument(
        "--enable-voice-command",
        action="store_true",
        help=(
            "Add a microphone input to the Gradio interface. The command is "
            "transcribed locally with faster-whisper and translated to English "
            "into the User Command box. Browsers only allow the microphone on "
            "http://localhost or https."
        ),
    )
    parser.add_argument(
        "--voice-language",
        type=str,
        default=None,
        help=(
            "Language spoken in voice commands, as a Whisper code (ja, vi, fr, "
            "en, ...). Forcing it is more accurate than auto-detection, the "
            "default."
        ),
    )
    parser.add_argument(
        "--voice-model",
        type=str,
        default="medium",
        help=(
            "faster-whisper model size (tiny, base, small, medium, large-v3). "
            "large-v3-turbo cannot translate to English."
        ),
    )
    parser.add_argument(
        "--voice-translate",
        type=_bool_arg,
        default=None,
        metavar="{true,false}",
        help=(
            "true: Whisper translates the voice command to English before it "
            "reaches the LLM. false (default): the transcript in the spoken "
            "language goes to the LLM as is, skipping the translation pass. "
            "Requires --enable-voice-command."
        ),
    )
    parser.add_argument(
        "--voice-auto-run",
        action="store_true",
        help=(
            "Run SVLR as soon as a voice command is transcribed, instead of "
            "waiting for the Run SVLR button. Requires --enable-voice-command."
        ),
    )
    parser.add_argument(
        "--voice-mic-button",
        action="store_true",
        help=(
            "Record voice commands with the USB microphone's MUTE button: press "
            "(green), talk, press (red) to transcribe; a quick double press runs "
            "SVLR. Keep the microphone muted when idle. Requires "
            "--enable-voice-command."
        ),
    )
    parser.add_argument(
        "--voice-mic-device",
        type=str,
        default="plughw:CARD=Device",
        help="ALSA capture device of the USB microphone for --voice-mic-button.",
    )
    parser.add_argument(
        "--debug-rgbd-perception",
        action="store_true",
        help="Print detailed RGB-D object position estimation logs.",
    )
    parser.add_argument(
        "--perception-overlay-debug-path",
        type=str,
        default=os.environ.get(
            "SVLR_PERCEPTION_OVERLAY_DEBUG_PATH",
            "/tmp/svlr_last_perception_overlay.png",
        ),
        help="Where to save the latest perception overlay image for external inspection.",
    )
    parser.add_argument(
        "--depth-histogram-action-point",
        action=argparse.BooleanOptionalAction,
        default=_env_flag("SVLR_DEPTH_HISTOGRAM_ACTION_POINT", True),
        help=(
            "Take the lateral action point from the depth histogram of the mask "
            "-- the bin nearest the depth at the detection box centre -- instead "
            "of the top-surface centre. On by default: measurably better on a "
            "near top-down wrist camera. The band is perpendicular to the "
            "optical axis, so it slides along the line of sight on an oblique "
            "view; use --no-depth-histogram-action-point (or "
            "SVLR_DEPTH_HISTOGRAM_ACTION_POINT=0) for the top-surface centre "
            "there. Compare the two on saved captures with "
            "scripts/replay_pose_capture.py --overlays."
        ),
    )
    parser.add_argument(
        "--save-pose-captures",
        action="store_true",
        help=(
            "Save the RGB frame, depth frame, masks, TCP pose and intrinsics "
            "behind every action-point estimate, for offline replay with "
            "scripts/replay_pose_capture.py."
        ),
    )
    parser.add_argument(
        "--pose-capture-dir",
        type=str,
        default=os.environ.get("SVLR_POSE_CAPTURE_DIR", "/tmp/svlr_pose_captures"),
        help="Directory for --save-pose-captures sessions.",
    )
    parser.add_argument(
        "--perception-input-debug-dir",
        type=str,
        default=os.environ.get(
            "SVLR_PERCEPTION_INPUT_DEBUG_DIR", "/tmp/svlr_perception_inputs"
        ),
        help="Directory where the exact VLM and segmentation input images are saved.",
    )
    parser.add_argument(
        "--perception-labo-dir",
        type=str,
        default=os.environ.get(
            "SVLR_PERCEPTION_LABO_DIR",
            str(
                os.path.join(
                    os.path.dirname(os.path.abspath(__file__)),
                    "diagnostics",
                    "perception_lab",
                )
            ),
        ),
        help=(
            "Root directory for opt-in per-episode RMBench perception captures. "
            "Capture is enabled remotely by RMBench --save_image_labo."
        ),
    )
    parser.add_argument(
        "--segmentation-use-vlm-image",
        action=argparse.BooleanOptionalAction,
        default=_env_flag("SVLR_SEGMENTATION_USE_VLM_IMAGE", False),
        help=(
            "Use the same RGB image sent to the VLM as the segmentation input. "
            "This is useful when RMBench has a cleaner VLM render than the "
            "default RGB-D render; keep it off for real-robot runs unless the "
            "two camera images are known to share the same geometry."
        ),
    )
    parser.add_argument(
        "--enable-candidate-vlm-refinement",
        action=argparse.BooleanOptionalAction,
        default=_env_flag("SVLR_ENABLE_CANDIDATE_VLM_REFINEMENT", False),
        help=(
            "Classify every deduplicated text-grounded mask with one global "
            "batch VLM pass before creating executable entities."
        ),
    )
    parser.add_argument(
        "--candidate-grounding-query-mode",
        choices=["separate", "combined"],
        default=os.environ.get("SVLR_CANDIDATE_GROUNDING_QUERY_MODE", "separate"),
        help=(
            "Evaluate Grounding-DINO query variants separately or as one "
            "period-delimited category prompt."
        ),
    )
    parser.add_argument(
        "--candidate-refinement-prompt-file",
        type=str,
        default=os.environ.get("SVLR_CANDIDATE_REFINEMENT_PROMPT_FILE", ""),
        help="Global prompt used by the candidate-region batch VLM.",
    )
    parser.add_argument(
        "--candidate-context-prompt-file",
        type=str,
        default=os.environ.get("SVLR_CANDIDATE_CONTEXT_PROMPT_FILE", ""),
        help=(
            "Global prompt used to classify the same candidate rows with the "
            "complete RGB scene and a common-scale contextual sheet."
        ),
    )
    parser.add_argument(
        "--candidate-audit-prompt-file",
        type=str,
        default=os.environ.get("SVLR_CANDIDATE_AUDIT_PROMPT_FILE", ""),
        help=(
            "Global prompt used to arbitrate aligned isolated and contextual "
            "candidate classifications."
        ),
    )
    parser.add_argument(
        "--candidate-refinement-crop-long-side",
        type=int,
        default=int(os.environ.get("SVLR_CANDIDATE_REFINEMENT_CROP_LONG_SIDE", "256")),
        help="Long-side resolution of each masked candidate row.",
    )
    parser.add_argument(
        "--separate-nested-candidates",
        action=argparse.BooleanOptionalAction,
        default=_env_flag("SVLR_SEPARATE_NESTED_CANDIDATES", False),
        help=(
            "Remove independently proposed inner instance masks from enclosing "
            "candidate masks using only proposal geometry."
        ),
    )
    parser.add_argument(
        "--segmentation-backend",
        choices=[
            "auto",
            "default",
            "langsam",
            "grounded_sam2",
            "qwen3_vl_sam2",
            "qwen3_vl_sam3",
            "qwen3_vl_bbox",
            "qwen3_vl_bbox_sam2",
            "qwen3_vl_bbox_sam3",
            "sam3",
            "sam3_scene",
            "locateanything",
            "locate_anything",
            "locateanything_sam2",
            "locate_anything_sam2",
            "locateanything_sam3",
            "locate_anything_sam3",
        ],
        default=os.environ.get("SVLR_SEGMENTATION_BACKEND", "auto"),
        help=(
            "Segmentation backend. 'auto' uses grounded_sam2 for RMBENCH and "
            "for --simulation, and langsam for other robot profiles. Use "
            "langsam to force original "
            "SVLR behavior, qwen3_vl_sam2/sam3 for Qwen3-VL bbox grounding "
            "followed by SAM masks, sam3 for the optional SAM3 worker, or "
            "locateanything_sam2/sam3 for LocateAnything bbox grounding "
            "followed by SAM masks."
        ),
    )
    parser.add_argument(
        "--grounded-sam2-repo-path",
        type=str,
        default=os.environ.get("SVLR_GROUNDED_SAM2_REPO"),
        help="Path to a local clone of IDEA-Research/Grounded-SAM-2. Optional if installed on PYTHONPATH.",
    )
    parser.add_argument(
        "--grounded-sam2-sam2-checkpoint",
        type=str,
        default=os.environ.get("SVLR_SAM2_CHECKPOINT"),
        help="Path to SAM2/SAM2.1 checkpoint, e.g. checkpoints/sam2.1_hiera_large.pt.",
    )
    parser.add_argument(
        "--grounded-sam2-sam2-config",
        type=str,
        default=os.environ.get(
            "SVLR_SAM2_CONFIG", "configs/sam2.1/sam2.1_hiera_l.yaml"
        ),
        help="SAM2 config name/path used by build_sam2.",
    )
    parser.add_argument(
        "--grounded-sam2-grounding-dino-config",
        type=str,
        default=os.environ.get("SVLR_GROUNDING_DINO_CONFIG"),
        help="Path to GroundingDINO config, e.g. grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py.",
    )
    parser.add_argument(
        "--grounded-sam2-grounding-dino-checkpoint",
        type=str,
        default=os.environ.get("SVLR_GROUNDING_DINO_CHECKPOINT"),
        help="Path to GroundingDINO checkpoint, e.g. gdino_checkpoints/groundingdino_swint_ogc.pth.",
    )
    parser.add_argument(
        "--grounded-sam2-box-threshold",
        type=float,
        default=float(os.environ.get("SVLR_GROUNDED_SAM2_BOX_THRESHOLD", "0.35")),
        help="GroundingDINO box threshold for Grounded-SAM-2 backend.",
    )
    parser.add_argument(
        "--grounded-sam2-text-threshold",
        type=float,
        default=float(os.environ.get("SVLR_GROUNDED_SAM2_TEXT_THRESHOLD", "0.25")),
        help="GroundingDINO text threshold for Grounded-SAM-2 backend.",
    )
    parser.add_argument(
        "--qwen3-vl-bbox-provider",
        type=str,
        default="ollama",
        choices=["ollama"],
        help="Provider for the Qwen3-VL bbox backend. Currently only Ollama HTTP is supported.",
    )
    parser.add_argument(
        "--qwen3-vl-bbox-model",
        type=str,
        default="qwen3-vl",
        help="Ollama model name for Qwen3-VL bbox grounding, for example qwen3-vl:8b if that is how it is installed.",
    )
    parser.add_argument(
        "--qwen3-vl-bbox-ollama-url",
        type=str,
        default=os.environ.get("SVLR_QWEN3_VL_OLLAMA_URL", "http://127.0.0.1:11434"),
        help="Base URL for the Ollama server used by the Qwen3-VL bbox backend.",
    )
    parser.add_argument(
        "--qwen3-vl-bbox-timeout",
        type=float,
        default=float(os.environ.get("SVLR_QWEN3_VL_TIMEOUT", "120.0")),
        help="HTTP timeout in seconds for Qwen3-VL bbox grounding calls.",
    )
    parser.add_argument(
        "--qwen3-vl-bbox-temperature",
        type=float,
        default=0.0,
        help="Sampling temperature for Qwen3-VL bbox grounding. Keep 0.0 for deterministic localization tests.",
    )
    parser.add_argument(
        "--qwen3-vl-bbox-coordinate-mode",
        type=str,
        default="qwen_relative_1000",
        choices=["qwen_relative_1000", "relative_1000", "relative", "pixel", "auto"],
        help=(
            "How to interpret Qwen3-VL bbox_2d coordinates. Qwen3-VL's grounding "
            "format normally uses 0..1000 relative coordinates, so qwen_relative_1000 "
            "is the safest default."
        ),
    )
    parser.add_argument(
        "--sam3-provider",
        type=str,
        default=os.environ.get("SVLR_SAM3_PROVIDER", "http"),
        choices=["http", "local"],
        help="SAM3 provider. Use http to keep SAM3 dependencies in the optional worker.",
    )
    parser.add_argument(
        "--sam3-server-url",
        type=str,
        default=os.environ.get("SVLR_SAM3_SERVER_URL", "http://127.0.0.1:7868"),
        help="Base URL for the optional SAM3 worker.",
    )
    parser.add_argument(
        "--sam3-repo-path",
        type=str,
        default=os.environ.get("SVLR_SAM3_REPO_PATH", ""),
        help="Path to a local facebookresearch/sam3 clone when --sam3-provider local is used.",
    )
    parser.add_argument(
        "--sam3-score-threshold",
        type=float,
        default=float(os.environ.get("SVLR_SAM3_SCORE_THRESHOLD", "0.0")),
        help="Minimum SAM3 detection score accepted by the SAM3 backend.",
    )
    parser.add_argument(
        "--sam3-max-detections",
        type=int,
        default=int(os.environ.get("SVLR_SAM3_MAX_DETECTIONS", "20")),
        help="Maximum detections kept per SAM3 text prompt.",
    )
    parser.add_argument(
        "--sam3-timeout",
        type=float,
        default=float(os.environ.get("SVLR_SAM3_TIMEOUT", "120.0")),
        help="HTTP timeout in seconds for SAM3 worker calls.",
    )
    parser.add_argument(
        "--locateanything-provider",
        type=str,
        default=os.environ.get("SVLR_LOCATEANYTHING_PROVIDER", "http"),
        choices=["http", "local"],
        help="LocateAnything provider. Use http to isolate Transformers/model dependencies.",
    )
    parser.add_argument(
        "--locateanything-server-url",
        type=str,
        default=os.environ.get(
            "SVLR_LOCATEANYTHING_SERVER_URL", "http://127.0.0.1:7869"
        ),
        help="Base URL for the optional LocateAnything worker.",
    )
    parser.add_argument(
        "--locateanything-model",
        type=str,
        default=os.environ.get("SVLR_LOCATEANYTHING_MODEL", "nvidia/LocateAnything-3B"),
        help="Hugging Face model id/path for LocateAnything.",
    )
    parser.add_argument(
        "--locateanything-generation-mode",
        type=str,
        default=os.environ.get("SVLR_LOCATEANYTHING_GENERATION_MODE", "hybrid"),
        choices=["fast", "slow", "hybrid"],
        help="LocateAnything generation mode passed to the optional local worker.",
    )
    parser.add_argument(
        "--locateanything-temperature",
        type=float,
        default=float(os.environ.get("SVLR_LOCATEANYTHING_TEMPERATURE", "0.0")),
        help="Sampling temperature for LocateAnything grounding.",
    )
    parser.add_argument(
        "--locateanything-max-new-tokens",
        type=int,
        default=int(os.environ.get("SVLR_LOCATEANYTHING_MAX_NEW_TOKENS", "256")),
        help="Maximum generated tokens for LocateAnything grounding.",
    )
    parser.add_argument(
        "--locateanything-timeout",
        type=float,
        default=float(os.environ.get("SVLR_LOCATEANYTHING_TIMEOUT", "120.0")),
        help="HTTP timeout in seconds for LocateAnything worker calls.",
    )
    parser.add_argument(
        "--locateanything-mask-backend",
        type=str,
        default=os.environ.get("SVLR_LOCATEANYTHING_MASK_BACKEND", "sam2"),
        choices=["none", "sam2", "sam3"],
        help="Mask generator used after LocateAnything bbox grounding.",
    )
    parser.add_argument(
        "--locateanything-max-boxes-per-reference",
        type=int,
        default=int(os.environ.get("SVLR_LOCATEANYTHING_MAX_BOXES_PER_REFERENCE", "3")),
        help="Maximum LocateAnything boxes kept for each VLM reference before assignment.",
    )
    parser.add_argument(
        "--enable-depth-mask-validation",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Clean and validate candidate masks with aligned depth before "
            "assignment. Use --no-enable-depth-mask-validation to preserve "
            "the complete SAM2 masks for the full-object experiment."
        ),
    )
    parser.add_argument(
        "--depth-mask-min-valid-ratio",
        type=float,
        default=0.03,
        help="Minimum fraction of mask pixels with valid depth.",
    )
    parser.add_argument(
        "--depth-mask-min-valid-pixels",
        type=int,
        default=12,
        help="Minimum valid depth pixels required inside a mask.",
    )
    parser.add_argument(
        "--depth-mask-outlier-threshold-m",
        type=float,
        default=0.035,
        help="Depth distance from the mask median kept during depth cleanup.",
    )
    parser.add_argument(
        "--depth-mask-max-depth-span-m",
        type=float,
        default=0.12,
        help="Maximum raw 90th-10th percentile depth span accepted without cleanup.",
    )
    parser.add_argument(
        "--depth-mask-min-clean-pixels",
        type=int,
        default=20,
        help="Minimum pixels required after depth cleanup.",
    )
    parser.add_argument(
        "--enable-scene-graph",
        action="store_true",
        help="Compute generic 3D spatial relations between detected entities.",
    )
    parser.add_argument(
        "--scene-graph-near-distance-m",
        type=float,
        default=0.12,
        help="Distance threshold for the generic 'near' relation.",
    )
    parser.add_argument(
        "--scene-graph-vertical-threshold-m",
        type=float,
        default=0.04,
        help="Z-axis threshold for above/below relations.",
    )
    parser.add_argument(
        "--scene-graph-lateral-threshold-m",
        type=float,
        default=0.03,
        help="X/Y-axis threshold for left/right/front/back relations.",
    )
    parser.add_argument(
        "--scene-graph-max-relations-per-entity",
        type=int,
        default=6,
        help="Maximum scene graph relations exposed per entity.",
    )
    parser.add_argument(
        "--enable-edgetam-tracking",
        action="store_true",
        help="Enable the existing EdgeTAM tracker. Disabled by default so segmentation backend tests stay isolated.",
    )

    args = parser.parse_args()
    if args.voice_auto_run and not args.enable_voice_command:
        parser.error("--voice-auto-run requires --enable-voice-command")
    if args.voice_mic_button and not args.enable_voice_command:
        parser.error("--voice-mic-button requires --enable-voice-command")
    if args.voice_translate is not None and not args.enable_voice_command:
        parser.error("--voice-translate requires --enable-voice-command")
    args.voice_translate = bool(args.voice_translate)
    return args


def main():
    args = parser_args()

    svlr = SVLR(args)
    svlr.gradio_interface()
    svlr.run()


if __name__ == "__main__":
    main()
