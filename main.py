import argparse
import os
import time
import warnings

from controller.controller import Controller

os.environ["TORCH_CUDNN_SDPA_ENABLED"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import torch

import cv2
import gradio as gr
import numpy as np

from control_loop import ControlLoop

from transformers import logging

logging.set_verbosity_error()


class SVLR:
    """Scalable Visual Language Robotics (SVLR) Interface"""

    def __init__(self, args):
        self.args = args
        self.camera_device = args.camera_device

        self.perception_pipeline_is_running = False
        self.frequency = 40.0  # Hz
        self.time_step = 1.0 / self.frequency
        # self.action_counter = 0
        # self.action_size = 0

        self.user_prompt = ""
        self.last_user_prompt = ""
        self.llm_output = ""
        self.final_action = []
        self.last_final_action = {}
        self.vlm_output = ""
        self.objects_found = ""
        self.camera_frame = None
        self.frame_with_masks_and_centers = None
        self.depth_image_m = None
        self.depth_frame = None
        self.camera_intrinsics = None
        self.action_progress = ""
        self.depth_temporal_window = 5
        self._depth_history = []
        self.debug_rgbd_perception = bool(getattr(self.args, "debug_rgbd_perception", False))

        self.simulation_mode = False
        self.ros_controller_mode = False
        self.web_controller_mode = False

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
        simulation_image_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "pictures",
            self.args.simulation_image_file,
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
            self.controller, robot_controller=robot_controller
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

    def _wait_for_startup_init_done(self, robot_controller, timeout_s: float = 30.0):
        """Consume the startup init completion signal before normal actions start."""
        deadline = time.monotonic() + timeout_s
        poll_interval_s = 0.1

        while time.monotonic() < deadline:
            if robot_controller.end_action_received():
                robot_controller.reset_end_action()
                print("Startup init_pose completed")
                return True
            self._spin_robot_controller_once(robot_controller, poll_interval_s)

        robot_controller.reset_end_action()
        print("Startup init_pose completion not received before timeout; continuing")
        return False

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

    def process_llm_command(self, prompt):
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
            self.controller.action_run(self.llm_output, self.objects_found)

        self.robot_controller.language_pipeline_has_run = True
        print("LLM processing done")
        return self.llm_output, self.controller.get_readable_actions()

    def process_by_pass_llm_command(self, prompt):
        self.user_prompt = prompt
        self.llm_output = prompt

        self.controller.action_run(self.llm_output, self.objects_found)
        self.final_action = self.controller.get_actions()
        self.robot_controller.language_pipeline_has_run = True
        return self.llm_output, self.controller.get_readable_actions()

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

    def process_vlm(self):
        self.perception_pipeline_is_running = True
        if not self._refresh_camera_frame_once():
            self.perception_pipeline_is_running = False
            return "", []
        depth_for_perception = self._temporal_median_depth_for_perception()
        self.objects_found, self.vlm_output, self.frame_with_masks_and_centers = (
            self.controller.perception_run(
                self.camera_frame, depth_image_m=depth_for_perception
            )
        )
        self.robot_controller.perception_pipeline_has_run = True
        print("VLM processing done")
        self.perception_pipeline_is_running = False
        return self.vlm_output, self.objects_found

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
        normalized[valid_mask] = np.clip(normalized_float[valid_mask], 0, 255).astype(np.uint8)

        color_map = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
        depth_bgr = cv2.applyColorMap(normalized, color_map)
        depth_bgr[~valid_mask] = (0, 0, 0)
        return cv2.cvtColor(depth_bgr, cv2.COLOR_BGR2RGB)

    def _copy_camera_state(self, camera_frame):
        self.camera_frame = camera_frame.color_bgr
        self.depth_image_m = camera_frame.depth_image_m
        self.depth_frame = camera_frame.depth_frame
        self.camera_intrinsics = camera_frame.intrinsics
        self.camera_world_xyz_image_m = getattr(camera_frame, "world_xyz_image_m", None)
        self._update_depth_history(self.depth_image_m)

        # Keep the argparse object visible to downstream code without changing
        # perception/control logic in this PR.
        setattr(self.args, "depth_image_m", self.depth_image_m)
        setattr(self.args, "depth_frame", self.depth_frame)
        setattr(self.args, "camera_intrinsics", self.camera_intrinsics)
        setattr(self.args, "camera_world_xyz_image_m", self.camera_world_xyz_image_m)

    def _show_depth_camera(self):
        return bool(
            self.args.use_depth_camera
            or self.args.remote_rgbd_server
            or (self.web_controller_mode and not self.args.use_camera_without_ros)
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
                        placeholder='e.g., Pick up the red cup / [{"action": "move_to", "parameters": ["person"]}]',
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
                    gr.Markdown("### 🤖 Robot Control")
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
                            depth_display = gr.Image(label="Depth Camera", streaming=True)
                    else:
                        video_display = gr.Image(label="Live Camera", streaming=True)
                        depth_display = None
                    run_vlm_button = gr.Button("Run VLM 🔍")
                    vlm_output = gr.Textbox(
                        label="VLM Output", interactive=False, lines=3
                    )
                    env_objects = gr.Textbox(
                        label="Detected Objects", interactive=False, lines=3
                    )

            # ---- FUNCTIONAL CONNECTIONS ----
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

            run_vlm_button.click(
                fn=self.process_vlm,
                inputs=None,
                outputs=[vlm_output, env_objects],
                show_progress=True,
            )
            # timer = gr.Timer(0.5, True, True)
            # demo.load(fn=self.get_robot_state, inputs=None, outputs=self.robot_state, every=timer)
            # Stream camera
            if self._show_depth_camera():
                demo.load(self.generate_frames, None, [video_display, depth_display])
            else:
                demo.load(self.generate_rgb_frames, None, video_display)

        demo.launch(prevent_thread_lock=True)

    def run(self):
        print("Starting SVLR...")
        self.robot_controller.control()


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
        default=0.1,
        help="LLM temperature: float between 0.1 and 1.0",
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
        "--disable_vlm_object_hints",
        action="store_true",
        help="Disable all VLM object-label hints even if a preset/file/list is provided.",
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
        default="test.png",
        help="Simulation image file",
    )
    parser.add_argument(
        "--http_server", type=str, default=None, help="Robot server address"
    )
    parser.add_argument("--port", type=int, default=65500, help="Robot server port")
    parser.add_argument(
        "--disable-startup-init-pose",
        action="store_true",
        help="Disable sending the configured robot init_pose when SVLR starts.",
    )
    parser.add_argument(
        "--debug-rgbd-perception",
        action="store_true",
        help="Print detailed RGB-D object position estimation logs.",
    )

    return parser.parse_args()


def main():
    args = parser_args()

    svlr = SVLR(args)
    svlr.gradio_interface()
    svlr.run()


if __name__ == "__main__":
    main()
