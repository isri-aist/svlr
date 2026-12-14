# SVLR: Scalable, Training-Free Visual Language Robotics: a modular multi-model framework for consumer-grade GPUs

[![arXiv](https://img.shields.io/badge/arXiv--df2a2a.svg?style=for-the-badge)](https://arxiv.org/abs/2502.01071)
[![Python](https://img.shields.io/badge/python-3.10-blue?style=for-the-badge)](https://www.python.org)
[![License](https://img.shields.io/github/license/TRI-ML/prismatic-vlms?style=for-the-badge)](LICENSE)

[**Installation**](#installation) | [**Getting Started**](#getting-started) | [**SVLR + RMBench Quickstart**](README_SVLR_RMBENCH_QUICKSTART.md) | [**How to add a new robot and new actions**](#how-to-add-a-new-robot-and-new-actions) | [**How to add new AI models**](#how-to-add-new-ai-models) | [**Project Website**](https://scalable-visual-language-robotics.github.io/) | [**Citation**](#citation)


<hr style="border: 2px solid gray;"></hr>

## Latest Updates
- [2026-07-08] Added an RMBench bridge quickstart and setup script. See
  [SVLR + RMBench Quickstart](README_SVLR_RMBENCH_QUICKSTART.md).
- [2024-09-01] Initial release

<hr style="border: 2px solid gray;"></hr>

## **Scalable Visual Language Robotics (SVLR) Framework**

A modular framework for controlling robots using visual and language inputs, based on multi-model approach.

Utilizes a Visual Language Model (VLM), zero-shot image segmentation, a Large Language Model (LLM), and a sentence similarity model to process images and instructions.

## Installation
```bash
# Install PyTorch. Below is a sample command to do this, but you should check the following link
# to find installation instructions that are specific to your compute platform:
# https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Clone and install the slvr repo
git clone https://github.com/bastien-muraccioli/svlr.git
cd svlr
pip install -r requirements.txt
```

**Notes:**
- SVLR is compatible with both `venv` and `conda` virtual environments.
- The project has been tested on Python **3.10** and now also on **3.12.3**.
- This repository requires **[Ollama](https://ollama.com/)** to be installed.
- Make sure to have the `llava-phi3` model downloaded via Ollama:
  ```bash
  ollama run llava-phi3
  ```
- On first run, SVLR downloads the sentence-similarity model ([all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), about 90 MB) from Hugging Face and caches it in `~/.cache/huggingface` (or `$HF_HOME`). Later runs read the cache; set `HF_HUB_OFFLINE=1` to skip the Hub check when offline. If the download fails, SVLR prints a warning and falls back to plain text matching.


## Getting Started

### Running SVLR in simulation
This mode was initially made for debug purposes, but can be used to test the framework without a robot.

At the end you will see the image with the detected objects and the predicted actions.
``` bash
# It will run the SVLR framework with test.png in the pictures folder
python main.py --show_image --simulation

# You can also specify a custom image, put your image in the pictures folder and run:
python main.py --show_image --simulation --simulation_image_file your_image.png
```

### Running SVLR with the UR10 robot

This mode will allow you to control the UR10 robot with the SVLR framework.

#### Requirements

- [ROS Noetic](http://wiki.ros.org/noetic/Installation) with the [UR10 controller](https://github.com/ThomasDuvinage/ur_robotiq_controller), custom controller can be used, as it can receive data from the SVLR framework.
- UR10 Robot + camera + gripper (Robotiq 2F-140) (However, SVLR is adaptable to any robot with any gripper and camera, but you will need to create a custom controller)
- Have a calibrated camera : If you have a USB camera you can use the ROS package [logicool](https://github.com/bastien-muraccioli/logicool) and follow the instructions to calibrate the camera. At the end, you will need to save the calibration matrix usb_cam.yaml into the svlr root folder and rename it to calibration.yaml.
- In slvr/actions/UR10_action.json, you need to specify:
  - the init_pose in the end effector coordinates
  - the eye_to_hand: dx and dy that are the offsets between the camera and the end effector.
  - the eye_to_hand: depth that is the distance between the camera and your setup during the init pose, if you are using a table, it's the distance between the camera and the table.
- In slvr/actions/UR10_pick_place.py, you need to specify the zmin where your robot can reach the objects on the table.

#### How to run
``` bash
# --show_image will display the image of the camera but the argument is optional
python main.py --show_image
```

### Running SVLR with the SO-ARM100 robot

This mode will allow you to control the [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) robot with the SVLR framework.

#### Requirements

- [LeRobot](https://github.com/huggingface/lerobot) (v0.5.1), used to control SO-ARM100.
- SO-ARM100 Robot + camera
- Have a calibrated camera : If you have a USB camera you can use the ROS package [logicool](https://github.com/bastien-muraccioli/logicool) and follow the instructions to calibrate the camera. At the end, you will need to save the calibration matrix usb_cam.yaml into the svlr root folder and rename it to calibration.yaml.
- In slvr/actions/SO100_action.json, you need to specify:
  - the init_pose in the end effector coordinates
  - the eye_to_hand: dx and dy that are the offsets between the camera and the end effector.
  - the eye_to_hand: depth that is the distance between the camera and your setup during the init pose, if you are using a table, it's the distance between the camera and the table.
  - the rot_mat is the rotation matrix between the camera and the robot frame
- In slvr/actions/SO100_pick_place.py, you need to specify the zmin where your robot can reach the objects on the table.

#### How to run

Current implementation relies on server & client architecture as the SO-ARM100 run on a distant RaspberryPi instead of being directly connected to where SVLR is running.
To help with this setup, we provide an implementation of the web server that runs on the RaspberryPi

##### Server

First copy the `lerobot_webserver.py` to the RaspberryPi then run it

The script expect the URDF file for the SO-ARM100. The files can be downloaded at https://github.com/TheRobotStudio/SO-ARM100/ (you need to download the whole project). Extract it point the script to the `so101_new_calib.urdf` file using `--urdf` flag.

``` bash
rpi$ python lerobot_webserver.py --mode real --urdf /path/to/SO-ARM100/Simulation/SO101/so101_new_calib.urdf
```

Find below usage:
```
usage: lerobot_webserver.py [-h] [--mode {mock,real}] [--host HOST] [--port PORT] [--action-duration SECONDS]
                     [--port-id SERIAL_PATH] [--urdf URDF_PATH] [--robot-id ROBOT_ID]
                     [--lerp-speed M_PER_S]

Robot web server

options:
  -h, --help            show this help message and exit
  --mode {mock,real}    Backend mode (default: mock)
  --host HOST           Bind host (default: 0.0.0.0)
  --port PORT           Bind port (default: 65500)
  --action-duration SECONDS
                        [mock] seconds before action auto-completes (default: 2.0)
  --port-id SERIAL_PATH
                        [real] serial port, e.g. /dev/serial/by-id/usb-...
  --urdf URDF_PATH      [real] path to the SO-101 URDF file
  --robot-id ROBOT_ID   [real] robot ID string (default: so100_follower)
  --lerp-speed M_PER_S  [real] EE travel speed for lerp in m/s — frame count is derived from distance /
                        speed (default: 0.1 m/s)
```
##### Client

The "client" is SVLR. To connect the client to the server use the --http_server option

``` bash
python main.py --robot_name SO100 --http_server X.Y.Z.W
```
where `X.Y.Z.W` is the IP address of the RaspberryPi

## Controller camera examples

SVLR can run with three controller types. In all cases, camera frames are retrieved through the active controller using the common `RobotController.get_last_frame()` interface.

### 1. Simulation controller

Use the default static image from `pictures/`:

```bash
python main.py --simulation --show_image
```

Use a local USB camera such as `/dev/video0` while staying in simulation mode:

```bash
python main.py \
  --simulation \
  --use_camera_in_simulation \
  --camera_device /dev/video0
```

Use a local Intel RealSense RGB-D camera while staying in simulation mode:

```bash
python main.py \
  --simulation \
  --use_camera_in_simulation \
  --use_depth_camera
```

If several RealSense cameras are connected, select one with:

```bash
python main.py \
  --simulation \
  --use_camera_in_simulation \
  --use_depth_camera \
  --realsense_serial YOUR_REALSENSE_SERIAL
```

### 2. ROS controller

Use ROS for robot communication and read camera frames from a ROS image topic:

```bash
python main.py \
  --robot_name UR10 \
  --ros_publisher /svlr/actions \
  --ros_subscriber /svlr/end_action \
  --camera_topic /camera/camera/color/image_raw
```

Use ROS for robot communication but force camera frames to come from a local USB camera:

```bash
python main.py \
  --robot_name UR10 \
  --ros_publisher /svlr/actions \
  --ros_subscriber /svlr/end_action \
  --use_camera_without_ros \
  --camera_device /dev/video0
```

Use ROS for robot communication with a local Intel RealSense RGB-D camera:

```bash
python main.py \
  --robot_name UR10 \
  --ros_publisher /svlr/actions \
  --ros_subscriber /svlr/end_action \
  --use_camera_without_ros \
  --use_depth_camera
```

### 3. Webserver controller

Start the robot-side webserver on the robot computer or Raspberry Pi. The webserver exposes robot control endpoints and `GET /camera/rgbd`:

```bash
python lerobot_webserver.py \
  --mode real \
  --host 0.0.0.0 \
  --port 8000 \
  --camera-device /dev/video0 \
  --urdf /path/to/SO-ARM100/Simulation/SO101/so101_new_calib.urdf \
  --port-id /dev/serial/by-id/YOUR_ROBOT_SERIAL_PORT
```

Then run SVLR on the client machine:

```bash
python main.py \
  --robot_name SO100 \
  --http_server <robot-ip> \
  --port 8000
```

By default, the webserver controller reads frames from:

```text
http://<robot-ip>:8000/camera/rgbd
```

You can also explicitly provide another RGB-D endpoint:

```bash
python main.py \
  --robot_name SO100 \
  --http_server <robot-ip> \
  --port 8000 \
  --remote_rgbd_server http://<robot-ip>:8000/camera/rgbd
```

Use the webserver controller for robot commands, but force camera frames to come from a local USB camera on the SVLR client machine:

```bash
python main.py \
  --robot_name SO100 \
  --http_server <robot-ip> \
  --port 8000 \
  --use_camera_without_ros \
  --camera_device /dev/video0
```

Use the webserver controller with a local Intel RealSense RGB-D camera on the SVLR client machine:

```bash
python main.py \
  --robot_name SO100 \
  --http_server <robot-ip> \
  --port 8000 \
  --use_camera_without_ros \
  --use_depth_camera
```

### Camera setup checks

Check that a local USB camera exists:

```bash
ls /dev/video*
```

Check that the project compiles after camera/controller changes:

```bash
python -m compileall \
  main.py \
  controller/controller.py \
  controller/camera.py \
  controller/simulation_controller.py \
  controller/ros_controller.py \
  controller/web_controller.py \
  lerobot_webserver.py
```

Check a webserver camera endpoint:

```bash
curl http://<robot-ip>:8000/status
curl http://<robot-ip>:8000/camera/rgbd > /tmp/rgbd.json
```

Inspect the returned camera payload:

```bash
python3 - <<'PYCODE'
import json

data = json.load(open('/tmp/rgbd.json'))
print('keys:', sorted(data.keys()))
print('ok:', data.get('ok'))
print('has rgb:', bool(data.get('color_bgr_jpeg_b64') or data.get('rgb_jpeg_b64')))
print('has depth:', bool(data.get('depth_npy_b64')))
print('intrinsics:', data.get('intrinsics'))
PYCODE
```

For local Intel RealSense cameras, install `pyrealsense2` in the environment where SVLR is running and optionally set `REALSENSE_SERIAL` or pass `--realsense_serial`.

## Arguments
Below is a list of arguments you can use when running `main.py` to control the robot:

- **Robot and Server Information:**
  - `--robot_name` (`str`, default: `"UR7e"`): Specifies the name of the robot.
  - `--server` (`str`, default: `'127.0.0.1'`): Sets the robot server's IP address.
  - `--port` (`int`, default: `65500`): Defines the port number for the robot server.
  - `--buffer` (`int`, default: `1024`): Determines the buffer size for the server.

- **Camera Settings:**
  - `--camera_topic` (`str`, default: `"/camera/camera/color/image_raw"`): Sets the ROS camera image topic.
  - `--camera_device` (`str`, default: `'/dev/video0'`): Specifies the local camera device path.
  - `--camera_width` (`int`, default: `640`): Sets the width of the camera feed.
  - `--camera_height` (`int`, default: `480`): Sets the height of the camera feed.
  - `--use_camera_in_simulation` (flag): Uses a local camera instead of a static image in simulation mode.
  - `--use_camera_without_ros` (flag): Forces the active controller to use a local camera instead of a ROS topic or webserver camera endpoint.
  - `--use_depth_camera` (flag): Uses a local Intel RealSense RGB-D camera for local capture.
  - `--realsense_serial` (`str`, default: `""`): Optional Intel RealSense serial number.
  - `--remote_rgbd_server` (`str`, default: `""`): Optional remote `/camera/rgbd` endpoint for the webserver controller.
  - `--remote_rgbd_timeout` (`float`, default: `10.0`): HTTP timeout for remote RGB-D camera reads.
  - `--remote_rgbd_min_interval` (`float`, default: `0.12`): Minimum interval between remote RGB-D reads.

- **Large Language Model (LLM) Configuration:**
  - `--llm_name` (`str`, default: `'microsoft/Phi-3-mini-4k-instruct'`): Name of the LLM to be used.
  - `--llm_provider` (`str`, default: `'HuggingFace'`): LLM provider (`HuggingFace` or `OpenAI`).
  - `--llm_temperature` (`float`, default: `0.1`): Sets the LLM temperature (value between 0.1 and 1.0).
  - `--llm_is_chat` (flag): Indicates if the LLM is a chat model.

- **Simulation Mode:**
  - `--simulation` (flag): Runs the robot in simulation mode.
  - `--simulation_image_file` (`str`, default: `'test.png'`): Specifies the image file to use in simulation mode.

- **Image Handling:**
  - `--show_image` (flag): Displays the captured image.
  - `--save_image` (flag): Saves the captured image.

- **Voice Command:**
  - `--enable-voice-command` (flag): Adds a microphone input to the Gradio interface. The command is transcribed locally with faster-whisper (on the CPU), the original-language text is shown in "Transcript (original language)" and fills the User Command box (its English translation with `--voice-translate true`). Browsers only allow the microphone on `http://localhost` or https.
  - `--voice-language` (`str`, default: auto-detect): Whisper language code of the spoken commands (`ja`, `vi`, `fr`, ...). Forcing it is more accurate than auto-detection.
  - `--voice-model` (`str`, default: `"medium"`): faster-whisper model size. `large-v3-turbo` cannot translate to English.
  - `--voice-translate` (`true`/`false`, default: `false`): `true` makes Whisper translate the command to English before the LLM (a second decoding pass). `false` sends the transcript in the spoken language to the LLM as is. Requires `--enable-voice-command`.
  - `--voice-auto-run` (flag): Runs SVLR as soon as a command is transcribed instead of waiting for **Run SVLR**. Requires `--enable-voice-command`.

### Gradio interface
**Run SVLR ▶️** (or Enter in the User Command box) runs the VLM if it has not run yet, then the LLM on the command. **Run VLM** and **Run LLM** still run each step on its own.

**Cancel Remaining Actions ⏹️** lets the move in progress finish, then drops the rest of the batch; world memory is not updated, so the next run re-runs perception. It does not halt the arm mid-motion. **Open Gripper ✋** (with `--enable-manual-control`, robot idle only) opens the gripper to the configured `gripper.open` width and forgets any held object.

## Repository Structure

High-level overview of repository/project file-tree:

+ `actions/` - JSON files describing the robots and their associated actions programs files.
+ `pictures/` - camera images, generated plot and segmentation predictions.
+ `src/` - main source code for the SVLR framework.
+ `tools/` - tools for the SVLR framework.
+ `calibration.yaml` - camera calibration matrix.
+ `control_loop.py` - main control loop for the SVLR framework.
+ `llm_prompt.json` - JSON file with the LLM prompt sytem templates.
+ `main.py` - main file to run the SVLR framework.
+ `requirements.txt` - Python dependencies.
+ `LICENSE` - All code is made available under the MIT License.
+ `README.md` - You are here!

---

## How to add a new robot and new actions
In this section, we will explain how to add a new robot and new actions to the SVLR framework.

### Add a new robot
1. Create a new JSON file in the `actions/` folder, named {robot_name}_action.json.
2. Add the robot description in the JSON file, following the existing format.
``` json
{
    "robot_name": "robot's name",
    "description": "robot's description",
    "init_pose": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "eye_to_hand": {
        "dx": 0.0,
        "dy": 0.0,
        "depth": 0.0
    },
}
```
3. You can also add more components that can be used in the actions. For example, we had the open and close gripper values in the UR10_action.json file like this:
``` json
{
  "gripper": {
     "open": 30,
     "close": 220
   },
}
```
4. Your robotic controller will need to receive the actions generated by the SVLR framework. The SVLR framework sends a list of what your actions return. Whatever, we recommend you to return a list of dict with the robot control information. It the case of the UR10, we return the end effector position and the gripper value as the following:
``` python
[
  {
    "end_effector": [x, y, z, rx, ry, rz],
    "gripper": gripper_value
  },
]
```
These information are sent to the robot controller by socket, you will need to specify the address and the port of your controller with the --server and --port arguments when running the main.py file.

### Add new actions
To add a new action to the SVLR framework, you need to modify the robot_action.json file and create a new Python file in the `actions/` folder.

It's important to notice that the action described in the json file will be used by the LLM to fulfill the user's request, more the description is clear, more the LLM will be able to understand what your action is doing.

Also, in the current implementation of SVLR, the parameters can only be the objects detected in the image. The LLM will generate the action with the detected objects names in the image, but your action program will receive the position of these objects, in the end effector coordinates, to execute the action.
We recommend you to explore the UR10 files to understand this process.

1. In your robot_action.json file, add the new actions with the following format:
``` json
{
    "actions":
  [
    {
    "name": "action_name",
    "program": "{robot_name}_{program_name}",
    "description": "action description",
    "parameters": [{
      "type": "type",
      "description": "[parameter description]",
      "required": true
      }]
    },
  ]
}
```
2. Create a new Python file in the `actions/` folder, named {robot_name}_{program_name}.py. This file will contain the program for the action. You only need to return a list with the content that required your controller (e.g. With the UR10, we need to return a list of dict with the positions of the end effector and gripper values). The list is needed to let the framework execute multiple actions in a row.

## How to add new AI models
By default, the SVLR framework uses the following models from HuggingFace:
- VLM: llava-phi3
- LLM: microsoft/Phi-3-mini-4k-instruct
- Sentence Similarity: [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- Zero-Shot Image Segmentation: CIDAS/clipseg-rd64-refined

<!-- ### Add a new VLM
As the lightweights open-source VLM are recent, it can be a bit tricky to add a new one. However, as it concerns the SVLR framework, you will only need to update the src/vlm.py file to use the new model. -->

### Add a new LLM
To add a new LLM, you need to specify its system prompt in the llm_prompt.json file, otherwise it will use the default prompt, that is not recommended.

Then you will need to specify its name and its provider (HuggingFace or OpenAI) with the --llm_name and --llm_provider arguments when running the main.py file. If you want to use a chat model, you will need to specify the --llm_is_chat argument.

As it concerns the OpenAI models, you can create a .env file in the root folder with the following content:
``` bash
OPENAI_API_KEY=your_openai_api_key
```

If you want to add other LLM providers such as Ollama, you will need to modify the src/llm.py file and install the necessary dependencies.

By default, the LLM from HuggingFace are run with a 4bit quantization, if you want to use the full precision, you will need to modify the src/llm.py file.

### Add a new Sentence Similarity model
In src/action.py, replace `SIMILARITY_MODEL_ID` with the Hugging Face id of the new model.

### Add a new Zero-Shot Image Segmentation model
In src/perception.py, you will need to replace the seg_model_name variable by the name of the new model.


## Citation
If you find our work useful, please consider citing us!

```bibtex
@misc{samson2025scalabletrainingfreevisuallanguage,
      title={Scalable, Training-Free Visual Language Robotics: A Modular Multi-Model Framework for Consumer-Grade GPUs},
      author={Marie Samson and Bastien Muraccioli and Fumio Kanehiro},
      year={2025},
      eprint={2502.01071},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2502.01071},
}
```
