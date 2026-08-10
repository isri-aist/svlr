# SVLR + RMBench Quickstart

This guide documents the current working SVLR/RMBench bridge. It is intended to
make a fresh machine easy to set up without changing robot controller code.

## What This Integration Runs

The default RMBench path is:

```text
RMBench RGB-D observation
-> SVLR VLM object list
-> Grounded-SAM-2 bbox/mask segmentation
-> RGB-D/world_xyz entity positions
-> generic scene graph relations
-> SVLR LLM action plan
-> RMBench low-level simulation actions
```

The real SVLR robot profiles remain separate. RMBench-specific motion is in
`actions/RMBENCH_actions.py`, and the launcher selects the RMBench perception
backend through config/CLI flags.

## Unified Launcher And Episode Cycles

Initialize the bundled RMBench submodule, then choose the maximum number of
closed-loop cycles for each episode:

```bash
cd ~/SVLR_yaw_default_minimal
git submodule update --init --recursive
SVLR_RMBENCH_MAX_CYCLES=4 \
./run_svlr_and_rmbench.sh blocks_ranking_try
```

The launcher uses `benchmark/RMBENCH` by default. During RMBench development,
an explicit matching checkout can be selected without changing the submodule:

```bash
RMBENCH_ROOT="$HOME/RMBench_SVLR" \
SVLR_RMBENCH_MAX_CYCLES=4 \
./run_svlr_and_rmbench.sh blocks_ranking_try
```

`SVLR_RMBENCH_MAX_CYCLES=1` preserves the original single-pass behavior.
Values above `1` enable repeated VLM -> LLM -> actions -> fresh observation
cycles inside the same RMBench episode. `EPISODE_NUM` remains the number of
independent evaluator episodes and is intentionally separate.

The action-batch wait defaults to 300 seconds and can be changed with
`SVLR_RMBENCH_BATCH_TIMEOUT_SECONDS`.

## Repositories

The SVLR repository pins the compatible RMBench commit as the
`benchmark/RMBENCH` submodule. Clone and initialize it with:

```bash
git clone --recurse-submodules <svlr-repository-url> ~/SVLR_yaw_default_minimal
```

`~/RMBench_SVLR` is the sibling development checkout used to create RMBench
commits. At runtime it is optional: the bundled submodule and the sibling must
resolve to the same commit.

If the repository was cloned without submodules:

```bash
cd ~/SVLR_yaw_default_minimal
git submodule update --init --recursive
```

## Fast Setup

On a fresh machine, initialize the submodules, then set up SVLR from inside the
Python/conda environment that will run SVLR:

```bash
cd ~/SVLR_yaw_default_minimal
git submodule update --init --recursive
conda activate SVLR
bash scripts/setup_rmbench_bridge.sh
```

Set up the bundled RMBench checkout:

```bash
cd ~/SVLR_yaw_default_minimal/benchmark/RMBENCH
bash script/setup_svlr_bridge.sh
```

After that, use the unified launcher below.

## Main Dependencies

Install the usual dependencies for each project, then add the runtime pieces
below.

SVLR needs:

- Python/conda environment with SVLR requirements.
- Ollama running locally.
- Ollama models used by the launcher:
  - `qwen3-vl:8b` for visual object parsing.
  - `qwen3.5:9b` for LLM planning.
- Grounded-SAM-2 checkout and checkpoints.

RMBench needs:

- Its `pixi` environment named `svlr`.
- SAPIEN/Vulkan working enough to render the simulator.
- The bridge policy files from the RMBench commit pinned by the submodule.

## Grounded-SAM-2 Setup

The setup script installs this automatically. Manual setup is:

```bash
cd ~/Documents
git clone https://github.com/IDEA-Research/Grounded-SAM-2.git
cd Grounded-SAM-2

pip install -e .
pip install --no-build-isolation -e grounding_dino

cd checkpoints
bash download_ckpts.sh
cd ../gdino_checkpoints
bash download_ckpts.sh
```

Expected default files:

```text
~/Documents/Grounded-SAM-2/checkpoints/sam2.1_hiera_large.pt
~/Documents/Grounded-SAM-2/gdino_checkpoints/groundingdino_swint_ogc.pth
```

## Ollama Setup

Start Ollama, then pull or run the models:

```bash
ollama run qwen3-vl:8b
ollama run qwen3.5:9b
```

Check that both are available:

```bash
ollama list
```

## Run The Working Swap Blocks Setup

```bash
cd ~/SVLR_yaw_default_minimal
conda activate SVLR
SVLR_RMBENCH_MAX_CYCLES=2 ./run_svlr_and_rmbench.sh swap_blocks
```

The launcher starts SVLR and the bundled RMBench evaluator, waits for both
processes, stores isolated logs/results, and cleans up their process groups.

## Important Environment Variables

SVLR:

- `SVLR_SEGMENTATION_USE_VLM_IMAGE=1`: send the same clean VLM image to
  Grounded-SAM-2. This is the recommended RMBench setting.
- `SVLR_DEBUG_BBOX=1`: show/debug bbox and mask overlays in Gradio.
- `SVLR_GROUNDED_SAM2_REPO=/path/to/Grounded-SAM-2`: override the external repo.
- `SVLR_SAM2_CHECKPOINT=/path/to/sam2.1_hiera_large.pt`: override SAM2 checkpoint.
- `SVLR_GROUNDING_DINO_CHECKPOINT=/path/to/groundingdino_swint_ogc.pth`: override
  GroundingDINO checkpoint.
- `SVLR_SEGMENTATION_BACKEND=grounded_sam2`: force the default RMBench backend.

RMBench:

- `RMBENCH_SWAP_DEBUG_SUCCESS=1`: print per-condition reward checks for
  `swap_blocks`.
- `--sim_vlm_camera_shader_dir minimal`: render a cleaner VLM image while keeping
  the normal RGB-D observation available.
- `--sim_keep_alive_after_actions true`: keep the simulator alive after SVLR
  finishes actions, useful for visual debugging.

## Expected Perception Output

For the default swap scene, a good VLM object list is:

```json
["breadbasket", "breadbasket", "breadbasket", "red cube", "red cube", "red button"]
```

Ordering does not matter. Duplicate objects are represented by repeated names.
Spatial assignment is handled later by bbox/mask geometry and the scene graph,
not by the VLM prompt.

## Expected LLM Plan

For a command such as:

```text
Swap the positions of the two blocks and after press the button.
```

SVLR should produce four high-level actions:

```text
pick_and_place(block A, free support)
pick_and_place(block B, block A original support)
pick_and_place(block A, block B original support)
press(red button)
```

The LLM uses the scene graph facts such as `supported_by`, `supports`, and
`free`; Python computes generic geometric relations but does not hardcode swap
logic.

## Debug Images And Logs

Useful generated files/logs:

- RMBench camera frames: `svlr_bridge_*camera*.png` in the RMBench working dir.
- SVLR Gradio overlay: bbox, mask, label, score, and position per detected object.
- Reward debug: lines starting with `[swap_blocks debug] check_success`.

For a valid success window in `swap_blocks`, the important reward fields are:

```text
block2->basket1: all True
block1->basket2: all True
gripper_close=True
press_cnt=1
press_flag=True
```

## Common Problems

### RMBench prints VLM camera clones in a loop

This usually means the expert seed check is failing before the real SVLR episode
starts, so RMBench keeps recreating the environment. For the current bridge,
`swap_blocks` validates a button press with a closed gripper because the Franka
press primitive closes the gripper.

### SVLR connects but produces no action

Check the SVLR terminal for VLM/LLM exceptions. Also confirm Ollama is running
and that `qwen3-vl:8b` and `qwen3.5:9b` are available.

### Grounded-SAM-2 sees duplicates or wrong masks

Run with:

```bash
SVLR_SEGMENTATION_USE_VLM_IMAGE=1 SVLR_DEBUG_BBOX=1 bash run_svlr_rmbench.sh
```

The RMBench bridge works best when Grounded-SAM-2 receives the same clean image
as the VLM.

### Minimal shader depth confusion

`minimal` is used only for the VLM image clone. The RGB-D/world_xyz observation
still comes from the normal RMBench observation path.

## Quick Validation Commands

SVLR syntax/tests:

```bash
cd ~/svlr-pr6
conda run -n SVLR python -m py_compile main.py control_loop.py src/vlm.py actions/RMBENCH_actions.py
PYTHONPATH=$PWD conda run -n SVLR pytest -q tests
```

RMBench syntax:

```bash
cd ~/RMBench/RMBench
pixi run -e svlr python -m py_compile script/eval_svlr.py policy/SVLR/deploy_policy.py envs/swap_blocks.py
```
