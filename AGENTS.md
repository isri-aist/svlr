# Repository Guidelines

## Project Structure & Module Organization

SVLR is a Python robotics framework. `main.py` is the Gradio/control entry point, with `control_loop.py` handling loop orchestration. Core perception, LLM/VLM, memory, and assignment logic lives in `src/`; optional perception integrations are under `src/perception_optional/`. Robot action definitions are in `actions/`, controllers are in `controller/`, and helper scripts are in `tools/`. Configuration and prompts live in `config/`, `calibration.yaml`, and `llm_prompt.json`. Tests are in `tests/`, sample images are in `pictures/`, and local model assets are under `similarity_model/`.

## Build, Test, and Development Commands

- `pip install -r requirements.txt`: install dependencies after installing the correct PyTorch build.
- `python main.py --simulation --show_image`: run SVLR locally against the sample simulation image.
- `python main.py --show_image --simulation --simulation_image_file your_image.png`: run simulation with a custom image in `pictures/`.
- `bash run_svlr_rmbench.sh`: launch the RMBench Grounded-SAM2 path with local defaults.
- `python -m unittest discover -s tests`: run the test suite.
- `pre-commit run --all-files`: run JSON checks, whitespace checks, merge-conflict checks, and Black formatting.

## Coding Style & Naming Conventions

Use Python 3.10+ syntax consistently with the existing codebase. Format Python with Black, use 4-space indentation, and group imports as standard library, third-party, then local modules. Use `snake_case` for functions, variables, files, and test methods; use `PascalCase` for classes. Keep robot-specific constants in action JSON or config files.

## Testing Guidelines

Tests use `unittest` and follow the `tests/test_*.py` pattern with `test_*` methods. Prefer deterministic tests for parsers, assignment logic, geometry, backend configuration, and debug rendering. For focused runs, use commands such as `python -m unittest tests.test_perception_assignment`. When adding optional backend behavior, include tests that pass without requiring external model checkpoints or robot hardware.

## Commit & Pull Request Guidelines

Follow the existing commit style: short imperative subjects such as `Add RMBench simulation integration for SVLR` or `Fix multi-action robot queue`, with PR numbers when applicable. Pull requests should describe the robot, backend, or model path affected; list commands run; note whether validation used simulation, ROS, webserver mode, or hardware; and include overlays for perception/UI changes.

## Security & Configuration Tips

Do not commit API keys, local credentials, or private robot/network addresses. Prefer environment variables for model paths and endpoints, as shown in the RMBench launcher scripts. Avoid adding large checkpoints unless they are intentionally versioned assets.
