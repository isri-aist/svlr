# Optional SAM3 backend

SAM3 is isolated from the main SVLR environment because the official SAM3 README
requires a newer Python/PyTorch stack than this branch currently uses.

Recommended setup:

```bash
conda create -n svlr-sam3 python=3.12
conda activate svlr-sam3
pip install torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r src/perception_optional/sam3_backend/requirements-sam3-worker.txt
git clone https://github.com/facebookresearch/sam3.git ~/Documents/sam3
cd ~/Documents/sam3 && pip install -e .
hf auth login
```

Run the worker:

```bash
conda activate svlr-sam3
cd /home/jrluser/svlr-pr6
PYTHONPATH=/home/jrluser/svlr-pr6:~/Documents/sam3 \
python -m src.perception_optional.sam3_backend.server \
  --repo-path ~/Documents/sam3 \
  --host 127.0.0.1 \
  --port 7868
```

Or use `src/perception_optional/sam3_backend/run_sam3_worker.sh` after setting
`SVLR_SAM3_REPO_PATH`.

Then start SVLR with:

```bash
src/perception_optional/sam3_backend/run_svlr_rmbench_sam3_scene.sh
```

For Qwen3-VL bbox grounding followed by SAM3 masks:

```bash
src/perception_optional/sam3_backend/run_svlr_rmbench_qwen3vl_sam3.sh
```
