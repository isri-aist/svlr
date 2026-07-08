# Grounded-SAM-2 backend for SVLR

This branch uses `grounded_sam2` as the default RMBench perception backend:

`RGB -> Grounded-SAM-2 bbox/mask -> RGB-D/world_xyz -> SVLR action`

The original `langsam` backend is still available and remains the automatic default for non-RMBench robot profiles.

## Setup

```bash
cd ~/Documents
# or wherever you keep external perception repos
git clone https://github.com/IDEA-Research/Grounded-SAM-2.git
cd Grounded-SAM-2

# Use the same python env as SVLR if possible.
pip install -e .
pip install --no-build-isolation -e grounding_dino

cd checkpoints
bash download_ckpts.sh
cd ../gdino_checkpoints
bash download_ckpts.sh
```

## Run RMBench Base Path

```bash
cd ~/svlr-pr6
SVLR_DEBUG_BBOX=1 bash run_svlr_rmbench.sh
```

## Notes

- `--segmentation-backend auto` selects `grounded_sam2` for `--robot_name RMBENCH` and `langsam` for other robot profiles.
- To rollback RMBench to the original segmentation path, run `SVLR_SEGMENTATION_BACKEND=langsam bash run_svlr_rmbench.sh`.
- The existing EdgeTAM tracker is now disabled by default. Use `--enable-edgetam-tracking` only when you explicitly want to test tracking.
- Grounded-SAM-2 paths can be overridden with `SVLR_GROUNDED_SAM2_REPO`, `SVLR_SAM2_CHECKPOINT`, `SVLR_GROUNDING_DINO_CONFIG`, and `SVLR_GROUNDING_DINO_CHECKPOINT`.
