# Optional LocateAnything Backend

This folder keeps LocateAnything outside the default SVLR environment.
Use it when you want:

`VLM object names -> LocateAnything bbox -> SAM2/SAM3 mask -> RGB-D/world_xyz -> Entity`

## Worker Setup

Create a separate environment so the newer Transformers stack does not disturb
the main SVLR robot environment:

```bash
conda create -n svlr-locateanything python=3.10 -y
conda activate svlr-locateanything
pip install -r src/perception_optional/locate_anything_backend/requirements-locateanything-worker.txt
```

If you want SAM2 masks inside this worker, also install the Grounded-SAM-2/SAM2
repo in this environment and pass its repo/checkpoint paths to the worker.

## Run LocateAnything + SAM2 Worker

```bash
python -m src.perception_optional.locate_anything_backend.server \
  --host 127.0.0.1 \
  --port 7869 \
  --model nvidia/LocateAnything-3B \
  --mask-backend sam2 \
  --sam2-repo-path /path/to/Grounded-SAM-2 \
  --sam2-checkpoint /path/to/sam2.1_hiera_large.pt
```

Or use `src/perception_optional/locate_anything_backend/run_locateanything_worker_sam2.sh`
after setting `SVLR_GROUNDED_SAM2_REPO` and `SVLR_SAM2_CHECKPOINT`.

Then start SVLR from its normal environment:

```bash
python main.py \
  --segmentation-backend locateanything_sam2 \
  --locateanything-provider http \
  --locateanything-server-url http://127.0.0.1:7869 \
  --enable-depth-mask-validation \
  --enable-scene-graph
```

Equivalent launcher:

```bash
src/perception_optional/locate_anything_backend/run_svlr_rmbench_locateanything_sam2.sh
```

## Run LocateAnything + SAM3 Masks

Start the SAM3 worker first, then run LocateAnything with `--mask-backend sam3`:

```bash
python -m src.perception_optional.locate_anything_backend.server \
  --host 127.0.0.1 \
  --port 7869 \
  --mask-backend sam3 \
  --sam3-server-url http://127.0.0.1:7868
```

Or use:

```bash
src/perception_optional/locate_anything_backend/run_locateanything_worker_sam3.sh
```

Start SVLR with:

```bash
python main.py \
  --segmentation-backend locateanything_sam3 \
  --locateanything-provider http \
  --locateanything-server-url http://127.0.0.1:7869 \
  --sam3-provider http \
  --sam3-server-url http://127.0.0.1:7868 \
  --enable-depth-mask-validation \
  --enable-scene-graph
```

Equivalent launcher:

```bash
src/perception_optional/locate_anything_backend/run_svlr_rmbench_locateanything_sam3.sh
```

The worker returns bbox/mask candidates only. SVLR still does the unique
multi-instance assignment, RGB-D/world_xyz conversion, Gradio overlay, and
action-layer Entity creation.
