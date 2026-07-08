# Qwen3-VL bbox + SAM2 backend for SVLR/RMBench

This patch adds a third segmentation backend:

```bash
--segmentation-backend qwen3_vl_sam2
```

The pipeline is:

```text
existing SVLR VLM object list
→ Qwen3-VL bbox grounding for those exact visible object names
→ SAM2 masks from the returned boxes
→ RGB-D / world_xyz position estimation
→ SVLR Entity objects
→ normal LLM/action path
```

This is intentionally separate from the `grounded_sam2` backend. `grounded_sam2`
uses GroundingDINO for text-to-box. `qwen3_vl_sam2` uses Qwen3-VL for text-to-box
and only uses SAM2 for masks.

## Why Ollama by default

The backend calls Qwen3-VL through Ollama HTTP instead of importing Qwen3-VL with
HuggingFace transformers inside SVLR. This avoids dependency conflicts:

- local GroundingDINO currently needs an older `transformers` version;
- Qwen3-VL local HF inference usually needs newer Qwen/transformers tooling;
- SVLR already has LangSAM / sentence-transformers / Gradio constraints.

So Qwen3-VL can run outside the SVLR Python environment.

## Example command

Adapt the model name to whatever Ollama shows in `ollama list`.

```bash
SVLR_DEBUG_BBOX=1 bash run_svlr_rmbench_qwen3vl_bbox.sh
```

or directly:

```bash
python main.py \
  --robot_name RMBENCH \
  --http_server 127.0.0.1 \
  --port 65500 \
  --llm_provider Ollama \
  --llm_name qwen3.5:2b \
  --vlm_provider Ollama \
  --vlm_name qwen3.5:9b \
  --vlm_object_preset rmbench \
  --disable-startup-init-pose \
  --segmentation-backend qwen3_vl_sam2 \
  --grounded-sam2-repo-path ~/Documents/Grounded-SAM-2 \
  --grounded-sam2-sam2-checkpoint ~/Documents/Grounded-SAM-2/checkpoints/sam2.1_hiera_large.pt \
  --grounded-sam2-sam2-config configs/sam2.1/sam2.1_hiera_l.yaml \
  --qwen3-vl-bbox-model qwen3-vl \
  --qwen3-vl-bbox-ollama-url http://127.0.0.1:11434 \
  --qwen3-vl-bbox-coordinate-mode qwen_relative_1000 \
  --debug-rgbd-perception
```

## Expected logs

```text
[qwen3-vl bbox] refs=['left breadbasket', 'right red cube', ...]
[qwen3-vl bbox raw] [...]
[qwen3-vl bbox detections] raw=5
[qwen3-vl bbox candidates] usable=5
[qwen3-vl bbox assign] 'left red cube' <- label='left red cube' score=... bbox=[...]
```

If Qwen3-VL returns duplicate boxes, SVLR refuses the duplicate assignment rather
than exposing fake objects to the LLM.

## Coordinate mode

The backend prompts Qwen3-VL to return `bbox_2d` coordinates in the Qwen3-VL
relative 0..1000 coordinate convention, and converts them to pixel coordinates
before calling SAM2.

Default:

```bash
--qwen3-vl-bbox-coordinate-mode qwen_relative_1000
```

Use `pixel` only if your Qwen3-VL endpoint is explicitly prompted/verified to
return original image pixel coordinates.


## Debug Ollama empty response

If the backend prints `empty Qwen3-VL response`, use the updated backend. It tries `/api/chat` first, then `/api/generate`, each with and without structured `format`. Qwen3-VL's Ollama page shows `/api/chat` usage and requires Ollama 0.12.7+.

Recommended model name for the local 8B model:

```bash
SVLR_QWEN3_VL_MODEL=qwen3-vl:8b SVLR_DEBUG_BBOX=1 bash run_svlr_rmbench_qwen3vl_bbox.sh
```

Also check:

```bash
ollama --version
ollama list | grep qwen3-vl
```
