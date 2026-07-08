# Gradio bbox/mask overlay refresh

This patch keeps the existing public `/process_vlm` Gradio API unchanged for RMBench automation, but changes the visible Gradio "Run VLM" button to also refresh the RGB image component with the latest perception overlay.

Why this is needed:

- The perception pipeline already builds `frame_with_masks_and_centers` with masks, bounding boxes, centroids, labels, and RGB-D coordinates.
- The previous Gradio button returned only text outputs (`VLM Output`, `Detected Objects`).
- As a result, the image component could keep showing the raw camera stream and the bbox overlay was not guaranteed to appear immediately after clicking `Run VLM`.

What changed:

- `process_vlm()` keeps the old 2-output API used by RMBench gradio_client.
- `process_vlm_for_display_rgb()` updates text + RGB overlay in the UI.
- `process_vlm_for_display_rgbd()` updates text + RGB overlay + depth display in the UI.
- A hidden Gradio event preserves `api_name="process_vlm"` so RMBench can still call `/process_vlm` exactly as before.

Apply:

```bash
cd ~/svlr-pr6
unzip -o ~/Downloads/svlr_gradio_bbox_overlay_files.zip
python -m py_compile main.py
```

Test:

```bash
SVLR_DEBUG_BBOX=1 bash run_svlr_rmbench_qwen3vl_bbox.sh
```

Open the Gradio page and click `Run VLM`. The `RGB Camera` / `Live Camera` image should update with the bbox + mask overlay immediately after perception finishes.
