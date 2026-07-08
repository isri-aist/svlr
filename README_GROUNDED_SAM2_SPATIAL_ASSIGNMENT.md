# Grounded-SAM-2 spatial assignment patch for SVLR/RMBench

This patch changes only the `grounded_sam2` segmentation backend behavior.
LangSAM/default behavior is intentionally preserved.

## What changes

For `--segmentation-backend grounded_sam2`, SVLR no longer prompts Grounded-SAM-2 directly with spatial VLM names such as:

- `left red cube`
- `right red cube`
- `middle breadbasket`

Instead, VLM references are parsed into:

- class-level prompt: `red cube`, `cube`, `breadbasket`, `red button`
- spatial hint: `left`, `middle`, `right`, etc.

Then the perception pipeline:

1. groups references by canonical class prompt;
2. calls Grounded-SAM-2 once per class prompt variant;
3. keeps all unique candidate masks/bboxes above threshold;
4. assigns references to candidates using image geometry;
5. refuses ambiguous groups when there are not enough unique candidates;
6. rejects any entity whose candidate overlaps a previously assigned bbox/mask.

## Expected debug logs

With `--debug-rgbd-perception`, you should see logs like:

```text
[grounded-sam2 group] refs=['left red cube', 'right red cube'] prompts=['red cube', 'cube']
[grounded-sam2 candidates] prompt='red cube' raw=2 usable=2
[grounded-sam2 assign] 'left red cube' <- prompt='red cube' score=0.421 bbox=[...]
[grounded-sam2 assign] 'right red cube' <- prompt='red cube' score=0.389 bbox=[...]
```

If Grounded-SAM-2 returns only one unique cube for two VLM references, the group is refused instead of assigning the same bbox twice.

## Apply by unzip

From your SVLR repo root:

```bash
unzip -o ~/Downloads/svlr_grounded_sam2_spatial_assignment_files.zip
python -m py_compile src/perception.py src/grounded_sam2_backend.py
```

## Apply by patch

```bash
patch -p1 < ~/Downloads/svlr_grounded_sam2_spatial_assignment.patch
python -m py_compile src/perception.py src/grounded_sam2_backend.py
```
