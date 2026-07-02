# SVLR automation helper for RMBench

This patch only changes SVLR's Gradio automation reliability: before `/process_vlm` runs, SVLR explicitly fetches one RGB-D frame from the configured web robot server. This avoids needing a browser tab open just to make `demo.load()` stream frames.

It does not change SVLR perception, prompts, memory, action architecture, or robot action definitions.

Recommended launch:

```bash
bash run_svlr_rmbench.sh
```

Then run the RMBench SVLR eval from the patched RMBench repo:

```bash
bash script/run_eval_svlr.sh
```
