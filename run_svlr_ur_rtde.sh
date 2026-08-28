CUDA_VISIBLE_DEVICES=1 \
SVLR_INSTANCE_ID=cover_blocks \
SVLR_RUNTIME_DIR=/tmp/svlr-rmbench/cover_blocks/svlr \
SVLR_SEGMENTATION_USE_VLM_IMAGE=1 \
SVLR_DEBUG_BBOX=1 \
SVLR_MAX_TASK_CYCLES=8 \
SVLR_DISABLE_AUTO_REOBSERVE=0 \

bash run_svlr_rmbench.sh \
    --llm_name qwen3.5:27b \
    --vlm_name qwen3.5:27b \
    --vlm_object_preset none \
    --robot_name UR7e \
    --no-enable-candidate-vlm-refinement \
    --enable-manual-control \
    --http_server 150.18.227.210 \
2>&1 | tee /tmp/svlr-rmbench/cover_blocks/svlr/svlr.log
