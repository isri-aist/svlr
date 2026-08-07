#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: extract_vlm_llm_io.sh <svlr_log_path> [output_dir]

Extracts VLM/LLM input/output blocks from an SVLR log.

Outputs:
  manifest.tsv       One row per extracted episode index.
  vlm_input_###.txt
  vlm_output_###.txt
  llm_input_###.txt
  llm_output_###.txt

Examples:
  ./scripts/extract_vlm_llm_io.sh ./svlr.log
  ./scripts/extract_vlm_llm_io.sh ./svlr.log ./tmp/prompt_extract
EOF
}

if [[ $# -lt 1 || $# -gt 2 ]]; then
  usage >&2
  exit 2
fi

LOG_PATH="$1"
OUT_DIR="${2:-./prompt_extract}"

if [[ ! -f "$LOG_PATH" ]]; then
  echo "Log file not found: $LOG_PATH" >&2
  exit 2
fi

mkdir -p "$OUT_DIR"

awk -v outdir="$OUT_DIR" '
function strip_prefix(line) {
  sub(/^\[[^]]+\][[:space:]]*/, "", line)
  return line
}

function close_active_file() {
  if (current_file != "") {
    close(current_file)
    current_file = ""
  }
}

function start_block(kind, idx) {
  close_active_file()
  current_file = sprintf("%s/%s_%03d.txt", outdir, kind, idx)
  # Truncate in case files already exist from a previous run.
  print "" > current_file
  close(current_file)
}

BEGIN {
  vlm_idx = 0
  llm_idx = 0
  state = "none"

  manifest = outdir "/manifest.tsv"
  print "index\tvlm_input\tvlm_output\tllm_input\tllm_output" > manifest
}

{
  raw = $0
  line = strip_prefix(raw)

  if (index(line, "VLM Prompt =") == 1) {
    vlm_idx++
    state = "vlm_input"
    start_block("vlm_input", vlm_idx)
    sub(/^VLM Prompt = ?/, "", line)
    print line >> current_file
    next
  }

  if (state == "vlm_input" && index(line, "VLM Response =") == 1) {
    state = "vlm_output"
    start_block("vlm_output", vlm_idx)
    sub(/^VLM Response = ?/, "", line)
    print line >> current_file
    next
  }

  if (state == "vlm_output" && index(line, "VLM Parsed Output =") == 1) {
    close_active_file()
    state = "none"
    next
  }

  if (index(line, "Generated Prompt:") == 1) {
    llm_idx++
    state = "llm_input"
    start_block("llm_input", llm_idx)
    next
  }

  if (state == "llm_input" && index(line, "Ollama LLM request:") == 1) {
    close_active_file()
    state = "none"
    next
  }

  if (index(line, "LLM Response:") == 1) {
    # If response appears without a matching Generated Prompt, still capture it.
    if (llm_idx == 0) {
      llm_idx = 1
    }
    state = "llm_output"
    start_block("llm_output", llm_idx)
    next
  }

  if (state == "llm_output" && index(line, "Actions found in the LLM Response:") == 1) {
    close_active_file()
    state = "none"
    next
  }

  if (state ~ /^(vlm_input|vlm_output|llm_input|llm_output)$/) {
    print line >> current_file
  }
}

END {
  close_active_file()

  max_idx = vlm_idx
  if (llm_idx > max_idx) {
    max_idx = llm_idx
  }

  for (i = 1; i <= max_idx; i++) {
    vlm_in = sprintf("vlm_input_%03d.txt", i)
    vlm_out = sprintf("vlm_output_%03d.txt", i)
    llm_in = sprintf("llm_input_%03d.txt", i)
    llm_out = sprintf("llm_output_%03d.txt", i)
    printf "%d\t%s\t%s\t%s\t%s\n", i, vlm_in, vlm_out, llm_in, llm_out >> manifest
  }
}
' "$LOG_PATH"

echo "Extracted prompt blocks to: $OUT_DIR"
echo "Manifest: $OUT_DIR/manifest.tsv"
