#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: extract_vlm_llm_io_all.sh [options] <results_root> [output_dir]

Runs extract_vlm_llm_io.sh over every run directory under <results_root> and
writes one folder per task into <output_dir>.

A run directory is any immediate subdirectory holding an svlr.log. The task
name comes from eval_result/<task>/, falling back to the run directory name
with its _<N>ep_<M>cycles_<timestamp> suffix stripped.

Options:
  --only-success       Keep only episodes marked result=Success in eval_log.txt.
  --only-failure       Keep only episodes not marked result=Success.
  -h, --help           Show this help.

Layout:
  <output_dir>/<task>/manifest.tsv
  <output_dir>/<task>/ep###_vlm_input_##.txt
  <output_dir>/summary.tsv        task, run dir, episodes, extracted, blocks

Examples:
  ./scripts/extract_vlm_llm_io_all.sh /mount/data3_7tb/RDRUON/SVLR_RESULTS/FINAL_RESULTS
  ./scripts/extract_vlm_llm_io_all.sh --only-success \
      /mount/data3_7tb/RDRUON/SVLR_RESULTS/FINAL_RESULTS ./prompt_extract
EOF
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXTRACT="$SCRIPT_DIR/extract_vlm_llm_io.sh"

FILTER_ARGS=()
POSITIONAL=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --only-success|--only-failure) FILTER_ARGS+=("$1"); shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; while [[ $# -gt 0 ]]; do POSITIONAL+=("$1"); shift; done ;;
    -*) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    *) POSITIONAL+=("$1"); shift ;;
  esac
done

if [[ ${#POSITIONAL[@]} -lt 1 || ${#POSITIONAL[@]} -gt 2 ]]; then
  usage >&2
  exit 2
fi

ROOT="${POSITIONAL[0]}"
OUT_DIR="${POSITIONAL[1]:-./prompt_extract}"

if [[ ! -d "$ROOT" ]]; then
  echo "Results root not found: $ROOT" >&2
  exit 2
fi
if [[ ! -f "$EXTRACT" ]]; then
  echo "Missing sibling script: $EXTRACT" >&2
  exit 2
fi

# Task name for a run dir: eval_result/<task>/ if unambiguous, else the run
# directory name minus its _<N>ep_<M>cycles_<timestamp> suffix.
task_name_for() {
  local run_dir="$1" base task dirs=()
  base="$(basename "$run_dir")"
  if [[ -d "$run_dir/eval_result" ]]; then
    while IFS= read -r d; do
      dirs+=("$d")
    done < <(find "$run_dir/eval_result" -mindepth 1 -maxdepth 1 -type d | sort)
    if [[ ${#dirs[@]} -eq 1 ]]; then
      basename "${dirs[0]}"
      return
    fi
  fi
  task="$(sed -E 's/_[0-9]+ep_[0-9]+cycles_[0-9]{8}T[0-9]{6}$//' <<<"$base")"
  printf '%s\n' "$task"
}

RUN_DIRS=()
while IFS= read -r d; do
  RUN_DIRS+=("$d")
done < <(find "$ROOT" -mindepth 1 -maxdepth 1 -type d | sort)

if [[ ${#RUN_DIRS[@]} -eq 0 ]]; then
  echo "No subdirectories under $ROOT" >&2
  exit 2
fi

mkdir -p "$OUT_DIR"
SUMMARY="$OUT_DIR/summary.tsv"
printf 'task\trun_dir\tepisodes\textracted\tblocks\n' > "$SUMMARY"

declare -A USED_TASK=()
n_ok=0
n_skipped=0
FAILED=()

for run_dir in "${RUN_DIRS[@]}"; do
  run_name="$(basename "$run_dir")"
  log="$run_dir/svlr.log"

  if [[ ! -f "$log" ]]; then
    echo "SKIP $run_name (no svlr.log)"
    n_skipped=$((n_skipped + 1))
    continue
  fi

  task="$(task_name_for "$run_dir")"
  # Two runs of the same task must not overwrite each other.
  if [[ -n "${USED_TASK[$task]:-}" ]]; then
    echo "NOTE  task '$task' already taken by ${USED_TASK[$task]}; using '${task}__${run_name}'"
    task="${task}__${run_name}"
  fi
  USED_TASK[$task]="$run_name"

  task_out="$OUT_DIR/$task"
  echo "==> $task  ($run_name)"

  if ! out="$("$EXTRACT" "${FILTER_ARGS[@]+"${FILTER_ARGS[@]}"}" "$log" "$task_out" 2>&1)"; then
    echo "$out" | sed 's/^/    /'
    echo "FAIL  $task"
    FAILED+=("$task")
    continue
  fi
  echo "$out" | sed 's/^/    /'

  counts="$(sed -nE 's/^Episodes in log: ([0-9]+) \| extracted: ([0-9]+)$/\1\t\2/p' <<<"$out" | tail -1)"
  episodes="$(cut -f1 <<<"$counts")"
  extracted="$(cut -f2 <<<"$counts")"
  blocks=0
  [[ -f "$task_out/manifest.tsv" ]] && blocks=$(($(wc -l < "$task_out/manifest.tsv") - 1))

  printf '%s\t%s\t%s\t%s\t%s\n' \
    "$task" "$run_name" "${episodes:-?}" "${extracted:-?}" "$blocks" >> "$SUMMARY"
  n_ok=$((n_ok + 1))
done

echo
echo "Tasks extracted: $n_ok | skipped: $n_skipped | failed: ${#FAILED[@]}"
echo "Output root: $OUT_DIR"
echo "Summary: $SUMMARY"
echo
column -t -s $'\t' "$SUMMARY" 2>/dev/null || cat "$SUMMARY"

if [[ ${#FAILED[@]} -gt 0 ]]; then
  printf 'Failed tasks: %s\n' "${FAILED[*]}" >&2
  exit 1
fi
