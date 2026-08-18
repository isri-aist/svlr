#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: eval_ollama_llm_json_match_all.sh [options] [extract_root] [output_dir]

Runs eval_ollama_llm_json_match.py over every task folder produced by
extract_vlm_llm_io_all.sh.

A case whose answer is already under <output_dir> is scored again from that file
instead of being generated a second time, and a model whose answers are all on
disk is never pulled. Re-scoring a finished evaluation under a different
--match-mode therefore needs no Ollama at all. Pass --regenerate to force fresh
generation.

Iteration is model-outer: one model is evaluated across every task, then it is
unloaded from the GPU before the next model is pulled and loaded. That keeps at
most one model resident at a time.

Positional:
  extract_root   Root holding one folder per task. Default: ./prompt_extract
  output_dir     Where per-task results go.    Default: ./ollama_eval_results

Environment:
  PYTHON         Interpreter to run the evaluation with. Default: python3.
                 --match-mode deployment replays the real src/action.py
                 resolver, so it needs the project environment:
                 PYTHON=.pixi/envs/default/bin/python

Options:
  --tasks "a b"     Only these task folders (default: all with llm pairs).
  --limit N         Evaluate at most N cases per task.
  --models "a b"    Ollama models to evaluate (default: the script's list).
  --skip-pull       Do not pull models before evaluating them.
  --no-unload       Leave each model resident instead of freeing it afterwards.
  --dry-run         List what would run, then exit.
  -h, --help        Show this help.

These are passed through to eval_ollama_llm_json_match.py:
  --endpoint, --pull-endpoint, --timeout, --temperature, --num-ctx,
  --num-predict, --response-format, --match-mode, --thinking, --no-thinking,
  --reuse-existing, --regenerate

Outputs:
  <output_dir>/<task>/summary.tsv    Per-task report, all models combined.
  <output_dir>/summary.tsv           All tasks combined, with a task column.
  <output_dir>/by_model.tsv          Pass/fail/error totals per model per task,
                                     splitting passes into byte-exact JSON hits
                                     and ones matched on the resolved plan.
                                     "reused" counts cases scored from an answer
                                     already on disk; mean_sec is meaningless for
                                     those unless the earlier run recorded it.

Examples:
  ./scripts/eval_ollama_llm_json_match_all.sh --dry-run
  ./scripts/eval_ollama_llm_json_match_all.sh --limit 5 --models "qwen3.5:9b"
  # re-score a finished run under a different comparison, without Ollama:
  ./scripts/eval_ollama_llm_json_match_all.sh --match-mode sentence --skip-pull
  ./scripts/eval_ollama_llm_json_match_all.sh ./prompt_extract ./ollama_eval_results
EOF
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL_PY="$SCRIPT_DIR/eval_ollama_llm_json_match.py"
PYTHON="${PYTHON:-python3}"

TASK_FILTER=""
MODEL_ARGS=()
DRY_RUN=0
SKIP_PULL=0
UNLOAD=1
ENDPOINT="http://127.0.0.1:11434/api/chat"
PASSTHRU=()
POSITIONAL=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tasks)
      [[ $# -ge 2 ]] || { echo "--tasks requires a value" >&2; exit 2; }
      TASK_FILTER="$2"; shift 2 ;;
    --tasks=*) TASK_FILTER="${1#*=}"; shift ;;
    --models)
      [[ $# -ge 2 ]] || { echo "--models requires a value" >&2; exit 2; }
      # shellcheck disable=SC2206  # deliberate word-splitting into separate args
      MODEL_ARGS=(--models ${2}); shift 2 ;;
    --limit)
      [[ $# -ge 2 ]] || { echo "--limit requires a value" >&2; exit 2; }
      PASSTHRU+=(--limit "$2"); shift 2 ;;
    --skip-pull) SKIP_PULL=1; shift ;;
    --no-unload) UNLOAD=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    # The endpoint is also needed locally, to unload models.
    --endpoint)
      [[ $# -ge 2 ]] || { echo "--endpoint requires a value" >&2; exit 2; }
      ENDPOINT="$2"; PASSTHRU+=(--endpoint "$2"); shift 2 ;;
    # Pass-through options that take a value. Listed explicitly so the value is
    # not mistaken for a positional argument.
    --pull-endpoint|--timeout|--temperature|--num-ctx|--num-predict|--response-format|--match-mode)
      [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; exit 2; }
      PASSTHRU+=("$1" "$2"); shift 2 ;;
    # Pass-through flags that take no value.
    --thinking|--no-thinking|--reuse-existing|--regenerate)
      PASSTHRU+=("$1"); shift ;;
    *=*) [[ "$1" == -* ]] && { PASSTHRU+=("$1"); shift; } || { POSITIONAL+=("$1"); shift; } ;;
    --) shift; while [[ $# -gt 0 ]]; do POSITIONAL+=("$1"); shift; done ;;
    -*) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    *) POSITIONAL+=("$1"); shift ;;
  esac
done

if [[ ${#POSITIONAL[@]} -gt 2 ]]; then
  usage >&2
  exit 2
fi

EXTRACT_ROOT="${POSITIONAL[0]:-./prompt_extract}"
OUT_DIR="${POSITIONAL[1]:-./ollama_eval_results}"

if [[ ! -d "$EXTRACT_ROOT" ]]; then
  echo "Extract root not found: $EXTRACT_ROOT" >&2
  exit 2
fi
if [[ ! -f "$EVAL_PY" ]]; then
  echo "Missing sibling script: $EVAL_PY" >&2
  exit 2
fi

# Ask the Python script which models it would evaluate, so the model-outer loop
# uses the same defaults rather than a second copy of the list.
MODELS=()
while IFS= read -r m; do
  [[ -n "$m" ]] && MODELS+=("$m")
done < <("$PYTHON" "$EVAL_PY" --list-models "${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"}")

if [[ ${#MODELS[@]} -eq 0 ]]; then
  echo "No models to evaluate" >&2
  exit 2
fi

# A task is evaluable if its folder holds at least one llm_input/llm_output pair.
TASKS=()
for d in "$EXTRACT_ROOT"/*/; do
  [[ -d "$d" ]] || continue
  task="$(basename "$d")"
  if [[ -n "$TASK_FILTER" ]] && ! grep -qw -- "$task" <<<"$TASK_FILTER"; then
    continue
  fi
  n=$(find "$d" -maxdepth 1 -name '*llm_input_*.txt' | wc -l)
  if [[ "$n" -eq 0 ]]; then
    echo "SKIP $task (no llm_input/llm_output pairs)"
    continue
  fi
  TASKS+=("$task:$n")
done

if [[ ${#TASKS[@]} -eq 0 ]]; then
  echo "No task folders with llm pairs under $EXTRACT_ROOT" >&2
  exit 2
fi

echo "Models: ${#MODELS[@]}"
printf '  %s\n' "${MODELS[@]}"
echo "Tasks: ${#TASKS[@]}"
total_cases=0
for entry in "${TASKS[@]}"; do
  printf '  %-22s %s cases\n' "${entry%%:*}" "${entry##*:}"
  total_cases=$((total_cases + ${entry##*:}))
done
echo "Cases per model: $total_cases | total Ollama calls: $((total_cases * ${#MODELS[@]}))"

if [[ $DRY_RUN -eq 1 ]]; then
  echo
  echo "Dry run; nothing executed."
  echo "Order: for each model, every task in turn, then unload the model."
  exit 0
fi

# Free a model's VRAM. Ollama unloads on a request carrying keep_alive: 0.
unload_model() {
  local model="$1"
  "$PYTHON" - "$ENDPOINT" "$model" <<'PY' || echo "  (unload request failed; continuing)"
import json, sys, urllib.error, urllib.request

endpoint, model = sys.argv[1], sys.argv[2]
base = endpoint.rsplit("/api/", 1)[0] if "/api/" in endpoint else endpoint.rstrip("/")
payload = {"model": model, "keep_alive": 0, "messages": [], "stream": False}
req = urllib.request.Request(
    base + "/api/chat",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
try:
    urllib.request.urlopen(req, timeout=60).read()
except (OSError, urllib.error.URLError) as exc:
    print(f"  unload error: {exc}")
    raise SystemExit(1)

# Report what is still resident so the log shows the VRAM actually came back.
try:
    with urllib.request.urlopen(base + "/api/ps", timeout=30) as resp:
        loaded = json.loads(resp.read().decode()).get("models", [])
    if loaded:
        print("  still resident: " + ", ".join(
            f"{m['name']} ({m.get('size', 0) / 1e9:.1f} GB)" for m in loaded))
    else:
        print("  GPU clear")
except (OSError, ValueError, urllib.error.URLError):
    pass
PY
}

mkdir -p "$OUT_DIR"
PARTS="$OUT_DIR/.parts"
rm -rf "$PARTS"
mkdir -p "$PARTS"

FAILED=()
n_runs=0

for model in "${MODELS[@]}"; do
  model_slug="$(tr -c 'A-Za-z0-9_.-' '_' <<<"$model")"
  echo
  echo "##################################################"
  echo "# model: $model"
  echo "##################################################"

  first_task=1
  for entry in "${TASKS[@]}"; do
    task="${entry%%:*}"
    task_dir="$EXTRACT_ROOT/$task"

    args=("$EVAL_PY" --models "$model"
          --input-dir "$task_dir"
          --output-dir "$OUT_DIR/$task"
          --summary-path "$PARTS/${task}__${model_slug}.tsv")
    if [[ -f "$task_dir/manifest.tsv" ]]; then
      args+=(--manifest "$task_dir/manifest.tsv")
    fi
    # Pull once per model, on its first task, rather than once per task.
    if [[ $SKIP_PULL -eq 1 || $first_task -eq 0 ]]; then
      args+=(--skip-pull)
    fi
    args+=("${PASSTHRU[@]+"${PASSTHRU[@]}"}")

    echo
    echo "==> $model / $task"
    # A nonzero exit means some cases did not match, which is a normal result
    # here, so record it and carry on.
    if ! "$PYTHON" "${args[@]}"; then
      FAILED+=("$model/$task")
    fi
    first_task=0
    n_runs=$((n_runs + 1))
  done

  if [[ $UNLOAD -eq 1 ]]; then
    echo
    echo "--- unloading $model ---"
    unload_model "$model"
  fi
done

# Stitch the per-(task, model) parts back into per-task and combined summaries.
COMBINED="$OUT_DIR/summary.tsv"
: > "$COMBINED"

for entry in "${TASKS[@]}"; do
  task="${entry%%:*}"
  task_summary="$OUT_DIR/$task/summary.tsv"
  : > "$task_summary"
  for part in "$PARTS/${task}__"*.tsv; do
    [[ -e "$part" ]] || continue
    if [[ ! -s "$task_summary" ]]; then
      head -1 "$part" > "$task_summary"
    fi
    tail -n +2 "$part" >> "$task_summary"
  done
  if [[ -s "$task_summary" ]]; then
    if [[ ! -s "$COMBINED" ]]; then
      { printf 'task\t'; head -1 "$task_summary"; } > "$COMBINED"
    fi
    tail -n +2 "$task_summary" | sed "s/^/$task\t/" >> "$COMBINED"
  fi
done

rm -rf "$PARTS"

# Roll the combined rows up per task and model.
BY_MODEL="$OUT_DIR/by_model.tsv"
if [[ -s "$COMBINED" ]]; then
  awk -F'\t' '
    NR == 1 {
      for (i = 1; i <= NF; i++) col[$i] = i
      next
    }
    {
      key = $col["task"] SUBSEP $col["model"]
      seen[key] = 1
      total[key]++
      status[key "" SUBSEP $col["status"]]++
      # "match" tells a byte-exact JSON hit from one matched on the resolved
      # plan. Older summaries lack the column; those roll up as exact.
      if ("match" in col) kind[key SUBSEP $col["match"]]++
      if ("source" in col && $col["source"] == "reused") reused[key]++
      secs[key] += $col["elapsed_sec"]
    }
    END {
      printf "task\tmodel\ttotal\tpass\tpass_exact\tpass_resolved\tfail\terror\treused\tpass_rate\tmean_sec\n"
      for (k in seen) {
        split(k, p, SUBSEP)
        t = total[k]
        pass = status[k SUBSEP "PASS"] + 0
        exact = kind[k SUBSEP "exact"] + 0
        printf "%s\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%.1f%%\t%.2f\n", p[1], p[2], t, pass, \
          exact, pass - exact, \
          status[k SUBSEP "FAIL"] + 0, status[k SUBSEP "ERROR"] + 0, reused[k] + 0, \
          (t ? 100 * pass / t : 0), (t ? secs[k] / t : 0)
      }
    }
  ' "$COMBINED" | { read -r hdr; echo "$hdr"; sort; } > "$BY_MODEL"
fi

echo
echo "Runs: $n_runs (${#MODELS[@]} models x ${#TASKS[@]} tasks)"
echo "Combined summary: $COMBINED"
if [[ -s "$BY_MODEL" ]]; then
  echo "Per-model rollup: $BY_MODEL"
  echo
  column -t -s $'\t' "$BY_MODEL" 2>/dev/null || cat "$BY_MODEL"
fi
if [[ ${#FAILED[@]} -gt 0 ]]; then
  echo
  echo "Runs with non-passing cases: ${#FAILED[@]}"
fi
