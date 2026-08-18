#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: extract_vlm_llm_io.sh [options] <svlr_log_path> [output_dir]

Extracts VLM/LLM input/output blocks from an SVLR log, grouped by episode.

Options:
  --only-success       Keep only episodes marked result=Success in eval_log.txt.
  --only-failure       Keep only episodes not marked result=Success.
  --eval-log <path>    Path to eval_log.txt. Defaults to auto-discovery under
                       <dir of svlr.log>/eval_result/**/eval_log.txt.
  -h, --help           Show this help.

Episode numbering:
  svlr.log episode_id is 1-based; eval_log.txt episode_id is 0-based. Output
  files and the manifest use the eval_log numbering (log episode_id minus the
  first one seen), so ep000 == "episode_id=0" in eval_log.txt.

Outputs:
  manifest.tsv                   One row per extracted block.
  ep###_vlm_input_##.txt
  ep###_vlm_output_##.txt
  ep###_llm_input_##.txt
  ep###_llm_output_##.txt

Examples:
  ./scripts/extract_vlm_llm_io.sh ./svlr.log
  ./scripts/extract_vlm_llm_io.sh --only-success ./svlr.log ./tmp/prompt_extract
  ./scripts/extract_vlm_llm_io.sh --only-success --eval-log ./run/eval_log.txt ./svlr.log
EOF
}

FILTER=""
EVAL_LOG=""
POSITIONAL=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --only-success) FILTER="Success"; shift ;;
    --only-failure) FILTER="!Success"; shift ;;
    --eval-log)
      [[ $# -ge 2 ]] || { echo "--eval-log requires a path" >&2; exit 2; }
      EVAL_LOG="$2"; shift 2 ;;
    --eval-log=*) EVAL_LOG="${1#*=}"; shift ;;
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

LOG_PATH="${POSITIONAL[0]}"
OUT_DIR="${POSITIONAL[1]:-./prompt_extract}"

if [[ ! -f "$LOG_PATH" ]]; then
  echo "Log file not found: $LOG_PATH" >&2
  exit 2
fi

# Auto-discover eval_log.txt next to the svlr log when one is needed.
if [[ -z "$EVAL_LOG" ]]; then
  RUN_DIR="$(dirname "$LOG_PATH")"
  FOUND=()
  if [[ -d "$RUN_DIR/eval_result" ]]; then
    while IFS= read -r f; do
      FOUND+=("$f")
    done < <(find "$RUN_DIR/eval_result" -type f -name eval_log.txt | sort)
  fi
  case ${#FOUND[@]} in
    0) : ;;
    1) EVAL_LOG="${FOUND[0]}" ;;
    *)
      if [[ -n "$FILTER" ]]; then
        echo "Multiple eval_log.txt found under $RUN_DIR/eval_result; pass --eval-log:" >&2
        printf '  %s\n' "${FOUND[@]}" >&2
        exit 2
      fi
      ;;
  esac
fi

if [[ -n "$EVAL_LOG" && ! -f "$EVAL_LOG" ]]; then
  echo "Eval log not found: $EVAL_LOG" >&2
  exit 2
fi

if [[ -n "$FILTER" && -z "$EVAL_LOG" ]]; then
  echo "No eval_log.txt found for $LOG_PATH; pass --eval-log <path> to filter by result." >&2
  exit 2
fi

if [[ -n "$EVAL_LOG" ]]; then
  echo "Using eval log: $EVAL_LOG"
fi

mkdir -p "$OUT_DIR"

# Drop artifacts of previous runs so a filtered extraction can't be read
# alongside stale files from an unfiltered one.
find "$OUT_DIR" -maxdepth 1 -type f \
  \( -name 'ep*_vlm_*.txt' -o -name 'ep*_llm_*.txt' \
     -o -name 'vlm_input_*.txt' -o -name 'vlm_output_*.txt' \
     -o -name 'llm_input_*.txt' -o -name 'llm_output_*.txt' \
     -o -name 'manifest.tsv' \) -delete

awk -v outdir="$OUT_DIR" -v evalfile="$EVAL_LOG" -v filter="$FILTER" '
function strip_prefix(line) {
  # Strip the log tag and its single separator space only. Consuming further
  # whitespace here would flatten the indentation of the logged JSON/prompts.
  sub(/^\[[^]]+\] ?/, "", line)
  return line
}

function close_active_file() {
  if (current_file != "") {
    close(current_file)
    current_file = ""
  }
}

# Track brace depth of a VLM response so the block ends with its JSON. Only the
# first VLM response of an episode is followed by "VLM Parsed Output ="; without
# this the later ones would swallow the log lines that come after them.
# Returns true once the object closes. Quoted spans are dropped so braces inside
# string values are not counted.
function json_track(s,   t, n, m) {
  t = s
  gsub(/\\"/, "", t)
  gsub(/"[^"]*"/, "", t)
  n = gsub(/\{/, "", t)
  m = gsub(/\}/, "", t)
  if (n > 0) json_open = 1
  json_depth += n - m
  return (json_open && json_depth <= 0)
}

function episode_tag(ep) {
  return (ep < 0) ? "ep_pre" : sprintf("ep%03d", ep)
}

# Whether this episode survives the --only-* filter.
function keep(ep) {
  if (filter == "") return 1
  if (ep < 0) return 0
  res = (ep in result_of) ? result_of[ep] : ""
  if (filter == "Success") return (res == "Success")
  return (res != "" && res != "Success")
}

function start_block(kind, seq,   fname) {
  close_active_file()
  if (!keep(cur_ep)) return                 # suppress output, keep parsing state
  fname = sprintf("%s_%s_%02d.txt", episode_tag(cur_ep), kind, seq)
  current_file = outdir "/" fname
  printf "" > current_file                  # truncate without writing a line
  close(current_file)
  printf "%s\t%s\t%s\t%s\t%d\t%s\n", \
    (cur_ep < 0 ? "" : cur_ep), (cur_log_ep == "" ? "" : cur_log_ep), \
    ((cur_ep in result_of) ? result_of[cur_ep] : "NA"), kind, seq, fname >> manifest
  kept_eps[cur_ep] = 1
}

function new_episode(log_id) {
  close_active_file()
  state = "none"
  if (first_log_ep == "") first_log_ep = log_id
  cur_log_ep = log_id
  cur_ep = log_id - first_log_ep
  vlm_seq = 0
  llm_seq = 0
  seen_eps[cur_ep] = 1
}

BEGIN {
  state = "none"
  cur_ep = -1           # blocks logged before the first episode reset
  cur_log_ep = ""
  first_log_ep = ""
  vlm_seq = 0
  llm_seq = 0

  if (evalfile != "") {
    while ((getline l < evalfile) > 0) {
      if (match(l, /episode_id=[0-9]+/)) {
        id = substr(l, RSTART + 11, RLENGTH - 11) + 0
        res = "Unknown"
        if (match(l, /result=[A-Za-z_]+/)) res = substr(l, RSTART + 7, RLENGTH - 7)
        result_of[id] = res
        n_eval++
      }
    }
    close(evalfile)
  }

  manifest = outdir "/manifest.tsv"
  print "eval_episode_id\tlog_episode_id\tresult\tkind\tseq\tfile" > manifest
}

{
  raw = $0
  line = strip_prefix(raw)

  if (match(line, /^Resetting SVLR session state \(episode_id=[0-9]+/)) {
    match(line, /episode_id=[0-9]+/)
    new_episode(substr(line, RSTART + 11, RLENGTH - 11) + 0)
    next
  }

  if (index(line, "VLM Prompt =") == 1) {
    vlm_seq++
    state = "vlm_input"
    start_block("vlm_input", vlm_seq)
    sub(/^VLM Prompt = ?/, "", line)
    if (current_file != "") print line >> current_file
    next
  }

  if (state == "vlm_input" && index(line, "VLM Response =") == 1) {
    state = "vlm_output"
    json_depth = 0
    json_open = 0
    start_block("vlm_output", vlm_seq)
    sub(/^VLM Response = ?/, "", line)
    if (current_file != "") print line >> current_file
    if (json_track(line)) {
      close_active_file()
      state = "none"
    }
    next
  }

  if (state == "vlm_output" && index(line, "VLM Parsed Output =") == 1) {
    close_active_file()
    state = "none"
    next
  }

  if (index(line, "Generated Prompt:") == 1) {
    llm_seq++
    state = "llm_input"
    start_block("llm_input", llm_seq)
    next
  }

  if (state == "llm_input" && index(line, "Ollama LLM request:") == 1) {
    close_active_file()
    state = "none"
    next
  }

  if (index(line, "LLM Response:") == 1) {
    # If a response appears without a matching Generated Prompt, still capture it.
    if (llm_seq == 0) llm_seq = 1
    state = "llm_output"
    start_block("llm_output", llm_seq)
    next
  }

  if (state == "llm_output" && index(line, "Actions found in the LLM Response:") == 1) {
    close_active_file()
    state = "none"
    next
  }

  if (state ~ /^(vlm_input|vlm_output|llm_input|llm_output)$/) {
    if (current_file != "") print line >> current_file
    # Tracked even for suppressed episodes so the state machine stays in sync.
    if (state == "vlm_output" && json_track(line)) {
      close_active_file()
      state = "none"
    }
  }
}

END {
  close_active_file()
  close(manifest)

  n_seen = 0
  for (e in seen_eps) n_seen++
  n_kept = 0
  for (e in kept_eps) n_kept++

  if (evalfile != "" && n_eval != n_seen) {
    printf "WARNING: %d episodes in the log but %d in the eval log; check the mapping.\n", \
      n_seen, n_eval > "/dev/stderr"
  }
  printf "Episodes in log: %d | extracted: %d\n", n_seen, n_kept
}
' "$LOG_PATH"

echo "Extracted prompt blocks to: $OUT_DIR"
echo "Manifest: $OUT_DIR/manifest.tsv"
