#!/usr/bin/env bash
# Runs on the GPU box. Replay grid: one server restart per KV cache dtype, every concurrency of that dtype before the next restart.
#
#   CORPUS=/data/.../corpus COUNT=30 S_PILOT=53.43291572729746 SEED=291 UPSTREAM=http://127.0.0.1:8000 PROXY_PORT=8100 \
#   experiments/run_matrix.sh
#
# Required env: CORPUS COUNT S_PILOT SEED UPSTREAM PROXY_PORT.
# Cells: float16 x C{1,2,4}, fp8_per_token_head x C{1,2,4}, fp8_e4m3 x C{4}; lru/fcfs, 8 seqs, 8192 tokens, GAP_SCALE=1.
# Each cell's arrival rate is C / S_PILOT, so concurrency changes the offered load.
# A cell fails when run_replay.sh exits non-zero or its cell_done.json status is aborted (degraded is not a failure).
# A failed server restart fails all of that dtype's cells. The matrix continues after any failure.
# Exit code: 0 when every cell finished, 1 when any cell failed, 2 bad env.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESULTS_ROOT="${RESULTS_ROOT:-/data/cse291-results}"

for name in CORPUS COUNT S_PILOT SEED UPSTREAM PROXY_PORT; do
  if [[ -z "${!name:-}" ]]; then echo "missing required env var: ${name}" >&2; exit 2; fi
done

EVICTION=lru
PREEMPTION=fcfs
MAX_NUM_SEQS=8
MAX_BATCHED_TOKENS=8192
MAX_MODEL_LEN=30000
MAX_RESTARTS=2
GAP_SCALE=1

FAILED_CELLS=()
TOTAL_CELLS=0

# run_cell <kv_dtype> <serve_run_id> <concurrency>
run_cell() {
  local kv_dtype="$1" serve_run_id="$2" conc="$3"
  local label="kv=${kv_dtype} C=${conc}"
  local status=0 rate cell_status
  local marker="${RESULTS_ROOT}/.matrix_marker_$$"
  rate="$(python3 -c "print(${conc} / ${S_PILOT})")"
  TOTAL_CELLS=$((TOTAL_CELLS + 1))
  echo "=== cell: ${label} rate=${rate} (serve ${serve_run_id})"
  touch "${marker}"
  env SERVE_RUN_ID="${serve_run_id}" KV_CACHE_DTYPE="${kv_dtype}" MAX_RESTARTS="${MAX_RESTARTS}" CONCURRENCY="${conc}" \
    MAX_MODEL_LEN="${MAX_MODEL_LEN}" MAX_NUM_SEQS="${MAX_NUM_SEQS}" MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS}" \
    EVICTION_POLICY="${EVICTION}" PREEMPTION_POLICY="${PREEMPTION}" \
    GAP_SCALE="${GAP_SCALE}" RUN_TAG="kv${kv_dtype}" \
    RATE="${rate}" COUNT="${COUNT}" SEED="${SEED}" CORPUS="${CORPUS}" \
    UPSTREAM="${UPSTREAM}" PROXY_PORT="${PROXY_PORT}" \
    bash "${REPO_ROOT}/experiments/run_replay.sh" || status=$?
  echo "=== cell exit: ${status} (${label})"
  if [[ "${status}" != "0" ]]; then
    FAILED_CELLS+=("${label} exit=${status}")
  else
    # RUN_TAG makes the run dir name unique per dtype; take this cell's newest dir.
    local done_file
    done_file="$(find "${RESULTS_ROOT}" -maxdepth 2 -name cell_done.json -newer "${marker}" -path "*-kv${kv_dtype}-*" | sort | tail -n 1)"
    if [[ -z "${done_file}" ]]; then
      echo "=== cell_done.json not found (${label})" >&2
      FAILED_CELLS+=("${label} cell_done.json not found under ${RESULTS_ROOT}")
    elif ! cell_status="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["status"])' "${done_file}")"; then
      echo "=== cell_done.json unreadable (${label}) ${done_file}" >&2
      FAILED_CELLS+=("${label} cell_done.json unreadable: ${done_file}")
    else
      echo "=== cell status: ${cell_status} (${label}) ${done_file}"
      if [[ "${cell_status}" == "aborted" ]]; then FAILED_CELLS+=("${label} status=aborted"); fi
    fi
  fi
  rm -f "${marker}"
}

# run_dtype <kv_dtype> <concurrency...>
# Restarts the server once, then runs every concurrency.
run_dtype() {
  local kv_dtype="$1"
  shift
  local serve_run_id="serve-grid-kv${kv_dtype}"
  local status=0
  echo "##### dtype: ${kv_dtype} (${serve_run_id})"
  env KV_CACHE_DTYPE="${kv_dtype}" MAX_NUM_SEQS="${MAX_NUM_SEQS}" MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS}" \
    bash "${REPO_ROOT}/bench/start_serve.sh" "${serve_run_id}" "${EVICTION}" "${PREEMPTION}" || status=$?
  echo "##### restart exit: ${status} (${serve_run_id})"
  local conc
  for conc in "$@"; do
    if [[ "${status}" != "0" ]]; then
      TOTAL_CELLS=$((TOTAL_CELLS + 1))
      echo "=== cell: kv=${kv_dtype} C=${conc} skipped, restart failed"
      FAILED_CELLS+=("kv=${kv_dtype} C=${conc} restart exit=${status}")
      continue
    fi
    run_cell "${kv_dtype}" "${serve_run_id}" "${conc}"
  done
}

run_dtype float16 1 2 4
run_dtype fp8_per_token_head 1 2 4
run_dtype fp8_e4m3 4

echo "##### matrix done: ${TOTAL_CELLS} cells, ${#FAILED_CELLS[@]} failed"
if [[ ${#FAILED_CELLS[@]} -gt 0 ]]; then
  printf 'failed: %s\n' "${FAILED_CELLS[@]}"
  exit 1
fi
