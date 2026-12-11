#!/usr/bin/env bash
# 40 SWE-bench Verified instances. TTL 2 s. Concurrency 1 then 4.
# Arrivals are one session per second, in arrival order.
# Tool gaps alternate under and over 2 s. Continuum pins; adaptive2 quantizes on that drop.
# ZIPCACHE stays unset. Do not boot with scheduling-policy fcfs: that never pins.
set -uo pipefail

REPO=/data/CSE291_LLM_Agent_Sys/agentic_pipeline
RES=/data/cse291-results
VLLM_PY=/data/envs/vllm/bin/python
INSTANCES="${INSTANCES_FILE:-/data/swebench/instances_verified.jsonl}"
MANIFEST="${RES}/adaptive2-verified-manifest.json"
LOG="${RES}/adaptive2-verified-driver.log"
COUNT=40
SEED=291
ARRIVAL_RATE=1
TTL=2
export HF_OVERRIDES='{"max_position_embeddings":131072,"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768,"rope_theta":1000000}}'
export TOOL_CALL_PARSER=hermes
export MAX_MODEL_LEN=30000
export MAX_BATCHED_TOKENS=8192
export KV_CACHE_DTYPE=fp8_per_token_head
unset ZIPCACHE || true
unset ADAPTIVE_CACHE || true
export TOOL_GAP_SEED=2

if [[ ! -f "${INSTANCES}" ]]; then
  echo "instances file not found: ${INSTANCES}" >&2
  exit 2
fi

# A leftover swe-rex container makes run_swebench.sh exit 5 before any session starts.
docker ps --format '{{.Names}}' | while read -r name; do
  if [[ "${name}" == *swe-bench* || "${name}" == *django* || "${name}" == *sphinx* || "${name}" == *sympy* ]]; then
    docker rm -f "${name}" || true
  fi
done

serve_id() {
  echo "serve-a2-c${1}-${2}-kv${KV_CACHE_DTYPE}"
}

kv_of() {
  grep "GPU KV cache size:" "$1" | tail -n 1 | sed -E 's/.*GPU KV cache size: ([0-9,]+) tokens.*/\1/' | tr -d ','
}

learn_blocks() {
  curl -sf http://127.0.0.1:8000/metrics | grep -o 'num_gpu_blocks="[0-9]*"' | head -n 1 | grep -o '[0-9]*' || true
}

boot() {
  local conc="$1"
  local name="$2"
  export MAX_NUM_SEQS="${conc}"
  unset ADAPTIVE_CACHE || true
  unset ADAPTIVE2 || true
  unset ZIPCACHE || true
  if [[ "${name}" == "adaptive2" ]]; then
    export ADAPTIVE2=1
  fi
  local log="${RES}/$(serve_id "${conc}" "${name}")/serve.log"
  local before=0
  if [[ -f "${log}" ]]; then
    before="$(stat -c %Y "${log}")"
  fi
  bash "${REPO}/bench/start_serve.sh" "$(serve_id "${conc}" "${name}")" lru continuum "${TTL}"
  local after=0
  if [[ -f "${log}" ]]; then
    after="$(stat -c %Y "${log}")"
  fi
  if (( after <= before )); then
    echo "STALE_LOG ${log}" >&2
    return 1
  fi
}

record() {
  local conc="$1"
  local name="$2"
  local comparison="$3"
  local pool="$4"
  local run_dir="$5"
  local status="$6"
  "${VLLM_PY}" - << PY
import json
from pathlib import Path
path = Path("${MANIFEST}")
rows = json.loads(path.read_text()) if path.exists() else []
rows.append({
    "concurrency": int("${conc}"),
    "policy": "${name}",
    "comparison": "${comparison}",
    "pool": None if "${pool}" in ("", "null") else int("${pool}"),
    "run_dir": "${run_dir}",
    "exit_status": int("${status}"),
    "rate": ${ARRIVAL_RATE},
    "count": ${COUNT},
    "ttl_s": ${TTL},
})
path.write_text(json.dumps(rows, indent=2) + "\n")
PY
}

latest_run() {
  ls -1dt "${RES}/swebench-verified-c${1}-b${1}-t8192-l30000-lru-pcontinuum-a2-${2}-"* 2>/dev/null | head -n 1 || true
}

run_agent() {
  local conc="$1"
  local name="$2"
  local previous
  export TOOL_GAP_PATH="${RES}/adaptive2-gap-c${conc}-${name}.json"
  rm -f "${TOOL_GAP_PATH}"
  previous="$(latest_run "${conc}" "${name}")"
  AGENT_STATUS=0
  SERVE_RUN_ID="$(serve_id "${conc}" "${name}")" \
  CONCURRENCY="${conc}" \
  MAX_MODEL_LEN=30000 \
  MAX_NUM_SEQS="${conc}" \
  MAX_BATCHED_TOKENS=8192 \
  EVICTION_POLICY=lru \
  PREEMPTION_POLICY=continuum \
  COUNT="${COUNT}" \
  RATE="${ARRIVAL_RATE}" \
  SEED="${SEED}" \
  TOOL_TIMEOUT_S=10 \
  RUN_TAG="a2-${name}" \
  INSTANCES_FILE="${INSTANCES}" \
  RESULTS_ROOT="${RES}" \
    bash "${REPO}/experiments/run_swebench.sh" || AGENT_STATUS=$?
  AGENT_DIR="$(latest_run "${conc}" "${name}")"
  if [[ "${AGENT_DIR}" == "${previous}" ]]; then
    AGENT_DIR=""
  fi
}

one_cell() {
  local conc="$1"
  local name="$2"
  local want_pool="${3:-}"
  echo "CELL c=${conc} ${name}"
  if ! boot "${conc}" "${name}"; then
    echo "BOOT_FAIL c=${conc} ${name}"
    record "${conc}" "${name}" "dead" "" "" "1"
    return 0
  fi
  local pool
  pool="$(kv_of "${RES}/$(serve_id "${conc}" "${name}")/serve.log" || true)"
  echo "KV c=${conc} ${name} ${pool:-none}"
  if [[ -z "${pool}" ]]; then
    record "${conc}" "${name}" "dead" "" "" "1"
    return 0
  fi
  if [[ -n "${want_pool}" && "${pool}" != "${want_pool}" ]]; then
    echo "ABORT pool c=${conc} ${name} want=${want_pool} got=${pool}"
    record "${conc}" "${name}" "aborted_pool_mismatch" "${pool}" "" "1"
    return 0
  fi
  if [[ "${name}" == "continuum" ]]; then
    local blocks
    blocks="$(learn_blocks)"
    if [[ -n "${blocks}" ]]; then
      export NUM_GPU_BLOCKS_OVERRIDE="${blocks}"
      echo "PIN c=${conc} blocks=${blocks}"
    fi
  fi
  run_agent "${conc}" "${name}"
  if [[ "${name}" == "adaptive2" ]]; then
    unset NUM_GPU_BLOCKS_OVERRIDE || true
  fi
  if [[ "${AGENT_STATUS}" -ne 0 || -z "${AGENT_DIR}" || ! -f "${AGENT_DIR}/cell_done.json" ]]; then
    echo "CELL_DEAD c=${conc} ${name} status=${AGENT_STATUS}"
    record "${conc}" "${name}" "dead" "${pool}" "${AGENT_DIR}" "${AGENT_STATUS}"
  else
    echo "CELL_DONE c=${conc} ${name} ${AGENT_DIR}"
    record "${conc}" "${name}" "ran" "${pool}" "${AGENT_DIR}" "0"
  fi
}

echo "[]" > "${MANIFEST}"
for conc in 1 4; do
  unset NUM_GPU_BLOCKS_OVERRIDE || true
  one_cell "${conc}" continuum
  ctrl_pool="$(kv_of "${RES}/$(serve_id "${conc}" continuum)/serve.log" || true)"
  one_cell "${conc}" adaptive2 "${ctrl_pool}"
  unset NUM_GPU_BLOCKS_OVERRIDE || true
done
echo ADAPTIVE2_VERIFIED_DONE
