#!/usr/bin/env bash
# 30 SWE-bench Verified instances. TTL 2 s. Concurrency 1, 2, 4. Both policies.
set -uo pipefail

REPO=/data/CSE291_LLM_Agent_Sys/agentic_pipeline
RES=/data/cse291-results
VLLM_PY=/data/envs/vllm/bin/python
INSTANCES="${INSTANCES_FILE:-/data/swebench/instances_verified.jsonl}"
MANIFEST="${RES}/verified-ttl2-manifest.json"
LOG="${RES}/verified-ttl2-driver.log"
export HF_OVERRIDES='{"max_position_embeddings":131072,"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768,"rope_theta":1000000}}'
export TOOL_CALL_PARSER=hermes
export MAX_MODEL_LEN=30000
export MAX_BATCHED_TOKENS=8192
export KV_CACHE_DTYPE=fp8_per_token_head
export ZIPCACHE=1

if [[ ! -f "${INSTANCES}" ]]; then
  echo "instances file not found: ${INSTANCES}" >&2
  exit 2
fi

serve_id() {
  echo "serve-verified-ttl2-c${1}-${2}-kv${KV_CACHE_DTYPE}"
}

kv_of() {
  grep "GPU KV cache size:" "$1" | tail -n 1 | sed -E 's/.*GPU KV cache size: ([0-9,]+) tokens.*/\1/' | tr -d ','
}

serve_cmd() {
  local pid
  pid="$(pgrep -f '/bin/vllm serve' | head -n 1 || true)"
  if [[ -z "${pid}" ]]; then
    echo ""
    return 0
  fi
  tr '\0' '\n' < "/proc/${pid}/cmdline" | paste -sd ' ' -
}

boot() {
  local conc="$1"
  local name="$2"
  export MAX_NUM_SEQS="${conc}"
  if [[ "${name}" == "adaptive" ]]; then
    export ADAPTIVE_CACHE=1
  else
    unset ADAPTIVE_CACHE
  fi
  bash "${REPO}/bench/start_serve.sh" "$(serve_id "${conc}" "${name}")" lru continuum 2
}

split_ok() {
  local name="$1"
  local conc="$2"
  local config="$3"
  local cmd
  cmd="$(serve_cmd)"
  if ! grep -q 'ZIPCACHE_PACK=1' "${config}"; then
    echo "SPLIT_FAIL ${name} missing ZIPCACHE_PACK c=${conc}"
    return 1
  fi
  if [[ "${name}" == "continuum" ]]; then
    if grep -q 'OffloadingConnector' "${config}" || grep -q 'kv-transfer-config' <<< "${cmd}"; then
      echo "SPLIT_FAIL continuum has connector c=${conc}"
      return 1
    fi
    return 0
  fi
  if ! grep -q 'OffloadingConnector' "${config}" || ! grep -q 'kv-transfer-config' <<< "${cmd}"; then
    echo "SPLIT_FAIL adaptive missing connector c=${conc}"
    return 1
  fi
}

clear_containers() {
  PYTHONPATH="${REPO}/swesmith" "${VLLM_PY}" - << PY
import run
from pathlib import Path
images = sorted({i for i in run.images_of(Path("${INSTANCES}"))})
result = run.cleanup_swerex_containers("docker", images, 0.0)
print(f"CLEARED removed={result.removed}")
PY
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
    "serve_id": "$(serve_id "${conc}" "${name}")",
    "exit_status": int("${status}"),
})
path.write_text(json.dumps(rows, indent=2) + "\n")
PY
}

run_cell() {
  local conc="$1"
  local name="$2"
  local serve
  serve="$(serve_id "${conc}" "${name}")"
  echo "CELL c=${conc} ${name}"
  clear_containers || true
  if ! boot "${conc}" "${name}"; then
    echo "CELL_DEAD boot c=${conc} ${name}"
    record "${conc}" "${name}" "dead" "" "" "1"
    return 0
  fi
  local config="${RES}/${serve}/serve_config.env"
  if ! split_ok "${name}" "${conc}" "${config}"; then
    record "${conc}" "${name}" "split_fail" "" "" "1"
    return 0
  fi
  local pool
  pool="$(kv_of "${RES}/${serve}/serve.log")"
  echo "KV c=${conc} ${name} ${pool}"
  local status=0
  SERVE_RUN_ID="${serve}" \
  CONCURRENCY="${conc}" \
  MAX_MODEL_LEN=30000 \
  MAX_NUM_SEQS="${conc}" \
  MAX_BATCHED_TOKENS=8192 \
  EVICTION_POLICY=lru \
  PREEMPTION_POLICY=continuum \
  COUNT=30 \
  RATE=1000000 \
  SEED=291 \
  TOOL_TIMEOUT_S=10 \
  RUN_TAG="ttl2-${name}" \
  INSTANCES_FILE="${INSTANCES}" \
  RESULTS_ROOT="${RES}" \
    bash "${REPO}/experiments/run_swebench.sh" || status=$?
  local run_dir
  run_dir="$(ls -1dt ${RES}/swebench-verified-c${conc}-b${conc}-t8192-l30000-lru-pcontinuum-ttl2-${name}-* 2>/dev/null | head -n 1 || true)"
  if [[ "${status}" -ne 0 || -z "${run_dir}" || ! -f "${run_dir}/cell_done.json" ]]; then
    echo "CELL_DEAD c=${conc} ${name} status=${status}"
    record "${conc}" "${name}" "dead" "${pool:-null}" "${run_dir}" "${status}"
  else
    echo "CELL_DONE c=${conc} ${name} ${run_dir}"
    record "${conc}" "${name}" "ran" "${pool:-null}" "${run_dir}" "0"
  fi
  sleep 3
}

poll_loop() {
  while true; do
    sleep 900
    python3 - << 'PY'
import json, time
from pathlib import Path
res = Path("/data/cse291-results")
logs = sorted(res.glob("swebench-verified-c*-ttl2-*/sessions.jsonl"), key=lambda p: p.stat().st_mtime)
latest = logs[-1] if logs else None
n = 0
bad = 0
if latest and latest.exists():
    for line in latest.read_text().splitlines():
        if not line.strip():
            continue
        n += 1
        if json.loads(line).get("status") not in ("completed", None):
            bad += 1
health = "down"
import urllib.request
try:
    urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5).read()
    health = "200"
except Exception:
    health = "down"
cell = latest.parent.name if latest else "none"
print(f"STATUS {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} cell={cell} sessions={n} flagged={bad} health={health}", flush=True)
PY
  done
}

: > "${MANIFEST}"
echo "[]" > "${MANIFEST}"
poll_loop >> "${LOG}" 2>&1 &
echo $! > /tmp/verified-ttl2-poll.pid

for conc in 1 2 4; do
  run_cell "${conc}" continuum
  ctrl_pool="$(kv_of "${RES}/$(serve_id "${conc}" continuum)/serve.log" || true)"
  run_cell "${conc}" adaptive
  adapt_pool="$(kv_of "${RES}/$(serve_id "${conc}" adaptive)/serve.log" || true)"
  echo "POOLS c=${conc} ${ctrl_pool:-none} ${adapt_pool:-none}"
  if [[ -z "${ctrl_pool}" || "${ctrl_pool}" != "${adapt_pool}" ]]; then
    echo "ABORT pool c=${conc}"
    "${VLLM_PY}" - << PY
import json
from pathlib import Path
path = Path("${MANIFEST}")
rows = json.loads(path.read_text())
for row in rows:
    if row["concurrency"] == ${conc} and row["comparison"] == "ran":
        row["comparison"] = "aborted_pool_mismatch"
path.write_text(json.dumps(rows, indent=2) + "\n")
PY
  fi
done

kill "$(cat /tmp/verified-ttl2-poll.pid)" 2>/dev/null || true
PYTHONPATH="${REPO}/swesmith:${REPO}/experiments" "${VLLM_PY}" "${REPO}/experiments/verified_ttl2_report.py" || echo "REPORT_FAIL"
echo VERIFIED_TTL2_DONE
