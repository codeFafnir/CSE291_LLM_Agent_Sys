#!/usr/bin/env bash
# 25 SWE-bench Verified instances. TTL 2 s. Concurrency 1 and 4 only.
# Poisson arrivals at 1 session/s, so the waiting line stays occupied.
set -uo pipefail

REPO=/data/CSE291_LLM_Agent_Sys/agentic_pipeline
RES=/data/cse291-results
VLLM_PY=/data/envs/vllm/bin/python
INSTANCES="${INSTANCES_FILE:-/data/swebench/instances_verified.jsonl}"
MANIFEST="${RES}/verified-gap-manifest.json"
LOG="${RES}/verified-gap-driver.log"
COUNT=25
SEED=291
ARRIVAL_RATE=1
export HF_OVERRIDES='{"max_position_embeddings":131072,"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768,"rope_theta":1000000}}'
export TOOL_CALL_PARSER=hermes
export MAX_MODEL_LEN=30000
export MAX_BATCHED_TOKENS=8192
export KV_CACHE_DTYPE=fp8_per_token_head
export ZIPCACHE=1
export TOOL_GAP_SEED=291

if [[ ! -f "${INSTANCES}" ]]; then
  echo "instances file not found: ${INSTANCES}" >&2
  exit 2
fi

serve_id() {
  echo "serve-verified-gap-c${1}-${2}-kv${KV_CACHE_DTYPE}"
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
  local rate="$7"
  "${VLLM_PY}" - << PY
import json
from pathlib import Path
path = Path("${MANIFEST}")
rows = json.loads(path.read_text()) if path.exists() else []
rows = [row for row in rows if not (row["concurrency"] == int("${conc}") and row["policy"] == "${name}")]
pool = "${pool}"
rows.append({
    "concurrency": int("${conc}"),
    "policy": "${name}",
    "comparison": "${comparison}",
    "pool": None if pool in ("", "null") else int(pool),
    "run_dir": "${run_dir}",
    "serve_id": "$(serve_id "${conc}" "${name}")",
    "exit_status": int("${status}"),
    "rate": float("${rate}"),
})
path.write_text(json.dumps(rows, indent=2) + "\n")
PY
}

mark_mismatch() {
  local conc="$1"
  "${VLLM_PY}" - << PY
import json
from pathlib import Path
path = Path("${MANIFEST}")
rows = json.loads(path.read_text()) if path.exists() else []
for row in rows:
    if row["concurrency"] == int("${conc}") and row["comparison"] == "ran":
        row["comparison"] = "aborted_pool_mismatch"
path.write_text(json.dumps(rows, indent=2) + "\n")
PY
}

latest_run() {
  ls -1dt "${RES}/swebench-verified-c${1}-b${1}-t8192-l30000-lru-pcontinuum-gap-${2}-"* 2>/dev/null | head -n 1 || true
}

run_agent() {
  local conc="$1"
  local name="$2"
  local rate="$3"
  local previous
  export TOOL_GAP_PATH="${RES}/verified-gap-schedule-c${conc}-${name}.json"
  rm -f "${TOOL_GAP_PATH}"
  previous="$(latest_run "${conc}" "${name}")"
  clear_containers || true
  AGENT_STATUS=0
  SERVE_RUN_ID="$(serve_id "${conc}" "${name}")" \
  CONCURRENCY="${conc}" \
  MAX_MODEL_LEN=30000 \
  MAX_NUM_SEQS="${conc}" \
  MAX_BATCHED_TOKENS=8192 \
  EVICTION_POLICY=lru \
  PREEMPTION_POLICY=continuum \
  COUNT="${COUNT}" \
  RATE="${rate}" \
  SEED="${SEED}" \
  TOOL_TIMEOUT_S=10 \
  RUN_TAG="gap-${name}" \
  INSTANCES_FILE="${INSTANCES}" \
  RESULTS_ROOT="${RES}" \
    bash "${REPO}/experiments/run_swebench.sh" || AGENT_STATUS=$?
  AGENT_DIR="$(latest_run "${conc}" "${name}")"
  if [[ "${AGENT_DIR}" == "${previous}" ]]; then
    AGENT_DIR=""
  fi
}

finish_cell() {
  local conc="$1"
  local name="$2"
  local pool="$3"
  local rate="$4"
  if [[ "${AGENT_STATUS}" -ne 0 || -z "${AGENT_DIR}" || ! -f "${AGENT_DIR}/cell_done.json" ]]; then
    echo "CELL_DEAD c=${conc} ${name} status=${AGENT_STATUS}"
    record "${conc}" "${name}" "dead" "${pool:-null}" "${AGENT_DIR}" "${AGENT_STATUS}" "${rate}"
  else
    echo "CELL_DONE c=${conc} ${name} ${AGENT_DIR}"
    record "${conc}" "${name}" "ran" "${pool:-null}" "${AGENT_DIR}" "0" "${rate}"
  fi
}

boot_split() {
  local conc="$1"
  local name="$2"
  local config
  BOOT_POOL=""
  if ! boot "${conc}" "${name}"; then
    echo "BOOT_FAIL c=${conc} ${name}"
    return 1
  fi
  config="${RES}/$(serve_id "${conc}" "${name}")/serve_config.env"
  if ! split_ok "${name}" "${conc}" "${config}"; then
    return 2
  fi
  BOOT_POOL="$(kv_of "${RES}/$(serve_id "${conc}" "${name}")/serve.log" || true)"
  echo "KV c=${conc} ${name} ${BOOT_POOL:-none}"
  if [[ -z "${BOOT_POOL}" ]]; then
    echo "BOOT_FAIL empty pool c=${conc} ${name}"
    return 1
  fi
}

run_matched() {
  local conc="$1"
  local rate="$2"
  local ctrl_pool=""
  local adapt_pool=""
  local attempt
  echo "CELL c=${conc} continuum rate=${rate}"
  boot_split "${conc}" continuum
  local boot_status=$?
  if [[ "${boot_status}" -ne 0 ]]; then
    local comparison="dead"
    if [[ "${boot_status}" -eq 2 ]]; then
      comparison="split_fail"
    fi
    record "${conc}" continuum "${comparison}" "" "" "1" "${rate}"
    record "${conc}" adaptive "${comparison}" "" "" "1" "${rate}"
    return 0
  fi
  ctrl_pool="${BOOT_POOL}"
  run_agent "${conc}" continuum "${rate}"
  finish_cell "${conc}" continuum "${ctrl_pool}" "${rate}"
  for attempt in 1 2 3; do
    echo "CELL c=${conc} adaptive try=${attempt} rate=${rate}"
    boot_split "${conc}" adaptive
    boot_status=$?
    if [[ "${boot_status}" -eq 2 ]]; then
      record "${conc}" adaptive "split_fail" "" "" "1" "${rate}"
      return 0
    fi
    if [[ "${boot_status}" -ne 0 ]]; then
      continue
    fi
    adapt_pool="${BOOT_POOL}"
    echo "POOLS c=${conc} ${ctrl_pool} ${adapt_pool}"
    if [[ "${ctrl_pool}" == "${adapt_pool}" ]]; then
      run_agent "${conc}" adaptive "${rate}"
      finish_cell "${conc}" adaptive "${adapt_pool}" "${rate}"
      return 0
    fi
  done
  echo "CELL c=${conc} reboot both rate=${rate}"
  boot_split "${conc}" continuum
  boot_status=$?
  if [[ "${boot_status}" -ne 0 ]]; then
    echo "ABORT pool c=${conc}"
    mark_mismatch "${conc}"
    record "${conc}" adaptive "aborted_pool_mismatch" "" "" "1" "${rate}"
    return 0
  fi
  ctrl_pool="${BOOT_POOL}"
  run_agent "${conc}" continuum "${rate}"
  finish_cell "${conc}" continuum "${ctrl_pool}" "${rate}"
  boot_split "${conc}" adaptive
  boot_status=$?
  if [[ "${boot_status}" -ne 0 ]]; then
    echo "ABORT pool c=${conc}"
    mark_mismatch "${conc}"
    record "${conc}" adaptive "aborted_pool_mismatch" "${BOOT_POOL:-null}" "" "1" "${rate}"
    return 0
  fi
  adapt_pool="${BOOT_POOL}"
  echo "POOLS c=${conc} ${ctrl_pool} ${adapt_pool}"
  if [[ "${ctrl_pool}" != "${adapt_pool}" ]]; then
    echo "ABORT pool c=${conc}"
    mark_mismatch "${conc}"
    record "${conc}" adaptive "aborted_pool_mismatch" "${adapt_pool}" "" "1" "${rate}"
    return 0
  fi
  run_agent "${conc}" adaptive "${rate}"
  finish_cell "${conc}" adaptive "${adapt_pool}" "${rate}"
}

poll_loop() {
  while true; do
    sleep 900
    python3 - << 'PY'
import json
import time
import urllib.request
from pathlib import Path
res = Path("/data/cse291-results")
runs = sorted(res.glob("swebench-verified-c*-gap-*"), key=lambda p: p.stat().st_mtime)
run = runs[-1] if runs else None
n = 0
bad = 0
http_errors = 0
queue_mean = "na"
cell = "none"
if run and run.is_dir():
    cell = run.name
    sessions = run / "sessions.jsonl"
    if sessions.exists():
        for line in sessions.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            n += 1
            if row.get("status") != "completed":
                bad += 1
    sends = []
    proxy = run / "proxy_requests.jsonl"
    if proxy.exists():
        for line in proxy.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            status = row.get("status")
            if isinstance(status, int) and status >= 400:
                http_errors += 1
            if row.get("t_send") is not None:
                sends.append(float(row["t_send"]))
    spans = res / "otel" / "spans.jsonl"
    if sends and spans.exists():
        start = min(sends)
        values = []
        with spans.open(errors="replace") as handle:
            for line in handle:
                if "time_in_queue" not in line or "llm_request" not in line:
                    continue
                try:
                    export = json.loads(line)
                except json.JSONDecodeError:
                    continue
                for resource in export.get("resourceSpans") or []:
                    for scope in resource.get("scopeSpans") or []:
                        for span in scope.get("spans") or []:
                            if span.get("name") != "llm_request":
                                continue
                            started = span.get("startTimeUnixNano")
                            if started is None:
                                continue
                            arrival = int(started) / 1e9
                            if arrival < start:
                                continue
                            for item in span.get("attributes") or []:
                                if item.get("key") != "gen_ai.latency.time_in_queue":
                                    continue
                                value = item.get("value") or {}
                                number = value.get("doubleValue", value.get("intValue"))
                                if number is not None:
                                    values.append(float(number))
        if values:
            queue_mean = f"{sum(values) / len(values):.4f}"
health = "down"
try:
    urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5).read()
    health = "200"
except Exception:
    health = "down"
print(
    f"STATUS {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} cell={cell} sessions={n}/25 flagged={bad} http_errors={http_errors} queue_mean={queue_mean} health={health}",
    flush=True,
)
PY
  done
}

learn_blocks() {
  curl -sf http://127.0.0.1:8000/metrics | grep -o 'num_gpu_blocks="[0-9]*"' | head -n 1 | grep -o '[0-9]*' || true
}

continuum_pool() {
  local conc="$1"
  "${VLLM_PY}" - << PY
import json
from pathlib import Path
path = Path("${MANIFEST}")
if not path.exists():
    raise SystemExit
for row in json.loads(path.read_text()):
    if row["concurrency"] == int("${conc}") and row["policy"] == "continuum" and row["comparison"] == "ran" and row.get("run_dir"):
        if (Path(row["run_dir"]) / "cell_done.json").exists() and row.get("pool"):
            print(row["pool"])
            raise SystemExit
PY
}

run_pinned() {
  local conc="$1"
  local rate="$2"
  local blocks=""
  local ctrl_pool=""
  unset NUM_GPU_BLOCKS_OVERRIDE
  echo "CELL c=${conc} continuum rate=${rate}"
  boot_split "${conc}" continuum
  local boot_status=$?
  if [[ "${boot_status}" -ne 0 ]]; then
    record "${conc}" continuum "dead" "" "" "1" "${rate}"
    record "${conc}" adaptive "dead" "" "" "1" "${rate}"
    return 0
  fi
  blocks="$(learn_blocks)"
  if [[ -z "${blocks}" ]]; then
    echo "NO_BLOCKS c=${conc}"
    record "${conc}" continuum "dead" "${BOOT_POOL}" "" "1" "${rate}"
    record "${conc}" adaptive "dead" "" "" "1" "${rate}"
    return 0
  fi
  export NUM_GPU_BLOCKS_OVERRIDE="${blocks}"
  echo "PIN c=${conc} blocks=${blocks}"
  boot_split "${conc}" continuum
  boot_status=$?
  if [[ "${boot_status}" -ne 0 ]]; then
    unset NUM_GPU_BLOCKS_OVERRIDE
    record "${conc}" continuum "dead" "" "" "1" "${rate}"
    record "${conc}" adaptive "dead" "" "" "1" "${rate}"
    return 0
  fi
  ctrl_pool="${BOOT_POOL}"
  run_agent "${conc}" continuum "${rate}"
  finish_cell "${conc}" continuum "${ctrl_pool}" "${rate}"
  echo "CELL c=${conc} adaptive rate=${rate}"
  boot_split "${conc}" adaptive
  boot_status=$?
  if [[ "${boot_status}" -ne 0 || "${BOOT_POOL}" != "${ctrl_pool}" ]]; then
    echo "PIN_FAIL c=${conc} ${ctrl_pool} ${BOOT_POOL:-none}"
    unset NUM_GPU_BLOCKS_OVERRIDE
    mark_mismatch "${conc}"
    record "${conc}" adaptive "aborted_pool_mismatch" "${BOOT_POOL:-null}" "" "1" "${rate}"
    return 0
  fi
  run_agent "${conc}" adaptive "${rate}"
  finish_cell "${conc}" adaptive "${BOOT_POOL}" "${rate}"
  unset NUM_GPU_BLOCKS_OVERRIDE
}

resume_adaptive() {
  local conc="$1"
  local rate="$2"
  local pool="$3"
  local blocks=""
  blocks="$(learn_blocks)"
  if [[ -z "${blocks}" ]]; then
    echo "NO_BLOCKS resume c=${conc}"
    record "${conc}" adaptive "dead" "" "" "1" "${rate}"
    return 0
  fi
  export NUM_GPU_BLOCKS_OVERRIDE="${blocks}"
  echo "PIN c=${conc} blocks=${blocks} resume pool=${pool}"
  boot_split "${conc}" adaptive
  local boot_status=$?
  unset NUM_GPU_BLOCKS_OVERRIDE
  if [[ "${boot_status}" -ne 0 || "${BOOT_POOL}" != "${pool}" ]]; then
    echo "PIN_FAIL resume c=${conc} want=${pool} got=${BOOT_POOL:-none}"
    record "${conc}" adaptive "aborted_pool_mismatch" "${BOOT_POOL:-null}" "" "1" "${rate}"
    return 0
  fi
  run_agent "${conc}" adaptive "${rate}"
  finish_cell "${conc}" adaptive "${BOOT_POOL}" "${rate}"
}

if [[ ! -s "${MANIFEST}" ]]; then
  echo "[]" > "${MANIFEST}"
fi
poll_loop >> "${LOG}" 2>&1 &
echo $! > /tmp/verified-gap-poll.pid

echo "RESTART cells=c1,c4 rate=${ARRIVAL_RATE} count=${COUNT} pin=1"
POOL1="$(continuum_pool 1 || true)"
if [[ -n "${POOL1}" ]]; then
  echo "RESUME c=1 continuum pool=${POOL1}"
  resume_adaptive 1 "${ARRIVAL_RATE}" "${POOL1}"
else
  run_pinned 1 "${ARRIVAL_RATE}"
fi
POOL4="$(continuum_pool 4 || true)"
if [[ -n "${POOL4}" ]]; then
  echo "RESUME c=4 continuum pool=${POOL4}"
  resume_adaptive 4 "${ARRIVAL_RATE}" "${POOL4}"
else
  run_pinned 4 "${ARRIVAL_RATE}"
fi

kill "$(cat /tmp/verified-gap-poll.pid)" 2>/dev/null || true
PYTHONPATH="${REPO}/swesmith:${REPO}/experiments" "${VLLM_PY}" "${REPO}/experiments/verified_gap_report.py" || echo "REPORT_FAIL"
echo VERIFIED_GAP_DONE
