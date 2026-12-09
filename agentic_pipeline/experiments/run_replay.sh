#!/usr/bin/env bash
# Run ONE replay cell: recorded SWE-smith sessions replayed through the session proxy against a running vLLM.
# No docker, no sweagent: only the recorded requests, tool gaps (scaled by GAP_SCALE) and Poisson arrivals with in-flight cap C.
#
#   SERVE_RUN_ID=...-kvfp8_e4m3 KV_CACHE_DTYPE=fp8_e4m3 MAX_RESTARTS=2 CONCURRENCY=4 MAX_MODEL_LEN=30000 MAX_NUM_SEQS=8 MAX_BATCHED_TOKENS=8192 \
#   EVICTION_POLICY=lru PREEMPTION_POLICY=fcfs COUNT=40 RATE=0.02 SEED=0 GAP_SCALE=1 CORPUS=/data/.../corpus \
#   UPSTREAM=http://127.0.0.1:8000 PROXY_PORT=8100 experiments/run_replay.sh
#
# Required env: SERVE_RUN_ID (must contain kv${KV_CACHE_DTYPE}) KV_CACHE_DTYPE MAX_RESTARTS CONCURRENCY MAX_MODEL_LEN MAX_NUM_SEQS
#   MAX_BATCHED_TOKENS EVICTION_POLICY PREEMPTION_POLICY
#   RATE (sessions/s) COUNT SEED GAP_SCALE (1 = recorded gaps) CORPUS (<corpus>/<session>/tNNN.json + proxy_requests.jsonl)
#   UPSTREAM (vLLM base url) PROXY_PORT.
# Optional env: RUN_TAG; NO_SPECULATOR=1 (server started without a speculator: skip the spec-live gate);
#   RESULTS_ROOT VLLM_PY override the box defaults below.
# Exit codes: 2 bad env, 3 speculator not live, 4 /reset_prefix_cache did not return success true, 6 proxy did not start.
# SERVE_RUN_ID is the RUN_ID the server was started with, so its serve.log and knobs are copied in.
# The run dir ends with proxy_requests.jsonl, recorded/, replay_results.jsonl, sessions_status.jsonl, oom_events.jsonl,
# report/ and cell_done.json. A dead server or failed step is recorded in cell_done.json, not fatal.
# When replay exits 5 (engine dead) the server is restarted via bench/start_serve.sh, the prefix cache is reset and replay reruns
# without the sessions already completed or failed, at most MAX_RESTARTS times. cell_done.json status is complete (replay exit 0,
# no OOM event, no failed session), degraded (replay exit 0 with an OOM event or failed session) or aborted (any other replay exit).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESULTS_ROOT="${RESULTS_ROOT:-/data/cse291-results}"
VLLM_PY="${VLLM_PY:-/data/envs/vllm/bin/python}"

for name in SERVE_RUN_ID KV_CACHE_DTYPE MAX_RESTARTS CONCURRENCY MAX_MODEL_LEN MAX_NUM_SEQS MAX_BATCHED_TOKENS EVICTION_POLICY PREEMPTION_POLICY \
  RATE COUNT SEED GAP_SCALE CORPUS UPSTREAM PROXY_PORT; do
  if [[ -z "${!name:-}" ]]; then echo "missing required env var: ${name}" >&2; exit 2; fi
done

if [[ "${SERVE_RUN_ID}" != *"kv${KV_CACHE_DTYPE}"* ]]; then
  echo "SERVE_RUN_ID must contain kv${KV_CACHE_DTYPE}, got ${SERVE_RUN_ID}" >&2
  exit 2
fi

START_EPOCH="$(date +%s)"
UTC_START="$(date -u +%Y%m%dT%H%M%SZ)"
RUN_ID="replay-c${CONCURRENCY}-b${MAX_NUM_SEQS}-t${MAX_BATCHED_TOKENS}-l${MAX_MODEL_LEN}-${EVICTION_POLICY}-p${PREEMPTION_POLICY}${RUN_TAG:+-${RUN_TAG}}-${UTC_START}"
RUN_DIR="${RESULTS_ROOT}/${RUN_ID}"
SERVE_DIR="${RESULTS_ROOT}/${SERVE_RUN_ID}"
mkdir -p "${RUN_DIR}/recorded"
cp "${SERVE_DIR}/serve_config.env" "${RUN_DIR}/serve_config.env"
SERVE_LOG_OFFSET="$(wc -c < "${SERVE_DIR}/serve.log")"

curl -sf "${UPSTREAM}/v1/models" > /dev/null

# Send one request and require speculative decoding to be live, else this cell is not comparable.
curl -sf "${UPSTREAM}/v1/chat/completions" -H 'Content-Type: application/json' \
  -d "{\"model\":\"Qwen/Qwen3-14B-AWQ\",\"messages\":[{\"role\":\"user\",\"content\":\"Count from 1 to 40.\"}],\"max_tokens\":128}" > /dev/null
METRICS="$(curl -sf "${UPSTREAM}/metrics")"
LIVE="$(awk '/^vllm:spec_decode_num_draft_tokens_total/ {s+=$NF} END {print (s>0)}' <<< "${METRICS}")"
if [[ "${LIVE}" != "1" && "${NO_SPECULATOR:-0}" != "1" ]]; then
  echo "speculator not live on vllm; discard this run" >&2
  exit 3
fi

# Every cell starts from an empty prefix cache (the spec-live request above is already finished, so nothing holds blocks).
reset_prefix_cache() {
  local body
  body="$(curl -sf -X POST "${UPSTREAM}/reset_prefix_cache" || true)"
  if ! "${VLLM_PY}" -c 'import json, sys; sys.exit(0 if json.loads(sys.argv[1]).get("success") is True else 1)' "${body:-null}" 2> /dev/null; then
    echo "reset_prefix_cache did not return success true (got: ${body:-<no response>}); cell failed" >&2
    exit 4
  fi
}
reset_prefix_cache

PROXY_PID=""
COLLECTOR_PID=""
DMON_PID=""
trap 'kill ${PROXY_PID} ${COLLECTOR_PID} ${DMON_PID} 2>/dev/null || true' EXIT

"${VLLM_PY}" "${REPO_ROOT}/swesmith/session_proxy.py" \
  --upstream "${UPSTREAM}" --port "${PROXY_PORT}" \
  --log-path "${RUN_DIR}/proxy_requests.jsonl" --record-dir "${RUN_DIR}/recorded" &
PROXY_PID=$!
PROXY_UP=0
for _ in $(seq 1 100); do
  if curl -sf "http://127.0.0.1:${PROXY_PORT}/healthz" > /dev/null; then PROXY_UP=1; break; fi
  sleep 0.3
done
if [[ "${PROXY_UP}" != "1" ]]; then echo "session proxy did not answer on port ${PROXY_PORT}" >&2; exit 6; fi
# report.py must never hit a missing file when no request reaches the proxy.
touch "${RUN_DIR}/proxy_requests.jsonl" "${RUN_DIR}/tool_spans.jsonl"

WINDOW_START="$(date +%s.%N)"
start_collector() {
  "${VLLM_PY}" "${REPO_ROOT}/bench/collect_server_metrics.py" \
    --engine vllm --url "${UPSTREAM}/metrics" \
    --out "${RUN_DIR}/server_metrics.jsonl" --interval-s 1 --timeout-s 5 &
  COLLECTOR_PID=$!
}
start_collector
nvidia-smi dmon -s pucvmet -d 1 > "${RUN_DIR}/gpu_dmon.log" &
DMON_PID=$!

# Each step records its exit status instead of aborting, so a dead server still yields cell_done.json.
STEP_STATUS=()
run_step() {
  local name="$1"
  shift
  local status=0
  "$@" || status=$?
  STEP_STATUS+=("${name}=${status}")
  LAST_STATUS="${status}"
}

# One replay attempt writes into its own dir; results and session statuses are appended to the run-level files.
# serve.log is appended to on restart, so each OOM event reads only the log written since its attempt started.
SKIP_FILE="${RUN_DIR}/skip_sessions.txt"
STATUS_FILE="${RUN_DIR}/sessions_status.jsonl"
EVENTS_FILE="${RUN_DIR}/oom_events.jsonl"
touch "${STATUS_FILE}" "${EVENTS_FILE}"
ATTEMPT=0
REMAINING="${COUNT}"
LAST_STATUS=0
CELL_ABORTED=0
ATTEMPT_LOG_OFFSET="${SERVE_LOG_OFFSET}"
while true; do
  ATTEMPT_DIR="${RUN_DIR}/attempt${ATTEMPT}"
  mkdir -p "${ATTEMPT_DIR}"
  SKIP_ARGS=()
  if [[ "${ATTEMPT}" -gt 0 ]]; then SKIP_ARGS=(--skip-sessions "${SKIP_FILE}"); fi
  run_step replay "${VLLM_PY}" "${REPO_ROOT}/swesmith/replay.py" \
    --corpus "${CORPUS}" --proxy-base "http://127.0.0.1:${PROXY_PORT}" --health-url "${UPSTREAM}/health" \
    --rate "${RATE}" --count "${REMAINING}" --seed "${SEED}" \
    --concurrency "${CONCURRENCY}" --gap-scale "${GAP_SCALE}" "${SKIP_ARGS[@]}" \
    --out "${ATTEMPT_DIR}/replay_results.jsonl"
  if [[ -f "${ATTEMPT_DIR}/replay_results.jsonl" ]]; then cat "${ATTEMPT_DIR}/replay_results.jsonl" >> "${RUN_DIR}/replay_results.jsonl"; fi
  if [[ -f "${ATTEMPT_DIR}/sessions_status.jsonl" ]]; then cat "${ATTEMPT_DIR}/sessions_status.jsonl" >> "${STATUS_FILE}"; fi
  if [[ "${LAST_STATUS}" != "5" ]]; then break; fi

  tail -c "+$((ATTEMPT_LOG_OFFSET + 1))" "${SERVE_DIR}/serve.log" > "${ATTEMPT_DIR}/serve_slice.log"
  CAUSE="engine_dead"
  if grep -q "CUDA out of memory" "${ATTEMPT_DIR}/serve_slice.log"; then CAUSE="oom"; fi
  KV_USAGE_LAST="$(grep "GPU KV cache usage" "${ATTEMPT_DIR}/serve_slice.log" | tail -n 1 || true)"
  "${VLLM_PY}" -c '
import json, sys
cause, ts, status_path, kv_usage_last, out = sys.argv[1:]
rows = [json.loads(line) for line in open(status_path) if line.strip()]
event = {"cause": cause, "ts": float(ts), "in_flight_sessions": [r["session_id"] for r in rows if r["status"] == "failed"], "kv_usage_last": kv_usage_last or None}
open(out, "a").write(json.dumps(event) + "\n")
' "${CAUSE}" "$(date +%s)" "${ATTEMPT_DIR}/sessions_status.jsonl" "${KV_USAGE_LAST}" "${EVENTS_FILE}"

  # Completed and failed sessions are skipped; the rerun count is what is left of the first COUNT sessions.
  "${VLLM_PY}" -c '
import json, sys
status_path, out = sys.argv[1:]
ids = sorted({json.loads(line)["session_id"] for line in open(status_path) if line.strip()})
open(out, "w").write("".join(i + "\n" for i in ids))
print(len(ids))
' "${STATUS_FILE}" "${SKIP_FILE}" > "${ATTEMPT_DIR}/skipped_count.txt"
  REMAINING=$((COUNT - $(cat "${ATTEMPT_DIR}/skipped_count.txt")))
  if [[ "${ATTEMPT}" -ge "${MAX_RESTARTS}" || "${REMAINING}" -le 0 ]]; then CELL_ABORTED=1; break; fi

  ATTEMPT=$((ATTEMPT + 1))
  run_step restart env KV_CACHE_DTYPE="${KV_CACHE_DTYPE}" MAX_NUM_SEQS="${MAX_NUM_SEQS}" MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS}" \
    bash "${REPO_ROOT}/bench/start_serve.sh" "${SERVE_RUN_ID}" "${EVICTION_POLICY}" "${PREEMPTION_POLICY}"
  if [[ "${LAST_STATUS}" != "0" ]]; then CELL_ABORTED=1; break; fi
  ATTEMPT_LOG_OFFSET="$(wc -c < "${SERVE_DIR}/serve.log")"
  reset_prefix_cache
  # The collector exits when /metrics goes away; it appends to the same file.
  kill "${COLLECTOR_PID}" 2>/dev/null || true
  wait "${COLLECTOR_PID}" 2>/dev/null || true
  start_collector
done

kill "${COLLECTOR_PID}" "${DMON_PID}" "${PROXY_PID}" 2>/dev/null || true
wait "${COLLECTOR_PID}" "${DMON_PID}" "${PROXY_PID}" 2>/dev/null || true
trap - EXIT

WINDOW_END="$(date +%s.%N)"

tail -c "+$((SERVE_LOG_OFFSET + 1))" "${SERVE_DIR}/serve.log" > "${RUN_DIR}/serve.log"

# KV pool size comes from the server's startup log (last "Available KV cache memory: 5.98 GiB" line in the full serve.log).
KV_POOL_GB="$(sed -nE 's/.*Available KV cache memory: ([0-9.]+) GiB.*/\1/p' "${SERVE_DIR}/serve.log" | tail -n 1)"
KV_ARGS=()
if [[ -n "${KV_POOL_GB}" ]]; then
  KV_ARGS=(--kv-pool-gb "${KV_POOL_GB}")
else
  echo "warning: no 'Available KV cache memory' line in ${SERVE_DIR}/serve.log; report.py runs without --kv-pool-gb" >&2
fi

run_step report env PYTHONPATH="${REPO_ROOT}/bench:${REPO_ROOT}/swesmith" \
  "${VLLM_PY}" "${REPO_ROOT}/swesmith/report.py" --run-dir "${RUN_DIR}" --window-start "${WINDOW_START}" "${KV_ARGS[@]}"

SERVE_ALIVE=false
if curl -sf --max-time 5 "${UPSTREAM}/v1/models" > /dev/null; then SERVE_ALIVE=true; fi
END_EPOCH="$(date +%s)"
"${VLLM_PY}" -c '
import json, sys
run_id, wall_s, serve_alive, kv_pool_gb, window_s, results_path, status_path, events_path, aborted, out, *steps = sys.argv[1:]
status = {name: int(code) for name, code in (s.split("=") for s in steps)}
rows = [json.loads(line) for line in open(status_path) if line.strip()]
failed_sessions = [r["session_id"] for r in rows if r["status"] == "failed"]
oom_count = sum(1 for line in open(events_path) if line.strip())
cell_status = "aborted" if aborted == "1" or status["replay"] != 0 else ("complete" if oom_count == 0 and not failed_sessions else "degraded")
counts = {}
try:
    for line in open(results_path):
        if line.strip():
            st = str(json.loads(line)["status"])
            counts[st] = counts.get(st, 0) + 1
except FileNotFoundError:
    counts = None
cell = {"run_id": run_id, "wall_s": int(wall_s), "window_s": float(window_s), "serve_alive": serve_alive == "true", "replay_exit_status": status["replay"], "kv_pool_gb": float(kv_pool_gb) if kv_pool_gb else None, "http_status_counts": counts, "step_exit_status": status, "status": cell_status, "oom_count": oom_count, "failed_sessions": failed_sessions}
open(out, "w").write(json.dumps(cell, indent=2) + "\n")
' "${RUN_ID}" "$((END_EPOCH - START_EPOCH))" "${SERVE_ALIVE}" "${KV_POOL_GB}" "$(awk -v a="${WINDOW_START}" -v b="${WINDOW_END}" 'BEGIN {print b - a}')" \
  "${RUN_DIR}/replay_results.jsonl" "${STATUS_FILE}" "${EVENTS_FILE}" "${CELL_ABORTED}" "${RUN_DIR}/cell_done.json" "${STEP_STATUS[@]}"
echo "cell done: ${RUN_DIR}"
