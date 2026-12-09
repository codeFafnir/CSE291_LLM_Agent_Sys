#!/usr/bin/env bash
# Same 50-turn corpus. Continuum evicts. Adaptive packs with ZipCache and pulls.
set -euo pipefail

REPO=/data/CSE291_LLM_Agent_Sys/agentic_pipeline
RES=/data/cse291-results
CORPUS=${RES}/adaptive-smoke-corpus
VLLM_PY=/data/envs/vllm/bin/python
YARN='{"max_position_embeddings":131072,"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768,"rope_theta":1000000}}'
export HF_OVERRIDES="${YARN}"
export TOOL_CALL_PARSER=hermes
export MAX_MODEL_LEN=73728
export MAX_NUM_SEQS=2
export MAX_BATCHED_TOKENS=8192
export KV_CACHE_DTYPE=fp8_per_token_head

kv_of() {
  local log="$1"
  grep "GPU KV cache size:" "${log}" | tail -n 1 | sed -E 's/.*GPU KV cache size: ([0-9,]+) tokens.*/\1/' | tr -d ','
}

boot() {
  local name="$1"
  unset ADAPTIVE_CACHE
  if [[ "${name}" == "adapt" ]]; then
    export ADAPTIVE_CACHE=1
  fi
  bash "${REPO}/bench/start_serve.sh" "serve-zip-${name}-kv${KV_CACHE_DTYPE}" lru continuum 2
  kv_of "${RES}/serve-zip-${name}-kv${KV_CACHE_DTYPE}/serve.log"
}

replay_one() {
  local name="$1"
  local dir="${RES}/serve-zip-${name}-kv${KV_CACHE_DTYPE}"
  mkdir -p "${dir}/responses" "${dir}/recorded"
  rm -f "${dir}/proxy_requests.jsonl" "${dir}/replay.jsonl"
  if [[ -f /tmp/zip-proxy.pid ]]; then
    kill "$(cat /tmp/zip-proxy.pid)" 2>/dev/null || true
    rm -f /tmp/zip-proxy.pid
  fi
  "${VLLM_PY}" "${REPO}/swesmith/session_proxy.py" \
    --upstream http://127.0.0.1:8000 --port 8001 \
    --log-path "${dir}/proxy_requests.jsonl" --record-dir "${dir}/recorded" &
  echo $! > /tmp/zip-proxy.pid
  for _ in $(seq 1 50); do
    curl -sf http://127.0.0.1:8001/healthz >/dev/null && break
    sleep 0.2
  done
  cd "${REPO}/swesmith"
  PYTHONPATH=. "${VLLM_PY}" replay.py \
    --corpus "${CORPUS}" \
    --proxy-base http://127.0.0.1:8001 \
    --rate 10 --count 2 --seed 1 --concurrency 2 \
    --gap-scale 1 --gap-file "${CORPUS}/gaps.json" \
    --health-url http://127.0.0.1:8000/health \
    --contender-tokens 60000 \
    --response-dir "${dir}/responses" \
    --out "${dir}/replay.jsonl"
  kill "$(cat /tmp/zip-proxy.pid)" 2>/dev/null || true
}

cd "${REPO}"
echo "RUN_CTRL"
boot ctrl
ctrl_kv="$(kv_of "${RES}/serve-zip-ctrl-kv${KV_CACHE_DTYPE}/serve.log")"
echo "CTRL_KV ${ctrl_kv}"
replay_one ctrl
echo "RUN_ADAPT"
boot adapt
adapt_kv="$(kv_of "${RES}/serve-zip-adapt-kv${KV_CACHE_DTYPE}/serve.log")"
echo "POOLS ${ctrl_kv} ${adapt_kv}"
if [[ "${ctrl_kv}" != "${adapt_kv}" || -z "${ctrl_kv}" ]]; then
  echo "ABORT pool mismatch"
  "${VLLM_PY}" - << PY
import json
from pathlib import Path
path = Path("${RES}/adaptive-smoke-50-zip.json")
path.write_text(json.dumps({"pools": {"continuum": ${ctrl_kv:-0}, "adaptive": ${adapt_kv:-0}}, "same_pool": False, "comparison": "aborted_pool_mismatch"}) + "\n")
PY
  exit 2
fi
replay_one adapt
echo "ADAPT_REPLAY_EXIT $?"
PYTHONPATH="${REPO}/swesmith" "${VLLM_PY}" "${REPO}/experiments/zip_report.py"
echo "ZIP_DONE"
