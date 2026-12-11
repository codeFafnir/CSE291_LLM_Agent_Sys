#!/usr/bin/env bash
# Eighteen cells: concurrency 1, 2, 4; Continuum TTL 2, 3, 4; both policies.
# ZipCache and the CPU connector are on for every boot.
set -uo pipefail

REPO=/data/CSE291_LLM_Agent_Sys/agentic_pipeline
RES=/data/cse291-results
CORPUS=${RES}/adaptive-smoke-corpus
VLLM_PY=/data/envs/vllm/bin/python
export HF_OVERRIDES='{"max_position_embeddings":131072,"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768,"rope_theta":1000000}}'
export TOOL_CALL_PARSER=hermes
export MAX_MODEL_LEN=73728
export MAX_BATCHED_TOKENS=8192
export KV_CACHE_DTYPE=fp8_per_token_head
export ZIPCACHE=1

kv_of() {
  grep "GPU KV cache size:" "$1" | tail -n 1 | sed -E 's/.*GPU KV cache size: ([0-9,]+) tokens.*/\1/' | tr -d ','
}

write_gaps() {
  cd "${REPO}/swesmith"
  PYTHONPATH=. "${VLLM_PY}" - << PY
import json
from pathlib import Path
from tool_gaps import CAP_S, sample_tool_gaps_for_ttl
corpus = Path("${CORPUS}/recorded")
sessions = sorted(path.name for path in corpus.iterdir() if path.is_dir())
count = 0
for session in sessions:
    turns = sorted(int(path.stem[1:]) for path in (corpus / session).glob("t*.json"))
    count += max(len(turns) - 1, 0)
for ttl in (2, 3, 4):
    gaps = sample_tool_gaps_for_ttl(count, ttl, float(ttl), CAP_S)
    dest = Path("${CORPUS}") / f"gaps-ttl{ttl}.json"
    dest.write_text(json.dumps(gaps))
    over = sum(gap > ttl for gap in gaps)
    print(f"gaps-ttl{ttl} n={len(gaps)} over={over}")
PY
}

boot() {
  local name="$1"
  local ttl="$2"
  local conc="$3"
  export MAX_NUM_SEQS="${conc}"
  if [[ "${name}" == "adaptive" ]]; then
    export ADAPTIVE_CACHE=1
  else
    unset ADAPTIVE_CACHE
  fi
  bash "${REPO}/bench/start_serve.sh" "serve-ttl${ttl}-c${conc}-${name}-kv${KV_CACHE_DTYPE}" lru continuum "${ttl}"
}

replay_one() {
  local name="$1"
  local ttl="$2"
  local conc="$3"
  local dir="${RES}/serve-ttl${ttl}-c${conc}-${name}-kv${KV_CACHE_DTYPE}"
  mkdir -p "${dir}/responses" "${dir}/recorded"
  rm -f "${dir}/proxy_requests.jsonl" "${dir}/replay.jsonl"
  if [[ -f /tmp/ttl-proxy.pid ]]; then
    kill "$(cat /tmp/ttl-proxy.pid)" 2>/dev/null || true
  fi
  "${VLLM_PY}" "${REPO}/swesmith/session_proxy.py" \
    --upstream http://127.0.0.1:8000 --port 8001 \
    --log-path "${dir}/proxy_requests.jsonl" --record-dir "${dir}/recorded" &
  echo $! > /tmp/ttl-proxy.pid
  local up=0
  for _ in $(seq 1 50); do
    if curl -sf http://127.0.0.1:8001/healthz >/dev/null; then up=1; break; fi
    sleep 0.2
  done
  if [[ "${up}" != "1" ]]; then
    echo "proxy failed ${name} ttl=${ttl} c=${conc}"
    return 1
  fi
  cd "${REPO}/swesmith"
  PYTHONPATH=. "${VLLM_PY}" replay.py \
    --corpus "${CORPUS}" \
    --proxy-base http://127.0.0.1:8001 \
    --rate 10 --count 2 --seed 1 --concurrency "${conc}" \
    --gap-scale 1 --gap-file "${CORPUS}/gaps-ttl${ttl}.json" \
    --health-url http://127.0.0.1:8000/health \
    --contender-tokens 60000 \
    --response-dir "${dir}/responses" \
    --out "${dir}/replay.jsonl"
  local status=$?
  kill "$(cat /tmp/ttl-proxy.pid)" 2>/dev/null || true
  return "${status}"
}

cd "${REPO}"
write_gaps
for conc in 1 2 4; do
  for ttl in 2 3 4; do
    echo "CELL c=${conc} ttl=${ttl} continuum"
    if ! boot continuum "${ttl}" "${conc}"; then
      echo "BOOT_FAIL continuum c=${conc} ttl=${ttl}"
      continue
    fi
    ctrl_kv="$(kv_of "${RES}/serve-ttl${ttl}-c${conc}-continuum-kv${KV_CACHE_DTYPE}/serve.log")"
    echo "CTRL_KV c=${conc} ttl=${ttl} ${ctrl_kv}"
    if ! replay_one continuum "${ttl}" "${conc}"; then
      echo "REPLAY_FAIL continuum c=${conc} ttl=${ttl}"
    fi
    echo "CELL c=${conc} ttl=${ttl} adaptive"
    if ! boot adaptive "${ttl}" "${conc}"; then
      echo "BOOT_FAIL adaptive c=${conc} ttl=${ttl}"
      continue
    fi
    adapt_kv="$(kv_of "${RES}/serve-ttl${ttl}-c${conc}-adaptive-kv${KV_CACHE_DTYPE}/serve.log")"
    echo "POOLS c=${conc} ttl=${ttl} ${ctrl_kv} ${adapt_kv}"
    if [[ -z "${ctrl_kv}" || "${ctrl_kv}" != "${adapt_kv}" ]]; then
      echo "ABORT pool c=${conc} ttl=${ttl}"
      continue
    fi
    if ! replay_one adaptive "${ttl}" "${conc}"; then
      echo "REPLAY_FAIL adaptive c=${conc} ttl=${ttl}"
    fi
  done
done
PYTHONPATH="${REPO}/swesmith" "${VLLM_PY}" "${REPO}/experiments/concurrency_report.py"
cp "${RES}/concurrency-ttl.json" "${REPO}/experiments/concurrency-ttl.json"
echo TTL_SWEEP_DONE
