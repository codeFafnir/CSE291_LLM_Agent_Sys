#!/usr/bin/env bash
# 100 long prompts. Concurrency 1, 2, 4. TTL 2, 3, 4. Both policies.
# Sleep 3s after each cell while that server is still up.
set -uo pipefail

REPO=/data/CSE291_LLM_Agent_Sys/agentic_pipeline
RES=/data/cse291-results
CORPUS=${RES}/long-prefill-corpus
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
  bash "${REPO}/bench/start_serve.sh" "serve-long-ttl${ttl}-c${conc}-${name}-kv${KV_CACHE_DTYPE}" lru continuum "${ttl}"
}

split_ok() {
  local name="$1"
  local ttl="$2"
  local conc="$3"
  local dir="${RES}/serve-long-ttl${ttl}-c${conc}-${name}-kv${KV_CACHE_DTYPE}"
  local config="${dir}/serve_config.env"
  local cmd
  cmd="$(pgrep -af '[v]llm serve' | head -n 1 || true)"
  if ! grep -q 'ZIPCACHE_PACK=1' "${config}"; then
    echo "SPLIT_FAIL ${name} missing ZIPCACHE_PACK c=${conc} ttl=${ttl}"
    return 1
  fi
  if [[ "${name}" == "continuum" ]]; then
    if grep -q 'OffloadingConnector' "${config}" || grep -q 'kv-transfer-config' <<< "${cmd}"; then
      echo "SPLIT_FAIL continuum has connector c=${conc} ttl=${ttl}"
      return 1
    fi
    return 0
  fi
  if ! grep -q 'OffloadingConnector' "${config}" || ! grep -q 'kv-transfer-config' <<< "${cmd}"; then
    echo "SPLIT_FAIL adaptive missing connector c=${conc} ttl=${ttl}"
    return 1
  fi
}

replay_one() {
  local name="$1"
  local ttl="$2"
  local conc="$3"
  local dir="${RES}/serve-long-ttl${ttl}-c${conc}-${name}-kv${KV_CACHE_DTYPE}"
  mkdir -p "${dir}/responses" "${dir}/recorded"
  rm -f "${dir}/proxy_requests.jsonl" "${dir}/replay.jsonl"
  if [[ -f /tmp/long-proxy.pid ]]; then
    kill "$(cat /tmp/long-proxy.pid)" 2>/dev/null || true
  fi
  "${VLLM_PY}" "${REPO}/swesmith/session_proxy.py" \
    --upstream http://127.0.0.1:8000 --port 8001 \
    --log-path "${dir}/proxy_requests.jsonl" --record-dir "${dir}/recorded" &
  echo $! > /tmp/long-proxy.pid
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
    --rate 100 --count 100 --seed 1 --concurrency "${conc}" \
    --gap-scale 1 --gap-file "${CORPUS}/gaps-ttl${ttl}.json" \
    --health-url http://127.0.0.1:8000/health \
    --response-dir "${dir}/responses" \
    --out "${dir}/replay.jsonl"
  local status=$?
  sleep 3
  kill "$(cat /tmp/long-proxy.pid)" 2>/dev/null || true
  return "${status}"
}

pair() {
  local conc="$1"
  local ttl="$2"
  local ctrl_kv=""
  local adapt_kv=""
  echo "CELL c=${conc} ttl=${ttl} continuum"
  if ! boot continuum "${ttl}" "${conc}"; then
    echo "BOOT_FAIL continuum c=${conc} ttl=${ttl}"
    return 0
  fi
  if ! split_ok continuum "${ttl}" "${conc}"; then
    return 0
  fi
  ctrl_kv="$(kv_of "${RES}/serve-long-ttl${ttl}-c${conc}-continuum-kv${KV_CACHE_DTYPE}/serve.log")"
  echo "CTRL_KV c=${conc} ttl=${ttl} ${ctrl_kv}"
  if ! replay_one continuum "${ttl}" "${conc}"; then
    echo "REPLAY_FAIL continuum c=${conc} ttl=${ttl}"
  fi
  local attempt
  for attempt in 1 2 3; do
    echo "CELL c=${conc} ttl=${ttl} adaptive try=${attempt}"
    if ! boot adaptive "${ttl}" "${conc}"; then
      echo "BOOT_FAIL adaptive c=${conc} ttl=${ttl}"
      continue
    fi
    if ! split_ok adaptive "${ttl}" "${conc}"; then
      return 0
    fi
    adapt_kv="$(kv_of "${RES}/serve-long-ttl${ttl}-c${conc}-adaptive-kv${KV_CACHE_DTYPE}/serve.log")"
    echo "POOLS c=${conc} ttl=${ttl} ${ctrl_kv} ${adapt_kv}"
    if [[ -n "${ctrl_kv}" && "${ctrl_kv}" == "${adapt_kv}" ]]; then
      if ! replay_one adaptive "${ttl}" "${conc}"; then
        echo "REPLAY_FAIL adaptive c=${conc} ttl=${ttl}"
      fi
      return 0
    fi
  done
  echo "CELL c=${conc} ttl=${ttl} both"
  if ! boot continuum "${ttl}" "${conc}"; then
    echo "ABORT pool c=${conc} ttl=${ttl}"
    return 0
  fi
  if ! split_ok continuum "${ttl}" "${conc}"; then
    return 0
  fi
  ctrl_kv="$(kv_of "${RES}/serve-long-ttl${ttl}-c${conc}-continuum-kv${KV_CACHE_DTYPE}/serve.log")"
  if ! replay_one continuum "${ttl}" "${conc}"; then
    echo "REPLAY_FAIL continuum c=${conc} ttl=${ttl}"
  fi
  if ! boot adaptive "${ttl}" "${conc}"; then
    echo "ABORT pool c=${conc} ttl=${ttl}"
    return 0
  fi
  if ! split_ok adaptive "${ttl}" "${conc}"; then
    return 0
  fi
  adapt_kv="$(kv_of "${RES}/serve-long-ttl${ttl}-c${conc}-adaptive-kv${KV_CACHE_DTYPE}/serve.log")"
  echo "POOLS c=${conc} ttl=${ttl} ${ctrl_kv} ${adapt_kv}"
  if [[ -z "${ctrl_kv}" || "${ctrl_kv}" != "${adapt_kv}" ]]; then
    echo "ABORT pool c=${conc} ttl=${ttl}"
    return 0
  fi
  if ! replay_one adaptive "${ttl}" "${conc}"; then
    echo "REPLAY_FAIL adaptive c=${conc} ttl=${ttl}"
  fi
}

cd "${REPO}"
PYTHONPATH="${REPO}/swesmith" "${VLLM_PY}" "${REPO}/experiments/build_long_corpus.py"
for conc in 1 2 4; do
  for ttl in 2 3 4; do
    pair "${conc}" "${ttl}"
  done
done
PYTHONPATH="${REPO}/swesmith" "${VLLM_PY}" "${REPO}/experiments/long_prefill_report.py"
cp "${RES}/long-prefill-100.json" "${REPO}/experiments/long-prefill-100.json"
echo LONG_PREFILL_DONE
