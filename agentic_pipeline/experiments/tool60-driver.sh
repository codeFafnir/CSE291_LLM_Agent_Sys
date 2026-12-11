#!/usr/bin/env bash
# 60 tool sessions. Concurrency 1, 2, 4. TTL 2, 3, 4. Both policies.
# Stop starting new cells after 10 hours. Then launch the long12 sweep.
set -uo pipefail

REPO=/data/CSE291_LLM_Agent_Sys/agentic_pipeline
RES=/data/cse291-results
CORPUS=${RES}/tool60-corpus
VLLM_PY=/data/envs/vllm/bin/python
LIVE=${RES}/serve-long-ttl2-c1-continuum-kvfp8_per_token_head
PREFIX=serve-tool60-ttl
COUNT=2
START_S=$(date +%s)
DEADLINE_S=$((START_S + 36000))
export HF_OVERRIDES='{"max_position_embeddings":131072,"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768,"rope_theta":1000000}}'
export TOOL_CALL_PARSER=hermes
export MAX_MODEL_LEN=73728
export MAX_BATCHED_TOKENS=8192
export KV_CACHE_DTYPE=fp8_per_token_head
export ZIPCACHE=1

run_dir() {
  local name="$1"
  local ttl="$2"
  local conc="$3"
  echo "${RES}/${PREFIX}${ttl}-c${conc}-${name}-kv${KV_CACHE_DTYPE}"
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
  local name="$1"
  local ttl="$2"
  local conc="$3"
  export MAX_NUM_SEQS="${conc}"
  if [[ "${name}" == "adaptive" ]]; then
    export ADAPTIVE_CACHE=1
  else
    unset ADAPTIVE_CACHE
  fi
  bash "${REPO}/bench/start_serve.sh" "${PREFIX}${ttl}-c${conc}-${name}-kv${KV_CACHE_DTYPE}" lru continuum "${ttl}"
}

split_ok() {
  local name="$1"
  local ttl="$2"
  local conc="$3"
  local config="$4"
  local cmd
  cmd="$(serve_cmd)"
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

flush_kv() {
  local attempt body
  for attempt in $(seq 1 60); do
    body="$(curl -sf -m 20 -X POST http://127.0.0.1:8000/reset_prefix_cache || true)"
    if grep -q '"success": true' <<< "${body}" || grep -q '"success":true' <<< "${body}"; then
      echo "FLUSH_OK ${body}"
      return 0
    fi
    echo "FLUSH_WAIT ${attempt} ${body:-<no response>}"
    sleep 10
  done
  echo "FLUSH_FAIL"
  return 1
}

reuse_live() {
  local ttl="$1"
  local conc="$2"
  local cmd
  [[ "${ttl}" == "2" && "${conc}" == "1" ]] || return 1
  cmd="$(serve_cmd)"
  [[ -n "${cmd}" ]] || return 1
  grep -q -- '--scheduling-policy continuum' <<< "${cmd}" || return 1
  grep -q -- '--continuum-ttl-s 2' <<< "${cmd}" || return 1
  grep -q -- '--max-num-seqs 1' <<< "${cmd}" || return 1
  grep -q 'kv-transfer-config' <<< "${cmd}" && return 1
  [[ -f "${LIVE}/serve_config.env" ]] || return 1
  grep -q 'ZIPCACHE_PACK=1' "${LIVE}/serve_config.env" || return 1
}

replay_one() {
  local name="$1"
  local ttl="$2"
  local conc="$3"
  local dir
  dir="$(run_dir "${name}" "${ttl}" "${conc}")"
  mkdir -p "${dir}/responses" "${dir}/recorded"
  rm -f "${dir}/proxy_requests.jsonl" "${dir}/replay.jsonl"
  if [[ -f /tmp/tool60-proxy.pid ]]; then
    kill "$(cat /tmp/tool60-proxy.pid)" 2>/dev/null || true
  fi
  "${VLLM_PY}" "${REPO}/swesmith/session_proxy.py" \
    --upstream http://127.0.0.1:8000 --port 8001 \
    --log-path "${dir}/proxy_requests.jsonl" --record-dir "${dir}/recorded" &
  echo $! > /tmp/tool60-proxy.pid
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
    --rate 100 --count "${COUNT}" --seed 1 --concurrency "${conc}" \
    --gap-scale 1 --gap-file "${CORPUS}/gaps-ttl${ttl}.json" \
    --health-url http://127.0.0.1:8000/health \
    --response-dir "${dir}/responses" \
    --out "${dir}/replay.jsonl"
  local status=$?
  sleep 3
  kill "$(cat /tmp/tool60-proxy.pid)" 2>/dev/null || true
  return "${status}"
}

prepare_reuse() {
  local dir offset pool
  dir="$(run_dir continuum 2 1)"
  mkdir -p "${dir}"
  offset="$(wc -c < "${LIVE}/serve.log" | tr -d ' ')"
  pool="$(kv_of "${LIVE}/serve.log")"
  if [[ -z "${pool}" ]]; then
    pool=null
  fi
  printf '{"log_path":"%s","log_offset":%s,"pool_tokens":%s}\n' "${LIVE}/serve.log" "${offset}" "${pool}" > "${dir}/log_window.json"
  echo "REUSE offset=${offset} pool=${pool}"
}

watch_budget() {
  local proxy
  proxy="$(run_dir continuum 2 1)/proxy_requests.jsonl"
  local _
  for _ in $(seq 1 240); do
    if [[ -f "${proxy}" ]]; then
      if "${VLLM_PY}" - "${proxy}" "${REQUESTS_PER_CELL}" << 'PY'
import json
import sys
rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
ok = [row for row in rows if row.get("status") == 200]
if len(ok) < 10:
    raise SystemExit(1)
spans = [row["t_end"] - row["t_send"] for row in ok[:10]]
mean = sum(spans) / 10
per_cell = int(sys.argv[2])
left = 18 * per_cell - 10
print(f"BUDGET mean={mean:.1f} left={left} est_s={mean * left:.0f}")
PY
      then
        return 0
      fi
    fi
    sleep 20
  done
}

pair() {
  local conc="$1"
  local ttl="$2"
  if (( $(date +%s) >= DEADLINE_S )); then
    echo "BUDGET_STOP c=${conc} ttl=${ttl}"
    return 2
  fi
  local ctrl_kv=""
  local adapt_kv=""
  local dir
  echo "CELL c=${conc} ttl=${ttl} continuum"
  dir="$(run_dir continuum "${ttl}" "${conc}")"
  if reuse_live "${ttl}" "${conc}"; then
    if ! flush_kv; then
      echo "BOOT_FAIL continuum c=${conc} ttl=${ttl}"
      return 0
    fi
    prepare_reuse
    if ! split_ok continuum "${ttl}" "${conc}" "${LIVE}/serve_config.env"; then
      return 0
    fi
    ctrl_kv="$(kv_of "${LIVE}/serve.log")"
  else
    if ! boot continuum "${ttl}" "${conc}"; then
      echo "BOOT_FAIL continuum c=${conc} ttl=${ttl}"
      return 0
    fi
    if ! split_ok continuum "${ttl}" "${conc}" "${dir}/serve_config.env"; then
      return 0
    fi
    ctrl_kv="$(kv_of "${dir}/serve.log")"
  fi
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
    dir="$(run_dir adaptive "${ttl}" "${conc}")"
    if ! split_ok adaptive "${ttl}" "${conc}" "${dir}/serve_config.env"; then
      return 0
    fi
    adapt_kv="$(kv_of "${dir}/serve.log")"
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
  dir="$(run_dir continuum "${ttl}" "${conc}")"
  if ! split_ok continuum "${ttl}" "${conc}" "${dir}/serve_config.env"; then
    return 0
  fi
  ctrl_kv="$(kv_of "${dir}/serve.log")"
  if ! replay_one continuum "${ttl}" "${conc}"; then
    echo "REPLAY_FAIL continuum c=${conc} ttl=${ttl}"
  fi
  if ! boot adaptive "${ttl}" "${conc}"; then
    echo "ABORT pool c=${conc} ttl=${ttl}"
    return 0
  fi
  dir="$(run_dir adaptive "${ttl}" "${conc}")"
  if ! split_ok adaptive "${ttl}" "${conc}" "${dir}/serve_config.env"; then
    return 0
  fi
  adapt_kv="$(kv_of "${dir}/serve.log")"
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
PYTHONPATH="${REPO}/swesmith" "${VLLM_PY}" "${REPO}/experiments/build_tool60_corpus.py" || exit 1
COUNT="$(tr -d '[:space:]' < "${CORPUS}/session_count.txt")"
REQUESTS_PER_CELL="$(tr -d '[:space:]' < "${CORPUS}/turn_count.txt")"
echo "SESSIONS ${COUNT} TURNS ${REQUESTS_PER_CELL}"
watch_budget &
stop=0
for conc in 1 2 4; do
  for ttl in 2 3 4; do
    pair "${conc}" "${ttl}"
    if [[ "$?" -eq 2 ]]; then
      stop=1
      break
    fi
  done
  if [[ "${stop}" -eq 1 ]]; then
    break
  fi
done
PYTHONPATH="${REPO}/swesmith" "${VLLM_PY}" "${REPO}/experiments/tool60_report.py"
echo TOOL60_DONE
bash "${REPO}/experiments/long12-driver.sh"
echo LONG12_DONE
