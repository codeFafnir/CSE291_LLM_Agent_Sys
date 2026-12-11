#!/usr/bin/env bash
# 40 tool gaps: 20 at or under the 2s TTL, 20 above it.
# One recorded session, replayed at 1 session/s. The gap is slept after each turn.
# Queue admission is FIFO. The server pin is Continuum so the TTL drop exists.
# Continuum boot has no adaptive2 and no ZipCache. adaptive2 quantizes on that drop.
# Concurrency 1, then 4. Abort adaptive2 if the GPU KV pools differ.
set -uo pipefail

REPO=/data/CSE291_LLM_Agent_Sys/agentic_pipeline
RES=/data/cse291-results
SRC=${RES}/adaptive-smoke-corpus
CORPUS=${RES}/adaptive2-40-corpus
VLLM_PY=/data/envs/vllm/bin/python
TTL=2
export HF_OVERRIDES='{"max_position_embeddings":131072,"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768,"rope_theta":1000000}}'
export TOOL_CALL_PARSER=hermes
export MAX_MODEL_LEN=73728
export MAX_BATCHED_TOKENS=8192
export KV_CACHE_DTYPE=fp8_per_token_head
unset ZIPCACHE ADAPTIVE_CACHE || true

kv_of() {
  grep "GPU KV cache size:" "$1" | tail -n 1 | sed -E 's/.*GPU KV cache size: ([0-9,]+) tokens.*/\1/' | tr -d ','
}

prepare_corpus() {
  rm -rf "${CORPUS}"
  mkdir -p "${CORPUS}/recorded"
  local session
  session="$(cd "${SRC}/recorded" && find . -mindepth 1 -maxdepth 1 -type d -name '*CourseAssistant*' -printf '%f\n' | head -n 1)"
  if [[ -z "${session}" ]]; then
    echo "no CourseAssistant session under ${SRC}/recorded" >&2
    exit 2
  fi
  cp -a "${SRC}/recorded/${session}" "${CORPUS}/recorded/${session}"
  if [[ -f "${SRC}/proxy_requests.jsonl" ]]; then
    cp -a "${SRC}/proxy_requests.jsonl" "${CORPUS}/proxy_requests.jsonl"
  fi
  cd "${REPO}/swesmith"
  PYTHONPATH=. "${VLLM_PY}" - << PY
from pathlib import Path
from tool_gaps import CAP_S, sample_tool_gaps_for_ttl
recorded = Path("${CORPUS}/recorded")
sessions = sorted(p for p in recorded.iterdir() if p.is_dir())
turns = sorted(int(p.stem[1:]) for p in sessions[0].glob("t*.json"))
gaps_needed = max(len(turns) - 1, 0)
if gaps_needed != 40:
    raise SystemExit(f"need 40 tool gaps, session has {gaps_needed}")
gaps = sample_tool_gaps_for_ttl(40, ${TTL}, float(${TTL}), CAP_S)
under = sum(gap <= ${TTL} for gap in gaps)
over = sum(gap > ${TTL} for gap in gaps)
if under != 20 or over != 20:
    raise SystemExit(f"gap split under={under} over={over}")
Path("${CORPUS}/gaps-ttl${TTL}.json").write_text(__import__("json").dumps(gaps))
print(f"gaps n={len(gaps)} under={under} over={over} session={sessions[0].name}")
PY
}

boot() {
  local name="$1"
  local conc="$2"
  export MAX_NUM_SEQS="${conc}"
  unset ADAPTIVE2 || true
  if [[ "${name}" == "adaptive2" ]]; then
    export ADAPTIVE2=1
  fi
  bash "${REPO}/bench/start_serve.sh" "serve-a2-ttl${TTL}-c${conc}-${name}-kv${KV_CACHE_DTYPE}" lru continuum "${TTL}"
}

replay_one() {
  local name="$1"
  local conc="$2"
  local dir="${RES}/serve-a2-ttl${TTL}-c${conc}-${name}-kv${KV_CACHE_DTYPE}"
  mkdir -p "${dir}/responses"
  rm -f "${dir}/proxy_requests.jsonl" "${dir}/replay.jsonl"
  if [[ -f /tmp/a2-proxy.pid ]]; then
    kill "$(cat /tmp/a2-proxy.pid)" 2>/dev/null || true
  fi
  "${VLLM_PY}" "${REPO}/swesmith/session_proxy.py" \
    --upstream http://127.0.0.1:8000 --port 8001 \
    --log-path "${dir}/proxy_requests.jsonl" --record-dir "${dir}/recorded" &
  echo $! > /tmp/a2-proxy.pid
  local up=0
  for _ in $(seq 1 50); do
    if curl -sf http://127.0.0.1:8001/healthz >/dev/null; then up=1; break; fi
    sleep 0.2
  done
  if [[ "${up}" != "1" ]]; then
    echo "proxy failed ${name} c=${conc}"
    return 1
  fi
  cd "${REPO}/swesmith"
  PYTHONPATH=. "${VLLM_PY}" replay.py \
    --corpus "${CORPUS}" \
    --proxy-base http://127.0.0.1:8001 \
    --rate 1 --count 1 --seed "${TTL}" --concurrency "${conc}" \
    --gap-scale 1 --gap-file "${CORPUS}/gaps-ttl${TTL}.json" \
    --health-url http://127.0.0.1:8000/health \
    --response-dir "${dir}/responses" \
    --out "${dir}/replay.jsonl"
  local status=$?
  kill "$(cat /tmp/a2-proxy.pid)" 2>/dev/null || true
  return "${status}"
}

cd "${REPO}"
prepare_corpus || exit 1
for conc in 1 4; do
  echo "CELL c=${conc} continuum"
  if ! boot continuum "${conc}"; then
    echo "BOOT_FAIL continuum c=${conc}"
    continue
  fi
  ctrl_kv="$(kv_of "${RES}/serve-a2-ttl${TTL}-c${conc}-continuum-kv${KV_CACHE_DTYPE}/serve.log")"
  echo "CTRL_KV c=${conc} ${ctrl_kv}"
  if ! replay_one continuum "${conc}"; then
    echo "REPLAY_FAIL continuum c=${conc}"
  fi
  echo "CELL c=${conc} adaptive2"
  if ! boot adaptive2 "${conc}"; then
    echo "BOOT_FAIL adaptive2 c=${conc}"
    continue
  fi
  adapt_kv="$(kv_of "${RES}/serve-a2-ttl${TTL}-c${conc}-adaptive2-kv${KV_CACHE_DTYPE}/serve.log")"
  echo "POOLS c=${conc} ${ctrl_kv} ${adapt_kv}"
  if [[ -z "${ctrl_kv}" || "${ctrl_kv}" != "${adapt_kv}" ]]; then
    echo "ABORT pool c=${conc}"
    continue
  fi
  if ! replay_one adaptive2 "${conc}"; then
    echo "REPLAY_FAIL adaptive2 c=${conc}"
  fi
done
echo ADAPTIVE2_40_DONE
