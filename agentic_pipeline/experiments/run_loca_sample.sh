#!/usr/bin/env bash
# One LOCA subset pass against the local vLLM, through the session proxy.
# Usage: run_loca_sample.sh ctrl|treat
# ctrl: continuum TTL 2s, no pressure controller.
# treat: the same plus --pressure-ttl and /data/verified/ttr_weights.json.
set -euo pipefail

policy="${1:-}"
if [[ "${policy}" != "ctrl" && "${policy}" != "treat" ]]; then
  echo "usage: $0 ctrl|treat" >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESULTS_ROOT="${RESULTS_ROOT:-/data/cse291-results}"
VLLM_PY="${VLLM_PY:-/data/envs/vllm/bin/python}"
SUBSET="${SUBSET:-/data/LOCA-bench/task-configs/subset_32k_64k.json}"
UPSTREAM="${UPSTREAM:-http://127.0.0.1:8000}"
PROXY_PORT="${PROXY_PORT:-8001}"
WEIGHTS="${WEIGHTS:-/data/verified/ttr_weights.json}"

run_id="serve-loca-${policy}-kvfp8_per_token_head"
run_dir="${RESULTS_ROOT}/${run_id}"

export KV_CACHE_DTYPE=fp8_per_token_head
export MAX_MODEL_LEN=73728
export MAX_NUM_SEQS=1
export TOOL_CALL_PARSER=hermes
export HF_OVERRIDES='{"max_position_embeddings":131072,"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768,"rope_theta":1000000}}'
unset PRESSURE_TTL || true
unset PRESSURE_TTR_WEIGHTS || true
if [[ "${policy}" == "treat" ]]; then
  export PRESSURE_TTL=1
  export PRESSURE_TTR_WEIGHTS="${WEIGHTS}"
fi

cd "${REPO_ROOT}"
bash bench/start_serve.sh "${run_id}" lru continuum 2

pkill -f '[s]ession_proxy.py' || true
pkill -f '[c]ollect_server_metrics.py' || true
pkill -f '[n]vidia-smi dmon' || true
sleep 1

"${VLLM_PY}" "${REPO_ROOT}/swesmith/session_proxy.py" \
  --upstream "${UPSTREAM}" --port "${PROXY_PORT}" \
  --log-path "${run_dir}/proxy_requests.jsonl" --record-dir "${run_dir}/recorded" &
PROXY_PID=$!
"${VLLM_PY}" "${REPO_ROOT}/bench/collect_server_metrics.py" \
  --engine vllm --url "${UPSTREAM}/metrics" \
  --out "${run_dir}/server_metrics.jsonl" --interval-s 1 --timeout-s 5 &
METRICS_PID=$!
nvidia-smi dmon -s pucvmet -d 1 > "${run_dir}/gpu_dmon.log" &
DMON_PID=$!
date +%s.%N > "${run_dir}/window_start"
printf 'policy=%s\n' "${policy}" > "${run_dir}/policy.txt"

cleanup() {
  kill "${PROXY_PID}" "${METRICS_PID}" "${DMON_PID}" 2>/dev/null || true
}
trap cleanup EXIT

for _ in $(seq 1 50); do
  if curl -sf "http://127.0.0.1:${PROXY_PORT}/healthz" >/dev/null; then
    break
  fi
  sleep 0.2
done
if ! curl -sf "http://127.0.0.1:${PROXY_PORT}/healthz" >/dev/null; then
  echo "session proxy did not answer on port ${PROXY_PORT}" >&2
  exit 6
fi

export PATH="${HOME}/.local/bin:${PATH}"
export LOCA_OPENAI_API_KEY=dummy
cd /data/LOCA-bench
# shellcheck disable=SC1091
source /data/LOCA-bench/.venv/bin/activate
python3 "${REPO_ROOT}/experiments/loca_subset_run.py" \
  --subset "${SUBSET}" \
  --run-dir "${run_dir}" \
  --policy "${policy}" \
  --proxy-port "${PROXY_PORT}" \
  --upstream "${UPSTREAM}"
echo "loca ${policy} done"
