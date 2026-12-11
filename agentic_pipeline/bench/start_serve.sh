#!/usr/bin/env bash
# Runs on the GPU box. Restarts the vLLM tmux session for one policy and waits for /v1/models.
# Usage: KV_CACHE_DTYPE=<dtype> start_serve.sh <run_id> <eviction: lru|agent> <preemption: fcfs|continuum> [continuum_ttl_s]
# run_id must contain kv<dtype>, e.g. serve-...-kvfp8_e4m3.
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "usage: $0 <run_id> <lru|agent> <fcfs|continuum> [continuum_ttl_s]" >&2
  exit 2
fi

run_id="$1"
eviction="$2"
preemption="$3"
ttl="${4:-}"

if [[ -z "${KV_CACHE_DTYPE:-}" ]]; then
  echo "missing required env var: KV_CACHE_DTYPE" >&2
  exit 2
fi
if [[ "${run_id}" != *"kv${KV_CACHE_DTYPE}"* ]]; then
  echo "run_id must contain kv${KV_CACHE_DTYPE}, got ${run_id}" >&2
  exit 2
fi

if [[ "${eviction}" != "lru" && "${eviction}" != "agent" ]]; then
  echo "eviction must be lru or agent, got ${eviction}" >&2
  exit 2
fi
if [[ "${preemption}" != "fcfs" && "${preemption}" != "continuum" ]]; then
  echo "preemption must be fcfs or continuum, got ${preemption}" >&2
  exit 2
fi
if [[ "${preemption}" == "continuum" && -z "${ttl}" ]]; then
  echo "continuum requires continuum_ttl_s" >&2
  exit 2
fi
if [[ "${preemption}" != "continuum" && -n "${ttl}" ]]; then
  echo "continuum_ttl_s is only valid with continuum, got ${ttl} with ${preemption}" >&2
  exit 2
fi

max_num_seqs="${MAX_NUM_SEQS:-8}"
max_batched_tokens="${MAX_BATCHED_TOKENS:-8192}"
max_model_len="${MAX_MODEL_LEN:-30000}"

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
serve_log="/data/cse291-results/${run_id}/serve.log"

# GPU_MEMORY_UTILIZATION=0.95 is the measured stable value; 0.98 OOMs.
# serve_vllm.sh records it in serve_config.env.
ttl_export=""
if [[ "${preemption}" == "continuum" ]]; then
  ttl_export="export CONTINUUM_TTL_S=$(printf '%q' "${ttl}")"
fi
pressure_export=""
if [[ -n "${PRESSURE_TTL:-}" ]]; then
  pressure_export="export PRESSURE_TTL=1"
  if [[ -n "${PRESSURE_TTR_WEIGHTS:-}" ]]; then
    pressure_export="${pressure_export}
export PRESSURE_TTR_WEIGHTS=$(printf '%q' "${PRESSURE_TTR_WEIGHTS}")"
  fi
fi
adaptive_export=""
if [[ -n "${ADAPTIVE_CACHE:-}" ]]; then
  adaptive_export="export ADAPTIVE_CACHE=1"
fi
adaptive2_export=""
if [[ -n "${ADAPTIVE2:-}" ]]; then
  adaptive2_export="export ADAPTIVE2=1"
fi
zipcache_export=""
if [[ -n "${ZIPCACHE:-}" ]]; then
  zipcache_export="export ZIPCACHE=1"
fi
hf_export=""
if [[ -n "${HF_OVERRIDES:-}" ]]; then
  hf_export="export HF_OVERRIDES=$(printf '%q' "${HF_OVERRIDES}")"
fi
tool_export=""
if [[ -n "${TOOL_CALL_PARSER:-}" ]]; then
  tool_export="export TOOL_CALL_PARSER=$(printf '%q' "${TOOL_CALL_PARSER}")"
fi
blocks_export=""
if [[ -n "${NUM_GPU_BLOCKS_OVERRIDE:-}" ]]; then
  blocks_export="export NUM_GPU_BLOCKS_OVERRIDE=$(printf '%q' "${NUM_GPU_BLOCKS_OVERRIDE}")"
fi

serve_cmd="source /data/envs/vllm/bin/activate
cd $(printf '%q' "${repo_dir}")
export HF_HOME=/data/hf HUGGINGFACE_HUB_CACHE=/data/hf/hub TMPDIR=/data/tmp UV_CACHE_DIR=/data/uv-cache PATH=\$HOME/.local/bin:\$PATH
export RUN_ID=$(printf '%q' "${run_id}") MAX_MODEL_LEN=$(printf '%q' "${max_model_len}") MAX_NUM_SEQS=$(printf '%q' "${max_num_seqs}") MAX_BATCHED_TOKENS=$(printf '%q' "${max_batched_tokens}")
export EVICTION_POLICY=${eviction} PREEMPTION_POLICY=${preemption} GPU_MEMORY_UTILIZATION=0.95 KV_CACHE_DTYPE=$(printf '%q' "${KV_CACHE_DTYPE}")
${ttl_export}
${pressure_export}
${adaptive_export}
${adaptive2_export}
${zipcache_export}
${hf_export}
${tool_export}
${blocks_export}
bash bench/serve_vllm.sh"

tmux kill-session -t serve 2>/dev/null || true
pkill -f '[v]llm serve' || true

# Never start over a live server: it OOMs. Wait for the process to exit and the port to close.
for _ in $(seq 1 60); do
  if ! pgrep -f '[v]llm serve' >/dev/null && ! curl -sf localhost:8000/v1/models >/dev/null; then
    break
  fi
  sleep 1
done
if pgrep -f '[v]llm serve' >/dev/null || curl -sf localhost:8000/v1/models >/dev/null; then
  echo "old vllm serve still alive after 60s, refusing to start (run_id=${run_id})" >&2
  exit 1
fi

tmux new-session -d -s serve "${serve_cmd}"

for _ in $(seq 1 90); do
  if ! tmux has-session -t serve 2>/dev/null; then
    echo "tmux session serve exited before vLLM was ready (run_id=${run_id}); last 30 log lines:" >&2
    tail -n 30 "${serve_log}" >&2 || true
    exit 1
  fi
  if curl -sf localhost:8000/v1/models >/dev/null \
    && grep -q "GPU KV cache size:" "${serve_log}"; then
    grep -E "Available KV cache|GPU KV cache size" "${serve_log}" | tail -n 2 || true
    exit 0
  fi
  sleep 5
done

echo "vLLM did not answer /v1/models within 450s (run_id=${run_id})" >&2
exit 1
