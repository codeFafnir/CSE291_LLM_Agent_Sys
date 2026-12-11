#!/usr/bin/env bash
# Baseline vLLM server: Qwen3-14B-AWQ plus the EAGLE3 head, prefix caching on, no offload.
# Run from env-vllm. Needs RUN_ID, MAX_MODEL_LEN, MAX_NUM_SEQS, MAX_BATCHED_TOKENS,
# KV_CACHE_DTYPE (float16, fp8_e4m3, or fp8_e5m2), EVICTION_POLICY (lru, or agent from the
# cse291-agent-evict branch) and PREEMPTION_POLICY (fcfs, priority, or continuum).
# Continuum also needs CONTINUUM_TTL_S.
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/serve_env.sh"

require_env KV_CACHE_DTYPE
printf 'KV_CACHE_DTYPE=%s\n' "${KV_CACHE_DTYPE}" >> "${RUN_DIR}/serve_config.env"

if [[ "${EVICTION_POLICY}" != "lru" && "${EVICTION_POLICY}" != "agent" ]]; then
  echo "vLLM supports EVICTION_POLICY=lru or agent, got ${EVICTION_POLICY}" >&2
  exit 2
fi
export VLLM_KV_EVICTION_POLICY="${EVICTION_POLICY}"

continuum_args=()
if [[ "${PREEMPTION_POLICY}" == "continuum" ]]; then
  if [[ -z "${CONTINUUM_TTL_S:-}" ]]; then
    echo "PREEMPTION_POLICY=continuum requires CONTINUUM_TTL_S" >&2
    exit 2
  fi
  printf 'CONTINUUM_TTL_S=%s\n' "${CONTINUUM_TTL_S}" >> "${RUN_DIR}/serve_config.env"
  continuum_args=(--continuum-ttl-s "${CONTINUUM_TTL_S}")
fi

hf_args=()
if [[ -n "${HF_OVERRIDES:-}" ]]; then
  printf 'HF_OVERRIDES=%s\n' "${HF_OVERRIDES}" >> "${RUN_DIR}/serve_config.env"
  hf_args=(--hf-overrides "${HF_OVERRIDES}")
fi

tool_args=()
if [[ -n "${TOOL_CALL_PARSER:-}" ]]; then
  printf 'TOOL_CALL_PARSER=%s\n' "${TOOL_CALL_PARSER}" >> "${RUN_DIR}/serve_config.env"
  tool_args=(--enable-auto-tool-choice --tool-call-parser "${TOOL_CALL_PARSER}")
fi

pressure_args=()
if [[ -n "${PRESSURE_TTL:-}" ]]; then
  if [[ "${PREEMPTION_POLICY}" != "continuum" ]]; then
    echo "PRESSURE_TTL requires PREEMPTION_POLICY=continuum" >&2
    exit 2
  fi
  printf 'PRESSURE_TTL=1\n' >> "${RUN_DIR}/serve_config.env"
  pressure_args=(--pressure-ttl)
  if [[ -n "${PRESSURE_TTR_WEIGHTS:-}" ]]; then
    printf 'PRESSURE_TTR_WEIGHTS=%s\n' "${PRESSURE_TTR_WEIGHTS}" >> "${RUN_DIR}/serve_config.env"
    pressure_args+=(--pressure-ttr-weights "${PRESSURE_TTR_WEIGHTS}")
  fi
fi

adaptive_args=()
kv_args=()
if [[ -n "${ADAPTIVE_CACHE:-}" && "${PREEMPTION_POLICY}" != "continuum" ]]; then
  echo "ADAPTIVE_CACHE requires PREEMPTION_POLICY=continuum" >&2
  exit 2
fi
if [[ -n "${ADAPTIVE2:-}" && "${PREEMPTION_POLICY}" != "continuum" ]]; then
  echo "ADAPTIVE2 requires PREEMPTION_POLICY=continuum" >&2
  exit 2
fi
if [[ -n "${ADAPTIVE2:-}" && -n "${ADAPTIVE_CACHE:-}" ]]; then
  echo "ADAPTIVE2 and ADAPTIVE_CACHE are different policies" >&2
  exit 2
fi
if [[ -z "${ADAPTIVE2:-}" && ( -n "${ZIPCACHE:-}" || -n "${ADAPTIVE_CACHE:-}" ) ]]; then
  if [[ "${PREEMPTION_POLICY}" != "continuum" ]]; then
    echo "ZIPCACHE requires PREEMPTION_POLICY=continuum" >&2
    exit 2
  fi
  printf 'ZIPCACHE_PACK=1\n' >> "${RUN_DIR}/serve_config.env"
  export ZIPCACHE_PACK=1
fi
if [[ -n "${ADAPTIVE_CACHE:-}" ]]; then
  cpu_bytes=12884901888
  avail=0
  for _ in $(seq 1 24); do
    avail="$(awk '/MemAvailable/ {print $2 * 1024}' /proc/meminfo)"
    if [[ -n "${avail}" && "${avail}" -ge "${cpu_bytes}" ]]; then
      break
    fi
    sleep 5
  done
  if [[ -z "${avail}" || "${avail}" -lt "${cpu_bytes}" ]]; then
    echo "host MemAvailable ${avail:-0} is below cpu_bytes_to_use ${cpu_bytes}" >&2
    exit 2
  fi
  printf 'ADAPTIVE_CACHE=1\nCPU_BYTES=%s\nKV_CONNECTOR=OffloadingConnector\n' "${cpu_bytes}" >> "${RUN_DIR}/serve_config.env"
  adaptive_args=(--adaptive-cache)
  kv_args=(--kv-transfer-config "{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"cpu_bytes_to_use\":${cpu_bytes}}}")
fi
if [[ -n "${ADAPTIVE2:-}" ]]; then
  cpu_bytes=12884901888
  avail=0
  for _ in $(seq 1 24); do
    avail="$(awk '/MemAvailable/ {print $2 * 1024}' /proc/meminfo)"
    if [[ -n "${avail}" && "${avail}" -ge "${cpu_bytes}" ]]; then
      break
    fi
    sleep 5
  done
  if [[ -z "${avail}" || "${avail}" -lt "${cpu_bytes}" ]]; then
    echo "host MemAvailable ${avail:-0} is below cpu_bytes_to_use ${cpu_bytes}" >&2
    exit 2
  fi
  printf 'ADAPTIVE2=1\nCPU_BYTES=%s\nKV_CONNECTOR=OffloadingConnector\n' "${cpu_bytes}" >> "${RUN_DIR}/serve_config.env"
  export ADAPTIVE2=1
  adaptive_args=(--adaptive2)
  kv_args=(--kv-transfer-config "{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"cpu_bytes_to_use\":${cpu_bytes}}}")
fi

# GPU_MEMORY_UTILIZATION overrides the 0.90 default (the SWE-smith runs use 1.0).
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
printf 'GPU_MEMORY_UTILIZATION=%s\n' "${GPU_MEMORY_UTILIZATION}" >> "${RUN_DIR}/serve_config.env"

# The torch profiler stays idle until /start_profile. DEV_MODE exposes /reset_prefix_cache.
export VLLM_SERVER_DEV_MODE=1
profile_args=(--profiler-config
  "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"${RUN_DIR}/torch_profile\",\"torch_profiler_record_shapes\":true,\"torch_profiler_with_stack\":true,\"torch_profiler_use_gzip\":true}")

# Per-request spans (queue, prefill, decode, ttft, e2e) go to the OTLP collector.
bash "$(dirname "${BASH_SOURCE[0]}")/otel_collector.sh"
trace_args=(--otlp-traces-endpoint http://127.0.0.1:4317)

# NO_SPECULATOR=1 drops the EAGLE3 head to measure its memory cost.
spec_args=(--speculative-config '{"method":"eagle3","model":"RedHatAI/Qwen3-14B-speculator.eagle3","num_speculative_tokens":3}')
if [[ -n "${NO_SPECULATOR:-}" ]]; then spec_args=(); fi
block_args=()
if [[ -n "${NUM_GPU_BLOCKS_OVERRIDE:-}" ]]; then
  block_args=(--num-gpu-blocks-override "${NUM_GPU_BLOCKS_OVERRIDE}")
  printf 'NUM_GPU_BLOCKS_OVERRIDE=%s\n' "${NUM_GPU_BLOCKS_OVERRIDE}" >> "${RUN_DIR}/serve_config.env"
fi

vllm serve Qwen/Qwen3-14B-AWQ \
  --host 0.0.0.0 --port 8000 \
  --dtype float16 --quantization awq \
  --kv-cache-dtype "${KV_CACHE_DTYPE}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --max-num-batched-tokens "${MAX_BATCHED_TOKENS}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --scheduling-policy "${PREEMPTION_POLICY}" \
  "${continuum_args[@]}" \
  "${pressure_args[@]}" \
  "${adaptive_args[@]}" \
  "${kv_args[@]}" \
  "${hf_args[@]}" \
  "${tool_args[@]}" \
  "${spec_args[@]}" \
  "${block_args[@]}" \
  "${profile_args[@]}" \
  "${trace_args[@]}" \
  2>&1 | tee -a "${SERVE_LOG}"
