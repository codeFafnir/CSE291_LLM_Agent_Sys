# CSE 291 LLM Agent Systems

Course project for CSE 291: Systems for LLMs and AI Agents. The question is when a serving stack should keep an agent's key-value (KV) cache across a tool call, and in what form, instead of giving that GPU memory to another request.

Phase 1 measures a fixed server: speculative decoding, fp16 KV, LRU eviction, a 20,000-token cap, and Harbor's `terminus-2` agent on 30 terminal tasks. Raising concurrency from 1 to 4 doubled tokens per second and solved fewer tasks, because other requests stole the prefix during short tool gaps.

Phase 2 adds a four-action scheduler on top of Continuum's pin. At each tool boundary the server chooses **keep**, **quantize-and-keep**, **move to CPU**, or **evict**. The comparison that the report uses is a replay in which both the Continuum control and the adaptive policy can offload KV state to host memory. On that grid the adaptive policy is faster at high concurrency and slower when nothing else can use the GPU.

The measured numbers live in JSON under `agentic_pipeline/experiments/`. The writeup is `report.tex` (compiled `report.pdf`). Both are listed in `.gitignore`, so a fresh clone has the code and the archived JSON, not the PDF.

## Start here

Almost every shell script is meant to run on the course GPU box, an AWS `g6.2xlarge` (one NVIDIA L4, 24 GB) with a 300 GB volume mounted at `/data`. A laptop can read the repo, run the policy unit tests, and plot archived JSON. It cannot serve Qwen3-14B.

If you have never used this repo, do these in order:

1. Read this file through "Repository layout" and "The policy."
2. On a machine with Python 3.11+, run the policy tests. They do not need a GPU:

   ```bash
   python -m pytest agentic_pipeline/swesmith/tests/test_cache_policy.py -q
   ```

3. Open `agentic_pipeline/experiments/concurrency-ttl.json` and `report/plot_adaptive.py` if you want the Phase 2 numbers without rerunning anything. Regenerate the figures with `python3 report/plot_adaptive.py` from the repo root (needs `matplotlib` and `numpy`).
4. On the GPU box only, follow "First real run" below. Start with the 1-task canary (`nemotron-1`), not the 30-task job. The 30-task concurrency-1 job took about 2 hours.

Do not upgrade `third_party/vllm` or `third_party/sglang`. Both are pinned to branch `cse291-agent-evict`. Do not commit `.env`, AWS credential files, or `*.pem` keys.

## Coding agents

Coding agents were used throughout development, alongside the authors. Cursor and other agent harnesses wrote and revised scheduler code, experiment drivers, tests, plots, and the report. Treat agent-written scripts the same way you treat any other code in the tree: read the header comment, run the smallest cell first, and trust a number only when it comes from a run directory or from the archived JSON. Several later drivers were sketched for sweeps that did not all finish. The script catalog below says which ones produced the reported comparison.

## Repository layout

| Path | Role |
| --- | --- |
| `agentic_pipeline/bench/` | Start and profile the server. |
| `agentic_pipeline/experiments/` | One-shot setup, Harbor jobs, replay drivers, and archived JSON. |
| `agentic_pipeline/swesmith/` | Replay client, session proxy, tool-gap sampler, and policy tests. |
| `third_party/vllm` | vLLM fork, branch `cse291-agent-evict`. The adaptive choice lives in `vllm/v1/core/sched/cache_policy.py` and is called from `scheduler.py`. |
| `third_party/sglang` | SGLang fork, same branch. Wired up, not used for the reported comparison. |
| `non_agentic_pipeline/` | Single-request SPEED-Bench against the same model. No Harbor agent. |
| `results/agentic_results/` | Copies of the Phase 1 Harbor runs, including torch profiles. |
| `report.tex`, `report.pdf` | Course report. Gitignored. |
| `report/plot_adaptive.py`, `report/plot_appendix.py` | Rebuild the report figures from the JSON and the Phase 1 profiler table. |

## The policy

Continuum pins a finished turn's KV blocks for a fixed time-to-live, then drops them. The adaptive server replaces that pin. It searches candidate durations taken from tool gaps it has already seen (capped at 8 s) and picks the cheapest of:

| Action | When it is allowed | What it costs |
| --- | --- | --- |
| Keep | The request's blocks fit in the free pool. If they fit, this action always wins. | Pin duration, plus a prefill if the tool outlasts the pin. |
| Quantize-and-keep | The full pin does not fit and a half-size pin does. | Half the pin duration, the same miss prefill, plus 0.5 s. |
| Move | The candidate duration is at least a floor that starts at 2 s. | One CPU copy out and a probable copy back. |
| Evict | Always, once the full pin does not fit. | A full prefill. |

The prefill estimate is prompt length / 2800 tokens per second, until a measured CPU load replaces the copy cost. An expired pin is recorded as a censored gap. If a moved session returns sooner than the copy, the 2 s floor rises so the scheduler stops offloading agents that come back faster than the bus.

On the matched replay, quantize-and-keep was never selected. The wins are keep versus move. ZipCache packing (salient channels at 4 bits, the rest at 2 bits) is on for both sides of that grid, so the codec is not the experimental factor.

## Agents, tools, and dataset images

Everything below ran on the same L4 box. The model endpoint is always the local vLLM (or, in the unused SGLang path, port 30000). Two agents call it. The Phase 2 replay calls it with no agent at all.

**Harbor `terminus-2`, version 0.25.0.** This is the Phase 1 agent. `run_baseline.sh` starts it with `harbor run -a terminus-2 -e docker`. The model string is `openai/Qwen/Qwen3-14B-AWQ`. Thinking is off. Summarization is off. Each reply is capped at 2,048 tokens. The only tool the terminal tasks exercise is `bash_command`. A one-line patch in `experiments/patch_harbor_session.py` adds an `X-Session-ID` header on every turn so the scheduler can tell one agent from another. Harbor reaches the server at `http://host.docker.internal:8000/v1`.

**SWE-agent, commit `3ea751c`.** This is the agent for SWE-smith and SWE-bench Verified. `swesmith/agent_entry.py` runs `sweagent run-batch` and writes one tool span per step. The Python env is `/data/envs/sweagent`. Both configs keep the full history, parse a `DISCUSSION` block plus one fenced command, and cap a tool at 10 seconds (`TOOL_TIMEOUT_S`, overridable up to 15). Temperature is 0.7 and `top_p` is 0.8, with thinking off. The tool bundles are `tools/registry`, `tools/edit_anthropic` (`str_replace_editor`), `tools/search`, and `tools/submit`, plus bash. The blocklist is the interactive programs: `vim`, `vi`, `emacs`, `nano`, `gdb`, `less`, `tail -f`, `nohup`, and `python -m venv`. C and C++ use `agentic_pipeline/swesmith/agent_config.yaml`. Python uses `agentic_pipeline/swebench/agent_config.yaml`, which also tells the agent to activate the conda env `testbed` when imports fail. Execution is a swe-rex container named `<sanitized image>-<uuid4>`. The driver removes only containers that match that pattern and were created during the cell.

**No agent on the reported Phase 2 grid.** `concurrency-ttl-driver.sh` replays two recorded LOCA-bench sessions through `swesmith/replay.py` and `swesmith/session_proxy.py`. The prompts are frozen. A 60,000-token contender is a synthetic request, not an agent.

What the box records while any of these run: Prometheus `/metrics` once a second, `nvidia-smi dmon`, OpenTelemetry spans into the collector image `otel/opentelemetry-collector-contrib:0.116.1`, and a torch profile when a Harbor run finishes. Nemotron reward is the task verifier (1 or 0). SWE-smith scoring, only if `SCORE=1`, runs `ctest` for srt and thrift and `./codec_unittest` for openh264. SWE-bench Verified scoring was not part of the tables in the report.

| Dataset | Agent on the L4 | Images pulled or built |
| --- | --- | --- |
| Nemotron-Terminal, Phase 1, 20 easy + 10 medium | Harbor `terminus-2` | Base image `ghcr.io/laude-institute/t-bench/ubuntu-24-04:latest`. Each task has its own Dockerfile and is built on the box with `--force-build`. The `docker_image` field inside `task.toml` points at an internal registry and is not pulled. |
| LOCA-bench 64k replay, Phase 2 grid | None. Recorded turns from `64k-CourseAssistantS2LEnv` (41 turns) and `64k-CanvasArrangeExamS2LEnv` (9 turns) | No dataset image. A live LOCA pass, which the report does not use, runs in the `/data/LOCA-bench` virtualenv against the same server. |
| SWE-smith C++, three repos | SWE-agent, `swesmith/agent_config.yaml` | `docker pull --platform linux/amd64` of `swebench/swesmith.x86_64.cisco_1776_openh264.cf568c83`, `swebench/swesmith.x86_64.haivision_1776_srt.ce54b5ea`, and `swebench/swesmith.x86_64.apache_1776_thrift.32776c0f`. Repos on disk are `swesmith/cisco__openh264.cf568c83`, `swesmith/Haivision__srt.ce54b5ea`, and `swesmith/apache__thrift.32776c0f`. |
| SWE-bench Verified slice | SWE-agent, `swebench/agent_config.yaml` | One image per instance: `ghcr.io/epoch-research/swe-bench.eval.x86_64.<instance_id>:latest`, platform `linux/amd64`. Bootstrap checks that the first image checks out its `base_commit` under `/testbed` and that `/opt/miniconda3/envs/testbed/bin/python` runs. The django-only prep path does not rewrite names: it pulls the `image` field already stored on each `django/django` row. |

## Machine and fixed Phase 1 knobs

Runs used one `g6.2xlarge` in `us-west-2`: 8 vCPUs, 32 GiB host memory, one L4. Weights, datasets, Docker layers, and results sit on the 300 GB volume at `/data`. The instance store is not used.

These knobs are the Phase 1 baseline. Later scripts change KV dtype, context length, and the scheduler on purpose. Record whatever you change.

| Knob | Phase 1 value |
| --- | --- |
| Model | `Qwen/Qwen3-14B-AWQ` |
| Speculator | `RedHatAI/Qwen3-14B-speculator.eagle3`, 3 draft tokens |
| Weight dtype / KV dtype | float16 / float16 |
| Prefix caching | on |
| `MAX_MODEL_LEN` | 20000 |
| `MAX_NUM_SEQS` | 8 |
| `MAX_BATCHED_TOKENS` | 8192 |
| `EVICTION_POLICY` | `lru` |
| `PREEMPTION_POLICY` | `fcfs` |
| GPU memory utilization | 0.90 |
| Agent | Harbor `terminus-2` |
| Max completion tokens | 2048 |
| Thinking | off |
| Summarization | off (`enable_summarize=false`, proactive threshold 0) |
| Concurrency | 1, then 4, on the same server |

The unquantized Qwen3-14B checkpoint is about 29.5 GB and does not fit this GPU. Versions on the recorded runs: vLLM `0.32.1.dev1+g4b7cdeae4`, SGLang `0.5.23.dev1+gee1aa8663`, Harbor `0.25.0`.

Harbor task containers call the server at `host.docker.internal`. That name must resolve to the host. Each Nemotron task Dockerfile is built locally. Put Docker's data root on `/data`. The root volume is too small for 30 image builds.

## First real run

Do this on the box, after `bootstrap_ec2.sh` (below). Work from `agentic_pipeline` with the vLLM environment active.

```bash
source /data/envs/vllm/bin/activate
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME=/data/hf HUGGINGFACE_HUB_CACHE=/data/hf/hub TMPDIR=/data/tmp
cd agentic_pipeline
```

Download the dataset once, then build the task lists. A second fetch exits when `extracted/.done` exists.

```bash
bash experiments/fetch_nemotron_terminal.sh
python experiments/select_nemotron_smoke.py \
  --extracted-dir /data/datasets/nemotron-terminal/extracted \
  --out-dir /data/datasets/nemotron-terminal/set30 \
  --ids-out /data/datasets/nemotron-terminal/set30_ids.txt \
  --easy-count 20 \
  --medium-count 10 \
  --seed 291
```

Start the server in one shell. It refuses to start until every knob is set. It turns on an idle torch profiler, starts the OTEL collector if needed, and sends spans to `http://127.0.0.1:4317`. Leave the process running.

```bash
export RUN_ID=serve-vllm-l20000-set30
export MAX_MODEL_LEN=20000 MAX_NUM_SEQS=8 MAX_BATCHED_TOKENS=8192
export KV_CACHE_DTYPE=float16
export EVICTION_POLICY=lru PREEMPTION_POLICY=fcfs
bash bench/serve_vllm.sh
```

In another shell, same exports plus `SERVE_RUN_ID`, run one task first. The driver sends a short chat completion and exits unless speculative decoding actually moved.

```bash
export SERVE_RUN_ID=serve-vllm-l20000-set30
CONCURRENCY=1 bash experiments/run_baseline.sh vllm nemotron-1
```

When that directory contains `run_metrics.csv`, repeat with `nemotron-30` at concurrency 1 and then concurrency 4. Stop the server only after the second job has written its CSV. Concurrency 1 on the 30-task set took about 2 hours. Concurrency 4 took about 55 minutes.

Output directory:

```text
/data/cse291-results/baseline-vllm-nemotron-30-c<N>-b8-t8192-l20000-lru-<UTC>/
```

| Job name | Tasks |
| --- | --- |
| `nemotron-1` | First id of the 5-task smoke list. Use this to check the pipeline. |
| `nemotron-smoke` | 5 Nemotron tasks. |
| `nemotron-30` | 20 easy + 10 medium, seed 291. This is the Phase 1 table. |
| `smoke`, `easy30` | SWE-bench Pro ids, not the Nemotron set. |

## What a Harbor run writes

`run_baseline.sh` records a start timestamp, scrapes `/metrics` once a second, and runs `nvidia-smi dmon` for the whole job. After Harbor exits it writes `summary.json`. `run_csv.py` joins OTEL spans to trial windows. The last trajectory is then replayed through the server profiler: warmup, a cache flush, a cold pass, and a warm pass.

| File | Contents |
| --- | --- |
| `run_metrics.csv` | One row: latency percentiles, throughput, KV, prefix-cache hit rate, speculative acceptance. |
| `tasks.csv` | One row per task: reward, peak prompt tokens, duration, exception type. |
| `requests.csv` | One row per LLM request. `cached_tokens` is empty. The vLLM span does not carry it. |
| `timeseries.csv` | One row per second. Prefix hits and preemptions are cumulative counters. |
| `server_metrics.jsonl` | Raw Prometheus samples. |
| `traces/timeline.perfetto.json` | Per-request spans for a Perfetto viewer. |
| `traces/requests_raw.jsonl` | The exported `llm_request` spans. |
| `torch_profile/{cold,warm}/` | Gzipped PyTorch traces. Open `rank0*.pt.trace.json.gz` in a Chrome trace viewer, or read `rank0.profiler_out.txt`. |
| `harbor/<trial>/` | `result.json`, `agent/trajectory.json`, verifier logs. |
| `/data/cse291-results/all_runs.csv` | One appended row per run. |

A task passes when the verifier writes reward 1. `ContextLengthExceededError` means the agent hit 20,000 tokens with summarization off. That is a result, not a crashed run.

`trajectory.json` is ATIF 1.8. `tool_calls[].arguments.duration` is the wait the model asked for, not a measured gap. The measured gap is the time from the end of one LLM request to the next request in the same trial.

On the recorded 30-task runs, concurrency 1 kept the prefix (hit rate 0.914, no preemptions, peak KV 0.52). Concurrency 4 filled the cache (hit rate 0.817, 3 preemptions, peak KV 1.0). Speculative acceptance stayed near 0.68. Output rate went from 27 tok/s to 60 tok/s. Passes went from 4/30 to 2/30.

## Phase 2 replay

The reported comparison is `experiments/concurrency-ttl-driver.sh`. It is not a Harbor job. It replays two recorded LOCA-bench sessions (`CourseAssistant`, 41 turns, and `CanvasArrangeExam`, 9 turns) through `swesmith/replay.py`, with synthetic tool gaps and a 60,000-token background contender whenever a gap exceeds 2 s.

Eighteen cells: concurrency 1, 2, and 4, Continuum TTL 2, 3, and 4 seconds, each policy. ZipCache is on for every boot. The driver comment turns the CPU offloading connector on for every boot. A cell is kept only when both policies report the same GPU KV pool. Two cells aborted on a pool mismatch and are not in the report tables. Each finished cell is 50 HTTP 200 requests per policy. The archived summary is `agentic_pipeline/experiments/concurrency-ttl.json`.

Knobs that differ from Phase 1: KV dtype `fp8_per_token_head`, context cap 73,728 with YaRN factor 4, GPU memory utilization 0.95, `MAX_NUM_SEQS` equal to the cell concurrency, preemption policy `continuum`. The adaptive server is the same command with `ADAPTIVE_CACHE=1`, which reserves 12 GiB of host memory for vLLM's offloading connector.

Read a cell by makespan (`wall_clock_s`) and by per-turn proxy latency (`wall_s` on each turn: response end minus send). Do not treat OpenTelemetry prefill and decode spans as the primary number. Under concurrency a span is joined by arrival time, not by request id. One trial per cell, Continuum always first. There are no confidence intervals.

Best matched cell: concurrency 4, TTL 4 s. Makespan 1476.7 s to 1426.1 s (3.43% lower). 41 of 50 requests are strictly faster. The long-gap p95 falls from 224 s to 88 s. Concurrency 1 at TTL 4 s and concurrency 2 at TTL 2 s are slower under the adaptive policy. Prefix-hit rates match across policies. Details and figures are in `report.tex`.

To rerun that grid on the box, from `agentic_pipeline`, with the corpus already at `/data/cse291-results/adaptive-smoke-corpus`:

```bash
bash experiments/concurrency-ttl-driver.sh
```

Expect many hours. The driver boots a new server for every policy in every cell. Do not start it until a canary server answers `GET /v1/models`.

## Shell scripts

Paths are relative to the repo root. Scripts under `agentic_pipeline/` assume you `cd agentic_pipeline` first unless the header says otherwise. Read the first comment block of a script before you run it. Most of them exit 2 when a required environment variable is missing, and they print the name of the missing variable.

### Laptop side

| Script | Use |
| --- | --- |
| `agentic_pipeline/experiments/box.sh` | Remote control for the course EC2 box: `start`, `stop`, `ip`, `ssh`, `sync`, `status`. Requires `AWS_CREDS_FILE` (sourced, never printed). Optional `KEY_FILE` for SSH. This is the script you run from a laptop. Everything else below runs on the box. |

### One-time setup on the box

| Script | Use |
| --- | --- |
| `agentic_pipeline/experiments/bootstrap_ec2.sh` | First boot. Mounts the 300 GB volume at `/data`, builds `/data/envs/vllm` and `/data/envs/sglang` from the forks, installs Harbor, downloads `Qwen/Qwen3-14B-AWQ` and the EAGLE-3 head. Safe to re-run. Run from `agentic_pipeline`. |
| `agentic_pipeline/experiments/fetch_nemotron_terminal.sh` | Downloads `nvidia/Nemotron-Terminal-Synthetic-Tasks` to `/data/datasets/nemotron-terminal`. No-op once `extracted/.done` exists. |
| `agentic_pipeline/experiments/prepare_sglang_draft.sh` | Rewrites the SGLang draft-model config so the Eagle3 checkpoint is not loaded as a plain Llama. Needed only before `serve_sglang.sh`. |
| `agentic_pipeline/experiments/bootstrap_swesmith.sh` | After `bootstrap_ec2.sh`. Builds the SWE-agent and SWE-smith environments, picks C++ instances (`openh264`, `srt`, `thrift`), pulls their images. |
| `agentic_pipeline/experiments/bootstrap_swebench.sh` | After the two bootstraps above. Writes a SWE-bench Verified slice and a 20-instance smoke file, pulls smoke images. |
| `agentic_pipeline/experiments/prep_images.sh` | Pulls django images for a SWE-bench Verified subset outside any timed window. Needs `TIER_COUNTS`, `SEED`, `DATASET_JSONL`, `OUT_DIR`. |

### Serving

| Script | Use |
| --- | --- |
| `agentic_pipeline/bench/serve_env.sh` | Sourced by the serve scripts. Exits if `RUN_ID` or another required knob is unset, and creates the run directory under `/data/cse291-results`. |
| `agentic_pipeline/bench/serve_vllm.sh` | Phase 1 and Phase 2 server. Qwen3-14B-AWQ, EAGLE-3, prefix caching. Requires `RUN_ID`, `MAX_MODEL_LEN`, `MAX_NUM_SEQS`, `MAX_BATCHED_TOKENS`, `KV_CACHE_DTYPE`, `EVICTION_POLICY`, `PREEMPTION_POLICY`. Continuum also needs `CONTINUUM_TTL_S` (set by `start_serve.sh`). `ADAPTIVE_CACHE=1` turns on the four-action policy and the CPU connector. `ZIPCACHE=1` packs transferred pages. `NO_SPECULATOR=1` drops the draft head. `GPU_MEMORY_UTILIZATION` overrides 0.90. |
| `agentic_pipeline/bench/start_serve.sh` | Restarts that server inside a tmux session named `serve` and waits for `GET /v1/models`. Usage: `KV_CACHE_DTYPE=<dtype> start_serve.sh <run_id> <lru\|agent> <fcfs\|continuum> [ttl_seconds]`. The run id must contain `kv<dtype>`. Refuses to start over a live server. Phase 2 drivers call this. GPU utilization is 0.95. |
| `agentic_pipeline/bench/serve_sglang.sh` | Same role for SGLang, port 30000. More eviction policies (`lru`, `lfu`, `slru`, `priority`, `tlru`, `agent`). Not used for the reported comparison. |
| `agentic_pipeline/bench/serve_vllm_continuum.sh` | Older Continuum entry point that also starts LMCache CPU offload. Needs `LMCACHE_MAX_LOCAL_CPU_SIZE` in GB and a separate `vllm-continuum` env. The Phase 2 grid uses `serve_vllm.sh` plus `start_serve.sh` instead. |
| `agentic_pipeline/bench/otel_collector.sh` | Starts or reuses the Docker collector `cse291-otel`. vLLM spans append to `/data/cse291-results/otel/spans.jsonl`. `serve_vllm.sh` calls this. |
| `agentic_pipeline/bench/profile_online.sh` | Opens a torch-profiler window on an already running server. Usage: `profile_online.sh <vllm\|sglang> <out_dir> <seconds>`. vLLM writes traces under the server's `torch_profile/`, not under `out_dir`. |
| `agentic_pipeline/bench/nsys_serve.sh` | Wraps `serve_vllm.sh` or `serve_sglang.sh` in Nsight Systems. Needs `NSYS_DELAY_S` and `NSYS_DURATION_S`. The server keeps running after collection stops. |

### Phase 1 experiment drivers

| Script | Use |
| --- | --- |
| `agentic_pipeline/experiments/run_baseline.sh` | One Harbor job against an already running server. Usage: `run_baseline.sh <vllm\|sglang> <job>`. This produced the 30-task table. Checks that the speculator is live, then writes the run directory described above. |
| `agentic_pipeline/experiments/run_all.sh` | Chains baselines, capacity sweeps, eviction sweeps, and a profiling replay. Meant for `tmux` on the box after bootstrap. A failed step is logged and the chain continues. Needs `/data/cse291-results/replay_turn.json` for the profiling replay. |
| `agentic_pipeline/experiments/run_capacity_sweep.sh` | Synthetic prompts across context length, max sequences, concurrency, and prompt length. Restarts the server on OOM. Usage: `run_capacity_sweep.sh <vllm\|sglang>`. |
| `agentic_pipeline/experiments/run_eviction_sweep.sh` | For each eviction policy, start the server, run the easy-30 set, stop. vLLM only accepts `lru` and `agent`. SGLang accepts the longer list in `serve_sglang.sh`. |

### Replay and the adaptive grid

| Script | Use |
| --- | --- |
| `agentic_pipeline/experiments/run_replay.sh` | One replay cell. Recorded sessions go through the session proxy. No Docker and no SWE-agent. Tool gaps are scaled by `GAP_SCALE` (1 means the recorded gaps). Poisson arrivals at `RATE` sessions per second, in-flight cap `CONCURRENCY`. Restarts the server up to `MAX_RESTARTS` times if the engine dies. |
| `agentic_pipeline/experiments/run_matrix.sh` | A grid of `run_replay.sh` cells: fp16 and fp8 KV dtypes at concurrency 1, 2, and 4, plus one fp8 E4M3 cell at concurrency 4. One server restart per dtype. |
| `agentic_pipeline/experiments/concurrency-ttl-driver.sh` | The Phase 2 comparison in the report. Eighteen cells, both policies, matched GPU pools. See "Phase 2 replay." |
| `agentic_pipeline/experiments/zip-smoke-driver.sh` | Earlier 50-turn smoke. Continuum does not offload. Adaptive packs with ZipCache and pulls from CPU. A larger latency gap here is not the matched comparison, because the connector is not on both sides. |
| `agentic_pipeline/experiments/run_loca_sample.sh` | One live LOCA-bench subset pass through the session proxy. `ctrl` is Continuum with a 2 s TTL. `treat` adds the pressure controller (`--pressure-ttl`). This is a different policy from the four-action scheduler. |
| `agentic_pipeline/experiments/tool60-driver.sh` | 60 tool sessions, concurrency 1, 2, 4 and TTL 2, 3, 4, both policies. Stops launching new cells after 10 hours. The archived `tool60.json` only has two finished concurrency-1 cells, and adaptive was slower in both. |
| `agentic_pipeline/experiments/long12-driver.sh` | 12 long sessions. Written to start after `tool60` writes its report. |
| `agentic_pipeline/experiments/mix90-driver.sh` | 90 mixed sessions, same concurrency and TTL grid, both policies. |
| `agentic_pipeline/experiments/long-prefill-driver.sh` | 100 long prompts, same grid. |

`tool60`, `long12`, `mix90`, and `long-prefill` share a pattern: ZipCache on both, the CPU connector on the adaptive server only, and a pool check that aborts the adaptive replay when the GPU KV sizes differ. They are later sweeps. They are not the numbers in Tables 2 and 3 of the report.

### Live agent cells

| Script | Use |
| --- | --- |
| `agentic_pipeline/experiments/run_swesmith.sh` | One SWE-smith C++ cell. SWE-agent sessions, Poisson arrivals, in-flight cap `CONCURRENCY`, image key `openh264`, `srt`, or `thrift`. Optional `SCORE=1` runs the SWE-smith tests after the cell. Removes only swe-rex containers created during the cell. |
| `agentic_pipeline/experiments/run_swebench.sh` | One SWE-bench Verified cell. Same shape as `run_swesmith.sh` without the C++ image allow-list. `COUNT=1` is the canary. `RATE=1000000` means back-to-back arrivals. |
| `agentic_pipeline/experiments/verified-ttl2-driver.sh` | 30 SWE-bench Verified instances, TTL 2 s, concurrency 1, 2, and 4, both policies. ZipCache on both. The connector is required on adaptive and forbidden on Continuum. |
| `agentic_pipeline/experiments/verified-gap-driver.sh` | 25 SWE-bench Verified instances, TTL 2 s, concurrency 1 and 4, Poisson arrivals at 1 session per second so the queue stays occupied. Same connector split as `verified-ttl2-driver.sh`. |

Those Verified drivers are in the tree for a live accuracy comparison. They are not part of the current report.

### Non-agentic speed bench

These scripts live in `non_agentic_pipeline/scripts/` and do not start Harbor.

| Script | Use |
| --- | --- |
| `fetch_speed_bench.sh` | Builds the easy+medium SPEED-Bench parquet into `non_agentic_pipeline/speedbench/qualitative/test.parquet`. Needs `DATA_ROOT`. Does not download `cais/hle`. No-op once a `.done` file exists. |
| `serve_vllm.sh` | vLLM server for this bench. Same model and speculator, fp16 KV, no OTEL collector. Needs `RESULTS_ROOT`, `RUN_ID`, `MAX_MODEL_LEN`, `MAX_NUM_SEQS`, `MAX_BATCHED_TOKENS`, `HF_HOME`. |
| `run_speed_bench.sh` | Sends a subset JSONL at `CONCURRENCY` against that server and writes metric CSVs. Use a 3-line subset before the full file. |
| `profile_speed_bench.sh` | Torch-profiles one median easy prompt and one medium prompt, cold and warm, on the running speed-bench server. |

## Tests you can run without a GPU

```bash
python -m pytest agentic_pipeline/swesmith/tests/test_cache_policy.py -q
python -m pytest agentic_pipeline/swesmith/tests/test_replay.py agentic_pipeline/swesmith/tests/test_tool_gaps.py -q
```

`test_cache_policy.py` loads `third_party/vllm/.../cache_policy.py` directly. It checks the four actions: a short gap keeps, a long gap quantizes when the half pin fits, a long gap moves when even the half pin does not fit, and a tiny prefill cost evicts.

## Plots

From the repo root, with `matplotlib` and `numpy` installed:

```bash
python3 report/plot_adaptive.py
python3 report/plot_appendix.py
```

`plot_adaptive.py` reads `agentic_pipeline/experiments/concurrency-ttl.json` and writes `report/figures/adaptive_concurrency.*` and `report/figures/adaptive_makespan.*`. `plot_appendix.py` writes the winning-turn chart and the Phase 1 kernel chart. The kernel chart is the fp16 LRU baseline profile under `results/agentic_results/c4/.../torch_profile/warm/`. It is not an adaptive-policy profile.

`report.tex` includes those figures. Build it from the repo root if you have a TeX engine:

```bash
tectonic -X compile report.tex --outdir /tmp/cse291-report
```

## SGLang

`run_baseline.sh sglang <job>` targets port 30000 and reads `sglang-request-metrics` instead of the OTEL collector. Start it with `bench/serve_sglang.sh` and the same knobs, after `prepare_sglang_draft.sh`. The 30-task comparison was not repeated on SGLang.

## Common failures

| Symptom | Cause |
| --- | --- |
| `missing required env var` | The serve and run scripts do not default the experiment knobs. Export every name the header lists. |
| Speculator gate exits 3 | The draft head is not loaded, or `NO_SPECULATOR=1` was not set on a server that was started without it. |
| Server refuses to start, port 8000 still open | `start_serve.sh` will not overlay a live vLLM. Stop the old process first. Two servers on one L4 OOM. |
| Pool mismatch, adaptive replay skipped | The two boots printed different `GPU KV cache size` lines. The driver skips the cell. The report explains why. Do not average it into a speedup. |
| `ContextLengthExceededError` on a Harbor task | The agent crossed the context cap with summarization off. Record it. Do not turn summarization on if you want a Phase 1 rerun. |
| Docker fills the root disk | Point Docker's data root at `/data` before building Nemotron images. |
