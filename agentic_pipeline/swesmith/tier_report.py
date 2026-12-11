"""Cross-cell report for the tiered concurrency x KV dtype replay: one JSON over seven run dirs plus the FP8 quality probe.

  tier_report.py --results-dir /data/cse291-results --instances /data/verified/instances_record.jsonl \
    --quality /data/cse291-results/kv-quality/fp16-vs-fp8_per_token_head.json --out /data/cse291-results/tiered-fp8-report.json

Reads per-run files only (cell_done.json, proxy_requests.jsonl, gpu_dmon.log, report/timeseries.csv, report/derived.json).
The proxy buffers responses, so t_first_byte is ~t_end: TTFT is close to e2e and tpot_s is close to 0 (no per-token ITL log exists).
Needs agentic_pipeline/bench and agentic_pipeline/swesmith on PYTHONPATH (flat sibling imports).
"""

import argparse
import csv
import sys
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from report import by_session, mean, read_models
from run_csv import dmon_columns, percentile
from session_proxy import RequestLog


class CellSpec(BaseModel):
    model_config = ConfigDict(frozen=True)
    dtype: str
    concurrency: int
    run_id: str
    kv_tokens: int


class CellDone(BaseModel):
    model_config = ConfigDict(frozen=True)
    wall_s: float
    kv_pool_gb: float | None
    status: str
    oom_count: int
    failed_sessions: list[str]


class Derived(BaseModel):
    model_config = ConfigDict(frozen=True)
    output_tokens_per_s: float


class InstanceRecord(BaseModel):
    model_config = ConfigDict(frozen=True)
    instance_id: str
    difficulty: str


class TierStats(BaseModel):
    model_config = ConfigDict(frozen=True)
    difficulty: str
    n_sessions: int
    mean_makespan_s: float | None
    mean_prefix_hit_rate: float | None


class CellMetrics(BaseModel):
    model_config = ConfigDict(frozen=True)
    dtype: str
    concurrency: int
    run_id: str
    status: str
    wall_s: float
    kv_pool_gb: float | None
    kv_tokens: int
    kv_usage_peak: float | None
    kv_usage_p50: float | None
    preemptions: float
    running_p50: float | None
    running_peak: float | None
    ttft_p50_s: float | None
    ttft_p99_s: float | None
    tpot_p50_s: float | None
    tpot_p99_s: float | None
    output_tokens_per_s: float
    mean_session_makespan_s: float | None
    prefix_hit_rate: float | None
    spec_acceptance: float | None
    oom_count: int
    failed_sessions: list[str]
    gpu_fb_mib_p50: float | None
    gpu_fb_mib_peak: float | None
    tiers: list[TierStats]


class QualityProbe(BaseModel):
    model_config = ConfigDict(frozen=True)
    baseline_dtype: str
    candidate_dtype: str
    mean_prefix_len: float
    mean_agreement: float
    mean_abs_logprob_delta: float
    baseline_acceptance: float | None
    candidate_acceptance: float | None


class TierReport(BaseModel):
    model_config = ConfigDict(frozen=True)
    cells: list[CellMetrics]
    quality: QualityProbe


class ReportArgs(BaseModel):
    model_config = ConfigDict(frozen=True)
    results_dir: Path
    instances: Path
    quality: Path
    out: Path


FP16 = "float16"
FP8_HEAD = "fp8_per_token_head"
FP8_E4M3 = "fp8_e4m3"
KV_TOKENS: dict[str, int] = {FP16: 45296, FP8_HEAD: 87872, FP8_E4M3: 90736}
CELLS: tuple[CellSpec, ...] = (
    CellSpec(dtype=FP16, concurrency=1, run_id="replay-c1-b8-t8192-l30000-lru-pfcfs-kvfloat16-20261125T045037Z", kv_tokens=KV_TOKENS[FP16]),
    CellSpec(dtype=FP16, concurrency=2, run_id="replay-c2-b8-t8192-l30000-lru-pfcfs-kvfloat16-20261125T052908Z", kv_tokens=KV_TOKENS[FP16]),
    CellSpec(dtype=FP16, concurrency=4, run_id="replay-c4-b8-t8192-l30000-lru-pfcfs-kvfloat16-20261125T054759Z", kv_tokens=KV_TOKENS[FP16]),
    CellSpec(dtype=FP8_HEAD, concurrency=1, run_id="replay-c1-b8-t8192-l30000-lru-pfcfs-kvfp8_per_token_head-20261125T055828Z", kv_tokens=KV_TOKENS[FP8_HEAD]),
    CellSpec(dtype=FP8_HEAD, concurrency=2, run_id="replay-c2-b8-t8192-l30000-lru-pfcfs-kvfp8_per_token_head-20261125T063640Z", kv_tokens=KV_TOKENS[FP8_HEAD]),
    CellSpec(dtype=FP8_HEAD, concurrency=4, run_id="replay-c4-b8-t8192-l30000-lru-pfcfs-kvfp8_per_token_head-20261125T065547Z", kv_tokens=KV_TOKENS[FP8_HEAD]),
    CellSpec(dtype=FP8_E4M3, concurrency=4, run_id="replay-c4-b8-t8192-l30000-lru-pfcfs-kvfp8_e4m3-20261125T070620Z", kv_tokens=KV_TOKENS[FP8_E4M3]),
)


def p50(values: list[float]) -> float | None:
    return percentile(sorted(values), 0.50) if values else None


def p99(values: list[float]) -> float | None:
    return percentile(sorted(values), 0.99) if values else None


def peak(values: list[float]) -> float | None:
    return max(values) if values else None


def csv_column(path: Path, name: str) -> list[float]:
    with path.open(newline="") as handle:
        return [float(row[name]) for row in csv.DictReader(handle) if row[name] != ""]


def spec_ratio(accepted: list[float], drafted: list[float]) -> float | None:
    total = sum(drafted)
    return sum(accepted) / total if total > 0 else None


def ttft_s(requests: list[RequestLog]) -> list[float]:
    return [r.t_first_byte - r.t_send for r in requests if r.t_first_byte is not None]


def tpot_s(requests: list[RequestLog]) -> list[float]:
    return [
        (r.t_end - r.t_first_byte) / max(r.completion_tokens - 1, 1)
        for r in requests
        if r.t_first_byte is not None and r.completion_tokens is not None
    ]


def prefix_hits(requests: list[RequestLog]) -> list[float]:
    return [
        r.cached_tokens / r.prompt_tokens
        for r in requests
        if r.cached_tokens is not None and r.prompt_tokens is not None and r.prompt_tokens > 0
    ]


def makespans(requests: list[RequestLog]) -> dict[str, float]:
    return {sid: max(r.t_end for r in rs) - min(r.t_send for r in rs) for sid, rs in by_session(requests).items()}


def tier_stats(requests: list[RequestLog], difficulty_of: dict[str, str]) -> list[TierStats]:
    spans = makespans(requests)
    difficulties = sorted({difficulty_of[sid] for sid in spans})
    return [
        TierStats(
            difficulty=difficulty,
            n_sessions=len([sid for sid in spans if difficulty_of[sid] == difficulty]),
            mean_makespan_s=mean([span for sid, span in spans.items() if difficulty_of[sid] == difficulty]),
            mean_prefix_hit_rate=mean(prefix_hits([r for r in requests if difficulty_of[r.session_id] == difficulty])),
        )
        for difficulty in difficulties
    ]


def dmon_has_column(path: Path, name: str) -> bool:
    header = next((line.lstrip("# ").split() for line in path.read_text().splitlines() if line.startswith("# gpu")), [])
    return name in header


def dmon_fb_mib(path: Path) -> list[float]:
    return dmon_columns(path, ("fb",))["fb"] if dmon_has_column(path, "fb") else []


def cell_metrics(spec: CellSpec, run_dir: Path, difficulty_of: dict[str, str]) -> CellMetrics:
    done = CellDone.model_validate_json((run_dir / "cell_done.json").read_text())
    derived = Derived.model_validate_json((run_dir / "report" / "derived.json").read_text())
    series = run_dir / "report" / "timeseries.csv"
    requests = read_models(run_dir / "proxy_requests.jsonl", RequestLog)
    kv_usage = csv_column(series, "kv_usage")
    running = csv_column(series, "running")
    fb = dmon_fb_mib(run_dir / "gpu_dmon.log")
    return CellMetrics(
        dtype=spec.dtype,
        concurrency=spec.concurrency,
        run_id=spec.run_id,
        status=done.status,
        wall_s=done.wall_s,
        kv_pool_gb=done.kv_pool_gb,
        kv_tokens=spec.kv_tokens,
        kv_usage_peak=peak(kv_usage),
        kv_usage_p50=p50(kv_usage),
        preemptions=sum(csv_column(series, "preemptions_delta")),
        running_p50=p50(running),
        running_peak=peak(running),
        ttft_p50_s=p50(ttft_s(requests)),
        ttft_p99_s=p99(ttft_s(requests)),
        tpot_p50_s=p50(tpot_s(requests)),
        tpot_p99_s=p99(tpot_s(requests)),
        output_tokens_per_s=derived.output_tokens_per_s,
        mean_session_makespan_s=mean(list(makespans(requests).values())),
        prefix_hit_rate=mean(prefix_hits(requests)),
        spec_acceptance=spec_ratio(csv_column(series, "spec_accepted_delta"), csv_column(series, "spec_drafted_delta")),
        oom_count=done.oom_count,
        failed_sessions=done.failed_sessions,
        gpu_fb_mib_p50=p50(fb),
        gpu_fb_mib_peak=peak(fb),
        tiers=tier_stats(requests, difficulty_of),
    )


def build_tier_report(results_dir: Path, instances: Path, quality: Path, specs: tuple[CellSpec, ...]) -> TierReport:
    difficulty_of = {i.instance_id: i.difficulty for i in read_models(instances, InstanceRecord)}
    return TierReport(
        cells=[cell_metrics(spec, results_dir / spec.run_id, difficulty_of) for spec in specs],
        quality=QualityProbe.model_validate_json(quality.read_text()),
    )


def parse_args(argv: list[str]) -> ReportArgs:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--instances", type=Path, required=True)
    parser.add_argument("--quality", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return ReportArgs.model_validate(vars(parser.parse_args(argv)))


def main(argv: list[str]) -> None:
    args = parse_args(argv)
    args.out.write_text(build_tier_report(args.results_dir, args.instances, args.quality, CELLS).model_dump_json(indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
