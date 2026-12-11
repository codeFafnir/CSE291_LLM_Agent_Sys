import json
from pathlib import Path

import pytest

from session_proxy import RequestLog
from tier_report import (
    CellSpec,
    build_tier_report,
    cell_metrics,
    csv_column,
    dmon_fb_mib,
    makespans,
    p50,
    peak,
    prefix_hits,
    spec_ratio,
    tier_stats,
    tpot_s,
    ttft_s,
)

DMON_WITH_FB = (
    "# gpu    pwr  gtemp  mtemp     sm    mem    fb   bar1\n"
    "# Idx      W      C      C      %      %    MB     MB\n"
    "    0     60     54      -      0      0  100  100\n"
    "    0     60     54      -      0      0  300  100\n"
    "    0     60     54      -      0      0  200  100\n"
)
DMON_NO_FB = "# gpu    pwr  sm\n# Idx      W   %\n    0     60   0\n"
SERIES_HEADER = "ts,running,kv_usage,preemptions_delta,spec_accepted_delta,spec_drafted_delta\n"


def req(
    session: str, turn: int, send: float, first_byte: float | None, end: float, tokens: tuple[int, int, int | None] | None
) -> RequestLog:
    return RequestLog(
        session_id=session,
        turn=turn,
        request_id=f"{session}-t{turn:03d}",
        path="v1/chat/completions",
        t_send=send,
        t_first_byte=first_byte,
        t_end=end,
        status=200 if first_byte is not None else 502,
        error=None,
        max_tokens=64,
        request_bytes=10,
        prompt_tokens=tokens[0] if tokens else None,
        completion_tokens=tokens[1] if tokens else None,
        cached_tokens=tokens[2] if tokens else None,
    )


def test_p50_and_peak() -> None:
    assert p50([4.0, 1.0, 3.0, 2.0]) == pytest.approx(2.5)
    assert peak([4.0, 1.0, 3.0]) == 4.0
    assert p50([]) is None
    assert peak([]) is None


def test_ttft_skips_missing_first_byte() -> None:
    requests = [req("a", 1, 10.0, 12.0, 13.0, (10, 5, 0)), req("a", 2, 20.0, None, 21.0, None)]
    assert ttft_s(requests) == [pytest.approx(2.0)]


def test_tpot_divides_by_tokens_minus_one_floored_at_one() -> None:
    requests = [req("a", 1, 0.0, 1.0, 5.0, (10, 5, 0)), req("a", 2, 0.0, 1.0, 3.0, (10, 1, 0)), req("a", 3, 0.0, None, 3.0, None)]
    assert tpot_s(requests) == [pytest.approx(1.0), pytest.approx(2.0)]


def test_prefix_hit_needs_both_fields_and_positive_prompt() -> None:
    requests = [
        req("a", 1, 0.0, 1.0, 2.0, (100, 1, 50)),
        req("a", 2, 0.0, 1.0, 2.0, (100, 1, None)),
        req("a", 3, 0.0, 1.0, 2.0, (0, 1, 0)),
        req("a", 4, 0.0, 1.0, 2.0, (200, 1, 200)),
    ]
    assert prefix_hits(requests) == [pytest.approx(0.5), pytest.approx(1.0)]


def test_spec_ratio_and_zero_drafted_is_null() -> None:
    assert spec_ratio([1.0, 2.0], [2.0, 4.0]) == pytest.approx(0.5)
    assert spec_ratio([0.0], [0.0]) is None


def test_makespan_is_last_end_minus_first_send() -> None:
    requests = [req("a", 1, 10.0, 11.0, 12.0, (1, 1, 0)), req("a", 2, 20.0, 21.0, 25.0, (1, 1, 0)), req("b", 1, 5.0, 6.0, 8.0, (1, 1, 0))]
    assert makespans(requests) == {"a": pytest.approx(15.0), "b": pytest.approx(3.0)}


def test_tier_join_groups_sessions_by_difficulty() -> None:
    requests = [
        req("a", 1, 0.0, 1.0, 10.0, (100, 1, 50)),
        req("b", 1, 0.0, 1.0, 30.0, (100, 1, 100)),
        req("c", 1, 0.0, 1.0, 20.0, (100, 1, 0)),
    ]
    tiers = tier_stats(requests, {"a": "easy", "b": "hard", "c": "easy"})
    assert [t.difficulty for t in tiers] == ["easy", "hard"]
    assert tiers[0].n_sessions == 2
    assert tiers[0].mean_makespan_s == pytest.approx(15.0)
    assert tiers[0].mean_prefix_hit_rate == pytest.approx(0.25)
    assert tiers[1].n_sessions == 1
    assert tiers[1].mean_makespan_s == pytest.approx(30.0)
    assert tiers[1].mean_prefix_hit_rate == pytest.approx(1.0)


def test_dmon_fb_reads_column_and_missing_column_is_empty(tmp_path: Path) -> None:
    with_fb = tmp_path / "with.log"
    with_fb.write_text(DMON_WITH_FB)
    without = tmp_path / "without.log"
    without.write_text(DMON_NO_FB)
    assert dmon_fb_mib(with_fb) == [100.0, 300.0, 200.0]
    assert dmon_fb_mib(without) == []


def test_csv_column_skips_blank_cells(tmp_path: Path) -> None:
    path = tmp_path / "t.csv"
    path.write_text("a,b\n1,\n2,3\n")
    assert csv_column(path, "a") == [1.0, 2.0]
    assert csv_column(path, "b") == [3.0]


def write_run(run_dir: Path, dmon: str) -> None:
    (run_dir / "report").mkdir(parents=True)
    done = {"wall_s": 100, "kv_pool_gb": 7.09, "status": "complete", "oom_count": 0, "failed_sessions": []}
    (run_dir / "cell_done.json").write_text(json.dumps(done))
    (run_dir / "report" / "derived.json").write_text(json.dumps({"output_tokens_per_s": 12.5}))
    (run_dir / "report" / "timeseries.csv").write_text(
        SERIES_HEADER + "1,0,0.1,0,0,0\n2,2,0.5,1,3,4\n3,4,0.3,2,1,4\n"
    )
    (run_dir / "gpu_dmon.log").write_text(dmon)
    requests = [req("a", 1, 0.0, 1.0, 3.0, (100, 5, 50)), req("b", 1, 0.0, 2.0, 6.0, (100, 3, 100))]
    (run_dir / "proxy_requests.jsonl").write_text("\n".join(r.model_dump_json() for r in requests) + "\n")


def test_cell_metrics_end_to_end(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    write_run(run_dir, DMON_NO_FB)
    spec = CellSpec(dtype="float16", concurrency=4, run_id="run", kv_tokens=45296)
    cell = cell_metrics(spec, run_dir, {"a": "easy", "b": "hard"})
    assert cell.kv_usage_peak == pytest.approx(0.5)
    assert cell.kv_usage_p50 == pytest.approx(0.3)
    assert cell.preemptions == pytest.approx(3.0)
    assert cell.running_peak == 4.0
    assert cell.running_p50 == pytest.approx(2.0)
    assert cell.ttft_p50_s == pytest.approx(1.5)
    assert cell.tpot_p50_s == pytest.approx(1.25)
    assert cell.spec_acceptance == pytest.approx(0.5)
    assert cell.prefix_hit_rate == pytest.approx(0.75)
    assert cell.mean_session_makespan_s == pytest.approx(4.5)
    assert cell.gpu_fb_mib_p50 is None
    assert cell.gpu_fb_mib_peak is None
    assert cell.oom_count == 0
    assert [t.difficulty for t in cell.tiers] == ["easy", "hard"]


def test_build_tier_report_copies_quality_probe(tmp_path: Path) -> None:
    write_run(tmp_path / "run", DMON_WITH_FB)
    instances = tmp_path / "instances.jsonl"
    instances.write_text(
        "\n".join(json.dumps({"instance_id": sid, "difficulty": d, "problem_statement": "x"}) for sid, d in (("a", "easy"), ("b", "hard")))
    )
    quality = tmp_path / "quality.json"
    quality.write_text(
        json.dumps(
            {
                "baseline_dtype": "float16",
                "candidate_dtype": "fp8_per_token_head",
                "n_sessions": 0,
                "baseline_failure": None,
                "candidate_failure": None,
                "sessions": [],
                "mean_prefix_len": 76.0,
                "mean_agreement": 0.94,
                "mean_abs_logprob_delta": 0.006,
                "baseline_acceptance": 0.70,
                "candidate_acceptance": 0.71,
            }
        )
    )
    spec = CellSpec(dtype="float16", concurrency=1, run_id="run", kv_tokens=1)
    report = build_tier_report(tmp_path, instances, quality, (spec,))
    assert report.quality.candidate_dtype == "fp8_per_token_head"
    assert report.quality.mean_agreement == pytest.approx(0.94)
    assert report.cells[0].gpu_fb_mib_peak == 300.0
    assert report.cells[0].gpu_fb_mib_p50 == 200.0
