import pytest

from kv_quality import (
    DtypeRun,
    Generation,
    acceptance_rate,
    build_report,
    chat_body_of,
    counter_of,
    exact_prefix_len,
    late_turn,
    mean_abs_logprob_delta,
    token_agreement,
    token_id_of,
)
from session_proxy import RecordedTurn


def turn_of(turn: int, status: int) -> RecordedTurn:
    return RecordedTurn(session_id="s", turn=turn, request={"messages": []}, completion_tokens=5, status=status)


def test_late_turn_picks_highest_ok_turn() -> None:
    turns = [turn_of(1, 200), turn_of(3, 200), turn_of(4, 400), turn_of(2, 200)]
    assert late_turn(turns).turn == 3


def test_late_turn_without_ok_turn_raises() -> None:
    with pytest.raises(ValueError):
        late_turn([turn_of(1, 400), turn_of(2, 502)])


def test_exact_prefix_shorter_than_both() -> None:
    assert exact_prefix_len([1, 2, 3, 4], [1, 2, 9, 4, 5]) == 2


def test_exact_prefix_full_match() -> None:
    assert exact_prefix_len([1, 2, 3], [1, 2, 3]) == 3


def test_exact_prefix_unequal_lengths() -> None:
    assert exact_prefix_len([1, 2], [1, 2, 3, 4]) == 2


def test_agreement_full_match_and_empty() -> None:
    assert token_agreement([1, 2, 3], [1, 2, 3]) == 1.0
    assert token_agreement([], []) == 1.0


def test_agreement_counts_positions_over_longest() -> None:
    assert token_agreement([1, 2, 3, 4], [1, 9, 3]) == pytest.approx(2 / 4)


def test_agreement_unequal_lengths_shared_prefix_only() -> None:
    assert token_agreement([1, 2], [1, 2, 3, 4]) == pytest.approx(2 / 4)


def test_logprob_delta_uses_min_length() -> None:
    assert mean_abs_logprob_delta([-1.0, -2.0, -9.0], [-1.5, -1.0]) == pytest.approx(0.75)


@pytest.mark.parametrize("left,right", [([], [-1.0]), ([-1.0], []), ([], [])])
def test_logprob_delta_empty_raises(left: list[float], right: list[float]) -> None:
    with pytest.raises(ValueError):
        mean_abs_logprob_delta(left, right)


def test_token_id_parsing() -> None:
    assert token_id_of("token_id:151645") == 151645
    with pytest.raises(ValueError):
        token_id_of("hello")


def test_counter_sums_labelled_series() -> None:
    text = (
        "# HELP vllm:spec_decode_num_draft_tokens_total x\n"
        'vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="m"} 30.0\n'
        'vllm:spec_decode_num_draft_tokens_total{engine="1",model_name="m"} 12.0\n'
        "vllm:other_total 7.0\n"
    )
    assert counter_of(text, "vllm:spec_decode_num_draft_tokens_total") == 42.0
    with pytest.raises(ValueError):
        counter_of(text, "vllm:missing_total")


def test_acceptance_rate_null_without_drafts() -> None:
    assert acceptance_rate(3.0, 0.0) is None
    assert acceptance_rate(3.0, 12.0) == pytest.approx(0.25)


def test_chat_body_forces_greedy_and_drops_completion_cap() -> None:
    record = RecordedTurn(
        session_id="s",
        turn=2,
        request={"messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 9, "max_tokens": 9, "stream": False},
        completion_tokens=9,
        status=200,
    )
    body = chat_body_of(record, "m")
    assert body["max_tokens"] == 256 and body["temperature"] == 0
    assert body["logprobs"] is True and body["top_logprobs"] == 1
    assert "max_completion_tokens" not in body and "ignore_eos" not in body


def test_build_report_means_and_acceptance() -> None:
    base = DtypeRun(
        dtype="float16",
        generations=[
            Generation(session_id="a", turn=3, tokens=[1, 2, 3, 4], logprobs=[-1.0, -1.0]),
            Generation(session_id="b", turn=2, tokens=[5, 6], logprobs=[-2.0]),
        ],
        accepted_tokens=6.0,
        draft_tokens=12.0,
        failure=None,
    )
    cand = DtypeRun(
        dtype="fp8_per_token_head",
        generations=[
            Generation(session_id="a", turn=3, tokens=[1, 2, 9, 4], logprobs=[-1.5, -1.0]),
            Generation(session_id="b", turn=2, tokens=[5, 6], logprobs=[-2.0]),
        ],
        accepted_tokens=0.0,
        draft_tokens=0.0,
        failure=None,
    )
    report = build_report(base, cand)
    assert [s.prefix_len for s in report.sessions] == [2, 2]
    assert report.mean_agreement == pytest.approx((0.75 + 1.0) / 2)
    assert report.mean_abs_logprob_delta == pytest.approx((0.25 + 0.0) / 2)
    assert report.baseline_acceptance == pytest.approx(0.5)
    assert report.candidate_acceptance is None
    assert report.n_sessions == 2
    assert report.baseline_failure is None and report.candidate_failure is None


def run_of(dtype: str, ids: list[str], tokens: list[int], failure: str | None) -> DtypeRun:
    gens = [Generation(session_id=i, turn=1, tokens=tokens, logprobs=[-1.0] * len(tokens)) for i in ids]
    return DtypeRun(dtype=dtype, generations=gens, accepted_tokens=1.0, draft_tokens=2.0, failure=failure)


def test_build_report_session_mismatch_raises_with_ids_and_failure() -> None:
    base = run_of("float16", ["a", "b", "c"], [1], None)
    cand = run_of("fp8", ["a", "d"], [1], "status=503")
    with pytest.raises(ValueError, match=r"\['b', 'c'\].*\['d'\].*status=503"):
        build_report(base, cand)


def test_build_report_empty_generation_names_session_and_dtype() -> None:
    base = run_of("float16", ["a"], [1], None)
    cand = DtypeRun(
        dtype="fp8",
        generations=[Generation(session_id="a", turn=1, tokens=[], logprobs=[])],
        accepted_tokens=1.0,
        draft_tokens=2.0,
        failure=None,
    )
    with pytest.raises(ValueError, match="session_id=a dtype=fp8"):
        build_report(base, cand)
    with pytest.raises(ValueError, match="session_id=a dtype=float16"):
        build_report(cand.model_copy(update={"dtype": "float16"}), base.model_copy(update={"dtype": "fp8"}))


def test_build_report_carries_failure_strings() -> None:
    base = run_of("float16", ["a"], [1], "boom-a")
    cand = run_of("fp8", ["a"], [1], "boom-b")
    report = build_report(base, cand)
    assert (report.baseline_failure, report.candidate_failure) == ("boom-a", "boom-b")
