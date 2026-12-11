import importlib.util
from pathlib import Path

MODULE_PATH = (
    Path(__file__).resolve().parents[3]
    / "third_party"
    / "vllm"
    / "vllm"
    / "v1"
    / "core"
    / "sched"
    / "cache_policy.py"
)


def load():
    spec = importlib.util.spec_from_file_location("cache_policy", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


POLICY = load()


def choice_of(samples, free_blocks, prefill_s, copy_s, overhead, min_move_s):
    return POLICY.choose_action(
        samples,
        [],
        10.0,
        free_blocks,
        10.0,
        prefill_s,
        copy_s,
        copy_s,
        2.0,
        overhead,
        min_move_s,
    )


def test_short_gap_keeps() -> None:
    choice = choice_of([(0.5, False)] * 4, 10.0, 20.0, 3.0, 0.5, 2.0)
    assert choice.action == "keep"
    assert choice.tau_s == 0.5


def test_long_gap_quantizes_when_the_small_pin_fits() -> None:
    choice = choice_of([(5.0, False)] * 4, 6.0, 20.0, 3.0, 0.5, 2.0)
    assert choice.action == "quant_move"


def test_long_gap_moves_when_even_the_small_pin_does_not_fit() -> None:
    choice = choice_of([(5.0, False)] * 4, 4.0, 20.0, 3.0, 0.5, 2.0)
    assert choice.action == "quant_move"


def test_short_prefill_evicts() -> None:
    choice = choice_of([(5.0, False)] * 4, 4.0, 0.2, 3.0, 0.5, 2.0)
    assert choice.action == "evict"


def test_cheap_copy_does_not_beat_a_fit() -> None:
    choice = choice_of([(0.5, False), (5.0, False)], 10.0, 20.0, 0.01, 0.5, 2.0)
    assert choice.action == "keep"


def test_drop_after_pin_ignores_a_request_already_removed() -> None:
    requests: dict[str, object] = {}
    POLICY.drop_request(requests, "chatcmpl-astropy__astropy-14309-t004-8d7a4465")
    assert requests == {}


def test_drop_removes_a_request_still_in_the_active_map() -> None:
    requests: dict[str, object] = {"rid": object()}
    POLICY.drop_request(requests, "rid")
    assert requests == {}


def test_release_waits_for_the_store() -> None:
    assert POLICY.release_after_store("pending") is False
    assert POLICY.release_after_store("stored") is True
    try:
        POLICY.release_after_store("missing")
    except ValueError as exc:
        assert "missing" in str(exc)
        return
    raise AssertionError("expected ValueError")


def test_observe_changes_the_next_choice() -> None:
    samples = [(0.5, False)]
    before = choice_of(samples, 10.0, 20.0, 3.0, 0.5, 2.0)
    after_samples = POLICY.observe_gap(samples, 6.0, False)
    after = choice_of(after_samples, 4.0, 20.0, 3.0, 0.5, 2.0)
    assert before.action == "keep"
    assert after.action == "quant_move"
    assert POLICY.probability_le(after_samples, 0.5) < POLICY.probability_le(samples, 0.5)


def test_ttl_drop_quant_moves_when_the_copy_is_cheaper() -> None:
    choice = POLICY.choice_on_ttl_drop(20.0, 3.0, 3.0, 1.0, 0.5)
    assert choice.action == "quant_move"


def test_ttl_drop_evicts_when_prefill_is_cheaper() -> None:
    choice = POLICY.choice_on_ttl_drop(0.2, 3.0, 3.0, 1.0, 0.5)
    assert choice.action == "evict"
