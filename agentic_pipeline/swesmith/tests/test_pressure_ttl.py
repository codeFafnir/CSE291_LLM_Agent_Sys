import importlib.util
from pathlib import Path

import pytest

MODULE_PATH = (
    Path(__file__).resolve().parents[3]
    / "third_party"
    / "vllm"
    / "vllm"
    / "v1"
    / "core"
    / "sched"
    / "pressure_ttl.py"
)


def load():
    spec = importlib.util.spec_from_file_location("pressure_ttl", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TTL = load()


def test_pressure_ttl_shrinks_when_memory_and_queue_rise() -> None:
    calm = TTL.pressure_ttl(2.0, 1.0, 0.0, 0.0, 0.1, 1.0, 1.0, 1.0)
    tight = TTL.pressure_ttl(2.0, 1.0, 1.0, 1.0, 0.1, 1.0, 1.0, 1.0)
    assert calm == pytest.approx(2.2)
    assert tight < calm


def test_ewma_moves_toward_the_sample() -> None:
    assert TTL.ewma(0.0, 1.0, 0.5) == pytest.approx(0.5)


def test_aimd_clamps() -> None:
    assert TTL.scale_after_pressure(0.3, 0.5, 0.25) == pytest.approx(0.25)
    scale, steps = TTL.scale_after_quiet(1.0, 7, 8, 0.1, 2.0)
    assert scale == pytest.approx(1.1)
    assert steps == 0
    scale, steps = TTL.scale_after_quiet(1.9, 7, 8, 0.2, 2.0)
    assert scale == pytest.approx(2.0)


def test_ttr_and_tiers() -> None:
    low = TTL.ttr_probability((1.0, 0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0, 0.0))
    assert low == pytest.approx(0.5)
    high = TTL.ttr_probability((1.0, 0.0, 0.0, 10.0, 0.0), (0.0, 0.0, 0.0, 1.0, 0.0))
    assert high > 0.9
    assert TTL.tier_of(0.2, 0.4, 0.7) == "hot"
    assert TTL.tier_of(0.5, 0.4, 0.7) == "warm"
    assert TTL.tier_of(0.9, 0.4, 0.7) == "cold"
    with pytest.raises(ValueError):
        TTL.ttr_probability((1.0,), (1.0, 2.0))


def test_victim_is_warm_then_higher_ttr() -> None:
    pins = [("hot-long", "hot", 0.95), ("warm-short", "warm", 0.45), ("warm-long", "warm", 0.69)]
    assert TTL.choose_victim(pins) == "warm-long"
    with pytest.raises(ValueError):
        TTL.choose_victim([])
