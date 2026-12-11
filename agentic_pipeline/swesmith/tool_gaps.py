"""Frozen tool-gap draws shared by every cache policy.

Half the draws land in (0, 2) seconds and half in (2, 8] seconds.
"""

import json
import random
from pathlib import Path

FAST_HI_S = 2.0
CAP_S = 8.0
SLOW_PROB = 0.5


def _fast_gap(rng: random.Random) -> float:
    gap = FAST_HI_S * rng.random()
    if gap == 0.0:
        return FAST_HI_S * 1e-6
    return gap


def _slow_gap(rng: random.Random) -> float:
    # (2, 8]
    return FAST_HI_S + (CAP_S - FAST_HI_S) * (1.0 - rng.random())


def sample_gap(rng: random.Random) -> float:
    if rng.random() < SLOW_PROB:
        return _slow_gap(rng)
    return _fast_gap(rng)


def _gap_in(rng: random.Random, low_s: float, high_s: float) -> float:
    # (low_s, high_s]
    return low_s + (high_s - low_s) * (1.0 - rng.random())


def gap_at(index: int, seed: int, ttl_s: float, cap_s: float) -> float:
    """One draw from the TTL split. Pairs stay one under and one over, so a long prefix stays near half."""
    if index < 0:
        raise ValueError(f"index must be >= 0, got {index}")
    if not 0.0 < ttl_s < cap_s:
        raise ValueError(f"ttl_s must sit strictly between 0 and cap_s, got ttl_s={ttl_s} cap_s={cap_s}")
    rng = random.Random(seed + (index // 2) * 1_000_003)
    under = _gap_in(rng, 0.0, ttl_s)
    over = _gap_in(rng, ttl_s, cap_s)
    order = [under, over]
    rng.shuffle(order)
    return order[index % 2]


def sample_tool_gaps_for_ttl(count: int, seed: int, ttl_s: float, cap_s: float) -> list[float]:
    if count < 2:
        raise ValueError(f"count must be >= 2 so both sides of {ttl_s}s exist, got {count}")
    if not 0.0 < ttl_s < cap_s:
        raise ValueError(f"ttl_s must sit strictly between 0 and cap_s, got ttl_s={ttl_s} cap_s={cap_s}")
    n_over = count // 2
    fraction = n_over / count
    if fraction < 0.45 or fraction > 0.55:
        raise ValueError(f"fraction above ttl {fraction} is outside 0.45 to 0.55")
    rng = random.Random(seed)
    under = [_gap_in(rng, 0.0, ttl_s) for _ in range(count - n_over)]
    over = [_gap_in(rng, ttl_s, cap_s) for _ in range(n_over)]
    gaps = under + over
    rng.shuffle(gaps)
    return gaps


def sample_tool_gaps(count: int, seed: int) -> list[float]:
    if count < 2:
        raise ValueError(f"count must be >= 2 so both sides of {FAST_HI_S}s exist, got {count}")
    rng = random.Random(seed)
    gaps = [sample_gap(rng) for _ in range(count)]
    if not any(gap < FAST_HI_S for gap in gaps):
        gaps[0] = _fast_gap(rng)
    if not any(gap > FAST_HI_S for gap in gaps):
        gaps[-1] = _slow_gap(rng)
    return gaps


def write_tool_gaps(path: Path, gaps: list[float]) -> None:
    path.write_text(json.dumps(gaps))


def read_tool_gaps(path: Path) -> list[float]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, list) or not payload:
        raise ValueError(f"gap file must be a non-empty JSON list of numbers: {path}")
    gaps: list[float] = []
    for value in payload:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"gap file must be a JSON list of numbers: {path}")
        gaps.append(float(value))
    return gaps
