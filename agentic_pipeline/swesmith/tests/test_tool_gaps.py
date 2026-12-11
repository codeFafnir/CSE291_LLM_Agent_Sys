from tool_gaps import CAP_S, FAST_HI_S, gap_at, sample_tool_gaps, sample_tool_gaps_for_ttl


def test_sample_covers_both_sides_and_is_frozen() -> None:
    first = sample_tool_gaps(32, 7)
    second = sample_tool_gaps(32, 7)
    assert first == second
    assert all(0.0 < gap <= CAP_S for gap in first)
    assert any(gap < FAST_HI_S for gap in first)
    assert any(gap > FAST_HI_S for gap in first)


def test_ttl_split_is_half_and_frozen() -> None:
    for ttl in (2.0, 3.0, 4.0):
        first = sample_tool_gaps_for_ttl(48, int(ttl), ttl, CAP_S)
        second = sample_tool_gaps_for_ttl(48, int(ttl), ttl, CAP_S)
        assert first == second
        assert all(0.0 < gap <= CAP_S for gap in first)
        assert sum(gap > ttl for gap in first) == 24


def test_gap_at_pairs_stay_inside_the_band() -> None:
    gaps = [gap_at(index, 291, FAST_HI_S, CAP_S) for index in range(25)]
    assert all(0.0 < gap <= CAP_S for gap in gaps)
    fraction = sum(gap > FAST_HI_S for gap in gaps) / len(gaps)
    assert 0.45 <= fraction <= 0.55
    assert gaps == [gap_at(index, 291, FAST_HI_S, CAP_S) for index in range(25)]


def test_ttl_split_rejects_a_count_outside_the_band() -> None:
    try:
        sample_tool_gaps_for_ttl(3, 1, 2.0, CAP_S)
    except ValueError as exc:
        assert "0.45" in str(exc)
        return
    raise AssertionError("expected ValueError")
