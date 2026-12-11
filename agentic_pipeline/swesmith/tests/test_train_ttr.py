from train_ttr import GapExample, examples_from_requests, fit_weights


def test_long_gap_is_a_positive_label() -> None:
    rows = [
        {"session_id": "a", "turn": 1, "t_send": 0.0, "t_end": 1.0, "prompt_tokens": 100},
        {"session_id": "a", "turn": 2, "t_send": 5.0, "t_end": 6.0, "prompt_tokens": 200},
    ]
    examples = examples_from_requests(rows, long_gap_s=2.0, ewma_decay=0.5)
    assert [example.label for example in examples] == [1, 1]
    assert examples[1].last_gap_s == 4.0


def test_fit_moves_gap_weight_up_when_long_gaps_are_positive() -> None:
    short = GapExample(turn=1, prompt_tokens=100, last_gap_s=0.1, ewma_gap_s=0.1, label=0)
    long = GapExample(turn=1, prompt_tokens=100, last_gap_s=8.0, ewma_gap_s=8.0, label=1)
    weights = fit_weights([short, long] * 20, steps=40, step_size=0.2)
    assert weights[3] > 0.0
