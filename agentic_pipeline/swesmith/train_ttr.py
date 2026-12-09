"""Fit the five TTR weights from recorded tool gaps. Labels are long-gap or censored."""

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict

FEATURE_COUNT = 5


class GapExample(BaseModel):
    model_config = ConfigDict(frozen=True)

    turn: int
    prompt_tokens: int
    last_gap_s: float
    ewma_gap_s: float
    label: int


def features_of(example: GapExample) -> tuple[float, float, float, float, float]:
    return (1.0, float(example.turn), example.prompt_tokens / 1000.0, example.last_gap_s, example.ewma_gap_s)


def examples_from_requests(rows: list[dict[str, object]], long_gap_s: float, ewma_decay: float) -> list[GapExample]:
    by_session: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        by_session.setdefault(str(row["session_id"]), []).append(row)
    examples: list[GapExample] = []
    for group in by_session.values():
        ordered = sorted(group, key=lambda row: int(row["turn"]))
        ewma_gap = 0.0
        last_gap = 0.0
        for index, row in enumerate(ordered):
            prompt = int(row["prompt_tokens"] or 0)
            if index + 1 < len(ordered):
                gap = max(0.0, float(ordered[index + 1]["t_send"]) - float(row["t_end"]))
                label = 1 if gap >= long_gap_s else 0
            else:
                gap = last_gap
                label = 1
            examples.append(
                GapExample(
                    turn=int(row["turn"]),
                    prompt_tokens=prompt,
                    last_gap_s=last_gap,
                    ewma_gap_s=ewma_gap,
                    label=label,
                )
            )
            if index + 1 < len(ordered):
                last_gap = gap
                ewma_gap = ewma_decay * ewma_gap + (1.0 - ewma_decay) * gap
    return examples


def fit_weights(
    examples: list[GapExample], steps: int, step_size: float
) -> tuple[float, float, float, float, float]:
    if not examples:
        raise ValueError("fit_weights requires at least one example")
    weights = [0.0] * FEATURE_COUNT
    for _ in range(steps):
        grad = [0.0] * FEATURE_COUNT
        for example in examples:
            features = features_of(example)
            score = sum(feature * weight for feature, weight in zip(features, weights))
            if score >= 0.0:
                pred = 1.0 / (1.0 + pow(2.718281828, -score))
            else:
                z = pow(2.718281828, score)
                pred = z / (1.0 + z)
            error = pred - example.label
            for index, feature in enumerate(features):
                grad[index] += error * feature
        scale = step_size / len(examples)
        weights = [weight - scale * part for weight, part in zip(weights, grad)]
    return (weights[0], weights[1], weights[2], weights[3], weights[4])


def write_weights(path: Path, weights: tuple[float, float, float, float, float]) -> None:
    path.write_text(json.dumps(list(weights)) + "\n")
