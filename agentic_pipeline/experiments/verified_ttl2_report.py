"""Collective and per-cell statistics for the TTL 2 s Verified sweep."""

import json
import sys
from pathlib import Path

ROOT = Path("/data/cse291-results")
MANIFEST = ROOT / "verified-ttl2-manifest.json"
SPANS = ROOT / "otel" / "spans.jsonl"
DEST = ROOT / "verified-ttl2.json"
TTFT = "gen_ai.latency.time_to_first_token"
E2E = "gen_ai.latency.e2e"
PREFILL = "gen_ai.latency.time_in_model_prefill"
DECODE = "gen_ai.latency.time_in_model_decode"
SPAN_KEYS = (TTFT, E2E, PREFILL, DECODE)
METRICS = ("ttft_s", "prefill_s", "decode_s", "e2e_s", "tpot_s")


def load_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def as_float(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def percentile(values: list[float], q: float) -> float:
    rank = (len(values) - 1) * q
    low = int(rank)
    high = low if rank == low else low + 1
    if high >= len(values):
        high = len(values) - 1
    return values[low] + (values[high] - values[low]) * (rank - low)


def stats(values: list[float]) -> dict[str, float | None]:
    names = ("mean", "p50", "p90", "p95", "p99", "max")
    if not values:
        return {name: None for name in names}
    ordered = sorted(values)
    return {
        "mean": sum(ordered) / len(ordered),
        "p50": percentile(ordered, 0.50),
        "p90": percentile(ordered, 0.90),
        "p95": percentile(ordered, 0.95),
        "p99": percentile(ordered, 0.99),
        "max": ordered[-1],
    }


def tpot(decode_s: float | None, completion_tokens: int | None) -> float | None:
    if decode_s is None or completion_tokens is None or completion_tokens < 2:
        return None
    return decode_s / (completion_tokens - 1)


def spans_in(window: tuple[float, float]) -> list[dict[str, float]]:
    found: list[dict[str, float]] = []
    if not SPANS.exists():
        return found
    with SPANS.open() as handle:
        for line in handle:
            if "llm_request" not in line:
                continue
            try:
                export = json.loads(line)
            except json.JSONDecodeError:
                continue
            for resource in export.get("resourceSpans") or []:
                for scope in resource.get("scopeSpans") or []:
                    for span in scope.get("spans") or []:
                        if span.get("name") != "llm_request":
                            continue
                        started = as_float(span.get("startTimeUnixNano"))
                        if started is None:
                            continue
                        arrival = started / 1e9
                        if arrival < window[0] or arrival > window[1]:
                            continue
                        fields = {"arrival": arrival}
                        for item in span.get("attributes") or []:
                            key = item.get("key")
                            if key not in SPAN_KEYS:
                                continue
                            value = item.get("value") or {}
                            number = as_float(value.get("doubleValue"))
                            if number is None:
                                number = as_float(value.get("intValue"))
                            if number is not None:
                                fields[key] = number
                        found.append(fields)
    return found


def span_of(row: dict, spans: list[dict[str, float]]) -> dict[str, float] | None:
    inside = [span for span in spans if row["t_send"] <= span["arrival"] <= row["t_end"]]
    if not inside:
        return None
    return min(inside, key=lambda span: abs(span["arrival"] - row["t_send"]))


def offload_bytes(serve_id: str) -> tuple[int | None, int | None]:
    log = ROOT / serve_id / "serve.log"
    if not log.exists():
        return None, None
    text = log.read_text(errors="replace")
    marker = "GPU KV cache size: "
    start = text.rfind(marker)
    part = text[start:] if start >= 0 else text
    store = load = None
    for line in part.splitlines():
        if "vllm:kv_offload_store_bytes=" in line:
            store = int(float(line.split("vllm:kv_offload_store_bytes=", 1)[1].split(",", 1)[0]))
        if "vllm:kv_offload_load_bytes=" in line:
            load = int(float(line.split("vllm:kv_offload_load_bytes=", 1)[1].split(",", 1)[0]))
    return store, load


def turns_of(run_dir: str) -> list[dict]:
    proxy = load_rows(Path(run_dir) / "proxy_requests.jsonl")
    proxy = [row for row in proxy if row.get("t_send") is not None and row.get("t_end") is not None]
    if not proxy:
        return []
    window = (min(row["t_send"] for row in proxy), max(row["t_end"] for row in proxy))
    spans = spans_in(window)
    turns: list[dict] = []
    for row in proxy:
        prompt = row.get("prompt_tokens") or 0
        cached = row.get("cached_tokens") or 0
        span = span_of(row, spans)
        decode_s = span.get(DECODE) if span else None
        completion = row.get("completion_tokens")
        turns.append({
            "status": row.get("status"),
            "prompt_tokens": prompt,
            "cached_tokens": cached,
            "prefix_hit": (cached / prompt) if prompt else None,
            "ttft_s": span.get(TTFT) if span else None,
            "e2e_s": span.get(E2E) if span else None,
            "prefill_s": span.get(PREFILL) if span else None,
            "decode_s": decode_s,
            "tpot_s": tpot(decode_s, completion if isinstance(completion, int) else None),
            "wall_s": row["t_end"] - row["t_send"],
        })
    return turns


def prefix_hit(rows: list[dict]) -> float | None:
    prompt = sum(row["prompt_tokens"] for row in rows if row["prompt_tokens"])
    cached = sum(row["cached_tokens"] or 0 for row in rows if row["prompt_tokens"])
    if not prompt:
        return None
    return cached / prompt


def summarize(rows: list[dict], wall: float | None, store: int | None, load: int | None) -> dict:
    ok = [row for row in rows if row["status"] == 200]
    body = {
        "n": len(rows),
        "n_200": len(ok),
        "prefix_hit": prefix_hit(ok),
        "wall_clock_s": wall,
        "store_bytes": store,
        "load_bytes": load,
    }
    for metric in METRICS:
        body[metric] = stats([row[metric] for row in ok if row[metric] is not None])
    return body


def wall_of(rows: list[dict]) -> float | None:
    if not rows:
        return None
    return max(row["wall_s"] for row in rows)


def main() -> None:
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else []
    cells = []
    pooled: dict[str, list[dict]] = {"continuum": [], "adaptive": []}
    for row in manifest:
        run_dir = row.get("run_dir") or ""
        turns = turns_of(run_dir) if run_dir else []
        store, load = offload_bytes(row["serve_id"])
        comparison = row["comparison"]
        if row["policy"] == "continuum" and ((store or 0) or (load or 0)):
            comparison = "failed_continuum_offload"
        summary = summarize(turns, wall_of(turns), store, load)
        cells.append({
            "concurrency": row["concurrency"],
            "policy": row["policy"],
            "comparison": comparison,
            "pool": row.get("pool"),
            "run_dir": run_dir,
            **summary,
        })
        if comparison == "ran":
            pooled[row["policy"]].extend([turn for turn in turns if turn["status"] == 200])
    report = {
        "cells": cells,
        "collective": {
            policy: summarize(rows, None, None, None)
            for policy, rows in pooled.items()
        },
    }
    DEST.write_text(json.dumps(report, indent=2) + "\n")
    local = Path(__file__).resolve().parent / "verified-ttl2.json"
    local.write_text(DEST.read_text())
    print(DEST)
    print(local)


if __name__ == "__main__":
    sys.exit(main() or 0)
