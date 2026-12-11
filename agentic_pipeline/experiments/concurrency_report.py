"""Latency, quality, and bytes for the concurrency and TTL sweep."""

import json
import sys
from pathlib import Path

SWESMITH = Path("/data/CSE291_LLM_Agent_Sys/agentic_pipeline/swesmith")
sys.path.insert(0, str(SWESMITH))

from kv_quality import mean_abs_logprob_delta, token_agreement, token_id_of  # noqa: E402

ROOT = Path("/data/cse291-results")
SPANS = ROOT / "otel" / "spans.jsonl"
CORPUS = ROOT / "adaptive-smoke-corpus"
PREFIX = "serve-ttl"
DEST_NAME = "concurrency-ttl.json"
TTFT = "gen_ai.latency.time_to_first_token"
E2E = "gen_ai.latency.e2e"
PREFILL = "gen_ai.latency.time_in_model_prefill"
DECODE = "gen_ai.latency.time_in_model_decode"
SPAN_KEYS = (TTFT, E2E, PREFILL, DECODE)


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


def percentile(sorted_values: list[float], q: float) -> float:
    rank = (len(sorted_values) - 1) * q
    low = int(rank)
    high = int(rank) if rank == int(rank) else int(rank) + 1
    if high >= len(sorted_values):
        high = len(sorted_values) - 1
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (rank - low)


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


def gap_before(ttl: int) -> dict[tuple[str, int], float]:
    gaps = json.loads((CORPUS / f"gaps-ttl{ttl}.json").read_text())
    sessions = sorted(path.name for path in (CORPUS / "recorded").iterdir() if path.is_dir())
    assigned: dict[tuple[str, int], float] = {}
    cursor = 0
    for session in sessions:
        turns = sorted(int(path.stem[1:]) for path in (CORPUS / "recorded" / session).glob("t*.json"))
        for _previous, nxt in zip(turns, turns[1:]):
            assigned[(session, nxt)] = float(gaps[cursor])
            cursor += 1
    if cursor != len(gaps):
        raise SystemExit(f"gaps-ttl{ttl}.json has {len(gaps)} gaps, corpus has {cursor} boundaries")
    return assigned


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


def run_dir(conc: int, ttl: int, policy: str) -> Path:
    return ROOT / f"{PREFIX}{ttl}-c{conc}-{policy}-kvfp8_per_token_head"


def log_file(path: Path) -> Path:
    if path.is_dir():
        return path / "serve.log"
    return path


def log_text(path: Path, offset: int) -> str:
    log = log_file(path)
    if not log.exists():
        return ""
    with log.open("rb") as handle:
        handle.seek(offset)
        return handle.read().decode("utf-8", errors="replace")


def pool_of(path: Path, offset: int) -> int | None:
    last = None
    marker = "GPU KV cache size: "
    for line in log_text(path, offset).splitlines():
        if marker in line and " tokens" in line:
            last = int(line.split(marker, 1)[1].split(" tokens", 1)[0].replace(",", ""))
    return last


def bytes_after_boot(path: Path, offset: int) -> tuple[int | None, int | None]:
    text = log_text(path, offset)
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


def actions_of(path: Path, offset: int) -> dict[str, int]:
    text = log_text(path, offset)
    marker = "GPU KV cache size: "
    start = text.rfind(marker)
    part = text[start:] if start >= 0 else text
    counts = {"keep": 0, "move": 0, "evict": 0, "quant_keep": 0, "quant_move": 0}
    for line in part.splitlines():
        if "cache_action " not in line or "fallback=evict" in line:
            continue
        for action in counts:
            if f"action={action}" in line:
                counts[action] += 1
    return counts


def generation(path: Path) -> tuple[list[int], list[float]] | None:
    if not path.exists():
        return None
    body = json.loads(path.read_text())
    content = ((body.get("choices") or [{}])[0].get("logprobs") or {}).get("content")
    if not content:
        return None
    return [token_id_of(item["token"]) for item in content], [float(item["logprob"]) for item in content]


def cell_turns(conc: int, ttl: int, policy: str, gaps: dict[tuple[str, int], float]) -> tuple[list[dict], int | None, int | None, dict[str, int], int | None]:
    run = run_dir(conc, ttl, policy)
    pool = pool_of(run, 0)
    proxy = [
        row
        for row in load_rows(run / "proxy_requests.jsonl")
        if not str(row["session_id"]).startswith("contender-")
    ]
    window = (min(row["t_send"] for row in proxy), max(row["t_end"] for row in proxy)) if proxy else (0.0, 0.0)
    span_rows = spans_in(window)
    turns: list[dict] = []
    for row in proxy:
        key = (row["session_id"], row["turn"])
        gap_s = gaps.get(key)
        prompt = row.get("prompt_tokens") or 0
        cached = row.get("cached_tokens") or 0
        span = span_of(row, span_rows)
        decode_s = span.get(DECODE) if span else None
        completion = row.get("completion_tokens")
        turns.append({
            "concurrency": conc,
            "ttl_s": ttl,
            "policy": policy,
            "session": row["session_id"],
            "turn": row["turn"],
            "gap_s": gap_s,
            "gap_over_ttl": gap_s is not None and gap_s > ttl,
            "status": row["status"],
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
    store, load = bytes_after_boot(run, 0)
    return turns, pool, store, actions_of(run, 0), load


def prefix_of(rows: list[dict], over: bool) -> float | None:
    chosen = [row for row in rows if row["gap_over_ttl"] is over and row["prompt_tokens"]]
    prompt = sum(row["prompt_tokens"] for row in chosen)
    cached = sum(row["cached_tokens"] or 0 for row in chosen)
    if not prompt:
        return None
    return cached / prompt


def summarize(rows: list[dict], store: int | None, load: int | None, actions: dict[str, int], ttl: int) -> dict:
    ok = [row for row in rows if row["status"] == 200]
    failed = [row for row in rows if row["status"] != 200]
    wall = None
    if rows:
        wall = max(row["wall_s"] and 0 or 0 for row in rows)
    sends = [row for row in rows]
    # wall clock is reconstructed by the caller from proxy times; rows only carry per-request wall.
    return {
        "n": len(rows),
        "n_200": len(ok),
        "n_failed": len(failed),
        "failed_cell": any(row["status"] != 200 and (row["wall_s"] or 0) >= 900 for row in rows),
        "gap_over_ttl_fraction": (
            sum(1 for row in rows if row["gap_s"] is not None and row["gap_over_ttl"])
            / sum(1 for row in rows if row["gap_s"] is not None)
        ) if any(row["gap_s"] is not None for row in rows) else None,
        "prefix_hit_under_ttl": prefix_of(ok, False),
        "prefix_hit_over_ttl": prefix_of(ok, True),
        "ttft_s": stats([row["ttft_s"] for row in ok if row["ttft_s"] is not None]),
        "tpot_s": stats([row["tpot_s"] for row in ok if row["tpot_s"] is not None]),
        "prefill_s": stats([row["prefill_s"] for row in ok if row["prefill_s"] is not None]),
        "decode_s": stats([row["decode_s"] for row in ok if row["decode_s"] is not None]),
        "e2e_s": stats([row["e2e_s"] for row in ok if row["e2e_s"] is not None]),
        "store_bytes": store,
        "load_bytes": load,
        "actions": actions,
        "ttl_s": ttl,
        "sends": len(sends),
        "wall_clock_s": wall,
    }


def quality(conc: int, ttl: int, left: list[dict], right: list[dict]) -> dict:
    by_key: dict[tuple[str, int], dict[str, dict]] = {}
    for row in left + right:
        by_key.setdefault((row["session"], row["turn"]), {})[row["policy"]] = row
    agreements: list[float] = []
    deltas: list[float] = []
    for key, pair in by_key.items():
        ctrl = pair.get("continuum")
        adapt = pair.get("adaptive")
        if ctrl is None or adapt is None:
            continue
        if ((ctrl["prefix_hit"] or 0) >= 0.5) == ((adapt["prefix_hit"] or 0) >= 0.5):
            continue
        ctrl_gen = generation(run_dir(conc, ttl, "continuum") / "responses" / f"{key[0]}-t{key[1]:03d}.json")
        adapt_gen = generation(run_dir(conc, ttl, "adaptive") / "responses" / f"{key[0]}-t{key[1]:03d}.json")
        if ctrl_gen is None or adapt_gen is None:
            continue
        agreements.append(token_agreement(ctrl_gen[0], adapt_gen[0]))
        deltas.append(mean_abs_logprob_delta(ctrl_gen[1], adapt_gen[1]))
    return {
        "pairs": len(agreements),
        "token_agreement": (sum(agreements) / len(agreements)) if agreements else None,
        "mean_abs_logprob_delta": (sum(deltas) / len(deltas)) if deltas else None,
    }


MIX_BUCKETS = ("under_ttl", "over_ttl", "long_prompt", "long_prompt_shortest", "long_prompt_mid")


def load_categories(corpus: Path) -> dict[str, dict[str, object]]:
    payload = json.loads((corpus / "categories.json").read_text())
    sessions = payload["sessions"]
    if not isinstance(sessions, list):
        raise SystemExit("categories.json sessions must be a list")
    return {str(row["session_id"]): row for row in sessions}


def window_of(run: Path) -> tuple[Path, int, int | None]:
    meta = run / "log_window.json"
    if not meta.exists():
        return run / "serve.log", 0, None
    body = json.loads(meta.read_text())
    pool = body.get("pool_tokens")
    return Path(str(body["log_path"])), int(body["log_offset"]), int(pool) if isinstance(pool, int) else None


def bucket_rows(turns: list[dict], name: str) -> list[dict]:
    if name == "long_prompt":
        return [row for row in turns if row["category"] == "long_prompt"]
    if name in ("long_prompt_shortest", "long_shortest"):
        return [row for row in turns if row["length_band"] == "shortest"]
    if name in ("long_prompt_mid", "long_mid"):
        return [row for row in turns if row["length_band"] == "mid"]
    if name == "long_longest":
        return [row for row in turns if row["length_band"] == "longest"]
    return [row for row in turns if row["category"] == name and row["turn"] > 1]


def bucket_summary(rows: list[dict]) -> dict:
    ok = [row for row in rows if row["status"] == 200]
    return {
        "n": len(rows),
        "n_200": len(ok),
        "prefix_hit": prefix_of_rows(ok),
        "ttft_s": stats([row["ttft_s"] for row in ok if row["ttft_s"] is not None]),
        "tpot_s": stats([row["tpot_s"] for row in ok if row["tpot_s"] is not None]),
        "prefill_s": stats([row["prefill_s"] for row in ok if row["prefill_s"] is not None]),
        "decode_s": stats([row["decode_s"] for row in ok if row["decode_s"] is not None]),
        "e2e_s": stats([row["e2e_s"] for row in ok if row["e2e_s"] is not None]),
    }


def prefix_of_rows(rows: list[dict]) -> float | None:
    prompt = sum(row["prompt_tokens"] for row in rows if row["prompt_tokens"])
    cached = sum(row["cached_tokens"] or 0 for row in rows if row["prompt_tokens"])
    if not prompt:
        return None
    return cached / prompt


def mix_turns(
    conc: int,
    ttl: int,
    policy: str,
    categories: dict[str, dict[str, object]],
) -> tuple[list[dict], int | None, int | None, dict[str, int], int | None]:
    run = run_dir(conc, ttl, policy)
    log_path, offset, recorded_pool = window_of(run)
    pool = recorded_pool if recorded_pool is not None else pool_of(log_path, offset)
    proxy = [
        row
        for row in load_rows(run / "proxy_requests.jsonl")
        if not str(row["session_id"]).startswith("contender-")
    ]
    window = (min(row["t_send"] for row in proxy), max(row["t_end"] for row in proxy)) if proxy else (0.0, 0.0)
    span_rows = spans_in(window)
    turns: list[dict] = []
    for row in proxy:
        meta = categories.get(str(row["session_id"]))
        if meta is None:
            raise SystemExit(f"no category for {row['session_id']}")
        gap_by_ttl = meta.get("gap_by_ttl")
        if not isinstance(gap_by_ttl, dict):
            raise SystemExit(f"gap_by_ttl missing for {row['session_id']}")
        raw = gap_by_ttl.get(str(ttl))
        if isinstance(raw, list):
            if row["turn"] <= 1:
                gap_s = None
                category = "prefill"
            else:
                index = row["turn"] - 2
                if index >= len(raw):
                    raise SystemExit(f"no gap for {row['session_id']} turn {row['turn']}")
                gap_s = float(raw[index])
                category = "under_ttl" if gap_s <= ttl else "over_ttl"
        else:
            by_ttl = meta.get("category_by_ttl")
            if isinstance(by_ttl, dict) and str(ttl) in by_ttl:
                category = str(by_ttl[str(ttl)])
            elif "category" in meta:
                category = str(meta["category"])
            else:
                raise SystemExit(f"no category for {row['session_id']}")
            gap_s = float(raw) if row["turn"] > 1 or category == "long_prompt" else None
        band = meta.get("length_band")
        length_band = str(band) if isinstance(band, str) else None
        prompt = row.get("prompt_tokens") or 0
        cached = row.get("cached_tokens") or 0
        span = span_of(row, span_rows)
        decode_s = span.get(DECODE) if span else None
        completion = row.get("completion_tokens")
        turns.append({
            "concurrency": conc,
            "ttl_s": ttl,
            "policy": policy,
            "session": row["session_id"],
            "turn": row["turn"],
            "category": category,
            "length_band": length_band,
            "gap_s": gap_s,
            "gap_over_ttl": gap_s is not None and gap_s > ttl,
            "status": row["status"],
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
    store, load = bytes_after_boot(log_path, offset)
    return turns, pool, store, actions_of(log_path, offset), load


def summarize_mix(
    rows: list[dict],
    store: int | None,
    load: int | None,
    actions: dict[str, int],
    ttl: int,
    buckets: tuple[str, ...],
) -> dict:
    summary = summarize(rows, store, load, actions, ttl)
    summary["by_category"] = {name: bucket_summary(bucket_rows(rows, name)) for name in buckets}
    return summary


def write_mix90() -> None:
    categories = load_categories(CORPUS)
    cells = []
    turns: list[dict] = []
    for conc in (1, 2, 4):
        for ttl in (2, 3, 4):
            ctrl_turns, ctrl_pool, ctrl_store, ctrl_actions, ctrl_load = mix_turns(conc, ttl, "continuum", categories)
            adapt_turns, adapt_pool, adapt_store, adapt_actions, adapt_load = mix_turns(conc, ttl, "adaptive", categories)
            same = ctrl_pool is not None and ctrl_pool == adapt_pool
            ctrl_summary = summarize_mix(ctrl_turns, ctrl_store, ctrl_load, ctrl_actions, ttl, MIX_BUCKETS)
            adapt_summary = summarize_mix(adapt_turns, adapt_store, adapt_load, adapt_actions, ttl, MIX_BUCKETS)
            ctrl_summary["wall_clock_s"] = wall_of(conc, ttl, "continuum")
            adapt_summary["wall_clock_s"] = wall_of(conc, ttl, "adaptive")
            comparison = "ok" if same else "aborted_pool_mismatch"
            if same and (ctrl_summary["failed_cell"] or adapt_summary["failed_cell"]):
                comparison = "failed_timeout"
            cells.append({
                "concurrency": conc,
                "ttl_s": ttl,
                "pools": {"continuum": ctrl_pool, "adaptive": adapt_pool},
                "same_pool": same,
                "comparison": comparison,
                "continuum": ctrl_summary,
                "adaptive": adapt_summary,
                "quality_miss_vs_hit": quality(conc, ttl, ctrl_turns, adapt_turns) if same else None,
            })
            if same:
                turns.extend(ctrl_turns)
                turns.extend(adapt_turns)
    report = {"cells": cells, "turns": turns}
    dest = ROOT / DEST_NAME
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(dest)


TOOL_BUCKETS = ("under_ttl", "over_ttl")
LONG_BUCKETS = ("long_prompt", "long_shortest", "long_mid", "long_longest")


def write_labeled(buckets: tuple[str, ...]) -> dict:
    categories = load_categories(CORPUS)
    cells = []
    turns: list[dict] = []
    for conc in (1, 2, 4):
        for ttl in (2, 3, 4):
            ctrl_turns, ctrl_pool, ctrl_store, ctrl_actions, ctrl_load = mix_turns(conc, ttl, "continuum", categories)
            adapt_turns, adapt_pool, adapt_store, adapt_actions, adapt_load = mix_turns(conc, ttl, "adaptive", categories)
            same = ctrl_pool is not None and ctrl_pool == adapt_pool
            ctrl_summary = summarize_mix(ctrl_turns, ctrl_store, ctrl_load, ctrl_actions, ttl, buckets)
            adapt_summary = summarize_mix(adapt_turns, adapt_store, adapt_load, adapt_actions, ttl, buckets)
            ctrl_summary["wall_clock_s"] = wall_of(conc, ttl, "continuum")
            adapt_summary["wall_clock_s"] = wall_of(conc, ttl, "adaptive")
            comparison = "ok" if same else "aborted_pool_mismatch"
            if same and (ctrl_summary["failed_cell"] or adapt_summary["failed_cell"]):
                comparison = "failed_timeout"
            cells.append({
                "concurrency": conc,
                "ttl_s": ttl,
                "pools": {"continuum": ctrl_pool, "adaptive": adapt_pool},
                "same_pool": same,
                "comparison": comparison,
                "continuum": ctrl_summary,
                "adaptive": adapt_summary,
                "quality_miss_vs_hit": quality(conc, ttl, ctrl_turns, adapt_turns) if same else None,
            })
            if same:
                turns.extend(ctrl_turns)
                turns.extend(adapt_turns)
    return {"cells": cells, "turns": turns}


def collate_piles(report: dict, names: tuple[str, ...]) -> dict[str, dict]:
    ok = {
        (cell["concurrency"], cell["ttl_s"])
        for cell in report["cells"]
        if cell["comparison"] == "ok"
    }
    piled: dict[str, dict] = {}
    for name in names:
        piled[name] = {}
        for policy in ("continuum", "adaptive"):
            chosen = bucket_rows(
                [
                    turn
                    for turn in report["turns"]
                    if turn["policy"] == policy and (turn["concurrency"], turn["ttl_s"]) in ok
                ],
                name,
            )
            piled[name][policy] = {
                "stacked": bucket_summary(chosen),
                "by_concurrency": {
                    str(conc): bucket_summary([turn for turn in chosen if turn["concurrency"] == conc])
                    for conc in (1, 2, 4)
                },
                "by_ttl": {
                    str(ttl): bucket_summary([turn for turn in chosen if turn["ttl_s"] == ttl])
                    for ttl in (2, 3, 4)
                },
            }
    return piled


def wall_of(conc: int, ttl: int, policy: str) -> float | None:
    rows = [
        row
        for row in load_rows(run_dir(conc, ttl, policy) / "proxy_requests.jsonl")
        if not str(row["session_id"]).startswith("contender-")
    ]
    if not rows:
        return None
    return max(row["t_end"] for row in rows) - min(row["t_send"] for row in rows)


def main() -> None:
    cells = []
    turns: list[dict] = []
    for conc in (1, 2, 4):
        for ttl in (2, 3, 4):
            gaps = gap_before(ttl)
            ctrl_turns, ctrl_pool, ctrl_store, ctrl_actions, ctrl_load = cell_turns(conc, ttl, "continuum", gaps)
            adapt_turns, adapt_pool, adapt_store, adapt_actions, adapt_load = cell_turns(conc, ttl, "adaptive", gaps)
            same = ctrl_pool is not None and ctrl_pool == adapt_pool
            ctrl_summary = summarize(ctrl_turns, ctrl_store, ctrl_load, ctrl_actions, ttl)
            adapt_summary = summarize(adapt_turns, adapt_store, adapt_load, adapt_actions, ttl)
            ctrl_summary["wall_clock_s"] = wall_of(conc, ttl, "continuum")
            adapt_summary["wall_clock_s"] = wall_of(conc, ttl, "adaptive")
            cells.append({
                "concurrency": conc,
                "ttl_s": ttl,
                "pools": {"continuum": ctrl_pool, "adaptive": adapt_pool},
                "same_pool": same,
                "comparison": "ok" if same else "aborted_pool_mismatch",
                "continuum": ctrl_summary,
                "adaptive": adapt_summary,
                "quality_miss_vs_hit": quality(conc, ttl, ctrl_turns, adapt_turns) if same else None,
            })
            if same:
                turns.extend(ctrl_turns)
                turns.extend(adapt_turns)
    report = {"cells": cells, "turns": turns}
    dest = ROOT / DEST_NAME
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(dest)


if __name__ == "__main__":
    main()
