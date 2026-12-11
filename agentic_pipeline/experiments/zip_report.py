"""Per-turn Continuum vs adaptive rows after ZipCache pull."""

import json
import re
import sys
from pathlib import Path

SWESMITH = Path("/data/CSE291_LLM_Agent_Sys/agentic_pipeline/swesmith")
sys.path.insert(0, str(SWESMITH))

from kv_quality import mean_abs_logprob_delta, token_agreement, token_id_of  # noqa: E402

ROOT = Path("/data/cse291-results")
SPANS = ROOT / "otel" / "spans.jsonl"
PREFILL = "gen_ai.latency.time_in_model_prefill"
LOAD_LINE = re.compile(r"cache_load session=(\S+) tokens=(\d+)")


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


def spans_in(window: tuple[float, float]) -> list[tuple[float, float]]:
    found: list[tuple[float, float]] = []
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
                        prefill = 0.0
                        for item in span.get("attributes") or []:
                            if item.get("key") != PREFILL:
                                continue
                            value = item.get("value") or {}
                            prefill = as_float(value.get("doubleValue")) or as_float(value.get("intValue")) or 0.0
                        found.append((arrival, prefill))
    return found


def prefill_of(row: dict, spans: list[tuple[float, float]]) -> float | None:
    inside = [prefill for arrival, prefill in spans if row["t_send"] <= arrival <= row["t_end"]]
    if not inside:
        return None
    return inside[0]


def generation(path: Path) -> tuple[list[int], list[float]] | None:
    if not path.exists():
        return None
    body = json.loads(path.read_text())
    content = ((body.get("choices") or [{}])[0].get("logprobs") or {}).get("content")
    if not content:
        return None
    return [token_id_of(item["token"]) for item in content], [float(item["logprob"]) for item in content]


def gap_before() -> dict[tuple[str, int], float]:
    gaps = json.loads((ROOT / "adaptive-smoke-corpus" / "gaps.json").read_text())
    corpus = ROOT / "adaptive-smoke-corpus" / "recorded"
    sessions = sorted(path.name for path in corpus.iterdir() if path.is_dir())
    assigned: dict[tuple[str, int], float] = {}
    cursor = 0
    for session in sessions:
        turns = sorted(int(path.stem[1:]) for path in (corpus / session).glob("t*.json"))
        for _previous, nxt in zip(turns, turns[1:]):
            assigned[(session, nxt)] = float(gaps[cursor])
            cursor += 1
    if cursor != len(gaps):
        raise SystemExit(f"gap file {len(gaps)} != boundaries {cursor}")
    return assigned


def run_dir(name: str) -> Path:
    return ROOT / f"serve-zip-{name}-kvfp8_per_token_head"


def pool_of(name: str) -> int | None:
    log = run_dir(name) / "serve.log"
    if not log.exists():
        return None
    last = None
    for line in log.read_text(errors="replace").splitlines():
        marker = "GPU KV cache size: "
        if marker in line and " tokens" in line:
            last = int(line.split(marker, 1)[1].split(" tokens", 1)[0].replace(",", ""))
    return last


def actions_of(name: str) -> dict[str, int]:
    log_path = run_dir(name) / "serve.log"
    text = log_path.read_text(errors="replace") if log_path.exists() else ""
    config = (run_dir(name) / "serve_config.env").read_text() if (run_dir(name) / "serve_config.env").exists() else ""
    counts = {
        "keep": 0,
        "quant_keep": 0,
        "quant_move": 0,
        "move": 0,
        "evict": 0,
        "fallback_evict": text.count("fallback=evict"),
        "cache_load": len(LOAD_LINE.findall(text)),
        "cache_load_miss": text.count("cache_load_miss"),
        "cache_store_wait": text.count("cache_store_wait"),
        "connector": 1 if "OffloadingConnector" in config or "ZIPCACHE_PACK=1" in config else 0,
    }
    for line in text.splitlines():
        if "cache_action " not in line or "fallback=evict" in line:
            continue
        for action in ("keep", "quant_keep", "quant_move", "move", "evict"):
            if f"action={action}" in line:
                counts[action] += 1
    return counts


def pulls_of(name: str) -> dict[str, int]:
    log_path = run_dir(name) / "serve.log"
    text = log_path.read_text(errors="replace") if log_path.exists() else ""
    counts: dict[str, int] = {}
    for session, _tokens in LOAD_LINE.findall(text):
        counts[session] = counts.get(session, 0) + 1
    return counts


def main() -> None:
    pools = {"continuum": pool_of("ctrl"), "adaptive": pool_of("adapt")}
    same_pool = pools["continuum"] is not None and pools["continuum"] == pools["adaptive"]
    gaps = gap_before()
    turns: list[dict] = []
    agreements: list[float] = []
    deltas: list[float] = []
    pull_left = {"ctrl": pulls_of("ctrl"), "adapt": pulls_of("adapt")}
    for name in ("ctrl", "adapt"):
        run = run_dir(name)
        proxy = [row for row in load_rows(run / "proxy_requests.jsonl") if not str(row["session_id"]).startswith("contender-")]
        window = (min(row["t_send"] for row in proxy), max(row["t_end"] for row in proxy)) if proxy else (0.0, 0.0)
        span_rows = spans_in(window)
        ordered = sorted(proxy, key=lambda row: (str(row["session_id"]), int(row["turn"])))
        for row in ordered:
            key = (row["session_id"], row["turn"])
            prompt = row.get("prompt_tokens") or 0
            cached = row.get("cached_tokens") or 0
            gap_s = gaps.get(key)
            left = pull_left[name].get(row["session_id"], 0)
            pulled = bool(gap_s is not None and gap_s > 2 and left > 0 and name == "adapt")
            if pulled:
                pull_left[name][row["session_id"]] = left - 1
            turns.append({
                "policy": "continuum" if name == "ctrl" else "adaptive",
                "session": row["session_id"],
                "turn": row["turn"],
                "gap_s": gap_s,
                "status": row["status"],
                "prompt_tokens": prompt,
                "cached_tokens": cached,
                "prefix_hit": (cached / prompt) if prompt else None,
                "prefill_s": prefill_of(row, span_rows),
                "e2e_s": row["t_end"] - row["t_send"],
                "pulled": pulled,
            })
    by_key: dict[tuple[str, int], dict[str, dict]] = {}
    for row in turns:
        by_key.setdefault((row["session"], row["turn"]), {})[row["policy"]] = row
    for key, pair in by_key.items():
        ctrl = pair.get("continuum")
        adapt = pair.get("adaptive")
        if ctrl is None or adapt is None:
            continue
        ctrl_hit = (ctrl["prefix_hit"] or 0) >= 0.5
        adapt_hit = (adapt["prefix_hit"] or 0) >= 0.5
        if ctrl_hit == adapt_hit:
            continue
        left = generation(run_dir("ctrl") / "responses" / f"{key[0]}-t{key[1]:03d}.json")
        right = generation(run_dir("adapt") / "responses" / f"{key[0]}-t{key[1]:03d}.json")
        if left is None or right is None:
            continue
        agreements.append(token_agreement(left[0], right[0]))
        deltas.append(mean_abs_logprob_delta(left[1], right[1]))
    report = {
        "pools": pools,
        "same_pool": same_pool,
        "comparison": "ok" if same_pool else "aborted_pool_mismatch",
        "turns": turns,
        "actions": {"continuum": actions_of("ctrl"), "adaptive": actions_of("adapt")},
        "quality_miss_vs_hit": {
            "pairs": len(agreements),
            "token_agreement": (sum(agreements) / len(agreements)) if agreements else None,
            "mean_abs_logprob_delta": (sum(deltas) / len(deltas)) if deltas else None,
        },
    }
    dest = ROOT / "adaptive-smoke-50-zip.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(dest)


if __name__ == "__main__":
    main()
