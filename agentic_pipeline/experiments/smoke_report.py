"""Performance and quality for the 50-turn Continuum vs adaptive smoke."""

import json
import sys
from pathlib import Path

SWESMITH = Path("/data/CSE291_LLM_Agent_Sys/agentic_pipeline/swesmith")
sys.path.insert(0, str(SWESMITH))

from kv_quality import mean_abs_logprob_delta, token_agreement, token_id_of  # noqa: E402

ROOT = Path("/data/cse291-results")
SPANS = ROOT / "otel" / "spans.jsonl"
QUEUE = "gen_ai.latency.time_in_queue"
PREFILL = "gen_ai.latency.time_in_model_prefill"
DECODE = "gen_ai.latency.time_in_model_decode"


def rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def performance(name: str) -> dict:
    run = ROOT / f"serve-smoke-{name}-kvfp8_per_token_head"
    proxy = rows(run / "proxy_requests.jsonl")
    ok = [row for row in proxy if row["status"] == 200]
    prompt = sum(row.get("prompt_tokens") or 0 for row in ok)
    cached = sum(row.get("cached_tokens") or 0 for row in ok)
    start = min(row["t_send"] for row in proxy) if proxy else 0.0
    end = max(row["t_end"] for row in proxy) if proxy else 0.0
    wall = end - start
    log = (run / "serve.log").read_text(errors="replace") if (run / "serve.log").exists() else ""
    actions = {"keep": 0, "quant_keep": 0, "quant_move": 0, "move": 0, "evict": 0}
    for line in log.splitlines():
        if "cache_action " not in line or " action=" not in line or "fallback=evict" in line:
            continue
        for action in actions:
            if f"action={action}" in line:
                actions[action] += 1
    window = (start, end)
    queue, prefill, decode, spans = otel_shares(window)
    total = queue + prefill + decode
    return {
        "requests_ok": len(ok),
        "requests_failed": len(proxy) - len(ok),
        "wall_s": round(wall, 3),
        "requests_per_s": round(len(ok) / wall, 4) if wall else 0.0,
        "prefix_hit": round(cached / prompt, 4) if prompt else None,
        "prompt_tokens": prompt,
        "cached_tokens": cached,
        "otel_spans": spans,
        "queue_share": round(queue / total, 4) if total else None,
        "prefill_share": round(prefill / total, 4) if total else None,
        "decode_share": round(decode / total, 4) if total else None,
        "actions": actions,
        "fallback_evict": log.count("fallback=evict"),
        "cache_load": log.count("cache_load "),
    }


def as_float(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def attr_number(span: dict, key: str) -> float | None:
    for item in span.get("attributes") or []:
        if item.get("key") != key:
            continue
        value = item.get("value") or {}
        for field in ("doubleValue", "intValue"):
            number = as_float(value.get(field))
            if number is not None:
                return number
    return None


def otel_shares(window: tuple[float, float]) -> tuple[float, float, float, int]:
    queue = prefill = decode = 0.0
    count = 0
    if not SPANS.exists():
        return queue, prefill, decode, count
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
                        queue += attr_number(span, QUEUE) or 0.0
                        prefill += attr_number(span, PREFILL) or 0.0
                        decode += attr_number(span, DECODE) or 0.0
                        count += 1
    return queue, prefill, decode, count


def generation(path: Path) -> tuple[list[int], list[float]] | None:
    body = json.loads(path.read_text())
    content = ((body.get("choices") or [{}])[0].get("logprobs") or {}).get("content")
    if not content:
        return None
    return [token_id_of(item["token"]) for item in content], [item["logprob"] for item in content]


def quality() -> dict:
    ctrl = ROOT / "serve-smoke-ctrl-kvfp8_per_token_head" / "responses"
    adapt = ROOT / "serve-smoke-adapt-kvfp8_per_token_head" / "responses"
    agreements: list[float] = []
    deltas: list[float] = []
    missing = 0
    for path in sorted(ctrl.glob("*.json")):
        other = adapt / path.name
        if not other.exists():
            missing += 1
            continue
        left = generation(path)
        right = generation(other)
        if left is None or right is None:
            missing += 1
            continue
        agreements.append(token_agreement(left[0], right[0]))
        deltas.append(mean_abs_logprob_delta(left[1], right[1]))
    return {
        "pairs": len(agreements),
        "missing_or_no_logprobs": missing,
        "token_agreement": round(sum(agreements) / len(agreements), 4) if agreements else None,
        "mean_abs_logprob_delta": round(sum(deltas) / len(deltas), 6) if deltas else None,
    }


def main() -> None:
    report = {
        "corpus_turns": 50,
        "gaps": json.loads((ROOT / "adaptive-smoke-corpus" / "gaps.json").read_text()),
        "pool_note": "control booted at 76944 KV tokens; adaptive booted at 88528. A 57856-token pin plus a second long request does not fit the smaller pool.",
        "performance": {"continuum": performance("ctrl"), "adaptive": performance("adapt")},
        "quality_adaptive_vs_continuum": quality(),
        "reading": (
            "Adaptive helps only if it finishes more requests or uses less prefill while token agreement stays near 1. "
            "fallback=evict equal to the move count means the move was not a GPU transfer."
        ),
    }
    dest = ROOT / "adaptive-smoke-50.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(dest)


if __name__ == "__main__":
    main()
