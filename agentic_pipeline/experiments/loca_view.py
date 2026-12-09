"""One HTML page for a LOCA control run and a pressure-controller run.

Reads proxy_requests.jsonl, server_metrics.jsonl, serve.log, instances.jsonl,
and the shared OTEL spans file. Writes a single HTML file.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
from datetime import datetime
from pathlib import Path

PIN_RE = re.compile(
    r"pressure_pin session=(\S+) tier=(\S+) ttr=([0-9.]+) ttl=([0-9.]+) p_mem=([0-9.]+) p_queue=([0-9.]+)"
)
STAMP_RE = re.compile(r"(\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
QUEUE_KEY = "gen_ai.latency.time_in_queue"
PREFILL_KEY = "gen_ai.latency.time_in_model_prefill"
DECODE_KEY = "gen_ai.latency.time_in_model_decode"
KV_KEY = "vllm:kv_cache_usage_perc"


class Turn(object):
    def __init__(self, t_send: float, t_end: float, prompt: int | None, cached: int | None, status: int) -> None:
        self.t_send = t_send
        self.t_end = t_end
        self.prompt = prompt
        self.cached = cached
        self.status = status


class Pin(object):
    def __init__(self, session: str, tier: str, ttl: float, p_mem: float, t: float | None) -> None:
        self.session = session
        self.tier = tier
        self.ttl = ttl
        self.p_mem = p_mem
        self.t = t


def read_jsonl(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    rows: list[dict[str, object]] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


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


def as_int(value: object) -> int | None:
    number = as_float(value)
    if number is None:
        return None
    return int(number)


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return ordered[index]


def turns_of(rows: list[dict[str, object]]) -> dict[str, list[Turn]]:
    grouped: dict[str, list[Turn]] = {}
    for row in rows:
        session = row.get("session_id")
        t_send = as_float(row.get("t_send"))
        t_end = as_float(row.get("t_end"))
        status = as_int(row.get("status"))
        if not isinstance(session, str) or t_send is None or t_end is None or status is None:
            continue
        grouped.setdefault(session, []).append(
            Turn(t_send, t_end, as_int(row.get("prompt_tokens")), as_int(row.get("cached_tokens")), status)
        )
    for session_turns in grouped.values():
        session_turns.sort(key=lambda turn: turn.t_send)
    return grouped


def gaps_of(session_turns: list[Turn]) -> list[float]:
    gaps: list[float] = []
    for prev, nxt in zip(session_turns, session_turns[1:]):
        gaps.append(max(0.0, nxt.t_send - prev.t_end))
    return gaps


def prefix_hit(session_turns: list[Turn]) -> float | None:
    prompt = sum(turn.prompt or 0 for turn in session_turns)
    cached = sum(turn.cached or 0 for turn in session_turns)
    if prompt == 0:
        return None
    return cached / prompt


def stamp_of(line: str) -> float | None:
    match = STAMP_RE.search(line)
    if match is None:
        return None
    parsed = datetime.strptime("2026 " + match.group(1), "%Y %m-%d %H:%M:%S")
    return parsed.timestamp()


def pins_of(path: Path) -> list[Pin]:
    if not path.exists():
        return []
    pins: list[Pin] = []
    for line in path.read_text(errors="replace").splitlines():
        match = PIN_RE.search(line)
        if match is None:
            continue
        pins.append(
            Pin(match.group(1), match.group(2), float(match.group(4)), float(match.group(5)), stamp_of(line))
        )
    return pins


def kv_samples(path: Path) -> list[tuple[float, float]]:
    samples: list[tuple[float, float]] = []
    for row in read_jsonl(path):
        ts = as_float(row.get("ts"))
        series = row.get("series")
        if ts is None or not isinstance(series, dict):
            continue
        usage = as_float(series.get(KV_KEY))
        if usage is None:
            continue
        samples.append((ts, usage))
    return samples


def peak_kv(samples: list[tuple[float, float]], start: float, end: float) -> float | None:
    inside = [usage for ts, usage in samples if start <= ts <= end]
    if not inside:
        return None
    return max(inside)


def attr_number(span: dict[str, object], key: str) -> float | None:
    attributes = span.get("attributes")
    if not isinstance(attributes, list):
        return None
    for item in attributes:
        if not isinstance(item, dict) or item.get("key") != key:
            continue
        value = item.get("value")
        if not isinstance(value, dict):
            return None
        for field in ("doubleValue", "intValue"):
            number = as_float(value.get(field))
            if number is not None:
                return number
    return None


def otel_shares(path: Path, start: float, end: float) -> tuple[float, float, float, int]:
    queue = 0.0
    prefill = 0.0
    decode = 0.0
    count = 0
    if not path.exists():
        return (0.0, 0.0, 0.0, 0)
    with path.open() as handle:
        for line in handle:
            if "llm_request" not in line:
                continue
            try:
                export = json.loads(line)
            except json.JSONDecodeError:
                continue
            resources = export.get("resourceSpans")
            if not isinstance(resources, list):
                continue
            for resource in resources:
                if not isinstance(resource, dict):
                    continue
                scopes = resource.get("scopeSpans")
                if not isinstance(scopes, list):
                    continue
                for scope in scopes:
                    if not isinstance(scope, dict):
                        continue
                    spans = scope.get("spans")
                    if not isinstance(spans, list):
                        continue
                    for span in spans:
                        if not isinstance(span, dict) or span.get("name") != "llm_request":
                            continue
                        started = as_float(span.get("startTimeUnixNano"))
                        if started is None:
                            continue
                        arrival = started / 1e9
                        if arrival < start or arrival > end:
                            continue
                        queue += attr_number(span, QUEUE_KEY) or 0.0
                        prefill += attr_number(span, PREFILL_KEY) or 0.0
                        decode += attr_number(span, DECODE_KEY) or 0.0
                        count += 1
    return (queue, prefill, decode, count)


def window_of(run_dir: Path, turns: dict[str, list[Turn]]) -> tuple[float, float]:
    start_path = run_dir / "window_start"
    start = float(start_path.read_text().strip()) if start_path.exists() else None
    stamps = [turn.t_send for session_turns in turns.values() for turn in session_turns]
    stamps += [turn.t_end for session_turns in turns.values() for turn in session_turns]
    if start is None:
        start = min(stamps) if stamps else 0.0
    end = max(stamps) if stamps else start
    return (start, end)


def fmt(value: float | None, digits: int) -> str:
    if value is None:
        return "—"
    return ("%." + str(digits) + "f") % value


def bar(width_s: float, scale: float, kind: str, label: str) -> str:
    pct = 0.0 if scale <= 0 else 100.0 * width_s / scale
    return '<i class="%s" style="width:%.3f%%" title="%s"></i>' % (kind, pct, html.escape(label))


def bubble_rows(turns: dict[str, list[Turn]], pins: list[Pin], order: list[str]) -> str:
    durations: list[float] = []
    for session in order:
        session_turns = turns.get(session, [])
        if not session_turns:
            continue
        durations.append(session_turns[-1].t_end - session_turns[0].t_send)
    scale = max(durations) if durations else 1.0
    pins_by_session: dict[str, list[Pin]] = {}
    for pin in pins:
        pins_by_session.setdefault(pin.session, []).append(pin)
    rows: list[str] = []
    for session in order:
        session_turns = turns.get(session, [])
        if not session_turns:
            rows.append("<tr><td>%s</td><td></td></tr>" % html.escape(session))
            continue
        origin = session_turns[0].t_send
        pieces: list[str] = []
        session_pins = pins_by_session.get(session, [])
        for index, turn in enumerate(session_turns):
            pieces.append(bar(turn.t_end - turn.t_send, scale, "llm", "llm %.1fs" % (turn.t_end - turn.t_send)))
            if index < len(session_turns) - 1:
                gap = session_turns[index + 1].t_send - turn.t_end
                tier = session_pins[index].tier if index < len(session_pins) else "fixed"
                pieces.append(bar(gap, scale, "gap", "gap %.1fs tier %s" % (gap, tier)))
        rows.append("<tr><td>%s</td><td class=\"lane\">%s</td></tr>" % (html.escape(session), "".join(pieces)))
    return "\n".join(rows)


def polyline(points: list[tuple[float, float]], width: int, height: int, color: str) -> str:
    if len(points) < 2:
        return ""
    t0 = points[0][0]
    t1 = points[-1][0]
    span = max(1e-6, t1 - t0)
    step = max(1, len(points) // 400)
    coords: list[str] = []
    for ts, value in points[::step]:
        x = width * (ts - t0) / span
        y = height - height * min(1.0, max(0.0, value))
        coords.append("%.1f,%.1f" % (x, y))
    return '<polyline fill="none" stroke="%s" stroke-width="1.5" points="%s"/>' % (color, " ".join(coords))


def memory_svg(samples: list[tuple[float, float]], pins: list[Pin]) -> str:
    width, height = 960, 160
    kv = polyline(samples, width, height, "#4472c4")
    pin_points = [(pin.t, pin.p_mem) for pin in pins if pin.t is not None]
    mem = polyline(pin_points, width, height, "#c45911")
    return (
        '<svg viewBox="0 0 %d %d" width="%d" height="%d">%s%s</svg>'
        % (width, height, width, height, kv, mem)
    )


def instance_table(
    instances: list[dict[str, object]],
    turns: dict[str, list[Turn]],
    samples: list[tuple[float, float]],
    pins: list[Pin],
) -> str:
    pins_by_session: dict[str, list[Pin]] = {}
    for pin in pins:
        pins_by_session.setdefault(pin.session, []).append(pin)
    body: list[str] = []
    for row in instances:
        session = str(row.get("session", ""))
        session_turns = turns.get(session, [])
        gap_p95 = percentile(gaps_of(session_turns), 0.95)
        job = None
        if session_turns:
            job = session_turns[-1].t_end - session_turns[0].t_send
        peak = None
        if session_turns:
            peak = peak_kv(samples, session_turns[0].t_send, session_turns[-1].t_end)
        session_pins = pins_by_session.get(session, [])
        counts = {"hot": 0, "warm": 0, "cold": 0}
        ttls: list[float] = []
        mems: list[float] = []
        for pin in session_pins:
            if pin.tier in counts:
                counts[pin.tier] += 1
            ttls.append(pin.ttl)
            mems.append(pin.p_mem)
        passed = "pass" if row.get("passed") is True else "fail"
        body.append(
            "<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%d/%d/%d</td><td>%s</td><td>%s</td></tr>"
            % (
                html.escape(session),
                passed,
                fmt(as_float(row.get("accuracy")), 3),
                fmt(job, 1),
                fmt(gap_p95, 3),
                fmt(prefix_hit(session_turns), 3),
                fmt(peak, 3),
                counts["hot"],
                counts["warm"],
                counts["cold"],
                fmt(percentile(ttls, 0.5), 2),
                fmt(max(mems) if mems else None, 3),
            )
        )
    return "\n".join(body)


def share_row(label: str, shares: tuple[float, float, float, int]) -> str:
    total = shares[0] + shares[1] + shares[2]
    if total <= 0 or shares[3] == 0:
        return "<tr><td>%s</td><td colspan=\"4\">no spans</td></tr>" % html.escape(label)
    return "<tr><td>%s</td><td>%d</td><td>%.1f%%</td><td>%.1f%%</td><td>%.1f%%</td></tr>" % (
        html.escape(label),
        shares[3],
        100.0 * shares[0] / total,
        100.0 * shares[1] / total,
        100.0 * shares[2] / total,
    )


def section(title: str, run_dir: Path, spans_path: Path) -> str:
    instances = read_jsonl(run_dir / "instances.jsonl")
    turns = turns_of(read_jsonl(run_dir / "proxy_requests.jsonl"))
    order = [str(row.get("session", "")) for row in instances] or sorted(turns)
    pins = pins_of(run_dir / "serve.log")
    samples = kv_samples(run_dir / "server_metrics.jsonl")
    start, end = window_of(run_dir, turns)
    shares = otel_shares(spans_path, start, end)
    return """
    <h2>%s</h2>
    <p>%s</p>
    <table>
      <tr><th>session</th><th>check</th><th>acc</th><th>job s</th><th>p95 bubble s</th><th>prefix hit</th><th>peak kv</th><th>pins hot/warm/cold</th><th>ttl p50</th><th>p_mem max</th></tr>
      %s
    </table>
    <h3>bubble</h3>
    <table class="bubble">%s</table>
    <h3>memory</h3>
    <p>Blue is KV usage. Orange is p_mem at each pressure pin. Fixed-TTL runs have no p_mem line.</p>
    %s
    """ % (
        html.escape(title),
        html.escape(str(run_dir)),
        instance_table(instances, turns, samples, pins),
        bubble_rows(turns, pins, order),
        memory_svg(samples, pins),
    )


def page(ctrl: Path, treat: Path, spans_path: Path) -> str:
    ctrl_shares = otel_shares(spans_path, *window_of(ctrl, turns_of(read_jsonl(ctrl / "proxy_requests.jsonl"))))
    treat_shares = otel_shares(spans_path, *window_of(treat, turns_of(read_jsonl(treat / "proxy_requests.jsonl"))))
    return """<!doctype html>
<html><head><meta charset="utf-8"><title>LOCA bottleneck</title>
<style>
body { font: 14px/1.4 ui-sans-serif, sans-serif; margin: 24px; color: #1a1a1a; }
table { border-collapse: collapse; width: 100%%; margin: 8px 0 24px; }
th, td { border-bottom: 1px solid #ddd; text-align: left; padding: 4px 6px; vertical-align: top; }
.lane { white-space: nowrap; }
.lane i { display: inline-block; height: 14px; min-width: 1px; }
.llm { background: #4472c4; }
.gap { background: #f4b183; }
svg { background: #f7f7f7; width: 100%%; height: 160px; }
</style></head><body>
<h1>LOCA 32k/64k, fixed Continuum TTL vs pressure controller</h1>
<p>Both runs are fp8_per_token_head. The pin change is the only policy difference. A pass is checker accuracy above 0.</p>
<h2>queue / prefill / decode</h2>
<table>
<tr><th>run</th><th>spans</th><th>queue</th><th>prefill</th><th>decode</th></tr>
%s
%s
</table>
%s
%s
</body></html>
""" % (
        share_row("ctrl", ctrl_shares),
        share_row("treat", treat_shares),
        section("control, continuum TTL 2s", ctrl, spans_path),
        section("treatment, pressure TTL", treat, spans_path),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ctrl", type=Path, required=True)
    parser.add_argument("--treat", type=Path, required=True)
    parser.add_argument("--spans", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(page(args.ctrl, args.treat, args.spans))
    print(args.out)


if __name__ == "__main__":
    main()
