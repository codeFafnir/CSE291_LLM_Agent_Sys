"""90 sessions: 30 under-TTL, 30 over-TTL, 20 shortest long prompts, 10 mid."""

import json
import random
import sys
from pathlib import Path

SWESMITH = Path("/data/CSE291_LLM_Agent_Sys/agentic_pipeline/swesmith")
sys.path.insert(0, str(SWESMITH))

from tool_gaps import CAP_S, _gap_in  # noqa: E402

ROOT = Path("/data/cse291-results")
DEST = ROOT / "mix90-corpus"
LOCA = ROOT / "serve-loca-ctrl-kvfp8_per_token_head" / "recorded"
LONG = ROOT / "long-prefill-corpus" / "recorded"
TOOL_COUNT = 30
TTLS = (2, 3, 4)


def turn_paths(session: Path) -> list[Path]:
    return sorted(session.glob("t*.json"), key=lambda path: int(path.stem[1:]))


def tool_sources() -> list[tuple[str, Path, Path]]:
    sessions = []
    for path in sorted(item for item in LOCA.iterdir() if item.is_dir()):
        turns = turn_paths(path)
        if len(turns) >= 2:
            sessions.append((path.name, turns))
    chosen: list[tuple[str, Path, Path]] = [(name, turns[0], turns[1]) for name, turns in sessions]
    ranked = sorted(sessions, key=lambda item: len(item[1]), reverse=True)
    for name, turns in ranked:
        start = 2
        while start + 1 < len(turns) and len(chosen) < TOOL_COUNT:
            chosen.append((f"{name}-t{start + 1}", turns[start], turns[start + 1]))
            start += 2
    if len(chosen) < TOOL_COUNT:
        raise SystemExit(f"need {TOOL_COUNT} two-turn sources, found {len(chosen)}")
    return chosen[:TOOL_COUNT]


def stamp(request: dict, session_id: str) -> dict:
    messages = request.get("messages")
    if not isinstance(messages, list):
        raise SystemExit(f"{session_id} has no messages")
    tag = f"\nReplay id: {session_id}."
    copied = [dict(message) if isinstance(message, dict) else message for message in messages]
    if copied and isinstance(copied[0], dict) and copied[0].get("role") == "system":
        copied[0] = {**copied[0], "content": f"{copied[0].get('content', '')}{tag}"}
    else:
        copied = [{"role": "system", "content": tag.strip()}, *copied]
    return {**request, "messages": copied}


def load_turn(path: Path) -> dict:
    body = json.loads(path.read_text())
    if body.get("status") != 200 or not isinstance(body.get("completion_tokens"), int):
        raise SystemExit(f"turn is not replayable: {path}")
    if not isinstance(body.get("request"), dict):
        raise SystemExit(f"turn request is not an object: {path}")
    return body


def proxy_row(session_id: str, turn: int, completion_tokens: int, request_bytes: int) -> dict:
    return {
        "session_id": session_id,
        "turn": turn,
        "request_id": f"{session_id}-t{turn:03d}",
        "path": "/v1/chat/completions",
        "t_send": float(turn),
        "t_first_byte": float(turn) + 0.5,
        "t_end": float(turn) + 1.0,
        "status": 200,
        "error": None,
        "max_tokens": completion_tokens,
        "request_bytes": request_bytes,
        "prompt_tokens": None,
        "completion_tokens": completion_tokens,
        "cached_tokens": None,
    }


def write_pair(session_id: str, first: Path, second: Path, logs: list[str]) -> None:
    session_dir = DEST / "recorded" / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    for turn, source in ((1, first), (2, second)):
        body = load_turn(source)
        request = stamp(body["request"], session_id)
        record = {
            "session_id": session_id,
            "turn": turn,
            "request": request,
            "completion_tokens": body["completion_tokens"],
            "status": 200,
        }
        (session_dir / f"t{turn:03d}.json").write_text(json.dumps(record))
        logs.append(json.dumps(proxy_row(session_id, turn, body["completion_tokens"], len(json.dumps(request)))))


def write_long(session_id: str, source_name: str, logs: list[str]) -> None:
    body = load_turn(LONG / source_name / "t001.json")
    request = body["request"]
    if not isinstance(request, dict):
        raise SystemExit(f"long request is not an object: {source_name}")
    session_dir = DEST / "recorded" / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "session_id": session_id,
        "turn": 1,
        "request": request,
        "completion_tokens": body["completion_tokens"],
        "status": 200,
    }
    (session_dir / "t001.json").write_text(json.dumps(record))
    logs.append(json.dumps(proxy_row(session_id, 1, body["completion_tokens"], len(json.dumps(request)))))


def long_ids() -> list[tuple[str, str, str]]:
    found: list[tuple[str, str, str]] = []
    for path in sorted(item for item in LONG.iterdir() if item.is_dir()):
        rank = path.name.split("-", 2)[1]
        if not rank.isdigit():
            continue
        number = int(rank)
        if 45 <= number <= 54:
            found.append((path.name, path.name, "mid"))
        elif 80 <= number <= 99:
            found.append((path.name, path.name, "shortest"))
    mids = [row for row in found if row[2] == "mid"]
    shorts = [row for row in found if row[2] == "shortest"]
    if len(mids) != 10 or len(shorts) != 20:
        raise SystemExit(f"expected 10 mid and 20 shortest, found {len(mids)} mid and {len(shorts)} shortest")
    return found


def main() -> None:
    if DEST.exists():
        for child in (DEST / "recorded").glob("*") if (DEST / "recorded").exists() else []:
            if child.is_dir():
                for path in child.glob("t*.json"):
                    path.unlink()
                child.rmdir()
    (DEST / "recorded").mkdir(parents=True, exist_ok=True)
    logs: list[str] = []
    rows: list[dict[str, object]] = []
    for index, (source, first, second) in enumerate(tool_sources()):
        under_id = f"under-{index:02d}-{source}"
        over_id = f"over-{index:02d}-{source}"
        write_pair(under_id, first, second, logs)
        write_pair(over_id, first, second, logs)
        rows.append({"session_id": under_id, "category": "under_ttl", "length_band": None})
        rows.append({"session_id": over_id, "category": "over_ttl", "length_band": None})
    for session_id, source_name, band in long_ids():
        write_long(session_id, source_name, logs)
        rows.append({"session_id": session_id, "category": "long_prompt", "length_band": band})
    if len(rows) != 90:
        raise SystemExit(f"expected 90 sessions, found {len(rows)}")
    ordered = sorted(rows, key=lambda row: str(row["session_id"]))
    under_ids = [str(row["session_id"]) for row in ordered if row["category"] == "under_ttl"]
    over_ids = [str(row["session_id"]) for row in ordered if row["category"] == "over_ttl"]
    if len(under_ids) != 30 or len(over_ids) != 30:
        raise SystemExit(f"tool split is {len(under_ids)} under and {len(over_ids)} over")
    gap_by_session: dict[str, dict[str, float]] = {str(row["session_id"]): {} for row in ordered}
    for ttl in TTLS:
        rng = random.Random(ttl)
        under_gaps = [_gap_in(rng, 0.0, float(ttl)) for _ in under_ids]
        over_gaps = [_gap_in(rng, float(ttl), CAP_S) for _ in over_ids]
        assigned: dict[str, float] = {}
        for session_id, gap in zip(under_ids, under_gaps):
            assigned[session_id] = gap
        for session_id, gap in zip(over_ids, over_gaps):
            assigned[session_id] = gap
        for row in ordered:
            session_id = str(row["session_id"])
            if row["category"] == "long_prompt":
                assigned[session_id] = 0.0
            gap_by_session[session_id][str(ttl)] = assigned[session_id]
        gap_file = [assigned[str(row["session_id"])] for row in ordered]
        if sum(gap <= ttl and gap > 0 for gap in gap_file) != 30:
            raise SystemExit(f"ttl {ttl} under count is not 30")
        if sum(gap > ttl for gap in gap_file) != 30:
            raise SystemExit(f"ttl {ttl} over count is not 30")
        if sum(gap == 0.0 for gap in gap_file) != 30:
            raise SystemExit(f"ttl {ttl} zero count is not 30")
        (DEST / f"gaps-ttl{ttl}.json").write_text(json.dumps(gap_file))
        print(f"gaps-ttl{ttl} n={len(gap_file)} under=30 over=30 zero=30")
    for row in ordered:
        row["gap_by_ttl"] = gap_by_session[str(row["session_id"])]
    (DEST / "categories.json").write_text(json.dumps({"sessions": ordered}, indent=2) + "\n")
    (DEST / "proxy_requests.jsonl").write_text("\n".join(logs) + "\n")
    print(f"wrote {len(ordered)} sessions to {DEST}")


if __name__ == "__main__":
    main()
