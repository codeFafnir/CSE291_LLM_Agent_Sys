"""12 long sessions: 5 shortest, 4 mid, 3 longest. System prompt stays. Turn 2 repeats the prefix."""

import json
import random
import sys
from pathlib import Path

SWESMITH = Path("/data/CSE291_LLM_Agent_Sys/agentic_pipeline/swesmith")
sys.path.insert(0, str(SWESMITH))

from tool_gaps import CAP_S, _gap_in  # noqa: E402

ROOT = Path("/data/cse291-results")
DEST = ROOT / "long12-corpus"
LONG = ROOT / "long-prefill-corpus" / "recorded"
FOLLOW_TOKENS = 32
TTLS = (2, 3, 4)
PICKS = (
    (0, 2, "longest"),
    (46, 49, "mid"),
    (95, 99, "shortest"),
)


def load_turn(path: Path) -> dict:
    body = json.loads(path.read_text())
    if body.get("status") != 200 or not isinstance(body.get("completion_tokens"), int):
        raise SystemExit(f"turn is not replayable: {path}")
    if not isinstance(body.get("request"), dict):
        raise SystemExit(f"turn request is not an object: {path}")
    return body


def selected() -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for path in sorted(item for item in LONG.iterdir() if item.is_dir()):
        parts = path.name.split("-")
        if len(parts) < 2 or not parts[1].isdigit():
            continue
        number = int(parts[1])
        for start, end, band in PICKS:
            if start <= number <= end:
                found.append((path.name, band))
    counts = {band: sum(1 for _, item in found if item == band) for _, _, band in PICKS}
    if counts != {"longest": 3, "mid": 4, "shortest": 5}:
        raise SystemExit(f"expected 3/4/5 long bands, found {counts}")
    return found


def follow_request(request: dict) -> dict:
    messages = request.get("messages")
    if not isinstance(messages, list):
        raise SystemExit("long request has no messages")
    copied = [dict(message) if isinstance(message, dict) else message for message in messages]
    copied.append({"role": "assistant", "content": "Acknowledged."})
    copied.append({"role": "user", "content": "Continue."})
    return {**request, "messages": copied}


def proxy_row(session_id: str, turn: int, completion_tokens: int) -> dict:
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
        "request_bytes": completion_tokens,
        "prompt_tokens": None,
        "completion_tokens": completion_tokens,
        "cached_tokens": None,
    }


def main() -> None:
    record_dir = DEST / "recorded"
    if record_dir.exists():
        for child in record_dir.iterdir():
            if child.is_dir():
                for path in child.glob("t*.json"):
                    path.unlink()
                child.rmdir()
    record_dir.mkdir(parents=True, exist_ok=True)
    logs: list[str] = []
    rows: list[dict[str, object]] = []
    for source_name, band in selected():
        body = load_turn(LONG / source_name / "t001.json")
        session_dir = record_dir / source_name
        session_dir.mkdir(parents=True, exist_ok=True)
        first = {
            "session_id": source_name,
            "turn": 1,
            "request": body["request"],
            "completion_tokens": body["completion_tokens"],
            "status": 200,
        }
        second = {
            "session_id": source_name,
            "turn": 2,
            "request": follow_request(body["request"]),
            "completion_tokens": FOLLOW_TOKENS,
            "status": 200,
        }
        (session_dir / "t001.json").write_text(json.dumps(first))
        (session_dir / "t002.json").write_text(json.dumps(second))
        logs.append(json.dumps(proxy_row(source_name, 1, body["completion_tokens"])))
        logs.append(json.dumps(proxy_row(source_name, 2, FOLLOW_TOKENS)))
        rows.append({
            "session_id": source_name,
            "category": "long_prompt",
            "length_band": band,
        })
    ordered = sorted(rows, key=lambda row: str(row["session_id"]))
    ids = [str(row["session_id"]) for row in ordered]
    gap_by_session: dict[str, dict[str, float]] = {session_id: {} for session_id in ids}
    for ttl in TTLS:
        rng = random.Random(100 + ttl)
        shuffled = list(ids)
        rng.shuffle(shuffled)
        half = len(ids) // 2
        under_ids = shuffled[:half]
        over_ids = shuffled[half:]
        assigned = {session_id: _gap_in(rng, 0.0, float(ttl)) for session_id in under_ids}
        assigned.update({session_id: _gap_in(rng, float(ttl), CAP_S) for session_id in over_ids})
        for session_id in ids:
            gap_by_session[session_id][str(ttl)] = assigned[session_id]
        gap_file = [assigned[session_id] for session_id in ids]
        (DEST / f"gaps-ttl{ttl}.json").write_text(json.dumps(gap_file))
        print(f"gaps-ttl{ttl} n={len(gap_file)} under={sum(gap <= ttl for gap in gap_file)} over={sum(gap > ttl for gap in gap_file)}")
    for row in ordered:
        row["gap_by_ttl"] = gap_by_session[str(row["session_id"])]
    (DEST / "categories.json").write_text(json.dumps({"sessions": ordered}, indent=2) + "\n")
    (DEST / "proxy_requests.jsonl").write_text("\n".join(logs) + "\n")
    print(f"wrote {len(ordered)} long sessions")


if __name__ == "__main__":
    main()
