"""Replay the two multi-turn sessions from last night's TTL sweep.

Canvas has 9 turns, course has 41. Every turn is kept. The gap files are
the ones that sweep already used: 48 boundaries, 24 under and 24 over.
"""

import json
import sys
from pathlib import Path

ROOT = Path("/data/cse291-results")
DEST = ROOT / "tool60-corpus"
SOURCE = ROOT / "adaptive-smoke-corpus"
TTLS = (2, 3, 4)


def turn_paths(session: Path) -> list[Path]:
    return sorted(session.glob("t*.json"), key=lambda path: int(path.stem[1:]))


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
    recorded = SOURCE / "recorded"
    sessions = sorted(path for path in recorded.iterdir() if path.is_dir() and len(turn_paths(path)) >= 3)
    if [path.name for path in sessions] != [
        "64k-CanvasArrangeExamS2LEnv",
        "64k-CourseAssistantS2LEnv",
    ]:
        raise SystemExit(f"last night's sessions changed: {[path.name for path in sessions]}")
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
    widths: list[int] = []
    turn_total = 0
    for session in sessions:
        turns = turn_paths(session)
        dest = record_dir / session.name
        dest.mkdir(parents=True, exist_ok=True)
        for path in turns:
            body = json.loads(path.read_text())
            if body.get("status") != 200 or not isinstance(body.get("completion_tokens"), int):
                raise SystemExit(f"turn is not replayable: {path}")
            record = {
                "session_id": session.name,
                "turn": body["turn"],
                "request": body["request"],
                "completion_tokens": body["completion_tokens"],
                "status": 200,
            }
            (dest / path.name).write_text(json.dumps(record))
            logs.append(json.dumps(proxy_row(session.name, int(body["turn"]), body["completion_tokens"])))
        widths.append(len(turns) - 1)
        turn_total += len(turns)
        rows.append({"session_id": session.name, "turns": len(turns)})
    cursor = 0
    for ttl in TTLS:
        gaps = json.loads((SOURCE / f"gaps-ttl{ttl}.json").read_text())
        if len(gaps) != sum(widths):
            raise SystemExit(f"gaps-ttl{ttl} has {len(gaps)} boundaries, sessions have {sum(widths)}")
        under = sum(0 < gap <= ttl for gap in gaps)
        over = sum(gap > ttl for gap in gaps)
        (DEST / f"gaps-ttl{ttl}.json").write_text(json.dumps(gaps))
        print(f"gaps-ttl{ttl} boundaries={len(gaps)} under={under} over={over}")
        offset = 0
        for row, width in zip(rows, widths):
            gap_by_ttl = row.setdefault("gap_by_ttl", {})
            if not isinstance(gap_by_ttl, dict):
                raise SystemExit("gap_by_ttl was replaced")
            gap_by_ttl[str(ttl)] = gaps[offset : offset + width]
            offset += width
        cursor += 1
    (DEST / "categories.json").write_text(json.dumps({"sessions": rows}, indent=2) + "\n")
    (DEST / "proxy_requests.jsonl").write_text("\n".join(logs) + "\n")
    (DEST / "turn_count.txt").write_text(f"{turn_total}\n")
    (DEST / "session_count.txt").write_text(f"{len(rows)}\n")
    print(f"wrote {len(rows)} sessions, turns={turn_total}, boundaries={sum(widths)}")


if __name__ == "__main__":
    main()
