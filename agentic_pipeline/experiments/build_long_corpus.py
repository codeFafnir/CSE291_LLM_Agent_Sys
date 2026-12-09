"""Pick the 100 longest recorded turns and write a one-turn corpus."""

import json
import sys
from pathlib import Path

SWESMITH = Path("/data/CSE291_LLM_Agent_Sys/agentic_pipeline/swesmith")
sys.path.insert(0, str(SWESMITH))

from tool_gaps import CAP_S, sample_tool_gaps_for_ttl  # noqa: E402

ROOT = Path("/data/cse291-results")
DEST = ROOT / "long-prefill-corpus"
KEEP = 100
CANVAS = (
    "You are the Canvas exam-arrangement agent. Read the course roster, room list, "
    "and exam rules in the user message. Call the tools you are given to place each exam, "
    "resolve conflicts, and write the final schedule. Do not stop until every exam has a room "
    "and a time that satisfies the rules."
)
COURSE = (
    "You are the course assistant. Read the student's question and the course materials "
    "in the user message. Call the tools you are given to look up facts, then answer from those facts. "
    "Do not stop until the question is answered."
)


def environment_of(session_id: str) -> str:
    lowered = session_id.lower()
    if "canvas" in lowered:
        return "canvas"
    if "course" in lowered:
        return "course"
    head = session_id.split("-", 1)[0]
    return head if head else "task"


def system_text(environment: str) -> str:
    if environment == "canvas":
        return CANVAS
    if environment == "course":
        return COURSE
    return (
        f"You are the {environment} agent. Read the task in the user message. "
        "Call the tools you are given and finish the task you were given."
    )


def content_length(messages: object) -> int:
    if not isinstance(messages, list):
        return 0
    total = 0
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str):
            total += len(content)
        elif content is not None:
            total += len(json.dumps(content))
    return total


def with_system(request: dict, environment: str) -> dict:
    messages = request.get("messages")
    if not isinstance(messages, list):
        return request
    if any(isinstance(message, dict) and message.get("role") == "system" for message in messages):
        return request
    system = {"role": "system", "content": system_text(environment)}
    return {**request, "messages": [system, *messages]}


def recorded_root() -> Path:
    loca = ROOT / "serve-loca-ctrl-kvfp8_per_token_head" / "recorded"
    smoke = ROOT / "adaptive-smoke-corpus" / "recorded"
    if loca.is_dir() and any(loca.glob("*/*/t*.json")) or any(loca.glob("*/t*.json")):
        return loca
    return smoke


def turns_of(root: Path) -> list[tuple[int, str, dict]]:
    found: list[tuple[int, str, dict]] = []
    for path in root.glob("*/t*.json"):
        body = json.loads(path.read_text())
        request = body.get("request")
        if not isinstance(request, dict):
            continue
        if body.get("status") != 200 or not isinstance(body.get("completion_tokens"), int):
            continue
        length = content_length(request.get("messages"))
        if length <= 0:
            continue
        found.append((length, path.parent.name, body))
    return found


def main() -> None:
    ranked = sorted(turns_of(recorded_root()), key=lambda item: item[0], reverse=True)[:KEEP]
    if len(ranked) < 2:
        raise SystemExit(f"need at least 2 recorded turns, found {len(ranked)}")
    record_dir = DEST / "recorded"
    if record_dir.exists():
        for child in record_dir.iterdir():
            if child.is_dir():
                for path in child.glob("t*.json"):
                    path.unlink()
    record_dir.mkdir(parents=True, exist_ok=True)
    logs: list[str] = []
    for rank, (length, source_id, body) in enumerate(ranked):
        environment = environment_of(source_id)
        session_id = f"long-{rank:03d}-{environment}"
        request = with_system(body["request"], environment)
        record = {
            "session_id": session_id,
            "turn": 1,
            "request": request,
            "completion_tokens": body["completion_tokens"],
            "status": 200,
        }
        session_dir = record_dir / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        (session_dir / "t001.json").write_text(json.dumps(record))
        logs.append(json.dumps({
            "session_id": session_id,
            "turn": 1,
            "request_id": f"{session_id}-t001",
            "path": "/v1/chat/completions",
            "t_send": float(rank),
            "t_first_byte": float(rank) + 0.5,
            "t_end": float(rank) + 1.0,
            "status": 200,
            "error": None,
            "max_tokens": body["completion_tokens"],
            "request_bytes": length,
            "prompt_tokens": None,
            "completion_tokens": body["completion_tokens"],
            "cached_tokens": None,
        }))
    (DEST / "proxy_requests.jsonl").write_text("\n".join(logs) + "\n")
    count = len(ranked)
    for ttl in (2, 3, 4):
        gaps = sample_tool_gaps_for_ttl(count, ttl, float(ttl), CAP_S)
        (DEST / f"gaps-ttl{ttl}.json").write_text(json.dumps(gaps))
        over = sum(gap > ttl for gap in gaps)
        print(f"gaps-ttl{ttl} n={len(gaps)} over={over}")
    print(f"kept {count} longest from {recorded_root()}")


if __name__ == "__main__":
    main()
