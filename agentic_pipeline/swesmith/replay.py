"""Replay recorded SWE-agent sessions against a session proxy with Poisson arrivals and an in-flight cap.

The corpus is a live run dir: sessions are <corpus>/recorded/<session>/tNNN.json (RecordedTurn; <corpus>/<session>/ when
there is no recorded/ dir) and timing is <corpus>/proxy_requests.jsonl (RequestLog). Each replayed request keeps the recorded messages, forces the recorded
completion length (max_tokens + ignore_eos, max_completion_tokens dropped) and waits the recorded tool gap (scaled by --gap-scale, or the frozen --gap-file list) before the next turn.
A failed request ends only its own session; when --health-url stops answering 200 after an oom or engine_dead failure, nothing new is sent and the exit code is 5.
sessions_status.jsonl (next to --out) holds one row per session that completed or failed; --skip-sessions resumes a run without them.
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Literal

from aiohttp import ClientError, ClientSession, ClientTimeout
from pydantic import BaseModel, ConfigDict, JsonValue

from poisson import arrivals
from session_proxy import RecordedTurn, RequestLog
from tool_gaps import read_tool_gaps

OK_STATUS = 200
RECORDED_DIR = "recorded"
REQUEST_TIMEOUT_S = 960
HEALTH_TIMEOUT_S = 5
SERVER_ERROR_STATUS = 500
CONN_ERROR_STATUS = 0
OOM_MARKER = "CUDA out of memory"
ENGINE_DEAD_MARKER = "EngineCore encountered an issue"
ENGINE_DEAD_EXIT = 5
STATUS_FILE = "sessions_status.jsonl"

FailureCause = Literal["oom", "engine_dead", "http_5xx", "conn_error"]
ENGINE_CAUSES: tuple[FailureCause, ...] = ("oom", "engine_dead")


class ReplayTurn(BaseModel):
    model_config = ConfigDict(frozen=True)
    session_id: str
    turn: int
    request: dict[str, JsonValue]
    completion_tokens: int
    t_send: float
    t_end: float


class PlannedRequest(BaseModel):
    model_config = ConfigDict(frozen=True)
    turn: int
    body: dict[str, JsonValue]
    gap_s: float


class PlannedSession(BaseModel):
    model_config = ConfigDict(frozen=True)
    session_id: str
    start_offset_s: float
    requests: list[PlannedRequest]


class ReplayPlan(BaseModel):
    model_config = ConfigDict(frozen=True)
    concurrency: int
    sessions: list[PlannedSession]


class ReplayResult(BaseModel):
    model_config = ConfigDict(frozen=True)
    session_id: str
    turn: int
    status: int
    completion_tokens: int | None
    cause: FailureCause | None


class SessionStatus(BaseModel):
    model_config = ConfigDict(frozen=True)
    session_id: str
    status: Literal["completed", "failed"]
    cause: FailureCause | None
    turn: int
    ts: float


class SessionOutcome(BaseModel):
    model_config = ConfigDict(frozen=True)
    results: list[ReplayResult]
    status: SessionStatus | None


class ReplayOutcome(BaseModel):
    model_config = ConfigDict(frozen=True)
    results: list[ReplayResult]
    statuses: list[SessionStatus]
    engine_dead: bool


class ReplayArgs(BaseModel):
    model_config = ConfigDict(frozen=True)
    corpus: Path
    proxy_base: str
    rate: float
    count: int
    seed: int
    concurrency: int
    gap_scale: float
    gap_file: Path | None
    out: Path
    health_url: str
    skip_sessions: Path | None
    response_dir: Path | None
    contender_tokens: int | None


def read_request_logs(path: Path) -> dict[tuple[str, int], RequestLog]:
    logs = [RequestLog.model_validate_json(line) for line in path.read_text().splitlines() if line.strip()]
    return {(log.session_id, log.turn): log for log in logs}


def replay_turn_of(record: RecordedTurn, completion_tokens: int, logs: dict[tuple[str, int], RequestLog]) -> ReplayTurn:
    log = logs.get((record.session_id, record.turn))
    if log is None:
        raise ValueError(f"no proxy_requests.jsonl row for session={record.session_id} turn={record.turn}")
    if not isinstance(record.request, dict):
        raise ValueError(f"recorded request is not a JSON object: session={record.session_id} turn={record.turn}")
    return ReplayTurn(
        session_id=record.session_id,
        turn=record.turn,
        request=record.request,
        completion_tokens=completion_tokens,
        t_send=log.t_send,
        t_end=log.t_end,
    )


def load_session(session_dir: Path, logs: dict[tuple[str, int], RequestLog]) -> list[ReplayTurn]:
    records = [RecordedTurn.model_validate_json(p.read_text()) for p in session_dir.glob("t*.json")]
    turns = [
        replay_turn_of(r, r.completion_tokens, logs)
        for r in sorted(records, key=lambda r: r.turn)
        if r.status == OK_STATUS and r.completion_tokens is not None
    ]
    if not turns:
        raise ValueError(f"session has no replayable turns (status 200 with completion_tokens): {session_dir}")
    return turns


def load_sessions(corpus: Path) -> list[list[ReplayTurn]]:
    logs = read_request_logs(corpus / "proxy_requests.jsonl")
    record_root = corpus / RECORDED_DIR if (corpus / RECORDED_DIR).is_dir() else corpus
    session_dirs = sorted(d for d in record_root.iterdir() if d.is_dir() and any(d.glob("t*.json")))
    return [load_session(d, logs) for d in session_dirs]


def read_skip_sessions(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"skip-sessions file not found: {path}")
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def drop_skipped(sessions: list[list[ReplayTurn]], skip_ids: list[str]) -> list[list[ReplayTurn]]:
    skipped = set(skip_ids)
    unknown = skipped - {s[0].session_id for s in sessions}
    if unknown:
        raise ValueError(f"skip-sessions ids not in the corpus: {sorted(unknown)}")
    return [s for s in sessions if s[0].session_id not in skipped]


def tool_gap_s(this_t_end: float, next_t_send: float) -> float:
    return max(0.0, next_t_send - this_t_end)


def planned_request_of(turn: ReplayTurn, gap_s: float) -> PlannedRequest:
    kept = {k: v for k, v in turn.request.items() if k != "max_completion_tokens"}
    body = {
        **kept,
        "max_tokens": turn.completion_tokens,
        "ignore_eos": True,
        "temperature": 0,
        "logprobs": True,
        "top_logprobs": 1,
        "return_tokens_as_token_ids": True,
    }
    return PlannedRequest(turn=turn.turn, body=body, gap_s=gap_s)


def planned_session_of(
    turns: list[ReplayTurn], start_offset_s: float, gap_scale: float, boundary_gaps: list[float] | None
) -> PlannedSession:
    if boundary_gaps is None:
        gaps = [tool_gap_s(a.t_end, b.t_send) * gap_scale for a, b in zip(turns, turns[1:])] + [0.0]
    else:
        gaps = boundary_gaps + [0.0]
    return PlannedSession(
        session_id=turns[0].session_id,
        start_offset_s=start_offset_s,
        requests=[planned_request_of(t, g) for t, g in zip(turns, gaps)],
    )


def plan_replay(
    sessions: list[list[ReplayTurn]],
    rate: float,
    count: int,
    seed: int,
    concurrency: int,
    gap_scale: float,
    gaps: list[float] | None = None,
) -> ReplayPlan:
    if gap_scale < 0:
        raise ValueError(f"gap_scale must be >= 0, got gap_scale={gap_scale}")
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got concurrency={concurrency}")
    if count > len(sessions):
        raise ValueError(f"count={count} exceeds the corpus size of {len(sessions)} sessions")
    chosen = sorted(sessions, key=lambda s: s[0].session_id)[:count]
    offsets = arrivals(rate, count, seed)
    if gaps is not None and len(gaps) == count and all(len(turns) <= 2 for turns in chosen):
        planned = [
            planned_session_of(turns, offset, gap_scale, [gap])
            for turns, offset, gap in zip(chosen, offsets, gaps)
        ]
        return ReplayPlan(concurrency=concurrency, sessions=planned)
    cursor = 0
    planned: list[PlannedSession] = []
    for turns, offset in zip(chosen, offsets):
        piece: list[float] | None = None
        if gaps is not None:
            width = max(0, len(turns) - 1)
            piece = gaps[cursor : cursor + width]
            if len(piece) != width:
                raise ValueError(
                    f"gap list has {len(gaps)} entries, needed {cursor + width} for the selected sessions"
                )
            cursor += width
        planned.append(planned_session_of(turns, offset, gap_scale, piece))
    if gaps is not None and cursor != len(gaps):
        raise ValueError(f"gap list has {len(gaps)} entries, plan used {cursor}")
    return ReplayPlan(concurrency=concurrency, sessions=planned)


def completion_tokens_of(status: int, payload: bytes) -> int | None:
    if status != OK_STATUS:
        return None
    body = json.loads(payload)
    usage = body.get("usage") if isinstance(body, dict) else None
    value = usage.get("completion_tokens") if isinstance(usage, dict) else None
    return value if isinstance(value, int) else None


def classify_failure(status: int, body: str) -> FailureCause:
    if OOM_MARKER in body:
        return "oom"
    if status >= SERVER_ERROR_STATUS and ENGINE_DEAD_MARKER in body:
        return "engine_dead"
    if status >= SERVER_ERROR_STATUS:
        return "http_5xx"
    if status == CONN_ERROR_STATUS:
        return "conn_error"
    raise ValueError(f"not a failure: status={status} body={body[:200]!r}")


async def post_turn(
    client: ClientSession,
    proxy_base: str,
    session_id: str,
    request: PlannedRequest,
    response_dir: Path | None,
) -> ReplayResult:
    url = f"{proxy_base.rstrip('/')}/s/{session_id}/v1/chat/completions"
    try:
        async with client.post(url, json=request.body) as response:
            payload = await response.read()
            status = response.status
    except (ClientError, asyncio.TimeoutError) as error:
        payload, status = f"{type(error).__name__}: {error}".encode(), CONN_ERROR_STATUS
    if response_dir is not None and status == OK_STATUS:
        (response_dir / f"{session_id}-t{request.turn:03d}.json").write_bytes(payload)
    failed = status == CONN_ERROR_STATUS or status >= SERVER_ERROR_STATUS
    return ReplayResult(
        session_id=session_id,
        turn=request.turn,
        status=status,
        completion_tokens=completion_tokens_of(status, payload),
        cause=classify_failure(status, payload.decode(errors="replace")) if failed else None,
    )


async def engine_alive(client: ClientSession, health_url: str) -> bool:
    try:
        async with client.get(health_url, timeout=ClientTimeout(total=HEALTH_TIMEOUT_S)) as response:
            return response.status == OK_STATUS
    except (ClientError, asyncio.TimeoutError):
        return False


async def post_contender(
    client: ClientSession, proxy_base: str, session_id: str, turn: int, model: str, tokens: int
) -> None:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "a " * tokens}],
        "max_tokens": 1,
        "temperature": 0,
    }
    url = f"{proxy_base.rstrip('/')}/s/contender-{session_id}-t{turn:03d}/v1/chat/completions"
    try:
        async with client.post(url, json=body) as response:
            await response.read()
    except (ClientError, asyncio.TimeoutError):
        return


async def replay_session(
    client: ClientSession,
    proxy_base: str,
    health_url: str,
    session: PlannedSession,
    dead: asyncio.Event,
    response_dir: Path | None,
    contender_tokens: int | None,
    background: list[asyncio.Task[None]],
) -> SessionOutcome:
    results: list[ReplayResult] = []
    for request in session.requests:
        if dead.is_set():
            return SessionOutcome(results=results, status=None)
        result = await post_turn(client, proxy_base, session.session_id, request, response_dir)
        results.append(result)
        if result.cause is not None:
            if result.cause in ENGINE_CAUSES and not await engine_alive(client, health_url):
                dead.set()
            failed = SessionStatus(
                session_id=session.session_id, status="failed", cause=result.cause, turn=result.turn, ts=time.time()
            )
            return SessionOutcome(results=results, status=failed)
        if contender_tokens is not None and request.gap_s > 2.0:
            model = request.body.get("model")
            background.append(
                asyncio.create_task(
                    post_contender(
                        client,
                        proxy_base,
                        session.session_id,
                        request.turn,
                        model if isinstance(model, str) else "m",
                        contender_tokens,
                    )
                )
            )
        await asyncio.sleep(request.gap_s)
    done = SessionStatus(
        session_id=session.session_id, status="completed", cause=None, turn=session.requests[-1].turn, ts=time.time()
    )
    return SessionOutcome(results=results, status=done)


async def run_replay(
    plan: ReplayPlan,
    proxy_base: str,
    health_url: str,
    client: ClientSession,
    response_dir: Path | None = None,
    contender_tokens: int | None = None,
) -> ReplayOutcome:
    slots = asyncio.Semaphore(plan.concurrency)
    dead = asyncio.Event()
    background: list[asyncio.Task[None]] = []
    t0 = time.monotonic()

    async def run_admitted(session: PlannedSession) -> SessionOutcome:
        try:
            return await replay_session(
                client, proxy_base, health_url, session, dead, response_dir, contender_tokens, background
            )
        finally:
            slots.release()

    tasks: list[asyncio.Task[SessionOutcome]] = []
    for session in plan.sessions:
        if dead.is_set():
            break
        await asyncio.sleep(max(0.0, t0 + session.start_offset_s - time.monotonic()))
        await slots.acquire()
        if dead.is_set():
            slots.release()
            break
        tasks.append(asyncio.create_task(run_admitted(session)))
    outcomes = await asyncio.gather(*tasks)
    if background:
        await asyncio.gather(*background, return_exceptions=True)
    return ReplayOutcome(
        results=[r for o in outcomes for r in o.results],
        statuses=[o.status for o in outcomes if o.status is not None],
        engine_dead=dead.is_set(),
    )


async def run_cli(args: ReplayArgs) -> ReplayOutcome:
    skip_ids = read_skip_sessions(args.skip_sessions) if args.skip_sessions is not None else []
    sessions = drop_skipped(load_sessions(args.corpus), skip_ids)
    gaps = read_tool_gaps(args.gap_file) if args.gap_file is not None else None
    if args.response_dir is not None:
        args.response_dir.mkdir(parents=True, exist_ok=True)
    plan = plan_replay(sessions, args.rate, args.count, args.seed, args.concurrency, args.gap_scale, gaps)
    async with ClientSession(timeout=ClientTimeout(total=REQUEST_TIMEOUT_S)) as client:
        return await run_replay(
            plan, args.proxy_base, args.health_url, client, args.response_dir, args.contender_tokens
        )


def parse_args() -> ReplayArgs:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--proxy-base", required=True, help="e.g. http://127.0.0.1:8100")
    parser.add_argument("--rate", type=float, required=True, help="sessions per second")
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--gap-scale", type=float, required=True, help="multiplier on recorded tool gaps; 1 = unchanged")
    parser.add_argument("--gap-file", type=Path, help="frozen JSON list of tool gaps; overrides --gap-scale")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--health-url", required=True, help="engine health endpoint; anything but 200 means the engine is dead")
    parser.add_argument("--skip-sessions", type=Path, help="file with one session_id per line to leave out; omit on the first attempt")
    parser.add_argument("--response-dir", type=Path, help="write each 200 response body here for quality comparison")
    parser.add_argument(
        "--contender-tokens",
        type=int,
        help="during a gap over 2s, prefill this many tokens on another session so freed blocks are reused",
    )
    return ReplayArgs.model_validate(vars(parser.parse_args()))


def main() -> None:
    args = parse_args()
    outcome = asyncio.run(run_cli(args))
    args.out.write_text("".join(r.model_dump_json() + "\n" for r in outcome.results))
    args.out.with_name(STATUS_FILE).write_text("".join(s.model_dump_json() + "\n" for s in outcome.statuses))
    if outcome.engine_dead:
        sys.exit(ENGINE_DEAD_EXIT)


if __name__ == "__main__":
    main()
