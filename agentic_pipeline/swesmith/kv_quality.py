"""FP8 KV-cache quality probe: greedy generations on recorded late-turn prompts, compared across KV dtypes.

`generate` queries the running vLLM (one KV dtype) with one late recorded turn per session and writes the generated
token ids, top-1 logprobs and EAGLE3 acceptance counters. `compare` reads two such files and writes per-session
exact-prefix length, token agreement and mean abs top-1 logprob delta, plus the means and both acceptance rates.
"""

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

from aiohttp import ClientError, ClientSession, ClientTimeout
from pydantic import BaseModel, ConfigDict

from session_proxy import RecordedTurn

OK_STATUS = 200
SERVER_ERROR_STATUS = 500
RECORDED_DIR = "recorded"
MAX_TOKENS = 256
REQUEST_TIMEOUT_S = 900
ACCEPTED_METRIC = "vllm:spec_decode_num_accepted_tokens_total"
DRAFT_METRIC = "vllm:spec_decode_num_draft_tokens_total"
TOKEN_ID_PREFIX = "token_id:"


class TopLogprob(BaseModel):
    token: str
    logprob: float


class ChoiceLogprobs(BaseModel):
    content: list[TopLogprob]


class Choice(BaseModel):
    logprobs: ChoiceLogprobs


class ChatResponse(BaseModel):
    choices: list[Choice]


class Generation(BaseModel):
    model_config = ConfigDict(frozen=True)
    session_id: str
    turn: int
    tokens: list[int]
    logprobs: list[float]


class DtypeRun(BaseModel):
    model_config = ConfigDict(frozen=True)
    dtype: str
    generations: list[Generation]
    accepted_tokens: float
    draft_tokens: float
    failure: str | None


class SessionComparison(BaseModel):
    model_config = ConfigDict(frozen=True)
    session_id: str
    turn: int
    prefix_len: int
    agreement: float
    logprob_delta: float


class QualityReport(BaseModel):
    model_config = ConfigDict(frozen=True)
    baseline_dtype: str
    candidate_dtype: str
    n_sessions: int
    baseline_failure: str | None
    candidate_failure: str | None
    sessions: list[SessionComparison]
    mean_prefix_len: float
    mean_agreement: float
    mean_abs_logprob_delta: float
    baseline_acceptance: float | None
    candidate_acceptance: float | None


class GenerateArgs(BaseModel):
    model_config = ConfigDict(frozen=True)
    corpus: Path
    count: int
    base_url: str
    model: str
    dtype: str
    out: Path


class CompareArgs(BaseModel):
    model_config = ConfigDict(frozen=True)
    baseline: Path
    candidate: Path
    out: Path


def late_turn(turns: list[RecordedTurn]) -> RecordedTurn:
    ok = [t for t in turns if t.status == OK_STATUS]
    if not ok:
        raise ValueError(f"no status-{OK_STATUS} turn among {len(turns)} turns")
    return max(ok, key=lambda t: t.turn)


def exact_prefix_len(left: list[int], right: list[int]) -> int:
    count = 0
    for a, b in zip(left, right):
        if a != b:
            break
        count += 1
    return count


def token_agreement(left: list[int], right: list[int]) -> float:
    longest = max(len(left), len(right))
    if longest == 0:
        return 1.0
    return sum(a == b for a, b in zip(left, right)) / longest


def mean_abs_logprob_delta(left: list[float], right: list[float]) -> float:
    if not left or not right:
        raise ValueError(f"empty logprobs: left={len(left)} right={len(right)}")
    diffs = [abs(a - b) for a, b in zip(left, right)]
    return sum(diffs) / len(diffs)


def mean(values: list[float]) -> float:
    if not values:
        raise ValueError("mean of no values")
    return sum(values) / len(values)


def acceptance_rate(accepted: float, drafted: float) -> float | None:
    return accepted / drafted if drafted > 0 else None


def token_id_of(token: str) -> int:
    if not token.startswith(TOKEN_ID_PREFIX):
        raise ValueError(f"token is not a token id (return_tokens_as_token_ids off?): {token!r}")
    return int(token[len(TOKEN_ID_PREFIX):])


def counter_of(metrics: str, name: str) -> float:
    pattern = re.compile(rf"^{re.escape(name)}(?:\{{[^}}]*\}})?\s+(\S+)$", re.MULTILINE)
    values = [float(v) for v in pattern.findall(metrics)]
    if not values:
        raise ValueError(f"metric not found: {name}")
    return sum(values)


def chat_body_of(record: RecordedTurn, model: str) -> dict[str, object]:
    if not isinstance(record.request, dict):
        raise ValueError(f"recorded request is not a JSON object: session={record.session_id} turn={record.turn}")
    kept = {k: v for k, v in record.request.items() if k not in ("max_completion_tokens", "max_tokens", "stream")}
    return {
        **kept,
        "model": model,
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        "logprobs": True,
        "top_logprobs": 1,
        "return_tokens_as_token_ids": True,
    }


def generation_of(record: RecordedTurn, payload: bytes) -> Generation:
    content = ChatResponse.model_validate_json(payload).choices[0].logprobs.content
    return Generation(
        session_id=record.session_id,
        turn=record.turn,
        tokens=[token_id_of(c.token) for c in content],
        logprobs=[c.logprob for c in content],
    )


def compare_generations(
    baseline: Generation, candidate: Generation, baseline_dtype: str, candidate_dtype: str
) -> SessionComparison:
    for dtype, generation in ((baseline_dtype, baseline), (candidate_dtype, candidate)):
        if not generation.logprobs:
            raise ValueError(f"empty generation: session_id={generation.session_id} dtype={dtype}")
    return SessionComparison(
        session_id=baseline.session_id,
        turn=baseline.turn,
        prefix_len=exact_prefix_len(baseline.tokens, candidate.tokens),
        agreement=token_agreement(baseline.tokens, candidate.tokens),
        logprob_delta=mean_abs_logprob_delta(baseline.logprobs, candidate.logprobs),
    )


def build_report(baseline: DtypeRun, candidate: DtypeRun) -> QualityReport:
    by_session = {g.session_id: g for g in candidate.generations}
    base_ids = {g.session_id for g in baseline.generations}
    if base_ids != by_session.keys():
        raise ValueError(
            f"session sets differ: only in {baseline.dtype}={sorted(base_ids - by_session.keys())} "
            f"only in {candidate.dtype}={sorted(by_session.keys() - base_ids)} "
            f"failures: {baseline.dtype}={baseline.failure!r} {candidate.dtype}={candidate.failure!r}"
        )
    sessions = [
        compare_generations(g, by_session[g.session_id], baseline.dtype, candidate.dtype) for g in baseline.generations
    ]
    return QualityReport(
        baseline_dtype=baseline.dtype,
        candidate_dtype=candidate.dtype,
        n_sessions=len(sessions),
        baseline_failure=baseline.failure,
        candidate_failure=candidate.failure,
        sessions=sessions,
        mean_prefix_len=mean([float(s.prefix_len) for s in sessions]),
        mean_agreement=mean([s.agreement for s in sessions]),
        mean_abs_logprob_delta=mean([s.logprob_delta for s in sessions]),
        baseline_acceptance=acceptance_rate(baseline.accepted_tokens, baseline.draft_tokens),
        candidate_acceptance=acceptance_rate(candidate.accepted_tokens, candidate.draft_tokens),
    )


def load_late_turns(corpus: Path, count: int) -> list[RecordedTurn]:
    record_root = corpus / RECORDED_DIR if (corpus / RECORDED_DIR).is_dir() else corpus
    session_dirs = sorted(d for d in record_root.iterdir() if d.is_dir() and any(d.glob("t*.json")))
    if len(session_dirs) < count:
        raise ValueError(f"corpus has {len(session_dirs)} sessions, need count={count}: {corpus}")
    return [
        late_turn([RecordedTurn.model_validate_json(p.read_text()) for p in d.glob("t*.json")])
        for d in session_dirs[:count]
    ]


async def fetch_text(client: ClientSession, url: str) -> str:
    async with client.get(url) as response:
        if response.status != OK_STATUS:
            raise RuntimeError(f"GET {url} returned {response.status}")
        return await response.text()


async def run_generate(args: GenerateArgs) -> DtypeRun:
    records = load_late_turns(args.corpus, args.count)
    metrics_url = f"{args.base_url}/metrics"
    chat_url = f"{args.base_url}/v1/chat/completions"
    generations: list[Generation] = []
    failure: str | None = None
    async with ClientSession(timeout=ClientTimeout(total=REQUEST_TIMEOUT_S)) as client:
        before = await fetch_text(client, metrics_url)
        for record in records:
            try:
                async with client.post(chat_url, json=chat_body_of(record, args.model)) as response:
                    payload = await response.read()
                    status = response.status
            except (ClientError, asyncio.TimeoutError) as error:
                failure = f"session={record.session_id} turn={record.turn} {type(error).__name__}: {error}"
                break
            if status >= SERVER_ERROR_STATUS:
                failure = f"session={record.session_id} turn={record.turn} status={status} {payload.decode(errors='replace')[:500]}"
                break
            if status != OK_STATUS:
                raise RuntimeError(
                    f"session={record.session_id} turn={record.turn} status={status} {payload.decode(errors='replace')[:500]}"
                )
            generations.append(generation_of(record, payload))
        after = await fetch_text(client, metrics_url)
    return DtypeRun(
        dtype=args.dtype,
        generations=generations,
        accepted_tokens=counter_of(after, ACCEPTED_METRIC) - counter_of(before, ACCEPTED_METRIC),
        draft_tokens=counter_of(after, DRAFT_METRIC) - counter_of(before, DRAFT_METRIC),
        failure=failure,
    )


def parse_args() -> GenerateArgs | CompareArgs:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--corpus", type=Path, required=True)
    gen.add_argument("--count", type=int, required=True)
    gen.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:8000")
    gen.add_argument("--model", required=True)
    gen.add_argument("--dtype", required=True)
    gen.add_argument("--out", type=Path, required=True)
    cmp = sub.add_parser("compare")
    cmp.add_argument("--baseline", type=Path, required=True)
    cmp.add_argument("--candidate", type=Path, required=True)
    cmp.add_argument("--out", type=Path, required=True)
    raw = vars(parser.parse_args())
    command = raw.pop("command")
    return GenerateArgs.model_validate(raw) if command == "generate" else CompareArgs.model_validate(raw)


def main() -> None:
    args = parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(args, GenerateArgs):
        run = asyncio.run(run_generate(args))
        args.out.write_text(run.model_dump_json())
        if run.failure is not None:
            print(f"FAILED dtype={run.dtype} finished={len(run.generations)}: {run.failure}", file=sys.stderr)
            sys.exit(1)
        return
    baseline = DtypeRun.model_validate(json.loads(args.baseline.read_text()))
    candidate = DtypeRun.model_validate(json.loads(args.candidate.read_text()))
    args.out.write_text(build_report(baseline, candidate).model_dump_json(indent=2))


if __name__ == "__main__":
    main()
