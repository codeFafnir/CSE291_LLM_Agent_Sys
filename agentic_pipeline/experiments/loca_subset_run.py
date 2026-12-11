"""Run the LOCA 32k/64k subset one instance at a time through the session proxy.

Each instance gets its own /s/<session>/v1 base URL so the proxy stamps X-Session-ID.
The control policy profiles the first 64k request only.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

MAX_TOKENS = 4096
MAX_CONTEXT_SIZE = 69632
PROXY_HOST = "127.0.0.1"


class InstanceSpec(object):
    def __init__(self, name: str, length: str, config: dict[str, object]) -> None:
        self.name = name
        self.length = length
        self.config = config

    @property
    def session(self) -> str:
        return "%s-%s" % (self.length, self.name)


def load_specs(path: Path) -> list[InstanceSpec]:
    payload = json.loads(path.read_text())
    specs: list[InstanceSpec] = []
    for row in payload["configurations"]:
        specs.append(InstanceSpec(str(row["name"]), str(row["loca_length"]), row))
    return specs


def write_one(spec: InstanceSpec, dest: Path) -> None:
    dest.write_text(json.dumps({"configurations": [spec.config]}, indent=2))


def post(url: str) -> None:
    request = urllib.request.Request(url, data=b"", method="POST")
    with urllib.request.urlopen(request, timeout=30) as response:
        response.read()


def reset_prefix_cache(upstream: str) -> None:
    request = urllib.request.Request(upstream + "/reset_prefix_cache", data=b"", method="POST")
    with urllib.request.urlopen(request, timeout=30) as response:
        body = json.loads(response.read().decode("utf-8"))
    if body.get("success") is not True:
        raise RuntimeError("reset_prefix_cache returned %r" % (body,))


def first_request_landed(log_path: Path, session: str) -> bool:
    if not log_path.exists():
        return False
    for line in log_path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("session_id") == session and row.get("t_end") is not None:
            return True
    return False


def stop_profile_after_first(upstream: str, log_path: Path, session: str, stop: threading.Event) -> None:
    while not stop.is_set():
        if first_request_landed(log_path, session):
            post(upstream + "/stop_profile")
            return
        stop.wait(2)


def accuracy_of(results_path: Path) -> float | None:
    if not results_path.exists():
        return None
    payload = json.loads(results_path.read_text())
    summary = payload.get("summary")
    if not isinstance(summary, dict):
        return None
    value = summary.get("avg_accuracy")
    if isinstance(value, (int, float)):
        return float(value)
    return None


def run_instance(
    spec: InstanceSpec,
    run_dir: Path,
    policy: str,
    proxy_port: int,
    upstream: str,
    profiled: list[str],
) -> dict[str, object]:
    session = spec.session
    task_dir = run_dir / "loca" / session
    task_dir.mkdir(parents=True, exist_ok=True)
    config_path = task_dir / "config.json"
    write_one(spec, config_path)
    env = os.environ.copy()
    env["LOCA_OPENAI_BASE_URL"] = "http://%s:%d/s/%s/v1" % (PROXY_HOST, proxy_port, session)
    env["LOCA_OPENAI_API_KEY"] = "dummy"
    stop = threading.Event()
    watcher: threading.Thread | None = None
    if policy == "ctrl" and spec.length == "64k" and not profiled:
        post(upstream + "/start_profile")
        profiled.append(session)
        watcher = threading.Thread(
            target=stop_profile_after_first,
            args=(upstream, run_dir / "proxy_requests.jsonl", session, stop),
        )
        watcher.start()
    started = time.time()
    log_path = task_dir / "loca.log"
    with log_path.open("w") as handle:
        completed = subprocess.run(
            [
                "loca",
                "run",
                "-c",
                str(config_path),
                "-m",
                "Qwen/Qwen3-14B-AWQ",
                "--max-workers",
                "1",
                "--max-retries",
                "2",
                "--timeout",
                "900",
                "--max-tokens",
                str(MAX_TOKENS),
                "--max-context-size",
                str(MAX_CONTEXT_SIZE),
                "-o",
                str(task_dir),
            ],
            cwd="/data/LOCA-bench",
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
    stop.set()
    if watcher is not None:
        watcher.join(timeout=30)
        if watcher.is_alive():
            post(upstream + "/stop_profile")
    accuracy = accuracy_of(task_dir / "results.json")
    return {
        "session": session,
        "name": spec.name,
        "length": spec.length,
        "exit_code": completed.returncode,
        "accuracy": accuracy,
        "passed": accuracy is not None and accuracy > 0.0,
        "elapsed_s": round(time.time() - started, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--policy", choices=("ctrl", "treat"), required=True)
    parser.add_argument("--proxy-port", type=int, required=True)
    parser.add_argument("--upstream", required=True)
    args = parser.parse_args()
    specs = load_specs(args.subset)
    out_path = args.run_dir / "instances.jsonl"
    profiled: list[str] = []
    with out_path.open("w") as handle:
        for spec in specs:
            reset_prefix_cache(args.upstream)
            row = run_instance(spec, args.run_dir, args.policy, args.proxy_port, args.upstream, profiled)
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
