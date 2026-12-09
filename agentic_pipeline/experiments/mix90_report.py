"""Report for the 90-session mix sweep."""

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import concurrency_report

concurrency_report.CORPUS = concurrency_report.ROOT / "mix90-corpus"
concurrency_report.PREFIX = "serve-mix90-ttl"
concurrency_report.DEST_NAME = "mix90.json"


def mark_offload(path: Path) -> None:
    report = json.loads(path.read_text())
    for cell in report["cells"]:
        continuum = cell["continuum"]
        store = continuum.get("store_bytes") or 0
        load = continuum.get("load_bytes") or 0
        if store or load:
            cell["comparison"] = "failed_continuum_offload"
    path.write_text(json.dumps(report, indent=2) + "\n")


def main() -> None:
    concurrency_report.write_mix90()
    path = concurrency_report.ROOT / "mix90.json"
    mark_offload(path)
    local = Path(__file__).resolve().parent / "mix90.json"
    shutil.copyfile(path, local)
    print(local)


if __name__ == "__main__":
    main()
