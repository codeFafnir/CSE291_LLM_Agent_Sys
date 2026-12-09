"""Per-cell tool60 report plus the under/over collate."""

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import concurrency_report

concurrency_report.CORPUS = concurrency_report.ROOT / "tool60-corpus"
concurrency_report.PREFIX = "serve-tool60-ttl"
concurrency_report.DEST_NAME = "tool60.json"


def mark_offload(report: dict) -> None:
    for cell in report["cells"]:
        continuum = cell["continuum"]
        store = continuum.get("store_bytes") or 0
        load = continuum.get("load_bytes") or 0
        if store or load:
            cell["comparison"] = "failed_continuum_offload"


def main() -> None:
    report = concurrency_report.write_labeled(concurrency_report.TOOL_BUCKETS)
    mark_offload(report)
    report["collated"] = concurrency_report.collate_piles(report, concurrency_report.TOOL_BUCKETS)
    path = concurrency_report.ROOT / "tool60.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    local = Path(__file__).resolve().parent / "tool60.json"
    shutil.copyfile(path, local)
    print(path)
    print(local)


if __name__ == "__main__":
    main()
