"""Per-cell long12 report with shortest, mid, and longest bands."""

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import concurrency_report

concurrency_report.CORPUS = concurrency_report.ROOT / "long12-corpus"
concurrency_report.PREFIX = "serve-long12-ttl"
concurrency_report.DEST_NAME = "long12.json"


def mark_offload(report: dict) -> None:
    for cell in report["cells"]:
        continuum = cell["continuum"]
        store = continuum.get("store_bytes") or 0
        load = continuum.get("load_bytes") or 0
        if store or load:
            cell["comparison"] = "failed_continuum_offload"


def main() -> None:
    report = concurrency_report.write_labeled(concurrency_report.LONG_BUCKETS)
    mark_offload(report)
    report["collated"] = concurrency_report.collate_piles(report, concurrency_report.LONG_BUCKETS)
    path = concurrency_report.ROOT / "long12.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    local = Path(__file__).resolve().parent / "long12.json"
    shutil.copyfile(path, local)
    print(path)
    print(local)


if __name__ == "__main__":
    main()
