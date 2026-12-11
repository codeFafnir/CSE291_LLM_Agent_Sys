"""Report for the 100-turn long-prefill sweep."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import json

import concurrency_report

concurrency_report.CORPUS = concurrency_report.ROOT / "long-prefill-corpus"
concurrency_report.PREFIX = "serve-long-ttl"
concurrency_report.DEST_NAME = "long-prefill-100.json"


if __name__ == "__main__":
    concurrency_report.main()
    path = concurrency_report.ROOT / "long-prefill-100.json"
    report = json.loads(path.read_text())
    for cell in report["cells"]:
        continuum = cell["continuum"]
        store = continuum.get("store_bytes") or 0
        load = continuum.get("load_bytes") or 0
        if store or load:
            cell["comparison"] = "failed_continuum_offload"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(path)
