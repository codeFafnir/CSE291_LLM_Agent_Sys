"""Paper figures for the TTL 2 s Verified sweep."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPORT = HERE / "verified-ttl2.json"
METRICS = (("ttft_s", "TTFT"), ("prefill_s", "Prefill"), ("decode_s", "Decode"), ("e2e_s", "End to end"))
P95_METRICS = (("prefill_s", "Prefill"), ("decode_s", "Decode"), ("e2e_s", "End to end"))


def style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(HERE / f"{name}.pdf")
    fig.savefig(HERE / f"{name}.png", dpi=300)
    plt.close(fig)


def grouped(ax: plt.Axes, labels: list[str], continuum: list[float], adaptive: list[float], ylabel: str) -> None:
    import numpy as np
    x = np.arange(len(labels))
    ax.bar(x - 0.18, continuum, width=0.32, color="#1f3a5f", label="Continuum")
    ax.bar(x + 0.18, adaptive, width=0.18, color="#c46b2c", hatch="//", label="Adaptive")
    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False)


def value(summary: dict, metric: str, stat: str) -> float:
    number = (summary.get(metric) or {}).get(stat)
    return float(number) if isinstance(number, (int, float)) else 0.0


def main() -> None:
    style()
    report = json.loads(REPORT.read_text())
    collective = report["collective"]
    cells = [cell for cell in report["cells"] if cell["comparison"] == "ran"]
    labels = ["TTFT", "Prefill", "Decode", "End to end"]
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    grouped(
        ax,
        labels,
        [value(collective["continuum"], metric, "p50") for metric, _ in METRICS],
        [value(collective["adaptive"], metric, "p50") for metric, _ in METRICS],
        "Seconds, p50",
    )
    ax.set_xlabel("Latency")
    save(fig, "verified-ttl2-collective-p50")
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    grouped(
        ax,
        ["Prefill", "Decode", "End to end"],
        [value(collective["continuum"], metric, "p95") for metric, _ in P95_METRICS],
        [value(collective["adaptive"], metric, "p95") for metric, _ in P95_METRICS],
        "Seconds, p95",
    )
    ax.set_xlabel("Latency")
    save(fig, "verified-ttl2-collective-p95")
    cell_labels = [f"c{cell['concurrency']}" for cell in cells if cell["policy"] == "continuum"]
    by_conc = {}
    for cell in cells:
        by_conc.setdefault(cell["concurrency"], {})[cell["policy"]] = cell
    order = [conc for conc in (1, 2, 4) if conc in by_conc and "continuum" in by_conc[conc] and "adaptive" in by_conc[conc]]
    cell_labels = [f"c{conc}" for conc in order]

    def series(metric: str, stat: str, policy: str) -> list[float]:
        return [value(by_conc[conc][policy], metric, stat) for conc in order]

    for metric, stat, name in (
        ("e2e_s", "p50", "verified-ttl2-cells-e2e-p50"),
        ("prefill_s", "p50", "verified-ttl2-cells-prefill-p50"),
        ("e2e_s", "p95", "verified-ttl2-cells-e2e-p95"),
        ("prefill_s", "p95", "verified-ttl2-cells-prefill-p95"),
        ("decode_s", "p95", "verified-ttl2-cells-decode-p95"),
    ):
        fig, ax = plt.subplots(figsize=(7.0, 3.2))
        grouped(ax, cell_labels, series(metric, stat, "continuum"), series(metric, stat, "adaptive"), f"Seconds, {stat}")
        ax.set_xlabel("Concurrency")
        save(fig, name)
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    grouped(
        ax,
        cell_labels,
        [float(by_conc[conc]["continuum"].get("wall_clock_s") or 0) for conc in order],
        [float(by_conc[conc]["adaptive"].get("wall_clock_s") or 0) for conc in order],
        "Seconds",
    )
    ax.set_xlabel("Concurrency")
    save(fig, "verified-ttl2-cells-wall")


if __name__ == "__main__":
    main()
