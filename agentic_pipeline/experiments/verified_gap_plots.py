"""Paper figures for the controlled-gap Verified sweep."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPORT = HERE / "verified-gap.json"
GROUP = (("prefill_s", "Prefill"), ("decode_s", "Decode"), ("e2e_s", "End to end"))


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
    by_conc: dict[int, dict[str, dict]] = {}
    for cell in cells:
        by_conc.setdefault(cell["concurrency"], {})[cell["policy"]] = cell
    order = [
        conc for conc in (1, 4, 8)
        if conc in by_conc
        and "continuum" in by_conc[conc]
        and "adaptive" in by_conc[conc]
        and by_conc[conc]["continuum"].get("pool") is not None
        and by_conc[conc]["continuum"].get("pool") == by_conc[conc]["adaptive"].get("pool")
    ]
    cell_labels = [f"c{conc}" for conc in order]

    def series(metric: str, stat: str, policy: str) -> list[float]:
        return [value(by_conc[conc][policy], metric, stat) for conc in order]

    for stat in ("p50", "p95"):
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), gridspec_kw={"width_ratios": [3, 1]})
        grouped(
            axes[0],
            [label for _, label in GROUP],
            [value(collective["continuum"], metric, stat) for metric, _ in GROUP],
            [value(collective["adaptive"], metric, stat) for metric, _ in GROUP],
            f"Seconds, {stat}",
        )
        grouped(
            axes[1],
            ["Queue"],
            [value(collective["continuum"], "queue_s", stat)],
            [value(collective["adaptive"], "queue_s", stat)],
            f"Seconds, {stat}",
        )
        axes[0].set_xlabel("Latency")
        axes[1].set_xlabel("Queue wait")
        save(fig, f"verified-gap-collective-{stat}")
        for metric, label in (("prefill_s", "Prefill"), ("decode_s", "Decode"), ("e2e_s", "End to end"), ("queue_s", "Queue wait")):
            fig, ax = plt.subplots(figsize=(7.0, 3.2))
            grouped(ax, cell_labels, series(metric, stat, "continuum"), series(metric, stat, "adaptive"), f"Seconds, {stat}")
            ax.set_xlabel("Concurrency")
            ax.set_title(label)
            save(fig, f"verified-gap-cells-{metric.replace('_s', '')}-{stat}")
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    grouped(
        ax,
        cell_labels,
        [float(by_conc[conc]["continuum"].get("wall_clock_s") or 0) for conc in order],
        [float(by_conc[conc]["adaptive"].get("wall_clock_s") or 0) for conc in order],
        "Seconds",
    )
    ax.set_xlabel("Concurrency")
    ax.set_title("Wall clock")
    save(fig, "verified-gap-cells-wall")


if __name__ == "__main__":
    main()
