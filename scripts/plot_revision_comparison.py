#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "matplotlib",
#   "typer",
# ]
# ///
"""Plot two Cuckoo-GPU revisions and the cuCollections blocked Bloom filter side by side.

Reads the nvbench JSON files written by scripts/run_revision_comparison.sh.
"""

import json
from pathlib import Path

import matplotlib.colors as mc
import matplotlib.pyplot as plt
import typer
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

PROJECT_DIR = Path(__file__).resolve().parents[1]

TEXT = "#585958"
GRID = "#D9D9D9"
BLUE = "#2C799D"
ORANGE = "#E28311"
RED = "#AF1C32"

# Capacities (log2 of the slot count) shown as bar panels: one filter inside L2, one far beyond.
SMALL_EXPONENT = 22
LARGE_EXPONENT = 27

OPERATIONS = [
    ("insert", "Insert"),
    ("query_positive", "Pos query"),
    ("query_negative", "Neg query"),
    ("delete", "Delete"),
]
BAR_WIDTH = 0.2

States = dict[tuple[str, int], dict[str, float]]


def load(path: Path) -> tuple[str, States]:
    """Returns the GPU name and each state's summaries, keyed by benchmark and axis value."""
    doc = json.loads(path.read_text())
    states: States = {}
    for bench in doc["benchmarks"]:
        for state in bench["states"]:
            if state["is_skipped"]:
                continue
            axis = int(state["axis_values"][0]["value"])
            states[bench["name"], axis] = {
                summary["tag"]: float(value["value"])
                for summary in state["summaries"]
                for value in summary["data"]
                if value["name"] == "value"
            }
    return doc["devices"][0]["name"], states


def throughput(state: dict[str, float]) -> float:
    """Billions of keys per second at the median GPU time."""
    return state["Elements"] / state["nv/cold/time/gpu/median"] / 1e9


def fpr_percent(state: dict[str, float]) -> float:
    return 100 * state["False Positives"] / state["Queries"]


def tint(color: str, amount: float) -> tuple[float, float, float]:
    r, g, b = mc.to_rgb(color)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


def bar_style(operation: str, color: str) -> dict:
    return {
        "insert": {"facecolor": color, "edgecolor": color, "lw": 1.0},
        "query_positive": {"facecolor": tint(color, 0.55), "edgecolor": color, "lw": 1.7},
        "query_negative": {"facecolor": tint(color, 0.82), "edgecolor": color, "lw": 1.3, "hatch": "//"},
        "delete": {"facecolor": "white", "edgecolor": color, "lw": 1.3, "hatch": ".."},
    }[operation]


def format_value(value: float) -> str:
    return f"{value:.1f}" if value < 10 else f"{value:.0f}"


def format_fpr(percent: float) -> str:
    return f"{percent:.3f}%"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Noto Sans",
            "font.size": 10.5,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": TEXT,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def draw_throughput(ax, series, exponent: int, ylim: float, show_legend: bool) -> None:
    """Grouped bars: one group per filter, one bar per operation, speedups over the first group."""
    capacity = 1 << exponent
    baseline_states = series[0]["states"]

    for group, entry in enumerate(series):
        for slot, (operation, _) in enumerate(OPERATIONS):
            x = group + (slot - 1.5) * BAR_WIDTH
            state = entry["states"].get((operation, capacity))
            if state is None:
                ax.text(x, ylim * 0.02, "no delete", rotation=90, ha="center", va="bottom", fontsize=9)
                continue
            value = throughput(state)
            ax.bar(x, value, BAR_WIDTH * 0.9, zorder=3, **bar_style(operation, entry["color"]))
            label = format_value(value)
            if entry["speedup"]:
                label = f"{value / throughput(baseline_states[operation, capacity]):.1f}×\n{label}"
            ax.text(
                x,
                value + ylim * 0.014,
                label,
                ha="center",
                va="bottom",
                fontsize=9.5,
                linespacing=1.15,
                fontweight="bold" if entry["speedup"] else "normal",
            )

    labels = []
    for entry in series:
        fpr = format_fpr(fpr_percent(entry["states"]["query_negative", capacity]))
        labels.append(f"{entry['label']}\n{entry['revision']}\n({fpr} FPR)")
    ax.set_xticks(range(len(series)))
    ax.set_xticklabels(labels, fontsize=9.8, linespacing=1.3)
    ax.set_xlim(-0.55, len(series) - 0.45)
    ax.set_ylim(0, ylim)
    ax.tick_params(axis="x", length=0, pad=5)
    ax.grid(True, axis="y", color=GRID, lw=0.8, zorder=0)

    state = baseline_states["insert", capacity]
    mib = state["Filter Bytes"] / 2**20
    l2_mib = state["L2 Bytes"] / 2**20
    fit = f"fits the {l2_mib:.0f} MiB L2" if mib <= l2_mib else f"{mib / l2_mib:.1f}× the {l2_mib:.0f} MiB L2"
    ax.set_title(f"{mib:.0f} MiB filter ({fit})", fontsize=12, fontweight="bold", pad=8)

    if show_legend:
        # One row fits in the headroom above the tallest bar label; a column would cover labels.
        ax.legend(
            handles=[Patch(label=name, **bar_style(operation, TEXT)) for operation, name in OPERATIONS],
            loc="upper center",
            ncol=len(OPERATIONS),
            fontsize=9.5,
            frameon=True,
            facecolor="white",
            edgecolor=GRID,
        )


def draw_fpr(ax, series) -> None:
    """False-positive rate against load factor at a fixed filter size."""
    for entry in series:
        points = sorted(
            (load, fpr_percent(state))
            for (bench, load), state in entry["states"].items()
            if bench == "false_positive_rate"
        )
        ax.plot(*zip(*points), color=entry["color"], lw=2, ms=6, zorder=3, **entry["line"])

    current = series[1]["states"]
    full = max(load for bench, load in current if bench == "false_positive_rate")
    before, after = (fpr_percent(entry["states"]["false_positive_rate", full]) for entry in series[:2])
    ax.annotate(
        f"{full}% load: {format_fpr(before)} before,\n{format_fpr(after)} now",
        xy=(full, after),
        xytext=(full - 55, after * 1.08),
        fontsize=10,
        fontweight="bold",
        color=BLUE,
        ha="center",
        va="center",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": BLUE},
        arrowprops={"arrowstyle": "-", "color": BLUE, "lw": 1.0},
    )

    state = current["false_positive_rate", full]
    ax.set_ylim(bottom=0)
    ax.set_xlabel(
        f"Load factor (%), {state['Queries'] / 1e6:.0f}M negative queries per point",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_ylabel("False-positive rate (%), lower is better", fontsize=11.5, fontweight="bold")
    ax.grid(True, axis="y", color=GRID, lw=0.8, zorder=0)
    ax.set_title(
        f"False-positive rate, {state['Filter Bytes'] / 2**20:.0f} MiB filter",
        fontsize=12,
        fontweight="bold",
        pad=8,
    )
    ax.legend(
        handles=[
            Line2D([], [], color=entry["color"], lw=2, ms=6, label=entry["label"], **entry["line"])
            for entry in series
        ],
        loc="upper left",
        fontsize=9.5,
        frameon=True,
        facecolor="white",
        edgecolor=GRID,
    )


def main(
    baseline_revision: str = typer.Option(..., help="Short hash of the baseline Cuckoo-GPU revision"),
    current_revision: str = typer.Option(..., help="Short hash of the measured Cuckoo-GPU working tree"),
    cuco_revision: str = typer.Option(..., help="Short hash of the cuCollections revision"),
    results_dir: Path = typer.Option(PROJECT_DIR / "results", help="Directory holding the nvbench JSON files"),
    output: Path = typer.Option(PROJECT_DIR / "docs/revision_comparison.png", help="Figure to write"),
) -> None:
    series = [
        {"key": "baseline", "label": "Cuckoo-GPU before", "revision": baseline_revision, "color": ORANGE,
         "line": {"marker": "o", "ls": "--"}, "speedup": False},
        {"key": "current", "label": "Cuckoo-GPU now", "revision": current_revision, "color": BLUE,
         "line": {"marker": "s", "ls": "-"}, "speedup": True},
        {"key": "gbbf", "label": "GBBF (cuco)", "revision": cuco_revision, "color": RED,
         "line": {"marker": "^", "ls": ":"}, "speedup": False},
    ]  # fmt: skip
    gpus = set()
    for entry in series:
        gpu, entry["states"] = load(results_dir / f"benchmark_revision_comparison_{entry['key']}.json")
        gpus.add(gpu.removeprefix("NVIDIA ").removeprefix("GeForce "))
    if len(gpus) != 1:
        raise typer.BadParameter(f"results come from different GPUs: {sorted(gpus)}")

    setup_style()
    fig, (ax_small, ax_large, ax_fpr) = plt.subplots(
        1, 3, figsize=(17.5, 5.9), gridspec_kw={"width_ratios": [1.3, 1.3, 1.0]}, layout="constrained"
    )
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.9))
    fig.text(
        0.5, 0.965,
        "Cuckoo-GPU before and after shared-memory shards, region grouping, and overflow bits, next to cuCollections GBBF",
        ha="center", fontsize=13.5, fontweight="bold",
    )  # fmt: skip
    fig.text(
        0.5, 0.92,
        f"{gpus.pop()}: uniform random 64-bit keys, 16 bits of table per slot for every filter, "
        "throughput at 95% load, median of nvbench samples",
        ha="center", fontsize=12, fontweight="bold", color=BLUE,
    )  # fmt: skip

    for ax, exponent in ((ax_small, SMALL_EXPONENT), (ax_large, LARGE_EXPONENT)):
        peak = max(
            throughput(state)
            for entry in series
            for (bench, axis), state in entry["states"].items()
            if axis == 1 << exponent and bench != "false_positive_rate"
        )
        draw_throughput(ax, series, exponent, ylim=peak * 1.3, show_legend=ax is ax_small)
    ax_small.set_ylabel("Throughput (billion keys/s)", fontsize=11.5, fontweight="bold")
    draw_fpr(ax_fpr, series)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    typer.secho(f"Saved {output}", fg=typer.colors.GREEN)


if __name__ == "__main__":
    typer.run(main)
