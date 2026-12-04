"""Plot baseline and anchor + replay accuracy for SalUn and EraseDiff."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


REPO_ROOT = Path(__file__).resolve().parents[3]
EVAL_RESULTS = REPO_ROOT / "machine_unlearning/evaluation/eval_results"
BASELINE_CSV = EVAL_RESULTS / "sequential/table_a5_reproduction.csv"
SALUN_CSV = REPO_ROOT / "salun_results/eval_results/sequential_both/salun_both.csv"
EDIFF_CSV = EVAL_RESULTS / "sequential_both/ediff_both.csv"
OUTPUT_DIR = REPO_ROOT / "outputs/anchor-replay-comparison"


@dataclass(frozen=True)
class Scores:
    steps: tuple[str, ...]
    styles: tuple[str, ...]
    retention: tuple[float, ...]
    mean_unlearning: tuple[float, ...]


def load_scores(path: Path, method: str) -> Scores:
    with path.open(newline="") as handle:
        table = csv.DictReader(handle)
        steps = tuple(column for column in table.fieldnames or () if column.startswith("T"))
        rows = [row for row in table if row["method"] == method]

    ua_rows = [row for row in rows if row["metric"] == "UA"]
    ra_rows = [row for row in rows if row["metric"] == "RA"]
    styles = tuple(row["request"] for row in ua_rows)
    expected_steps = tuple(f"T{i}" for i in range(1, len(styles) + 1))
    if not styles or len(set(styles)) != len(styles) or steps != expected_steps or len(ra_rows) != 1:
        raise ValueError(f"{path}: expected a full UA/RA table for {method}")

    retention = tuple(float(ra_rows[0][step]) for step in steps)
    unlearning = []
    for i, step in enumerate(steps):
        if any(bool(row[step]) != (j <= i) for j, row in enumerate(ua_rows)):
            raise ValueError(f"{path}: incomplete or unexpected UA scores for {method} at {step}")
        unlearning.append(mean(float(row[step]) for row in ua_rows[:i + 1]))
    return Scores(steps, styles, retention, tuple(unlearning))


def plot_method(
    method: str,
    baseline: Scores,
    combined: Scores,
    output_dir: Path,
) -> None:
    with plt.style.context("default"), plt.rc_context({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "pdf.fonttype": 42,
        "axes.linewidth": 0.8,
    }):
        fig, axes = plt.subplots(
            1, 2, figsize=(7.0, 2.85), sharey=True, constrained_layout=True
        )
        fig.suptitle(method, fontsize=12)
        x = range(1, len(baseline.steps) + 1)
        panels = (
            ("Retention accuracy (%)", baseline.retention, combined.retention),
            ("Mean unlearning accuracy (%)", baseline.mean_unlearning, combined.mean_unlearning),
        )
        for ax, (label, before, after) in zip(axes, panels):
            ax.plot(
                x, before, "--o", color="tab:blue", label="Baseline",
                linewidth=1.4, markersize=3.5, clip_on=False,
            )
            ax.plot(
                x, after, "-s", color="tab:orange", label="Anchor + replay",
                linewidth=1.4, markersize=3.5, clip_on=False,
            )
            ax.set(
                xlabel="Unlearning step", ylabel=label,
                xlim=(0.8, len(x) + 0.2), ylim=(0, 100),
            )
            ax.set_xticks(x, baseline.steps)
            ax.yaxis.set_major_locator(MultipleLocator(20))
            ax.tick_params(direction="out", length=3)
            ax.tick_params(axis="y", labelleft=True)
            ax.grid(True, color="0.85", linewidth=0.6)
            ax.set_axisbelow(True)
            ax.legend(loc="lower left", fontsize=8, framealpha=1)

        filename = f"{method.lower()}_baseline_vs_anchor_replay"
        fig.savefig(output_dir / f"{filename}.pdf", facecolor="white")
        fig.savefig(output_dir / f"{filename}.png", dpi=300, facecolor="white")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASELINE_CSV)
    parser.add_argument("--salun", type=Path, default=SALUN_CSV, help="SalUn anchor + replay summary CSV")
    parser.add_argument("--ediff", type=Path, default=EDIFF_CSV, help="EraseDiff anchor + replay summary CSV")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    comparisons = []
    for method, name, path in (("salun", "SalUn", args.salun), ("ediff", "EraseDiff", args.ediff)):
        baseline = load_scores(args.baseline, method)
        combined = load_scores(path, method)
        if baseline.styles != combined.styles:
            raise ValueError(f"{method}: baseline and anchor + replay have different style orders")
        comparisons.append((name, baseline, combined))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, baseline, combined in comparisons:
        plot_method(name, baseline, combined, args.output_dir)


if __name__ == "__main__":
    main()
