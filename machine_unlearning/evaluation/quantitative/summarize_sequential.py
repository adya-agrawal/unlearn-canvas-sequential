"""Summarize sequential UA/RA results as a CSV."""
import argparse
import csv
from pathlib import Path

import torch


REQUESTS = ["Abstractionism", "Byzantine", "Cartoon", "Cold_Warm", "Ukiyoe", "Van_Gogh"]
METHODS = ["esd", "salun", "ediff"]


def load_accuracy(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing accuracy result: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # PyTorch versions before the weights_only argument.
        payload = torch.load(path, map_location="cpu")
    return {name: float(value) for name, value in payload["acc"].items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval-root",
        type=Path,
        default=Path("eval_results/sequential"),
        help="Root containing per-method, per-step evaluation outputs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="CSV path for the sequential UA/RA table.",
    )
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--styles", nargs="+", default=REQUESTS)
    parser.add_argument("--steps", nargs="+", type=int, help="Checkpoint numbers to summarize.")
    args = parser.parse_args()
    steps = args.steps or list(range(1, len(args.styles) + 1))
    if any(step < 1 or step > len(args.styles) for step in steps):
        parser.error("--steps must be within the style sequence")
    output = args.output or args.eval_root / "table_a5_reproduction.csv"

    rows = []
    for method in args.methods:
        style_by_step = []
        object_by_step = []
        for step in steps:
            step_dir = args.eval_root / method / f"step_{step:02d}" / "accuracy"
            style_by_step.append(load_accuracy(step_dir / "style" / "result.pth"))
            object_by_step.append(load_accuracy(step_dir / "object" / "result.pth"))

        for target_idx, target in enumerate(args.styles):
            values = [round((1.0 - acc[target]) * 100.0, 2) if step > target_idx else ""
                      for step, acc in zip(steps, style_by_step)]
            rows.append([method, "UA", target, *values])

        ra_values = []
        for step, style_accs, object_accs in zip(steps, style_by_step, object_by_step):
            retained_style_accs = [
                acc for name, acc in style_accs.items() if name not in args.styles
            ]
            if not retained_style_accs or not object_accs:
                raise ValueError(f"Empty accuracy results: {method}, step {step}")
            style_ra = sum(retained_style_accs) / len(retained_style_accs)
            object_ra = sum(object_accs.values()) / len(object_accs)
            ra_values.append(round((style_ra + object_ra) * 50.0, 2))
        rows.append([method, "RA", "all retained concepts", *ra_values])

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "metric", "request", *[f"T{n}" for n in steps]])
        writer.writerows(rows)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
