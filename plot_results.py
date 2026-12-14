#!/usr/bin/env python3
"""Plot a benchmark.py results.csv without rerunning the benchmark."""

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DIMENSIONS = ("model", "precision", "compile", "d3", "edge_method", "stage", "batch_size")
METRICS = {
    "median_ms": ("Median latency (ms / call)", "latency"),
    "atoms_per_second": ("Atoms / second", "throughput"),
    "peak_allocated_mib": ("Peak allocated GPU memory (MiB)", "memory"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Path to results.csv")
    parser.add_argument("--output", type=Path, help="Plot directory (default: alongside results.csv)")
    parser.add_argument("--compare", choices=DIMENSIONS, default="model",
                        help="Vary this dimension; generate separate plots for all other settings")
    args = parser.parse_args()
    with args.results.open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["status"] == "ok"]
    if not rows:
        raise SystemExit("No successful benchmark rows to plot")
    output = args.output or args.results.parent / "plots"
    output.mkdir(parents=True, exist_ok=True)
    fixed = [dimension for dimension in DIMENSIONS if dimension != args.compare]
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in fixed)].append(row)
    for index, (key, group) in enumerate(sorted(grouped.items()), 1):
        settings = ", ".join(f"{name}={value}" for name, value in zip(fixed, key))
        series = defaultdict(list)
        for row in group:
            series[row[args.compare]].append(row)
        for metric, (ylabel, stem) in METRICS.items():
            fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
            for label, entries in sorted(series.items()):
                entries.sort(key=lambda row: int(row["atoms_per_system"]))
                xs = [int(row["atoms_per_system"]) for row in entries]
                ys = [float(row[metric]) for row in entries]
                ax.plot(xs, ys, marker="o", label=f"{args.compare}={label}")
            ax.set_xlabel("Atoms per system")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{ylabel}\n{settings}", fontsize=9)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize="small")
            slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", args.compare)
            fig.savefig(output / f"{index:03d}-{slug}-{stem}.png", dpi=180)
            plt.close(fig)
    print(f"Wrote {len(grouped) * len(METRICS)} plots to {output}")


if __name__ == "__main__":
    main()
