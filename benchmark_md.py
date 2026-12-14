#!/usr/bin/env python3
"""Benchmark a single ASE velocity-Verlet MD trajectory on a CUDA device."""

import argparse
import csv
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path

from benchmark import EDGES, PRECISIONS, nonnegative_int, package_version, positive_int


def positive_float(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive number")
    return value


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="orb-v3-conservative-inf-omat",
                        help="Key in ORB_PRETRAINED_MODELS")
    parser.add_argument("--precision", choices=PRECISIONS, default="float32-high")
    parser.add_argument("--compile", choices=("on", "off"), default="on")
    parser.add_argument("--edge", choices=EDGES, default="knn_alchemi")
    parser.add_argument("--d3", choices=("on", "off"), default="off")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--input", type=Path, help="ASE-readable structure; default: 192-atom Cu")
    parser.add_argument("--charge", type=int, help="Total charge for charge-conditioned models")
    parser.add_argument("--spin", type=positive_int, help="Spin multiplicity")
    parser.add_argument("--steps", type=positive_int, default=1000,
                        help="Number of measured MD steps")
    parser.add_argument("--warmup", type=nonnegative_int, default=10,
                        help="Additional, untimed MD steps before measurement")
    parser.add_argument("--block-size", type=positive_int, default=50)
    parser.add_argument("--timestep-fs", type=positive_float, default=1.0)
    parser.add_argument("--temperature-k", type=positive_float, default=300.0)
    parser.add_argument("--seed", type=nonnegative_int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results/md"))
    return parser.parse_args()


def main():
    args = parse_args()
    import numpy as np
    import torch
    from ase import units
    from ase.build import bulk
    from ase.io import read
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
    from ase.md.verlet import VelocityVerlet
    from orb_models.forcefield import pretrained
    from orb_models.forcefield.inference.calculator import ORBCalculator

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SystemExit("A working CUDA device is required; run on your GPU machine.")
    if args.model not in pretrained.ORB_PRETRAINED_MODELS:
        raise SystemExit(f"Unknown pretrained model: {args.model}")
    atoms = read(args.input, index=0) if args.input else bulk(
        "Cu", "fcc", a=3.58, cubic=True
    ).repeat((3, 4, 4))
    if len(atoms) == 0:
        raise SystemExit("The input structure has no atoms")
    if args.charge is not None:
        atoms.info["charge"] = args.charge
    if args.spin is not None:
        atoms.info["spin"] = args.spin
    atoms.info.setdefault("charge", 0)
    atoms.info.setdefault("spin", 1)

    args.output.mkdir(parents=True, exist_ok=True)
    for name in ("metadata.json", "blocks.csv", "summary.json", "md-performance.png"):
        if (args.output / name).exists():
            raise SystemExit(f"{args.output} already contains MD results; choose a fresh --output")
    metadata = {
        "command": sys.argv,
        "python": sys.version,
        "platform": platform.platform(),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "cuda_runtime": torch.version.cuda,
        "packages": {name: package_version(name) for name in (
            "orb-models", "torch", "ase", "nvalchemi-toolkit-ops", "numpy", "matplotlib"
        )},
        "model": args.model,
        "precision": args.precision,
        "compile": args.compile,
        "d3": args.d3,
        "edge": args.edge,
        "input": str(args.input) if args.input else "Cu fcc, a=3.58 Å, 3x4x4",
        "num_atoms": len(atoms),
        "charge": atoms.info["charge"],
        "spin": atoms.info["spin"],
        "steps": args.steps,
        "warmup_steps": args.warmup,
        "block_size": args.block_size,
        "timestep_fs": args.timestep_fs,
        "initial_temperature_k": args.temperature_k,
        "seed": args.seed,
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    torch.cuda.synchronize(device)
    start = time.perf_counter()
    model, adapter = pretrained.ORB_PRETRAINED_MODELS[args.model](
        device=device, precision=args.precision, compile=args.compile == "on"
    )
    if args.d3 == "on":
        from orb_models.forcefield.inference.d3_model import AlchemiDFTD3, D3SumModel
        model = D3SumModel(
            model, AlchemiDFTD3(functional="PBE", damping="BJ", compile=args.compile == "on")
        ).to(device)
    torch.cuda.synchronize(device)
    load_seconds = time.perf_counter() - start

    atoms.calc = ORBCalculator(model, atoms_adapter=adapter, edge_method=args.edge, device=device)
    MaxwellBoltzmannDistribution(
        atoms, temperature_K=args.temperature_k, rng=np.random.RandomState(args.seed)
    )
    Stationary(atoms)
    dynamics = VelocityVerlet(atoms, timestep=args.timestep_fs * units.fs)

    torch.cuda.synchronize(device)
    start = time.perf_counter()
    atoms.get_forces()
    torch.cuda.synchronize(device)
    first_force_seconds = time.perf_counter() - start
    start = time.perf_counter()
    for _ in range(args.warmup):
        dynamics.step()
    torch.cuda.synchronize(device)
    warmup_seconds = time.perf_counter() - start
    initial_energy = float(atoms.get_potential_energy() + atoms.get_kinetic_energy())

    torch.cuda.reset_peak_memory_stats(device)
    elapsed_blocks = []
    completed = 0
    fields = ("first_step", "last_step", "steps", "elapsed_seconds", "ms_per_step",
              "steps_per_second", "ns_per_day")
    with (args.output / "blocks.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        while completed < args.steps:
            count = min(args.block_size, args.steps - completed)
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            for _ in range(count):
                dynamics.step()
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            rate = count / elapsed
            row = {
                "first_step": completed + 1,
                "last_step": completed + count,
                "steps": count,
                "elapsed_seconds": elapsed,
                "ms_per_step": elapsed * 1000 / count,
                "steps_per_second": rate,
                "ns_per_day": rate * args.timestep_fs * 0.0864,
            }
            writer.writerow(row)
            stream.flush()
            elapsed_blocks.append(row)
            completed += count
            print(f"MD {completed}/{args.steps}: {row['ms_per_step']:.3f} ms/step, "
                  f"{row['ns_per_day']:.3f} ns/day", flush=True)

    peak_mib = torch.cuda.max_memory_allocated(device) / 1024**2
    final_energy = float(atoms.get_potential_energy() + atoms.get_kinetic_energy())
    elapsed = sum(row["elapsed_seconds"] for row in elapsed_blocks)
    rate = args.steps / elapsed
    summary = {
        "load_seconds": load_seconds,
        "first_force_seconds": first_force_seconds,
        "warmup_seconds": warmup_seconds,
        "measured_seconds": elapsed,
        "steps": args.steps,
        "mean_ms_per_step": elapsed * 1000 / args.steps,
        "median_block_ms_per_step": statistics.median(row["ms_per_step"] for row in elapsed_blocks),
        "steps_per_second": rate,
        "ns_per_day": rate * args.timestep_fs * 0.0864,
        "peak_allocated_mib": peak_mib,
        "initial_total_energy_ev": initial_energy,
        "final_total_energy_ev": final_energy,
        "energy_change_ev_per_atom": (final_energy - initial_energy) / len(atoms),
    }
    if not all(math.isfinite(value) for value in summary.values()):
        raise RuntimeError("MD produced non-finite summary values; inspect blocks.csv and input.")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True, layout="constrained")
    x = [row["last_step"] for row in elapsed_blocks]
    for ax, field, label in (
        (axes[0], "ms_per_step", "Wall time (ms / step)"),
        (axes[1], "ns_per_day", "Throughput (ns / day)"),
    ):
        ax.plot(x, [row[field] for row in elapsed_blocks], marker="o")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
    axes[0].set_title(f"{args.model}: {len(atoms)} atoms, {args.precision}, "
                      f"compile {args.compile}, D3 {args.d3}")
    axes[1].set_xlabel("Measured MD step (end of block)")
    fig.savefig(args.output / "md-performance.png", dpi=180)
    plt.close(fig)
    print(f"MD results: {args.output} ({rate:.2f} steps/s, {summary['ns_per_day']:.3f} ns/day)")


if __name__ == "__main__":
    main()
