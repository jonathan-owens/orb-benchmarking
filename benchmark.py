#!/usr/bin/env python3
"""Benchmark Orb inference on a CUDA machine; see README.md for usage."""

import argparse
import csv
import gc
import itertools
import json
import platform
import statistics
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path


MODELS = [
    "orb-v3-conservative-20-omat",
    "orb-v3-conservative-inf-omat",
    "orb-v3-direct-20-omat",
    "orb-v3-direct-inf-omat",
    "orb-v3-conservative-20-mpa",
    "orb-v3-conservative-inf-mpa",
    "orb-v3-direct-20-mpa",
    "orb-v3-direct-inf-mpa",
    "orbmol-v1-conservative",
    "orbmol-v1-direct",
    "orbmol-v2",
    "orb-v2",
    "orb-d3-v2",
    "orb-d3-sm-v2",
    "orb-d3-xs-v2",
    "orb-mptraj-only-v2",
]
PRECISIONS = ("float32-high", "float32-highest", "float64")
EDGES = ("knn_alchemi", "knn_scipy", "knn_brute_force", "knn_cuml_rbc", "knn_cuml_brute")
STAGES = ("graph", "predict", "end-to-end", "ase", "torchsim")
FIELDS = [
    "status", "error", "model", "precision", "compile", "d3", "edge_method",
    "stage", "system", "repeat", "batch_size", "atoms_per_system", "total_atoms",
    "first_call_ms", "median_ms", "mean_ms", "min_ms", "max_ms", "stdev_ms",
    "atoms_per_second", "peak_allocated_mib", "samples_ms",
]


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def nonnegative_int(value):
    value = int(value)
    if value < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return value


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["orb-v3-conservative-inf-omat"],
                        help="ORB_PRETRAINED_MODELS keys; use 'all' for v2, v3 and OrbMol models")
    parser.add_argument("--precisions", nargs="+", choices=PRECISIONS, default=["float32-high"])
    parser.add_argument("--compile", nargs="+", choices=("on", "off"), default=["on"])
    parser.add_argument("--d3", nargs="+", choices=("on", "off"), default=["off"])
    parser.add_argument("--edges", nargs="+", choices=EDGES, default=["knn_alchemi"])
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=["graph", "predict", "end-to-end"])
    parser.add_argument("--repeats", nargs="+", type=positive_int, default=[1, 2, 4],
                        help="Repeat the input structure NxNxN (periodic systems only)")
    parser.add_argument("--batch-sizes", nargs="+", type=positive_int, default=[1])
    parser.add_argument("--input", type=Path, help="ASE-readable structure (first frame); default: cubic Cu")
    parser.add_argument("--charge", type=int, help="Override atoms.info['charge']")
    parser.add_argument("--spin", type=positive_int, help="Override atoms.info['spin'] multiplicity")
    parser.add_argument("--device", default="cuda", help="CUDA device, e.g. cuda:0")
    parser.add_argument("--warmup", type=nonnegative_int, default=3)
    parser.add_argument("--iterations", type=positive_int, default=10)
    parser.add_argument("--output", type=Path, default=Path("results"))
    return parser.parse_args()


def package_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def measure(fn, device, warmup, iterations, torch):
    def timed():
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        result = fn()
        torch.cuda.synchronize(device)
        elapsed = (time.perf_counter() - start) * 1000
        del result
        return elapsed

    first = timed()
    for _ in range(warmup):
        timed()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    samples = [timed() for _ in range(iterations)]
    return {
        "first_call_ms": first,
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.mean(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "stdev_ms": statistics.stdev(samples) if len(samples) > 1 else 0.0,
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024**2,
        "samples_ms": json.dumps(samples),
    }


def main():
    args = parse_args()
    import torch
    from ase.build import bulk
    from ase.io import read
    from orb_models.forcefield import pretrained

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SystemExit("A working CUDA device is required; run this script on your GPU machine.")
    if "all" in args.models:
        if args.models != ["all"]:
            raise SystemExit("'all' must be the only entry in --models")
        args.models = MODELS
    unknown = set(args.models) - set(pretrained.ORB_PRETRAINED_MODELS)
    if unknown:
        raise SystemExit(f"Unknown pretrained models: {', '.join(sorted(unknown))}")
    base = read(args.input, index=0) if args.input else bulk("Cu", "fcc", a=3.58, cubic=True)
    if len(base) == 0:
        raise SystemExit("The input structure has no atoms")
    if any(n != 1 for n in args.repeats) and not all(base.pbc):
        raise SystemExit("Supercell repeats require a fully periodic input; use --repeats 1")
    if args.charge is not None:
        base.info["charge"] = args.charge
    if args.spin is not None:
        base.info["spin"] = args.spin
    # Default metadata is useful for comparisons with charge-conditioned models.
    base.info.setdefault("charge", 0)
    base.info.setdefault("spin", 1)

    args.output.mkdir(parents=True, exist_ok=True)
    results_path = args.output / "results.csv"
    if results_path.exists() or (args.output / "metadata.json").exists():
        raise SystemExit(f"{args.output} already contains results; choose a fresh --output directory")
    manifest = {
        "command": sys.argv,
        "python": sys.version,
        "platform": platform.platform(),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "cuda_runtime": torch.version.cuda,
        "packages": {name: package_version(name) for name in (
            "orb-models", "torch", "ase", "nvalchemi-toolkit-ops",
            "torch-sim-atomistic", "nvalchemi-toolkit", "cuml-cu12", "cuml-cu11",
        )},
        "input": str(args.input) if args.input else "ASE cubic Cu fcc, a=3.58 Å",
        "charge": base.info["charge"],
        "spin": base.info["spin"],
        "warmup": args.warmup,
        "iterations": args.iterations,
    }
    (args.output / "metadata.json").write_text(json.dumps(manifest, indent=2) + "\n")
    failures = 0
    with results_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for model_name, precision, compiled, d3 in itertools.product(
            args.models, args.precisions, args.compile, args.d3
        ):
            model = adapter = None
            setup_error = None
            try:
                model, adapter = pretrained.ORB_PRETRAINED_MODELS[model_name](
                    device=device, precision=precision, compile=(compiled == "on")
                )
                if d3 == "on":
                    from orb_models.forcefield.inference.d3_model import AlchemiDFTD3, D3SumModel
                    model = D3SumModel(
                        model, AlchemiDFTD3(functional="PBE", damping="BJ", compile=(compiled == "on"))
                    ).to(device)
            except Exception:
                setup_error = traceback.format_exc()

            for edge, repeat, batch_size, stage in itertools.product(
                args.edges, args.repeats, args.batch_sizes, args.stages
            ):
                atoms = base.repeat((repeat, repeat, repeat)) if repeat != 1 else base.copy()
                atoms.info["charge"] = base.info["charge"] * repeat**3
                systems = [atoms.copy() for _ in range(batch_size)]
                row = {
                    "model": model_name, "precision": precision, "compile": compiled, "d3": d3,
                    "edge_method": edge, "stage": stage,
                    "system": str(args.input) if args.input else "Cu-fcc",
                    "repeat": repeat, "batch_size": batch_size,
                    "atoms_per_system": len(atoms), "total_atoms": len(atoms) * batch_size,
                }
                try:
                    if setup_error:
                        raise RuntimeError(f"Model setup failed:\n{setup_error}")
                    dtype = torch.float64 if precision == "float64" else torch.float32

                    def graph():
                        return adapter.from_ase_atoms_list(
                            systems, edge_method=edge, device=device, output_dtype=dtype
                        )

                    if stage == "graph":
                        fn = graph
                    elif stage == "predict":
                        prepared = graph()
                        fn = lambda: model.predict(prepared, split=False)
                    elif stage == "end-to-end":
                        fn = lambda: model.predict(graph(), split=False)
                    elif stage == "ase":
                        from orb_models.forcefield.inference.calculator import ORBCalculator
                        calculators = [
                            ORBCalculator(model, atoms_adapter=adapter, edge_method=edge, device=device)
                            for _ in systems
                        ]
                        for item, calc in zip(systems, calculators):
                            item.calc = calc

                        def fn():
                            for item in systems:
                                item.calc.reset()
                                item.get_forces()
                    else:
                        import torch_sim as ts
                        from orb_models.forcefield.inference.orb_torchsim import OrbTorchSimModel
                        state = ts.io.atoms_to_state(
                            systems, device, dtype=dtype,
                            system_extras_map={"charge": "charge", "spin": "spin"},
                        )
                        wrapper = OrbTorchSimModel(model, adapter, edge_method=edge, device=device, dtype=dtype)
                        fn = lambda: wrapper(state)

                    row.update(measure(fn, device, args.warmup, args.iterations, torch))
                    row["atoms_per_second"] = row["total_atoms"] * 1000 / row["median_ms"]
                    row["status"] = "ok"
                    print(f"OK {model_name} {precision} compile={compiled} d3={d3} "
                          f"{edge} {stage} atoms={len(atoms)} batch={batch_size}: "
                          f"{row['median_ms']:.3f} ms", flush=True)
                except Exception:
                    failures += 1
                    row["status"] = "error"
                    row["error"] = traceback.format_exc()
                    print(f"FAILED {row}: {row['error']}", file=sys.stderr, flush=True)
                finally:
                    writer.writerow(row)
                    stream.flush()
                    # Release per-case references before the next peak-memory measurement.
                    fn = prepared = state = wrapper = calculators = item = calc = None
                    systems = atoms = None
                    gc.collect()
                    torch.cuda.empty_cache()
            model = adapter = None
            gc.collect()
            torch.cuda.empty_cache()
    print(f"Results: {results_path}; failures: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
