# Orb benchmarking

GPU benchmarking and plotting for the inference options in the
[orb-models README](https://github.com/orbital-materials/orb-models/blob/main/README.md)
and [model list](https://github.com/orbital-materials/orb-models/blob/main/MODELS.md).
The scripts are intended to be run on your GPU machine; no benchmark results or
plots are precomputed here.

## Setup

Use Python 3.12+ and a CUDA-enabled PyTorch installation appropriate for your
GPU. The scripts target the **current orb-models main branch**, whose API may
differ from published releases. On the GPU machine, install that version and
the plotting dependency:

```bash
python -m pip install 'orb-models @ git+https://github.com/orbital-materials/orb-models.git' matplotlib
# Only for --stages torchsim:
python -m pip install torch-sim-atomistic
```

The `knn_cuml_*` methods require a compatible RAPIDS cuML installation; see
the upstream README. `knn_scipy`, `knn_brute_force`, and `knn_cuml_*` are
deprecated upstream and may disappear. The first model load can download
weights and compilation can be slow.

## Run

```bash
# Example: model, precision and compile comparison, on periodic Cu supercells.
python benchmark.py \
  --models orb-v3-conservative-20-omat orb-v3-conservative-inf-omat \
           orb-v3-direct-20-omat orb-v3-direct-inf-omat \
  --precisions float32-high float32-highest float64 \
  --compile on off --repeats 1 2 4 --batch-sizes 1 8 \
  --edges knn_alchemi --stages graph predict end-to-end ase torchsim \
  --warmup 3 --iterations 10 --output results/v3

# Graph construction comparison (cuML methods need extra dependencies).
python benchmark.py --edges knn_alchemi knn_scipy knn_brute_force \
  --stages graph end-to-end --output results/edges

# Molecular models: input metadata must describe the actual charge and spin.
python benchmark.py --input molecule.xyz --charge 0 --spin 1 --repeats 1 \
  --models orbmol-v1-conservative orbmol-v1-direct orbmol-v2 \
  --batch-sizes 1 8 --output results/molecules

# Compare analytical PBE/BJ D3 on and off.
python benchmark.py --d3 off on --output results/d3

python plot_results.py results/v3/results.csv --compare model
python plot_results.py results/v3/results.csv --compare precision
python plot_results.py results/v3/results.csv --compare compile
```

All lists form a Cartesian product; start small before requesting large sweeps.
`--models all` selects the documented v2, v3 OMAT/MPA, and OrbMol variants.
Other current pretrained registry keys may be specified explicitly. OrbMol-v1
models were trained on nonperiodic molecular systems; use an appropriate input
instead of the default Cu structure when benchmarking them. `--help` lists all
options. `--repeats N` builds an NxNxN supercell,
so it is supported only for fully periodic inputs; use batching or separate
input structures for nonperiodic scaling. Charge and spin default to 0 and 1
when absent; override them for your system. Charge is multiplied by N³ for a
supercell, while spin multiplicity stays fixed; only use this scaling when that
spin is physically appropriate. Batch members are identical copies.
The output directory must not already contain results.

Each case records an error and traceback in `results.csv` if it fails, continues
the sweep, and exits nonzero if any case failed. This makes unsupported
combinations, missing optional dependencies, and out-of-memory errors visible
rather than silently omitting them. Results are flushed after each case;
`metadata.json` records software versions, GPU, input and invocation.

## Molecular dynamics benchmark

`benchmark_md.py` runs a single ASE NVE velocity-Verlet trajectory. By default
it uses a 3×4×4 cubic Cu supercell (**192 atoms**), a 1 fs timestep, initial
300 K Maxwell–Boltzmann velocities, 10 warmup steps and **1,000 measured
steps**. The model is loaded once and reused throughout the trajectory:

```bash
python benchmark_md.py --output results/md-compiled
python benchmark_md.py --compile off --output results/md-uncompiled

# Supply your own system and choose any model in ORB_PRETRAINED_MODELS.
python benchmark_md.py --input structure.xyz --model orbmol-v2 \
  --charge 0 --spin 1 --steps 1000 --output results/md-orbmol
```

Use `--help` for precision, graph method, D3, timestep, temperature, seed and
other options. Each invocation needs a fresh output directory. Initial forces
and warmup steps are timed separately; warmup advances the trajectory, so the
default run executes 1,010 steps in total. The seed and initial structure are
the same across comparable runs, although trajectories may diverge due to
numerical differences. The reported initial temperature is not maintained:
this is NVE, not a thermostatted simulation. Direct-force models need not
conserve energy. Check energy drift and choose a physically appropriate model,
input and timestep before interpreting simulation results.

`metadata.json` records the configuration and GPU; `blocks.csv` stores
synchronized timing per block; `summary.json` reports startup, measured
throughput, simulated ns/day, peak allocated GPU memory and energy change; and
`md-performance.png` plots block latency and throughput. Block timings include
ASE integration, graph construction, model evaluation and host transfers, but
exclude file output between blocks, warmup and startup. They do not include
trajectory writing, thermostatting or other production workflow overhead.
Compilation can also recur if input shapes or guards change. The peak is the
absolute PyTorch allocated memory during measured steps, excluding other CUDA
allocations and startup/warmup peaks. The energy change is a diagnostic, not an
accuracy or stability certification.

## Inference measurements and plots

All measurements are synchronized wall-clock time, not CUDA-event kernel
time. `graph` constructs a batched graph from ASE inputs; `predict` runs on a
preconstructed graph; `end-to-end` constructs a graph and predicts;
`ase` performs a **sequential** force calculation for each system with ASE's
cache reset; and `torchsim` runs one batched TorchSim model call on a
preconstructed state. The latter four request the model's normal predictions,
including forces and any supported stress. Work and output transfer differ
between interfaces, so compare their latency with that caveat. This is inference
profiling, not an accuracy, optimization, MD, finetuning, or NVALCHEMI Toolkit
dynamics benchmark.

The first call is recorded separately and can include lazy compilation; it is
not a clean compile-time measurement because previous cases can populate caches.
The median, mean, range, sample standard deviation and individual samples
exclude the first call and warmups. Throughput is total atoms per batch divided
by median latency. Peak allocated GPU memory is the absolute PyTorch allocator
peak during measured calls, including live model and preconstructed inputs; it
does not include all CUDA allocations or capture compilation/warmup peaks.
Compilation and D3 are controlled together for the D3 kernel; the model and
graph-construction backends may have their own caches. No `inference_mode` is
forced because conservative models need autograd for forces.

The plot script reads successful rows and writes latency, throughput, and memory
PNGs. `--compare` varies one selected dimension while holding all other
configuration dimensions fixed in separate plots. The x-axis is atoms per
system, so batch size is held fixed unless it is the comparison dimension.
For reproducible performance comparisons, use the same GPU, versions, input,
warmup and iteration counts, and record relevant GPU clock/power settings.
