# `ising_ctmrg_benchmark.cpp` Usage

This document describes how to run
[`src/CTMRG/ising_ctmrg_benchmark.cpp`](../src/CTMRG/ising_ctmrg_benchmark.cpp).

The executable benchmarks the asymmetric CTMRG implementation on the square
lattice classical Ising tensor and compares the CTMRG free energy with the
Onsager exact result.

## Build

From the repository root:

```bash
cmake --build build --target ctmrg_ising_benchmark
```

The executable is expected at:

```text
build/ctmrg_ising_benchmark
```

## Basic Run

```bash
./build/ctmrg_ising_benchmark
```

Default parameters:

```text
beta=0.4
J=1.0
chi=2
sweeps=4
exact_grid=300
trunc_err=1e-12
projector_svd_reltol=1e-8
pseudoinverse_cutoff=0
convergence_tol=1e-10
max_abs_error=0.1
init_seed=0x43544d5247495349
```

## Command-Line Parameters

### Physical parameters

```text
--beta B
```

Sets inverse temperature. For the square-lattice Ising model with `J=1`, the
critical value is approximately:

```text
beta_c = 0.440686793509771
```

```text
--J J
```

Sets the Ising coupling. The benchmark constructs the tensor using
`k = beta * J`.

### CTMRG parameters

```text
--chi CHI
```

Sets the target CTMRG environment bond dimension. Internally this is passed as:

```text
options.Dmax = chi
options.Dmin = 1
```

```text
--sweeps N
```

Sets the maximum number of full directional sweeps. One sweep uses:

```text
Up -> Left -> Down -> Right
```

```text
--trunc-err EPS
```

TensorToolkit SVD truncation error passed into the CTMRG projector SVD.

```text
--projector-svd-reltol EPS
```

Relative cutoff used when forming the projector factor `sigma^{-1/2}`.

```text
--pseudoinverse-cutoff EPS
```

Absolute cutoff used together with `--projector-svd-reltol` when forming
`sigma^{-1/2}`.

```text
--convergence-tol EPS
```

Stops after sweep `> 1` when the relative change of the CTMRG normalization
free-energy estimator is below this threshold.

Use:

```text
--convergence-tol 0
```

to force exactly `--sweeps` sweeps, which is useful for sweep-dependence
benchmarks.

### Exact-solution and check parameters

```text
--exact-grid N
```

Controls the numerical grid used for the Onsager free-energy integral. Larger
values give a more accurate reference at higher runtime cost.

```text
--max-abs-error EPS
```

If checking is enabled, the program exits with code `2` when:

```text
abs(ctmrg_free_energy - exact_free_energy) > EPS
```

```text
--no-check
```

Disables the `--max-abs-error` failure check. This is recommended for parameter
scans where some early-sweep or small-`chi` points are expected to be inaccurate.

### Initial condition and logging

```text
--init-seed SEED
```

Sets the deterministic signed random initial environment. The seed accepts
decimal or `0x...` notation.

Use the same `--init-seed` when comparing different programs or branches.

```text
--verbose
```

Prints move-by-move tensor shapes and per-sweep diagnostics.

```text
--help
```

Prints the executable usage line.

## Output Fields

Important fields printed at the end:

```text
sweeps_done
ctmrg_free_energy
ctmrg_minus_beta_free_energy
local_ratio_free_energy
exact_free_energy
abs_error
rel_error
last_relative_change
```

The preferred benchmark estimator is:

```text
ctmrg_free_energy
```

It is computed from the CTMRG moved-edge normalization scales collected during
the last sweep:

```text
-beta f ~= (log s_up + log s_left + log s_down + log s_right) / 4
```

`local_ratio_free_energy` is kept as a diagnostic based on contracting the
final environment with the Ising tensor and identity tensor. It is not the
primary estimator for the current benchmark comparisons.

## Example Runs

### Smoke test away from the critical point

```bash
./build/ctmrg_ising_benchmark \
  --beta 0.4 \
  --chi 8 \
  --sweeps 100 \
  --exact-grid 1000
```

### Critical-point run with fixed sweep count

```bash
./build/ctmrg_ising_benchmark \
  --beta 0.44068679350977147 \
  --chi 16 \
  --sweeps 1000 \
  --exact-grid 1000 \
  --convergence-tol 0 \
  --no-check
```

### Benchmark one percent away from criticality

Low-temperature side:

```bash
./build/ctmrg_ising_benchmark \
  --beta 0.44509366144486917 \
  --chi 32 \
  --sweeps 2000 \
  --exact-grid 1000 \
  --convergence-tol 0 \
  --no-check
```

High-temperature side:

```bash
./build/ctmrg_ising_benchmark \
  --beta 0.43627992557467377 \
  --chi 32 \
  --sweeps 2000 \
  --exact-grid 1000 \
  --convergence-tol 0 \
  --no-check
```

### Numerical-stability scan

```bash
./build/ctmrg_ising_benchmark \
  --beta 0.44068679350977147 \
  --chi 8 \
  --sweeps 500 \
  --trunc-err 1e-16 \
  --projector-svd-reltol 1e-8 \
  --pseudoinverse-cutoff 5e-8 \
  --exact-grid 1000 \
  --convergence-tol 0 \
  --no-check
```

## Suggested Parameter Scans

For sweep convergence at fixed `chi`:

```text
chi = 8 or 16
sweeps = 1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000
convergence_tol = 0
```

For `chi` dependence:

```text
chi = 2, 4, 8, 16, 32
sweeps = 500 to 2000 near beta_c
exact_grid = 1000
```

For branch-to-branch or C++/Python comparisons:

```text
same beta
same J
same chi
same sweeps
same init_seed
same truncation and cutoff parameters
convergence_tol = 0
```
