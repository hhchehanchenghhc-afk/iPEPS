# `TRG` Usage

This document gives a practical usage guide for the TRG-related part of the project.

The current TRG implementation is split across:

- [`trg_core.h`](C:/Users/86152/Desktop/claude/iPEPS/src/trg_core.h)
- [`environment.h`](C:/Users/86152/Desktop/claude/iPEPS/src/environment.h)
- [`impurity_operator.h`](C:/Users/86152/Desktop/claude/iPEPS/src/impurity_operator.h)
- [`impurity_trg.h`](C:/Users/86152/Desktop/claude/iPEPS/src/impurity_trg.h)

If you only want the lowest-level leg-order notes, see:

- [`trg_core_README.md`](C:/Users/86152/Desktop/claude/iPEPS/src/trg_core_README.md)
- [`environment_README.md`](C:/Users/86152/Desktop/claude/iPEPS/src/environment_README.md)

This file focuses on how to use the TRG stack.

## Overview

The current workflow is:

1. start from converged simple-update tensors `T_A`, `T_B`, `lambda_a`, `lambda_b`, `lambda_c`
2. build the double-layer environment tensors by `InitializeDoubleLayer(...)`
3. run environment TRG by `RunEnvironmentRG(...)`
4. for a physical observable, build a two-site operator
5. initialize the impurity tensor and run impurity TRG
6. contract impurity and environment final tensors to get the observable

## Layered Structure

### 1. `trg_core.h`

This is the low-level TRG core. It contains:

- double-layer initialization
- bond-weight initialization
- `DeformA/B/C`
- `CoarseGrain`
- normalization helpers

You usually do not call every low-level function manually unless you are debugging the algorithm.

### 2. `environment.h`

This is the driver for denominator TRG.

It:

- runs the ordinary environment flow
- writes step data to disk
- supports checkpoint restart

### 3. `impurity_operator.h`

This converts a user-facing observable specification into a two-site physical operator.

### 4. `impurity_trg.h`

This is the numerator TRG driver.

It:

- builds the impurity on the first RG step
- reuses saved environment data on later steps
- supports checkpoint restart

## Input From Simple Update

TRG starts from the converged single-layer iPEPS state:

```text
T_A
T_B
lambda_a
lambda_b
lambda_c
```

The expected single-layer tensor order is:

```text
T_A = [phys, a, b, c]
T_B = [phys, a, b, c]
```

The three `lambda` tensors are diagonal bond weights.

## Step 1: Initialize Double Layer

Use:

```cpp
auto init = InitializeDoubleLayer(
    T_A, T_B,
    lambda_a, lambda_b, lambda_c);
```

This returns a [`DoubleLayerInitialization`](C:/Users/86152/Desktop/claude/iPEPS/src/trg_core.h) object containing:

- `A`
- `B`
- `lambda_a`
- `lambda_b`
- `lambda_c`

Current convention:

- `A` and `B` are rank-3 double-layer tensors
- their leg order is `[a, b, c]`
- they already absorb `sqrt(lambda_a)`, `sqrt(lambda_b)`, `sqrt(lambda_c)`

So after initialization, the double-layer network can be represented directly by `A/B`.

## Step 2: Run Environment TRG

The standard environment entry point is:

```cpp
EnvironmentOptions env_opt;
env_opt.total_steps = 6;
env_opt.Dmin = 1;
env_opt.Dmax = 44;
env_opt.trunc_err = 1e-12;
env_opt.io.root_dir = "C:/path/to/output/environment";

auto env_state = RunEnvironmentRG(init, env_opt);
```

This computes the denominator network.

At the same time it saves:

- `scale`
- `lambda_a/b/c`
- six deformed rank-3 tensors

for every RG step.

These saved files are later reused by impurity TRG.

## Step 3: Build a Two-Site Operator

For impurity measurement, use [`impurity_operator.h`](C:/Users/86152/Desktop/claude/iPEPS/src/impurity_operator.h).

Example:

```cpp
auto op = MakeTwoSiteOperator("Nh", "Id", "X");
```

This creates a two-site operator on the `X` bond.

Supported single-site operator names are:

- `Id`
- `Cpu`
- `Cmu`
- `Cpd`
- `Cmd`
- `Sp`
- `Sm`
- `Sx`
- `Sy`
- `Sz`
- `Nh`

Bond direction aliases:

- `A` or `X`
- `B` or `Y`
- `C` or `Z`

The produced two-site operator order is:

```text
[m'A(IN:0), m'B(IN:1), mA(OUT:2), mB(OUT:3)]
```

This matches the current impurity initialization code.

## Step 4: Run the First Impurity RG Step

The first impurity step is special because the impurity initialization is fused with the first RG step.

Use:

```cpp
const auto env_step1 = LoadEnvironmentStepArtifacts(env_opt.io, 1);

auto first = RunImpurityFirstStep(
    T_A, T_B,
    lambda_a, lambda_b, lambda_c,
    op,
    env_step1,
    env_opt.Dmin,
    env_opt.Dmax,
    env_opt.trunc_err);
```

This call:

1. builds the single-layer two-site wavefunction `phi`
2. contracts `phi`, `op_ab`, `phi.dag()`
3. builds the impurity `theta`
4. performs the first deform on the active bond
5. combines it with the ordinary environment deform tensors from step 1

The returned state already corresponds to RG step 1.

## Step 5: Continue Impurity RG

Use:

```cpp
ImpurityIOOptions imp_io;
imp_io.root_dir = "C:/path/to/output/impurity_energy_x";

auto impurity_state = RunImpurityRG(
    first,
    imp_io,
    env_opt.io,
    env_opt.total_steps,
    env_opt.Dmin,
    env_opt.Dmax,
    env_opt.trunc_err);
```

This continues the numerator TRG from step 2 to the requested final step.

The code automatically reads the environment step data from disk.

## Step 6: Final Contraction

At the end:

- denominator comes from the final environment state
- numerator comes from the final impurity state

The current driver uses:

```cpp
ElemT denominator = ContractScalarNetwork(env_state.A, env_state.B);
ElemT numerator = ContractScalarNetwork(impurity_state.A, impurity_state.B);
ElemT value = numerator / denominator;
```

This is the pattern used in [`main.cpp`](C:/Users/86152/Desktop/claude/iPEPS/src/main.cpp).

## Minimal Full Example

```cpp
auto init = InitializeDoubleLayer(
    su.T_A, su.T_B,
    su.lambda_a, su.lambda_b, su.lambda_c);

EnvironmentOptions env_opt;
env_opt.total_steps = 6;
env_opt.Dmin = 1;
env_opt.Dmax = 44;
env_opt.trunc_err = 1e-12;
env_opt.io.root_dir = output_dir / "environment";

auto env_state = RunEnvironmentRG(init, env_opt);
auto env_step1 = LoadEnvironmentStepArtifacts(env_opt.io, 1);

auto op = MakeTwoSiteOperator("Nh", "Id", "X");

auto first = RunImpurityFirstStep(
    su.T_A, su.T_B,
    su.lambda_a, su.lambda_b, su.lambda_c,
    op, env_step1,
    env_opt.Dmin, env_opt.Dmax, env_opt.trunc_err);

ImpurityIOOptions imp_io;
imp_io.root_dir = output_dir / "impurity_hole_a";

auto impurity_state = RunImpurityRG(
    first, imp_io, env_opt.io,
    env_opt.total_steps,
    env_opt.Dmin, env_opt.Dmax, env_opt.trunc_err);

ElemT denominator = ContractScalarNetwork(env_state.A, env_state.B);
ElemT numerator = ContractScalarNetwork(impurity_state.A, impurity_state.B);
ElemT observable = numerator / denominator;
```

## Disk Layout

### Environment

The environment driver writes:

```text
root_dir/
  checkpoint/
  steps/
    step_000001/
    step_000002/
    ...
```

Each step stores:

- `scale`
- `lambda_a/b/c`
- `deform_a_left/right`
- `deform_b_left/right`
- `deform_c_left/right`

### Impurity

The impurity driver uses a similar layout:

```text
root_dir/
  checkpoint/
  steps/
    step_000001/
    step_000002/
    ...
```

Each step stores the active-bond impurity deform data plus the corresponding weights.

## Restart Behavior

Both environment and impurity support restart.

This means:

- if a checkpoint exists, the code resumes automatically
- if you change model parameters, bond dimension, or observable, use a new output directory

That is the safest way to avoid mixing old and new data.

## Recommended Usage Patterns

### Ground-state energy

Use the two-site bond Hamiltonian as impurity operator on `X`, `Y`, `Z`, then sum them.

This is exactly what the current driver in [`main.cpp`](C:/Users/86152/Desktop/claude/iPEPS/src/main.cpp) does.

### Hole density

Use:

- `("Nh", "Id", "X")`
- `("Id", "Nh", "X")`

and average the two values.

### Custom two-site observable

Use [`MakeTwoSiteOperator(...)`](C:/Users/86152/Desktop/claude/iPEPS/src/impurity_operator.h), then feed it into impurity TRG.

## Practical Notes

- `trg_steps` must be at least `1`.
- `Dmin <= Dmax` must hold.
- The current TRG implementation relies heavily on correct leg order. If results look wrong, check the conventions in [`trg_core_README.md`](C:/Users/86152/Desktop/claude/iPEPS/src/trg_core_README.md).
- The saved `scale` is part of the environment trajectory and should be reused consistently by impurity TRG.
