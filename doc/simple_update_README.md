# `simple_update.h` Usage

This document explains how to use [`simple_update.h`](C:/Users/86152/Desktop/claude/iPEPS/src/simple_update.h).

## Purpose

[`simple_update.h`](C:/Users/86152/Desktop/claude/iPEPS/src/simple_update.h) implements a header-only simple-update routine for the honeycomb iPEPS state.

It provides:

- one-bond update on the `X` bond
- bond rotation helpers for `Y` and `Z`
- a full sweep `X -> Y -> Z`

The file is intentionally model-independent. It only needs:

- the input tensors `T_A`, `T_B`
- three bond weights `lambda_a`, `lambda_b`, `lambda_c`
- three evolution gates

## Tensor Convention

The current implementation assumes:

### Site tensors

```text
T_A = [m(IN:0), a(IN:1),  b(IN:2),  c(IN:3)]
T_B = [m(IN:0), a(OUT:1), b(OUT:2), c(OUT:3)]
```

### Evolution gate

```text
gate = [m'A(IN:0), m'B(IN:1), mA(OUT:2), mB(OUT:3)]
```

This means:

- gate axes `2,3` contract with the old physical legs
- gate axes `0,1` become the new physical legs

### Bond weights

Each bond weight is a rank-2 diagonal tensor:

```text
lambda_dir = [IN:0, OUT:1]
```

The current code uses:

- `lambda_a` for `X`
- `lambda_b` for `Y`
- `lambda_c` for `Z`

## Main Entry Points

The most important functions are:

- [`SimpleUpdateBond(...)`](C:/Users/86152/Desktop/claude/iPEPS/src/simple_update.h)
- [`SimpleUpdateSweep(...)`](C:/Users/86152/Desktop/claude/iPEPS/src/simple_update.h)

In practice, most users should call `SimpleUpdateSweep(...)`.

## `SimpleUpdateBond(...)`

Use this when you want to update one active bond only.

Call pattern:

```cpp
SimpleUpdateBond(
    T_A,
    T_B,
    gate_x,
    lambda_a,
    lambda_b,
    lambda_c,
    Dmin,
    Dmax,
    trunc_err);
```

Here:

- `lambda_a` is the active bond
- `lambda_b` and `lambda_c` are the passive bonds

The function updates in place:

- `T_A`
- `T_B`
- `lambda_a`

## `SimpleUpdateSweep(...)`

This is the standard entry point for one full honeycomb sweep.

Call pattern:

```cpp
SimpleUpdateSweep(
    T_A,
    T_B,
    gate_x,
    gate_y,
    gate_z,
    lambda_a,
    lambda_b,
    lambda_c,
    Dmin,
    Dmax,
    trunc_err);
```

Internally it performs:

1. `X` bond update
2. rotate legs and do `Y` bond update
3. rotate legs and do `Z` bond update

## Minimal Initialization

A minimal setup usually looks like this:

```cpp
#include "hamiltonian.h"
#include "simple_update.h"

using namespace honeycomb_ipeps;

Tensor MakeUnitDiagonalTensor(const IndexT &left, const IndexT &right, size_t dim) {
  Tensor lambda({left, right});
  lambda.Fill(QNT(0), ElemT(0.0, 0.0));
  for (size_t i = 0; i < dim; ++i) {
    lambda.SetElem({i, i}, ElemT(1.0, 0.0));
  }
  return lambda;
}

int main() {
  const double delta = 20.0;
  const double mu = 43.0;
  const size_t bond_dim = 6;
  const double trunc_err = 1e-12;

  Hamiltonian ham(delta, mu);

  QNSctT even_sct(QNT(0), bond_dim / 2);
  QNSctT odd_sct(QNT(1), bond_dim / 2);
  IndexT virt_in({even_sct, odd_sct}, TenIndexDirType::IN);
  IndexT virt_out({even_sct, odd_sct}, TenIndexDirType::OUT);

  Tensor T_A({ham.PhysIndexIn(), virt_in, virt_in, virt_in});
  Tensor T_B({ham.PhysIndexIn(), virt_out, virt_out, virt_out});
  T_A.Random(QNT(0));
  T_B.Random(QNT(0));
  T_A.QuasiNormalize();
  T_B.QuasiNormalize();

  Tensor lambda_a = MakeUnitDiagonalTensor(virt_in, virt_out, bond_dim);
  Tensor lambda_b = MakeUnitDiagonalTensor(virt_in, virt_out, bond_dim);
  Tensor lambda_c = MakeUnitDiagonalTensor(virt_in, virt_out, bond_dim);

  Tensor gate_x = ham.EvolutionGate(BondDir::X, 1e-2);
  Tensor gate_y = ham.EvolutionGate(BondDir::Y, 1e-2);
  Tensor gate_z = ham.EvolutionGate(BondDir::Z, 1e-2);

  SimpleUpdateSweep(
      T_A, T_B,
      gate_x, gate_y, gate_z,
      lambda_a, lambda_b, lambda_c,
      bond_dim, bond_dim, trunc_err);

  return 0;
}
```

## Typical Ground-State Loop

The common workflow is:

1. initialize `T_A`, `T_B`
2. initialize `lambda_a/b/c` as identity
3. choose `epsilon`
4. build `gate_x/y/z`
5. call `SimpleUpdateSweep(...)`
6. monitor the change of the three diagonal bond weights
7. reduce `epsilon` and continue

This is exactly how the current driver in [`main.cpp`](C:/Users/86152/Desktop/claude/iPEPS/src/main.cpp) is organized.

## Output Convention After Update

After one bond update, the active bond direction of `T_A` and `T_B` is flipped by the SVD split. This is expected in the current implementation.

The full sweep logic is already written to remain self-consistent across `X/Y/Z`, so if you use `SimpleUpdateSweep(...)` directly, you do not need to manage these flips manually.

## Rotation Helpers

The file also provides:

- `RotateLegsForY(...)`
- `RotateLegsBackY(...)`
- `RotateLegsForZ(...)`
- `RotateLegsBackZ(...)`

These are already used inside `SimpleUpdateSweep(...)`. In most cases you should not call them directly unless you are debugging a single bond direction.

## Practical Notes

- `bond_dim` should be even in the current fZ2 setup.
- The usual choice is `Dmin = Dmax = bond_dim` for simple update.
- The code uses TensorToolKit SVD directly and stores the updated singular spectrum back into the active `lambda`.
- For convergence checks, monitor the diagonal entries of `lambda_a/b/c`, not the raw tensor entries of `T_A/T_B`.

## Where To Go Next

After simple update converges, the usual next step is:

1. call [`InitializeDoubleLayer(...)`](C:/Users/86152/Desktop/claude/iPEPS/src/trg_core.h)
2. run [`RunEnvironmentRG(...)`](C:/Users/86152/Desktop/claude/iPEPS/src/environment.h)
3. perform impurity measurements via [`impurity_trg.h`](C:/Users/86152/Desktop/claude/iPEPS/src/impurity_trg.h)
