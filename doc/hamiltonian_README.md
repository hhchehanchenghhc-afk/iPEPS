# `hamiltonian.h` Usage

This document explains how to use [`hamiltonian.h`](C:/Users/86152/Desktop/claude/iPEPS/src/hamiltonian.h).

## Purpose

[`Hamiltonian`](C:/Users/86152/Desktop/claude/iPEPS/src/hamiltonian.h) provides:

- physical-site indices
- one-site operators
- two-site bond Hamiltonians on `X/Y/Z`
- imaginary-time evolution gates `exp(-epsilon H_bond)`

It is designed to be the model-dependent input layer for the rest of the code.

## Physical Basis

The local physical basis is

- `0 -> |up>`
- `1 -> |down>`
- `2 -> |hole>`

The physical Hilbert space dimension is

```cpp
Hamiltonian::kPhysDim == 3
```

## Index Convention

The physical indices are fZ2-symmetric:

- `PhysIndexIn()` is an `IN` index
- `PhysIndexOut()` is an `OUT` index

One-site operators use the order

```text
[m'(IN:0), m(OUT:1)]
```

Two-site bond operators and evolution gates use the order

```text
[m'A(IN:0), m'B(IN:1), mA(OUT:2), mB(OUT:3)]
```

This is the same order expected by the current simple-update code.

## Constructing the Model

Create the model with the two scalar parameters:

```cpp
#include "hamiltonian.h"

using namespace honeycomb_ipeps;

Hamiltonian ham(delta, mu);
```

Here:

- `delta` controls the hopping term
- `mu` controls the chemical-potential term

## Available One-Site Operators

[`Hamiltonian`](C:/Users/86152/Desktop/claude/iPEPS/src/hamiltonian.h) provides:

- `Id()`
- `Cpu()`
- `Cmu()`
- `Cpd()`
- `Cmd()`
- `Sp()`
- `Sm()`
- `Sx()`
- `Sy()`
- `Sz()`
- `Nh()`

All of them are rank-2 `Tensor` objects with the index order

```text
[m'(IN), m(OUT)]
```

Example:

```cpp
const Tensor &sz = ham.Sz();
const Tensor &nh = ham.Nh();
```

## Bond Directions

The model defines

```cpp
enum class BondDir { X, Y, Z };
```

These are the three honeycomb bond directions used consistently by:

- [`hamiltonian.h`](C:/Users/86152/Desktop/claude/iPEPS/src/hamiltonian.h)
- [`simple_update.h`](C:/Users/86152/Desktop/claude/iPEPS/src/simple_update.h)
- [`trg_core.h`](C:/Users/86152/Desktop/claude/iPEPS/src/trg_core.h)
- [`impurity_operator.h`](C:/Users/86152/Desktop/claude/iPEPS/src/impurity_operator.h)

## Bond Hamiltonian

Use

```cpp
Tensor Hx = ham.BondHamiltonian(BondDir::X);
Tensor Hy = ham.BondHamiltonian(BondDir::Y);
Tensor Hz = ham.BondHamiltonian(BondDir::Z);
```

Each returned tensor is rank-4 with the order

```text
[m'A(IN), m'B(IN), mA(OUT), mB(OUT)]
```

This object is suitable for:

- checking the local two-site model term
- impurity TRG measurements of bond energy

## Evolution Gate

Use

```cpp
Tensor gate_x = ham.EvolutionGate(BondDir::X, epsilon);
Tensor gate_y = ham.EvolutionGate(BondDir::Y, epsilon);
Tensor gate_z = ham.EvolutionGate(BondDir::Z, epsilon);
```

The returned gate has the same leg order as `BondHamiltonian`:

```text
[m'A(IN), m'B(IN), mA(OUT), mB(OUT)]
```

In the current codebase, this is the object fed into simple update.

## Minimal Example

```cpp
#include "hamiltonian.h"

using namespace honeycomb_ipeps;

int main() {
  const double delta = 20.0;
  const double mu = 43.0;
  const double epsilon = 1e-2;

  Hamiltonian ham(delta, mu);

  Tensor gate_x = ham.EvolutionGate(BondDir::X, epsilon);
  Tensor Hx = ham.BondHamiltonian(BondDir::X);
  const Tensor &nh = ham.Nh();

  return 0;
}
```

## Typical Role in the Full Workflow

The usual calling order is:

1. Construct [`Hamiltonian`](C:/Users/86152/Desktop/claude/iPEPS/src/hamiltonian.h)
2. Build `gate_x/gate_y/gate_z` by `EvolutionGate(...)`
3. Run [`SimpleUpdateSweep(...)`](C:/Users/86152/Desktop/claude/iPEPS/src/simple_update.h)
4. For measurements, use `BondHamiltonian(...)` or one-site operators as impurity input

## Notes

- `EvolutionGate(...)` internally diagonalizes the dense two-site Hamiltonian and builds `exp(-epsilon H)`.
- `BondHamiltonian(...)` and `EvolutionGate(...)` both return fZ2-compatible tensors.
- If you only need a model-independent operator-input path for impurity measurement, see [`impurity_operator.h`](C:/Users/86152/Desktop/claude/iPEPS/src/impurity_operator.h).
