# `AsymCTMRG.h` Technical Notes

This document describes the current asymmetric CTMRG implementation in
[`src/CTMRG/AsymCTMRG.h`](../src/CTMRG/AsymCTMRG.h).

The header is a low-level, header-only implementation of the directional
asymmetric CTMRG move used by the benchmark driver. It follows the asymmetric
CTMRG review in Fishman, White, and Stoudenmire, Sec. III B 2, with the
production projector path matched to the generic 4x4 projector construction in
`peps-torch`.

## Tensor Convention

The central local tensor is always ordered as:

```text
T = [up, right, down, left]
```

The environment is stored as eight tensors:

```text
C_lu -- A_u -- C_ur
  |            |
A_l     T     A_r
  |            |
C_dl -- A_d -- C_rd
```

with the following leg order:

```text
A_u  = [left, down-to-T, right]
A_r  = [up, left-to-T, down]
A_d  = [left, up-to-T, right]
A_l  = [up, right-to-T, down]
C_lu = [right, down]
C_ur = [down, left]
C_rd = [left, up]
C_dl = [up, right]
```

These index orders are correctness-critical. The rotated move wrappers convert
other directions into this left-move frame, reuse the left-move code, and rotate
only `next_env` back to the caller frame.

## Main Data Types

### `CTMRGDirection`

Directional enum:

```cpp
enum class CTMRGDirection { Left, Up, Right, Down };
```

Use `CTMRGDirectionName(direction)` for human-readable logging.

### `AsymCTMRGMoveOptions<RealT>`

Controls projector truncation and numerical cutoffs:

```cpp
size_t Dmin = 1;
size_t Dmax = 1;
double trunc_err = 0.0;
RealT projector_svd_reltol = 1e-8;
RealT pseudoinverse_cutoff = 1e-12;
RealT normalization_eps = 1e-30;
```

`Dmax` is the requested CTMRG environment bond dimension. In normal CTMRG use,
set `Dmax = chi`. `trunc_err` is passed to TensorToolkit SVD. The generic 4x4
projector path uses `projector_svd_reltol` and `pseudoinverse_cutoff` when
forming `sigma^{-1/2}`.

### `AsymCTMRGEnvironment<TensorT>`

Stores the eight boundary tensors in the order shown above:

```cpp
C_lu, A_u, C_ur, A_r, C_rd, A_d, C_dl, A_l
```

The header does not normalize the full environment globally after every move.
Callers should normalize the updated boundary tensors and keep the
normalization factors if they are needed for observables or free energy.

### `AsymCTMRGMoveResult<TensorT, RealTensorT>`

Returned by every move:

```cpp
next_env    // updated environment
projectors  // P and Pinv used by the move
workspace   // diagnostic intermediate tensors
```

For rotated moves, `next_env` is in the caller frame, while `projectors` and
`workspace` remain in the internal left-move frame.

## Projector Construction Functions

### `BuildTopLeftForProjector(...)`

Builds the left part of the upper half-system contraction from
`C_lu`, `A_u`, `A_l`, and `T`.

Output order:

```text
[A_l.down, A_u.right, T.right, T.down]
```

This is a helper for the half-system builders.

### `BuildTopHalfForProjector(...)`

Builds the full upper half-system matrix used by the left-move projector.

Inputs:

```cpp
C_lu, A_u, C_ur, A_r, A_l, T
```

Output order:

```text
[left-env, left-center, right-env, right-center]
```

The exact labels in code comments are:

```text
[AL T AR T]
```

### `BuildBottomHalfForProjector(...)`

Builds the lower half-system by transposing the bottom tensors into the same
frame as `BuildTopHalfForProjector(...)`.

Inputs:

```cpp
C_dl, A_d, C_rd, A_r, A_l, T
```

The output has the same structural order as `top_half`, but represents the
bottom half.

### `QRStepforProjector(...)`

Implements the Eq. (28)-style QR decomposition of `top_half` and
`bottom_half`.

This function is currently kept as a reference/debug path. The production left
move does not call it.

### `A5SVDStepforProjector(...)`

Implements the Appendix A Eq. (A5)-style replacement of QR by SVD for the two
half-system matrices. It keeps the same downstream layout as
`QRStepforProjector(...)`.

This is also a comparison/debug path rather than the production path used by
`AsymCTMRGLeftMove(...)`.

### `SVDStepforProjector(...)`

Implements the Eq. (29)-style biorthogonalization SVD for the legacy QR/SVD
projector route:

```text
overlap = R_d * R_tu^T = [chi_d, chi_tu]
```

Stored outputs:

```text
W_l     = [chi_d,  chi_l]
sigma_l = [chi_l,  chi_l]
Q_l     = [chi_tu, chi_l]
```

`sigma_l` stores the square root of the TensorToolkit SVD diagonal returned by
this path, matching the later Eq. (30)-(31) use.

### `BuildProjectorFromR(...)`

Builds `P_l` and `Pinv_l` from the legacy `R_tu`, `R_d`, `W_l`, `sigma_l`,
and `Q_l` intermediates.

Outputs:

```text
P_l    = [left_pair_0, left_pair_1, chi_l]
Pinv_l = [left_pair_0, left_pair_1, chi_l_dual]
```

This function is kept for the Eq. (28)-(31) route and is not the production
projector path at the moment.

### `BuildPepsTorchGeneric4x4ProjectorsFromHalves(...)`

This is the production projector builder used by `AsymCTMRGLeftMove(...)`.

It follows the generic 4x4 construction:

```text
M = top_half^T * bottom_half
M = U * S * V^dag
P    = top_half    * conj(U) * S^{-1/2}
Pinv = bottom_half * V       * S^{-1/2}
```

In the local left-move notation:

```text
P_l    is used on the lower side of the updated boundary
Pinv_l is used on the upper side of the updated boundary
```

The SVD is truncated with `options.Dmax` and `options.trunc_err`, and
`S^{-1/2}` is filtered using `options.projector_svd_reltol` and
`options.pseudoinverse_cutoff`.

## Update Functions

### `AsymCTMRGDualIndexCopy(tensor)`

Returns a copy with dualized index directions while preserving the tensor data.
Internally it calls `Dag()` and then conjugates the block-sparse data again to
cancel the data conjugation.

This is a low-level helper for experiments that need to flip only index
directions. The current generic 4x4 left-move update does not use it, because
the projectors already carry the correct dual directions for the edge update.

### `UpdateTopCornerForLeftMove(...)`

Implements the top corner update:

```text
C'_LU = C_LU * A_U * Pinv_L
```

Output order:

```text
C_lu_new = [A_u.right, chi_top]
```

### `UpdateLeftEdgeForLeftMove(...)`

Implements the left edge update:

```text
A'_L = A_L * T * P_L * Pinv_L
```

The current edge update uses:

```text
P_l    on the top projector leg
Pinv_l on the bottom projector leg
```

Output order:

```text
A_l_new = [chi_top, T.right, chi_bottom]
```

### `UpdateBottomCornerForLeftMove(...)`

Implements the bottom corner update:

```text
C'_DL = C_DL * A_D * P_L
```

Output order:

```text
C_dl_new = [chi_bottom, A_d.right]
```

## Move Entry Points

### `AsymCTMRGLeftMove(...)`

This is the primitive move. It:

1. builds `top_half` and `bottom_half`
2. constructs projectors with `BuildPepsTorchGeneric4x4ProjectorsFromHalves`
3. updates `C_lu`, `A_l`, and `C_dl`
4. returns the updated environment and diagnostics

### `AsymCTMRGRightMove(...)`

Rotates the input by a half turn, calls `AsymCTMRGLeftMove(...)`, and rotates
`next_env` back.

### `AsymCTMRGUpMove(...)`

Rotates the input counterclockwise into the left-move frame, calls
`AsymCTMRGLeftMove(...)`, and rotates `next_env` clockwise back.

### `AsymCTMRGDownMove(...)`

Rotates the input clockwise into the left-move frame, calls
`AsymCTMRGLeftMove(...)`, and rotates `next_env` counterclockwise back.

### `AsymCTMRGMove(...)`

Direction-dispatch wrapper. This is the recommended public entry point for a
single directional move:

```cpp
auto move = ipeps::AsymCTMRGMove<Tensor, RealTensor>(
    direction,
    env,
    T,
    options);
env = move.next_env;
```

The caller chooses the sweep order. The Ising benchmark currently uses:

```text
Up -> Left -> Down -> Right
```

## Initialization Helpers

### `MakeUnitAsymCTMRGTensor(...)`

Builds a rank-2 or rank-3 identity-like tensor with the same indexes as the
prototype tensor.

### `MakeUnitAsymCTMRGEnvironment(...)`

Builds an identity-like environment from a prototype environment.

### `HasAsymCTMRGInitData(dir)`

Checks whether all eight serialized environment tensors are present:

```text
C_lu.tensor, A_u.tensor, C_ur.tensor, A_r.tensor,
C_rd.tensor, A_d.tensor, C_dl.tensor, A_l.tensor
```

### `InitializeAsymCTMRGEnvironment(dir, make_unit_env)`

Reads the eight tensors from `dir` when available. If any required file is
missing, it returns `make_unit_env()`.

## Minimal Calling Pattern

```cpp
using Tensor = qlten::QLTensor<qlten::QLTEN_Double, QNT>;
using RealTensor = qlten::QLTensor<qlten::QLTEN_Double, QNT>;

ipeps::AsymCTMRGEnvironment<Tensor> env = /* build or read environment */;
Tensor T = /* local tensor ordered as [up, right, down, left] */;

ipeps::AsymCTMRGMoveOptions<double> options;
options.Dmin = 1;
options.Dmax = chi;
options.trunc_err = trunc_err;
options.projector_svd_reltol = 1e-8;
options.pseudoinverse_cutoff = 0.0;

for (auto direction : {ipeps::CTMRGDirection::Up,
                       ipeps::CTMRGDirection::Left,
                       ipeps::CTMRGDirection::Down,
                       ipeps::CTMRGDirection::Right}) {
  auto move = ipeps::AsymCTMRGMove<Tensor, RealTensor>(
      direction, env, T, options);
  env = move.next_env;

  // Normalize the moved boundary here and keep log scales if needed.
}
```

## Practical Debugging Notes

- Check tensor shapes and index directions before inspecting values.
- `top_half` and `bottom_half` in the workspace are useful for projector
  debugging and for comparing against explicit contractions.
- `workspace.sigma_l` stores the singular spectrum from the production generic
  4x4 projector path when called through `AsymCTMRGLeftMove(...)`.
- For rotated moves, compare `next_env` in the caller frame, but compare
  projectors/workspace in the internal left-move frame.
- Environment normalization is intentionally external to this header, so free
  energy estimators should collect the normalization scales in the driver.
