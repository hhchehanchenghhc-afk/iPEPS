// simple_update.h — Header-only simple update for honeycomb iPEPS
//
// Independent of hamiltonian.h. Requires only qlten.
//
// ═══════════════════════════════════════════════════════════════════
// Index convention (ket = IN, bra = OUT)
// ═══════════════════════════════════════════════════════════════════
//
//   T_A (sublattice A):  |m⟩|a⟩|b⟩|c⟩
//       [m(IN:0), a(IN:1), b(IN:2), c(IN:3)]
//
//   T_B (sublattice B):  |m⟩⟨a|⟨b|⟨c|
//       [m(IN:0), a(OUT:1), b(OUT:2), c(OUT:3)]
//
//   Gate U = exp(−εH):   |m'A⟩|m'B⟩⟨mA|⟨mB|
//       [m'A(IN:0), m'B(IN:1), mA(OUT:2), mB(OUT:3)]
//       Positions 2,3 (OUT/bra) contract with old physical legs
//       Positions 0,1 (IN/ket)  remain as new physical legs
//
//   Bond weight λ (from SVD):  [IN:0, OUT:1]
//       λ(OUT:1) contracts with IN legs,  λ(IN:0) contracts with OUT legs
//
// ═══════════════════════════════════════════════════════════════════
// Honeycomb lattice bond directions:
//
//            b ╱ A ╲ c
//                │a          a-bond = x-direction
//            c ╱ B ╲ b       b-bond = y-direction
//                              c-bond = z-direction
// ═══════════════════════════════════════════════════════════════════

#ifndef HONEYCOMB_IPEPS_SIMPLE_UPDATE_H
#define HONEYCOMB_IPEPS_SIMPLE_UPDATE_H

#include "qlten/qlten.h"
#include "qlten/tensor_manipulation/ten_decomp/ten_svd.h"

#include <vector>
#include <cassert>
#include <cmath>
#include <algorithm>
#include <iostream>

namespace honeycomb_ipeps {

using namespace qlten;
using QNT    = special_qn::fZ2QN;
using ElemT  = QLTEN_Complex;
using Tensor = QLTensor<ElemT, QNT>;
using RealT = typename RealTypeTrait<ElemT>::type;
using RealTensor = QLTensor<RealT, QNT>;
inline size_t SimpleUpdateDiagAxisForTensorLeg(const Tensor &tensor, size_t axis) {
  const auto dir = tensor.GetIndex(axis).GetDir();
  assert(dir != TenIndexDirType::NDIR);
  return dir == TenIndexDirType::IN ? 1 : 0;
}

inline Tensor ContractDiagPreserveLegDir(
    const Tensor &tensor,
    size_t tensor_axis,
    const Tensor &diag) {
  Tensor out;
  const size_t diag_axis = SimpleUpdateDiagAxisForTensorLeg(tensor, tensor_axis);
  Contract(&tensor, std::vector<size_t>{tensor_axis},
           &diag, std::vector<size_t>{diag_axis}, &out);
  return out;
}

inline Tensor SimpleUpdateComplexifyRealDiagonal(const RealTensor &diag) {
  Tensor out({diag.GetIndex(0), diag.GetIndex(1)});
  out.Fill(QNT(0), ElemT(0.0, 0.0));
  const auto shape = diag.GetShape();
  assert(shape.size() == 2);
  assert(shape[0] == shape[1]);
  for (size_t i = 0; i < shape[0]; ++i) {
    out.SetElem({i, i}, ElemT(diag.GetElem({i, i}), 0.0));
  }
  return out;
}

inline Tensor SimpleUpdateDiagonalPowerTensor(
    const Tensor &diag,
    RealT exponent,
    double tolerance = 1e-15) {
  Tensor out({diag.GetIndex(0), diag.GetIndex(1)});
  out.Fill(QNT(0), ElemT(0.0, 0.0));
  const auto shape = diag.GetShape();
  assert(shape.size() == 2);
  assert(shape[0] == shape[1]);
  for (size_t i = 0; i < shape[0]; ++i) {
    const RealT value = std::abs(diag.GetElem({i, i}));
    RealT powered = 0.0;
    if (std::abs(exponent) <= tolerance) {
      powered = 1.0;
    } else if (exponent > 0.0 || value > tolerance) {
      powered = std::pow(value, exponent);
    }
    out.SetElem({i, i}, ElemT(powered, 0.0));
  }
  return out;
}

// ══════════════════════════════════════════════════════════════════
// SimpleUpdateBond — one bond update on the a-bond (x-direction)
// ══════════════════════════════════════════════════════════════════
//
// Input:
//   T_A:       [m(IN:0), a(IN:1),  b(IN:2),  c(IN:3)]
//   T_B:       [m(IN:0), a(OUT:1), b(OUT:2), c(OUT:3)]
//   gate:      [m'A(IN:0), m'B(IN:1), mA(OUT:2), mB(OUT:3)]
//   lambda_a:  [IN:0, OUT:1]   — weight on the active a-bond
//   lambda_b:  [IN:0, OUT:1]   — weight on passive b-bond
//   lambda_c:  [IN:0, OUT:1]   — weight on passive c-bond
//   bond_weight_k: BTRG-style passive gauge. Passive legs absorb
//                  lambda^((1-k)/2); k=-1 reproduces the old strategy.
//
// Output (modified in-place):
//   T_A:       [m(IN:0), a(OUT:1), b(IN:2), c(IN:3)]   ← a-dir flipped by SVD
//   T_B:       [m(IN:0), a(IN:1),  b(OUT:2), c(OUT:3)]  ← a-dir flipped by SVD
//   lambda_a:  [IN:0, OUT:1]   — updated bond weight (normalized)
//
inline void SimpleUpdateBond(
    Tensor &T_A,
    Tensor &T_B,
    const Tensor &gate,
    Tensor &lambda_a,
    const Tensor &lambda_b,
    const Tensor &lambda_c,
    size_t Dmin, size_t Dmax, double trunc_err,
    RealT bond_weight_k = static_cast<RealT>(-1.0))
{
  const RealT passive_weight_power =
      static_cast<RealT>(0.5) * (static_cast<RealT>(1.0) - bond_weight_k);
  const Tensor lambda_b_passive =
      SimpleUpdateDiagonalPowerTensor(lambda_b, passive_weight_power);
  const Tensor lambda_c_passive =
      SimpleUpdateDiagonalPowerTensor(lambda_c, passive_weight_power);

  // ────────────────────────────────────────────────────────────────
  // Step 1: Absorb λ_b^p into T_A on b-leg
  // ────────────────────────────────────────────────────────────────
  // T_A:    [m(IN:0), a(IN:1), b(IN:2),  c(IN:3)]
  // λ_b:   [IN:0, OUT:1]
  // Contract: T_A axis 2 (b, IN)  ←→  λ_b axis 1 (OUT)
  //   ✓ IN pairs with OUT (inverse match)
  // Result: non-contracted of T_A = {0,1,3} then λ_b = {0}
  // → TA1: [m(IN:0), a(IN:1), c(IN:2), b'(IN:3)]
  Tensor TA1 = ContractDiagPreserveLegDir(T_A, 2, lambda_b_passive);

  // ────────────────────────────────────────────────────────────────
  // Step 2: Absorb λ_c^p into TA1 on c-leg
  // ────────────────────────────────────────────────────────────────
  // TA1:   [m(IN:0), a(IN:1), c(IN:2), b'(IN:3)]
  // λ_c:   [IN:0, OUT:1]
  // Contract: TA1 axis 2 (c, IN)  ←→  λ_c axis 1 (OUT)
  // → TA2: [m(IN:0), a(IN:1), b'(IN:2), c'(IN:3)]
  Tensor TA2 = ContractDiagPreserveLegDir(TA1, 2, lambda_c_passive);

  // ────────────────────────────────────────────────────────────────
  // Step 3: Absorb λ_a into TA2 on a-leg
  // ────────────────────────────────────────────────────────────────
  // TA2:   [m(IN:0), a(IN:1), b'(IN:2), c'(IN:3)]
  // λ_a:   [IN:0, OUT:1]
  // Contract: TA2 axis 1 (a, IN)  ←→  λ_a axis 1 (OUT)
  // → TA3: [m(IN:0), b'(IN:1), c'(IN:2), a''(IN:3)]
  //   a'' inherits λ_a's IN(0) direction → IN
  Tensor TA3 = ContractDiagPreserveLegDir(TA2, 1, lambda_a);

  // ────────────────────────────────────────────────────────────────
  // Step 4: Absorb λ_b^p into T_B on b-leg
  // ────────────────────────────────────────────────────────────────
  // T_B:   [m(IN:0), a(OUT:1), b(OUT:2), c(OUT:3)]
  // λ_b:   [IN:0, OUT:1]
  // Contract: T_B axis 2 (b, OUT)  ←→  λ_b axis 0 (IN)
  //   ✓ OUT pairs with IN
  // → TB1: [m(IN:0), a(OUT:1), c(OUT:2), b'(OUT:3)]
  //   b' inherits λ_b's OUT(1) direction → OUT
  Tensor TB1 = ContractDiagPreserveLegDir(T_B, 2, lambda_b_passive);

  // ────────────────────────────────────────────────────────────────
  // Step 5: Absorb λ_c^p into TB1 on c-leg
  // ────────────────────────────────────────────────────────────────
  // TB1:   [m(IN:0), a(OUT:1), c(OUT:2), b'(OUT:3)]
  // λ_c:   [IN:0, OUT:1]
  // Contract: TB1 axis 2 (c, OUT)  ←→  λ_c axis 0 (IN)
  // → TB2: [m(IN:0), a(OUT:1), b'(OUT:2), c'(OUT:3)]
  Tensor TB2 = ContractDiagPreserveLegDir(TB1, 2, lambda_c_passive);

  // ────────────────────────────────────────────────────────────────
  // Step 6: Contract gate with TA3 on site A's physical index
  // ────────────────────────────────────────────────────────────────
  // gate:  [m'A(IN:0), m'B(IN:1), mA(OUT:2), mB(OUT:3)]
  // TA3:   [m(IN:0),   b'(IN:1),  c'(IN:2),  a''(IN:3)]
  // Contract: gate axis 2 (mA, OUT)  ←→  TA3 axis 0 (m, IN)
  //   ✓ OUT pairs with IN  →  old physical consumed, new physical survives
  // Result: non-contracted of gate = {0,1,3} then TA3 = {1,2,3}
  // → Phi: [m'A(IN:0), m'B(IN:1), mB(OUT:2), b'(IN:3), c'(IN:4), a''(IN:5)]
  Tensor Phi;
  Contract(&gate, std::vector<size_t>{2},
           &TA3,  std::vector<size_t>{0}, &Phi);

  // ────────────────────────────────────────────────────────────────
  // Step 7: Contract Phi with TB2 on a-bond + site B's physical
  // ────────────────────────────────────────────────────────────────
  // Phi:   [m'A(IN:0), m'B(IN:1), mB(OUT:2), b'(IN:3), c'(IN:4), a''(IN:5)]
  // TB2:   [m(IN:0),   a(OUT:1),  b'(OUT:2), c'(OUT:3)]
  //
  // Contractions:
  //   Phi axis 2 (mB, OUT) ←→ TB2 axis 0 (m, IN)    ✓ physical B
  //   Phi axis 5 (a'', IN) ←→ TB2 axis 1 (a, OUT)    ✓ a-bond
  //
  // Result: non-contracted of Phi = {0,1,3,4} then TB2 = {2,3}
  // → Theta: [m'A(IN:0), m'B(IN:1), bA(IN:2), cA(IN:3), bB(OUT:4), cB(OUT:5)]
  Tensor Theta;
  Contract(&Phi, &TB2, {{2, 5}, {0, 1}}, &Theta);

  // ────────────────────────────────────────────────────────────────
  // Step 8: Transpose Theta → group A-legs left, B-legs right
  // ────────────────────────────────────────────────────────────────
  // Current:  [m'A(IN:0), m'B(IN:1), bA(IN:2), cA(IN:3), bB(OUT:4), cB(OUT:5)]
  // Target:   [m'A(IN), bA(IN), cA(IN) | m'B(IN), bB(OUT), cB(OUT)]
  //           = perm {0, 2, 3, 1, 4, 5}
  // → Theta': [m'A(IN:0), bA(IN:1), cA(IN:2), m'B(IN:3), bB(OUT:4), cB(OUT:5)]
  Theta.Transpose({0, 2, 3, 1, 4, 5});

  // ────────────────────────────────────────────────────────────────
  // Step 9: SVD — split into A-part and B-part
  // ────────────────────────────────────────────────────────────────
  // Theta': [m'A(IN:0), bA(IN:1), cA(IN:2), m'B(IN:3), bB(OUT:4), cB(OUT:5)]
  //          ╰───── svd_ldims = 3 ─────╯    ╰──────── right part ─────────╯
  //
  // SVD produces:
  //   U_svd:  [m'A(IN:0), bA(IN:1),  cA(IN:2),  a_new(OUT:3)]
  //   S_svd:  [a_new(IN:0), a_new(OUT:1)]         ← new λ_a
  //   Vt_svd: [a_new(IN:0), m'B(IN:1), bB(OUT:2), cB(OUT:3)]
  //
  // Verification of SVD contraction chain:
  //   U(OUT:3) ←→ S(IN:0)  ✓
  //   S(OUT:1) ←→ Vt(IN:0) ✓
  //   → U · S · Vt = Theta' ✓
  Tensor U_svd, Vt_svd;
  RealTensor S_svd;
  double actual_err;
  size_t Dkept;
  SVD(&Theta, /*svd_ldims=*/3,
      QNT(0),  // left_div: zero divergence
      trunc_err, Dmin, Dmax,
      &U_svd, &S_svd, &Vt_svd,
      &actual_err, &Dkept);

  // ────────────────────────────────────────────────────────────────
  // Step 10: Normalize new λ_a = S_svd
  // ────────────────────────────────────────────────────────────────
  // S_svd: [a_new(IN:0), a_new(OUT:1)]
  // Normalize: divide by max singular value
  double s_max = S_svd.GetMaxAbs();
  if (s_max > 1e-15) {
    S_svd *= (1.0 / s_max);
  }
  lambda_a = SimpleUpdateComplexifyRealDiagonal(S_svd);

  // ────────────────────────────────────────────────────────────────
  // Step 11: Remove λ_b^p from U_svd's bA-leg
  // ────────────────────────────────────────────────────────────────
  // U_svd:    [m'A(IN:0), bA(IN:1), cA(IN:2), a_new(OUT:3)]
  // λ_b_unweight:  [IN:0, OUT:1]  with λ_b^(-p) values
  //
  // Contract: U_svd axis 1 (bA, IN) ←→ λ_b_inv axis 1 (OUT)
  // → U1: [m'A(IN:0), cA(IN:1), a_new(OUT:2), b(IN:3)]
  Tensor lambda_b_unweight =
      SimpleUpdateDiagonalPowerTensor(lambda_b, -passive_weight_power);

  Tensor U1 = ContractDiagPreserveLegDir(U_svd, 1, lambda_b_unweight);

  // ────────────────────────────────────────────────────────────────
  // Step 12: Remove λ_c^p from U1's cA-leg
  // ────────────────────────────────────────────────────────────────
  // U1:       [m'A(IN:0), cA(IN:1), a_new(OUT:2), b(IN:3)]
  // λ_c_unweight:  [IN:0, OUT:1]
  //
  // Contract: U1 axis 1 (cA, IN) ←→ λ_c_inv axis 1 (OUT)
  // → U2: [m'A(IN:0), a_new(OUT:1), b(IN:2), c(IN:3)]
  Tensor lambda_c_unweight =
      SimpleUpdateDiagonalPowerTensor(lambda_c, -passive_weight_power);

  Tensor U2 = ContractDiagPreserveLegDir(U1, 1, lambda_c_unweight);

  // ────────────────────────────────────────────────────────────────
  // Step 13: Form new T_A — transpose to standard leg order [m,a,b,c]
  // ────────────────────────────────────────────────────────────────
  // U2: [m(IN:0), a(OUT:1), b(IN:2), c(IN:3)]
  // Already in [m, a, b, c] order ✓
  // Note: a-leg is now OUT (flipped from original IN by SVD)
  T_A = std::move(U2);

  // ────────────────────────────────────────────────────────────────
  // Step 14: Remove λ_b^p from Vt_svd's bB-leg
  // ────────────────────────────────────────────────────────────────
  // Vt_svd: [a_new(IN:0), m'B(IN:1), bB(OUT:2), cB(OUT:3)]
  // λ_b_unweight: [IN:0, OUT:1]
  //
  // Contract: Vt_svd axis 2 (bB, OUT) ←→ λ_b_inv axis 0 (IN)
  //   ✓ OUT pairs with IN
  // → V1: [a_new(IN:0), m'B(IN:1), cB(OUT:2), b(OUT:3)]
  Tensor V1 = ContractDiagPreserveLegDir(Vt_svd, 2, lambda_b_unweight);

  // ────────────────────────────────────────────────────────────────
  // Step 15: Remove λ_c^p from V1's cB-leg
  // ────────────────────────────────────────────────────────────────
  // V1: [a_new(IN:0), m'B(IN:1), cB(OUT:2), b(OUT:3)]
  // λ_c_unweight: [IN:0, OUT:1]
  //
  // Contract: V1 axis 2 (cB, OUT) ←→ λ_c_inv axis 0 (IN)
  // → V2: [a_new(IN:0), m'B(IN:1), b(OUT:2), c(OUT:3)]
  Tensor V2 = ContractDiagPreserveLegDir(V1, 2, lambda_c_unweight);

  // ────────────────────────────────────────────────────────────────
  // Step 16: Form new T_B — transpose to [m, a, b, c]
  // ────────────────────────────────────────────────────────────────
  // V2: [a_new(IN:0), m'B(IN:1), b(OUT:2), c(OUT:3)]
  // Transpose {1, 0, 2, 3} → [m(IN:0), a(IN:1), b(OUT:2), c(OUT:3)]
  // Note: a-leg is now IN (flipped from original OUT by SVD)
  V2.Transpose({1, 0, 2, 3});
  T_B = std::move(V2);

  // ────────────────────────────────────────────────────────────────
  // Summary of direction changes after one bond update:
  // ────────────────────────────────────────────────────────────────
  //   T_A:  [m(IN), a(OUT←was IN), b(IN), c(IN)]
  //   T_B:  [m(IN), a(IN←was OUT), b(OUT), c(OUT)]
  //   λ_a:  [IN, OUT]  (same convention, updated values)
  //
  // Contraction check for next iteration on SAME bond:
  //   T_A a(OUT:1)  ←→  λ_a(IN:0)  ✓
  //   λ_a(OUT:1)    ←→  T_B a(IN:1) ✓
  // ────────────────────────────────────────────────────────────────
}


// ══════════════════════════════════════════════════════════════════
// Leg rotation for y-bond and z-bond updates
// ══════════════════════════════════════════════════════════════════
//
// The honeycomb has 3 bond directions. SimpleUpdateBond always acts
// on the a-bond (position 1). For y and z bonds, we cyclically
// permute the virtual legs so that the target bond moves to the
// a-position, call SimpleUpdateBond, then permute back.
//
// From Fortran evolution.f90:
//   y-bond forward:   T(m, a, b, c) → T(m, b, c, a)   perm {0,2,3,1}
//   y-bond backward:  T(m, a, b, c) → T(m, c, a, b)   perm {0,3,1,2}
//   z-bond forward:   T(m, a, b, c) → T(m, c, a, b)   perm {0,3,1,2}
//   z-bond backward:  T(m, a, b, c) → T(m, b, c, a)   perm {0,2,3,1}
//
// For fermionic tensors, qlten::Transpose handles the fermion signs
// from leg permutation automatically.

inline void RotateLegsForY(Tensor &T) { T.Transpose({0, 2, 3, 1}); }
inline void RotateLegsBackY(Tensor &T) { T.Transpose({0, 3, 1, 2}); }
inline void RotateLegsForZ(Tensor &T) { T.Transpose({0, 3, 1, 2}); }
inline void RotateLegsBackZ(Tensor &T) { T.Transpose({0, 2, 3, 1}); }


// ══════════════════════════════════════════════════════════════════
// Full simple-update sweep: x → y → z
// ══════════════════════════════════════════════════════════════════
//
// Applies the evolution gate on all three honeycomb bonds in sequence.
//
// After one sweep, all three bond weight directions have flipped once.
// After two sweeps, all directions return to the original convention.
// Convergence is measured by changes in λ values, not by directions.
//
// gate_x, gate_y, gate_z: evolution gates for each bond direction,
// obtained from Hamiltonian::EvolutionGate(BondDir, epsilon).
//
inline void SimpleUpdateSweep(
    Tensor &T_A,
    Tensor &T_B,
    const Tensor &gate_x,
    const Tensor &gate_y,
    const Tensor &gate_z,
    Tensor &lambda_a,     // x-bond weight [IN, OUT]
    Tensor &lambda_b,     // y-bond weight [IN, OUT]
    Tensor &lambda_c,     // z-bond weight [IN, OUT]
    size_t Dmin, size_t Dmax, double trunc_err,
    RealT bond_weight_k = static_cast<RealT>(-1.0))
{
  // ── x-bond (a-bond) update ──────────────────────────────────
  // T_A: [m, a, b, c]   T_B: [m, a, b, c]
  // Active bond at position 1 (a), passive bonds at positions 2,3 (b,c)
  SimpleUpdateBond(T_A, T_B, gate_x,
                   lambda_a, lambda_b, lambda_c,
                   Dmin, Dmax, trunc_err, bond_weight_k);

  // ── y-bond (b-bond) update ──────────────────────────────────
  // Rotate: move b-bond to position 1
  //   T(m, a, b, c) → T(m, b, c, a)   via perm {0,2,3,1}
  // After rotation:
  //   position 1 = old b (active),  position 2 = old c,  position 3 = old a
  //   bond weights: active = λ_b,  passive = λ_c, λ_a
  RotateLegsForY(T_A);
  RotateLegsForY(T_B);

  SimpleUpdateBond(T_A, T_B, gate_y,
                   lambda_b, lambda_c, lambda_a,
                   Dmin, Dmax, trunc_err, bond_weight_k);

  // Rotate back: perm {0,3,1,2}
  RotateLegsBackY(T_A);
  RotateLegsBackY(T_B);

  // ── z-bond (c-bond) update ──────────────────────────────────
  // Rotate: move c-bond to position 1
  //   T(m, a, b, c) → T(m, c, a, b)   via perm {0,3,1,2}
  // After rotation:
  //   position 1 = old c (active),  position 2 = old a,  position 3 = old b
  //   bond weights: active = λ_c,  passive = λ_a, λ_b
  RotateLegsForZ(T_A);
  RotateLegsForZ(T_B);

  SimpleUpdateBond(T_A, T_B, gate_z,
                   lambda_c, lambda_a, lambda_b,
                   Dmin, Dmax, trunc_err, bond_weight_k);

  // Rotate back: perm {0,2,3,1}
  RotateLegsBackZ(T_A);
  RotateLegsBackZ(T_B);
}

}  // namespace honeycomb_ipeps

#endif  // HONEYCOMB_IPEPS_SIMPLE_UPDATE_H
