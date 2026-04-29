#ifndef HONEYCOMB_IPEPS_IMPURITY_TRG_H
#define HONEYCOMB_IPEPS_IMPURITY_TRG_H

#include "environment.h"
#include "impurity_operator.h"

#include <stdexcept>
#include <utility>

namespace honeycomb_ipeps {

// ============================================================================
// Impurity TRG: initialization + first RG step
// ============================================================================
//
// Input single-layer tensor convention
// ------------------------------------
// We assume the converged iPEPS tensors use the same leg order as the rest of
// this project:
//
//   T_A = [m(IN:0), a(virt:1), b(virt:2), c(virt:3)]
//   T_B = [m(IN:0), a(virt:1), b(virt:2), c(virt:3)]
//
// The precise IN/OUT directions on virtual legs are inherited from the actual
// tensors and their current gauge. We do not hard-code them here; all
// contractions rely on TensorToolKit index matching.
//
// Bond-weight convention
// ----------------------
// The single-layer weights are rank-2 diagonal tensors:
//
//   lambda_dir = [virt(IN/OUT:0), virt(OUT/IN:1)]
//
// They are the same objects used by the converged simple-update state.
//
// Phi convention
// --------------
// For a given impurity bond, we first build a single-layer two-site wavefunction
// phi by contracting T_A and T_B along the active bond after absorbing:
//
// - full passive bond weights on the two passive legs
// - square-root active bond weight on the active leg
//
// The resulting phi index order is:
//
//   X-bond: phi_x = [mA, bA, cA, mB, bB, cB]
//   Y-bond: phi_y = [mA, aA, cA, mB, aB, cB]
//   Z-bond: phi_z = [mA, aA, bA, mB, aB, bB]
//
// Double-layer impurity tensor convention
// ---------------------------------------
// We then contract
//
//   phi, O_AB, phi.dag
//
// on the physical legs. Before fuse, the rank-8 double-layer tensor order is:
//
//   X-bond: [A.b, A.c, B.b, B.c, A.b', A.c', B.b', B.c']
//   Y-bond: [A.a, A.c, B.a, B.c, A.a', A.c', B.a', B.c']
//   Z-bond: [A.a, A.b, B.a, B.b, A.a', A.b', B.a', B.b']
//
// After fusing ket/bra pairs, the resulting rank-4 tensor is arranged to be
// exactly the same "theta" tensor order as trg_core.h:
//
//   theta_x = [B.c, A.b, A.c, B.b]
//   theta_y = [B.a, A.c, A.a, B.c]
//   theta_z = [B.b, A.a, A.b, B.a]
//
// This means the subsequent SVD/post-processing can reuse the same logic as
// the ordinary DeformA/B/C code path after theta has been built.
//
// First RG-step convention
// ------------------------
// The first impurity RG step uses:
//
// - the impurity theta on the active bond direction
// - the ordinary environment deform tensors saved in step 1 on the other two
//   bond directions
// - the environment step-1 scale to normalize the impurity coarse-grained
//   tensors, so that numerator and denominator share the same scale history
//
// After the first step, the returned impurity state already carries the
// environment step-1 output lambda_a/b/c, so later ordinary RG steps can be
// continued using the stored environment trajectory.
// ============================================================================

struct ImpurityState {
  size_t completed_steps = 0;
  ImpurityBondDir bond_dir = ImpurityBondDir::X;
  Tensor A;
  Tensor B;
  Tensor lambda_a;
  Tensor lambda_b;
  Tensor lambda_c;
};

struct ImpurityIOOptions {
  std::filesystem::path root_dir;
  std::string steps_dirname = "steps";
  std::string checkpoint_dirname = "checkpoint";
};

struct ImpurityStepArtifacts {
  size_t step = 0;
  ImpurityBondDir bond_dir = ImpurityBondDir::X;
  RealT scale = static_cast<RealT>(1.0);
  Tensor lambda_a;
  Tensor lambda_b;
  Tensor lambda_c;
  // Active-bond deform tensors saved at this impurity RG step.
  Tensor deform_left;
  Tensor deform_right;
  Tensor deform_lambda;
};

struct ImpurityFirstStepResult {
  ImpurityState state;

  // Single-layer two-site wavefunction on the active bond.
  Tensor phi;

  // Double-layer tensor before fuse.
  Tensor double_layer;

  // Theta with the same index order as trg_core::DeformA/B/C.
  Tensor theta;

  // Special first-step deformed tensors on the active bond.
  Tensor left;
  Tensor right;
  Tensor lambda;

  double actual_truncation_error = 0.0;
  size_t kept_dim = 0;
};

struct ImpurityRGStepResult {
  ImpurityState state;

  // Active-bond deform tensors generated from the impurity state at this RG step.
  Tensor left;
  Tensor right;
  Tensor lambda;

  double actual_truncation_error = 0.0;
  size_t kept_dim = 0;
};

inline void EnsureImpurityStorageConfigured(const ImpurityIOOptions &io) {
  if (io.root_dir.empty()) {
    throw std::runtime_error(
        "ImpurityIOOptions.root_dir is empty. "
        "Please provide a directory for impurity checkpoints.");
  }
}

inline std::filesystem::path ImpurityStepsDir(const ImpurityIOOptions &io) {
  return io.root_dir / io.steps_dirname;
}

inline std::filesystem::path ImpurityCheckpointDir(const ImpurityIOOptions &io) {
  return io.root_dir / io.checkpoint_dirname;
}

inline std::filesystem::path ImpurityStepDir(
    const ImpurityIOOptions &io,
    const size_t step
) {
  std::ostringstream oss;
  oss << "step_" << std::setw(6) << std::setfill('0') << step;
  return ImpurityStepsDir(io) / oss.str();
}

inline void WriteStringToFile(
    const std::string &value,
    const std::filesystem::path &path
) {
  EnsureDirectoryExists(path.parent_path());
  std::ofstream os(path);
  if (!os) {
    throw std::runtime_error("Failed to open file for writing: " + PathToString(path));
  }
  os << value << "\n";
  if (!os) {
    throw std::runtime_error("Failed to write text file: " + PathToString(path));
  }
}

inline std::string ReadStringFromFile(const std::filesystem::path &path) {
  std::ifstream is(path);
  if (!is) {
    throw std::runtime_error("Failed to open file for reading: " + PathToString(path));
  }
  std::string value;
  is >> value;
  if (!is) {
    throw std::runtime_error("Failed to read text file: " + PathToString(path));
  }
  return value;
}

inline bool HasImpurityCheckpoint(const ImpurityIOOptions &io) {
  if (io.root_dir.empty()) {
    return false;
  }
  const auto checkpoint_dir = ImpurityCheckpointDir(io);
  return std::filesystem::exists(checkpoint_dir / "state.txt") &&
         std::filesystem::exists(checkpoint_dir / "bond_dir.txt") &&
         std::filesystem::exists(checkpoint_dir / "A.tensor") &&
         std::filesystem::exists(checkpoint_dir / "B.tensor") &&
         std::filesystem::exists(checkpoint_dir / "lambda_a.tensor") &&
         std::filesystem::exists(checkpoint_dir / "lambda_b.tensor") &&
         std::filesystem::exists(checkpoint_dir / "lambda_c.tensor");
}

inline void SaveImpurityCheckpoint(
    const ImpurityIOOptions &io,
    const ImpurityState &state
) {
  EnsureImpurityStorageConfigured(io);
  const auto checkpoint_dir = ImpurityCheckpointDir(io);
  EnsureDirectoryExists(checkpoint_dir);
  WriteTensorToFile(state.A, checkpoint_dir / "A.tensor");
  WriteTensorToFile(state.B, checkpoint_dir / "B.tensor");
  WriteTensorToFile(state.lambda_a, checkpoint_dir / "lambda_a.tensor");
  WriteTensorToFile(state.lambda_b, checkpoint_dir / "lambda_b.tensor");
  WriteTensorToFile(state.lambda_c, checkpoint_dir / "lambda_c.tensor");
  WriteCompletedStepsToFile(state.completed_steps, checkpoint_dir / "state.txt");
  WriteStringToFile(ImpurityBondDirName(state.bond_dir), checkpoint_dir / "bond_dir.txt");
}

inline ImpurityState LoadImpurityCheckpoint(const ImpurityIOOptions &io) {
  EnsureImpurityStorageConfigured(io);
  if (!HasImpurityCheckpoint(io)) {
    throw std::runtime_error(
        "Impurity checkpoint does not exist under " + PathToString(io.root_dir));
  }

  const auto checkpoint_dir = ImpurityCheckpointDir(io);
  ImpurityState state;
  state.completed_steps = ReadCompletedStepsFromFile(checkpoint_dir / "state.txt");
  state.bond_dir = ParseImpurityBondDirName(ReadStringFromFile(checkpoint_dir / "bond_dir.txt"));
  state.A = ReadTensorFromFile(checkpoint_dir / "A.tensor");
  state.B = ReadTensorFromFile(checkpoint_dir / "B.tensor");
  state.lambda_a = ReadTensorFromFile(checkpoint_dir / "lambda_a.tensor");
  state.lambda_b = ReadTensorFromFile(checkpoint_dir / "lambda_b.tensor");
  state.lambda_c = ReadTensorFromFile(checkpoint_dir / "lambda_c.tensor");
  return state;
}

inline void SaveImpurityStepArtifacts(
    const ImpurityIOOptions &io,
    const ImpurityStepArtifacts &artifacts
) {
  EnsureImpurityStorageConfigured(io);
  const auto step_dir = ImpurityStepDir(io, artifacts.step);
  EnsureDirectoryExists(step_dir);
  WriteRealToFile(artifacts.scale, step_dir / "scale.txt");
  WriteStringToFile(ImpurityBondDirName(artifacts.bond_dir), step_dir / "bond_dir.txt");
  WriteTensorToFile(artifacts.lambda_a, step_dir / "lambda_a.tensor");
  WriteTensorToFile(artifacts.lambda_b, step_dir / "lambda_b.tensor");
  WriteTensorToFile(artifacts.lambda_c, step_dir / "lambda_c.tensor");
  WriteTensorToFile(artifacts.deform_left, step_dir / "deform_left.tensor");
  WriteTensorToFile(artifacts.deform_right, step_dir / "deform_right.tensor");
  WriteTensorToFile(artifacts.deform_lambda, step_dir / "deform_lambda.tensor");
}

inline ImpurityStepArtifacts LoadImpurityStepArtifacts(
    const ImpurityIOOptions &io,
    const size_t step
) {
  EnsureImpurityStorageConfigured(io);
  const auto step_dir = ImpurityStepDir(io, step);
  ImpurityStepArtifacts artifacts;
  artifacts.step = step;
  artifacts.scale = ReadRealFromFile(step_dir / "scale.txt");
  artifacts.bond_dir = ParseImpurityBondDirName(ReadStringFromFile(step_dir / "bond_dir.txt"));
  artifacts.lambda_a = ReadTensorFromFile(step_dir / "lambda_a.tensor");
  artifacts.lambda_b = ReadTensorFromFile(step_dir / "lambda_b.tensor");
  artifacts.lambda_c = ReadTensorFromFile(step_dir / "lambda_c.tensor");
  artifacts.deform_left = ReadTensorFromFile(step_dir / "deform_left.tensor");
  artifacts.deform_right = ReadTensorFromFile(step_dir / "deform_right.tensor");
  artifacts.deform_lambda = ReadTensorFromFile(step_dir / "deform_lambda.tensor");
  return artifacts;
}

inline ImpurityStepArtifacts MakeImpurityStepArtifacts(
    const ImpurityFirstStepResult &result,
    const RealT scale
) {
  ImpurityStepArtifacts artifacts;
  artifacts.step = result.state.completed_steps;
  artifacts.bond_dir = result.state.bond_dir;
  artifacts.scale = scale;
  artifacts.lambda_a = result.state.lambda_a;
  artifacts.lambda_b = result.state.lambda_b;
  artifacts.lambda_c = result.state.lambda_c;
  artifacts.deform_left = result.left;
  artifacts.deform_right = result.right;
  artifacts.deform_lambda = result.lambda;
  return artifacts;
}

inline ImpurityStepArtifacts MakeImpurityStepArtifacts(
    const ImpurityRGStepResult &result,
    const RealT scale
) {
  ImpurityStepArtifacts artifacts;
  artifacts.step = result.state.completed_steps;
  artifacts.bond_dir = result.state.bond_dir;
  artifacts.scale = scale;
  artifacts.lambda_a = result.state.lambda_a;
  artifacts.lambda_b = result.state.lambda_b;
  artifacts.lambda_c = result.state.lambda_c;
  artifacts.deform_left = result.left;
  artifacts.deform_right = result.right;
  artifacts.deform_lambda = result.lambda;
  return artifacts;
}

inline void DivideABByScale(
    Tensor &A,
    Tensor &B,
    const RealT scale,
    const RealT eps = static_cast<RealT>(1e-30)
) {
  if (scale <= eps) {
    throw std::runtime_error("Environment scale is too small when normalizing impurity tensors.");
  }
  const ElemT inv_scale(static_cast<RealT>(1.0) / scale, 0.0);
  A *= inv_scale;
  B *= inv_scale;
}

inline Tensor BuildImpurityPhiX(
    const Tensor &T_A,
    const Tensor &T_B,
    const Tensor &lambda_a,
    const Tensor &lambda_b,
    const Tensor &lambda_c,
    const RealT bond_weight_k = static_cast<RealT>(-1.0)
) {
  const Tensor sqrt_lambda_a = DiagonalSqrtTensor(lambda_a);
  const RealT passive_absorb_power =
      static_cast<RealT>(0.5) * (static_cast<RealT>(1.0) - bond_weight_k);
  const Tensor passive_weight_b =
      DiagonalPowerTensor(lambda_b, passive_absorb_power);
  const Tensor passive_weight_c =
      DiagonalPowerTensor(lambda_c, passive_absorb_power);

  Tensor TA = MultiplyLegByDiagPreserveOrder(T_A, 1, sqrt_lambda_a);
  TA = MultiplyLegByDiagPreserveOrder(TA, 2, passive_weight_b);
  TA = MultiplyLegByDiagPreserveOrder(TA, 3, passive_weight_c);

  Tensor TB = MultiplyLegByDiagPreserveOrder(T_B, 1, sqrt_lambda_a);
  TB = MultiplyLegByDiagPreserveOrder(TB, 2, passive_weight_b);
  TB = MultiplyLegByDiagPreserveOrder(TB, 3, passive_weight_c);

  Tensor phi;
  Contract(&TA, {1}, &TB, {1}, &phi);  // [mA, bA, cA, mB, bB, cB]
  return phi;
}

inline Tensor BuildImpurityPhiY(
    const Tensor &T_A,
    const Tensor &T_B,
    const Tensor &lambda_a,
    const Tensor &lambda_b,
    const Tensor &lambda_c,
    const RealT bond_weight_k = static_cast<RealT>(-1.0)
) {
  const Tensor sqrt_lambda_b = DiagonalSqrtTensor(lambda_b);
  const RealT passive_absorb_power =
      static_cast<RealT>(0.5) * (static_cast<RealT>(1.0) - bond_weight_k);
  const Tensor passive_weight_a =
      DiagonalPowerTensor(lambda_a, passive_absorb_power);
  const Tensor passive_weight_c =
      DiagonalPowerTensor(lambda_c, passive_absorb_power);

  Tensor TA = MultiplyLegByDiagPreserveOrder(T_A, 2, sqrt_lambda_b);
  TA = MultiplyLegByDiagPreserveOrder(TA, 1, passive_weight_a);
  TA = MultiplyLegByDiagPreserveOrder(TA, 3, passive_weight_c);

  Tensor TB = MultiplyLegByDiagPreserveOrder(T_B, 2, sqrt_lambda_b);
  TB = MultiplyLegByDiagPreserveOrder(TB, 1, passive_weight_a);
  TB = MultiplyLegByDiagPreserveOrder(TB, 3, passive_weight_c);

  Tensor phi;
  Contract(&TA, {2}, &TB, {2}, &phi);  // [mA, aA, cA, mB, aB, cB]
  return phi;
}

inline Tensor BuildImpurityPhiZ(
    const Tensor &T_A,
    const Tensor &T_B,
    const Tensor &lambda_a,
    const Tensor &lambda_b,
    const Tensor &lambda_c,
    const RealT bond_weight_k = static_cast<RealT>(-1.0)
) {
  const Tensor sqrt_lambda_c = DiagonalSqrtTensor(lambda_c);
  const RealT passive_absorb_power =
      static_cast<RealT>(0.5) * (static_cast<RealT>(1.0) - bond_weight_k);
  const Tensor passive_weight_a =
      DiagonalPowerTensor(lambda_a, passive_absorb_power);
  const Tensor passive_weight_b =
      DiagonalPowerTensor(lambda_b, passive_absorb_power);

  Tensor TA = MultiplyLegByDiagPreserveOrder(T_A, 3, sqrt_lambda_c);
  TA = MultiplyLegByDiagPreserveOrder(TA, 1, passive_weight_a);
  TA = MultiplyLegByDiagPreserveOrder(TA, 2, passive_weight_b);

  Tensor TB = MultiplyLegByDiagPreserveOrder(T_B, 3, sqrt_lambda_c);
  TB = MultiplyLegByDiagPreserveOrder(TB, 1, passive_weight_a);
  TB = MultiplyLegByDiagPreserveOrder(TB, 2, passive_weight_b);

  Tensor phi;
  Contract(&TA, {3}, &TB, {3}, &phi);  // [mA, aA, bA, mB, aB, bB]
  return phi;
}

inline Tensor BuildImpurityPhi(
    const Tensor &T_A,
    const Tensor &T_B,
    const Tensor &lambda_a,
    const Tensor &lambda_b,
    const Tensor &lambda_c,
    const ImpurityBondDir bond_dir,
    const RealT bond_weight_k = static_cast<RealT>(-1.0)
) {
  switch (bond_dir) {
    case ImpurityBondDir::X:
      return BuildImpurityPhiX(T_A, T_B, lambda_a, lambda_b, lambda_c, bond_weight_k);
    case ImpurityBondDir::Y:
      return BuildImpurityPhiY(T_A, T_B, lambda_a, lambda_b, lambda_c, bond_weight_k);
    case ImpurityBondDir::Z:
      return BuildImpurityPhiZ(T_A, T_B, lambda_a, lambda_b, lambda_c, bond_weight_k);
  }
  throw std::runtime_error("Invalid impurity bond direction.");
}

inline Tensor BuildImpurityDoubleLayer(
    const Tensor &phi,
    const ImpurityTensor &op_ab
) {
  Tensor tmp;
  Contract(&op_ab, &phi, {{2, 3}, {0, 3}}, &tmp);
  // tmp = [m'A, m'B, passive_A_1, passive_A_2, passive_B_1, passive_B_2]

  Tensor phi_dag = phi;
  phi_dag.Dag();

  Tensor out;
  Contract(&tmp, &phi_dag, {{0, 1}, {0, 3}}, &out);
  // out = [passive_A_1, passive_A_2, passive_B_1, passive_B_2,
  //        passive_A_1', passive_A_2', passive_B_1', passive_B_2']
  return out;
}

inline Tensor FuseImpurityThetaX(Tensor double_layer) {
  // Input:
  //   [A.b, A.c, B.b, B.c, A.b', A.c', B.b', B.c']
  // Make ket/bra pairs adjacent before fuse.
  double_layer.Transpose({0, 4, 1, 5, 2, 6, 3, 7});
  // -> [A.b, A.b', A.c, A.c', B.b, B.b', B.c, B.c']
  double_layer.FuseIndex(0, 1);
  double_layer.FuseIndex(1, 2);
  double_layer.ActFermionPOps();
  double_layer.Dag();
  double_layer.FuseIndex(2, 3);
  double_layer.FuseIndex(3, 4);
  double_layer.ActFermionPOps();
  double_layer.Dag();
  // -> [B.c, B.b, A.c, A.b]
  double_layer.Transpose({0, 3, 2, 1});
  // -> [B.c, A.b, A.c, B.b]
  return double_layer;
}

inline Tensor FuseImpurityThetaY(Tensor double_layer) {
  // Input:
  //   [A.a, A.c, B.a, B.c, A.a', A.c', B.a', B.c']
  double_layer.Transpose({0, 4, 1, 5, 2, 6, 3, 7});
  // -> [A.a, A.a', A.c, A.c', B.a, B.a', B.c, B.c']
  double_layer.FuseIndex(0, 1);
  double_layer.FuseIndex(1, 2);
  double_layer.ActFermionPOps();
  double_layer.Dag();
  double_layer.FuseIndex(2, 3);
  double_layer.FuseIndex(3, 4);
  double_layer.ActFermionPOps();
  double_layer.Dag();
  // -> [B.c, B.a, A.c, A.a]
  double_layer.Transpose({1, 2, 3, 0});
  // -> [B.a, A.c, A.a, B.c]
  return double_layer;
}

inline Tensor FuseImpurityThetaZ(Tensor double_layer) {
  // Input:
  //   [A.a, A.b, B.a, B.b, A.a', A.b', B.a', B.b']
  double_layer.Transpose({0, 4, 1, 5, 2, 6, 3, 7});
  // -> [A.a, A.a', A.b, A.b', B.a, B.a', B.b, B.b']
  double_layer.FuseIndex(0, 1);
  double_layer.FuseIndex(1, 2);
  double_layer.ActFermionPOps();
  double_layer.Dag();
  double_layer.FuseIndex(2, 3);
  double_layer.FuseIndex(3, 4);
  double_layer.ActFermionPOps();
  double_layer.Dag();
  // -> [B.b, B.a, A.b, A.a]
  double_layer.Transpose({0, 3, 2, 1});
  // -> [B.b, A.a, A.b, B.a]
  return double_layer;
}

inline Tensor BuildImpurityTheta(
    const Tensor &double_layer,
    const ImpurityBondDir bond_dir
) {
  switch (bond_dir) {
    case ImpurityBondDir::X:
      return FuseImpurityThetaX(double_layer);
    case ImpurityBondDir::Y:
      return FuseImpurityThetaY(double_layer);
    case ImpurityBondDir::Z:
      return FuseImpurityThetaZ(double_layer);
  }
  throw std::runtime_error("Invalid impurity bond direction.");
}

inline DeformResult DecomposeImpurityThetaX(
    const Tensor &theta,
    const Tensor &lambda_b_dl,
    const Tensor &lambda_c_dl,
    const size_t Dmin,
    const size_t Dmax,
    const double trunc_err,
    const RealT bond_weight_k = static_cast<RealT>(-1.0)
) {
  DeformResult result;
  RealTensor lambda_real;
  SVD(&theta, 2, QNT(0), trunc_err, Dmin, Dmax,
      &result.left, &lambda_real, &result.right,
      &result.actual_truncation_error, &result.kept_dim);

  const RealT passive_absorb_power =
      static_cast<RealT>(-0.5) * bond_weight_k;
  const Tensor passive_unweight_b =
      DiagonalPowerTensor(lambda_b_dl, -passive_absorb_power);
  const Tensor passive_unweight_c =
      DiagonalPowerTensor(lambda_c_dl, -passive_absorb_power);
  const Tensor sqrt_lambda_new = DiagonalSqrtTensor(ComplexifyRealDiagonal(lambda_real));

  result.left = MultiplyLegByDiagPreserveOrder(result.left, 0, passive_unweight_c);
  result.left = MultiplyLegByDiagPreserveOrder(result.left, 1, passive_unweight_b);
  result.right.Transpose({1, 2, 0});
  result.right = MultiplyLegByDiagPreserveOrder(result.right, 0, passive_unweight_c);
  result.right = MultiplyLegByDiagPreserveOrder(result.right, 1, passive_unweight_b);
  result.left = MultiplyLegByDiagPreserveOrder(result.left, 2, sqrt_lambda_new);
  result.right = MultiplyLegByDiagPreserveOrder(result.right, 2, sqrt_lambda_new);
  result.lambda = ComplexifyRealDiagonal(lambda_real);
  return result;
}

inline DeformResult DecomposeImpurityThetaY(
    const Tensor &theta,
    const Tensor &lambda_a_dl,
    const Tensor &lambda_c_dl,
    const size_t Dmin,
    const size_t Dmax,
    const double trunc_err,
    const RealT bond_weight_k = static_cast<RealT>(-1.0)
) {
  DeformResult result;
  RealTensor lambda_real;
  SVD(&theta, 2, QNT(0), trunc_err, Dmin, Dmax,
      &result.left, &lambda_real, &result.right,
      &result.actual_truncation_error, &result.kept_dim);

  const RealT passive_absorb_power =
      static_cast<RealT>(-0.5) * bond_weight_k;
  const Tensor passive_unweight_a =
      DiagonalPowerTensor(lambda_a_dl, -passive_absorb_power);
  const Tensor passive_unweight_c =
      DiagonalPowerTensor(lambda_c_dl, -passive_absorb_power);
  const Tensor sqrt_lambda_new = DiagonalSqrtTensor(ComplexifyRealDiagonal(lambda_real));

  result.left = MultiplyLegByDiagPreserveOrder(result.left, 0, passive_unweight_a);
  result.left = MultiplyLegByDiagPreserveOrder(result.left, 1, passive_unweight_c);
  result.right.Transpose({1, 2, 0});
  result.right = MultiplyLegByDiagPreserveOrder(result.right, 0, passive_unweight_a);
  result.right = MultiplyLegByDiagPreserveOrder(result.right, 1, passive_unweight_c);
  result.left = MultiplyLegByDiagPreserveOrder(result.left, 2, sqrt_lambda_new);
  result.right = MultiplyLegByDiagPreserveOrder(result.right, 2, sqrt_lambda_new);
  result.lambda = ComplexifyRealDiagonal(lambda_real);
  return result;
}

inline DeformResult DecomposeImpurityThetaZ(
    const Tensor &theta,
    const Tensor &lambda_a_dl,
    const Tensor &lambda_b_dl,
    const size_t Dmin,
    const size_t Dmax,
    const double trunc_err,
    const RealT bond_weight_k = static_cast<RealT>(-1.0)
) {
  DeformResult result;
  RealTensor lambda_real;
  SVD(&theta, 2, QNT(0), trunc_err, Dmin, Dmax,
      &result.left, &lambda_real, &result.right,
      &result.actual_truncation_error, &result.kept_dim);

  const RealT passive_absorb_power =
      static_cast<RealT>(-0.5) * bond_weight_k;
  const Tensor passive_unweight_a =
      DiagonalPowerTensor(lambda_a_dl, -passive_absorb_power);
  const Tensor passive_unweight_b =
      DiagonalPowerTensor(lambda_b_dl, -passive_absorb_power);
  const Tensor sqrt_lambda_new = DiagonalSqrtTensor(ComplexifyRealDiagonal(lambda_real));

  result.left = MultiplyLegByDiagPreserveOrder(result.left, 0, passive_unweight_b);
  result.left = MultiplyLegByDiagPreserveOrder(result.left, 1, passive_unweight_a);
  result.right.Transpose({1, 2, 0});
  result.right = MultiplyLegByDiagPreserveOrder(result.right, 0, passive_unweight_b);
  result.right = MultiplyLegByDiagPreserveOrder(result.right, 1, passive_unweight_a);
  result.left = MultiplyLegByDiagPreserveOrder(result.left, 2, sqrt_lambda_new);
  result.right = MultiplyLegByDiagPreserveOrder(result.right, 2, sqrt_lambda_new);
  result.lambda = ComplexifyRealDiagonal(lambda_real);
  return result;
}

inline DeformResult DecomposeImpurityTheta(
    const Tensor &theta,
    const ImpurityBondDir bond_dir,
    const Tensor &lambda_a_dl,
    const Tensor &lambda_b_dl,
    const Tensor &lambda_c_dl,
    const size_t Dmin,
    const size_t Dmax,
    const double trunc_err,
    const RealT bond_weight_k = static_cast<RealT>(-1.0)
) {
  switch (bond_dir) {
    case ImpurityBondDir::X:
      return DecomposeImpurityThetaX(theta, lambda_b_dl, lambda_c_dl, Dmin, Dmax, trunc_err, bond_weight_k);
    case ImpurityBondDir::Y:
      return DecomposeImpurityThetaY(theta, lambda_a_dl, lambda_c_dl, Dmin, Dmax, trunc_err, bond_weight_k);
    case ImpurityBondDir::Z:
      return DecomposeImpurityThetaZ(theta, lambda_a_dl, lambda_b_dl, Dmin, Dmax, trunc_err, bond_weight_k);
  }
  throw std::runtime_error("Invalid impurity bond direction.");
}

inline ImpurityFirstStepResult RunImpurityFirstStep(
    const Tensor &T_A,
    const Tensor &T_B,
    const Tensor &lambda_a_single,
    const Tensor &lambda_b_single,
    const Tensor &lambda_c_single,
    const TwoSiteOperator &op,
    const EnvironmentStepArtifacts &env_step1,
    const size_t Dmin,
    const size_t Dmax,
    const double trunc_err,
    const RealT bond_weight_k = static_cast<RealT>(-1.0)
) {
  if (env_step1.step != 1) {
    throw std::runtime_error("RunImpurityFirstStep requires the saved environment artifacts of step 1.");
  }

  const Tensor lambda_a_dl = InitializeWeight(lambda_a_single);
  const Tensor lambda_b_dl = InitializeWeight(lambda_b_single);
  const Tensor lambda_c_dl = InitializeWeight(lambda_c_single);

  ImpurityFirstStepResult result;
  result.state.bond_dir = op.bond_dir;

  result.phi = BuildImpurityPhi(
      T_A, T_B,
      lambda_a_single, lambda_b_single, lambda_c_single,
      op.bond_dir, bond_weight_k);
  result.double_layer = BuildImpurityDoubleLayer(result.phi, op.op_ab);
  result.theta = BuildImpurityTheta(result.double_layer, op.bond_dir);

  auto special = DecomposeImpurityTheta(
      result.theta,
      op.bond_dir,
      lambda_a_dl, lambda_b_dl, lambda_c_dl,
      Dmin, Dmax, trunc_err, bond_weight_k);

  result.left = special.left;
  result.right = special.right;
  result.lambda = special.lambda;
  result.actual_truncation_error = special.actual_truncation_error;
  result.kept_dim = special.kept_dim;

  switch (op.bond_dir) {
    case ImpurityBondDir::X:
      result.state.A = CoarseGrainPrimitive(
          result.left,
          env_step1.deform_b_left,
          env_step1.deform_c_left);
      result.state.B = CoarseGrainPrimitive(
          result.right,
          env_step1.deform_b_right,
          env_step1.deform_c_right);
      break;
    case ImpurityBondDir::Y:
      result.state.A = CoarseGrainPrimitive(
          env_step1.deform_a_left,
          result.left,
          env_step1.deform_c_left);
      result.state.B = CoarseGrainPrimitive(
          env_step1.deform_a_right,
          result.right,
          env_step1.deform_c_right);
      break;
    case ImpurityBondDir::Z:
      result.state.A = CoarseGrainPrimitive(
          env_step1.deform_a_left,
          env_step1.deform_b_left,
          result.left);
      result.state.B = CoarseGrainPrimitive(
          env_step1.deform_a_right,
          env_step1.deform_b_right,
          result.right);
      break;
  }

  DivideABByScale(result.state.A, result.state.B, env_step1.scale);
  result.state.completed_steps = 1;
  switch (op.bond_dir) {
    case ImpurityBondDir::X:
      result.state.lambda_a = result.lambda;
      result.state.lambda_b = env_step1.lambda_b;
      result.state.lambda_c = env_step1.lambda_c;
      break;
    case ImpurityBondDir::Y:
      result.state.lambda_a = env_step1.lambda_a;
      result.state.lambda_b = result.lambda;
      result.state.lambda_c = env_step1.lambda_c;
      break;
    case ImpurityBondDir::Z:
      result.state.lambda_a = env_step1.lambda_a;
      result.state.lambda_b = env_step1.lambda_b;
      result.state.lambda_c = result.lambda;
      break;
  }
  return result;
}

inline ImpurityFirstStepResult RunImpurityFirstStep(
    const Tensor &T_A,
    const Tensor &T_B,
    const Tensor &lambda_a_single,
    const Tensor &lambda_b_single,
    const Tensor &lambda_c_single,
    const TwoSiteOperatorInput &input,
    const EnvironmentStepArtifacts &env_step1,
    const size_t Dmin,
    const size_t Dmax,
    const double trunc_err,
    const RealT bond_weight_k = static_cast<RealT>(-1.0)
) {
  const auto op = MakeTwoSiteOperator(input);
  return RunImpurityFirstStep(
      T_A, T_B,
      lambda_a_single, lambda_b_single, lambda_c_single,
      op, env_step1, Dmin, Dmax, trunc_err, bond_weight_k);
}

inline DeformResult RunImpurityActiveDeform(
    const ImpurityState &state,
    const Tensor &A_work,
    const Tensor &B_work,
    const size_t Dmin,
    const size_t Dmax,
    const double trunc_err,
    const RealT bond_weight_k = static_cast<RealT>(-1.0)
) {
  switch (state.bond_dir) {
    case ImpurityBondDir::X:
      return DeformA(
          A_work, B_work,
          state.lambda_a, state.lambda_b, state.lambda_c,
          Dmin, Dmax, trunc_err, bond_weight_k);
    case ImpurityBondDir::Y:
      return DeformB(
          A_work, B_work,
          state.lambda_a, state.lambda_b, state.lambda_c,
          Dmin, Dmax, trunc_err, bond_weight_k);
    case ImpurityBondDir::Z:
      return DeformC(
          A_work, B_work,
          state.lambda_a, state.lambda_b, state.lambda_c,
          Dmin, Dmax, trunc_err, bond_weight_k);
  }
  throw std::runtime_error("Invalid impurity bond direction.");
}

inline ImpurityRGStepResult RunImpurityRGStep(
    const ImpurityState &state,
    const EnvironmentStepArtifacts &env_step,
    const size_t Dmin,
    const size_t Dmax,
    const double trunc_err,
    const RealT bond_weight_k = static_cast<RealT>(-1.0)
) {
  if (state.completed_steps == 0) {
    throw std::runtime_error(
        "RunImpurityRGStep expects an impurity state after the first RG step.");
  }
  if (env_step.step != state.completed_steps + 1) {
    throw std::runtime_error(
        "RunImpurityRGStep requires environment step = impurity completed_steps + 1.");
  }

  Tensor A_work = state.A;
  Tensor B_work = state.B;
  DivideABByScale(A_work, B_work, env_step.scale);

  auto special = RunImpurityActiveDeform(
      state, A_work, B_work,
      Dmin, Dmax, trunc_err, bond_weight_k);

  ImpurityRGStepResult result;
  result.left = special.left;
  result.right = special.right;
  result.lambda = special.lambda;
  result.actual_truncation_error = special.actual_truncation_error;
  result.kept_dim = special.kept_dim;
  result.state.bond_dir = state.bond_dir;
  result.state.completed_steps = env_step.step;

  switch (state.bond_dir) {
    case ImpurityBondDir::X:
      result.state.A = CoarseGrainPrimitive(
          result.left,
          env_step.deform_b_left,
          env_step.deform_c_left);
      result.state.B = CoarseGrainPrimitive(
          result.right,
          env_step.deform_b_right,
          env_step.deform_c_right);
      result.state.lambda_a = result.lambda;
      result.state.lambda_b = env_step.lambda_b;
      result.state.lambda_c = env_step.lambda_c;
      break;
    case ImpurityBondDir::Y:
      result.state.A = CoarseGrainPrimitive(
          env_step.deform_a_left,
          result.left,
          env_step.deform_c_left);
      result.state.B = CoarseGrainPrimitive(
          env_step.deform_a_right,
          result.right,
          env_step.deform_c_right);
      result.state.lambda_a = env_step.lambda_a;
      result.state.lambda_b = result.lambda;
      result.state.lambda_c = env_step.lambda_c;
      break;
    case ImpurityBondDir::Z:
      result.state.A = CoarseGrainPrimitive(
          env_step.deform_a_left,
          env_step.deform_b_left,
          result.left);
      result.state.B = CoarseGrainPrimitive(
          env_step.deform_a_right,
          env_step.deform_b_right,
          result.right);
      result.state.lambda_a = env_step.lambda_a;
      result.state.lambda_b = env_step.lambda_b;
      result.state.lambda_c = result.lambda;
      break;
  }

  return result;
}

inline ImpurityState RunImpurityRG(
    ImpurityState state,
    const EnvironmentIOOptions &env_io,
    const size_t total_steps,
    const size_t Dmin,
    const size_t Dmax,
    const double trunc_err,
    const RealT bond_weight_k = static_cast<RealT>(-1.0)
) {
  if (state.completed_steps == 0) {
    throw std::runtime_error(
        "RunImpurityRG requires an impurity state after the first RG step.");
  }
  if (total_steps < state.completed_steps) {
    return state;
  }

  for (size_t step = state.completed_steps + 1; step <= total_steps; ++step) {
    const auto env_step = LoadEnvironmentStepArtifacts(env_io, step);
    auto result = RunImpurityRGStep(
        state,
        env_step,
        Dmin,
        Dmax,
        trunc_err,
        bond_weight_k);
    state = std::move(result.state);
  }

  return state;
}

inline ImpurityState LoadOrInitializeImpurityState(
    const ImpurityFirstStepResult &first_step,
    const ImpurityIOOptions &impurity_io,
    const EnvironmentIOOptions &env_io
) {
  EnsureImpurityStorageConfigured(impurity_io);
  if (HasImpurityCheckpoint(impurity_io)) {
    return LoadImpurityCheckpoint(impurity_io);
  }

  if (first_step.state.completed_steps == 0) {
    throw std::runtime_error(
        "LoadOrInitializeImpurityState requires a first-step impurity state.");
  }
  if (first_step.state.completed_steps != 1) {
    throw std::runtime_error(
        "LoadOrInitializeImpurityState expects first_step.state.completed_steps = 1.");
  }

  const auto env_step = LoadEnvironmentStepArtifacts(env_io, first_step.state.completed_steps);
  SaveImpurityStepArtifacts(
      impurity_io,
      MakeImpurityStepArtifacts(first_step, env_step.scale));
  SaveImpurityCheckpoint(impurity_io, first_step.state);
  return first_step.state;
}

inline ImpurityState RunImpurityRG(
    const ImpurityFirstStepResult &first_step,
    const ImpurityIOOptions &impurity_io,
    const EnvironmentIOOptions &env_io,
    const size_t total_steps,
    const size_t Dmin,
    const size_t Dmax,
    const double trunc_err,
    const RealT bond_weight_k = static_cast<RealT>(-1.0)
) {
  EnsureImpurityStorageConfigured(impurity_io);
  if (Dmin > Dmax) {
    throw std::runtime_error("Impurity RG requires Dmin <= Dmax.");
  }

  auto state = LoadOrInitializeImpurityState(first_step, impurity_io, env_io);
  if (total_steps < state.completed_steps) {
    return state;
  }

  for (size_t step = state.completed_steps + 1; step <= total_steps; ++step) {
    const auto env_step = LoadEnvironmentStepArtifacts(env_io, step);
    auto result = RunImpurityRGStep(
        state,
        env_step,
        Dmin,
        Dmax,
        trunc_err,
        bond_weight_k);
    SaveImpurityStepArtifacts(
        impurity_io,
        MakeImpurityStepArtifacts(result, env_step.scale));
    SaveImpurityCheckpoint(impurity_io, result.state);
    state = std::move(result.state);
  }

  return state;
}

}  // namespace honeycomb_ipeps

#endif  // HONEYCOMB_IPEPS_IMPURITY_TRG_H
