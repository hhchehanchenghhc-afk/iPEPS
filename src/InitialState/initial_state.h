#ifndef HONEYCOMB_IPEPS_INITIALSTATE_INITIAL_STATE_H
#define HONEYCOMB_IPEPS_INITIALSTATE_INITIAL_STATE_H

#include "qlten/qlten.h"

#include <array>
#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace honeycomb_ipeps {
namespace initial_state {

using qlten::TenIndexDirType;

template <typename QNT, typename ElemT = qlten::QLTEN_Complex>
struct InitialStateTypes {
  using QN = QNT;
  using Element = ElemT;
  using Real = typename qlten::RealTypeTrait<ElemT>::type;
  using Tensor = qlten::QLTensor<ElemT, QNT>;
  using Index = qlten::Index<QNT>;
  using QNSector = qlten::QNSector<QNT>;
};

enum class Sublattice {
  A,
  B
};

enum class VirtualLeg : size_t {
  A = 1,
  B = 2,
  C = 3
};

enum class BondDirection {
  X,
  Y,
  Z
};

enum class InitialStateKind {
  Random
};

template <typename QNT, typename ElemT = qlten::QLTEN_Complex>
struct InitialStateTensors {
  using Types = InitialStateTypes<QNT, ElemT>;
  using Tensor = typename Types::Tensor;

  Tensor T_A;
  Tensor T_B;
  Tensor lambda_a;
  Tensor lambda_b;
  Tensor lambda_c;
};

struct InitialStateOptions {
  InitialStateKind kind = InitialStateKind::Random;
  size_t bond_dim = 0;
  unsigned long long seed = 9;
  std::filesystem::path source_dir;
  std::string label;
};

inline constexpr size_t kSiteTensorRank = 4;
inline constexpr size_t kBondWeightRank = 2;
inline constexpr size_t kPhysicalAxis = 0;
inline constexpr size_t kVirtualAxisA = 1;
inline constexpr size_t kVirtualAxisB = 2;
inline constexpr size_t kVirtualAxisC = 3;
inline constexpr size_t kBondWeightInAxis = 0;
inline constexpr size_t kBondWeightOutAxis = 1;

inline constexpr std::array<TenIndexDirType, kSiteTensorRank> kDefaultSiteADirs = {
    TenIndexDirType::IN,
    TenIndexDirType::IN,
    TenIndexDirType::IN,
    TenIndexDirType::IN};

inline constexpr std::array<TenIndexDirType, kSiteTensorRank> kDefaultSiteBDirs = {
    TenIndexDirType::IN,
    TenIndexDirType::OUT,
    TenIndexDirType::OUT,
    TenIndexDirType::OUT};

inline constexpr std::array<TenIndexDirType, kBondWeightRank> kDefaultBondWeightDirs = {
    TenIndexDirType::IN,
    TenIndexDirType::OUT};

inline constexpr size_t AxisOf(const VirtualLeg leg) {
  return static_cast<size_t>(leg);
}

inline constexpr BondDirection BondDirectionOf(const VirtualLeg leg) {
  return leg == VirtualLeg::A
             ? BondDirection::X
             : (leg == VirtualLeg::B ? BondDirection::Y : BondDirection::Z);
}

inline constexpr const char *NameOf(const VirtualLeg leg) {
  return leg == VirtualLeg::A ? "a" : (leg == VirtualLeg::B ? "b" : "c");
}

inline constexpr TenIndexDirType DefaultSiteLegDir(
    const Sublattice sublattice,
    const size_t axis
) {
  return sublattice == Sublattice::A
             ? kDefaultSiteADirs[axis]
             : kDefaultSiteBDirs[axis];
}

inline constexpr TenIndexDirType DefaultBondWeightDir(const size_t axis) {
  return kDefaultBondWeightDirs[axis];
}

inline size_t DefaultBondWeightAxisForSiteLeg(const TenIndexDirType site_leg_dir) {
  return site_leg_dir == TenIndexDirType::IN ? kBondWeightOutAxis : kBondWeightInAxis;
}

template <typename TensorT>
inline bool HasDefaultSiteGauge(
    const TensorT &tensor,
    const Sublattice sublattice
) {
  if (tensor.Rank() != kSiteTensorRank) {
    return false;
  }
  for (size_t axis = 0; axis < kSiteTensorRank; ++axis) {
    if (tensor.GetIndex(axis).GetDir() != DefaultSiteLegDir(sublattice, axis)) {
      return false;
    }
  }
  return true;
}

template <typename TensorT>
inline bool HasDefaultBondWeightGauge(const TensorT &lambda) {
  if (lambda.Rank() != kBondWeightRank) {
    return false;
  }
  for (size_t axis = 0; axis < kBondWeightRank; ++axis) {
    if (lambda.GetIndex(axis).GetDir() != DefaultBondWeightDir(axis)) {
      return false;
    }
  }
  return true;
}

inline void RequireIndexDir(
    const TenIndexDirType actual,
    const TenIndexDirType expected,
    const char *name
) {
  if (actual != expected) {
    throw std::runtime_error(std::string(name) + " has the wrong index direction.");
  }
}

template <typename QNT, typename ElemT = qlten::QLTEN_Complex>
typename InitialStateTypes<QNT, ElemT>::Tensor MakeUnitBondWeight(
    const typename InitialStateTypes<QNT, ElemT>::Index &virtual_in,
    const typename InitialStateTypes<QNT, ElemT>::Index &virtual_out,
    const QNT &zero_divergence
) {
  using Tensor = typename InitialStateTypes<QNT, ElemT>::Tensor;

  RequireIndexDir(virtual_in.GetDir(), TenIndexDirType::IN, "virtual_in");
  RequireIndexDir(virtual_out.GetDir(), TenIndexDirType::OUT, "virtual_out");
  if (virtual_in.dim() != virtual_out.dim()) {
    throw std::runtime_error("virtual_in and virtual_out dimensions do not match.");
  }

  Tensor lambda({virtual_in, virtual_out});
  lambda.Fill(zero_divergence, ElemT(0.0));
  for (size_t i = 0; i < virtual_in.dim(); ++i) {
    lambda.SetElem({i, i}, ElemT(1.0));
  }
  return lambda;
}

template <typename QNT, typename ElemT = qlten::QLTEN_Complex>
InitialStateTensors<QNT, ElemT> MakeRandomInitialState(
    const typename InitialStateTypes<QNT, ElemT>::Index &physical_in,
    const typename InitialStateTypes<QNT, ElemT>::Index &virtual_in,
    const typename InitialStateTypes<QNT, ElemT>::Index &virtual_out,
    const QNT &zero_divergence,
    const InitialStateOptions &options = InitialStateOptions{}
) {
  using Tensor = typename InitialStateTypes<QNT, ElemT>::Tensor;

  if (options.kind != InitialStateKind::Random) {
    throw std::runtime_error("MakeRandomInitialState requires InitialStateKind::Random.");
  }
  RequireIndexDir(physical_in.GetDir(), TenIndexDirType::IN, "physical_in");
  RequireIndexDir(virtual_in.GetDir(), TenIndexDirType::IN, "virtual_in");
  RequireIndexDir(virtual_out.GetDir(), TenIndexDirType::OUT, "virtual_out");
  if (virtual_in.dim() != virtual_out.dim()) {
    throw std::runtime_error("virtual_in and virtual_out dimensions do not match.");
  }
  if (options.bond_dim != 0 && options.bond_dim != virtual_in.dim()) {
    throw std::runtime_error("options.bond_dim does not match the virtual index dimension.");
  }

  qlten::SetRandomSeed(options.seed);

  InitialStateTensors<QNT, ElemT> state;
  state.T_A = Tensor({physical_in, virtual_in, virtual_in, virtual_in});
  state.T_B = Tensor({physical_in, virtual_out, virtual_out, virtual_out});
  state.T_A.Random(zero_divergence);
  state.T_B.Random(zero_divergence);
  state.T_A.QuasiNormalize();
  state.T_B.QuasiNormalize();

  state.lambda_a = MakeUnitBondWeight<QNT, ElemT>(
      virtual_in, virtual_out, zero_divergence);
  state.lambda_b = MakeUnitBondWeight<QNT, ElemT>(
      virtual_in, virtual_out, zero_divergence);
  state.lambda_c = MakeUnitBondWeight<QNT, ElemT>(
      virtual_in, virtual_out, zero_divergence);
  return state;
}

}  // namespace initial_state
}  // namespace honeycomb_ipeps

#endif  // HONEYCOMB_IPEPS_INITIALSTATE_INITIAL_STATE_H
