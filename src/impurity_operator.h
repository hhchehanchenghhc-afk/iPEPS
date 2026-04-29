#ifndef HONEYCOMB_IPEPS_IMPURITY_OPERATOR_H
#define HONEYCOMB_IPEPS_IMPURITY_OPERATOR_H

#include "qlten/qlten.h"

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <string>
#include <vector>

namespace honeycomb_ipeps {

using namespace qlten;

using ImpurityQNT = special_qn::fZ2QN;
using ImpurityElemT = QLTEN_Complex;
using ImpurityTensor = QLTensor<ImpurityElemT, ImpurityQNT>;
using ImpurityIndexT = Index<ImpurityQNT>;
using ImpurityQNSctT = QNSector<ImpurityQNT>;

enum class ImpurityBondDir { X, Y, Z };

// ============================================================================
// Two-site impurity operator interface
// ============================================================================
//
// This header is intentionally independent of hamiltonian.h so that the same
// operator-input logic can be reused in other projects.
//
// Local physical basis
// --------------------
// The physical basis order used here matches the operator construction rule
// already used in hamiltonian.h:
//
//   0 -> |up>
//   1 -> |down>
//   2 -> |hole>
//
// Physical index convention
// -------------------------
// Every one-site operator is stored as a rank-2 tensor with
//
//   O_site = [m'(IN:0), m(OUT:1)]
//
// Interpretation:
//
// - axis 1 (OUT, bra) contracts with the old physical leg
// - axis 0 (IN,  ket) remains as the new physical leg
//
// Two-site operator convention
// ----------------------------
// The combined two-site operator is stored as a rank-4 tensor with
//
//   O_AB = [m'A(IN:0), m'B(IN:1), mA(OUT:2), mB(OUT:3)]
//
// This is the same physical-leg order as the evolution gate used elsewhere:
//
//   gate = [m'A(IN:0), m'B(IN:1), mA(OUT:2), mB(OUT:3)]
//
// Bond direction convention
// -------------------------
// We accept both lattice-label and Cartesian-style aliases:
//
// - "A" or "X" -> ImpurityBondDir::X
// - "B" or "Y" -> ImpurityBondDir::Y
// - "C" or "Z" -> ImpurityBondDir::Z
//
// Operator name convention
// ------------------------
// Supported canonical names:
//
// - Id   (aliases: I, S0)
// - Cpu
// - Cmu
// - Cpd
// - Cmd
// - Sp
// - Sm
// - Sx
// - Sy
// - Sz
// - Nh
//
// Note
// ----
// We intentionally do NOT distinguish bosonic and fermionic operators here.
// The input is assumed to be a valid two-site operator that respects the
// intended fZ2 rule at the combined two-site level.
//
// Also note that one-site operators may individually fail to be a good fZ2
// tensor object for direct tensor-network contraction. For this reason the
// two-site operator is built explicitly by element-wise loops, not by calling
// Contract(op_a, op_b, ...).
// ============================================================================

struct TwoSiteOperatorInput {
  std::string op_a_name;
  std::string op_b_name;
  std::string bond_dir_name;
};

struct TwoSiteOperator {
  ImpurityBondDir bond_dir = ImpurityBondDir::X;
  std::string bond_dir_name;
  std::string op_a_name;
  std::string op_b_name;

  // Local operator on site A:
  //   [m'A(IN:0), mA(OUT:1)]
  ImpurityTensor op_a;

  // Local operator on site B:
  //   [m'B(IN:0), mB(OUT:1)]
  ImpurityTensor op_b;

  // Product two-site physical operator:
  //   [m'A(IN:0), m'B(IN:1), mA(OUT:2), mB(OUT:3)]
  ImpurityTensor op_ab;
};

inline std::string ToLowerAscii(std::string text) {
  std::transform(
      text.begin(), text.end(), text.begin(),
      [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return text;
}

inline std::string CanonicalizeSingleSiteOperatorName(const std::string &name) {
  const std::string key = ToLowerAscii(name);
  if (key == "id" || key == "i" || key == "s0") { return "Id"; }
  if (key == "cpu") { return "Cpu"; }
  if (key == "cmu") { return "Cmu"; }
  if (key == "cpd") { return "Cpd"; }
  if (key == "cmd") { return "Cmd"; }
  if (key == "sp")  { return "Sp"; }
  if (key == "sm")  { return "Sm"; }
  if (key == "sx")  { return "Sx"; }
  if (key == "sy")  { return "Sy"; }
  if (key == "sz")  { return "Sz"; }
  if (key == "nh")  { return "Nh"; }

  throw std::runtime_error(
      "Unknown single-site operator name: " + name +
      ". Supported names are: Id(I,S0), Cpu, Cmu, Cpd, Cmd, Sp, Sm, Sx, Sy, Sz, Nh.");
}

inline ImpurityBondDir ParseImpurityBondDirName(const std::string &bond_dir_name) {
  const std::string key = ToLowerAscii(bond_dir_name);
  if (key == "a" || key == "x") { return ImpurityBondDir::X; }
  if (key == "b" || key == "y") { return ImpurityBondDir::Y; }
  if (key == "c" || key == "z") { return ImpurityBondDir::Z; }

  throw std::runtime_error(
      "Unknown bond direction: " + bond_dir_name +
      ". Supported names are: A/X, B/Y, C/Z.");
}

inline std::string ImpurityBondDirName(const ImpurityBondDir bond_dir) {
  switch (bond_dir) {
    case ImpurityBondDir::X: return "X";
    case ImpurityBondDir::Y: return "Y";
    case ImpurityBondDir::Z: return "Z";
  }
  throw std::runtime_error("Invalid ImpurityBondDir enum value.");
}

inline ImpurityIndexT MakeImpurityPhysIndexOut() {
  ImpurityQNSctT even_sct(ImpurityQNT(0), 2);
  ImpurityQNSctT odd_sct(ImpurityQNT(1), 1);
  return ImpurityIndexT({even_sct, odd_sct}, TenIndexDirType::OUT);
}

inline ImpurityIndexT MakeImpurityPhysIndexIn() {
  ImpurityQNSctT even_sct(ImpurityQNT(0), 2);
  ImpurityQNSctT odd_sct(ImpurityQNT(1), 1);
  return ImpurityIndexT({even_sct, odd_sct}, TenIndexDirType::IN);
}

inline ImpurityTensor MakeEmptySingleSiteOperatorTensor() {
  return ImpurityTensor({MakeImpurityPhysIndexIn(), MakeImpurityPhysIndexOut()});
}

inline ImpurityTensor BuildSingleSiteOperator(const std::string &name) {
  const std::string canonical = CanonicalizeSingleSiteOperatorName(name);
  ImpurityTensor op = MakeEmptySingleSiteOperatorTensor();

  if (canonical == "Id") {
    op.SetElem({0, 0}, ImpurityElemT(1.0, 0.0));
    op.SetElem({1, 1}, ImpurityElemT(1.0, 0.0));
    op.SetElem({2, 2}, ImpurityElemT(1.0, 0.0));
    return op;
  }

  if (canonical == "Cpu") {
    op.SetElem({0, 2}, ImpurityElemT(1.0, 0.0));  // |hole> -> |up>
    return op;
  }

  if (canonical == "Cmu") {
    op.SetElem({2, 0}, ImpurityElemT(1.0, 0.0));  // |up>   -> |hole>
    return op;
  }

  if (canonical == "Cpd") {
    op.SetElem({1, 2}, ImpurityElemT(1.0, 0.0));  // |hole> -> |down>
    return op;
  }

  if (canonical == "Cmd") {
    op.SetElem({2, 1}, ImpurityElemT(1.0, 0.0));  // |down> -> |hole>
    return op;
  }

  if (canonical == "Sp") {
    op.SetElem({0, 1}, ImpurityElemT(1.0, 0.0));  // |down> -> |up>
    return op;
  }

  if (canonical == "Sm") {
    op.SetElem({1, 0}, ImpurityElemT(1.0, 0.0));  // |up>   -> |down>
    return op;
  }

  if (canonical == "Sx") {
    op.SetElem({0, 1}, ImpurityElemT(0.5, 0.0));
    op.SetElem({1, 0}, ImpurityElemT(0.5, 0.0));
    return op;
  }

  if (canonical == "Sy") {
    op.SetElem({0, 1}, ImpurityElemT(0.0, -0.5));
    op.SetElem({1, 0}, ImpurityElemT(0.0, 0.5));
    return op;
  }

  if (canonical == "Sz") {
    op.SetElem({0, 0}, ImpurityElemT(0.5, 0.0));
    op.SetElem({1, 1}, ImpurityElemT(-0.5, 0.0));
    return op;
  }

  if (canonical == "Nh") {
    op.SetElem({2, 2}, ImpurityElemT(1.0, 0.0));
    return op;
  }

  throw std::runtime_error("Unsupported canonical operator name: " + canonical);
}

inline ImpurityTensor BuildTwoSitePhysicalOperator(
    const ImpurityTensor &op_a,
    const ImpurityTensor &op_b
) {
  const auto &a_in = op_a.GetIndex(0);
  const auto &a_out = op_a.GetIndex(1);
  const auto &b_in = op_b.GetIndex(0);
  const auto &b_out = op_b.GetIndex(1);

  ImpurityTensor out({a_in, a_out, b_in, b_out});
  out.Fill(ImpurityQNT(0), ImpurityElemT(0.0, 0.0));

  const auto shape_a = op_a.GetShape();
  const auto shape_b = op_b.GetShape();
  for (size_t mpa = 0; mpa < shape_a[0]; ++mpa) {
    for (size_t ma = 0; ma < shape_a[1]; ++ma) {
      const ImpurityElemT val_a = op_a.GetElem({mpa, ma});
      if (std::abs(val_a) == 0.0) {
        continue;
      }
      for (size_t mpb = 0; mpb < shape_b[0]; ++mpb) {
        for (size_t mb = 0; mb < shape_b[1]; ++mb) {
          const ImpurityElemT val_b = op_b.GetElem({mpb, mb});
          if (std::abs(val_b) == 0.0) {
            continue;
          }
          out.SetElem({mpb, mpa, ma, mb}, val_a * val_b);
        }
      }
    }
  }
  out.Transpose({1,0,2,3});
  return out;
}

inline TwoSiteOperator MakeTwoSiteOperator(
    const std::string &op_a_name,
    const std::string &op_b_name,
    const std::string &bond_dir_name
) {
  TwoSiteOperator spec;
  spec.bond_dir = ParseImpurityBondDirName(bond_dir_name);
  spec.bond_dir_name = ImpurityBondDirName(spec.bond_dir);
  spec.op_a_name = CanonicalizeSingleSiteOperatorName(op_a_name);
  spec.op_b_name = CanonicalizeSingleSiteOperatorName(op_b_name);
  spec.op_a = BuildSingleSiteOperator(spec.op_a_name);
  spec.op_b = BuildSingleSiteOperator(spec.op_b_name);
  spec.op_ab = BuildTwoSitePhysicalOperator(spec.op_a, spec.op_b);
  return spec;
}

inline TwoSiteOperator MakeTwoSiteOperator(const TwoSiteOperatorInput &input) {
  return MakeTwoSiteOperator(
      input.op_a_name,
      input.op_b_name,
      input.bond_dir_name);
}

}  // namespace honeycomb_ipeps

#endif  // HONEYCOMB_IPEPS_IMPURITY_OPERATOR_H
