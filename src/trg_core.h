#ifndef HONEYCOMB_IPEPS_TRG_CORE_H
#define HONEYCOMB_IPEPS_TRG_CORE_H

#include "qlten/qlten.h"
#include "qlten/tensor_manipulation/ten_decomp/ten_svd.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace honeycomb_ipeps {

using namespace qlten;

using QNT = special_qn::fZ2QN;
using ElemT = QLTEN_Complex;
using RealT = typename RealTypeTrait<ElemT>::type;
using Tensor = QLTensor<ElemT, QNT>;
using RealTensor = QLTensor<RealT, QNT>;

struct DoubleLayerInitialization {
  Tensor A;
  Tensor B;
  Tensor lambda_a;
  Tensor lambda_b;
  Tensor lambda_c;
};

struct DeformResult {
  Tensor left;
  Tensor right;
  Tensor lambda;
  double actual_truncation_error = 0.0;
  size_t kept_dim = 0;
};

struct CoarseGrainResult {
  Tensor A;
  Tensor B;
  Tensor lambda_a;
  Tensor lambda_b;
  Tensor lambda_c;
};

inline Tensor ComplexifyRealDiagonal(const RealTensor &diag) {
  Tensor out({diag.GetIndex(0), diag.GetIndex(1)});
  out.Fill(QNT(0), ElemT(0.0, 0.0));
  const auto shape = diag.GetShape();
  for (size_t i = 0; i < shape[0]; ++i) {
    out.SetElem({i, i}, ElemT(diag.GetElem({i, i}), 0.0));
  }
  return out;
}

inline size_t DiagAxisForTensorLeg(const Tensor &tensor, const size_t axis) {
  const auto dir = tensor.GetIndex(axis).GetDir();
  return (dir == TenIndexDirType::IN) ? 1 : 0;
}

inline Tensor MultiplyLegByDiagPreserveOrder(
    const Tensor &tensor,
    const size_t axis,
    const Tensor &diag
) {
  Tensor out;
  Contract(&tensor, {axis}, &diag, {DiagAxisForTensorLeg(tensor, axis)}, &out);

  const size_t rank = tensor.Rank();
  std::vector<size_t> reorder(rank);
  size_t out_axis = 0;
  for (size_t i = 0; i < axis; ++i) {
    reorder[i] = out_axis++;
  }
  reorder[axis] = rank - 1;
  for (size_t i = axis + 1; i < rank; ++i) {
    reorder[i] = out_axis++;
  }
  out.Transpose(reorder);
  return out;
}

inline Tensor DiagonalPowerTensor(
    const Tensor &diag,
    const RealT exponent,
    const RealT tolerance = static_cast<RealT>(1e-15)
) {
  Tensor out({diag.GetIndex(0), diag.GetIndex(1)});
  out.Fill(QNT(0), ElemT(0.0, 0.0));
  const auto shape = diag.GetShape();
  const size_t dim = std::min(shape[0], shape[1]);
  for (size_t i = 0; i < dim; ++i) {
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

inline Tensor DiagonalSqrtTensor(const Tensor &diag) {
  Tensor out({diag.GetIndex(0), diag.GetIndex(1)});
  out.Fill(QNT(0), ElemT(0.0, 0.0));
  const auto shape = diag.GetShape();
  for (size_t i = 0; i < shape[0]; ++i) {
    out.SetElem({i, i}, ElemT(std::sqrt(std::abs(diag.GetElem({i, i}))), 0.0));
  }
  return out;
}

inline Tensor DiagonalInvSqrtTensor(const Tensor &diag, const RealT tolerance = 1e-15) {
  Tensor out({diag.GetIndex(0), diag.GetIndex(1)});
  out.Fill(QNT(0), ElemT(0.0, 0.0));
  const auto shape = diag.GetShape();
  for (size_t i = 0; i < shape[0]; ++i) {
    const RealT value = std::abs(diag.GetElem({i, i}));
    if (value > tolerance) {
      out.SetElem({i, i}, ElemT(1.0 / std::sqrt(value), 0.0));
    }
  }
  return out;
}

// Normalize a coarse-grained A/B tensor pair by a single shared scale.
// For fermionic tensors we use the quasi 2-norm instead of the graded 2-norm.
inline RealT NormalizeABPair(
    Tensor &A,
    Tensor &B,
    const RealT eps = static_cast<RealT>(1e-30)
) {
  const RealT nA = A.GetQuasi2Norm();
  const RealT nB = B.GetQuasi2Norm();
  const RealT scale = std::sqrt(std::max(nA * nB, eps));
  if (scale > eps) {
    const ElemT inv_scale(static_cast<RealT>(1.0) / scale, 0.0);
    A *= inv_scale;
    B *= inv_scale;
  }
  return scale;
}

inline RealT NormalizeCoarseGrainResult(
    CoarseGrainResult &result,
    const RealT eps = static_cast<RealT>(1e-30)
) {
  return NormalizeABPair(result.A, result.B, eps);
}

inline RealT MaxAbsDiagonalElement(
    const Tensor &diag,
    const RealT eps = static_cast<RealT>(1e-30)
) {
  const auto shape = diag.GetShape();
  const size_t dim = std::min(shape[0], shape[1]);
  RealT max_abs = 0.0;
  for (size_t i = 0; i < dim; ++i) {
    max_abs = std::max(max_abs, std::abs(diag.GetElem({i, i})));
  }
  return std::max(max_abs, eps);
}

inline RealT ComputeDeformAScale(
    const Tensor &A,
    const Tensor &B,
    const Tensor &lambda_b,
    const Tensor &lambda_c,
    const RealT eps = static_cast<RealT>(1e-30),
    const RealT bond_weight_k = static_cast<RealT>(-1.0)
) {
  const RealT passive_absorb_power =
      static_cast<RealT>(-0.5) * bond_weight_k;
  const Tensor passive_weight_b =
      DiagonalPowerTensor(lambda_b, passive_absorb_power);
  const Tensor passive_weight_c =
      DiagonalPowerTensor(lambda_c, passive_absorb_power);

  Tensor Aw = MultiplyLegByDiagPreserveOrder(A, 1, passive_weight_b);
  Aw = MultiplyLegByDiagPreserveOrder(Aw, 2, passive_weight_c);
  Tensor Bw = MultiplyLegByDiagPreserveOrder(B, 1, passive_weight_b);
  Bw = MultiplyLegByDiagPreserveOrder(Bw, 2, passive_weight_c);

  Tensor theta;
  Contract(&Aw, {0}, &Bw, {0}, &theta);
  theta.Transpose({3, 0, 1, 2});

  Tensor U;
  RealTensor S;
  Tensor Vt;
  double truncation_error = 0.0;
  size_t kept_dim = 0;
  SVD(&theta, 2, QNT(0), 0.0, 1, 1,
      &U, &S, &Vt, &truncation_error, &kept_dim);
  if (kept_dim == 0) {
    return static_cast<RealT>(1.0);
  }
  return std::sqrt(MaxAbsDiagonalElement(ComplexifyRealDiagonal(S), eps));
}

inline void DivideTensorPairByScale(
    Tensor &A,
    Tensor &B,
    const RealT scale,
    const RealT eps = static_cast<RealT>(1e-30)
) {
  if (scale <= eps) {
    throw std::runtime_error("Environment pre-normalization scale is too small.");
  }
  const ElemT inv_scale(static_cast<RealT>(1.0) / scale, 0.0);
  A *= inv_scale;
  B *= inv_scale;
}

// Build the double-layer bond weight from a single-layer diagonal bond tensor.
// Input:  rank-2 bond tensor.
// Output: rank-2 double-layer bond tensor.
Tensor InitializeWeight(const Tensor &L){
  auto idx=L.GetIndexes();
  Tensor LL({idx[0],idx[1],idx[1],idx[0]});
  auto chi=sqrt(L.size());
  for (size_t i=0;i<chi;i++){
    for (size_t j=0;j<chi;j++){
      RealT x1=std::abs(L.GetElem({i,i}));
      RealT x2=std::abs(L.GetElem({j,j}));
      LL(i,j,i,j)=x1*x2;
    }
  }
  LL.FuseIndex(0,1);
  LL.FuseIndex(1,2);
  LL.Transpose({1,0});
  return LL;
}

// Build the double-layer site tensor from a single-layer iPEPS tensor.
// Input:  rank-4 site tensor with leg order [phys, a, b, c].
// Output: rank-6 double-layer tensor with leg order [a, a', b, b', c, c'].
Tensor InitializeSiteTensor(const Tensor &site_tensor){
  Tensor site_tensor_dag=site_tensor;
  site_tensor_dag.Dag();
  Tensor Out;
  Contract(&site_tensor, {0}, &site_tensor_dag, {0}, &Out);
  Out.Transpose({0,3,1,4,2,5});
  return Out;
}

// Initialize the full double-layer tensors used by TRG.
DoubleLayerInitialization InitializeDoubleLayer(
    const Tensor &TA,
    const Tensor &TB,
    const Tensor &lambda_a_single,
    const Tensor &lambda_b_single,
    const Tensor &lambda_c_single)
{
  Tensor A;
  Tensor B;
  Tensor lambda_a;
  Tensor lambda_b;
  Tensor lambda_c;
  A=InitializeSiteTensor(TA);
  B=InitializeSiteTensor(TB);  
  //fuseindex for A B . We need a parity operator in the bond dag-layer tensor network
  A.FuseIndex(0,1);//a b bd c cd
  A.FuseIndex(1,2);// b a c cd
  A.FuseIndex(2,3);//c b a
  A.Transpose({2,1,0});//a b c
  B.ActFermionPOps();
  B.Dag();
  B.FuseIndex(0,1);//a b bd c cd
  B.FuseIndex(1,2);//b a c cd
  B.FuseIndex(2,3);//c b a
  B.Transpose({2,1,0});//a b c
  B.ActFermionPOps();
  B.Dag();

  lambda_a=InitializeWeight(lambda_a_single);
  lambda_b=InitializeWeight(lambda_b_single);
  lambda_c=InitializeWeight(lambda_c_single);

  const Tensor sqrt_lambda_a = DiagonalSqrtTensor(lambda_a);
  const Tensor sqrt_lambda_b = DiagonalSqrtTensor(lambda_b);
  const Tensor sqrt_lambda_c = DiagonalSqrtTensor(lambda_c);

  A = MultiplyLegByDiagPreserveOrder(A, 0, sqrt_lambda_a);
  A = MultiplyLegByDiagPreserveOrder(A, 1, sqrt_lambda_b);
  A = MultiplyLegByDiagPreserveOrder(A, 2, sqrt_lambda_c);
  B = MultiplyLegByDiagPreserveOrder(B, 0, sqrt_lambda_a);
  B = MultiplyLegByDiagPreserveOrder(B, 1, sqrt_lambda_b);
  B = MultiplyLegByDiagPreserveOrder(B, 2, sqrt_lambda_c);

  return {A,B,lambda_a,lambda_b,lambda_c};
}

inline DeformResult DeformA(
    const Tensor &A,
    const Tensor &B,
    const Tensor &lambda_a,
    const Tensor &lambda_b,
    const Tensor &lambda_c,
    const size_t Dmin,
    const size_t Dmax,
    const double trunc_err,
    const RealT bond_weight_k = static_cast<RealT>(-1.0)
) {
  (void)lambda_a;
  // A/B are stored with lambda^(1/2) on each leg. Temporarily move
  // passive legs to the BTRG SVD gauge lambda^((1-k)/2), then undo it
  // after SVD so the stored tensors keep the original convention.
  const RealT passive_absorb_power =
      static_cast<RealT>(-0.5) * bond_weight_k;
  const Tensor passive_weight_b =
      DiagonalPowerTensor(lambda_b, passive_absorb_power);
  const Tensor passive_weight_c =
      DiagonalPowerTensor(lambda_c, passive_absorb_power);

  Tensor Aw = MultiplyLegByDiagPreserveOrder(A, 1, passive_weight_b);
  Aw = MultiplyLegByDiagPreserveOrder(Aw, 2, passive_weight_c);
  Tensor Bw = MultiplyLegByDiagPreserveOrder(B, 1, passive_weight_b);
  Bw = MultiplyLegByDiagPreserveOrder(Bw, 2, passive_weight_c);

  Tensor theta;
  Contract(&Aw, {0}, &Bw, {0}, &theta);   // [A.b, A.c, B.b, B.c]
  theta.Transpose({3, 0, 1, 2});          // [B.c, A.b | A.c, B.b]

  DeformResult result;
  RealTensor lambda_real;
  SVD(&theta, 2, QNT(0), trunc_err, Dmin, Dmax,
      &result.left, &lambda_real, &result.right,
      &result.actual_truncation_error, &result.kept_dim);
  const Tensor passive_unweight_b =
      DiagonalPowerTensor(lambda_b, -passive_absorb_power);
  const Tensor passive_unweight_c =
      DiagonalPowerTensor(lambda_c, -passive_absorb_power);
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

inline DeformResult DeformB(
    const Tensor &A,
    const Tensor &B,
    const Tensor &lambda_a,
    const Tensor &lambda_b,
    const Tensor &lambda_c,
    const size_t Dmin,
    const size_t Dmax,
    const double trunc_err,
    const RealT bond_weight_k = static_cast<RealT>(-1.0)
) {
  (void)lambda_b;
  // A/B are stored with lambda^(1/2) on each leg. Temporarily move
  // passive legs to the BTRG SVD gauge lambda^((1-k)/2), then undo it
  // after SVD so the stored tensors keep the original convention.
  const RealT passive_absorb_power =
      static_cast<RealT>(-0.5) * bond_weight_k;
  const Tensor passive_weight_a =
      DiagonalPowerTensor(lambda_a, passive_absorb_power);
  const Tensor passive_weight_c =
      DiagonalPowerTensor(lambda_c, passive_absorb_power);

  Tensor Aw = MultiplyLegByDiagPreserveOrder(A, 0, passive_weight_a);
  Aw = MultiplyLegByDiagPreserveOrder(Aw, 2, passive_weight_c);
  Tensor Bw = MultiplyLegByDiagPreserveOrder(B, 0, passive_weight_a);
  Bw = MultiplyLegByDiagPreserveOrder(Bw, 2, passive_weight_c);

  Tensor theta;
  Contract(&Aw, {1}, &Bw, {1}, &theta);   // [A.a, A.c, B.a, B.c]
  theta.Transpose({2, 1, 0, 3});          // [B.a, A.c | A.a, B.c]

  DeformResult result;
  RealTensor lambda_real;
  SVD(&theta, 2, QNT(0), trunc_err, Dmin, Dmax,
      &result.left, &lambda_real, &result.right,
      &result.actual_truncation_error, &result.kept_dim);
  const Tensor passive_unweight_a =
      DiagonalPowerTensor(lambda_a, -passive_absorb_power);
  const Tensor passive_unweight_c =
      DiagonalPowerTensor(lambda_c, -passive_absorb_power);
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

inline DeformResult DeformC(
    const Tensor &A,
    const Tensor &B,
    const Tensor &lambda_a,
    const Tensor &lambda_b,
    const Tensor &lambda_c,
    const size_t Dmin,
    const size_t Dmax,
    const double trunc_err,
    const RealT bond_weight_k = static_cast<RealT>(-1.0)
) {
  (void)lambda_c;
  // A/B are stored with lambda^(1/2) on each leg. Temporarily move
  // passive legs to the BTRG SVD gauge lambda^((1-k)/2), then undo it
  // after SVD so the stored tensors keep the original convention.
  const RealT passive_absorb_power =
      static_cast<RealT>(-0.5) * bond_weight_k;
  const Tensor passive_weight_a =
      DiagonalPowerTensor(lambda_a, passive_absorb_power);
  const Tensor passive_weight_b =
      DiagonalPowerTensor(lambda_b, passive_absorb_power);

  Tensor Aw = MultiplyLegByDiagPreserveOrder(A, 0, passive_weight_a);
  Aw = MultiplyLegByDiagPreserveOrder(Aw, 1, passive_weight_b);
  Tensor Bw = MultiplyLegByDiagPreserveOrder(B, 0, passive_weight_a);
  Bw = MultiplyLegByDiagPreserveOrder(Bw, 1, passive_weight_b);

  Tensor theta;
  Contract(&Aw, {2}, &Bw, {2}, &theta);   // [A.a, A.b, B.a, B.b]
  theta.Transpose({3, 0, 1, 2});          // [B.b, A.a | A.b, B.a]

  DeformResult result;
  RealTensor lambda_real;
  SVD(&theta, 2, QNT(0), trunc_err, Dmin, Dmax,
      &result.left, &lambda_real, &result.right,
      &result.actual_truncation_error, &result.kept_dim);
  const Tensor passive_unweight_a =
      DiagonalPowerTensor(lambda_a, -passive_absorb_power);
  const Tensor passive_unweight_b =
      DiagonalPowerTensor(lambda_b, -passive_absorb_power);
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

inline Tensor CoarseGrainPrimitive(
    const Tensor &T12,
    const Tensor &T34,
    const Tensor &T56
) {
  // Required index order:
  //   T12: [nc, nb, wa]
  //   T34: [na, nc, wb]
  //   T56: [nb, na, wc]
  // Output:
  //   T : [wa, wb, wc]
  Tensor temp;
  Contract(&T34, {0}, &T56, {1}, &temp);      // [nc, wb, nb, wc]

  Tensor out;
  Contract(&T12, {0, 1}, &temp, {0, 2}, &out);  // [wa, wb, wc]
  return out;
}

inline Tensor CoarseGrainA(
    const DeformResult &deform_a,
    const DeformResult &deform_b,
    const DeformResult &deform_c
) {
  // deform_a.left  = [B.c, A.b, new_a]
  // deform_b.left  = [B.a, A.c, new_b]
  // deform_c.left  = [B.b, A.a, new_c]
  return CoarseGrainPrimitive(
      deform_a.left,
      deform_b.left,
      deform_c.left);
}

inline Tensor CoarseGrainB(
    const DeformResult &deform_a,
    const DeformResult &deform_b,
    const DeformResult &deform_c
) {
  // deform_a.right = [A.c, B.b, new_a]
  // deform_b.right = [A.a, B.c, new_b]
  // deform_c.right = [A.b, B.a, new_c]
  return CoarseGrainPrimitive(
      deform_a.right,
      deform_b.right,
      deform_c.right);
}

inline CoarseGrainResult CoarseGrain(
    const DeformResult &deform_a,
    const DeformResult &deform_b,
    const DeformResult &deform_c
) {
  CoarseGrainResult result;
  result.A = CoarseGrainA(deform_a, deform_b, deform_c);
  result.B = CoarseGrainB(deform_a, deform_b, deform_c);
  result.lambda_a = deform_a.lambda;
  result.lambda_b = deform_b.lambda;
  result.lambda_c = deform_c.lambda;
  return result;
}

}  // namespace honeycomb_ipeps

#endif  // HONEYCOMB_IPEPS_TRG_CORE_H
