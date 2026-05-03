#ifndef ASYM_CTMRG_H
#define ASYM_CTMRG_H

#include "qlten/tensor_manipulation/ten_ctrct.h"
#include "qlten/tensor_manipulation/ten_decomp/ten_qr.h"
#include "qlten/tensor_manipulation/ten_decomp/ten_svd.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ipeps {

// Asymmetric directional CTMRG skeleton.
//
// Primary reference:
//   J. Fishman, S. R. White, and E. M. Stoudenmire,
//   "Faster Methods for Contracting Infinite Two-Dimensional Tensor Networks",
//   arXiv:1711.05881v2.
//
// This header follows the asymmetric CTMRG review in Sec. III B 2:
//   - left-move update equations: Eq. (25)-(27)
//   - QR factorization step: Eq. (28)
//   - biorthogonalization SVD: Eq. (29)
//   - projector construction: Eq. (30)-(31)
//
// The projector construction reviewed there is the modern directional scheme
// commonly used in infinite-PEPS calculations (reviewed as Ref. 51 in the paper).
//
// Planned implementation order:
//   1. Left move: build P_L and P_L^{-1} from Eq. (28)-(31).
//   2. Left move update: renormalize C_LU, A_L, C_DL with Eq. (25)-(27).
//   3. Rotate the same logic to the up/right/down moves.
//   4. Compose a full directional sweep.
//
// Left-move index convention used below:
//   T    = [up, right, down, left]
//   A_u  = [left, down-to-T, right]
//   A_r  = [up, left-to-T, down]
//   A_d  = [left, up-to-T, right]
//   A_l  = [up, right-to-T, down]
//   C_lu = [right, down]
//   C_ur = [down, left]
//   C_rd = [left, up]
//   C_dl = [up, right]
//
// With this convention, Eq. (28) forms:
//   top_half    from {C_lu, A_u, C_ur, A_l, T, A_r}
//   bottom_half from {C_dl, A_d, C_rd, A_l, T, A_r}
enum class CTMRGDirection {
  Left,
  Up,
  Right,
  Down,
};

inline const char *CTMRGDirectionName(const CTMRGDirection direction) {
  switch (direction) {
    case CTMRGDirection::Left:
      return "left";
    case CTMRGDirection::Up:
      return "up";
    case CTMRGDirection::Right:
      return "right";
    case CTMRGDirection::Down:
      return "down";
  }
  return "unknown";
}

template<typename TensorT>
struct AsymCTMRGProjectorPair {
  TensorT P;
  TensorT Pinv;
};

template<typename RealT = double>
struct AsymCTMRGMoveOptions {
  size_t Dmin = 1;
  size_t Dmax = 1;
  double trunc_err = 0.0;
  RealT projector_svd_reltol = static_cast<RealT>(1e-8);
  RealT pseudoinverse_cutoff = static_cast<RealT>(1e-12);
  RealT normalization_eps = static_cast<RealT>(1e-30);
};

template<typename TensorT>
struct AsymCTMRGEnvironment {
  // Eq. (37) / Sec. III B 2 notation:
  //   C_LU -- A_U -- C_UR
  //     |              |
  //   A_L      T      A_R
  //     |              |
  //   C_DL -- A_D -- C_RD
  TensorT C_lu;
  TensorT A_u;
  TensorT C_ur;
  TensorT A_r;
  TensorT C_rd;
  TensorT A_d;
  TensorT C_dl;
  TensorT A_l;
};

template<typename TensorT, typename RealTensorT>
struct AsymCTMRGLeftMoveWorkspace {
  // Legacy Eq. (28)/Appendix A comparison slots. The production left move below
  // follows the peps-torch generic 4x4 projector route directly from the two
  // half-system matrices.
  TensorT R_tu;
  TensorT Q_tu;
  TensorT R_d;
  TensorT Q_d;

  // Step 2, Eq. (29): biorthogonalization through SVD of R_D * R_TU^T.
  // We store sigma_l = Sigma_L, not Sigma_L^2, so Eq. (30)-(31) can use it directly.
  TensorT W_l;
  TensorT Q_l;
  RealTensorT sigma_l;

  // peps-torch generic 4x4 projector path:
  //   overlap = top_half^T * bottom_half = U * sigma_l * V^dag.
  // The projectors are then top_half * conj(U) * sigma_l^{-1/2}
  // and bottom_half * V * sigma_l^{-1/2}.
  TensorT top_half;
  TensorT bottom_half;
};

template<typename TensorT, typename RealTensorT>
struct AsymCTMRGMoveResult {
  AsymCTMRGEnvironment<TensorT> next_env;
  AsymCTMRGProjectorPair<TensorT> projectors;
  AsymCTMRGLeftMoveWorkspace<TensorT, RealTensorT> workspace;
};


//   T    = [up, right, down, left]
//   A_u  = [left, down-to-T, right]
//   A_r  = [up, left-to-T, down]
//   A_d  = [left, up-to-T, right]
//   A_l  = [up, right-to-T, down]
//   C_lu = [right, down]
//   C_ur = [down, left]
//   C_rd = [left, up]
//   C_dl = [up, right]
template<typename TensorT>
inline TensorT BuildTopLeftForProjector(
    const TensorT &C_lu,
    const TensorT &A_u,
    const TensorT &A_l,
    const TensorT &T
) {
  TensorT C_lu_A_l;
  qlten::Contract(&C_lu, {1}, &A_l, {0}, &C_lu_A_l);//[C_right, A_right, A_down]
  TensorT CAA;
  qlten::Contract(&C_lu_A_l, {0}, &A_u, {0}, &CAA);//[AL_right, AL_down, AU_down, Au_right]
  TensorT out;
  qlten::Contract(&CAA, {0,2}, &T, {3,0}, &out);//[AL_down, AU_right, T_right, T_down]
  return out;
}
template<typename TensorT>
inline TensorT BuildTopHalfForProjector(
    const TensorT &C_lu,
    const TensorT &A_u,
    const TensorT &C_ur,
    const TensorT &A_r,
    const TensorT &A_l,
    const TensorT &T
) {
  TensorT L=BuildTopLeftForProjector(C_lu, A_u, A_l, T);
  TensorT A_u_=A_u; TensorT C_ur_=C_ur; TensorT A_r_=A_r; TensorT T_=T;
  A_u_.Transpose({2,1,0});
  T_.Transpose({0,3,2,1}); 
  C_ur_.Transpose({1,0});
  TensorT R=BuildTopLeftForProjector(C_ur_, A_u_, A_r_, T_);
  TensorT top_half;
  qlten::Contract(&L, {1,2}, &R, {1,2}, &top_half);//[AL T AR T]
  return top_half;
}

template<typename TensorT>
inline TensorT BuildBottomHalfForProjector(
    const TensorT &C_dl,
    const TensorT &A_d,
    const TensorT &C_rd,
    const TensorT &A_r,
    const TensorT &A_l,
    const TensorT &T
) {
  TensorT C_dl_=C_dl; TensorT A_d_=A_d; TensorT C_rd_=C_rd; TensorT A_r_=A_r; TensorT A_l_=A_l; TensorT T_=T;
  T_.Transpose({2,1,0,3});
  A_l_.Transpose({2,1,0});
  A_r_.Transpose({2,1,0});
  C_dl_.Transpose({1,0});
  C_rd_.Transpose({1,0});
  TensorT bottom_half;
  bottom_half=BuildTopHalfForProjector(C_dl_, A_d_, C_rd_, A_r_, A_l_, T_);
  return bottom_half;
}

// Eq. (28): QR decompositions of the upper and lower grown halves for the
// left-move projector construction.
template<typename TensorT>
inline void QRStepforProjector(
    const TensorT &C_lu,
    const TensorT &A_u,
    const TensorT &C_ur,
    const TensorT &A_r,
    const TensorT &C_rd,
    const TensorT &A_d,
    const TensorT &C_dl,
    const TensorT &A_l,
    const TensorT &T,
    TensorT *R_tu,
    TensorT *Q_tu,
    TensorT *R_d,
    TensorT *Q_d
) {
  using QNT = typename TensorT::qn_type;
  if (R_tu == nullptr || Q_tu == nullptr || R_d == nullptr || Q_d == nullptr) {
    throw std::invalid_argument("QRStepforProjector got a null output pointer.");
  }
  auto top_half = BuildTopHalfForProjector(C_lu, A_u, C_ur, A_r, A_l, T);
  auto bottom_half = BuildBottomHalfForProjector(C_dl, A_d, C_rd, A_r, A_l, T);
  top_half.Transpose({2,3,0,1});
  bottom_half.Transpose({2,3,0,1});
  const QNT qn0{};
  qlten::QR(&top_half, 2, qn0, Q_tu, R_tu);
  qlten::QR(&bottom_half, 2, qn0, Q_d, R_d);
}

// Appendix A Eq. (A5): factorize the upper and lower half-system transfer
// matrices by SVD instead of the QR decomposition in Eq. (28).
//
// We keep the same downstream data layout as QRStepforProjector:
//   R_tu = [chi_tu, left_pair_0, left_pair_1]
//   R_d  = [chi_d,  left_pair_0, left_pair_1]
// These are the S^{1/2} V^\dagger factors on the left-pair side of the two
// half-system transfer matrices. Keeping the intermediate SVD rank full makes
// this an isolated QR -> SVD replacement; Eq. (29) still performs the CTMRG
// bond-dimension truncation.
template<typename TensorT, typename RealTensorT>
inline void A5SVDStepforProjector(
    const TensorT &C_lu,
    const TensorT &A_u,
    const TensorT &C_ur,
    const TensorT &A_r,
    const TensorT &C_rd,
    const TensorT &A_d,
    const TensorT &C_dl,
    const TensorT &A_l,
    const TensorT &T,
    TensorT *R_tu,
    TensorT *Q_tu,
    TensorT *R_d,
    TensorT *Q_d
) {
  using QNT = typename TensorT::qn_type;
  if (R_tu == nullptr || Q_tu == nullptr || R_d == nullptr || Q_d == nullptr) {
    throw std::invalid_argument("A5SVDStepforProjector got a null output pointer.");
  }

  auto factor_half = [](TensorT half, TensorT *left_pair_factor, TensorT *right_pair_factor) {
    using LocalQNT = typename TensorT::qn_type;
    half.Transpose({2, 3, 0, 1});
    const auto shape = half.GetShape();
    const size_t row_dim = shape[0] * shape[1];
    const size_t col_dim = shape[2] * shape[3];
    const size_t full_rank = std::max<size_t>(1, std::min(row_dim, col_dim));

    TensorT u;
    RealTensorT s;
    TensorT vt;
    typename RealTensorT::value_type actual_trunc_err = 0;
    size_t kept_dim = 0;
    const LocalQNT qn0{};
    qlten::SVD(
        &half,
        2,
        qn0,
        typename RealTensorT::value_type(0),
        full_rank,
        full_rank,
        &u,
        &s,
        &vt,
        &actual_trunc_err,
        &kept_dim
    );

    const RealTensorT s_sqrt = qlten::ElementWiseSqrt(s);
    qlten::Contract(&s_sqrt, {1}, &vt, {0}, left_pair_factor);
    qlten::Contract(&u, {2}, &s_sqrt, {0}, right_pair_factor);
  };

  auto top_half = BuildTopHalfForProjector(C_lu, A_u, C_ur, A_r, A_l, T);
  auto bottom_half = BuildBottomHalfForProjector(C_dl, A_d, C_rd, A_r, A_l, T);
  factor_half(top_half, R_tu, Q_tu);
  factor_half(bottom_half, R_d, Q_d);
}

template<typename RealTensorT>
inline RealTensorT TakeSqrtOfAsymCTMRGDiagonal(const RealTensorT &sigma2) {
  using RealT = typename RealTensorT::value_type;
  const auto &shape = sigma2.GetShape();
  if (shape.size() != 2) {
    throw std::invalid_argument("TakeSqrtOfAsymCTMRGDiagonal expects a rank-2 diagonal tensor.");
  }
  const typename RealTensorT::qn_type qn0{};
  RealTensorT sigma(sigma2.GetIndexes());
  sigma.Fill(qn0, RealT(0));
  const size_t dim = std::min(shape[0], shape[1]);
  for (size_t i = 0; i < dim; ++i) {
    sigma({i, i}) = std::sqrt(std::max(sigma2.GetElem({i, i}), RealT(0)));
  }
  return sigma;
}

// Eq. (29): biorthogonalization SVD for the left-move projector construction.
//
// Inputs from QRStepforProjector have index order
//   R_tu = [chi_tu, left_pair_0, left_pair_1]
//   R_d  = [chi_d,  left_pair_0, left_pair_1]
//
// We first transpose R_tu to
//   R_tu^T = [left_pair_0, left_pair_1, chi_tu]
// and contract the two left-pair legs:
//   overlap = R_d * R_tu^T = [chi_d, chi_tu].
//
// TensorToolkit SVD returns
//   overlap = W_l * sigma2_l * Q_l^dag.
// Here Q_l^dag has index order [chi_l, chi_tu]. TensorToolkit Dag()
// flips index directions but does not reverse the axis order, so we explicitly
// transpose after Dag() to store Q_l in the order used by Eq. (30):
//   W_l     = [chi_d, chi_l]
//   sigma_l = [chi_l, chi_l], with diag(sigma_l) = sqrt(diag(sigma2_l))
//   Q_l     = [chi_tu, chi_l]
template<typename TensorT, typename RealTensorT>
inline void SVDStepforProjector(
    const TensorT &R_tu,
    const TensorT &R_d,
    const AsymCTMRGMoveOptions<typename RealTensorT::value_type> &options,
    TensorT *W_l,
    RealTensorT *sigma_l,
    TensorT *Q_l
) {
  using QNT = typename TensorT::qn_type;
  using RealT = typename RealTensorT::value_type;
  if (W_l == nullptr || sigma_l == nullptr || Q_l == nullptr) {
    throw std::invalid_argument("SVDStepforProjector got a null output pointer.");
  }
  auto R_tu_t = R_tu;
  R_tu_t.Transpose({1, 2, 0});
  TensorT overlap;
  qlten::Contract(&R_d, {1, 2}, &R_tu_t, {0, 1}, &overlap);//[chi_d, chi_tu]

  TensorT Q_l_dag;
  RealTensorT sigma2_l;
  const auto &shape = overlap.GetShape();
  const size_t keep_max = std::max<size_t>(1, std::min({options.Dmax, shape[0], shape[1]}));
  const size_t keep_min = std::min(options.Dmin, keep_max);
  RealT actual_trunc_err = 0;
  size_t kept_dim = 0;
  const QNT qn0{};
  qlten::SVD(
      &overlap,
      1,
      qn0,
      options.trunc_err,
      keep_min,
      keep_max,
      W_l,
      &sigma2_l,
      &Q_l_dag,
      &actual_trunc_err,
      &kept_dim
  );
  *sigma_l = TakeSqrtOfAsymCTMRGDiagonal(sigma2_l);
  *Q_l = Q_l_dag;
  Q_l->Dag();
  Q_l->Transpose({1, 0});
}

template<typename RealTensorT>
inline RealTensorT TakePseudoInverseOfAsymCTMRGDiagonal(
    const RealTensorT &sigma,
    const typename RealTensorT::value_type cutoff
) {
  using RealT = typename RealTensorT::value_type;
  const auto &shape = sigma.GetShape();
  if (shape.size() != 2) {
    throw std::invalid_argument("TakePseudoInverseOfAsymCTMRGDiagonal expects a rank-2 diagonal tensor.");
  }
  const typename RealTensorT::qn_type qn0{};
  RealTensorT sigma_plus(sigma.GetIndexes());
  sigma_plus.Fill(qn0, RealT(0));
  const size_t dim = std::min(shape[0], shape[1]);
  for (size_t i = 0; i < dim; ++i) {
    const RealT value = sigma.GetElem({i, i});
    if (std::abs(value) > cutoff) {
      sigma_plus({i, i}) = RealT(1) / value;
    }
  }
  return sigma_plus;
}

template<typename RealTensorT>
inline RealTensorT TakeInvSqrtOfAsymCTMRGDiagonal(
    const RealTensorT &sigma,
    const typename RealTensorT::value_type rel_cutoff,
    const typename RealTensorT::value_type abs_cutoff
) {
  using RealT = typename RealTensorT::value_type;
  const auto &shape = sigma.GetShape();
  if (shape.size() != 2) {
    throw std::invalid_argument("TakeInvSqrtOfAsymCTMRGDiagonal expects a rank-2 diagonal tensor.");
  }
  const typename RealTensorT::qn_type qn0{};
  RealTensorT sigma_inv_sqrt(sigma.GetIndexes());
  sigma_inv_sqrt.Fill(qn0, RealT(0));
  const size_t dim = std::min(shape[0], shape[1]);
  RealT leading = RealT(0);
  for (size_t i = 0; i < dim; ++i) {
    leading = std::max(leading, std::abs(sigma.GetElem({i, i})));
  }
  const RealT cutoff = std::max(abs_cutoff, rel_cutoff * leading);
  for (size_t i = 0; i < dim; ++i) {
    const RealT value = sigma.GetElem({i, i});
    if (std::abs(value) > cutoff) {
      sigma_inv_sqrt({i, i}) = RealT(1) / std::sqrt(value);
    }
  }
  return sigma_inv_sqrt;
}

// peps-torch generic 4x4 projector construction.
//
// The half tensors use index order
//   top_half    = [top_left_env,    top_center_leg,    top_right_env,    top_right_center_leg]
//   bottom_half = [bottom_left_env, bottom_center_leg, bottom_right_env, bottom_right_center_leg].
//
// This follows ctm.generic.ctm_projectors.ctm_get_projectors_from_matrices:
//   M  = top_half^T * bottom_half,
//   M  = U * S * V^dag,
//   P  = top_half    * conj(U) * S^{-1/2},
//   Pt = bottom_half * V       * S^{-1/2}.
//
// In the local left-move notation, P_l is the projector used on the lower side
// of the updated boundary and Pinv_l is the projector used on the upper side.
template<typename TensorT, typename RealTensorT>
inline void BuildPepsTorchGeneric4x4ProjectorsFromHalves(
    const TensorT &top_half,
    const TensorT &bottom_half,
    const AsymCTMRGMoveOptions<typename RealTensorT::value_type> &options,
    TensorT *P_l,
    TensorT *Pinv_l,
    TensorT *U_out,
    RealTensorT *sigma_out,
    TensorT *V_out
) {
  using QNT = typename TensorT::qn_type;
  using RealT = typename RealTensorT::value_type;
  if (P_l == nullptr || Pinv_l == nullptr || U_out == nullptr
      || sigma_out == nullptr || V_out == nullptr) {
    throw std::invalid_argument("BuildPepsTorchGeneric4x4ProjectorsFromHalves got a null output pointer.");
  }

  auto top_right_left = top_half;
  top_right_left.Transpose({2, 3, 0, 1});
  TensorT overlap;
  qlten::Contract(&top_right_left, {2, 3}, &bottom_half, {0, 1}, &overlap);

  const auto &shape = overlap.GetShape();
  if (shape.size() != 4) {
    throw std::runtime_error("4x4 CTMRG projector overlap should be rank-4.");
  }
  const size_t right_dim = shape[0] * shape[1];
  const size_t keep_max = std::max<size_t>(1, std::min(options.Dmax, right_dim));
  const size_t keep_min = std::min(options.Dmin, keep_max);

  TensorT U;
  RealTensorT sigma;
  TensorT V_dag;
  RealT actual_trunc_err = 0;
  size_t kept_dim = 0;
  const QNT qn0{};
  qlten::SVD(
      &overlap,
      2,
      qn0,
      options.trunc_err,
      keep_min,
      keep_max,
      &U,
      &sigma,
      &V_dag,
      &actual_trunc_err,
      &kept_dim
  );

  const auto sigma_inv_sqrt = TakeInvSqrtOfAsymCTMRGDiagonal(
      sigma,
      options.projector_svd_reltol,
      options.pseudoinverse_cutoff
  );

  TensorT U_conj = U;
  U_conj.Dag();
  TensorT P_raw;
  qlten::Contract(&top_half, {2, 3}, &U_conj, {0, 1}, &P_raw);
  // sigma_inv_sqrt has SVD bond order [mid_in, mid_out]. P_raw carries
  // mid_in, so it must contract with the dual mid_out leg.
  qlten::Contract(&P_raw, {2}, &sigma_inv_sqrt, {1}, P_l);

  TensorT V = V_dag;
  V.Dag();
  V.Transpose({1, 2, 0});
  TensorT Pinv_raw;
  qlten::Contract(&bottom_half, {2, 3}, &V, {0, 1}, &Pinv_raw);
  qlten::Contract(&Pinv_raw, {2}, &sigma_inv_sqrt, {0}, Pinv_l);

  *U_out = U;
  *sigma_out = sigma;
  *V_out = V;
}

// Eq. (30)-(31): construct the left-move projectors from the QR/SVD steps.
//
// Inputs have index order
//   R_tu    = [chi_tu, left_pair_0, left_pair_1]
//   R_d     = [chi_d,  left_pair_0, left_pair_1]
//   W_l     = [chi_d,  chi_l]
//   sigma_l = [chi_l,  chi_l]
//   Q_l     = [chi_tu, chi_l]
//
// Outputs are
//   P_l    = [left_pair_0, left_pair_1, chi_l]
//   Pinv_l = [left_pair_0, left_pair_1, chi_l_dual]
// The two output bond legs are dual to each other. This follows Eq. (30)-(31):
// P_l uses the left leg of sigma_l^+, while Pinv_l uses the right leg.
template<typename TensorT, typename RealTensorT>
inline void BuildProjectorFromR(
    const TensorT &R_tu,
    const TensorT &R_d,
    const TensorT &W_l,
    const RealTensorT &sigma_l,
    const TensorT &Q_l,
    const AsymCTMRGMoveOptions<typename RealTensorT::value_type> &options,
    TensorT *P_l,
    TensorT *Pinv_l
) {
  if (P_l == nullptr || Pinv_l == nullptr) {
    throw std::invalid_argument("BuildProjectorFromR got a null output pointer.");
  }
  const auto sigma_plus = TakePseudoInverseOfAsymCTMRGDiagonal(
      sigma_l,
      options.pseudoinverse_cutoff
  );

  auto R_tu_t = R_tu;
  R_tu_t.Transpose({1, 2, 0});
  TensorT Q_sigma;
  qlten::Contract(&Q_l, {1}, &sigma_plus, {0}, &Q_sigma);//[chi_tu, chi_l]
  qlten::Contract(&R_tu_t, {2}, &Q_sigma, {0}, P_l);//[left_pair_0, left_pair_1, chi_l]

  TensorT W_l_bar = W_l;
  W_l_bar.Dag();
  TensorT R_W;
  qlten::Contract(&R_d, {0}, &W_l_bar, {0}, &R_W);//[left_pair_0, left_pair_1, chi_l_dual]
  qlten::Contract(&R_W, {2}, &sigma_plus, {1}, Pinv_l);//[left_pair_0, left_pair_1, chi_l_dual]
}

template<typename TensorT>
inline TensorT AsymCTMRGDualIndexCopy(const TensorT &tensor) {
  // Low-level helper for cases that need to dualize directions without
  // changing data. Dag() flips directions and conjugates data; the second
  // Conj() cancels the data change. The current generic 4x4 move does not use
  // this in the edge update because P_l and Pinv_l already carry dual legs.
  TensorT out = tensor;
  out.Dag();
  out.GetBlkSparDataTen().Conj();
  return out;
}

// Eq. (25): C'_LU = C_LU * A_U * Pinv_L.
//
// Here Pinv_l is interpreted as
//   Pinv_l = [old_top, old_t_up, chi_top]
// with
//   old_top  = C_lu.down = A_l.up
//   old_t_up = A_u.down-to-T = T.up.
//
// Output index order:
//   C_lu_new = [right, down] = [A_u.right, chi_top]
template<typename TensorT>
inline void UpdateTopCornerForLeftMove(
    const TensorT &C_lu,
    const TensorT &A_u,
    const TensorT &Pinv_l,
    TensorT *C_lu_new
) {
  if (C_lu_new == nullptr) {
    throw std::invalid_argument("UpdateTopCornerForLeftMove got a null output pointer.");
  }
  TensorT C_lu_A_u;
  qlten::Contract(&C_lu, {0}, &A_u, {0}, &C_lu_A_u);//[old_top, old_t_up, A_u.right]
  TensorT out;
  qlten::Contract(&C_lu_A_u, {0, 1}, &Pinv_l, {0, 1}, &out);//[right, down]
  *C_lu_new = out;
}

// Eq. (26): A'_L = A_L * T * P_L * Pinv_L.
//
// Projector index meanings in this step match the generic 4x4 construction:
//   P_l    = [A_l.up,   T.up,   chi_top]
//   Pinv_l = [A_l.down, T.down, chi_bottom]
//
// Output index order:
//   A_l_new = [up, right-to-T, down] = [chi_top, T.right, chi_bottom]
template<typename TensorT>
inline void UpdateLeftEdgeForLeftMove(
    const TensorT &A_l,
    const TensorT &T,
    const TensorT &P_l,
    const TensorT &Pinv_l,
    TensorT *A_l_new
) {
  if (A_l_new == nullptr) {
    throw std::invalid_argument("UpdateLeftEdgeForLeftMove got a null output pointer.");
  }
  TensorT A_l_T;
  qlten::Contract(&A_l, {1}, &T, {3}, &A_l_T);//[A_l.up, A_l.down, T.up, T.right, T.down]
  TensorT top_renorm;
  qlten::Contract(&P_l, {0, 1}, &A_l_T, {0, 2}, &top_renorm);//[chi_top, A_l.down, T.right, T.down]
  TensorT out;
  qlten::Contract(&top_renorm, {1, 3}, &Pinv_l, {0, 1}, &out);//[up, right-to-T, down]
  *A_l_new = out;
}

// Eq. (27): C'_DL = C_DL * A_D * P_L.
//
// Here P_l is interpreted as
//   P_l = [old_bottom, old_t_down, chi_bottom]
// with
//   old_bottom = C_dl.up = A_l.down
//   old_t_down = A_d.up-to-T = T.down.
//
// Output index order:
//   C_dl_new = [up, right] = [chi_bottom, A_d.right]
template<typename TensorT>
inline void UpdateBottomCornerForLeftMove(
    const TensorT &C_dl,
    const TensorT &A_d,
    const TensorT &P_l,
    TensorT *C_dl_new
) {
  if (C_dl_new == nullptr) {
    throw std::invalid_argument("UpdateBottomCornerForLeftMove got a null output pointer.");
  }
  TensorT C_dl_A_d;
  qlten::Contract(&C_dl, {1}, &A_d, {0}, &C_dl_A_d);//[old_bottom, old_t_down, A_d.right]
  TensorT out;
  qlten::Contract(&P_l, {0, 1}, &C_dl_A_d, {0, 1}, &out);//[up, right]
  *C_dl_new = out;
}

// Full left move: build P_L/P_L^{-1} from Eq. (28)-(31), then update the
// three left-boundary tensors with Eq. (25)-(27).
template<typename TensorT, typename RealTensorT>
inline AsymCTMRGMoveResult<TensorT, RealTensorT> AsymCTMRGLeftMove(
    const AsymCTMRGEnvironment<TensorT> &env,
    const TensorT &T,
    const AsymCTMRGMoveOptions<typename RealTensorT::value_type> &options
) {
  AsymCTMRGMoveResult<TensorT, RealTensorT> result;

  result.workspace.top_half = BuildTopHalfForProjector(
      env.C_lu, env.A_u, env.C_ur, env.A_r, env.A_l, T);
  result.workspace.bottom_half = BuildBottomHalfForProjector(
      env.C_dl, env.A_d, env.C_rd, env.A_r, env.A_l, T);

  BuildPepsTorchGeneric4x4ProjectorsFromHalves<TensorT, RealTensorT>(
      result.workspace.top_half,
      result.workspace.bottom_half,
      options,
      &result.projectors.P,
      &result.projectors.Pinv,
      &result.workspace.W_l,
      &result.workspace.sigma_l,
      &result.workspace.Q_l
  );

  result.next_env = env;
  UpdateTopCornerForLeftMove(
      env.C_lu,
      env.A_u,
      result.projectors.Pinv,
      &result.next_env.C_lu
  );
  UpdateLeftEdgeForLeftMove(
      env.A_l,
      T,
      result.projectors.P,
      result.projectors.Pinv,
      &result.next_env.A_l
  );
  UpdateBottomCornerForLeftMove(
      env.C_dl,
      env.A_d,
      result.projectors.P,
      &result.next_env.C_dl
  );

  return result;
}

template<typename TensorT>
inline TensorT AsymCTMRGTransposeCopy(
    const TensorT &tensor,
    const std::vector<size_t> &order
) {
  TensorT out = tensor;
  out.Transpose(order);
  return out;
}

template<typename TensorT>
inline TensorT RotateAsymCTMRGTensorClockwise(const TensorT &T) {
  return AsymCTMRGTransposeCopy(T, {3, 0, 1, 2});
}

template<typename TensorT>
inline TensorT RotateAsymCTMRGTensorCounterClockwise(const TensorT &T) {
  return AsymCTMRGTransposeCopy(T, {1, 2, 3, 0});
}

template<typename TensorT>
inline TensorT RotateAsymCTMRGTensorHalfTurn(const TensorT &T) {
  return AsymCTMRGTransposeCopy(T, {2, 3, 0, 1});
}

template<typename TensorT>
inline AsymCTMRGEnvironment<TensorT> RotateAsymCTMRGEnvironmentClockwise(
    const AsymCTMRGEnvironment<TensorT> &env
) {
  return {
      env.C_dl,
      AsymCTMRGTransposeCopy(env.A_l, {2, 1, 0}),
      env.C_lu,
      env.A_u,
      env.C_ur,
      AsymCTMRGTransposeCopy(env.A_r, {2, 1, 0}),
      env.C_rd,
      env.A_d,
  };
}

template<typename TensorT>
inline AsymCTMRGEnvironment<TensorT> RotateAsymCTMRGEnvironmentCounterClockwise(
    const AsymCTMRGEnvironment<TensorT> &env
) {
  return {
      env.C_ur,
      env.A_r,
      env.C_rd,
      AsymCTMRGTransposeCopy(env.A_d, {2, 1, 0}),
      env.C_dl,
      env.A_l,
      env.C_lu,
      AsymCTMRGTransposeCopy(env.A_u, {2, 1, 0}),
  };
}

template<typename TensorT>
inline AsymCTMRGEnvironment<TensorT> RotateAsymCTMRGEnvironmentHalfTurn(
    const AsymCTMRGEnvironment<TensorT> &env
) {
  return {
      env.C_rd,
      AsymCTMRGTransposeCopy(env.A_d, {2, 1, 0}),
      env.C_dl,
      AsymCTMRGTransposeCopy(env.A_l, {2, 1, 0}),
      env.C_lu,
      AsymCTMRGTransposeCopy(env.A_u, {2, 1, 0}),
      env.C_ur,
      AsymCTMRGTransposeCopy(env.A_r, {2, 1, 0}),
  };
}

// Directional wrappers rotate the requested move into the left-move frame,
// reuse AsymCTMRGLeftMove, then rotate next_env back to the caller's frame.
// Projectors and workspace remain in the internal left-move frame.
template<typename TensorT, typename RealTensorT>
inline AsymCTMRGMoveResult<TensorT, RealTensorT> AsymCTMRGRightMove(
    const AsymCTMRGEnvironment<TensorT> &env,
    const TensorT &T,
    const AsymCTMRGMoveOptions<typename RealTensorT::value_type> &options
) {
  auto rotated_env = RotateAsymCTMRGEnvironmentHalfTurn(env);
  auto rotated_T = RotateAsymCTMRGTensorHalfTurn(T);
  auto result = AsymCTMRGLeftMove<TensorT, RealTensorT>(
      rotated_env, rotated_T, options);
  result.next_env = RotateAsymCTMRGEnvironmentHalfTurn(result.next_env);
  return result;
}

template<typename TensorT, typename RealTensorT>
inline AsymCTMRGMoveResult<TensorT, RealTensorT> AsymCTMRGUpMove(
    const AsymCTMRGEnvironment<TensorT> &env,
    const TensorT &T,
    const AsymCTMRGMoveOptions<typename RealTensorT::value_type> &options
) {
  auto rotated_env = RotateAsymCTMRGEnvironmentCounterClockwise(env);
  auto rotated_T = RotateAsymCTMRGTensorCounterClockwise(T);
  auto result = AsymCTMRGLeftMove<TensorT, RealTensorT>(
      rotated_env, rotated_T, options);
  result.next_env = RotateAsymCTMRGEnvironmentClockwise(result.next_env);
  return result;
}

template<typename TensorT, typename RealTensorT>
inline AsymCTMRGMoveResult<TensorT, RealTensorT> AsymCTMRGDownMove(
    const AsymCTMRGEnvironment<TensorT> &env,
    const TensorT &T,
    const AsymCTMRGMoveOptions<typename RealTensorT::value_type> &options
) {
  auto rotated_env = RotateAsymCTMRGEnvironmentClockwise(env);
  auto rotated_T = RotateAsymCTMRGTensorClockwise(T);
  auto result = AsymCTMRGLeftMove<TensorT, RealTensorT>(
      rotated_env, rotated_T, options);
  result.next_env = RotateAsymCTMRGEnvironmentCounterClockwise(result.next_env);
  return result;
}

template<typename TensorT, typename RealTensorT>
inline AsymCTMRGMoveResult<TensorT, RealTensorT> AsymCTMRGMove(
    const CTMRGDirection direction,
    const AsymCTMRGEnvironment<TensorT> &env,
    const TensorT &T,
    const AsymCTMRGMoveOptions<typename RealTensorT::value_type> &options
) {
  switch (direction) {
    case CTMRGDirection::Left:
      return AsymCTMRGLeftMove<TensorT, RealTensorT>(env, T, options);
    case CTMRGDirection::Up:
      return AsymCTMRGUpMove<TensorT, RealTensorT>(env, T, options);
    case CTMRGDirection::Right:
      return AsymCTMRGRightMove<TensorT, RealTensorT>(env, T, options);
    case CTMRGDirection::Down:
      return AsymCTMRGDownMove<TensorT, RealTensorT>(env, T, options);
  }
  throw std::invalid_argument("Unknown CTMRG direction.");
}

template<typename TensorT>
inline TensorT MakeUnitAsymCTMRGTensor(const TensorT &like) {
  using ElemT = typename TensorT::value_type;
  if (like.IsDefault()) {
    throw std::invalid_argument("Cannot build unit tensor from a default tensor.");
  }
  const typename TensorT::qn_type qn0{};
  TensorT out(like.GetIndexes());
  out.Fill(qn0, ElemT(0));
  const auto &shape = like.GetShape();
  if (shape.size() == 2) {
    const size_t dim = std::min(shape[0], shape[1]);
    for (size_t i = 0; i < dim; ++i) {
      out({i, i}) = ElemT(1);
    }
    return out;
  }
  if (shape.size() == 3) {
    const size_t dim = std::min(shape[0], shape[2]);
    for (size_t j = 0; j < shape[1]; ++j){
      for (size_t i = 0; i < dim; ++i) {
        out({i, j, i}) = ElemT(1);
      }
    }
    return out;
  }
  throw std::runtime_error("Unit AsymCTMRG tensor expects rank-2 corners or rank-3 edges.");
}

template<typename TensorT>
inline AsymCTMRGEnvironment<TensorT> MakeUnitAsymCTMRGEnvironment(
    const AsymCTMRGEnvironment<TensorT> &prototype_env
) {
  return {
      MakeUnitAsymCTMRGTensor(prototype_env.C_lu),
      MakeUnitAsymCTMRGTensor(prototype_env.A_u),
      MakeUnitAsymCTMRGTensor(prototype_env.C_ur),
      MakeUnitAsymCTMRGTensor(prototype_env.A_r),
      MakeUnitAsymCTMRGTensor(prototype_env.C_rd),
      MakeUnitAsymCTMRGTensor(prototype_env.A_d),
      MakeUnitAsymCTMRGTensor(prototype_env.C_dl),
      MakeUnitAsymCTMRGTensor(prototype_env.A_l),
  };
}

template<typename TensorT>
inline TensorT ReadAsymCTMRGTensor(const std::filesystem::path &path) {
  std::ifstream is(path, std::ios::binary);
  if (!is) {
    throw std::runtime_error("Failed to open tensor file: " + path.string());
  }
  TensorT tensor;
  tensor.StreamRead(is);
  if (!is) {
    throw std::runtime_error("Failed to read tensor file: " + path.string());
  }
  return tensor;
}

inline bool HasAsymCTMRGInitData(const std::filesystem::path &dir) {
  return std::filesystem::exists(dir / "C_lu.tensor") &&
         std::filesystem::exists(dir / "A_u.tensor") &&
         std::filesystem::exists(dir / "C_ur.tensor") &&
         std::filesystem::exists(dir / "A_r.tensor") &&
         std::filesystem::exists(dir / "C_rd.tensor") &&
         std::filesystem::exists(dir / "A_d.tensor") &&
         std::filesystem::exists(dir / "C_dl.tensor") &&
         std::filesystem::exists(dir / "A_l.tensor");
}

template<typename TensorT, typename MakeUnitEnvFn>
inline AsymCTMRGEnvironment<TensorT> InitializeAsymCTMRGEnvironment(
    const std::filesystem::path &dir,
    MakeUnitEnvFn make_unit_env
) {
  if (!HasAsymCTMRGInitData(dir)) {
    return make_unit_env();
  }
  AsymCTMRGEnvironment<TensorT> env;
  env.C_lu = ReadAsymCTMRGTensor<TensorT>(dir / "C_lu.tensor");
  env.A_u = ReadAsymCTMRGTensor<TensorT>(dir / "A_u.tensor");
  env.C_ur = ReadAsymCTMRGTensor<TensorT>(dir / "C_ur.tensor");
  env.A_r = ReadAsymCTMRGTensor<TensorT>(dir / "A_r.tensor");
  env.C_rd = ReadAsymCTMRGTensor<TensorT>(dir / "C_rd.tensor");
  env.A_d = ReadAsymCTMRGTensor<TensorT>(dir / "A_d.tensor");
  env.C_dl = ReadAsymCTMRGTensor<TensorT>(dir / "C_dl.tensor");
  env.A_l = ReadAsymCTMRGTensor<TensorT>(dir / "A_l.tensor");
  return env;
}


}  // namespace ipeps

#endif  // ASYM_CTMRG_H
