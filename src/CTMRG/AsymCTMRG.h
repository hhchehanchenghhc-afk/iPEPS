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
//   C_rd = [left, down]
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
  // Step 1, Eq. (28): QR decompositions of the upper and lower grown halves.
  TensorT R_tu;
  TensorT Q_tu;
  TensorT R_d;
  TensorT Q_d;

  // Step 2, Eq. (29): biorthogonalization through SVD of R_D * R_TU^T.
  // We store sigma_l = Sigma_L, not Sigma_L^2, so Eq. (30)-(31) can use it directly.
  TensorT W_l;
  TensorT Q_l;
  RealTensorT sigma_l;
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
//   C_rd = [left, down]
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

template<typename RealTensorT>
inline RealTensorT TakeSqrtOfAsymCTMRGDiagonal(const RealTensorT &sigma2) {
  using RealT = typename RealTensorT::value_type;
  const auto &shape = sigma2.GetShape();
  if (shape.size() != 2) {
    throw std::invalid_argument("TakeSqrtOfAsymCTMRGDiagonal expects a rank-2 diagonal tensor.");
  }
  RealTensorT sigma(sigma2.GetIndexes());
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
// We store the quantities used in Eq. (30)-(31):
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
  RealTensorT sigma_plus(sigma.GetIndexes());
  const size_t dim = std::min(shape[0], shape[1]);
  for (size_t i = 0; i < dim; ++i) {
    const RealT value = sigma.GetElem({i, i});
    if (std::abs(value) > cutoff) {
      sigma_plus({i, i}) = RealT(1) / value;
    }
  }
  return sigma_plus;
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
//   Pinv_l = [left_pair_0, left_pair_1, chi_l]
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
  TensorT W_sigma;
  qlten::Contract(&W_l_bar, {1}, &sigma_plus, {0}, &W_sigma);//[chi_d, chi_l]
  qlten::Contract(&R_d, {0}, &W_sigma, {0}, Pinv_l);//[left_pair_0, left_pair_1, chi_l]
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
  qlten::Contract(&C_lu_A_u, {0, 1}, &Pinv_l, {0, 1}, C_lu_new);//[right, down]
}

// Eq. (26): A'_L = A_L * T * P_L * Pinv_L.
//
// Projector index meanings in this step:
//   Pinv_l = [A_l.up,   T.up,   chi_top]
//   P_l    = [A_l.down, T.down, chi_bottom]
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
  qlten::Contract(&Pinv_l, {0, 1}, &A_l_T, {0, 2}, &top_renorm);//[chi_top, A_l.down, T.right, T.down]
  qlten::Contract(&top_renorm, {1, 3}, &P_l, {0, 1}, A_l_new);//[up, right-to-T, down]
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
  qlten::Contract(&P_l, {0, 1}, &C_dl_A_d, {0, 1}, C_dl_new);//[up, right]
}

template<typename TensorT>
inline TensorT MakeUnitAsymCTMRGTensor(const TensorT &like) {
  using ElemT = typename TensorT::value_type;
  if (like.IsDefault()) {
    throw std::invalid_argument("Cannot build unit tensor from a default tensor.");
  }
  TensorT out(like.GetIndexes());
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
