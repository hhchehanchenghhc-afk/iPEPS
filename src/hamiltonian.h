#ifndef HONEYCOMB_IPEPS_HAMILTONIAN_H
#define HONEYCOMB_IPEPS_HAMILTONIAN_H

#include "qlten/qlten.h"
#include "qlten/framework/hp_numeric/lapack.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace honeycomb_ipeps {

using namespace qlten;

using QNT = special_qn::fZ2QN;
using ElemT = QLTEN_Complex;
using Tensor = QLTensor<ElemT, QNT>;
using IndexT = Index<QNT>;
using QNSctT = QNSector<QNT>;

enum class BondDir { X, Y, Z };

namespace detail {

inline constexpr size_t local_to_ql[3] = {
    0,  // |up>
    2,  // |hole>
    1   // |down>
};

inline constexpr int ql_parity[3] = {
    0,  // |up>
    0,  // |down>
    1   // |hole>
};

struct LocalOps {
  using CD = std::complex<double>;
  static constexpr size_t N = 3;

  CD id[N * N] = {};
  CD cpu[N * N] = {};
  CD cmu[N * N] = {};
  CD cpd[N * N] = {};
  CD cmd[N * N] = {};
  CD sp[N * N] = {};
  CD sm[N * N] = {};
  CD sz[N * N] = {};
  CD nh[N * N] = {};

  LocalOps() {
    auto I = [](size_t r, size_t c) { return r * N + c; };

    id[I(0, 0)] = 1.0;
    id[I(1, 1)] = 1.0;
    id[I(2, 2)] = 1.0;

    cpu[I(0, 1)] = 1.0;  // |hole> -> |up>
    cmu[I(1, 0)] = 1.0;  // |up>   -> |hole>
    cpd[I(2, 1)] = 1.0;  // |hole> -> |down>
    cmd[I(1, 2)] = 1.0;  // |down> -> |hole>

    sp[I(0, 2)] = 1.0;   // |down> -> |up>
    sm[I(2, 0)] = 1.0;   // |up>   -> |down>
    sz[I(0, 0)] = 0.5;
    sz[I(2, 2)] = -0.5;

    nh[I(1, 1)] = 1.0;   // hole projector
  }
};

}  // namespace detail

class Hamiltonian {
 public:
  static constexpr size_t kPhysDim = 3;

  Hamiltonian(double delta, double mu)
      : delta_(delta), mu_(mu) {
    BuildPhysicalIndices_();
    BuildSingleSiteOperators_();
  }

  const Tensor &Id() const { return id_; }
  const Tensor &Cpu() const { return cpu_; }
  const Tensor &Cmu() const { return cmu_; }
  const Tensor &Cpd() const { return cpd_; }
  const Tensor &Cmd() const { return cmd_; }
  const Tensor &Sp() const { return sp_; }
  const Tensor &Sm() const { return sm_; }
  const Tensor &Sx() const { return sx_; }
  const Tensor &Sy() const { return sy_; }
  const Tensor &Sz() const { return sz_; }
  const Tensor &Nh() const { return nh_; }

  const IndexT &PhysIndexOut() const { return phys_out_; }
  const IndexT &PhysIndexIn() const { return phys_in_; }

  double Delta() const { return delta_; }
  double Mu() const { return mu_; }

  Tensor BondHamiltonian(BondDir dir) const {
    return DenseToQLTensor_(BuildBondHamiltonianDense_(dir));
  }

  Tensor EvolutionGate(BondDir dir, double epsilon) const {
    using CD = std::complex<double>;
    constexpr size_t dim2 = kPhysDim * kPhysDim;

    auto H = BuildBondHamiltonianDense_(dir);
    std::vector<double> D(dim2 * dim2, 0.0);
    std::vector<CD> V(dim2 * dim2, 0.0);

    const auto info = hp_numeric::SymMatEVD(H.data(), dim2, D.data(), V.data());
    if (info != 0) {
      std::cerr << "SymMatEVD failed, info = " << info << std::endl;
      std::abort();
    }

    std::vector<CD> U(dim2 * dim2, 0.0);
    for (size_t x = 0; x < dim2; ++x) {
      for (size_t y = 0; y < dim2; ++y) {
        CD sum = 0.0;
        for (size_t z = 0; z < dim2; ++z) {
          sum += V[x * dim2 + z]
              * std::exp(-epsilon * D[z * dim2 + z])
              * std::conj(V[y * dim2 + z]);
        }
        U[x * dim2 + y] = sum;
      }
    }

    return DenseToQLTensor_(U);
  }

 private:
  using CD = std::complex<double>;

  double delta_;
  double mu_;

  IndexT phys_out_;
  IndexT phys_in_;

  Tensor id_;
  Tensor cpu_;
  Tensor cmu_;
  Tensor cpd_;
  Tensor cmd_;
  Tensor sp_;
  Tensor sm_;
  Tensor sx_;
  Tensor sy_;
  Tensor sz_;
  Tensor nh_;

  void BuildPhysicalIndices_() {
    QNSctT even_sct(QNT(0), 2);
    QNSctT odd_sct(QNT(1), 1);
    phys_out_ = IndexT({even_sct, odd_sct}, TenIndexDirType::OUT);
    phys_in_ = IndexT({even_sct, odd_sct}, TenIndexDirType::IN);
  }

  void BuildSingleSiteOperators_() {
    auto make_op = [&]() { return Tensor({phys_in_, phys_out_}); };

    id_ = make_op();
    for (size_t i = 0; i < kPhysDim; ++i) {
      id_(i, i) = 1.0;
    }

    cpu_ = make_op();
    cpu_(0, 2) = 1.0;

    cmu_ = make_op();
    cmu_(2, 0) = 1.0;

    cpd_ = make_op();
    cpd_(1, 2) = 1.0;

    cmd_ = make_op();
    cmd_(2, 1) = 1.0;

    sp_ = make_op();
    sp_(0, 1) = 1.0;

    sm_ = make_op();
    sm_(1, 0) = 1.0;

    sx_ = make_op();
    sx_(0, 1) = 0.5;
    sx_(1, 0) = 0.5;

    sy_ = make_op();
    sy_(0, 1) = ElemT(0.0, -0.5);
    sy_(1, 0) = ElemT(0.0, 0.5);

    sz_ = make_op();
    sz_(0, 0) = 0.5;
    sz_(1, 1) = -0.5;

    nh_ = make_op();
    nh_(2, 2) = 1.0;
  }

  std::vector<CD> BuildBondHamiltonianDense_(BondDir dir) const {
    constexpr size_t ss = kPhysDim;
    constexpr size_t dim2 = ss * ss;

    detail::LocalOps ops;
    auto I = [](size_t r, size_t c) { return r * ss + c; };

    std::vector<CD> H(dim2 * dim2, 0.0);

    for (size_t m2B = 0; m2B < ss; ++m2B) {
      for (size_t m2A = 0; m2A < ss; ++m2A) {
        for (size_t m1B = 0; m1B < ss; ++m1B) {
          for (size_t m1A = 0; m1A < ss; ++m1A) {
            const size_t row = m1A + m1B * ss;
            const size_t col = m2A + m2B * ss;

            CD val = -delta_ * (
                ops.cpu[I(m2A, m1A)] * ops.cmu[I(m2B, m1B)] +
                ops.cmu[I(m2A, m1A)] * ops.cpu[I(m2B, m1B)] +
                ops.cpd[I(m2A, m1A)] * ops.cmd[I(m2B, m1B)] +
                ops.cmd[I(m2A, m1A)] * ops.cpd[I(m2B, m1B)]);

            switch (dir) {
              case BondDir::X:
                val += 0.25
                    * (ops.sp[I(m2A, m1A)] + ops.sm[I(m2A, m1A)])
                    * (ops.sp[I(m2B, m1B)] + ops.sm[I(m2B, m1B)]);
                break;
              case BondDir::Y:
                val -= 0.25
                    * (ops.sp[I(m2A, m1A)] - ops.sm[I(m2A, m1A)])
                    * (ops.sp[I(m2B, m1B)] - ops.sm[I(m2B, m1B)]);
                break;
              case BondDir::Z:
                val += ops.sz[I(m2A, m1A)] * ops.sz[I(m2B, m1B)];
                break;
            }

            val += (mu_ / 3.0) * (
                ops.nh[I(m2A, m1A)] * ops.id[I(m2B, m1B)] +
                ops.id[I(m2A, m1A)] * ops.nh[I(m2B, m1B)]);

            H[row * dim2 + col] += val;
          }
        }
      }
    }

    return H;
  }

  Tensor DenseToQLTensor_(const std::vector<CD> &M) const {
    constexpr size_t ss = kPhysDim;
    constexpr size_t dim2 = ss * ss;

    assert(M.size() == dim2 * dim2);

    Tensor ten({phys_in_, phys_in_, phys_out_, phys_out_});

    for (size_t m1A = 0; m1A < ss; ++m1A) {
      for (size_t m1B = 0; m1B < ss; ++m1B) {
        for (size_t m2A = 0; m2A < ss; ++m2A) {
          for (size_t m2B = 0; m2B < ss; ++m2B) {
            const CD val = M[(m1A + m1B * ss) * dim2 + (m2A + m2B * ss)];
            if (std::abs(val) < 1e-15) {
              continue;
            }

            const size_t q1A = detail::local_to_ql[m1A];
            const size_t q1B = detail::local_to_ql[m1B];
            const size_t q2A = detail::local_to_ql[m2A];
            const size_t q2B = detail::local_to_ql[m2B];

            const int p_in =
                (detail::ql_parity[q1A] + detail::ql_parity[q1B]) % 2;
            const int p_out =
                (detail::ql_parity[q2A] + detail::ql_parity[q2B]) % 2;
            if (p_in != p_out) {
              continue;
            }

            ten(q2B, q2A, q1A, q1B) = val;
          }
        }
      }
    }
    ten.Transpose({1,0,2,3});
    return ten;
  }
};

}  // namespace honeycomb_ipeps

#endif  // HONEYCOMB_IPEPS_HAMILTONIAN_H
