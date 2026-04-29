#include "hamiltonian.h"
#include "simple_update.h"
#include "environment.h"
#include "impurity_operator.h"
#include "impurity_trg.h"

#include <filesystem>
#include <iostream>
#include <random>

using namespace honeycomb_ipeps;

int main() {
  const size_t D = 4, chi = 30, sweeps = 20;
  const double eps = 1e-2, delta = 20.0, mu = 1.0, trunc = 1e-12;
  const std::filesystem::path out = "IdTest_out";
  Hamiltonian ham(delta, mu);
  auto vin = IndexT({QNSctT(QNT(0), D / 2), QNSctT(QNT(1), D - D / 2)}, TenIndexDirType::IN);
  auto vout = IndexT({QNSctT(QNT(0), D / 2), QNSctT(QNT(1), D - D / 2)}, TenIndexDirType::OUT);
  Tensor A({ham.PhysIndexIn(), vin, vin, vin}), B({ham.PhysIndexIn(), vout, vout, vout});
  Tensor la({vin, vout}), lb({vin, vout}), lc({vin, vout});
  std::mt19937_64 rng(1234); std::uniform_real_distribution<double> dist(-1.0, 1.0);
  A.Fill(QNT(0), ElemT(0.0, 0.0)); B.Fill(QNT(0), ElemT(0.0, 0.0)); la.Fill(QNT(0), 0.0); lb.Fill(QNT(0), 0.0); lc.Fill(QNT(0), 0.0);
  for (size_t i = 0; i < D; ++i) la.SetElem({i, i}, 1.0), lb.SetElem({i, i}, 1.0), lc.SetElem({i, i}, 1.0);
  auto init = [&](Tensor &T) { auto s = T.GetShape(); for (size_t m = 0; m < s[0]; ++m) for (size_t a = 0; a < s[1]; ++a) for (size_t b = 0; b < s[2]; ++b) for (size_t c = 0; c < s[3]; ++c) if ((int(T.GetIndex(0).GetQNSctFromActualCoor(m).GetQn() == QNT(1)) + int(T.GetIndex(1).GetQNSctFromActualCoor(a).GetQn() == QNT(1)) + int(T.GetIndex(2).GetQNSctFromActualCoor(b).GetQn() == QNT(1)) + int(T.GetIndex(3).GetQNSctFromActualCoor(c).GetQn() == QNT(1))) % 2 == 0) T.SetElem({m, a, b, c}, ElemT(dist(rng), dist(rng))); };
  init(A); init(B);
  auto gx = ham.EvolutionGate(BondDir::X, eps), gy = ham.EvolutionGate(BondDir::Y, eps), gz = ham.EvolutionGate(BondDir::Z, eps);
  for (size_t n = 0; n < sweeps; ++n) SimpleUpdateSweep(A, B, gx, gy, gz, la, lb, lc, 1, D, trunc);

  EnvironmentIOOptions envio; envio.root_dir = out / "environment";
  auto envinit = InitializeDoubleLayer(A, B, la, lb, lc);
  auto env0 = MakeEnvironmentState(envinit);
  auto env1 = EnvironmentRGStep(env0, 1, chi, trunc);
  auto idid = RunImpurityFirstStep(A, B, la, lb, lc, MakeTwoSiteOperator("Id", "Id", "X"), env1.artifacts, 1, chi, trunc).state;
  SaveEnvironmentCheckpoint(envio, env0); SaveEnvironmentStepArtifacts(envio, env1.artifacts); SaveEnvironmentCheckpoint(envio, env1.next_state);
  WriteTensorToFile(idid.A, out / "idid_A.tensor"); WriteTensorToFile(idid.B, out / "idid_B.tensor");
  auto scalar = [&](const Tensor &X, const Tensor &Y) {
    Tensor Xw = X, Yw = Y, z;
    Contract(&Xw, {0, 1, 2}, &Yw, {0, 1, 2}, &z);
    return ElemT(z());
  };
  const ElemT denom = scalar(env1.next_state.A, env1.next_state.B);
  std::cout << "id_id = " << scalar(idid.A, idid.B) / denom << "\n";
  return 0;
}
