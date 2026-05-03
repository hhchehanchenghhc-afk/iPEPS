#include "AsymCTMRG.h"

#include "qlten/qlten.h"

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using QNT = qlten::special_qn::TrivialRepQN;
using IndexT = qlten::Index<QNT>;
using QNSctT = qlten::QNSector<QNT>;
using Tensor = qlten::QLTensor<qlten::QLTEN_Double, QNT>;
using RealTensor = qlten::QLTensor<qlten::QLTEN_Double, QNT>;

struct BenchmarkParams {
  double beta = 0.4;
  double coupling = 1.0;
  size_t chi = 2;
  size_t sweeps = 4;
  size_t exact_grid = 300;
  double trunc_err = 1e-12;
  double projector_svd_reltol = 1e-8;
  double pseudoinverse_cutoff = 0.0;
  double convergence_tol = 1e-10;
  double max_abs_error = 0.1;
  uint64_t init_seed = 0x43544d5247495349ULL;
  bool check_error = true;
  bool verbose = false;
};

Tensor MakeZ2IsingTensorURDL(const double beta, const double coupling) {
  const double k = beta * coupling;
  const double lambda_even = std::cosh(k);
  const double lambda_odd = std::sinh(k);
  const double sqrt_lambda[2] = {
      std::sqrt(lambda_even), std::sqrt(lambda_odd)};

  const QNSctT sector(QNT::Zero(), 2);
  const IndexT left({sector}, qlten::TenIndexDirType::IN);
  const IndexT down({sector}, qlten::TenIndexDirType::IN);
  const IndexT right({sector}, qlten::TenIndexDirType::OUT);
  const IndexT up({sector}, qlten::TenIndexDirType::OUT);

  Tensor tensor_ldru({left, down, right, up});
  tensor_ldru.Fill(QNT::Zero(), 0.0);
  for (size_t l = 0; l < 2; ++l) {
    for (size_t d = 0; d < 2; ++d) {
      for (size_t r = 0; r < 2; ++r) {
        for (size_t u = 0; u < 2; ++u) {
          if ((l + d + r + u) % 2 != 0) {
            continue;
          }
          const double value = 2.0 * sqrt_lambda[l] * sqrt_lambda[d]
              * sqrt_lambda[r] * sqrt_lambda[u];
          tensor_ldru.SetElem({l, d, r, u}, value);
        }
      }
    }
  }

  tensor_ldru.Transpose({3, 2, 1, 0});
  return tensor_ldru;
}

Tensor MakeIdentityTensorLike(const Tensor &T) {
  Tensor identity(T.GetIndexes());
  identity.Fill(QNT::Zero(), 0.0);
  const auto shape = T.GetShape();
  if (shape.size() != 4 || shape[0] != shape[2] || shape[1] != shape[3]) {
    throw std::runtime_error("Identity tensor expects matching up/down and right/left dimensions.");
  }
  for (size_t u = 0; u < shape[0]; ++u) {
    for (size_t r = 0; r < shape[1]; ++r) {
      identity.SetElem({u, r, u, r}, 1.0);
    }
  }
  return identity;
}

uint64_t SplitMix64(uint64_t value) {
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}

double DeterministicSignedValue(
    const uint64_t seed,
    const uint64_t tensor_id,
    const uint64_t flat_index
) {
  const uint64_t mixed = SplitMix64(
      seed
      + 0x9e3779b97f4a7c15ULL * (tensor_id + 1)
      + 0xbf58476d1ce4e5b9ULL * (flat_index + 1));
  constexpr double inv_2_pow_53 = 1.0 / 9007199254740992.0;
  const double uniform01 = static_cast<double>(mixed >> 11) * inv_2_pow_53;
  return 2.0 * uniform01 - 1.0;
}

void FillDeterministicSignedTensor(
    Tensor &tensor,
    const uint64_t seed,
    const uint64_t tensor_id
) {
  const QNT qn0{};
  tensor.Fill(qn0, 0.0);
  const auto shape = tensor.GetShape();

  if (shape.size() == 2) {
    for (size_t i = 0; i < shape[0]; ++i) {
      for (size_t j = 0; j < shape[1]; ++j) {
        const uint64_t flat = i * shape[1] + j;
        tensor.SetElem({i, j}, DeterministicSignedValue(seed, tensor_id, flat));
      }
    }
    return;
  }

  if (shape.size() == 3) {
    for (size_t i = 0; i < shape[0]; ++i) {
      for (size_t j = 0; j < shape[1]; ++j) {
        for (size_t k = 0; k < shape[2]; ++k) {
          const uint64_t flat = (i * shape[1] + j) * shape[2] + k;
          tensor.SetElem({i, j, k}, DeterministicSignedValue(seed, tensor_id, flat));
        }
      }
    }
    return;
  }

  throw std::runtime_error("Deterministic CTMRG environment expects rank-2 corners or rank-3 edges.");
}

ipeps::AsymCTMRGEnvironment<Tensor> MakeInitialEnvironment(
    const Tensor &T,
    const size_t chi,
    const uint64_t init_seed
) {
  if (chi == 0) {
    throw std::invalid_argument("Initial CTMRG environment chi must be positive.");
  }
  const auto t_up = T.GetIndex(0);
  const auto t_right = T.GetIndex(1);
  const auto t_down = T.GetIndex(2);
  const auto t_left = T.GetIndex(3);

  const QNSctT env_sector(QNT::Zero(), chi);
  const IndexT horizontal_in({env_sector}, qlten::TenIndexDirType::IN);
  const IndexT horizontal_out({env_sector}, qlten::TenIndexDirType::OUT);
  const IndexT vertical_in({env_sector}, qlten::TenIndexDirType::IN);
  const IndexT vertical_out({env_sector}, qlten::TenIndexDirType::OUT);

  ipeps::AsymCTMRGEnvironment<Tensor> env;
  env.C_lu = Tensor({horizontal_out, vertical_out});
  env.A_u = Tensor({horizontal_in, qlten::InverseIndex(t_up), horizontal_out});
  env.C_ur = Tensor({vertical_out, horizontal_in});
  env.A_r = Tensor({vertical_in, qlten::InverseIndex(t_right), vertical_out});
  env.C_rd = Tensor({horizontal_in, vertical_in});
  env.A_d = Tensor({horizontal_in, qlten::InverseIndex(t_down), horizontal_out});
  env.C_dl = Tensor({vertical_in, horizontal_out});
  env.A_l = Tensor({vertical_in, qlten::InverseIndex(t_left), vertical_out});

  FillDeterministicSignedTensor(env.C_lu, init_seed, 0);
  FillDeterministicSignedTensor(env.A_u, init_seed, 1);
  FillDeterministicSignedTensor(env.C_ur, init_seed, 2);
  FillDeterministicSignedTensor(env.A_r, init_seed, 3);
  FillDeterministicSignedTensor(env.C_rd, init_seed, 4);
  FillDeterministicSignedTensor(env.A_d, init_seed, 5);
  FillDeterministicSignedTensor(env.C_dl, init_seed, 6);
  FillDeterministicSignedTensor(env.A_l, init_seed, 7);
  return env;
}

double MaxAbsTensor(const Tensor &tensor) {
  double max_abs = 0.0;
  const auto shape = tensor.GetShape();
  if (shape.size() == 2) {
    for (size_t i = 0; i < shape[0]; ++i) {
      for (size_t j = 0; j < shape[1]; ++j) {
        max_abs = std::max(max_abs, std::abs(tensor.GetElem({i, j})));
      }
    }
    return max_abs;
  }
  if (shape.size() == 3) {
    for (size_t i = 0; i < shape[0]; ++i) {
      for (size_t j = 0; j < shape[1]; ++j) {
        for (size_t k = 0; k < shape[2]; ++k) {
          max_abs = std::max(max_abs, std::abs(tensor.GetElem({i, j, k})));
        }
      }
    }
    return max_abs;
  }
  throw std::runtime_error("CTMRG normalization expects rank-2 corners or rank-3 edges.");
}

double NormalizeTensor(Tensor &tensor, const double eps = 1e-30) {
  const double norm = MaxAbsTensor(tensor);
  if (norm > eps) {
    tensor *= 1.0 / norm;
  }
  return norm;
}

void NormalizeEnvironment(ipeps::AsymCTMRGEnvironment<Tensor> &env) {
  NormalizeTensor(env.C_lu);
  NormalizeTensor(env.A_u);
  NormalizeTensor(env.C_ur);
  NormalizeTensor(env.A_r);
  NormalizeTensor(env.C_rd);
  NormalizeTensor(env.A_d);
  NormalizeTensor(env.C_dl);
  NormalizeTensor(env.A_l);
}

struct MovedBoundaryScales {
  double first_corner = 1.0;
  double edge = 1.0;
  double second_corner = 1.0;
};

MovedBoundaryScales NormalizeMovedBoundary(
    ipeps::AsymCTMRGEnvironment<Tensor> &env,
    const ipeps::CTMRGDirection direction
) {
  MovedBoundaryScales scales;
  switch (direction) {
    case ipeps::CTMRGDirection::Left:
      scales.first_corner = NormalizeTensor(env.C_lu);
      scales.edge = NormalizeTensor(env.A_l);
      scales.second_corner = NormalizeTensor(env.C_dl);
      return scales;
    case ipeps::CTMRGDirection::Up:
      scales.first_corner = NormalizeTensor(env.C_lu);
      scales.edge = NormalizeTensor(env.A_u);
      scales.second_corner = NormalizeTensor(env.C_ur);
      return scales;
    case ipeps::CTMRGDirection::Right:
      scales.first_corner = NormalizeTensor(env.C_ur);
      scales.edge = NormalizeTensor(env.A_r);
      scales.second_corner = NormalizeTensor(env.C_rd);
      return scales;
    case ipeps::CTMRGDirection::Down:
      scales.first_corner = NormalizeTensor(env.C_dl);
      scales.edge = NormalizeTensor(env.A_d);
      scales.second_corner = NormalizeTensor(env.C_rd);
      return scales;
  }
  throw std::invalid_argument("Unknown CTMRG direction for normalization.");
}

void PrintTensorShape(const char *name, const Tensor &tensor) {
  std::cout << " " << name << "=[";
  const auto shape = tensor.GetShape();
  for (size_t i = 0; i < shape.size(); ++i) {
    std::cout << shape[i] << (i + 1 == shape.size() ? "" : ",");
  }
  std::cout << "]";
}

void PrintEnvironmentShapes(const ipeps::AsymCTMRGEnvironment<Tensor> &env) {
  PrintTensorShape("C_lu", env.C_lu);
  PrintTensorShape("A_u", env.A_u);
  PrintTensorShape("C_ur", env.C_ur);
  PrintTensorShape("A_r", env.A_r);
  PrintTensorShape("C_rd", env.C_rd);
  PrintTensorShape("A_d", env.A_d);
  PrintTensorShape("C_dl", env.C_dl);
  PrintTensorShape("A_l", env.A_l);
  std::cout << "\n";
}

double ContractEnvironmentWithCenter(
    const ipeps::AsymCTMRGEnvironment<Tensor> &env,
    const Tensor &center
) {
  Tensor top_left;
  qlten::Contract(&env.C_lu, {0}, &env.A_u, {0}, &top_left);
  Tensor top;
  qlten::Contract(&top_left, {2}, &env.C_ur, {1}, &top);
  // top = [C_lu.down, A_u.to_T, C_ur.down]

  Tensor bottom_left;
  qlten::Contract(&env.C_dl, {1}, &env.A_d, {0}, &bottom_left);
  Tensor bottom;
  qlten::Contract(&bottom_left, {2}, &env.C_rd, {0}, &bottom);
  // bottom = [C_dl.up, A_d.to_T, C_rd.up]

  Tensor with_left;
  qlten::Contract(&top, {0}, &env.A_l, {0}, &with_left);
  // [A_u.to_T, C_ur.down, A_l.to_T, A_l.down]

  Tensor with_lr;
  qlten::Contract(&with_left, {1}, &env.A_r, {0}, &with_lr);
  // [A_u.to_T, A_l.to_T, A_l.down, A_r.to_T, A_r.down]

  Tensor boundary;
  qlten::Contract(&with_lr, {2, 4}, &bottom, {0, 2}, &boundary);
  // [A_u.to_T, A_l.to_T, A_r.to_T, A_d.to_T]

  Tensor scalar;
  qlten::Contract(&boundary, {0, 2, 3, 1}, &center, {0, 1, 2, 3}, &scalar);
  return scalar();
}

double OnsagerFreeEnergy(
    const double beta,
    const double coupling,
    const size_t grid
) {
  if (beta <= 0.0 || coupling <= 0.0 || grid == 0) {
    throw std::invalid_argument("Invalid Ising exact free-energy parameters.");
  }
  const double k = beta * coupling;
  const double c = std::cosh(2.0 * k);
  const double s = std::sinh(2.0 * k);
  const double two_pi = 2.0 * std::acos(-1.0);
  const double step = two_pi / static_cast<double>(grid);
  double sum = 0.0;

  for (size_t ix = 0; ix < grid; ++ix) {
    const double theta_x = (static_cast<double>(ix) + 0.5) * step;
    const double cos_x = std::cos(theta_x);
    for (size_t iy = 0; iy < grid; ++iy) {
      const double theta_y = (static_cast<double>(iy) + 0.5) * step;
      double value = c * c - s * (cos_x + std::cos(theta_y));
      value = std::max(value, std::numeric_limits<double>::min());
      sum += std::log(value);
    }
  }

  const double integral_average = sum / static_cast<double>(grid * grid);
  const double minus_beta_f = std::log(2.0) + 0.5 * integral_average;
  return -minus_beta_f / beta;
}

struct CTMRGResult {
  double initial_free_energy = 0.0;
  double initial_center_value = 0.0;
  double initial_identity_value = 0.0;
  double free_energy = 0.0;
  double local_ratio_free_energy = 0.0;
  double minus_beta_free_energy = 0.0;
  double local_ratio_minus_beta_free_energy = 0.0;
  double relative_change = std::numeric_limits<double>::infinity();
  double local_ratio_relative_change = std::numeric_limits<double>::infinity();
  size_t sweeps_done = 0;
  double center_value = 0.0;
  double identity_value = 0.0;
};

CTMRGResult RunCTMRGIsingBenchmark(const BenchmarkParams &params) {
  const Tensor T = MakeZ2IsingTensorURDL(params.beta, params.coupling);
  const Tensor identity = MakeIdentityTensorLike(T);
  auto env = MakeInitialEnvironment(T, params.chi, params.init_seed);
  NormalizeEnvironment(env);

  ipeps::AsymCTMRGMoveOptions<double> options;
  options.Dmin = 1;
  options.Dmax = params.chi;
  options.trunc_err = params.trunc_err;
  options.projector_svd_reltol = params.projector_svd_reltol;
  options.pseudoinverse_cutoff = params.pseudoinverse_cutoff;

  CTMRGResult result;
  result.initial_center_value = ContractEnvironmentWithCenter(env, T);
  result.initial_identity_value = ContractEnvironmentWithCenter(env, identity);
  result.initial_free_energy = -std::log(
      result.initial_center_value / result.initial_identity_value) / params.beta;
  double previous_ratio = std::numeric_limits<double>::quiet_NaN();
  double previous_minus_beta_free_energy = std::numeric_limits<double>::quiet_NaN();

  for (size_t sweep = 1; sweep <= params.sweeps; ++sweep) {
    double sweep_edge_log = 0.0;
    for (const auto direction : {ipeps::CTMRGDirection::Up,
                                 ipeps::CTMRGDirection::Left,
                                 ipeps::CTMRGDirection::Down,
                                 ipeps::CTMRGDirection::Right}) {
      if (params.verbose) {
        std::cout << "    move=" << ipeps::CTMRGDirectionName(direction);
        PrintEnvironmentShapes(env);
        std::cout << std::flush;
      }
      auto move = ipeps::AsymCTMRGMove<Tensor, RealTensor>(direction, env, T, options);
      env = move.next_env;
      const auto scales = NormalizeMovedBoundary(env, direction);
      sweep_edge_log += std::log(scales.edge);
      if (params.verbose) {
        std::cout << " done\n";
      }
    }

    const double z_center = ContractEnvironmentWithCenter(env, T);
    const double z_identity = ContractEnvironmentWithCenter(env, identity);
    const double ratio = z_center / z_identity;
    result.minus_beta_free_energy = sweep_edge_log / 4.0;
    result.free_energy = -result.minus_beta_free_energy / params.beta;
    result.local_ratio_minus_beta_free_energy = std::log(ratio);
    result.local_ratio_free_energy = -result.local_ratio_minus_beta_free_energy / params.beta;
    result.center_value = z_center;
    result.identity_value = z_identity;
    result.sweeps_done = sweep;
    result.relative_change = std::isnan(previous_minus_beta_free_energy)
        ? std::numeric_limits<double>::infinity()
        : std::abs(result.minus_beta_free_energy - previous_minus_beta_free_energy)
            / std::max(std::abs(result.minus_beta_free_energy), 1e-300);
    result.local_ratio_relative_change = std::isnan(previous_ratio)
        ? std::numeric_limits<double>::infinity()
        : std::abs(ratio - previous_ratio) / std::max(std::abs(ratio), 1e-300);
    previous_minus_beta_free_energy = result.minus_beta_free_energy;
    previous_ratio = ratio;

    if (params.verbose) {
      std::cout << "  sweep=" << sweep
                << " ratio=" << std::setprecision(16) << ratio
                << " f_ctmrg=" << result.free_energy
                << " f_local_ratio=" << result.local_ratio_free_energy
                << " rel_change=" << result.relative_change << "\n";
    }
    if (sweep > 1 && result.relative_change < params.convergence_tol) {
      break;
    }
  }

  return result;
}

BenchmarkParams ParseArgs(int argc, char **argv) {
  BenchmarkParams params;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto require_value = [&](const std::string &name) -> std::string {
      if (i + 1 >= argc) {
        throw std::invalid_argument("Missing value for " + name);
      }
      return argv[++i];
    };
    if (arg == "--beta") {
      params.beta = std::stod(require_value(arg));
    } else if (arg == "--J") {
      params.coupling = std::stod(require_value(arg));
    } else if (arg == "--chi") {
      params.chi = static_cast<size_t>(std::stoul(require_value(arg)));
    } else if (arg == "--sweeps") {
      params.sweeps = static_cast<size_t>(std::stoul(require_value(arg)));
    } else if (arg == "--exact-grid") {
      params.exact_grid = static_cast<size_t>(std::stoul(require_value(arg)));
    } else if (arg == "--trunc-err") {
      params.trunc_err = std::stod(require_value(arg));
    } else if (arg == "--projector-svd-reltol") {
      params.projector_svd_reltol = std::stod(require_value(arg));
    } else if (arg == "--pseudoinverse-cutoff") {
      params.pseudoinverse_cutoff = std::stod(require_value(arg));
    } else if (arg == "--convergence-tol") {
      params.convergence_tol = std::stod(require_value(arg));
    } else if (arg == "--max-abs-error") {
      params.max_abs_error = std::stod(require_value(arg));
    } else if (arg == "--init-seed") {
      params.init_seed = static_cast<uint64_t>(std::stoull(require_value(arg), nullptr, 0));
    } else if (arg == "--no-check") {
      params.check_error = false;
    } else if (arg == "--verbose") {
      params.verbose = true;
    } else if (arg == "--help" || arg == "-h") {
      std::cout << "Usage: ctmrg_ising_benchmark [--beta B] [--J J]"
                << " [--chi CHI] [--sweeps N] [--exact-grid N]"
                << " [--trunc-err EPS] [--projector-svd-reltol EPS]"
                << " [--pseudoinverse-cutoff EPS] [--convergence-tol EPS]"
                << " [--max-abs-error EPS] [--init-seed SEED]"
                << " [--no-check] [--verbose]\n";
      std::exit(0);
    } else {
      throw std::invalid_argument("Unknown argument: " + arg);
    }
  }
  return params;
}

}  // namespace

int main(int argc, char **argv) {
  try {
    const BenchmarkParams params = ParseArgs(argc, argv);
    std::cout << "=== Asymmetric CTMRG square-lattice Ising benchmark ===\n"
              << "beta=" << params.beta
              << " J=" << params.coupling
              << " chi=" << params.chi
              << " sweeps=" << params.sweeps
              << " exact_grid=" << params.exact_grid
              << " trunc_err=" << params.trunc_err
              << " projector_svd_reltol=" << params.projector_svd_reltol
              << " pseudoinverse_cutoff=" << params.pseudoinverse_cutoff
              << " init_seed=" << params.init_seed
              << " max_abs_error=" << params.max_abs_error
              << " check_error=" << (params.check_error ? "true" : "false") << "\n";

    const auto ctmrg = RunCTMRGIsingBenchmark(params);
    const double exact = OnsagerFreeEnergy(
        params.beta, params.coupling, params.exact_grid);
    const double abs_error = std::abs(ctmrg.free_energy - exact);
    const double rel_error = abs_error / std::max(1.0, std::abs(exact));

    std::cout << std::setprecision(16)
              << "initial_free_energy=" << ctmrg.initial_free_energy << "\n"
              << "initial_center_contraction=" << ctmrg.initial_center_value << "\n"
              << "initial_identity_contraction=" << ctmrg.initial_identity_value << "\n"
              << "sweeps_done=" << ctmrg.sweeps_done << "\n"
              << "ctmrg_free_energy=" << ctmrg.free_energy << "\n"
              << "ctmrg_minus_beta_free_energy=" << ctmrg.minus_beta_free_energy << "\n"
              << "local_ratio_free_energy=" << ctmrg.local_ratio_free_energy << "\n"
              << "local_ratio_minus_beta_free_energy=" << ctmrg.local_ratio_minus_beta_free_energy << "\n"
              << "exact_free_energy=" << exact << "\n"
              << "abs_error=" << abs_error << "\n"
              << "rel_error=" << rel_error << "\n"
              << "last_relative_change=" << ctmrg.relative_change << "\n"
              << "local_ratio_last_relative_change=" << ctmrg.local_ratio_relative_change << "\n"
              << "center_contraction=" << ctmrg.center_value << "\n"
              << "identity_contraction=" << ctmrg.identity_value << "\n";

    if (params.check_error && abs_error > params.max_abs_error) {
      std::cerr << "abs_error exceeds --max-abs-error: "
                << abs_error << " > " << params.max_abs_error << "\n";
      return 2;
    }

    return 0;
  } catch (const std::exception &ex) {
    std::cerr << "ctmrg_ising_benchmark failed: " << ex.what() << "\n";
    return 1;
  }
}
