#include "environment.h"
#include "hamiltonian.h"
#include "impurity_operator.h"
#include "impurity_trg.h"
#include "simple_update.h"

#include <cmath>
#include <complex>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace honeycomb_ipeps {

struct SimpleUpdateResult {
  Tensor T_A;
  Tensor T_B;
  Tensor lambda_a;
  Tensor lambda_b;
  Tensor lambda_c;
  double final_error = 0.0;
  size_t sweeps_done = 0;
};

struct EnvironmentBundle {
  EnvironmentOptions options;
  EnvironmentState state;
  EnvironmentStepArtifacts step1;
};

struct ObservableResult {
  std::string label;
  ElemT numerator = ElemT(0.0, 0.0);
  ElemT denominator = ElemT(0.0, 0.0);
  ElemT ratio = ElemT(0.0, 0.0);
  double real_value = 0.0;
  double imag_value = 0.0;
};

struct EnergyResult {
  ObservableResult bond_x;
  ObservableResult bond_y;
  ObservableResult bond_z;
  ElemT total_per_unit_cell = ElemT(0.0, 0.0);
  double energy_per_site = 0.0;
  double energy_per_bond_avg = 0.0;
};

struct HoleDensityResult {
  ObservableResult site_a;
  ObservableResult site_b;
  double density_avg = 0.0;
};

Tensor MakeUnitDiagonalTensor(
    const IndexT &left,
    const IndexT &right,
    const size_t dim
) {
  Tensor lambda({left, right});
  lambda.Fill(QNT(0), ElemT(0.0, 0.0));
  for (size_t i = 0; i < dim; ++i) {
    lambda.SetElem({i, i}, ElemT(1.0, 0.0));
  }
  return lambda;
}

double EpsilonForSweep(const size_t sweep,const double err) {
  if (err < 1e-6) {
    return 1e-5;
  }
  if (err < 1e-5) {
    return 1e-4;
  }
  if (err < 1e-4) {
    return 1e-3;
  }
  return 1e-2;
}

std::vector<double> ExtractLambdaDiag(const Tensor &lambda) {
  const auto shape = lambda.GetShape();
  std::vector<double> diag(shape.at(0), 0.0);
  for (size_t i = 0; i < diag.size(); ++i) {
    diag[i] = std::abs(lambda.GetElem({i, i}));
  }
  return diag;
}

double ComputeWeightError(
    const std::vector<double> &gx,
    const std::vector<double> &gy,
    const std::vector<double> &gz,
    const std::vector<double> &gx_prev,
    const std::vector<double> &gy_prev,
    const std::vector<double> &gz_prev
) {
  double error = 0.0;
  for (size_t i = 0; i < gx.size(); ++i) {
    error += std::abs(gx[i] - gx_prev[i]);
    error += std::abs(gy[i] - gy_prev[i]);
    error += std::abs(gz[i] - gz_prev[i]);
  }
  return error / 3.0;
}

SimpleUpdateResult RunSimpleUpdateGroundState(
    const double delta,
    const double mu,
    const size_t bond_dim,
    const size_t max_sweeps,
    const double trunc_err,
    const unsigned long long seed
) {
  if (bond_dim % 2 != 0) {
    throw std::runtime_error("bond_dim must be even for the current fZ2 setup.");
  }

  qlten::SetRandomSeed(seed);
  Hamiltonian ham(delta, mu);

  QNSctT even_sct(QNT(0), bond_dim / 2);
  QNSctT odd_sct(QNT(1), bond_dim / 2);
  const IndexT virt_in({even_sct, odd_sct}, TenIndexDirType::IN);
  const IndexT virt_out({even_sct, odd_sct}, TenIndexDirType::OUT);

  SimpleUpdateResult result;
  result.final_error = 1.0;
  result.T_A = Tensor({ham.PhysIndexIn(), virt_in, virt_in, virt_in});
  result.T_B = Tensor({ham.PhysIndexIn(), virt_out, virt_out, virt_out});
  result.T_A.Random(QNT(0));
  result.T_B.Random(QNT(0));
  result.T_A.QuasiNormalize();
  result.T_B.QuasiNormalize();

  result.lambda_a = MakeUnitDiagonalTensor(virt_in, virt_out, bond_dim);
  result.lambda_b = MakeUnitDiagonalTensor(virt_in, virt_out, bond_dim);
  result.lambda_c = MakeUnitDiagonalTensor(virt_in, virt_out, bond_dim);

  for (size_t sweep = 1; sweep <= max_sweeps; ++sweep) {
    const auto lambda_a_prev = ExtractLambdaDiag(result.lambda_a);
    const auto lambda_b_prev = ExtractLambdaDiag(result.lambda_b);
    const auto lambda_c_prev = ExtractLambdaDiag(result.lambda_c);

    const double epsilon = EpsilonForSweep(sweep, result.final_error);
    const Tensor gate_x = ham.EvolutionGate(BondDir::X, epsilon);
    const Tensor gate_y = ham.EvolutionGate(BondDir::Y, epsilon);
    const Tensor gate_z = ham.EvolutionGate(BondDir::Z, epsilon);

    SimpleUpdateSweep(
        result.T_A,
        result.T_B,
        gate_x,
        gate_y,
        gate_z,
        result.lambda_a,
        result.lambda_b,
        result.lambda_c,
        bond_dim,
        bond_dim,
        trunc_err);

    const auto lambda_a_now = ExtractLambdaDiag(result.lambda_a);
    const auto lambda_b_now = ExtractLambdaDiag(result.lambda_b);
    const auto lambda_c_now = ExtractLambdaDiag(result.lambda_c);

    result.final_error = ComputeWeightError(
        lambda_a_now, lambda_b_now, lambda_c_now,
        lambda_a_prev, lambda_b_prev, lambda_c_prev);
    result.sweeps_done = sweep;

    std::cout << "simple_update sweep = " << sweep
              << "  epsilon = " << epsilon
              << "  error = " << result.final_error << "\n";

    if (result.final_error < 1e-12) {
      break;
    }
  }

  return result;
}

ElemT ContractScalarNetwork(
    const Tensor &A,
    const Tensor &B
) {
  const auto shape_a = A.GetShape();
  const auto shape_b = B.GetShape();
  if (shape_a.size() != 3 || shape_b.size() != 3) {
    throw std::runtime_error("Final scalar contraction expects rank-3 A and B tensors.");
  }
  if (shape_a != shape_b) {
    throw std::runtime_error("Final scalar contraction expects A and B to have the same shape.");
  }

  const auto parity_of = [](const Tensor &tensor, const size_t axis, const size_t coor) -> int {
    const auto qn = tensor.GetIndex(axis).GetQNSctFromActualCoor(coor).GetQn();
    return (qn == QNT(1)) ? 1 : 0;
  };

  ElemT scalar(0.0, 0.0);
  for (size_t xa = 0; xa < shape_a[0]; ++xa) {
    const int pa = parity_of(A, 0, xa);
    for (size_t xb = 0; xb < shape_a[1]; ++xb) {
      const int pb = parity_of(A, 1, xb);
      for (size_t xc = 0; xc < shape_a[2]; ++xc) {
        const int pc = parity_of(A, 2, xc);
        const double sign = ((pc + pa * pb) % 2 == 0) ? 1.0 : -1.0;
        scalar += A.GetElem({xa, xb, xc}) * B.GetElem({xa, xb, xc}) * ElemT(sign, 0.0);
      }
    }
  }
  return scalar;
}

EnvironmentBundle BuildEnvironment(
    const SimpleUpdateResult &su,
    const std::filesystem::path &output_dir,
    const size_t trg_steps,
    const size_t trg_dmin,
    const size_t trg_dmax,
    const double trg_trunc_err
) {
  if (trg_steps < 1) {
    throw std::runtime_error("Environment RG requires trg_steps >= 1.");
  }

  EnvironmentBundle bundle;
  bundle.options.total_steps = trg_steps;
  bundle.options.Dmin = trg_dmin;
  bundle.options.Dmax = trg_dmax;
  bundle.options.trunc_err = trg_trunc_err;
  bundle.options.io.root_dir = output_dir / "environment";

  const auto init = InitializeDoubleLayer(
      su.T_A, su.T_B,
      su.lambda_a, su.lambda_b, su.lambda_c);
  bundle.state = RunEnvironmentRG(init, bundle.options);
  bundle.step1 = LoadEnvironmentStepArtifacts(bundle.options.io, 1);
  return bundle;
}

std::string SanitizePathComponent(std::string text) {
  for (char &c : text) {
    const bool is_alnum =
        (c >= '0' && c <= '9') ||
        (c >= 'a' && c <= 'z') ||
        (c >= 'A' && c <= 'Z');
    if (!is_alnum) {
      c = '_';
    }
  }
  return text;
}

TwoSiteOperator MakeGeneralTwoSiteOperator(
    const Tensor &op_ab,
    const ImpurityBondDir bond_dir,
    const std::string &label
) {
  TwoSiteOperator op;
  op.bond_dir = bond_dir;
  op.bond_dir_name = ImpurityBondDirName(bond_dir);
  op.op_a_name = label;
  op.op_b_name = label;
  op.op_ab = op_ab;
  return op;
}

ObservableResult MeasureTwoSiteObservable(
    const SimpleUpdateResult &su,
    const EnvironmentBundle &env,
    const TwoSiteOperator &op,
    const std::filesystem::path &impurity_root,
    const size_t trg_steps,
    const size_t trg_dmin,
    const size_t trg_dmax,
    const double trg_trunc_err,
    const std::string &label
) {
  if (trg_steps < 1) {
    throw std::runtime_error("Two-site observable measurement requires trg_steps >= 1.");
  }

  ImpurityIOOptions imp_io;
  imp_io.root_dir = impurity_root;

  const auto first = RunImpurityFirstStep(
      su.T_A, su.T_B,
      su.lambda_a, su.lambda_b, su.lambda_c,
      op,
      env.step1,
      trg_dmin, trg_dmax, trg_trunc_err);

  const auto impurity_state = RunImpurityRG(
      first, imp_io, env.options.io,
      trg_steps, trg_dmin, trg_dmax, trg_trunc_err);

  ObservableResult result;
  result.label = label;
  result.denominator = ContractScalarNetwork(env.state.A, env.state.B);
  if (std::abs(result.denominator) < 1e-30) {
    throw std::runtime_error("Environment denominator is numerically zero.");
  }
  result.numerator = ContractScalarNetwork(impurity_state.A, impurity_state.B);
  result.ratio = result.numerator / result.denominator;
  result.real_value = std::real(result.ratio);
  result.imag_value = std::imag(result.ratio);
  return result;
}

EnergyResult MeasureGroundStateEnergy(
    const SimpleUpdateResult &su,
    const EnvironmentBundle &env,
    const double delta,
    const double mu,
    const std::filesystem::path &output_dir,
    const size_t trg_steps,
    const size_t trg_dmin,
    const size_t trg_dmax,
    const double trg_trunc_err
) {
  Hamiltonian ham(/*delta=*/0.0, /*mu=*/0.0);

  const auto op_x = MakeGeneralTwoSiteOperator(
      ham.BondHamiltonian(BondDir::X), ImpurityBondDir::X, "BondHamiltonianX");
  const auto op_y = MakeGeneralTwoSiteOperator(
      ham.BondHamiltonian(BondDir::Y), ImpurityBondDir::Y, "BondHamiltonianY");
  const auto op_z = MakeGeneralTwoSiteOperator(
      ham.BondHamiltonian(BondDir::Z), ImpurityBondDir::Z, "BondHamiltonianZ");

  EnergyResult result;
  result.bond_x = MeasureTwoSiteObservable(
      su, env, op_x,
      output_dir / "impurity_energy_x",
      trg_steps, trg_dmin, trg_dmax, trg_trunc_err,
      "energy_x");
  result.bond_y = MeasureTwoSiteObservable(
      su, env, op_y,
      output_dir / "impurity_energy_y",
      trg_steps, trg_dmin, trg_dmax, trg_trunc_err,
      "energy_y");
  result.bond_z = MeasureTwoSiteObservable(
      su, env, op_z,
      output_dir / "impurity_energy_z",
      trg_steps, trg_dmin, trg_dmax, trg_trunc_err,
      "energy_z");

  result.total_per_unit_cell =
      result.bond_x.ratio + result.bond_y.ratio + result.bond_z.ratio;
  result.energy_per_site = 0.5 * std::real(result.total_per_unit_cell);
  result.energy_per_bond_avg = std::real(result.total_per_unit_cell) / 3.0;
  return result;
}

HoleDensityResult MeasureHoleDensity(
    const SimpleUpdateResult &su,
    const EnvironmentBundle &env,
    const std::filesystem::path &output_dir,
    const size_t trg_steps,
    const size_t trg_dmin,
    const size_t trg_dmax,
    const double trg_trunc_err
) {
  const auto op_a = MakeTwoSiteOperator("Nh", "Id", "X");
  const auto op_b = MakeTwoSiteOperator("Id", "Nh", "X");

  HoleDensityResult result;
  result.site_a = MeasureTwoSiteObservable(
      su, env, op_a,
      output_dir / "impurity_hole_a",
      trg_steps, trg_dmin, trg_dmax, trg_trunc_err,
      "hole_density_a");
  result.site_b = MeasureTwoSiteObservable(
      su, env, op_b,
      output_dir / "impurity_hole_b",
      trg_steps, trg_dmin, trg_dmax, trg_trunc_err,
      "hole_density_b");
  result.density_avg = 0.5 * (result.site_a.real_value + result.site_b.real_value);
  return result;
}

void WriteCommonSummaryHeader(
    std::ofstream &os,
    const std::string &observable_name,
    const double delta,
    const double mu,
    const size_t bond_dim,
    const size_t su_sweeps,
    const size_t trg_steps,
    const size_t trg_dmin,
    const size_t trg_dmax,
    const double trunc_err,
    const unsigned long long seed,
    const SimpleUpdateResult &su
) {
  os << std::setprecision(17);
  os << "observable " << observable_name << "\n";
  os << "delta " << delta << "\n";
  os << "mu " << mu << "\n";
  os << "bond_dim " << bond_dim << "\n";
  os << "simple_update_max_sweeps " << su_sweeps << "\n";
  os << "simple_update_sweeps_done " << su.sweeps_done << "\n";
  os << "simple_update_final_error " << su.final_error << "\n";
  os << "trg_steps " << trg_steps << "\n";
  os << "trg_dmin " << trg_dmin << "\n";
  os << "trg_dmax " << trg_dmax << "\n";
  os << "trunc_err " << trunc_err << "\n";
  os << "seed " << seed << "\n";
}

void WriteObservableBlock(std::ofstream &os, const ObservableResult &obs) {
  os << obs.label << "_real " << obs.real_value << "\n";
  os << obs.label << "_imag " << obs.imag_value << "\n";
  os << obs.label << "_numerator_real " << std::real(obs.numerator) << "\n";
  os << obs.label << "_numerator_imag " << std::imag(obs.numerator) << "\n";
  os << obs.label << "_denominator_real " << std::real(obs.denominator) << "\n";
  os << obs.label << "_denominator_imag " << std::imag(obs.denominator) << "\n";
}

void WriteEnergySummary(
    const std::filesystem::path &path,
    const double delta,
    const double mu,
    const size_t bond_dim,
    const size_t su_sweeps,
    const size_t trg_steps,
    const size_t trg_dmin,
    const size_t trg_dmax,
    const double trunc_err,
    const unsigned long long seed,
    const SimpleUpdateResult &su,
    const EnergyResult &energy
) {
  EnsureDirectoryExists(path.parent_path());
  std::ofstream os(path);
  if (!os) {
    throw std::runtime_error("Failed to open summary file: " + PathToString(path));
  }

  WriteCommonSummaryHeader(
      os,
      "energy",
      delta, mu, bond_dim, su_sweeps,
      trg_steps, trg_dmin, trg_dmax,
      trunc_err, seed, su);
  WriteObservableBlock(os, energy.bond_x);
  WriteObservableBlock(os, energy.bond_y);
  WriteObservableBlock(os, energy.bond_z);
  os << "energy_per_unit_cell_real " << std::real(energy.total_per_unit_cell) << "\n";
  os << "energy_per_unit_cell_imag " << std::imag(energy.total_per_unit_cell) << "\n";
  os << "energy_per_site " << energy.energy_per_site << "\n";
  os << "energy_per_bond_avg " << energy.energy_per_bond_avg << "\n";

  if (!os) {
    throw std::runtime_error("Failed to write summary file: " + PathToString(path));
  }
}

void WriteHoleDensitySummary(
    const std::filesystem::path &path,
    const double delta,
    const double mu,
    const size_t bond_dim,
    const size_t su_sweeps,
    const size_t trg_steps,
    const size_t trg_dmin,
    const size_t trg_dmax,
    const double trunc_err,
    const unsigned long long seed,
    const SimpleUpdateResult &su,
    const HoleDensityResult &hole
) {
  EnsureDirectoryExists(path.parent_path());
  std::ofstream os(path);
  if (!os) {
    throw std::runtime_error("Failed to open summary file: " + PathToString(path));
  }

  WriteCommonSummaryHeader(
      os,
      "hole_density",
      delta, mu, bond_dim, su_sweeps,
      trg_steps, trg_dmin, trg_dmax,
      trunc_err, seed, su);
  WriteObservableBlock(os, hole.site_a);
  WriteObservableBlock(os, hole.site_b);
  os << "hole_density_avg " << hole.density_avg << "\n";

  if (!os) {
    throw std::runtime_error("Failed to write summary file: " + PathToString(path));
  }
}

void WriteCustomObservableSummary(
    const std::filesystem::path &path,
    const std::string &observable_name,
    const double delta,
    const double mu,
    const size_t bond_dim,
    const size_t su_sweeps,
    const size_t trg_steps,
    const size_t trg_dmin,
    const size_t trg_dmax,
    const double trunc_err,
    const unsigned long long seed,
    const SimpleUpdateResult &su,
    const ObservableResult &obs
) {
  EnsureDirectoryExists(path.parent_path());
  std::ofstream os(path);
  if (!os) {
    throw std::runtime_error("Failed to open summary file: " + PathToString(path));
  }

  WriteCommonSummaryHeader(
      os,
      observable_name,
      delta, mu, bond_dim, su_sweeps,
      trg_steps, trg_dmin, trg_dmax,
      trunc_err, seed, su);
  WriteObservableBlock(os, obs);

  if (!os) {
    throw std::runtime_error("Failed to write summary file: " + PathToString(path));
  }
}

std::string CanonicalizeObservableName(const std::string &name) {
  const std::string key = ToLowerAscii(name);
  if (key == "energy" || key == "ground_state_energy") {
    return "energy";
  }
  if (key == "hole" || key == "hole_density" || key == "density") {
    return "hole_density";
  }
  if (key == "custom" || key == "two_site" || key == "two-site") {
    return "custom";
  }
  throw std::runtime_error(
      "Unknown observable: " + name +
      ". Supported values are: energy, hole_density, custom.");
}

void PrintUsage(const char *program) {
  std::cout
      << "Usage: " << program
      << " --output-dir <dir>"
      << " [--observable energy|hole_density|custom]"
      << " [--op-a name --op-b name --bond-dir X|Y|Z]\n"
      << "       [--delta x] [--mu x] [--bond-dim D] [--su-sweeps N]\n"
      << "       [--trg-steps N] [--trg-dmin N] [--trg-dmax N]\n"
      << "       [--trunc-err x] [--seed N]\n";
}

}  // namespace honeycomb_ipeps

int main(int argc, char **argv) {
  using namespace honeycomb_ipeps;

  try {
    std::filesystem::path output_dir;
    std::string observable = "energy";
    std::string op_a_name;
    std::string op_b_name;
    std::string bond_dir_name = "X";

    double delta = 3.0;
    double mu = 1.0;
    size_t bond_dim = 4;
    size_t su_sweeps = 5000;
    size_t trg_steps = 3;
    size_t trg_dmin = 1;
    size_t trg_dmax = 30;
    double trunc_err = 1e-12;
    unsigned long long seed = 9;

    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--output-dir" && i + 1 < argc) {
        output_dir = argv[++i];
      } else if ((arg == "--observable" || arg == "--measure") && i + 1 < argc) {
        observable = argv[++i];
      } else if (arg == "--op-a" && i + 1 < argc) {
        op_a_name = argv[++i];
      } else if (arg == "--op-b" && i + 1 < argc) {
        op_b_name = argv[++i];
      } else if (arg == "--bond-dir" && i + 1 < argc) {
        bond_dir_name = argv[++i];
      } else if (arg == "--delta" && i + 1 < argc) {
        delta = std::stod(argv[++i]);
      } else if (arg == "--mu" && i + 1 < argc) {
        mu = std::stod(argv[++i]);
      } else if (arg == "--bond-dim" && i + 1 < argc) {
        bond_dim = static_cast<size_t>(std::stoull(argv[++i]));
      } else if (arg == "--su-sweeps" && i + 1 < argc) {
        su_sweeps = static_cast<size_t>(std::stoull(argv[++i]));
      } else if (arg == "--trg-steps" && i + 1 < argc) {
        trg_steps = static_cast<size_t>(std::stoull(argv[++i]));
      } else if (arg == "--trg-dmin" && i + 1 < argc) {
        trg_dmin = static_cast<size_t>(std::stoull(argv[++i]));
      } else if (arg == "--trg-dmax" && i + 1 < argc) {
        trg_dmax = static_cast<size_t>(std::stoull(argv[++i]));
      } else if (arg == "--trunc-err" && i + 1 < argc) {
        trunc_err = std::stod(argv[++i]);
      } else if (arg == "--seed" && i + 1 < argc) {
        seed = std::stoull(argv[++i]);
      } else if (arg == "--help" || arg == "-h") {
        PrintUsage(argv[0]);
        return 0;
      } else {
        throw std::runtime_error("Unknown or incomplete argument: " + arg);
      }
    }

    observable = CanonicalizeObservableName(observable);

    if (output_dir.empty()) {
      PrintUsage(argv[0]);
      throw std::runtime_error("Missing required argument: --output-dir");
    }
    if (bond_dim % 2 != 0) {
      throw std::runtime_error("bond_dim must be even for the current fZ2 setup.");
    }
    if (trg_dmax == 0) {
      trg_dmax = bond_dim * bond_dim + 8;
    }
    if (trg_dmin > trg_dmax) {
      throw std::runtime_error("Require trg_dmin <= trg_dmax.");
    }
    if (trg_steps < 1) {
      throw std::runtime_error("Require trg_steps >= 1.");
    }
    if (observable == "custom" && (op_a_name.empty() || op_b_name.empty())) {
      throw std::runtime_error(
          "Custom observable requires both --op-a and --op-b.");
    }

    const auto su = RunSimpleUpdateGroundState(
        delta, mu, bond_dim, su_sweeps, trunc_err, seed);
    const auto env = BuildEnvironment(
        su, output_dir, trg_steps, trg_dmin, trg_dmax, trunc_err);

    if (observable == "energy") {
      const auto energy = MeasureGroundStateEnergy(
          su, env, delta, mu,
          output_dir, trg_steps, trg_dmin, trg_dmax, trunc_err);

      std::cout << "\nGround-state energy summary\n";
      std::cout << "output_dir           = " << output_dir.string() << "\n";
      std::cout << "simple_update_err    = " << su.final_error << "\n";
      std::cout << "simple_update_done   = " << su.sweeps_done << "\n";
      std::cout << "energy_x             = " << energy.bond_x.ratio << "\n";
      std::cout << "energy_y             = " << energy.bond_y.ratio << "\n";
      std::cout << "energy_z             = " << energy.bond_z.ratio << "\n";
      std::cout << "energy_per_unit_cell = " << energy.total_per_unit_cell << "\n";
      std::cout << "energy_per_site      = " << energy.energy_per_site << "\n";
      std::cout << "energy_per_bond_avg  = " << energy.energy_per_bond_avg << "\n";

      WriteEnergySummary(
          output_dir / "energy.txt",
          delta, mu, bond_dim, su_sweeps,
          trg_steps, trg_dmin, trg_dmax,
          trunc_err, seed, su, energy);
      std::cout << "summary_file         = "
                << (output_dir / "energy.txt").string() << "\n";
      return 0;
    }

    if (observable == "hole_density") {
      const auto hole = MeasureHoleDensity(
          su, env, output_dir,
          trg_steps, trg_dmin, trg_dmax, trunc_err);

      std::cout << "\nHole density summary\n";
      std::cout << "output_dir         = " << output_dir.string() << "\n";
      std::cout << "simple_update_err  = " << su.final_error << "\n";
      std::cout << "simple_update_done = " << su.sweeps_done << "\n";
      std::cout << "hole_density_a     = " << hole.site_a.real_value << "\n";
      std::cout << "hole_density_b     = " << hole.site_b.real_value << "\n";
      std::cout << "hole_density_avg   = " << hole.density_avg << "\n";

      WriteHoleDensitySummary(
          output_dir / "hole_density.txt",
          delta, mu, bond_dim, su_sweeps,
          trg_steps, trg_dmin, trg_dmax,
          trunc_err, seed, su, hole);
      std::cout << "summary_file       = "
                << (output_dir / "hole_density.txt").string() << "\n";
      return 0;
    }

    const auto custom_spec = MakeTwoSiteOperator(op_a_name, op_b_name, bond_dir_name);
    const std::string custom_label =
        "custom_" + ToLowerAscii(op_a_name) + "_" +
        ToLowerAscii(op_b_name) + "_" +
        ToLowerAscii(custom_spec.bond_dir_name);
    const auto custom = MeasureTwoSiteObservable(
        su, env,
        custom_spec,
        output_dir / ("impurity_" + SanitizePathComponent(custom_label)),
        trg_steps, trg_dmin, trg_dmax, trunc_err,
        custom_label);

    std::cout << "\nCustom observable summary\n";
    std::cout << "output_dir         = " << output_dir.string() << "\n";
    std::cout << "simple_update_err  = " << su.final_error << "\n";
    std::cout << "simple_update_done = " << su.sweeps_done << "\n";
    std::cout << "observable         = " << custom_label << "\n";
    std::cout << "value              = " << custom.ratio << "\n";

    WriteCustomObservableSummary(
        output_dir / "custom_observable.txt",
        custom_label,
        delta, mu, bond_dim, su_sweeps,
        trg_steps, trg_dmin, trg_dmax,
        trunc_err, seed, su, custom);
    std::cout << "summary_file       = "
              << (output_dir / "custom_observable.txt").string() << "\n";
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << "Error: " << ex.what() << "\n";
    return 1;
  }
}
