#include "initial_state.h"

#include "../environment.h"
#include "../hamiltonian.h"
#include "../impurity_operator.h"
#include "../impurity_trg.h"
#include "../simple_update.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace honeycomb_ipeps {
namespace initial_state_scan {

namespace fs = std::filesystem;
using json = nlohmann::json;

struct Stage {
  double epsilon = 0.0;
  double trigger = -1.0;
};

struct Options {
  fs::path output_root = "runs/random_seed_scan";
  size_t simple_update_bond_dim = 0;
  size_t trg_bond_dim = 0;
  std::vector<double> mus;
  std::vector<double> deltas;
  std::vector<unsigned long long> seeds;
  unsigned long long seed_start = 1;
  size_t seed_count = 1;
  size_t max_sweeps = 5000;
  size_t trg_steps = 3;
  size_t log_every = 100;
  double trunc_err = 1e-12;
  double convergence_error = 1e-12;
  RealT simple_update_bond_weight_k = static_cast<RealT>(-1.0);
  RealT trg_bond_weight_k = static_cast<RealT>(-1.0);
  std::vector<Stage> stages = {
      {1e-2, -1.0},
      {1e-3, 1e-4},
      {1e-4, 1e-5},
      {1e-5, 1e-6}};
};

struct SimpleUpdateState {
  Tensor T_A;
  Tensor T_B;
  Tensor lambda_a;
  Tensor lambda_b;
  Tensor lambda_c;
  size_t sweeps_done = 0;
  size_t final_stage = 0;
  double final_error = 1.0;
};

struct EnvironmentTrajectory {
  EnvironmentState state;
  std::vector<EnvironmentStepArtifacts> steps;
};

struct ObservableResult {
  std::string label;
  ElemT numerator = ElemT(0.0, 0.0);
  ElemT denominator = ElemT(0.0, 0.0);
  ElemT ratio = ElemT(0.0, 0.0);
};

struct EnergyResult {
  ObservableResult x;
  ObservableResult y;
  ObservableResult z;
  ElemT total_per_unit_cell = ElemT(0.0, 0.0);
  double per_site = std::numeric_limits<double>::quiet_NaN();
};

struct DensityResult {
  ObservableResult hole_a;
  ObservableResult hole_b;
  double hole_avg = std::numeric_limits<double>::quiet_NaN();
  double particle_avg = std::numeric_limits<double>::quiet_NaN();
};

struct ScanResult {
  double mu = 0.0;
  double delta = 0.0;
  unsigned long long seed = 0;
  size_t simple_update_bond_dim = 0;
  size_t trg_bond_dim = 0;
  SimpleUpdateState simple_update;
  EnergyResult energy;
  DensityResult density;
  fs::path case_dir;
};

std::string Trim(std::string text) {
  const auto begin = text.find_first_not_of(" \t\r\n");
  if (begin == std::string::npos) {
    return "";
  }
  const auto end = text.find_last_not_of(" \t\r\n");
  return text.substr(begin, end - begin + 1);
}

std::vector<std::string> SplitListText(std::string text) {
  for (char &c : text) {
    if (c == '[' || c == ']' || c == ',' || c == ';') {
      c = ' ';
    }
  }
  std::istringstream is(text);
  std::vector<std::string> out;
  for (std::string item; is >> item;) {
    out.push_back(item);
  }
  return out;
}

std::vector<double> ParseDoubleList(const std::string &text) {
  std::vector<double> out;
  for (const auto &item : SplitListText(text)) {
    out.push_back(std::stod(item));
  }
  if (out.empty()) {
    throw std::runtime_error("empty double list: " + text);
  }
  return out;
}

std::vector<unsigned long long> ParseSeedList(const std::string &text) {
  std::vector<unsigned long long> out;
  for (const auto &item : SplitListText(text)) {
    out.push_back(std::stoull(item));
  }
  if (out.empty()) {
    throw std::runtime_error("empty seed list: " + text);
  }
  return out;
}

std::vector<Stage> ParseStages(const std::string &text) {
  std::vector<Stage> stages;
  bool first = true;
  for (const auto &item : SplitListText(text)) {
    const auto pos = item.find(':');
    if (first && pos == std::string::npos) {
      stages.push_back({std::stod(item), -1.0});
      first = false;
      continue;
    }
    if (pos == std::string::npos) {
      throw std::runtime_error(
          "epsilon schedule after the first value must use trigger:epsilon entries.");
    }
    stages.push_back({std::stod(item.substr(pos + 1)), std::stod(item.substr(0, pos))});
    first = false;
  }
  if (stages.empty()) {
    throw std::runtime_error("empty epsilon schedule.");
  }
  return stages;
}

std::string FormatReal(const double value) {
  std::ostringstream os;
  os << std::setprecision(12) << value;
  return os.str();
}

std::string CaseName(
    const size_t simple_update_bond_dim,
    const size_t trg_bond_dim,
    const double mu,
    const double delta,
    const unsigned long long seed
) {
  return "D=" + std::to_string(simple_update_bond_dim)
      + "_chi=" + std::to_string(trg_bond_dim)
      + "_mu=" + FormatReal(mu)
      + "_delta=" + FormatReal(delta)
      + "_seed=" + std::to_string(seed);
}

std::string RequireValue(int &i, int argc, char **argv, const std::string &arg) {
  if (i + 1 >= argc) {
    throw std::runtime_error("missing value after " + arg);
  }
  return argv[++i];
}

void PrintUsage(std::ostream &os, const char *argv0) {
  os << "Usage:\n"
     << "  " << argv0 << " --config random_seed_scan.json\n"
     << "  " << argv0
     << " --su-bond-dim D --trg-bond-dim chi --mu LIST --delta LIST"
     << " [--seeds LIST | --seed-start N --seed-count N]\n\n"
     << "This driver directly runs random initialization, Simple Update, TRG, "
     << "energy measurement, and density measurement in one C++ program.\n\n"
     << "Common options:\n"
     << "  --config PATH            JSON parameter file\n"
     << "  --output-root PATH       output directory\n"
     << "  --max-sweeps N           Simple Update sweep limit\n"
     << "  --trg-steps N            TRG coarse-graining steps\n"
     << "  --trunc-err X            truncation error for SU/TRG SVD\n"
     << "  --convergence-error X    stop SU below this lambda error\n"
     << "  --su-k X                 Simple Update passive bond-weight k\n"
     << "  --trg-k X                TRG bond-weight k\n"
     << "  --epsilon-schedule TEXT  e.g. 1e-2,1e-4:1e-3,1e-5:1e-4\n"
     << "  --log-every N            print SU progress every N sweeps\n";
}

const json *FindJsonValue(
    const json &j,
    std::initializer_list<const char *> keys
) {
  for (const char *key : keys) {
    const auto it = j.find(key);
    if (it != j.end()) {
      return &(*it);
    }
  }
  return nullptr;
}

std::vector<double> ParseDoubleListJSON(
    const json &j,
    std::initializer_list<const char *> keys
) {
  const json *value = FindJsonValue(j, keys);
  if (value == nullptr) {
    return {};
  }
  if (value->is_array()) {
    return value->get<std::vector<double>>();
  }
  if (value->is_number()) {
    return {value->get<double>()};
  }
  if (value->is_string()) {
    return ParseDoubleList(value->get<std::string>());
  }
  throw std::runtime_error("Expected a number, string list, or array in JSON.");
}

std::vector<unsigned long long> ParseSeedListJSON(
    const json &j,
    std::initializer_list<const char *> keys
) {
  const json *value = FindJsonValue(j, keys);
  if (value == nullptr) {
    return {};
  }
  if (value->is_array()) {
    return value->get<std::vector<unsigned long long>>();
  }
  if (value->is_number_unsigned()) {
    return {value->get<unsigned long long>()};
  }
  if (value->is_number_integer()) {
    const auto seed = value->get<long long>();
    if (seed < 0) {
      throw std::runtime_error("Random seeds must be nonnegative.");
    }
    return {static_cast<unsigned long long>(seed)};
  }
  if (value->is_string()) {
    return ParseSeedList(value->get<std::string>());
  }
  throw std::runtime_error("Expected a seed, string list, or array in JSON.");
}

template <typename T>
void AssignIfPresent(
    const json &j,
    std::initializer_list<const char *> keys,
    T &target
) {
  const json *value = FindJsonValue(j, keys);
  if (value != nullptr) {
    if (value->is_array()) {
      if (value->empty()) {
        throw std::runtime_error("JSON scalar option was given an empty array.");
      }
      target = value->at(0).get<T>();
    } else {
      target = value->get<T>();
    }
  }
}

std::vector<Stage> ParseStagesJSON(const json &j) {
  if (j.is_string()) {
    return ParseStages(j.get<std::string>());
  }
  if (!j.is_object()) {
    throw std::runtime_error("epsilon_schedule must be a string or object.");
  }

  std::vector<Stage> stages;
  stages.push_back({j.at("initial").get<double>(), -1.0});
  if (j.contains("updates")) {
    for (const auto &update : j.at("updates")) {
      const double trigger = update.contains("error_below")
          ? update.at("error_below").get<double>()
          : update.at("trigger").get<double>();
      stages.push_back({update.at("epsilon").get<double>(), trigger});
    }
  }
  return stages;
}

void ApplyConfigFile(Options &opt, const fs::path &config_path) {
  std::ifstream is(config_path);
  if (!is) {
    throw std::runtime_error("Failed to open config file: " + config_path.string());
  }
  json j;
  is >> j;

  if (const json *value = FindJsonValue(j, {"output_root"})) {
    fs::path output_root = value->get<std::string>();
    if (output_root.is_relative()) {
      output_root = config_path.parent_path() / output_root;
    }
    opt.output_root = output_root;
  }

  AssignIfPresent(j, {"simple_update_bond_dim", "su_bond_dim", "D"}, opt.simple_update_bond_dim);
  AssignIfPresent(j, {"trg_bond_dim", "trg_chi", "chi"}, opt.trg_bond_dim);
  AssignIfPresent(j, {"max_sweeps"}, opt.max_sweeps);
  AssignIfPresent(j, {"trg_steps"}, opt.trg_steps);
  AssignIfPresent(j, {"log_every"}, opt.log_every);
  AssignIfPresent(j, {"trunc_err"}, opt.trunc_err);
  AssignIfPresent(j, {"convergence_error", "convergence_err"}, opt.convergence_error);

  if (const json *value = FindJsonValue(j, {"su_k", "simple_update_bond_weight_k", "bond_weight_k"})) {
    opt.simple_update_bond_weight_k = static_cast<RealT>(value->get<double>());
  }
  if (const json *value = FindJsonValue(j, {"trg_k", "trg_bond_weight_k"})) {
    opt.trg_bond_weight_k = static_cast<RealT>(value->get<double>());
  }
  if (const json *value = FindJsonValue(j, {"epsilon_schedule"})) {
    opt.stages = ParseStagesJSON(*value);
  }

  const auto mus = ParseDoubleListJSON(j, {"mu", "mus"});
  if (!mus.empty()) {
    opt.mus = mus;
  }
  const auto deltas = ParseDoubleListJSON(j, {"delta", "deltas"});
  if (!deltas.empty()) {
    opt.deltas = deltas;
  }
  const auto seeds = ParseSeedListJSON(j, {"seeds", "seed"});
  if (!seeds.empty()) {
    opt.seeds = seeds;
  }
  AssignIfPresent(j, {"seed_start"}, opt.seed_start);
  AssignIfPresent(j, {"seed_count"}, opt.seed_count);
}

Options ParseOptions(int argc, char **argv) {
  Options opt;
  fs::path config_path;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      PrintUsage(std::cout, argv[0]);
      std::exit(0);
    }
    if (arg == "--config") {
      config_path = RequireValue(i, argc, argv, arg);
    }
  }
  if (!config_path.empty()) {
    config_path = fs::absolute(config_path);
    ApplyConfigFile(opt, config_path);
  }

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      PrintUsage(std::cout, argv[0]);
      std::exit(0);
    } else if (arg == "--config") {
      (void)RequireValue(i, argc, argv, arg);
    } else if (arg == "--output-root") {
      opt.output_root = RequireValue(i, argc, argv, arg);
    } else if (arg == "--su-bond-dim" || arg == "--simple-update-bond-dim" || arg == "--D") {
      opt.simple_update_bond_dim = std::stoull(RequireValue(i, argc, argv, arg));
    } else if (arg == "--trg-bond-dim" || arg == "--trg-chi" || arg == "--chi") {
      opt.trg_bond_dim = std::stoull(RequireValue(i, argc, argv, arg));
    } else if (arg == "--mu") {
      opt.mus = ParseDoubleList(RequireValue(i, argc, argv, arg));
    } else if (arg == "--delta") {
      opt.deltas = ParseDoubleList(RequireValue(i, argc, argv, arg));
    } else if (arg == "--seeds") {
      opt.seeds = ParseSeedList(RequireValue(i, argc, argv, arg));
    } else if (arg == "--seed-start") {
      opt.seed_start = std::stoull(RequireValue(i, argc, argv, arg));
    } else if (arg == "--seed-count") {
      opt.seed_count = std::stoull(RequireValue(i, argc, argv, arg));
    } else if (arg == "--max-sweeps") {
      opt.max_sweeps = std::stoull(RequireValue(i, argc, argv, arg));
    } else if (arg == "--trg-steps") {
      opt.trg_steps = std::stoull(RequireValue(i, argc, argv, arg));
    } else if (arg == "--log-every") {
      opt.log_every = std::stoull(RequireValue(i, argc, argv, arg));
    } else if (arg == "--trunc-err") {
      opt.trunc_err = std::stod(RequireValue(i, argc, argv, arg));
    } else if (arg == "--convergence-error") {
      opt.convergence_error = std::stod(RequireValue(i, argc, argv, arg));
    } else if (arg == "--su-k") {
      opt.simple_update_bond_weight_k =
          static_cast<RealT>(std::stod(RequireValue(i, argc, argv, arg)));
    } else if (arg == "--trg-k") {
      opt.trg_bond_weight_k =
          static_cast<RealT>(std::stod(RequireValue(i, argc, argv, arg)));
    } else if (arg == "--epsilon-schedule") {
      opt.stages = ParseStages(RequireValue(i, argc, argv, arg));
    } else {
      throw std::runtime_error("unknown option: " + arg);
    }
  }

  if (opt.simple_update_bond_dim == 0) {
    throw std::runtime_error("missing --su-bond-dim.");
  }
  if (opt.simple_update_bond_dim % 2 != 0) {
    throw std::runtime_error("current fZ2 random state requires an even SU bond dimension.");
  }
  if (opt.trg_bond_dim == 0) {
    throw std::runtime_error("missing --trg-bond-dim.");
  }
  if (opt.trg_steps < 1) {
    throw std::runtime_error("--trg-steps must be at least 1.");
  }
  if (opt.mus.empty()) {
    throw std::runtime_error("missing --mu.");
  }
  if (opt.deltas.empty()) {
    throw std::runtime_error("missing --delta.");
  }
  if (opt.seeds.empty()) {
    for (size_t i = 0; i < opt.seed_count; ++i) {
      opt.seeds.push_back(opt.seed_start + i);
    }
  }
  opt.output_root = fs::absolute(opt.output_root);
  return opt;
}

std::vector<double> ExtractLambdaDiag(const Tensor &lambda) {
  const auto shape = lambda.GetShape();
  std::vector<double> diag(shape.at(0), 0.0);
  for (size_t i = 0; i < diag.size(); ++i) {
    diag[i] = std::abs(lambda.GetElem({i, i}));
  }
  return diag;
}

double WeightError(
    const std::vector<double> &a,
    const std::vector<double> &b,
    const std::vector<double> &c,
    const std::vector<double> &a_prev,
    const std::vector<double> &b_prev,
    const std::vector<double> &c_prev
) {
  double err = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    err += std::abs(a[i] - a_prev[i]);
    err += std::abs(b[i] - b_prev[i]);
    err += std::abs(c[i] - c_prev[i]);
  }
  return err / 3.0;
}

void AverageBondWeights(Tensor &lambda_a, Tensor &lambda_b, Tensor &lambda_c) {
  const size_t dim = lambda_a.GetShape().at(0);
  for (size_t i = 0; i < dim; ++i) {
    const double avg =
        (std::abs(lambda_a.GetElem({i, i})) +
         std::abs(lambda_b.GetElem({i, i})) +
         std::abs(lambda_c.GetElem({i, i}))) / 3.0;
    const ElemT value(avg, 0.0);
    lambda_a.SetElem({i, i}, value);
    lambda_b.SetElem({i, i}, value);
    lambda_c.SetElem({i, i}, value);
  }
}

SimpleUpdateState RunSimpleUpdate(
    const Options &opt,
    const double mu,
    const double delta,
    const unsigned long long seed
) {
  Hamiltonian ham(delta, mu);

  QNSctT even_sct(QNT(0), opt.simple_update_bond_dim / 2);
  QNSctT odd_sct(QNT(1), opt.simple_update_bond_dim / 2);
  const IndexT virt_in({even_sct, odd_sct}, TenIndexDirType::IN);
  const IndexT virt_out({even_sct, odd_sct}, TenIndexDirType::OUT);

  initial_state::InitialStateOptions init_options;
  init_options.kind = initial_state::InitialStateKind::Random;
  init_options.bond_dim = opt.simple_update_bond_dim;
  init_options.seed = seed;
  auto init = initial_state::MakeRandomInitialState<QNT, ElemT>(
      ham.PhysIndexIn(), virt_in, virt_out, QNT(0), init_options);

  SimpleUpdateState state;
  state.T_A = std::move(init.T_A);
  state.T_B = std::move(init.T_B);
  state.lambda_a = std::move(init.lambda_a);
  state.lambda_b = std::move(init.lambda_b);
  state.lambda_c = std::move(init.lambda_c);

  for (size_t sweep = 1; sweep <= opt.max_sweeps; ++sweep) {
    const auto a_prev = ExtractLambdaDiag(state.lambda_a);
    const auto b_prev = ExtractLambdaDiag(state.lambda_b);
    const auto c_prev = ExtractLambdaDiag(state.lambda_c);

    const double epsilon = opt.stages.at(state.final_stage).epsilon;
    SimpleUpdateSweep(
        state.T_A, state.T_B,
        ham.EvolutionGate(BondDir::X, epsilon),
        ham.EvolutionGate(BondDir::Y, epsilon),
        ham.EvolutionGate(BondDir::Z, epsilon),
        state.lambda_a, state.lambda_b, state.lambda_c,
        opt.simple_update_bond_dim,
        opt.simple_update_bond_dim,
        opt.trunc_err,
        opt.simple_update_bond_weight_k);
    AverageBondWeights(state.lambda_a, state.lambda_b, state.lambda_c);

    state.final_error = WeightError(
        ExtractLambdaDiag(state.lambda_a),
        ExtractLambdaDiag(state.lambda_b),
        ExtractLambdaDiag(state.lambda_c),
        a_prev, b_prev, c_prev);
    state.sweeps_done = sweep;

    if (state.final_stage + 1 < opt.stages.size() &&
        state.final_error <= opt.stages[state.final_stage + 1].trigger) {
      ++state.final_stage;
    }

    if (opt.log_every != 0 &&
        (sweep == 1 || sweep % opt.log_every == 0 ||
         state.final_error <= opt.convergence_error)) {
      std::cout << "  SU sweep=" << sweep
                << " epsilon=" << epsilon
                << " error=" << state.final_error << "\n";
    }
    if (state.final_error <= opt.convergence_error &&
        state.final_stage + 1 == opt.stages.size()) {
      break;
    }
  }
  return state;
}

ElemT ContractScalarNetwork(const Tensor &A, const Tensor &B) {
  Tensor out;
  Tensor A_work = A;
  Tensor B_work = B;
  Contract(&A_work, {0, 1, 2}, &B_work, {0, 1, 2}, &out);
  return ElemT(out());
}

EnvironmentTrajectory RunTRG(
    const Options &opt,
    const SimpleUpdateState &su
) {
  EnvironmentTrajectory trajectory;
  trajectory.steps.reserve(opt.trg_steps);
  trajectory.state = MakeEnvironmentState(InitializeDoubleLayer(
      su.T_A, su.T_B, su.lambda_a, su.lambda_b, su.lambda_c));

  for (size_t step = 1; step <= opt.trg_steps; ++step) {
    auto output = EnvironmentRGStep(
        trajectory.state,
        1,
        opt.trg_bond_dim,
        opt.trunc_err,
        static_cast<RealT>(1e-30),
        opt.trg_bond_weight_k);
    trajectory.steps.push_back(output.artifacts);
    trajectory.state = std::move(output.next_state);
    std::cout << "  TRG step=" << step << "\n";
  }
  return trajectory;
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
    const Options &opt,
    const SimpleUpdateState &su,
    const EnvironmentTrajectory &env,
    const TwoSiteOperator &op,
    const std::string &label
) {
  if (env.steps.empty()) {
    throw std::runtime_error("TRG trajectory is empty.");
  }

  auto first = RunImpurityFirstStep(
      su.T_A, su.T_B,
      su.lambda_a, su.lambda_b, su.lambda_c,
      op,
      env.steps.at(0),
      1,
      opt.trg_bond_dim,
      opt.trunc_err,
      opt.trg_bond_weight_k);

  ImpurityState impurity = std::move(first.state);
  for (size_t i = 1; i < env.steps.size(); ++i) {
    auto output = RunImpurityRGStep(
        impurity,
        env.steps.at(i),
        1,
        opt.trg_bond_dim,
        opt.trunc_err,
        opt.trg_bond_weight_k);
    impurity = std::move(output.state);
  }

  ObservableResult result;
  result.label = label;
  result.denominator = ContractScalarNetwork(env.state.A, env.state.B);
  if (std::abs(result.denominator) < 1e-30) {
    throw std::runtime_error("TRG denominator is numerically zero.");
  }
  result.numerator = ContractScalarNetwork(impurity.A, impurity.B);
  result.ratio = result.numerator / result.denominator;
  return result;
}

EnergyResult MeasureEnergy(
    const Options &opt,
    const SimpleUpdateState &su,
    const EnvironmentTrajectory &env,
    const double delta,
    const std::string &label_prefix
) {
  Hamiltonian ham(delta, 0.0);
  EnergyResult result;
  result.x = MeasureTwoSiteObservable(
      opt, su, env,
      MakeGeneralTwoSiteOperator(
          ham.BondHamiltonian(BondDir::X), ImpurityBondDir::X, label_prefix + "_x"),
      label_prefix + "_x");
  result.y = MeasureTwoSiteObservable(
      opt, su, env,
      MakeGeneralTwoSiteOperator(
          ham.BondHamiltonian(BondDir::Y), ImpurityBondDir::Y, label_prefix + "_y"),
      label_prefix + "_y");
  result.z = MeasureTwoSiteObservable(
      opt, su, env,
      MakeGeneralTwoSiteOperator(
          ham.BondHamiltonian(BondDir::Z), ImpurityBondDir::Z, label_prefix + "_z"),
      label_prefix + "_z");
  result.total_per_unit_cell = result.x.ratio + result.y.ratio + result.z.ratio;
  result.per_site = 0.5 * std::real(result.total_per_unit_cell);
  return result;
}

DensityResult MeasureDensity(
    const Options &opt,
    const SimpleUpdateState &su,
    const EnvironmentTrajectory &env
) {
  DensityResult result;
  result.hole_a = MeasureTwoSiteObservable(
      opt, su, env, MakeTwoSiteOperator("Nh", "Id", "X"), "hole_density_a");
  result.hole_b = MeasureTwoSiteObservable(
      opt, su, env, MakeTwoSiteOperator("Id", "Nh", "X"), "hole_density_b");
  result.hole_avg = 0.5 * (std::real(result.hole_a.ratio) + std::real(result.hole_b.ratio));
  result.particle_avg = 1.0 - result.hole_avg;
  return result;
}

void SaveSimpleUpdateState(const SimpleUpdateState &su, const fs::path &dir) {
  EnsureDirectoryExists(dir);
  WriteTensorToFile(su.T_A, dir / "T_A.tensor");
  WriteTensorToFile(su.T_B, dir / "T_B.tensor");
  WriteTensorToFile(su.lambda_a, dir / "lambda_a.tensor");
  WriteTensorToFile(su.lambda_b, dir / "lambda_b.tensor");
  WriteTensorToFile(su.lambda_c, dir / "lambda_c.tensor");
}

void WriteObservable(std::ofstream &os, const ObservableResult &obs) {
  os << obs.label << "_real " << std::real(obs.ratio) << "\n";
  os << obs.label << "_imag " << std::imag(obs.ratio) << "\n";
  os << obs.label << "_numerator_real " << std::real(obs.numerator) << "\n";
  os << obs.label << "_numerator_imag " << std::imag(obs.numerator) << "\n";
  os << obs.label << "_denominator_real " << std::real(obs.denominator) << "\n";
  os << obs.label << "_denominator_imag " << std::imag(obs.denominator) << "\n";
}

void WriteCaseSummary(const ScanResult &result, const Options &opt) {
  EnsureDirectoryExists(result.case_dir);
  std::ofstream os(result.case_dir / "result.txt");
  if (!os) {
    throw std::runtime_error("failed to write case summary.");
  }
  os << std::setprecision(17);
  os << "mu " << result.mu << "\n";
  os << "delta " << result.delta << "\n";
  os << "seed " << result.seed << "\n";
  os << "simple_update_bond_dim " << opt.simple_update_bond_dim << "\n";
  os << "trg_bond_dim " << opt.trg_bond_dim << "\n";
  os << "simple_update_sweeps_done " << result.simple_update.sweeps_done << "\n";
  os << "simple_update_final_error " << result.simple_update.final_error << "\n";
  os << "simple_update_final_stage " << result.simple_update.final_stage << "\n";
  os << "trg_steps " << opt.trg_steps << "\n";
  os << "energy_mu_for_measurement 0\n";
  os << "energy_per_site " << result.energy.per_site << "\n";
  os << "hole_density_avg " << result.density.hole_avg << "\n";
  os << "particle_density_avg " << result.density.particle_avg << "\n";
  WriteObservable(os, result.energy.x);
  WriteObservable(os, result.energy.y);
  WriteObservable(os, result.energy.z);
  WriteObservable(os, result.density.hole_a);
  WriteObservable(os, result.density.hole_b);
}

void WriteDoubleCell(std::ostream &os, const double value) {
  if (std::isfinite(value)) {
    os << std::setprecision(17) << value;
  } else {
    os << "nan";
  }
}

std::string DoubleCellString(const double value) {
  std::ostringstream os;
  WriteDoubleCell(os, value);
  return os.str();
}

std::vector<std::string> SplitTSVLine(const std::string &line) {
  std::vector<std::string> fields;
  size_t begin = 0;
  while (begin <= line.size()) {
    const auto end = line.find('\t', begin);
    if (end == std::string::npos) {
      fields.push_back(line.substr(begin));
      break;
    }
    fields.push_back(line.substr(begin, end - begin));
    begin = end + 1;
  }
  return fields;
}

std::vector<std::string> ScanTableColumns() {
  return {
      "mu",
      "delta",
      "seed",
      "simple_update_bond_dim",
      "trg_bond_dim",
      "sweeps_done",
      "final_error",
      "energy_per_site",
      "hole_density_a",
      "hole_density_b",
      "hole_density_avg",
      "particle_density_avg",
      "case_dir"};
}

bool NonEmptyFileExists(const fs::path &path) {
  std::error_code ec;
  if (!fs::exists(path, ec) || !fs::is_regular_file(path, ec)) {
    return false;
  }
  return fs::file_size(path, ec) > 0;
}

std::map<std::string, size_t> ColumnPositions(
    const std::vector<std::string> &columns
) {
  std::map<std::string, size_t> positions;
  for (size_t i = 0; i < columns.size(); ++i) {
    positions[columns[i]] = i;
  }
  return positions;
}

std::vector<std::string> ReadScanHeader(const fs::path &path) {
  std::ifstream is(path);
  if (!is) {
    throw std::runtime_error("failed to read scan table header: " + path.string());
  }
  std::string line;
  std::getline(is, line);
  if (!line.empty() && line.back() == '\r') {
    line.pop_back();
  }
  return SplitTSVLine(line);
}

std::string IntegerCellString(const size_t value) {
  std::ostringstream os;
  os << value;
  return os.str();
}

std::string IntegerCellString(const unsigned long long value) {
  std::ostringstream os;
  os << value;
  return os.str();
}

std::string ScanFieldValue(const ScanResult &row, const std::string &column) {
  if (column == "mu") {
    return DoubleCellString(row.mu);
  }
  if (column == "delta") {
    return DoubleCellString(row.delta);
  }
  if (column == "seed") {
    return IntegerCellString(row.seed);
  }
  if (column == "simple_update_bond_dim") {
    return IntegerCellString(row.simple_update_bond_dim);
  }
  if (column == "trg_bond_dim") {
    return IntegerCellString(row.trg_bond_dim);
  }
  if (column == "sweeps_done") {
    return IntegerCellString(row.simple_update.sweeps_done);
  }
  if (column == "final_error") {
    return DoubleCellString(row.simple_update.final_error);
  }
  if (column == "energy_per_site" || column == "energy_without_mu_per_site") {
    return DoubleCellString(row.energy.per_site);
  }
  if (column == "hole_density_a") {
    return DoubleCellString(std::real(row.density.hole_a.ratio));
  }
  if (column == "hole_density_b") {
    return DoubleCellString(std::real(row.density.hole_b.ratio));
  }
  if (column == "hole_density_avg") {
    return DoubleCellString(row.density.hole_avg);
  }
  if (column == "particle_density_avg") {
    return DoubleCellString(row.density.particle_avg);
  }
  if (column == "case_dir") {
    return row.case_dir.string();
  }
  return "";
}

void WriteScanHeaderForColumns(
    std::ostream &os,
    const std::vector<std::string> &columns
) {
  for (size_t i = 0; i < columns.size(); ++i) {
    if (i != 0) {
      os << "\t";
    }
    os << columns[i];
  }
  os << "\n";
}

void WriteScanRowForColumns(
    std::ostream &os,
    const ScanResult &row,
    const std::vector<std::string> &columns
) {
  for (size_t i = 0; i < columns.size(); ++i) {
    if (i != 0) {
      os << "\t";
    }
    os << ScanFieldValue(row, columns[i]);
  }
  os << "\n";
}

void AppendScanRow(const fs::path &path, const ScanResult &row) {
  EnsureDirectoryExists(path.parent_path());
  const bool append_to_existing = NonEmptyFileExists(path);
  const auto columns = append_to_existing ? ReadScanHeader(path) : ScanTableColumns();
  std::ofstream os(path, std::ios::app);
  if (!os) {
    throw std::runtime_error("failed to append scan table: " + path.string());
  }
  if (!append_to_existing) {
    WriteScanHeaderForColumns(os, columns);
  }
  WriteScanRowForColumns(os, row, columns);
}

void WriteScanTable(const fs::path &path, const std::vector<ScanResult> &rows) {
  EnsureDirectoryExists(path.parent_path());
  std::ofstream os(path);
  if (!os) {
    throw std::runtime_error("failed to write scan table: " + path.string());
  }
  const auto columns = ScanTableColumns();
  WriteScanHeaderForColumns(os, columns);
  for (const auto &row : rows) {
    WriteScanRowForColumns(os, row, columns);
  }
}

std::string RequiredField(
    const std::vector<std::string> &fields,
    const std::map<std::string, size_t> &positions,
    const std::string &column
) {
  const auto it = positions.find(column);
  if (it == positions.end() || it->second >= fields.size()) {
    throw std::runtime_error("missing required column: " + column);
  }
  return Trim(fields[it->second]);
}

std::string OptionalField(
    const std::vector<std::string> &fields,
    const std::map<std::string, size_t> &positions,
    const std::string &column
) {
  const auto it = positions.find(column);
  if (it == positions.end() || it->second >= fields.size()) {
    return "";
  }
  return Trim(fields[it->second]);
}

double ParseDoubleCell(const std::string &text) {
  if (text.empty()) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  return std::stod(text);
}

size_t ParseSizeCell(const std::string &text) {
  return static_cast<size_t>(std::stoull(text));
}

ScanResult ParseScanRow(
    const std::vector<std::string> &fields,
    const std::map<std::string, size_t> &positions
) {
  ScanResult row;
  row.mu = ParseDoubleCell(RequiredField(fields, positions, "mu"));
  row.delta = ParseDoubleCell(RequiredField(fields, positions, "delta"));
  row.seed = std::stoull(RequiredField(fields, positions, "seed"));
  row.simple_update_bond_dim = ParseSizeCell(
      RequiredField(fields, positions, "simple_update_bond_dim"));
  row.trg_bond_dim = ParseSizeCell(RequiredField(fields, positions, "trg_bond_dim"));
  row.simple_update.sweeps_done = ParseSizeCell(
      RequiredField(fields, positions, "sweeps_done"));
  row.simple_update.final_error = ParseDoubleCell(
      RequiredField(fields, positions, "final_error"));

  std::string energy = OptionalField(fields, positions, "energy_per_site");
  if (energy.empty()) {
    energy = OptionalField(fields, positions, "energy_without_mu_per_site");
  }
  if (energy.empty()) {
    throw std::runtime_error("missing required column: energy_per_site");
  }
  row.energy.per_site = ParseDoubleCell(energy);
  row.density.hole_a.ratio = ElemT(
      ParseDoubleCell(RequiredField(fields, positions, "hole_density_a")), 0.0);
  row.density.hole_b.ratio = ElemT(
      ParseDoubleCell(RequiredField(fields, positions, "hole_density_b")), 0.0);
  row.density.hole_avg = ParseDoubleCell(
      RequiredField(fields, positions, "hole_density_avg"));
  row.density.particle_avg = ParseDoubleCell(
      RequiredField(fields, positions, "particle_density_avg"));
  row.case_dir = OptionalField(fields, positions, "case_dir");
  return row;
}

std::vector<ScanResult> LoadScanTable(const fs::path &path) {
  std::vector<ScanResult> rows;
  if (!NonEmptyFileExists(path)) {
    return rows;
  }

  std::ifstream is(path);
  if (!is) {
    throw std::runtime_error("failed to read scan table: " + path.string());
  }

  std::string line;
  if (!std::getline(is, line)) {
    return rows;
  }
  if (!line.empty() && line.back() == '\r') {
    line.pop_back();
  }
  const auto positions = ColumnPositions(SplitTSVLine(line));

  size_t line_no = 1;
  while (std::getline(is, line)) {
    ++line_no;
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (Trim(line).empty()) {
      continue;
    }
    try {
      rows.push_back(ParseScanRow(SplitTSVLine(line), positions));
    } catch (const std::exception &e) {
      std::ostringstream msg;
      msg << "failed to parse " << path.string()
          << " at line " << line_no << ": " << e.what();
      throw std::runtime_error(msg.str());
    }
  }
  return rows;
}

std::string ScanRowIdentity(const ScanResult &row) {
  std::ostringstream os;
  os << std::setprecision(17)
     << row.mu << "\t"
     << row.delta << "\t"
     << row.seed << "\t"
     << row.simple_update_bond_dim << "\t"
     << row.trg_bond_dim << "\t"
     << row.case_dir.string();
  return os.str();
}

void AppendUniqueRows(
    std::vector<ScanResult> &rows,
    const std::vector<ScanResult> &extra
) {
  std::set<std::string> seen;
  for (const auto &row : rows) {
    seen.insert(ScanRowIdentity(row));
  }
  for (const auto &row : extra) {
    if (seen.insert(ScanRowIdentity(row)).second) {
      rows.push_back(row);
    }
  }
}

bool EnergyIsBetter(const double candidate, const double current) {
  if (std::isfinite(candidate) && !std::isfinite(current)) {
    return true;
  }
  if (!std::isfinite(candidate)) {
    return false;
  }
  return candidate < current;
}

std::vector<ScanResult> BestRowsByMuDelta(const std::vector<ScanResult> &rows) {
  std::map<std::pair<double, double>, ScanResult> best;
  for (const auto &row : rows) {
    const auto key = std::make_pair(row.mu, row.delta);
    const auto it = best.find(key);
    if (it == best.end() ||
        EnergyIsBetter(row.energy.per_site, it->second.energy.per_site)) {
      best[key] = row;
    }
  }
  std::vector<ScanResult> out;
  out.reserve(best.size());
  for (const auto &item : best) {
    out.push_back(item.second);
  }
  return out;
}

ScanResult RunCase(
    const Options &opt,
    const double mu,
    const double delta,
    const unsigned long long seed
) {
  ScanResult result;
  result.mu = mu;
  result.delta = delta;
  result.seed = seed;
  result.simple_update_bond_dim = opt.simple_update_bond_dim;
  result.trg_bond_dim = opt.trg_bond_dim;
  result.case_dir = opt.output_root / CaseName(
      opt.simple_update_bond_dim, opt.trg_bond_dim, mu, delta, seed);

  std::cout << "\n=== mu=" << FormatReal(mu)
            << " delta=" << FormatReal(delta)
            << " seed=" << seed << " ===\n";

  result.simple_update = RunSimpleUpdate(opt, mu, delta, seed);
  SaveSimpleUpdateState(result.simple_update, result.case_dir / "simple_update");

  auto env = RunTRG(opt, result.simple_update);
  result.energy = MeasureEnergy(
      opt, result.simple_update, env, delta, "energy");
  result.density = MeasureDensity(opt, result.simple_update, env);

  WriteCaseSummary(result, opt);
  std::cout << "  energy_per_site=" << result.energy.per_site
            << " hole_density_avg=" << result.density.hole_avg
            << " particle_density_avg=" << result.density.particle_avg << "\n";
  return result;
}

int RunScan(const Options &opt) {
  EnsureDirectoryExists(opt.output_root);
  const fs::path scan_table = opt.output_root / "scan_results.tsv";
  const fs::path best_table = opt.output_root / "best_by_mu_delta.tsv";
  std::vector<ScanResult> rows = LoadScanTable(scan_table);
  const auto existing_best_rows = LoadScanTable(best_table);
  AppendUniqueRows(rows, existing_best_rows);
  if (!rows.empty()) {
    std::cout << "Loaded " << rows.size()
              << " existing result rows from previous TSV files.\n";
    WriteScanTable(best_table, BestRowsByMuDelta(rows));
  }

  for (const double mu : opt.mus) {
    for (const double delta : opt.deltas) {
      for (const auto seed : opt.seeds) {
        const auto row = RunCase(opt, mu, delta, seed);
        rows.push_back(row);
        AppendScanRow(scan_table, row);
        WriteScanTable(best_table, BestRowsByMuDelta(rows));
      }
    }
  }

  const auto best = BestRowsByMuDelta(rows);
  std::cout << "\nBest seeds by (mu, delta):\n";
  for (const auto &row : best) {
    std::cout << "  mu=" << FormatReal(row.mu)
              << " delta=" << FormatReal(row.delta)
              << " seed=" << row.seed
              << " energy_per_site=" << row.energy.per_site
              << " particle_density_avg=" << row.density.particle_avg << "\n";
  }
  std::cout << "\nWrote " << scan_table.string() << "\n";
  std::cout << "Wrote " << best_table.string() << "\n";
  return 0;
}

}  // namespace initial_state_scan
}  // namespace honeycomb_ipeps

int main(int argc, char **argv) {
  try {
    const auto options = honeycomb_ipeps::initial_state_scan::ParseOptions(argc, argv);
    return honeycomb_ipeps::initial_state_scan::RunScan(options);
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}
