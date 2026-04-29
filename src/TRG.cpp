#include "environment.h"
#include "hamiltonian.h"
#include "impurity_operator.h"
#include "impurity_trg.h"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace honeycomb_ipeps {

namespace fs = std::filesystem;

struct SUState {
  Tensor T_A, T_B, lambda_a, lambda_b, lambda_c;
  double delta = 0.0, mu = 0.0;
};

struct Channel {
  std::string name;
  TwoSiteOperator op;
  ImpurityIOOptions io;
  ImpurityState state;
  ElemT numerator = 0.0;
};

double ReadValue(const fs::path &file, const std::string &key) {
  std::ifstream is(file);
  std::string name;
  double value = 0.0;
  while (is >> name >> value) if (name == key) return value;
  throw std::runtime_error("Missing " + key + " in " + file.string());
}

std::vector<size_t> ParseDims(std::string text) {
  for (char &c : text) if (c == '[' || c == ']' || c == ',') c = ' ';
  std::istringstream is(text);
  std::vector<size_t> dims;
  for (size_t x; is >> x;) dims.push_back(x);
  return dims;
}

std::string FormatRealForPath(const RealT value) {
  std::ostringstream os;
  os << std::setprecision(12) << value;
  std::string text = os.str();
  for (char &c : text) {
    if (c == '+') {
      c = 'p';
    }
  }
  return text;
}

fs::path StepDir(const fs::path &root, size_t step) {
  std::ostringstream os;
  os << "step_" << std::setw(6) << std::setfill('0') << step;
  return root / "steps" / os.str();
}

ElemT ContractScalarNetwork(const Tensor &A, const Tensor &B) {
  Tensor Aw = A, Bw = B, out;
  Contract(&Aw, {0, 1, 2}, &Bw, {0, 1, 2}, &out);
  return ElemT(out());
}

TwoSiteOperator GeneralOp(const Tensor &op_ab, ImpurityBondDir dir, const std::string &name) {
  TwoSiteOperator op;
  op.bond_dir = dir;
  op.bond_dir_name = ImpurityBondDirName(dir);
  op.op_a_name = name;
  op.op_b_name = name;
  op.op_ab = op_ab;
  return op;
}

Channel MakeChannel(const std::string &name, const TwoSiteOperator &op, const fs::path &root) {
  Channel ch;
  ch.name = name;
  ch.op = op;
  ch.io.root_dir = root;
  return ch;
}

ElemT AdvanceChannel(
    Channel &ch,
    const SUState &su,
    const EnvironmentStepArtifacts &env_step,
    const size_t step,
    const size_t chi,
    const RealT bond_weight_k
) {
  if (step == 1) {
    auto first = RunImpurityFirstStep(
        su.T_A, su.T_B, su.lambda_a, su.lambda_b, su.lambda_c,
        ch.op, env_step, 1, chi, 1e-12, bond_weight_k);
    SaveImpurityStepArtifacts(ch.io, MakeImpurityStepArtifacts(first, env_step.scale));
    SaveImpurityCheckpoint(ch.io, first.state);
    ch.state = first.state;
  } else {
    auto next = RunImpurityRGStep(ch.state, env_step, 1, chi, 1e-12, bond_weight_k);
    SaveImpurityStepArtifacts(ch.io, MakeImpurityStepArtifacts(next, env_step.scale));
    SaveImpurityCheckpoint(ch.io, next.state);
    ch.state = next.state;
  }
  ch.numerator = ContractScalarNetwork(ch.state.A, ch.state.B);
  return ch.numerator;
}

ElemT ChannelRatioOrZero(
    const std::vector<Channel> &channels,
    const std::string &name,
    const ElemT &denom
) {
  for (const auto &channel : channels) {
    if (channel.name == name) {
      return channel.numerator / denom;
    }
  }
  return ElemT(0.0, 0.0);
}

void SaveStep(const fs::path &root, size_t step, const EnvironmentState &env, const std::vector<Channel> &c) {
  fs::path dir = StepDir(root, step);
  EnsureDirectoryExists(dir);
  WriteTensorToFile(env.A, dir / "env_A.tensor");
  WriteTensorToFile(env.B, dir / "env_B.tensor");
  for (const auto &x : c) {
    WriteTensorToFile(x.state.A, dir / (x.name + "_A.tensor"));
    WriteTensorToFile(x.state.B, dir / (x.name + "_B.tensor"));
  }

  ElemT denom = ContractScalarNetwork(env.A, env.B);
  ElemT ex = ChannelRatioOrZero(c, "energy_x", denom);
  ElemT ey = ChannelRatioOrZero(c, "energy_y", denom);
  ElemT ez = ChannelRatioOrZero(c, "energy_z", denom);
  ElemT ha = ChannelRatioOrZero(c, "hole_a", denom);
  ElemT hb = ChannelRatioOrZero(c, "hole_b", denom);
  ElemT sa1 = ChannelRatioOrZero(c, "sc_a1", denom);
  ElemT sb1 = ChannelRatioOrZero(c, "sc_b1", denom);
  ElemT sc1 = ChannelRatioOrZero(c, "sc_c1", denom);
  ElemT sa2 = ChannelRatioOrZero(c, "sc_a2", denom);
  ElemT sb2 = ChannelRatioOrZero(c, "sc_b2", denom);
  ElemT sc2 = ChannelRatioOrZero(c, "sc_c2", denom);

  std::ofstream os(dir / "observables.txt");
  os << std::setprecision(17)
     << "step " << step << "\n"
     << "energy_x " << std::real(ex) << "\n"
     << "energy_y " << std::real(ey) << "\n"
     << "energy_z " << std::real(ez) << "\n"
     << "energy_per_site " << 0.5 * std::real(ex + ey + ez) << "\n"
     << "hole_density_a " << ha<< "\n"
     << "Id " << hb<< "\n"
     << "sc_a1_real " << std::real(sa1) << "\n"
     << "sc_a1_imag " << std::imag(sa1) << "\n"
     << "sc_b1_real " << std::real(sb1) << "\n"
     << "sc_b1_imag " << std::imag(sb1) << "\n"
     << "sc_c1_real " << std::real(sc1) << "\n"
     << "sc_c1_imag " << std::imag(sc1) << "\n"
     << "sc_a2_real " << std::real(sa2) << "\n"
     << "sc_a2_imag " << std::imag(sa2) << "\n"
     << "sc_b2_real " << std::real(sb2) << "\n"
     << "sc_b2_imag " << std::imag(sb2) << "\n"
     << "sc_c2_real " << std::real(sc2) << "\n"
     << "sc_c2_imag " << std::imag(sc2) << "\n";
}

SUState LoadSU(const fs::path &dir) {
  SUState su;
  su.T_A = ReadTensorFromFile(dir / "T_A.tensor");
  su.T_B = ReadTensorFromFile(dir / "T_B.tensor");
  su.lambda_a = ReadTensorFromFile(dir / "lambda_a.tensor");
  su.lambda_b = ReadTensorFromFile(dir / "lambda_b.tensor");
  su.lambda_c = ReadTensorFromFile(dir / "lambda_c.tensor");
  su.mu = ReadValue(dir / "result.txt", "mu");
  su.delta = ReadValue(dir / "result.txt", "delta");
  return su;
}

void RunTRG(
    const SUState &su,
    const fs::path &input_dir,
    const size_t chi,
    const size_t steps,
    const RealT bond_weight_k
) {
  std::string out_name = "trg_chi=" + std::to_string(chi) +
                         "_steps=" + std::to_string(steps);
  if (std::abs(bond_weight_k + static_cast<RealT>(1.0)) > static_cast<RealT>(1e-15)) {
    out_name += "_k=" + FormatRealForPath(bond_weight_k);
  }
  fs::path out = input_dir / out_name;
  Hamiltonian ham(su.delta, 0);
  Tensor cmu_cmd = BuildTwoSitePhysicalOperator(BuildSingleSiteOperator("Cmu"), BuildSingleSiteOperator("Cmd"));
  Tensor cmd_cmu = BuildTwoSitePhysicalOperator(BuildSingleSiteOperator("Cmd"), BuildSingleSiteOperator("Cmu"));

  std::vector<Channel> channels = {
      MakeChannel("energy_x", GeneralOp(ham.BondHamiltonian(BondDir::X), ImpurityBondDir::X, "Hx"), out / "energy_x"),
      MakeChannel("energy_y", GeneralOp(ham.BondHamiltonian(BondDir::Y), ImpurityBondDir::Y, "Hy"), out / "energy_y"),
      MakeChannel("energy_z", GeneralOp(ham.BondHamiltonian(BondDir::Z), ImpurityBondDir::Z, "Hz"), out / "energy_z")
  };

  const bool pure_kitaev_benchmark = std::abs(su.delta) < 1e-15;
  if (!pure_kitaev_benchmark) {
    channels.push_back(MakeChannel("hole_a", MakeTwoSiteOperator("Nh", "Id", "X"), out / "hole_a"));
    channels.push_back(MakeChannel("hole_b", MakeTwoSiteOperator("Id", "Id", "X"), out / "hole_b"));
    channels.push_back(MakeChannel("sc_a1", GeneralOp(cmu_cmd, ImpurityBondDir::X, "SCA1"), out / "sc_a1"));
    channels.push_back(MakeChannel("sc_b1", GeneralOp(cmu_cmd, ImpurityBondDir::Y, "SCB1"), out / "sc_b1"));
    channels.push_back(MakeChannel("sc_c1", GeneralOp(cmu_cmd, ImpurityBondDir::Z, "SCC1"), out / "sc_c1"));
    channels.push_back(MakeChannel("sc_a2", GeneralOp(cmd_cmu, ImpurityBondDir::X, "SCA2"), out / "sc_a2"));
    channels.push_back(MakeChannel("sc_b2", GeneralOp(cmd_cmu, ImpurityBondDir::Y, "SCB2"), out / "sc_b2"));
    channels.push_back(MakeChannel("sc_c2", GeneralOp(cmd_cmu, ImpurityBondDir::Z, "SCC2"), out / "sc_c2"));
  } else {
    std::cout << "  delta=0 benchmark: skip hole/sc impurity channels that are exactly zero.\n";
  }

  EnvironmentIOOptions env_io;
  env_io.root_dir = out / "environment";
  auto env = MakeEnvironmentState(InitializeDoubleLayer(su.T_A, su.T_B, su.lambda_a, su.lambda_b, su.lambda_c));
  SaveEnvironmentCheckpoint(env_io, env);

  for (size_t step = 1; step <= steps; ++step) {
    auto env_out = EnvironmentRGStep(env, 1, chi, 1e-12,
                                     static_cast<RealT>(1e-30),
                                     bond_weight_k);
    SaveEnvironmentStepArtifacts(env_io, env_out.artifacts);
    SaveEnvironmentCheckpoint(env_io, env_out.next_state);
    env = env_out.next_state;

    for (auto &ch : channels) {
      AdvanceChannel(ch, su, env_out.artifacts, step, chi, bond_weight_k);
    }
    SaveStep(out, step, env, channels);
  }
}

}  // namespace honeycomb_ipeps

int main(int argc, char **argv) {
  using namespace honeycomb_ipeps;

  try {
    fs::path input_dir;
    std::vector<size_t> dims;
    size_t steps = 0;
    RealT bond_weight_k = static_cast<RealT>(-1.0);
    for (int i = 1; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "--input-dir" && i + 1 < argc) input_dir = argv[++i];
      else if ((arg == "--bond-dims" || arg == "--trg-dims") && i + 1 < argc) dims = ParseDims(argv[++i]);
      else if ((arg == "--steps" || arg == "--trg-steps") && i + 1 < argc) steps = std::stoull(argv[++i]);
      else if ((arg == "--bond-weight-k" || arg == "--trg-k" || arg == "--k") && i + 1 < argc) {
        bond_weight_k = static_cast<RealT>(std::stod(argv[++i]));
      }
    }
    if (input_dir.empty() || dims.empty() || steps == 0) {
      throw std::runtime_error(
          "Usage: TRG --input-dir <simple_update_dir> --bond-dims [32,64] "
          "--steps 6 [--bond-weight-k -1]");
    }

    SUState su = LoadSU(input_dir);
    for (size_t chi : dims) {
      std::cout << "\n=== TRG chi=" << chi
                << " k=" << bond_weight_k << " ===\n";
      RunTRG(su, input_dir, chi, steps, bond_weight_k);
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}
