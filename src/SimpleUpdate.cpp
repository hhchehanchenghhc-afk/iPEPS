#include "hamiltonian.h"
#include "simple_update.h"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <array>
#include <cmath>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace honeycomb_ipeps {

namespace fs = std::filesystem;
using json = nlohmann::json;

struct Stage { double epsilon, trigger; };

struct Config {
  fs::path output_root;
  fs::path init_from_dir;
  std::vector<size_t> D;
  std::vector<double> mu, delta;
  std::vector<Stage> stages;
  size_t max_sweeps;
  double trunc_err, convergence_err;
  double bond_weight_k;
  unsigned long long seed;
  std::string initial_state;
  double initial_product_seed;
  double initial_virtual_noise;
  double init_from_tensor_noise;
  double init_from_lambda_seed;
  bool init_from_single_sector;
};

template <typename T>
std::vector<T> ReadArray(const json &j, const char *key) {
  return j.at(key).get<std::vector<T>>();
}

std::string ToString(double x) {
  std::ostringstream os;
  os << std::setprecision(12) << x;
  return os.str();
}

Tensor UnitDiagonal(const IndexT &left, const IndexT &right, size_t dim) {
  Tensor lambda({left, right});
  lambda.Fill(QNT(0), ElemT(0.0, 0.0));
  for (size_t i = 0; i < dim; ++i) lambda.SetElem({i, i}, ElemT(1.0, 0.0));
  return lambda;
}

std::vector<double> Diag(const Tensor &lambda) {
  size_t dim = lambda.GetShape().at(0);
  std::vector<double> out(dim, 0.0);
  for (size_t i = 0; i < dim; ++i) out[i] = std::abs(lambda.GetElem({i, i}));
  return out;
}

double WeightError(
    const std::vector<double> &a, const std::vector<double> &b, const std::vector<double> &c,
    const std::vector<double> &ap, const std::vector<double> &bp, const std::vector<double> &cp) {
  double err = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    err += std::abs(a[i] - ap[i]) + std::abs(b[i] - bp[i]) + std::abs(c[i] - cp[i]);
  }
  return err / 3.0;
}

int FZ2ParityAt(const Tensor &tensor, const size_t axis, const size_t coor) {
  return tensor.GetIndex(axis).GetQNSctFromActualCoor(coor).GetQn() == QNT(1) ? 1 : 0;
}

size_t ParitySectorOffsetAt(const Tensor &tensor, const size_t axis, const size_t coor) {
  const int parity = FZ2ParityAt(tensor, axis, coor);
  size_t offset = 0;
  for (size_t i = 0; i < coor; ++i) {
    if (FZ2ParityAt(tensor, axis, i) == parity) {
      ++offset;
    }
  }
  return offset;
}

size_t ParitySectorSize(const Tensor &tensor, const size_t axis, const int parity) {
  size_t count = 0;
  const auto dim = tensor.GetShape().at(axis);
  for (size_t i = 0; i < dim; ++i) {
    if (FZ2ParityAt(tensor, axis, i) == parity) {
      ++count;
    }
  }
  return count;
}

size_t DestCoordinateForSource(
    const Tensor &src,
    const Tensor &dst,
    const size_t axis,
    const size_t src_coor
) {
  const int parity = FZ2ParityAt(src, axis, src_coor);
  const size_t offset = ParitySectorOffsetAt(src, axis, src_coor);
  size_t seen = 0;
  const auto dim = dst.GetShape().at(axis);
  for (size_t i = 0; i < dim; ++i) {
    if (FZ2ParityAt(dst, axis, i) != parity) {
      continue;
    }
    if (seen == offset) {
      return i;
    }
    ++seen;
  }
  throw std::runtime_error("Failed to embed saved coordinate into the target tensor.");
}

bool CoordinateExistsInSource(
    const Tensor &src,
    const Tensor &dst,
    const size_t axis,
    const size_t dst_coor
) {
  const int parity = FZ2ParityAt(dst, axis, dst_coor);
  const size_t offset = ParitySectorOffsetAt(dst, axis, dst_coor);
  return offset < ParitySectorSize(src, axis, parity);
}

ElemT UniformComplex(
    std::mt19937_64 &rng,
    std::uniform_real_distribution<double> &dist
) {
  return ElemT(dist(rng), dist(rng));
}

void InitializeTensorPureRandom(
    Tensor &tensor,
    std::mt19937_64 &rng
) {
  tensor.Fill(QNT(0), ElemT(0.0, 0.0));
  const auto shape = tensor.GetShape();
  std::uniform_real_distribution<double> centered(-1.0, 1.0);

  for (size_t m = 0; m < shape[0]; ++m) {
    const int pm = FZ2ParityAt(tensor, 0, m);
    for (size_t a = 0; a < shape[1]; ++a) {
      const int pa = FZ2ParityAt(tensor, 1, a);
      for (size_t b = 0; b < shape[2]; ++b) {
        const int pb = FZ2ParityAt(tensor, 2, b);
        for (size_t c = 0; c < shape[3]; ++c) {
          const int pc = FZ2ParityAt(tensor, 3, c);
          if (((pm + pa + pb + pc) % 2) != 0) {
            continue;
          }
          tensor.SetElem({m, a, b, c}, UniformComplex(rng, centered));
        }
      }
    }
  }
}

void InitializeTensorLikeFortranEvolution(
    Tensor &tensor,
    std::mt19937_64 &rng,
    std::uniform_real_distribution<double> &dist
) {
  tensor.Fill(QNT(0), ElemT(0.0, 0.0));
  const auto shape = tensor.GetShape();

  for (size_t m = 0; m < shape[0]; ++m) {
    const int pm = FZ2ParityAt(tensor, 0, m);
    for (size_t a = 0; a < shape[1]; ++a) {
      const int pa = FZ2ParityAt(tensor, 1, a);
      for (size_t b = 0; b < shape[2]; ++b) {
        const int pb = FZ2ParityAt(tensor, 2, b);
        for (size_t c = 0; c < shape[3]; ++c) {
          const int pc = FZ2ParityAt(tensor, 3, c);
          if (((pm + pa + pb + pc) % 2) != 0) {
            continue;
          }

          ElemT value = ElemT(0.01, 0.0) * UniformComplex(rng, dist);
          if (pm == 0 && pa == 0 && pb == 0 && pc == 0) {
            value = UniformComplex(rng, dist);
          }
          tensor.SetElem({m, a, b, c}, value);
        }
      }
    }
  }
}

void InitializePairLikeFortranEvolution(
    Tensor &T_A,
    Tensor &T_B,
    const unsigned long long seed
) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> dist(0.0, 1.0);
  InitializeTensorLikeFortranEvolution(T_A, rng, dist);
  InitializeTensorLikeFortranEvolution(T_B, rng, dist);
}

void InitializePureRandomPair(
    Tensor &T_A,
    Tensor &T_B,
    const unsigned long long seed
) {
  std::mt19937_64 rng(seed);
  InitializeTensorPureRandom(T_A, rng);
  InitializeTensorPureRandom(T_B, rng);
}

std::array<ElemT, Hamiltonian::kPhysDim> MakeKitaev111Spinor(const bool opposite) {
  const double nz = 1.0 / std::sqrt(3.0);
  const double theta = std::acos(nz);
  const double phi = std::acos(-1.0) / 4.0;
  const ElemT phase = std::exp(ElemT(0.0, phi));
  const double c = std::cos(theta / 2.0);
  const double s = std::sin(theta / 2.0);

  if (!opposite) {
    return {ElemT(c, 0.0), phase * ElemT(s, 0.0), ElemT(0.0, 0.0)};
  }
  return {ElemT(s, 0.0), -phase * ElemT(c, 0.0), ElemT(0.0, 0.0)};
}

void InitializeTensorForKitaev111Benchmark(
    Tensor &tensor,
    const std::array<ElemT, Hamiltonian::kPhysDim> &spinor,
    std::mt19937_64 &rng,
    const double product_seed,
    const double virtual_noise
) {
  tensor.Fill(QNT(0), ElemT(0.0, 0.0));
  const auto shape = tensor.GetShape();
  std::uniform_real_distribution<double> centered(-1.0, 1.0);

  for (size_t m = 0; m < shape[0]; ++m) {
    const int pm = FZ2ParityAt(tensor, 0, m);
    if (pm != 0 || std::abs(spinor[m]) < 1e-15) {
      continue;
    }

    for (size_t a = 0; a < shape[1]; ++a) {
      const int pa = FZ2ParityAt(tensor, 1, a);
      for (size_t b = 0; b < shape[2]; ++b) {
        const int pb = FZ2ParityAt(tensor, 2, b);
        for (size_t c = 0; c < shape[3]; ++c) {
          const int pc = FZ2ParityAt(tensor, 3, c);
          if (((pm + pa + pb + pc) % 2) != 0) {
            continue;
          }

          ElemT value = ElemT(0.0, 0.0);
          if (pa == 0 && pb == 0 && pc == 0) {
            value += product_seed * spinor[m];
          }
          value += virtual_noise * spinor[m] * UniformComplex(rng, centered);
          tensor.SetElem({m, a, b, c}, value);
        }
      }
    }
  }
}

void InitializeKitaev111BenchmarkPair(
    Tensor &T_A,
    Tensor &T_B,
    const unsigned long long seed,
    const bool staggered,
    const double product_seed,
    const double virtual_noise
) {
  std::mt19937_64 rng(seed);
  const auto spinor_a = MakeKitaev111Spinor(false);
  const auto spinor_b = MakeKitaev111Spinor(staggered);
  InitializeTensorForKitaev111Benchmark(T_A, spinor_a, rng, product_seed, virtual_noise);
  InitializeTensorForKitaev111Benchmark(T_B, spinor_b, rng, product_seed, virtual_noise);
}

void SaveTensor(const Tensor &tensor, const fs::path &path) {
  std::ofstream os(path, std::ios::binary);
  tensor.StreamWrite(os);
}

Tensor LoadTensor(const fs::path &path) {
  std::ifstream is(path, std::ios::binary);
  Tensor tensor;
  tensor.StreamRead(is);
  return tensor;
}

Tensor ExpandSiteTensorFromSavedState(
    const Tensor &src,
    const Tensor &dst_template,
    const double noise_scale,
    std::mt19937_64 &rng,
    const bool keep_even_only
) {
  Tensor dst = dst_template;
  dst.Fill(QNT(0), ElemT(0.0, 0.0));

  if (noise_scale > 0.0) {
    std::uniform_real_distribution<double> centered(-1.0, 1.0);
    const auto shape = dst.GetShape();
    for (size_t m = 0; m < shape[0]; ++m) {
      const int pm = FZ2ParityAt(dst, 0, m);
      for (size_t a = 0; a < shape[1]; ++a) {
        const int pa = FZ2ParityAt(dst, 1, a);
        for (size_t b = 0; b < shape[2]; ++b) {
          const int pb = FZ2ParityAt(dst, 2, b);
          for (size_t c = 0; c < shape[3]; ++c) {
            const int pc = FZ2ParityAt(dst, 3, c);
            if (((pm + pa + pb + pc) % 2) != 0) {
              continue;
            }

            const bool uses_new_leg =
                !CoordinateExistsInSource(src, dst, 1, a) ||
                !CoordinateExistsInSource(src, dst, 2, b) ||
                !CoordinateExistsInSource(src, dst, 3, c);
            if (uses_new_leg) {
              dst.SetElem({m, a, b, c}, noise_scale * UniformComplex(rng, centered));
            }
          }
        }
      }
    }
  }

  const auto src_shape = src.GetShape();
  for (size_t m = 0; m < src_shape[0]; ++m) {
    if (keep_even_only && FZ2ParityAt(src, 0, m) != 0) {
      continue;
    }
    for (size_t a = 0; a < src_shape[1]; ++a) {
      if (keep_even_only && FZ2ParityAt(src, 1, a) != 0) {
        continue;
      }
      const size_t da = DestCoordinateForSource(src, dst, 1, a);
      for (size_t b = 0; b < src_shape[2]; ++b) {
        if (keep_even_only && FZ2ParityAt(src, 2, b) != 0) {
          continue;
        }
        const size_t db = DestCoordinateForSource(src, dst, 2, b);
        for (size_t c = 0; c < src_shape[3]; ++c) {
          if (keep_even_only && FZ2ParityAt(src, 3, c) != 0) {
            continue;
          }
          const size_t dc = DestCoordinateForSource(src, dst, 3, c);
          dst.SetElem({m, da, db, dc}, src.GetElem({m, a, b, c}));
        }
      }
    }
  }

  return dst;
}

Tensor ExpandLambdaFromSavedState(
    const Tensor &src,
    const Tensor &dst_template,
    const double lambda_seed,
    const bool keep_even_only
) {
  Tensor dst = dst_template;
  dst.Fill(QNT(0), ElemT(0.0, 0.0));

  std::vector<bool> copied(dst.GetShape().at(0), false);
  const auto src_dim = src.GetShape().at(0);
  for (size_t i = 0; i < src_dim; ++i) {
    if (keep_even_only && FZ2ParityAt(src, 0, i) != 0) {
      continue;
    }
    const size_t di = DestCoordinateForSource(src, dst, 0, i);
    dst.SetElem({di, di}, src.GetElem({i, i}));
    copied[di] = true;
  }

  for (size_t i = 0; i < copied.size(); ++i) {
    if (!copied[i]) {
      dst.SetElem({i, i}, ElemT(lambda_seed, 0.0));
    }
  }
  return dst;
}

void InitializePairFromSavedState(
    Tensor &T_A,
    Tensor &T_B,
    Tensor &lambda_a,
    Tensor &lambda_b,
    Tensor &lambda_c,
    const fs::path &src_dir,
    const unsigned long long seed,
    const double tensor_noise,
    const double lambda_seed,
    const bool keep_even_only
) {
  const Tensor src_T_A = LoadTensor(src_dir / "T_A.tensor");
  const Tensor src_T_B = LoadTensor(src_dir / "T_B.tensor");
  const Tensor src_lambda_a = LoadTensor(src_dir / "lambda_a.tensor");
  const Tensor src_lambda_b = LoadTensor(src_dir / "lambda_b.tensor");
  const Tensor src_lambda_c = LoadTensor(src_dir / "lambda_c.tensor");

  for (size_t axis = 0; axis < 4; ++axis) {
    if (src_T_A.GetShape().at(axis) > T_A.GetShape().at(axis) ||
        src_T_B.GetShape().at(axis) > T_B.GetShape().at(axis)) {
      throw std::runtime_error("init_from_dir state is larger than the requested target bond dimension.");
    }
  }

  std::mt19937_64 rng(seed);
  T_A = ExpandSiteTensorFromSavedState(src_T_A, T_A, tensor_noise, rng, keep_even_only);
  T_B = ExpandSiteTensorFromSavedState(src_T_B, T_B, tensor_noise, rng, keep_even_only);
  lambda_a = ExpandLambdaFromSavedState(src_lambda_a, lambda_a, lambda_seed, keep_even_only);
  lambda_b = ExpandLambdaFromSavedState(src_lambda_b, lambda_b, lambda_seed, keep_even_only);
  lambda_c = ExpandLambdaFromSavedState(src_lambda_c, lambda_c, lambda_seed, keep_even_only);
}

Config LoadConfig(const fs::path &path) {
  std::ifstream is(path);
  json j;
  is >> j;

  Config c;
  c.output_root = path.parent_path() / j.value("output_root", std::string("runs/simple_update"));
  const fs::path init_from_dir = j.value("init_from_dir", std::string(""));
  if (!init_from_dir.empty()) {
    c.init_from_dir = init_from_dir.is_absolute() ? init_from_dir : (path.parent_path() / init_from_dir);
  }
  c.D = ReadArray<size_t>(j, "D");
  c.mu = ReadArray<double>(j, "mu");
  c.delta = ReadArray<double>(j, "delta");
  c.max_sweeps = j.value("max_sweeps", static_cast<size_t>(40000));
  c.trunc_err = j.value("trunc_err", 1e-12);
  c.convergence_err = j.value("convergence_error", 1e-12);
  c.bond_weight_k = j.value("bond_weight_k", -1.0);
  c.seed = j.value("seed", 9ULL);
  c.initial_state = j.value("initial_state", std::string("fortran_random"));
  c.initial_product_seed = j.value("initial_product_seed", 1.0);
  c.initial_virtual_noise = j.value("initial_virtual_noise", 0.05);
  c.init_from_tensor_noise = j.value("init_from_tensor_noise", 1e-4);
  c.init_from_lambda_seed = j.value("init_from_lambda_seed", 1e-3);
  c.init_from_single_sector = j.value("init_from_single_sector", false);

  const auto &eps = j.at("epsilon_schedule");
  c.stages.push_back({eps.at("initial").get<double>(), -1.0});
  if (eps.contains("updates")) {
    for (const auto &u : eps.at("updates")) {
      c.stages.push_back({u.at("epsilon").get<double>(), u.at("error_below").get<double>()});
    }
  }
  return c;
}

std::string CaseName(size_t D, double mu, double delta, double bond_weight_k = -1.0) {
  std::string name =
      "D=" + std::to_string(D) + "_mu=" + ToString(mu) + "_delta=" + ToString(delta);
  if (std::abs(bond_weight_k + 1.0) > 1e-15) {
    name += "_su_k=" + ToString(bond_weight_k);
  }
  return name;
}

void RunCase(const Config &c, size_t D, double mu, double delta) {
  qlten::SetRandomSeed(c.seed);
  Hamiltonian ham(delta, mu);

  IndexT vin;
  IndexT vout;
  if (!c.init_from_dir.empty() && c.init_from_single_sector) {
    QNSctT even(QNT(0), D);
    vin = IndexT({even}, TenIndexDirType::IN);
    vout = IndexT({even}, TenIndexDirType::OUT);
  } else {
    QNSctT even(QNT(0), D / 2), odd(QNT(1), D / 2);
    vin = IndexT({even, odd}, TenIndexDirType::IN);
    vout = IndexT({even, odd}, TenIndexDirType::OUT);
  }
  fs::path dir = c.output_root / CaseName(D, mu, delta, c.bond_weight_k);

  Tensor T_A({ham.PhysIndexIn(), vin, vin, vin});
  Tensor T_B({ham.PhysIndexIn(), vout, vout, vout});
  Tensor lambda_a = UnitDiagonal(vin, vout, D);
  Tensor lambda_b = UnitDiagonal(vin, vout, D);
  Tensor lambda_c = UnitDiagonal(vin, vout, D);

  size_t stage = 0, sweeps = 0;
  bool has_data = fs::exists(dir / "T_A.tensor") && fs::exists(dir / "T_B.tensor") &&
                  fs::exists(dir / "lambda_a.tensor") && fs::exists(dir / "lambda_b.tensor") &&
                  fs::exists(dir / "lambda_c.tensor");
	  if (has_data) {
    T_A = LoadTensor(dir / "T_A.tensor");
    T_B = LoadTensor(dir / "T_B.tensor");
    lambda_a = LoadTensor(dir / "lambda_a.tensor");
    lambda_b = LoadTensor(dir / "lambda_b.tensor");
    lambda_c = LoadTensor(dir / "lambda_c.tensor");
    std::ifstream is(dir / "result.txt");
    std::string key;
    double epsilon = c.stages[0].epsilon;
    while (is >> key) if (key == "next_epsilon") is >> epsilon; else is.ignore(256, '\n');
    for (size_t i = 0; i < c.stages.size(); ++i) {
      if (std::abs(c.stages[i].epsilon - epsilon) < 1e-15) stage = i;
    }
	    std::cout << "  start from saved state\n";
	  } else {
      if (!c.init_from_dir.empty()) {
        InitializePairFromSavedState(
            T_A, T_B,
            lambda_a, lambda_b, lambda_c,
            c.init_from_dir,
            c.seed,
            c.init_from_tensor_noise,
            c.init_from_lambda_seed,
            c.init_from_single_sector);
        std::cout << "  start from expanded saved state: " << c.init_from_dir << "\n";
      } else if (c.initial_state == "pure_random" || c.initial_state == "random") {
        InitializePureRandomPair(T_A, T_B, c.seed);
        std::cout << "  start from pure random state\n";
      } else if (c.initial_state == "fortran_random") {
        InitializePairLikeFortranEvolution(T_A, T_B, c.seed);
        std::cout << "  start from Fortran-style seeded state\n";
      } else if (c.initial_state == "kitaev_111_staggered") {
        InitializeKitaev111BenchmarkPair(
            T_A, T_B, c.seed, true, c.initial_product_seed, c.initial_virtual_noise);
        std::cout << "  start from Kitaev [111]/[-111] benchmark state\n";
      } else if (c.initial_state == "kitaev_111_uniform") {
        InitializeKitaev111BenchmarkPair(
            T_A, T_B, c.seed, false, c.initial_product_seed, c.initial_virtual_noise);
        std::cout << "  start from Kitaev [111] benchmark state\n";
      } else {
        throw std::runtime_error("Unknown initial_state: " + c.initial_state);
      }
	    T_A.QuasiNormalize();
	    T_B.QuasiNormalize();
	  }

  double err = 1.0;
  for (size_t sweep = 1; sweep <= c.max_sweeps; ++sweep) {
    auto ap = Diag(lambda_a), bp = Diag(lambda_b), cp = Diag(lambda_c);
    double epsilon = c.stages[stage].epsilon;

    SimpleUpdateSweep(
        T_A, T_B,
        ham.EvolutionGate(BondDir::X, epsilon),
        ham.EvolutionGate(BondDir::Y, epsilon),
        ham.EvolutionGate(BondDir::Z, epsilon),
        lambda_a, lambda_b, lambda_c, D, D, c.trunc_err, c.bond_weight_k);

    for (size_t ls=0;ls<D;ls++){
      auto x=std::abs(lambda_a.GetElem({ls, ls})+lambda_b.GetElem({ls, ls})+lambda_c.GetElem({ls, ls}))/3.0;
      lambda_a({ls,ls})=x;lambda_b({ls,ls})=x;lambda_c({ls,ls})=x;
    }

    err = WeightError(Diag(lambda_a), Diag(lambda_b), Diag(lambda_c), ap, bp, cp);
    if (stage + 1 < c.stages.size() && err <= c.stages[stage + 1].trigger) ++stage;
    sweeps = sweep;

    if (sweep == 1 || sweep % 100 == 0 || err <= c.convergence_err) {
      std::cout << "  sweep=" << sweep << "  epsilon=" << epsilon << "  error=" << err << "\n";
      for (size_t ls=0;ls<D;ls++){
        auto x=std::abs(lambda_a.GetElem({ls, ls}));
        std::cout<< x <<std::endl;
      }
      for (size_t ls=0;ls<D;ls++){
        auto x=std::abs(lambda_b.GetElem({ls, ls}));
        std::cout<< x <<std::endl;
      }
      for (size_t ls=0;ls<D;ls++){
        auto x=std::abs(lambda_c.GetElem({ls, ls}));
        std::cout<< x <<std::endl;
      }
    }
    if (err <= c.convergence_err && stage + 1 == c.stages.size()) break;


  }

  fs::create_directories(dir);
  SaveTensor(T_A, dir / "T_A.tensor");
  SaveTensor(T_B, dir / "T_B.tensor");
  SaveTensor(lambda_a, dir / "lambda_a.tensor");
  SaveTensor(lambda_b, dir / "lambda_b.tensor");
  SaveTensor(lambda_c, dir / "lambda_c.tensor");

  std::ofstream os(dir / "result.txt");
  os << std::setprecision(17)
     << "D " << D << "\n"
     << "mu " << mu << "\n"
     << "delta " << delta << "\n"
     << "bond_weight_k " << c.bond_weight_k << "\n"
     << "sweeps_done " << sweeps << "\n"
     << "final_error " << err << "\n"
     << "next_epsilon " << c.stages[stage].epsilon << "\n";
}

}  // namespace honeycomb_ipeps

int main(int argc, char **argv) {
  using namespace honeycomb_ipeps;

  try {
    fs::path config_path;
    for (int i = 1; i < argc; ++i) {
      if (std::string(argv[i]) == "--config" && i + 1 < argc) config_path = argv[++i];
    }
    if (config_path.empty()) throw std::runtime_error("Usage: SimpleUpdate --config <file>");

    Config c = LoadConfig(config_path);
    fs::create_directories(c.output_root);

    for (size_t D : c.D) {
      for (double mu : c.mu) {
        for (double delta : c.delta) {
          std::cout << "\n=== " << CaseName(D, mu, delta, c.bond_weight_k) << " ===\n";
          RunCase(c, D, mu, delta);
        }
      }
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}
