#ifndef HONEYCOMB_IPEPS_ENVIRONMENT_H
#define HONEYCOMB_IPEPS_ENVIRONMENT_H

#include "trg_core.h"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace honeycomb_ipeps {

struct EnvironmentIOOptions {
  std::filesystem::path root_dir;
  std::string steps_dirname = "steps";
  std::string checkpoint_dirname = "checkpoint";
};

struct EnvironmentOptions {
  size_t total_steps = 0;
  size_t Dmin = 1;
  size_t Dmax = 1;
  double trunc_err = 1e-12;
  RealT normalization_eps = static_cast<RealT>(1e-30);
  RealT bond_weight_k = static_cast<RealT>(-1.0);
  EnvironmentIOOptions io;
};

struct EnvironmentState {
  size_t completed_steps = 0;
  Tensor A;
  Tensor B;
  Tensor lambda_a;
  Tensor lambda_b;
  Tensor lambda_c;
};

struct EnvironmentStepArtifacts {
  size_t step = 0;
  RealT scale = static_cast<RealT>(1.0);
  Tensor lambda_a;
  Tensor lambda_b;
  Tensor lambda_c;
  Tensor deform_a_left;
  Tensor deform_a_right;
  Tensor deform_b_left;
  Tensor deform_b_right;
  Tensor deform_c_left;
  Tensor deform_c_right;
};

struct EnvironmentStepOutput {
  EnvironmentStepArtifacts artifacts;
  EnvironmentState next_state;
};

inline std::string PathToString(const std::filesystem::path &path) {
  return path.string();
}

inline void EnsureEnvironmentStorageConfigured(const EnvironmentIOOptions &io) {
  if (io.root_dir.empty()) {
    throw std::runtime_error(
        "EnvironmentIOOptions.root_dir is empty. "
        "Please provide a directory for environment checkpoints.");
  }
}

inline void EnsureDirectoryExists(const std::filesystem::path &dir) {
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec) {
    throw std::runtime_error(
        "Failed to create directory: " + PathToString(dir) + " (" + ec.message() + ")");
  }
}

inline std::filesystem::path EnvironmentStepsDir(const EnvironmentIOOptions &io) {
  return io.root_dir / io.steps_dirname;
}

inline std::filesystem::path EnvironmentCheckpointDir(const EnvironmentIOOptions &io) {
  return io.root_dir / io.checkpoint_dirname;
}

inline std::filesystem::path EnvironmentStepDir(
    const EnvironmentIOOptions &io,
    const size_t step
) {
  std::ostringstream oss;
  oss << "step_" << std::setw(6) << std::setfill('0') << step;
  return EnvironmentStepsDir(io) / oss.str();
}

inline void WriteTensorToFile(
    const Tensor &tensor,
    const std::filesystem::path &path
) {
  EnsureDirectoryExists(path.parent_path());
  std::ofstream os(path, std::ios::binary);
  if (!os) {
    throw std::runtime_error("Failed to open file for writing: " + PathToString(path));
  }
  tensor.StreamWrite(os);
  if (!os) {
    throw std::runtime_error("Failed to write tensor file: " + PathToString(path));
  }
}

inline Tensor ReadTensorFromFile(const std::filesystem::path &path) {
  std::ifstream is(path, std::ios::binary);
  if (!is) {
    throw std::runtime_error("Failed to open tensor file for reading: " + PathToString(path));
  }
  Tensor tensor;
  tensor.StreamRead(is);
  if (!is) {
    throw std::runtime_error("Failed to read tensor file: " + PathToString(path));
  }
  return tensor;
}

inline void WriteRealToFile(
    const RealT value,
    const std::filesystem::path &path
) {
  EnsureDirectoryExists(path.parent_path());
  std::ofstream os(path);
  if (!os) {
    throw std::runtime_error("Failed to open file for writing: " + PathToString(path));
  }
  os << std::setprecision(17) << value << "\n";
  if (!os) {
    throw std::runtime_error("Failed to write scalar file: " + PathToString(path));
  }
}

inline RealT ReadRealFromFile(const std::filesystem::path &path) {
  std::ifstream is(path);
  if (!is) {
    throw std::runtime_error("Failed to open file for reading: " + PathToString(path));
  }
  RealT value = 0;
  is >> value;
  if (!is) {
    throw std::runtime_error("Failed to read scalar file: " + PathToString(path));
  }
  return value;
}

inline void WriteCompletedStepsToFile(
    const size_t completed_steps,
    const std::filesystem::path &path
) {
  EnsureDirectoryExists(path.parent_path());
  std::ofstream os(path);
  if (!os) {
    throw std::runtime_error("Failed to open file for writing: " + PathToString(path));
  }
  os << "completed_steps " << completed_steps << "\n";
  if (!os) {
    throw std::runtime_error("Failed to write checkpoint metadata: " + PathToString(path));
  }
}

inline size_t ReadCompletedStepsFromFile(const std::filesystem::path &path) {
  std::ifstream is(path);
  if (!is) {
    throw std::runtime_error("Failed to open checkpoint metadata: " + PathToString(path));
  }
  std::string key;
  size_t completed_steps = 0;
  is >> key >> completed_steps;
  if (!is || key != "completed_steps") {
    throw std::runtime_error("Invalid checkpoint metadata: " + PathToString(path));
  }
  return completed_steps;
}

inline EnvironmentState MakeEnvironmentState(
    const DoubleLayerInitialization &init
) {
  EnvironmentState state;
  state.completed_steps = 0;
  state.A = init.A;
  state.B = init.B;
  state.lambda_a = init.lambda_a;
  state.lambda_b = init.lambda_b;
  state.lambda_c = init.lambda_c;
  return state;
}

inline bool HasEnvironmentCheckpoint(const EnvironmentIOOptions &io) {
  if (io.root_dir.empty()) {
    return false;
  }
  const auto checkpoint_dir = EnvironmentCheckpointDir(io);
  return std::filesystem::exists(checkpoint_dir / "state.txt") &&
         std::filesystem::exists(checkpoint_dir / "A.tensor") &&
         std::filesystem::exists(checkpoint_dir / "B.tensor") &&
         std::filesystem::exists(checkpoint_dir / "lambda_a.tensor") &&
         std::filesystem::exists(checkpoint_dir / "lambda_b.tensor") &&
         std::filesystem::exists(checkpoint_dir / "lambda_c.tensor");
}

inline void SaveEnvironmentCheckpoint(
    const EnvironmentIOOptions &io,
    const EnvironmentState &state
) {
  EnsureEnvironmentStorageConfigured(io);
  const auto checkpoint_dir = EnvironmentCheckpointDir(io);
  EnsureDirectoryExists(checkpoint_dir);
  WriteTensorToFile(state.A, checkpoint_dir / "A.tensor");
  WriteTensorToFile(state.B, checkpoint_dir / "B.tensor");
  WriteTensorToFile(state.lambda_a, checkpoint_dir / "lambda_a.tensor");
  WriteTensorToFile(state.lambda_b, checkpoint_dir / "lambda_b.tensor");
  WriteTensorToFile(state.lambda_c, checkpoint_dir / "lambda_c.tensor");
  WriteCompletedStepsToFile(state.completed_steps, checkpoint_dir / "state.txt");
}

inline EnvironmentState LoadEnvironmentCheckpoint(const EnvironmentIOOptions &io) {
  EnsureEnvironmentStorageConfigured(io);
  if (!HasEnvironmentCheckpoint(io)) {
    throw std::runtime_error(
        "Environment checkpoint does not exist under " + PathToString(io.root_dir));
  }
  const auto checkpoint_dir = EnvironmentCheckpointDir(io);
  EnvironmentState state;
  state.completed_steps = ReadCompletedStepsFromFile(checkpoint_dir / "state.txt");
  state.A = ReadTensorFromFile(checkpoint_dir / "A.tensor");
  state.B = ReadTensorFromFile(checkpoint_dir / "B.tensor");
  state.lambda_a = ReadTensorFromFile(checkpoint_dir / "lambda_a.tensor");
  state.lambda_b = ReadTensorFromFile(checkpoint_dir / "lambda_b.tensor");
  state.lambda_c = ReadTensorFromFile(checkpoint_dir / "lambda_c.tensor");
  return state;
}

inline EnvironmentState LoadOrInitializeEnvironmentState(
    const DoubleLayerInitialization &init,
    const EnvironmentIOOptions &io
) {
  EnsureEnvironmentStorageConfigured(io);
  if (HasEnvironmentCheckpoint(io)) {
    return LoadEnvironmentCheckpoint(io);
  }
  auto state = MakeEnvironmentState(init);
  SaveEnvironmentCheckpoint(io, state);
  return state;
}

inline void SaveEnvironmentStepArtifacts(
    const EnvironmentIOOptions &io,
    const EnvironmentStepArtifacts &artifacts
) {
  EnsureEnvironmentStorageConfigured(io);
  const auto step_dir = EnvironmentStepDir(io, artifacts.step);
  EnsureDirectoryExists(step_dir);
  WriteRealToFile(artifacts.scale, step_dir / "scale.txt");
  WriteTensorToFile(artifacts.lambda_a, step_dir / "lambda_a.tensor");
  WriteTensorToFile(artifacts.lambda_b, step_dir / "lambda_b.tensor");
  WriteTensorToFile(artifacts.lambda_c, step_dir / "lambda_c.tensor");
  WriteTensorToFile(artifacts.deform_a_left, step_dir / "deform_a_left.tensor");
  WriteTensorToFile(artifacts.deform_a_right, step_dir / "deform_a_right.tensor");
  WriteTensorToFile(artifacts.deform_b_left, step_dir / "deform_b_left.tensor");
  WriteTensorToFile(artifacts.deform_b_right, step_dir / "deform_b_right.tensor");
  WriteTensorToFile(artifacts.deform_c_left, step_dir / "deform_c_left.tensor");
  WriteTensorToFile(artifacts.deform_c_right, step_dir / "deform_c_right.tensor");
}

inline EnvironmentStepArtifacts LoadEnvironmentStepArtifacts(
    const EnvironmentIOOptions &io,
    const size_t step
) {
  EnsureEnvironmentStorageConfigured(io);
  const auto step_dir = EnvironmentStepDir(io, step);
  EnvironmentStepArtifacts artifacts;
  artifacts.step = step;
  artifacts.scale = ReadRealFromFile(step_dir / "scale.txt");
  artifacts.lambda_a = ReadTensorFromFile(step_dir / "lambda_a.tensor");
  artifacts.lambda_b = ReadTensorFromFile(step_dir / "lambda_b.tensor");
  artifacts.lambda_c = ReadTensorFromFile(step_dir / "lambda_c.tensor");
  artifacts.deform_a_left = ReadTensorFromFile(step_dir / "deform_a_left.tensor");
  artifacts.deform_a_right = ReadTensorFromFile(step_dir / "deform_a_right.tensor");
  artifacts.deform_b_left = ReadTensorFromFile(step_dir / "deform_b_left.tensor");
  artifacts.deform_b_right = ReadTensorFromFile(step_dir / "deform_b_right.tensor");
  artifacts.deform_c_left = ReadTensorFromFile(step_dir / "deform_c_left.tensor");
  artifacts.deform_c_right = ReadTensorFromFile(step_dir / "deform_c_right.tensor");
  return artifacts;
}

inline EnvironmentStepOutput EnvironmentRGStep(
    const EnvironmentState &state,
    const size_t Dmin,
    const size_t Dmax,
    const double trunc_err,
    const RealT normalization_eps = static_cast<RealT>(1e-30),
    const RealT bond_weight_k = static_cast<RealT>(-1.0)
) {
  Tensor A_work = state.A;
  Tensor B_work = state.B;
  const RealT scale = ComputeDeformAScale(
      A_work, B_work,
      state.lambda_b, state.lambda_c,
      normalization_eps, bond_weight_k);
  DivideTensorPairByScale(A_work, B_work, scale);

  auto deform_a = DeformA(
      A_work, B_work,
      state.lambda_a, state.lambda_b, state.lambda_c,
      Dmin, Dmax, trunc_err, bond_weight_k);
  auto deform_b = DeformB(
      A_work, B_work,
      state.lambda_a, state.lambda_b, state.lambda_c,
      Dmin, Dmax, trunc_err, bond_weight_k);
  auto deform_c = DeformC(
      A_work, B_work,
      state.lambda_a, state.lambda_b, state.lambda_c,
      Dmin, Dmax, trunc_err, bond_weight_k);

  auto coarse = CoarseGrain(deform_a, deform_b, deform_c);

  EnvironmentStepOutput output;
  output.artifacts.step = state.completed_steps + 1;
  output.artifacts.scale = scale;
  output.artifacts.lambda_a = coarse.lambda_a;
  output.artifacts.lambda_b = coarse.lambda_b;
  output.artifacts.lambda_c = coarse.lambda_c;
  output.artifacts.deform_a_left = std::move(deform_a.left);
  output.artifacts.deform_a_right = std::move(deform_a.right);
  output.artifacts.deform_b_left = std::move(deform_b.left);
  output.artifacts.deform_b_right = std::move(deform_b.right);
  output.artifacts.deform_c_left = std::move(deform_c.left);
  output.artifacts.deform_c_right = std::move(deform_c.right);

  output.next_state.completed_steps = state.completed_steps + 1;
  output.next_state.A = std::move(coarse.A);
  output.next_state.B = std::move(coarse.B);
  output.next_state.lambda_a = coarse.lambda_a;
  output.next_state.lambda_b = coarse.lambda_b;
  output.next_state.lambda_c = coarse.lambda_c;
  return output;
}

inline EnvironmentState RunEnvironmentRG(
    const DoubleLayerInitialization &init,
    const EnvironmentOptions &options
) {
  EnsureEnvironmentStorageConfigured(options.io);
  if (options.Dmin > options.Dmax) {
    throw std::runtime_error("EnvironmentOptions requires Dmin <= Dmax.");
  }

  auto state = LoadOrInitializeEnvironmentState(init, options.io);
  if (state.completed_steps >= options.total_steps) {
    return state;
  }

  for (size_t step = state.completed_steps + 1; step <= options.total_steps; ++step) {
    (void)step;
    auto output = EnvironmentRGStep(
        state,
        options.Dmin,
        options.Dmax,
        options.trunc_err,
        options.normalization_eps,
        options.bond_weight_k);
    SaveEnvironmentStepArtifacts(options.io, output.artifacts);
    SaveEnvironmentCheckpoint(options.io, output.next_state);
    state = std::move(output.next_state);
  }

  return state;
}

}  // namespace honeycomb_ipeps

#endif  // HONEYCOMB_IPEPS_ENVIRONMENT_H
