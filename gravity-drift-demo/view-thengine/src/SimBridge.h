#pragma once

#include "gravity_drift_ffi.h"
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

struct Vec3d {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
};

struct GravityWellView {
  uint32_t id = 0;
  Vec3d pos;
  double mass = 0.0;
  double radius = 28.0;
  double influenceRadius = 240.0;
  double ageSecs = 0.0;
};

struct ShipView {
  Vec3d pos;
  Vec3d vel;
  Vec3d heading{1.0, 0.0, 0.0};
  Vec3d cmdThrust;
  Vec3d trueGravity;
  Vec3d measuredAccel;
  double drift = 0.0;
  double maxDrift = 0.0;
  double distToGoal = 0.0;
};

struct PipelineStageView {
  std::string id;
  std::string label;
  std::string state; // "idle", "active", "done", "alert"
  std::string detail;
};

/// Renderer-agnostic 3D-compatible snapshot produced by `gravity_drift_core` (Rust).
struct SimSnapshot {
  double worldWidth = 1200.0;
  double worldHeight = 720.0;
  double simTime = 0.0;
  double timeScale = 1.0;
  bool paused = false;
  bool attractMode = true;
  uint32_t cycleNumber = 1;

  std::string phase = "Nominal";
  std::string phaseLabel = "NOMINAL";
  std::string statusBanner;

  Vec3d start;
  Vec3d goal;
  double driftThreshold = 38.0;
  ShipView ship;
  std::vector<Vec3d> trail;
  std::vector<GravityWellView> wells;

  std::vector<Vec3d> shadowTrajectory;
  double shadowProgress = 0.0;
  std::optional<double> shadowPassRate;
  size_t shadowScenariosPassed = 0;
  size_t shadowScenariosTotal = 0;

  std::string cellId;
  std::string cellRole = "nav_controller";
  uint32_t cellVersion = 1;
  uint32_t initialVersion = 1;
  std::string metaGuardStatus = "ACTIVE";
  std::optional<std::string> generatorSource;
  double lastCAbiUs = 0.0;
  uint32_t hotSwapCount = 0;
  uint32_t hotSwapEventSeq = 0;
  uint32_t wellInjectEventSeq = 0;

  std::vector<PipelineStageView> pipeline;
};

/// RAII bridge to `libgravity_drift_core.so` (C-ABI).
/// Keeps simulation physics & `neural-invoke` completely decoupled from `thengine` rendering.
class SimBridge {
public:
  SimBridge() = default;
  ~SimBridge();

  SimBridge(const SimBridge &) = delete;
  SimBridge &operator=(const SimBridge &) = delete;

  bool initialize(const std::string &runtimeDir, bool attractMode = true);
  void shutdown();

  [[nodiscard]] bool isValid() const noexcept { return m_handle != nullptr; }

  void step(double dt);
  void injectWell(double x, double y, double z, double mass = 4600000.0,
                  double radius = 32.0);
  void injectWellAuto();
  void clearWells();
  void setAttractMode(bool enabled);
  void setPaused(bool paused);
  void reset(bool keepAttract);

  [[nodiscard]] const SimSnapshot &snapshot() const noexcept { return m_snapshot; }

private:
  void refreshSnapshot();

  GdSimHandle *m_handle = nullptr;
  SimSnapshot m_snapshot;
};
