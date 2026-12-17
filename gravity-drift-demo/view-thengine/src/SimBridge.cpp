#include "SimBridge.h"
#include "thengine/DebugLogger.h"
#include "thengine/nlohmann/json.hpp"

using nlohmann::json;

namespace {

Vec3d parseVec3(const json &j) {
  Vec3d v;
  if (j.is_object()) {
    v.x = j.value("x", 0.0);
    v.y = j.value("y", 0.0);
    v.z = j.value("z", 0.0);
  }
  return v;
}

} // namespace

SimBridge::~SimBridge() { shutdown(); }

bool SimBridge::initialize(const std::string &runtimeDir, bool attractMode) {
  shutdown();
  m_handle = gd_sim_create(runtimeDir.c_str(), attractMode ? 1 : 0);
  if (!m_handle) {
    LOG_ERROR() << "SimBridge: gd_sim_create failed for runtimeDir=" << runtimeDir;
    return false;
  }
  refreshSnapshot();
  return true;
}

void SimBridge::shutdown() {
  if (m_handle) {
    gd_sim_destroy(m_handle);
    m_handle = nullptr;
  }
}

void SimBridge::step(double dt) {
  if (!m_handle)
    return;
  gd_sim_step(m_handle, dt);
  refreshSnapshot();
}

void SimBridge::injectWell(double x, double y, double z, double mass,
                           double radius) {
  if (!m_handle)
    return;
  gd_sim_inject_well(m_handle, x, y, z, mass, radius);
  refreshSnapshot();
}

void SimBridge::injectWellAuto() {
  if (!m_handle)
    return;
  gd_sim_inject_well_auto(m_handle);
  refreshSnapshot();
}

void SimBridge::clearWells() {
  if (!m_handle)
    return;
  gd_sim_clear_wells(m_handle);
  refreshSnapshot();
}

void SimBridge::setAttractMode(bool enabled) {
  if (!m_handle)
    return;
  gd_sim_set_attract(m_handle, enabled ? 1 : 0);
  refreshSnapshot();
}

void SimBridge::setPaused(bool paused) {
  if (!m_handle)
    return;
  gd_sim_set_paused(m_handle, paused ? 1 : 0);
  refreshSnapshot();
}

void SimBridge::reset(bool keepAttract) {
  if (!m_handle)
    return;
  gd_sim_reset(m_handle, keepAttract ? 1 : 0);
  refreshSnapshot();
}

void SimBridge::refreshSnapshot() {
  if (!m_handle)
    return;

  char *raw = gd_sim_snapshot_json(m_handle);
  if (!raw)
    return;

  try {
    json j = json::parse(raw);

    SimSnapshot snap;
    snap.worldWidth = j.value("world_width", 1200.0);
    snap.worldHeight = j.value("world_height", 720.0);
    snap.simTime = j.value("sim_time", 0.0);
    snap.timeScale = j.value("time_scale", 1.0);
    snap.paused = j.value("paused", false);
    snap.attractMode = j.value("attract_mode", true);
    snap.cycleNumber = j.value("cycle_number", 1u);

    snap.phase = j.value("phase", std::string("Nominal"));
    snap.phaseLabel = j.value("phase_label", std::string("NOMINAL"));
    snap.statusBanner = j.value("status_banner", std::string());

    if (j.contains("start"))
      snap.start = parseVec3(j["start"]);
    if (j.contains("goal"))
      snap.goal = parseVec3(j["goal"]);
    snap.driftThreshold = j.value("drift_threshold", 38.0);

    if (j.contains("ship") && j["ship"].is_object()) {
      const auto &sj = j["ship"];
      snap.ship.pos = parseVec3(sj["pos"]);
      snap.ship.vel = parseVec3(sj["vel"]);
      snap.ship.heading = parseVec3(sj["heading"]);
      snap.ship.cmdThrust = parseVec3(sj["cmd_thrust"]);
      snap.ship.trueGravity = parseVec3(sj["true_gravity"]);
      snap.ship.measuredAccel = parseVec3(sj["measured_accel"]);
      snap.ship.drift = sj.value("drift", 0.0);
      snap.ship.maxDrift = sj.value("max_drift", 0.0);
      snap.ship.distToGoal = sj.value("dist_to_goal", 0.0);
    }

    if (j.contains("trail") && j["trail"].is_array()) {
      snap.trail.reserve(j["trail"].size());
      for (const auto &pt : j["trail"]) {
        snap.trail.push_back(parseVec3(pt));
      }
    }

    if (j.contains("wells") && j["wells"].is_array()) {
      snap.wells.reserve(j["wells"].size());
      for (const auto &wj : j["wells"]) {
        GravityWellView w;
        w.id = wj.value("id", 0u);
        w.pos = parseVec3(wj["pos"]);
        w.mass = wj.value("mass", 0.0);
        w.radius = wj.value("radius", 28.0);
        w.influenceRadius = wj.value("influence_radius", 240.0);
        w.ageSecs = wj.value("age_secs", 0.0);
        snap.wells.push_back(w);
      }
    }

    if (j.contains("shadow_trajectory") && j["shadow_trajectory"].is_array()) {
      snap.shadowTrajectory.reserve(j["shadow_trajectory"].size());
      for (const auto &pt : j["shadow_trajectory"]) {
        snap.shadowTrajectory.push_back(parseVec3(pt));
      }
    }
    snap.shadowProgress = j.value("shadow_progress", 0.0);
    if (j.contains("shadow_pass_rate") && j["shadow_pass_rate"].is_number()) {
      snap.shadowPassRate = j["shadow_pass_rate"].get<double>();
    }
    snap.shadowScenariosPassed = j.value("shadow_scenarios_passed", size_t{0});
    snap.shadowScenariosTotal = j.value("shadow_scenarios_total", size_t{0});

    snap.cellId = j.value("cell_id", std::string());
    snap.cellRole = j.value("cell_role", std::string("nav_controller"));
    snap.cellVersion = j.value("cell_version", 1u);
    snap.initialVersion = j.value("initial_version", 1u);
    snap.metaGuardStatus = j.value("meta_guard_status", std::string("ACTIVE"));
    if (j.contains("generator_source") && j["generator_source"].is_string()) {
      snap.generatorSource = j["generator_source"].get<std::string>();
    }
    snap.lastCAbiUs = j.value("last_c_abi_us", 0.0);
    snap.hotSwapCount = j.value("hot_swap_count", 0u);
    snap.hotSwapEventSeq = j.value("hot_swap_event_seq", 0u);
    snap.wellInjectEventSeq = j.value("well_inject_event_seq", 0u);

    if (j.contains("pipeline") && j["pipeline"].is_array()) {
      for (const auto &pj : j["pipeline"]) {
        PipelineStageView ps;
        ps.id = pj.value("id", std::string());
        ps.label = pj.value("label", std::string());
        ps.state = pj.value("state", std::string("idle"));
        ps.detail = pj.value("detail", std::string());
        snap.pipeline.push_back(std::move(ps));
      }
    }

    m_snapshot = std::move(snap);
  } catch (const std::exception &ex) {
    LOG_ERROR() << "SimBridge: failed to parse snapshot JSON: " << ex.what();
  }

  gd_sim_free_string(raw);
}
