#include "layers/Gravity2DLayer.h"
#include "GravityDriftGame.h"
#include "SimBridge.h"
#include "thengine/Input.h"
#include "thengine/graphics/PostProcessBloom.h"
#include "thengine/graphics/VectorBatch.h"
#include <algorithm>
#include <cmath>

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kPlayfieldTopMargin = 86.0f;
constexpr float kPlayfieldBottomMargin = 104.0f;

thengine::Vector2 toVec2(const Vec3d &v) {
  return thengine::Vector2(static_cast<float>(v.x), static_cast<float>(v.y));
}

} // namespace

Gravity2DLayer::Gravity2DLayer(GravityDriftGame *game) : m_game(game) {}

void Gravity2DLayer::onAttach() {
  m_camera.setPosition(thengine::Vector2(600.0f, 360.0f));
  m_camera.setZoom(1.0f);
  m_camera.setMaxShake(16.0f);
  m_camera.setTraumaDecay(2.2f);

  m_warpGrid.rebuild(thengine::Vector2(-60.0f, -40.0f),
                     thengine::Vector2(1320.0f, 800.0f), 48, 28);
  m_warpGrid.springK = 0.14f;
  m_warpGrid.damping = 0.82f;
  m_warpGrid.neighborK = 0.16f;
  m_warpGrid.wellRMin = 24.0f;
  m_warpGrid.setGridAlpha(0.75f);
}

float Gravity2DLayer::nextRand01() noexcept {
  m_rng = m_rng * 1664525u + 1013904223u;
  return static_cast<float>((m_rng >> 8) & 0x00FFFFFFu) / 16777215.0f;
}

void Gravity2DLayer::handlePlayfieldClick() {
  if (!m_game ||
      !thengine::Input::isMouseButtonJustPressed(thengine::MouseButton::Left)) {
    return;
  }

  float mx = 0.0f;
  float my = 0.0f;
  thengine::Input::getMousePosition(&mx, &my);

  // Ignore clicks inside the top/bottom HUD strips.
  if (my < kPlayfieldTopMargin ||
      my > static_cast<float>(GD_WINDOW_HEIGHT) - kPlayfieldBottomMargin) {
    return;
  }

  thengine::Vector2 world = m_camera.screenToWorld(
      mx, my, static_cast<float>(GD_WINDOW_WIDTH),
      static_cast<float>(GD_WINDOW_HEIGHT));

  auto &sim = m_game->getSimBridge();
  sim.setAttractMode(false);
  sim.injectWell(static_cast<double>(world.x), static_cast<double>(world.y),
                 0.0, 4600000.0, 32.0);
}

void Gravity2DLayer::spawnExhaust(const SimSnapshot &snap, float dt) {
  if (snap.paused || snap.phase == "GoalReached")
    return;

  m_exhaustAccum += dt * static_cast<float>(snap.timeScale);
  while (m_exhaustAccum >= 0.018f) {
    m_exhaustAccum -= 0.018f;
    thengine::Vector2 pos = toVec2(snap.ship.pos);
    thengine::Vector2 head = toVec2(snap.ship.heading);
    thengine::Vector2 tail(pos.x - head.x * 16.0f, pos.y - head.y * 16.0f);

    float spread = (nextRand01() - 0.5f) * 0.55f;
    float baseAngle = std::atan2(-head.y, -head.x) + spread;
    float speed = 55.0f + nextRand01() * 75.0f;

    SparkParticle p;
    p.pos = tail;
    p.vel = thengine::Vector2(std::cos(baseAngle) * speed,
                              std::sin(baseAngle) * speed);
    p.life = 0.0f;
    p.maxLife = 0.24f + nextRand01() * 0.20f;
    p.size = 2.6f + nextRand01() * 2.2f;

    if (snap.cellVersion >= 2) {
      p.color = thengine::Color(60, 255, 190, 220);
    } else if (snap.phase == "DriftAlert" || snap.phase == "Quarantined") {
      p.color = thengine::Color(255, 130, 50, 220);
    } else {
      p.color = thengine::Color(70, 210, 255, 220);
    }

    if (m_particles.size() < 260) {
      m_particles.push_back(p);
    }
  }
}

void Gravity2DLayer::spawnHotSwapBurst(const thengine::Vector2 &pos) {
  for (int i = 0; i < 42; ++i) {
    float ang = (static_cast<float>(i) / 42.0f) * 2.0f * kPi +
                (nextRand01() - 0.5f) * 0.12f;
    float speed = 90.0f + nextRand01() * 190.0f;
    SparkParticle p;
    p.pos = pos;
    p.vel = thengine::Vector2(std::cos(ang) * speed, std::sin(ang) * speed);
    p.life = 0.0f;
    p.maxLife = 0.45f + nextRand01() * 0.35f;
    p.size = 3.5f + nextRand01() * 2.5f;
    p.color = (i % 2 == 0) ? thengine::Color(60, 255, 180, 255)
                           : thengine::Color(110, 240, 255, 255);
    m_particles.push_back(p);
  }
}

void Gravity2DLayer::updateParticles(float dt) {
  for (auto &p : m_particles) {
    p.life += dt;
    p.pos.x += p.vel.x * dt;
    p.pos.y += p.vel.y * dt;
    p.vel.x *= 0.96f;
    p.vel.y *= 0.96f;
  }
  m_particles.erase(
      std::remove_if(m_particles.begin(), m_particles.end(),
                     [](const SparkParticle &p) { return p.life >= p.maxLife; }),
      m_particles.end());
}

void Gravity2DLayer::update(float deltaTime) {
  if (!m_game)
    return;

  m_visualTime += deltaTime;
  const auto &snap = m_game->getSimBridge().snapshot();

  // Reset WarpGrid cleanly on new demo cycle.
  if (snap.cycleNumber != m_lastCycleNumber) {
    m_lastCycleNumber = snap.cycleNumber;
    m_warpGrid.resetToRestPosition();
    m_particles.clear();
  }

  // Trigger dramatic WarpGrid implosion + camera trauma when a Gravity Well spawns.
  if (snap.wellInjectEventSeq != m_lastWellInjectSeq) {
    m_lastWellInjectSeq = snap.wellInjectEventSeq;
    if (!snap.wells.empty()) {
      const auto &w = snap.wells.back();
      m_warpGrid.applyImplosion(toVec2(w.pos), 62.0f,
                                static_cast<float>(w.influenceRadius));
      m_camera.addTrauma(0.32f);
    }
  }

  // Trigger WarpGrid shockwave + particle burst when v1 -> v2 Hot-Swap completes!
  if (snap.hotSwapEventSeq != m_lastHotSwapSeq) {
    m_lastHotSwapSeq = snap.hotSwapEventSeq;
    thengine::Vector2 shipPos = toVec2(snap.ship.pos);
    m_warpGrid.applyExplosion(shipPos, 54.0f, 260.0f);
    m_camera.addTrauma(0.42f);
    spawnHotSwapBurst(shipPos);
  }

  // Update spring-lattice WarpGrid, then settle continuous celestial dents for active wells.
  m_warpGrid.update(deltaTime);
  for (const auto &w : snap.wells) {
    float ramp = static_cast<float>(std::clamp(w.ageSecs / 0.35, 0.0, 1.0));
    m_warpGrid.settleWellNear(toVec2(w.pos), 34.0f * ramp,
                              static_cast<float>(w.influenceRadius) * 0.92f);
  }

  m_camera.updateTrauma(deltaTime);
  spawnExhaust(snap, deltaTime);
  updateParticles(deltaTime);
}

void Gravity2DLayer::drawCorridorAndGoal(const SimSnapshot &snap) {
  auto &vb = *m_game->m_vectorBatch;
  thengine::Vector2 start = toVec2(snap.start);
  thengine::Vector2 goal = toVec2(snap.goal);

  // Ideal straight-line corridor (dashed) + subtle drift threshold envelope.
  const int segments = 34;
  for (int i = 0; i < segments; i += 2) {
    float t0 = static_cast<float>(i) / static_cast<float>(segments);
    float t1 = static_cast<float>(std::min(i + 1, segments)) /
               static_cast<float>(segments);
    thengine::Vector2 a(start.x + (goal.x - start.x) * t0,
                        start.y + (goal.y - start.y) * t0);
    thengine::Vector2 b(start.x + (goal.x - start.x) * t1,
                        start.y + (goal.y - start.y) * t1);
    vb.drawLine(a, b, 1.5f, thengine::Color(90, 160, 210, 110));
  }

  // Drift threshold corridor rails (shows the exact self-heal trigger boundary!).
  float thr = static_cast<float>(snap.driftThreshold);
  thengine::Color railCol =
      (snap.ship.drift >= snap.driftThreshold * 0.65 && snap.cellVersion == 1)
          ? thengine::Color(255, 95, 70, 85)
          : thengine::Color(70, 110, 150, 42);
  vb.drawLine(thengine::Vector2(start.x, start.y - thr),
              thengine::Vector2(goal.x, goal.y - thr), 1.0f, railCol);
  vb.drawLine(thengine::Vector2(start.x, start.y + thr),
              thengine::Vector2(goal.x, goal.y + thr), 1.0f, railCol);

  // Start beacon
  vb.drawCircle(start, 10.0f, 1.5f, thengine::Color(80, 180, 255, 160), 16);

  // Goal portal (rotating neon arcs + core ring)
  float pulse = 1.0f + 0.08f * std::sin(m_visualTime * 3.2f);
  thengine::Color goalCol = (snap.phase == "GoalReached")
                                ? thengine::Color(80, 255, 160, 255)
                                : thengine::Color(70, 240, 220, 230);
  vb.drawCircle(goal, 26.0f * pulse, 2.2f, goalCol, 32);
  vb.drawArc(goal, 34.0f, m_visualTime * 1.4f, m_visualTime * 1.4f + 1.8f,
             2.0f, thengine::Color(120, 255, 240, 180), 16);
  vb.drawArc(goal, 34.0f, m_visualTime * 1.4f + kPi,
             m_visualTime * 1.4f + kPi + 1.8f, 2.0f,
             thengine::Color(120, 255, 240, 180), 16);
  vb.drawVectorText("GOAL", thengine::Vector2(goal.x - 18.0f, goal.y - 48.0f),
                    6.0f, thengine::Color(110, 245, 230, 190), 1.3f, false);
}

void Gravity2DLayer::drawGravityWells(const SimSnapshot &snap) {
  auto &vb = *m_game->m_vectorBatch;
  for (const auto &w : snap.wells) {
    thengine::Vector2 center = toVec2(w.pos);
    float r = static_cast<float>(w.radius);
    float inf = static_cast<float>(w.influenceRadius);
    float pulse = 1.0f + 0.07f * std::sin(m_visualTime * 4.5f + w.id);

    // Outer influence rings
    vb.drawCircle(center, inf * 0.85f, 1.0f,
                  thengine::Color(180, 70, 255, 45), 40);
    vb.drawCircle(center, inf * 0.52f, 1.3f,
                  thengine::Color(220, 90, 255, 85), 36);

    // Animated inward-pulling gravity wave ring
    float wavePhase = std::fmod(m_visualTime * 0.75f + w.id * 0.37f, 1.0f);
    float waveR = r + (1.0f - wavePhase) * (inf * 0.75f - r);
    uint8_t waveA = static_cast<uint8_t>(110.0f * std::sin(wavePhase * kPi));
    vb.drawCircle(center, waveR, 1.6f, thengine::Color(255, 110, 220, waveA),
                  36);

    // Planet / singularity core
    vb.fillCircle(center, r * pulse, thengine::Color(48, 12, 72, 210), 28);
    vb.drawCircle(center, r * pulse, 2.8f,
                  thengine::Color(255, 95, 210, 255), 28);
    vb.drawCircle(center, r * 0.52f, 1.6f,
                  thengine::Color(255, 200, 255, 210), 20);

    vb.drawVectorText("GRAVITY WELL",
                      thengine::Vector2(center.x - 42.0f, center.y + r + 14.0f),
                      5.5f, thengine::Color(255, 130, 230, 210), 1.3f, false);
  }
}

void Gravity2DLayer::drawShadowGhost(const SimSnapshot &snap) {
  if (snap.shadowTrajectory.size() < 2)
    return;

  auto &vb = *m_game->m_vectorBatch;
  bool isActiveShadow = (snap.phase == "ShadowTesting");
  float baseAlpha = isActiveShadow ? 1.0f : 0.32f;

  // Draw glowing dashed ghost flight path computed by v2 shadow rollout.
  size_t count = snap.shadowTrajectory.size();
  size_t visibleCount =
      isActiveShadow
          ? std::max<size_t>(
                2, static_cast<size_t>(snap.shadowProgress *
                                       static_cast<double>(count)))
          : count;
  visibleCount = std::min(visibleCount, count);

  for (size_t i = 0; i + 1 < visibleCount; ++i) {
    if (i % 2 == 1 && !isActiveShadow)
      continue;
    thengine::Vector2 a = toVec2(snap.shadowTrajectory[i]);
    thengine::Vector2 b = toVec2(snap.shadowTrajectory[i + 1]);
    uint8_t alpha = static_cast<uint8_t>(220.0f * baseAlpha);
    vb.drawLine(a, b, isActiveShadow ? 2.8f : 1.5f,
                thengine::Color(70, 255, 210, alpha));
  }

  // Draw pulsing ghost spacecraft advancing along the shadow trajectory.
  if (isActiveShadow && visibleCount >= 2) {
    thengine::Vector2 gPos = toVec2(snap.shadowTrajectory[visibleCount - 1]);
    thengine::Vector2 gPrev = toVec2(snap.shadowTrajectory[visibleCount - 2]);
    float ang = std::atan2(gPos.y - gPrev.y, gPos.x - gPrev.x);
    drawShipPoly(gPos, ang, 14.0f, thengine::Color(110, 255, 230, 235),
                 thengine::Color(40, 220, 190, 70), 2.0f);
    vb.drawVectorText("SHADOW v2",
                      thengine::Vector2(gPos.x - 32.0f, gPos.y - 24.0f), 5.5f,
                      thengine::Color(100, 255, 220, 240), 1.3f, true);
  }
}

void Gravity2DLayer::drawForceArrow(thengine::Vector2 origin,
                                    thengine::Vector2 vec, float scale,
                                    float thickness, thengine::Color color) {
  float mag = std::hypot(vec.x, vec.y);
  if (mag < 4.0f)
    return;
  float len = std::min(mag * scale, 88.0f);
  float nx = vec.x / mag;
  float ny = vec.y / mag;
  thengine::Vector2 tip(origin.x + nx * len, origin.y + ny * len);

  auto &vb = *m_game->m_vectorBatch;
  vb.drawLine(origin, tip, thickness, color);

  // Arrowhead
  float headLen = 8.0f;
  thengine::Vector2 left(tip.x - nx * headLen - ny * (headLen * 0.55f),
                         tip.y - ny * headLen + nx * (headLen * 0.55f));
  thengine::Vector2 right(tip.x - nx * headLen + ny * (headLen * 0.55f),
                          tip.y - ny * headLen - nx * (headLen * 0.55f));
  vb.drawLine(tip, left, thickness, color);
  vb.drawLine(tip, right, thickness, color);
}

void Gravity2DLayer::drawShipPoly(thengine::Vector2 pos, float angle,
                                  float size, thengine::Color stroke,
                                  thengine::Color fill, float thickness) {
  float c = std::cos(angle);
  float s = std::sin(angle);
  auto xform = [&](float lx, float ly) {
    return thengine::Vector2(pos.x + lx * c - ly * s, pos.y + lx * s + ly * c);
  };

  std::vector<thengine::Vector2> hull = {
      xform(size * 1.35f, 0.0f),
      xform(-size * 0.85f, -size * 0.78f),
      xform(-size * 0.45f, 0.0f),
      xform(-size * 0.85f, size * 0.78f),
  };

  auto &vb = *m_game->m_vectorBatch;
  vb.fillPolygon(hull, fill);
  vb.drawPolyline(hull, thickness, stroke, true);
}

void Gravity2DLayer::drawTrailAndShip(const SimSnapshot &snap) {
  auto &vb = *m_game->m_vectorBatch;

  // Actual ship trajectory trail
  if (snap.trail.size() >= 2) {
    thengine::Color trailBase =
        (snap.cellVersion >= 2)
            ? thengine::Color(70, 255, 165, 220)
            : ((snap.phase == "DriftAlert" || snap.phase == "Quarantined" ||
                snap.phase == "Synthesizing")
                   ? thengine::Color(255, 115, 70, 220)
                   : thengine::Color(80, 210, 255, 210));

    for (size_t i = 0; i + 1 < snap.trail.size(); ++i) {
      float frac =
          static_cast<float>(i + 1) / static_cast<float>(snap.trail.size());
      thengine::Color segCol(trailBase.r, trailBase.g, trailBase.b,
                             static_cast<uint8_t>(45.0f + 185.0f * frac));
      vb.drawLine(toVec2(snap.trail[i]), toVec2(snap.trail[i + 1]),
                  1.5f + 1.5f * frac, segCol);
    }
  }

  // Particles
  for (const auto &p : m_particles) {
    float t = 1.0f - std::clamp(p.life / p.maxLife, 0.0f, 1.0f);
    thengine::Color c(p.color.r, p.color.g, p.color.b,
                      static_cast<uint8_t>(static_cast<float>(p.color.a) * t));
    vb.drawParticle(p.pos, p.size * (0.5f + 0.5f * t), c);
  }

  // Spacecraft + force vectors
  thengine::Vector2 shipPos = toVec2(snap.ship.pos);
  float angle = std::atan2(static_cast<float>(snap.ship.heading.y),
                           static_cast<float>(snap.ship.heading.x));

  // Draw measured unexpected gravity vector (amber/red) & commanded thrust (cyan/emerald)
  drawForceArrow(shipPos, toVec2(snap.ship.measuredAccel), 0.30f, 2.0f,
                 thengine::Color(255, 90, 90, 210));
  drawForceArrow(shipPos, toVec2(snap.ship.cmdThrust), 0.24f, 2.2f,
                 (snap.cellVersion >= 2)
                     ? thengine::Color(70, 255, 170, 230)
                     : thengine::Color(80, 215, 255, 210));

  thengine::Color shipStroke =
      (snap.cellVersion >= 2)
          ? thengine::Color(90, 255, 185, 255)
          : ((snap.phase == "Quarantined" || snap.phase == "Synthesizing")
                 ? thengine::Color(255, 110, 75, 255)
                 : thengine::Color(110, 230, 255, 255));
  thengine::Color shipFill(shipStroke.r / 4, shipStroke.g / 4, shipStroke.b / 4,
                           150);
  drawShipPoly(shipPos, angle, 15.0f, shipStroke, shipFill, 2.6f);

  // Version tag right above spacecraft
  std::string tag = "v" + std::to_string(snap.cellVersion);
  vb.drawVectorText(tag, thengine::Vector2(shipPos.x - 10.0f, shipPos.y - 26.0f),
                    6.0f, shipStroke, 1.3f, true);
}

void Gravity2DLayer::render() {
  if (!m_game || !m_game->m_vectorBatch)
    return;

  const auto &snap = m_game->getSimBridge().snapshot();
  auto *bloom = m_game->m_bloom.get();

  if (bloom && bloom->wantsSceneCapture()) {
    bloom->begin();
  }

  m_game->m_vectorBatch->begin(m_camera);

  // 1. Reactive spacetime WarpGrid
  m_warpGrid.draw(*m_game->m_vectorBatch, thengine::Color(42, 68, 108, 255),
                  1.0f, m_camera.getZoom());

  // 2. Ideal straight corridor & Goal portal
  drawCorridorAndGoal(snap);

  // 3. Gravity wells
  drawGravityWells(snap);

  // 4. Shadow test ghost trajectory
  drawShadowGhost(snap);

  // 5. Ship trail, particles, spacecraft & force vectors
  drawTrailAndShip(snap);

  m_game->m_vectorBatch->end();

  if (bloom && bloom->wantsSceneCapture()) {
    bloom->end();
  }
}
