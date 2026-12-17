#pragma once

#include "thengine/core/GameStateLayer.h"
#include "thengine/physics/WarpGrid.h"
#include "thengine/primitives/Color.h"
#include "thengine/primitives/Vector2.h"
#include "thengine/view/Camera2D.h"
#include <cstdint>
#include <vector>

class GravityDriftGame;
struct SimSnapshot;

struct SparkParticle {
  thengine::Vector2 pos;
  thengine::Vector2 vel;
  thengine::Color color;
  float life = 0.0f;
  float maxLife = 0.5f;
  float size = 3.0f;
};

/// 2D Neon Vector View of the 3D-compatible simulation (`z = 0` plane projection).
/// Renders `WarpGrid`, `PostProcessBloom`, gravity wells, ideal corridor, ship trail,
/// Shadow Test ghost trajectory, spacecraft, and force vectors.
class Gravity2DLayer : public thengine::GameStateLayer {
public:
  explicit Gravity2DLayer(GravityDriftGame *game);
  ~Gravity2DLayer() override = default;

  void onAttach() override;
  void update(float deltaTime) override;
  void render() override;

  /// Converts a left-click inside the playfield into a new Gravity Well.
  void handlePlayfieldClick();

private:
  void spawnExhaust(const SimSnapshot &snap, float dt);
  void spawnHotSwapBurst(const thengine::Vector2 &pos);
  void updateParticles(float dt);

  void drawCorridorAndGoal(const SimSnapshot &snap);
  void drawGravityWells(const SimSnapshot &snap);
  void drawShadowGhost(const SimSnapshot &snap);
  void drawTrailAndShip(const SimSnapshot &snap);
  void drawForceArrow(thengine::Vector2 origin, thengine::Vector2 vec,
                      float scale, float thickness, thengine::Color color);
  void drawShipPoly(thengine::Vector2 pos, float angle, float size,
                    thengine::Color stroke, thengine::Color fill,
                    float thickness);

  GravityDriftGame *m_game = nullptr;
  thengine::Camera2D m_camera;
  thengine::WarpGrid m_warpGrid;
  std::vector<SparkParticle> m_particles;

  float m_visualTime = 0.0f;
  float m_exhaustAccum = 0.0f;
  uint32_t m_lastHotSwapSeq = 0;
  uint32_t m_lastWellInjectSeq = 0;
  uint32_t m_lastCycleNumber = 1;
  uint32_t m_rng = 0x51A7BEEFu;

  float nextRand01() noexcept;
};
