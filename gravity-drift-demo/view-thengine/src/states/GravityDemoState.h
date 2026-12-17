#pragma once

#include "thengine/core/GameState.h"
#include <memory>

class GravityDriftGame;
class Gravity2DLayer;
class GravityHudLayer;

/// Active demo state managed by `thengine::GameStateManager`.
/// Owns the layered View stack (Clear -> Gravity2DLayer -> GravityHudLayer)
/// and forwards input commands to the Rust `SimBridge`.
class GravityDemoState : public thengine::GameState {
public:
  explicit GravityDemoState(GravityDriftGame *game);
  ~GravityDemoState() override = default;

  void onEnter() override;
  void onExit() override;
  bool update(float deltaTime) override;

private:
  GravityDriftGame *m_game = nullptr;
  std::shared_ptr<Gravity2DLayer> m_view2DLayer;
  std::shared_ptr<GravityHudLayer> m_hudLayer;
};
