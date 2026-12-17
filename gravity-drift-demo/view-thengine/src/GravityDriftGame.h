#pragma once

#include "SimBridge.h"
#include "thengine/ContentManager.h"
#include "thengine/FpsCounter.h"
#include "thengine/Game.h"
#include "thengine/core/GameStateManager.h"
#include "thengine/graphics/BasicEffect.h"
#include "thengine/graphics/PostProcessBloom.h"
#include "thengine/graphics/SpriteBatch.h"
#include "thengine/graphics/SpriteFont.h"
#include "thengine/graphics/VectorBatch.h"
#include <memory>
#include <string>

constexpr int GD_WINDOW_WIDTH = 1280;
constexpr int GD_WINDOW_HEIGHT = 768;

class GravityDemoState;
class Gravity2DLayer;
class GravityHudLayer;

/// Main `thengine::Game` host for "Unexpected Gravity Drift".
/// Explicitly delegates active scene/layer lifecycle to `thengine::GameStateManager`.
class GravityDriftGame : public thengine::Game {
public:
  friend class GravityDemoState;
  friend class Gravity2DLayer;
  friend class GravityHudLayer;

  GravityDriftGame(const std::string &title, int width, int height);
  ~GravityDriftGame() override;

  thengine::GameStateManager &getStateManager() { return m_stateManager; }
  SimBridge &getSimBridge() { return m_simBridge; }
  const SimBridge &getSimBridge() const { return m_simBridge; }

  void requestExit() { m_requestExit = true; }
  void clearScreen(uint8_t r, uint8_t g, uint8_t b, uint8_t a);
  void setBloomEnabled(bool enabled);
  [[nodiscard]] bool isBloomEnabled() const;

protected:
  void onInitialize() override;
  void onLoadContent() override;
  bool onUpdate(float deltaTime) override;
  void onRender(float deltaTime) override;
  void onReleaseContent() override;
  void onShutdown() override;

private:
  std::unique_ptr<thengine::ContentManager> m_content;
  std::unique_ptr<thengine::SpriteBatch> m_spriteBatch;
  std::unique_ptr<thengine::VectorBatch> m_vectorBatch;
  std::unique_ptr<thengine::PostProcessBloom> m_bloom;
  std::shared_ptr<thengine::BasicEffect> m_basicEffect;
  std::shared_ptr<thengine::SpriteFont> m_hudFont;
  std::shared_ptr<thengine::SpriteFont> m_smallFont;

  thengine::GameStateManager m_stateManager;
  thengine::FpsCounter m_fpsCounter;
  SimBridge m_simBridge;
  bool m_requestExit = false;
  bool m_bloomEnabled = true;
};
