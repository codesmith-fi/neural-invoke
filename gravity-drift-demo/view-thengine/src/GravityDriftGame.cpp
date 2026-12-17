#include "GravityDriftGame.h"
#include "states/GravityDemoState.h"
#include "thengine/DebugLogger.h"
#include "thengine/Renderer.h"
#include "thengine/graphics/Shader.h"

GravityDriftGame::GravityDriftGame(const std::string &title, int width,
                                   int height)
    : thengine::Game(title, width, height) {}

GravityDriftGame::~GravityDriftGame() = default;

void GravityDriftGame::clearScreen(uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
  getRenderer().clear(r, g, b, a);
}

void GravityDriftGame::setBloomEnabled(bool enabled) {
  m_bloomEnabled = enabled;
  if (m_bloom) {
    m_bloom->setEnabled(enabled);
  }
}

bool GravityDriftGame::isBloomEnabled() const { return m_bloomEnabled; }

void GravityDriftGame::onInitialize() {
  LOG_INFO() << "GravityDriftGame: initializing thengine view...";
  m_content = std::make_unique<thengine::ContentManager>(getRenderer());
  m_spriteBatch = std::make_unique<thengine::SpriteBatch>(getRenderer());
  m_vectorBatch = std::make_unique<thengine::VectorBatch>(getRenderer());
  m_bloom = std::make_unique<thengine::PostProcessBloom>(getRenderer());
  m_bloom->setEnabled(m_bloomEnabled);
  m_bloom->setIntensity(1.15f);
  m_bloom->setThreshold(0.28f);
  m_bloom->setBlurSpread(1.35f);

  if (!m_simBridge.initialize(".gravity_drift_runtime", true)) {
    LOG_ERROR() << "GravityDriftGame: failed to initialize Rust SimBridge!";
  }
}

void GravityDriftGame::onLoadContent() {
  auto vert = m_content->load<thengine::Shader>("assets/shaders/basic.vert");
  auto frag = m_content->load<thengine::Shader>("assets/shaders/basic.frag");
  m_basicEffect =
      std::make_shared<thengine::BasicEffect>(getRenderer(), vert, frag);

  m_hudFont = m_content->loadFont("assets/fonts/DejaVuSansMono.ttf", 18.0f);
  m_smallFont = m_content->loadFont("assets/fonts/DejaVuSansMono.ttf", 14.0f);

  // Explicitly register and activate GravityDemoState via thengine::GameStateManager.
  m_stateManager.addState(0, std::make_shared<GravityDemoState>(this));
  m_stateManager.activateState(0);
}

bool GravityDriftGame::onUpdate(float deltaTime) {
  if (m_requestExit) {
    return false;
  }
  m_fpsCounter.update(deltaTime);
  return m_stateManager.update(deltaTime);
}

void GravityDriftGame::onRender(float /*deltaTime*/) {
  m_stateManager.render();
}

void GravityDriftGame::onReleaseContent() {
  m_stateManager.clear();
  m_hudFont.reset();
  m_smallFont.reset();
  m_basicEffect.reset();
  m_bloom.reset();
  m_vectorBatch.reset();
  m_spriteBatch.reset();
  m_content.reset();
}

void GravityDriftGame::onShutdown() {
  m_simBridge.shutdown();
  LOG_INFO() << "GravityDriftGame: shutdown complete.";
}
