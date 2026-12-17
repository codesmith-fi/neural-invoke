#include "states/GravityDemoState.h"
#include "GravityDriftGame.h"
#include "layers/Gravity2DLayer.h"
#include "layers/GravityHudLayer.h"
#include "thengine/Input.h"
#include "thengine/Renderer.h"
#include "thengine/core/GameStateLayer.h"

namespace {

class GravityClearLayer : public thengine::GameStateLayer {
public:
  explicit GravityClearLayer(GravityDriftGame *game) : m_game(game) {}
  void update(float /*deltaTime*/) override {}
  void render() override {
    if (m_game) {
      m_game->clearScreen(5, 8, 16, 255);
    }
  }

private:
  GravityDriftGame *m_game = nullptr;
};

} // namespace

GravityDemoState::GravityDemoState(GravityDriftGame *game) : m_game(game) {
  m_view2DLayer = std::make_shared<Gravity2DLayer>(game);
  m_hudLayer = std::make_shared<GravityHudLayer>(game);

  addLayer(std::make_shared<GravityClearLayer>(game));
  addLayer(m_view2DLayer);
  addLayer(m_hudLayer);
}

void GravityDemoState::onEnter() {}
void GravityDemoState::onExit() {}

bool GravityDemoState::update(float deltaTime) {
  if (!m_game) {
    return false;
  }

  auto &sim = m_game->getSimBridge();

  if (thengine::Input::isKeyJustPressed(thengine::Key::Escape)) {
    m_game->requestExit();
    return false;
  }
  if (thengine::Input::isKeyJustPressed(thengine::Key::Space) ||
      thengine::Input::isKeyJustPressed(thengine::Key::G)) {
    sim.setAttractMode(false);
    sim.injectWellAuto();
  }
  if (thengine::Input::isKeyJustPressed(thengine::Key::F1)) {
    sim.reset(true);
  }
  if (thengine::Input::isKeyJustPressed(thengine::Key::R)) {
    sim.reset(sim.snapshot().attractMode);
  }
  if (thengine::Input::isKeyJustPressed(thengine::Key::P)) {
    sim.setPaused(!sim.snapshot().paused);
  }
  if (thengine::Input::isKeyJustPressed(thengine::Key::A)) {
    sim.setAttractMode(!sim.snapshot().attractMode);
  }
  if (thengine::Input::isKeyJustPressed(thengine::Key::C)) {
    sim.clearWells();
  }
  if (thengine::Input::isKeyJustPressed(thengine::Key::B)) {
    m_game->setBloomEnabled(!m_game->isBloomEnabled());
  }

  // Step Rust physics & neural-invoke runtime (Model/Controller).
  sim.step(static_cast<double>(deltaTime));

  // Let HUD consume mouse button clicks first; if not on a HUD button, allow
  // clicking anywhere in the playfield to place a new Gravity Well.
  bool hudConsumedClick = false;
  if (m_hudLayer) {
    hudConsumedClick = m_hudLayer->handleMouseClicks();
  }
  if (!hudConsumedClick && m_view2DLayer) {
    m_view2DLayer->handlePlayfieldClick();
  }

  return thengine::GameState::update(deltaTime);
}
