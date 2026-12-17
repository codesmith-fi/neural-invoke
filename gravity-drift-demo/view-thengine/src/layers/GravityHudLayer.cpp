#include "layers/GravityHudLayer.h"
#include "GravityDriftGame.h"
#include "SimBridge.h"
#include "thengine/Input.h"
#include "thengine/graphics/BasicEffect.h"
#include "thengine/graphics/SpriteBatch.h"
#include "thengine/graphics/SpriteFont.h"
#include "thengine/graphics/VectorBatch.h"
#include "thengine/math/Matrix4.h"
#include "thengine/ui/UIVectorFrame.h"
#include <algorithm>
#include <format>

namespace {

thengine::Color phaseColor(const std::string &phase) {
  if (phase == "Adapted" || phase == "GoalReached")
    return thengine::Color(70, 255, 175, 255);
  if (phase == "ShadowTesting")
    return thengine::Color(90, 245, 255, 255);
  if (phase == "Quarantined" || phase == "Synthesizing")
    return thengine::Color(255, 105, 85, 255);
  if (phase == "DriftAlert")
    return thengine::Color(255, 185, 65, 255);
  return thengine::Color(110, 220, 255, 255);
}

thengine::Color stepColor(const std::string &state) {
  if (state == "done")
    return thengine::Color(70, 255, 170, 255);
  if (state == "active")
    return thengine::Color(85, 230, 255, 255);
  if (state == "alert")
    return thengine::Color(255, 95, 80, 255);
  return thengine::Color(95, 115, 145, 190);
}

} // namespace

GravityHudLayer::GravityHudLayer(GravityDriftGame *game) : m_game(game) {}

void GravityHudLayer::onAttach() {
  m_screenCamera.setPosition(
      thengine::Vector2(static_cast<float>(GD_WINDOW_WIDTH) * 0.5f,
                        static_cast<float>(GD_WINDOW_HEIGHT) * 0.5f));
  m_screenCamera.setZoom(1.0f);
  buildButtons();
}

void GravityHudLayer::buildButtons() {
  m_buttons.clear();
  const float y = static_cast<float>(GD_WINDOW_HEIGHT) - 44.0f;
  const float h = 34.0f;

  m_buttons.push_back({"inject", "INJECT GRAVITY WELL [SPACE]", 20.0f, y, 270.0f,
                       h, thengine::Color(255, 105, 215, 255)});
  m_buttons.push_back({"attract", "ATTRACT: ON [A]", 302.0f, y, 165.0f, h,
                       thengine::Color(90, 225, 255, 255)});
  m_buttons.push_back({"pause", "PAUSE [P]", 479.0f, y, 118.0f, h,
                       thengine::Color(255, 200, 90, 255)});
  m_buttons.push_back({"clear", "CLEAR [C]", 609.0f, y, 116.0f, h,
                       thengine::Color(160, 180, 210, 255)});
  m_buttons.push_back({"reset", "RESET [F1/R]", 737.0f, y, 134.0f, h,
                       thengine::Color(100, 255, 185, 255)});
}

bool GravityHudLayer::isPointInButton(float mx, float my,
                                      const HudButtonRect &btn) const noexcept {
  return mx >= btn.x && mx <= (btn.x + btn.w) && my >= btn.y &&
         my <= (btn.y + btn.h);
}

void GravityHudLayer::update(float /*deltaTime*/) {
  thengine::Input::getMousePosition(&m_mouseX, &m_mouseY);
  if (!m_game)
    return;

  const auto &snap = m_game->getSimBridge().snapshot();
  for (auto &b : m_buttons) {
    if (b.id == "attract") {
      b.label = snap.attractMode ? "ATTRACT: ON [A]" : "ATTRACT: OFF [A]";
    } else if (b.id == "pause") {
      b.label = snap.paused ? "RESUME [P]" : "PAUSE [P]";
    }
  }
}

bool GravityHudLayer::handleMouseClicks() {
  if (!m_game ||
      !thengine::Input::isMouseButtonJustPressed(thengine::MouseButton::Left)) {
    return false;
  }

  float mx = 0.0f;
  float my = 0.0f;
  thengine::Input::getMousePosition(&mx, &my);
  auto &sim = m_game->getSimBridge();

  for (const auto &b : m_buttons) {
    if (isPointInButton(mx, my, b)) {
      if (b.id == "inject") {
        sim.setAttractMode(false);
        sim.injectWellAuto();
      } else if (b.id == "attract") {
        sim.setAttractMode(!sim.snapshot().attractMode);
      } else if (b.id == "pause") {
        sim.setPaused(!sim.snapshot().paused);
      } else if (b.id == "clear") {
        sim.clearWells();
      } else if (b.id == "reset") {
        sim.reset(sim.snapshot().attractMode);
      }
      return true;
    }
  }
  return false;
}

void GravityHudLayer::render() {
  if (!m_game || !m_game->m_vectorBatch || !m_game->m_spriteBatch ||
      !m_game->m_hudFont || !m_game->m_smallFont) {
    return;
  }

  const auto &snap = m_game->getSimBridge().snapshot();
  auto &vb = *m_game->m_vectorBatch;
  const float winW = static_cast<float>(GD_WINDOW_WIDTH);
  const float winH = static_cast<float>(GD_WINDOW_HEIGHT);
  const thengine::Color pCol = phaseColor(snap.phase);

  // -------------------------------------------------------------------------
  // 1. Vector HUD frames, drift bar, 4-stage pipeline, and clickable buttons
  // -------------------------------------------------------------------------
  vb.begin(m_screenCamera);

  // Top telemetry bar frame
  thengine::ui::UIVectorFrame topFrame;
  topFrame.x = 16.0f;
  topFrame.y = 10.0f;
  topFrame.w = winW - 32.0f;
  topFrame.h = 68.0f;
  topFrame.chamfer = 8.0f;
  topFrame.fill = thengine::Color(8, 14, 26, 215);
  topFrame.border = thengine::Color(pCol.r, pCol.g, pCol.b, 175);
  topFrame.bracket = pCol;
  topFrame.draw(vb);

  // Drift meter bar inside top frame
  const float barX = 680.0f;
  const float barY = 50.0f;
  const float barW = 220.0f;
  const float barH = 14.0f;
  float driftRatio = static_cast<float>(
      std::clamp(snap.ship.drift / std::max(snap.driftThreshold, 1.0), 0.0, 1.0));
  vb.fillRect(thengine::Vector2(barX, barY),
              thengine::Vector2(barX + barW, barY + barH),
              thengine::Color(20, 32, 52, 220));
  thengine::Color fillCol =
      (driftRatio >= 0.95f)
          ? thengine::Color(255, 75, 75, 240)
          : ((driftRatio >= 0.50f) ? thengine::Color(255, 185, 60, 240)
                                   : thengine::Color(70, 235, 195, 230));
  if (driftRatio > 0.005f) {
    vb.fillRect(thengine::Vector2(barX, barY),
                thengine::Vector2(barX + barW * driftRatio, barY + barH),
                fillCol);
  }
  vb.drawRect(thengine::Vector2(barX, barY),
              thengine::Vector2(barX + barW, barY + barH), 1.4f,
              thengine::Color(110, 160, 210, 180));

  // Bottom 4-stage Meta-Cell pipeline cards
  const float pipeY = winH - 98.0f;
  const float pipeH = 44.0f;
  const size_t nSteps = snap.pipeline.size();
  if (nSteps > 0) {
    const float gap = 12.0f;
    const float totalW = winW - 40.0f - gap * static_cast<float>(nSteps - 1);
    const float cardW = totalW / static_cast<float>(nSteps);
    for (size_t i = 0; i < nSteps; ++i) {
      const auto &st = snap.pipeline[i];
      thengine::ui::UIVectorFrame card;
      card.x = 20.0f + static_cast<float>(i) * (cardW + gap);
      card.y = pipeY;
      card.w = cardW;
      card.h = pipeH;
      card.chamfer = 6.0f;
      card.drawBrackets = false;
      card.borderThickness = (st.state == "active" || st.state == "alert") ? 2.2f : 1.2f;
      card.fill = thengine::Color(10, 18, 32, 205);
      card.border = stepColor(st.state);
      card.draw(vb);
    }
  }

  // Clickable action buttons
  for (const auto &b : m_buttons) {
    bool hovered = isPointInButton(m_mouseX, m_mouseY, b);
    thengine::ui::UIVectorFrame btn;
    btn.x = b.x;
    btn.y = b.y;
    btn.w = b.w;
    btn.h = b.h;
    btn.chamfer = 6.0f;
    btn.drawBrackets = false;
    btn.borderThickness = hovered ? 2.4f : 1.4f;
    btn.fill = hovered ? thengine::Color(b.accent.r / 4, b.accent.g / 4,
                                         b.accent.b / 4, 225)
                       : thengine::Color(12, 20, 36, 210);
    btn.border = b.accent;
    btn.draw(vb);
  }

  vb.end();

  // -------------------------------------------------------------------------
  // 2. Crisp monospace text via SpriteBatch + SpriteFont
  // -------------------------------------------------------------------------
  m_game->m_basicEffect->setAmbientColor(thengine::Color(255, 255, 255, 255));
  m_game->m_basicEffect->setAmbientIntensity(1.0f);
  m_game->m_basicEffect->clearLights();

  m_game->m_spriteBatch->begin(m_game->m_basicEffect,
                               thengine::Matrix4::identity());

  // Column 1: Ship state + MetaGuard status
  m_game->m_spriteBatch->drawString(
      m_game->m_hudFont, std::format("STATE: {}", snap.phaseLabel),
      thengine::Vector2(30.0f, 34.0f), pCol);
  m_game->m_spriteBatch->drawString(
      m_game->m_smallFont, std::format("GUARD: {}", snap.metaGuardStatus),
      thengine::Vector2(30.0f, 60.0f), thengine::Color(175, 200, 225, 225));

  // Column 2: Cell version (v1 -> v2) + C-ABI latency
  std::string verStr =
      (snap.cellVersion > snap.initialVersion)
          ? std::format("CELL: v{} -> v{}", snap.initialVersion, snap.cellVersion)
          : std::format("CELL: v{} (zero-G)", snap.cellVersion);
  m_game->m_spriteBatch->drawString(
      m_game->m_hudFont, verStr, thengine::Vector2(360.0f, 34.0f),
      (snap.cellVersion >= 2) ? thengine::Color(80, 255, 180, 255)
                              : thengine::Color(130, 220, 255, 255));

  std::string cellMeta = std::format(
      "{} | {:.1f} us",
      snap.generatorSource.value_or("nav_controller"), snap.lastCAbiUs);
  m_game->m_spriteBatch->drawString(
      m_game->m_smallFont, cellMeta, thengine::Vector2(360.0f, 60.0f),
      thengine::Color(150, 180, 210, 220));

  // Column 3: Drift meter label
  m_game->m_spriteBatch->drawString(
      m_game->m_hudFont,
      std::format("DRIFT: {:4.1f} / {:.0f} u", snap.ship.drift,
                  snap.driftThreshold),
      thengine::Vector2(680.0f, 34.0f), fillCol);

  // Column 4: Shadow Pass Rate + FPS
  std::string passStr =
      snap.shadowPassRate.has_value()
          ? std::format("PASS RATE: {:.0f}% ({}/{})",
                        (*snap.shadowPassRate) * 100.0,
                        snap.shadowScenariosPassed, snap.shadowScenariosTotal)
          : "PASS RATE: --";
  m_game->m_spriteBatch->drawString(
      m_game->m_hudFont, passStr, thengine::Vector2(945.0f, 34.0f),
      snap.shadowPassRate.has_value() ? thengine::Color(90, 255, 210, 255)
                                      : thengine::Color(145, 165, 190, 220));

  std::string fpsStr = std::format(
      "FPS {:4.0f} | {}", m_game->m_fpsCounter.getFps(),
      snap.attractMode ? "ATTRACT" : "INTERACTIVE");
  m_game->m_spriteBatch->drawString(
      m_game->m_smallFont, fpsStr, thengine::Vector2(945.0f, 60.0f),
      thengine::Color(150, 195, 220, 220));

  // Clean status banner right below top HUD frame (never overlaps columns)
  m_game->m_spriteBatch->drawString(
      m_game->m_smallFont, snap.statusBanner,
      thengine::Vector2(28.0f, 96.0f), pCol);

  // 4-stage pipeline labels
  if (nSteps > 0) {
    const float gap = 12.0f;
    const float totalW = winW - 40.0f - gap * static_cast<float>(nSteps - 1);
    const float cardW = totalW / static_cast<float>(nSteps);
    for (size_t i = 0; i < nSteps; ++i) {
      const auto &st = snap.pipeline[i];
      float cx = 20.0f + static_cast<float>(i) * (cardW + gap);
      m_game->m_spriteBatch->drawString(
          m_game->m_smallFont, st.label,
          thengine::Vector2(cx + 12.0f, pipeY + 16.0f), stepColor(st.state));
      m_game->m_spriteBatch->drawString(
          m_game->m_smallFont, st.detail,
          thengine::Vector2(cx + 12.0f, pipeY + 35.0f),
          thengine::Color(185, 200, 220, 215));
    }
  }

  // Button labels (vertically centered)
  for (const auto &b : m_buttons) {
    m_game->m_spriteBatch->drawString(
        m_game->m_smallFont, b.label,
        thengine::Vector2(b.x + 12.0f, b.y + 22.0f), b.accent);
  }

  // Click hint on bottom right
  m_game->m_spriteBatch->drawString(
      m_game->m_smallFont, "Click space to drop Gravity Well | [B] Bloom",
      thengine::Vector2(886.0f, winH - 22.0f),
      thengine::Color(140, 170, 200, 200));

  m_game->m_spriteBatch->end();
}
