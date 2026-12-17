#pragma once

#include "thengine/core/GameStateLayer.h"
#include "thengine/primitives/Color.h"
#include "thengine/view/Camera2D.h"
#include <string>
#include <vector>

class GravityDriftGame;

struct HudButtonRect {
  std::string id;
  std::string label;
  float x = 0.0f;
  float y = 0.0f;
  float w = 0.0f;
  float h = 0.0f;
  thengine::Color accent{0, 220, 255, 255};
};

/// Minimalist sci-fi HUD layer rendering ship status, cell version (v1 -> v2),
/// trajectory drift meter, shadow pass rate, 4-stage pipeline, and interactive buttons.
class GravityHudLayer : public thengine::GameStateLayer {
public:
  explicit GravityHudLayer(GravityDriftGame *game);
  ~GravityHudLayer() override = default;

  void onAttach() override;
  void update(float deltaTime) override;
  void render() override;

  /// Returns true if a left mouse click hit a HUD button (consuming the click).
  bool handleMouseClicks();

private:
  void buildButtons();
  [[nodiscard]] bool isPointInButton(float mx, float my,
                                     const HudButtonRect &btn) const noexcept;

  GravityDriftGame *m_game = nullptr;
  thengine::Camera2D m_screenCamera;
  std::vector<HudButtonRect> m_buttons;
  float m_mouseX = -1.0f;
  float m_mouseY = -1.0f;
};
