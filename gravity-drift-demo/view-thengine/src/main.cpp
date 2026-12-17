#include "GravityDriftGame.h"

int main(int /*argc*/, char * /*argv*/[]) {
  GravityDriftGame game("neural-invoke // Unexpected Gravity Drift",
                        GD_WINDOW_WIDTH, GD_WINDOW_HEIGHT);
  game.run();
  return 0;
}
