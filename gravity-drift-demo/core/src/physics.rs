use serde::{Deserialize, Serialize};

/// 3D-compatible vector used across physics, navigation cells, and View snapshots.
/// In 2D plane mode, `z == 0.0`, while all vector operations remain full 3D.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    pub fn add(self, other: Self) -> Self {
        Self::new(self.x + other.x, self.y + other.y, self.z + other.z)
    }

    pub fn sub(self, other: Self) -> Self {
        Self::new(self.x - other.x, self.y - other.y, self.z - other.z)
    }

    pub fn scale(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    pub fn dot(self, other: Self) -> f64 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    pub fn length_sq(self) -> f64 {
        self.dot(self)
    }

    pub fn length(self) -> f64 {
        self.length_sq().sqrt()
    }

    pub fn normalized(self) -> Self {
        let len = self.length();
        if len > 1e-9 && len.is_finite() {
            self.scale(1.0 / len)
        } else {
            Self::ZERO
        }
    }

    pub fn clamped_magnitude(self, max_len: f64) -> Self {
        let len = self.length();
        if !len.is_finite() || len <= 1e-9 {
            return Self::ZERO;
        }
        if len > max_len {
            self.scale(max_len / len)
        } else {
            self
        }
    }

    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    pub fn to_array(self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }

    pub fn from_array(a: [f64; 3]) -> Self {
        Self::new(a[0], a[1], a[2])
    }
}

/// Logical 3D world bounds (2D playfield uses x in [0, 1200], y in [0, 720], z = 0).
pub const WORLD_WIDTH: f64 = 1200.0;
pub const WORLD_HEIGHT: f64 = 720.0;

pub const DEFAULT_START: Vec3 = Vec3::new(110.0, 360.0, 0.0);
pub const DEFAULT_GOAL: Vec3 = Vec3::new(1090.0, 360.0, 0.0);

/// Gravitational constant tuned for dramatic yet controllable orbital deflection.
pub const GRAVITY_G: f64 = 1.0;
/// Plummer softening length prevents singularities if the ship passes near a well core.
pub const GRAVITY_SOFTENING: f64 = 52.0;

pub const SHIP_CRUISE_SPEED: f64 = 175.0;
pub const SHIP_MAX_THRUST: f64 = 340.0;
pub const GOAL_CAPTURE_RADIUS: f64 = 34.0;
pub const DRIFT_THRESHOLD: f64 = 38.0;

/// A gravitational anomaly (planet / mass concentration) in 3D space.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GravityWell {
    pub id: u32,
    pub pos: Vec3,
    /// Gravitational strength parameter (G * M). Typical default ~4.2e6.
    pub mass: f64,
    /// Visual core radius (logical units).
    pub radius: f64,
    /// Effective influence radius for visual rings & WarpGrid denting.
    pub influence_radius: f64,
    /// Age in seconds since injection (used for spawn pulse animations).
    pub age_secs: f64,
}

impl GravityWell {
    pub fn new(id: u32, pos: Vec3, mass: f64, radius: f64) -> Self {
        Self {
            id,
            pos,
            mass,
            radius,
            influence_radius: (radius * 7.5).clamp(180.0, 380.0),
            age_secs: 0.0,
        }
    }
}

/// Core kinematic state of the spacecraft.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShipState {
    pub pos: Vec3,
    pub vel: Vec3,
    /// Heading unit vector (smoothly follows velocity or thrust).
    pub heading: Vec3,
    /// Commanded thrust acceleration from the active `nav_controller` cell.
    pub cmd_thrust: Vec3,
    /// True environmental gravitational acceleration at the ship's position.
    pub true_gravity: Vec3,
    /// Accelerometer-estimated unexpected acceleration (`actual_accel - prev_cmd_thrust`).
    pub measured_accel: Vec3,
    /// Perpendicular distance from the ideal `start -> goal` trajectory line.
    pub drift: f64,
    /// Peak drift recorded during the current run.
    pub max_drift: f64,
    /// Remaining distance to `goal`.
    pub dist_to_goal: f64,
}

impl ShipState {
    pub fn initial(start: Vec3, goal: Vec3) -> Self {
        let dir = goal.sub(start).normalized();
        Self {
            pos: start,
            vel: dir.scale(SHIP_CRUISE_SPEED),
            heading: dir,
            cmd_thrust: Vec3::ZERO,
            true_gravity: Vec3::ZERO,
            measured_accel: Vec3::ZERO,
            drift: 0.0,
            max_drift: 0.0,
            dist_to_goal: goal.sub(start).length(),
        }
    }
}

/// Computes total Newtonian gravitational acceleration at `pos` from all active wells
/// using Plummer softening so trajectories remain smooth and finite everywhere.
pub fn compute_gravity_accel(pos: Vec3, wells: &[GravityWell]) -> Vec3 {
    let mut total = Vec3::ZERO;
    let eps2 = GRAVITY_SOFTENING * GRAVITY_SOFTENING;
    for well in wells {
        let delta = well.pos.sub(pos);
        let dist_sq = delta.length_sq() + eps2;
        let inv_dist3 = 1.0 / (dist_sq * dist_sq.sqrt());
        let accel = delta.scale(GRAVITY_G * well.mass * inv_dist3);
        total = total.add(accel);
    }
    total
}

/// Perpendicular distance from `pos` to the infinite line passing through `start -> goal`
/// (clamped to the segment endpoints if behind start or past goal).
pub fn compute_trajectory_drift(pos: Vec3, start: Vec3, goal: Vec3) -> f64 {
    let ab = goal.sub(start);
    let ab_len_sq = ab.length_sq();
    if ab_len_sq <= 1e-9 {
        return pos.sub(start).length();
    }
    let ap = pos.sub(start);
    let t = (ap.dot(ab) / ab_len_sq).clamp(0.0, 1.0);
    let closest = start.add(ab.scale(t));
    pos.sub(closest).length()
}

/// Advances a ship one physics step `dt` given commanded thrust acceleration and active gravity wells.
/// Updates `measured_accel` using an exponential smoothing filter on `(actual_accel - cmd_thrust)`
/// to model an onboard IMU detecting unexpected external forces.
pub fn integrate_ship_step(
    ship: &mut ShipState,
    cmd_thrust: Vec3,
    wells: &[GravityWell],
    start: Vec3,
    goal: Vec3,
    dt: f64,
) {
    let clamped_thrust = cmd_thrust.clamped_magnitude(SHIP_MAX_THRUST);
    let gravity = compute_gravity_accel(ship.pos, wells);
    let total_accel = clamped_thrust.add(gravity);

    let prev_vel = ship.vel;
    // Semi-implicit Euler integration (stable and deterministic across live & shadow rollouts).
    ship.vel = ship.vel.add(total_accel.scale(dt));
    // Soft speed cap to prevent runaway slingshots if a user places massive overlapping wells.
    ship.vel = ship.vel.clamped_magnitude(SHIP_CRUISE_SPEED * 2.4);
    ship.pos = ship.pos.add(ship.vel.scale(dt));

    let actual_accel = if dt > 1e-6 {
        ship.vel.sub(prev_vel).scale(1.0 / dt)
    } else {
        total_accel
    };
    let residual = actual_accel.sub(clamped_thrust);

    // Fast IMU blend so sudden gravity injection is sensed within ~0.08s without jitter.
    let alpha = (dt * 18.0).clamp(0.15, 0.85);
    ship.measured_accel = ship
        .measured_accel
        .scale(1.0 - alpha)
        .add(residual.scale(alpha));

    ship.cmd_thrust = clamped_thrust;
    ship.true_gravity = gravity;
    if ship.vel.length_sq() > 1.0 {
        ship.heading = ship.vel.normalized();
    }
    ship.drift = compute_trajectory_drift(ship.pos, start, goal);
    if ship.drift > ship.max_drift {
        ship.max_drift = ship.drift;
    }
    ship.dist_to_goal = goal.sub(ship.pos).length();
}
