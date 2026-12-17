use crate::physics::{Vec3, SHIP_CRUISE_SPEED, SHIP_MAX_THRUST};
use serde::{Deserialize, Serialize};

pub const NAV_CELL_ROLE: &str = "nav_controller";

pub const NAV_CELL_INTENT: &str = "\
Compute a 3D thrust vector `[tx, ty, tz]` to guide a spacecraft from `start` to `goal` along the \
ideal straight trajectory line while compensating for unexpected gravitational drift. \
Input JSON contains `pos`, `vel`, `start`, `goal`, `measured_accel` (unexpected external acceleration \
measured by the onboard IMU), `drift`, `max_thrust`, and `cruise_speed`. \
Output JSON MUST be `{\"thrust\":[tx,ty,tz]}`. \
Compensate for `measured_accel` by applying counter-thrust (`-measured_accel`), correct cross-track \
deviation back toward the `start -> goal` line with proportional-derivative damping, maintain \
forward velocity toward `goal`, clamp thrust magnitude to `max_thrust`, and never panic on empty or \
malformed input.";

pub const NAV_CELL_SIGNATURE: &str =
    "Signal { payload: \"{\\\"pos\\\":[x,y,z],\\\"vel\\\":[vx,vy,vz],\\\"start\\\":[sx,sy,sz],\\\"goal\\\":[gx,gy,gz],\\\"measured_accel\\\":[ax,ay,az],\\\"drift\\\":d,\\\"max_thrust\\\":m,\\\"cruise_speed\\\":s}\" } -> Signal { payload: \"{\\\"thrust\\\":[tx,ty,tz]}\" }";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NavInput {
    pub pos: [f64; 3],
    pub vel: [f64; 3],
    pub start: [f64; 3],
    pub goal: [f64; 3],
    pub measured_accel: [f64; 3],
    pub drift: f64,
    pub max_thrust: f64,
    pub cruise_speed: f64,
}

impl NavInput {
    pub fn from_kinematics(
        pos: Vec3,
        vel: Vec3,
        start: Vec3,
        goal: Vec3,
        measured_accel: Vec3,
        drift: f64,
    ) -> Self {
        Self {
            pos: pos.to_array(),
            vel: vel.to_array(),
            start: start.to_array(),
            goal: goal.to_array(),
            measured_accel: measured_accel.to_array(),
            drift,
            max_thrust: SHIP_MAX_THRUST,
            cruise_speed: SHIP_CRUISE_SPEED,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NavOutput {
    pub thrust: [f64; 3],
}

impl NavOutput {
    pub fn thrust_vec(&self) -> Vec3 {
        Vec3::from_array(self.thrust)
    }
}

/// Initial v1 `nav_controller` cell: assumes zero gravity!
/// Computes a simple straight-line proportional velocity controller toward `goal`
/// and completely ignores `measured_accel` and cross-track line drift.
pub const NAIVE_V1_NAV_LOGIC: &str = r#"fn read_vec3(v: &Value, key: &str) -> [f64; 3] {
    let arr = match v.get(key).and_then(|x| x.as_array()) {
        Some(a) if a.len() >= 3 => a,
        _ => return [0.0, 0.0, 0.0],
    };
    [
        arr[0].as_f64().unwrap_or(0.0),
        arr[1].as_f64().unwrap_or(0.0),
        arr[2].as_f64().unwrap_or(0.0),
    ]
}

pub fn cell_logic(input: &str, _prior_failures: usize, current_confidence: f64) -> (String, f64, u8) {
    let base = if current_confidence.is_finite() { current_confidence } else { 0.8 };
    let v: Value = match serde_json::from_str(input) {
        Ok(val) => val,
        Err(_) => return ("{\"thrust\":[0.0,0.0,0.0]}".to_string(), (base - 0.1).clamp(0.0, 1.0), 2),
    };

    let pos = read_vec3(&v, "pos");
    let vel = read_vec3(&v, "vel");
    let goal = read_vec3(&v, "goal");
    let cruise = v.get("cruise_speed").and_then(|x| x.as_f64()).unwrap_or(175.0);
    let max_t = v.get("max_thrust").and_then(|x| x.as_f64()).unwrap_or(340.0);

    // Naive zero-G steering: gentle proportional pursuit toward goal, ignoring gravity!
    let dx = goal[0] - pos[0];
    let dy = goal[1] - pos[1];
    let dz = goal[2] - pos[2];
    let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);

    let desired_vx = (dx / dist) * cruise;
    let desired_vy = (dy / dist) * cruise;
    let desired_vz = (dz / dist) * cruise;

    // Gentle zero-G gain — works cleanly in flat space, but gets pulled off course by gravity wells.
    let kp = 0.65;
    let mut tx = (desired_vx - vel[0]) * kp;
    let mut ty = (desired_vy - vel[1]) * kp;
    let mut tz = (desired_vz - vel[2]) * kp;

    let mag = (tx * tx + ty * ty + tz * tz).sqrt();
    if mag > max_t && mag.is_finite() {
        let s = max_t / mag;
        tx *= s;
        ty *= s;
        tz *= s;
    }

    let out = format!("{{\"thrust\":[{:.4},{:.4},{:.4}]}}", tx, ty, tz);
    (out, (base + 0.02).clamp(0.0, 1.0), 3)
}"#;

/// Deterministic adaptive v2 `nav_controller` cell (used by Meta-Cell fallback chain if no
/// local/secondary LLM is running or if an LLM candidate fails shadow/physics validation).
/// Compensates for `measured_accel` directly (`-measured_accel`) and applies PD cross-track
/// restoration onto the `start -> goal` corridor while cruising smoothly to `goal`.
pub const ADAPTIVE_V2_NAV_LOGIC: &str = r#"fn read_vec3(v: &Value, key: &str) -> [f64; 3] {
    let arr = match v.get(key).and_then(|x| x.as_array()) {
        Some(a) if a.len() >= 3 => a,
        _ => return [0.0, 0.0, 0.0],
    };
    [
        arr[0].as_f64().filter(|n| n.is_finite()).unwrap_or(0.0),
        arr[1].as_f64().filter(|n| n.is_finite()).unwrap_or(0.0),
        arr[2].as_f64().filter(|n| n.is_finite()).unwrap_or(0.0),
    ]
}

pub fn cell_logic(input: &str, _prior_failures: usize, current_confidence: f64) -> (String, f64, u8) {
    let base = if current_confidence.is_finite() { current_confidence } else { 0.8 };
    let v: Value = match serde_json::from_str::<Value>(input.trim()) {
        Ok(val) if val.is_object() => val,
        _ => return ("{\"thrust\":[0.0,0.0,0.0]}".to_string(), (base - 0.1).clamp(0.0, 1.0), 2),
    };

    let pos = read_vec3(&v, "pos");
    let vel = read_vec3(&v, "vel");
    let start = read_vec3(&v, "start");
    let goal = read_vec3(&v, "goal");
    let meas_a = read_vec3(&v, "measured_accel");
    let cruise = v.get("cruise_speed").and_then(|x| x.as_f64()).filter(|n| n.is_finite() && *n > 1.0).unwrap_or(175.0);
    let max_t = v.get("max_thrust").and_then(|x| x.as_f64()).filter(|n| n.is_finite() && *n > 1.0).unwrap_or(340.0);

    // 1. Ideal trajectory tangent and closest point on segment start -> goal.
    let ab = [goal[0] - start[0], goal[1] - start[1], goal[2] - start[2]];
    let ab_len_sq = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    let ap = [pos[0] - start[0], pos[1] - start[1], pos[2] - start[2]];

    let (dir, cross_err) = if ab_len_sq > 1e-6 {
        let t = ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / ab_len_sq).clamp(0.0, 1.0);
        let closest = [start[0] + ab[0] * t, start[1] + ab[1] * t, start[2] + ab[2] * t];
        let to_goal = [goal[0] - pos[0], goal[1] - pos[1], goal[2] - pos[2]];
        let g_len = (to_goal[0] * to_goal[0] + to_goal[1] * to_goal[1] + to_goal[2] * to_goal[2]).sqrt().max(1e-6);
        let dir = [to_goal[0] / g_len, to_goal[1] / g_len, to_goal[2] / g_len];
        let err = [closest[0] - pos[0], closest[1] - pos[1], closest[2] - pos[2]];
        (dir, err)
    } else {
        ([1.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    };

    // 2. Desired velocity: forward cruise toward goal + cross-track restoration.
    let k_ct = 1.65;
    let des_vx = dir[0] * cruise + cross_err[0] * k_ct;
    let des_vy = dir[1] * cruise + cross_err[1] * k_ct;
    let des_vz = dir[2] * cruise + cross_err[2] * k_ct;

    // 3. Feedback acceleration + direct feedforward gravity compensation (-measured_accel).
    let kv = 2.6;
    let ff = 1.08;
    let mut tx = (des_vx - vel[0]) * kv - meas_a[0] * ff;
    let mut ty = (des_vy - vel[1]) * kv - meas_a[1] * ff;
    let mut tz = (des_vz - vel[2]) * kv - meas_a[2] * ff;

    let mag = (tx * tx + ty * ty + tz * tz).sqrt();
    if mag > max_t && mag.is_finite() {
        let s = max_t / mag;
        tx *= s;
        ty *= s;
        tz *= s;
    }

    if !tx.is_finite() || !ty.is_finite() || !tz.is_finite() {
        tx = 0.0;
        ty = 0.0;
        tz = 0.0;
    }

    let out = format!("{{\"thrust\":[{:.4},{:.4},{:.4}]}}", tx, ty, tz);
    (out, (base + 0.05).clamp(0.0, 1.0), 3)
}"#;
