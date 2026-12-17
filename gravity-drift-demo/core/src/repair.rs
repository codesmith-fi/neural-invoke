use crate::nav_cell::{
    NavInput, NavOutput, ADAPTIVE_V2_NAV_LOGIC, NAV_CELL_INTENT, NAV_CELL_ROLE, NAV_CELL_SIGNATURE,
};
use crate::physics::{
    integrate_ship_step, GravityWell, ShipState, Vec3, DEFAULT_GOAL, DEFAULT_START,
    DRIFT_THRESHOLD, GOAL_CAPTURE_RADIUS,
};
use neural_invoke::meta::{
    shadow_test, synthesize_cell_logic_with_traces, validate_llm_output, wrap_and_compile,
    FailureContext, MetaSolveRequest,
};
use neural_invoke::runtime::NativeRuntime;
use neural_invoke::signal::{Intent, Signal, Trace};
use neural_invoke::synthesizer::{GeneratorSource, SecondaryLlmConfig};
use neural_invoke::NeuralRuntime;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Results from running the candidate v2 `.so` through `neural_invoke::meta::shadow_test`
/// plus a 6-scenario 3D-compatible physics rollout.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShadowRolloutReport {
    pub candidate_version: u32,
    pub generator_source: String,
    pub c_abi_passed: bool,
    pub c_abi_panics: usize,
    pub c_abi_avg_us: f64,
    pub scenarios_passed: usize,
    pub scenarios_total: usize,
    pub pass_rate: f64,
    /// Ghost trajectory points from the live ship state toward the goal using candidate v2.
    pub ghost_trajectory: Vec<Vec3>,
    /// Final ghost drift achieved at the end of the live rollout.
    pub ghost_final_drift: f64,
    /// Whether the ghost rollout reached the goal within the preview horizon.
    pub ghost_reached_goal: bool,
}

/// Completed background repair artifact ready for Hot-Swap on the main simulation thread.
#[derive(Debug, Clone)]
pub struct RepairArtifact {
    pub cell_id: String,
    pub new_version: u32,
    pub so_path: PathBuf,
    pub src_code: String,
    pub source: GeneratorSource,
    pub report: ShadowRolloutReport,
    pub shadow_inputs: Vec<Signal>,
}

/// Parameters snapshot handed to the background Meta-Cell repair thread so the live
/// 60+ FPS render loop never blocks during synthesis, `rustc` compilation, or shadow testing.
#[derive(Debug, Clone)]
pub struct RepairJob {
    pub runtime_dir: PathBuf,
    pub cell_id: String,
    pub live_version: u32,
    pub next_version: u32,
    pub ship_snapshot: ShipState,
    pub wells: Vec<GravityWell>,
    pub start: Vec3,
    pub goal: Vec3,
    pub traces: Vec<Trace>,
    pub observed_inputs: Vec<Signal>,
    /// When false (e.g. deterministic unit tests), skips HTTP LLM calls and uses `TemplateFallback`.
    pub use_llm: bool,
}

/// Executes the Cold Path Meta-Cell repair pipeline on a background thread:
/// 1. Sequential fallback chain (`PrimaryLlm` -> optional `SecondaryLlm` -> `TemplateFallback`).
/// 2. Static safety validation (`validate_llm_output`).
/// 3. Native `.so` compilation (`wrap_and_compile`).
/// 4. `neural_invoke::meta::shadow_test` (zero panics + latency budget).
/// 5. 6-scenario physics rollout + live ghost trajectory generation.
pub fn run_background_repair(job: RepairJob) -> Result<RepairArtifact, String> {
    // Open an isolated NeuralRuntime handle pointing at the same runtime_dir for compilation.
    let compiler_rt = NeuralRuntime::new(&job.runtime_dir)?;

    let failure_summary = format!(
        "Trajectory drift {:.1} exceeded threshold {:.1} under unexpected gravitational acceleration \
         measured_accel=[{:.1}, {:.1}, {:.1}] at pos=[{:.1}, {:.1}, {:.1}], vel=[{:.1}, {:.1}, {:.1}]. \
         v{} ignored measured_accel and drifted off the start->goal corridor.",
        job.ship_snapshot.drift,
        DRIFT_THRESHOLD,
        job.ship_snapshot.measured_accel.x,
        job.ship_snapshot.measured_accel.y,
        job.ship_snapshot.measured_accel.z,
        job.ship_snapshot.pos.x,
        job.ship_snapshot.pos.y,
        job.ship_snapshot.pos.z,
        job.ship_snapshot.vel.x,
        job.ship_snapshot.vel.y,
        job.ship_snapshot.vel.z,
        job.live_version,
    );

    let meta_req = MetaSolveRequest {
        target: FailureContext {
            cell_id: job.cell_id.clone(),
            role: NAV_CELL_ROLE.to_string(),
            current_version: job.live_version,
            panic_count: 0,
            failure_count: 1,
            avg_c_abi_us: 15.0,
            failure_examples: vec![failure_summary],
        },
        intent_description: NAV_CELL_INTENT.to_string(),
        signature: NAV_CELL_SIGNATURE.to_string(),
        latency_budget_us: 800.0,
        test_inputs: job.observed_inputs.clone(),
    };

    // Keep interactive game synthesis snappy: if user hasn't set NEURAL_LLM_TIMEOUT_SECS,
    // cap LLM wait to 6s so the demo falls back smoothly to TemplateFallback instead of stalling.
    if std::env::var("NEURAL_LLM_TIMEOUT_SECS").is_err() {
        std::env::set_var("NEURAL_LLM_TIMEOUT_SECS", "6");
    }

    let mut sources: Vec<(GeneratorSource, Option<String>, Option<String>)> = Vec::new();
    if job.use_llm {
        sources.push((GeneratorSource::PrimaryLlm, None, None));
        if let Some(sec) = SecondaryLlmConfig::from_env() {
            sources.push((
                GeneratorSource::SecondaryLlm,
                Some(sec.endpoint),
                Some(sec.model),
            ));
        }
    }
    sources.push((GeneratorSource::TemplateFallback, None, None));

    let mut ver = job.next_version;
    for (source, ep, mdl) in sources {
        // Single attempt per source keeps real-time demo repair responsive.
        let max_attempts = 1;
        let mut attempt_req = meta_req.clone();

        for _attempt in 1..=max_attempts {
            let code = match source {
                GeneratorSource::TemplateFallback => ADAPTIVE_V2_NAV_LOGIC.to_string(),
                _ => match synthesize_cell_logic_with_traces(
                    &attempt_req,
                    &job.traces,
                    ep.as_deref(),
                    mdl.as_deref(),
                    false,
                ) {
                    Ok((c, _)) => c,
                    Err(_) => break,
                },
            };

            if let Err(e) = validate_llm_output(&code) {
                eprintln!("[repair] {} static validator rejected: {e}", source.as_str());
                attempt_req
                    .target
                    .failure_examples
                    .push(format!("Static validator rejected candidate: {e}"));
                continue;
            }

            let candidate_ver = ver;
            ver += 1;

            let (so_path, src_code) = match wrap_and_compile(
                &compiler_rt,
                &job.cell_id,
                NAV_CELL_ROLE,
                candidate_ver,
                &code,
            ) {
                Ok(pair) => pair,
                Err(compile_err) => {
                    let snippet: String = compile_err.chars().take(360).collect();
                    eprintln!("[repair] {} compile error: {snippet}", source.as_str());
                    attempt_req
                        .target
                        .failure_examples
                        .push(format!("Compile error: {snippet}"));
                    continue;
                }
            };

            // Stage 3a: C-ABI shadow_test (zero panics, edge cases, latency budget).
            let c_abi_report = shadow_test(
                &job.cell_id,
                candidate_ver,
                &so_path,
                &job.observed_inputs,
                800.0,
            );
            if !c_abi_report.passed {
                eprintln!(
                    "[repair] {} shadow_test failed: panics={}, avg_us={:.1}",
                    source.as_str(),
                    c_abi_report.panic_count,
                    c_abi_report.avg_latency_us
                );
                attempt_req.target.failure_examples.push(format!(
                    "Candidate failed shadow_test (panics={}, avg_us={:.1})",
                    c_abi_report.panic_count, c_abi_report.avg_latency_us
                ));
                continue;
            }

            // Stage 3b: 6-scenario physics rollout + live ghost trajectory.
            let rollout = run_physics_shadow_rollout(
                &job.cell_id,
                candidate_ver,
                &so_path,
                source.as_str(),
                c_abi_report.passed,
                c_abi_report.panic_count,
                c_abi_report.avg_latency_us,
                &job.ship_snapshot,
                &job.wells,
                job.start,
                job.goal,
            );

            // Require at least 5/6 scenarios (and live ghost recovery) to pass the gate.
            if rollout.scenarios_passed >= 5 && rollout.ghost_reached_goal {
                return Ok(RepairArtifact {
                    cell_id: job.cell_id,
                    new_version: candidate_ver,
                    so_path,
                    src_code,
                    source,
                    report: rollout,
                    shadow_inputs: job.observed_inputs,
                });
            }

            eprintln!(
                "[repair] {} rollout failed: {}/{}, ghost_reached_goal={}, final_drift={:.1}",
                source.as_str(),
                rollout.scenarios_passed,
                rollout.scenarios_total,
                rollout.ghost_reached_goal,
                rollout.ghost_final_drift
            );
            attempt_req.target.failure_examples.push(format!(
                "Physics shadow rollout failed: {}/{} scenarios passed, ghost_reached_goal={}, final_drift={:.1}. \
                 Ensure thrust compensates -measured_accel and restores cross-track error.",
                rollout.scenarios_passed,
                rollout.scenarios_total,
                rollout.ghost_reached_goal,
                rollout.ghost_final_drift
            ));
        }
    }

    Err("Meta-Cell repair exhausted all generator sources without passing shadow_test + physics rollout".to_string())
}

/// Calls a candidate `.so` once through `NativeRuntime` and parses its thrust vector.
fn eval_candidate_thrust(
    rt: &mut NativeRuntime,
    cell_id: &str,
    version: u32,
    so_path: &Path,
    ship: &ShipState,
    start: Vec3,
    goal: Vec3,
) -> Option<Vec3> {
    let nav_in = NavInput::from_kinematics(
        ship.pos,
        ship.vel,
        start,
        goal,
        ship.measured_accel,
        ship.drift,
    );
    let payload = serde_json::to_string(&nav_in).ok()?;
    let sig = Signal::new(Intent::Query, payload, 0.85, "shadow_rollout");
    let sig_json = serde_json::to_string(&sig).ok()?;
    let out = rt.execute(cell_id, version, so_path, &sig_json).ok()?;
    let out_sig: Signal = serde_json::from_str(&out.payload).ok()?;
    let nav_out: NavOutput = serde_json::from_str(&out_sig.payload).ok()?;
    let thrust = nav_out.thrust_vec();
    if thrust.is_finite() {
        Some(thrust)
    } else {
        None
    }
}

/// Simulates a single scenario forward with the candidate `.so`, returning
/// `(passed, reached_goal, final_drift, trajectory_points)`.
fn simulate_rollout(
    rt: &mut NativeRuntime,
    cell_id: &str,
    version: u32,
    so_path: &Path,
    initial_ship: &ShipState,
    wells: &[GravityWell],
    start: Vec3,
    goal: Vec3,
    max_steps: usize,
    record_every: usize,
) -> (bool, bool, f64, Vec<Vec3>) {
    let mut ship = initial_ship.clone();
    let dt = 1.0 / 30.0;
    let mut points = Vec::with_capacity(max_steps / record_every.max(1) + 2);
    points.push(ship.pos);

    let mut reached_goal = false;
    for step in 1..=max_steps {
        let Some(thrust) = eval_candidate_thrust(rt, cell_id, version, so_path, &ship, start, goal)
        else {
            return (false, false, ship.drift, points);
        };
        integrate_ship_step(&mut ship, thrust, wells, start, goal, dt);

        if record_every > 0 && step % record_every == 0 {
            points.push(ship.pos);
        }

        if ship.dist_to_goal <= GOAL_CAPTURE_RADIUS {
            points.push(ship.pos);
            reached_goal = true;
            break;
        }
        // Fail fast if ship escapes way outside the corridor.
        if ship.pos.x < -200.0 || ship.pos.x > 1500.0 || ship.pos.y < -250.0 || ship.pos.y > 1050.0
        {
            break;
        }
    }

    let passed = reached_goal && ship.drift < DRIFT_THRESHOLD * 1.15;
    (passed, reached_goal, ship.drift, points)
}

#[allow(clippy::too_many_arguments)]
fn run_physics_shadow_rollout(
    cell_id: &str,
    version: u32,
    so_path: &Path,
    source_name: &str,
    c_abi_passed: bool,
    c_abi_panics: usize,
    c_abi_avg_us: f64,
    live_ship: &ShipState,
    live_wells: &[GravityWell],
    start: Vec3,
    goal: Vec3,
) -> ShadowRolloutReport {
    let mut rt = NativeRuntime::new();
    let _ = rt.preload(cell_id, version, so_path);

    let mut passed_count = 0usize;
    let total_scenarios = 6usize;

    // Scenario 1: Exact current live state (also yields the visual ghost trajectory!).
    let (s1_ok, ghost_reached_goal, ghost_final_drift, ghost_trajectory) = simulate_rollout(
        &mut rt,
        cell_id,
        version,
        so_path,
        live_ship,
        live_wells,
        start,
        goal,
        280,
        3,
    );
    if s1_ok {
        passed_count += 1;
    }

    // Scenario 2: Zero-gravity baseline (ensure v2 doesn't regress in flat space).
    let base_ship = ShipState::initial(DEFAULT_START, DEFAULT_GOAL);
    let (s2_ok, _, _, _) = simulate_rollout(
        &mut rt,
        cell_id,
        version,
        so_path,
        &base_ship,
        &[],
        DEFAULT_START,
        DEFAULT_GOAL,
        240,
        0,
    );
    if s2_ok {
        passed_count += 1;
    }

    // Scenario 3: North gravity well (above corridor).
    let well_north = vec![GravityWell::new(
        101,
        Vec3::new(560.0, 215.0, 0.0),
        4_500_000.0,
        30.0,
    )];
    let (s3_ok, _, _, _) = simulate_rollout(
        &mut rt,
        cell_id,
        version,
        so_path,
        &base_ship,
        &well_north,
        DEFAULT_START,
        DEFAULT_GOAL,
        260,
        0,
    );
    if s3_ok {
        passed_count += 1;
    }

    // Scenario 4: South gravity well (below corridor).
    let well_south = vec![GravityWell::new(
        102,
        Vec3::new(620.0, 505.0, 0.0),
        4_500_000.0,
        30.0,
    )];
    let (s4_ok, _, _, _) = simulate_rollout(
        &mut rt,
        cell_id,
        version,
        so_path,
        &base_ship,
        &well_south,
        DEFAULT_START,
        DEFAULT_GOAL,
        260,
        0,
    );
    if s4_ok {
        passed_count += 1;
    }

    // Scenario 5: Dual opposing wells (S-curve perturbation).
    let dual_wells = vec![
        GravityWell::new(103, Vec3::new(450.0, 220.0, 0.0), 3_800_000.0, 26.0),
        GravityWell::new(104, Vec3::new(760.0, 500.0, 0.0), 3_800_000.0, 26.0),
    ];
    let (s5_ok, _, _, _) = simulate_rollout(
        &mut rt,
        cell_id,
        version,
        so_path,
        &base_ship,
        &dual_wells,
        DEFAULT_START,
        DEFAULT_GOAL,
        280,
        0,
    );
    if s5_ok {
        passed_count += 1;
    }

    // Scenario 6: 3D off-plane gravity well (verifies z-axis compatibility!).
    let well_3d = vec![GravityWell::new(
        105,
        Vec3::new(580.0, 360.0, 140.0),
        4_200_000.0,
        28.0,
    )];
    let (s6_ok, _, _, _) = simulate_rollout(
        &mut rt,
        cell_id,
        version,
        so_path,
        &base_ship,
        &well_3d,
        DEFAULT_START,
        DEFAULT_GOAL,
        260,
        0,
    );
    if s6_ok {
        passed_count += 1;
    }

    let pass_rate = passed_count as f64 / total_scenarios as f64;
    ShadowRolloutReport {
        candidate_version: version,
        generator_source: source_name.to_string(),
        c_abi_passed,
        c_abi_panics,
        c_abi_avg_us,
        scenarios_passed: passed_count,
        scenarios_total: total_scenarios,
        pass_rate,
        ghost_trajectory,
        ghost_final_drift,
        ghost_reached_goal,
    }
}
