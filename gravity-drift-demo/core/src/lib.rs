pub mod ffi;
pub mod nav_cell;
pub mod physics;
pub mod repair;

use crate::nav_cell::{
    NavInput, NavOutput, NAIVE_V1_NAV_LOGIC, NAV_CELL_INTENT, NAV_CELL_ROLE, NAV_CELL_SIGNATURE,
};
use crate::physics::{
    integrate_ship_step, GravityWell, ShipState, Vec3, DEFAULT_GOAL, DEFAULT_START,
    DRIFT_THRESHOLD, GOAL_CAPTURE_RADIUS, WORLD_HEIGHT, WORLD_WIDTH,
};
use crate::repair::{run_background_repair, RepairArtifact, RepairJob, ShadowRolloutReport};
use neural_invoke::bus::PipelineStage;
use neural_invoke::memory::{CellRecord, NeuronMemory};
use neural_invoke::meta::{
    attempt_hot_swap_with_source, wrap_and_compile, CellGuardStatus, HotSwapOutcome,
};
use neural_invoke::signal::{Intent, Signal, Trace};
use neural_invoke::NeuralRuntime;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;

/// High-level phase of the spacecraft and self-healing pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShipPhase {
    Nominal,
    DriftAlert,
    Quarantined,
    Synthesizing,
    ShadowTesting,
    Adapted,
    GoalReached,
}

impl ShipPhase {
    pub fn as_str(self) -> &'static str {
        match self {
            ShipPhase::Nominal => "NOMINAL",
            ShipPhase::DriftAlert => "DRIFT ALERT",
            ShipPhase::Quarantined => "QUARANTINED",
            ShipPhase::Synthesizing => "META-CELL v2",
            ShipPhase::ShadowTesting => "SHADOW TEST",
            ShipPhase::Adapted => "ADAPTED (v2)",
            ShipPhase::GoalReached => "GOAL REACHED",
        }
    }
}

/// Visual state for each of the 4 Meta-Cell pipeline stages shown in the HUD.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineStageView {
    pub id: String,
    pub label: String,
    /// One of: "idle", "active", "done", "alert"
    pub state: String,
    pub detail: String,
}

/// Complete, renderer-agnostic state snapshot serialized over C-ABI to `thengine` (2D or 3D).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimSnapshot {
    pub world_width: f64,
    pub world_height: f64,
    pub sim_time: f64,
    pub time_scale: f64,
    pub paused: bool,
    pub attract_mode: bool,
    pub cycle_number: u32,

    pub phase: ShipPhase,
    pub phase_label: String,
    pub status_banner: String,

    pub start: Vec3,
    pub goal: Vec3,
    pub drift_threshold: f64,
    pub ship: ShipState,
    pub trail: Vec<Vec3>,
    pub wells: Vec<GravityWell>,

    /// Ghost trajectory shown during `ShadowTesting` (and briefly fading after swap).
    pub shadow_trajectory: Vec<Vec3>,
    /// Normalized [0..1] animation progress of the ghost craft along `shadow_trajectory`.
    pub shadow_progress: f64,
    pub shadow_pass_rate: Option<f64>,
    pub shadow_scenarios_passed: usize,
    pub shadow_scenarios_total: usize,

    pub cell_id: String,
    pub cell_role: String,
    pub cell_version: u32,
    pub initial_version: u32,
    pub meta_guard_status: String,
    pub generator_source: Option<String>,
    pub last_c_abi_us: f64,
    pub hot_swap_count: u32,
    /// Monotonically incremented whenever a hot-swap occurs (lets View trigger shockwave/particles).
    pub hot_swap_event_seq: u32,
    /// Monotonically incremented whenever a gravity well is injected (lets View trigger WarpGrid implosion).
    pub well_inject_event_seq: u32,

    pub pipeline: Vec<PipelineStageView>,
}

/// Main simulation & `neural-invoke` controller (Model/Controller).
/// Completely independent of `thengine` / SDL3.
pub struct SimController {
    runtime_dir: PathBuf,
    engine: NeuralRuntime,
    stage: PipelineStage,
    cell_id: String,

    start: Vec3,
    goal: Vec3,
    ship: ShipState,
    trail: Vec<Vec3>,
    trail_accum: f64,
    wells: Vec<GravityWell>,
    next_well_id: u32,

    phase: ShipPhase,
    status_banner: String,
    sim_time: f64,
    time_scale: f64,
    paused: bool,
    attract_mode: bool,
    attract_well_injected: bool,
    cycle_number: u32,
    goal_hold_timer: f64,

    observed_inputs: Vec<Signal>,
    last_c_abi_us: f64,
    hot_swap_count: u32,
    hot_swap_event_seq: u32,
    well_inject_event_seq: u32,
    generator_source: Option<String>,

    /// Background repair receiver while Meta-Cell is compiling/testing v2.
    repair_rx: Option<mpsc::Receiver<Result<RepairArtifact, String>>>,
    /// Completed artifact waiting for the visual shadow-test preview window to finish.
    pending_swap: Option<RepairArtifact>,
    shadow_preview_timer: f64,
    shadow_preview_duration: f64,
    last_shadow_report: Option<ShadowRolloutReport>,
    quarantine_hold_timer: f64,
    repair_cooldown_timer: f64,
    use_llm: bool,

    pipeline: Vec<PipelineStageView>,
}

fn ensure_offline_cargo_lock(runtime_dir: &Path) {
    let target_lock = runtime_dir.join("Cargo.lock");
    if target_lock.exists() {
        return;
    }
    let _ = fs::create_dir_all(runtime_dir);
    let candidates = [
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.lock"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../Cargo.lock"),
    ];
    for cand in candidates {
        if cand.exists() && fs::copy(&cand, &target_lock).is_ok() {
            return;
        }
    }
}

impl SimController {
    /// Creates a new simulation controller, compiling and seeding `nav_controller` v1 into `runtime_dir`.
    pub fn new(runtime_dir: PathBuf, attract_mode: bool) -> Result<Self, String> {
        let mut ctrl = Self::init_fresh(runtime_dir, attract_mode, 1)?;
        ctrl.status_banner = if attract_mode {
            "ATTRACT MODE: Zero-G nav_controller v1 cruising toward goal".to_string()
        } else {
            "INTERACTIVE: Click field or press SPACE to inject a Gravity Well".to_string()
        };
        Ok(ctrl)
    }

    fn init_fresh(
        runtime_dir: PathBuf,
        attract_mode: bool,
        cycle_number: u32,
    ) -> Result<Self, String> {
        if runtime_dir.exists() {
            let _ = fs::remove_dir_all(&runtime_dir);
        }
        fs::create_dir_all(&runtime_dir)
            .map_err(|e| format!("Failed to create runtime dir {}: {e}", runtime_dir.display()))?;
        ensure_offline_cargo_lock(&runtime_dir);

        let mut engine = NeuralRuntime::new(&runtime_dir)?;
        let cell_id = NeuronMemory::compute_cell_id(NAV_CELL_INTENT, NAV_CELL_SIGNATURE);

        let (v1_so, v1_src) =
            wrap_and_compile(&engine, &cell_id, NAV_CELL_ROLE, 1, NAIVE_V1_NAV_LOGIC)?;
        engine
            .runtime
            .preload(&cell_id, 1, &v1_so)
            .map_err(|e| e.to_string())?;
        engine.memory.upsert(CellRecord {
            id: cell_id.clone(),
            intent: NAV_CELL_INTENT.to_string(),
            signature: NAV_CELL_SIGNATURE.to_string(),
            source_code: v1_src,
            so_path: v1_so.to_string_lossy().to_string(),
            version: 1,
            invocations: 0,
            failures: 0,
            error_history: Vec::new(),
            next_cells: HashMap::new(),
        });
        engine.flush_memory()?;

        let stage = PipelineStage::new(NAV_CELL_ROLE, NAV_CELL_INTENT, NAV_CELL_SIGNATURE);
        let ship = ShipState::initial(DEFAULT_START, DEFAULT_GOAL);
        let trail = vec![ship.pos];

        Ok(Self {
            runtime_dir,
            engine,
            stage,
            cell_id,
            start: DEFAULT_START,
            goal: DEFAULT_GOAL,
            ship,
            trail,
            trail_accum: 0.0,
            wells: Vec::new(),
            next_well_id: 1,
            phase: ShipPhase::Nominal,
            status_banner: "Zero-G nav_controller v1 cruising on ideal corridor".to_string(),
            sim_time: 0.0,
            time_scale: 1.0,
            paused: false,
            attract_mode,
            attract_well_injected: false,
            cycle_number,
            goal_hold_timer: 0.0,
            observed_inputs: Vec::new(),
            last_c_abi_us: 0.0,
            hot_swap_count: 0,
            hot_swap_event_seq: 0,
            well_inject_event_seq: 0,
            generator_source: None,
            repair_rx: None,
            pending_swap: None,
            shadow_preview_timer: 0.0,
            shadow_preview_duration: 1.45,
            last_shadow_report: None,
            quarantine_hold_timer: 0.0,
            repair_cooldown_timer: 0.0,
            use_llm: true,
            pipeline: Self::initial_pipeline(),
        })
    }

    fn initial_pipeline() -> Vec<PipelineStageView> {
        vec![
            PipelineStageView {
                id: "quarantine".to_string(),
                label: "1. Quarantine v1".to_string(),
                state: "idle".to_string(),
                detail: "Monitoring drift".to_string(),
            },
            PipelineStageView {
                id: "synth".to_string(),
                label: "2. Meta-Cell v2".to_string(),
                state: "idle".to_string(),
                detail: "Standby".to_string(),
            },
            PipelineStageView {
                id: "shadow".to_string(),
                label: "3. Shadow Test".to_string(),
                state: "idle".to_string(),
                detail: "Waiting".to_string(),
            },
            PipelineStageView {
                id: "swap".to_string(),
                label: "4. Hot-Swap".to_string(),
                state: "idle".to_string(),
                detail: "v1 active".to_string(),
            },
        ]
    }

    fn set_pipeline(&mut self, id: &str, state: &str, detail: impl Into<String>) {
        if let Some(s) = self.pipeline.iter_mut().find(|p| p.id == id) {
            s.state = state.to_string();
            s.detail = detail.into();
        }
    }

    /// Resets the simulation back to clean `v1` at `start` (re-seeding v1 cell).
    pub fn reset(&mut self, keep_attract: bool) -> Result<(), String> {
        let next_cycle = self.cycle_number + 1;
        let fresh = Self::init_fresh(self.runtime_dir.clone(), keep_attract, next_cycle)?;
        *self = fresh;
        Ok(())
    }

    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
    }

    pub fn set_use_llm(&mut self, enabled: bool) {
        self.use_llm = enabled;
    }

    pub fn set_attract_mode(&mut self, enabled: bool) {
        self.attract_mode = enabled;
        if enabled {
            self.status_banner = "ATTRACT MODE ENABLED".to_string();
        } else {
            self.status_banner =
                "INTERACTIVE MODE: Click field or press SPACE to inject Gravity Well".to_string();
        }
    }

    pub fn clear_wells(&mut self) {
        self.wells.clear();
        self.status_banner = "Gravity wells cleared".to_string();
    }

    /// Injects a gravity well at a specific 3D coordinate.
    pub fn inject_well(&mut self, pos: Vec3, mass: f64, radius: f64) {
        let well = GravityWell::new(self.next_well_id, pos, mass, radius);
        self.next_well_id += 1;
        self.wells.push(well);
        self.well_inject_event_seq = self.well_inject_event_seq.wrapping_add(1);
        self.status_banner = format!(
            "GRAVITY ANOMALY INJECTED at ({:.0}, {:.0})",
            pos.x, pos.y
        );
    }

    /// Injects a well at a dramatic, well-balanced position ahead of the ship's current location.
    pub fn inject_well_auto(&mut self) {
        let ahead_x = (self.ship.pos.x + 185.0).clamp(320.0, WORLD_WIDTH - 240.0);
        // Alternate north/south of the corridor for visual variety.
        let sign = if self.wells.len() % 2 == 0 { -1.0 } else { 1.0 };
        let offset_y = sign * 135.0;
        let pos = Vec3::new(
            ahead_x,
            (DEFAULT_START.y + offset_y).clamp(110.0, WORLD_HEIGHT - 110.0),
            0.0,
        );
        self.inject_well(pos, 4_600_000.0, 32.0);
    }

    /// Advances simulation by `raw_dt` seconds (clamped for stability).
    pub fn step(&mut self, raw_dt: f64) -> Result<(), String> {
        if self.paused {
            return Ok(());
        }
        let real_dt = raw_dt.clamp(0.001, 0.05);

        // Age existing gravity wells for spawn animations.
        for well in &mut self.wells {
            well.age_secs += real_dt;
        }
        if self.repair_cooldown_timer > 0.0 {
            self.repair_cooldown_timer = (self.repair_cooldown_timer - real_dt).max(0.0);
        }

        // Attract-mode choreography: inject a well once the ship has established a clean straight line.
        if self.attract_mode
            && !self.attract_well_injected
            && self.wells.is_empty()
            && self.sim_time >= 1.55
            && self.phase == ShipPhase::Nominal
        {
            self.attract_well_injected = true;
            self.inject_well_auto();
        }

        // Handle post-goal hold & auto-restart in attract mode.
        if self.phase == ShipPhase::GoalReached {
            self.goal_hold_timer += real_dt;
            if self.attract_mode && self.goal_hold_timer >= 2.6 {
                self.reset(true)?;
            }
            return Ok(());
        }

        // Advance Meta-Cell state machine (non-blocking poll of background thread + shadow preview).
        self.poll_repair_pipeline(real_dt)?;

        // Apply tactical bullet-time slow-mo during quarantine / synthesis / shadow testing
        // so the spacecraft never falls into the gravity well core before Hot-Swap completes.
        self.time_scale = match self.phase {
            ShipPhase::Quarantined => 0.12,
            ShipPhase::Synthesizing => 0.05,
            ShipPhase::ShadowTesting => 0.10,
            _ => 1.0,
        };
        let dt = real_dt * self.time_scale;
        self.sim_time += dt;

        // 1. Build navigation telemetry signal and invoke active `nav_controller` .so on Hot Path.
        let nav_in = NavInput::from_kinematics(
            self.ship.pos,
            self.ship.vel,
            self.start,
            self.goal,
            self.ship.measured_accel,
            self.ship.drift,
        );
        let payload = serde_json::to_string(&nav_in)
            .map_err(|e| format!("Failed to serialize NavInput: {e}"))?;
        let mut sig = Signal::new(Intent::Query, payload, 0.85, "sim_tick");

        if self.observed_inputs.len() < 12 {
            self.observed_inputs.push(sig.clone());
        } else {
            self.observed_inputs.remove(0);
            self.observed_inputs.push(sig.clone());
        }

        let report = self.engine.dispatch_stage(&self.stage, &mut sig)?;
        self.last_c_abi_us = report.exec_elapsed.as_secs_f64() * 1_000_000.0;

        let cmd_thrust = if report.recovered_from_panic {
            Vec3::ZERO
        } else {
            serde_json::from_str::<NavOutput>(&sig.payload)
                .map(|o| o.thrust_vec())
                .unwrap_or(Vec3::ZERO)
        };

        // 2. Step 3D-compatible Newtonian physics.
        integrate_ship_step(
            &mut self.ship,
            cmd_thrust,
            &self.wells,
            self.start,
            self.goal,
            dt,
        );

        // Record trail at fixed spacing for crisp polylines.
        self.trail_accum += dt;
        if self.trail_accum >= 0.045 {
            self.trail_accum = 0.0;
            self.trail.push(self.ship.pos);
            if self.trail.len() > 420 {
                self.trail.remove(0);
            }
        }

        // 3. Check goal capture.
        if self.ship.dist_to_goal <= GOAL_CAPTURE_RADIUS {
            self.phase = ShipPhase::GoalReached;
            self.goal_hold_timer = 0.0;
            self.status_banner = if self.current_version() > 1 {
                format!(
                    "GOAL REACHED - Adapted v{} compensated gravity (max drift {:.1}u)",
                    self.current_version(),
                    self.ship.max_drift
                )
            } else {
                "GOAL REACHED - Nominal zero-G transit".to_string()
            };
            return Ok(());
        }

        // 4. Drift threshold detection -> trigger 4-stage Meta-Cell self-repair if still on v1.
        let active_ver = self.current_version();
        if active_ver == 1
            && self.repair_rx.is_none()
            && self.pending_swap.is_none()
            && self.repair_cooldown_timer <= 0.0
        {
            if self.ship.drift >= DRIFT_THRESHOLD {
                self.trigger_quarantine_and_repair()?;
            } else if self.ship.drift >= DRIFT_THRESHOLD * 0.45 && self.phase == ShipPhase::Nominal
            {
                self.phase = ShipPhase::DriftAlert;
                self.status_banner = format!(
                    "DRIFT ALERT: {:.1}u / {:.0}u - Unexpected gravity detected",
                    self.ship.drift, DRIFT_THRESHOLD
                );
            }
        }

        Ok(())
    }

    fn trigger_quarantine_and_repair(&mut self) -> Result<(), String> {
        let live_ver = self.current_version();

        // Step 1: Record negative episodic trace & mark v1 failing/quarantined in MetaGuard.
        self.engine.bus.record(Trace::new(
            self.cell_id.clone(),
            format!(
                "QUARANTINE: drift={:.1}u > {:.1}u | meas_accel=[{:.1},{:.1},{:.1}]",
                self.ship.drift,
                DRIFT_THRESHOLD,
                self.ship.measured_accel.x,
                self.ship.measured_accel.y,
                self.ship.measured_accel.z
            ),
            -0.60,
        ));
        // Trigger MetaGuard failure count so guard status reflects quarantine/remediation.
        for _ in 0..3 {
            self.engine.meta_guard.record_failure(&self.cell_id);
        }
        let _ = self.engine.flush_memory();

        self.phase = ShipPhase::Quarantined;
        self.quarantine_hold_timer = 0.0;
        self.status_banner = format!(
            "v{} QUARANTINED (drift {:.1}u > {:.0}u) - Launching Meta-Cell repair",
            live_ver, self.ship.drift, DRIFT_THRESHOLD
        );

        self.pipeline = Self::initial_pipeline();
        self.set_pipeline(
            "quarantine",
            "alert",
            format!("v{live_ver} drift {:.1}u -> Quarantined", self.ship.drift),
        );
        self.set_pipeline("synth", "active", "Synthesizing gravity-aware v2...");

        // Spawn background thread for Cold Path synthesis + compilation + shadow rollout.
        let job = RepairJob {
            runtime_dir: self.runtime_dir.clone(),
            cell_id: self.cell_id.clone(),
            live_version: live_ver,
            next_version: live_ver + 1,
            ship_snapshot: self.ship.clone(),
            wells: self.wells.clone(),
            start: self.start,
            goal: self.goal,
            traces: self.engine.bus.traces().to_vec(),
            observed_inputs: self.observed_inputs.clone(),
            use_llm: self.use_llm,
        };

        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let res = run_background_repair(job);
            let _ = tx.send(res);
        });
        self.repair_rx = Some(rx);
        Ok(())
    }

    fn poll_repair_pipeline(&mut self, real_dt: f64) -> Result<(), String> {
        if self.phase == ShipPhase::Quarantined {
            self.quarantine_hold_timer += real_dt;
            if self.quarantine_hold_timer >= 0.45 {
                self.phase = ShipPhase::Synthesizing;
                self.status_banner = "META-CELL REPAIR: Synthesizing adaptive nav_controller v2...".to_string();
            }
        }

        // Poll background worker for completed compilation + shadow rollout.
        if let Some(rx) = &self.repair_rx {
            match rx.try_recv() {
                Ok(Ok(artifact)) => {
                    self.repair_rx = None;
                    let rep = artifact.report.clone();
                    self.set_pipeline("quarantine", "done", "v1 quarantined");
                    self.set_pipeline(
                        "synth",
                        "done",
                        format!("v{} via {}", artifact.new_version, artifact.source.as_str()),
                    );
                    self.set_pipeline(
                        "shadow",
                        "active",
                        format!(
                            "Pass {:.0}% ({}/{}) | {:.1} us",
                            rep.pass_rate * 100.0,
                            rep.scenarios_passed,
                            rep.scenarios_total,
                            rep.c_abi_avg_us
                        ),
                    );
                    self.last_shadow_report = Some(rep);
                    self.pending_swap = Some(artifact);
                    self.shadow_preview_timer = 0.0;
                    self.phase = ShipPhase::ShadowTesting;
                    self.status_banner =
                        "SHADOW TEST: Verifying v2 ghost trajectory before hot-swap...".to_string();
                }
                Ok(Err(_err)) => {
                    self.repair_rx = None;
                    self.repair_cooldown_timer = 3.5;
                    self.phase = ShipPhase::Quarantined;
                    self.set_pipeline("quarantine", "alert", "v1 quarantined (cooldown)");
                    self.set_pipeline("shadow", "alert", "REJECTED (gravity > max thrust)");
                    self.status_banner =
                        "SHADOW GATE REJECTED v2: Gravity well exceeds max thrust - Cooldown 3.5s ([C] Clear / [F1] Reset)"
                            .to_string();
                }
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.repair_rx = None;
                    self.phase = ShipPhase::DriftAlert;
                }
            }
        }

        // Animate the ghost trajectory preview before executing the live Hot-Swap.
        if self.phase == ShipPhase::ShadowTesting {
            self.shadow_preview_timer += real_dt;
            if self.shadow_preview_timer >= self.shadow_preview_duration {
                if let Some(artifact) = self.pending_swap.take() {
                    self.execute_hot_swap(artifact)?;
                }
            }
        }

        Ok(())
    }

    fn execute_hot_swap(&mut self, artifact: RepairArtifact) -> Result<(), String> {
        // Clear quarantine so `attempt_hot_swap_with_source` can promote the verified v2 candidate.
        self.engine.meta_guard.reset_quarantine(&self.cell_id);

        let outcome = attempt_hot_swap_with_source(
            &mut self.engine,
            &self.cell_id,
            NAV_CELL_ROLE,
            NAV_CELL_INTENT,
            NAV_CELL_SIGNATURE,
            artifact.new_version,
            &artifact.so_path,
            &artifact.src_code,
            &artifact.shadow_inputs,
            800.0,
            Some(artifact.source),
        )?;

        match outcome {
            HotSwapOutcome::Swapped {
                old_version,
                new_version,
                ..
            } => {
                self.hot_swap_count += 1;
                self.hot_swap_event_seq = self.hot_swap_event_seq.wrapping_add(1);
                self.generator_source = Some(artifact.source.as_str().to_string());
                self.phase = ShipPhase::Adapted;

                self.set_pipeline(
                    "shadow",
                    "done",
                    format!(
                        "Pass {:.0}% ({}/{})",
                        artifact.report.pass_rate * 100.0,
                        artifact.report.scenarios_passed,
                        artifact.report.scenarios_total
                    ),
                );
                self.set_pipeline(
                    "swap",
                    "done",
                    format!("v{old_version} -> v{new_version} LIVE"),
                );
                self.status_banner = format!(
                    "HOT-SWAP COMPLETE: nav_controller v{old_version} -> v{new_version} ({}) - Compensating gravity!",
                    artifact.source.as_str()
                );
                let _ = self.engine.flush_memory();
                Ok(())
            }
            HotSwapOutcome::RolledBack { reason, .. } => {
                self.phase = ShipPhase::DriftAlert;
                self.status_banner = format!("Hot-Swap rolled back: {reason}");
                Ok(())
            }
        }
    }

    pub fn current_version(&self) -> u32 {
        self.engine
            .memory
            .get(&self.cell_id)
            .map(|r| r.version)
            .unwrap_or(1)
    }

    fn format_meta_guard_status(&self) -> String {
        if let Some(rec) = self.engine.meta_guard.cells.get(&self.cell_id) {
            if rec.status == CellGuardStatus::Quarantine {
                return format!("QUARANTINE (fails={})", rec.consecutive_failures);
            }
            if let Some(prob) = &rec.probation {
                return format!(
                    "PROBATION ({} runs left)",
                    prob.remaining_runs
                );
            }
        }
        "ACTIVE".to_string()
    }

    /// Produces a complete, renderer-agnostic snapshot for the View layer (2D or 3D).
    pub fn snapshot(&self) -> SimSnapshot {
        let (shadow_trajectory, shadow_pass_rate, s_pass, s_tot) =
            if let Some(rep) = &self.last_shadow_report {
                let traj = if self.phase == ShipPhase::ShadowTesting
                    || self.phase == ShipPhase::Adapted
                {
                    rep.ghost_trajectory.clone()
                } else {
                    Vec::new()
                };
                (
                    traj,
                    Some(rep.pass_rate),
                    rep.scenarios_passed,
                    rep.scenarios_total,
                )
            } else {
                (Vec::new(), None, 0, 0)
            };

        let shadow_progress = if self.phase == ShipPhase::ShadowTesting {
            (self.shadow_preview_timer / self.shadow_preview_duration).clamp(0.0, 1.0)
        } else if self.phase == ShipPhase::Adapted || self.phase == ShipPhase::GoalReached {
            1.0
        } else {
            0.0
        };

        SimSnapshot {
            world_width: WORLD_WIDTH,
            world_height: WORLD_HEIGHT,
            sim_time: self.sim_time,
            time_scale: self.time_scale,
            paused: self.paused,
            attract_mode: self.attract_mode,
            cycle_number: self.cycle_number,
            phase: self.phase,
            phase_label: self.phase.as_str().to_string(),
            status_banner: self.status_banner.clone(),
            start: self.start,
            goal: self.goal,
            drift_threshold: DRIFT_THRESHOLD,
            ship: self.ship.clone(),
            trail: self.trail.clone(),
            wells: self.wells.clone(),
            shadow_trajectory,
            shadow_progress,
            shadow_pass_rate,
            shadow_scenarios_passed: s_pass,
            shadow_scenarios_total: s_tot,
            cell_id: self.cell_id.clone(),
            cell_role: NAV_CELL_ROLE.to_string(),
            cell_version: self.current_version(),
            initial_version: 1,
            meta_guard_status: self.format_meta_guard_status(),
            generator_source: self.generator_source.clone(),
            last_c_abi_us: self.last_c_abi_us,
            hot_swap_count: self.hot_swap_count,
            hot_swap_event_seq: self.hot_swap_event_seq,
            well_inject_event_seq: self.well_inject_event_seq,
            pipeline: self.pipeline.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    fn temp_runtime_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("gravity_drift_test_{tag}_{nanos}"))
    }

    #[test]
    fn zero_gravity_v1_reaches_goal_straight() {
        let dir = temp_runtime_dir("zero_g");
        let mut sim = SimController::new(dir.clone(), false).expect("init sim");

        for _ in 0..400 {
            sim.step(1.0 / 30.0).expect("step");
            if sim.phase == ShipPhase::GoalReached {
                break;
            }
        }
        let snap = sim.snapshot();
        assert_eq!(snap.phase, ShipPhase::GoalReached);
        assert_eq!(snap.cell_version, 1);
        assert!(snap.ship.max_drift < 2.0, "max_drift={}", snap.ship.max_drift);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn gravity_well_triggers_full_self_heal_and_reaches_goal() {
        let dir = temp_runtime_dir("self_heal");
        let mut sim = SimController::new(dir.clone(), true).expect("init sim");
        // Keep unit test fast and deterministic even when a local LLM server is active on :8080.
        sim.set_use_llm(false);

        let mut saw_shadow_ghost = false;
        for _ in 0..900 {
            sim.step(1.0 / 30.0).expect("step");
            let snap = sim.snapshot();
            if snap.phase == ShipPhase::ShadowTesting && !snap.shadow_trajectory.is_empty() {
                saw_shadow_ghost = true;
            }
            if snap.phase == ShipPhase::GoalReached {
                break;
            }
            if snap.phase == ShipPhase::Quarantined || snap.phase == ShipPhase::Synthesizing {
                thread::sleep(Duration::from_millis(25));
            }
        }

        let snap = sim.snapshot();
        assert!(saw_shadow_ghost, "expected visible ghost trajectory during shadow test");
        assert!(snap.cell_version >= 2, "expected hot-swap to v2+, got v{}", snap.cell_version);
        assert_eq!(snap.hot_swap_count, 1);
        assert!(snap.shadow_pass_rate.unwrap_or(0.0) >= 0.8);
        assert_eq!(snap.phase, ShipPhase::GoalReached);

        let _ = fs::remove_dir_all(&dir);
    }
}
