use gravity_drift_core::{ShipPhase, SimController};
use std::path::PathBuf;
use std::thread;
use std::time::Duration;

fn main() -> Result<(), String> {
    let runtime_dir = PathBuf::from(".gravity_drift_cli_runtime");
    println!("=== Unexpected Gravity Drift (Headless Smoke Test) ===");
    println!("  Seeding nav_controller v1 (zero-G)...");

    let mut sim = SimController::new(runtime_dir, true)?;
    let mut last_phase = ShipPhase::Nominal;

    for tick in 0..1200 {
        sim.step(1.0 / 30.0)?;
        let snap = sim.snapshot();

        if snap.phase != last_phase {
            println!(
                "  [t={:5.2}s | v{} | drift={:5.1}u | c_abi={:5.1}µs] {:?} -> {}",
                snap.sim_time,
                snap.cell_version,
                snap.ship.drift,
                snap.last_c_abi_us,
                snap.phase,
                snap.status_banner
            );
            if snap.phase == ShipPhase::ShadowTesting {
                println!(
                    "      Ghost trajectory: {} pts | Shadow Pass Rate: {:.0}% ({}/{})",
                    snap.shadow_trajectory.len(),
                    snap.shadow_pass_rate.unwrap_or(0.0) * 100.0,
                    snap.shadow_scenarios_passed,
                    snap.shadow_scenarios_total
                );
            }
            last_phase = snap.phase;
        }

        if snap.phase == ShipPhase::GoalReached {
            println!(
                "\n=== Smoke Test PASSED in {} ticks (v{} active, hot_swaps={}, max_drift={:.1}u) ===",
                tick, snap.cell_version, snap.hot_swap_count, snap.ship.max_drift
            );
            return Ok(());
        }

        if snap.phase == ShipPhase::Quarantined || snap.phase == ShipPhase::Synthesizing {
            thread::sleep(Duration::from_millis(25));
        }
    }

    Err("Smoke test timed out before reaching goal".to_string())
}
