use neural_invoke::bus::{demo_cells, PipelineStage, SignalBus};
use neural_invoke::signal::{Intent, Signal};
use neural_invoke::NeuralRuntime;
use std::time::Duration;

fn main() {
    if let Err(err) = run_demo() {
        eprintln!("\n[ERROR] {err}");
        std::process::exit(1);
    }
}

fn run_demo() -> Result<(), String> {
    let mut engine = NeuralRuntime::new(".neural_invoke")?;

    println!("=== neural-invoke v0.3b: Dynamic Intent DAG + Confidence Decay Demo ===\n");
    println!(
        "[Startup] Loaded {} persisted episodic trace(s) from {:?}\n",
        engine.bus.traces().len(),
        engine.bus.path()
    );

    let stage_a = demo_cells::optimizer_stage();
    let stage_b = demo_cells::critique_stage();
    let stage_c = demo_cells::synthesize_stage();
    let stage_r = demo_cells::remediate_stage();

    println!("[Setup] Ensuring 4 compiled DAG cells (optimizer -> critique -> synthesize | remediate)...");
    let rec_a = engine.ensure_cell_source(
        &stage_a.intent,
        &stage_a.signature,
        demo_cells::OPTIMIZER_CELL_RS,
    )?;
    let rec_b = engine.ensure_cell_source(
        &stage_b.intent,
        &stage_b.signature,
        demo_cells::CRITIQUE_CELL_RS,
    )?;
    let rec_c = engine.ensure_cell_source(
        &stage_c.intent,
        &stage_c.signature,
        demo_cells::SYNTHESIZE_CELL_RS,
    )?;
    let rec_r = engine.ensure_cell_source(
        &stage_r.intent,
        &stage_r.signature,
        demo_cells::REMEDIATE_CELL_RS,
    )?;
    println!(
        "  A (optimizer)  : {} (v{})\n  B (critique)   : {} (v{})\n  C (synthesize) : {} (v{})\n  R (remediate)  : {} (v{})\n",
        rec_a.id, rec_a.version, rec_b.id, rec_b.version, rec_c.id, rec_c.version, rec_r.id, rec_r.version
    );

    let dag = demo_cells::perspective_dag();
    let input_payload = "task:optimize_query_plan";

    // Use a fresh in-memory bus for deterministic branch walkthrough [1..4],
    // while engine.bus persists episodic traces to .neural_invoke/traces.jsonl.
    let mut demo_bus = SignalBus::new();

    // 1. Clean DAG run -> Optimization routes to `synthesize`
    println!("[1/5] Clean DAG run (Optimization -> synthesize)...");
    let res_clean = demo_bus.dispatch_graph(
        &mut engine,
        &dag,
        Signal::new(Intent::Optimization, input_payload, 0.75, "cli_demo"),
    )?;
    print_dag_summary(&res_clean, demo_bus.traces().len());

    // 2. Panic (-99) resilience -> records negative Trace (delta < -0.2)
    let panic_stage = PipelineStage::new(
        "faulty_probe",
        "Return Signal unchanged without panicking; guard against empty input",
        demo_cells::SIGNAL_SIGNATURE,
    );
    let faulty_src = r#"use serde_json::Value;
pub fn run(_input: Value) -> Result<Value, String> {
    let empty: Vec<u8> = Vec::new();
    let _ = empty[0];
    Ok(Value::Null)
}
"#;
    let rec_p = engine.seed_cell_source(&panic_stage.intent, &panic_stage.signature, faulty_src)?;
    println!(
        "[2/5] Dispatching panicking cell {} (v{}) through SignalBus (-99 resilience)...",
        rec_p.id, rec_p.version
    );
    let mut probe_sig = Signal::new(Intent::Query, "health_probe", 0.80, "cli_demo");
    let probe_rep = demo_bus.dispatch_stage(&mut engine, &panic_stage, &mut probe_sig)?;
    let latest_trace = demo_bus.traces().last().expect("bus must record trace");
    // Also persist the panic trace into engine.bus for cross-restart episodic memory.
    engine.bus.record(latest_trace.clone());
    println!(
        "  recovered_from_panic : {}\n  recorded_trace       : delta={:+.2}, action=\"{}\"\n",
        probe_rep.recovered_from_panic, latest_trace.confidence_delta, latest_trace.action
    );

    // 3. Post-panic DAG run -> critique flips Optimization -> Correction, DAG routes to `remediate`
    println!("[3/5] Post-panic DAG run (Correction -> remediate fallback branch)...");
    let res_remediate = demo_bus.dispatch_graph(
        &mut engine,
        &dag,
        Signal::new(Intent::Optimization, input_payload, 0.75, "cli_demo"),
    )?;
    print_dag_summary(&res_remediate, demo_bus.traces().len());

    // 4. Confidence decay recovery -> clean/remediated runs fade old panic until DAG returns to `synthesize`
    println!("[4/5] Confidence decay recovery (running follow-up cycles until old -99 fades)...");
    let mut recovered_cycle = 0usize;
    let mut res_recovered = None;
    for cycle in 1..=5 {
        let r = demo_bus.dispatch_graph(
            &mut engine,
            &dag,
            Signal::new(Intent::Optimization, input_payload, 0.75, "cli_demo"),
        )?;
        let leaf = &r.stages.last().unwrap().stage_name;
        println!(
            "  cycle {cycle}: intent={:?}, leaf={leaf}, confidence={:.2}",
            r.signal.intent, r.signal.confidence
        );
        if r.signal.intent == Intent::Optimization && leaf == "synthesize" {
            recovered_cycle = cycle;
            res_recovered = Some(r);
            break;
        }
    }
    println!();

    // 5. Warm 3-cell inline DAG benchmark (100 single-threaded runs)
    let iters = 100usize;
    let mut c_abi_samples = Vec::with_capacity(iters);
    let mut total_samples = Vec::with_capacity(iters);
    let mut bench_bus = SignalBus::new();

    let _ = bench_bus.dispatch_graph(
        &mut engine,
        &dag,
        Signal::new(Intent::Optimization, input_payload, 0.75, "bench"),
    )?;

    for _ in 0..iters {
        bench_bus.clear();
        let r = bench_bus.dispatch_graph(
            &mut engine,
            &dag,
            Signal::new(Intent::Optimization, input_payload, 0.75, "bench"),
        )?;
        c_abi_samples.push(r.total_c_abi_elapsed);
        total_samples.push(r.total_elapsed);
    }
    c_abi_samples.sort();
    total_samples.sort();

    let min_c_abi = c_abi_samples[0];
    let med_c_abi = c_abi_samples[iters / 2];
    let min_total = total_samples[0];
    let med_total = total_samples[iters / 2];

    println!("[5/5] Warm 3-cell inline DAG benchmark ({iters} single-threaded runs):");
    println!(
        "  3x C-ABI sum : min = {:.2?}, median = {:.2?}",
        min_c_abi, med_c_abi
    );
    println!(
        "  Total inline : min = {:.2?}, median = {:.2?}\n",
        min_total, med_total
    );

    // Verification checklist
    let opt_branch_ok = res_clean.stages[2].stage_name == "synthesize"
        && res_clean.signal.intent == Intent::Optimization;
    let corr_branch_ok = res_remediate.stages[2].stage_name == "remediate"
        && res_remediate.signal.intent == Intent::Correction;
    let decay_recovery_ok = res_recovered.is_some();
    let fast_dag = med_total <= Duration::from_micros(45);
    let panic_survived = probe_rep.recovered_from_panic;

    println!("=== v0.3b Verification Checklist ===");
    println!("  [{}] Optimization intent routed to `synthesize`", mark(opt_branch_ok));
    println!("  [{}] Correction intent routed to `remediate` fallback branch", mark(corr_branch_ok));
    println!(
        "  [{}] Confidence decay recovered back to `Optimization -> synthesize` (in {} follow-up cycle(s))",
        mark(decay_recovery_ok),
        recovered_cycle
    );
    println!(
        "  [{}] Warm 3-cell inline DAG stays in microseconds (median total: {:.2?}, c_abi: {:.2?})",
        mark(fast_dag),
        med_total,
        med_c_abi
    );
    println!("  [{}] Cell panic (-99) survived without crashing SignalBus", mark(panic_survived));

    engine.flush_memory()?;
    Ok(())
}

fn print_dag_summary(res: &neural_invoke::bus::ChainResult, bus_traces: usize) {
    let route: Vec<&str> = res.stages.iter().map(|s| s.stage_name.as_str()).collect();
    println!("  route            : {}", route.join(" -> "));
    println!("  final intent     : {:?}", res.signal.intent);
    println!("  final confidence : {:.2}", res.signal.confidence);
    println!("  final payload    : {}", res.signal.payload);
    println!("  bus total traces : {}", bus_traces);
    println!(
        "  latency          : c_abi={:.2?}, total={:.2?}\n",
        res.total_c_abi_elapsed, res.total_elapsed
    );
}

fn mark(ok: bool) -> char {
    if ok { 'x' } else { ' ' }
}
