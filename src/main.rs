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

    println!("=== neural-invoke v0.3a: Persistent Inline SignalBus + Meaning Protocol Demo ===\n");
    println!(
        "[Startup] Loaded {} persisted episodic trace(s) from {:?}\n",
        engine.bus.traces().len(),
        engine.bus.path()
    );

    let stage_a = demo_cells::optimizer_stage();
    let stage_b = demo_cells::critique_stage();
    let stage_c = demo_cells::synthesize_stage();

    println!("[Setup] Ensuring 3 compiled perspective cells (optimizer -> critique -> synthesize)...");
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
    println!(
        "  A (optimizer)  : {} (v{})\n  B (critique)   : {} (v{})\n  C (synthesize) : {} (v{})\n",
        rec_a.id, rec_a.version, rec_b.id, rec_b.version, rec_c.id, rec_c.version
    );

    let pipeline = vec![stage_a, stage_b, stage_c];
    // Use an isolated in-memory bus for clean-start demonstration [1/4], while engine.bus
    // persists episodic traces across process restarts in .neural_invoke/traces.jsonl.
    let mut demo_bus = SignalBus::new();

    // 1. Clean 3-cell chain (no prior failures in demo_bus)
    let input_payload = "task:optimize_query_plan";
    let signal_1 = Signal::new(Intent::Optimization, input_payload, 0.75, "cli_demo");
    println!("[1/4] Clean 3-cell chain A -> B -> C (no prior failures)...");
    let res_1 = demo_bus.dispatch_chain(&mut engine, &pipeline, signal_1)?;
    print_chain_summary(&res_1, demo_bus.traces().len());

    // 2. Panic (-99) resilience inside persistent engine.bus (triggers Self-Healing or records negative Trace)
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
        "[2/4] Dispatching panicking cell {} (v{}) through persistent SignalBus (-99 resilience)...",
        rec_p.id, rec_p.version
    );
    let mut probe_sig = Signal::new(Intent::Query, "health_probe", 0.80, "cli_demo");
    let probe_rep = engine.dispatch_stage(&panic_stage, &mut probe_sig)?;
    let latest_trace = engine.bus.traces().last().expect("bus must record trace");
    println!(
        "  recovered_from_panic : {}\n  path                 : {:?}\n  recorded_trace       : action=\"{}\", delta={:+.2}\n  persisted_bus_traces : {}\n",
        probe_rep.recovered_from_panic,
        probe_rep.path,
        latest_trace.action,
        latest_trace.confidence_delta,
        engine.bus.traces().len()
    );

    // 3. Adaptive 3-cell chain A -> B -> C with prior failure trace in persistent engine.bus memory_context
    let signal_2 = Signal::new(Intent::Optimization, input_payload, 0.75, "cli_demo");
    println!("[3/4] Adaptive 3-cell chain A -> B -> C (memory_context contains prior -99 failure)...");
    let res_2 = engine.dispatch_chain(&pipeline, signal_2)?;
    print_chain_summary(&res_2, engine.bus.traces().len());

    // 4. Warm 3-cell single-threaded benchmark (100 iterations)
    let iters = 100usize;
    let mut c_abi_samples = Vec::with_capacity(iters);
    let mut total_samples = Vec::with_capacity(iters);
    let mut bench_bus = SignalBus::new();

    // Warm up 1 iteration
    let _ = bench_bus.dispatch_chain(
        &mut engine,
        &pipeline,
        Signal::new(Intent::Optimization, input_payload, 0.75, "bench"),
    )?;

    for _ in 0..iters {
        bench_bus.clear();
        let r = bench_bus.dispatch_chain(
            &mut engine,
            &pipeline,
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

    println!("[4/4] Warm 3-cell inline SignalBus benchmark ({iters} single-threaded runs):");
    println!(
        "  3x C-ABI sum : min = {:.2?}, median = {:.2?}",
        min_c_abi, med_c_abi
    );
    println!(
        "  Total inline : min = {:.2?}, median = {:.2?}\n",
        min_total, med_total
    );

    // Verification checklist
    let diff_output = res_2.signal.payload != input_payload;
    let b_flipped_intent = res_2.signal.intent == Intent::Correction;
    let c_has_success_rate = res_2.signal.payload.contains("success_rate=");
    let fast_chain = med_total < Duration::from_micros(50);
    let all_recorded = res_2.signal.history.len() == 3 && engine.bus.traces().len() >= 4;
    let panic_survived = probe_rep.recovered_from_panic;

    println!("=== Verification Checklist ===");
    println!("  [{}] A -> B -> C output differs from initial input", mark(diff_output));
    println!("  [{}] B flipped intent Optimization -> Correction when confidence < 0.5", mark(b_flipped_intent));
    println!("  [{}] C computed success_rate from history", mark(c_has_success_rate));
    println!(
        "  [{}] Warm 3-cell chain runs in microseconds (median total: {:.2?}, c_abi: {:.2?})",
        mark(fast_chain),
        med_total,
        med_c_abi
    );
    println!("  [{}] Every cell recorded a Trace into SignalBus", mark(all_recorded));
    println!("  [{}] Cell panic (-99) survived without crashing SignalBus", mark(panic_survived));

    engine.flush_memory()?;
    Ok(())
}

fn print_chain_summary(res: &neural_invoke::bus::ChainResult, bus_traces: usize) {
    println!("  final intent     : {:?}", res.signal.intent);
    println!("  final confidence : {:.2}", res.signal.confidence);
    println!("  final payload    : {}", res.signal.payload);
    println!("  history traces   : {}", res.signal.history.len());
    println!("  bus total traces : {}", bus_traces);
    println!(
        "  latency          : c_abi={:.2?}, total={:.2?}",
        res.total_c_abi_elapsed, res.total_elapsed
    );
    for st in &res.stages {
        println!(
            "    - {:<10} c_abi={:>6.2?}  stage={:>6.2?}  path={:?}",
            st.stage_name, st.exec_elapsed, st.stage_elapsed, st.path
        );
    }
    println!();
}

fn mark(ok: bool) -> char {
    if ok { 'x' } else { ' ' }
}
