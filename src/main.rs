use neural_invoke::bus::{demo_cells, PipelineStage, SignalBus};
use neural_invoke::meta::{
    analyze_worst_cell, attempt_hot_swap, run_meta_fallback_chain, wrap_and_compile,
    HotSwapOutcome, MetaSolveRequest,
};
use neural_invoke::observe::{inspect_dir, DEFAULT_RECENT_LIMIT};
use neural_invoke::parser_demo::run_parser_demo;
use neural_invoke::report::{export_html_report, DEFAULT_REPORT_FILENAME};
use neural_invoke::signal::{Intent, Signal};
use neural_invoke::NeuralRuntime;
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Duration;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();

    if args.iter().any(|a| a == "--demo-parser") {
        let mut dir = PathBuf::from(".neural_invoke");
        let mut i = 0;
        while i < args.len() {
            if args[i] == "--dir" && i + 1 < args.len() {
                dir = PathBuf::from(&args[i + 1]);
                i += 2;
            } else {
                i += 1;
            }
        }
        if let Err(err) = run_parser_demo(&dir) {
            eprintln!("\n[ERROR] {err}");
            std::process::exit(1);
        }
        return;
    }

    if args.iter().any(|a| a == "--export-html") {
        let mut dir = PathBuf::from(".neural_invoke");
        let mut out_path: Option<PathBuf> = None;
        let mut i = 0;
        while i < args.len() {
            if args[i] == "--dir" && i + 1 < args.len() {
                dir = PathBuf::from(&args[i + 1]);
                i += 2;
            } else if args[i] == "--export-html" {
                if i + 1 < args.len() && !args[i + 1].starts_with("--") {
                    out_path = Some(PathBuf::from(&args[i + 1]));
                    i += 2;
                } else {
                    i += 1;
                }
            } else {
                i += 1;
            }
        }
        let target = out_path.unwrap_or_else(|| dir.join(DEFAULT_REPORT_FILENAME));
        match export_html_report(&dir, &target) {
            Ok(written) => {
                println!("Exported static HTML observability report to {}", written.display());
                return;
            }
            Err(err) => {
                eprintln!("[ERROR] {err}");
                std::process::exit(1);
            }
        }
    }

    if args.iter().any(|a| a == "--status" || a == "--inspect") {
        let mut dir = PathBuf::from(".neural_invoke");
        let mut limit = DEFAULT_RECENT_LIMIT;
        let mut i = 0;
        while i < args.len() {
            if args[i] == "--dir" && i + 1 < args.len() {
                dir = PathBuf::from(&args[i + 1]);
                i += 2;
            } else if args[i] == "--limit" && i + 1 < args.len() {
                if let Ok(n) = args[i + 1].parse::<usize>() {
                    limit = n;
                }
                i += 2;
            } else {
                i += 1;
            }
        }
        match inspect_dir(&dir, limit) {
            Ok(report) => {
                print!("{report}");
                return;
            }
            Err(err) => {
                eprintln!("[ERROR] {err}");
                std::process::exit(1);
            }
        }
    }

    if let Err(err) = run_demo() {
        eprintln!("\n[ERROR] {err}");
        std::process::exit(1);
    }
}

fn run_demo() -> Result<(), String> {
    let mut engine = NeuralRuntime::new(".neural_invoke")?;

    println!("=== neural-invoke v0.4a: Severity Decay + Replay Shadow Tests Demo ===\n");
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
    println!("[4/5] Confidence decay recovery (severe -99 decays slowly at 0.95^age)...");
    let mut recovered_cycle = 0usize;
    let mut res_recovered = None;
    for cycle in 1..=6 {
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
    println!("  [{}] Cell panic (-99) survived without crashing SignalBus\n", mark(panic_survived));

    // 6. v0.3c Meta-Cell Cold Path Demo:
    //    analyze traces -> MetaSolveRequest -> synthesize pure logic -> validate -> compile v+1
    //    -> shadow test -> rollback test (rejected panicking candidate) -> hot-swap (valid v+1)
    println!("=== [6/6] v0.4a Meta-Cell Cold Path (Replay Shadow Test + Rollback + Hot-Swap) ===");

    let mut latencies = HashMap::new();
    latencies.insert(rec_p.id.clone(), 42.0);
    let worst = analyze_worst_cell(demo_bus.traces(), &engine.memory, &latencies)
        .ok_or_else(|| "No traces available for Meta-Cell analysis".to_string())?;
    println!(
        "  analyze_worst_cell   : {} (role={}, v{}, panics={}, failures={})",
        worst.cell_id, worst.role, worst.current_version, worst.panic_count, worst.failure_count
    );

    let shadow_inputs = vec![
        Signal::new(Intent::Optimization, "shadow_case_1", 0.75, "meta_shadow"),
        Signal::new(Intent::Optimization, "shadow_case_2", 0.80, "meta_shadow"),
        Signal::new(Intent::Query, "shadow_case_3", 0.65, "meta_shadow"),
    ];

    let live_ver = engine.memory.get(&rec_p.id).map(|r| r.version).unwrap_or(1);
    let bad_ver = live_ver + 1;

    // 6a. Rollback test: deliberately panicking candidate must be rejected without touching live version
    let bad_logic = r#"pub fn cell_logic(_input: &str, _prior_failures: usize, _c: f64) -> (String, f64, u8) {
    let empty: Vec<u8> = Vec::new();
    let _ = empty[0];
    ("never".to_string(), 0.0, 2)
}"#;
    let (bad_so, bad_src) =
        wrap_and_compile(&engine, &rec_p.id, "faulty_probe", bad_ver, bad_logic)?;
    let rollback_res = attempt_hot_swap(
        &mut engine,
        &rec_p.id,
        "faulty_probe[synthetic_test]",
        &panic_stage.intent,
        &panic_stage.signature,
        bad_ver,
        &bad_so,
        &bad_src,
        &shadow_inputs,
        500.0,
    )?;
    let rollback_ok = matches!(rollback_res, HotSwapOutcome::RolledBack { .. });
    match &rollback_res {
        HotSwapOutcome::RolledBack {
            kept_version,
            rejected_version,
            report,
            ..
        } => {
            println!(
                "  rollback_test        : RolledBack v{} -> kept v{} (panics={}, avg_conf={:.2})",
                rejected_version, kept_version, report.panic_count, report.avg_confidence
            );
        }
        HotSwapOutcome::Swapped { .. } => {
            println!("  rollback_test        : UNEXPECTED SWAP");
        }
    }

    // 6b. Hot-Swap test via v0.5 sequential fallback chain (PrimaryLlm -> SecondaryLlm -> TemplateFallback)
    let meta_req = MetaSolveRequest {
        target: worst,
        intent_description: panic_stage.intent.clone(),
        signature: panic_stage.signature.clone(),
        latency_budget_us: 500.0,
        test_inputs: shadow_inputs.clone(),
    };
    let chain_res = run_meta_fallback_chain(&mut engine, &meta_req, None, None, None)?;
    let swap_ok = matches!(chain_res.outcome, HotSwapOutcome::Swapped { .. });
    let source_label = chain_res
        .winning_source
        .map(|s| s.as_str())
        .unwrap_or("none");
    match &chain_res.outcome {
        HotSwapOutcome::Swapped {
            old_version,
            new_version,
            archived,
            report,
            ..
        } => {
            println!(
                "  hot_swap_test        : Swapped v{} -> v{} (source={}, cases={}, archived_v={:?}, avg_lat={:.2}µs, panics={})",
                old_version,
                new_version,
                source_label,
                report.total_cases,
                archived.as_ref().map(|a| a.version),
                report.avg_latency_us,
                report.panic_count
            );
        }
        HotSwapOutcome::RolledBack { reason, .. } => {
            println!("  hot_swap_test        : ROLLED BACK ({reason})");
        }
    }

    println!("\n=== v0.3c Meta-Cell Verification ===");
    println!("  [{}] Faulty candidate rejected by shadow_test & rolled back safely", mark(rollback_ok));
    println!("  [{}] Validated v+1 candidate passed shadow_test & hot-swapped live", mark(swap_ok));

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
