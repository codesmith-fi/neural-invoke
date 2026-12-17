use crate::bus::PipelineStage;
use crate::memory::{CellRecord, NeuronMemory};
use crate::meta::{
    attempt_hot_swap_with_source, shadow_test, summarize_recent_failures,
    synthesize_cell_logic_with_traces, validate_llm_output, wrap_and_compile, FailureContext,
    HotSwapOutcome, MetaSolveRequest, DEFAULT_FAILURE_FEEDBACK_ITEMS,
};
use crate::runtime::NativeRuntime;
use crate::signal::{Intent, Signal};
use crate::synthesizer::{GeneratorSource, SecondaryLlmConfig};
use crate::NeuralRuntime;
use std::collections::HashMap;
use std::path::Path;

pub const PARSER_ROLE: &str = "log_field_parser";
pub const PARSER_INTENT: &str = "Parse a requested field value from a semicolon-delimited key=value log line formatted as `key=<name>|<k1=v1;k2=v2;...>`. Use `split_once('=')` so values containing `=` (e.g. `action=a=b`) are preserved verbatim. Return empty string `\"\"` without panicking on empty input, missing `=`, empty value `k=`, or unknown keys.";
pub const PARSER_SIGNATURE: &str =
    "Signal { payload: \"key=<name>|<k1=v1;k2=v2>\" } -> Signal { payload: \"<value_or_empty>\" }";

/// Realistic buggy v1 implementation: assumes `|` and `=` always exist and panics on malformed
/// input, missing keys, or empty lines (and splits on all `=` instead of `split_once`).
pub const BUGGY_LOG_FIELD_PARSER_LOGIC: &str = r#"pub fn cell_logic(input: &str, _prior_failures: usize, current_confidence: f64) -> (String, f64, u8) {
    let (header, line) = input.split_once('|').unwrap();
    let target_key = header.split('=').nth(1).unwrap();
    for pair in line.split(';') {
        let mut parts = pair.split('=');
        let k = parts.next().unwrap();
        let v = parts.next().unwrap();
        if k == target_key {
            return (v.to_string(), (current_confidence + 0.05).clamp(0.0, 1.0), 3);
        }
    }
    panic!("field not found in log line");
}"#;

/// Safe deterministic fallback implementation handling all valid & malformed edge cases without panicking.
pub const SAFE_LOG_FIELD_PARSER_LOGIC: &str = r#"pub fn cell_logic(input: &str, _prior_failures: usize, current_confidence: f64) -> (String, f64, u8) {
    let base = if current_confidence.is_finite() { current_confidence } else { 0.5 };
    if input.is_empty() {
        return (String::new(), (base - 0.05).clamp(0.0, 1.0), 2);
    }
    let (target_key, line) = match input.split_once('|') {
        Some((header, rest)) => match header.split_once('=') {
            Some((_, k)) if !k.is_empty() => (k, rest),
            _ => return (String::new(), (base - 0.05).clamp(0.0, 1.0), 2),
        },
        None => ("source", input),
    };
    for pair in line.split(';') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == target_key {
                return (v.to_string(), (base + 0.05).clamp(0.0, 1.0), 3);
            }
        }
    }
    (String::new(), (base - 0.05).clamp(0.0, 1.0), 2)
}"#;

#[derive(Debug, Clone)]
pub struct ParserTestCase {
    pub label: &'static str,
    pub input: Signal,
    pub expected_payload: &'static str,
}

pub fn parser_stage() -> PipelineStage {
    PipelineStage::new(PARSER_ROLE, PARSER_INTENT, PARSER_SIGNATURE)
}

/// Complete test suite combining valid log lines (to prevent "always return empty" cheating)
/// and malformed/edge cases.
pub fn parser_test_cases() -> Vec<ParserTestCase> {
    vec![
        ParserTestCase {
            label: "valid:extract_source",
            input: Signal::new(
                Intent::Query,
                "key=source|role=faulty_probe;source=local_llm;latency_ms=42",
                0.75,
                "parser_suite",
            ),
            expected_payload: "local_llm",
        },
        ParserTestCase {
            label: "valid:extract_latency",
            input: Signal::new(
                Intent::Query,
                "key=latency_ms|role=faulty_probe;source=local_llm;latency_ms=42",
                0.75,
                "parser_suite",
            ),
            expected_payload: "42",
        },
        ParserTestCase {
            label: "valid:extra_equals_in_value",
            input: Signal::new(
                Intent::Query,
                "key=action|role=probe;action=a=b;status=ok",
                0.75,
                "parser_suite",
            ),
            expected_payload: "a=b",
        },
        ParserTestCase {
            label: "edge:empty_line",
            input: Signal::new(Intent::Query, "", 0.75, "parser_suite"),
            expected_payload: "",
        },
        ParserTestCase {
            label: "edge:missing_equals",
            input: Signal::new(
                Intent::Query,
                "key=source|malformed_token_without_equals",
                0.75,
                "parser_suite",
            ),
            expected_payload: "",
        },
        ParserTestCase {
            label: "edge:empty_value",
            input: Signal::new(
                Intent::Query,
                "key=source|role=probe;source=;latency_ms=10",
                0.75,
                "parser_suite",
            ),
            expected_payload: "",
        },
        ParserTestCase {
            label: "edge:unknown_key",
            input: Signal::new(
                Intent::Query,
                "key=does_not_exist|role=probe;source=local_llm",
                0.75,
                "parser_suite",
            ),
            expected_payload: "",
        },
    ]
}

/// Verifies semantic correctness of a compiled candidate `.so` against all `ParserTestCase`s
/// so a candidate that merely returns `""` on every input is rejected.
pub fn verify_parser_semantics(
    cell_id: &str,
    version: u32,
    so_path: &Path,
    cases: &[ParserTestCase],
) -> Result<(), String> {
    let mut rt = NativeRuntime::new();
    rt.preload(cell_id, version, so_path)
        .map_err(|e| format!("preload failed: {e}"))?;

    for case in cases {
        let input_json = serde_json::to_string(&case.input)
            .map_err(|e| format!("{}: serialize failed: {e}", case.label))?;
        let out = rt
            .execute(cell_id, version, so_path, &input_json)
            .map_err(|e| format!("{}: execution failed: {e}", case.label))?;
        let sig: Signal = serde_json::from_str(&out.payload)
            .map_err(|e| format!("{}: invalid Signal JSON: {e}", case.label))?;
        if sig.payload != case.expected_payload {
            return Err(format!(
                "{}: expected payload {:?}, got {:?}",
                case.label, case.expected_payload, sig.payload
            ));
        }
    }
    Ok(())
}

/// Allocates a strictly fresh version number whose `.so` file does not yet exist on disk.
fn next_fresh_version(engine: &NeuralRuntime, cell_id: &str, min_version: u32) -> u32 {
    let bin_dir = engine.synthesizer.base_dir().join("bin");
    let mut v = min_version + 1;
    while bin_dir.join(format!("{cell_id}_v{v}.so")).exists() {
        v += 1;
    }
    v
}

/// Seeds the buggy `log_field_parser` cell directly (bypassing LLM) so the demo starts from a
/// realistic panicking implementation.
pub fn seed_buggy_parser(engine: &mut NeuralRuntime) -> Result<CellRecord, String> {
    let stage = parser_stage();
    let cell_id = NeuronMemory::compute_cell_id(&stage.intent, &stage.signature);
    let current_v = engine.memory.get(&cell_id).map(|r| r.version).unwrap_or(0);
    let ver = next_fresh_version(engine, &cell_id, current_v);

    let (so_path, wrapped_src) =
        wrap_and_compile(engine, &cell_id, PARSER_ROLE, ver, BUGGY_LOG_FIELD_PARSER_LOGIC)?;
    engine
        .runtime
        .preload(&cell_id, ver, &so_path)
        .map_err(|e| e.to_string())?;

    let record = CellRecord {
        id: cell_id.clone(),
        intent: stage.intent,
        signature: stage.signature,
        source_code: wrapped_src,
        so_path: so_path.to_string_lossy().to_string(),
        version: ver,
        invocations: 0,
        failures: 0,
        error_history: Vec::new(),
        next_cells: HashMap::new(),
    };
    engine.memory.upsert(record.clone());
    engine.memory.save()?;
    Ok(record)
}

/// Runs the end-to-end v0.7 `log_field_parser` demo:
/// 1. Seeds buggy v1 -> proves it works on valid input and panics (-99) on malformed input.
/// 2. Runs Meta-Cell repair (`local_llm` -> optional `secondary_llm` -> safe template fallback),
///    enforcing both `shadow_test` and semantic correctness on all 7 valid + edge cases.
/// 3. Hot-swaps `v+1`, records traces in `traces.jsonl`, and verifies all 7 live cases.
pub fn run_parser_demo(dir: &Path) -> Result<(), String> {
    let mut engine = NeuralRuntime::new(dir)?;
    let stage = parser_stage();
    let cases = parser_test_cases();
    let shadow_inputs: Vec<Signal> = cases.iter().map(|c| c.input.clone()).collect();

    println!("=== neural-invoke v0.7: Real-World Cell Demo (`log_field_parser`) ===\n");

    // 1. Seed realistic buggy parser cell
    let buggy = seed_buggy_parser(&mut engine)?;
    println!(
        "[1/4] Seeded buggy `{}` cell: {} (v{})",
        PARSER_ROLE, buggy.id, buggy.version
    );

    // Verify valid line works on buggy v1
    let mut valid_sig = cases[0].input.clone();
    let valid_rep = engine.dispatch_stage(&stage, &mut valid_sig)?;
    println!(
        "  valid input  -> {:?} (c_abi={:.2?}, panicked={})",
        valid_sig.payload, valid_rep.exec_elapsed, valid_rep.recovered_from_panic
    );

    // Trigger real -99 panic on malformed line without `=`
    let mut bad_sig = cases[4].input.clone();
    let bad_rep = engine.dispatch_stage(&stage, &mut bad_sig)?;
    println!(
        "  malformed    -> recovered_from_panic={}, version_now=v{}\n",
        bad_rep.recovered_from_panic,
        engine.memory.get(&buggy.id).map(|r| r.version).unwrap_or(0)
    );

    // 2. Meta-Cell repair with sequential fallback + semantic verification gate
    println!("[2/4] Running Meta-Cell repair (PrimaryLlm -> SecondaryLlm -> TemplateFallback)...");
    let live_ver = engine.memory.get(&buggy.id).map(|r| r.version).unwrap_or(buggy.version);
    let feedback = summarize_recent_failures(
        engine.bus.traces(),
        &buggy.id,
        DEFAULT_FAILURE_FEEDBACK_ITEMS,
    );
    let meta_req = MetaSolveRequest {
        target: FailureContext {
            cell_id: buggy.id.clone(),
            role: PARSER_ROLE.to_string(),
            current_version: live_ver,
            panic_count: 1,
            failure_count: 1,
            avg_c_abi_us: valid_rep.exec_elapsed.as_secs_f64() * 1_000_000.0,
            failure_examples: if feedback.is_empty() {
                vec![]
            } else {
                vec![feedback]
            },
        },
        intent_description: PARSER_INTENT.to_string(),
        signature: PARSER_SIGNATURE.to_string(),
        latency_budget_us: 500.0,
        test_inputs: shadow_inputs.clone(),
    };

    let mut swapped_source: Option<GeneratorSource> = None;
    let mut swapped_version = live_ver;

    // Candidate order: PrimaryLlm -> optional SecondaryLlm -> SAFE_LOG_FIELD_PARSER_LOGIC
    let mut candidates: Vec<(GeneratorSource, Result<String, String>)> = Vec::new();
    let primary_res = synthesize_cell_logic_with_traces(
        &meta_req,
        engine.bus.traces(),
        None,
        None,
        false,
    )
    .map(|(code, _)| code);
    candidates.push((GeneratorSource::PrimaryLlm, primary_res));

    if let Some(sec) = SecondaryLlmConfig::from_env() {
        let sec_res = synthesize_cell_logic_with_traces(
            &meta_req,
            engine.bus.traces(),
            Some(&sec.endpoint),
            Some(&sec.model),
            false,
        )
        .map(|(code, _)| code);
        candidates.push((GeneratorSource::SecondaryLlm, sec_res));
    }

    candidates.push((
        GeneratorSource::TemplateFallback,
        Ok(SAFE_LOG_FIELD_PARSER_LOGIC.to_string()),
    ));

    let mut next_ver = next_fresh_version(&engine, &buggy.id, live_ver);
    for (source, code_res) in candidates {
        let Ok(code) = code_res else {
            println!("  [{:<17}] skipped (LLM unavailable or error)", source.as_str());
            continue;
        };
        if let Err(e) = validate_llm_output(&code) {
            println!("  [{:<17}] rejected by static validator: {e}", source.as_str());
            continue;
        }
        let ver = next_ver;
        next_ver = next_fresh_version(&engine, &buggy.id, ver);
        let Ok((so, src)) = wrap_and_compile(&engine, &buggy.id, PARSER_ROLE, ver, &code) else {
            println!("  [{:<17}] compile failed for v{ver}", source.as_str());
            continue;
        };

        let report = shadow_test(&buggy.id, ver, &so, &shadow_inputs, 500.0);
        if !report.passed {
            println!(
                "  [{:<17}] shadow_test failed (panics={}, avg_lat={:.2}µs)",
                source.as_str(),
                report.panic_count,
                report.avg_latency_us
            );
            continue;
        }

        if let Err(sem_err) = verify_parser_semantics(&buggy.id, ver, &so, &cases) {
            println!("  [{:<17}] semantic check failed: {sem_err}", source.as_str());
            continue;
        }

        let outcome = attempt_hot_swap_with_source(
            &mut engine,
            &buggy.id,
            PARSER_ROLE,
            PARSER_INTENT,
            PARSER_SIGNATURE,
            ver,
            &so,
            &src,
            &shadow_inputs,
            500.0,
            Some(source),
        )?;

        if let HotSwapOutcome::Swapped {
            old_version,
            new_version,
            report,
            ..
        } = outcome
        {
            println!(
                "  [{:<17}] PASSED shadow_test + semantic checks -> Hot-Swapped v{} -> v{} (avg_lat={:.2}µs)",
                source.as_str(),
                old_version,
                new_version,
                report.avg_latency_us
            );
            swapped_source = Some(source);
            swapped_version = new_version;
            break;
        }
    }

    let winning = swapped_source
        .ok_or_else(|| "All Meta-Cell candidates failed shadow/semantic verification".to_string())?;

    // 3. Live verification of all 7 test cases on the hot-swapped v+1 cell
    println!(
        "\n[3/4] Verifying all {} test cases live on {} v{} (source={}):",
        cases.len(),
        buggy.id,
        swapped_version,
        winning.as_str()
    );
    for case in &cases {
        let mut sig = case.input.clone();
        let rep = engine.dispatch_stage(&stage, &mut sig)?;
        let ok = !rep.recovered_from_panic && sig.payload == case.expected_payload;
        println!(
            "  [{}] {:<28} -> {:?} (expected {:?}, c_abi={:.2?})",
            if ok { 'x' } else { ' ' },
            case.label,
            sig.payload,
            case.expected_payload,
            rep.exec_elapsed
        );
        if !ok {
            return Err(format!("Live verification failed on case {}", case.label));
        }
    }

    // 4. Flush memory + traces so --inspect and --export-html reflect the new cell immediately
    engine.flush_memory()?;
    println!("\n[4/4] Flushed memory.json, meta_guard.json, and traces.jsonl.");
    println!("      Run `--inspect` or `--export-html` to view `log_field_parser` in the dashboard.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_buggy_log_field_parser_works_on_valid_and_panics_on_malformed() {
        let dir = std::env::temp_dir().join(format!(
            "neural_invoke_v07_buggy_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let ws_lock = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.lock");
        if ws_lock.exists() {
            let _ = std::fs::copy(&ws_lock, dir.join("Cargo.lock"));
        }

        let mut engine = NeuralRuntime::new(&dir)
            .expect("init runtime")
            .with_endpoint("http://127.0.0.1:1/v1/chat/completions");

        let rec = seed_buggy_parser(&mut engine).expect("seed buggy parser");
        let stage = parser_stage();
        let cases = parser_test_cases();

        // Valid case succeeds on buggy v1
        let mut valid = cases[0].input.clone();
        let rep_ok = engine.dispatch_stage(&stage, &mut valid).expect("valid run");
        assert!(!rep_ok.recovered_from_panic);
        assert_eq!(valid.payload, "local_llm");

        // Malformed case panics (-99) and is caught safely by SignalBus
        let mut bad = cases[4].input.clone();
        let rep_bad = engine.dispatch_stage(&stage, &mut bad).expect("survive panic");
        assert!(rep_bad.recovered_from_panic);
        assert!(engine
            .bus
            .traces()
            .iter()
            .any(|t| t.cell_id == rec.id && t.action.contains("-99")));

        drop(engine);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_log_field_parser_rejects_cheating_empty_candidate_and_swaps_valid() {
        let dir = std::env::temp_dir().join(format!(
            "neural_invoke_v07_repair_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let ws_lock = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.lock");
        if ws_lock.exists() {
            let _ = std::fs::copy(&ws_lock, dir.join("Cargo.lock"));
        }

        let mut engine = NeuralRuntime::new(&dir).expect("init runtime");
        let rec = seed_buggy_parser(&mut engine).expect("seed buggy v1");
        let cases = parser_test_cases();
        let shadow_inputs: Vec<Signal> = cases.iter().map(|c| c.input.clone()).collect();

        // 1. A cheating candidate that always returns "" passes shadow_test (0 panics)
        //    but MUST be rejected by verify_parser_semantics!
        let cheating_logic = r#"pub fn cell_logic(_input: &str, _p: usize, c: f64) -> (String, f64, u8) {
    (String::new(), c, 3)
}"#;
        let (cheat_so, _) =
            wrap_and_compile(&engine, &rec.id, PARSER_ROLE, 2, cheating_logic).expect("compile cheat");
        assert!(verify_parser_semantics(&rec.id, 2, &cheat_so, &cases).is_err());

        // 2. Safe fixed candidate passes both shadow_test AND all 7 semantic cases -> HotSwap!
        let (good_so, good_src) =
            wrap_and_compile(&engine, &rec.id, PARSER_ROLE, 3, SAFE_LOG_FIELD_PARSER_LOGIC)
                .expect("compile safe v3");
        let report = shadow_test(&rec.id, 3, &good_so, &shadow_inputs, 500.0);
        assert!(report.passed);
        assert!(verify_parser_semantics(&rec.id, 3, &good_so, &cases).is_ok());

        let outcome = attempt_hot_swap_with_source(
            &mut engine,
            &rec.id,
            PARSER_ROLE,
            PARSER_INTENT,
            PARSER_SIGNATURE,
            3,
            &good_so,
            &good_src,
            &shadow_inputs,
            500.0,
            Some(GeneratorSource::TemplateFallback),
        )
        .expect("hot swap");
        assert!(matches!(
            outcome,
            HotSwapOutcome::Swapped {
                old_version: 1,
                new_version: 3,
                ..
            }
        ));

        // Verify live execution of all 7 cases including `action=a=b` and empty/malformed inputs.
        let stage = parser_stage();
        for case in &cases {
            let mut sig = case.input.clone();
            let rep = engine.dispatch_stage(&stage, &mut sig).expect("live case");
            assert!(!rep.recovered_from_panic, "case {} panicked", case.label);
            assert_eq!(sig.payload, case.expected_payload, "case {}", case.label);
        }

        drop(engine);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
