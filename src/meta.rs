use crate::memory::{CellRecord, NeuronMemory};
use crate::runtime::{ExecError, NativeRuntime};
use crate::signal::{now_us, Signal, Trace};
use crate::synthesizer::{strip_markdown_fences, DEFAULT_LLM_ENDPOINT, DEFAULT_MODEL};
use crate::NeuralRuntime;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

const FORBIDDEN_TOKENS: &[&str] = &[
    "unsafe",
    "*const",
    "*mut",
    "extern \"C\"",
    "libc",
    "ffi",
    "std::fs",
    "std::net",
    "std::process",
    "std::env",
    "std::thread",
    "include_str!",
    "include_bytes!",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FailureContext {
    pub cell_id: String,
    pub role: String,
    pub current_version: u32,
    pub panic_count: usize,
    pub failure_count: usize,
    pub avg_c_abi_us: f64,
    pub failure_examples: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct MetaSolveRequest {
    pub target: FailureContext,
    pub intent_description: String,
    pub signature: String,
    pub latency_budget_us: f64,
    pub test_inputs: Vec<Signal>,
}

#[derive(Debug, Clone)]
pub struct ShadowTestReport {
    pub passed: bool,
    pub total_cases: usize,
    pub valid_outputs: usize,
    pub panic_count: usize,
    pub error_count: usize,
    pub avg_latency_us: f64,
    pub avg_confidence: f64,
    pub budget_us: f64,
    pub failure_reasons: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchivedVersion {
    pub version: u32,
    pub so_path: String,
    pub source_code: String,
}

#[derive(Debug, Clone)]
pub enum HotSwapOutcome {
    Swapped {
        cell_id: String,
        old_version: u32,
        new_version: u32,
        archived: Option<ArchivedVersion>,
        report: ShadowTestReport,
    },
    RolledBack {
        cell_id: String,
        kept_version: u32,
        rejected_version: u32,
        reason: String,
        report: ShadowTestReport,
    },
}

/// Analyzes `SignalBus` traces to identify the worst-performing cell (by panics, negative deltas,
/// and optional average C-ABI latency).
pub fn analyze_worst_cell(
    traces: &[Trace],
    memory: &NeuronMemory,
    avg_latencies_us: &HashMap<String, f64>,
) -> Option<FailureContext> {
    if traces.is_empty() {
        return None;
    }

    struct Acc {
        role: String,
        panic_count: usize,
        failure_count: usize,
        examples: Vec<String>,
    }

    let mut by_cell: HashMap<String, Acc> = HashMap::new();
    for trace in traces {
        let role = trace
            .action
            .split(':')
            .next()
            .unwrap_or(&trace.cell_id)
            .to_string();
        let entry = by_cell.entry(trace.cell_id.clone()).or_insert_with(|| Acc {
            role,
            panic_count: 0,
            failure_count: 0,
            examples: Vec::new(),
        });

        let is_panic = trace.action.contains("-99") || trace.action.contains("panic");
        let is_failure = is_panic || trace.confidence_delta < -0.2;
        if is_panic {
            entry.panic_count += 1;
        }
        if is_failure {
            entry.failure_count += 1;
            if entry.examples.len() < 5 {
                entry.examples.push(trace.action.clone());
            }
        }
    }

    let (worst_id, worst_acc) = by_cell.into_iter().max_by(|(id_a, a), (id_b, b)| {
        let lat_a = avg_latencies_us.get(id_a).copied().unwrap_or(0.0);
        let lat_b = avg_latencies_us.get(id_b).copied().unwrap_or(0.0);
        let score_a = (a.panic_count * 100 + a.failure_count * 10) as f64 + lat_a * 0.01;
        let score_b = (b.panic_count * 100 + b.failure_count * 10) as f64 + lat_b * 0.01;
        score_a
            .partial_cmp(&score_b)
            .unwrap_or(std::cmp::Ordering::Equal)
    })?;

    let current_version = memory.get(&worst_id).map(|r| r.version).unwrap_or(0);
    let avg_c_abi_us = avg_latencies_us.get(&worst_id).copied().unwrap_or(0.0);

    Some(FailureContext {
        cell_id: worst_id,
        role: worst_acc.role,
        current_version,
        panic_count: worst_acc.panic_count,
        failure_count: worst_acc.failure_count,
        avg_c_abi_us,
        failure_examples: worst_acc.examples,
    })
}

/// Static safety gate for LLM-synthesized pure cell logic.
/// Rejects `unsafe`, raw pointers, FFI, filesystem/network/process/env/thread access, and compile-time includes.
pub fn validate_llm_output(code: &str) -> Result<(), String> {
    let trimmed = code.trim();
    if trimmed.is_empty() {
        return Err("Synthesized cell_logic is empty".to_string());
    }

    for forbidden in FORBIDDEN_TOKENS {
        if trimmed.contains(forbidden) {
            return Err(format!(
                "Forbidden construct `{forbidden}` detected in synthesized code"
            ));
        }
    }

    // Also guard against whitespace-obfuscated `extern"C"` or `extern 'C'`
    let compact: String = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
    if compact.contains("extern\"C\"") {
        return Err("Forbidden construct `extern \"C\"` detected in synthesized code".to_string());
    }

    if !trimmed.contains("pub fn cell_logic") {
        return Err(
            "Synthesized code must define `pub fn cell_logic(input: &str, prior_failures: usize, current_confidence: f64) -> (String, f64, u8)`"
                .to_string(),
        );
    }

    Ok(())
}

/// Synthesizes pure `cell_logic` using the local OpenAI-compatible LLM endpoint (e.g. Qwen4 via
/// `llama-server`), falling back to a deterministic safe implementation if `allow_fallback` is
/// true and the server is unreachable or emits invalid code.
pub fn synthesize_cell_logic(
    req: &MetaSolveRequest,
    endpoint: Option<&str>,
    model: Option<&str>,
    allow_fallback: bool,
) -> Result<(String, bool), String> {
    let url = endpoint.unwrap_or(DEFAULT_LLM_ENDPOINT);
    let model_name = model.unwrap_or(DEFAULT_MODEL);

    match request_llm_cell_logic(req, url, model_name) {
        Ok(code) => {
            if validate_llm_output(&code).is_ok() {
                return Ok((code, false));
            }
            if allow_fallback {
                return Ok((deterministic_fallback_logic(req), true));
            }
            validate_llm_output(&code)?;
            Ok((code, false))
        }
        Err(err) => {
            if allow_fallback {
                Ok((deterministic_fallback_logic(req), true))
            } else {
                Err(err)
            }
        }
    }
}

#[derive(Serialize)]
struct MetaChatRequest<'a> {
    model: &'a str,
    messages: Vec<MetaChatMessage<'a>>,
    temperature: f32,
}

#[derive(Serialize)]
struct MetaChatMessage<'a> {
    role: &'a str,
    content: String,
}

#[derive(Deserialize)]
struct MetaChatResponse {
    choices: Vec<MetaChatChoice>,
}

#[derive(Deserialize)]
struct MetaChatChoice {
    message: MetaChatChoiceMessage,
}

#[derive(Deserialize)]
struct MetaChatChoiceMessage {
    content: String,
}

fn request_llm_cell_logic(
    req: &MetaSolveRequest,
    endpoint: &str,
    model: &str,
) -> Result<String, String> {
    let system_prompt = "\
You are the neural-invoke v0.3c Meta-Cell synthesizer.
Output ONLY pure, safe Rust code defining:
`pub fn cell_logic(input: &str, prior_failures: usize, current_confidence: f64) -> (String, f64, u8)`

Strict rules:
1. NEVER use `unsafe`, `*const`, `*mut`, `extern \"C\"`, `libc`, `ffi`, `std::fs`, `std::net`, `std::process`, `std::env`, `std::thread`, `include_str!`, or `include_bytes!`.
2. Return `(new_payload, new_confidence, intent_code)` where `intent_code` is:
   0 = Query, 1 = Synthesis, 2 = Correction, 3 = Optimization.
3. Never panic (no `.unwrap()` on fallible inputs, no out-of-bounds indexing).
4. Keep execution ultra-fast (sub-microsecond pure computation).";

    let user_prompt = format!(
        "Target cell: {} (role={}, version=v{})\nIntent: {}\nPanics: {}, Failures: {}, Avg C-ABI: {:.2} us\nFailure examples: {:?}\nLatency budget: {:.2} us\n\nGenerate an improved `pub fn cell_logic`.",
        req.target.cell_id,
        req.target.role,
        req.target.current_version,
        req.intent_description,
        req.target.panic_count,
        req.target.failure_count,
        req.target.avg_c_abi_us,
        req.target.failure_examples,
        req.latency_budget_us
    );

    let payload = MetaChatRequest {
        model,
        messages: vec![
            MetaChatMessage {
                role: "system",
                content: system_prompt.to_string(),
            },
            MetaChatMessage {
                role: "user",
                content: user_prompt,
            },
        ],
        temperature: 0.1,
    };

    let resp = ureq::post(endpoint)
        .send_json(&payload)
        .map_err(|e| format!("Meta-Cell LLM request to {endpoint} failed: {e}"))?;
    let parsed: MetaChatResponse = resp
        .into_json()
        .map_err(|e| format!("Failed to parse Meta-Cell LLM response: {e}"))?;
    let raw = parsed
        .choices
        .into_iter()
        .next()
        .map(|c| c.message.content)
        .ok_or_else(|| "Meta-Cell LLM returned no choices".to_string())?;
    Ok(strip_markdown_fences(&raw))
}

/// Deterministic safe fallback generator used when local `llama-server` is offline (e.g. unit tests).
pub fn deterministic_fallback_logic(req: &MetaSolveRequest) -> String {
    let role = req.target.role.as_str();
    format!(
        r#"pub fn cell_logic(input: &str, prior_failures: usize, current_confidence: f64) -> (String, f64, u8) {{
    let base = if current_confidence.is_finite() {{ current_confidence }} else {{ 0.5 }};
    if prior_failures > 0 {{
        let next_conf = (base - 0.30).clamp(0.0, 1.0);
        let out = format!("{{input}} | [{role}:meta_guarded_failures={{prior_failures}}]");
        (out, next_conf, 2)
    }} else {{
        let next_conf = (base + 0.08).clamp(0.0, 1.0);
        let out = format!("{{input}} | [{role}:meta_optimized]");
        (out, next_conf, 3)
    }}
}}"#
    )
}

/// Wraps a validated pure `cell_logic` function inside the safe `Signal`-compatible `src/cell.rs`
/// adapter and compiles it through the existing safe C-ABI FFI harness into `v+1` `.so`.
pub fn wrap_and_compile(
    engine: &NeuralRuntime,
    cell_id: &str,
    role: &str,
    candidate_version: u32,
    pure_logic_code: &str,
) -> Result<(PathBuf, String), String> {
    validate_llm_output(pure_logic_code)?;

    let wrapped_source = format!(
        r#"use serde::{{Deserialize, Serialize}};
use serde_json::Value;
use std::time::{{SystemTime, UNIX_EPOCH}};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
enum Intent {{
    Query,
    Synthesis,
    Correction,
    Optimization,
}}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Trace {{
    cell_id: String,
    action: String,
    confidence_delta: f64,
    timestamp_us: u64,
}}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Signal {{
    intent: Intent,
    payload: String,
    confidence: f64,
    origin: String,
    history: Vec<Trace>,
    memory_context: Vec<Trace>,
}}

{pure_logic_code}

pub fn run(input: Value) -> Result<Value, String> {{
    let mut sig: Signal = serde_json::from_value(input).map_err(|e| format!("bad Signal: {{e}}"))?;
    let prev_conf = sig.confidence;
    let prior_failures = sig
        .memory_context
        .iter()
        .filter(|t| t.confidence_delta < -0.2 && !t.action.starts_with("{role}:"))
        .count();

    let (new_payload, raw_conf, intent_code) = cell_logic(&sig.payload, prior_failures, sig.confidence);
    let clamped_conf = if raw_conf.is_finite() {{
        raw_conf.clamp(0.0, 1.0)
    }} else {{
        prev_conf.clamp(0.0, 1.0)
    }};

    sig.payload = new_payload;
    sig.confidence = clamped_conf;
    sig.intent = match intent_code {{
        0 => Intent::Query,
        1 => Intent::Synthesis,
        2 => Intent::Correction,
        3 => Intent::Optimization,
        _ => sig.intent,
    }};

    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64;
    sig.history.push(Trace {{
        cell_id: "{cell_id}".to_string(),
        action: "{role}:meta_v{candidate_version}".to_string(),
        confidence_delta: sig.confidence - prev_conf,
        timestamp_us: ts,
    }});

    serde_json::to_value(&sig).map_err(|e| format!("serialize error: {{e}}"))
}}
"#
    );

    let so_path = engine
        .synthesizer
        .compile_cell(cell_id, candidate_version, &wrapped_source)
        .map_err(|e| {
            format!(
                "Meta-Cell compile failed for {cell_id} v{candidate_version}: {}",
                e.stderr
            )
        })?;

    Ok((so_path, wrapped_source))
}

/// Runs isolated shadow verification of a candidate `v+1` `.so` binary:
/// - Loads `v+1` ONCE before the test loop (no per-iteration `dlopen`).
/// - Checks `panic_count == 0`, all outputs valid `Signal`, and `avg_latency_us < budget_us`.
/// - Handles empty `confidences` safely (no NaN / division by zero).
pub fn shadow_test(
    cell_id: &str,
    candidate_version: u32,
    candidate_so: &Path,
    test_inputs: &[Signal],
    budget_us: f64,
) -> ShadowTestReport {
    let mut shadow_rt = NativeRuntime::new();
    let mut failure_reasons = Vec::new();

    if test_inputs.is_empty() {
        return ShadowTestReport {
            passed: false,
            total_cases: 0,
            valid_outputs: 0,
            panic_count: 0,
            error_count: 1,
            avg_latency_us: 0.0,
            avg_confidence: 0.0,
            budget_us,
            failure_reasons: vec!["No test inputs provided for shadow_test".to_string()],
        };
    }

    // Load v+1 library ONCE before executing the test loop.
    if let Err(e) = shadow_rt.preload(cell_id, candidate_version, candidate_so) {
        return ShadowTestReport {
            passed: false,
            total_cases: test_inputs.len(),
            valid_outputs: 0,
            panic_count: 0,
            error_count: test_inputs.len(),
            avg_latency_us: f64::INFINITY,
            avg_confidence: 0.0,
            budget_us,
            failure_reasons: vec![format!("Failed to preload candidate library: {e}")],
        };
    }

    let mut valid_outputs = 0usize;
    let mut panic_count = 0usize;
    let mut error_count = 0usize;
    let mut latencies_us = Vec::with_capacity(test_inputs.len());
    let mut confidences = Vec::with_capacity(test_inputs.len());

    for (idx, sig) in test_inputs.iter().enumerate() {
        let input_json = match serde_json::to_string(sig) {
            Ok(j) => j,
            Err(e) => {
                error_count += 1;
                failure_reasons.push(format!("case {idx}: input serialize error: {e}"));
                continue;
            }
        };

        match shadow_rt.execute(cell_id, candidate_version, candidate_so, &input_json) {
            Ok(exec_out) => {
                latencies_us.push(exec_out.exec_elapsed.as_secs_f64() * 1_000_000.0);
                match serde_json::from_str::<Signal>(&exec_out.payload) {
                    Ok(out_sig) => {
                        if out_sig.confidence.is_finite() {
                            valid_outputs += 1;
                            confidences.push(out_sig.confidence);
                        } else {
                            error_count += 1;
                            failure_reasons
                                .push(format!("case {idx}: non-finite confidence output"));
                        }
                    }
                    Err(e) => {
                        error_count += 1;
                        failure_reasons.push(format!("case {idx}: invalid Signal JSON: {e}"));
                    }
                }
            }
            Err(ExecError::Panic(msg)) => {
                panic_count += 1;
                failure_reasons.push(format!("case {idx}: caught panic (-99): {msg}"));
            }
            Err(other) => {
                error_count += 1;
                failure_reasons.push(format!("case {idx}: execution error: {other}"));
            }
        }
    }

    let avg_latency_us = if latencies_us.is_empty() {
        f64::INFINITY
    } else {
        latencies_us.iter().sum::<f64>() / latencies_us.len() as f64
    };

    // Safe empty-vector handling (never divides by zero / never produces NaN).
    let avg_confidence = if confidences.is_empty() {
        0.0
    } else {
        confidences.iter().sum::<f64>() / confidences.len() as f64
    };

    if avg_latency_us >= budget_us && latencies_us.is_empty() {
        failure_reasons.push("No successful latency samples collected".to_string());
    } else if avg_latency_us >= budget_us {
        failure_reasons.push(format!(
            "avg_latency_us ({avg_latency_us:.2} us) exceeded budget ({budget_us:.2} us)"
        ));
    }

    let passed = panic_count == 0
        && error_count == 0
        && valid_outputs == test_inputs.len()
        && avg_latency_us < budget_us;

    ShadowTestReport {
        passed,
        total_cases: test_inputs.len(),
        valid_outputs,
        panic_count,
        error_count,
        avg_latency_us,
        avg_confidence,
        budget_us,
        failure_reasons,
    }
}

/// Evaluates a compiled `v+1` candidate via `shadow_test` and either:
/// - **Hot-Swaps:** archives `v` for rollback, updates `memory.json` and live `NativeRuntime`
///   handle `v -> v+1`, and records a swap `Trace` into `engine.bus`.
/// - **Rolls Back:** preserves the live `v` version untouched and records a rejection `Trace`.
pub fn attempt_hot_swap(
    engine: &mut NeuralRuntime,
    cell_id: &str,
    role: &str,
    intent_description: &str,
    signature: &str,
    candidate_version: u32,
    candidate_so: &Path,
    candidate_source: &str,
    test_inputs: &[Signal],
    budget_us: f64,
) -> Result<HotSwapOutcome, String> {
    let report = shadow_test(cell_id, candidate_version, candidate_so, test_inputs, budget_us);
    let existing = engine.memory.get(cell_id).cloned();
    let old_version = existing.as_ref().map(|r| r.version).unwrap_or(0);

    if !report.passed {
        let reason = if report.failure_reasons.is_empty() {
            "shadow_test failed".to_string()
        } else {
            report.failure_reasons.join("; ")
        };

        engine.bus.record(Trace {
            cell_id: cell_id.to_string(),
            action: format!(
                "{role}:meta_rollback(kept=v{old_version},rejected=v{candidate_version}): {reason}"
            ),
            confidence_delta: -0.05,
            timestamp_us: now_us(),
        });

        return Ok(HotSwapOutcome::RolledBack {
            cell_id: cell_id.to_string(),
            kept_version: old_version,
            rejected_version: candidate_version,
            reason,
            report,
        });
    }

    // Archive previous live version for rollback.
    let archived = existing.as_ref().map(|prev| ArchivedVersion {
        version: prev.version,
        so_path: prev.so_path.clone(),
        source_code: prev.source_code.clone(),
    });

    // Atomically swap live NativeRuntime Library cache handle to v+1.
    engine
        .runtime
        .preload(cell_id, candidate_version, candidate_so)
        .map_err(|e| format!("Hot-swap preload failed for {cell_id} v{candidate_version}: {e}"))?;

    // Promote v+1 in NeuronMemory and persist atomically.
    let updated = if let Some(prev) = existing {
        CellRecord {
            source_code: candidate_source.to_string(),
            so_path: candidate_so.to_string_lossy().to_string(),
            version: candidate_version,
            ..prev
        }
    } else {
        CellRecord {
            id: cell_id.to_string(),
            intent: intent_description.trim().to_string(),
            signature: signature.trim().to_string(),
            source_code: candidate_source.to_string(),
            so_path: candidate_so.to_string_lossy().to_string(),
            version: candidate_version,
            invocations: 0,
            failures: 0,
            error_history: Vec::new(),
            next_cells: HashMap::new(),
        }
    };
    engine.memory.upsert(updated);
    engine.memory.save()?;

    // Record swap Trace into SignalBus.
    engine.bus.record(Trace {
        cell_id: cell_id.to_string(),
        action: format!("{role}:meta_hot_swap(v{old_version}->v{candidate_version})"),
        confidence_delta: 0.10,
        timestamp_us: now_us(),
    });

    Ok(HotSwapOutcome::Swapped {
        cell_id: cell_id.to_string(),
        old_version,
        new_version: candidate_version,
        archived,
        report,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::demo_cells;
    use crate::signal::Intent;

    #[test]
    fn test_validate_llm_output_rejects_forbidden_constructs() {
        let valid = r#"pub fn cell_logic(input: &str, prior_failures: usize, current_confidence: f64) -> (String, f64, u8) {
    (format!("{input}:ok:{prior_failures}"), current_confidence, 3)
}"#;
        assert!(validate_llm_output(valid).is_ok());

        let with_unsafe = r#"pub fn cell_logic(input: &str, _: usize, c: f64) -> (String, f64, u8) {
    unsafe { (input.to_string(), c, 3) }
}"#;
        assert!(validate_llm_output(with_unsafe).is_err());

        let with_fs = r#"pub fn cell_logic(input: &str, _: usize, c: f64) -> (String, f64, u8) {
    let _ = std::fs::read_to_string("/etc/passwd");
    (input.to_string(), c, 3)
}"#;
        assert!(validate_llm_output(with_fs).is_err());

        let with_raw_ptr = r#"pub fn cell_logic(input: &str, _: usize, c: f64) -> (String, f64, u8) {
    let _p: *const u8 = input.as_ptr();
    (input.to_string(), c, 3)
}"#;
        assert!(validate_llm_output(with_raw_ptr).is_err());

        let with_extern = r#"extern "C" fn nope() {}
pub fn cell_logic(input: &str, _: usize, c: f64) -> (String, f64, u8) { (input.to_string(), c, 3) }"#;
        assert!(validate_llm_output(with_extern).is_err());

        let with_process = r#"pub fn cell_logic(input: &str, _: usize, c: f64) -> (String, f64, u8) {
    let _ = std::process::Command::new("ls");
    (input.to_string(), c, 3)
}"#;
        assert!(validate_llm_output(with_process).is_err());

        let with_include = r#"pub fn cell_logic(_: &str, _: usize, c: f64) -> (String, f64, u8) {
    (include_str!("Cargo.toml").to_string(), c, 3)
}"#;
        assert!(validate_llm_output(with_include).is_err());
    }

    #[test]
    fn test_shadow_test_and_rollback_preserves_live_version() {
        let test_dir = std::env::temp_dir().join(format!(
            "neural_invoke_v03c_rollback_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&test_dir);
        std::fs::create_dir_all(&test_dir).unwrap();

        let ws_lock = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.lock");
        if ws_lock.exists() {
            let _ = std::fs::copy(&ws_lock, test_dir.join("Cargo.lock"));
        }

        let mut engine = NeuralRuntime::new(&test_dir).expect("init runtime");
        let stage = demo_cells::optimizer_stage();
        let live_v1 = engine
            .ensure_cell_source(&stage.intent, &stage.signature, demo_cells::OPTIMIZER_CELL_RS)
            .expect("seed live v1");
        assert_eq!(live_v1.version, 1);

        // Compile a panicking v2 candidate
        let panicking_logic = r#"pub fn cell_logic(_input: &str, _prior_failures: usize, _c: f64) -> (String, f64, u8) {
    let empty: Vec<u8> = Vec::new();
    let _ = empty[0];
    ("never".to_string(), 0.0, 2)
}"#;
        let (cand_so, cand_src) =
            wrap_and_compile(&engine, &live_v1.id, "optimizer", 2, panicking_logic)
                .expect("compile panicking v2");

        let test_inputs = vec![
            Signal::new(Intent::Optimization, "case1", 0.75, "shadow"),
            Signal::new(Intent::Optimization, "case2", 0.60, "shadow"),
        ];

        let outcome = attempt_hot_swap(
            &mut engine,
            &live_v1.id,
            "optimizer",
            &stage.intent,
            &stage.signature,
            2,
            &cand_so,
            &cand_src,
            &test_inputs,
            500.0,
        )
        .expect("attempt_hot_swap");

        match outcome {
            HotSwapOutcome::RolledBack {
                kept_version,
                rejected_version,
                report,
                ..
            } => {
                assert_eq!(kept_version, 1);
                assert_eq!(rejected_version, 2);
                assert!(!report.passed);
                assert_eq!(report.panic_count, 2);
                // Empty confidences vector must yield 0.0 (never NaN).
                assert!(!report.avg_confidence.is_nan());
                assert_eq!(report.avg_confidence, 0.0);
            }
            HotSwapOutcome::Swapped { .. } => panic!("panicking candidate must be rolled back"),
        }

        // Verify live v1 is completely untouched in memory and still executes cleanly!
        let live_after = engine.memory.get(&live_v1.id).expect("live record");
        assert_eq!(live_after.version, 1);
        assert!(engine.runtime.is_cached(&live_v1.id, 1));

        let mut sig = Signal::new(Intent::Optimization, "live_check", 0.75, "test");
        let rep = engine
            .dispatch_stage(&stage, &mut sig)
            .expect("live v1 still works");
        assert_eq!(rep.version, 1);
        assert!(sig.payload.contains("[optimizer:tuned]"));

        drop(engine);
        let _ = std::fs::remove_dir_all(&test_dir);
    }

    #[test]
    fn test_hot_swap_promotes_v_plus_1_and_archives_v() {
        let test_dir = std::env::temp_dir().join(format!(
            "neural_invoke_v03c_hotswap_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&test_dir);
        std::fs::create_dir_all(&test_dir).unwrap();

        let ws_lock = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.lock");
        if ws_lock.exists() {
            let _ = std::fs::copy(&ws_lock, test_dir.join("Cargo.lock"));
        }

        let mut engine = NeuralRuntime::new(&test_dir).expect("init runtime");
        let stage = demo_cells::optimizer_stage();
        let live_v1 = engine
            .ensure_cell_source(&stage.intent, &stage.signature, demo_cells::OPTIMIZER_CELL_RS)
            .expect("seed live v1");
        assert_eq!(live_v1.version, 1);

        let improved_logic = r#"pub fn cell_logic(input: &str, prior_failures: usize, current_confidence: f64) -> (String, f64, u8) {
    if prior_failures > 0 {
        (format!("{input} | [optimizer:v2_guarded]"), (current_confidence - 0.30).clamp(0.0, 1.0), 2)
    } else {
        (format!("{input} | [optimizer:v2_turbo]"), (current_confidence + 0.10).clamp(0.0, 1.0), 3)
    }
}"#;
        let (cand_so, cand_src) =
            wrap_and_compile(&engine, &live_v1.id, "optimizer", 2, improved_logic)
                .expect("compile valid v2");

        let test_inputs = vec![
            Signal::new(Intent::Optimization, "bench1", 0.75, "shadow"),
            Signal::new(Intent::Optimization, "bench2", 0.80, "shadow"),
            Signal::new(Intent::Optimization, "bench3", 0.65, "shadow"),
        ];

        let outcome = attempt_hot_swap(
            &mut engine,
            &live_v1.id,
            "optimizer",
            &stage.intent,
            &stage.signature,
            2,
            &cand_so,
            &cand_src,
            &test_inputs,
            500.0,
        )
        .expect("attempt_hot_swap");

        match outcome {
            HotSwapOutcome::Swapped {
                old_version,
                new_version,
                archived,
                report,
                ..
            } => {
                assert_eq!(old_version, 1);
                assert_eq!(new_version, 2);
                assert!(report.passed);
                assert_eq!(report.panic_count, 0);
                assert_eq!(report.valid_outputs, 3);
                let arch = archived.expect("v1 archived for rollback");
                assert_eq!(arch.version, 1);
                assert!(Path::new(&arch.so_path).exists());
            }
            HotSwapOutcome::RolledBack { reason, .. } => {
                panic!("expected HotSwap to succeed, rolled back: {reason}")
            }
        }

        // Verify live routing now runs v2 and SignalBus recorded the hot-swap trace!
        assert_eq!(engine.memory.get(&live_v1.id).unwrap().version, 2);
        assert!(engine.runtime.is_cached(&live_v1.id, 2));
        assert!(engine
            .bus
            .traces()
            .iter()
            .any(|t| t.action.contains("meta_hot_swap(v1->v2)")));

        let mut sig = Signal::new(Intent::Optimization, "live_v2", 0.75, "test");
        let rep = engine
            .dispatch_stage(&stage, &mut sig)
            .expect("live v2 executes");
        assert_eq!(rep.version, 2);
        assert!(sig.payload.contains("[optimizer:v2_turbo]"));

        drop(engine);
        let _ = std::fs::remove_dir_all(&test_dir);
    }
}
