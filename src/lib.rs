pub mod bus;
pub mod memory;
pub mod meta;
pub mod observe;
pub mod parser_demo;
pub mod report;
pub mod runtime;
pub mod signal;
pub mod synthesizer;

use crate::bus::{ChainResult, PipelineStage, SignalBus, SignalGraph, StageReport};
use crate::memory::{push_bounded_error, CellRecord, ErrorEntry, NeuronMemory};
use crate::meta::MetaGuard;
use crate::runtime::{ExecError, NativeRuntime};
use crate::signal::Signal;
use crate::synthesizer::{SynthesisRequest, Synthesizer};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const MAX_RETRIES: u32 = 3;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutionPath {
    Cold,
    Hot,
    SelfHealed { attempts: u32 },
}

#[derive(Debug, Clone)]
pub struct InvokeResult {
    pub cell_id: String,
    pub version: u32,
    pub output: Value,
    pub path: ExecutionPath,
    /// Pure C-ABI `neural_exec` execution latency (excluding disk I/O and orchestration).
    pub exec_elapsed: Duration,
    /// End-to-end `invoke()` latency.
    pub elapsed: Duration,
}

#[derive(Debug, Clone)]
pub struct RawInvokeResult {
    pub cell_id: String,
    pub version: u32,
    pub output_json: String,
    pub path: ExecutionPath,
    pub exec_elapsed: Duration,
    pub elapsed: Duration,
    /// Populated if the cell panicked (`-99`) and was subsequently self-healed.
    pub recovered_panic: Option<String>,
}

pub struct NeuralRuntime {
    pub memory: NeuronMemory,
    pub bus: SignalBus,
    pub meta_guard: MetaGuard,
    pub synthesizer: Synthesizer,
    pub runtime: NativeRuntime,
    last_cell_id: Option<String>,
}

impl NeuralRuntime {
    pub fn new(base_dir: impl Into<PathBuf>) -> Result<Self, String> {
        let base_dir = base_dir.into();
        let memory_path = base_dir.join("memory.json");
        let memory = NeuronMemory::load(memory_path)?;
        let bus = SignalBus::open(&base_dir)?;
        let meta_guard = MetaGuard::open(&base_dir)?;
        let synthesizer = Synthesizer::new(base_dir);
        let mut runtime = NativeRuntime::new();

        // Preload existing compiled cells into the in-memory Library cache so Hot Path
        // invocations avoid dlopen overhead even right after process startup.
        for cell in memory.all_cells() {
            let so_path = Path::new(&cell.so_path);
            if so_path.exists() {
                let _ = runtime.preload(&cell.id, cell.version, so_path);
            }
        }

        Ok(Self {
            memory,
            bus,
            meta_guard,
            synthesizer,
            runtime,
            last_cell_id: None,
        })
    }

    pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.synthesizer.set_endpoint(endpoint);
        self
    }

    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.synthesizer.set_model(model);
        self
    }

    /// Flushes deferred Hot Path metadata (`memory.json`), episodic traces (`traces.jsonl`),
    /// and MetaGuard safety state (`meta_guard.json`) atomically to disk.
    pub fn flush_memory(&mut self) -> Result<(), String> {
        self.memory.flush()?;
        self.bus.flush()?;
        self.meta_guard.flush()
    }

    /// Dispatches a `Signal` through a single stage using this runtime's persistent `SignalBus`.
    pub fn dispatch_stage(
        &mut self,
        stage: &PipelineStage,
        signal: &mut Signal,
    ) -> Result<StageReport, String> {
        let mut bus = std::mem::take(&mut self.bus);
        let res = bus.dispatch_stage(self, stage, signal);
        self.bus = bus;
        res
    }

    /// Dispatches a `Signal` through a multi-cell chain using this runtime's persistent `SignalBus`.
    pub fn dispatch_chain(
        &mut self,
        stages: &[PipelineStage],
        signal: Signal,
    ) -> Result<ChainResult, String> {
        let mut bus = std::mem::take(&mut self.bus);
        let res = bus.dispatch_chain(self, stages, signal);
        self.bus = bus;
        res
    }

    /// Dispatches a `Signal` through a dynamic Intent-routed inline DAG using this runtime's
    /// persistent `SignalBus`.
    pub fn dispatch_graph(
        &mut self,
        graph: &SignalGraph,
        signal: Signal,
    ) -> Result<ChainResult, String> {
        let mut bus = std::mem::take(&mut self.bus);
        let res = bus.dispatch_graph(self, graph, signal);
        self.bus = bus;
        res
    }

    /// Invokes a cell by `intent` and `signature`, using Hot Path when available,
    /// Cold Path on first sight, and controlled Self-Healing on eligible failures.
    pub fn invoke(
        &mut self,
        intent: &str,
        signature: &str,
        input: &Value,
    ) -> Result<InvokeResult, String> {
        let input_json = serde_json::to_string(input)
            .map_err(|e| format!("Failed to serialize input JSON: {e}"))?;
        let raw = self.invoke_raw_json(intent, signature, &input_json)?;
        let output: Value = serde_json::from_str(&raw.output_json)
            .map_err(|e| format!("Cell {} returned invalid JSON output: {e}", raw.cell_id))?;
        Ok(InvokeResult {
            cell_id: raw.cell_id,
            version: raw.version,
            output,
            path: raw.path,
            exec_elapsed: raw.exec_elapsed,
            elapsed: raw.elapsed,
        })
    }

    /// Low-overhead raw JSON invocation path used by `SignalBus` to avoid redundant
    /// intermediate `serde_json::Value` allocations on the host side.
    pub fn invoke_raw_json(
        &mut self,
        intent: &str,
        signature: &str,
        input_json: &str,
    ) -> Result<RawInvokeResult, String> {
        let start = Instant::now();
        let cell_id = NeuronMemory::compute_cell_id(intent, signature);

        if let Some((version, invocations, so_path)) = self
            .memory
            .get(&cell_id)
            .map(|r| (r.version, r.invocations, r.so_path.clone()))
        {
            let so_path_ref = Path::new(&so_path);
            let is_ready = self.runtime.is_cached(&cell_id, version) || so_path_ref.exists();
            if is_ready {
                match self
                    .runtime
                    .execute(&cell_id, version, so_path_ref, input_json)
                {
                    Ok(exec_out) => {
                        // Hot Path: update counters in memory without blocking on disk fsync.
                        self.record_success(&cell_id, false)?;
                        return Ok(RawInvokeResult {
                            cell_id,
                            version,
                            output_json: exec_out.payload,
                            path: ExecutionPath::Hot,
                            exec_elapsed: exec_out.exec_elapsed,
                            elapsed: start.elapsed(),
                            recovered_panic: None,
                        });
                    }
                    Err(exec_err) => {
                        match classify_runtime_error(&exec_err, invocations) {
                            ErrorAction::ReturnToCaller => {
                                return Err(exec_err.to_string());
                            }
                            ErrorAction::SelfHeal(code) => {
                                let panic_note = match &exec_err {
                                    ExecError::Panic(m) => Some(m.clone()),
                                    _ => None,
                                };
                                let entry =
                                    ErrorEntry::runtime(code, &exec_err.to_string(), input_json);
                                if let Some(rec) = self.memory.get_mut(&cell_id) {
                                    rec.failures += 1;
                                    rec.push_error(entry);
                                }
                                self.memory.save()?;

                                return self.run_synthesis_loop(
                                    &cell_id,
                                    intent,
                                    signature,
                                    input_json,
                                    true,
                                    panic_note,
                                    start,
                                );
                            }
                        }
                    }
                }
            }
        }

        // Cold Path: cell does not exist yet or its .so binary is missing on disk.
        self.run_synthesis_loop(&cell_id, intent, signature, input_json, false, None, start)
    }

    /// Forces re-synthesis of an existing or new cell via the Cold Path / Self-Healing loop.
    pub fn repair(
        &mut self,
        intent: &str,
        signature: &str,
        input: &Value,
    ) -> Result<InvokeResult, String> {
        let start = Instant::now();
        let cell_id = NeuronMemory::compute_cell_id(intent, signature);
        let input_json = serde_json::to_string(input)
            .map_err(|e| format!("Failed to serialize input JSON: {e}"))?;
        let raw =
            self.run_synthesis_loop(&cell_id, intent, signature, &input_json, true, None, start)?;
        let output: Value = serde_json::from_str(&raw.output_json)
            .map_err(|e| format!("Cell {} returned invalid JSON output: {e}", raw.cell_id))?;
        Ok(InvokeResult {
            cell_id: raw.cell_id,
            version: raw.version,
            output,
            path: raw.path,
            exec_elapsed: raw.exec_elapsed,
            elapsed: raw.elapsed,
        })
    }

    /// Ensures a cell with the given source code is compiled, registered, and preloaded in cache.
    /// Skips recompilation if the exact same source code is already compiled on disk.
    pub fn ensure_cell_source(
        &mut self,
        intent: &str,
        signature: &str,
        source_code: &str,
    ) -> Result<CellRecord, String> {
        let cell_id = NeuronMemory::compute_cell_id(intent, signature);
        if let Some(existing) = self.memory.get(&cell_id).cloned() {
            let so_path = Path::new(&existing.so_path);
            if existing.source_code == source_code && so_path.exists() {
                self.runtime
                    .preload(&cell_id, existing.version, so_path)
                    .map_err(|e| e.to_string())?;
                return Ok(existing);
            }
        }
        self.seed_cell_source(intent, signature, source_code)
    }

    /// Compiles and registers a specific `src/cell.rs` implementation directly (useful for testing
    /// and demonstrating self-healing from a known faulty cell).
    pub fn seed_cell_source(
        &mut self,
        intent: &str,
        signature: &str,
        source_code: &str,
    ) -> Result<CellRecord, String> {
        let cell_id = NeuronMemory::compute_cell_id(intent, signature);
        let next_version = self
            .memory
            .get(&cell_id)
            .map(|r| r.version + 1)
            .unwrap_or(1);

        let so_path = self
            .synthesizer
            .compile_cell(&cell_id, next_version, source_code)
            .map_err(|e| format!("Failed to compile seeded cell {cell_id}: {}", e.stderr))?;

        // Preload immediately into the in-memory Library cache.
        self.runtime
            .preload(&cell_id, next_version, &so_path)
            .map_err(|e| e.to_string())?;

        let record = CellRecord {
            id: cell_id.clone(),
            intent: intent.trim().to_string(),
            signature: signature.trim().to_string(),
            source_code: source_code.to_string(),
            so_path: so_path.to_string_lossy().to_string(),
            version: next_version,
            invocations: 0,
            failures: 0,
            error_history: Vec::new(),
            next_cells: HashMap::new(),
        };

        self.memory.upsert(record.clone());
        self.memory.save()?;
        Ok(record)
    }

    fn run_synthesis_loop(
        &mut self,
        cell_id: &str,
        intent: &str,
        signature: &str,
        input_json: &str,
        is_repair: bool,
        mut recovered_panic: Option<String>,
        start: Instant,
    ) -> Result<RawInvokeResult, String> {
        let mut error_history = self
            .memory
            .get(cell_id)
            .map(|r| r.error_history.clone())
            .unwrap_or_default();
        let mut previous_source = self
            .memory
            .get(cell_id)
            .map(|r| r.source_code.clone());
        let mut base_version = self.memory.get(cell_id).map(|r| r.version).unwrap_or(0);

        let max_attempts = if is_repair {
            MAX_RETRIES
        } else {
            MAX_RETRIES + 1
        };

        for attempt in 1..=max_attempts {
            let req = SynthesisRequest {
                intent,
                signature,
                previous_source: previous_source.as_deref(),
                error_history: &error_history,
            };

            let synthesized_source = self.synthesizer.synthesize_source(&req).map_err(|e| {
                if let Some(ref panic_msg) = recovered_panic {
                    format!("panic (-99): {panic_msg}; self-healing failed: {e}")
                } else {
                    e
                }
            })?;
            let candidate_version = base_version + 1;

            let compiled_so = match self.synthesizer.compile_cell(
                cell_id,
                candidate_version,
                &synthesized_source,
            ) {
                Ok(path) => path,
                Err(compile_err) => {
                    let entry = ErrorEntry::compile(compile_err.exit_code, &compile_err.stderr);
                    push_bounded_error(&mut error_history, entry.clone());
                    previous_source = Some(synthesized_source);

                    // Record error history without overwriting a previously working cell version.
                    if let Some(rec) = self.memory.get_mut(cell_id) {
                        rec.failures += 1;
                        rec.push_error(entry);
                        let _ = self.memory.save();
                    }

                    if attempt == max_attempts {
                        return Err(format!(
                            "Compilation failed for {cell_id} after {attempt} attempt(s): {}",
                            compile_err.stderr
                        ));
                    }
                    continue;
                }
            };

            // Atomic promotion: update memory.json only after compilation succeeds.
            let so_path_str = compiled_so.to_string_lossy().to_string();
            let updated_record = if let Some(existing) = self.memory.get(cell_id).cloned() {
                CellRecord {
                    source_code: synthesized_source.clone(),
                    so_path: so_path_str.clone(),
                    version: candidate_version,
                    error_history: error_history.clone(),
                    ..existing
                }
            } else {
                CellRecord {
                    id: cell_id.to_string(),
                    intent: intent.trim().to_string(),
                    signature: signature.trim().to_string(),
                    source_code: synthesized_source.clone(),
                    so_path: so_path_str.clone(),
                    version: candidate_version,
                    invocations: 0,
                    failures: 0,
                    error_history: error_history.clone(),
                    next_cells: HashMap::new(),
                }
            };
            self.memory.upsert(updated_record);
            self.memory.save()?;
            base_version = candidate_version;

            // Preload the newly promoted versioned .so into the in-memory Library cache
            // immediately after Cold Path / Self-Healing compilation.
            self.runtime
                .preload(cell_id, candidate_version, &compiled_so)
                .map_err(|e| e.to_string())?;

            // Execute the newly promoted versioned .so from cache.
            match self
                .runtime
                .execute(cell_id, candidate_version, &compiled_so, input_json)
            {
                Ok(exec_out) => {
                    self.record_success(cell_id, true)?;

                    let path = if !is_repair && attempt == 1 {
                        ExecutionPath::Cold
                    } else {
                        let repair_attempts = if is_repair { attempt } else { attempt - 1 };
                        ExecutionPath::SelfHealed {
                            attempts: repair_attempts,
                        }
                    };

                    return Ok(RawInvokeResult {
                        cell_id: cell_id.to_string(),
                        version: candidate_version,
                        output_json: exec_out.payload,
                        path,
                        exec_elapsed: exec_out.exec_elapsed,
                        elapsed: start.elapsed(),
                        recovered_panic,
                    });
                }
                Err(exec_err) => {
                    if let ExecError::Panic(ref m) = exec_err {
                        recovered_panic = Some(m.clone());
                    }
                    let invocations = self
                        .memory
                        .get(cell_id)
                        .map(|r| r.invocations)
                        .unwrap_or(0);

                    match classify_runtime_error(&exec_err, invocations) {
                        ErrorAction::ReturnToCaller => {
                            return Err(exec_err.to_string());
                        }
                        ErrorAction::SelfHeal(code) => {
                            let entry =
                                ErrorEntry::runtime(code, &exec_err.to_string(), input_json);
                            push_bounded_error(&mut error_history, entry.clone());
                            previous_source = Some(synthesized_source);

                            if let Some(rec) = self.memory.get_mut(cell_id) {
                                rec.failures += 1;
                                rec.push_error(entry);
                                self.memory.save()?;
                            }

                            if attempt == max_attempts {
                                return Err(format!(
                                    "Runtime self-healing failed for {cell_id} after {attempt} attempt(s): {exec_err}"
                                ));
                            }
                        }
                    }
                }
            }
        }

        Err(format!(
            "Cell {cell_id} exhausted maximum retry attempts ({MAX_RETRIES})"
        ))
    }

    fn record_success(&mut self, cell_id: &str, persist_now: bool) -> Result<(), String> {
        if let Some(rec) = self.memory.get_mut(cell_id) {
            rec.invocations += 1;
        }
        if let Some(prev) = self.last_cell_id.as_deref() {
            self.memory.record_transition(prev, cell_id);
        }
        self.last_cell_id = Some(cell_id.to_string());
        if persist_now {
            self.memory.save()
        } else {
            self.memory.mark_dirty();
            Ok(())
        }
    }
}

impl Drop for NeuralRuntime {
    fn drop(&mut self) {
        let _ = self.memory.flush();
        let _ = self.bus.flush();
        let _ = self.meta_guard.flush();
    }
}

enum ErrorAction {
    ReturnToCaller,
    SelfHeal(i32),
}

/// Classifies runtime errors according to SPEC.md §5:
/// - `-3` (`OutputTooLarge`): never triggers self-healing.
/// - `-1` (`InvalidInput`): self-heal only on Cold Path (`invocations == 0`); on Hot Path return to caller.
/// - `-99` (`Panic`) & `-2` (`RuntimeError`): eligible for self-healing.
fn classify_runtime_error(err: &ExecError, invocations: u64) -> ErrorAction {
    match err {
        ExecError::OutputTooLarge { .. } | ExecError::LoadError(_) => ErrorAction::ReturnToCaller,
        ExecError::InvalidInput(_) => {
            if invocations == 0 {
                ErrorAction::SelfHeal(-1)
            } else {
                ErrorAction::ReturnToCaller
            }
        }
        ExecError::RuntimeError(_) => ErrorAction::SelfHeal(-2),
        ExecError::Panic(_) => ErrorAction::SelfHeal(-99),
        ExecError::UnknownStatus { code, .. } => ErrorAction::SelfHeal(*code),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_error_classification_rules() {
        assert!(matches!(
            classify_runtime_error(
                &ExecError::OutputTooLarge {
                    required: 100,
                    max: 50
                },
                0
            ),
            ErrorAction::ReturnToCaller
        ));
        assert!(matches!(
            classify_runtime_error(&ExecError::InvalidInput("bad".into()), 0),
            ErrorAction::SelfHeal(-1)
        ));
        assert!(matches!(
            classify_runtime_error(&ExecError::InvalidInput("bad".into()), 5),
            ErrorAction::ReturnToCaller
        ));
        assert!(matches!(
            classify_runtime_error(&ExecError::RuntimeError("div0".into()), 5),
            ErrorAction::SelfHeal(-2)
        ));
        assert!(matches!(
            classify_runtime_error(&ExecError::Panic("oob".into()), 5),
            ErrorAction::SelfHeal(-99)
        ));
    }

    #[test]
    fn test_hot_path_panic_capture_and_buffer_resize() {
        let test_dir = std::env::temp_dir().join(format!(
            "neural_invoke_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&test_dir);
        std::fs::create_dir_all(&test_dir).unwrap();

        // Copy workspace Cargo.lock so compiled test cells can build completely offline.
        let ws_lock = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.lock");
        if ws_lock.exists() {
            let _ = std::fs::copy(&ws_lock, test_dir.join("Cargo.lock"));
        }

        let mut engine = NeuralRuntime::new(&test_dir).expect("init runtime");

        // 1. Seed a valid cell and verify immediate preload + fast Hot Path.
        let sum_src = r#"use serde_json::{json, Value};
pub fn run(input: Value) -> Result<Value, String> {
    let a = input["a"].as_i64().ok_or("missing a")?;
    let b = input["b"].as_i64().ok_or("missing b")?;
    Ok(json!({ "sum": a + b }))
}
"#;
        let rec = engine
            .seed_cell_source("add two ints", "{ a: int, b: int } -> { sum: int }", sum_src)
            .expect("seed sum cell");
        assert!(engine.runtime.is_cached(&rec.id, rec.version));

        let res = engine
            .invoke(
                "add two ints",
                "{ a: int, b: int } -> { sum: int }",
                &json!({ "a": 19, "b": 23 }),
            )
            .expect("hot path invoke");
        assert_eq!(res.path, ExecutionPath::Hot);
        assert_eq!(res.output, json!({ "sum": 42 }));
        assert!(
            res.exec_elapsed.as_micros() < 500,
            "expected fast C-ABI execution, got {:?}",
            res.exec_elapsed
        );

        // 2. Seed a panicking cell and verify -99 captures exact panic message + src/cell.rs location.
        let panic_src = r#"use serde_json::Value;
pub fn run(_input: Value) -> Result<Value, String> {
    let empty: Vec<i32> = Vec::new();
    let _ = empty[0];
    Ok(Value::Null)
}
"#;
        let panic_rec = engine
            .seed_cell_source("panic cell", "{} -> null", panic_src)
            .expect("seed panic cell");
        let panic_err = engine
            .runtime
            .execute(
                &panic_rec.id,
                panic_rec.version,
                Path::new(&panic_rec.so_path),
                "{}",
            )
            .expect_err("expected panic error");
        match panic_err {
            ExecError::Panic(msg) => {
                assert!(
                    msg.contains("index out of bounds") && msg.contains("src/cell.rs:"),
                    "expected panic message with location, got: {msg}"
                );
            }
            other => panic!("expected ExecError::Panic, got {other:?}"),
        }

        // 3. Seed a large-output cell (> 4 KiB) to verify transparent -3 buffer resize.
        let big_src = r#"use serde_json::{json, Value};
pub fn run(_input: Value) -> Result<Value, String> {
    Ok(json!({ "blob": "x".repeat(12000) }))
}
"#;
        let _big_rec = engine
            .seed_cell_source("big output", "{} -> { blob: string }", big_src)
            .expect("seed big cell");
        let big_res = engine
            .invoke("big output", "{} -> { blob: string }", &json!({}))
            .expect("large output invoke");
        assert_eq!(
            big_res.output["blob"].as_str().map(str::len),
            Some(12000)
        );

        drop(engine);
        let _ = std::fs::remove_dir_all(&test_dir);
    }

    #[test]
    fn test_v02_signal_bus_three_cell_pipeline_and_panic_resilience() {
        use crate::bus::{demo_cells, PipelineStage, SignalBus};
        use crate::signal::{Intent, Signal};

        let test_dir = std::env::temp_dir().join(format!(
            "neural_invoke_v02_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&test_dir);
        std::fs::create_dir_all(&test_dir).unwrap();

        let ws_lock = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.lock");
        if ws_lock.exists() {
            let _ = std::fs::copy(&ws_lock, test_dir.join("Cargo.lock"));
        }

        // Point to an unreachable port so panic resilience is verified without needing a live LLM.
        let mut engine = NeuralRuntime::new(&test_dir)
            .expect("init runtime")
            .with_endpoint("http://127.0.0.1:1/v1/chat/completions");

        let stage_a = demo_cells::optimizer_stage();
        let stage_b = demo_cells::critique_stage();
        let stage_c = demo_cells::synthesize_stage();

        engine
            .ensure_cell_source(&stage_a.intent, &stage_a.signature, demo_cells::OPTIMIZER_CELL_RS)
            .expect("compile A");
        engine
            .ensure_cell_source(&stage_b.intent, &stage_b.signature, demo_cells::CRITIQUE_CELL_RS)
            .expect("compile B");
        engine
            .ensure_cell_source(&stage_c.intent, &stage_c.signature, demo_cells::SYNTHESIZE_CELL_RS)
            .expect("compile C");

        let pipeline = vec![stage_a, stage_b, stage_c];
        let mut bus = SignalBus::new();

        // 1. Clean 3-cell chain A -> B -> C (no prior failures in bus).
        let initial_payload = "plan:reduce_latency";
        let sig1 = Signal::new(Intent::Optimization, initial_payload, 0.75, "test");
        let res1 = bus
            .dispatch_chain(&mut engine, &pipeline, sig1)
            .expect("clean chain");

        assert_ne!(res1.signal.payload, initial_payload);
        assert_eq!(res1.signal.intent, Intent::Optimization);
        assert!(res1.signal.payload.contains("success_rate=1.00"));
        assert_eq!(res1.signal.history.len(), 3);
        assert_eq!(bus.traces().len(), 3);

        // 2. Panicking cell (-99) does NOT crash SignalBus and records a negative Trace (< -0.2).
        let panic_stage = PipelineStage::new(
            "faulty_probe",
            "Deliberately panicking probe cell",
            demo_cells::SIGNAL_SIGNATURE,
        );
        let panic_src = r#"use serde_json::Value;
pub fn run(_input: Value) -> Result<Value, String> {
    let v: Vec<u8> = Vec::new();
    let _ = v[0];
    Ok(Value::Null)
}
"#;
        engine
            .ensure_cell_source(&panic_stage.intent, &panic_stage.signature, panic_src)
            .expect("compile faulty probe");

        let mut probe_sig = Signal::new(Intent::Query, "probe", 0.80, "test");
        let probe_report = bus
            .dispatch_stage(&mut engine, &panic_stage, &mut probe_sig)
            .expect("SignalBus must survive cell panic");
        assert!(probe_report.recovered_from_panic);
        let last_trace = bus.traces().last().expect("panic trace recorded");
        assert!(
            last_trace.confidence_delta < -0.2,
            "expected negative confidence_delta < -0.2, got {}",
            last_trace.confidence_delta
        );

        // 3. Second A -> B -> C chain now sees the negative trace in memory_context:
        //    A lowers confidence (0.75 -> 0.40 < 0.5),
        //    B switches intent Optimization -> Correction,
        //    C computes success_rate from history (0/2 = 0.00).
        let sig2 = Signal::new(Intent::Optimization, initial_payload, 0.75, "test");
        let res2 = bus
            .dispatch_chain(&mut engine, &pipeline, sig2)
            .expect("adaptive chain");

        assert_ne!(res2.signal.payload, initial_payload);
        assert_eq!(res2.signal.intent, Intent::Correction);
        assert!(
            res2.signal.payload.contains("success_rate=0.00"),
            "expected success_rate=0.00 in payload, got {}",
            res2.signal.payload
        );
        assert_eq!(res2.signal.history.len(), 3);
        // 3 (run1) + 1 (panic) + 3 (run2) = 7 traces recorded in bus
        assert_eq!(bus.traces().len(), 7);

        drop(engine);
        let _ = std::fs::remove_dir_all(&test_dir);
    }

    #[test]
    fn test_v03a_persistent_episodic_traces_across_restart() {
        use crate::bus::{demo_cells, PipelineStage, TRACES_FILENAME};
        use crate::signal::{Intent, Signal};

        let test_dir = std::env::temp_dir().join(format!(
            "neural_invoke_v03a_restart_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&test_dir);
        std::fs::create_dir_all(&test_dir).unwrap();

        let ws_lock = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.lock");
        if ws_lock.exists() {
            let _ = std::fs::copy(&ws_lock, test_dir.join("Cargo.lock"));
        }

        let stage_a = demo_cells::optimizer_stage();
        let stage_b = demo_cells::critique_stage();
        let stage_c = demo_cells::synthesize_stage();
        let pipeline = vec![stage_a.clone(), stage_b.clone(), stage_c.clone()];

        // --- Instance 1: record a -99 panic (delta < -0.2), flush to disk, and drop ---
        {
            let mut engine1 = NeuralRuntime::new(&test_dir)
                .expect("init instance 1")
                .with_endpoint("http://127.0.0.1:1/v1/chat/completions");

            engine1
                .ensure_cell_source(&stage_a.intent, &stage_a.signature, demo_cells::OPTIMIZER_CELL_RS)
                .expect("compile A");
            engine1
                .ensure_cell_source(&stage_b.intent, &stage_b.signature, demo_cells::CRITIQUE_CELL_RS)
                .expect("compile B");
            engine1
                .ensure_cell_source(&stage_c.intent, &stage_c.signature, demo_cells::SYNTHESIZE_CELL_RS)
                .expect("compile C");

            let panic_stage = PipelineStage::new(
                "faulty_probe",
                "Deliberately panicking probe cell for restart persistence",
                demo_cells::SIGNAL_SIGNATURE,
            );
            let panic_src = r#"use serde_json::Value;
pub fn run(_input: Value) -> Result<Value, String> {
    let v: Vec<u8> = Vec::new();
    let _ = v[0];
    Ok(Value::Null)
}
"#;
            engine1
                .ensure_cell_source(&panic_stage.intent, &panic_stage.signature, panic_src)
                .expect("compile faulty probe");

            let mut probe_sig = Signal::new(Intent::Query, "probe", 0.80, "instance_1");
            let rep = engine1
                .dispatch_stage(&panic_stage, &mut probe_sig)
                .expect("instance 1 survives panic");
            assert!(rep.recovered_from_panic);
            assert!(engine1.bus.is_dirty());

            let last = engine1.bus.traces().last().expect("panic trace recorded");
            assert!(last.confidence_delta < -0.2);

            engine1.flush_memory().expect("flush traces to disk");
            assert!(!engine1.bus.is_dirty());
        }

        assert!(
            test_dir.join(TRACES_FILENAME).exists(),
            "traces.jsonl must exist after flush"
        );

        // --- Instance 2: fresh startup loads traces.jsonl automatically and reacts immediately ---
        {
            let mut engine2 = NeuralRuntime::new(&test_dir).expect("init instance 2");
            assert_eq!(
                engine2.bus.traces().len(),
                1,
                "instance 2 should load the persisted panic trace on startup"
            );

            let sig = Signal::new(
                Intent::Optimization,
                "plan:post_restart_query",
                0.75,
                "instance_2",
            );
            let res = engine2
                .dispatch_chain(&pipeline, sig)
                .expect("instance 2 adaptive chain");

            // On the VERY FIRST call after restart, optimizer sees the persisted -99 failure
            // in memory_context and critique escalates Optimization -> Correction.
            assert_eq!(res.signal.intent, Intent::Correction);
            assert!(
                res.signal
                    .payload
                    .contains("optimizer:detected_1_prior_failure(s)"),
                "optimizer did not react to persisted panic: {}",
                res.signal.payload
            );
            assert!(
                res.signal.payload.contains("critique:escalated_to_Correction"),
                "critique did not escalate: {}",
                res.signal.payload
            );
            assert!(
                res.signal.payload.contains("success_rate=0.00"),
                "synthesize did not compute expected success_rate: {}",
                res.signal.payload
            );
        }

        let _ = std::fs::remove_dir_all(&test_dir);
    }

    #[test]
    fn test_v03b_dynamic_intent_dag_and_confidence_decay_recovery() {
        use crate::bus::{demo_cells, PipelineStage};
        use crate::signal::{Intent, Signal};

        let test_dir = std::env::temp_dir().join(format!(
            "neural_invoke_v03b_dag_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&test_dir);
        std::fs::create_dir_all(&test_dir).unwrap();

        let ws_lock = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.lock");
        if ws_lock.exists() {
            let _ = std::fs::copy(&ws_lock, test_dir.join("Cargo.lock"));
        }

        let mut engine = NeuralRuntime::new(&test_dir)
            .expect("init runtime")
            .with_endpoint("http://127.0.0.1:1/v1/chat/completions");

        let stage_a = demo_cells::optimizer_stage();
        let stage_b = demo_cells::critique_stage();
        let stage_c = demo_cells::synthesize_stage();
        let stage_r = demo_cells::remediate_stage();

        engine
            .ensure_cell_source(&stage_a.intent, &stage_a.signature, demo_cells::OPTIMIZER_CELL_RS)
            .expect("compile A");
        engine
            .ensure_cell_source(&stage_b.intent, &stage_b.signature, demo_cells::CRITIQUE_CELL_RS)
            .expect("compile B");
        engine
            .ensure_cell_source(&stage_c.intent, &stage_c.signature, demo_cells::SYNTHESIZE_CELL_RS)
            .expect("compile C");
        engine
            .ensure_cell_source(&stage_r.intent, &stage_r.signature, demo_cells::REMEDIATE_CELL_RS)
            .expect("compile R");

        let dag = demo_cells::perspective_dag();

        // 1. Clean run -> Optimization branch routes to `synthesize`.
        let res_clean = engine
            .dispatch_graph(
                &dag,
                Signal::new(Intent::Optimization, "plan:v03b", 0.75, "dag_test"),
            )
            .expect("clean DAG run");
        assert_eq!(res_clean.signal.intent, Intent::Optimization);
        assert_eq!(res_clean.stages.len(), 3);
        assert_eq!(res_clean.stages[2].stage_name, "synthesize");
        assert!(res_clean.signal.payload.contains("[synthesize:"));

        // 2. Inject a -99 panic into the bus -> Correction branch routes to `remediate`.
        let panic_stage = PipelineStage::new(
            "faulty_probe",
            "Deliberately panicking probe cell for DAG branching",
            demo_cells::SIGNAL_SIGNATURE,
        );
        let panic_src = r#"use serde_json::Value;
pub fn run(_input: Value) -> Result<Value, String> {
    let v: Vec<u8> = Vec::new();
    let _ = v[0];
    Ok(Value::Null)
}
"#;
        engine
            .ensure_cell_source(&panic_stage.intent, &panic_stage.signature, panic_src)
            .expect("compile faulty probe");
        let mut probe = Signal::new(Intent::Query, "probe", 0.80, "dag_test");
        let rep = engine
            .dispatch_stage(&panic_stage, &mut probe)
            .expect("survive panic");
        assert!(rep.recovered_from_panic);

        let res_degraded = engine
            .dispatch_graph(
                &dag,
                Signal::new(Intent::Optimization, "plan:v03b", 0.75, "dag_test"),
            )
            .expect("degraded DAG run");
        assert_eq!(res_degraded.signal.intent, Intent::Correction);
        assert_eq!(res_degraded.stages.len(), 3);
        assert_eq!(res_degraded.stages[2].stage_name, "remediate");
        assert!(res_degraded.signal.payload.contains("[remediate:fallback_applied"));

        // 3. Confidence decay recovery: subsequent runs push the old -99 panic down the
        //    exponential decay window (0.85^age) until its decayed delta rises above -0.20,
        //    automatically restoring the Optimization -> synthesize branch.
        let mut recovered = false;
        for _ in 0..5 {
            let res = engine
                .dispatch_graph(
                    &dag,
                    Signal::new(Intent::Optimization, "plan:v03b", 0.75, "dag_test"),
                )
                .expect("recovery DAG run");
            if res.signal.intent == Intent::Optimization
                && res.stages[2].stage_name == "synthesize"
            {
                recovered = true;
                break;
            }
        }
        assert!(
            recovered,
            "DAG did not recover back to Optimization -> synthesize after confidence decay"
        );

        drop(engine);
        let _ = std::fs::remove_dir_all(&test_dir);
    }
}
