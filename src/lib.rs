pub mod memory;
pub mod runtime;
pub mod synthesizer;

use crate::memory::{push_bounded_error, CellRecord, ErrorEntry, NeuronMemory};
use crate::runtime::{ExecError, NativeRuntime};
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
    pub elapsed: Duration,
}

pub struct NeuralRuntime {
    pub memory: NeuronMemory,
    pub synthesizer: Synthesizer,
    pub runtime: NativeRuntime,
    last_cell_id: Option<String>,
}

impl NeuralRuntime {
    pub fn new(base_dir: impl Into<PathBuf>) -> Result<Self, String> {
        let base_dir = base_dir.into();
        let memory_path = base_dir.join("memory.json");
        let memory = NeuronMemory::load(memory_path)?;
        let synthesizer = Synthesizer::new(base_dir);
        let runtime = NativeRuntime::new();

        Ok(Self {
            memory,
            synthesizer,
            runtime,
            last_cell_id: None,
        })
    }

    pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.synthesizer = self.synthesizer.with_endpoint(endpoint);
        self
    }

    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.synthesizer = self.synthesizer.with_model(model);
        self
    }

    /// Invokes a cell by `intent` and `signature`, using Hot Path when available,
    /// Cold Path on first sight, and controlled Self-Healing on eligible failures.
    pub fn invoke(
        &mut self,
        intent: &str,
        signature: &str,
        input: &Value,
    ) -> Result<InvokeResult, String> {
        let start = Instant::now();
        let cell_id = NeuronMemory::compute_cell_id(intent, signature);
        let input_json = serde_json::to_string(input)
            .map_err(|e| format!("Failed to serialize input JSON: {e}"))?;

        if let Some(existing) = self.memory.get(&cell_id).cloned() {
            if Path::new(&existing.so_path).exists() {
                match self.runtime.execute(
                    &cell_id,
                    existing.version,
                    Path::new(&existing.so_path),
                    &input_json,
                ) {
                    Ok(out_str) => {
                        let output: Value = serde_json::from_str(&out_str).map_err(|e| {
                            format!("Cell {cell_id} returned invalid JSON output: {e}")
                        })?;
                        self.record_success(&cell_id)?;
                        return Ok(InvokeResult {
                            cell_id,
                            version: existing.version,
                            output,
                            path: ExecutionPath::Hot,
                            elapsed: start.elapsed(),
                        });
                    }
                    Err(exec_err) => {
                        match classify_runtime_error(&exec_err, existing.invocations) {
                            ErrorAction::ReturnToCaller => {
                                return Err(exec_err.to_string());
                            }
                            ErrorAction::SelfHeal(code) => {
                                let entry =
                                    ErrorEntry::runtime(code, &exec_err.to_string(), &input_json);
                                if let Some(rec) = self.memory.get_mut(&cell_id) {
                                    rec.failures += 1;
                                    rec.push_error(entry);
                                }
                                self.memory.save()?;

                                return self.run_synthesis_loop(
                                    &cell_id,
                                    intent,
                                    signature,
                                    &input_json,
                                    true,
                                    start,
                                );
                            }
                        }
                    }
                }
            }
        }

        // Cold Path: cell does not exist yet or its .so binary is missing on disk.
        self.run_synthesis_loop(&cell_id, intent, signature, &input_json, false, start)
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
        self.run_synthesis_loop(&cell_id, intent, signature, &input_json, true, start)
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
        start: Instant,
    ) -> Result<InvokeResult, String> {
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

            let synthesized_source = self.synthesizer.synthesize_source(&req)?;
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

            // Execute the newly promoted versioned .so (replaces cached Library handle).
            match self
                .runtime
                .execute(cell_id, candidate_version, &compiled_so, input_json)
            {
                Ok(out_str) => {
                    let output: Value = serde_json::from_str(&out_str).map_err(|e| {
                        format!("Cell {cell_id} returned invalid JSON output: {e}")
                    })?;
                    self.record_success(cell_id)?;

                    let path = if !is_repair && attempt == 1 {
                        ExecutionPath::Cold
                    } else {
                        let repair_attempts = if is_repair { attempt } else { attempt - 1 };
                        ExecutionPath::SelfHealed {
                            attempts: repair_attempts,
                        }
                    };

                    return Ok(InvokeResult {
                        cell_id: cell_id.to_string(),
                        version: candidate_version,
                        output,
                        path,
                        elapsed: start.elapsed(),
                    });
                }
                Err(exec_err) => {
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

    fn record_success(&mut self, cell_id: &str) -> Result<(), String> {
        if let Some(rec) = self.memory.get_mut(cell_id) {
            rec.invocations += 1;
        }
        if let Some(prev) = self.last_cell_id.as_deref() {
            self.memory.record_transition(prev, cell_id);
        }
        self.last_cell_id = Some(cell_id.to_string());
        self.memory.save()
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
