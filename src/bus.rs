use crate::memory::NeuronMemory;
use crate::signal::{now_us, Intent, Signal, Trace};
use crate::{ExecutionPath, NeuralRuntime};
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const DEFAULT_CONTEXT_WINDOW: usize = 16;
pub const DEFAULT_DECAY_FACTOR: f64 = 0.85;
pub const DECAY_SEVERE: f64 = 0.95;
pub const DECAY_MINOR_NEGATIVE: f64 = 0.80;
pub const DECAY_POSITIVE: f64 = 0.85;
pub const DEFAULT_MAX_HOPS: usize = 16;
pub const MAX_PERSISTED_TRACES: usize = 1000;
pub const TRACES_FILENAME: &str = "traces.jsonl";

/// Declarative stage in an inline `SignalBus` pipeline.
#[derive(Debug, Clone)]
pub struct PipelineStage {
    pub name: String,
    pub intent: String,
    pub signature: String,
}

impl PipelineStage {
    pub fn new(
        name: impl Into<String>,
        intent: impl Into<String>,
        signature: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            intent: intent.into(),
            signature: signature.into(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct StageReport {
    pub stage_name: String,
    pub cell_id: String,
    pub version: u32,
    pub path: ExecutionPath,
    pub exec_elapsed: Duration,
    pub stage_elapsed: Duration,
    pub recovered_from_panic: bool,
}

#[derive(Debug, Clone)]
pub struct ChainResult {
    pub signal: Signal,
    pub stages: Vec<StageReport>,
    pub total_c_abi_elapsed: Duration,
    pub total_elapsed: Duration,
}

/// Routing rule evaluated synchronously after a DAG node finishes executing.
#[derive(Debug, Clone)]
pub enum RouteRule {
    /// Always continue to the named stage.
    Always(String),
    /// Branch dynamically based on `Signal.intent`.
    ByIntent {
        routes: Vec<(Intent, String)>,
        default: Option<String>,
    },
    /// Terminal node (end of DAG execution).
    End,
}

impl RouteRule {
    pub fn always(next: impl Into<String>) -> Self {
        Self::Always(next.into())
    }

    pub fn by_intent(routes: Vec<(Intent, String)>, default: Option<String>) -> Self {
        Self::ByIntent { routes, default }
    }

    pub fn resolve(&self, intent: Intent) -> Option<&str> {
        match self {
            RouteRule::Always(next) => Some(next.as_str()),
            RouteRule::ByIntent { routes, default } => routes
                .iter()
                .find(|(k, _)| *k == intent)
                .map(|(_, target)| target.as_str())
                .or(default.as_deref()),
            RouteRule::End => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GraphNode {
    pub stage: PipelineStage,
    pub next: RouteRule,
}

/// Synchronous, single-threaded inline DAG for Intent-driven routing across compiled `.so` cells.
#[derive(Debug, Clone)]
pub struct SignalGraph {
    entry: String,
    nodes: HashMap<String, GraphNode>,
    max_hops: usize,
}

impl SignalGraph {
    pub fn new(entry: impl Into<String>) -> Self {
        Self {
            entry: entry.into(),
            nodes: HashMap::new(),
            max_hops: DEFAULT_MAX_HOPS,
        }
    }

    pub fn add_node(mut self, stage: PipelineStage, next: RouteRule) -> Self {
        self.nodes
            .insert(stage.name.clone(), GraphNode { stage, next });
        self
    }

    pub fn with_max_hops(mut self, max_hops: usize) -> Self {
        self.max_hops = max_hops;
        self
    }

    pub fn entry(&self) -> &str {
        &self.entry
    }

    pub fn node(&self, name: &str) -> Option<&GraphNode> {
        self.nodes.get(name)
    }
}

/// Single-threaded, synchronous inline SignalBus for routing `Signal` envelopes across
/// compiled C-ABI `.so` cells without passing raw bus pointers across the FFI boundary.
///
/// Supports optional persistent episodic memory (`traces.jsonl`) with `dirty` tracking,
/// explicit `flush()`, automatic `Drop` flushing, and step-based confidence decay so old
/// failures fade as subsequent clean runs succeed.
#[derive(Debug)]
pub struct SignalBus {
    path: Option<PathBuf>,
    traces: Vec<Trace>,
    context_window: usize,
    decay_severe: f64,
    decay_minor_negative: f64,
    decay_positive: f64,
    dirty: bool,
}

impl Default for SignalBus {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for SignalBus {
    fn drop(&mut self) {
        let _ = self.flush();
    }
}

impl SignalBus {
    /// Creates an in-memory-only `SignalBus` (no disk persistence).
    pub fn new() -> Self {
        Self {
            path: None,
            traces: Vec::new(),
            context_window: DEFAULT_CONTEXT_WINDOW,
            decay_severe: DECAY_SEVERE,
            decay_minor_negative: DECAY_MINOR_NEGATIVE,
            decay_positive: DECAY_POSITIVE,
            dirty: false,
        }
    }

    /// Opens persistent episodic trace storage at `<base_dir>/traces.jsonl`, loading any
    /// existing traces automatically.
    pub fn open(base_dir: impl AsRef<Path>) -> Result<Self, String> {
        Self::load(base_dir.as_ref().join(TRACES_FILENAME))
    }

    /// Loads persistent episodic trace storage from a specific JSONL file path.
    pub fn load(path: impl Into<PathBuf>) -> Result<Self, String> {
        let path = path.into();
        if !path.exists() {
            return Ok(Self {
                path: Some(path),
                traces: Vec::new(),
                context_window: DEFAULT_CONTEXT_WINDOW,
                decay_severe: DECAY_SEVERE,
                decay_minor_negative: DECAY_MINOR_NEGATIVE,
                decay_positive: DECAY_POSITIVE,
                dirty: false,
            });
        }

        let raw = fs::read_to_string(&path)
            .map_err(|e| format!("Failed to read trace history {}: {e}", path.display()))?;
        let mut traces = Vec::new();
        for (line_no, line) in raw.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let trace: Trace = serde_json::from_str(trimmed).map_err(|e| {
                format!(
                    "Failed to parse trace at {}:{}: {e}",
                    path.display(),
                    line_no + 1
                )
            })?;
            traces.push(trace);
        }

        if traces.len() > MAX_PERSISTED_TRACES {
            let excess = traces.len() - MAX_PERSISTED_TRACES;
            traces.drain(0..excess);
        }

        Ok(Self {
            path: Some(path),
            traces,
            context_window: DEFAULT_CONTEXT_WINDOW,
            decay_severe: DECAY_SEVERE,
            decay_minor_negative: DECAY_MINOR_NEGATIVE,
            decay_positive: DECAY_POSITIVE,
            dirty: false,
        })
    }

    pub fn with_context_window(mut self, window: usize) -> Self {
        self.context_window = window;
        self
    }

    /// Overrides all three severity decay factors with a uniform value in `(0.0, 1.0]`.
    pub fn with_decay_factor(mut self, decay_factor: f64) -> Self {
        let f = decay_factor.clamp(0.01, 1.0);
        self.decay_severe = f;
        self.decay_minor_negative = f;
        self.decay_positive = f;
        self
    }

    /// Configures severity-dependent exponential decay factors:
    /// - `severe`: `-99` panics / escalations (default `0.95`, decays slowly)
    /// - `minor_negative`: normal `Correction` / minor negative deltas (default `0.80`, recovers fast)
    /// - `positive`: clean `Optimization` / non-negative deltas (default `0.85`)
    pub fn with_decay_profile(
        mut self,
        severe: f64,
        minor_negative: f64,
        positive: f64,
    ) -> Self {
        self.decay_severe = severe.clamp(0.01, 1.0);
        self.decay_minor_negative = minor_negative.clamp(0.01, 1.0);
        self.decay_positive = positive.clamp(0.01, 1.0);
        self
    }

    /// Mandatory trace recorder called by the orchestrator after every cell invocation
    /// (both successful calls and caught `-99` panics). Never performs disk I/O on Hot Path.
    pub fn record(&mut self, trace: Trace) {
        self.traces.push(trace);
        if self.traces.len() > MAX_PERSISTED_TRACES {
            let excess = self.traces.len() - MAX_PERSISTED_TRACES;
            self.traces.drain(0..excess);
        }
        if self.path.is_some() {
            self.dirty = true;
        }
    }

    pub fn traces(&self) -> &[Trace] {
        &self.traces
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn clear(&mut self) {
        self.traces.clear();
        if self.path.is_some() {
            self.dirty = true;
        }
    }

    /// Atomically flushes dirty traces to `traces.jsonl` via `.tmp` + `fs::rename`.
    pub fn flush(&mut self) -> Result<(), String> {
        if !self.dirty {
            return Ok(());
        }
        let Some(ref path) = self.path else {
            self.dirty = false;
            return Ok(());
        };

        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "Failed to create trace directory {}: {e}",
                    parent.display()
                )
            })?;
        }

        let mut buf = String::with_capacity(self.traces.len() * 128);
        for trace in &self.traces {
            let line = serde_json::to_string(trace)
                .map_err(|e| format!("Failed to serialize trace: {e}"))?;
            buf.push_str(&line);
            buf.push('\n');
        }

        let mut tmp_os = path.as_os_str().to_os_string();
        tmp_os.push(".tmp");
        let tmp_path = PathBuf::from(tmp_os);

        {
            let mut file = fs::File::create(&tmp_path).map_err(|e| {
                format!(
                    "Failed to create temp trace file {}: {e}",
                    tmp_path.display()
                )
            })?;
            file.write_all(buf.as_bytes()).map_err(|e| {
                format!(
                    "Failed to write temp trace file {}: {e}",
                    tmp_path.display()
                )
            })?;
            file.sync_all().map_err(|e| {
                format!("Failed to sync temp trace file {}: {e}", tmp_path.display())
            })?;
        }

        fs::rename(&tmp_path, path).map_err(|e| {
            format!(
                "Failed to atomically rename {} -> {}: {e}",
                tmp_path.display(),
                path.display()
            )
        })?;

        self.dirty = false;
        Ok(())
    }

    /// Packs the most recent relevant `Trace` entries for injection into `Signal.memory_context`
    /// prior to crossing the C-ABI JSON boundary, applying severity-dependent exponential decay:
    /// - `-99` panics / escalations decay slowly (`decay_severe = 0.95`)
    /// - normal `Correction` / small negative deltas decay faster (`decay_minor_negative = 0.80`)
    /// - clean `Optimization` / non-negative deltas use `decay_positive = 0.85`
    pub fn recent_context(&self) -> Vec<Trace> {
        let slice = if self.traces.len() <= self.context_window {
            &self.traces[..]
        } else {
            &self.traces[self.traces.len() - self.context_window..]
        };

        let len = slice.len();
        let mut out = Vec::with_capacity(len);
        for (idx, trace) in slice.iter().enumerate() {
            let age = (len - 1 - idx) as i32;
            let factor = self.decay_factor_for(trace);
            let weight = if age == 0 || (factor - 1.0).abs() < f64::EPSILON {
                1.0
            } else {
                factor.powi(age)
            };
            let mut decayed = trace.clone();
            decayed.confidence_delta = trace.confidence_delta * weight;
            out.push(decayed);
        }
        out
    }

    #[inline]
    fn decay_factor_for(&self, trace: &Trace) -> f64 {
        let is_severe = trace.action.contains("-99")
            || trace.action.contains("panic")
            || trace.action.contains("Escalation")
            || trace.action.contains("escalation");
        if is_severe {
            self.decay_severe
        } else if trace.confidence_delta < 0.0
            || trace.action.contains("Correction")
            || trace.action.contains("correction")
        {
            self.decay_minor_negative
        } else {
            self.decay_positive
        }
    }

    /// Dispatches a `Signal` synchronously through a dynamic Intent-routed inline DAG
    /// in a single thread (zero async runtime, bounded by `graph.max_hops`).
    pub fn dispatch_graph(
        &mut self,
        engine: &mut NeuralRuntime,
        graph: &SignalGraph,
        mut signal: Signal,
    ) -> Result<ChainResult, String> {
        let chain_start = Instant::now();
        let mut reports = Vec::new();
        let mut total_c_abi = Duration::ZERO;
        let mut current = Some(graph.entry());
        let mut hops = 0usize;

        while let Some(node_name) = current {
            if hops >= graph.max_hops {
                return Err(format!(
                    "SignalGraph exceeded max_hops ({}) at node `{node_name}`",
                    graph.max_hops
                ));
            }
            let node = graph
                .node(node_name)
                .ok_or_else(|| format!("SignalGraph references unknown node `{node_name}`"))?;

            let report = self.dispatch_stage(engine, &node.stage, &mut signal)?;
            total_c_abi += report.exec_elapsed;
            reports.push(report);
            hops += 1;

            current = node.next.resolve(signal.intent);
        }

        Ok(ChainResult {
            signal,
            stages: reports,
            total_c_abi_elapsed: total_c_abi,
            total_elapsed: chain_start.elapsed(),
        })
    }

    /// Dispatches a `Signal` synchronously through an ordered list of stages in a single thread.
    pub fn dispatch_chain(
        &mut self,
        engine: &mut NeuralRuntime,
        stages: &[PipelineStage],
        mut signal: Signal,
    ) -> Result<ChainResult, String> {
        let chain_start = Instant::now();
        let mut reports = Vec::with_capacity(stages.len());
        let mut total_c_abi = Duration::ZERO;

        for stage in stages {
            let report = self.dispatch_stage(engine, stage, &mut signal)?;
            total_c_abi += report.exec_elapsed;
            reports.push(report);
        }

        Ok(ChainResult {
            signal,
            stages: reports,
            total_c_abi_elapsed: total_c_abi,
            total_elapsed: chain_start.elapsed(),
        })
    }

    /// Dispatches a single stage: injects `memory_context`, invokes the cell over C-ABI JSON,
    /// guarantees `confidence` & `history` continuity, and calls `self.record(trace)`.
    ///
    /// If the cell panics (`-99`), the panic never crashes `SignalBus`:
    /// - `NeuralRuntime` attempts Self-Healing first.
    /// - Any caught panic is recorded as a negative `Trace` (`confidence_delta < -0.2`).
    /// - If Self-Healing cannot complete (e.g., offline), the bus degrades `signal.confidence`,
    ///   appends the negative `Trace` to `signal.history` and `self.traces`, and keeps the chain alive.
    pub fn dispatch_stage(
        &mut self,
        engine: &mut NeuralRuntime,
        stage: &PipelineStage,
        signal: &mut Signal,
    ) -> Result<StageReport, String> {
        let stage_start = Instant::now();
        let cell_id = NeuronMemory::compute_cell_id(&stage.intent, &stage.signature);

        // Pack relevant bus history into Signal.memory_context before crossing C-ABI.
        signal.memory_context = self.recent_context();

        let prev_history_len = signal.history.len();
        let prev_confidence = signal.confidence;

        let input_json = serde_json::to_string(signal)
            .map_err(|e| format!("Failed to serialize Signal for stage {}: {e}", stage.name))?;

        match engine.invoke_raw_json(&stage.intent, &stage.signature, &input_json) {
            Ok(raw) => {
                // If the cell panicked and was self-healed during this call, record the panic trace first.
                let recovered_from_panic = if let Some(panic_msg) = raw.recovered_panic {
                    let panic_trace = Trace {
                        cell_id: raw.cell_id.clone(),
                        action: format!("{}:panic_recovered(-99): {}", stage.name, panic_msg),
                        confidence_delta: -0.35,
                        timestamp_us: now_us(),
                    };
                    self.record(panic_trace);
                    true
                } else {
                    false
                };

                let mut next_signal: Signal =
                    serde_json::from_str(&raw.output_json).map_err(|e| {
                        format!(
                            "Stage {} ({}) returned invalid Signal JSON: {e}",
                            stage.name, raw.cell_id
                        )
                    })?;

                // Preserve prior history if a cell inadvertently dropped it.
                if next_signal.history.len() < prev_history_len {
                    let mut merged = std::mem::take(&mut signal.history);
                    merged.extend(next_signal.history);
                    next_signal.history = merged;
                }

                // Clamp confidence to [0.0, 1.0].
                next_signal.confidence = next_signal.confidence.clamp(0.0, 1.0);

                // Mandatory bus.record(trace) for every new trace produced by this cell.
                if next_signal.history.len() > prev_history_len {
                    for trace in &next_signal.history[prev_history_len..] {
                        self.record(trace.clone());
                    }
                } else {
                    let synthesized_trace = Trace {
                        cell_id: raw.cell_id.clone(),
                        action: format!("{}:exec", stage.name),
                        confidence_delta: next_signal.confidence - prev_confidence,
                        timestamp_us: now_us(),
                    };
                    next_signal.history.push(synthesized_trace.clone());
                    self.record(synthesized_trace);
                }

                *signal = next_signal;

                let _ = crate::meta::observe_probation_run(
                    engine,
                    &raw.cell_id,
                    &stage.name,
                    recovered_from_panic,
                );

                Ok(StageReport {
                    stage_name: stage.name.clone(),
                    cell_id: raw.cell_id,
                    version: raw.version,
                    path: raw.path,
                    exec_elapsed: raw.exec_elapsed,
                    stage_elapsed: stage_start.elapsed(),
                    recovered_from_panic,
                })
            }
            Err(err_msg) => {
                // Never crash SignalBus on cell panic (-99) or exhausted self-healing:
                // record a negative Trace in both Signal.history and SignalBus.
                let is_panic = err_msg.contains("-99") || err_msg.contains("panic");
                let delta = if is_panic { -0.4 } else { -0.3 };
                let action = if is_panic {
                    format!("{}:panic(-99): {}", stage.name, err_msg)
                } else {
                    format!("{}:error: {}", stage.name, err_msg)
                };

                let fail_trace = Trace {
                    cell_id: cell_id.clone(),
                    action,
                    confidence_delta: delta,
                    timestamp_us: now_us(),
                };
                signal.push_trace(fail_trace.clone());
                self.record(fail_trace);

                let _ = crate::meta::observe_probation_run(engine, &cell_id, &stage.name, is_panic);

                let version = engine.memory.get(&cell_id).map(|r| r.version).unwrap_or(0);
                Ok(StageReport {
                    stage_name: stage.name.clone(),
                    cell_id,
                    version,
                    path: ExecutionPath::Hot,
                    exec_elapsed: Duration::ZERO,
                    stage_elapsed: stage_start.elapsed(),
                    recovered_from_panic: true,
                })
            }
        }
    }
}

/// Canonical perspective pipeline (`optimizer -> critique -> synthesize | remediate`) definitions
/// and reference safe Rust implementations for v0.2/v0.3b verification.
pub mod demo_cells {
    use super::{PipelineStage, RouteRule, SignalGraph};
    use crate::signal::Intent;

    pub const SIGNAL_SIGNATURE: &str =
        "Signal { intent, payload, confidence, origin, history, memory_context } -> Signal";

    pub fn optimizer_stage() -> PipelineStage {
        PipelineStage::new(
            "optimizer",
            "Inspect Signal.memory_context; if any prior trace has confidence_delta < -0.2, reduce confidence by 0.35 and append a Trace, otherwise optimize payload and boost confidence by 0.05",
            SIGNAL_SIGNATURE,
        )
    }

    pub fn critique_stage() -> PipelineStage {
        PipelineStage::new(
            "critique",
            "Inspect Signal.intent and Signal.confidence; if intent is Optimization and confidence < 0.5, switch intent to Correction and append a Trace",
            SIGNAL_SIGNATURE,
        )
    }

    pub fn synthesize_stage() -> PipelineStage {
        PipelineStage::new(
            "synthesize",
            "Compute success_rate from Signal.history (fraction of traces with confidence_delta >= 0.0), enrich Signal.payload with synthesis summary and success_rate, update confidence, and append a Trace",
            SIGNAL_SIGNATURE,
        )
    }

    pub fn remediate_stage() -> PipelineStage {
        PipelineStage::new(
            "remediate",
            "Handle Correction intent via safe fallback remediation: summarize degraded history, apply stabilizing confidence boost (+0.15), enrich Signal.payload, and append a Trace",
            SIGNAL_SIGNATURE,
        )
    }

    /// Builds the v0.3b dynamic Intent DAG:
    /// `optimizer -> critique --(Optimization)--> synthesize`
    /// `                      --(Correction)----> remediate`
    pub fn perspective_dag() -> SignalGraph {
        SignalGraph::new("optimizer")
            .add_node(optimizer_stage(), RouteRule::always("critique"))
            .add_node(
                critique_stage(),
                RouteRule::by_intent(
                    vec![
                        (Intent::Optimization, "synthesize".to_string()),
                        (Intent::Correction, "remediate".to_string()),
                    ],
                    Some("synthesize".to_string()),
                ),
            )
            .add_node(synthesize_stage(), RouteRule::End)
            .add_node(remediate_stage(), RouteRule::End)
    }

    pub const OPTIMIZER_CELL_RS: &str = r#"use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
enum Intent {
    Query,
    Synthesis,
    Correction,
    Optimization,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Trace {
    cell_id: String,
    action: String,
    confidence_delta: f64,
    timestamp_us: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Signal {
    intent: Intent,
    payload: String,
    confidence: f64,
    origin: String,
    history: Vec<Trace>,
    memory_context: Vec<Trace>,
}

pub fn run(input: Value) -> Result<Value, String> {
    let mut sig: Signal = serde_json::from_value(input).map_err(|e| format!("bad Signal: {e}"))?;
    let prior_failures = sig
        .memory_context
        .iter()
        .filter(|t| t.confidence_delta < -0.2 && !t.action.starts_with("optimizer:"))
        .count();

    let (action, delta) = if prior_failures > 0 {
        sig.payload = format!(
            "{} | [optimizer:detected_{}_prior_failure(s)]",
            sig.payload, prior_failures
        );
        ("optimizer:penalize_prior_failures".to_string(), -0.35)
    } else {
        sig.payload = format!("{} | [optimizer:tuned]", sig.payload);
        ("optimizer:tune".to_string(), 0.05)
    };

    sig.confidence = (sig.confidence + delta).clamp(0.0, 1.0);
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64;
    sig.history.push(Trace {
        cell_id: "optimizer".to_string(),
        action,
        confidence_delta: delta,
        timestamp_us: ts,
    });

    serde_json::to_value(&sig).map_err(|e| format!("serialize error: {e}"))
}
"#;

    pub const CRITIQUE_CELL_RS: &str = r#"use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
enum Intent {
    Query,
    Synthesis,
    Correction,
    Optimization,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Trace {
    cell_id: String,
    action: String,
    confidence_delta: f64,
    timestamp_us: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Signal {
    intent: Intent,
    payload: String,
    confidence: f64,
    origin: String,
    history: Vec<Trace>,
    memory_context: Vec<Trace>,
}

pub fn run(input: Value) -> Result<Value, String> {
    let mut sig: Signal = serde_json::from_value(input).map_err(|e| format!("bad Signal: {e}"))?;

    let (action, delta) = if sig.intent == Intent::Optimization && sig.confidence < 0.5 {
        sig.intent = Intent::Correction;
        sig.payload = format!("{} | [critique:escalated_to_Correction]", sig.payload);
        ("critique:escalate_to_correction".to_string(), -0.05)
    } else {
        sig.payload = format!("{} | [critique:approved]", sig.payload);
        ("critique:approve".to_string(), 0.05)
    };

    sig.confidence = (sig.confidence + delta).clamp(0.0, 1.0);
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64;
    sig.history.push(Trace {
        cell_id: "critique".to_string(),
        action,
        confidence_delta: delta,
        timestamp_us: ts,
    });

    serde_json::to_value(&sig).map_err(|e| format!("serialize error: {e}"))
}
"#;

    pub const SYNTHESIZE_CELL_RS: &str = r#"use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
enum Intent {
    Query,
    Synthesis,
    Correction,
    Optimization,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Trace {
    cell_id: String,
    action: String,
    confidence_delta: f64,
    timestamp_us: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Signal {
    intent: Intent,
    payload: String,
    confidence: f64,
    origin: String,
    history: Vec<Trace>,
    memory_context: Vec<Trace>,
}

pub fn run(input: Value) -> Result<Value, String> {
    let mut sig: Signal = serde_json::from_value(input).map_err(|e| format!("bad Signal: {e}"))?;

    let total = sig.history.len();
    let successes = sig
        .history
        .iter()
        .filter(|t| t.confidence_delta >= 0.0)
        .count();
    let success_rate = if total == 0 {
        1.0
    } else {
        successes as f64 / total as f64
    };

    let delta = if success_rate >= 0.5 { 0.10 } else { -0.05 };
    sig.confidence = (sig.confidence + delta).clamp(0.0, 1.0);
    sig.payload = format!(
        "{} | [synthesize:intent={:?},success_rate={:.2},confidence={:.2}]",
        sig.payload, sig.intent, success_rate, sig.confidence
    );

    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64;
    sig.history.push(Trace {
        cell_id: "synthesize".to_string(),
        action: format!("synthesize:success_rate={:.2}", success_rate),
        confidence_delta: delta,
        timestamp_us: ts,
    });

    serde_json::to_value(&sig).map_err(|e| format!("serialize error: {e}"))
}
"#;

    pub const REMEDIATE_CELL_RS: &str = r#"use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
enum Intent {
    Query,
    Synthesis,
    Correction,
    Optimization,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Trace {
    cell_id: String,
    action: String,
    confidence_delta: f64,
    timestamp_us: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Signal {
    intent: Intent,
    payload: String,
    confidence: f64,
    origin: String,
    history: Vec<Trace>,
    memory_context: Vec<Trace>,
}

pub fn run(input: Value) -> Result<Value, String> {
    let mut sig: Signal = serde_json::from_value(input).map_err(|e| format!("bad Signal: {e}"))?;

    let degraded_steps = sig
        .history
        .iter()
        .filter(|t| t.confidence_delta < 0.0)
        .count();

    let delta = 0.15;
    sig.confidence = (sig.confidence + delta).clamp(0.0, 1.0);
    sig.payload = format!(
        "{} | [remediate:fallback_applied,degraded_steps={},stabilized_confidence={:.2}]",
        sig.payload, degraded_steps, sig.confidence
    );

    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64;
    sig.history.push(Trace {
        cell_id: "remediate".to_string(),
        action: format!("remediate:stabilize(degraded={})", degraded_steps),
        confidence_delta: delta,
        timestamp_us: ts,
    });

    serde_json::to_value(&sig).map_err(|e| format!("serialize error: {e}"))
}
"#;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::signal::Trace;

    #[test]
    fn test_severity_dependent_decay_in_recent_context() {
        // Put a -99 panic and a normal Correction warning at identical age in two buses.
        let mut panic_bus = SignalBus::new();
        panic_bus.record(Trace::new("cell_a", "probe:panic(-99): oob", -0.40));
        for i in 0..5 {
            panic_bus.record(Trace::new("cell_a", format!("optimizer:tune_{i}"), 0.05));
        }

        let mut corr_bus = SignalBus::new();
        corr_bus.record(Trace::new("cell_a", "critique:escalate_to_correction", -0.40));
        for i in 0..5 {
            corr_bus.record(Trace::new("cell_a", format!("optimizer:tune_{i}"), 0.05));
        }

        let panic_decayed = panic_bus.recent_context()[0].confidence_delta;
        let corr_decayed = corr_bus.recent_context()[0].confidence_delta;

        // At age=5: -0.40 * 0.95^5 ≈ -0.3095 vs -0.40 * 0.80^5 ≈ -0.1311.
        // Severe -99 panic must retain significantly stronger negative weight than minor Correction.
        assert!(
            panic_decayed.abs() > corr_decayed.abs(),
            "expected -99 panic ({panic_decayed}) to decay slower than Correction ({corr_decayed})"
        );
        assert!(panic_decayed < -0.25);
        assert!(corr_decayed > -0.20);
    }
}
