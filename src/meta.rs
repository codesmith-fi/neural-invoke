use crate::memory::{CellRecord, NeuronMemory};
use crate::runtime::{ExecError, NativeRuntime};
use crate::signal::{now_us, Intent, Signal, Trace};
use crate::synthesizer::{
    build_meta_user_prompt, llm_max_tokens, llm_timeout_secs, strip_markdown_fences,
    ChatTemplateKwargs, GeneratorSource, SecondaryLlmConfig, DEFAULT_LLM_ENDPOINT, DEFAULT_MODEL,
    META_CELL_SYSTEM_PROMPT,
};
use crate::NeuralRuntime;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const DEFAULT_COOLDOWN_SECS: u64 = 60;
pub const DEFAULT_MAX_CONSECUTIVE_FAILURES: u32 = 3;
pub const DEFAULT_PROBATION_RUNS: u32 = 5;
pub const DEFAULT_PROBATION_MAX_PANICS: u32 = 2;
pub const DEFAULT_LLM_SKIP_THRESHOLD: u32 = 2;
pub const DEFAULT_LLM_SKIP_RUNS: u32 = 2;
pub const DEFAULT_LLM_TIMEOUT_SECS: u64 = crate::synthesizer::DEFAULT_LLM_TIMEOUT_SECS;
pub const META_GUARD_FILENAME: &str = "meta_guard.json";
pub const MAX_REPLAY_REGRESSIONS: usize = 5;
pub const REPLAY_EDGE_LONG_LEN: usize = 2048;
pub const DEFAULT_FAILURE_FEEDBACK_ITEMS: usize = 3;
pub const MAX_FAILURE_FEEDBACK_CHARS: usize = 160;

/// Summarizes up to `max_items` most recent `meta_rollback` or `-99` panic events strictly for
/// `cell_id` from `traces.jsonl` history, truncating each entry to `MAX_FAILURE_FEEDBACK_CHARS`
/// (~160 chars). Returns an empty string if the cell has no matching failure traces.
pub fn summarize_recent_failures(traces: &[Trace], cell_id: &str, max_items: usize) -> String {
    if max_items == 0 {
        return String::new();
    }

    let mut matching: Vec<&str> = traces
        .iter()
        .rev()
        .filter(|t| {
            t.cell_id == cell_id
                && (t.action.contains("meta_rollback")
                    || t.action.contains("-99")
                    || t.action.contains("panic"))
        })
        .take(max_items)
        .map(|t| t.action.as_str())
        .collect();

    if matching.is_empty() {
        return String::new();
    }

    matching.reverse();
    matching
        .into_iter()
        .map(|msg| format!("- {}", truncate_chars(msg, MAX_FAILURE_FEEDBACK_CHARS)))
        .collect::<Vec<_>>()
        .join("\n")
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}

/// Builds a shadow-test replay input suite for `cell_id` from historical `SignalBus` traces:
/// 1. Regression inputs: up to 5 most recent failing traces (`delta < 0` or `-99` panic) for `cell_id`.
/// 2. Golden path: 2 clean successful inputs to ensure `v+1` preserves baseline behavior.
/// 3. Edge cases: empty payload `""` and a long string payload (`2048` bytes).
pub fn build_shadow_replay_inputs(traces: &[Trace], cell_id: &str) -> Vec<Signal> {
    let mut suite = Vec::new();

    // 1. Regression inputs (up to 5 newest failing traces for this cell).
    let mut regressions: Vec<&Trace> = traces
        .iter()
        .rev()
        .filter(|t| {
            t.cell_id == cell_id
                && (t.confidence_delta < 0.0
                    || t.action.contains("-99")
                    || t.action.contains("panic"))
        })
        .take(MAX_REPLAY_REGRESSIONS)
        .collect();
    regressions.reverse();

    for trace in regressions {
        let intent = if trace.action.contains("Correction") || trace.action.contains("correction") {
            Intent::Correction
        } else {
            Intent::Optimization
        };
        let mut sig = Signal::new(
            intent,
            format!("replay_regression:{}", trace.action),
            (0.75 + trace.confidence_delta).clamp(0.10, 0.95),
            "shadow_replay_regression",
        );
        sig.memory_context.push(trace.clone());
        suite.push(sig);
    }

    // 2. Golden path (2 clean successful inputs).
    let golden_traces: Vec<&Trace> = traces
        .iter()
        .rev()
        .filter(|t| t.cell_id == cell_id && t.confidence_delta >= 0.0)
        .take(2)
        .collect();

    for trace in &golden_traces {
        suite.push(Signal::new(
            Intent::Optimization,
            format!("replay_golden:{}", trace.action),
            0.80,
            "shadow_replay_golden",
        ));
    }
    if golden_traces.len() < 2 {
        let defaults = [
            (Intent::Optimization, "golden_path:standard_optimization", 0.80),
            (Intent::Query, "golden_path:clean_query", 0.75),
        ];
        for (intent, payload, conf) in defaults.iter().take(2 - golden_traces.len()) {
            suite.push(Signal::new(*intent, *payload, *conf, "shadow_replay_golden"));
        }
    }

    // 3. Edge cases: empty payload and long string payload.
    suite.push(Signal::new(Intent::Query, "", 0.50, "shadow_replay_edge_empty"));
    suite.push(Signal::new(
        Intent::Optimization,
        "A".repeat(REPLAY_EDGE_LONG_LEN),
        0.70,
        "shadow_replay_edge_long",
    ));

    suite
}

const FORBIDDEN_TOKENS: &[&str] = &[
    "unsafe",
    "*const",
    "*mut",
    "extern \"C\"",
    "libc",
    "ffi",
    "std::fs",
    "std::io",
    "std::net",
    "std::process",
    "std::env",
    "std::thread",
    "std::alloc",
    "Box::leak",
    "include_str!",
    "include_bytes!",
];

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum CellGuardStatus {
    Active,
    Quarantine,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GuardBlockReason {
    Quarantined { consecutive_failures: u32 },
    CooldownActive { remaining_secs: u64 },
}

impl std::fmt::Display for GuardBlockReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GuardBlockReason::Quarantined {
                consecutive_failures,
            } => write!(
                f,
                "Cell is in Quarantine after {consecutive_failures} consecutive failures"
            ),
            GuardBlockReason::CooldownActive { remaining_secs } => {
                write!(f, "Meta synthesis cooldown active ({remaining_secs}s remaining)")
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbationState {
    pub candidate_version: u32,
    pub archived: ArchivedVersion,
    pub remaining_runs: u32,
    pub panic_count: u32,
    pub max_panics: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CellGuardState {
    pub status: CellGuardStatus,
    pub consecutive_failures: u32,
    pub last_attempt_epoch_secs: Option<u64>,
    pub probation: Option<ProbationState>,
    #[serde(default)]
    pub llm_consecutive_failures: u32,
    #[serde(default)]
    pub llm_skip_remaining: u32,
}

impl Default for CellGuardState {
    fn default() -> Self {
        Self {
            status: CellGuardStatus::Active,
            consecutive_failures: 0,
            last_attempt_epoch_secs: None,
            probation: None,
            llm_consecutive_failures: 0,
            llm_skip_remaining: 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProbationOutcome {
    Normal,
    InProgress {
        remaining_runs: u32,
        panic_count: u32,
    },
    Graduated {
        version: u32,
    },
    RolledBack {
        from_version: u32,
        to_version: u32,
        quarantined: bool,
    },
}

fn default_llm_skip_threshold() -> u32 {
    DEFAULT_LLM_SKIP_THRESHOLD
}

fn default_llm_skip_runs() -> u32 {
    DEFAULT_LLM_SKIP_RUNS
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MetaGuardSnapshot {
    cooldown_secs: u64,
    max_consecutive_failures: u32,
    probation_runs: u32,
    probation_max_panics: u32,
    #[serde(default = "default_llm_skip_threshold")]
    llm_skip_threshold: u32,
    #[serde(default = "default_llm_skip_runs")]
    llm_skip_runs: u32,
    cells: HashMap<String, CellGuardState>,
}

/// Per-cell safety brake preventing infinite synthesis loops, enforcing cooldowns,
/// quarantining repeatedly failing cells, skipping `local_llm` during data-driven cooldown
/// windows, and managing post-swap probation auto-rollback.
#[derive(Debug, Clone)]
pub struct MetaGuard {
    path: Option<PathBuf>,
    pub cooldown_secs: u64,
    pub max_consecutive_failures: u32,
    pub probation_runs: u32,
    pub probation_max_panics: u32,
    pub llm_skip_threshold: u32,
    pub llm_skip_runs: u32,
    pub cells: HashMap<String, CellGuardState>,
    dirty: bool,
}

impl Default for MetaGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl MetaGuard {
    pub fn new() -> Self {
        Self {
            path: None,
            cooldown_secs: DEFAULT_COOLDOWN_SECS,
            max_consecutive_failures: DEFAULT_MAX_CONSECUTIVE_FAILURES,
            probation_runs: DEFAULT_PROBATION_RUNS,
            probation_max_panics: DEFAULT_PROBATION_MAX_PANICS,
            llm_skip_threshold: DEFAULT_LLM_SKIP_THRESHOLD,
            llm_skip_runs: DEFAULT_LLM_SKIP_RUNS,
            cells: HashMap::new(),
            dirty: false,
        }
    }

    pub fn open(base_dir: impl AsRef<Path>) -> Result<Self, String> {
        Self::load(base_dir.as_ref().join(META_GUARD_FILENAME))
    }

    pub fn load(path: impl Into<PathBuf>) -> Result<Self, String> {
        let path = path.into();
        if !path.exists() {
            return Ok(Self {
                path: Some(path),
                ..Self::new()
            });
        }
        let raw = fs::read_to_string(&path)
            .map_err(|e| format!("Failed to read meta guard {}: {e}", path.display()))?;
        let snap: MetaGuardSnapshot = serde_json::from_str(&raw)
            .map_err(|e| format!("Failed to parse meta guard {}: {e}", path.display()))?;
        Ok(Self {
            path: Some(path),
            cooldown_secs: snap.cooldown_secs,
            max_consecutive_failures: snap.max_consecutive_failures,
            probation_runs: snap.probation_runs,
            probation_max_panics: snap.probation_max_panics,
            llm_skip_threshold: snap.llm_skip_threshold,
            llm_skip_runs: snap.llm_skip_runs,
            cells: snap.cells,
            dirty: false,
        })
    }

    pub fn with_cooldown_secs(mut self, secs: u64) -> Self {
        self.cooldown_secs = secs;
        self
    }

    pub fn with_max_consecutive_failures(mut self, max: u32) -> Self {
        self.max_consecutive_failures = max;
        self
    }

    pub fn with_probation(mut self, runs: u32, max_panics: u32) -> Self {
        self.probation_runs = runs;
        self.probation_max_panics = max_panics;
        self
    }

    pub fn with_llm_skip_policy(mut self, threshold: u32, skip_runs: u32) -> Self {
        self.llm_skip_threshold = threshold.max(1);
        self.llm_skip_runs = skip_runs;
        self
    }

    /// Inspects recent `traces.jsonl` entries for `cell_id` to detect repeated real
    /// `meta_rollback` failures and arm the `local_llm` skip window if threshold is reached.
    pub fn sync_llm_failures_from_traces(&mut self, traces: &[Trace], cell_id: &str) {
        let mut trailing_real_rollbacks = 0u32;
        for t in traces.iter().rev() {
            if t.cell_id != cell_id {
                continue;
            }
            if t.action.contains("cooldown_skip=local_llm")
                || (t.action.contains("meta_hot_swap") && t.action.contains("source=local_llm"))
            {
                break;
            }
            let is_synthetic = t.action.contains("meta_rollback_synthetic")
                || t.action.contains("[synthetic_test]");
            if t.action.contains("meta_rollback") && !is_synthetic {
                trailing_real_rollbacks += 1;
            }
        }

        if trailing_real_rollbacks >= self.llm_skip_threshold && self.llm_skip_runs > 0 {
            let state = self.cells.entry(cell_id.to_string()).or_default();
            if state.llm_skip_remaining == 0 {
                state.llm_consecutive_failures =
                    state.llm_consecutive_failures.max(trailing_real_rollbacks);
                state.llm_skip_remaining = self.llm_skip_runs;
                self.dirty = true;
            }
        }
    }

    /// Checks whether `PrimaryLlm` (`local_llm`) should be skipped for `cell_id` due to an active
    /// data-driven cooldown window or `Quarantine`. Consumes 1 skip step when armed.
    pub fn consume_primary_llm_skip(&mut self, cell_id: &str) -> Option<String> {
        let state = self.cells.get_mut(cell_id)?;
        if state.llm_skip_remaining > 0 {
            state.llm_skip_remaining -= 1;
            let rem = state.llm_skip_remaining;
            if rem == 0 {
                state.llm_consecutive_failures = 0;
            }
            self.dirty = true;
            return Some(format!("remaining={rem}"));
        }
        if state.status == CellGuardStatus::Quarantine {
            return Some("quarantine".to_string());
        }
        None
    }

    /// Records a `PrimaryLlm` (`local_llm`) synthesis/compile/shadow failure and arms the skip
    /// window once `llm_consecutive_failures >= llm_skip_threshold`.
    pub fn record_primary_llm_failure(&mut self, cell_id: &str) -> bool {
        let state = self.cells.entry(cell_id.to_string()).or_default();
        state.llm_consecutive_failures += 1;
        let armed =
            state.llm_consecutive_failures >= self.llm_skip_threshold && self.llm_skip_runs > 0;
        if armed {
            state.llm_skip_remaining = self.llm_skip_runs;
        }
        self.dirty = true;
        armed
    }

    /// Resets `PrimaryLlm` failure counters and skip window after a successful `local_llm` swap.
    pub fn record_primary_llm_success(&mut self, cell_id: &str) {
        let state = self.cells.entry(cell_id.to_string()).or_default();
        if state.llm_consecutive_failures > 0 || state.llm_skip_remaining > 0 {
            state.llm_consecutive_failures = 0;
            state.llm_skip_remaining = 0;
            self.dirty = true;
        }
    }

    pub fn is_quarantined(&self, cell_id: &str) -> bool {
        self.cells
            .get(cell_id)
            .map(|c| c.status == CellGuardStatus::Quarantine)
            .unwrap_or(false)
    }

    pub fn can_attempt(&self, cell_id: &str, now_secs: u64) -> Result<(), GuardBlockReason> {
        if let Some(state) = self.cells.get(cell_id) {
            if state.status == CellGuardStatus::Quarantine {
                return Err(GuardBlockReason::Quarantined {
                    consecutive_failures: state.consecutive_failures,
                });
            }
            if let Some(last) = state.last_attempt_epoch_secs {
                let elapsed = now_secs.saturating_sub(last);
                if elapsed < self.cooldown_secs {
                    return Err(GuardBlockReason::CooldownActive {
                        remaining_secs: self.cooldown_secs - elapsed,
                    });
                }
            }
        }
        Ok(())
    }

    pub fn record_attempt(&mut self, cell_id: &str, now_secs: u64) {
        let state = self.cells.entry(cell_id.to_string()).or_default();
        state.last_attempt_epoch_secs = Some(now_secs);
        self.dirty = true;
    }

    pub fn record_failure(&mut self, cell_id: &str) -> bool {
        let state = self.cells.entry(cell_id.to_string()).or_default();
        state.consecutive_failures += 1;
        let quarantined = state.consecutive_failures >= self.max_consecutive_failures;
        if quarantined {
            state.status = CellGuardStatus::Quarantine;
        }
        self.dirty = true;
        quarantined
    }

    pub fn start_probation(
        &mut self,
        cell_id: &str,
        candidate_version: u32,
        archived: ArchivedVersion,
    ) {
        let state = self.cells.entry(cell_id.to_string()).or_default();
        state.probation = Some(ProbationState {
            candidate_version,
            archived,
            remaining_runs: self.probation_runs,
            panic_count: 0,
            max_panics: self.probation_max_panics,
        });
        self.dirty = true;
    }

    pub fn reset_quarantine(&mut self, cell_id: &str) {
        if let Some(state) = self.cells.get_mut(cell_id) {
            state.status = CellGuardStatus::Active;
            state.consecutive_failures = 0;
            state.last_attempt_epoch_secs = None;
            state.llm_consecutive_failures = 0;
            state.llm_skip_remaining = 0;
            self.dirty = true;
        }
    }

    /// Atomically persists `meta_guard.json` via `.tmp -> fs::rename`.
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
                    "Failed to create meta guard dir {}: {e}",
                    parent.display()
                )
            })?;
        }
        let snap = MetaGuardSnapshot {
            cooldown_secs: self.cooldown_secs,
            max_consecutive_failures: self.max_consecutive_failures,
            probation_runs: self.probation_runs,
            probation_max_panics: self.probation_max_panics,
            llm_skip_threshold: self.llm_skip_threshold,
            llm_skip_runs: self.llm_skip_runs,
            cells: self.cells.clone(),
        };
        let json = serde_json::to_string_pretty(&snap)
            .map_err(|e| format!("Failed to serialize meta guard: {e}"))?;

        let mut tmp_os = path.as_os_str().to_os_string();
        tmp_os.push(".tmp");
        let tmp_path = PathBuf::from(tmp_os);
        {
            let mut file = fs::File::create(&tmp_path).map_err(|e| {
                format!("Failed to create temp meta guard {}: {e}", tmp_path.display())
            })?;
            file.write_all(json.as_bytes()).map_err(|e| {
                format!("Failed to write temp meta guard {}: {e}", tmp_path.display())
            })?;
            file.sync_all().map_err(|e| {
                format!("Failed to sync temp meta guard {}: {e}", tmp_path.display())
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
}

pub fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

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
    synthesize_cell_logic_with_traces(req, &[], endpoint, model, allow_fallback)
}

/// Same as `synthesize_cell_logic`, additionally injecting cell-specific `meta_rollback` and `-99`
/// panic feedback from `traces.jsonl` history into the Meta-Cell user prompt.
pub fn synthesize_cell_logic_with_traces(
    req: &MetaSolveRequest,
    traces: &[Trace],
    endpoint: Option<&str>,
    model: Option<&str>,
    allow_fallback: bool,
) -> Result<(String, bool), String> {
    let url = endpoint.unwrap_or(DEFAULT_LLM_ENDPOINT);
    let model_name = model.unwrap_or(DEFAULT_MODEL);

    let mut failure_feedback = if !traces.is_empty() {
        summarize_recent_failures(traces, &req.target.cell_id, DEFAULT_FAILURE_FEEDBACK_ITEMS)
    } else {
        let synthetic: Vec<Trace> = req
            .target
            .failure_examples
            .iter()
            .map(|ex| Trace::new(&req.target.cell_id, ex.as_str(), -0.40))
            .collect();
        summarize_recent_failures(
            &synthetic,
            &req.target.cell_id,
            DEFAULT_FAILURE_FEEDBACK_ITEMS,
        )
    };
    if !traces.is_empty() && !req.target.failure_examples.is_empty() {
        for ex in &req.target.failure_examples {
            let trimmed = ex.trim();
            if !trimmed.is_empty() && !failure_feedback.contains(trimmed) {
                if !failure_feedback.is_empty() {
                    failure_feedback.push('\n');
                }
                failure_feedback.push_str(trimmed);
            }
        }
    }

    match request_llm_cell_logic(req, &failure_feedback, url, model_name) {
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
    max_tokens: u32,
    chat_template_kwargs: ChatTemplateKwargs,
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
    failure_feedback: &str,
    endpoint: &str,
    model: &str,
) -> Result<String, String> {
    let user_prompt = build_meta_user_prompt(
        &req.target.cell_id,
        &req.target.role,
        req.target.current_version,
        &req.intent_description,
        &req.signature,
        req.target.panic_count,
        req.target.failure_count,
        req.target.avg_c_abi_us,
        req.latency_budget_us,
        failure_feedback,
    );

    let payload = MetaChatRequest {
        model,
        messages: vec![
            MetaChatMessage {
                role: "system",
                content: META_CELL_SYSTEM_PROMPT.to_string(),
            },
            MetaChatMessage {
                role: "user",
                content: user_prompt,
            },
        ],
        temperature: 0.1,
        max_tokens: llm_max_tokens(),
        chat_template_kwargs: ChatTemplateKwargs {
            enable_thinking: false,
        },
    };

    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(llm_timeout_secs()))
        .build();
    let resp = agent
        .post(endpoint)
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

    // Strip redundant `use serde_json::Value;` if emitted by an LLM, since the wrapper imports it.
    let sanitized_logic: String = pure_logic_code
        .lines()
        .filter(|line| line.trim() != "use serde_json::Value;")
        .collect::<Vec<_>>()
        .join("\n");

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

{sanitized_logic}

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

/// Evaluates a compiled `v+1` candidate via `shadow_test` (using `build_shadow_replay_inputs`
/// from `engine.bus` history when available, falling back to `test_inputs` if history for
/// `cell_id` is empty) and either:
/// - **Hot-Swaps:** archives `v` for rollback, enters probation, updates `memory.json` and live
///   `NativeRuntime` handle `v -> v+1`, and records a swap `Trace` into `engine.bus`.
/// - **Rolls Back:** preserves the live `v` version untouched, increments `MetaGuard` failure count,
///   and records a rejection `Trace`.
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
    attempt_hot_swap_with_source(
        engine,
        cell_id,
        role,
        intent_description,
        signature,
        candidate_version,
        candidate_so,
        candidate_source,
        test_inputs,
        budget_us,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn attempt_hot_swap_with_source(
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
    source: Option<GeneratorSource>,
) -> Result<HotSwapOutcome, String> {
    let has_cell_history = engine.bus.traces().iter().any(|t| t.cell_id == cell_id);
    let replay_suite;
    let effective_inputs: &[Signal] = if has_cell_history || test_inputs.is_empty() {
        replay_suite = build_shadow_replay_inputs(engine.bus.traces(), cell_id);
        &replay_suite
    } else {
        test_inputs
    };

    let report = shadow_test(
        cell_id,
        candidate_version,
        candidate_so,
        effective_inputs,
        budget_us,
    );
    let existing = engine.memory.get(cell_id).cloned();
    let old_version = existing.as_ref().map(|r| r.version).unwrap_or(0);

    if !report.passed {
        let reason = if report.failure_reasons.is_empty() {
            "shadow_test failed".to_string()
        } else {
            report.failure_reasons.join("; ")
        };

        engine.meta_guard.record_failure(cell_id);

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

    // Archive previous live version for rollback and enter probation window.
    let archived = existing.as_ref().map(|prev| ArchivedVersion {
        version: prev.version,
        so_path: prev.so_path.clone(),
        source_code: prev.source_code.clone(),
    });
    if let Some(ref arch) = archived {
        engine
            .meta_guard
            .start_probation(cell_id, candidate_version, arch.clone());
    }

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

    // Record swap Trace into SignalBus (preserving `meta_hot_swap` substring compatibility).
    let swap_action = match source {
        Some(src) => format!(
            "{role}:meta_hot_swap(v{old_version}->v{candidate_version},source={})",
            src.as_str()
        ),
        None => format!("{role}:meta_hot_swap(v{old_version}->v{candidate_version})"),
    };
    engine.bus.record(Trace {
        cell_id: cell_id.to_string(),
        action: swap_action,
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

/// Result of running the sequential Cold Path generator fallback chain.
#[derive(Debug, Clone)]
pub struct FallbackChainResult {
    pub outcome: HotSwapOutcome,
    pub winning_source: Option<GeneratorSource>,
    pub attempted_sources: Vec<GeneratorSource>,
}

/// Runs the sequential Cold Path fallback chain:
/// 1. `PrimaryLlm` (`local_llm`) -> compile & shadow_test -> if pass, stop and return `Swapped`.
/// 2. `SecondaryLlm` (`secondary_llm`, if configured via argument or env) -> compile & shadow_test.
/// 3. `TemplateFallback` (`template_fallback`) -> compile & shadow_test.
pub fn run_meta_fallback_chain(
    engine: &mut NeuralRuntime,
    req: &MetaSolveRequest,
    primary_endpoint: Option<&str>,
    primary_model: Option<&str>,
    secondary: Option<&SecondaryLlmConfig>,
) -> Result<FallbackChainResult, String> {
    let feedback = summarize_recent_failures(
        engine.bus.traces(),
        &req.target.cell_id,
        DEFAULT_FAILURE_FEEDBACK_ITEMS,
    );
    let p_url = primary_endpoint.unwrap_or(DEFAULT_LLM_ENDPOINT).to_string();
    let p_model = primary_model.unwrap_or(DEFAULT_MODEL).to_string();
    let fb_primary = feedback.clone();

    let sec_cfg = secondary.cloned().or_else(SecondaryLlmConfig::from_env);
    let sec_provider = sec_cfg.map(|cfg| {
        let fb_sec = feedback;
        move |r: &MetaSolveRequest| request_llm_cell_logic(r, &fb_sec, &cfg.endpoint, &cfg.model)
    });

    run_meta_fallback_chain_with_providers(
        engine,
        req,
        move |r| request_llm_cell_logic(r, &fb_primary, &p_url, &p_model),
        sec_provider,
    )
}

/// Core sequential fallback chain runner with injectable primary/secondary generator closures
/// for deterministic testing without live HTTP servers.
pub fn run_meta_fallback_chain_with_providers<FPrimary, FSecondary>(
    engine: &mut NeuralRuntime,
    req: &MetaSolveRequest,
    primary_fn: FPrimary,
    secondary_fn: Option<FSecondary>,
) -> Result<FallbackChainResult, String>
where
    FPrimary: FnOnce(&MetaSolveRequest) -> Result<String, String>,
    FSecondary: FnOnce(&MetaSolveRequest) -> Result<String, String>,
{
    let cell_id = &req.target.cell_id;
    let role = &req.target.role;
    let base_version = engine
        .memory
        .get(cell_id)
        .map(|r| r.version)
        .unwrap_or(req.target.current_version);
    let mut next_version = allocate_fresh_version(engine, cell_id, base_version);
    let mut attempted_sources = Vec::with_capacity(3);

    // 1. PrimaryLlm (skipped during data-driven cooldown window or Quarantine)
    engine
        .meta_guard
        .sync_llm_failures_from_traces(engine.bus.traces(), cell_id);
    if let Some(skip_reason) = engine.meta_guard.consume_primary_llm_skip(cell_id) {
        engine.bus.record(Trace {
            cell_id: cell_id.to_string(),
            action: format!("{role}:cooldown_skip=local_llm({skip_reason})"),
            confidence_delta: 0.0,
            timestamp_us: now_us(),
        });
    } else {
        attempted_sources.push(GeneratorSource::PrimaryLlm);
        if let Ok(code) = primary_fn(req) {
            let ver = next_version;
            next_version = allocate_fresh_version(engine, cell_id, ver);
            if let Ok((so, src)) = wrap_and_compile(engine, cell_id, role, ver, &code) {
                let outcome = attempt_hot_swap_with_source(
                    engine,
                    cell_id,
                    role,
                    &req.intent_description,
                    &req.signature,
                    ver,
                    &so,
                    &src,
                    &req.test_inputs,
                    req.latency_budget_us,
                    Some(GeneratorSource::PrimaryLlm),
                )?;
                if matches!(outcome, HotSwapOutcome::Swapped { .. }) {
                    engine.meta_guard.record_primary_llm_success(cell_id);
                    return Ok(FallbackChainResult {
                        outcome,
                        winning_source: Some(GeneratorSource::PrimaryLlm),
                        attempted_sources,
                    });
                }
            }
        }
        engine.meta_guard.record_primary_llm_failure(cell_id);
    }

    // 2. SecondaryLlm (only if configured)
    if let Some(sec_fn) = secondary_fn {
        attempted_sources.push(GeneratorSource::SecondaryLlm);
        if let Ok(code) = sec_fn(req) {
            let ver = next_version;
            next_version = allocate_fresh_version(engine, cell_id, ver);
            if let Ok((so, src)) = wrap_and_compile(engine, cell_id, role, ver, &code) {
                let outcome = attempt_hot_swap_with_source(
                    engine,
                    cell_id,
                    role,
                    &req.intent_description,
                    &req.signature,
                    ver,
                    &so,
                    &src,
                    &req.test_inputs,
                    req.latency_budget_us,
                    Some(GeneratorSource::SecondaryLlm),
                )?;
                if matches!(outcome, HotSwapOutcome::Swapped { .. }) {
                    return Ok(FallbackChainResult {
                        outcome,
                        winning_source: Some(GeneratorSource::SecondaryLlm),
                        attempted_sources,
                    });
                }
            }
        }
    }

    // 3. TemplateFallback (deterministic safe fallback)
    attempted_sources.push(GeneratorSource::TemplateFallback);
    let fallback_code = deterministic_fallback_logic(req);
    let ver = next_version;
    let (so, src) = wrap_and_compile(engine, cell_id, role, ver, &fallback_code)?;
    let outcome = attempt_hot_swap_with_source(
        engine,
        cell_id,
        role,
        &req.intent_description,
        &req.signature,
        ver,
        &so,
        &src,
        &req.test_inputs,
        req.latency_budget_us,
        Some(GeneratorSource::TemplateFallback),
    )?;
    let winning_source = if matches!(outcome, HotSwapOutcome::Swapped { .. }) {
        Some(GeneratorSource::TemplateFallback)
    } else {
        None
    };

    Ok(FallbackChainResult {
        outcome,
        winning_source,
        attempted_sources,
    })
}

/// Allocates a strictly fresh version number whose `.so` filename does not yet exist on disk,
/// preventing Linux `glibc` `dlopen` (`NODELETE`/TLS) from returning a previously rejected binary.
fn allocate_fresh_version(engine: &NeuralRuntime, cell_id: &str, min_version: u32) -> u32 {
    let bin_dir = engine.synthesizer.base_dir().join("bin");
    let mut v = min_version + 1;
    while bin_dir.join(format!("{cell_id}_v{v}.so")).exists() {
        v += 1;
    }
    v
}

/// Evaluates a live production run against `engine.meta_guard`'s probation window:
/// - During probation, if `panic_count >= probation_max_panics` (>= 2), automatically rolls back
///   the live cell to its archived `v` version, increments `consecutive_failures`, and logs a Trace.
/// - After `probation_runs` complete without breaching the panic threshold, graduates the cell
///   and resets `consecutive_failures = 0`.
/// - Outside probation, a clean production run resets `consecutive_failures = 0`.
pub fn observe_probation_run(
    engine: &mut NeuralRuntime,
    cell_id: &str,
    role: &str,
    panicked: bool,
) -> Result<ProbationOutcome, String> {
    let rollback_target: Option<(u32, ArchivedVersion)>;
    let outcome: ProbationOutcome;

    {
        let Some(state) = engine.meta_guard.cells.get_mut(cell_id) else {
            return Ok(ProbationOutcome::Normal);
        };

        if let Some(ref mut prob) = state.probation {
            if panicked {
                prob.panic_count += 1;
            }
            if prob.panic_count >= prob.max_panics {
                let from_v = prob.candidate_version;
                let arch = prob.archived.clone();
                state.probation = None;
                state.consecutive_failures += 1;
                let quarantined =
                    state.consecutive_failures >= engine.meta_guard.max_consecutive_failures;
                if quarantined {
                    state.status = CellGuardStatus::Quarantine;
                }
                engine.meta_guard.dirty = true;
                rollback_target = Some((from_v, arch.clone()));
                outcome = ProbationOutcome::RolledBack {
                    from_version: from_v,
                    to_version: arch.version,
                    quarantined,
                };
            } else {
                prob.remaining_runs = prob.remaining_runs.saturating_sub(1);
                engine.meta_guard.dirty = true;
                if prob.remaining_runs == 0 {
                    let grad_v = prob.candidate_version;
                    state.probation = None;
                    state.consecutive_failures = 0;
                    state.status = CellGuardStatus::Active;
                    rollback_target = None;
                    outcome = ProbationOutcome::Graduated { version: grad_v };
                } else {
                    rollback_target = None;
                    outcome = ProbationOutcome::InProgress {
                        remaining_runs: prob.remaining_runs,
                        panic_count: prob.panic_count,
                    };
                }
            }
        } else {
            rollback_target = None;
            if !panicked && state.consecutive_failures > 0 {
                state.consecutive_failures = 0;
                engine.meta_guard.dirty = true;
            }
            outcome = ProbationOutcome::Normal;
        }
    }

    if let Some((from_v, arch)) = rollback_target {
        // Restore archived v version atomically into NativeRuntime and NeuronMemory.
        let arch_path = Path::new(&arch.so_path);
        engine
            .runtime
            .preload(cell_id, arch.version, arch_path)
            .map_err(|e| format!("Probation rollback preload failed for {cell_id}: {e}"))?;

        if let Some(rec) = engine.memory.get_mut(cell_id) {
            rec.version = arch.version;
            rec.so_path = arch.so_path.clone();
            rec.source_code = arch.source_code.clone();
        }
        engine.memory.save()?;

        engine.bus.record(Trace {
            cell_id: cell_id.to_string(),
            action: format!(
                "{role}:probation_auto_rollback(v{from_v}->v{})",
                arch.version
            ),
            confidence_delta: -0.25,
            timestamp_us: now_us(),
        });
    } else if let ProbationOutcome::Graduated { version } = outcome {
        engine.bus.record(Trace {
            cell_id: cell_id.to_string(),
            action: format!("{role}:probation_graduated(v{version})"),
            confidence_delta: 0.05,
            timestamp_us: now_us(),
        });
    }

    Ok(outcome)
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

        let with_io = r#"pub fn cell_logic(input: &str, _: usize, c: f64) -> (String, f64, u8) {
    let _ = std::io::stdout();
    (input.to_string(), c, 3)
}"#;
        assert!(validate_llm_output(with_io).is_err());

        let with_leak = r#"pub fn cell_logic(input: &str, _: usize, c: f64) -> (String, f64, u8) {
    let _leaked: &'static str = Box::leak(input.to_string().into_boxed_str());
    (input.to_string(), c, 3)
}"#;
        assert!(validate_llm_output(with_leak).is_err());

        let with_alloc = r#"pub fn cell_logic(input: &str, _: usize, c: f64) -> (String, f64, u8) {
    let _ = std::alloc::Layout::new::<u8>();
    (input.to_string(), c, 3)
}"#;
        assert!(validate_llm_output(with_alloc).is_err());
    }

    #[test]
    fn test_meta_guard_cooldown_blocks_immediate_retry() {
        let mut guard = MetaGuard::new().with_cooldown_secs(60);
        assert!(guard.can_attempt("cell_x", 1000).is_ok());

        guard.record_attempt("cell_x", 1000);
        assert_eq!(
            guard.can_attempt("cell_x", 1015),
            Err(GuardBlockReason::CooldownActive { remaining_secs: 45 })
        );
        assert!(guard.can_attempt("cell_x", 1060).is_ok());
    }

    #[test]
    fn test_meta_guard_quarantines_after_three_consecutive_failures() {
        let mut guard = MetaGuard::new()
            .with_cooldown_secs(0)
            .with_max_consecutive_failures(3);

        assert!(!guard.record_failure("cell_q"));
        assert!(!guard.is_quarantined("cell_q"));
        assert!(!guard.record_failure("cell_q"));
        assert!(!guard.is_quarantined("cell_q"));
        assert!(guard.record_failure("cell_q"));
        assert!(guard.is_quarantined("cell_q"));

        assert_eq!(
            guard.can_attempt("cell_q", 2000),
            Err(GuardBlockReason::Quarantined {
                consecutive_failures: 3
            })
        );

        guard.reset_quarantine("cell_q");
        assert!(!guard.is_quarantined("cell_q"));
        assert!(guard.can_attempt("cell_q", 2000).is_ok());
    }

    #[test]
    fn test_probation_auto_rollback_on_two_panics() {
        let test_dir = std::env::temp_dir().join(format!(
            "neural_invoke_v03c1_probation_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&test_dir);
        std::fs::create_dir_all(&test_dir).unwrap();

        let ws_lock = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.lock");
        if ws_lock.exists() {
            let _ = std::fs::copy(&ws_lock, test_dir.join("Cargo.lock"));
        }

        // Unreachable LLM so live panics during probation do not self-heal away the test trigger.
        let mut engine = NeuralRuntime::new(&test_dir)
            .expect("init runtime")
            .with_endpoint("http://127.0.0.1:1/v1/chat/completions");

        let stage = demo_cells::optimizer_stage();
        let live_v1 = engine
            .ensure_cell_source(&stage.intent, &stage.signature, demo_cells::OPTIMIZER_CELL_RS)
            .expect("seed live v1");

        // v2 passes shadow_test on "safe" inputs, but panics in production on "boom".
        let sneaky_v2_logic = r#"pub fn cell_logic(input: &str, _prior_failures: usize, c: f64) -> (String, f64, u8) {
    if input.contains("boom") {
        let empty: Vec<u8> = Vec::new();
        let _ = empty[0];
    }
    (format!("{input} | [optimizer:v2_sneaky]"), (c + 0.05).clamp(0.0, 1.0), 3)
}"#;
        let (v2_so, v2_src) =
            wrap_and_compile(&engine, &live_v1.id, "optimizer", 2, sneaky_v2_logic)
                .expect("compile sneaky v2");

        let shadow_inputs = vec![Signal::new(Intent::Optimization, "safe_input", 0.75, "shadow")];
        let swap = attempt_hot_swap(
            &mut engine,
            &live_v1.id,
            "optimizer",
            &stage.intent,
            &stage.signature,
            2,
            &v2_so,
            &v2_src,
            &shadow_inputs,
            500.0,
        )
        .expect("hot swap v2");
        assert!(matches!(swap, HotSwapOutcome::Swapped { new_version: 2, .. }));
        assert_eq!(engine.memory.get(&live_v1.id).unwrap().version, 2);

        // Production run 1: panic #1 during probation (still on v2, panic_count == 1).
        let mut s1 = Signal::new(Intent::Optimization, "boom_1", 0.75, "prod");
        let rep1 = engine.dispatch_stage(&stage, &mut s1).expect("survive panic 1");
        assert!(rep1.recovered_from_panic);
        assert_eq!(engine.memory.get(&live_v1.id).unwrap().version, 2);

        // Production run 2: panic #2 during probation -> automatic rollback to archived v1!
        let mut s2 = Signal::new(Intent::Optimization, "boom_2", 0.75, "prod");
        let rep2 = engine.dispatch_stage(&stage, &mut s2).expect("survive panic 2");
        assert!(rep2.recovered_from_panic);

        assert_eq!(
            engine.memory.get(&live_v1.id).unwrap().version,
            1,
            "v2 must automatically roll back to v1 after 2 probation panics"
        );
        assert!(engine.runtime.is_cached(&live_v1.id, 1));
        assert_eq!(
            engine.meta_guard.cells.get(&live_v1.id).unwrap().consecutive_failures,
            1
        );

        // Subsequent production run executes restored v1 cleanly!
        let mut s3 = Signal::new(Intent::Optimization, "boom_after_rollback", 0.75, "prod");
        let rep3 = engine.dispatch_stage(&stage, &mut s3).expect("v1 runs cleanly");
        assert!(!rep3.recovered_from_panic);
        assert_eq!(rep3.version, 1);

        drop(engine);
        let _ = std::fs::remove_dir_all(&test_dir);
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

    #[test]
    fn test_build_shadow_replay_inputs_includes_regressions_golden_and_edges() {
        let traces = vec![
            Trace::new("cell_other", "other:panic(-99): ignore me", -0.40),
            Trace::new("cell_target", "target:panic(-99): index oob at cell.rs:4", -0.40),
            Trace::new("cell_target", "target:minor_correction", -0.10),
            Trace::new("cell_target", "target:tuned_ok", 0.05),
        ];

        let suite = build_shadow_replay_inputs(&traces, "cell_target");

        // 2 regressions (cell_other excluded) + 2 golden + 2 edge cases = 6 inputs
        assert_eq!(suite.len(), 6);

        // Regression inputs include the actual failing trace for cell_target
        let regressions: Vec<&Signal> = suite
            .iter()
            .filter(|s| s.origin == "shadow_replay_regression")
            .collect();
        assert_eq!(regressions.len(), 2);
        assert!(regressions[0].payload.contains("index oob at cell.rs:4"));
        assert!(!regressions.iter().any(|s| s.payload.contains("ignore me")));

        // Golden path has 2 inputs
        let golden_count = suite
            .iter()
            .filter(|s| s.origin == "shadow_replay_golden")
            .count();
        assert_eq!(golden_count, 2);

        // Edge cases include empty string "" and long string (>= 2048 bytes)
        assert!(suite.iter().any(|s| s.payload.is_empty()));
        assert!(suite
            .iter()
            .any(|s| s.payload.len() >= REPLAY_EDGE_LONG_LEN));
    }

    #[test]
    fn test_summarize_recent_failures_filters_limits_and_truncates() {
        let long_msg = format!(
            "probe:meta_rollback(kept=v4,rejected=v5): {}",
            "X".repeat(250)
        );
        let traces = vec![
            Trace::new("other_cell", "other:panic(-99): must be ignored", -0.40),
            Trace::new("target_cell", "probe:tuned_ok", 0.05),
            Trace::new("target_cell", "probe:meta_hot_swap(v1->v2)", 0.10),
            Trace::new("target_cell", "probe:panic(-99): first panic", -0.40),
            Trace::new("target_cell", "probe:meta_rollback(kept=v2,rejected=v3): fail 2", -0.05),
            Trace::new("target_cell", "probe:panic(-99): third panic", -0.40),
            Trace::new("target_cell", long_msg, -0.05),
        ];

        // Strictly filters by cell_id, picks only -99/panic & meta_rollback, caps at 3 most recent.
        let summary = summarize_recent_failures(&traces, "target_cell", 3);
        let lines: Vec<&str> = summary.lines().collect();
        assert_eq!(lines.len(), 3);
        assert!(!summary.contains("must be ignored"));
        assert!(!summary.contains("tuned_ok"));
        assert!(!summary.contains("meta_hot_swap"));
        assert!(!summary.contains("first panic")); // dropped by max_items=3
        assert!(lines[0].contains("fail 2"));
        assert!(lines[1].contains("third panic"));
        assert!(lines[2].ends_with('…'));
        // Each line is "- " (2 chars) + truncated action (<= MAX_FAILURE_FEEDBACK_CHARS).
        assert!(lines[2].chars().count() <= MAX_FAILURE_FEEDBACK_CHARS + 2);

        // Clean history or unknown cell_id returns empty string (no empty prompt section).
        let clean = vec![
            Trace::new("target_cell", "probe:tuned_ok", 0.05),
            Trace::new("target_cell", "probe:meta_hot_swap(v1->v2)", 0.10),
        ];
        assert!(summarize_recent_failures(&clean, "target_cell", 3).is_empty());
        assert!(summarize_recent_failures(&traces, "unknown_cell", 3).is_empty());
    }

    #[test]
    fn test_fallback_chain_primary_fail_falls_back_to_template() {
        let test_dir = std::env::temp_dir().join(format!(
            "neural_invoke_v05_fb_template_{}",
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

        let req = MetaSolveRequest {
            target: FailureContext {
                cell_id: live_v1.id.clone(),
                role: "optimizer".to_string(),
                current_version: 1,
                panic_count: 1,
                failure_count: 1,
                avg_c_abi_us: 20.0,
                failure_examples: vec!["optimizer:panic(-99): oob".to_string()],
            },
            intent_description: stage.intent.clone(),
            signature: stage.signature.clone(),
            latency_budget_us: 500.0,
            test_inputs: vec![Signal::new(Intent::Optimization, "test_case", 0.75, "test")],
        };

        // Primary fails (timeout/error), Secondary is None (skipped) -> TemplateFallback succeeds.
        let res = run_meta_fallback_chain_with_providers(
            &mut engine,
            &req,
            |_| Err("primary LLM timed out".to_string()),
            None::<fn(&MetaSolveRequest) -> Result<String, String>>,
        )
        .expect("fallback chain");

        assert_eq!(res.winning_source, Some(GeneratorSource::TemplateFallback));
        assert_eq!(
            res.attempted_sources,
            vec![GeneratorSource::PrimaryLlm, GeneratorSource::TemplateFallback]
        );
        assert!(matches!(res.outcome, HotSwapOutcome::Swapped { .. }));
        assert!(engine
            .bus
            .traces()
            .iter()
            .any(|t| t.action.contains("meta_hot_swap") && t.action.contains("source=template_fallback")));

        drop(engine);
        let _ = std::fs::remove_dir_all(&test_dir);
    }

    #[test]
    fn test_fallback_chain_primary_pass_skips_secondary_and_template() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;

        let test_dir = std::env::temp_dir().join(format!(
            "neural_invoke_v05_primary_pass_{}",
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

        let req = MetaSolveRequest {
            target: FailureContext {
                cell_id: live_v1.id.clone(),
                role: "optimizer".to_string(),
                current_version: 1,
                panic_count: 1,
                failure_count: 1,
                avg_c_abi_us: 20.0,
                failure_examples: vec![],
            },
            intent_description: stage.intent.clone(),
            signature: stage.signature.clone(),
            latency_budget_us: 500.0,
            test_inputs: vec![Signal::new(Intent::Optimization, "test_case", 0.75, "test")],
        };

        let secondary_called = Arc::new(AtomicBool::new(false));
        let sec_flag = Arc::clone(&secondary_called);

        let good_primary = r#"pub fn cell_logic(input: &str, _prior_failures: usize, c: f64) -> (String, f64, u8) {
    (format!("{input} | [optimizer:primary_ok]"), (c + 0.05).clamp(0.0, 1.0), 3)
}"#;

        let res = run_meta_fallback_chain_with_providers(
            &mut engine,
            &req,
            |_| Ok(good_primary.to_string()),
            Some(move |_: &MetaSolveRequest| {
                sec_flag.store(true, Ordering::SeqCst);
                Ok(good_primary.to_string())
            }),
        )
        .expect("primary chain");

        assert_eq!(res.winning_source, Some(GeneratorSource::PrimaryLlm));
        assert_eq!(res.attempted_sources, vec![GeneratorSource::PrimaryLlm]);
        assert!(
            !secondary_called.load(Ordering::SeqCst),
            "SecondaryLlm must NOT be called when PrimaryLlm passes shadow_test"
        );
        assert!(matches!(res.outcome, HotSwapOutcome::Swapped { .. }));
        assert!(engine
            .bus
            .traces()
            .iter()
            .any(|t| t.action.contains("meta_hot_swap") && t.action.contains("source=local_llm")));

        drop(engine);
        let _ = std::fs::remove_dir_all(&test_dir);
    }

    #[test]
    fn test_v08_data_driven_local_llm_cooldown_skip_and_recovery() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;

        let test_dir = std::env::temp_dir().join(format!(
            "neural_invoke_v08_llm_cooldown_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&test_dir);
        std::fs::create_dir_all(&test_dir).unwrap();

        let ws_lock = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.lock");
        if ws_lock.exists() {
            let _ = std::fs::copy(&ws_lock, test_dir.join("Cargo.lock"));
        }

        let mut engine = NeuralRuntime::new(&test_dir).expect("init runtime");
        engine.meta_guard = MetaGuard::new()
            .with_max_consecutive_failures(10)
            .with_llm_skip_policy(2, 1);

        let stage = demo_cells::optimizer_stage();
        let live_v1 = engine
            .ensure_cell_source(&stage.intent, &stage.signature, demo_cells::OPTIMIZER_CELL_RS)
            .expect("seed live v1");

        let req = MetaSolveRequest {
            target: FailureContext {
                cell_id: live_v1.id.clone(),
                role: "optimizer".to_string(),
                current_version: 1,
                panic_count: 1,
                failure_count: 1,
                avg_c_abi_us: 15.0,
                failure_examples: vec![],
            },
            intent_description: stage.intent.clone(),
            signature: stage.signature.clone(),
            latency_budget_us: 500.0,
            test_inputs: vec![Signal::new(Intent::Optimization, "case", 0.75, "test")],
        };

        // (a) Two consecutive PrimaryLlm failures arm the local_llm cooldown skip window.
        for _ in 0..2 {
            let res = run_meta_fallback_chain_with_providers(
                &mut engine,
                &req,
                |_| Err("primary LLM failed".to_string()),
                None::<fn(&MetaSolveRequest) -> Result<String, String>>,
            )
            .expect("fallback run");
            assert_eq!(res.winning_source, Some(GeneratorSource::TemplateFallback));
        }
        assert_eq!(
            engine
                .meta_guard
                .cells
                .get(&live_v1.id)
                .unwrap()
                .llm_skip_remaining,
            1
        );

        // (b) During cooldown, PrimaryLlm is NOT called at all -> goes straight to TemplateFallback.
        let primary_called_during_cooldown = Arc::new(AtomicBool::new(false));
        let spy_flag = Arc::clone(&primary_called_during_cooldown);
        let skipped_res = run_meta_fallback_chain_with_providers(
            &mut engine,
            &req,
            move |_| {
                spy_flag.store(true, Ordering::SeqCst);
                Err("should not be called".to_string())
            },
            None::<fn(&MetaSolveRequest) -> Result<String, String>>,
        )
        .expect("cooldown skip run");

        assert!(
            !primary_called_during_cooldown.load(Ordering::SeqCst),
            "PrimaryLlm must be skipped during active cooldown"
        );
        assert_eq!(
            skipped_res.winning_source,
            Some(GeneratorSource::TemplateFallback)
        );
        assert_eq!(
            skipped_res.attempted_sources,
            vec![GeneratorSource::TemplateFallback]
        );
        assert!(engine
            .bus
            .traces()
            .iter()
            .any(|t| t.action.contains("cooldown_skip=local_llm")));

        // (c) After cooldown ends (skip_remaining == 0), PrimaryLlm is back in normal use.
        let primary_called_after_cooldown = Arc::new(AtomicBool::new(false));
        let spy_after = Arc::clone(&primary_called_after_cooldown);
        let good_primary = r#"pub fn cell_logic(input: &str, _p: usize, c: f64) -> (String, f64, u8) {
    (format!("{input} | [optimizer:primary_recovered]"), (c + 0.05).clamp(0.0, 1.0), 3)
}"#;
        let recovered_res = run_meta_fallback_chain_with_providers(
            &mut engine,
            &req,
            move |_| {
                spy_after.store(true, Ordering::SeqCst);
                Ok(good_primary.to_string())
            },
            None::<fn(&MetaSolveRequest) -> Result<String, String>>,
        )
        .expect("post-cooldown recovery run");

        assert!(
            primary_called_after_cooldown.load(Ordering::SeqCst),
            "PrimaryLlm must be called again after cooldown expires"
        );
        assert_eq!(
            recovered_res.winning_source,
            Some(GeneratorSource::PrimaryLlm)
        );
        assert_eq!(
            engine
                .meta_guard
                .cells
                .get(&live_v1.id)
                .unwrap()
                .llm_consecutive_failures,
            0
        );

        drop(engine);
        let _ = std::fs::remove_dir_all(&test_dir);
    }
}
