pub mod gui;

use neural_invoke::bus::PipelineStage;
use neural_invoke::memory::{CellRecord, NeuronMemory};
use neural_invoke::meta::{
    attempt_hot_swap_with_source, shadow_test, summarize_recent_failures,
    synthesize_cell_logic_with_traces, validate_llm_output, wrap_and_compile, CellGuardStatus,
    FailureContext, HotSwapOutcome, MetaSolveRequest, DEFAULT_FAILURE_FEEDBACK_ITEMS,
};
use neural_invoke::runtime::NativeRuntime;
use neural_invoke::signal::{Intent, Signal};
use neural_invoke::synthesizer::{GeneratorSource, SecondaryLlmConfig};
use neural_invoke::NeuralRuntime;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;

pub const NORMALIZER_ROLE: &str = "product_quote_normalizer";
pub const NORMALIZER_INTENT: &str = "\
Normalize heterogeneous product quote payloads from multiple evolving backend APIs (A, B, C) into \
a single canonical JSON object `{\"sku\":\"<id>\",\"price_eur\":<number>,\"currency\":\"EUR\",\"in_stock\":<bool>}`. \
Handle numeric or string prices with units/commas (e.g. \"19.95 EUR\", \"24,50 EUR\", \"14,90€\"), \
renamed fields (`sku`/`product_id`/`item_code`/`product_code`, `price`/`unit_price`/`cost`/`amount`/`price_eur`, \
`in_stock`/`available`/`stock`), missing optional fields (`currency` defaults to \"EUR\", `in_stock` defaults to true), \
and delimited key=value strings inside `{\"raw\":\"...\"}` using `;` or `|` separators. Never panic on malformed input.";

pub const NORMALIZER_SIGNATURE: &str =
    "Signal { payload: \"<raw_backend_json>\" } -> Signal { payload: \"{\\\"sku\\\":...,\\\"price_eur\\\":...,\\\"currency\\\":\\\"EUR\\\",\\\"in_stock\\\":...}\" }";

pub const BACKENDS: [&str; 3] = ["api_a", "api_b", "api_c"];
pub const TOTAL_ROUNDS: usize = 6;

/// Canonical normalized product quote returned by the single shared Intent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NormalizedQuote {
    pub sku: String,
    pub price_eur: f64,
    pub currency: String,
    pub in_stock: bool,
}

/// Initial naive v1 cell logic: works cleanly on Rounds 1-2 (strict v1 schema),
/// but panics (`-99`) as soon as a backend drifts (string price with unit, renamed field,
/// missing field, or delimited payload).
pub const NAIVE_V1_NORMALIZER_LOGIC: &str = r#"pub fn cell_logic(input: &str, _prior_failures: usize, current_confidence: f64) -> (String, f64, u8) {
    let v: Value = serde_json::from_str(input).unwrap();
    let sku = v["sku"].as_str().unwrap();
    let price = v["price"].as_f64().unwrap();
    let currency = v["currency"].as_str().unwrap();
    let in_stock = v["in_stock"].as_bool().unwrap();
    let out = format!(
        "{{\"sku\":\"{}\",\"price_eur\":{:.2},\"currency\":\"{}\",\"in_stock\":{}}}",
        sku, price, currency, in_stock
    );
    (out, (current_confidence + 0.05).clamp(0.0, 1.0), 3)
}"#;

/// Deterministic resilient fallback cell logic (used by Meta-Cell if local/secondary LLM
/// is unavailable or fails shadow/semantic verification).
pub const RESILIENT_NORMALIZER_LOGIC: &str = r#"fn parse_price_str(s: &str) -> Option<f64> {
    let mut buf = String::new();
    let mut started = false;
    for ch in s.chars() {
        if ch.is_ascii_digit() || (ch == '-' && !started) {
            buf.push(ch);
            started = true;
        } else if (ch == '.' || ch == ',') && started {
            buf.push('.');
        } else if started {
            break;
        }
    }
    buf.parse::<f64>().ok().filter(|n| n.is_finite())
}

fn parse_bool_str(s: &str) -> Option<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "true" | "yes" | "1" | "in_stock" | "available" => Some(true),
        "false" | "no" | "0" | "out_of_stock" => Some(false),
        _ => None,
    }
}

fn extract_from_kv(raw: &str) -> (String, f64, String, bool) {
    let mut sku = String::new();
    let mut price = 0.0_f64;
    let mut currency = "EUR".to_string();
    let mut in_stock = true;

    for token in raw.split(|c| c == ';' || c == '|') {
        if let Some((k, v)) = token.split_once('=') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            match key.as_str() {
                "sku" | "product_id" | "item_code" | "product_code" | "id" => {
                    sku = val.to_string();
                }
                "price" | "unit_price" | "cost" | "amount" | "price_eur" => {
                    if let Some(p) = parse_price_str(val) {
                        price = p;
                    }
                }
                "currency" => {
                    if !val.is_empty() {
                        currency = val.to_ascii_uppercase();
                    }
                }
                "in_stock" | "available" | "stock" => {
                    if let Some(b) = parse_bool_str(val) {
                        in_stock = b;
                    }
                }
                _ => {}
            }
        }
    }
    (sku, price, currency, in_stock)
}

pub fn cell_logic(input: &str, _prior_failures: usize, current_confidence: f64) -> (String, f64, u8) {
    let base = if current_confidence.is_finite() { current_confidence } else { 0.5 };
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return (
            "{\"sku\":\"\",\"price_eur\":0.00,\"currency\":\"EUR\",\"in_stock\":false}".to_string(),
            (base - 0.1).clamp(0.0, 1.0),
            2,
        );
    }

    let (sku, price, currency, in_stock) = match serde_json::from_str::<Value>(trimmed) {
        Ok(Value::Object(map)) => {
            if let Some(raw_str) = map.get("raw").and_then(|v| v.as_str()) {
                extract_from_kv(raw_str)
            } else {
                let sku = ["sku", "product_id", "item_code", "product_code", "id"]
                    .iter()
                    .find_map(|k| map.get(*k).and_then(|v| v.as_str()))
                    .unwrap_or("")
                    .to_string();

                let price = ["price", "unit_price", "cost", "amount", "price_eur"]
                    .iter()
                    .find_map(|k| {
                        map.get(*k).and_then(|v| {
                            v.as_f64()
                                .or_else(|| v.as_str().and_then(parse_price_str))
                        })
                    })
                    .unwrap_or(0.0);

                let currency = map
                    .get("currency")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or("EUR")
                    .to_ascii_uppercase();

                let in_stock = ["in_stock", "available", "stock"]
                    .iter()
                    .find_map(|k| {
                        map.get(*k).and_then(|v| {
                            v.as_bool()
                                .or_else(|| v.as_str().and_then(parse_bool_str))
                        })
                    })
                    .unwrap_or(true);

                (sku, price, currency, in_stock)
            }
        }
        _ => extract_from_kv(trimmed),
    };

    let out = format!(
        "{{\"sku\":\"{}\",\"price_eur\":{:.2},\"currency\":\"{}\",\"in_stock\":{}}}",
        sku.replace('"', ""),
        price,
        currency.replace('"', ""),
        in_stock
    );
    let conf = if sku.is_empty() {
        (base - 0.05).clamp(0.0, 1.0)
    } else {
        (base + 0.05).clamp(0.0, 1.0)
    };
    (out, conf, if sku.is_empty() { 2 } else { 3 })
}"#;

#[derive(Debug, Clone)]
pub struct CallOutcome {
    pub round: usize,
    pub backend: String,
    pub file: String,
    pub cell_version: u32,
    pub panicked_before_heal: bool,
    pub healed_to_version: Option<u32>,
    pub heal_source: Option<String>,
    pub c_abi_elapsed: Duration,
    pub quote: NormalizedQuote,
}

#[derive(Debug, Clone)]
pub struct DemoSummary {
    pub cell_id: String,
    pub initial_version: u32,
    pub final_version: u32,
    pub total_calls: usize,
    pub panics_caught: usize,
    pub hot_swaps: usize,
    pub outcomes: Vec<CallOutcome>,
}

/// Live UI state for one of the 3 backend cards (`api_a`, `api_b`, `api_c`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendCardState {
    pub backend: String,
    pub file: String,
    pub round: usize,
    /// One of: "idle", "hot", "panic", "healing", "healed"
    pub status: String,
    pub cell_version: u32,
    pub latency_us: Option<f64>,
    pub raw_input: String,
    pub normalized_output: Option<NormalizedQuote>,
    pub note: String,
}

/// Live UI state for one step in the Self-Heal Pipeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineStepState {
    pub id: String,
    pub label: String,
    /// One of: "idle", "active", "done", "panic"
    pub state: String,
    pub detail: String,
}

/// Chronological event item for the compact dashboard log.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogEvent {
    pub seq: usize,
    pub round: usize,
    pub backend: String,
    /// One of: "info", "hot", "panic", "heal", "swap"
    pub level: String,
    pub message: String,
    pub generator_source: Option<String>,
}

/// Full JSON snapshot served by `/api/state` to the live dashboard.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DashboardState {
    pub role: String,
    pub cell_id: String,
    pub current_round: usize,
    pub total_rounds: usize,
    pub initial_version: u32,
    pub current_version: u32,
    pub meta_guard_status: String,
    pub panics_caught: usize,
    pub hot_swaps: usize,
    pub last_generator_source: Option<String>,
    pub running: bool,
    pub error: Option<String>,
    pub cards: Vec<BackendCardState>,
    pub pipeline: Vec<PipelineStepState>,
    pub events: Vec<LogEvent>,
}

impl DashboardState {
    pub fn initial_pipeline() -> Vec<PipelineStepState> {
        vec![
            PipelineStepState {
                id: "panic".into(),
                label: "PANIC (-99)".into(),
                state: "idle".into(),
                detail: "Odotetaan".into(),
            },
            PipelineStepState {
                id: "trace".into(),
                label: "traces.jsonl".into(),
                state: "idle".into(),
                detail: "Episodinen jälki".into(),
            },
            PipelineStepState {
                id: "synth".into(),
                label: "local_llm / fallback".into(),
                state: "idle".into(),
                detail: "Synteesiketju".into(),
            },
            PipelineStepState {
                id: "validate".into(),
                label: "validate".into(),
                state: "idle".into(),
                detail: "Staattinen tarkistus".into(),
            },
            PipelineStepState {
                id: "shadow".into(),
                label: "shadow_test".into(),
                state: "idle".into(),
                detail: "Regressio + semantiikka".into(),
            },
            PipelineStepState {
                id: "swap".into(),
                label: "hot_swap (v1 → v2)".into(),
                state: "idle".into(),
                detail: "Livenä vaihto".into(),
            },
        ]
    }
}

pub fn normalizer_stage() -> PipelineStage {
    PipelineStage::new(NORMALIZER_ROLE, NORMALIZER_INTENT, NORMALIZER_SIGNATURE)
}

fn next_fresh_version(engine: &NeuralRuntime, cell_id: &str, min_version: u32) -> u32 {
    let bin_dir = engine.synthesizer.base_dir().join("bin");
    let mut v = min_version + 1;
    while bin_dir.join(format!("{cell_id}_v{v}.so")).exists() {
        v += 1;
    }
    v
}

/// Ensures `Cargo.lock` is present in `runtime_dir` so inner cell builds work offline.
pub fn ensure_offline_cargo_lock(runtime_dir: &Path) {
    let target_lock = runtime_dir.join("Cargo.lock");
    if target_lock.exists() {
        return;
    }
    let _ = fs::create_dir_all(runtime_dir);
    let candidates = [
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.lock"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../Cargo.lock"),
    ];
    for cand in candidates {
        if cand.exists() && fs::copy(&cand, &target_lock).is_ok() {
            return;
        }
    }
}

/// Seeds the naive v1 cell directly so the demo always starts from a clean v1 schema adapter.
pub fn seed_naive_v1_cell(engine: &mut NeuralRuntime) -> Result<CellRecord, String> {
    let stage = normalizer_stage();
    let cell_id = NeuronMemory::compute_cell_id(&stage.intent, &stage.signature);
    let current_v = engine.memory.get(&cell_id).map(|r| r.version).unwrap_or(0);
    let ver = next_fresh_version(engine, &cell_id, current_v);

    let (so_path, wrapped_src) = wrap_and_compile(
        engine,
        &cell_id,
        NORMALIZER_ROLE,
        ver,
        NAIVE_V1_NORMALIZER_LOGIC,
    )?;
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

/// Formats the current `MetaGuard` status for a cell.
pub fn format_meta_guard_status(engine: &NeuralRuntime, cell_id: &str) -> String {
    match engine.meta_guard.cells.get(cell_id) {
        None => "Active".to_string(),
        Some(g) => match g.status {
            CellGuardStatus::Quarantine => {
                format!("Quarantine (failures={})", g.consecutive_failures)
            }
            CellGuardStatus::Active => {
                if let Some(p) = &g.probation {
                    format!(
                        "Active · Probation (v{}, {} runs left)",
                        p.candidate_version, p.remaining_runs
                    )
                } else {
                    "Active".to_string()
                }
            }
        },
    }
}

/// Semantic verification gate: ensures candidate produces valid `NormalizedQuote` JSON
/// with non-empty `sku` and positive `price_eur` on all observed inputs, and never panics
/// on empty/garbage strings.
fn verify_candidate_semantics(
    cell_id: &str,
    version: u32,
    so_path: &Path,
    observed_inputs: &[Signal],
) -> Result<(), String> {
    let mut rt = NativeRuntime::new();
    rt.preload(cell_id, version, so_path)
        .map_err(|e| format!("preload failed: {e}"))?;

    for (idx, sig_in) in observed_inputs.iter().enumerate() {
        let input_json = serde_json::to_string(sig_in)
            .map_err(|e| format!("case #{idx}: serialize failed: {e}"))?;
        let out = rt
            .execute(cell_id, version, so_path, &input_json)
            .map_err(|e| format!("case #{idx}: exec failed: {e}"))?;
        let sig_out: Signal = serde_json::from_str(&out.payload)
            .map_err(|e| format!("case #{idx}: invalid Signal JSON: {e}"))?;
        let quote: NormalizedQuote = serde_json::from_str(&sig_out.payload).map_err(|e| {
            format!(
                "case #{idx}: invalid NormalizedQuote JSON ({:?}): {e}",
                sig_out.payload
            )
        })?;
        if quote.sku.trim().is_empty() {
            return Err(format!("case #{idx}: empty sku in normalized output"));
        }
        if !quote.price_eur.is_finite() || quote.price_eur <= 0.0 {
            return Err(format!(
                "case #{idx}: invalid price_eur ({}) in normalized output",
                quote.price_eur
            ));
        }
    }

    let empty_sig = Signal::new(Intent::Query, "", 0.5, "semantic_edge");
    let empty_json = serde_json::to_string(&empty_sig).map_err(|e| e.to_string())?;
    rt.execute(cell_id, version, so_path, &empty_json)
        .map_err(|e| format!("empty-input edge case failed: {e}"))?;

    Ok(())
}

/// Stateful, step-by-step demo session powering both the CLI and the live GUI dashboard.
pub struct DemoSession {
    pub engine: NeuralRuntime,
    pub backends_dir: PathBuf,
    pub runtime_dir: PathBuf,
    pub stage: PipelineStage,
    pub state: DashboardState,
    pub observed_inputs: Vec<Signal>,
    pub outcomes: Vec<CallOutcome>,
}

impl DemoSession {
    pub fn new(backends_dir: PathBuf, runtime_dir: PathBuf, reset_dir: bool) -> Result<Self, String> {
        if reset_dir && runtime_dir.exists() {
            fs::remove_dir_all(&runtime_dir)
                .map_err(|e| format!("Failed to reset {}: {e}", runtime_dir.display()))?;
        }
        ensure_offline_cargo_lock(&runtime_dir);
        // Let SignalBus capture -99 panics immediately so our Meta-Cell pipeline drives the
        // live `local_llm` -> `secondary_llm` -> `template_fallback` repair cleanly in one step.
        let mut engine = NeuralRuntime::new(&runtime_dir)?
            .with_endpoint("http://127.0.0.1:1/v1/chat/completions");
        let stage = normalizer_stage();
        let seeded = seed_naive_v1_cell(&mut engine)?;
        let cell_id = seeded.id.clone();
        let initial_version = seeded.version;

        let cards = BACKENDS
            .iter()
            .map(|b| BackendCardState {
                backend: (*b).to_string(),
                file: format!("{b}_round_1.json"),
                round: 0,
                status: "idle".to_string(),
                cell_version: initial_version,
                latency_us: None,
                raw_input: String::new(),
                normalized_output: None,
                note: "Odottaa kierrosta 1".to_string(),
            })
            .collect();

        let meta_guard_status = format_meta_guard_status(&engine, &cell_id);
        let mut state = DashboardState {
            role: NORMALIZER_ROLE.to_string(),
            cell_id,
            current_round: 0,
            total_rounds: TOTAL_ROUNDS,
            initial_version,
            current_version: initial_version,
            meta_guard_status,
            panics_caught: 0,
            hot_swaps: 0,
            last_generator_source: None,
            running: false,
            error: None,
            cards,
            pipeline: DashboardState::initial_pipeline(),
            events: Vec::new(),
        };

        state.events.push(LogEvent {
            seq: 1,
            round: 0,
            backend: "system".into(),
            level: "info".into(),
            message: format!(
                "Alustettu naiivi v{} solu ({}). Valmis 6 kierroksen ajoon.",
                initial_version, state.cell_id
            ),
            generator_source: None,
        });

        Ok(Self {
            engine,
            backends_dir,
            runtime_dir,
            stage,
            state,
            observed_inputs: Vec::new(),
            outcomes: Vec::new(),
        })
    }

    fn push_event(
        &mut self,
        round: usize,
        backend: &str,
        level: &str,
        message: impl Into<String>,
        generator_source: Option<String>,
    ) {
        let seq = self.state.events.len() + 1;
        self.state.events.push(LogEvent {
            seq,
            round,
            backend: backend.to_string(),
            level: level.to_string(),
            message: message.into(),
            generator_source,
        });
    }

    fn set_pipeline_step(&mut self, id: &str, state: &str, detail: impl Into<String>, label: Option<String>) {
        if let Some(step) = self.state.pipeline.iter_mut().find(|s| s.id == id) {
            step.state = state.to_string();
            step.detail = detail.into();
            if let Some(l) = label {
                step.label = l;
            }
        }
    }

    fn sync_meta_state(&mut self) {
        self.state.current_version = self
            .engine
            .memory
            .get(&self.state.cell_id)
            .map(|r| r.version)
            .unwrap_or(self.state.initial_version);
        self.state.meta_guard_status =
            format_meta_guard_status(&self.engine, &self.state.cell_id);
    }

    /// Runs the next single round (`current_round + 1`) across all 3 backends (`api_a`, `api_b`, `api_c`),
    /// invoking `on_update` after every state transition so the live GUI can animate each step.
    pub fn step_next_round<F>(
        &mut self,
        verbose: bool,
        ui_pacing: bool,
        mut on_update: F,
    ) -> Result<bool, String>
    where
        F: FnMut(&DashboardState),
    {
        if self.state.current_round >= TOTAL_ROUNDS {
            return Ok(false);
        }

        let round = self.state.current_round + 1;
        self.state.current_round = round;
        self.state.error = None;

        if verbose {
            println!("--- Round {round}/{TOTAL_ROUNDS} ---");
        }

        for (idx, backend) in BACKENDS.iter().enumerate() {
            let filename = format!("{backend}_round_{round}.json");
            let file_path = self.backends_dir.join(&filename);
            let raw_payload = fs::read_to_string(&file_path)
                .map_err(|e| format!("Failed to read {}: {e}", file_path.display()))?;

            let ver_before = self
                .engine
                .memory
                .get(&self.state.cell_id)
                .map(|r| r.version)
                .unwrap_or(self.state.initial_version);

            self.state.cards[idx].file = filename.clone();
            self.state.cards[idx].round = round;
            self.state.cards[idx].raw_input = raw_payload.trim().to_string();
            self.state.cards[idx].cell_version = ver_before;

            let base_signal = Signal::new(
                Intent::Query,
                raw_payload.clone(),
                0.80,
                format!("{backend}:round_{round}"),
            );
            self.observed_inputs.push(base_signal.clone());

            let mut sig = base_signal.clone();
            let rep = self.engine.dispatch_stage(&self.stage, &mut sig)?;

            let mut panicked_before_heal = false;
            let mut healed_to_version = None;
            let mut heal_source = None;
            let final_rep;

            let parsed_first = if rep.recovered_from_panic {
                None
            } else {
                serde_json::from_str::<NormalizedQuote>(&sig.payload)
                    .ok()
                    .filter(|q| !q.sku.is_empty() && q.price_eur > 0.0)
            };

            if rep.recovered_from_panic || parsed_first.is_none() {
                panicked_before_heal = rep.recovered_from_panic;
                if rep.recovered_from_panic {
                    self.state.panics_caught += 1;
                }

                self.state.cards[idx].status = "panic".to_string();
                self.state.cards[idx].normalized_output = None;
                self.state.cards[idx].latency_us = Some(rep.exec_elapsed.as_secs_f64() * 1_000_000.0);
                self.state.cards[idx].note = format!("PANIC (-99) solulla v{ver_before} → käynnistetään korjaus");

                self.state.pipeline = DashboardState::initial_pipeline();
                self.set_pipeline_step("panic", "panic", format!("{backend} ({filename})"), None);
                self.set_pipeline_step("trace", "done", format!("{} jälkeä tallennettu", self.engine.bus.traces().len()), None);
                self.set_pipeline_step("synth", "active", "Haetaan korjauskandidaattia...", None);

                self.push_event(
                    round,
                    backend,
                    "panic",
                    format!("PANIC (-99) solulla v{ver_before} ({filename}) — Meta-Cell korjaus käynnistyy"),
                    None,
                );
                self.sync_meta_state();
                on_update(&self.state);

                if verbose {
                    println!(
                        "  [!] {backend:<5} ({filename:<20}) -> PANIC (-99) caught on v{ver_before}! Triggering Meta-Cell self-heal..."
                    );
                }

                if ui_pacing {
                    thread::sleep(Duration::from_millis(350));
                }

                self.state.cards[idx].status = "healing".to_string();
                self.state.cards[idx].note = "Meta-Cell korjaa solua taustalla...".to_string();
                on_update(&self.state);

                let (new_ver, src) = self.run_meta_cell_repair(
                    round,
                    backend,
                    &raw_payload,
                    verbose,
                    ui_pacing,
                    &mut on_update,
                )?;

                self.state.hot_swaps += 1;
                self.state.last_generator_source = Some(src.as_str().to_string());
                healed_to_version = Some(new_ver);
                heal_source = Some(src.as_str().to_string());

                sig = base_signal;
                final_rep = self.engine.dispatch_stage(&self.stage, &mut sig)?;
                if final_rep.recovered_from_panic {
                    return Err(format!(
                        "Retry after hot-swap v{new_ver} still panicked on {filename}"
                    ));
                }
            } else {
                final_rep = rep;
            }

            let quote: NormalizedQuote = serde_json::from_str(&sig.payload).map_err(|e| {
                format!(
                    "Failed to parse normalized output for {filename} ({:?}): {e}",
                    sig.payload
                )
            })?;
            self.sync_meta_state();
            let active_ver = self.state.current_version;
            let lat_us = final_rep.exec_elapsed.as_secs_f64() * 1_000_000.0;

            self.state.cards[idx].cell_version = active_ver;
            self.state.cards[idx].latency_us = Some(lat_us);
            self.state.cards[idx].normalized_output = Some(quote.clone());
            if healed_to_version.is_some() {
                self.state.cards[idx].status = "healed".to_string();
                self.state.cards[idx].note = format!(
                    "Korjattu → v{active_ver} ({})",
                    heal_source.as_deref().unwrap_or("unknown")
                );
                self.push_event(
                    round,
                    backend,
                    "heal",
                    format!(
                        "Uusintayritys onnistui v{active_ver}: {} = {:.2} {} ({:.1} µs)",
                        quote.sku, quote.price_eur, quote.currency, lat_us
                    ),
                    heal_source.clone(),
                );
            } else {
                self.state.cards[idx].status = "hot".to_string();
                self.state.cards[idx].note = format!("Hot Path v{active_ver}");
                self.push_event(
                    round,
                    backend,
                    "hot",
                    format!(
                        "Hot Path v{active_ver}: {} = {:.2} {} ({:.1} µs)",
                        quote.sku, quote.price_eur, quote.currency, lat_us
                    ),
                    None,
                );
            }

            if verbose {
                let tag = if healed_to_version.is_some() {
                    format!("HEALED->v{active_ver}")
                } else {
                    format!("HOT    v{active_ver}")
                };
                println!(
                    "  [ok] {backend:<5} [{tag:<10}] sku={:<10} price={:>6.2} {} stock={:<5} (c_abi={:.2?})",
                    quote.sku,
                    quote.price_eur,
                    quote.currency,
                    quote.in_stock,
                    final_rep.exec_elapsed
                );
            }

            self.outcomes.push(CallOutcome {
                round,
                backend: (*backend).to_string(),
                file: filename,
                cell_version: active_ver,
                panicked_before_heal,
                healed_to_version,
                heal_source,
                c_abi_elapsed: final_rep.exec_elapsed,
                quote,
            });

            on_update(&self.state);
            if ui_pacing {
                thread::sleep(Duration::from_millis(120));
            }
        }

        if verbose {
            println!();
        }
        self.engine.flush_memory()?;
        self.sync_meta_state();
        on_update(&self.state);
        Ok(true)
    }

    fn run_meta_cell_repair<F>(
        &mut self,
        round: usize,
        backend: &str,
        failing_payload: &str,
        verbose: bool,
        ui_pacing: bool,
        on_update: &mut F,
    ) -> Result<(u32, GeneratorSource), String>
    where
        F: FnMut(&DashboardState),
    {
        let cell_id = self.state.cell_id.clone();
        let live_ver = self
            .engine
            .memory
            .get(&cell_id)
            .map(|r| r.version)
            .unwrap_or(1);

        let mut feedback = summarize_recent_failures(
            self.engine.bus.traces(),
            &cell_id,
            DEFAULT_FAILURE_FEEDBACK_ITEMS,
        );
        let sample_note = format!("Failing backend payload: {}", failing_payload.trim());
        if feedback.is_empty() {
            feedback = sample_note;
        } else {
            feedback = format!("{feedback}\n{sample_note}");
        }

        let meta_req = MetaSolveRequest {
            target: FailureContext {
                cell_id: cell_id.clone(),
                role: NORMALIZER_ROLE.to_string(),
                current_version: live_ver,
                panic_count: 1,
                failure_count: 1,
                avg_c_abi_us: 20.0,
                failure_examples: vec![feedback],
            },
            intent_description: NORMALIZER_INTENT.to_string(),
            signature: NORMALIZER_SIGNATURE.to_string(),
            latency_budget_us: 500.0,
            test_inputs: self.observed_inputs.clone(),
        };

        let mut sources: Vec<(GeneratorSource, Option<String>, Option<String>)> =
            vec![(GeneratorSource::PrimaryLlm, None, None)];
        if let Some(sec) = SecondaryLlmConfig::from_env() {
            sources.push((
                GeneratorSource::SecondaryLlm,
                Some(sec.endpoint),
                Some(sec.model),
            ));
        }
        sources.push((GeneratorSource::TemplateFallback, None, None));

        let mut next_ver = next_fresh_version(&self.engine, &cell_id, live_ver);
        for (source, ep, mdl) in sources {
            let max_attempts = match source {
                GeneratorSource::TemplateFallback => 1,
                _ => 2,
            };
            let mut attempt_req = meta_req.clone();

            for attempt in 1..=max_attempts {
                let code = match source {
                    GeneratorSource::TemplateFallback => RESILIENT_NORMALIZER_LOGIC.to_string(),
                    _ => match synthesize_cell_logic_with_traces(
                        &attempt_req,
                        self.engine.bus.traces(),
                        ep.as_deref(),
                        mdl.as_deref(),
                        false,
                    ) {
                        Ok((c, _)) => c,
                        Err(_) => {
                            if verbose {
                                println!(
                                    "    [Meta-Cell {:<17}] skipped (endpoint unavailable or error)",
                                    source.as_str()
                                );
                            }
                            self.push_event(
                                round,
                                backend,
                                "info",
                                format!("{} ohitettu (ei saatavilla)", source.as_str()),
                                Some(source.as_str().to_string()),
                            );
                            on_update(&self.state);
                            break;
                        }
                    },
                };

                self.set_pipeline_step(
                    "synth",
                    "done",
                    format!("Lähde: {} (#{attempt})", source.as_str()),
                    None,
                );
                self.set_pipeline_step("validate", "active", "Staattinen turvatarkistus...", None);
                on_update(&self.state);
                if ui_pacing {
                    thread::sleep(Duration::from_millis(180));
                }

                if let Err(e) = validate_llm_output(&code) {
                    if verbose {
                        println!(
                            "    [Meta-Cell {:<17}] attempt {attempt} rejected by static validator: {e}",
                            source.as_str()
                        );
                    }
                    self.push_event(
                        round,
                        backend,
                        "info",
                        format!("{} (#{attempt}) hylätty validoinnissa: {e}", source.as_str()),
                        Some(source.as_str().to_string()),
                    );
                    on_update(&self.state);
                    attempt_req
                        .target
                        .failure_examples
                        .push(format!("Static validator rejected previous code: {e}"));
                    continue;
                }

                let ver = next_ver;
                next_ver = next_fresh_version(&self.engine, &cell_id, ver);
                let (so, src) =
                    match wrap_and_compile(&self.engine, &cell_id, NORMALIZER_ROLE, ver, &code) {
                        Ok(pair) => pair,
                        Err(compile_err) => {
                            let snippet: String = compile_err.chars().take(450).collect();
                            if verbose {
                                println!(
                                    "    [Meta-Cell {:<17}] attempt {attempt} compile failed for v{ver}: {snippet}",
                                    source.as_str()
                                );
                            }
                            self.push_event(
                                round,
                                backend,
                                "info",
                                format!("{} (#{attempt}) käännösvirhe v{ver} — yritetään korjata", source.as_str()),
                                Some(source.as_str().to_string()),
                            );
                            on_update(&self.state);
                            attempt_req.target.failure_examples.push(format!(
                                "Previous Rust code failed to compile with:\n{snippet}\nFix the compiler error cleanly."
                            ));
                            continue;
                        }
                    };

                self.set_pipeline_step("validate", "done", format!("OK → käännetty v{ver}.so"), None);
                self.set_pipeline_step("shadow", "active", "Ajetaan shadow_test + semantiikka...", None);
                on_update(&self.state);
                if ui_pacing {
                    thread::sleep(Duration::from_millis(180));
                }

                let report = shadow_test(&cell_id, ver, &so, &self.observed_inputs, 500.0);
                if !report.passed {
                    if verbose {
                        println!(
                            "    [Meta-Cell {:<17}] attempt {attempt} shadow_test failed (panics={}, avg_lat={:.2}µs)",
                            source.as_str(),
                            report.panic_count,
                            report.avg_latency_us
                        );
                    }
                    attempt_req.target.failure_examples.push(format!(
                        "Previous candidate failed shadow_test (panics={}). Never panic on empty or malformed input.",
                        report.panic_count
                    ));
                    continue;
                }

                if let Err(sem_err) =
                    verify_candidate_semantics(&cell_id, ver, &so, &self.observed_inputs)
                {
                    if verbose {
                        println!(
                            "    [Meta-Cell {:<17}] attempt {attempt} semantic check failed: {sem_err}",
                            source.as_str()
                        );
                    }
                    attempt_req.target.failure_examples.push(format!(
                        "Previous candidate failed semantic check: {sem_err}"
                    ));
                    continue;
                }

                self.set_pipeline_step(
                    "shadow",
                    "done",
                    format!("0 paniikkia · {:.1} µs", report.avg_latency_us),
                    None,
                );
                self.set_pipeline_step(
                    "swap",
                    "active",
                    format!("Vaihdetaan v{live_ver} → v{ver}..."),
                    Some(format!("hot_swap (v{live_ver} → v{ver})")),
                );
                on_update(&self.state);
                if ui_pacing {
                    thread::sleep(Duration::from_millis(180));
                }

                let outcome = attempt_hot_swap_with_source(
                    &mut self.engine,
                    &cell_id,
                    NORMALIZER_ROLE,
                    NORMALIZER_INTENT,
                    NORMALIZER_SIGNATURE,
                    ver,
                    &so,
                    &src,
                    &self.observed_inputs,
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
                    self.set_pipeline_step(
                        "swap",
                        "done",
                        format!("v{old_version} → v{new_version} aktiivinen"),
                        Some(format!("hot_swap (v{old_version} → v{new_version})")),
                    );
                    self.push_event(
                        round,
                        backend,
                        "swap",
                        format!(
                            "Hot-Swap v{old_version} → v{new_version} (shadow avg {:.2} µs)",
                            report.avg_latency_us
                        ),
                        Some(source.as_str().to_string()),
                    );
                    self.sync_meta_state();
                    on_update(&self.state);

                    if verbose {
                        println!(
                            "    [Meta-Cell {:<17}] PASSED shadow_test + semantic gate -> Hot-Swapped v{} -> v{} (avg_lat={:.2}µs)",
                            source.as_str(),
                            old_version,
                            new_version,
                            report.avg_latency_us
                        );
                    }
                    return Ok((new_version, source));
                }
            }
        }

        Err("All Meta-Cell repair candidates failed validation/shadow/semantic checks".to_string())
    }
}

/// Runs the full 6-round × 3-backend demo using a single shared Intent.
pub fn run_evolving_api_demo(
    backends_dir: &Path,
    runtime_dir: &Path,
    verbose: bool,
) -> Result<DemoSummary, String> {
    let mut session = DemoSession::new(
        backends_dir.to_path_buf(),
        runtime_dir.to_path_buf(),
        false,
    )?;

    if verbose {
        println!("=== neural-api-demo: 1 Intent -> 3 Evolving Backend APIs (6 Rounds) ===");
        println!("Intent Role : {}", NORMALIZER_ROLE);
        println!(
            "Cell ID     : {} (seeded naive v{})",
            session.state.cell_id, session.state.initial_version
        );
        println!(
            "Backends    : {:?} ({} files total)\n",
            BACKENDS,
            BACKENDS.len() * TOTAL_ROUNDS
        );
    }

    while session.step_next_round(verbose, false, |_| {})? {}

    if verbose {
        println!("=== Summary ===");
        println!("  Shared Intent     : {}", NORMALIZER_ROLE);
        println!(
            "  Total API Calls   : {} ({} rounds x {} backends)",
            session.outcomes.len(),
            TOTAL_ROUNDS,
            BACKENDS.len()
        );
        println!(
            "  Cell Evolution    : v{} -> v{}",
            session.state.initial_version, session.state.current_version
        );
        println!(
            "  Panics (-99)      : {} caught safely",
            session.state.panics_caught
        );
        println!("  Meta-Cell Swaps   : {}", session.state.hot_swaps);
        println!("  State persisted   : {}", runtime_dir.display());
        println!("  Tip: run `cargo run --release -- --gui` for the live dashboard.");
    }

    Ok(DemoSummary {
        cell_id: session.state.cell_id,
        initial_version: session.state.initial_version,
        final_version: session.state.current_version,
        total_calls: session.outcomes.len(),
        panics_caught: session.state.panics_caught,
        hot_swaps: session.state.hot_swaps,
        outcomes: session.outcomes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_six_rounds_three_evolving_backends_self_heals_and_completes() {
        let backends_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("backends");
        let runtime_dir = std::env::temp_dir().join(format!(
            "neural_api_demo_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&runtime_dir);

        let summary = run_evolving_api_demo(&backends_dir, &runtime_dir, false)
            .expect("6-round demo should succeed");

        assert_eq!(summary.total_calls, 18);
        assert!(summary.panics_caught >= 1, "expected at least one -99 panic on schema drift");
        assert!(summary.hot_swaps >= 1, "expected at least one Meta-Cell hot-swap");
        assert!(summary.final_version > summary.initial_version);

        for outcome in summary.outcomes.iter().take(6) {
            assert_eq!(outcome.cell_version, summary.initial_version);
            assert!(!outcome.panicked_before_heal);
        }

        let r3_a = &summary.outcomes[6];
        assert_eq!(r3_a.file, "api_a_round_3.json");
        assert!(r3_a.panicked_before_heal);
        assert!(r3_a.healed_to_version.is_some());
        assert_eq!(r3_a.quote.sku, "WIDGET-103");
        assert!((r3_a.quote.price_eur - 19.95).abs() < 1e-6);

        let r4_a = &summary.outcomes[9];
        assert_eq!(r4_a.quote.sku, "WIDGET-104");
        assert!((r4_a.quote.price_eur - 24.50).abs() < 1e-6);

        let r4_b = &summary.outcomes[10];
        assert_eq!(r4_b.quote.sku, "BOLT-210");
        assert!((r4_b.quote.price_eur - 11.40).abs() < 1e-6);
        assert!(r4_b.quote.in_stock);

        let r4_c = &summary.outcomes[11];
        assert_eq!(r4_c.quote.sku, "SENSOR-306");
        assert!((r4_c.quote.price_eur - 39.90).abs() < 1e-6);

        let r6_c = &summary.outcomes[17];
        assert_eq!(r6_c.quote.sku, "SENSOR-308");
        assert!((r6_c.quote.price_eur - 88.40).abs() < 1e-6);
        assert!(!r6_c.quote.in_stock);

        let _ = fs::remove_dir_all(&runtime_dir);
    }
}
