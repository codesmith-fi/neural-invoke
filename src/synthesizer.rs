use crate::memory::ErrorEntry;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

pub const DEFAULT_LLM_ENDPOINT: &str = "http://127.0.0.1:8080/v1/chat/completions";
pub const DEFAULT_MODEL: &str = "local-model";
pub const DEFAULT_LLM_TIMEOUT_SECS: u64 = 120;
pub const DEFAULT_LLM_MAX_TOKENS: u32 = 2048;
pub const LLM_TIMEOUT_ENV: &str = "NEURAL_LLM_TIMEOUT_SECS";
pub const LLM_MAX_TOKENS_ENV: &str = "NEURAL_LLM_MAX_TOKENS";
pub const SECONDARY_LLM_ENDPOINT_ENV: &str = "NEURAL_SECONDARY_LLM_ENDPOINT";
pub const SECONDARY_LLM_MODEL_ENV: &str = "NEURAL_SECONDARY_LLM_MODEL";

pub fn llm_timeout_secs() -> u64 {
    std::env::var(LLM_TIMEOUT_ENV)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&secs| secs > 0)
        .unwrap_or(DEFAULT_LLM_TIMEOUT_SECS)
}

pub fn llm_max_tokens() -> u32 {
    std::env::var(LLM_MAX_TOKENS_ENV)
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&n| n >= 128)
        .unwrap_or(DEFAULT_LLM_MAX_TOKENS)
}

/// Identifies which generator in the sequential Cold Path fallback chain produced a candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GeneratorSource {
    PrimaryLlm,
    SecondaryLlm,
    TemplateFallback,
}

impl GeneratorSource {
    pub fn as_str(&self) -> &'static str {
        match self {
            GeneratorSource::PrimaryLlm => "local_llm",
            GeneratorSource::SecondaryLlm => "secondary_llm",
            GeneratorSource::TemplateFallback => "template_fallback",
        }
    }
}

/// Optional secondary LLM configuration loaded from environment variables.
#[derive(Debug, Clone)]
pub struct SecondaryLlmConfig {
    pub endpoint: String,
    pub model: String,
}

impl SecondaryLlmConfig {
    pub fn from_env() -> Option<Self> {
        let endpoint = std::env::var(SECONDARY_LLM_ENDPOINT_ENV).ok()?;
        let endpoint = endpoint.trim().to_string();
        if endpoint.is_empty() {
            return None;
        }
        let model = std::env::var(SECONDARY_LLM_MODEL_ENV)
            .ok()
            .map(|m| m.trim().to_string())
            .filter(|m| !m.is_empty())
            .unwrap_or_else(|| DEFAULT_MODEL.to_string());
        Some(Self { endpoint, model })
    }
}

/// Strict C-ABI cell synthesis system prompt (wrapped by host `neural_exec` harness).
pub const CELL_SYSTEM_PROMPT: &str = "\
You are the neural-invoke Rust code synthesis engine targeting a strict C-ABI harness (`neural_exec`).
Output ONLY valid, compilable Rust source code for `src/cell.rs` with zero prose, markdown commentary, or explanations.

Mandatory contract:
1. Export exactly: `pub fn run(input: serde_json::Value) -> Result<serde_json::Value, String>`
2. Bounds & input safety: ALWAYS check slice/array lengths and use `.get(...)` instead of direct indexing to prevent `index out of bounds` panics; guard division by zero and never call `.unwrap()` on fallible inputs.
3. Strict forbidden list: NEVER use `unsafe`, `*const`, `*mut`, `extern \"C\"`, `libc`, `ffi`, `std::fs`, `std::io`, `std::net`, `std::process`, `std::env`, `std::thread`, `std::alloc`, `Box::leak`, `include_str!`, or `include_bytes!`.
4. Dependencies: ONLY Rust `std`, `serde` (with `derive`), and `serde_json`. No external dependencies.";

/// Strict C-ABI Meta-Cell system prompt for pure `cell_logic` synthesis.
pub const META_CELL_SYSTEM_PROMPT: &str = "\
You are the neural-invoke Meta-Cell Rust synthesizer targeting a strict C-ABI harness (`neural_exec`).
Output ONLY valid, compilable Rust code with zero prose, zero markdown commentary, and no explanations.

Mandatory contract:
1. Export: `pub fn cell_logic(input: &str, prior_failures: usize, current_confidence: f64) -> (String, f64, u8)`
   (`u8` Intent: `0 = Query`, `1 = Synthesis`, `2 = Correction`, `3 = Optimization`). Small private helper fns are allowed.
2. In-scope types: `serde_json::Value` is already imported in scope (do NOT re-import `use serde_json::Value;`). Use `serde_json::from_str::<Value>` for JSON parsing instead of hand-writing a JSON parser.
3. Safety: ALWAYS check slice/input lengths (`is_empty()`, `.get(...)`) to prevent `index out of bounds` panics; handle empty strings, long strings, and NaN/Inf floats safely; NEVER `.unwrap()` or `.expect()`.
4. Forbidden: NEVER use `unsafe`, `*const`, `*mut`, `extern \"C\"`, `libc`, `ffi`, `std::fs`, `std::io`, `std::net`, `std::process`, `std::env`, `std::thread`, `std::alloc`, `Box::leak`, `include_str!`, `include_bytes!`, or other external crates.
5. Keep code very compact (~45-65 lines total), zero comments, minimal helper functions, direct and fast.";

/// Builds the structured user prompt for standard cell synthesis, including
/// `Previous failures to avoid:` only when `failure_feedback` is non-empty.
pub fn build_cell_user_prompt(req: &SynthesisRequest<'_>, failure_feedback: &str) -> String {
    let mut user_prompt = format!(
        "Task:\n  Intent: {}\n  Signature: {}\n  Expected function: pub fn run(input: serde_json::Value) -> Result<serde_json::Value, String>\n",
        req.intent.trim(),
        req.signature.trim()
    );

    if let Some(prev) = req.previous_source {
        user_prompt.push_str("\nPreviously failing `src/cell.rs`:\n```rust\n");
        user_prompt.push_str(prev);
        user_prompt.push_str("\n```\n");
    }

    if !req.error_history.is_empty() {
        user_prompt.push_str("\nRecent error history (newest last):\n");
        for (idx, err) in req.error_history.iter().enumerate() {
            user_prompt.push_str(&format!(
                "{}. phase={:?}, code={}, message={}\n",
                idx + 1,
                err.phase,
                err.code,
                err.message
            ));
            if let Some(sample) = &err.input_sample {
                user_prompt.push_str(&format!("   input_sample={sample}\n"));
            }
        }
    }

    let fb = failure_feedback.trim();
    if !fb.is_empty() {
        user_prompt.push_str("\nPrevious failures to avoid:\n");
        user_prompt.push_str(fb);
        user_prompt.push('\n');
    }

    user_prompt.push_str("\nOutput ONLY the complete compilable Rust source for `src/cell.rs`.\n");
    user_prompt
}

/// Builds the structured user prompt for Meta-Cell `cell_logic` synthesis, including
/// `Previous failures to avoid:` only when `failure_feedback` is non-empty.
#[allow(clippy::too_many_arguments)]
pub fn build_meta_user_prompt(
    cell_id: &str,
    role: &str,
    current_version: u32,
    intent_description: &str,
    signature: &str,
    panic_count: usize,
    failure_count: usize,
    avg_c_abi_us: f64,
    latency_budget_us: f64,
    failure_feedback: &str,
) -> String {
    let mut prompt = format!(
        "Task:\n  Intent: {intent_description}\n  Signature: {signature}\n  Expected function: pub fn cell_logic(input: &str, prior_failures: usize, current_confidence: f64) -> (String, f64, u8)\n\nCell context:\n  cell_id: {cell_id}\n  role: {role}\n  current_version: v{current_version}\n  panics: {panic_count}, failures: {failure_count}, avg_c_abi_us: {avg_c_abi_us:.2}, budget_us: {latency_budget_us:.2}\n"
    );

    let fb = failure_feedback.trim();
    if !fb.is_empty() {
        prompt.push_str("\nPrevious failures to avoid:\n");
        prompt.push_str(fb);
        prompt.push('\n');
    }

    prompt.push_str("\nOutput ONLY the compilable Rust code for `pub fn cell_logic`.\n");
    prompt
}

const FFI_HARNESS_RS: &str = r#"#[forbid(unsafe_code)]
mod cell;

use std::cell::{Cell, RefCell};
use std::panic::{self, catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;
use std::sync::OnceLock;

thread_local! {
    static IN_CELL_EXEC: Cell<bool> = const { Cell::new(false) };
    static LAST_PANIC: RefCell<Option<String>> = const { RefCell::new(None) };
}

static PANIC_HOOK_INIT: OnceLock<()> = OnceLock::new();

fn install_panic_hook() {
    PANIC_HOOK_INIT.get_or_init(|| {
        let prev_hook = panic::take_hook();
        panic::set_hook(Box::new(move |info| {
            if IN_CELL_EXEC.with(|active| active.get()) {
                let msg = if let Some(s) = info.payload().downcast_ref::<&str>() {
                    (*s).to_string()
                } else if let Some(s) = info.payload().downcast_ref::<String>() {
                    s.clone()
                } else {
                    "unknown panic".to_string()
                };
                let formatted = match info.location() {
                    Some(loc) => {
                        format!("{msg} at {}:{}:{}", loc.file(), loc.line(), loc.column())
                    }
                    None => msg,
                };
                LAST_PANIC.with(|slot| {
                    *slot.borrow_mut() = Some(formatted);
                });
            } else {
                prev_hook(info);
            }
        }));
    });
}

struct PanicCaptureGuard;

impl PanicCaptureGuard {
    fn enter() -> Self {
        install_panic_hook();
        LAST_PANIC.with(|slot| {
            *slot.borrow_mut() = None;
        });
        IN_CELL_EXEC.with(|active| active.set(true));
        Self
    }
}

impl Drop for PanicCaptureGuard {
    fn drop(&mut self) {
        IN_CELL_EXEC.with(|active| active.set(false));
    }
}

unsafe fn write_error(out_ptr: *mut u8, out_cap: usize, out_len: *mut usize, msg: &str) {
    let bytes = msg.as_bytes();
    let mut n = bytes.len().min(out_cap);
    while n > 0 && !msg.is_char_boundary(n) {
        n -= 1;
    }
    if n > 0 && !out_ptr.is_null() {
        ptr::copy_nonoverlapping(bytes.as_ptr(), out_ptr, n);
    }
    *out_len = n;
}

#[no_mangle]
pub extern "C" fn neural_exec(
    input_ptr: *const u8,
    input_len: usize,
    out_ptr: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    if out_len.is_null()
        || (input_ptr.is_null() && input_len > 0)
        || (out_ptr.is_null() && out_cap > 0)
    {
        return -1;
    }

    let _panic_guard = PanicCaptureGuard::enter();

    let result = catch_unwind(AssertUnwindSafe(|| {
        let input_bytes = if input_len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(input_ptr, input_len) }
        };

        let input_str = match std::str::from_utf8(input_bytes) {
            Ok(s) => s,
            Err(e) => {
                unsafe {
                    write_error(out_ptr, out_cap, out_len, &format!("Invalid UTF-8 input: {e}"));
                }
                return -1;
            }
        };

        let input_val: serde_json::Value = match serde_json::from_str(input_str) {
            Ok(v) => v,
            Err(e) => {
                unsafe {
                    write_error(out_ptr, out_cap, out_len, &format!("Invalid JSON input: {e}"));
                }
                return -1;
            }
        };

        let output_val = match cell::run(input_val) {
            Ok(v) => v,
            Err(e) => {
                unsafe { write_error(out_ptr, out_cap, out_len, &e) };
                return -2;
            }
        };

        let output_bytes = match serde_json::to_vec(&output_val) {
            Ok(b) => b,
            Err(e) => {
                unsafe {
                    write_error(
                        out_ptr,
                        out_cap,
                        out_len,
                        &format!("Failed to serialize output JSON: {e}"),
                    );
                }
                return -2;
            }
        };

        if output_bytes.len() > out_cap {
            unsafe {
                *out_len = output_bytes.len();
            }
            return -3;
        }

        if !output_bytes.is_empty() {
            unsafe {
                ptr::copy_nonoverlapping(output_bytes.as_ptr(), out_ptr, output_bytes.len());
            }
        }
        unsafe {
            *out_len = output_bytes.len();
        }
        0
    }));

    match result {
        Ok(code) => code,
        Err(payload) => {
            let captured = LAST_PANIC.with(|slot| slot.borrow_mut().take());
            let msg = captured.unwrap_or_else(|| {
                if let Some(s) = payload.downcast_ref::<&str>() {
                    (*s).to_string()
                } else if let Some(s) = payload.downcast_ref::<String>() {
                    s.clone()
                } else {
                    "unknown panic".to_string()
                }
            });
            unsafe {
                write_error(out_ptr, out_cap, out_len, &format!("panic: {msg}"));
            }
            -99
        }
    }
}
"#;

#[derive(Debug, Clone)]
pub struct SynthesisRequest<'a> {
    pub intent: &'a str,
    pub signature: &'a str,
    pub previous_source: Option<&'a str>,
    pub error_history: &'a [ErrorEntry],
}

#[derive(Debug)]
pub struct CompileFailure {
    pub exit_code: i32,
    pub stderr: String,
}

#[derive(Debug, Clone)]
pub struct Synthesizer {
    endpoint: String,
    model: String,
    base_dir: PathBuf,
}

#[derive(Serialize)]
pub struct ChatTemplateKwargs {
    pub enable_thinking: bool,
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: Vec<ChatMessage<'a>>,
    temperature: f32,
    max_tokens: u32,
    chat_template_kwargs: ChatTemplateKwargs,
}

#[derive(Serialize)]
struct ChatMessage<'a> {
    role: &'a str,
    content: String,
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatChoiceMessage,
}

#[derive(Deserialize)]
struct ChatChoiceMessage {
    content: String,
}

impl Synthesizer {
    pub fn new(base_dir: impl Into<PathBuf>) -> Self {
        Self {
            endpoint: DEFAULT_LLM_ENDPOINT.to_string(),
            model: DEFAULT_MODEL.to_string(),
            base_dir: base_dir.into(),
        }
    }

    pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.endpoint = endpoint.into();
        self
    }

    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    pub fn set_endpoint(&mut self, endpoint: impl Into<String>) {
        self.endpoint = endpoint.into();
    }

    pub fn set_model(&mut self, model: impl Into<String>) {
        self.model = model.into();
    }

    /// Requests safe Rust cell source (`src/cell.rs`) from the local OpenAI-compatible LLM.
    pub fn synthesize_source(&self, req: &SynthesisRequest<'_>) -> Result<String, String> {
        let user_prompt = build_cell_user_prompt(req, "");

        let payload = ChatRequest {
            model: &self.model,
            messages: vec![
                ChatMessage {
                    role: "system",
                    content: CELL_SYSTEM_PROMPT.to_string(),
                },
                ChatMessage {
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
        let response = agent
            .post(&self.endpoint)
            .send_json(&payload)
            .map_err(|e| format!("LLM request to {} failed: {e}", self.endpoint))?;

        let parsed: ChatResponse = response
            .into_json()
            .map_err(|e| format!("Failed to parse LLM response JSON: {e}"))?;

        let raw_content = parsed
            .choices
            .into_iter()
            .next()
            .map(|c| c.message.content)
            .ok_or_else(|| "LLM returned no choices".to_string())?;

        let cleaned = strip_markdown_fences(&raw_content);
        if cleaned.is_empty() {
            return Err("LLM returned empty source code".to_string());
        }
        Ok(cleaned)
    }

    /// Writes `Cargo.toml`, fixed `src/lib.rs`, and synthesized `src/cell.rs`, compiles as `cdylib`
    /// using the shared `CARGO_TARGET_DIR`, and copies the output to `.neural_invoke/bin/<cell_id>_v<version>.so`.
    pub fn compile_cell(
        &self,
        cell_id: &str,
        version: u32,
        cell_source: &str,
    ) -> Result<PathBuf, CompileFailure> {
        let abs_base = self.absolute_base_dir().map_err(|msg| CompileFailure {
            exit_code: -1,
            stderr: msg,
        })?;

        let build_dir = abs_base.join("build").join(cell_id);
        let src_dir = build_dir.join("src");
        let target_dir = abs_base.join("target");
        let bin_dir = abs_base.join("bin");

        fs::create_dir_all(&src_dir).map_err(|e| CompileFailure {
            exit_code: -1,
            stderr: format!("Failed to create build src dir {}: {e}", src_dir.display()),
        })?;
        fs::create_dir_all(&bin_dir).map_err(|e| CompileFailure {
            exit_code: -1,
            stderr: format!("Failed to create bin dir {}: {e}", bin_dir.display()),
        })?;

        let cargo_toml = format!(
            r#"[package]
name = "{cell_id}"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib"]

[profile.release]
panic = "unwind"

[dependencies]
serde = {{ version = "1", features = ["derive"] }}
serde_json = "1"
"#
        );

        fs::write(build_dir.join("Cargo.toml"), cargo_toml).map_err(|e| CompileFailure {
            exit_code: -1,
            stderr: format!("Failed to write cell Cargo.toml: {e}"),
        })?;
        fs::write(src_dir.join("lib.rs"), FFI_HARNESS_RS).map_err(|e| CompileFailure {
            exit_code: -1,
            stderr: format!("Failed to write FFI harness src/lib.rs: {e}"),
        })?;
        fs::write(src_dir.join("cell.rs"), cell_source).map_err(|e| CompileFailure {
            exit_code: -1,
            stderr: format!("Failed to write cell src/cell.rs: {e}"),
        })?;

        let shared_lock = abs_base.join("Cargo.lock");
        let cell_lock = build_dir.join("Cargo.lock");
        let use_offline = shared_lock.exists();
        if use_offline {
            let _ = fs::copy(&shared_lock, &cell_lock);
        }

        let mut cmd = Command::new("cargo");
        cmd.arg("build")
            .arg("--release")
            .current_dir(&build_dir)
            .env("CARGO_TARGET_DIR", &target_dir);
        if use_offline {
            cmd.arg("--offline");
        }

        let output = cmd.output().map_err(|e| CompileFailure {
            exit_code: -1,
            stderr: format!("Failed to invoke cargo build: {e}"),
        })?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).to_string();
            return Err(CompileFailure {
                exit_code: output.status.code().unwrap_or(1),
                stderr,
            });
        }

        // Persist Cargo.lock after initial warmup so subsequent cell builds can run --offline.
        if !shared_lock.exists() && cell_lock.exists() {
            let _ = fs::copy(&cell_lock, &shared_lock);
        }

        let built_so = target_dir
            .join("release")
            .join(format!("lib{cell_id}.so"));
        if !built_so.exists() {
            return Err(CompileFailure {
                exit_code: -1,
                stderr: format!("Expected compiled library not found at {}", built_so.display()),
            });
        }

        let dest_rel = self
            .base_dir
            .join("bin")
            .join(format!("{cell_id}_v{version}.so"));
        let dest_abs = bin_dir.join(format!("{cell_id}_v{version}.so"));
        let tmp_abs = bin_dir.join(format!("{cell_id}_v{version}.so.tmp"));

        fs::copy(&built_so, &tmp_abs).map_err(|e| CompileFailure {
            exit_code: -1,
            stderr: format!("Failed to copy compiled .so to temp path: {e}"),
        })?;
        fs::rename(&tmp_abs, &dest_abs).map_err(|e| CompileFailure {
            exit_code: -1,
            stderr: format!("Failed to move compiled .so to {}: {e}", dest_abs.display()),
        })?;

        Ok(dest_rel)
    }

    fn absolute_base_dir(&self) -> Result<PathBuf, String> {
        if self.base_dir.is_absolute() {
            Ok(self.base_dir.clone())
        } else {
            let cwd = std::env::current_dir()
                .map_err(|e| format!("Failed to resolve current working directory: {e}"))?;
            Ok(cwd.join(&self.base_dir))
        }
    }

    pub fn base_dir(&self) -> &Path {
        &self.base_dir
    }
}

/// Strips surrounding markdown code fences (e.g. ```rust ... ```) from LLM output.
pub fn strip_markdown_fences(raw: &str) -> String {
    // Strip optional <think>...</think> reasoning blocks emitted by local reasoning models.
    let without_think = if let Some(end_think) = raw.rfind("</think>") {
        &raw[end_think + "</think>".len()..]
    } else {
        raw
    };
    let trimmed = without_think.trim();
    if let Some(start_idx) = trimmed.find("```") {
        let after_fence = &trimmed[start_idx + 3..];
        let code_start = match after_fence.find('\n') {
            Some(nl) => nl + 1,
            None => 0,
        };
        let rest = &after_fence[code_start..];
        if let Some(end_idx) = rest.rfind("```") {
            return rest[..end_idx].trim().to_string();
        }
        return rest.trim().to_string();
    }
    trimmed.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_prompt_templates_and_conditional_failure_feedback() {
        // System prompts enforce C-ABI contract, bounds checks, and forbidden list.
        for sys in [CELL_SYSTEM_PROMPT, META_CELL_SYSTEM_PROMPT] {
            assert!(sys.contains("neural_exec"));
            assert!(sys.contains("index out of bounds"));
            assert!(sys.contains("std::io"));
            assert!(sys.contains("Box::leak"));
            assert!(sys.contains("std::alloc"));
            assert!(sys.contains("unsafe"));
            assert!(sys.contains("ONLY valid, compilable Rust"));
        }
        assert!(CELL_SYSTEM_PROMPT.contains("pub fn run(input: serde_json::Value)"));
        assert!(META_CELL_SYSTEM_PROMPT.contains("pub fn cell_logic(input: &str"));

        // User prompt omits `Previous failures to avoid:` when feedback is empty.
        let prompt_clean = build_meta_user_prompt(
            "cell_123",
            "optimizer",
            2,
            "Optimize payload safely",
            "Signal -> Signal",
            0,
            0,
            12.5,
            500.0,
            "",
        );
        assert!(prompt_clean.contains("Optimize payload safely"));
        assert!(prompt_clean.contains("pub fn cell_logic"));
        assert!(!prompt_clean.contains("Previous failures to avoid:"));

        // User prompt includes `Previous failures to avoid:` when feedback is provided.
        let prompt_with_fb = build_meta_user_prompt(
            "cell_123",
            "optimizer",
            2,
            "Optimize payload safely",
            "Signal -> Signal",
            1,
            2,
            12.5,
            500.0,
            "- optimizer:panic(-99): index out of bounds",
        );
        assert!(prompt_with_fb.contains("Previous failures to avoid:"));
        assert!(prompt_with_fb.contains("index out of bounds"));
    }
}
