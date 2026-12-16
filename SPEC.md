# neural-invoke — Technical Specification (v0.1)

## 1. Overview
`neural-invoke` is a Rust-based runtime and code synthesis engine that transforms a natural language function description (`intent` + `signature`) into a native, compiled, and dynamically loadable `.so` shared library using a local LLM.

* **Cold Path:** The LLM synthesizes Rust source code, the system compiles it into an optimized `.so` module (`--release`), and persists it in synaptic memory.
* **Hot Path:** Subsequent invocations load the precompiled `.so` library directly into memory and bypass the LLM entirely (microsecond-level execution).
* **Self-Healing:** Compiler or runtime errors are fed back to the LLM in a controlled loop alongside the cell's error history to synthesize a repaired version.

---

## 2. Architecture and Separation of Concerns

The system is divided into four strictly separated layers:

1. **Orchestrator (`src/lib.rs` / `NeuralRuntime`)**
   * Coordinates memory lookups, synthesis, compilation, dynamic loading, and retry loops.
   * Contains no direct HTTP client logic or low-level FFI invocation details.
2. **Synaptic Memory (`src/memory.rs` / `NeuronMemory`)**
   * Manages cell metadata, source code, `.so` binary paths, version history, invocation/failure counters, and synaptic chaining (`prev_cell -> next_cell`).
   * Persists state atomically as a JSON file (`.neural_invoke/memory.json` via temporary file + `rename`).
3. **Synthesis Engine (`src/synthesizer.rs`)**
   * Communicates with a local OpenAI-compatible endpoint (`http://127.0.0.1:8080/v1/chat/completions`, `llama-server`).
   * Strips markdown fencing from model outputs and writes the synthesized logic into `src/cell.rs` alongside a fixed, runtime-generated FFI harness (`src/lib.rs`) and pinned `Cargo.toml` in `.neural_invoke/build/<cell_id>/`.
   * Compiles into a `cdylib` using a shared `CARGO_TARGET_DIR` (`.neural_invoke/target`) and copies the resulting binary to a versioned, immutable path: `.neural_invoke/bin/<cell_id>_v<version>.so`.
4. **Native Runtime (`src/runtime.rs`)**
   * Maintains an in-memory cache (`HashMap<String, LoadedCell>`) of open `libloading::Library` handles, resolved `neural_exec` function pointers, and loaded version numbers to ensure true microsecond-level Hot Path execution.
   * Manages input/output buffers, handles `-3` buffer-growth retries transparently, and swaps cached handles atomically when a newer version is compiled.

---

## 3. Cell Identification (Cell ID)
Each cell receives a deterministic identifier derived from the SHA-256 digest of its `intent` and `signature`:

```text
cell_id = "cell_" + hex(sha256(trim(intent) + "::" + trim(signature)))[0..16]
```

* If `cell_id` exists in memory and its corresponding `.so` artifact exists on disk, execution proceeds directly along the **Hot Path**.
* If the cell does not exist or a forced re-synthesis (`repair`) is triggered, execution enters the **Cold Path**.

---

## 4. Standardized C-ABI Contract & Cell Sandbox Rules

### 4.1 FFI Harness vs. Synthesized Logic
To eliminate undefined behavior in LLM-generated `unsafe` code, the Synthesis Engine generates a fixed `src/lib.rs` FFI harness that exports `neural_exec`, validates pointers, catches panics, and enforces buffer bounds. The LLM synthesizes only safe Rust inside `src/cell.rs` (`#![forbid(unsafe_code)]`) implementing:

```rust
pub fn run(input: serde_json::Value) -> Result<serde_json::Value, String>
```

### 4.2 Exported C-ABI Symbol
To allow any synthesized module to be loaded without runtime type guesswork, every cell exports a single C-compatible symbol via the generated harness:

```rust
#[no_mangle]
pub extern "C" fn neural_exec(
    input_ptr: *const u8,
    input_len: usize,
    out_ptr: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> i32
```

### 4.3 Contract Rules
* **Pointer Safety:** If `out_len` is null, or `input_ptr` is null while `input_len > 0`, or `out_ptr` is null while `out_cap > 0`, the harness returns `-1` immediately without dereferencing.
* **Input:** UTF-8 encoded JSON string (`input_ptr`, `input_len`).
* **Success (`0`):** Writes UTF-8 JSON into `out_ptr`, sets `*out_len` to the written byte length, and returns `0`.
* **Buffer Too Small (`-3`):** Writes nothing to `out_ptr`, sets `*out_len` to the exact required byte length, and returns `-3`. The runtime retries once with a resized buffer up to `MAX_OUTPUT_BYTES` (default: `16 MiB`).
* **Error Handling (`-1`, `-2`, `-99`):**
  * The cell crate must compile with `panic = "unwind"` (default) so `std::panic::catch_unwind` intercepts panics before the FFI boundary.
  * On error, the harness writes up to `min(err.len(), out_cap)` UTF-8 bytes into `out_ptr`, sets `*out_len` to the exact number of bytes written, and returns:
    * `-1`: Invalid input / JSON deserialization failure
    * `-2`: Runtime execution error (returned `Err(String)` from `cell::run`)
    * `-99`: Caught `panic!`
* **Safety:** Synthesized cells must not perform network I/O or filesystem writes unless explicitly required by the `intent`.

### 4.4 Allowed Cell Dependencies (`Cargo.toml`)
Every synthesized cell uses a fixed `Cargo.toml` template with `crate-type = ["cdylib"]` and a pre-approved dependency allowlist (using a shared `Cargo.lock` and `--offline` after initial dependency warmup):
* Rust `std`
* `serde = { version = "1", features = ["derive"] }`
* `serde_json = "1"`

This allowlist is injected into the LLM system prompt so the model never emits unavailable crate imports.

---

## 5. Error Classification and Self-Healing Loop

Errors are classified before deciding whether to invoke the LLM:

1. **Buffer Resize (`-3`):** Never triggers self-healing. The runtime reallocates to `*out_len` (capped at `MAX_OUTPUT_BYTES`) and retries the same `.so` once.
2. **Input Validation Error (`-1`):**
   * On Cold Path (`invocations == 0`): Treated as a possible `signature` mismatch; eligible for self-healing.
   * On Hot Path (`invocations > 0`): Returned directly to the caller as a caller-side input error without re-synthesis.
3. **Compilation Error (`CompileError`) & Caught Panic (`-99`):** Always eligible for self-healing.
4. **Runtime Error (`-2`):** Eligible for self-healing up to `MAX_RETRIES` (unless explicitly disabled by caller policy).

### Repair Procedure
When self-healing is triggered:
1. A structured error record (`phase`: `"compile" | "runtime"`, `code`, `message` truncated to 4 KiB, and `input_sample` truncated to 1 KiB for runtime errors) is appended to `error_history` (capped at the 5 most recent entries).
2. The orchestrator provides the LLM with the original `intent`, `signature`, failing `source_code`, allowed crates, and `error_history`.
3. The repaired code is compiled to a new candidate version (`candidate_version = version + 1`, `.neural_invoke/bin/<cell_id>_v<candidate_version>.so`).
4. **Atomic Promotion:** `memory.json` (written via `.tmp` + atomic `rename`) and the in-memory `Library` cache are updated with the new `version`, `source_code`, and `so_path` **only after** compilation succeeds. Previously working versions remain intact on failed repairs.
5. Maximum retry attempts per invocation: `MAX_RETRIES = 3`.

---

## 6. Synaptic Memory Schema (`memory.json`)

```json
{
  "cells": {
    "cell_a1b2c3d4e5f60708": {
      "id": "cell_a1b2c3d4e5f60708",
      "intent": "Compute the mean and standard deviation of a numeric vector",
      "signature": "{ values: number[] } -> { mean: number, std: number }",
      "source_code": "...",
      "so_path": ".neural_invoke/bin/cell_a1b2c3d4e5f60708_v1.so",
      "version": 1,
      "invocations": 42,
      "failures": 0,
      "error_history": [
        {
          "phase": "runtime",
          "code": -99,
          "message": "index out of bounds: the len is 0 but the index is 0",
          "input_sample": "{\"values\":[]}"
        }
      ],
      "next_cells": {
        "cell_9988776655443322": 12
      }
    }
  }
}
```

---

## 7. v0.1 Scope and Boundaries
* **Included in v0.1:**
  * Synchronous HTTP client targeting local `llama-server` (`--reasoning off`).
  * `cdylib` compilation via local `cargo build --release` using a shared `CARGO_TARGET_DIR`, pinned offline dependencies, and versioned `.so` artifacts in `.neural_invoke/bin/`.
  * CLI demonstration (`src/main.rs`) showcasing `cold path` -> `hot path` -> `self-healing`.
* **Deferred beyond v0.1:**
  * WebAssembly / seccomp sandboxing for untrusted cell code.
  * Predictive pre-loading based on `next_cells` synaptic weights.
  * Web dashboard and live performance telemetry charts.
