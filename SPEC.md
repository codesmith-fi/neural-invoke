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
   * Persists state as a JSON file (`.neural_invoke/memory.json`).
3. **Synthesis Engine (`src/synthesizer.rs`)**
   * Communicates with a local OpenAI-compatible endpoint (`http://127.0.0.1:8080/v1/chat/completions`, `llama-server`).
   * Strips markdown fencing from model outputs and compiles the code in an isolated workspace (`.neural_invoke/build/<cell_id>/`) into a `cdylib` target.
4. **Native Runtime (`src/runtime.rs`)**
   * Dynamically loads `.so` libraries via `libloading`.
   * Invokes the standardized C-ABI entry point, manages input/output/error buffers, and prevents panics from unwinding across the FFI boundary.

---

## 3. Cell Identification (Cell ID)
Each cell receives a deterministic identifier derived from the SHA-256 digest of its `intent` and `signature`:

```text
cell_id = "cell_" + hex(sha256(trim(intent) + "::" + trim(signature)))[0..16]
```

* If `cell_id` exists in memory and its corresponding `.so` artifact exists on disk, execution proceeds directly along the **Hot Path**.
* If the cell does not exist or a forced re-synthesis (`repair`) is triggered, execution enters the **Cold Path**.

---

## 4. Standardized C-ABI Contract (`.so` Interface)

To allow any synthesized module to be loaded without runtime type guesswork, every cell must export a single C-compatible symbol:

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

### Contract Rules:
* **Input:** UTF-8 encoded JSON string (`input_ptr`, `input_len`).
* **Output:** On success, the function writes a UTF-8 JSON response into `out_ptr`, sets `*out_len` to the byte length written, and returns `0`.
* **Error Handling:**
  * A cell must never unwind a `panic!` across the FFI boundary (must wrap execution in `std::panic::catch_unwind` or return explicit `Result` errors).
  * On failure, the function writes an error message into `out_ptr` and returns a negative status code:
    * `-1`: Invalid input / JSON deserialization failure
    * `-2`: Runtime execution error (e.g., division by zero, overflow, missing field)
    * `-3`: Output buffer too small (`out_cap` exceeded)
    * `-99`: Caught `panic!`
* **Safety:** Synthesized cells must not perform network I/O or filesystem writes unless explicitly required by the `intent`.

---

## 5. Error Memory and Self-Healing Loop

If compilation or runtime execution fails:
1. The error message (compiler `stderr` or FFI status code + message) is appended to the cell's `error_history` (capped at the 5 most recent errors).
2. The orchestrator requests a repaired implementation from the synthesis engine by providing the LLM with:
   * The original `intent` and `signature`
   * The previously failing source code
   * The `error_history` log
3. The updated code is compiled as a new version (`version += 1`).
4. Maximum retry attempts per invocation: `MAX_RETRIES = 3`.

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
      "so_path": ".neural_invoke/build/cell_a1b2c3d4e5f60708/target/release/libcell.so",
      "version": 1,
      "invocations": 42,
      "failures": 0,
      "error_history": [],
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
  * `cdylib` compilation via local `cargo build --release` using a shared `CARGO_TARGET_DIR` to cache dependencies across cells.
  * CLI demonstration (`src/main.rs`) showcasing `cold path` -> `hot path` -> `self-healing`.
* **Deferred beyond v0.1:**
  * WebAssembly / seccomp sandboxing for untrusted cell code.
  * Predictive pre-loading based on `next_cells` synaptic weights.
  * Web dashboard and live performance telemetry charts.
