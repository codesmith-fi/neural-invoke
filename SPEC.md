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
