# neural-invoke

`neural-invoke` is a Rust runtime and LLM-driven code synthesis engine that compiles natural-language function descriptions (`intent` + `signature`) into native, dynamically loadable `.so` shared libraries (`cdylib`) with microsecond-level Hot Path execution, persistent episodic memory, dynamic Intent-routed inline DAGs, and automated Meta-Cell self-healing.

## Architecture Overview

`neural-invoke` separates **Hot Path** execution from **Cold Path** synthesis and **Read-Only Observability**:

* **Hot Path (microseconds, single-threaded, zero async runtime):**
  * Precompiled `.so` cells are cached in memory via `NativeRuntime` (`HashMap<String, LoadedCell>`), bypassing the LLM and `dlopen` completely.
  * Standardized C-ABI entry point (`neural_exec`) with pointer validation, `catch_unwind` + `OnceLock` thread-local panic capture (`-99`, zero stderr noise), and transparent `-3` output buffer resizing up to 16 MiB.
  * Synthesized cell logic runs inside a `#![forbid(unsafe_code)]` module wrapped by a fixed, runtime-generated FFI harness.
  * Single-threaded inline `SignalBus` routes `Signal { intent, payload, confidence, origin, history, memory_context }` across cells via a dynamic Intent DAG (`optimizer -> critique -> synthesize | remediate`) with severity-dependent exponential confidence decay (`0.95` for `-99` panics, `0.80` for minor corrections, `0.85` for clean runs).
  * Metadata (`memory.json`), episodic traces (`traces.jsonl`), and safety guard state (`meta_guard.json`) use `dirty`-flag tracking with atomic `.tmp -> fs::rename` persistence on `flush()` / `Drop` — zero disk `fsync` on the Hot Path.

* **Cold Path (LLM synthesis, static safety gate, shadow testing, hot-swap & rollback):**
  * Sequential generator fallback chain: `PrimaryLlm` (`local_llm`) → optional `SecondaryLlm` (`secondary_llm`) → deterministic `TemplateFallback` (`template_fallback`).
  * Static code validator (`validate_llm_output`) rejects `unsafe`, raw pointers, FFI, `std::fs`, `std::io`, `std::net`, `std::process`, `std::env`, `std::thread`, `std::alloc`, `Box::leak`, `include_str!`, and `include_bytes!`.
  * Isolated `shadow_test` preloads candidate `v+1` once, replays historical regressions + golden path + edge cases (`""`, 2 KiB string), enforces `panic_count == 0` and latency budget, and supports semantic verification gates.
  * `MetaGuard` enforces per-cell cooldowns, `Quarantine` after 3 consecutive failures, and a 5-run post-swap probation window with automatic rollback to the archived `v` version on ≥ 2 production panics.

* **Read-Only Observability:**
  * Terminal status inspector (`--inspect` / `--status`) and self-contained offline HTML dashboard (`--export-html`) with KPI cards, generator source breakdown, inline SVG DAG routing diagram, MetaGuard table, and a zero-dependency JS Event Log filter with collapsible `<details>` for long error traces.

---

## Requirements

* **OS:** Linux (uses `.so` dynamic libraries via `libloading`).
* **Toolchain:** Rust & Cargo (edition 2021, tested with `rustc 1.100+`).
* **Local LLM (optional, for live Cold Path synthesis & self-healing):**
  * Any OpenAI-compatible `/v1/chat/completions` endpoint (tested with `llama-server` running local models such as Qwen4 on `http://127.0.0.1:8080/v1/chat/completions`).
  * If no local LLM server is running, the sequential fallback chain and unit tests still run end-to-end using the deterministic safe `TemplateFallback`.

### Optional Environment Variables

| Variable | Description |
| :--- | :--- |
| `NEURAL_SECONDARY_LLM_ENDPOINT` | Optional secondary OpenAI-compatible `/v1/chat/completions` endpoint tried if the primary LLM fails. |
| `NEURAL_SECONDARY_LLM_MODEL` | Optional model name for the secondary LLM endpoint (defaults to `local-model`). |

---

## Usage & Implemented Use Cases

### 1. Build & Run Tests

```bash
cargo check
cargo test
```

All 28 unit and integration tests cover C-ABI buffer resizing (`-3`), silent panic capture (`-99`), Hot Path caching, 3-cell inline SignalBus pipelines, cross-restart episodic persistence, dynamic Intent DAG branching, severity-dependent confidence decay, MetaGuard cooldown/quarantine, probation auto-rollback, static validation, sequential fallback chains, `log_field_parser` semantic verification, read-only CLI inspection, and XSS-safe HTML report generation.

### 2. Default Demo: Dynamic Intent DAG + Confidence Decay + Meta-Cell

```bash
cargo run --release
```

Demonstrates:
1. Clean `Optimization` run through `optimizer -> critique -> synthesize`.
2. Safe `-99` panic capture and negative trace recording in `SignalBus`.
3. Dynamic branch switch to `Correction` → `remediate` fallback cell based on `memory_context`.
4. Automatic recovery back to `Optimization -> synthesize` via severity-dependent confidence decay (`0.95^age`).
5. 100-iteration warm single-threaded DAG benchmark (~16–18 µs for 3× C-ABI calls, ~35–38 µs total inline).
6. Meta-Cell Cold Path: worst-cell analysis, synthetic rollback test of a panicking candidate, and live `v -> v+1` hot-swap via the sequential fallback chain.

### 3. Real-World Cell Demo: `log_field_parser`

```bash
cargo run --release -- --demo-parser
```

Demonstrates end-to-end self-repair of a practical Rust cell that parses `key=<name>|<k1=v1;k2=v2;...>` log lines:
1. Seeds a realistic buggy `v1` that works on valid lines but panics (`-99`) on malformed/missing `=` inputs.
2. Runs the Meta-Cell repair pipeline (`local_llm` → optional `secondary_llm` → `template_fallback`).
3. Enforces both `shadow_test` and a 7-case semantic verification gate (valid extractions including `action=a=b`, plus empty line, missing `=`, empty value `source=`, and unknown key) so cheating candidates that always return `""` are rejected.
4. Hot-swaps `v+1`, verifies all 7 cases live, and flushes state to `.neural_invoke/`.

### 4. Read-Only Terminal Inspection

```bash
cargo run --release -- --inspect
# Optional flags:
cargo run --release -- --status --limit 20 --dir .neural_invoke
```

Displays (without writing to disk):
* Cells table with versions, compact archived rollback ranges (`v1..v29 (29)`), `MetaGuard` status (`Active` / `Quarantine`), failure counts, cooldowns, and active probation windows.
* Episodic trace summary (`total_traces`, `panics (-99)`, `meta_hot_swap`, `meta_rollback`, `meta_rollback_synthetic`, `probation_auto_rollback`, real `shadow_pass_rate`, and `generator_sources` breakdown).
* Text-based inline DAG routing view (`synthesize` vs. `remediate` hit counts and percentages).
* Recent events table.

### 5. Offline Static HTML Dashboard

```bash
cargo run --release -- --export-html
# Or specify a custom output path:
cargo run --release -- --export-html /tmp/neural_report.html
```

Generates a single self-contained dark-theme HTML file (default `.neural_invoke/report.html`) with KPI cards, generator source bar, inline SVG DAG diagram, MetaGuard table, interactive event filter buttons (`All`, `Hot-Swap`, `Rollback`, `Synthetic`, `Panic`, `Probation`), and collapsible `<details>` for long error traces. Open directly in any browser with no network connection required.

### 6. Standalone Multi-Backend Demo (`neural-api-demo/` — Self-Learning API Integration)

A separate standalone crate in [`neural-api-demo/`](neural-api-demo/README.md) demonstrates **self-learning API integration** (*itseoppiva rajapintaintegraatio* — **"1 Intent → 3 Evolving Backend APIs"**) across 6 rounds (18 local JSON files with progressive schema drift) plus a zero-dependency live browser dashboard:

```bash
cd neural-api-demo
cargo run --release -- --gui        # Live dashboard at http://127.0.0.1:8090
cargo run --release -- --reset      # Terminal run (6 rounds x 3 backends)
```

### 7. Interactive Game-Like Demo (`gravity-drift-demo/` — Unexpected Gravity Drift)

A native demo in [`gravity-drift-demo/`](gravity-drift-demo/README.md) pairs a 3D-compatible Rust physics + `neural-invoke` core (`libgravity_drift_core.so`) with a C++20 / SDL3 GPU View powered by [`thengine`](https://github.com/codesmith-fi/thengine) (`WarpGrid`, `VectorBatch`, `PostProcessBloom`, `GameStateManager`).

Build the entire project (Rust runtime, `neural-api-demo`, and `gravity-drift-demo` — fetching `thengine` automatically via `FetchContent`), run all tests, and launch the demo:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
cd build/gravity-drift-demo/view-thengine && ./gravity-drift-demo
```

*(System `SDL3` + `SDL3_image` are auto-detected if installed; pass `-DTHENGINE_DIR=/path/to/thengine` to use a local `thengine` checkout instead of `FetchContent`.)*

---

## Project Structure

```text
.
├── Cargo.toml           # Dependencies: libloading, serde, serde_json, sha2, ureq
├── CMakeLists.txt       # Umbrella CMake build (Rust core + demos + FetchContent thengine)
├── SPEC.md              # Technical specification
├── neural-api-demo/     # Standalone 1-Intent -> 3 evolving backends demo + live GUI
├── gravity-drift-demo/  # Interactive "Unexpected Gravity Drift" demo (Rust C-ABI core + thengine C++20 View)
└── src/
    ├── lib.rs           # NeuralRuntime orchestrator & error classification
    ├── runtime.rs       # NativeRuntime, in-memory Library cache & -3 buffer protocol
    ├── memory.rs        # NeuronMemory atomic persistence (.neural_invoke/memory.json)
    ├── signal.rs        # Sacred Signal, Intent, and Trace protocol types
    ├── bus.rs           # Synchronous inline SignalBus, dynamic Intent DAG & severity decay
    ├── synthesizer.rs   # Local LLM client, C-ABI harness, prompt templates & GeneratorSource
    ├── meta.rs          # Meta-Cell Cold Path, static validator, shadow_test, MetaGuard & fallback chain
    ├── parser_demo.rs   # Real-world log_field_parser cell & semantic verification demo
    ├── observe.rs       # Strictly read-only snapshot loader & terminal status renderer
    ├── report.rs        # Self-contained static HTML dashboard generator (XSS-safe)
    └── main.rs          # CLI entry point (--demo-parser, --inspect/--status, --export-html)
```
