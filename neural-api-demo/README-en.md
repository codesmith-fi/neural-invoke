**English** | [Suomi](README-fi.md)

# neural-api-demo — Self-Learning / Self-Healing API Integration

A standalone demo crate inside a dedicated subdirectory (`neural-api-demo/`) of the [`neural-invoke`](../README.md) repository. It demonstrates **Self-Learning / Self-Healing API Integration** — the **"1 Intent → Multiple Evolving Backend APIs"** architecture — without mixing demo code or test fixtures into `neural-invoke/src/`.

---

## Why Does This Demo Exist?

In traditional integration code, a single unexpected format change from an external API (e.g. a numeric price becoming `"19.95 EUR"`, a renamed field, a missing optional field, or a switched delimiter) crashes the service or requires a manual code fix and redeployment.

This demo shows in practice how the `neural-invoke` runtime solves this with **one shared Intent** (`product_quote_normalizer`):

1. **Hot Path (microseconds):** While backends return expected payloads, a precompiled native `.so` cell normalizes them directly in memory with zero LLM calls.
2. **Controlled Panic Capture (`-99`):** When a backend drifts and the naive `v1` cell panics, the C-ABI harness (`neural_exec`) catches the panic silently (`-99`) without crashing the host process and records an episodic trace (`traces.jsonl`).
3. **Background Self-Healing (Meta-Cell):** The runtime triggers the Cold Path synthesis chain (`local_llm` → optional `secondary_llm` → deterministic `template_fallback`), statically validates the generated Rust code, compiles a new `.so` version, runs `shadow_test` and semantic verification, and hot-swaps the cell live (`hot_swap v1 → v2`).
4. **Seamless Continuation:** The failed call is automatically retried on the healed cell, and all remaining rounds continue on the fast Hot Path under the exact same Intent.

---

## Scenario: 3 Backends × 6 Rounds (18 Local Files)

Local JSON files in `backends/` (`api_{a,b,c}_round_{1..6}.json`) simulate three product/pricing APIs whose response formats drift across rounds:

| Round | `api_a` | `api_b` | `api_c` | What Happens |
| :---: | :--- | :--- | :--- | :--- |
| **1** | Clean v1 JSON | Clean v1 JSON | Clean v1 JSON | All 3 run on `HOT v1` (~10–30 µs) |
| **2** | Clean v1 JSON | Clean v1 JSON | Clean v1 JSON | All 3 run on `HOT v1` |
| **3** | `"price": "19.95 EUR"` *(unit string)* | Clean v1 JSON | `product_id`, `unit_price`, `available` *(renamed fields)* | **`api_a` triggers `-99` panic → Meta-Cell heals `v1 → v2` → retry + B & C succeed** |
| **4** | `"price": "24,50 EUR"`, missing `currency` | `cost`, missing `in_stock` | `{"raw": "sku=...;price=...;..."}` *(`;` delimiter)* | All 3 run on `HOT v2` |
| **5** | `item_code`, `"14,90€"` | `amount`: `"9.80 EUR"`, missing fields | `{"raw": "product_id=...|stock=yes"}` *(`\|` delimiter)* | All 3 run on `HOT v2` |
| **6** | Clean v1 JSON *(backwards compatibility)* | `product_code`, `price_eur`: `"15.60 EUR"` | `{"raw": "sku=...|price=88,40 EUR|in_stock=false"}` | All 3 run on `HOT v2` |

All 18 inputs are normalized through the single shared Intent into one canonical JSON format:
```json
{
  "sku": "WIDGET-103",
  "price_eur": 19.95,
  "currency": "EUR",
  "in_stock": true
}
```

---

## Usage

Run all commands from the `neural-api-demo` directory:

```bash
cd neural-api-demo
```

### 1. Live GUI Dashboard (Recommended for Presentations)

```bash
cargo run --release -- --gui
```

Open **`http://127.0.0.1:8090`** in your browser (override the port with `--port 8095`).

The dashboard displays live:
- **Controls:** `▶ Aja kaikki` (Run All), `⏭ Seuraava kierros` (Next Round), `↺ Resetoi` (Reset), round counter (`0 / 6`), active cell version (`v1` / `v1 → v2`), and `MetaGuard` status.
- **Self-Heal Pipeline:** animates each step when a panic occurs: `PANIC (-99)` → `traces.jsonl` → `local_llm / fallback` → `validate` → `shadow_test` → `hot_swap (v1 → v2)`.
- **3 Side-by-Side API Cards (`api_a`, `api_b`, `api_c`):** raw file input, normalized JSON output, C-ABI execution latency (`µs`), and color-coded status (**🟢 Hot Path**, **🔴 Panic -99**, **🟡 Healing / Healed**).
- **Compact Event Log:** chronological events with explicit generator source badges (`local_llm`, `secondary_llm`, or `template_fallback`).

> **Live Execution Order:** When Round 3 `api_a` introduces the drifted payload (`"19.95 EUR"`), the raw payload is shown on the card immediately **before healing** alongside the red **🔴 Panic -99** state. Once the self-heal pipeline completes `hot_swap (v1 → v2)`, the exact same payload is automatically retried (**🟡 Healed → v2**), and the remaining backends (`api_b`, `api_c`) run directly on the healed `v2` cell.

### 2. Command-Line Interface (CLI)

```bash
# Run the full 6-round demo from a clean state
cargo run --release -- --reset

# Inspect persisted cells, traces, and MetaGuard state in the terminal
cargo run --release -- --inspect

# Export a self-contained offline HTML report (.neural_api_demo/report.html)
cargo run --release -- --export-html
```

### 3. Local LLM vs. Offline Fallback

- If a local OpenAI-compatible LLM server (e.g. `llama-server`) is running at `http://127.0.0.1:8080/v1/chat/completions`, Meta-Cell first synthesizes the repaired Rust cell using it (`local_llm`).
- An optional secondary endpoint can be configured via `NEURAL_SECONDARY_LLM_ENDPOINT` and `NEURAL_SECONDARY_LLM_MODEL`.
- Timeout and token limits default to `120s` and `3072` tokens (overridable via `NEURAL_LLM_TIMEOUT_SECS` and `NEURAL_LLM_MAX_TOKENS`).
- If no LLM server is running, the demo works completely offline via the deterministic `template_fallback` candidate.

### 4. Automated Integration Test

```bash
cargo test
```

Runs all 18 files end-to-end, verifying that Rounds 1–2 succeed on `v1`, Round 3 `api_a` triggers a `-99` panic and hot-swap, and all remaining rounds normalize cleanly.

---

> **Core Takeaway:**
> - **Hot Path** runs as native compiled Rust (`.so`) in microseconds with zero LLM calls.
> - **Cold Path** (local LLM) wakes up only when schema drift triggers `PANIC (-99)`, validates the new cell with `shadow_test`, and hot-swaps it live (`v1 → v2 → v3`).
