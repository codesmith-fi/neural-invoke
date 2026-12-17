use crate::memory::CellRecord;
use crate::meta::{CellGuardState, CellGuardStatus, META_GUARD_FILENAME};
use crate::signal::Trace;
use crate::bus::TRACES_FILENAME;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

pub const DEFAULT_RECENT_LIMIT: usize = 10;

#[derive(Debug, Default, Deserialize)]
struct MemoryFileView {
    #[serde(default)]
    cells: HashMap<String, CellRecord>,
}

#[derive(Debug, Default, Deserialize)]
struct MetaGuardFileView {
    #[serde(default = "default_cooldown")]
    cooldown_secs: u64,
    #[serde(default)]
    cells: HashMap<String, CellGuardState>,
}

fn default_cooldown() -> u64 {
    60
}

#[derive(Debug, Clone)]
pub struct CellObservability {
    pub id: String,
    pub role: String,
    pub version: u32,
    pub archived_versions: Vec<u32>,
    pub invocations: u64,
    pub failures: u64,
    pub guard_status: CellGuardStatus,
    pub consecutive_failures: u32,
    pub cooldown_remaining_secs: u64,
    pub llm_skip_remaining: u32,
    pub probation_summary: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct GeneratorSourceCounts {
    pub local_llm: usize,
    pub secondary_llm: usize,
    pub template_fallback: usize,
    pub legacy: usize,
}

#[derive(Debug, Clone, Default)]
pub struct TraceSummary {
    pub total_traces: usize,
    pub panic_count: usize,
    pub hot_swap_count: usize,
    pub meta_rollback_count: usize,
    pub synthetic_rollback_count: usize,
    pub probation_rollback_count: usize,
    pub cooldown_skip_count: usize,
    pub generator_sources: GeneratorSourceCounts,
}

#[derive(Debug, Clone, Default)]
pub struct DagRoutingStats {
    pub optimizer_hits: usize,
    pub critique_hits: usize,
    pub synthesize_hits: usize,
    pub remediate_hits: usize,
}

#[derive(Debug, Clone)]
pub struct ObserveSnapshot {
    pub base_dir: String,
    pub memory_present: bool,
    pub meta_guard_present: bool,
    pub traces_present: bool,
    pub cells: Vec<CellObservability>,
    pub trace_summary: TraceSummary,
    pub dag_stats: DagRoutingStats,
    pub traces: Vec<Trace>,
}

/// Strictly read-only loader for `.neural_invoke/{memory.json, meta_guard.json, traces.jsonl}`.
/// Never writes to disk and handles missing or empty files gracefully without panicking.
pub fn load_snapshot(base_dir: &Path) -> Result<ObserveSnapshot, String> {
    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    // 1. Read memory.json (read-only)
    let memory_path = base_dir.join("memory.json");
    let (memory_present, mem_view) = if memory_path.exists() {
        let raw = fs::read_to_string(&memory_path)
            .map_err(|e| format!("Failed to read {}: {e}", memory_path.display()))?;
        if raw.trim().is_empty() {
            (true, MemoryFileView::default())
        } else {
            let parsed: MemoryFileView = serde_json::from_str(&raw)
                .map_err(|e| format!("Failed to parse {}: {e}", memory_path.display()))?;
            (true, parsed)
        }
    } else {
        (false, MemoryFileView::default())
    };

    // 2. Read meta_guard.json (read-only)
    let guard_path = base_dir.join(META_GUARD_FILENAME);
    let (meta_guard_present, guard_view) = if guard_path.exists() {
        let raw = fs::read_to_string(&guard_path)
            .map_err(|e| format!("Failed to read {}: {e}", guard_path.display()))?;
        if raw.trim().is_empty() {
            (true, MetaGuardFileView::default())
        } else {
            let parsed: MetaGuardFileView = serde_json::from_str(&raw)
                .map_err(|e| format!("Failed to parse {}: {e}", guard_path.display()))?;
            (true, parsed)
        }
    } else {
        (false, MetaGuardFileView::default())
    };

    // 3. Read traces.jsonl (read-only)
    let traces_path = base_dir.join(TRACES_FILENAME);
    let mut traces = Vec::new();
    let traces_present = if traces_path.exists() {
        let raw = fs::read_to_string(&traces_path)
            .map_err(|e| format!("Failed to read {}: {e}", traces_path.display()))?;
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(trace) = serde_json::from_str::<Trace>(trimmed) {
                traces.push(trace);
            }
        }
        true
    } else {
        false
    };

    // Discover archived .so versions on disk (read-only)
    let disk_versions = scan_bin_versions(&base_dir.join("bin"));

    // Summarize traces & DAG routing
    let mut trace_summary = TraceSummary {
        total_traces: traces.len(),
        ..TraceSummary::default()
    };
    let mut dag_stats = DagRoutingStats::default();
    let mut inferred_roles: HashMap<String, String> = HashMap::new();

    for t in &traces {
        if let Some(raw_role) = t.action.split(':').next() {
            let role = raw_role.trim_end_matches("[synthetic_test]");
            if !role.is_empty() {
                inferred_roles
                    .entry(t.cell_id.clone())
                    .or_insert_with(|| role.to_string());
            }
        }

        if t.action.contains("-99") || t.action.contains("panic") {
            trace_summary.panic_count += 1;
        }
        if t.action.contains("meta_hot_swap") {
            trace_summary.hot_swap_count += 1;
            match extract_source_tag(&t.action) {
                Some("local_llm") => trace_summary.generator_sources.local_llm += 1,
                Some("secondary_llm") => trace_summary.generator_sources.secondary_llm += 1,
                Some("template_fallback") => trace_summary.generator_sources.template_fallback += 1,
                _ => trace_summary.generator_sources.legacy += 1,
            }
        }
        if t.action.contains("meta_rollback_synthetic")
            || (t.action.contains("meta_rollback") && t.action.contains("[synthetic_test]"))
        {
            trace_summary.synthetic_rollback_count += 1;
        } else if t.action.contains("meta_rollback") {
            trace_summary.meta_rollback_count += 1;
        }
        if t.action.contains("probation_auto_rollback") {
            trace_summary.probation_rollback_count += 1;
        }
        if t.action.contains("cooldown_skip=local_llm") {
            trace_summary.cooldown_skip_count += 1;
        }

        let is_meta_event = t.action.contains("meta_")
            || t.action.contains("probation_")
            || t.action.contains("cooldown_skip");
        if !is_meta_event {
            if t.action.starts_with("optimizer:") || t.cell_id == "optimizer" {
                dag_stats.optimizer_hits += 1;
            } else if t.action.starts_with("critique:") || t.cell_id == "critique" {
                dag_stats.critique_hits += 1;
            } else if t.action.starts_with("synthesize:") || t.cell_id == "synthesize" {
                dag_stats.synthesize_hits += 1;
            } else if t.action.starts_with("remediate:") || t.cell_id == "remediate" {
                dag_stats.remediate_hits += 1;
            }
        }
    }

    // Build per-cell observability view
    let mut cell_ids: Vec<String> = mem_view.cells.keys().cloned().collect();
    for gid in guard_view.cells.keys() {
        if !mem_view.cells.contains_key(gid) {
            cell_ids.push(gid.clone());
        }
    }
    cell_ids.sort();

    let mut cells = Vec::with_capacity(cell_ids.len());
    for id in cell_ids {
        let mem_rec = mem_view.cells.get(&id);
        let guard_rec = guard_view.cells.get(&id);

        let version = mem_rec.map(|r| r.version).unwrap_or(0);
        let invocations = mem_rec.map(|r| r.invocations).unwrap_or(0);
        let failures = mem_rec.map(|r| r.failures).unwrap_or(0);
        let role = inferred_roles
            .get(&id)
            .cloned()
            .or_else(|| mem_rec.map(|r| infer_role_from_intent(&r.intent)))
            .unwrap_or_else(|| "cell".to_string());

        let mut archived_versions: Vec<u32> = disk_versions
            .get(&id)
            .map(|vs| vs.iter().copied().filter(|&v| v != version).collect())
            .unwrap_or_default();
        if let Some(prob) = guard_rec.and_then(|g| g.probation.as_ref()) {
            if !archived_versions.contains(&prob.archived.version) {
                archived_versions.push(prob.archived.version);
            }
        }
        archived_versions.sort_unstable();

        let guard_status = guard_rec
            .map(|g| g.status)
            .unwrap_or(CellGuardStatus::Active);
        let consecutive_failures = guard_rec.map(|g| g.consecutive_failures).unwrap_or(0);
        let cooldown_remaining_secs = guard_rec
            .and_then(|g| g.last_attempt_epoch_secs)
            .map(|last| guard_view.cooldown_secs.saturating_sub(now_secs.saturating_sub(last)))
            .unwrap_or(0);
        let llm_skip_remaining = guard_rec.map(|g| g.llm_skip_remaining).unwrap_or(0);
        let probation_summary = guard_rec.and_then(|g| g.probation.as_ref()).map(|p| {
            format!(
                "v{} (rollback->v{}, rem={}, panics={}/{})",
                p.candidate_version, p.archived.version, p.remaining_runs, p.panic_count, p.max_panics
            )
        });

        cells.push(CellObservability {
            id,
            role,
            version,
            archived_versions,
            invocations,
            failures,
            guard_status,
            consecutive_failures,
            cooldown_remaining_secs,
            llm_skip_remaining,
            probation_summary,
        });
    }

    Ok(ObserveSnapshot {
        base_dir: base_dir.display().to_string(),
        memory_present,
        meta_guard_present,
        traces_present,
        cells,
        trace_summary,
        dag_stats,
        traces,
    })
}

/// Renders a clean, read-only terminal observability report.
pub fn render_report(snap: &ObserveSnapshot, recent_limit: usize) -> String {
    let mut out = String::new();
    out.push_str("=== neural-invoke v0.4b Read-Only Status / Observability ===\n");
    out.push_str(&format!(
        "Directory : {}  [memory.json: {}, meta_guard.json: {}, traces.jsonl: {}]\n\n",
        snap.base_dir,
        yes_no(snap.memory_present),
        yes_no(snap.meta_guard_present),
        yes_no(snap.traces_present),
    ));

    // Section 1: Cells & MetaGuard state
    out.push_str("1. Cells & MetaGuard State\n");
    if snap.cells.is_empty() {
        out.push_str("   (no cells found)\n\n");
    } else {
        out.push_str(&format!(
            "   {:<22} {:<13} {:<5} {:<16} {:<10} {:<6} {:<9} {}\n",
            "CELL_ID", "ROLE", "VER", "ARCHIVED", "STATUS", "FAILS", "COOLDOWN", "PROBATION"
        ));
        for c in &snap.cells {
            let archived_str = format_archived_versions(&c.archived_versions);
            let status_str = match c.guard_status {
                CellGuardStatus::Active => "Active",
                CellGuardStatus::Quarantine => "Quarantine",
            };
            let cooldown_str = format_cooldown_status(
                c.cooldown_remaining_secs,
                c.llm_skip_remaining,
                c.guard_status,
            );
            let prob_str = c.probation_summary.as_deref().unwrap_or("-");
            out.push_str(&format!(
                "   {:<22} {:<13} v{:<4} {:<16} {:<10} {:<6} {:<9} {}\n",
                c.id,
                truncate_label(&c.role, 12),
                c.version,
                archived_str,
                status_str,
                c.consecutive_failures,
                cooldown_str,
                prob_str
            ));
        }
        out.push('\n');
    }

    // Section 2: Trace summary
    let hs = snap.trace_summary.hot_swap_count;
    let mr = snap.trace_summary.meta_rollback_count;
    let sr = snap.trace_summary.synthetic_rollback_count;
    let total_attempts = hs + mr;
    let shadow_pass_rate = if total_attempts == 0 {
        "n/a (no attempts)".to_string()
    } else {
        let pct = (hs as f64 / total_attempts as f64) * 100.0;
        format!("{pct:.1}% ({hs} hot_swap / ({hs} + {mr}) total attempts)")
    };

    out.push_str("2. Episodic Trace Summary (traces.jsonl)\n");
    out.push_str(&format!(
        "   total_traces            : {}\n   panics (-99)            : {}\n   meta_hot_swap           : {}\n   meta_rollback           : {}\n",
        snap.trace_summary.total_traces,
        snap.trace_summary.panic_count,
        hs,
        mr
    ));
    if sr > 0 {
        out.push_str(&format!("   meta_rollback_synthetic : {}\n", sr));
    }
    if snap.trace_summary.cooldown_skip_count > 0 {
        out.push_str(&format!(
            "   cooldown_skip_local_llm : {}\n",
            snap.trace_summary.cooldown_skip_count
        ));
    }
    let gs = &snap.trace_summary.generator_sources;
    out.push_str(&format!(
        "   probation_auto_rollback : {}\n   shadow_pass_rate        : {}\n   generator_sources       : local_llm={}, secondary_llm={}, template_fallback={} (legacy={})\n\n",
        snap.trace_summary.probation_rollback_count,
        shadow_pass_rate,
        gs.local_llm,
        gs.secondary_llm,
        gs.template_fallback,
        gs.legacy
    ));

    // Section 3: DAG routing view
    out.push_str("3. Inline DAG Routing View\n");
    let branch_total = snap.dag_stats.synthesize_hits + snap.dag_stats.remediate_hits;
    let (synth_pct, rem_pct) = if branch_total == 0 {
        (0.0, 0.0)
    } else {
        (
            (snap.dag_stats.synthesize_hits as f64 / branch_total as f64) * 100.0,
            (snap.dag_stats.remediate_hits as f64 / branch_total as f64) * 100.0,
        )
    };
    out.push_str(&format!("   optimizer ({})\n", snap.dag_stats.optimizer_hits));
    out.push_str(&format!(
        "     └─> critique ({})\n",
        snap.dag_stats.critique_hits
    ));
    out.push_str(&format!(
        "           ├─[Optimization]─> synthesize : {} ({:.1}%)\n",
        snap.dag_stats.synthesize_hits, synth_pct
    ));
    out.push_str(&format!(
        "           └─[Correction]───> remediate  : {} ({:.1}%)\n\n",
        snap.dag_stats.remediate_hits, rem_pct
    ));

    // Section 4: Recent N events
    out.push_str(&format!("4. Recent {} Event(s)\n", recent_limit));
    if snap.traces.is_empty() || recent_limit == 0 {
        out.push_str("   (no trace events recorded)\n");
    } else {
        let start = snap.traces.len().saturating_sub(recent_limit);
        out.push_str(&format!(
            "   {:<4} {:<16} {:<12} {:<13} {:<8} {}\n",
            "#", "CELL", "ROLE", "INTENT", "DELTA", "ACTION"
        ));
        for (offset, t) in snap.traces[start..].iter().enumerate() {
            let idx = start + offset + 1;
            let role = t.action.split(':').next().unwrap_or("-");
            let intent = infer_intent_from_action(&t.action);
            out.push_str(&format!(
                "   {:<4} {:<16} {:<12} {:<13} {:+7.2}  {}\n",
                idx,
                truncate_label(&t.cell_id, 15),
                truncate_label(role, 11),
                intent,
                t.confidence_delta,
                truncate_label(&t.action, 64)
            ));
        }
    }

    out
}

/// Convenience read-only entry point: loads `.neural_invoke` state and renders the status report.
pub fn inspect_dir(base_dir: &Path, recent_limit: usize) -> Result<String, String> {
    let snap = load_snapshot(base_dir)?;
    Ok(render_report(&snap, recent_limit))
}

/// Extracts `source=<value>` from a `meta_hot_swap` action string (e.g. `meta_hot_swap(v1->v2,source=local_llm)`).
pub fn extract_source_tag(action: &str) -> Option<&str> {
    let idx = action.find("source=")?;
    let rest = &action[idx + "source=".len()..];
    let end = rest
        .find(|c: char| c == ')' || c == ',' || c.is_whitespace())
        .unwrap_or(rest.len());
    let tag = &rest[..end];
    if tag.is_empty() {
        None
    } else {
        Some(tag)
    }
}

/// Compact formatter for sorted archived version numbers:
/// - 0 versions   -> `-`
/// - 1-3 versions -> `v1` / `v1, v2` / `v1, v2, v3`
/// - 4+ versions  -> `v{first}..v{last} ({count})`
pub fn format_archived_versions(versions: &[u32]) -> String {
    match versions.len() {
        0 => "-".to_string(),
        1..=3 => versions
            .iter()
            .map(|v| format!("v{v}"))
            .collect::<Vec<_>>()
            .join(", "),
        count => format!("v{}..v{} ({count})", versions[0], versions[count - 1]),
    }
}

fn scan_bin_versions(bin_dir: &Path) -> HashMap<String, Vec<u32>> {
    let mut map: HashMap<String, Vec<u32>> = HashMap::new();
    let Ok(entries) = fs::read_dir(bin_dir) else {
        return map;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(fname) = name.to_str() else { continue };
        let Some(stem) = fname.strip_suffix(".so") else {
            continue;
        };
        if let Some((cell_id, ver_str)) = stem.rsplit_once("_v") {
            if let Ok(ver) = ver_str.parse::<u32>() {
                map.entry(cell_id.to_string()).or_default().push(ver);
            }
        }
    }
    map
}

fn infer_role_from_intent(intent: &str) -> String {
    let lower = intent.to_lowercase();
    if lower.contains("memory_context") || lower.contains("optimize") {
        "optimizer".to_string()
    } else if lower.contains("critique") || lower.contains("switch intent") {
        "critique".to_string()
    } else if lower.contains("success_rate") || lower.contains("synthesis") {
        "synthesize".to_string()
    } else if lower.contains("remediation") || lower.contains("fallback") {
        "remediate".to_string()
    } else {
        "cell".to_string()
    }
}

/// Formats the `COOLDOWN` column showing time cooldown and/or data-driven `local_llm` skip state.
pub fn format_cooldown_status(
    cooldown_remaining_secs: u64,
    llm_skip_remaining: u32,
    status: CellGuardStatus,
) -> String {
    match (cooldown_remaining_secs, llm_skip_remaining, status) {
        (s, n, _) if s > 0 && n > 0 => format!("{s}s/sk:{n}"),
        (_, n, _) if n > 0 => format!("skip:{n}"),
        (s, _, _) if s > 0 => format!("{s}s"),
        (_, _, CellGuardStatus::Quarantine) => "skip:quar".to_string(),
        _ => "ready".to_string(),
    }
}

fn infer_intent_from_action(action: &str) -> &'static str {
    if action.contains("cooldown_skip") {
        "CooldownSkip"
    } else if action.contains("Correction")
        || action.contains("correction")
        || action.starts_with("remediate:")
    {
        "Correction"
    } else if action.contains("Optimization") || action.starts_with("optimizer:") {
        "Optimization"
    } else if action.starts_with("synthesize:") {
        "Synthesis"
    } else if action.contains("-99") || action.contains("panic") {
        "Panic(-99)"
    } else {
        "-"
    }
}

fn truncate_label(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}

fn yes_no(b: bool) -> &'static str {
    if b { "ok" } else { "missing" }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_observe_missing_or_empty_dir_handles_gracefully() {
        let missing = std::env::temp_dir().join(format!(
            "neural_invoke_observe_missing_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&missing);

        let snap = load_snapshot(&missing).expect("missing dir must not fail");
        assert!(!snap.memory_present);
        assert!(!snap.meta_guard_present);
        assert!(!snap.traces_present);
        assert!(snap.cells.is_empty());
        assert_eq!(snap.trace_summary.total_traces, 0);

        let report = render_report(&snap, 10);
        assert!(report.contains("(no cells found)"));
        assert!(report.contains("(no trace events recorded)"));

        // Also test empty 0-byte files inside an existing directory
        fs::create_dir_all(&missing).unwrap();
        fs::write(missing.join("memory.json"), "").unwrap();
        fs::write(missing.join(META_GUARD_FILENAME), "   ").unwrap();
        fs::write(missing.join(TRACES_FILENAME), "\n\n").unwrap();

        let empty_snap = load_snapshot(&missing).expect("empty files must not fail");
        assert!(empty_snap.memory_present);
        assert!(empty_snap.meta_guard_present);
        assert!(empty_snap.traces_present);
        assert!(empty_snap.cells.is_empty());
        assert_eq!(empty_snap.trace_summary.total_traces, 0);

        let _ = fs::remove_dir_all(&missing);
    }

    #[test]
    fn test_observe_fixture_data_renders_cells_guard_traces_and_dag() {
        let dir = std::env::temp_dir().join(format!(
            "neural_invoke_observe_fixture_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("bin")).unwrap();

        // Fixture memory.json
        let memory_json = r#"{
  "cells": {
    "cell_opt001": {
      "id": "cell_opt001",
      "intent": "Inspect Signal.memory_context and optimize",
      "signature": "Signal -> Signal",
      "source_code": "",
      "so_path": ".neural_invoke/bin/cell_opt001_v2.so",
      "version": 2,
      "invocations": 10,
      "failures": 1,
      "error_history": [],
      "next_cells": {}
    },
    "cell_bad002": {
      "id": "cell_bad002",
      "intent": "Faulty probe",
      "signature": "Signal -> Signal",
      "source_code": "",
      "so_path": ".neural_invoke/bin/cell_bad002_v1.so",
      "version": 1,
      "invocations": 0,
      "failures": 3,
      "error_history": [],
      "next_cells": {}
    }
  }
}"#;
        fs::write(dir.join("memory.json"), memory_json).unwrap();

        // Fixture archived binary on disk
        fs::write(dir.join("bin/cell_opt001_v1.so"), b"").unwrap();
        fs::write(dir.join("bin/cell_opt001_v2.so"), b"").unwrap();

        // Fixture meta_guard.json (1 Active in probation, 1 Quarantine)
        let guard_json = r#"{
  "cooldown_secs": 60,
  "max_consecutive_failures": 3,
  "probation_runs": 5,
  "probation_max_panics": 2,
  "cells": {
    "cell_opt001": {
      "status": "Active",
      "consecutive_failures": 0,
      "last_attempt_epoch_secs": null,
      "probation": {
        "candidate_version": 2,
        "archived": { "version": 1, "so_path": "v1.so", "source_code": "" },
        "remaining_runs": 3,
        "panic_count": 0,
        "max_panics": 2
      }
    },
    "cell_bad002": {
      "status": "Quarantine",
      "consecutive_failures": 3,
      "last_attempt_epoch_secs": null,
      "probation": null
    }
  }
}"#;
        fs::write(dir.join(META_GUARD_FILENAME), guard_json).unwrap();

        // Fixture traces.jsonl
        let traces_jsonl = [
            r#"{"cell_id":"optimizer","action":"optimizer:tune","confidence_delta":0.05,"timestamp_us":100}"#,
            r#"{"cell_id":"critique","action":"critique:approve","confidence_delta":0.05,"timestamp_us":101}"#,
            r#"{"cell_id":"synthesize","action":"synthesize:success_rate=1.00","confidence_delta":0.10,"timestamp_us":102}"#,
            r#"{"cell_id":"cell_bad002","action":"faulty_probe:panic(-99): index oob","confidence_delta":-0.40,"timestamp_us":103}"#,
            r#"{"cell_id":"optimizer","action":"optimizer:penalize_prior_failures","confidence_delta":-0.35,"timestamp_us":104}"#,
            r#"{"cell_id":"critique","action":"critique:escalate_to_correction","confidence_delta":-0.05,"timestamp_us":105}"#,
            r#"{"cell_id":"remediate","action":"remediate:stabilize(degraded=2)","confidence_delta":0.15,"timestamp_us":106}"#,
            r#"{"cell_id":"cell_opt001","action":"optimizer:meta_hot_swap(v1->v2)","confidence_delta":0.10,"timestamp_us":107}"#,
            r#"{"cell_id":"cell_bad002","action":"faulty_probe:meta_rollback(kept=v1,rejected=v2): shadow failed","confidence_delta":-0.05,"timestamp_us":108}"#,
            r#"{"cell_id":"cell_bad002","action":"faulty_probe:probation_auto_rollback(v2->v1)","confidence_delta":-0.25,"timestamp_us":109}"#,
        ]
        .join("\n");
        fs::write(dir.join(TRACES_FILENAME), traces_jsonl).unwrap();

        let snap = load_snapshot(&dir).expect("load fixture");
        assert_eq!(snap.cells.len(), 2);
        assert_eq!(snap.trace_summary.total_traces, 10);
        assert_eq!(snap.trace_summary.panic_count, 1);
        assert_eq!(snap.trace_summary.hot_swap_count, 1);
        assert_eq!(snap.trace_summary.meta_rollback_count, 1);
        assert_eq!(snap.trace_summary.probation_rollback_count, 1);
        assert_eq!(snap.dag_stats.optimizer_hits, 2);
        assert_eq!(snap.dag_stats.critique_hits, 2);
        assert_eq!(snap.dag_stats.synthesize_hits, 1);
        assert_eq!(snap.dag_stats.remediate_hits, 1);

        let report = render_report(&snap, 5);
        assert!(report.contains("Quarantine"));
        assert!(report.contains("v2 (rollback->v1, rem=3, panics=0/2)"));
        assert!(report.contains("synthesize : 1 (50.0%)"));
        assert!(report.contains("remediate  : 1 (50.0%)"));
        assert!(report.contains("meta_hot_swap           : 1"));
        assert!(report.contains("meta_rollback           : 1"));
        assert!(report.contains("probation_auto_rollback : 1"));
        assert!(report.contains("shadow_pass_rate        : 50.0% (1 hot_swap / (1 + 1) total attempts)"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_observe_zero_attempts_no_division_error() {
        let dir = std::env::temp_dir().join(format!(
            "neural_invoke_observe_zero_attempts_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let traces_jsonl = r#"{"cell_id":"optimizer","action":"optimizer:tune","confidence_delta":0.05,"timestamp_us":1}"#;
        fs::write(dir.join(TRACES_FILENAME), traces_jsonl).unwrap();

        let snap = load_snapshot(&dir).expect("load snapshot");
        assert_eq!(snap.trace_summary.hot_swap_count, 0);
        assert_eq!(snap.trace_summary.meta_rollback_count, 0);

        let report = render_report(&snap, 5);
        assert!(
            report.contains("shadow_pass_rate        : n/a (no attempts)"),
            "expected n/a shadow_pass_rate, got:\n{report}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_format_archived_versions() {
        assert_eq!(format_archived_versions(&[]), "-");
        assert_eq!(format_archived_versions(&[1]), "v1");
        assert_eq!(format_archived_versions(&[1, 2]), "v1, v2");
        assert_eq!(format_archived_versions(&[2, 5, 9]), "v2, v5, v9");
        assert_eq!(format_archived_versions(&[1, 2, 3, 28]), "v1..v28 (4)");
        assert_eq!(format_archived_versions(&[5, 6, 7, 12]), "v5..v12 (4)");
    }

    #[test]
    fn test_synthetic_rollbacks_excluded_from_shadow_pass_rate() {
        let dir = std::env::temp_dir().join(format!(
            "neural_invoke_observe_synthetic_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let traces_jsonl = [
            r#"{"cell_id":"cell_a","action":"probe:meta_hot_swap(v1->v2)","confidence_delta":0.10,"timestamp_us":1}"#,
            r#"{"cell_id":"cell_a","action":"probe:meta_hot_swap(v2->v3)","confidence_delta":0.10,"timestamp_us":2}"#,
            r#"{"cell_id":"cell_a","action":"probe[synthetic_test]:meta_rollback(kept=v3,rejected=v4): synthetic panic","confidence_delta":-0.05,"timestamp_us":3}"#,
            r#"{"cell_id":"cell_a","action":"probe[synthetic_test]:meta_rollback(kept=v3,rejected=v5): synthetic panic","confidence_delta":-0.05,"timestamp_us":4}"#,
        ]
        .join("\n");
        fs::write(dir.join(TRACES_FILENAME), traces_jsonl).unwrap();

        let snap = load_snapshot(&dir).expect("load synthetic fixture");
        assert_eq!(snap.trace_summary.hot_swap_count, 2);
        assert_eq!(snap.trace_summary.meta_rollback_count, 0);
        assert_eq!(snap.trace_summary.synthetic_rollback_count, 2);

        let report = render_report(&snap, 5);
        assert!(report.contains("meta_hot_swap           : 2"));
        assert!(report.contains("meta_rollback           : 0"));
        assert!(report.contains("meta_rollback_synthetic : 2"));
        // Synthetic rollbacks must NOT reduce shadow_pass_rate (remains 100.0% for 2/2 real swaps).
        assert!(report.contains("shadow_pass_rate        : 100.0% (2 hot_swap / (2 + 0) total attempts)"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_observe_generator_sources_counts_and_legacy_compatibility() {
        let dir = std::env::temp_dir().join(format!(
            "neural_invoke_observe_sources_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let traces_jsonl = [
            r#"{"cell_id":"cell_a","action":"probe:meta_hot_swap(v1->v2,source=local_llm)","confidence_delta":0.10,"timestamp_us":1}"#,
            r#"{"cell_id":"cell_a","action":"probe:meta_hot_swap(v2->v3,source=local_llm)","confidence_delta":0.10,"timestamp_us":2}"#,
            r#"{"cell_id":"cell_a","action":"probe:meta_hot_swap(v3->v4,source=secondary_llm)","confidence_delta":0.10,"timestamp_us":3}"#,
            r#"{"cell_id":"cell_a","action":"probe:meta_hot_swap(v4->v5,source=template_fallback)","confidence_delta":0.10,"timestamp_us":4}"#,
            r#"{"cell_id":"cell_a","action":"probe:meta_hot_swap(v5->v6)","confidence_delta":0.10,"timestamp_us":5}"#,
            r#"{"cell_id":"cell_a","action":"probe:meta_hot_swap(v6->v7)","confidence_delta":0.10,"timestamp_us":6}"#,
        ]
        .join("\n");
        fs::write(dir.join(TRACES_FILENAME), traces_jsonl).unwrap();

        let snap = load_snapshot(&dir).expect("load generator sources fixture");
        let gs = &snap.trace_summary.generator_sources;
        assert_eq!(gs.local_llm, 2);
        assert_eq!(gs.secondary_llm, 1);
        assert_eq!(gs.template_fallback, 1);
        assert_eq!(gs.legacy, 2);

        let report = render_report(&snap, 5);
        assert!(
            report.contains(
                "generator_sources       : local_llm=2, secondary_llm=1, template_fallback=1 (legacy=2)"
            ),
            "unexpected generator_sources line:\n{report}"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
