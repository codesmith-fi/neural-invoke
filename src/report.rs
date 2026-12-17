use crate::meta::CellGuardStatus;
use crate::observe::{
    extract_source_tag, format_archived_versions, format_cooldown_status, load_snapshot,
    ObserveSnapshot,
};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

pub const DEFAULT_REPORT_FILENAME: &str = "report.html";
const ACTION_COLLAPSE_THRESHOLD: usize = 140;
const ACTION_SUMMARY_MAX_CHARS: usize = 115;

/// Escapes HTML special characters (`&`, `<`, `>`, `"`, `'`) to prevent XSS or broken markup.
pub fn escape_html(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Renders a self-contained static HTML observability dashboard (inline CSS, SVG, and vanilla JS;
/// zero external dependencies and works completely offline).
pub fn render_html_report(snap: &ObserveSnapshot) -> String {
    let ts = &snap.trace_summary;
    let gs = &ts.generator_sources;

    let total_real_attempts = ts.hot_swap_count + ts.meta_rollback_count;
    let (pass_rate_main, pass_rate_sub) = if total_real_attempts == 0 {
        ("n/a".to_string(), "no real attempts".to_string())
    } else {
        let pct = (ts.hot_swap_count as f64 / total_real_attempts as f64) * 100.0;
        (
            format!("{pct:.1}%"),
            format!(
                "{} / ({} + {}) real attempts",
                ts.hot_swap_count, ts.hot_swap_count, ts.meta_rollback_count
            ),
        )
    };

    // Generator sources stacked bar percentages
    let src_total = gs.local_llm + gs.secondary_llm + gs.template_fallback + gs.legacy;
    let pct_of = |n: usize| -> f64 {
        if src_total == 0 {
            0.0
        } else {
            (n as f64 / src_total as f64) * 100.0
        }
    };
    let p_local = pct_of(gs.local_llm);
    let p_sec = pct_of(gs.secondary_llm);
    let p_tpl = pct_of(gs.template_fallback);
    let p_leg = pct_of(gs.legacy);

    // DAG branch percentages
    let branch_total = snap.dag_stats.synthesize_hits + snap.dag_stats.remediate_hits;
    let (synth_pct, rem_pct) = if branch_total == 0 {
        (0.0, 0.0)
    } else {
        (
            (snap.dag_stats.synthesize_hits as f64 / branch_total as f64) * 100.0,
            (snap.dag_stats.remediate_hits as f64 / branch_total as f64) * 100.0,
        )
    };

    // Build Cells table rows
    let mut cell_rows = String::new();
    if snap.cells.is_empty() {
        cell_rows.push_str(
            "<tr><td colspan=\"8\" class=\"muted\">No cells found in memory.json</td></tr>\n",
        );
    } else {
        for c in &snap.cells {
            let archived = format_archived_versions(&c.archived_versions);
            let (status_class, status_label) = match c.guard_status {
                CellGuardStatus::Active => ("badge-ok", "Active"),
                CellGuardStatus::Quarantine => ("badge-err", "Quarantine"),
            };
            let cooldown = format_cooldown_status(
                c.cooldown_remaining_secs,
                c.llm_skip_remaining,
                c.guard_status,
            );
            let probation = c.probation_summary.as_deref().unwrap_or("-");

            cell_rows.push_str(&format!(
                "<tr>\
                 <td class=\"mono\">{}</td>\
                 <td>{}</td>\
                 <td class=\"mono\">v{}</td>\
                 <td class=\"mono\">{}</td>\
                 <td><span class=\"badge {}\">{}</span></td>\
                 <td class=\"num\">{}</td>\
                 <td class=\"mono\">{}</td>\
                 <td class=\"mono\">{}</td>\
                 </tr>\n",
                escape_html(&c.id),
                escape_html(&c.role),
                c.version,
                escape_html(&archived),
                status_class,
                status_label,
                c.consecutive_failures,
                escape_html(&cooldown),
                escape_html(probation),
            ));
        }
    }

    // Build Event Log rows (newest first so recent events are at top)
    let mut event_rows = String::new();
    if snap.traces.is_empty() {
        event_rows.push_str(
            "<tr data-cats=\"all\"><td colspan=\"7\" class=\"muted\">No trace events recorded</td></tr>\n",
        );
    } else {
        for (idx, t) in snap.traces.iter().enumerate().rev() {
            let seq = idx + 1;
            let raw_role = t.action.split(':').next().unwrap_or("-");
            let role = raw_role.trim_end_matches("[synthetic_test]");
            let intent = infer_intent(&t.action);
            let source = extract_source_tag(&t.action).unwrap_or("-");

            let mut cats = vec!["all"];
            if t.action.contains("meta_hot_swap") {
                cats.push("hotswap");
            }
            if t.action.contains("meta_rollback_synthetic")
                || (t.action.contains("meta_rollback") && t.action.contains("[synthetic_test]"))
            {
                cats.push("synthetic");
            } else if t.action.contains("meta_rollback") {
                cats.push("rollback");
            }
            if t.action.contains("-99") || t.action.contains("panic") {
                cats.push("panic");
            }
            if t.action.contains("probation_") {
                cats.push("probation");
            }
            if t.action.contains("cooldown_skip") {
                cats.push("cooldown");
            }

            let delta_class = if t.confidence_delta > 0.0 {
                "delta-pos"
            } else if t.confidence_delta < 0.0 {
                "delta-neg"
            } else {
                "muted"
            };

            event_rows.push_str(&format!(
                "<tr data-cats=\"{}\">\
                 <td class=\"num mono\">{}</td>\
                 <td class=\"mono\">{}</td>\
                 <td>{}</td>\
                 <td>{}</td>\
                 <td class=\"num mono {}\">{:+.2}</td>\
                 <td class=\"mono\">{}</td>\
                 <td class=\"mono action-col\">{}</td>\
                 </tr>\n",
                cats.join(" "),
                seq,
                escape_html(&t.cell_id),
                escape_html(role),
                escape_html(intent),
                delta_class,
                t.confidence_delta,
                escape_html(source),
                format_action_cell(&t.action),
            ));
        }
    }

    let file_flags = format!(
        "memory.json: {} &middot; meta_guard.json: {} &middot; traces.jsonl: {}",
        if snap.memory_present { "ok" } else { "missing" },
        if snap.meta_guard_present { "ok" } else { "missing" },
        if snap.traces_present { "ok" } else { "missing" },
    );

    format!(
        r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>neural-invoke — Observability Report</title>
<style>
  :root {{
    --bg: #0d1117;
    --panel: #161b22;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --green: #3fb950;
    --red: #f85149;
    --amber: #d29922;
    --blue: #58a6ff;
    --purple: #bc8cff;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: 14px;
    line-height: 1.5;
  }}
  .container {{ max-width: 1280px; margin: 0 auto; }}
  header {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: baseline;
    border-bottom: 1px solid var(--border);
    padding-bottom: 12px;
    margin-bottom: 20px;
  }}
  h1 {{ margin: 0; font-size: 20px; font-weight: 600; }}
  h2 {{ margin: 0 0 12px 0; font-size: 15px; font-weight: 600; color: var(--text); }}
  .subtitle {{ color: var(--muted); font-size: 12px; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 12px;
    margin-bottom: 20px;
  }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px 16px;
    margin-bottom: 20px;
  }}
  .kpi {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px 16px;
  }}
  .kpi-label {{ color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-value {{ font-size: 24px; font-weight: 700; margin-top: 4px; }}
  .kpi-sub {{ color: var(--muted); font-size: 12px; margin-top: 2px; }}
  .bar-track {{
    display: flex;
    height: 16px;
    border-radius: 6px;
    overflow: hidden;
    background: #21262d;
    border: 1px solid var(--border);
    margin: 8px 0 10px 0;
  }}
  .bar-seg {{ height: 100%; }}
  .seg-local {{ background: var(--green); }}
  .seg-sec {{ background: var(--blue); }}
  .seg-tpl {{ background: var(--amber); }}
  .seg-leg {{ background: #6e7681; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 16px; font-size: 12px; color: var(--muted); }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 6px; vertical-align: middle; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; letter-spacing: 0.03em; }}
  tr:hover td {{ background: rgba(255,255,255,0.02); }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 12px; }}
  .num {{ text-align: right; }}
  .muted {{ color: var(--muted); }}
  .badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
  }}
  .badge-ok {{ background: rgba(63,185,80,0.15); color: var(--green); border: 1px solid rgba(63,185,80,0.4); }}
  .badge-err {{ background: rgba(248,81,73,0.15); color: var(--red); border: 1px solid rgba(248,81,73,0.4); }}
  .delta-pos {{ color: var(--green); }}
  .delta-neg {{ color: var(--red); }}
  .action-col {{ max-width: 520px; word-break: break-word; }}
  .action-details summary {{
    cursor: pointer;
    color: var(--text);
    list-style-position: outside;
  }}
  .action-details summary:hover {{ color: var(--blue); }}
  .action-full {{
    margin: 6px 0 0 0;
    padding: 8px 10px;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    white-space: pre-wrap;
    word-break: break-word;
    font-family: inherit;
    font-size: 11px;
    color: var(--muted);
  }}
  .filters {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; align-items: center; }}
  .filter-btn {{
    background: #21262d;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 12px;
    font-size: 12px;
    cursor: pointer;
  }}
  .filter-btn:hover {{ border-color: var(--blue); }}
  .filter-btn.active {{ background: var(--blue); color: #0d1117; border-color: var(--blue); font-weight: 600; }}
  .dag-wrap {{ overflow-x: auto; }}
  .table-wrap {{ overflow-x: auto; }}
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>neural-invoke &mdash; Observability Dashboard</h1>
    <div class="subtitle">Directory: <span class="mono">{base_dir}</span> &middot; {file_flags}</div>
  </header>

  <section class="kpi-grid">
    <div class="kpi">
      <div class="kpi-label">Total Traces</div>
      <div class="kpi-value">{total_traces}</div>
      <div class="kpi-sub">episodic events recorded</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Panics (-99)</div>
      <div class="kpi-value" style="color:var(--red)">{panic_count}</div>
      <div class="kpi-sub">caught safely at FFI boundary</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Shadow Pass Rate</div>
      <div class="kpi-value" style="color:var(--green)">{pass_rate_main}</div>
      <div class="kpi-sub">{pass_rate_sub}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Probation Rollbacks</div>
      <div class="kpi-value" style="color:var(--amber)">{prob_rollbacks}</div>
      <div class="kpi-sub">probation_auto_rollback</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Synthetic Rollbacks</div>
      <div class="kpi-value" style="color:var(--purple)">{synth_rollbacks}</div>
      <div class="kpi-sub">meta_rollback_synthetic</div>
    </div>
  </section>

  <section class="card">
    <h2>Generator Sources (meta_hot_swap)</h2>
    <div class="bar-track" aria-label="Generator sources distribution">
      <div class="bar-seg seg-local" style="width:{p_local:.2}%" title="local_llm: {g_local}"></div>
      <div class="bar-seg seg-sec" style="width:{p_sec:.2}%" title="secondary_llm: {g_sec}"></div>
      <div class="bar-seg seg-tpl" style="width:{p_tpl:.2}%" title="template_fallback: {g_tpl}"></div>
      <div class="bar-seg seg-leg" style="width:{p_leg:.2}%" title="legacy: {g_leg}"></div>
    </div>
    <div class="legend">
      <span><span class="dot seg-local"></span>local_llm: <strong>{g_local}</strong></span>
      <span><span class="dot seg-sec"></span>secondary_llm: <strong>{g_sec}</strong></span>
      <span><span class="dot seg-tpl"></span>template_fallback: <strong>{g_tpl}</strong></span>
      <span><span class="dot seg-leg"></span>legacy: <strong>{g_leg}</strong></span>
    </div>
  </section>

  <section class="card">
    <h2>Inline DAG Routing View</h2>
    <div class="dag-wrap">
      <svg viewBox="0 0 760 190" width="760" height="190" role="img" aria-label="Inline DAG routing diagram">
        <defs>
          <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#8b949e"/>
          </marker>
        </defs>
        <!-- optimizer -->
        <rect x="20" y="65" width="160" height="60" rx="8" fill="#1f2937" stroke="#58a6ff" stroke-width="1.5"/>
        <text x="100" y="92" text-anchor="middle" fill="#e6edf3" font-size="14" font-weight="600">optimizer</text>
        <text x="100" y="112" text-anchor="middle" fill="#8b949e" font-size="12">hits: {dag_opt}</text>

        <!-- edge optimizer -> critique -->
        <line x1="180" y1="95" x2="255" y2="95" stroke="#8b949e" stroke-width="1.5" marker-end="url(#arrow)"/>

        <!-- critique -->
        <rect x="260" y="65" width="160" height="60" rx="8" fill="#1f2937" stroke="#bc8cff" stroke-width="1.5"/>
        <text x="340" y="92" text-anchor="middle" fill="#e6edf3" font-size="14" font-weight="600">critique</text>
        <text x="340" y="112" text-anchor="middle" fill="#8b949e" font-size="12">hits: {dag_crit}</text>

        <!-- edge critique -> synthesize -->
        <path d="M 420 82 C 470 82, 470 48, 525 48" fill="none" stroke="#3fb950" stroke-width="1.8" marker-end="url(#arrow)"/>
        <text x="472" y="42" text-anchor="middle" fill="#3fb950" font-size="11">Optimization</text>

        <!-- synthesize -->
        <rect x="530" y="18" width="205" height="60" rx="8" fill="#132a1c" stroke="#3fb950" stroke-width="1.5"/>
        <text x="632" y="45" text-anchor="middle" fill="#3fb950" font-size="14" font-weight="600">synthesize</text>
        <text x="632" y="65" text-anchor="middle" fill="#e6edf3" font-size="12">{dag_synth} ({synth_pct:.1}%)</text>

        <!-- edge critique -> remediate -->
        <path d="M 420 108 C 470 108, 470 142, 525 142" fill="none" stroke="#d29922" stroke-width="1.8" marker-end="url(#arrow)"/>
        <text x="472" y="158" text-anchor="middle" fill="#d29922" font-size="11">Correction</text>

        <!-- remediate -->
        <rect x="530" y="112" width="205" height="60" rx="8" fill="#2b2111" stroke="#d29922" stroke-width="1.5"/>
        <text x="632" y="139" text-anchor="middle" fill="#d29922" font-size="14" font-weight="600">remediate</text>
        <text x="632" y="159" text-anchor="middle" fill="#e6edf3" font-size="12">{dag_rem} ({rem_pct:.1}%)</text>
      </svg>
    </div>
  </section>

  <section class="card">
    <h2>Cells &amp; MetaGuard State</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>CELL_ID</th>
            <th>ROLE</th>
            <th>VER</th>
            <th>ARCHIVED</th>
            <th>STATUS</th>
            <th class="num">FAILS</th>
            <th>COOLDOWN</th>
            <th>PROBATION</th>
          </tr>
        </thead>
        <tbody>
{cell_rows}        </tbody>
      </table>
    </div>
  </section>

  <section class="card">
    <h2>Event Log (Timeline)</h2>
    <div class="filters" role="toolbar" aria-label="Event filters">
      <button class="filter-btn active" data-filter="all">All</button>
      <button class="filter-btn" data-filter="hotswap">Hot-Swap</button>
      <button class="filter-btn" data-filter="rollback">Rollback</button>
      <button class="filter-btn" data-filter="synthetic">Synthetic</button>
      <button class="filter-btn" data-filter="panic">Panic</button>
      <button class="filter-btn" data-filter="probation">Probation</button>
      <button class="filter-btn" data-filter="cooldown">Cooldown</button>
      <span id="visible-count" class="subtitle" style="margin-left:auto"></span>
    </div>
    <div class="table-wrap">
      <table id="events-table">
        <thead>
          <tr>
            <th class="num">#</th>
            <th>CELL</th>
            <th>ROLE</th>
            <th>INTENT</th>
            <th class="num">DELTA</th>
            <th>SOURCE</th>
            <th>ACTION</th>
          </tr>
        </thead>
        <tbody>
{event_rows}        </tbody>
      </table>
    </div>
  </section>
</div>
<script>
(function() {{
  var buttons = document.querySelectorAll('.filter-btn');
  var rows = document.querySelectorAll('#events-table tbody tr');
  var counter = document.getElementById('visible-count');
  function applyFilter(cat) {{
    var shown = 0;
    rows.forEach(function(row) {{
      var cats = (row.getAttribute('data-cats') || '').split(' ');
      var match = (cat === 'all') || cats.indexOf(cat) !== -1;
      row.style.display = match ? '' : 'none';
      if (match) shown++;
    }});
    if (counter) counter.textContent = 'Showing ' + shown + ' event(s)';
  }}
  buttons.forEach(function(btn) {{
    btn.addEventListener('click', function() {{
      buttons.forEach(function(b) {{ b.classList.remove('active'); }});
      btn.classList.add('active');
      applyFilter(btn.getAttribute('data-filter'));
    }});
  }});
  applyFilter('all');
}})();
</script>
</body>
</html>
"##,
        base_dir = escape_html(&snap.base_dir),
        file_flags = file_flags,
        total_traces = ts.total_traces,
        panic_count = ts.panic_count,
        pass_rate_main = pass_rate_main,
        pass_rate_sub = pass_rate_sub,
        prob_rollbacks = ts.probation_rollback_count,
        synth_rollbacks = ts.synthetic_rollback_count,
        p_local = p_local,
        p_sec = p_sec,
        p_tpl = p_tpl,
        p_leg = p_leg,
        g_local = gs.local_llm,
        g_sec = gs.secondary_llm,
        g_tpl = gs.template_fallback,
        g_leg = gs.legacy,
        dag_opt = snap.dag_stats.optimizer_hits,
        dag_crit = snap.dag_stats.critique_hits,
        dag_synth = snap.dag_stats.synthesize_hits,
        synth_pct = synth_pct,
        dag_rem = snap.dag_stats.remediate_hits,
        rem_pct = rem_pct,
        cell_rows = cell_rows,
        event_rows = event_rows,
    )
}

/// Loads the read-only `.neural_invoke` snapshot and writes a standalone static HTML report
/// atomically (`.tmp -> fs::rename`) to `output_path`.
pub fn export_html_report(dir: &Path, output_path: &Path) -> Result<PathBuf, String> {
    let snap = load_snapshot(dir)?;
    let html = render_html_report(&snap);

    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "Failed to create report directory {}: {e}",
                    parent.display()
                )
            })?;
        }
    }

    let mut tmp_os = output_path.as_os_str().to_os_string();
    tmp_os.push(".tmp");
    let tmp_path = PathBuf::from(tmp_os);
    {
        let mut file = fs::File::create(&tmp_path).map_err(|e| {
            format!("Failed to create temp HTML report {}: {e}", tmp_path.display())
        })?;
        file.write_all(html.as_bytes()).map_err(|e| {
            format!("Failed to write temp HTML report {}: {e}", tmp_path.display())
        })?;
        file.sync_all().map_err(|e| {
            format!("Failed to sync temp HTML report {}: {e}", tmp_path.display())
        })?;
    }

    fs::rename(&tmp_path, output_path).map_err(|e| {
        format!(
            "Failed to move HTML report {} -> {}: {e}",
            tmp_path.display(),
            output_path.display()
        )
    })?;

    Ok(output_path.to_path_buf())
}

fn format_action_cell(action: &str) -> String {
    if action.chars().count() <= ACTION_COLLAPSE_THRESHOLD {
        return escape_html(action);
    }
    let mut preview: String = action.chars().take(ACTION_SUMMARY_MAX_CHARS).collect();
    preview.push('…');
    format!(
        "<details class=\"action-details\"><summary>{}</summary><pre class=\"action-full\">{}</pre></details>",
        escape_html(&preview),
        escape_html(action)
    )
}

fn infer_intent(action: &str) -> &'static str {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::observe::{
        CellObservability, DagRoutingStats, GeneratorSourceCounts, TraceSummary,
    };
    use crate::signal::Trace;

    #[test]
    fn test_render_html_report_empty_and_synthetic_snapshot() {
        // 1. Empty snapshot renders cleanly without panicking.
        let empty = ObserveSnapshot {
            base_dir: ".neural_invoke".to_string(),
            memory_present: false,
            meta_guard_present: false,
            traces_present: false,
            cells: Vec::new(),
            trace_summary: TraceSummary::default(),
            dag_stats: DagRoutingStats::default(),
            traces: Vec::new(),
        };
        let empty_html = render_html_report(&empty);
        assert!(empty_html.contains("<!DOCTYPE html>"));
        assert!(empty_html.contains("no real attempts"));
        assert!(empty_html.contains("No cells found"));
        assert!(empty_html.contains("No trace events recorded"));

        // 2. Populated synthetic snapshot renders KPIs, generator_sources, SVG DAG, and filter buttons.
        let snap = ObserveSnapshot {
            base_dir: ".neural_invoke".to_string(),
            memory_present: true,
            meta_guard_present: true,
            traces_present: true,
            cells: vec![CellObservability {
                id: "cell_opt001".to_string(),
                role: "optimizer".to_string(),
                version: 5,
                archived_versions: vec![1, 2, 3, 4],
                invocations: 42,
                failures: 1,
                guard_status: CellGuardStatus::Quarantine,
                consecutive_failures: 3,
                cooldown_remaining_secs: 15,
                llm_skip_remaining: 2,
                probation_summary: Some("v5 (rollback->v4, rem=3, panics=0/2)".to_string()),
            }],
            trace_summary: TraceSummary {
                total_traces: 12,
                panic_count: 2,
                hot_swap_count: 3,
                meta_rollback_count: 1,
                synthetic_rollback_count: 2,
                probation_rollback_count: 1,
                cooldown_skip_count: 1,
                generator_sources: GeneratorSourceCounts {
                    local_llm: 2,
                    secondary_llm: 0,
                    template_fallback: 1,
                    legacy: 0,
                },
            },
            dag_stats: DagRoutingStats {
                optimizer_hits: 5,
                critique_hits: 5,
                synthesize_hits: 3,
                remediate_hits: 2,
            },
            traces: vec![
                Trace::new("cell_opt001", "optimizer:meta_hot_swap(v4->v5,source=local_llm)", 0.10),
                Trace::new("cell_opt001", "optimizer:panic(-99): oob", -0.40),
            ],
        };

        let html = render_html_report(&snap);
        assert!(html.contains("75.0%"));
        assert!(html.contains("local_llm: <strong>2</strong>"));
        assert!(html.contains("template_fallback: <strong>1</strong>"));
        assert!(html.contains("v1..v4 (4)"));
        assert!(html.contains("Quarantine"));
        assert!(html.contains("<svg"));
        assert!(html.contains("3 (60.0%)"));
        assert!(html.contains("2 (40.0%)"));
        for btn in ["All", "Hot-Swap", "Rollback", "Synthetic", "Panic", "Probation"] {
            assert!(html.contains(&format!(">{btn}</button>")), "missing button {btn}");
        }
    }

    #[test]
    fn test_render_html_report_escapes_xss_characters() {
        let snap = ObserveSnapshot {
            base_dir: "<dir>\"test\"".to_string(),
            memory_present: true,
            meta_guard_present: true,
            traces_present: true,
            cells: vec![CellObservability {
                id: "cell_xss".to_string(),
                role: "<img src=x onerror=alert('1')>".to_string(),
                version: 1,
                archived_versions: vec![],
                invocations: 1,
                failures: 0,
                guard_status: CellGuardStatus::Active,
                consecutive_failures: 0,
                cooldown_remaining_secs: 0,
                llm_skip_remaining: 0,
                probation_summary: None,
            }],
            trace_summary: TraceSummary {
                total_traces: 1,
                ..TraceSummary::default()
            },
            dag_stats: DagRoutingStats::default(),
            traces: vec![Trace::new(
                "cell_xss",
                "probe:panic(-99): <script>alert(\"xss\")</script> & 'quote'",
                -0.40,
            )],
        };

        let html = render_html_report(&snap);
        assert!(
            !html.contains("<script>alert"),
            "raw <script> tag must never appear in HTML report"
        );
        assert!(
            !html.contains("<img src=x"),
            "raw <img> tag must never appear in HTML report"
        );
        assert!(html.contains("&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt; &amp; &#39;quote&#39;"));
        assert!(html.contains("&lt;img src=x onerror=alert(&#39;1&#39;)&gt;"));
    }

    #[test]
    fn test_render_html_report_collapses_long_actions_with_details() {
        let short_action = "optimizer:meta_hot_swap(v1->v2,source=local_llm)";
        let long_action = format!(
            "faulty_probe[synthetic_test]:meta_rollback(kept=v50,rejected=v51): {} <script>\"bad\"</script>",
            "case 0: caught panic (-99); ".repeat(10)
        );
        assert!(short_action.chars().count() <= ACTION_COLLAPSE_THRESHOLD);
        assert!(long_action.chars().count() > ACTION_COLLAPSE_THRESHOLD);

        // Short action renders directly without <details>.
        let short_rendered = format_action_cell(short_action);
        assert!(!short_rendered.contains("<details"));
        assert_eq!(short_rendered, escape_html(short_action));

        // Long action wraps in <details><summary>...</summary><pre>...</pre></details> with full escaped text.
        let snap = ObserveSnapshot {
            base_dir: ".neural_invoke".to_string(),
            memory_present: true,
            meta_guard_present: true,
            traces_present: true,
            cells: Vec::new(),
            trace_summary: TraceSummary {
                total_traces: 2,
                ..TraceSummary::default()
            },
            dag_stats: DagRoutingStats::default(),
            traces: vec![
                Trace::new("cell_short", short_action, 0.10),
                Trace::new("cell_long", long_action.clone(), -0.05),
            ],
        };

        let html = render_html_report(&snap);
        assert!(html.contains("<details class=\"action-details\"><summary>"));
        assert!(html.contains("<pre class=\"action-full\">"));
        assert!(html.contains(&escape_html(&long_action)));
        assert!(!html.contains("<script>\"bad\"</script>"));
    }
}
