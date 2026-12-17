use crate::{DashboardState, DemoSession};
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::Duration;

pub const DEFAULT_GUI_PORT: u16 = 8090;

enum WorkerCmd {
    Step,
    RunAll,
    Reset,
}

/// Starts the zero-dependency local HTTP GUI server on `127.0.0.1:<port>`.
pub fn serve_gui(backends_dir: PathBuf, runtime_dir: PathBuf, port: u16) -> Result<(), String> {
    let initial_session = DemoSession::new(backends_dir.clone(), runtime_dir.clone(), true)?;
    let shared_state = Arc::new(Mutex::new(initial_session.state.clone()));

    let (tx, rx) = mpsc::channel::<WorkerCmd>();
    let worker_state = Arc::clone(&shared_state);
    let worker_backends = backends_dir.clone();
    let worker_runtime = runtime_dir.clone();

    // Dedicated single-threaded worker owns `DemoSession` (and `NeuralRuntime` / `.so` cache),
    // publishing live `DashboardState` snapshots after every transition.
    thread::spawn(move || {
        let mut session = initial_session;
        while let Ok(cmd) = rx.recv() {
            match cmd {
                WorkerCmd::Reset => {
                    {
                        if let Ok(mut s) = worker_state.lock() {
                            s.running = true;
                            s.error = None;
                        }
                    }
                    match DemoSession::new(worker_backends.clone(), worker_runtime.clone(), true) {
                        Ok(fresh) => {
                            session = fresh;
                            if let Ok(mut s) = worker_state.lock() {
                                *s = session.state.clone();
                                s.running = false;
                            }
                        }
                        Err(err) => {
                            if let Ok(mut s) = worker_state.lock() {
                                s.running = false;
                                s.error = Some(err);
                            }
                        }
                    }
                }
                WorkerCmd::Step => {
                    if let Ok(mut s) = worker_state.lock() {
                        s.running = true;
                        s.error = None;
                    }
                    let res = session.step_next_round(true, true, |snap| {
                        if let Ok(mut s) = worker_state.lock() {
                            *s = snap.clone();
                            s.running = true;
                        }
                    });
                    if let Ok(mut s) = worker_state.lock() {
                        *s = session.state.clone();
                        s.running = false;
                        if let Err(err) = res {
                            s.error = Some(err);
                        }
                    }
                }
                WorkerCmd::RunAll => {
                    if let Ok(mut s) = worker_state.lock() {
                        s.running = true;
                        s.error = None;
                    }
                    let mut run_err: Option<String> = None;
                    loop {
                        match session.step_next_round(true, true, |snap| {
                            if let Ok(mut s) = worker_state.lock() {
                                *s = snap.clone();
                                s.running = true;
                            }
                        }) {
                            Ok(true) => {
                                thread::sleep(Duration::from_millis(280));
                            }
                            Ok(false) => break,
                            Err(err) => {
                                run_err = Some(err);
                                break;
                            }
                        }
                    }
                    if let Ok(mut s) = worker_state.lock() {
                        *s = session.state.clone();
                        s.running = false;
                        s.error = run_err;
                    }
                }
            }
        }
    });

    let addr = format!("127.0.0.1:{port}");
    let listener =
        TcpListener::bind(&addr).map_err(|e| format!("Failed to bind GUI server on {addr}: {e}"))?;

    println!("=== neural-api-demo Live GUI ===");
    println!("  URL      : http://{addr}");
    println!("  Backends : {}", backends_dir.display());
    println!("  Runtime  : {}", runtime_dir.display());
    println!("  Avaa osoite selaimessa (Ctrl+C lopettaa).\n");

    for stream in listener.incoming() {
        let Ok(mut stream) = stream else {
            continue;
        };
        handle_connection(&mut stream, &shared_state, &tx);
    }

    Ok(())
}

fn handle_connection(
    stream: &mut TcpStream,
    shared_state: &Arc<Mutex<DashboardState>>,
    tx: &mpsc::Sender<WorkerCmd>,
) {
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).is_err() {
        return;
    }
    // Drain headers
    let mut header_line = String::new();
    while let Ok(n) = reader.read_line(&mut header_line) {
        if n == 0 || header_line == "\r\n" || header_line == "\n" {
            break;
        }
        header_line.clear();
    }

    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let raw_path = parts.next().unwrap_or("/");
    let path = raw_path.split('?').next().unwrap_or("/");

    match (method, path) {
        ("GET", "/") | ("GET", "/index.html") => {
            write_response(stream, "200 OK", "text/html; charset=utf-8", INDEX_HTML.as_bytes());
        }
        ("GET", "/api/state") => {
            let body = match shared_state.lock() {
                Ok(guard) => serde_json::to_string(&*guard).unwrap_or_else(|_| "{}".to_string()),
                Err(_) => "{}".to_string(),
            };
            write_response(stream, "200 OK", "application/json; charset=utf-8", body.as_bytes());
        }
        ("POST", "/api/step") => {
            let busy = shared_state.lock().map(|s| s.running).unwrap_or(false);
            if !busy {
                let _ = tx.send(WorkerCmd::Step);
            }
            write_response(
                stream,
                "202 Accepted",
                "application/json; charset=utf-8",
                br#"{"ok":true}"#,
            );
        }
        ("POST", "/api/run-all") => {
            let busy = shared_state.lock().map(|s| s.running).unwrap_or(false);
            if !busy {
                let _ = tx.send(WorkerCmd::RunAll);
            }
            write_response(
                stream,
                "202 Accepted",
                "application/json; charset=utf-8",
                br#"{"ok":true}"#,
            );
        }
        ("POST", "/api/reset") => {
            let busy = shared_state.lock().map(|s| s.running).unwrap_or(false);
            if !busy {
                let _ = tx.send(WorkerCmd::Reset);
            }
            write_response(
                stream,
                "202 Accepted",
                "application/json; charset=utf-8",
                br#"{"ok":true}"#,
            );
        }
        _ => {
            write_response(
                stream,
                "404 Not Found",
                "text/plain; charset=utf-8",
                b"Not Found",
            );
        }
    }
}

fn write_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &[u8]) {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

const INDEX_HTML: &str = r##"<!DOCTYPE html>
<html lang="fi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>neural-api-demo · Live Self-Healing Dashboard</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #131a27;
    --panel-2: #192233;
    --border: #263248;
    --text: #e6edf7;
    --muted: #8ea0bc;
    --green: #22c55e;
    --green-bg: rgba(34, 197, 94, 0.14);
    --red: #ef4444;
    --red-bg: rgba(239, 68, 68, 0.16);
    --amber: #f59e0b;
    --amber-bg: rgba(245, 158, 11, 0.16);
    --blue: #38bdf8;
    --blue-bg: rgba(56, 189, 248, 0.14);
    --purple: #a78bfa;
    --purple-bg: rgba(167, 139, 250, 0.14);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    line-height: 1.45;
  }
  .wrap {
    max-width: 1320px;
    margin: 0 auto;
    padding: 20px 22px 32px;
  }
  .topbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px 20px;
    margin-bottom: 16px;
  }
  .title-block h1 {
    margin: 0;
    font-size: 20px;
    font-weight: 700;
    letter-spacing: -0.01em;
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .title-block .sub {
    color: var(--muted);
    font-size: 13px;
    margin-top: 2px;
  }
  .controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
  }
  button {
    border: 1px solid var(--border);
    background: var(--panel-2);
    color: var(--text);
    font-weight: 600;
    font-size: 13px;
    padding: 9px 15px;
    border-radius: 9px;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  button:hover:not(:disabled) {
    border-color: var(--blue);
    transform: translateY(-1px);
  }
  button:disabled {
    opacity: 0.45;
    cursor: not-allowed;
  }
  button.primary {
    background: #1d4ed8;
    border-color: #3b82f6;
    color: #fff;
  }
  button.primary:hover:not(:disabled) {
    background: #2563eb;
  }
  button.step {
    background: #0f766e;
    border-color: #14b8a6;
    color: #fff;
  }
  button.step:hover:not(:disabled) {
    background: #0d9488;
  }
  .meta-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 12px;
    margin-bottom: 16px;
  }
  .kpi {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px 15px;
  }
  .kpi .k {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
  }
  .kpi .v {
    font-size: 18px;
    font-weight: 700;
    margin-top: 4px;
    font-variant-numeric: tabular-nums;
  }
  .section-title {
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
    margin: 0 0 10px 2px;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .pipeline-box {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 14px 16px;
    margin-bottom: 16px;
  }
  .pipeline {
    display: flex;
    align-items: stretch;
    gap: 8px;
    overflow-x: auto;
    padding-bottom: 2px;
  }
  .pstep {
    flex: 1 1 0;
    min-width: 148px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
    transition: all 0.2s ease;
  }
  .pstep .pname {
    font-size: 12px;
    font-weight: 700;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .pstep .pdet {
    font-size: 11px;
    color: var(--muted);
    margin-top: 4px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .pstep.panic {
    border-color: var(--red);
    background: var(--red-bg);
  }
  .pstep.panic .pname { color: #fca5a5; }
  .pstep.active {
    border-color: var(--amber);
    background: var(--amber-bg);
    box-shadow: 0 0 0 1px rgba(245, 158, 11, 0.35);
    animation: pulse 1.1s infinite;
  }
  .pstep.active .pname { color: #fcd34d; }
  .pstep.done {
    border-color: var(--green);
    background: var(--green-bg);
  }
  .pstep.done .pname { color: #86efac; }
  .parrow {
    display: flex;
    align-items: center;
    color: var(--muted);
    font-weight: 700;
    font-size: 15px;
    user-select: none;
  }
  @keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.72; }
  }
  .cards {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 16px;
  }
  @media (max-width: 980px) {
    .cards { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
  }
  .card.status-hot { border-color: rgba(34, 197, 94, 0.5); }
  .card.status-panic {
    border-color: var(--red);
    box-shadow: 0 0 0 1px rgba(239, 68, 68, 0.35);
  }
  .card.status-healing, .card.status-healed {
    border-color: var(--amber);
    box-shadow: 0 0 0 1px rgba(245, 158, 11, 0.3);
  }
  .card-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .api-name {
    font-size: 16px;
    font-weight: 700;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .file-name {
    font-size: 12px;
    color: var(--muted);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 11px;
    font-weight: 700;
    padding: 4px 9px;
    border-radius: 999px;
    white-space: nowrap;
  }
  .pill.idle { background: rgba(142, 160, 188, 0.14); color: var(--muted); }
  .pill.hot { background: var(--green-bg); color: #86efac; }
  .pill.panic { background: var(--red-bg); color: #fca5a5; }
  .pill.healing, .pill.healed { background: var(--amber-bg); color: #fcd34d; }
  .pill.src-llm { background: var(--purple-bg); color: #ddd6fe; }
  .pill.src-fallback { background: var(--blue-bg); color: #bae6fd; }
  .lat-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12px;
    color: var(--muted);
  }
  .lat-badge {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    color: var(--text);
    font-weight: 600;
  }
  .code-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
    margin-bottom: 4px;
  }
  pre {
    margin: 0;
    background: #0a0e16;
    border: 1px solid #1f2a3d;
    border-radius: 9px;
    padding: 10px 11px;
    font-size: 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    overflow-x: auto;
    white-space: pre-wrap;
    word-break: break-word;
    min-height: 76px;
    color: #dbeafe;
  }
  pre.out-ok {
    color: #bbf7d0;
    border-color: rgba(34, 197, 94, 0.25);
  }
  pre.out-empty {
    color: var(--muted);
  }
  .log-box {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 14px 16px;
  }
  .log-list {
    max-height: 260px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .log-row {
    display: grid;
    grid-template-columns: 54px 68px 1fr auto;
    align-items: center;
    gap: 10px;
    background: var(--panel-2);
    border: 1px solid #222d42;
    border-radius: 8px;
    padding: 7px 10px;
    font-size: 12.5px;
  }
  .log-row.lvl-panic { border-color: rgba(239, 68, 68, 0.55); background: rgba(239, 68, 68, 0.09); }
  .log-row.lvl-swap { border-color: rgba(245, 158, 11, 0.55); background: rgba(245, 158, 11, 0.09); }
  .log-row.lvl-heal { border-color: rgba(34, 197, 94, 0.45); background: rgba(34, 197, 94, 0.08); }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .err-banner {
    background: var(--red-bg);
    border: 1px solid var(--red);
    color: #fecaca;
    padding: 10px 14px;
    border-radius: 10px;
    margin-bottom: 14px;
    display: none;
    font-size: 13px;
  }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="title-block">
      <h1>neural-api-demo <span class="pill src-fallback mono" id="rolePill">product_quote_normalizer</span></h1>
      <div class="sub">1 Intent → 3 muuttuvaa backend-APIa (6 kierrosta · 18 paikallista JSON-tiedostoa)</div>
    </div>
    <div class="controls">
      <button id="btnRunAll" class="primary" onclick="postAction('/api/run-all')">▶ Aja kaikki</button>
      <button id="btnStep" class="step" onclick="postAction('/api/step')">⏭ Seuraava kierros</button>
      <button id="btnReset" onclick="postAction('/api/reset')">↺ Resetoi</button>
    </div>
  </div>

  <div id="errBanner" class="err-banner"></div>

  <div class="meta-strip">
    <div class="kpi">
      <div class="k">Kierros</div>
      <div class="v" id="kpiRound">0 / 6</div>
    </div>
    <div class="kpi">
      <div class="k">Solun versio</div>
      <div class="v mono" id="kpiVersion">v1</div>
    </div>
    <div class="kpi">
      <div class="k">MetaGuard</div>
      <div class="v" id="kpiGuard" style="font-size:15px;">Active</div>
    </div>
    <div class="kpi">
      <div class="k">Paniikit (-99)</div>
      <div class="v" id="kpiPanics">0</div>
    </div>
    <div class="kpi">
      <div class="k">Hot-Swapit / Lähde</div>
      <div class="v" id="kpiSwaps" style="font-size:15px;">0 · —</div>
    </div>
  </div>

  <div class="pipeline-box">
    <div class="section-title">
      <span>Itseparannuksen putki (Self-Heal Pipeline)</span>
      <span class="mono" id="cellIdLabel" style="font-weight:500;"></span>
    </div>
    <div class="pipeline" id="pipeline"></div>
  </div>

  <div class="section-title">
    <span>3 rinnakkaista Backend-APIa (sama 1 Intent)</span>
    <span id="runningLabel" style="color:var(--amber);"></span>
  </div>
  <div class="cards" id="cards"></div>

  <div class="log-box">
    <div class="section-title">
      <span>Tiivis tapahtumaloki (aikajärjestyksessä)</span>
      <span id="logCount" class="mono">0 tapahtumaa</span>
    </div>
    <div class="log-list" id="logList"></div>
  </div>
</div>

<script>
let pollTimer = null;

function esc(s) {
  return String(s ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;');
}

function statusPill(st, ver) {
  if (st === 'hot') return `<span class="pill hot">🟢 Hot Path · v${ver}</span>`;
  if (st === 'panic') return `<span class="pill panic">🔴 Paniikki -99</span>`;
  if (st === 'healing') return `<span class="pill healing">🟡 Korjataan...</span>`;
  if (st === 'healed') return `<span class="pill healed">🟡 Healed → v${ver}</span>`;
  return `<span class="pill idle">⚪ Valmis</span>`;
}

function sourcePill(src) {
  if (!src) return '';
  const cls = src.includes('llm') ? 'src-llm' : 'src-fallback';
  return `<span class="pill ${cls} mono">${esc(src)}</span>`;
}

function render(s) {
  document.getElementById('rolePill').textContent = s.role;
  document.getElementById('cellIdLabel').textContent = s.cell_id;
  document.getElementById('kpiRound').textContent = `${s.current_round} / ${s.total_rounds}`;
  document.getElementById('kpiVersion').textContent =
    s.current_version > s.initial_version
      ? `v${s.initial_version} → v${s.current_version}`
      : `v${s.current_version}`;
  document.getElementById('kpiGuard').textContent = s.meta_guard_status;
  document.getElementById('kpiPanics').textContent = String(s.panics_caught);
  document.getElementById('kpiSwaps').innerHTML =
    `${s.hot_swaps} &nbsp; ${sourcePill(s.last_generator_source) || '<span style="color:var(--muted)">—</span>'}`;

  const errEl = document.getElementById('errBanner');
  if (s.error) {
    errEl.style.display = 'block';
    errEl.textContent = 'Virhe: ' + s.error;
  } else {
    errEl.style.display = 'none';
  }

  const finished = s.current_round >= s.total_rounds;
  document.getElementById('btnRunAll').disabled = s.running || finished;
  document.getElementById('btnStep').disabled = s.running || finished;
  document.getElementById('btnReset').disabled = s.running;
  document.getElementById('runningLabel').textContent = s.running ? '⏳ Suoritetaan...' : '';

  // Self-Heal Pipeline
  const pHtml = s.pipeline.map((step, i) => {
    const arrow = i < s.pipeline.length - 1 ? '<div class="parrow">→</div>' : '';
    return `
      <div class="pstep ${esc(step.state)}">
        <div class="pname">${esc(step.label)}</div>
        <div class="pdet" title="${esc(step.detail)}">${esc(step.detail)}</div>
      </div>${arrow}`;
  }).join('');
  document.getElementById('pipeline').innerHTML = pHtml;

  // 3 API Cards
  const cHtml = s.cards.map(c => {
    const lat = c.latency_us != null ? `${c.latency_us.toFixed(2)} µs` : '—';
    const raw = c.raw_input ? esc(c.raw_input) : '// Odottaa kierrosta...';
    const out = c.normalized_output
      ? esc(JSON.stringify(c.normalized_output, null, 2))
      : (c.status === 'panic' ? '// PANIC (-99) siepattu' : '// —');
    const outCls = c.normalized_output ? 'out-ok' : 'out-empty';
    return `
      <div class="card status-${esc(c.status)}">
        <div class="card-head">
          <div>
            <div class="api-name">${esc(c.backend)}</div>
            <div class="file-name">${esc(c.file)}</div>
          </div>
          ${statusPill(c.status, c.cell_version)}
        </div>
        <div class="lat-row">
          <span>${esc(c.note)}</span>
          <span class="lat-badge">c_abi: ${lat}</span>
        </div>
        <div>
          <div class="code-label">Raaka tiedostosyöte</div>
          <pre>${raw}</pre>
        </div>
        <div>
          <div class="code-label">Normalisoitu tulos (1 Intent)</div>
          <pre class="${outCls}">${out}</pre>
        </div>
      </div>`;
  }).join('');
  document.getElementById('cards').innerHTML = cHtml;

  // Event Log
  document.getElementById('logCount').textContent = `${s.events.length} tapahtumaa`;
  const logEl = document.getElementById('logList');
  logEl.innerHTML = s.events.map(ev => `
    <div class="log-row lvl-${esc(ev.level)}">
      <span class="mono" style="color:var(--muted);">R${ev.round}</span>
      <span class="mono" style="font-weight:700;">${esc(ev.backend)}</span>
      <span>${esc(ev.message)}</span>
      <div>${sourcePill(ev.generator_source)}</div>
    </div>`).join('');
  logEl.scrollTop = logEl.scrollHeight;
}

async function fetchState() {
  try {
    const r = await fetch('/api/state', { cache: 'no-store' });
    const data = await r.json();
    render(data);
    if (data.running) {
      schedulePoll(160);
    } else {
      schedulePoll(1200);
    }
  } catch (e) {
    schedulePoll(1500);
  }
}

function schedulePoll(ms) {
  if (pollTimer) clearTimeout(pollTimer);
  pollTimer = setTimeout(fetchState, ms);
}

async function postAction(endpoint) {
  document.getElementById('btnRunAll').disabled = true;
  document.getElementById('btnStep').disabled = true;
  document.getElementById('btnReset').disabled = true;
  await fetch(endpoint, { method: 'POST' });
  schedulePoll(120);
}

fetchState();
</script>
</body>
</html>
"##;
