use neural_api_demo::gui::{serve_gui, DEFAULT_GUI_PORT};
use neural_api_demo::run_evolving_api_demo;
use neural_invoke::observe::{inspect_dir, DEFAULT_RECENT_LIMIT};
use neural_invoke::report::{export_html_report, DEFAULT_REPORT_FILENAME};
use std::fs;
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();

    let mut runtime_dir = PathBuf::from(".neural_api_demo");
    let mut backends_dir = PathBuf::from("backends");
    let mut limit = DEFAULT_RECENT_LIMIT;
    let mut export_html_path: Option<Option<PathBuf>> = None;
    let mut inspect = false;
    let mut reset = false;
    let mut gui_mode = false;
    let mut port = DEFAULT_GUI_PORT;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dir" if i + 1 < args.len() => {
                runtime_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--backends" if i + 1 < args.len() => {
                backends_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--port" if i + 1 < args.len() => {
                if let Ok(p) = args[i + 1].parse::<u16>() {
                    port = p;
                }
                i += 2;
            }
            "--limit" if i + 1 < args.len() => {
                if let Ok(n) = args[i + 1].parse::<usize>() {
                    limit = n;
                }
                i += 2;
            }
            "--gui" | "--web" | "--serve" => {
                gui_mode = true;
                i += 1;
            }
            "--inspect" | "--status" => {
                inspect = true;
                i += 1;
            }
            "--export-html" => {
                if i + 1 < args.len() && !args[i + 1].starts_with("--") {
                    export_html_path = Some(Some(PathBuf::from(&args[i + 1])));
                    i += 2;
                } else {
                    export_html_path = Some(None);
                    i += 1;
                }
            }
            "--reset" => {
                reset = true;
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    if gui_mode {
        if let Err(err) = serve_gui(backends_dir, runtime_dir, port) {
            eprintln!("[ERROR] {err}");
            std::process::exit(1);
        }
        return;
    }

    if let Some(opt_out) = export_html_path {
        let target = opt_out.unwrap_or_else(|| runtime_dir.join(DEFAULT_REPORT_FILENAME));
        match export_html_report(&runtime_dir, &target) {
            Ok(written) => {
                println!(
                    "Exported static HTML observability report to {}",
                    written.display()
                );
                return;
            }
            Err(err) => {
                eprintln!("[ERROR] {err}");
                std::process::exit(1);
            }
        }
    }

    if inspect {
        match inspect_dir(&runtime_dir, limit) {
            Ok(report) => {
                print!("{report}");
                return;
            }
            Err(err) => {
                eprintln!("[ERROR] {err}");
                std::process::exit(1);
            }
        }
    }

    if reset && runtime_dir.exists() {
        if let Err(e) = fs::remove_dir_all(&runtime_dir) {
            eprintln!("[ERROR] Failed to reset {}: {e}", runtime_dir.display());
            std::process::exit(1);
        }
    }

    if let Err(err) = run_evolving_api_demo(&backends_dir, &runtime_dir, true) {
        eprintln!("\n[ERROR] {err}");
        std::process::exit(1);
    }
}
