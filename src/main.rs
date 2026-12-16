use neural_invoke::NeuralRuntime;
use serde_json::json;

fn main() {
    if let Err(err) = run_demo() {
        eprintln!("\n[ERROR] {err}");
        eprintln!(
            "Hint: Ensure local llama-server is running at http://127.0.0.1:8080/v1/chat/completions"
        );
        std::process::exit(1);
    }
}

fn run_demo() -> Result<(), String> {
    let mut engine = NeuralRuntime::new(".neural_invoke")?;

    println!("=== neural-invoke v0.1 CLI Demo ===\n");

    // 1. Cold Path: synthesize & compile a new cell
    let stats_intent = "Compute the mean and population standard deviation of a numeric vector";
    let stats_sig = "{ values: number[] } -> { mean: number, std: number }";
    let input_1 = json!({ "values": [10.0, 20.0, 30.0, 40.0, 50.0] });

    println!("[1/3] Invoking cell (Cold Path expected on first run)...");
    let cold = engine.invoke(stats_intent, stats_sig, &input_1)?;
    println!(
        "  cell_id : {}\n  version : v{}\n  path    : {:?}\n  c_abi   : {} µs\n  total   : {:.2?}\n  output  : {}\n",
        cold.cell_id,
        cold.version,
        cold.path,
        cold.exec_elapsed.as_micros(),
        cold.elapsed,
        cold.output
    );

    // 2. Hot Path: reuse cached in-memory Library handle (microsecond-level execution)
    let input_2 = json!({ "values": [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0] });
    println!("[2/3] Invoking same cell again (Hot Path via in-memory Library cache)...");
    let hot = engine.invoke(stats_intent, stats_sig, &input_2)?;
    println!(
        "  cell_id : {}\n  version : v{}\n  path    : {:?}\n  c_abi   : {} µs ({:.2?})\n  total   : {} µs ({:.2?})\n  output  : {}",
        hot.cell_id,
        hot.version,
        hot.path,
        hot.exec_elapsed.as_micros(),
        hot.exec_elapsed,
        hot.elapsed.as_micros(),
        hot.elapsed,
        hot.output
    );

    if hot.elapsed.as_nanos() > 0 {
        let speedup = cold.elapsed.as_secs_f64() / hot.elapsed.as_secs_f64();
        println!("  speedup : {:.1}x faster than Cold Path\n", speedup);
    } else {
        println!();
    }

    // 3. Self-Healing: seed a deliberately panicking cell and watch runtime catch -99 and repair it
    let safe_div_intent =
        "Return the first element of values divided by divisor; if values is empty or divisor is 0, return { \"result\": 0.0, \"warning\": \"...\" } without panicking";
    let safe_div_sig = "{ values: number[], divisor: number } -> { result: number, warning?: string }";

    let faulty_source = r#"use serde_json::{json, Value};

pub fn run(input: Value) -> Result<Value, String> {
    let vals = input["values"].as_array().unwrap();
    let first = vals[0].as_f64().unwrap();
    let divisor = input["divisor"].as_f64().unwrap();
    Ok(json!({ "result": first / divisor }))
}
"#;

    println!("[3/3] Demonstrating Self-Healing (seeding faulty cell that panics on empty values)...");
    let seeded = engine.seed_cell_source(safe_div_intent, safe_div_sig, faulty_source)?;
    println!("  seeded  : {} (v{})", seeded.id, seeded.version);

    let edge_input = json!({ "values": [], "divisor": 0.0 });
    let healed = engine.invoke(safe_div_intent, safe_div_sig, &edge_input)?;
    println!(
        "  cell_id : {}\n  version : v{} (repaired from v{})\n  path    : {:?}\n  c_abi   : {} µs\n  total   : {:.2?}\n  output  : {}",
        healed.cell_id,
        healed.version,
        seeded.version,
        healed.path,
        healed.exec_elapsed.as_micros(),
        healed.elapsed,
        healed.output
    );

    engine.flush_memory()?;
    Ok(())
}
