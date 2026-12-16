use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

pub const MAX_ERROR_HISTORY: usize = 5;
pub const MAX_ERROR_MESSAGE_BYTES: usize = 4096;
pub const MAX_INPUT_SAMPLE_BYTES: usize = 1024;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ErrorPhase {
    Compile,
    Runtime,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErrorEntry {
    pub phase: ErrorPhase,
    pub code: i32,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_sample: Option<String>,
}

impl ErrorEntry {
    pub fn compile(code: i32, message: &str) -> Self {
        Self {
            phase: ErrorPhase::Compile,
            code,
            message: truncate_utf8(message, MAX_ERROR_MESSAGE_BYTES),
            input_sample: None,
        }
    }

    pub fn runtime(code: i32, message: &str, input_json: &str) -> Self {
        Self {
            phase: ErrorPhase::Runtime,
            code,
            message: truncate_utf8(message, MAX_ERROR_MESSAGE_BYTES),
            input_sample: Some(truncate_utf8(input_json, MAX_INPUT_SAMPLE_BYTES)),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CellRecord {
    pub id: String,
    pub intent: String,
    pub signature: String,
    pub source_code: String,
    pub so_path: String,
    pub version: u32,
    pub invocations: u64,
    pub failures: u64,
    pub error_history: Vec<ErrorEntry>,
    pub next_cells: HashMap<String, u64>,
}

impl CellRecord {
    pub fn push_error(&mut self, entry: ErrorEntry) {
        push_bounded_error(&mut self.error_history, entry);
    }
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct MemorySnapshot {
    cells: HashMap<String, CellRecord>,
}

#[derive(Debug)]
pub struct NeuronMemory {
    path: PathBuf,
    cells: HashMap<String, CellRecord>,
    dirty: bool,
}

impl NeuronMemory {
    /// Computes deterministic cell_id per SPEC.md §3:
    /// `cell_id = "cell_" + hex(sha256(trim(intent) + "::" + trim(signature)))[0..16]`
    pub fn compute_cell_id(intent: &str, signature: &str) -> String {
        let mut hasher = Sha256::new();
        hasher.update(intent.trim().as_bytes());
        hasher.update(b"::");
        hasher.update(signature.trim().as_bytes());
        let digest = hasher.finalize();

        let mut hex = String::with_capacity(16);
        for byte in &digest[..8] {
            hex.push_str(&format!("{byte:02x}"));
        }
        format!("cell_{hex}")
    }

    pub fn load(path: impl Into<PathBuf>) -> Result<Self, String> {
        let path = path.into();
        if !path.exists() {
            return Ok(Self {
                path,
                cells: HashMap::new(),
                dirty: false,
            });
        }

        let raw = fs::read_to_string(&path)
            .map_err(|e| format!("Failed to read memory file {}: {e}", path.display()))?;
        let snapshot: MemorySnapshot = serde_json::from_str(&raw)
            .map_err(|e| format!("Failed to parse memory file {}: {e}", path.display()))?;

        Ok(Self {
            path,
            cells: snapshot.cells,
            dirty: false,
        })
    }

    /// Atomically persists memory.json via a sibling `.tmp` file and `fs::rename`.
    pub fn save(&mut self) -> Result<(), String> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "Failed to create memory directory {}: {e}",
                    parent.display()
                )
            })?;
        }

        let snapshot = MemorySnapshot {
            cells: self.cells.clone(),
        };
        let json = serde_json::to_string_pretty(&snapshot)
            .map_err(|e| format!("Failed to serialize memory snapshot: {e}"))?;

        let tmp_path = temp_path_for(&self.path);
        {
            let mut file = fs::File::create(&tmp_path).map_err(|e| {
                format!("Failed to create temp memory file {}: {e}", tmp_path.display())
            })?;
            file.write_all(json.as_bytes()).map_err(|e| {
                format!("Failed to write temp memory file {}: {e}", tmp_path.display())
            })?;
            file.sync_all().map_err(|e| {
                format!("Failed to sync temp memory file {}: {e}", tmp_path.display())
            })?;
        }

        fs::rename(&tmp_path, &self.path).map_err(|e| {
            format!(
                "Failed to atomically rename {} -> {}: {e}",
                tmp_path.display(),
                self.path.display()
            )
        })?;
        self.dirty = false;
        Ok(())
    }

    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    pub fn flush(&mut self) -> Result<(), String> {
        if self.dirty {
            self.save()?;
        }
        Ok(())
    }

    pub fn all_cells(&self) -> impl Iterator<Item = &CellRecord> {
        self.cells.values()
    }

    pub fn get(&self, cell_id: &str) -> Option<&CellRecord> {
        self.cells.get(cell_id)
    }

    pub fn get_mut(&mut self, cell_id: &str) -> Option<&mut CellRecord> {
        self.cells.get_mut(cell_id)
    }

    pub fn upsert(&mut self, record: CellRecord) {
        self.cells.insert(record.id.clone(), record);
    }

    /// Records synaptic chaining weight (`prev_cell -> next_cell`).
    pub fn record_transition(&mut self, prev_cell_id: &str, next_cell_id: &str) {
        if prev_cell_id == next_cell_id {
            return;
        }
        if let Some(prev) = self.cells.get_mut(prev_cell_id) {
            *prev
                .next_cells
                .entry(next_cell_id.to_string())
                .or_insert(0) += 1;
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

pub fn push_bounded_error(history: &mut Vec<ErrorEntry>, entry: ErrorEntry) {
    history.push(entry);
    if history.len() > MAX_ERROR_HISTORY {
        let excess = history.len() - MAX_ERROR_HISTORY;
        history.drain(0..excess);
    }
}

pub fn truncate_utf8(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_string()
}

fn temp_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}
