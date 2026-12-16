use libloading::{Library, Symbol};
use std::collections::HashMap;
use std::path::Path;
use std::time::{Duration, Instant};

pub const INITIAL_OUT_BUF_CAP: usize = 4096;
pub const MAX_OUTPUT_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct ExecOutput {
    pub payload: String,
    pub exec_elapsed: Duration,
}

type NeuralExecFn = unsafe extern "C" fn(
    input_ptr: *const u8,
    input_len: usize,
    out_ptr: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> i32;

struct LoadedCell {
    version: u32,
    func: NeuralExecFn,
    // Keeps the shared object mapped in memory for the lifetime of `func`.
    _library: Library,
}

#[derive(Debug, Clone)]
pub enum ExecError {
    LoadError(String),
    InvalidInput(String),
    RuntimeError(String),
    OutputTooLarge { required: usize, max: usize },
    Panic(String),
    UnknownStatus { code: i32, message: String },
}

impl std::fmt::Display for ExecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ExecError::LoadError(m) => write!(f, "Library load error: {m}"),
            ExecError::InvalidInput(m) => write!(f, "Invalid input (-1): {m}"),
            ExecError::RuntimeError(m) => write!(f, "Runtime error (-2): {m}"),
            ExecError::OutputTooLarge { required, max } => write!(
                f,
                "Output buffer too large (-3): required {required} bytes, max {max} bytes"
            ),
            ExecError::Panic(m) => write!(f, "Caught panic (-99): {m}"),
            ExecError::UnknownStatus { code, message } => {
                write!(f, "Unknown FFI status ({code}): {message}")
            }
        }
    }
}

#[derive(Default)]
pub struct NativeRuntime {
    cache: HashMap<String, LoadedCell>,
}

impl NativeRuntime {
    pub fn new() -> Self {
        Self {
            cache: HashMap::new(),
        }
    }

    pub fn is_cached(&self, cell_id: &str, version: u32) -> bool {
        self.cache
            .get(cell_id)
            .map(|c| c.version == version)
            .unwrap_or(false)
    }

    /// Preloads a compiled `.so` into the in-memory `Library` cache so subsequent Hot Path calls
    /// incur zero `dlopen` / symbol resolution overhead.
    pub fn preload(
        &mut self,
        cell_id: &str,
        version: u32,
        so_path: &Path,
    ) -> Result<(), ExecError> {
        self.ensure_loaded(cell_id, version, so_path).map(|_| ())
    }

    fn ensure_loaded(
        &mut self,
        cell_id: &str,
        version: u32,
        so_path: &Path,
    ) -> Result<NeuralExecFn, ExecError> {
        if let Some(loaded) = self.cache.get(cell_id) {
            if loaded.version == version {
                return Ok(loaded.func);
            }
        }

        let library = unsafe { Library::new(so_path) }.map_err(|e| {
            ExecError::LoadError(format!("Failed to load {}: {e}", so_path.display()))
        })?;

        let func = unsafe {
            let sym: Symbol<'_, NeuralExecFn> = library.get(b"neural_exec\0").map_err(|e| {
                ExecError::LoadError(format!(
                    "Missing symbol `neural_exec` in {}: {e}",
                    so_path.display()
                ))
            })?;
            *sym
        };

        self.cache.insert(
            cell_id.to_string(),
            LoadedCell {
                version,
                func,
                _library: library,
            },
        );

        Ok(func)
    }

    /// Executes a compiled cell via its C-ABI entry point, transparently handling `-3` buffer
    /// resizing up to `MAX_OUTPUT_BYTES` (16 MiB), and returns both the payload and pure C-ABI
    /// execution time.
    pub fn execute(
        &mut self,
        cell_id: &str,
        version: u32,
        so_path: &Path,
        input_json: &str,
    ) -> Result<ExecOutput, ExecError> {
        let func = self.ensure_loaded(cell_id, version, so_path)?;
        let input_bytes = input_json.as_bytes();

        let mut out_buf = vec![0u8; INITIAL_OUT_BUF_CAP];
        let mut out_len: usize = 0;

        let abi_start = Instant::now();
        let mut status = unsafe {
            func(
                input_bytes.as_ptr(),
                input_bytes.len(),
                out_buf.as_mut_ptr(),
                out_buf.len(),
                &mut out_len,
            )
        };

        if status == -3 {
            let required = out_len;
            if required == 0 || required > MAX_OUTPUT_BYTES {
                return Err(ExecError::OutputTooLarge {
                    required,
                    max: MAX_OUTPUT_BYTES,
                });
            }

            out_buf = vec![0u8; required];
            out_len = 0;
            status = unsafe {
                func(
                    input_bytes.as_ptr(),
                    input_bytes.len(),
                    out_buf.as_mut_ptr(),
                    out_buf.len(),
                    &mut out_len,
                )
            };

            if status == -3 {
                return Err(ExecError::OutputTooLarge {
                    required: out_len,
                    max: MAX_OUTPUT_BYTES,
                });
            }
        }
        let exec_elapsed = abi_start.elapsed();

        let written = out_len.min(out_buf.len());
        let payload = String::from_utf8_lossy(&out_buf[..written]).to_string();

        match status {
            0 => Ok(ExecOutput {
                payload,
                exec_elapsed,
            }),
            -1 => Err(ExecError::InvalidInput(payload)),
            -2 => Err(ExecError::RuntimeError(payload)),
            -99 => Err(ExecError::Panic(payload)),
            code => Err(ExecError::UnknownStatus {
                code,
                message: payload,
            }),
        }
    }
}
