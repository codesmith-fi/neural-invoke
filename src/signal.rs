use serde::{Deserialize, Serialize};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum Intent {
    Query,
    Synthesis,
    Correction,
    Optimization,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Trace {
    pub cell_id: String,
    pub action: String,
    pub confidence_delta: f64,
    pub timestamp_us: u64,
}

impl Trace {
    pub fn new(
        cell_id: impl Into<String>,
        action: impl Into<String>,
        confidence_delta: f64,
    ) -> Self {
        Self {
            cell_id: cell_id.into(),
            action: action.into(),
            confidence_delta,
            timestamp_us: now_us(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Signal {
    pub intent: Intent,
    pub payload: String,
    pub confidence: f64,
    pub origin: String,
    pub history: Vec<Trace>,
    pub memory_context: Vec<Trace>,
}

impl Signal {
    pub fn new(
        intent: Intent,
        payload: impl Into<String>,
        confidence: f64,
        origin: impl Into<String>,
    ) -> Self {
        Self {
            intent,
            payload: payload.into(),
            confidence: confidence.clamp(0.0, 1.0),
            origin: origin.into(),
            history: Vec::new(),
            memory_context: Vec::new(),
        }
    }

    pub fn push_trace(&mut self, trace: Trace) {
        self.confidence = (self.confidence + trace.confidence_delta).clamp(0.0, 1.0);
        self.history.push(trace);
    }
}

pub fn now_us() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64
}
