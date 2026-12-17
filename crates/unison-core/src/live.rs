//! Live status: what the runtime layer inside a game is doing right now.
//!
//! The layer rewrites this JSON file (atomically: write to a temporary file,
//! then rename) a few times a second; the Unison app reads it and animates
//! each step. Each step is one idea being tried, with a label, a one-line
//! readout and its progress.

use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum StepState {
    #[default]
    Pending,
    Running,
    Done,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct LiveStep {
    pub label: String,
    pub detail: String,
    pub state: StepState,
    /// 0..1, or negative when the step cannot tell how far along it is.
    pub progress: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct LiveStatus {
    pub game: String,
    pub pid: u32,
    /// Name the game sees for its GPU.
    pub identity: String,
    /// The GPU that really renders.
    pub gpu: String,
    /// GPUs hidden from the game (kept for Unison's own work).
    pub hidden: Vec<String>,
    pub frame: u64,
    /// Frames per second over the last second.
    pub fps: f32,
    pub steps: Vec<LiveStep>,
    /// Newest last.
    pub log: Vec<String>,
    pub trace_path: Option<String>,
    /// Seconds since the layer loaded.
    pub uptime_s: f32,
    /// Frame rate during the capture window (0 until measured).
    #[serde(default)]
    pub capture_fps: f32,
    /// CPU time per frame during the capture: frame interval minus the time
    /// the game was blocked waiting for the GPU (fences, acquire, present).
    #[serde(default)]
    pub cpu_ms: f32,
}

impl LiveStatus {
    pub fn write_atomic(&self, path: &Path) -> std::io::Result<()> {
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, serde_json::to_vec(self).unwrap_or_default())?;
        std::fs::rename(&tmp, path)
    }

    pub fn read(path: &Path) -> Option<LiveStatus> {
        serde_json::from_slice(&std::fs::read(path).ok()?).ok()
    }

    pub fn step_mut(&mut self, label: &str) -> &mut LiveStep {
        if let Some(i) = self.steps.iter().position(|s| s.label == label) {
            &mut self.steps[i]
        } else {
            self.steps.push(LiveStep { label: label.into(), ..Default::default() });
            self.steps.last_mut().unwrap()
        }
    }

    pub fn log(&mut self, line: impl Into<String>) {
        self.log.push(line.into());
        if self.log.len() > 40 {
            self.log.remove(0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_are_found_or_added_and_round_trip() {
        let mut s = LiveStatus { game: "SuperTuxKart".into(), ..Default::default() };
        s.step_mut("Capture").state = StepState::Running;
        s.step_mut("Capture").progress = 0.5;
        s.step_mut("Classify");
        assert_eq!(s.steps.len(), 2);
        assert_eq!(s.steps[0].progress, 0.5);
        let back: LiveStatus = serde_json::from_slice(&serde_json::to_vec(&s).unwrap()).unwrap();
        assert_eq!(back, s);
    }
}
