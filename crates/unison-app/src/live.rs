//! Live calibration: start a game with the Unison layer, follow its status
//! file, and once its trace is written, run the calibrator and reveal each
//! idea as it is evaluated.

use crate::{AppWindow, LiveStepRow, ModeRow};
use slint::{ModelRc, SharedString, VecModel};
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::time::Instant;
use unison_core::config::Game;
use unison_core::estimate::{estimate, Estimate, Inputs};
use unison_core::live::{LiveStatus, StepState};
use unison_core::trace::Trace;

/// Seconds each calibrator step stays "running" on screen, so it can be followed.
const REVEAL_S: f32 = 1.1;

struct Run {
    child: Child,
    game: String,
    live_path: PathBuf,
    trace_path: PathBuf,
    status: Option<LiveStatus>,
    analysis: Option<(Instant, Estimate)>,
    analysis_error: Option<String>,
    exited: bool,
}

#[derive(Default)]
pub struct Live {
    run: Option<Run>,
    pub message: String,
}

pub fn out_dir() -> PathBuf {
    std::env::current_dir()
        .unwrap_or_default()
        .join("target")
        .join("live")
}

fn layer_dll() -> Option<PathBuf> {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_default();
    let mut c: Vec<PathBuf> = std::env::var_os("UNISON_LAYER_DLL")
        .map(PathBuf::from)
        .into_iter()
        .collect();
    c.push(exe_dir.join("VkLayer_unison.dll"));
    c.push(
        exe_dir
            .join("..")
            .join("release")
            .join("VkLayer_unison.dll"),
    );
    c.push(
        std::env::current_dir()
            .unwrap_or_default()
            .join("target")
            .join("release")
            .join("VkLayer_unison.dll"),
    );
    c.into_iter()
        .find(|p| p.is_file())
        .and_then(|p| p.canonicalize().ok())
}

/// Helper GPU speed relative to the display GPU, from the latest lab report.
pub fn helper_speed() -> f64 {
    let path = std::env::current_dir()
        .unwrap_or_default()
        .join("lab-results")
        .join("science-1080p.json");
    std::fs::read(&path)
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .and_then(|v| {
            let s = v.get("single_ms")?.as_array()?;
            Some(s.first()?.as_f64()? / s.get(1)?.as_f64()?)
        })
        .unwrap_or(1.0 / 93.0)
}

impl Live {
    /// Ask the layer in the running game to capture the next frames now.
    pub fn request_capture(&mut self) {
        if let Some(run) = self.run.as_mut() {
            let _ = std::fs::write(out_dir().join("capture.request"), b"now");
            run.analysis = None;
            run.analysis_error = None;
        }
    }

    pub fn running(&self) -> bool {
        self.run.as_ref().is_some_and(|r| !r.exited)
    }

    pub fn launch(&mut self, game: &Game, identity: &str) -> Result<(), String> {
        if self.running() {
            return Err("A calibration is already running.".into());
        }
        let dll = layer_dll().ok_or("The Unison layer (VkLayer_unison.dll) is not built. Run: cargo build -p unison-layer --release")?;
        let layer_dir = dll.parent().ok_or("bad layer path")?.to_path_buf();
        let manifest = serde_json::json!({
            "file_format_version": "1.2.0",
            "layer": {
                "name": "VK_LAYER_UNISON_split",
                "type": "GLOBAL",
                "library_path": dll.display().to_string().trim_start_matches(r"\\?\"),
                "api_version": "1.3.0",
                "implementation_version": "1",
                "description": "Unison multi-GPU layer"
            }
        });
        std::fs::write(
            layer_dir.join("VkLayer_unison.json"),
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .map_err(|e| e.to_string())?;
        let out = out_dir();
        std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
        let live_path = out.join("status.json");
        let trace_path = out.join("trace.json");
        let _ = std::fs::remove_file(&live_path);
        let _ = std::fs::remove_file(&trace_path);
        let dir = game.exe.parent().ok_or("bad game path")?;
        let child = Command::new(&game.exe)
            .current_dir(dir)
            .args(game.args.split_whitespace())
            .env(
                "VK_ADD_LAYER_PATH",
                layer_dir.display().to_string().trim_start_matches(r"\\?\"),
            )
            .env("VK_INSTANCE_LAYERS", "VK_LAYER_UNISON_split")
            .env("UNISON_LIVE", &live_path)
            .env("UNISON_TRACE_OUT", &trace_path)
            .env("UNISON_GAME", &game.name)
            .env("UNISON_IDENTITY", identity)
            .spawn()
            .map_err(|e| format!("Could not start {}: {e}", game.name))?;
        self.run = Some(Run {
            child,
            game: game.name.clone(),
            live_path,
            trace_path,
            status: None,
            analysis: None,
            analysis_error: None,
            exited: false,
        });
        self.message.clear();
        Ok(())
    }

    /// Read the status file, notice the game exiting, start the analysis
    /// once the trace exists.
    pub fn poll(&mut self) {
        let Some(run) = self.run.as_mut() else { return };
        if let Some(s) = LiveStatus::read(&run.live_path) {
            run.status = Some(s);
        }
        if !run.exited {
            if let Ok(Some(_)) = run.child.try_wait() {
                run.exited = true;
            }
        }
        if run.analysis.is_none() && run.analysis_error.is_none() {
            let trace_done = run.status.as_ref().is_some_and(|s| s.trace_path.is_some());
            if trace_done {
                match Trace::load(&run.trace_path) {
                    Ok(trace) => {
                        // Frame rate and CPU time measured over the capture window itself.
                        let st = run.status.as_ref();
                        let fps = st.map(|s| if s.capture_fps > 0.0 { s.capture_fps } else { s.fps } as f64).unwrap_or(60.0);
                        let cpu_ms = st.filter(|s| s.cpu_ms > 0.0).map(|s| s.cpu_ms as f64);
                        let inp = Inputs {
                            fps,
                            helper_speed: helper_speed(),
                            link_gbps: 48.0,
                            overhead_ms: 0.05,
                            cpu_ms,
                        };
                        run.analysis = Some((Instant::now(), estimate(&trace, &inp)));
                    }
                    Err(e) => run.analysis_error = Some(e.to_string()),
                }
            }
        }
    }

    pub fn apply(&self, ui: &AppWindow, can_launch: bool, launch_label: &str) {
        let model = |v: Vec<LiveStepRow>| ModelRc::new(VecModel::from(v));
        let Some(run) = &self.run else {
            ui.set_live_state(0);
            ui.set_live_game(SharedString::new());
            ui.set_live_identity(SharedString::new());
            ui.set_live_hidden(SharedString::new());
            ui.set_live_fps(SharedString::new());
            ui.set_live_frame(SharedString::from(self.message.as_str()));
            ui.set_live_steps(model(Vec::new()));
            ui.set_live_launch_label(launch_label.into());
            ui.set_live_can_launch(can_launch);
            return;
        };
        let status = run.status.clone().unwrap_or_default();
        ui.set_live_game(
            if status.game.is_empty() {
                run.game.clone()
            } else {
                status.game.clone()
            }
            .into(),
        );
        ui.set_live_identity(status.identity.clone().into());
        ui.set_live_hidden(status.hidden.join(", ").into());
        ui.set_live_fps(if run.exited {
            "ended".into()
        } else if status.fps > 0.0 {
            format!("{:.0} fps", status.fps).into()
        } else {
            "starting".into()
        });
        ui.set_live_frame(
            if status.frame > 0 {
                format!("frame {}", status.frame)
            } else {
                "waiting for the first frame".into()
            }
            .into(),
        );
        ui.set_live_log(ModelRc::new(VecModel::from(
            status
                .log
                .iter()
                .rev()
                .take(7)
                .rev()
                .map(|l| SharedString::from(l.as_str()))
                .collect::<Vec<_>>(),
        )));

        let mut steps: Vec<LiveStepRow> = status
            .steps
            .iter()
            .map(|s| LiveStepRow {
                label: s.label.clone().into(),
                detail: s.detail.clone().into(),
                state: match s.state {
                    StepState::Pending => 0,
                    StepState::Running => 1,
                    StepState::Done => 2,
                    StepState::Failed => 3,
                },
                progress: s.progress,
            })
            .collect();
        if steps.is_empty() {
            steps.push(LiveStepRow {
                label: "Loading the layer into the game".into(),
                detail: "".into(),
                state: 1,
                progress: -1.0,
            });
        }

        // Calibrator steps, revealed one after another.
        let mut finished = false;
        let mut modes_shown = 0;
        let calib: Vec<(&str, String)> = match &run.analysis {
            Some((_, e)) => {
                let pick = |name: &str| {
                    e.modes
                        .iter()
                        .find(|m| m.mode == name)
                        .map(|m| format!("{:.0} fps estimated: {}", m.fps, m.note))
                        .unwrap_or_default()
                };
                vec![
                    (
                        "Classify resources",
                        format!(
                            "{} images rewritten every frame, {} carried over between frames ({:.1} MB). Only attachment loads are seen so far.",
                            e.frame_local,
                            e.carried_over,
                            e.carried_bytes as f64 / 1e6
                        ),
                    ),
                    ("Measure GPU load", format!("{:.2} ms of GPU work per {:.2} ms frame: busy {:.1} %", e.gpu_ms, e.frame_ms, e.gpu_busy * 100.0)),
                    ("Evaluate: Split-frame", pick("Split-frame")),
                    ("Evaluate: Alternate frame", pick("Alternate frame")),
                    ("Verdict", e.verdict.clone()),
                ]
            }
            None => [
                "Classify resources",
                "Measure GPU load",
                "Evaluate: Split-frame",
                "Evaluate: Alternate frame",
                "Verdict",
            ]
            .iter()
            .map(|l| (*l, String::new()))
            .collect(),
        };
        let t = run
            .analysis
            .as_ref()
            .map(|(start, _)| start.elapsed().as_secs_f32());
        for (i, (label, detail)) in calib.iter().enumerate() {
            let (state, progress, shown) = match t {
                None => (0, 0.0, String::new()),
                Some(t) => {
                    let begin = i as f32 * REVEAL_S;
                    if t < begin {
                        (0, 0.0, String::new())
                    } else if t < begin + REVEAL_S {
                        (
                            1,
                            (t - begin) / REVEAL_S,
                            "Working it out from the captured frames".to_string(),
                        )
                    } else {
                        if i >= 1 {
                            modes_shown = i; // One GPU after GPU load, then each evaluated mode
                        }
                        if i == calib.len() - 1 {
                            finished = true;
                        }
                        (2, 1.0, detail.clone())
                    }
                }
            };
            steps.push(LiveStepRow {
                label: (*label).into(),
                detail: shown.into(),
                state,
                progress,
            });
        }
        if let Some(err) = &run.analysis_error {
            steps.push(LiveStepRow {
                label: "Read trace".into(),
                detail: err.clone().into(),
                state: 3,
                progress: 0.0,
            });
        }
        ui.set_live_steps(model(steps));

        match &run.analysis {
            Some((_, e)) if modes_shown >= 1 => {
                ui.set_live_busy(format!("{:.1} %", e.gpu_busy * 100.0).into());
                ui.set_live_busy_value(e.gpu_busy as f32);
                let shown: Vec<_> = e
                    .modes
                    .iter()
                    .take(modes_shown.min(e.modes.len()))
                    .collect();
                let max = shown.iter().map(|m| m.fps).fold(1.0f64, f64::max);
                let best = shown.iter().map(|m| m.fps).fold(0.0f64, f64::max);
                ui.set_live_modes(ModelRc::new(VecModel::from(
                    shown
                        .iter()
                        .map(|m| ModeRow {
                            mode: m.mode.clone().into(),
                            fps: format!("{:.0} fps", m.fps).into(),
                            speedup: format!("x{:.2}", m.speedup).into(),
                            note: m.note.clone().into(),
                            bar: (m.fps / max) as f32,
                            best: finished && (m.fps - best).abs() < 1e-9 && m.speedup > 1.02,
                        })
                        .collect::<Vec<_>>(),
                )));
                ui.set_live_verdict(if finished {
                    e.verdict.clone().into()
                } else {
                    SharedString::new()
                });
            }
            _ => {
                ui.set_live_busy(SharedString::new());
                ui.set_live_busy_value(0.0);
                ui.set_live_modes(ModelRc::new(VecModel::from(Vec::<ModeRow>::new())));
                ui.set_live_verdict(SharedString::new());
            }
        }

        let busy = !run.exited || (run.analysis.is_some() && !finished);
        ui.set_live_state(if busy { 1 } else { 2 });
        ui.set_live_launch_label(if self.running() {
            "Running".into()
        } else {
            launch_label.into()
        });
        ui.set_live_can_launch(can_launch && !self.running());
    }
}
