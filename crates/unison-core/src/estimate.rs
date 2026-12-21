//! First-order estimates of what each way of splitting would give a game,
//! from a captured trace plus measured numbers (frame rate, helper speed,
//! link speed). The formulas follow the lab results: split-frame and AFR
//! reach about 90-100 % of the ideal gain when the GPU is the bottleneck,
//! minus a fixed cost per frame of about 0.05 ms.

use crate::classify::{classify, Class};
use crate::trace::Trace;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Inputs {
    /// Measured frames per second of the game as it runs now.
    pub fps: f64,
    /// Helper GPU speed relative to the display GPU (lab: iGPU about 1/93).
    pub helper_speed: f64,
    /// Copy speed between GPUs through system RAM, GB/s.
    pub link_gbps: f64,
    /// Fixed cost per split frame, ms (lab: 0.02-0.1).
    pub overhead_ms: f64,
    /// Measured CPU time per frame, when the layer could measure it.
    #[serde(default)]
    pub cpu_ms: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModeEstimate {
    pub mode: String,
    pub fps: f64,
    pub speedup: f64,
    pub note: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Estimate {
    pub frame_ms: f64,
    pub gpu_ms: f64,
    /// Share of each frame the display GPU is busy.
    pub gpu_busy: f64,
    pub passes_per_frame: f64,
    pub frame_local: usize,
    pub carried_over: usize,
    pub carried_bytes: u64,
    pub modes: Vec<ModeEstimate>,
    pub verdict: String,
}

pub fn estimate(trace: &Trace, inp: &Inputs) -> Estimate {
    let n = trace.frames.len().max(1) as f64;
    let gpu_ms = trace
        .frames
        .iter()
        .map(|f| f.passes.iter().map(|p| p.gpu_ms).sum::<f64>())
        .sum::<f64>()
        / n;
    let passes_per_frame = trace.frames.iter().map(|f| f.passes.len()).sum::<usize>() as f64 / n;
    let frame_ms = 1000.0 / inp.fps.max(0.1);
    let gpu_busy = (gpu_ms / frame_ms).min(1.0);
    // CPU and GPU work overlap, so a frame takes the longer of the two. If
    // the GPU is idle for part of the frame, the CPU side sets the pace and
    // takes the whole frame; if the GPU is busy all the time, the CPU side
    // is shorter (by how much is unknown, so it is taken as not limiting).
    let cpu_ms = match inp.cpu_ms {
        Some(c) => c.min(frame_ms),
        None if gpu_busy < 0.95 => frame_ms,
        None => 0.0,
    };

    let classes = classify(trace);
    let frame_local = classes
        .iter()
        .filter(|c| c.class == Class::FrameLocal)
        .count();
    let carried: Vec<_> = classes
        .iter()
        .filter(|c| c.class == Class::Temporal)
        .collect();
    let carried_bytes: u64 = carried
        .iter()
        .filter_map(|c| trace.resource(c.resource))
        .map(|r| r.size_bytes())
        .sum();
    let present_bytes = trace
        .presented()
        .map(|r| r.size_bytes())
        .unwrap_or((trace.width as u64) * (trace.height as u64) * 4);
    let ms_for = |bytes: u64| bytes as f64 / (inp.link_gbps * 1e9) * 1e3;

    let s = inp.helper_speed.max(0.0);
    let total_speed = 1.0 + s;
    let mut modes = Vec::new();
    let mut push = |mode: &str, gpu_frame_ms: f64, note: String| {
        let new_frame = cpu_ms.max(gpu_frame_ms);
        let fps = 1000.0 / new_frame.max(0.001);
        modes.push(ModeEstimate {
            mode: mode.into(),
            fps,
            speedup: fps / inp.fps.max(0.1),
            note,
        });
    };

    push(
        "One GPU (today)",
        gpu_ms,
        format!("{gpu_ms:.2} ms of GPU work per {frame_ms:.2} ms frame"),
    );
    // Split-frame: every pass divided by screen area (the lab workload scaled this way).
    push(
        "Split-frame",
        gpu_ms / total_speed
            + inp.overhead_ms
            + ms_for((present_bytes as f64 * s / total_speed) as u64) * 0.0,
        format!(
            "helper draws {:.1} % of the screen",
            s / total_speed * 100.0
        ),
    );
    // AFR: whole frames by speed; carried-over data must follow every frame.
    let afr_link = ms_for(carried_bytes);
    push(
        "Alternate frame",
        gpu_ms / total_speed + inp.overhead_ms + afr_link,
        if carried.is_empty() {
            "nothing carries over between frames, so AFR needs no history copies".into()
        } else {
            format!(
                "{} carried-over images, {:.1} MB per frame to copy",
                carried.len(),
                carried_bytes as f64 / 1e6
            )
        },
    );

    let cpu_bound = cpu_ms >= gpu_ms * 0.9;
    let verdict = if cpu_bound || gpu_busy < 0.5 {
        format!(
            "CPU-bound: the CPU needs {:.2} ms per frame and the GPU only {:.2} ms (busy {:.1} %), so a second GPU cannot raise the frame rate. Keep one GPU for rendering; give the helper side jobs (stream encoding, capture).",
            cpu_ms,
            gpu_ms,
            gpu_busy * 100.0
        )
    } else if s < 0.05 {
        format!(
            "GPU-bound, but the helper adds only {:.1} % of the display GPU's speed: below the fixed cost of splitting. Use the helper for side jobs.",
            s * 100.0
        )
    } else {
        let best = modes
            .iter()
            .skip(1)
            .max_by(|a, b| a.fps.total_cmp(&b.fps))
            .unwrap();
        format!(
            "GPU-bound: {} is the best split, about x{:.2}.",
            best.mode, best.speedup
        )
    };

    Estimate {
        frame_ms,
        gpu_ms,
        gpu_busy,
        passes_per_frame,
        frame_local,
        carried_over: carried.len(),
        carried_bytes,
        modes,
        verdict,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthetic;

    fn inputs(fps: f64, helper: f64) -> Inputs {
        Inputs {
            fps,
            helper_speed: helper,
            link_gbps: 25.0,
            overhead_ms: 0.05,
            cpu_ms: None,
        }
    }

    #[test]
    fn cpu_bound_game_gets_no_split() {
        let t = synthetic::taa_game(4);
        // About 10.8 ms of GPU work; at 30 fps the frame is 33 ms: CPU-bound.
        let e = estimate(&t, &inputs(30.0, 0.65));
        assert!(e.gpu_busy < 0.5);
        assert!(e.verdict.starts_with("CPU-bound"));
        assert!(e.modes.iter().all(|m| (m.fps - 30.0).abs() < 1.0));
    }

    #[test]
    fn gpu_bound_game_with_a_strong_helper_splits() {
        let t = synthetic::taa_game(4);
        let e = estimate(&t, &inputs(92.0, 0.65));
        assert!(e.gpu_busy > 0.95);
        assert!(e.verdict.starts_with("GPU-bound:"), "{}", e.verdict);
        let sfr = e.modes.iter().find(|m| m.mode == "Split-frame").unwrap();
        assert!(sfr.speedup > 1.5 && sfr.speedup < 1.66, "{}", sfr.speedup);
        // particles, exposure, TAA history, UI overlay (see classify tests)
        assert_eq!(e.carried_over, 4);
    }

    #[test]
    fn measured_cpu_time_decides() {
        let t = synthetic::taa_game(4);
        // GPU 10.8 ms in a 12.5 ms frame (86 % busy), CPU measured at 3 ms:
        // the GPU sets the pace, so split-frame pays off.
        let mut i = inputs(80.0, 0.65);
        i.cpu_ms = Some(3.0);
        let e = estimate(&t, &i);
        let sfr = e.modes.iter().find(|m| m.mode == "Split-frame").unwrap();
        assert!(sfr.speedup > 1.7, "{}", sfr.speedup);
        // Same frame, but the CPU needs 12 ms: nothing to gain.
        i.cpu_ms = Some(12.0);
        let e = estimate(&t, &i);
        assert!(e.verdict.starts_with("CPU-bound"), "{}", e.verdict);
    }

    #[test]
    fn weak_helper_is_used_for_side_jobs() {
        let t = synthetic::taa_game(4);
        let e = estimate(&t, &inputs(92.0, 1.0 / 93.0));
        assert!(e.verdict.contains("side jobs"));
    }
}
