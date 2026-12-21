//! Sort every resource by what splitting a frame across GPUs means for it.
//!
//! - Static: written before the trace (uploads) and only read since. Upload
//!   it to every GPU once; nothing crosses per frame.
//! - FrameLocal: each frame writes it before reading it (G-buffer, shadow
//!   maps). Every GPU makes its own; nothing crosses.
//! - Temporal: some frame reads it before writing it, so it carries data from
//!   an earlier frame (TAA history, exposure, particle state). In alternate
//!   frame rendering it must reach the GPU that renders the next frame.

use crate::trace::{AccessMode, Trace};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Class {
    Static,
    FrameLocal,
    Temporal,
    Unused,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResourceClass {
    pub resource: u32,
    pub class: Class,
    /// Frames the resource was accessed in.
    pub frames_seen: u32,
    /// The same behaviour in every frame it was seen in.
    pub consistent: bool,
    /// Largest share of the resource written in one frame (1.0 = all of it).
    pub dirty_fraction: f64,
    /// Index of the last pass that writes it in a frame.
    pub producer: Option<usize>,
    /// Index of the first pass that reads it before any write in a frame.
    pub first_reader: Option<usize>,
    /// Average time from frame start to the end of the producer pass, ms.
    pub producer_end_ms: f64,
    /// Average time from frame start to the start of the first reader, ms.
    pub consumer_start_ms: f64,
    /// Producer pass GPU time, ms.
    pub producer_ms: f64,
    /// The producer pass also reads this resource (an accumulation or a
    /// simulation step), so it cannot be rebuilt without the old contents.
    pub self_dependent: bool,
    /// Every resource the producer pass reads, other than this one.
    pub producer_inputs: Vec<u32>,
}

#[derive(Default, Clone)]
struct Acc {
    frames_seen: u32,
    frames_written: u32,
    frames_read_first: u32,
    dirty: f64,
    producer: Option<usize>,
    first_reader: Option<usize>,
    producer_end: f64,
    consumer_start: f64,
    producer_ms: f64,
    timing_frames: u32,
    reader_frames: u32,
    self_dependent: bool,
    inputs: Vec<u32>,
}

pub fn classify(trace: &Trace) -> Vec<ResourceClass> {
    let mut acc: std::collections::BTreeMap<u32, Acc> = trace
        .resources
        .iter()
        .map(|r| (r.id, Acc::default()))
        .collect();

    for frame in &trace.frames {
        let mut written: std::collections::HashSet<u32> = Default::default();
        let mut seen: std::collections::HashSet<u32> = Default::default();
        let mut read_first: std::collections::HashSet<u32> = Default::default();
        let mut dirty: std::collections::HashMap<u32, f64> = Default::default();
        let mut last_writer: std::collections::HashMap<u32, (usize, f64, f64)> = Default::default();
        let mut first_read: std::collections::HashMap<u32, (usize, f64)> = Default::default();
        let mut t = 0.0;

        for (pi, pass) in frame.passes.iter().enumerate() {
            let start = t;
            t += pass.gpu_ms;
            for a in &pass.accesses {
                seen.insert(a.resource);
                let reads =
                    matches!(a.mode, AccessMode::Read | AccessMode::ReadWrite) && !a.discard;
                let writes = matches!(a.mode, AccessMode::Write | AccessMode::ReadWrite);
                if reads && !written.contains(&a.resource) && read_first.insert(a.resource) {
                    first_read.insert(a.resource, (pi, start));
                }
                if writes {
                    written.insert(a.resource);
                    let share = match (a.region, trace.resource(a.resource)) {
                        (Some([_, _, w, h]), Some(r)) if r.width > 0 && r.height > 0 => {
                            (w as f64 * h as f64) / (r.width as f64 * r.height as f64)
                        }
                        _ => 1.0,
                    };
                    let d = dirty.entry(a.resource).or_insert(0.0);
                    *d = (*d + share).min(1.0);
                    last_writer.insert(a.resource, (pi, t, pass.gpu_ms));
                }
            }
        }

        for (&id, e) in acc.iter_mut() {
            if !seen.contains(&id) {
                continue;
            }
            e.frames_seen += 1;
            if written.contains(&id) {
                e.frames_written += 1;
                e.dirty = e.dirty.max(dirty.get(&id).copied().unwrap_or(1.0));
            }
            if read_first.contains(&id) {
                e.frames_read_first += 1;
            }
            if let Some(&(pi, end, ms)) = last_writer.get(&id) {
                e.producer = Some(pi);
                e.producer_end += end;
                e.producer_ms += ms;
                e.timing_frames += 1;
                let pass = &frame.passes[pi];
                e.self_dependent |= pass.accesses.iter().any(|a| {
                    a.resource == id
                        && matches!(a.mode, AccessMode::Read | AccessMode::ReadWrite)
                        && !a.discard
                });
                for a in &pass.accesses {
                    if a.resource != id
                        && matches!(a.mode, AccessMode::Read | AccessMode::ReadWrite)
                        && !e.inputs.contains(&a.resource)
                    {
                        e.inputs.push(a.resource);
                    }
                }
            }
            if let Some(&(pi, start)) = first_read.get(&id) {
                e.first_reader.get_or_insert(pi);
                e.consumer_start += start;
                e.reader_frames += 1;
            }
        }
    }

    acc.into_iter()
        .map(|(id, e)| {
            let class = if e.frames_seen == 0 {
                Class::Unused
            } else if e.frames_written == 0 {
                Class::Static
            } else if e.frames_read_first > 0 {
                Class::Temporal
            } else {
                Class::FrameLocal
            };
            let consistent = match class {
                Class::Temporal => {
                    e.frames_read_first == e.frames_seen && e.frames_written == e.frames_seen
                }
                Class::FrameLocal => e.frames_read_first == 0,
                _ => true,
            };
            let avg = |sum: f64, n: u32| if n == 0 { 0.0 } else { sum / n as f64 };
            ResourceClass {
                resource: id,
                class,
                frames_seen: e.frames_seen,
                consistent,
                dirty_fraction: if e.frames_written == 0 { 0.0 } else { e.dirty },
                producer: e.producer,
                first_reader: e.first_reader,
                producer_end_ms: avg(e.producer_end, e.timing_frames),
                consumer_start_ms: avg(e.consumer_start, e.reader_frames),
                producer_ms: avg(e.producer_ms, e.timing_frames),
                self_dependent: e.self_dependent,
                producer_inputs: e.inputs,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthetic;

    #[test]
    fn taa_game_classes() {
        let t = synthetic::taa_game(4);
        let c = classify(&t);
        let by_name = |n: &str| {
            let id = t.resources.iter().find(|r| r.name == n).unwrap().id;
            c.iter().find(|x| x.resource == id).unwrap().clone()
        };
        assert_eq!(by_name("albedo_texture_atlas").class, Class::Static);
        assert_eq!(by_name("gbuffer_normals").class, Class::FrameLocal);
        assert_eq!(by_name("scene_depth").class, Class::FrameLocal);
        let hist = by_name("taa_history");
        assert_eq!(hist.class, Class::Temporal);
        assert!(hist.consistent);
        assert!(hist.self_dependent);
        assert_eq!(hist.frames_seen, 4);
        // TAA is the 6th pass; history is read there and written there.
        assert_eq!(hist.first_reader, Some(5));
        assert_eq!(hist.producer, Some(5));
        let exposure = by_name("auto_exposure");
        assert_eq!(exposure.class, Class::Temporal);
        assert_eq!(by_name("unused_debug_target").class, Class::Unused);
    }

    #[test]
    fn partial_writes_give_dirty_fraction() {
        let t = synthetic::taa_game(2);
        let c = classify(&t);
        let id = t
            .resources
            .iter()
            .find(|r| r.name == "ui_overlay")
            .unwrap()
            .id;
        let ui = c.iter().find(|x| x.resource == id).unwrap();
        assert_eq!(ui.class, Class::Temporal);
        assert!(
            (ui.dirty_fraction - 0.0625).abs() < 1e-9,
            "{}",
            ui.dirty_fraction
        );
    }
}
