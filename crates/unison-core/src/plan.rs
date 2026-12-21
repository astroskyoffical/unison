//! The virtual GPU: how several physical GPUs are presented to a game as one.

use crate::gpu::{format_gib, GpuInfo, VENDOR_NVIDIA};
use serde::{Deserialize, Serialize};

/// What one physical GPU does inside the virtual GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Role {
    /// Not used.
    #[default]
    Off,
    /// Renders frames and drives the monitor. Frame warp and pacing run here.
    Display,
    /// Renders frames; finished frames are copied to the Display GPU.
    Render,
    /// Takes single passes or small jobs, never whole frames.
    Helper,
}

impl Role {
    pub const ALL: [Role; 4] = [Role::Off, Role::Display, Role::Render, Role::Helper];
    pub fn index(self) -> usize {
        Self::ALL.iter().position(|&r| r == self).unwrap()
    }
    pub fn from_index(i: usize) -> Role {
        Self::ALL.get(i).copied().unwrap_or_default()
    }
}

/// How the work of a frame is divided between the rendering GPUs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SplitMode {
    /// Each GPU renders whole frames in turn (classic SLI AFR).
    #[default]
    AlternateFrame,
    /// Each GPU renders part of the screen of every frame.
    SplitFrame,
    /// Passes of one frame (shadows, lighting, post) go to different GPUs.
    PassSplit,
    /// One GPU per eye (VR).
    VrPerEye,
}

impl SplitMode {
    pub const ALL: [SplitMode; 4] = [
        SplitMode::AlternateFrame,
        SplitMode::SplitFrame,
        SplitMode::PassSplit,
        SplitMode::VrPerEye,
    ];
    pub fn index(self) -> usize {
        Self::ALL.iter().position(|&m| m == self).unwrap()
    }
    pub fn from_index(i: usize) -> SplitMode {
        Self::ALL.get(i).copied().unwrap_or_default()
    }
    pub fn label(self) -> &'static str {
        match self {
            SplitMode::AlternateFrame => "Alternate Frame",
            SplitMode::SplitFrame => "Split Frame",
            SplitMode::PassSplit => "Pass Split",
            SplitMode::VrPerEye => "VR Per-Eye",
        }
    }
}

/// When finished frames are shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Pacing {
    /// On the display's refresh beat.
    #[default]
    DisplayTick,
    /// Evened out to the average of recent frame times.
    Smoothed,
}

impl Pacing {
    pub const ALL: [Pacing; 2] = [Pacing::DisplayTick, Pacing::Smoothed];
    pub fn index(self) -> usize {
        Self::ALL.iter().position(|&p| p == self).unwrap()
    }
    pub fn from_index(i: usize) -> Pacing {
        Self::ALL.get(i).copied().unwrap_or_default()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Settings {
    pub mode: SplitMode,
    /// Re-aim each finished frame with the newest mouse input just before it
    /// is shown (Reflex 2 style frame warp).
    pub frame_warp: bool,
    pub pacing: Pacing,
    /// GpuInfo::key of the GPU whose name and ids the game sees.
    /// None = the Display GPU.
    pub presented: Option<String>,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            mode: SplitMode::AlternateFrame,
            frame_warp: true,
            pacing: Pacing::DisplayTick,
            presented: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    /// The plan cannot run until this is fixed.
    Blocker,
    /// Worth knowing; the plan still runs.
    Note,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Issue {
    pub severity: Severity,
    pub text: String,
}

/// The result of combining GPUs. Indices refer to the `gpus` slice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    /// The GPU whose identity the game sees.
    pub presented: Option<usize>,
    pub display: Option<usize>,
    /// Every GPU that renders frames, Display first.
    pub render: Vec<usize>,
    pub helpers: Vec<usize>,
    /// Memory the game is told it has: the smallest rendering GPU, because
    /// each one keeps a full copy of the game's data.
    pub reported_vram: u64,
    pub issues: Vec<Issue>,
}

impl Plan {
    pub fn ready(&self) -> bool {
        !self.issues.iter().any(|i| i.severity == Severity::Blocker)
    }
}

/// First discrete GPU drives the display, other discrete GPUs render,
/// integrated graphics help.
pub fn default_roles(gpus: &[GpuInfo]) -> Vec<Role> {
    let display = gpus
        .iter()
        .position(|g| !g.is_integrated())
        .or(if gpus.is_empty() { None } else { Some(0) });
    gpus.iter()
        .enumerate()
        .map(|(i, g)| {
            if Some(i) == display {
                Role::Display
            } else if g.is_integrated() {
                Role::Helper
            } else {
                Role::Render
            }
        })
        .collect()
}

pub fn build(gpus: &[GpuInfo], roles: &[Role], settings: &Settings) -> Plan {
    let role = |i: usize| roles.get(i).copied().unwrap_or_default();
    let mut issues = Vec::new();
    let blocker = |issues: &mut Vec<Issue>, text: String| {
        issues.push(Issue {
            severity: Severity::Blocker,
            text,
        })
    };
    let note = |issues: &mut Vec<Issue>, text: String| {
        issues.push(Issue {
            severity: Severity::Note,
            text,
        })
    };

    let displays: Vec<usize> = (0..gpus.len())
        .filter(|&i| role(i) == Role::Display)
        .collect();
    match displays.len() {
        0 => blocker(
            &mut issues,
            "Choose one GPU as Display: the card your monitor is plugged into.".into(),
        ),
        1 => {}
        _ => blocker(&mut issues, "Only one GPU can be Display.".into()),
    }
    let display = displays.first().copied();

    let mut render: Vec<usize> = display.into_iter().collect();
    render.extend((0..gpus.len()).filter(|&i| role(i) == Role::Render));
    let helpers: Vec<usize> = (0..gpus.len())
        .filter(|&i| role(i) == Role::Helper)
        .collect();

    let mode = settings.mode;
    match mode {
        SplitMode::AlternateFrame | SplitMode::SplitFrame if render.len() < 2 => blocker(
            &mut issues,
            format!(
                "{} needs at least two rendering GPUs. The Display GPU counts as one.",
                mode.label()
            ),
        ),
        SplitMode::PassSplit if render.len() + helpers.len() < 2 => blocker(
            &mut issues,
            "Pass Split needs a second GPU, as Render or Helper.".into(),
        ),
        SplitMode::VrPerEye if render.len() != 2 => blocker(
            &mut issues,
            "VR Per-Eye needs exactly two rendering GPUs, one for each eye.".into(),
        ),
        _ => {}
    }

    let presented = match &settings.presented {
        Some(key) => match render.iter().copied().find(|&i| &gpus[i].key() == key) {
            Some(i) => Some(i),
            None => {
                if display.is_some() {
                    note(&mut issues, "The chosen identity GPU no longer renders, so the Display GPU's identity is used.".into());
                }
                display
            }
        },
        None => display,
    };

    let reported_vram = render
        .iter()
        .map(|&i| gpus[i].dedicated_vram)
        .min()
        .unwrap_or(0);
    if let Some(&smallest) = render.iter().min_by_key(|&&i| gpus[i].dedicated_vram) {
        if render
            .iter()
            .any(|&i| gpus[i].dedicated_vram != reported_vram)
        {
            note(
                &mut issues,
                format!(
                    "Games will see {}: every rendering GPU keeps a full copy of the game's data, and {} has the least memory.",
                    format_gib(reported_vram),
                    gpus[smallest].name
                ),
            );
        }
    }

    if let Some(p) = presented {
        if gpus[p].vendor_id == VENDOR_NVIDIA
            && render
                .iter()
                .chain(helpers.iter())
                .any(|&i| gpus[i].vendor_id != VENDOR_NVIDIA)
        {
            note(
                &mut issues,
                "The game sees an NVIDIA GPU, so DLSS and Reflex calls run on NVIDIA members only."
                    .into(),
            );
        }
    }

    if matches!(mode, SplitMode::AlternateFrame) {
        for &i in render.iter().filter(|&&i| gpus[i].is_integrated()) {
            note(
                &mut issues,
                format!("{} is integrated graphics. In Alternate Frame it sets the pace for every frame; Helper suits it better.", gpus[i].name),
            );
        }
    }

    Plan {
        presented,
        display,
        render,
        helpers,
        reported_vram,
        issues,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::{VENDOR_AMD, VENDOR_NVIDIA};

    const GIB: u64 = 1 << 30;

    fn gpu(name: &str, vendor: u32, vram: u64) -> GpuInfo {
        GpuInfo {
            name: name.into(),
            vendor_id: vendor,
            device_id: 1,
            luid: 0,
            dedicated_vram: vram,
            shared_memory: 0,
            pci: None,
            kmt_type: 0,
        }
    }

    fn rig() -> Vec<GpuInfo> {
        vec![
            gpu("NVIDIA GeForce RTX 5080", VENDOR_NVIDIA, 16 * GIB),
            gpu("NVIDIA GeForce RTX 5070", VENDOR_NVIDIA, 12 * GIB),
            gpu("AMD Radeon(TM) Graphics", VENDOR_AMD, 512 << 20),
        ]
    }

    fn blockers(p: &Plan) -> usize {
        p.issues
            .iter()
            .filter(|i| i.severity == Severity::Blocker)
            .count()
    }

    #[test]
    fn default_roles_for_two_cards_and_igpu() {
        assert_eq!(
            default_roles(&rig()),
            vec![Role::Display, Role::Render, Role::Helper]
        );
    }

    #[test]
    fn afr_on_5080_plus_5070_reports_12_gb_as_5080() {
        let g = rig();
        let p = build(&g, &default_roles(&g), &Settings::default());
        assert!(p.ready());
        assert_eq!(p.presented, Some(0));
        assert_eq!(p.render, vec![0, 1]);
        assert_eq!(p.helpers, vec![2]);
        assert_eq!(p.reported_vram, 12 * GIB);
        assert!(p
            .issues
            .iter()
            .any(|i| i.text.starts_with("Games will see 12 GB")));
        assert!(p
            .issues
            .iter()
            .any(|i| i.text.contains("NVIDIA members only")));
    }

    #[test]
    fn afr_blocked_with_one_card_but_pass_split_runs() {
        let g = vec![rig().remove(0), rig().remove(2)];
        let roles = default_roles(&g);
        assert_eq!(roles, vec![Role::Display, Role::Helper]);
        let afr = build(&g, &roles, &Settings::default());
        assert!(!afr.ready());
        assert_eq!(blockers(&afr), 1);
        let pass = build(
            &g,
            &roles,
            &Settings {
                mode: SplitMode::PassSplit,
                ..Settings::default()
            },
        );
        assert!(pass.ready());
        assert_eq!(pass.reported_vram, 16 * GIB);
    }

    #[test]
    fn two_displays_is_a_blocker() {
        let g = rig();
        let p = build(
            &g,
            &[Role::Display, Role::Display, Role::Off],
            &Settings::default(),
        );
        assert!(!p.ready());
        assert!(p
            .issues
            .iter()
            .any(|i| i.text == "Only one GPU can be Display."));
    }

    #[test]
    fn vr_needs_exactly_two() {
        let g = rig();
        let s = Settings {
            mode: SplitMode::VrPerEye,
            ..Settings::default()
        };
        assert!(!build(&g, &[Role::Display, Role::Render, Role::Render], &s).ready());
        assert!(build(&g, &[Role::Display, Role::Render, Role::Off], &s).ready());
    }

    #[test]
    fn chosen_identity_is_used_when_it_renders() {
        let g = rig();
        let s = Settings {
            presented: Some(g[1].key()),
            ..Settings::default()
        };
        let p = build(&g, &default_roles(&g), &s);
        assert_eq!(p.presented, Some(1));
        let p = build(
            &g,
            &[Role::Display, Role::Off, Role::Helper],
            &Settings {
                mode: SplitMode::PassSplit,
                ..s
            },
        );
        assert_eq!(p.presented, Some(0));
    }

    #[test]
    fn igpu_rendering_whole_frames_gets_a_note() {
        let g = rig();
        let p = build(
            &g,
            &[Role::Display, Role::Off, Role::Render],
            &Settings::default(),
        );
        assert!(p.ready());
        assert_eq!(p.reported_vram, 512 << 20);
        assert!(p
            .issues
            .iter()
            .any(|i| i.text.starts_with("AMD Radeon(TM) Graphics is integrated")));
    }
}
