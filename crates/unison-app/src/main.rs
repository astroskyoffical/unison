#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use slint::{Color, ModelRc, SharedString, VecModel};
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use unison_core::config::{Config, Game};
use unison_core::game::{scan_file, Scan};
use unison_core::gpu::{self, format_gib, GpuInfo, VENDOR_AMD, VENDOR_INTEL, VENDOR_NVIDIA};
use unison_core::plan::{self, Pacing, Plan, Role, Severity, SplitMode};

slint::include_modules!();

mod live;

/// Benchmark run for SuperTuxKart: Vulkan, AI drives one lap, no menus.
const STK_ARGS: &str = "--render-driver=vulkan --track=lighthouse --profile-laps=1 --numkarts=4 --no-start-screen --screensize=1600x900 --no-sound";

fn default_args(exe: &Path) -> String {
    match exe.file_name().map(|n| n.to_string_lossy().to_lowercase()) {
        Some(n) if n == "supertuxkart.exe" => STK_ARGS.into(),
        _ => String::new(),
    }
}

struct State {
    gpus: Vec<GpuInfo>,
    config: Config,
    config_path: PathBuf,
    scans: HashMap<PathBuf, Result<Scan, String>>,
    status: String,
    /// Set by a successful "Add Game" so the text field is emptied.
    clear_input: bool,
    live: live::Live,
}

impl State {
    fn roles(&self) -> Vec<Role> {
        let defaults = plan::default_roles(&self.gpus);
        self.gpus
            .iter()
            .zip(defaults)
            .map(|(g, d)| self.config.roles.get(&g.key()).copied().unwrap_or(d))
            .collect()
    }

    fn plan(&self) -> Plan {
        plan::build(&self.gpus, &self.roles(), &self.config.settings)
    }

    fn save(&mut self) {
        if let Err(e) = self.config.save(&self.config_path) {
            self.status = format!("Could not save settings: {e}");
        }
    }

    fn scan(&mut self, exe: &Path) {
        let result = scan_file(exe).map_err(|e| e.to_string());
        self.scans.insert(exe.to_path_buf(), result);
    }
}

/// "NVIDIA GeForce RTX 5080" -> "GeForce RTX 5080"; "AMD Radeon(TM) Graphics" -> "Radeon Graphics".
fn display_name(name: &str) -> String {
    let cleaned = name
        .replace("(TM)", "")
        .replace("(R)", "")
        .replace("  ", " ");
    let trimmed = cleaned.trim();
    for prefix in ["NVIDIA ", "AMD ", "Intel "] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            return rest.trim().to_string();
        }
    }
    trimmed.to_string()
}

/// "NVIDIA GeForce RTX 5080" -> "RTX 5080".
fn short_name(name: &str) -> String {
    let d = display_name(name);
    d.strip_prefix("GeForce ").map(str::to_string).unwrap_or(d)
}

fn role_label(role: Role) -> &'static str {
    match role {
        Role::Off => "Off",
        Role::Display => "Display · renders",
        Role::Render => "Renders",
        Role::Helper => "Helper",
    }
}

fn role_tint(role: Role) -> Color {
    match role {
        Role::Display => Color::from_rgb_u8(0x0a, 0x84, 0xff),
        Role::Render => Color::from_rgb_u8(0x30, 0xd1, 0x58),
        Role::Helper => Color::from_rgb_u8(0xbf, 0x5a, 0xf2),
        Role::Off => Color::from_rgb_u8(0x8e, 0x8e, 0x93),
    }
}

fn vendor_badge(g: &GpuInfo) -> (&'static str, Color) {
    match g.vendor_id {
        VENDOR_NVIDIA => ("N", Color::from_rgb_u8(0x76, 0xb9, 0x00)),
        VENDOR_AMD => ("A", Color::from_rgb_u8(0xed, 0x1c, 0x24)),
        VENDOR_INTEL => ("I", Color::from_rgb_u8(0x00, 0x71, 0xc5)),
        _ => ("?", Color::from_rgb_u8(0x8e, 0x8e, 0x93)),
    }
}

fn mode_description(mode: SplitMode) -> &'static str {
    match mode {
        SplitMode::AlternateFrame => "Each GPU renders whole frames in turn. The highest frame rate; frame warp keeps it responsive.",
        SplitMode::SplitFrame => "Every frame is divided across the GPUs by screen area. Lower time per frame; the split line balances unequal cards.",
        SplitMode::PassSplit => "Parts of each frame, such as shadows or post-processing, run on another GPU. Works with a Helper such as integrated graphics.",
        SplitMode::VrPerEye => "One GPU per eye. The natural fit for VR: the two eyes barely depend on each other.",
    }
}

fn model<T: Clone + 'static>(v: Vec<T>) -> ModelRc<T> {
    ModelRc::new(VecModel::from(v))
}

fn refresh(ui: &AppWindow, s: &State) {
    let roles = s.roles();
    let p = s.plan();

    ui.set_gpus(model(
        s.gpus
            .iter()
            .zip(&roles)
            .map(|(g, &r)| {
                let (badge, color) = vendor_badge(g);
                let kind = if g.is_integrated() {
                    "Integrated"
                } else {
                    "Discrete"
                };
                GpuRow {
                    name: g.name.clone().into(),
                    detail: format!(
                        "{} · {} · {} memory",
                        g.vendor_name(),
                        kind,
                        format_gib(g.dedicated_vram)
                    )
                    .into(),
                    badge: badge.into(),
                    badge_color: color,
                    role: r.index() as i32,
                }
            })
            .collect(),
    ));

    let members: Vec<usize> = p.render.iter().chain(p.helpers.iter()).copied().collect();
    ui.set_members(model(
        members
            .iter()
            .map(|&i| MemberChip {
                name: short_name(&s.gpus[i].name).into(),
                role: role_label(roles[i]).into(),
                tint: role_tint(roles[i]),
            })
            .collect(),
    ));

    match p.presented {
        Some(i) => {
            ui.set_presented_name(display_name(&s.gpus[i].name).into());
            let n = members.len();
            ui.set_presented_sub(
                format!(
                    "{} {} working as one  ·  {} reported to games",
                    n,
                    if n == 1 { "GPU" } else { "GPUs" },
                    format_gib(p.reported_vram)
                )
                .into(),
            );
        }
        None => {
            ui.set_presented_name("No GPU selected".into());
            ui.set_presented_sub("Choose a Display GPU on the GPUs page.".into());
        }
    }

    ui.set_issues(model(
        p.issues
            .iter()
            .map(|i| IssueRow {
                text: i.text.clone().into(),
                blocker: i.severity == Severity::Blocker,
            })
            .collect(),
    ));
    ui.set_ready(p.ready());

    let settings = &s.config.settings;
    ui.set_mode(settings.mode.index() as i32);
    ui.set_mode_title(settings.mode.label().into());
    ui.set_mode_description(mode_description(settings.mode).into());
    ui.set_frame_warp(settings.frame_warp);
    ui.set_pacing(settings.pacing.index() as i32);
    ui.set_identity_options(model(
        p.render
            .iter()
            .map(|&i| SharedString::from(short_name(&s.gpus[i].name)))
            .collect(),
    ));
    ui.set_identity(
        p.presented
            .and_then(|pi| p.render.iter().position(|&i| i == pi))
            .map(|x| x as i32)
            .unwrap_or(-1),
    );

    ui.set_games(model(
        s.config
            .games
            .iter()
            .map(|g| {
                let (apis, hint) = match s.scans.get(&g.exe) {
                    Some(Ok(scan)) => (scan.summary(), scan.multi_gpu_hint().to_string()),
                    Some(Err(e)) => ("Could not read the file".to_string(), e.clone()),
                    None => ("Not scanned".to_string(), String::new()),
                };
                GameRow {
                    name: g.name.clone().into(),
                    path: g.exe.display().to_string().into(),
                    apis: apis.into(),
                    hint: hint.into(),
                }
            })
            .collect(),
    ));

    let discrete = s.gpus.iter().filter(|g| !g.is_integrated()).count();
    let integrated = s.gpus.len() - discrete;
    ui.set_gpu_count_text(format!("{discrete} discrete · {integrated} integrated GPU").into());

    let check = |title: &str, detail: String, state: i32| CheckRow {
        title: title.into(),
        detail: detail.into(),
        state,
    };
    ui.set_checks(model(vec![
        check(
            "GPUs found",
            s.gpus
                .iter()
                .map(|g| short_name(&g.name))
                .collect::<Vec<_>>()
                .join(", "),
            if s.gpus.is_empty() { 1 } else { 0 },
        ),
        check(
            "Display GPU chosen",
            p.display
                .map(|i| format!("{} drives the monitor", short_name(&s.gpus[i].name)))
                .unwrap_or("None".into()),
            if p.display.is_some() { 0 } else { 1 },
        ),
        check(
            "Second rendering GPU",
            format!(
                "{} rendering {}, {} {}",
                p.render.len(),
                if p.render.len() == 1 { "GPU" } else { "GPUs" },
                p.helpers.len(),
                if p.helpers.len() == 1 {
                    "helper"
                } else {
                    "helpers"
                }
            ),
            if p.render.len() >= 2 { 0 } else { 1 },
        ),
        check(
            "Vulkan device groups",
            "Whether the driver already links GPUs. Unison builds its own link either way.".into(),
            2,
        ),
        check(
            "Memory shared between GPUs",
            "Cross-adapter heaps and external memory, for copying frames between cards.".into(),
            2,
        ),
        check(
            "PCIe link speed",
            "Lane width and generation of each card's slot, which sets the copy budget.".into(),
            2,
        ),
        check(
            "Runtime layer",
            "The Vulkan layer that runs the game on several GPUs. Next step of the project.".into(),
            2,
        ),
    ]));

    ui.set_status_text(s.status.clone().into());
}

/// Name the game is shown: "Unison (RTX 5080 + Radeon Graphics)".
fn identity(s: &State) -> String {
    let p = s.plan();
    let names: Vec<String> = p
        .render
        .iter()
        .chain(p.helpers.iter())
        .map(|&i| short_name(&s.gpus[i].name))
        .collect();
    format!("Unison ({})", names.join(" + "))
}

fn apply_live(ui: &AppWindow, s: &State) {
    let game = s
        .config
        .games
        .iter()
        .find(|g| !g.args.is_empty())
        .or(s.config.games.first());
    let label = game
        .map(|g| format!("Calibrate {}", g.name))
        .unwrap_or_else(|| "Add a game first".into());
    s.live.apply(ui, game.is_some(), &label);
}

fn main() -> anyhow::Result<()> {
    let config_path = Config::default_path();
    let config = Config::load(&config_path).unwrap_or_default();
    let gpus = gpu::enumerate().unwrap_or_default();
    let mut state = State {
        gpus,
        config,
        config_path,
        scans: HashMap::new(),
        status: String::new(),
        clear_input: false,
        live: live::Live::default(),
    };
    // SuperTuxKart unpacked in games/ is added once, ready for a live calibration.
    let stk = std::env::current_dir()
        .unwrap_or_default()
        .join(r"games\stk\SuperTuxKart-1.5-win\stk-code\build-x86_64\bin\supertuxkart.exe");
    if stk.is_file() && !state.config.games.iter().any(|g| g.exe == stk) {
        state.config.games.push(Game {
            name: "SuperTuxKart".into(),
            exe: stk,
            args: STK_ARGS.into(),
        });
        state.save();
    }
    for exe in state
        .config
        .games
        .iter()
        .map(|g| g.exe.clone())
        .collect::<Vec<_>>()
    {
        state.scan(&exe);
    }

    let ui = AppWindow::new()?;
    // UNISON_START_PAGE=0..5 opens a page directly (used for screenshots).
    if let Some(page) = std::env::var("UNISON_START_PAGE")
        .ok()
        .and_then(|v| v.parse::<i32>().ok())
    {
        ui.set_page(page.clamp(0, 5));
    }
    let state = Rc::new(RefCell::new(state));
    refresh(&ui, &state.borrow());

    // Every callback changes the state, saves, and redraws from the state.
    macro_rules! on {
        ($setter:ident, |$s:ident $(, $arg:ident : $ty:ty)*| $body:block) => {{
            let ui_weak = ui.as_weak();
            let state = state.clone();
            ui.$setter(move |$($arg: $ty),*| {
                let ui = ui_weak.unwrap();
                {
                    let mut guard = state.borrow_mut();
                    let $s: &mut State = &mut guard;
                    $body
                }
                if std::mem::take(&mut state.borrow_mut().clear_input) {
                    ui.set_new_game_path(SharedString::new());
                }
                refresh(&ui, &state.borrow());
            });
        }};
    }

    on!(on_role_changed, |s, gpu_index: i32, role: i32| {
        if let Some(g) = s.gpus.get(gpu_index as usize) {
            s.config
                .roles
                .insert(g.key(), Role::from_index(role as usize));
            s.status.clear();
            s.save();
        }
    });
    on!(on_mode_changed, |s, i: i32| {
        s.config.settings.mode = SplitMode::from_index(i as usize);
        s.save();
    });
    on!(on_warp_changed, |s, on: bool| {
        s.config.settings.frame_warp = on;
        s.save();
    });
    on!(on_pacing_changed, |s, i: i32| {
        s.config.settings.pacing = Pacing::from_index(i as usize);
        s.save();
    });
    on!(on_identity_changed, |s, i: i32| {
        let p = s.plan();
        if let Some(&gi) = p.render.get(i as usize) {
            s.config.settings.presented = Some(s.gpus[gi].key());
            s.save();
        }
    });
    on!(on_add_game, |s, raw: SharedString| {
        let path = PathBuf::from(raw.trim().trim_matches('"'));
        let is_exe = path
            .extension()
            .map(|e| e.eq_ignore_ascii_case("exe"))
            .unwrap_or(false);
        if !is_exe || !path.is_file() {
            s.status = "That isn't an .exe file that exists. Check the path.".into();
        } else if s.config.games.iter().any(|g| g.exe == path) {
            s.status = "That game is already in the list.".into();
        } else {
            let name = path
                .file_stem()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();
            s.scan(&path);
            let args = default_args(&path);
            s.config.games.push(Game {
                name,
                exe: path,
                args,
            });
            s.status.clear();
            s.save();
            s.clear_input = true;
        }
    });
    on!(on_remove_game, |s, i: i32| {
        if (i as usize) < s.config.games.len() {
            let g = s.config.games.remove(i as usize);
            s.scans.remove(&g.exe);
            s.status.clear();
            s.save();
        }
    });
    on!(on_engage, |s| {
        let p = s.plan();
        s.status = if p.ready() {
            "Plan is valid. Launching games comes with the runtime layer, the next build step."
                .into()
        } else {
            "Fix the items above first.".into()
        };
    });

    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_launch_calibration(move || {
            let ui = ui_weak.unwrap();
            let mut guard = state.borrow_mut();
            let s: &mut State = &mut guard;
            let game = s
                .config
                .games
                .iter()
                .find(|g| !g.args.is_empty())
                .or(s.config.games.first())
                .cloned();
            match game {
                Some(game) => {
                    let ident = identity(s);
                    if let Err(e) = s.live.launch(&game, &ident) {
                        s.live.message = e;
                    }
                }
                None => s.live.message = "Add a game on the Games page first.".into(),
            }
            apply_live(&ui, s);
        });
    }
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        ui.on_capture_now(move || {
            let ui = ui_weak.unwrap();
            let mut guard = state.borrow_mut();
            guard.live.request_capture();
            apply_live(&ui, &guard);
        });
    }
    // Follow the running game a few times a second.
    let timer = slint::Timer::default();
    {
        let ui_weak = ui.as_weak();
        let state = state.clone();
        timer.start(
            slint::TimerMode::Repeated,
            std::time::Duration::from_millis(150),
            move || {
                let Some(ui) = ui_weak.upgrade() else { return };
                let mut guard = state.borrow_mut();
                guard.live.poll();
                apply_live(&ui, &guard);
            },
        );
    }
    apply_live(&ui, &state.borrow());

    ui.run()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        assert_eq!(display_name("NVIDIA GeForce RTX 5080"), "GeForce RTX 5080");
        assert_eq!(short_name("NVIDIA GeForce RTX 5080"), "RTX 5080");
        assert_eq!(display_name("AMD Radeon(TM) Graphics"), "Radeon Graphics");
        assert_eq!(short_name("AMD Radeon(TM) Graphics"), "Radeon Graphics");
    }
}
