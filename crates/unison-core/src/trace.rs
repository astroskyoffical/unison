//! Frame traces: what the runtime layer records during calibration passes.
//!
//! The layer (C++, inside DXVK / VKD3D-Proton / the Vulkan layer) watches a
//! few frames on one GPU and writes this as JSON: every resource, every pass
//! in order with its GPU time, and every access a pass makes. Optional extras:
//! raw dumps of some resources (for codec calibration), camera evidence (for
//! frame warp) and results of validation runs. The calibrator reads only
//! this file, so the same calibrator serves D3D11, D3D12 and Vulkan games.

use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphicsApi {
    D3d11,
    D3d12,
    Vulkan,
}

/// Pixel formats the calibrator needs to tell apart. Anything else maps to
/// the closest size class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Format {
    Rgba8,
    Rgb10a2,
    R11g11b10f,
    Rgba16f,
    Rg16f,
    R16f,
    R32f,
    D32f,
    D24s8,
    /// Depth 32-bit float + stencil, stored as two 32-bit words.
    D32fS8,
    R8,
    /// Untyped buffer, treated as 32-bit words.
    Buffer,
}

impl Format {
    pub fn bytes_per_pixel(self) -> u32 {
        match self {
            Format::Rgba8
            | Format::Rgb10a2
            | Format::R11g11b10f
            | Format::R32f
            | Format::D32f
            | Format::D24s8 => 4,
            Format::Rgba16f => 8,
            Format::Rg16f => 4,
            Format::R16f => 2,
            Format::D32fS8 => 8,
            Format::R8 => 1,
            Format::Buffer => 4,
        }
    }

    /// How codecs see the data: (bytes per word, words per pixel, words are floats).
    pub fn words(self) -> (u8, u8, bool) {
        match self {
            Format::Rgba8 => (1, 4, false),
            Format::R8 => (1, 1, false),
            Format::Rgba16f => (2, 4, true),
            Format::Rg16f => (2, 2, true),
            Format::R16f => (2, 1, true),
            Format::R32f | Format::D32f => (4, 1, true),
            Format::D32fS8 => (4, 2, false),
            Format::Rgb10a2 | Format::R11g11b10f | Format::D24s8 | Format::Buffer => (4, 1, false),
        }
    }

    pub fn is_depth(self) -> bool {
        matches!(self, Format::D32f | Format::D24s8 | Format::D32fS8)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Resource {
    pub id: u32,
    pub name: String,
    pub format: Format,
    pub width: u32,
    #[serde(default = "one")]
    pub height: u32,
    #[serde(default = "one")]
    pub layers: u32,
    #[serde(default = "one")]
    pub mips: u32,
    /// Size of a buffer in bytes (images compute their own).
    #[serde(default)]
    pub bytes: Option<u64>,
    /// This image is what gets shown on screen.
    #[serde(default)]
    pub presented: bool,
}

fn one() -> u32 {
    1
}

impl Resource {
    pub fn size_bytes(&self) -> u64 {
        if let Some(b) = self.bytes {
            return b;
        }
        let base = self.width as u64
            * self.height as u64
            * self.format.bytes_per_pixel() as u64
            * self.layers as u64;
        if self.mips > 1 {
            base * 4 / 3
        } else {
            base
        }
    }

    /// Same shape as the screen (or the internal render resolution before an
    /// upscaler): aspect within 2 % and at least a quarter of its width.
    pub fn is_screen_shaped(&self, screen_w: u32, screen_h: u32) -> bool {
        if self.bytes.is_some() || self.height <= 1 || screen_h == 0 {
            return false;
        }
        let a = self.width as f64 / self.height as f64;
        let s = screen_w as f64 / screen_h as f64;
        (a / s - 1.0).abs() < 0.02 && self.width * 4 >= screen_w
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccessMode {
    Read,
    Write,
    ReadWrite,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Access {
    pub resource: u32,
    pub mode: AccessMode,
    /// Previous contents are thrown away first (Vulkan loadOp CLEAR /
    /// DONT_CARE, barrier from UNDEFINED, D3D12 Discard, D3D11 full clear).
    #[serde(default)]
    pub discard: bool,
    /// Area written or read, x, y, width, height. None = whole resource.
    #[serde(default)]
    pub region: Option<[u32; 4]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PassKind {
    Graphics,
    Compute,
    RayTracing,
    Copy,
    /// A DLSS / FSR / XeSS evaluate call, or an engine TAA-upscale pass.
    Upscaler,
    Present,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Pass {
    pub name: String,
    pub kind: PassKind,
    pub gpu_ms: f64,
    pub accesses: Vec<Access>,
    /// How far, in pixels, this pass reads around each pixel of a screen
    /// image (blur radius, TAA neighbourhood). None = unknown.
    #[serde(default)]
    pub halo_px: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Frame {
    pub index: u64,
    pub passes: Vec<Pass>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum CameraSource {
    /// The engine hands the camera over (our own Crysis fork).
    Engine,
    /// View matrix found in a constant buffer by correlating it with mouse input.
    ConstantBuffer { resource: u32, offset: u32 },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraEvidence {
    pub source: CameraSource,
    /// 0..1: how well camera rotation followed mouse input over the trace.
    pub confidence: f64,
    #[serde(default)]
    pub fov_deg: Option<f64>,
}

/// A raw dump of one resource in one frame, tightly packed rows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sample {
    pub resource: u32,
    pub frame: u64,
    /// Path relative to the trace file.
    pub path: String,
    /// Size of the dump if it is a crop; None = the whole resource (mip 0,
    /// layer 0).
    #[serde(default)]
    pub width: Option<u32>,
    #[serde(default)]
    pub height: Option<u32>,
}

/// Result of running a split mode on several GPUs and comparing every frame
/// with a single-GPU reference (see `validate`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValidationRun {
    pub mode: String,
    pub frames: u32,
    pub exact: bool,
    pub psnr_db_min: f64,
    pub flicker: f64,
    /// Resources whose copies differed; the calibrator reclassifies them.
    #[serde(default)]
    pub mismatched_resources: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Trace {
    pub game: String,
    pub api: GraphicsApi,
    /// Output resolution.
    pub width: u32,
    pub height: u32,
    /// The game renders two eye views (VR).
    #[serde(default)]
    pub stereo: bool,
    /// GPU the trace was recorded on; pass times are on this GPU.
    pub gpu: String,
    pub resources: Vec<Resource>,
    pub frames: Vec<Frame>,
    #[serde(default)]
    pub camera: Option<CameraEvidence>,
    #[serde(default)]
    pub samples: Vec<Sample>,
    #[serde(default)]
    pub validation: Vec<ValidationRun>,
}

impl Trace {
    pub fn load(path: &Path) -> anyhow::Result<Trace> {
        Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
    }

    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        std::fs::write(path, serde_json::to_string_pretty(self)?)?;
        Ok(())
    }

    pub fn resource(&self, id: u32) -> Option<&Resource> {
        self.resources.iter().find(|r| r.id == id)
    }

    pub fn presented(&self) -> Option<&Resource> {
        self.resources.iter().find(|r| r.presented)
    }
}
