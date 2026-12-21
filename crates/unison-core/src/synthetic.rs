//! A synthetic trace of a typical modern game frame (deferred lighting,
//! temporal upscaler from 1440p to 4K, bloom, UI, particles), with timings in
//! the range of an RTX 5080. Used by tests and for trying the calibrator
//! before the runtime layer records real games. Never presented as a real
//! game's data.

use crate::trace::*;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f64) / ((1u64 << 31) as f64)
    }
}

fn res(id: u32, name: &str, format: Format, width: u32, height: u32) -> Resource {
    Resource {
        id,
        name: name.into(),
        format,
        width,
        height,
        layers: 1,
        mips: 1,
        bytes: None,
        presented: false,
    }
}

fn buf(id: u32, name: &str, bytes: u64) -> Resource {
    Resource {
        id,
        name: name.into(),
        format: Format::Buffer,
        width: 0,
        height: 1,
        layers: 1,
        mips: 1,
        bytes: Some(bytes),
        presented: false,
    }
}

fn r(id: u32) -> Access {
    Access {
        resource: id,
        mode: AccessMode::Read,
        discard: false,
        region: None,
    }
}
fn w(id: u32) -> Access {
    Access {
        resource: id,
        mode: AccessMode::Write,
        discard: true,
        region: None,
    }
}
fn rw(id: u32) -> Access {
    Access {
        resource: id,
        mode: AccessMode::ReadWrite,
        discard: false,
        region: None,
    }
}

pub const ATLAS: u32 = 0;
pub const MESH: u32 = 1;
pub const SHADOWS: u32 = 2;
pub const DEPTH: u32 = 3;
pub const GB_ALBEDO: u32 = 4;
pub const GB_NORMALS: u32 = 5;
pub const MOTION: u32 = 6;
pub const HDR: u32 = 7;
pub const SSAO: u32 = 8;
pub const EXPOSURE: u32 = 9;
pub const HISTORY: u32 = 10;
pub const UPSCALED: u32 = 11;
pub const BLOOM: u32 = 12;
pub const UI: u32 = 13;
pub const BACKBUFFER: u32 = 14;
pub const UNUSED: u32 = 15;
pub const PARTICLES: u32 = 16;

pub fn taa_game(frames: u64) -> Trace {
    let (iw, ih) = (2560, 1440);
    let (ow, oh) = (3840, 2160);
    let mut shadows = res(SHADOWS, "shadow_cascades", Format::D32f, 4096, 4096);
    shadows.layers = 4;
    let mut atlas = res(ATLAS, "albedo_texture_atlas", Format::Rgba8, 4096, 4096);
    atlas.mips = 13;
    let mut bloom = res(BLOOM, "bloom_chain", Format::Rgba16f, 1920, 1080);
    bloom.mips = 6;
    let mut back = res(BACKBUFFER, "backbuffer", Format::Rgba8, ow, oh);
    back.presented = true;
    let resources = vec![
        atlas,
        buf(MESH, "mesh_buffer", 256 << 20),
        shadows,
        res(DEPTH, "scene_depth", Format::D32f, iw, ih),
        res(GB_ALBEDO, "gbuffer_albedo", Format::Rgba8, iw, ih),
        res(GB_NORMALS, "gbuffer_normals", Format::Rgb10a2, iw, ih),
        res(MOTION, "motion_vectors", Format::Rg16f, iw, ih),
        res(HDR, "hdr_lighting", Format::Rgba16f, iw, ih),
        res(SSAO, "ssao", Format::R8, iw, ih),
        buf(EXPOSURE, "auto_exposure", 256),
        res(HISTORY, "taa_history", Format::Rgba16f, ow, oh),
        res(UPSCALED, "upscaled_color", Format::Rgba16f, ow, oh),
        bloom,
        res(UI, "ui_overlay", Format::Rgba8, ow, oh),
        back,
        res(UNUSED, "unused_debug_target", Format::R8, 64, 64),
        buf(PARTICLES, "particle_state", 8 << 20),
    ];

    let mut rng = Lcg(7);
    let mut out = Vec::new();
    for index in 0..frames {
        let mut j = |ms: f64| ms * (0.98 + 0.04 * rng.next());
        let mut ui = rw(UI);
        ui.region = Some([0, 0, ow / 4, oh / 4]);
        let pass = |name: &str, kind, gpu_ms, accesses, halo_px| Pass {
            name: name.into(),
            kind,
            gpu_ms,
            accesses,
            halo_px,
        };
        let passes = vec![
            pass(
                "particle_sim",
                PassKind::Compute,
                j(0.15),
                vec![rw(PARTICLES)],
                None,
            ),
            pass(
                "shadows",
                PassKind::Graphics,
                j(1.6),
                vec![r(MESH), w(SHADOWS)],
                None,
            ),
            pass(
                "gbuffer",
                PassKind::Graphics,
                j(2.4),
                vec![
                    r(MESH),
                    r(ATLAS),
                    w(DEPTH),
                    w(GB_ALBEDO),
                    w(GB_NORMALS),
                    w(MOTION),
                ],
                Some(0),
            ),
            pass(
                "ssao",
                PassKind::Compute,
                j(0.6),
                vec![r(DEPTH), r(GB_NORMALS), w(SSAO)],
                Some(16),
            ),
            pass(
                "lighting",
                PassKind::Compute,
                j(2.8),
                vec![
                    r(GB_ALBEDO),
                    r(GB_NORMALS),
                    r(DEPTH),
                    r(SSAO),
                    r(SHADOWS),
                    r(PARTICLES),
                    w(HDR),
                ],
                Some(1),
            ),
            pass(
                "taa_upscale",
                PassKind::Upscaler,
                j(1.3),
                vec![
                    r(HDR),
                    r(DEPTH),
                    r(MOTION),
                    rw(HISTORY),
                    r(EXPOSURE),
                    w(UPSCALED),
                ],
                Some(2),
            ),
            pass(
                "exposure",
                PassKind::Compute,
                j(0.05),
                vec![r(UPSCALED), rw(EXPOSURE)],
                None,
            ),
            pass(
                "bloom",
                PassKind::Compute,
                j(0.7),
                vec![r(UPSCALED), w(BLOOM)],
                Some(32),
            ),
            pass("ui", PassKind::Graphics, j(0.3), vec![ui], Some(0)),
            pass(
                "tonemap",
                PassKind::Graphics,
                j(0.9),
                vec![r(UPSCALED), r(BLOOM), r(UI), r(EXPOSURE), w(BACKBUFFER)],
                Some(0),
            ),
            pass("present", PassKind::Present, 0.0, vec![r(BACKBUFFER)], None),
        ];
        out.push(Frame { index, passes });
    }

    let samples = [DEPTH, MOTION, HISTORY, GB_NORMALS, BACKBUFFER, EXPOSURE]
        .iter()
        .map(|&id| Sample {
            resource: id,
            frame: frames.saturating_sub(1),
            path: format!("samples/{id}.bin"),
            width: Some(256),
            height: Some(144),
        })
        .collect();

    Trace {
        game: "Synthetic TAA game".into(),
        api: GraphicsApi::D3d12,
        width: ow,
        height: oh,
        stereo: false,
        gpu: "NVIDIA GeForce RTX 5080".into(),
        resources,
        frames: out,
        camera: Some(CameraEvidence {
            source: CameraSource::ConstantBuffer {
                resource: 900,
                offset: 64,
            },
            confidence: 0.93,
            fov_deg: Some(90.0),
        }),
        samples,
        validation: Vec::new(),
    }
}

/// Deterministic sample contents for a synthetic resource: smooth fields with
/// edges, like real depth, motion and colour. `w` x `h` pixels.
pub fn sample_data(format: Format, id: u32, w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((w * h * format.bytes_per_pixel()) as usize);
    let mut rng = Lcg(id as u64 + 99);
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
            // A tilted floor plane with a box in front of it.
            let in_box = fx > 0.4 && fx < 0.6 && fy > 0.3 && fy < 0.7;
            match format {
                Format::D32f => {
                    let z = if in_box {
                        0.2 + 0.01 * fx
                    } else {
                        0.5 + 0.4 * fy
                    };
                    out.extend_from_slice(&z.to_le_bytes());
                }
                Format::Rg16f => {
                    let (mx, my) = if in_box {
                        (2.5f32, -1.0f32)
                    } else {
                        (0.5 + fx, 0.25 * fy)
                    };
                    out.extend_from_slice(&f16_bits(mx).to_le_bytes());
                    out.extend_from_slice(&f16_bits(my).to_le_bytes());
                }
                Format::Rgba16f => {
                    let n = (rng.next() as f32 - 0.5) * 0.01;
                    let c = if in_box {
                        [0.8, 0.3, 0.2]
                    } else {
                        [0.2 + 0.5 * fy, 0.4, 0.6 - 0.3 * fx]
                    };
                    for v in c {
                        out.extend_from_slice(&f16_bits(v + n).to_le_bytes());
                    }
                    out.extend_from_slice(&f16_bits(1.0).to_le_bytes());
                }
                Format::Rgb10a2 => {
                    let n = if in_box {
                        [512u32, 900, 300]
                    } else {
                        [500, 520, 1000]
                    };
                    let v = n[0] | (n[1] << 10) | (n[2] << 20) | (3 << 30);
                    out.extend_from_slice(&v.to_le_bytes());
                }
                Format::Rgba8 => {
                    let n = (rng.next() * 3.0) as u8;
                    let c = if in_box {
                        [200u8, 80, 50]
                    } else {
                        [(60.0 + 120.0 * fy) as u8, 100, (150.0 - 80.0 * fx) as u8]
                    };
                    out.extend_from_slice(&[c[0].saturating_add(n), c[1], c[2], 255]);
                }
                _ => out.extend_from_slice(&vec![0u8; format.bytes_per_pixel() as usize]),
            }
        }
    }
    out
}

/// f32 -> IEEE half bits (round toward zero; good enough for test data).
pub fn f16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    sign | ((exp as u16) << 10) | ((b >> 13) & 0x3ff) as u16
}
