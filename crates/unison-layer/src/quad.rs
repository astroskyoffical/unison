//! Quad view, the Unison way: the twin renders an inner view (the same
//! camera with a narrower field of view) without knowing the game's camera.
//!
//! Every 3D vertex shader ends by writing the clip-space position. On the
//! twin, a copy of each 3D vertex shader scales that position before it
//! returns: x' = k x + ox w, y' = k y + oy w. That is the projection of the
//! same camera zoomed by k around (ox, oy): an inner view. The game's
//! culling stays valid (it culls to the wider view).
//!
//! - 3D or not: a vertex shader whose code reads constant data (uniform,
//!   push constant or storage buffers) computes its position from the
//!   camera; full-screen post-effect shaders do not, and are left alone.
//! - Each 3D graphics pipeline gets a zoomed twin variant; it is bound only
//!   in scene passes (the frame's shape, at least half its width), so shadow
//!   maps keep the normal pipeline.
//! - The twin's pipelines must be whole (monolithic): in quad mode the layer
//!   hides VK_EXT_graphics_pipeline_library from the game.

use crate::twin::{self, Twin};
use ash::vk;
use ash::vk::Handle;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// Zoomed views are bound (live switch); variants exist from launch.
pub static ON: AtomicBool = AtomicBool::new(false);
pub static VARIANTS: AtomicU64 = AtomicU64::new(0);
pub static SKIPPED: AtomicU64 = AtomicU64::new(0);
/// Diagnostic: zoom only scene passes of this width (0 = all).
pub static ONLY_W: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// SPIR-V
// ---------------------------------------------------------------------------

const OP_ENTRY_POINT: u32 = 15;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_COMPOSITE_INSERT: u32 = 82;
const OP_FADD: u32 = 129;
const OP_FMUL: u32 = 133;
const OP_RETURN: u32 = 253;

const DEC_BUILTIN: u32 = 11;
const BUILTIN_POSITION: u32 = 0;
const SC_UNIFORM: u32 = 2;
const SC_OUTPUT: u32 = 3;
const SC_PUSH_CONSTANT: u32 = 9;
const SC_STORAGE_BUFFER: u32 = 12;
const EXEC_VERTEX: u32 = 0;
const EXEC_TESS_EVAL: u32 = 2;
const EXEC_GEOMETRY: u32 = 3;

/// The stage that writes the final clip position.
fn last_geometry_stage(model: u32) -> bool {
    matches!(model, EXEC_VERTEX | EXEC_TESS_EVAL | EXEC_GEOMETRY)
}

fn insts(w: &[u32]) -> Vec<(usize, u32, usize)> {
    // (offset, opcode, word count)
    let mut v = Vec::new();
    let mut i = 5;
    while i < w.len() {
        let n = (w[i] >> 16) as usize;
        if n == 0 {
            break;
        }
        v.push((i, w[i] & 0xffff, n));
        i += n;
    }
    v
}

/// A vertex shader that reads constant data (it computes its position from
/// the camera), as opposed to a full-screen pass.
pub fn is_3d_vertex(w: &[u32]) -> bool {
    if w.len() < 5 || w[0] != 0x0723_0203 {
        return false;
    }
    let ins = insts(w);
    let vertex = ins
        .iter()
        .any(|&(o, op, _)| op == OP_ENTRY_POINT && last_geometry_stage(w[o + 1]));
    if !vertex {
        return false;
    }
    let mut var_sc: HashMap<u32, u32> = HashMap::new();
    for &(o, op, _) in &ins {
        if op == OP_VARIABLE {
            var_sc.insert(w[o + 2], w[o + 3]);
        }
    }
    ins.iter().any(|&(o, op, _)| {
        (op == OP_LOAD || op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_ACCESS_CHAIN)
            && matches!(
                var_sc.get(&w[o + 3]),
                Some(&SC_UNIFORM) | Some(&SC_PUSH_CONSTANT) | Some(&SC_STORAGE_BUFFER)
            )
    })
}

/// The vertex shader with its clip position zoomed: x' = k x + ox w,
/// y' = k y + oy w, applied where the position is STORED (never read back
/// from the output: drivers can mishandle that). Component stores to x and
/// y are scaled by k (a centred inner view needs no w); whole-vector stores
/// get the full transform.
pub fn zoom(w: &[u32], k: f32, ox: f32, oy: f32) -> Option<Vec<u32>> {
    if w.len() < 5 || w[0] != 0x0723_0203 {
        return None;
    }
    let ins = insts(w);
    let mut bound = w[3];
    let mut fresh = || {
        bound += 1;
        bound - 1
    };
    if !ins
        .iter()
        .any(|&(o, op, _)| op == OP_ENTRY_POINT && last_geometry_stage(w[o + 1]))
    {
        return None;
    }
    let mut float_t = None;
    let mut vec4_t = None;
    let mut pos_var = None;
    let mut pos_member: Option<(u32, u32)> = None;
    let mut ptr_types: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut vars: Vec<(u32, u32, u32)> = Vec::new();
    let mut consts: HashMap<u32, u32> = HashMap::new();
    let mut first_fn = None;
    for &(o, op, n) in &ins {
        match op {
            OP_TYPE_FLOAT if w[o + 2] == 32 => float_t = float_t.or(Some(w[o + 1])),
            OP_TYPE_POINTER => {
                ptr_types.insert(w[o + 1], (w[o + 2], w[o + 3]));
            }
            OP_CONSTANT if n == 4 => {
                consts.insert(w[o + 2], w[o + 3]);
            }
            OP_VARIABLE => vars.push((w[o + 2], w[o + 1], w[o + 3])),
            OP_DECORATE if n >= 4 && w[o + 2] == DEC_BUILTIN && w[o + 3] == BUILTIN_POSITION => {
                pos_var = Some(w[o + 1])
            }
            OP_MEMBER_DECORATE
                if n >= 5 && w[o + 3] == DEC_BUILTIN && w[o + 4] == BUILTIN_POSITION =>
            {
                pos_member = Some((w[o + 1], w[o + 2]))
            }
            OP_FUNCTION if first_fn.is_none() => first_fn = Some(o),
            _ => {}
        }
    }
    let float_t = float_t?;
    for &(o, op, _) in &ins {
        if op == OP_TYPE_VECTOR && w[o + 2] == float_t && w[o + 3] == 4 {
            vec4_t = vec4_t.or(Some(w[o + 1]));
        }
    }
    let vec4_t = vec4_t?;
    let first_fn = first_fn?;
    let _ = (
        OP_TYPE_INT,
        OP_TYPE_STRUCT,
        OP_FUNCTION_END,
        OP_RETURN,
        OP_LOAD,
        SC_OUTPUT,
    );

    // Pointers that address the position: the whole vec4, or component c.
    let pos_var = pos_var.filter(|v| vars.iter().any(|x| x.0 == *v && x.2 == SC_OUTPUT));
    let block = pos_member.and_then(|(st, m)| {
        vars.iter()
            .find(|x| x.2 == SC_OUTPUT && ptr_types.get(&x.1).map(|p| p.1) == Some(st))
            .map(|x| (x.0, m))
    });
    if pos_var.is_none() && block.is_none() {
        return None;
    }
    let mut whole: Vec<u32> = pos_var.into_iter().collect();
    let mut comp: HashMap<u32, u32> = HashMap::new(); // pointer -> component
    for &(o, op, n) in &ins {
        if op != OP_ACCESS_CHAIN && op != OP_IN_BOUNDS_ACCESS_CHAIN {
            continue;
        }
        let (res, base) = (w[o + 2], w[o + 3]);
        let idx: Vec<Option<u32>> = (4..n).map(|i| consts.get(&w[o + i]).copied()).collect();
        if Some(base) == pos_var {
            if let [Some(c)] = idx[..] {
                comp.insert(res, c);
            }
        } else if let Some((bv, m)) = block {
            if base == bv {
                match idx[..] {
                    [Some(mm)] if mm == m => whole.push(res),
                    [Some(mm), Some(c)] if mm == m => {
                        comp.insert(res, c);
                    }
                    _ => {}
                }
            }
        }
    }

    // Constants k, ox, oy.
    let mut decl: Vec<u32> = Vec::new();
    let push = |v: &mut Vec<u32>, op: u32, args: &[u32]| {
        v.push(((args.len() as u32 + 1) << 16) | op);
        v.extend_from_slice(args);
    };
    let ck = fresh();
    push(&mut decl, OP_CONSTANT, &[float_t, ck, k.to_bits()]);
    let cx = fresh();
    push(&mut decl, OP_CONSTANT, &[float_t, cx, ox.to_bits()]);
    let cy = fresh();
    push(&mut decl, OP_CONSTANT, &[float_t, cy, oy.to_bits()]);

    let mut out: Vec<u32> = Vec::with_capacity(w.len() + 64);
    out.extend_from_slice(&w[..first_fn]);
    out.extend_from_slice(&decl);
    let mut patched = 0;
    for &(o, op, n) in &ins {
        if o < first_fn {
            continue;
        }
        if op == OP_STORE && n >= 3 {
            let (ptr, val) = (w[o + 1], w[o + 2]);
            if let Some(&c) = comp.get(&ptr) {
                if c == 0 || c == 1 {
                    let nv = fresh();
                    push(&mut out, OP_FMUL, &[float_t, nv, val, ck]);
                    let mut st = w[o..o + n].to_vec();
                    st[2] = nv;
                    out.extend_from_slice(&st);
                    patched += 1;
                    continue;
                }
            } else if whole.contains(&ptr) {
                let (x, y, wv) = (fresh(), fresh(), fresh());
                push(&mut out, OP_COMPOSITE_EXTRACT, &[float_t, x, val, 0]);
                push(&mut out, OP_COMPOSITE_EXTRACT, &[float_t, y, val, 1]);
                push(&mut out, OP_COMPOSITE_EXTRACT, &[float_t, wv, val, 3]);
                let (xk, xo, nx) = (fresh(), fresh(), fresh());
                push(&mut out, OP_FMUL, &[float_t, xk, x, ck]);
                push(&mut out, OP_FMUL, &[float_t, xo, wv, cx]);
                push(&mut out, OP_FADD, &[float_t, nx, xk, xo]);
                let (yk, yo, ny) = (fresh(), fresh(), fresh());
                push(&mut out, OP_FMUL, &[float_t, yk, y, ck]);
                push(&mut out, OP_FMUL, &[float_t, yo, wv, cy]);
                push(&mut out, OP_FADD, &[float_t, ny, yk, yo]);
                let (p1, p2) = (fresh(), fresh());
                push(&mut out, OP_COMPOSITE_INSERT, &[vec4_t, p1, nx, val, 0]);
                push(&mut out, OP_COMPOSITE_INSERT, &[vec4_t, p2, ny, p1, 1]);
                let mut st = w[o..o + n].to_vec();
                st[2] = p2;
                out.extend_from_slice(&st);
                patched += 1;
                continue;
            }
        }
        out.extend_from_slice(&w[o..o + n]);
    }
    if patched == 0 {
        return None;
    }
    out[3] = bound;
    Some(out)
}

// ---------------------------------------------------------------------------
// Pipelines
// ---------------------------------------------------------------------------

/// The game's shader code, by game shader module (quad mode only).
fn modules() -> &'static Mutex<HashMap<u64, Vec<u32>>> {
    static M: OnceLock<Mutex<HashMap<u64, Vec<u32>>>> = OnceLock::new();
    M.get_or_init(Default::default)
}

/// Game pipeline -> the twin's zoomed variant.
fn variants() -> &'static Mutex<HashMap<u64, u64>> {
    static V: OnceLock<Mutex<HashMap<u64, u64>>> = OnceLock::new();
    V.get_or_init(Default::default)
}

pub unsafe extern "system" fn create_shader_module(
    dev: vk::Device,
    info: *const vk::ShaderModuleCreateInfo,
    alloc: *const vk::AllocationCallbacks,
    out: *mut vk::ShaderModule,
) -> vk::Result {
    let r = crate::gen::hooks::hook_vkCreateShaderModule(dev, info, alloc, out);
    if r == vk::Result::SUCCESS {
        let i = &*info;
        modules().lock().unwrap().insert(
            (*out).as_raw(),
            std::slice::from_raw_parts(i.p_code, i.code_size / 4).to_vec(),
        );
    }
    r
}

/// The SPIR-V of a pipeline stage: its module, or code chained inline.
unsafe fn stage_code(s: &vk::PipelineShaderStageCreateInfo) -> Option<Vec<u32>> {
    if s.module.as_raw() != 0 {
        return modules().lock().unwrap().get(&s.module.as_raw()).cloned();
    }
    let mut p = s.p_next as *const vk::BaseInStructure;
    while !p.is_null() {
        if (*p).s_type == vk::StructureType::SHADER_MODULE_CREATE_INFO {
            let m = &*(p as *const vk::ShaderModuleCreateInfo);
            return Some(std::slice::from_raw_parts(m.p_code, m.code_size / 4).to_vec());
        }
        p = (*p).p_next;
    }
    None
}

pub unsafe extern "system" fn create_graphics_pipelines(
    dev: vk::Device,
    cache: vk::PipelineCache,
    n: u32,
    infos: *const vk::GraphicsPipelineCreateInfo,
    alloc: *const vk::AllocationCallbacks,
    out: *mut vk::Pipeline,
) -> vk::Result {
    let r = crate::gen::hooks::hook_vkCreateGraphicsPipelines(dev, cache, n, infos, alloc, out);
    let (_, tw) = twin::context(dev);
    let (Some(tw), vk::Result::SUCCESS) = (tw, r) else {
        return r;
    };
    let (k, ox, oy) = crate::quad_params();
    for i in 0..n as usize {
        let gi = &*infos.add(i);
        if (*out.add(i)).as_raw() == 0 {
            continue;
        }
        // Linked from libraries: re-link with the zoomed vertex library.
        if gi.stage_count == 0 {
            if has_library_chain(gi.p_next) {
                if !link_variant(tw, gi, *out.add(i)) {
                    note_why(*out.add(i), "linked, no zoomed library among its libraries");
                }
            } else {
                note_why(*out.add(i), "no stages and no libraries");
            }
            continue;
        }
        let stages = std::slice::from_raw_parts(gi.p_stages, gi.stage_count as usize);
        // Only plain vertex + fragment pipelines (no geometry/tessellation).
        // The last stage before rasterisation writes the final position:
        // geometry, else tessellation evaluation, else vertex.
        let pick = |f: vk::ShaderStageFlags| stages.iter().position(|s| s.stage == f);
        let Some(vi) = pick(vk::ShaderStageFlags::GEOMETRY)
            .or_else(|| pick(vk::ShaderStageFlags::TESSELLATION_EVALUATION))
            .or_else(|| pick(vk::ShaderStageFlags::VERTEX))
        else {
            note_why(*out.add(i), "no vertex stage (fragment-only library)");
            continue;
        };
        let Some(code) = stage_code(&stages[vi]) else {
            SKIPPED.fetch_add(1, Ordering::Relaxed);
            note_why(*out.add(i), "vertex code not found");
            continue;
        };
        if !is_3d_vertex(&code) {
            note_why(*out.add(i), "vertex shader not 3D");
            continue;
        }
        let Some(zoomed) = zoom(&code, k, ox, oy) else {
            SKIPPED.fetch_add(1, Ordering::Relaxed);
            note_why(*out.add(i), "zoom patch found no position store");
            continue;
        };
        dump(&zoomed);
        // The twin's pipeline, with the zoomed vertex shader.
        let mut module = vk::ShaderModule::null();
        let mci = vk::ShaderModuleCreateInfo::default().code(&zoomed);
        if (tw.fns.vkCreateShaderModule.unwrap())(tw.device, &mci, std::ptr::null(), &mut module)
            != vk::Result::SUCCESS
        {
            SKIPPED.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        let map = tw.map.lock().unwrap();
        let mut ar = twin::Arena::default();
        let ti = crate::gen::translate::tr_slice_VkGraphicsPipelineCreateInfo(&map, &mut ar, gi, 1)
            as *mut vk::GraphicsPipelineCreateInfo;
        drop(map);
        let ts = (*ti).p_stages as *mut vk::PipelineShaderStageCreateInfo;
        let vs = &mut *ts.add(vi);
        vs.module = module;
        vs.p_next = std::ptr::null();
        (*ti).flags &=
            !(vk::PipelineCreateFlags::DERIVATIVE | vk::PipelineCreateFlags::ALLOW_DERIVATIVES);
        (*ti).base_pipeline_handle = vk::Pipeline::null();
        (*ti).base_pipeline_index = -1;
        let mut p = vk::Pipeline::null();
        let rr = (tw.fns.vkCreateGraphicsPipelines.unwrap())(
            tw.device,
            twin::cache_or(tw, vk::PipelineCache::null()),
            1,
            ti,
            std::ptr::null(),
            &mut p,
        );
        (tw.fns.vkDestroyShaderModule.unwrap())(tw.device, module, std::ptr::null());
        if rr == vk::Result::SUCCESS {
            variants()
                .lock()
                .unwrap()
                .insert((*out.add(i)).as_raw(), p.as_raw());
            VARIANTS.fetch_add(1, Ordering::Relaxed);
        } else {
            SKIPPED.fetch_add(1, Ordering::Relaxed);
        }
    }
    r
}

/// Every zoomed shader, written to quad-spv\ next to the live status (for
/// spirv-val).
fn dump(code: &[u32]) {
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed);
    if let Some(d) = std::env::var_os("UNISON_LIVE")
        .map(std::path::PathBuf::from)
        .and_then(|p| p.parent().map(|d| d.join("quad-spv")))
    {
        let _ = std::fs::create_dir_all(&d);
        let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
        let _ = std::fs::write(d.join(format!("zoomed-{n:04}.spv")), bytes);
    }
}

unsafe fn has_library_chain(mut p: *const std::ffi::c_void) -> bool {
    while !p.is_null() {
        let b = &*(p as *const vk::BaseInStructure);
        if b.s_type == vk::StructureType::PIPELINE_LIBRARY_CREATE_INFO_KHR
            || b.s_type == vk::StructureType::GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT
        {
            return true;
        }
        p = b.p_next as *const std::ffi::c_void;
    }
    false
}

// ---------------------------------------------------------------------------
// Binding: the zoomed variant in scene passes, the normal pipeline elsewhere.
// ---------------------------------------------------------------------------

#[derive(Default, Clone, Copy)]
struct CbState {
    pipeline: u64,
    scene: bool,
    zoomed: bool,
}

fn cbs() -> &'static Mutex<HashMap<u64, CbState>> {
    static C: OnceLock<Mutex<HashMap<u64, CbState>>> = OnceLock::new();
    C.get_or_init(Default::default)
}

/// Bind on the twin the pipeline this command buffer should use now.
unsafe fn rebind(tw: &Twin, cb: vk::CommandBuffer, st: &mut CbState) {
    if st.pipeline == 0 {
        return;
    }
    let want_zoom = ON.load(Ordering::Relaxed) && st.scene;
    let var = if want_zoom {
        variants().lock().unwrap().get(&st.pipeline).copied()
    } else {
        None
    };
    if want_zoom {
        if var.is_some() {
            BIND_ZOOMED.fetch_add(1, Ordering::Relaxed);
        } else {
            BIND_PLAIN.fetch_add(1, Ordering::Relaxed);
            let why = why_not()
                .lock()
                .unwrap()
                .get(&st.pipeline)
                .cloned()
                .unwrap_or_else(|| "never seen at creation".into());
            *MISS_REASONS.lock().unwrap().entry(why).or_insert(0) += 1;
        }
    }
    let Some(tb) = twin::twin_cb(tw, cb) else {
        return;
    };
    let tp = match var {
        Some(v) => v,
        None => tw.map.lock().unwrap().get_raw_quiet(st.pipeline),
    };
    if tp != 0 {
        crate::replay::run(cb, "bind pipeline (quad)", move || {
            (tw.fns.vkCmdBindPipeline.unwrap())(
                tb,
                vk::PipelineBindPoint::GRAPHICS,
                vk::Pipeline::from_raw(tp),
            )
        });
        st.zoomed = var.is_some();
    }
}

pub unsafe extern "system" fn cmd_bind_pipeline(
    cb: vk::CommandBuffer,
    bp: vk::PipelineBindPoint,
    p: vk::Pipeline,
) {
    if bp != vk::PipelineBindPoint::GRAPHICS {
        crate::gen::hooks::hook_vkCmdBindPipeline(cb, bp, p);
        return;
    }
    let (a, tw) = twin::context(cb);
    (a.vkCmdBindPipeline.unwrap())(cb, bp, p);
    let Some(tw) = tw else { return };
    let mut all = cbs().lock().unwrap();
    let st = all.entry(cb.as_raw()).or_default();
    st.pipeline = p.as_raw();
    let mut s = *st;
    rebind(tw, cb, &mut s);
    *all.get_mut(&cb.as_raw()).unwrap() = s;
}

/// Scene passes recorded since the last present (diagnostic numbering).
pub static PASS_IDX: AtomicU64 = AtomicU64::new(0);
static LAST_FULL: AtomicBool = AtomicBool::new(false);
/// Diagnostic: zoom only scene passes with index < this (0 = all).
pub static MAX_PASS: AtomicU64 = AtomicU64::new(0);
/// Log one frame's scene passes when set.
pub static LOG_PASSES: AtomicBool = AtomicBool::new(false);

/// A pass begins (after the twin's begin): scene pass or not.
pub unsafe fn pass_begin(cb: vk::CommandBuffer, w: u32, h: u32, desc: &str) {
    let (_, tw) = twin::context(cb);
    let Some(tw) = tw else { return };
    let only = ONLY_W.load(Ordering::Relaxed) as u32;
    let mut scene = crate::split::is_scene_pass(w, h) && (only == 0 || only == w);
    if crate::split::is_scene_pass(w, h) {
        // A new frame's recording starts with an internal-resolution scene
        // pass after the previous frame's full-resolution passes.
        let full = crate::split::is_full_frame(w, h);
        if !full && LAST_FULL.swap(false, Ordering::Relaxed) {
            PASS_IDX.store(0, Ordering::Relaxed);
        }
        if full {
            LAST_FULL.store(true, Ordering::Relaxed);
        }
        let idx = PASS_IDX.fetch_add(1, Ordering::Relaxed);
        let max = MAX_PASS.load(Ordering::Relaxed);
        if max != 0 && idx >= max {
            scene = false;
        }
        if LOG_PASSES.load(Ordering::Relaxed) {
            crate::log_line(format!("  scene pass {idx}: {w}x{h} {desc}"));
        }
    }
    let mut all = cbs().lock().unwrap();
    let st = all.entry(cb.as_raw()).or_default();
    st.scene = scene;
    let mut s = *st;
    // The bound pipeline persists across passes: re-pick it.
    if s.pipeline != 0 && (s.zoomed != (scene && ON.load(Ordering::Relaxed))) {
        rebind(tw, cb, &mut s);
    }
    *all.get_mut(&cb.as_raw()).unwrap() = s;
}

pub fn status() -> String {
    format!(
        "quad view: {} zoomed pipelines ({} linked from zoomed libraries), {} skipped",
        VARIANTS.load(Ordering::Relaxed),
        LINKED.load(Ordering::Relaxed),
        SKIPPED.load(Ordering::Relaxed)
    )
}

pub fn lookup(name: &[u8]) -> vk::PFN_vkVoidFunction {
    if !crate::quad_mode() {
        return None;
    }
    unsafe {
        let f: *const () = match name {
            b"vkCreateShaderModule" => create_shader_module as *const (),
            b"vkCreateGraphicsPipelines" => create_graphics_pipelines as *const (),
            b"vkCmdBindPipeline" => cmd_bind_pipeline as *const (),
            b"vkDestroyPipeline" => destroy_pipeline as *const (),
            _ => return None,
        };
        Some(std::mem::transmute::<*const (), unsafe extern "system" fn()>(f))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn non_spirv_is_not_3d() {
        assert!(!super::is_3d_vertex(&[1, 2, 3]));
        assert!(super::zoom(&[1, 2, 3], 2.0, 0.0, 0.0).is_none());
    }
}

/// Recording begins: nothing is bound yet in this command buffer.
pub fn cb_begin(cb: vk::CommandBuffer) {
    cbs().lock().unwrap().remove(&cb.as_raw());
}

/// The game destroys a pipeline: its zoomed variant goes too.
pub unsafe extern "system" fn destroy_pipeline(
    dev: vk::Device,
    p: vk::Pipeline,
    alloc: *const vk::AllocationCallbacks,
) {
    let var = variants().lock().unwrap().remove(&p.as_raw());
    if let (Some(v), (_, Some(tw))) = (var, twin::context(dev)) {
        (tw.fns.vkDestroyPipeline.unwrap())(tw.device, vk::Pipeline::from_raw(v), std::ptr::null());
    }
    crate::gen::hooks::hook_vkDestroyPipeline(dev, p, alloc);
}

/// A pipeline linked from libraries, one of which has a zoomed copy on the
/// twin: link the twin's variant with the zoomed library swapped in.
unsafe fn link_variant(
    tw: &Twin,
    gi: &vk::GraphicsPipelineCreateInfo,
    game_out: vk::Pipeline,
) -> bool {
    // The game's library list.
    let mut libs: &[vk::Pipeline] = &[];
    let mut p = gi.p_next as *const vk::BaseInStructure;
    while !p.is_null() {
        if (*p).s_type == vk::StructureType::PIPELINE_LIBRARY_CREATE_INFO_KHR {
            let l = &*(p as *const vk::PipelineLibraryCreateInfoKHR);
            libs = std::slice::from_raw_parts(l.p_libraries, l.library_count as usize);
        }
        p = (*p).p_next;
    }
    let swaps: Vec<(usize, u64)> = {
        let v = variants().lock().unwrap();
        libs.iter()
            .enumerate()
            .filter_map(|(j, l)| v.get(&l.as_raw()).map(|z| (j, *z)))
            .collect()
    };
    if swaps.is_empty() {
        return false;
    }
    let map = tw.map.lock().unwrap();
    let mut ar = twin::Arena::default();
    let ti = crate::gen::translate::tr_slice_VkGraphicsPipelineCreateInfo(&map, &mut ar, gi, 1)
        as *mut vk::GraphicsPipelineCreateInfo;
    drop(map);
    // The translated library list (twin handles): swap the zoomed ones in.
    let mut q = (*ti).p_next as *mut vk::BaseOutStructure;
    while !q.is_null() {
        if (*q).s_type == vk::StructureType::PIPELINE_LIBRARY_CREATE_INFO_KHR {
            let l = &mut *(q as *mut vk::PipelineLibraryCreateInfoKHR);
            let arr = l.p_libraries as *mut vk::Pipeline;
            for &(j, z) in &swaps {
                *arr.add(j) = vk::Pipeline::from_raw(z);
            }
        }
        q = (*q).p_next;
    }
    (*ti).base_pipeline_handle = vk::Pipeline::null();
    (*ti).base_pipeline_index = -1;
    let mut pl = vk::Pipeline::null();
    if (tw.fns.vkCreateGraphicsPipelines.unwrap())(
        tw.device,
        twin::cache_or(tw, vk::PipelineCache::null()),
        1,
        ti,
        std::ptr::null(),
        &mut pl,
    ) == vk::Result::SUCCESS
    {
        variants()
            .lock()
            .unwrap()
            .insert(game_out.as_raw(), pl.as_raw());
        VARIANTS.fetch_add(1, Ordering::Relaxed);
        LINKED.fetch_add(1, Ordering::Relaxed);
        true
    } else {
        SKIPPED.fetch_add(1, Ordering::Relaxed);
        note_why(game_out, "re-link failed");
        false
    }
}

pub static LINKED: AtomicU64 = AtomicU64::new(0);

pub static BIND_ZOOMED: AtomicU64 = AtomicU64::new(0);
pub static BIND_PLAIN: AtomicU64 = AtomicU64::new(0);
static MISS_REASONS: Mutex<std::collections::BTreeMap<String, u64>> =
    Mutex::new(std::collections::BTreeMap::new());

/// Why a game pipeline has no zoomed variant (recorded at creation).
fn why_not() -> &'static Mutex<HashMap<u64, String>> {
    static W: OnceLock<Mutex<HashMap<u64, String>>> = OnceLock::new();
    W.get_or_init(Default::default)
}

fn note_why(p: vk::Pipeline, why: &str) {
    why_not()
        .lock()
        .unwrap()
        .insert(p.as_raw(), why.to_string());
}

/// Binds in scene passes with the zoom on: zoomed vs without a variant,
/// and why (written to the stats; counters reset).
pub fn coverage() -> String {
    let z = BIND_ZOOMED.swap(0, Ordering::Relaxed);
    let p = BIND_PLAIN.swap(0, Ordering::Relaxed);
    let mut m = MISS_REASONS.lock().unwrap();
    let reasons: Vec<String> = m.iter().map(|(k, v)| format!("{k}: {v}")).collect();
    m.clear();
    format!(
        "scene binds zoomed {z}, without variant {p} [{}]",
        reasons.join("; ")
    )
}
