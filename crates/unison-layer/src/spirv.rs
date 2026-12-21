//! Minimal SPIR-V reflection: which descriptor bindings a shader really
//! uses, and whether it reads or writes the images bound there.
//!
//! Shaders often declare far more resources than they touch (shared headers),
//! so declarations are not enough: a binding counts as used only if an
//! instruction loads from it. A write is an OpImageWrite through it; any
//! other use counts as a read. Storage buffers are reported as read+write.

use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Use {
    pub read: bool,
    pub write: bool,
}

/// (set, binding) -> how the shader uses it.
pub type Bindings = HashMap<(u32, u32), Use>;

const OP_DECORATE: u16 = 71;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
const OP_COPY_OBJECT: u16 = 83;
const OP_SAMPLED_IMAGE: u16 = 86;
const OP_IMAGE: u16 = 100;
const OP_IMAGE_WRITE: u16 = 99;
const OP_ATOMIC_FIRST: u16 = 227; // OpAtomicLoad .. OpAtomicXor (227..242)
const OP_ATOMIC_LAST: u16 = 242;
const OP_IMAGE_TEXEL_POINTER: u16 = 60;
const DEC_BINDING: u32 = 33;
const DEC_SET: u32 = 34;
const DEC_NON_WRITABLE: u32 = 24;
const DEC_NON_READABLE: u32 = 25;
const OP_NAME: u16 = 5;
const OP_ENTRY_POINT: u16 = 15;
const STORAGE_UNIFORM_CONSTANT: u32 = 0;
const STORAGE_UNIFORM: u32 = 2;
const STORAGE_STORAGE_BUFFER: u32 = 12;

pub fn reflect(words: &[u32]) -> Bindings {
    let mut out = Bindings::new();
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return out;
    }
    let insts: Vec<(u16, &[u32])> = {
        let mut v = Vec::new();
        let mut i = 5;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = (words[i] & 0xffff) as u16;
            if wc == 0 || i + wc > words.len() {
                break;
            }
            v.push((op, &words[i + 1..i + wc]));
            i += wc;
        }
        v
    };
    let mut binding: HashMap<u32, u32> = HashMap::new();
    let mut set: HashMap<u32, u32> = HashMap::new();
    let mut non_writable: HashMap<u32, bool> = HashMap::new();
    let mut non_readable: HashMap<u32, bool> = HashMap::new();
    let mut storage: HashMap<u32, u32> = HashMap::new();
    for &(op, a) in &insts {
        match op {
            OP_DECORATE if a.len() >= 2 => match a[1] {
                DEC_BINDING if a.len() >= 3 => {
                    binding.insert(a[0], a[2]);
                }
                DEC_SET if a.len() >= 3 => {
                    set.insert(a[0], a[2]);
                }
                DEC_NON_WRITABLE => {
                    non_writable.insert(a[0], true);
                }
                DEC_NON_READABLE => {
                    non_readable.insert(a[0], true);
                }
                _ => {}
            },
            OP_VARIABLE if a.len() >= 3 => {
                storage.insert(a[1], a[2]);
            }
            _ => {}
        }
    }
    // Resource variables: decorated with a binding, in a descriptor storage class.
    let vars: Vec<u32> = binding
        .keys()
        .copied()
        .filter(|v| {
            matches!(
                storage.get(v),
                Some(&STORAGE_UNIFORM_CONSTANT)
                    | Some(&STORAGE_UNIFORM)
                    | Some(&STORAGE_STORAGE_BUFFER)
            )
        })
        .collect();
    // Follow values derived from each variable.
    let mut origin: HashMap<u32, u32> = vars.iter().map(|&v| (v, v)).collect();
    let mut changed = true;
    while changed {
        changed = false;
        for &(op, a) in &insts {
            let (result, src) = match op {
                OP_LOAD | OP_COPY_OBJECT | OP_IMAGE if a.len() >= 3 => (a[1], a[2]),
                OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN | OP_IMAGE_TEXEL_POINTER
                    if a.len() >= 3 =>
                {
                    (a[1], a[2])
                }
                OP_SAMPLED_IMAGE if a.len() >= 3 => (a[1], a[2]),
                _ => continue,
            };
            if let Some(&v) = origin.get(&src) {
                if origin.insert(result, v).is_none() {
                    changed = true;
                }
            }
        }
    }
    let mut mark = |var: u32, write: bool| {
        let (Some(&s), Some(&b)) = (set.get(&var), binding.get(&var)) else {
            return;
        };
        let e = out.entry((s, b)).or_default();
        if write {
            e.write = true;
        } else {
            e.read = true;
        }
    };
    for &(op, a) in &insts {
        match op {
            OP_IMAGE_WRITE if !a.is_empty() => {
                if let Some(&v) = origin.get(&a[0]) {
                    mark(v, true);
                }
            }
            OP_STORE if a.len() >= 2 => {
                if let Some(&v) = origin.get(&a[0]) {
                    mark(v, true);
                }
            }
            OP_ATOMIC_FIRST..=OP_ATOMIC_LAST if a.len() >= 3 => {
                if let Some(&v) = origin.get(&a[2]) {
                    mark(v, true);
                    mark(v, false);
                }
            }
            OP_LOAD if a.len() >= 3 => {
                // Loading the resource itself is a use; storage buffers are
                // conservatively read + write unless marked NonWritable.
                if let Some(&v) = origin.get(&a[2]) {
                    if storage.get(&v) == Some(&STORAGE_STORAGE_BUFFER)
                        && !non_writable.get(&v).copied().unwrap_or(false)
                    {
                        mark(v, true);
                    }
                    mark(v, false);
                }
            }
            _ => {}
        }
    }
    // A load of an image that is only ever written (imageStore) is not a read.
    let writes_only: Vec<(u32, u32)> = vars
        .iter()
        .filter_map(|&v| {
            let key = (*set.get(&v)?, *binding.get(&v)?);
            let is_image_var = storage.get(&v) == Some(&STORAGE_UNIFORM_CONSTANT);
            let only_written = insts.iter().all(|&(op, a)| match op {
                OP_LOAD
                | OP_IMAGE_WRITE
                | OP_ACCESS_CHAIN
                | OP_IN_BOUNDS_ACCESS_CHAIN
                | OP_COPY_OBJECT
                | OP_DECORATE
                | OP_VARIABLE
                | OP_NAME
                | OP_ENTRY_POINT => true,
                _ => !a.iter().any(|w| origin.get(w) == Some(&v)),
            });
            (is_image_var && only_written && out.get(&key).is_some_and(|u| u.write)).then_some(key)
        })
        .collect();
    for k in writes_only {
        if let Some(u) = out.get_mut(&k) {
            u.read = false;
        }
    }
    // Explicit decorations win: writeonly images cannot be read, readonly
    // ones cannot be written.
    for &v in &vars {
        let (Some(&s), Some(&b)) = (set.get(&v), binding.get(&v)) else {
            continue;
        };
        if let Some(u) = out.get_mut(&(s, b)) {
            if non_readable.get(&v).copied().unwrap_or(false) {
                u.read = false;
            }
            if non_writable.get(&v).copied().unwrap_or(false) {
                u.write = false;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compile a GLSL compute shader with the Vulkan SDK's glslc.
    fn compile(src: &str) -> Option<Vec<u32>> {
        let sdk = std::env::var("VULKAN_SDK").ok()?;
        let dir = std::env::temp_dir().join(format!("unison-spirv-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).ok()?;
        let (inp, out) = (dir.join("t.comp"), dir.join("t.spv"));
        std::fs::write(&inp, src).ok()?;
        let ok = std::process::Command::new(format!("{sdk}/Bin/glslc.exe"))
            .arg(&inp)
            .arg("-o")
            .arg(&out)
            .status()
            .ok()?
            .success();
        if !ok {
            return None;
        }
        let b = std::fs::read(&out).ok()?;
        Some(
            b.chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        )
    }

    #[test]
    fn finds_used_bindings_and_direction() {
        let src = r#"#version 450
            layout(local_size_x = 8, local_size_y = 8) in;
            layout(set = 0, binding = 0, rgba16f) uniform readonly image2D history;
            layout(set = 0, binding = 1, rgba16f) uniform writeonly image2D outimg;
            layout(set = 0, binding = 2) uniform sampler2D colour;
            layout(set = 1, binding = 0, rgba8) uniform image2D unused_declared;
            layout(set = 1, binding = 1, rgba16f) uniform image2D accum;
            void main() {
                ivec2 p = ivec2(gl_GlobalInvocationID.xy);
                vec4 h = imageLoad(history, p);
                vec4 c = texture(colour, vec2(p) / 64.0);
                vec4 a = imageLoad(accum, p);
                imageStore(accum, p, a + c);
                imageStore(outimg, p, mix(h, c, 0.1));
            }"#;
        let Some(words) = compile(src) else {
            eprintln!("glslc not available; skipped");
            return;
        };
        let b = reflect(&words);
        assert_eq!(
            b.get(&(0, 0)),
            Some(&Use {
                read: true,
                write: false
            }),
            "{b:?}"
        );
        assert_eq!(
            b.get(&(0, 1)),
            Some(&Use {
                read: false,
                write: true
            }),
            "{b:?}"
        );
        assert_eq!(
            b.get(&(0, 2)),
            Some(&Use {
                read: true,
                write: false
            }),
            "{b:?}"
        );
        assert_eq!(b.get(&(1, 0)), None, "{b:?}");
        assert_eq!(
            b.get(&(1, 1)),
            Some(&Use {
                read: true,
                write: true
            }),
            "{b:?}"
        );
    }
}
