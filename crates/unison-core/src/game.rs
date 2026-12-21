//! Look inside a game executable: which graphics APIs it loads, and whether
//! it talks to the NVIDIA (NVAPI) or AMD (AGS) libraries that SLI- and
//! CrossFire-aware games used for multi-GPU hints.

use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Api {
    D3D9,
    D3D10,
    D3D11,
    D3D12,
    Vulkan,
    OpenGL,
}

impl Api {
    pub fn label(self) -> &'static str {
        match self {
            Api::D3D9 => "DirectX 9",
            Api::D3D10 => "DirectX 10",
            Api::D3D11 => "DirectX 11",
            Api::D3D12 => "DirectX 12",
            Api::Vulkan => "Vulkan",
            Api::OpenGL => "OpenGL",
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Scan {
    pub apis: Vec<Api>,
    /// Mentions nvapi.dll / nvapi64.dll.
    pub nvapi: bool,
    /// Mentions the AMD AGS library.
    pub ags: bool,
}

impl Scan {
    pub fn summary(&self) -> String {
        if self.apis.is_empty() {
            return "No graphics API found in the executable (it may load one from another file)"
                .into();
        }
        self.apis
            .iter()
            .map(|a| a.label())
            .collect::<Vec<_>>()
            .join(", ")
    }

    pub fn multi_gpu_hint(&self) -> &'static str {
        match (self.nvapi, self.ags) {
            (true, true) => "Talks to NVAPI and AGS: likely SLI and CrossFire aware",
            (true, false) => "Talks to NVAPI: may be SLI aware",
            (false, true) => "Talks to AGS: may be CrossFire aware",
            (false, false) => "No SLI or CrossFire libraries: automatic mode",
        }
    }
}

const NEEDLES: &[(&[u8], Option<Api>)] = &[
    (b"d3d9.dll", Some(Api::D3D9)),
    (b"d3d10.dll", Some(Api::D3D10)),
    (b"d3d10_1.dll", Some(Api::D3D10)),
    (b"d3d11.dll", Some(Api::D3D11)),
    (b"d3d12.dll", Some(Api::D3D12)),
    (b"vulkan-1.dll", Some(Api::Vulkan)),
    (b"opengl32.dll", Some(Api::OpenGL)),
];

fn contains(hay: &[u8], needle: &[u8]) -> bool {
    hay.windows(needle.len()).any(|w| w == needle)
}

/// Scan raw executable bytes. Import names are ASCII; comparison ignores case.
pub fn scan_bytes(bytes: &[u8]) -> Scan {
    let lower: Vec<u8> = bytes.iter().map(|b| b.to_ascii_lowercase()).collect();
    let mut scan = Scan::default();
    for (needle, api) in NEEDLES {
        if let Some(api) = api {
            if !scan.apis.contains(api) && contains(&lower, needle) {
                scan.apis.push(*api);
            }
        }
    }
    scan.nvapi = contains(&lower, b"nvapi64.dll") || contains(&lower, b"nvapi.dll");
    scan.ags = contains(&lower, b"amd_ags_x64.dll")
        || contains(&lower, b"amd_ags_x86.dll")
        || contains(&lower, b"atidxx");
    scan
}

pub fn scan_file(path: &Path) -> anyhow::Result<Scan> {
    Ok(scan_bytes(&std::fs::read(path)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_apis_and_vendor_libraries() {
        let s = scan_bytes(b"MZ....KERNEL32.dll\0D3D10.DLL\0d3d9.dll\0nvapi64.dll\0");
        assert_eq!(s.apis, vec![Api::D3D9, Api::D3D10]);
        assert!(s.nvapi);
        assert!(!s.ags);
        assert_eq!(s.summary(), "DirectX 9, DirectX 10");
        assert_eq!(s.multi_gpu_hint(), "Talks to NVAPI: may be SLI aware");
    }

    #[test]
    fn empty_binary() {
        let s = scan_bytes(b"MZ");
        assert!(s.apis.is_empty());
        assert_eq!(
            s.multi_gpu_hint(),
            "No SLI or CrossFire libraries: automatic mode"
        );
    }
}
