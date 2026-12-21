//! GPU discovery.

use serde::{Deserialize, Serialize};

pub const VENDOR_NVIDIA: u32 = 0x10DE;
pub const VENDOR_AMD: u32 = 0x1002;
pub const VENDOR_INTEL: u32 = 0x8086;

const GIB: u64 = 1024 * 1024 * 1024;

/// A physical GPU as Windows reports it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuInfo {
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    /// Locally unique id of the adapter. Stable until reboot; used to match
    /// the same GPU across DXGI and Vulkan.
    pub luid: u64,
    /// Memory on the card itself, in bytes.
    pub dedicated_vram: u64,
    /// System memory the GPU may borrow, in bytes.
    pub shared_memory: u64,
    /// PCI bus, device, function, from the graphics kernel. Two DXGI
    /// adapters with the same address are the same physical GPU.
    #[serde(default)]
    pub pci: Option<(u32, u32, u32)>,
    /// D3DKMT_ADAPTERTYPE bits (bit 5 = hybrid integrated, bit 6 = indirect
    /// display device, bit 7 = paravirtualized). 0 when unknown.
    #[serde(default)]
    pub kmt_type: u32,
}

pub const KMT_RENDER_SUPPORTED: u32 = 1 << 0;
pub const KMT_HYBRID_INTEGRATED: u32 = 1 << 5;
pub const KMT_INDIRECT_DISPLAY: u32 = 1 << 6;
pub const KMT_PARAVIRTUALIZED: u32 = 1 << 7;

impl GpuInfo {
    pub fn vendor_name(&self) -> &'static str {
        match self.vendor_id {
            VENDOR_NVIDIA => "NVIDIA",
            VENDOR_AMD => "AMD",
            VENDOR_INTEL => "Intel",
            _ => "Other",
        }
    }

    /// Integrated graphics (inside the processor). AMD and Intel iGPUs report
    /// a small carve-out of dedicated memory, under 2 GiB.
    pub fn is_integrated(&self) -> bool {
        if self.kmt_type != 0 {
            return self.kmt_type & KMT_HYBRID_INTEGRATED != 0;
        }
        // Kernel type unknown: AMD / Intel with a small memory carve-out.
        matches!(self.vendor_id, VENDOR_AMD | VENDOR_INTEL) && self.dedicated_vram < 2 * GIB
    }

    /// A real GPU that can render. Virtual-monitor drivers (Virtual Desktop,
    /// Meta) appear in DXGI as indirect display adapters that copy the name
    /// of the GPU they sit on, cannot render, and have no PCI address.
    pub fn is_physical_renderer(&self) -> bool {
        if self.kmt_type == 0 {
            return true; // unknown: keep
        }
        self.kmt_type & KMT_RENDER_SUPPORTED != 0
            && self.kmt_type & (KMT_INDIRECT_DISPLAY | KMT_PARAVIRTUALIZED) == 0
    }

    /// Stable key for the settings file: vendor, device and name. The LUID
    /// changes on reboot, so it is not used for saving.
    pub fn key(&self) -> String {
        format!(
            "{:04x}:{:04x}:{}",
            self.vendor_id, self.device_id, self.name
        )
    }
}

/// Bytes as "16 GB" (binary GiB, rounded), the way GPU memory is sold.
pub fn format_gib(bytes: u64) -> String {
    if bytes >= GIB {
        format!("{} GB", (bytes + GIB / 2) / GIB)
    } else {
        format!("{} MB", (bytes + (1 << 19)) >> 20)
    }
}

/// Keep real rendering GPUs, one entry per PCI address, in the given order.
pub fn physical_only(adapters: Vec<GpuInfo>) -> Vec<GpuInfo> {
    let mut seen = std::collections::HashSet::new();
    adapters
        .into_iter()
        .filter(|g| g.is_physical_renderer())
        .filter(|g| match g.pci {
            Some(addr) if addr.0 != u32::MAX => seen.insert(addr),
            _ => true,
        })
        .collect()
}

/// All hardware GPUs, in DXGI order (adapter 0 drives the main display).
/// Software, virtual-monitor and duplicate adapters are left out.
#[cfg(windows)]
pub fn enumerate() -> anyhow::Result<Vec<GpuInfo>> {
    Ok(physical_only(enumerate_dxgi()?))
}

/// Every DXGI adapter except the software renderer, unfiltered.
#[cfg(windows)]
pub fn enumerate_dxgi() -> anyhow::Result<Vec<GpuInfo>> {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, IDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_ERROR_NOT_FOUND,
    };

    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1()? };
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for i in 0.. {
        let adapter = match unsafe { factory.EnumAdapters1(i) } {
            Ok(a) => a,
            Err(e) if e.code() == DXGI_ERROR_NOT_FOUND => break,
            Err(e) => return Err(e.into()),
        };
        let desc = unsafe { adapter.GetDesc1()? };
        if desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
            continue;
        }
        let luid =
            ((desc.AdapterLuid.HighPart as u32 as u64) << 32) | desc.AdapterLuid.LowPart as u64;
        if !seen.insert(luid) {
            continue;
        }
        let len = desc
            .Description
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(desc.Description.len());
        let (pci, kmt_type) = kmt::query(desc.AdapterLuid);
        out.push(GpuInfo {
            name: String::from_utf16_lossy(&desc.Description[..len])
                .trim()
                .to_string(),
            vendor_id: desc.VendorId,
            device_id: desc.DeviceId,
            luid,
            dedicated_vram: desc.DedicatedVideoMemory as u64,
            shared_memory: desc.SharedSystemMemory as u64,
            pci,
            kmt_type,
        });
    }
    Ok(out)
}

#[cfg(windows)]
mod kmt {
    use windows::Wdk::Graphics::Direct3D::{
        D3DKMTCloseAdapter, D3DKMTOpenAdapterFromLuid, D3DKMTQueryAdapterInfo,
        D3DKMT_ADAPTERADDRESS, D3DKMT_ADAPTERTYPE, D3DKMT_CLOSEADAPTER, D3DKMT_OPENADAPTERFROMLUID,
        D3DKMT_QUERYADAPTERINFO, KMTQAITYPE_ADAPTERADDRESS, KMTQAITYPE_ADAPTERTYPE,
        KMTQUERYADAPTERINFOTYPE,
    };
    use windows::Win32::Foundation::LUID;

    unsafe fn ask<T: Default>(handle: u32, kind: KMTQUERYADAPTERINFOTYPE) -> Option<T> {
        let mut value = T::default();
        let mut q = D3DKMT_QUERYADAPTERINFO {
            hAdapter: handle,
            Type: kind,
            pPrivateDriverData: &mut value as *mut T as *mut _,
            PrivateDriverDataSize: std::mem::size_of::<T>() as u32,
        };
        (D3DKMTQueryAdapterInfo(&mut q).0 >= 0).then_some(value)
    }

    /// PCI address and adapter-type bits from the graphics kernel.
    pub fn query(luid: LUID) -> (Option<(u32, u32, u32)>, u32) {
        unsafe {
            let mut open = D3DKMT_OPENADAPTERFROMLUID {
                AdapterLuid: luid,
                hAdapter: 0,
            };
            if D3DKMTOpenAdapterFromLuid(&mut open).0 < 0 {
                return (None, 0);
            }
            let addr: Option<D3DKMT_ADAPTERADDRESS> = ask(open.hAdapter, KMTQAITYPE_ADAPTERADDRESS);
            let ty: Option<D3DKMT_ADAPTERTYPE> = ask(open.hAdapter, KMTQAITYPE_ADAPTERTYPE);
            let _ = D3DKMTCloseAdapter(&D3DKMT_CLOSEADAPTER {
                hAdapter: open.hAdapter,
            });
            (
                addr.map(|a| (a.BusNumber, a.DeviceNumber, a.FunctionNumber)),
                ty.map(|t| t.Anonymous.Value).unwrap_or(0),
            )
        }
    }
}

#[cfg(not(windows))]
pub fn enumerate() -> anyhow::Result<Vec<GpuInfo>> {
    Ok(Vec::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu(vendor: u32, vram_gib: u64) -> GpuInfo {
        GpuInfo {
            name: "x".into(),
            vendor_id: vendor,
            device_id: 1,
            luid: 1,
            dedicated_vram: vram_gib * GIB,
            shared_memory: 0,
            pci: None,
            kmt_type: 0,
        }
    }

    #[test]
    fn integrated_detection() {
        let mut amd_igpu = gpu(VENDOR_AMD, 0);
        amd_igpu.dedicated_vram = 512 << 20;
        assert!(amd_igpu.is_integrated());
        assert!(!gpu(VENDOR_AMD, 16).is_integrated());
        assert!(!gpu(VENDOR_NVIDIA, 1).is_integrated());
    }

    /// The adapters DXGI reported on the owner's PC on 2026-12-16: the
    /// RTX 5080, the Ryzen iGPU, and a virtual-monitor adapter that copies
    /// the 5080's name.
    #[test]
    fn virtual_monitor_duplicate_is_dropped() {
        let rtx = |luid, pci, kmt| GpuInfo {
            name: "NVIDIA GeForce RTX 5080".into(),
            vendor_id: VENDOR_NVIDIA,
            device_id: 0x2c02,
            luid,
            dedicated_vram: 16_753_098_752,
            shared_memory: 0,
            pci,
            kmt_type: kmt,
        };
        let igpu = GpuInfo {
            name: "AMD Radeon(TM) Graphics".into(),
            vendor_id: VENDOR_AMD,
            device_id: 0x13c0,
            luid: 0xf984f30b,
            dedicated_vram: 2_119_970_816,
            shared_memory: 0,
            pci: Some((122, 0, 0)),
            kmt_type: 0x2323,
        };
        let raw = vec![
            rtx(0x12605, Some((1, 0, 0)), 0x231b),
            igpu.clone(),
            rtx(0x1dba9, Some((u32::MAX, 0xffff, 0xffff)), 0x0342),
        ];
        let kept = physical_only(raw);
        assert_eq!(
            kept.iter().map(|g| g.luid).collect::<Vec<_>>(),
            vec![0x12605, 0xf984f30b]
        );
        assert!(!kept[0].is_integrated());
        assert!(kept[1].is_integrated());
    }

    #[test]
    fn same_pci_address_counts_once() {
        let mut a = gpu(VENDOR_NVIDIA, 12);
        a.pci = Some((3, 0, 0));
        a.kmt_type = 0x1b;
        let mut b = a.clone();
        b.luid = 2;
        let mut c = a.clone();
        c.pci = Some((4, 0, 0));
        c.luid = 3;
        assert_eq!(
            physical_only(vec![a, b, c])
                .iter()
                .map(|g| g.luid)
                .collect::<Vec<_>>(),
            vec![1, 3]
        );
    }

    #[test]
    fn gib_formatting() {
        assert_eq!(format_gib(16 * GIB), "16 GB");
        assert_eq!(format_gib(12 * GIB - (100 << 20)), "12 GB");
        assert_eq!(format_gib(512 << 20), "512 MB");
    }
}
