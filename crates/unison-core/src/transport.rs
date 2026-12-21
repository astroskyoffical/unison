//! How data moves between GPUs, and what each way costs.
//!
//! Every method here has a matching backend in the runtime layer (see
//! `layer/include/unison_link.h`). The planner picks a method per resource
//! from the link's measured (or assumed) numbers, so when peer-to-peer
//! becomes available (Linux patched kernel module, or the open
//! nvdriver-windows kernel driver), only the `Link` numbers change and the
//! plans switch over by themselves.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Method {
    /// Copy engine GPU A -> system RAM, then system RAM -> GPU B, one after
    /// the other. Works everywhere.
    HostStaged,
    /// The same two hops cut into chunks and overlapped, so the total is
    /// about one hop. Works everywhere.
    HostChunked,
    /// GPU A writes to system RAM; GPU B's shaders read it from there
    /// directly. Best for data read once (the other GPU's finished frame).
    HostZeroCopy,
    /// Copy engine of one GPU moves data straight into the other's memory.
    P2pCopy,
    /// The producing pass writes its output into both GPUs' memory as it
    /// renders, so nothing is left to copy when it ends.
    P2pWrite,
    /// The consuming pass reads only the texels it needs from the other GPU.
    P2pRead,
}

impl Method {
    pub const ALL: [Method; 6] = [
        Method::HostStaged,
        Method::HostChunked,
        Method::HostZeroCopy,
        Method::P2pCopy,
        Method::P2pWrite,
        Method::P2pRead,
    ];
    pub fn needs_p2p(self) -> bool {
        matches!(self, Method::P2pCopy | Method::P2pWrite | Method::P2pRead)
    }
    pub fn label(self) -> &'static str {
        match self {
            Method::HostStaged => "through system RAM",
            Method::HostChunked => "through system RAM, chunked",
            Method::HostZeroCopy => "read from system RAM",
            Method::P2pCopy => "peer copy",
            Method::P2pWrite => "peer write in the pass",
            Method::P2pRead => "peer read in the pass",
        }
    }
}

/// How GPUs tell each other that data is ready.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Sync {
    /// The CPU waits on one GPU and then releases the other.
    CpuRoundTrip,
    /// A D3D12 cross-adapter fence shared into Vulkan as a timeline semaphore.
    CrossAdapterFence,
    /// One GPU spins on a flag the other sets with a PCIe atomic.
    P2pFlag,
}

/// Where a `Link`'s numbers came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    Assumed,
    Measured,
}

/// One direction of the connection between two GPUs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Link {
    /// Copy speed GPU <-> system RAM over each card's own slot, GB/s.
    pub host_gbps: f64,
    /// Direct GPU -> GPU write speed, GB/s; None = peer-to-peer not available.
    pub p2p_write_gbps: Option<f64>,
    /// Direct read speed from the other GPU, GB/s.
    pub p2p_read_gbps: Option<f64>,
    /// PCIe atomics work between the cards.
    pub p2p_atomics: bool,
    /// Fixed cost to start one copy job, microseconds.
    pub copy_setup_us: f64,
    /// Chunk size for chunked copies, MB.
    pub chunk_mb: f64,
    pub sync: Sync,
    pub sync_us: f64,
    pub source: Source,
    /// Free text: platform and driver the numbers belong to.
    pub note: String,
}

impl Link {
    /// Windows with NVIDIA's own driver, PCIe 5.0 x8 per card (the owner's
    /// X870E Hero with two cards). Peer-to-peer is blocked on GeForce.
    pub fn windows_pcie5_x8() -> Link {
        Link {
            host_gbps: 25.0,
            p2p_write_gbps: None,
            p2p_read_gbps: None,
            p2p_atomics: false,
            copy_setup_us: 20.0,
            chunk_mb: 4.0,
            sync: Sync::CrossAdapterFence,
            sync_us: 40.0,
            source: Source::Assumed,
            note: "Windows, NVIDIA driver, PCIe 5.0 x8 per card (assumed)".into(),
        }
    }

    /// The same slots with peer-to-peer working (Linux patched module or
    /// nvdriver-windows). Reads assumed slower than writes until measured.
    pub fn with_p2p(mut self, write_gbps: f64, atomics: bool) -> Link {
        self.p2p_write_gbps = Some(write_gbps);
        self.p2p_read_gbps = Some(write_gbps * 0.7);
        self.p2p_atomics = atomics;
        if atomics {
            self.sync = Sync::P2pFlag;
            self.sync_us = 5.0;
        }
        self.note = format!("{} + peer-to-peer (assumed)", self.note);
        self
    }

    pub fn available(&self, m: Method) -> bool {
        !m.needs_p2p() || self.p2p_write_gbps.is_some()
    }

    pub fn load(path: &std::path::Path) -> anyhow::Result<Link> {
        Ok(toml::from_str(&std::fs::read_to_string(path)?)?)
    }
}

/// Cost of moving `bytes` once.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Cost {
    /// Time after the producing pass ends until the data can be used, ms.
    pub link_ms: f64,
    /// Time added to the producing pass, ms.
    pub producer_ms: f64,
    /// Time added to the consuming pass, ms.
    pub consumer_ms: f64,
}

impl Cost {
    pub fn total(&self) -> f64 {
        self.link_ms + self.producer_ms + self.consumer_ms
    }
}

fn ms(bytes: f64, gbps: f64) -> f64 {
    bytes / (gbps * 1e9) * 1e3
}

/// `touched` = share of the data the consumer actually reads (P2pRead only
/// fetches that much). `producer_pass_ms` = how long the producing pass runs
/// (P2pWrite spreads its writes over it).
pub fn cost(
    link: &Link,
    method: Method,
    bytes: u64,
    touched: f64,
    producer_pass_ms: f64,
) -> Option<Cost> {
    if !link.available(method) {
        return None;
    }
    let b = bytes as f64;
    let setup = link.copy_setup_us / 1e3;
    let sync = link.sync_us / 1e3;
    let chunk = (link.chunk_mb * 1e6).min(b);
    Some(match method {
        Method::HostStaged => Cost {
            link_ms: 2.0 * ms(b, link.host_gbps) + 2.0 * setup + sync,
            producer_ms: 0.0,
            consumer_ms: 0.0,
        },
        Method::HostChunked => Cost {
            link_ms: ms(b, link.host_gbps) + ms(chunk, link.host_gbps) + 2.0 * setup + sync,
            producer_ms: 0.0,
            consumer_ms: 0.0,
        },
        Method::HostZeroCopy => Cost {
            link_ms: ms(b, link.host_gbps) + setup + sync,
            producer_ms: 0.0,
            consumer_ms: ms(b * touched, link.host_gbps),
        },
        Method::P2pCopy => Cost {
            link_ms: ms(b, link.p2p_write_gbps?) + setup + sync,
            producer_ms: 0.0,
            consumer_ms: 0.0,
        },
        Method::P2pWrite => {
            let write = ms(b, link.p2p_write_gbps?);
            Cost {
                link_ms: sync,
                producer_ms: (write - producer_pass_ms).max(0.0),
                consumer_ms: 0.0,
            }
        }
        Method::P2pRead => Cost {
            link_ms: sync,
            producer_ms: 0.0,
            consumer_ms: ms(b * touched, link.p2p_read_gbps?),
        },
    })
}

/// What this machine's GPU driver allows, as far as can be told without
/// running GPU work. The link lab replaces this with measurements.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Platform {
    /// The open nvdriver-windows kernel driver is installed (its service
    /// exists). It advertises peer-to-peer; whether copies work between two
    /// cards is unproven until measured.
    pub nvdriver_installed: bool,
}

#[cfg(windows)]
pub fn detect_platform() -> Platform {
    use windows::core::w;
    use windows::Win32::System::Registry::{
        RegGetValueW, HKEY_LOCAL_MACHINE, RRF_RT_REG_EXPAND_SZ, RRF_RT_REG_SZ,
    };
    let mut size = 0u32;
    let found = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            w!("SYSTEM\\CurrentControlSet\\Services\\nvdriver_wddm"),
            w!("ImagePath"),
            RRF_RT_REG_SZ | RRF_RT_REG_EXPAND_SZ,
            None,
            None,
            Some(&mut size as *mut u32),
        )
    };
    Platform {
        nvdriver_installed: found.is_ok(),
    }
}

#[cfg(not(windows))]
pub fn detect_platform() -> Platform {
    Platform {
        nvdriver_installed: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB66: u64 = 66_355_200; // 3840 x 2160 x 8 bytes

    #[test]
    fn host_paths_without_p2p() {
        let l = Link::windows_pcie5_x8();
        let staged = cost(&l, Method::HostStaged, MB66, 1.0, 1.0).unwrap();
        let chunked = cost(&l, Method::HostChunked, MB66, 1.0, 1.0).unwrap();
        // Two full hops vs about one hop.
        assert!(
            (staged.link_ms - (2.0 * 2.654208 + 0.04 + 0.04)).abs() < 1e-3,
            "{staged:?}"
        );
        assert!(
            (chunked.link_ms - (2.654208 + 0.16 + 0.04 + 0.04)).abs() < 1e-3,
            "{chunked:?}"
        );
        assert!(cost(&l, Method::P2pCopy, MB66, 1.0, 1.0).is_none());
    }

    #[test]
    fn p2p_write_hides_inside_a_long_pass() {
        let l = Link::windows_pcie5_x8().with_p2p(25.0, true);
        let c = cost(&l, Method::P2pWrite, MB66, 1.0, 3.0).unwrap();
        assert_eq!(c.producer_ms, 0.0);
        assert!((c.link_ms - 0.005).abs() < 1e-12);
        let short = cost(&l, Method::P2pWrite, MB66, 1.0, 1.0).unwrap();
        assert!((short.producer_ms - 1.654208).abs() < 1e-6);
        let read = cost(&l, Method::P2pRead, MB66, 0.05, 1.0).unwrap();
        assert!((read.consumer_ms - 66_355_200.0 * 0.05 / 17.5e9 * 1e3).abs() < 1e-9);
    }
}
