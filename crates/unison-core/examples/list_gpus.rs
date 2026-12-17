//! Print every GPU Unison sees: `cargo run -p unison-core --example list_gpus`
fn main() -> anyhow::Result<()> {
    for g in unison_core::gpu::enumerate()? {
        println!(
            "{:<34} vendor {:04x} device {:04x} luid {:016x} vram {} ({} B) pci {:?} kmt_type {:#06x} integrated {}",
            g.name,
            g.vendor_id,
            g.device_id,
            g.luid,
            unison_core::gpu::format_gib(g.dedicated_vram),
            g.dedicated_vram,
            g.pci,
            g.kmt_type,
            g.is_integrated()
        );
    }
    Ok(())
}
