//! Summarise a captured trace: `cargo run -p unison-core --release --example trace_report -- trace.json [fps]`
use unison_core::classify::{classify, Class};
use unison_core::estimate::{estimate, Inputs};
use unison_core::trace::Trace;

fn main() -> anyhow::Result<()> {
    let mut a = std::env::args().skip(1);
    let path = a.next().expect("trace path");
    let fps: f64 = a.next().map(|s| s.parse().unwrap()).unwrap_or(60.0);
    let t = Trace::load(std::path::Path::new(&path))?;
    let c = classify(&t);
    let count = |k: Class| c.iter().filter(|x| x.class == k).count();
    println!(
        "{}: {} frames, {} resources",
        t.game,
        t.frames.len(),
        t.resources.len()
    );
    println!(
        "static {}  per-frame {}  carried over {}  unused {}",
        count(Class::Static),
        count(Class::FrameLocal),
        count(Class::Temporal),
        count(Class::Unused)
    );
    let mut carried: Vec<_> = c.iter().filter(|x| x.class == Class::Temporal).collect();
    carried.sort_by_key(|x| {
        std::cmp::Reverse(t.resource(x.resource).map(|r| r.size_bytes()).unwrap_or(0))
    });
    let total: u64 = carried
        .iter()
        .filter_map(|x| t.resource(x.resource))
        .map(|r| r.size_bytes())
        .sum();
    println!("carried-over bytes per frame: {:.1} MB", total as f64 / 1e6);
    for x in carried.iter().take(12) {
        let r = t.resource(x.resource).unwrap();
        println!(
            "  {:<40} {:>7.2} MB  consistent {}  first reader pass {:?}  producer pass {:?}",
            r.name,
            r.size_bytes() as f64 / 1e6,
            x.consistent,
            x.first_reader,
            x.producer
        );
    }
    let f = &t.frames[t.frames.len() / 2];
    let mut passes: Vec<_> = f.passes.iter().collect();
    passes.sort_by(|a, b| b.gpu_ms.total_cmp(&a.gpu_ms));
    println!("heaviest passes in frame {}:", f.index);
    for p in passes.iter().take(10) {
        println!(
            "  {:>7.3} ms  {:<34} {} accesses",
            p.gpu_ms,
            p.name,
            p.accesses.len()
        );
    }
    let e = estimate(
        &t,
        &Inputs {
            fps,
            helper_speed: 0.65,
            link_gbps: 25.0,
            overhead_ms: 0.05,
            cpu_ms: a.next().map(|s| s.parse().unwrap()),
        },
    );
    println!(
        "\nwith fps {fps}: GPU {:.2} ms per {:.2} ms frame, busy {:.0} %",
        e.gpu_ms,
        e.frame_ms,
        e.gpu_busy * 100.0
    );
    println!("if the helper were an RTX 5070 (assumed 0.65 x 5080) on PCIe 5.0 x8:");
    for m in &e.modes {
        println!(
            "  {:<18} {:>7.0} fps  x{:.2}  {}",
            m.mode, m.fps, m.speedup, m.note
        );
    }
    println!("verdict: {}", e.verdict);
    Ok(())
}
