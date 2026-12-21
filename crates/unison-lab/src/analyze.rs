//! Offline experiments on dumped history buffers (no GPU needed):
//! how small can the history that crosses between GPUs get, and what does
//! each idea cost?
//!
//! Every lossless idea is checked by decoding (or by being trivially
//! invertible with data the receiver already has). The near-lossless idea
//! is run through the TAA recurrence for many frames to see whether its
//! error builds up.

use anyhow::{Context, Result};
use unison_core::codec::{med_pack_decode, med_pack_encode, ImageView};

pub struct Dump {
    pub width: u32,
    pub height: u32,
    pub hist: Vec<Vec<u8>>,
    pub cur: Vec<Vec<u8>>,
}

pub fn load(dir: &str) -> Result<Dump> {
    let info = std::fs::read_to_string(format!("{dir}/info.json"))
        .with_context(|| format!("no dump in {dir}; run --experiment dump first"))?;
    let num = |key: &str| -> u32 {
        let i = info.find(&format!("\"{key}\":")).unwrap() + key.len() + 3;
        info[i..]
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect::<String>()
            .parse()
            .unwrap()
    };
    let (width, height, frames) = (num("width"), num("height"), num("frames"));
    let read = |kind: &str| -> Result<Vec<Vec<u8>>> {
        (0..frames)
            .map(|k| Ok(std::fs::read(format!("{dir}/{kind}_{k:03}.bin"))?))
            .collect()
    };
    Ok(Dump {
        width,
        height,
        hist: read("hist")?,
        cur: read("cur")?,
    })
}

fn zigzag8(d: u8) -> u8 {
    let s = d as i8 as i16;
    if s >= 0 {
        (s * 2) as u8
    } else {
        (-s * 2 - 1) as u8
    }
}

/// Bits of the tile bit-packer (no prediction) on already-zigzagged
/// residuals: same patched-frame-of-reference cost model as the MED codec.
fn pack_bits(z: &[u8], w: u32, h: u32, ch: u32) -> u64 {
    let mut total = 0u64;
    let mut vals = Vec::with_capacity(64);
    for ty in 0..h.div_ceil(8) {
        for tx in 0..w.div_ceil(8) {
            for c in 0..ch {
                vals.clear();
                for y in ty * 8..(ty * 8 + 8).min(h) {
                    for x in tx * 8..(tx * 8 + 8).min(w) {
                        vals.push(z[((y * w + x) * ch + c) as usize] as u64);
                    }
                }
                let n = vals.len() as u64;
                let best = (0..=8u32)
                    .filter_map(|nb| {
                        let lim = (1u64 << nb) - 1;
                        let exc = vals.iter().filter(|&&v| v > lim).count() as u64;
                        (exc <= 63).then_some(n * nb as u64 + exc * (6 + 8))
                    })
                    .min()
                    .unwrap();
                total += 6 + 6 + best;
            }
        }
    }
    total
}

fn med_bytes(data: &[u8], w: u32, h: u32, word_bytes: u8, check: bool) -> usize {
    let view = ImageView {
        data,
        width: w,
        height: h,
        word_bytes,
        channels: 4,
        float: false,
    };
    let enc = med_pack_encode(&view);
    if check {
        assert_eq!(
            med_pack_decode(&enc).as_deref(),
            Some(data),
            "MED round trip failed"
        );
    }
    enc.len()
}

/// Lossless RGB -> YCoCg-R (Y 8 bits, Co / Cg 9 bits) as 16-bit words, alpha kept.
fn ycocg(src: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 2);
    for px in src.chunks_exact(4) {
        let (r, g, b) = (px[0] as i32, px[1] as i32, px[2] as i32);
        let co = r - b;
        let t = b + (co >> 1);
        let cg = g - t;
        let y = t + (cg >> 1);
        for v in [y, co + 256, cg + 256, px[3] as i32] {
            out.extend_from_slice(&(v as u16).to_le_bytes());
        }
    }
    out
}

fn ycocg_inverse_check(src: &[u8], coded: &[u8]) -> bool {
    coded
        .chunks_exact(8)
        .zip(src.chunks_exact(4))
        .all(|(c, px)| {
            let w = |i: usize| u16::from_le_bytes([c[2 * i], c[2 * i + 1]]) as i32;
            let (y, co, cg) = (w(0), w(1) - 256, w(2) - 256);
            let t = y - (cg >> 1);
            let g = cg + t;
            let b = t - (co >> 1);
            let r = b + co;
            [r, g, b] == [px[0] as i32, px[1] as i32, px[2] as i32]
        })
}

/// Residual against a prediction from the previous history, shifted by
/// (dx, dy) pixels: what the receiver can rebuild exactly, because it holds
/// the previous history already. Pixels whose source falls outside the
/// frame use the same position.
fn temporal_residual(cur: &[u8], prev: &[u8], w: u32, h: u32, dx: i32, dy: i32) -> Vec<u8> {
    let mut out = vec![0u8; cur.len()];
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let (sx, sy) = (x + dx, y + dy);
            let (sx, sy) = if sx >= 0 && sy >= 0 && sx < w as i32 && sy < h as i32 {
                (sx, sy)
            } else {
                (x, y)
            };
            let i = ((y * w as i32 + x) * 4) as usize;
            let j = ((sy * w as i32 + sx) * 4) as usize;
            for c in 0..4 {
                out[i + c] = cur[i + c].wrapping_sub(prev[j + c]);
            }
        }
    }
    out
}

fn zigzag_all(r: &[u8]) -> Vec<u8> {
    r.iter().map(|&d| zigzag8(d)).collect()
}

/// Drop `b` low bits with rounding: error at most 2^(b-1).
fn quantize(v: u8, b: u32) -> u8 {
    if b == 0 {
        return v;
    }
    let half = 1u32 << (b - 1);
    (((v as u32 + half) >> b) << b).min(255) as u8
}

fn psnr(a: &[u8], b: &[u8]) -> (f64, u32) {
    let mut se = 0.0f64;
    let mut max = 0u32;
    for (x, y) in a.iter().zip(b) {
        let d = (*x as i32 - *y as i32).unsigned_abs();
        max = max.max(d);
        se += (d * d) as f64;
    }
    let mse = se / a.len() as f64;
    (
        if mse == 0.0 {
            f64::INFINITY
        } else {
            10.0 * (255.0f64 * 255.0 / mse).log10()
        },
        max,
    )
}

fn resolve(hist: &[u8], cur: &[u8]) -> Vec<u8> {
    hist.iter()
        .zip(cur)
        .map(|(&h, &c)| ((h as u32 * 3 + c as u32 + 2) / 4) as u8)
        .collect()
}

pub fn run(dirs: &[String], link_gbps: &[f64]) -> Result<()> {
    for dir in dirs {
        let d = load(dir)?;
        let (w, h) = (d.width, d.height);
        let raw = d.hist[0].len() as f64;
        let frames: Vec<usize> = (12..d.hist.len()).collect();
        println!(
            "\n=== {dir}: {}x{}, {} history frames (measuring frames {}..{})",
            w,
            h,
            d.hist.len(),
            frames[0],
            frames.last().unwrap()
        );

        let mut sums: Vec<(String, f64)> = Vec::new();
        let mut add = |name: &str, bytes: f64| match sums.iter_mut().find(|s| s.0 == name) {
            Some(s) => s.1 += bytes,
            None => sums.push((name.to_string(), bytes)),
        };
        for (i, &k) in frames.iter().enumerate() {
            let check = i == 0;
            let hk = &d.hist[k];
            let prev = &d.hist[k - 1];
            add("raw", raw);
            add("spatial MED", med_bytes(hk, w, h, 1, check) as f64);
            let y = ycocg(hk);
            if check {
                assert!(ycocg_inverse_check(hk, &y), "YCoCg-R not lossless");
            }
            add(
                "YCoCg-R + spatial MED",
                med_bytes(&y, w, h, 2, check) as f64,
            );
            let td = temporal_residual(hk, prev, w, h, 0, 0);
            add(
                "temporal delta + pack",
                (pack_bits(&zigzag_all(&td), w, h, 4) / 8 + 16) as f64,
            );
            add(
                "temporal delta + MED",
                med_bytes(&zigzag_all(&td), w, h, 1, check) as f64,
            );
            // The lab camera scrolls 3 px right and 1 px down per frame, so
            // the previous history moved by (+3, +1): a game supplies this as
            // motion vectors.
            let mc = temporal_residual(hk, prev, w, h, 3, 1);
            add(
                "motion-comp. delta + pack",
                (pack_bits(&zigzag_all(&mc), w, h, 4) / 8 + 16) as f64,
            );
            add(
                "motion-comp. delta + MED",
                med_bytes(&zigzag_all(&mc), w, h, 1, check) as f64,
            );
            // What the receiver also knows: this frame's own image (cur) is
            // rendered there too in split-frame; in AFR it is not, so only
            // previous history is used above.
        }
        let n = frames.len() as f64;
        println!(
            "  {:<30} {:>10} {:>8} {:>12}",
            "lossless method", "bytes", "ratio", "bits/pixel"
        );
        for (name, total) in &sums {
            let b = total / n;
            println!(
                "  {:<30} {:>10.0} {:>7.2}:1 {:>12.2}",
                name,
                b,
                raw / b,
                b * 8.0 / (w * h) as f64
            );
        }

        // Near-lossless: TAA recurrence over 240 frames (current images
        // repeat), history quantised each time it crosses GPUs (every frame
        // in AFR). Compare with the exact sequence.
        println!(
            "\n  near-lossless history (dropped low bits, quantised every frame, 240 frames):"
        );
        println!(
            "  {:<10} {:>10} {:>8} {:>14} {:>16}",
            "low bits", "bytes", "ratio", "final PSNR dB", "max error /255"
        );
        for b in [1u32, 2, 3] {
            let mut exact = d.cur[0].clone();
            let mut lossy = d.cur[0].clone();
            let mut bytes = 0.0;
            let mut counted = 0.0;
            for k in 1..240usize {
                let c = &d.cur[k % d.cur.len()];
                // The sender quantises the history it sends; the receiver resolves with it.
                let sent: Vec<u8> = lossy.iter().map(|&v| quantize(v, b)).collect();
                if k >= 200 {
                    let shifted: Vec<u8> = sent.iter().map(|&v| v >> b).collect();
                    let prevq: Vec<u8> = {
                        let p: Vec<u8> = exact.iter().map(|&v| quantize(v, b) >> b).collect();
                        p
                    };
                    let _ = prevq;
                    bytes += med_bytes(&shifted, w, h, 1, false) as f64;
                    counted += 1.0;
                }
                lossy = resolve(&sent, c);
                exact = resolve(&exact, c);
            }
            let (p, m) = psnr(&exact, &lossy);
            let avg = bytes / counted;
            println!(
                "  {:<10} {:>10.0} {:>7.2}:1 {:>14.1} {:>16}",
                b,
                avg,
                raw / avg,
                p,
                m
            );
        }

        // When does each lossless method pay off? Encode + decode on two
        // 5080-class GPUs, measured codec throughput (lab stream test):
        // about 80 GB/s per side for the MED kernel.
        let codec_gbps = 80.0;
        let best = sums
            .iter()
            .filter(|s| s.0 != "raw")
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        let best_bytes = best.1 / n;
        println!(
            "\n  best lossless: {} ({:.2}:1). Time to move one history buffer:",
            best.0,
            raw / best_bytes
        );
        println!(
            "  {:>12} {:>12} {:>16} {:>10}",
            "link GB/s", "raw ms", "compressed ms", "saves"
        );
        for &l in link_gbps {
            let raw_ms = raw / (l * 1e9) * 1e3;
            let comp_ms = best_bytes / (l * 1e9) * 1e3 + 2.0 * raw / (codec_gbps * 1e9) * 1e3;
            println!(
                "  {:>12.1} {:>12.3} {:>16.3} {:>9.0}%",
                l,
                raw_ms,
                comp_ms,
                (1.0 - comp_ms / raw_ms) * 100.0
            );
        }
    }
    Ok(())
}
