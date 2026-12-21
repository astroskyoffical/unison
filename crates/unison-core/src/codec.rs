//! Lossless codecs for data that crosses between GPUs, plus the calibration
//! that measures them on real dumps of a game's buffers.
//!
//! All three are built for GPUs: the image is cut into 8 x 8 tiles, each
//! tile and channel is coded on its own with a fixed bit width, so one GPU
//! thread can encode or decode one tile without looking at any other. These
//! Rust versions are the reference: the GPU (compute shader) versions must
//! produce the same bytes, and calibration uses these to measure the
//! compression ratio a game's buffers actually reach.
//!
//! - `Squeeze`: drop channels that hold one constant value (an unused alpha,
//!   an unused stencil). Almost free.
//! - `MedPack`: predict each value from its left, upper and upper-left
//!   neighbours with the median edge detector of JPEG-LS / LOCO-I, then store
//!   the prediction errors with the smallest bit width that fits the tile.
//!   Floats are first mapped to integers that sort the same way, so smooth
//!   depth and motion fields give small errors.
//! - `XorPack`: XOR with the version sent last time and bit-pack, for buffers
//!   that change little between frames.
//!
//! Lossy coding (PyroWave) is allowed only for the image shown on screen,
//! and only when every frame goes through it; see `Codec::PyroWave`.

use serde::{Deserialize, Serialize};

pub const TILE: u32 = 8;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum Codec {
    Raw,
    Squeeze,
    MedPack,
    XorPack,
    /// PyroWave wavelet codec (lossy, GPU compute): only for the presented
    /// image, at a fixed bit rate. Not run here; its size follows from the
    /// bit rate.
    PyroWave {
        mbit_per_s: u32,
    },
}

impl Codec {
    pub fn is_lossless(self) -> bool {
        !matches!(self, Codec::PyroWave { .. })
    }
    pub fn label(self) -> String {
        match self {
            Codec::Raw => "raw".into(),
            Codec::Squeeze => "squeeze".into(),
            Codec::MedPack => "med-pack".into(),
            Codec::XorPack => "xor-pack".into(),
            Codec::PyroWave { mbit_per_s } => format!("pyrowave {mbit_per_s} Mbit/s"),
        }
    }
}

/// Assumed GPU speeds of the codecs in GB/s of raw data, until the link lab
/// measures them on the actual cards.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CodecSpeeds {
    pub squeeze_gbps: f64,
    pub med_encode_gbps: f64,
    pub med_decode_gbps: f64,
    pub xor_gbps: f64,
    /// PyroWave encode + decode time at 4K, ms (its README: < ~0.2 ms each).
    pub pyrowave_4k_ms: f64,
    pub measured: bool,
}

impl Default for CodecSpeeds {
    fn default() -> Self {
        CodecSpeeds {
            squeeze_gbps: 400.0,
            med_encode_gbps: 120.0,
            med_decode_gbps: 120.0,
            xor_gbps: 300.0,
            pyrowave_4k_ms: 0.4,
            measured: false,
        }
    }
}

impl CodecSpeeds {
    /// (encode ms, decode ms) for `raw_bytes` of input.
    pub fn cost_ms(&self, codec: Codec, raw_bytes: u64) -> (f64, f64) {
        let gb = raw_bytes as f64 / 1e9;
        match codec {
            Codec::Raw => (0.0, 0.0),
            Codec::Squeeze => (gb / self.squeeze_gbps * 1e3, gb / self.squeeze_gbps * 1e3),
            Codec::MedPack => (
                gb / self.med_encode_gbps * 1e3,
                gb / self.med_decode_gbps * 1e3,
            ),
            Codec::XorPack => (gb / self.xor_gbps * 1e3, gb / self.xor_gbps * 1e3),
            Codec::PyroWave { .. } => {
                let scale = raw_bytes as f64 / (3840.0 * 2160.0 * 4.0);
                (
                    self.pyrowave_4k_ms / 2.0 * scale,
                    self.pyrowave_4k_ms / 2.0 * scale,
                )
            }
        }
    }
}

/// A tightly packed image (or buffer, with height 1) seen as words.
#[derive(Debug, Clone, Copy)]
pub struct ImageView<'a> {
    pub data: &'a [u8],
    pub width: u32,
    pub height: u32,
    pub word_bytes: u8,
    pub channels: u8,
    pub float: bool,
}

impl<'a> ImageView<'a> {
    fn mask(&self) -> u32 {
        if self.word_bytes == 4 {
            u32::MAX
        } else {
            (1u32 << (self.word_bytes as u32 * 8)) - 1
        }
    }
    fn word(&self, x: u32, y: u32, c: u32) -> u32 {
        let i =
            ((y * self.width + x) * self.channels as u32 + c) as usize * self.word_bytes as usize;
        let mut v = 0u32;
        for b in 0..self.word_bytes as usize {
            v |= (self.data[i + b] as u32) << (8 * b);
        }
        v
    }
    fn valid(&self) -> bool {
        self.data.len()
            == self.width as usize
                * self.height as usize
                * self.channels as usize
                * self.word_bytes as usize
    }
}

fn put_word(out: &mut [u8], i: usize, wb: u8, v: u32) {
    for b in 0..wb as usize {
        out[i * wb as usize + b] = (v >> (8 * b)) as u8;
    }
}

/// Float bits -> integer with the same order (negative floats reversed).
fn to_ordered(v: u32, wb: u8, float: bool, mask: u32) -> u32 {
    if !float {
        return v;
    }
    let sign = 1u32 << (wb as u32 * 8 - 1);
    if v & sign != 0 {
        !v & mask
    } else {
        v | sign
    }
}

fn from_ordered(u: u32, wb: u8, float: bool, mask: u32) -> u32 {
    if !float {
        return u;
    }
    let sign = 1u32 << (wb as u32 * 8 - 1);
    if u & sign != 0 {
        u & !sign
    } else {
        !u & mask
    }
}

fn med(a: u32, b: u32, c: u32) -> u32 {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    if c >= hi {
        lo
    } else if c <= lo {
        hi
    } else {
        (a as i64 + b as i64 - c as i64) as u32
    }
}

/// Prediction for (x, y) inside a tile from values already known: the first
/// row and column continue the slope of the two previous values (a linear
/// ramp, such as depth on a floor, predicts exactly); inside, the JPEG-LS
/// median edge detector.
fn predict(x: u32, y: u32, mask: u32, v: impl Fn(u32, u32) -> u32) -> u32 {
    let slope = |a: u32, b: u32| a.wrapping_mul(2).wrapping_sub(b) & mask;
    match (x, y) {
        (1, 0) => v(0, 0),
        (_, 0) => slope(v(x - 1, 0), v(x - 2, 0)),
        (0, 1) => v(0, 0),
        (0, _) => slope(v(0, y - 1), v(0, y - 2)),
        _ => med(v(x - 1, y), v(x, y - 1), v(x - 1, y - 1)),
    }
}

fn zigzag(diff: u32, bits: u32) -> u64 {
    let full = 1i64 << bits;
    let d = diff as i64;
    let s = if d >= full / 2 { d - full } else { d };
    if s >= 0 {
        (s as u64) << 1
    } else {
        ((-s as u64) << 1) - 1
    }
}

fn unzigzag(z: u64, bits: u32, mask: u32) -> u32 {
    let s: i64 = if z & 1 == 0 {
        (z >> 1) as i64
    } else {
        -(((z + 1) >> 1) as i64)
    };
    let _ = bits;
    (s as u32) & mask
}

fn bits_for(v: u64) -> u32 {
    64 - v.leading_zeros()
}

struct BitWriter {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}
impl BitWriter {
    fn new() -> Self {
        BitWriter {
            out: Vec::new(),
            acc: 0,
            n: 0,
        }
    }
    fn put(&mut self, v: u64, bits: u32) {
        if bits == 0 {
            return;
        }
        let mut v = v;
        let mut bits = bits;
        while bits > 0 {
            let take = bits.min(32);
            let part = v & ((1u64 << take) - 1);
            self.acc |= part << self.n;
            self.n += take;
            v >>= take;
            bits -= take;
            while self.n >= 8 {
                self.out.push(self.acc as u8);
                self.acc >>= 8;
                self.n -= 8;
            }
        }
    }
    fn finish(mut self) -> Vec<u8> {
        if self.n > 0 {
            self.out.push(self.acc as u8);
        }
        self.out
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    acc: u64,
    n: u32,
}
impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        BitReader {
            data,
            pos: 0,
            acc: 0,
            n: 0,
        }
    }
    fn get(&mut self, bits: u32) -> Option<u64> {
        if bits == 0 {
            return Some(0);
        }
        let mut out = 0u64;
        let mut got = 0;
        while got < bits {
            while self.n < 32 {
                let byte = *self.data.get(self.pos).unwrap_or(&0);
                if self.pos >= self.data.len() && self.n == 0 {
                    return None;
                }
                self.pos += 1;
                self.acc |= (byte as u64) << self.n;
                self.n += 8;
            }
            let take = (bits - got).min(32);
            out |= (self.acc & ((1u64 << take) - 1)) << got;
            self.acc >>= take;
            self.n -= take;
            got += take;
        }
        Some(out)
    }
}

const HEADER: usize = 16;

fn header(img: &ImageView, magic: &[u8; 4]) -> Vec<u8> {
    let mut h = Vec::with_capacity(HEADER);
    h.extend_from_slice(magic);
    h.extend_from_slice(&img.width.to_le_bytes());
    h.extend_from_slice(&img.height.to_le_bytes());
    h.extend_from_slice(&[img.word_bytes, img.channels, img.float as u8, 0]);
    h
}

struct Header {
    width: u32,
    height: u32,
    wb: u8,
    ch: u8,
    float: bool,
}

fn read_header(data: &[u8], magic: &[u8; 4]) -> Option<Header> {
    if data.len() < HEADER || &data[0..4] != magic {
        return None;
    }
    Some(Header {
        width: u32::from_le_bytes(data[4..8].try_into().ok()?),
        height: u32::from_le_bytes(data[8..12].try_into().ok()?),
        wb: data[12],
        ch: data[13],
        float: data[14] != 0,
    })
}

fn tiles(w: u32, h: u32) -> impl Iterator<Item = (u32, u32, u32, u32)> {
    (0..h.div_ceil(TILE)).flat_map(move |ty| {
        (0..w.div_ceil(TILE)).map(move |tx| {
            let (x0, y0) = (tx * TILE, ty * TILE);
            (x0, y0, TILE.min(w - x0), TILE.min(h - y0))
        })
    })
}

/// Lossless: median-edge prediction inside each 8 x 8 tile, bit-packed errors.
pub fn med_pack_encode(img: &ImageView) -> Vec<u8> {
    assert!(img.valid(), "image size does not match its data");
    let bits = img.word_bytes as u32 * 8;
    let mask = img.mask();
    let mut out = header(img, b"UMP1");
    let mut bw = BitWriter::new();
    let mut zz = Vec::with_capacity((TILE * TILE) as usize);
    for (x0, y0, tw, th) in tiles(img.width, img.height) {
        for c in 0..img.channels as u32 {
            let v = |x: u32, y: u32| {
                to_ordered(img.word(x0 + x, y0 + y, c), img.word_bytes, img.float, mask)
            };
            zz.clear();
            for y in 0..th {
                for x in 0..tw {
                    if x == 0 && y == 0 {
                        continue;
                    }
                    let pred = predict(x, y, mask, |x, y| v(x, y));
                    zz.push(zigzag(v(x, y).wrapping_sub(pred) & mask, bits));
                }
            }
            let nb = best_width(&zz, bits);
            let limit = if nb >= 64 { u64::MAX } else { (1u64 << nb) - 1 };
            let exceptions: Vec<(usize, u64)> = zz
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, z)| z > limit)
                .collect();
            bw.put(nb as u64, 6);
            bw.put(v(0, 0) as u64, bits);
            bw.put(exceptions.len() as u64, 6);
            for &z in &zz {
                bw.put(if z > limit { 0 } else { z }, nb);
            }
            for &(i, z) in &exceptions {
                bw.put(i as u64, 6);
                bw.put(z, bits);
            }
        }
    }
    out.extend(bw.finish());
    out
}

/// Bit width for a tile's errors that gives the fewest bits in total, with
/// values that do not fit stored after the tile as (position, value)
/// exceptions: "patched frame of reference", as in FastPFor.
fn best_width(zz: &[u64], bits: u32) -> u32 {
    let n = zz.len() as u64;
    (0..=bits)
        .min_by_key(|&nb| {
            let limit = if nb >= 64 { u64::MAX } else { (1u64 << nb) - 1 };
            let exc = zz.iter().filter(|&&z| z > limit).count() as u64;
            if exc > 63 {
                u64::MAX
            } else {
                n * nb as u64 + exc * (6 + bits as u64)
            }
        })
        .unwrap_or(bits)
}

pub fn med_pack_decode(data: &[u8]) -> Option<Vec<u8>> {
    let h = read_header(data, b"UMP1")?;
    let bits = h.wb as u32 * 8;
    let mask = if h.wb == 4 {
        u32::MAX
    } else {
        (1u32 << bits) - 1
    };
    let mut out = vec![0u8; h.width as usize * h.height as usize * h.ch as usize * h.wb as usize];
    let mut br = BitReader::new(&data[HEADER..]);
    let mut tile = vec![0u32; (TILE * TILE) as usize];
    let mut zz: Vec<u64> = Vec::with_capacity((TILE * TILE) as usize);
    for (x0, y0, tw, th) in tiles(h.width, h.height) {
        for c in 0..h.ch as u32 {
            let nb = br.get(6)? as u32;
            tile[0] = br.get(bits)? as u32;
            let nexc = br.get(6)? as usize;
            let count = (tw * th - 1) as usize;
            zz.clear();
            for _ in 0..count {
                zz.push(br.get(nb)?);
            }
            for _ in 0..nexc {
                let i = br.get(6)? as usize;
                let z = br.get(bits)?;
                *zz.get_mut(i)? = z;
            }
            let mut k = 0;
            for y in 0..th {
                for x in 0..tw {
                    if x == 0 && y == 0 {
                        continue;
                    }
                    let pred = predict(x, y, mask, |x, y| tile[(y * TILE + x) as usize]);
                    let z = zz[k];
                    k += 1;
                    tile[(y * TILE + x) as usize] =
                        pred.wrapping_add(unzigzag(z, bits, mask)) & mask;
                }
            }
            for y in 0..th {
                for x in 0..tw {
                    let v = from_ordered(tile[(y * TILE + x) as usize], h.wb, h.float, mask);
                    let i = (((y0 + y) * h.width + x0 + x) * h.ch as u32 + c) as usize;
                    put_word(&mut out, i, h.wb, v);
                }
            }
        }
    }
    Some(out)
}

/// Lossless: XOR with the previous version, bit-packed per tile.
pub fn xor_pack_encode(img: &ImageView, prev: &[u8]) -> Vec<u8> {
    assert!(img.valid() && prev.len() == img.data.len(), "sizes differ");
    let prev_img = ImageView { data: prev, ..*img };
    let mut out = header(img, b"UXP1");
    let mut bw = BitWriter::new();
    let mut vals = Vec::with_capacity((TILE * TILE) as usize);
    for (x0, y0, tw, th) in tiles(img.width, img.height) {
        for c in 0..img.channels as u32 {
            vals.clear();
            for y in 0..th {
                for x in 0..tw {
                    vals.push(
                        (img.word(x0 + x, y0 + y, c) ^ prev_img.word(x0 + x, y0 + y, c)) as u64,
                    );
                }
            }
            let nb = vals.iter().map(|&v| bits_for(v)).max().unwrap_or(0);
            bw.put(nb as u64, 6);
            for &v in &vals {
                bw.put(v, nb);
            }
        }
    }
    out.extend(bw.finish());
    out
}

pub fn xor_pack_decode(data: &[u8], prev: &[u8]) -> Option<Vec<u8>> {
    let h = read_header(data, b"UXP1")?;
    let mut out = vec![0u8; prev.len()];
    if out.len() != h.width as usize * h.height as usize * h.ch as usize * h.wb as usize {
        return None;
    }
    let prev_img = ImageView {
        data: prev,
        width: h.width,
        height: h.height,
        word_bytes: h.wb,
        channels: h.ch,
        float: h.float,
    };
    let mut br = BitReader::new(&data[HEADER..]);
    for (x0, y0, tw, th) in tiles(h.width, h.height) {
        for c in 0..h.ch as u32 {
            let nb = br.get(6)? as u32;
            for y in 0..th {
                for x in 0..tw {
                    let v = br.get(nb)? as u32 ^ prev_img.word(x0 + x, y0 + y, c);
                    let i = (((y0 + y) * h.width + x0 + x) * h.ch as u32 + c) as usize;
                    put_word(&mut out, i, h.wb, v);
                }
            }
        }
    }
    Some(out)
}

/// Lossless: channels that hold a single value everywhere are sent once.
pub fn squeeze_encode(img: &ImageView) -> Vec<u8> {
    assert!(img.valid());
    let n = (img.width * img.height) as usize;
    let mut constant = vec![true; img.channels as usize];
    let first: Vec<u32> = (0..img.channels as u32)
        .map(|c| if n > 0 { img.word(0, 0, c) } else { 0 })
        .collect();
    for y in 0..img.height {
        for x in 0..img.width {
            for c in 0..img.channels as u32 {
                if constant[c as usize] && img.word(x, y, c) != first[c as usize] {
                    constant[c as usize] = false;
                }
            }
        }
    }
    let mut out = header(img, b"USQ1");
    let mask_byte = constant
        .iter()
        .enumerate()
        .fold(0u8, |m, (i, &k)| m | ((k as u8) << i));
    out.push(mask_byte);
    for (c, &k) in constant.iter().enumerate() {
        if k {
            out.extend_from_slice(&first[c].to_le_bytes());
        }
    }
    for y in 0..img.height {
        for x in 0..img.width {
            for c in 0..img.channels as u32 {
                if !constant[c as usize] {
                    let v = img.word(x, y, c);
                    out.extend_from_slice(&v.to_le_bytes()[..img.word_bytes as usize]);
                }
            }
        }
    }
    out
}

pub fn squeeze_decode(data: &[u8]) -> Option<Vec<u8>> {
    let h = read_header(data, b"USQ1")?;
    let mut p = HEADER;
    let mask_byte = *data.get(p)?;
    p += 1;
    let mut consts = vec![None; h.ch as usize];
    for (c, slot) in consts.iter_mut().enumerate() {
        if mask_byte & (1 << c) != 0 {
            *slot = Some(u32::from_le_bytes(data.get(p..p + 4)?.try_into().ok()?));
            p += 4;
        }
    }
    let n = h.width as usize * h.height as usize;
    let mut out = vec![0u8; n * h.ch as usize * h.wb as usize];
    for i in 0..n {
        for c in 0..h.ch as usize {
            let v = match consts[c] {
                Some(v) => v,
                None => {
                    let mut v = 0u32;
                    for b in 0..h.wb as usize {
                        v |= (*data.get(p + b)? as u32) << (8 * b);
                    }
                    p += h.wb as usize;
                    v
                }
            };
            put_word(&mut out, i * h.ch as usize + c, h.wb, v);
        }
    }
    Some(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Measured {
    pub codec: Codec,
    pub raw_bytes: u64,
    pub coded_bytes: u64,
    /// Decoding gave back exactly the input.
    pub lossless_verified: bool,
}

impl Measured {
    pub fn ratio(&self) -> f64 {
        if self.coded_bytes == 0 {
            1.0
        } else {
            self.raw_bytes as f64 / self.coded_bytes as f64
        }
    }
}

/// Run every lossless codec on a sample and check each one round-trips.
pub fn measure(img: &ImageView, prev: Option<&[u8]>) -> Vec<Measured> {
    let raw = img.data.len() as u64;
    let mut out = vec![Measured {
        codec: Codec::Raw,
        raw_bytes: raw,
        coded_bytes: raw,
        lossless_verified: true,
    }];
    let sq = squeeze_encode(img);
    out.push(Measured {
        codec: Codec::Squeeze,
        raw_bytes: raw,
        coded_bytes: sq.len() as u64,
        lossless_verified: squeeze_decode(&sq).as_deref() == Some(img.data),
    });
    let mp = med_pack_encode(img);
    out.push(Measured {
        codec: Codec::MedPack,
        raw_bytes: raw,
        coded_bytes: mp.len() as u64,
        lossless_verified: med_pack_decode(&mp).as_deref() == Some(img.data),
    });
    if let Some(prev) = prev.filter(|p| p.len() == img.data.len()) {
        let xp = xor_pack_encode(img, prev);
        out.push(Measured {
            codec: Codec::XorPack,
            raw_bytes: raw,
            coded_bytes: xp.len() as u64,
            lossless_verified: xor_pack_decode(&xp, prev).as_deref() == Some(img.data),
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthetic::{f16_bits, sample_data};
    use crate::trace::Format;

    fn view(data: &[u8], f: Format, w: u32, h: u32) -> ImageView<'_> {
        let (wb, ch, float) = f.words();
        ImageView {
            data,
            width: w,
            height: h,
            word_bytes: wb,
            channels: ch,
            float,
        }
    }

    #[test]
    fn med_pack_round_trips_every_format() {
        for f in [
            Format::D32f,
            Format::Rg16f,
            Format::Rgba16f,
            Format::Rgba8,
            Format::Rgb10a2,
        ] {
            // Odd sizes exercise partial edge tiles.
            let d = sample_data(f, 3, 37, 21);
            let img = view(&d, f, 37, 21);
            let enc = med_pack_encode(&img);
            assert_eq!(med_pack_decode(&enc).as_deref(), Some(&d[..]), "{f:?}");
        }
    }

    #[test]
    fn negative_floats_round_trip() {
        let mut d = Vec::new();
        for i in 0..64 {
            let v = (i as f32 - 32.0) * 0.37;
            d.extend_from_slice(&f16_bits(v).to_le_bytes());
            d.extend_from_slice(&f16_bits(-v * 2.0).to_le_bytes());
        }
        let img = view(&d, Format::Rg16f, 8, 8);
        assert_eq!(
            med_pack_decode(&med_pack_encode(&img)).as_deref(),
            Some(&d[..])
        );
        let mut d32 = Vec::new();
        for i in 0..100 {
            d32.extend_from_slice(&((i as f32 - 50.0) * 1.5e-3).to_le_bytes());
        }
        let img = view(&d32, Format::R32f, 10, 10);
        assert_eq!(
            med_pack_decode(&med_pack_encode(&img)).as_deref(),
            Some(&d32[..])
        );
    }

    #[test]
    fn smooth_depth_compresses_well() {
        let d = sample_data(Format::D32f, 3, 256, 144);
        let m = measure(&view(&d, Format::D32f, 256, 144), None);
        let med = m.iter().find(|x| x.codec == Codec::MedPack).unwrap();
        assert!(med.lossless_verified);
        assert!(med.ratio() > 3.0, "ratio {}", med.ratio());
    }

    #[test]
    fn squeeze_drops_constant_alpha() {
        let d = sample_data(Format::Rgba16f, 5, 64, 32);
        let img = view(&d, Format::Rgba16f, 64, 32);
        let enc = squeeze_encode(&img);
        assert_eq!(squeeze_decode(&enc).as_deref(), Some(&d[..]));
        // 3 of 4 channels kept, plus header and the constant.
        assert_eq!(enc.len(), HEADER + 1 + 4 + 64 * 32 * 3 * 2);
    }

    #[test]
    fn xor_pack_of_identical_frames_is_tiny() {
        let d = sample_data(Format::Rgba8, 9, 64, 64);
        let img = view(&d, Format::Rgba8, 64, 64);
        let enc = xor_pack_encode(&img, &d);
        assert_eq!(xor_pack_decode(&enc, &d).as_deref(), Some(&d[..]));
        // 64 tiles x 4 channels x 6-bit headers, no payload.
        assert_eq!(enc.len(), HEADER + 64 * 4 * 6 / 8);
    }

    #[test]
    fn codec_costs() {
        let s = CodecSpeeds::default();
        let (e, d) = s.cost_ms(Codec::MedPack, 120_000_000);
        assert!((e - 1.0).abs() < 1e-9 && (d - 1.0).abs() < 1e-9);
        assert_eq!(s.cost_ms(Codec::Raw, 1 << 30), (0.0, 0.0));
    }
}
