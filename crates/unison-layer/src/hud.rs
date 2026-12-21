//! A small live readout drawn into the game's image (split lab): which GPU
//! renders how much, frame rate, waits. Text in a built-in 5x7 pixel font,
//! rendered on the CPU into an RGBA block that is copied into the swapchain
//! image after the stitch.

/// Readout size in pixels.
pub const W: usize = 360;
pub const H: usize = 132;
const SCALE: usize = 2;

/// 5x7 glyphs: 7 rows of 5 bits (bit 4 = left column).
fn glyph(c: char) -> [u8; 7] {
    match c.to_ascii_uppercase() {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x11, 0x0A, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '/' => [0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x00],
        _ => [0; 7],
    }
}

/// Render text lines into an RGBA (or BGRA when `bgr`) block of W x H:
/// dark translucent-looking panel, white text, and a load bar on line 2
/// (share of the frame the second GPU renders, 0..1).
pub fn render(lines: &[String], share: f32, bgr: bool) -> Vec<u8> {
    let mut px = vec![0u8; W * H * 4];
    let put = |px: &mut Vec<u8>, x: usize, y: usize, rgb: [u8; 3]| {
        if x < W && y < H {
            let i = (y * W + x) * 4;
            let (r, g, b) = (rgb[0], rgb[1], rgb[2]);
            if bgr {
                px[i..i + 4].copy_from_slice(&[b, g, r, 255]);
            } else {
                px[i..i + 4].copy_from_slice(&[r, g, b, 255]);
            }
        }
    };
    for y in 0..H {
        for x in 0..W {
            put(&mut px, x, y, [18, 20, 28]);
        }
    }
    let line_h = 8 * SCALE + 4;
    for (li, line) in lines.iter().enumerate() {
        let y0 = 6 + li * line_h;
        for (ci, c) in line.chars().enumerate() {
            let x0 = 8 + ci * 6 * SCALE;
            let g = glyph(c);
            for (ry, bits) in g.iter().enumerate() {
                for rx in 0..5 {
                    if bits & (0x10 >> rx) != 0 {
                        for dy in 0..SCALE {
                            for dx in 0..SCALE {
                                put(
                                    &mut px,
                                    x0 + rx * SCALE + dx,
                                    y0 + ry * SCALE + dy,
                                    [235, 238, 245],
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    // Load bar: 5080 part (green) and second GPU part (cyan), at the bottom.
    let (bx, by, bw, bh) = (8usize, H - 18, W - 16, 10usize);
    let split = bx + ((1.0 - share.clamp(0.0, 1.0)) * bw as f32) as usize;
    for y in by..by + bh {
        for x in bx..bx + bw {
            put(
                &mut px,
                x,
                y,
                if x < split {
                    [118, 185, 0]
                } else {
                    [0, 200, 230]
                },
            );
        }
    }
    px
}

/// Blend a pixel block toward cyan (marks the second GPU's pixels).
pub fn tint(bytes: &mut [u8], bgr: bool) {
    // Cyan (0, 200, 230) at 30 %.
    let (ci_g, ci_b) = (1usize, if bgr { 0usize } else { 2usize });
    let ci_r = if bgr { 2 } else { 0 };
    for p in bytes.chunks_exact_mut(4) {
        p[ci_r] = (p[ci_r] as u16 * 7 / 10) as u8;
        p[ci_g] = ((p[ci_g] as u16 * 7 + 200 * 3) / 10) as u8;
        p[ci_b] = ((p[ci_b] as u16 * 7 + 230 * 3) / 10) as u8;
    }
}

/// Copy pixels to `dst` blended toward cyan, reading only `src` (dst may be
/// write-combined memory, which is very slow to read).
pub unsafe fn tint_copy(src: &[u8], dst: *mut u8, bgr: bool) {
    let (ci_r, ci_b) = if bgr { (2usize, 0usize) } else { (0, 2) };
    let mut row = [0u8; 4096];
    for (ci, chunk) in src.chunks(4096).enumerate() {
        let out = &mut row[..chunk.len()];
        for (o, p) in out.chunks_exact_mut(4).zip(chunk.chunks_exact(4)) {
            o[ci_r] = (p[ci_r] as u16 * 7 / 10) as u8;
            o[1] = ((p[1] as u16 * 7 + 200 * 3) / 10) as u8;
            o[ci_b] = ((p[ci_b] as u16 * 7 + 230 * 3) / 10) as u8;
            o[3] = p[3];
        }
        std::ptr::copy_nonoverlapping(out.as_ptr(), dst.add(ci * 4096), chunk.len());
    }
}
