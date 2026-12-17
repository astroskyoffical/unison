// Shared by the motion-compensated history codec shaders.
//
// Stream layout in 32-bit words: [0] data words used, [1 .. 1 + groups]
// each group's word offset in the data area, then the data. A group is 64
// consecutive tile-channel ids (id = tile * 4 + channel); groups start on
// word boundaries. Per tile-channel: width (4 bits), exception count
// (6 bits), one value of `width` bits per pixel (exceptions hold 0), then
// exceptions as (position 6 bits, value 8 bits). Values are zigzagged
// residuals: history[x][y] - base[x + dx][y + dy] (mod 256), where `base` is
// the last history both GPUs hold and (dx, dy) the camera motion since then.
//
// Bindings: 0 history, 1 base, 2 meta (2 words per tile-channel: packed
// width / exceptions / bits, then absolute bit position), 3 stream in GPU
// memory, 4 stream in shared system RAM.
layout(push_constant) uniform P { uint frame; uint width; uint height; uint dx; uint dy; uint groups; uint scene; } p;

uint tiles_x() { return (p.width + 7u) / 8u; }
uint tile_channels() { return tiles_x() * ((p.height + 7u) / 8u) * 4u; }
uint data_start() { return 1u + p.groups; }

uint base_at(uint x, uint y, uint c) {
    uint sx = x + p.dx, sy = y + p.dy;
    if (sx >= p.width || sy >= p.height) { sx = x; sy = y; }
    return (baseh[sy * p.width + sx] >> (8u * c)) & 255u;
}

uint resid(uint v, uint x, uint y, uint c) {
    uint d = (v - base_at(x, y, c)) & 255u;
    return d < 128u ? d * 2u : (256u - d) * 2u - 1u;
}

uint unresid(uint z, uint x, uint y, uint c) {
    uint d = (z & 1u) == 0u ? (z >> 1) : (256u - ((z + 1u) >> 1));
    return (base_at(x, y, c) + d) & 255u;
}

void tile_of(uint id, out uint c, out uint x0, out uint y0, out uint tw, out uint th) {
    c = id & 3u;
    uint tile = id >> 2u;
    x0 = (tile % tiles_x()) * 8u;
    y0 = (tile / tiles_x()) * 8u;
    tw = min(8u, p.width - x0);
    th = min(8u, p.height - y0);
}
