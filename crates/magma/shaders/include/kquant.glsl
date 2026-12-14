// Helpers shared by the K-quant kernels.

// Byte `k` (0..12) of the packed 6-bit scales stored in the three words at `sb`.
#define SCALE_BYTE(sb, k) ((w[(sb) + ((k) >> 2)] >> (((k) & 3u) * 8u)) & 0xFFu)

// 6-bit scale (x) and min (y) of sub-block `j` (0..8), as in ggml's get_scale_min_k4.
vec2 scale_min_k4(uint sb, uint j) {
    if (j < 4u) {
        return vec2(SCALE_BYTE(sb, j) & 63u, SCALE_BYTE(sb, j + 4u) & 63u);
    }
    const uint hi = SCALE_BYTE(sb, j + 4u);
    return vec2((hi & 0xFu) | ((SCALE_BYTE(sb, j - 4u) >> 6) << 4),
                (hi >> 4) | ((SCALE_BYTE(sb, j) >> 6) << 4));
}

// The four bit fields of `width` bits found at `offset` within each byte of `q`.
#define BYTES_FIELD(q, offset, width) \
    uvec4(bitfieldExtract(q, offset, width), bitfieldExtract(q, 8 + offset, width), \
          bitfieldExtract(q, 16 + offset, width), bitfieldExtract(q, 24 + offset, width))
