// Helpers of the kernels for weights that name entries of a grid. The grid follows the weights
// in their buffer, with two entries to a word: as a constant, drivers may copy all of it for
// every invocation.

uint grid_entry(uint i) {
    uint at = pc.n_blocks * BLOCK_WORDS * pc.n_out;
#ifdef EXPERTS
    at *= pc.n_expert;
#endif
    return (w[at + (i >> 1)] >> ((i & 1u) * 16u)) & 0xFFFFu;
}

// Byte `k` of the words from `at`.
uint byte_at(uint at, uint k) {
    return (w[at + (k >> 2)] >> ((k & 3u) * 8u)) & 0xFFu;
}

// Four signs: bits `at`.. of `bits`, set for negative.
vec4 with_signs(vec4 v, uint bits, uint at) {
    return mix(v, -v, notEqual((uvec4(bits) >> (uvec4(0u, 1u, 2u, 3u) + at)) & 1u, uvec4(0u)));
}

// Seven signs and the eighth that makes the number of negative ones even.
uint even_signs(uint bits) {
    bits &= 127u;
    return bits | ((uint(bitCount(bits)) & 1u) << 7);
}

// Elements 4k..4k + 4 of an entry of an IQ2 grid: the codes 0, 1 and 2 stand for 8, 25, 43.
vec4 iq2_four(uint entry, uint signs, float s, uint k) {
    const uvec4 q = (uvec4(entry) >> (uvec4(0u, 2u, 4u, 6u) + 8u * k)) & 3u;
    return with_signs(s * vec4(8u + 17u * q + (q >> 1)), signs, 4u * k);
}
