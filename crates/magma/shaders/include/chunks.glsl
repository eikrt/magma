// `unit_dot` (see matmul.glsl) for weight blocks that are decoded 32 elements, a chunk, at a
// time. The including file defines, besides what matmul.glsl asks for with one unit for each
// chunk,
//   void load(uint b, uint c, out vec4 v[8])
//       the elements of chunk `c` of the block at word `b`.

void load(uint b, uint c, out vec4 v[8]);

void unit_dot(inout float acc[NACC], const uint wb[ROWS], const uint xb[TOKS], uint u) {
    for (uint r = 0u; r < ROWS; r++) {
        vec4 v[8];
        load(wb[r], u, v);
        for (uint t = 0u; t < TOKS; t++) {
            float s = 0.0;
            for (uint k = 0u; k < 8u; k++) {
                s += dot(v[k], x[xb[t] + u * 8u + k]);
            }
            acc[r * TOKS + t] += s;
        }
    }
}
