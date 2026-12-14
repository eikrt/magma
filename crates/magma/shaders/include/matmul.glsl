// Shared body of the matmul kernels: Y[tok, row] (+)= dot(W[row, :], X[tok, :]).
//
// Compiled in two shapes, chosen with -DROWS and -DTOKS:
//   * several rows per workgroup (ROWS > 1, TOKS = 1) for single-token decoding, so the
//     activations are loaded once for a group of rows;
//   * several tokens per workgroup (TOKS > 1) for prompt batches, so each weight block is
//     decoded once for a group of tokens.
//
// The including file defines
//   BLOCK_WORDS  - 32-bit words per weight block
//   BLOCK_ELEMS  - elements per weight block (a multiple of 4)
//   UNITS        - independent pieces of work per block
//   void unit_dot(inout float acc[NACC], const uint wb[ROWS], const uint xb[TOKS], uint u)
//       adds, for every (r, t), the contribution of unit `u` of the weight block starting at
//       word wb[r], multiplied with the block of activations starting at vec4 index xb[t],
//       to acc[r * TOKS + t]. The units of a block together cover all its elements.
//
// The invocations of a workgroup split the units of a row between them; partial sums are
// combined through shared memory.

#ifndef ROWS
#define ROWS 1
#endif
#ifndef TOKS
#define TOKS 1
#endif
#define NACC (ROWS * TOKS)

layout(constant_id = 0) const uint LOCAL = 16;
layout(local_size_x_id = 0) in;

layout(set = 0, binding = 0) readonly buffer Weights { uint w[]; };
// Activations are read four at a time; offsets and strides are multiples of four elements.
layout(set = 0, binding = 1) readonly buffer Input { vec4 x[]; };
layout(set = 0, binding = 2) buffer Output { float y[]; };

layout(push_constant) uniform Params {
    uint n_blocks;   // blocks per weight row
    uint n_out;      // rows
    uint n_tok;
    uint groups_x;   // row groups covered by the x dimension of the dispatch (z covers the rest)
    uint x_off;      // first input element
    uint x_stride;   // elements between consecutive tokens in X
    uint y_off;
    uint y_stride;
    uint accumulate; // 1: add to Y instead of overwriting
} pc;

shared float partial[LOCAL * NACC];

void unit_dot(inout float acc[NACC], const uint wb[ROWS], const uint xb[TOKS], uint u);

void main() {
    const uint row0 = (gl_WorkGroupID.x + gl_WorkGroupID.z * pc.groups_x) * ROWS;
    const uint tok0 = gl_WorkGroupID.y * TOKS;
    const uint i = gl_LocalInvocationID.x;
    const uint row_words = pc.n_blocks * BLOCK_WORDS;

    // Rows and tokens past the end are clamped so that every read stays in bounds; their
    // results are discarded below.
    uint w_row[ROWS];
    for (uint r = 0u; r < ROWS; r++) {
        w_row[r] = min(row0 + r, pc.n_out - 1u) * row_words;
    }
    uint x_tok[TOKS];
    for (uint t = 0u; t < TOKS; t++) {
        x_tok[t] = (pc.x_off + min(tok0 + t, pc.n_tok - 1u) * pc.x_stride) / 4u;
    }

    float acc[NACC];
    for (uint j = 0u; j < NACC; j++) {
        acc[j] = 0.0;
    }
    for (uint n = i; n < pc.n_blocks * UNITS; n += LOCAL) {
        const uint b = n / UNITS;
        uint wb[ROWS];
        for (uint r = 0u; r < ROWS; r++) {
            wb[r] = w_row[r] + b * BLOCK_WORDS;
        }
        uint xb[TOKS];
        for (uint t = 0u; t < TOKS; t++) {
            xb[t] = x_tok[t] + b * (BLOCK_ELEMS / 4u);
        }
        unit_dot(acc, wb, xb, n % UNITS);
    }
    for (uint j = 0u; j < NACC; j++) {
        partial[i * NACC + j] = acc[j];
    }
    barrier();

    // Invocation j reduces output j of the group (LOCAL >= NACC).
    if (i < NACC) {
        const uint row = row0 + i / TOKS;
        const uint tok = tok0 + i % TOKS;
        if (row < pc.n_out && tok < pc.n_tok) {
            float sum = 0.0;
            for (uint k = 0u; k < LOCAL; k++) {
                sum += partial[k * NACC + i];
            }
            const uint at = pc.y_off + tok * pc.y_stride + row;
            y[at] = pc.accumulate != 0u ? y[at] + sum : sum;
        }
    }
}
