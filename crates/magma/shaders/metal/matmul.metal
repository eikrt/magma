// Y[tok, row] (+)= dot(W[row, :], X[tok, :]) for every weight layout of `quant/gpu.rs`.
//
// A layout says how to decode 32 consecutive elements of a row, a chunk:
//   WORDS   - 32-bit words per weight block
//   CHUNKS  - chunks per weight block
//   load()  - the elements of chunk `c` of the block at `w`

struct MatmulParams {
    uint n_blocks;   // blocks per weight row
    uint n_out;      // rows
    uint n_tok;
    uint groups_x;   // row groups covered by the x dimension of the dispatch (z covers the rest)
    uint x_off;      // first input element
    uint x_stride;   // elements between consecutive tokens in X
    uint y_off;
    uint y_stride;
    uint accumulate; // 1: add to Y instead of overwriting
};

typedef thread float4 (&Chunk)[8];

struct F32 {
    static constexpr constant uint WORDS = 32;
    static constexpr constant uint CHUNKS = 1;
    static void load(device const uint *w, uint c, Chunk v) {
        for (uint k = 0; k < 8; k++) {
            v[k] = float4(((device const packed_float4 *)w)[k]);
        }
    }
};

struct F16 {
    static constexpr constant uint WORDS = 16;
    static constexpr constant uint CHUNKS = 1;
    static void load(device const uint *w, uint c, Chunk v) {
        for (uint k = 0; k < 8; k++) {
            v[k] = float4(((device const packed_half4 *)w)[k]);
        }
    }
};

// The upper half of an f32.
struct BF16 {
    static constexpr constant uint WORDS = 16;
    static constexpr constant uint CHUNKS = 1;
    static void load(device const uint *w, uint c, Chunk v) {
        for (uint k = 0; k < 8; k++) {
            v[k] = as_type<float4>(uint4(((device const packed_ushort4 *)w)[k]) << 16);
        }
    }
};

// [0] d (f32)  [1..5) 16 bytes of 4-bit codes: byte j holds element j in its low nibble and
// element j + 16 in its high nibble.
struct Q4_0 {
    static constexpr constant uint WORDS = 5;
    static constexpr constant uint CHUNKS = 1;
    static void load(device const uint *w, uint c, Chunk v) {
        const float d = as_type<float>(w[0]);
        for (uint k = 0; k < 4; k++) {
            const uchar4 q = as_type<uchar4>(w[1 + k]);
            v[k] = d * (float4(q & 0xF) - 8.0f);
            v[4 + k] = d * (float4(q >> 4) - 8.0f);
        }
    }
};

// [0] d (f32)  [1] fifth bits of the 32 elements  [2..6) codes as in Q4_0
struct Q5_0 {
    static constexpr constant uint WORDS = 6;
    static constexpr constant uint CHUNKS = 1;
    static void load(device const uint *w, uint c, Chunk v) {
        const float d = as_type<float>(w[0]);
        const uint h = w[1];
        for (uint k = 0; k < 4; k++) {
            const uchar4 q = as_type<uchar4>(w[2 + k]);
            const uint4 bit = uint4(0, 1, 2, 3) + 4 * k;
            v[k] = d * (float4(uint4(q & 0xF) | (((uint4(h) >> bit) & 1) << 4)) - 16.0f);
            v[4 + k] = d * (float4(uint4(q >> 4) | (((uint4(h) >> (bit + 16)) & 1) << 4)) - 16.0f);
        }
    }
};

// [0] d (f32)  [1..9) 32 signed bytes
struct Q8_0 {
    static constexpr constant uint WORDS = 9;
    static constexpr constant uint CHUNKS = 1;
    static void load(device const uint *w, uint c, Chunk v) {
        const float d = as_type<float>(w[0]);
        for (uint k = 0; k < 8; k++) {
            v[k] = d * float4(as_type<char4>(w[1 + k]));
        }
    }
};

// [0] d (f32)  [1..5) 16 signed sub-block scales  [5..29) 256 three-bit codes, element l of a
// chunk at bit 3l of its three words. The value is d * scale * (code - 4).
struct Q3K {
    static constexpr constant uint WORDS = 29;
    static constexpr constant uint CHUNKS = 8;
    static void load(device const uint *w, uint c, Chunk v) {
        const device char *scales = (device const char *)(w + 1);
        const float d = as_type<float>(w[0]);
        const float s0 = d * float(scales[2 * c]);
        const float s1 = d * float(scales[2 * c + 1]);
        const uint3 q = uint3(w[5 + 3 * c], w[6 + 3 * c], w[7 + 3 * c]);
        const uint codes[8] = {
            q.x, q.x >> 12, (q.x >> 24) | (q.y << 8), q.y >> 4,
            q.y >> 16, (q.y >> 28) | (q.z << 4), q.z >> 8, q.z >> 20,
        };
        for (uint k = 0; k < 8; k++) {
            v[k] = (k < 4 ? s0 : s1) * (float4((uint4(codes[k]) >> uint4(0, 3, 6, 9)) & 7) - 4.0f);
        }
    }
};

// 6-bit scale (x) and min (y) of chunk `j` (0..8) from the 12 packed bytes at `s`, as in
// ggml's get_scale_min_k4.
inline float2 scale_min_k4(device const uchar *s, uint j) {
    if (j < 4) {
        return float2(s[j] & 63, s[j + 4] & 63);
    }
    const uchar hi = s[j + 4];
    return float2((hi & 0xF) | ((s[j - 4] >> 6) << 4), (hi >> 4) | ((s[j] >> 6) << 4));
}

// [0] d (f32)  [1] dmin (f32)  [2..5) 12 scale bytes  [5..37) 128 bytes of 4-bit codes: 32
// bytes for two chunks, the first in the low nibbles. The value is d * scale * q - dmin * min.
struct Q4K {
    static constexpr constant uint WORDS = 37;
    static constexpr constant uint CHUNKS = 8;
    static void load(device const uint *w, uint c, Chunk v) {
        const float2 s = scale_min_k4((device const uchar *)(w + 2), c) * float2(as_type<float>(w[0]), as_type<float>(w[1]));
        const uchar shift = (c & 1) * 4;
        device const uint *codes = w + 5 + (c >> 1) * 8;
        for (uint k = 0; k < 8; k++) {
            v[k] = s.x * float4((as_type<uchar4>(codes[k]) >> shift) & 0xF) - s.y;
        }
    }
};

// As Q4_K with 32 bytes of high bits before the codes: bit c of byte l is the fifth bit of
// element l of chunk c.
struct Q5K {
    static constexpr constant uint WORDS = 45;
    static constexpr constant uint CHUNKS = 8;
    static void load(device const uint *w, uint c, Chunk v) {
        const float2 s = scale_min_k4((device const uchar *)(w + 2), c) * float2(as_type<float>(w[0]), as_type<float>(w[1]));
        const uchar shift = (c & 1) * 4;
        device const uint *codes = w + 13 + (c >> 1) * 8;
        for (uint k = 0; k < 8; k++) {
            const uchar4 low = (as_type<uchar4>(codes[k]) >> shift) & 0xF;
            const uchar4 high = (as_type<uchar4>(w[5 + k]) >> uchar(c)) & 1;
            v[k] = s.x * float4(low | (high << 4)) - s.y;
        }
    }
};

// [0] d (f32)  [1..5) 16 signed scale bytes  [5..21) 64 bytes of high 2-bit codes
// [21..53) 128 bytes of low 4-bit codes. A block is two halves of four chunks, which share
// their code bytes: the low codes of chunks 0 and 2 are the low and high nibbles of the
// half's first 32 bytes, those of 1 and 3 the nibbles of the other 32, and the high codes of
// chunk q are bits 2q and 2q + 1 of its 32 bytes. One scale per 16 elements.
struct Q6K {
    static constexpr constant uint WORDS = 53;
    static constexpr constant uint CHUNKS = 8;
    static void load(device const uint *w, uint c, Chunk v) {
        const float d = as_type<float>(w[0]);
        device const char *scales = (device const char *)(w + 1);
        const float s0 = d * float(scales[2 * c]);
        const float s1 = d * float(scales[2 * c + 1]);
        const uint hf = c >> 2;
        const uint q = c & 3;
        device const uint *low = w + 21 + hf * 16 + (q & 1) * 8;
        device const uint *high = w + 5 + hf * 8;
        const uchar shift = (q >> 1) * 4;
        for (uint k = 0; k < 8; k++) {
            const uchar4 lo = (as_type<uchar4>(low[k]) >> shift) & 0xF;
            const uchar4 hi = (as_type<uchar4>(high[k]) >> uchar(2 * q)) & 3;
            v[k] = (k < 4 ? s0 : s1) * (float4(lo | (hi << 4)) - 32.0f);
        }
    }
};

// The tables IQ2_GRID_*, IQ3_GRID_256 and IQ4_VALUES are those of `quant`, the grids with the
// magnitudes of four elements to a word.

// Four elements from a word of a grid, with bits `at`.. of `bits` set for negative ones.
inline float4 from_grid(uint word, uint bits, uint at, float s) {
    const uint4 sign = (uint4(bits) << (uint4(31, 30, 29, 28) - at)) & 0x80000000;
    return as_type<float4>(as_type<uint4>(float4(as_type<uchar4>(word)) * s) ^ sign);
}

// Seven signs and the eighth that makes the number of negative ones even.
inline uint even_signs(uint bits) {
    bits &= 127;
    return bits | ((popcount(bits) & 1) << 7);
}

// Eight elements from entry `i` of an IQ2 grid.
inline void iq2_eight(constant uint *grid, uint i, uint signs, float s, thread float4 *v) {
    v[0] = from_grid(grid[2 * i], signs, 0, s);
    v[1] = from_grid(grid[2 * i + 1], signs, 4, s);
}

// [0] d (f32)  then for each chunk two words: four bytes of grid indices; four times seven
// signs and a 4-bit scale on top
struct IQ2_XXS {
    static constexpr constant uint WORDS = 17;
    static constexpr constant uint CHUNKS = 8;
    static void load(device const uint *w, uint c, Chunk v) {
        const uint index = w[1 + 2 * c];
        const uint rest = w[2 + 2 * c];
        const float s = as_type<float>(w[0]) * (0.5f + float(rest >> 28)) * 0.25f;
        for (uint l = 0; l < 4; l++) {
            iq2_eight(IQ2_GRID_256, (index >> (8 * l)) & 255, even_signs(rest >> (7 * l)), s, v + 2 * l);
        }
    }
};

// [0] d (f32)  [1..17) 16 bits per 8 elements: a 9-bit grid index and seven signs
// [17..19) a 4-bit scale per 16 elements
struct IQ2_XS {
    static constexpr constant uint WORDS = 19;
    static constexpr constant uint CHUNKS = 8;
    static void load(device const uint *w, uint c, Chunk v) {
        const uint scales = ((device const uchar *)(w + 17))[c];
        const float d = as_type<float>(w[0]) * 0.25f;
        for (uint l = 0; l < 4; l++) {
            const uint code = ((device const ushort *)(w + 1))[4 * c + l];
            const float s = d * (0.5f + float((scales >> (4 * (l / 2))) & 15));
            iq2_eight(IQ2_GRID_512, code & 511, even_signs(code >> 9), s, v + 2 * l);
        }
    }
};

// [0] d (f32)  [1..9) 8 low bits of the grid index per 8 elements  [9..17) their 8 signs
// [17..19) the 2 high bits of the indices  [19..21) a 4-bit scale per 16 elements
struct IQ2_S {
    static constexpr constant uint WORDS = 21;
    static constexpr constant uint CHUNKS = 8;
    static void load(device const uint *w, uint c, Chunk v) {
        const uint low = w[1 + c];
        const uint signs = w[9 + c];
        const uint high = ((device const uchar *)(w + 17))[c];
        const uint scales = ((device const uchar *)(w + 19))[c];
        const float d = as_type<float>(w[0]) * 0.25f;
        for (uint l = 0; l < 4; l++) {
            const uint index = ((low >> (8 * l)) & 255) | (((high >> (2 * l)) & 3) << 8);
            const float s = d * (0.5f + float((scales >> (4 * (l / 2))) & 15));
            iq2_eight(IQ2_GRID_1024, index, signs >> (8 * l), s, v + 2 * l);
        }
    }
};

// [0] d (f32)  [1..17) a byte of grid index per 4 elements  [17..25) per chunk four times
// seven signs and a 4-bit scale on top
struct IQ3_XXS {
    static constexpr constant uint WORDS = 25;
    static constexpr constant uint CHUNKS = 8;
    static void load(device const uint *w, uint c, Chunk v) {
        const uint rest = w[17 + c];
        const float s = as_type<float>(w[0]) * (0.5f + float(rest >> 28)) * 0.5f;
        for (uint k = 0; k < 8; k++) {
            const uint i = (w[1 + 2 * c + k / 4] >> (8 * (k % 4))) & 255;
            v[k] = from_grid(IQ3_GRID_256[i], even_signs(rest >> (7 * (k / 2))), 4 * (k % 2), s);
        }
    }
};

inline float4 iq4_values(uchar4 q) {
    return float4(IQ4_VALUES[q.x], IQ4_VALUES[q.y], IQ4_VALUES[q.z], IQ4_VALUES[q.w]);
}

// As Q4_0, with codes that name a value of a table.
struct IQ4_NL {
    static constexpr constant uint WORDS = 5;
    static constexpr constant uint CHUNKS = 1;
    static void load(device const uint *w, uint c, Chunk v) {
        const float d = as_type<float>(w[0]);
        for (uint k = 0; k < 4; k++) {
            const uchar4 q = as_type<uchar4>(w[1 + k]);
            v[k] = d * iq4_values(q & 0xF);
            v[4 + k] = d * iq4_values(q >> 4);
        }
    }
};

// [0] d (f32)  [1..3) a signed scale per chunk  [3..35) the codes of each chunk as in IQ4_NL
struct IQ4_XS {
    static constexpr constant uint WORDS = 35;
    static constexpr constant uint CHUNKS = 8;
    static void load(device const uint *w, uint c, Chunk v) {
        const float d = as_type<float>(w[0]) * float(((device const char *)(w + 1))[c]);
        for (uint k = 0; k < 4; k++) {
            const uchar4 q = as_type<uchar4>(w[3 + 4 * c + k]);
            v[k] = d * iq4_values(q & 0xF);
            v[4 + k] = d * iq4_values(q >> 4);
        }
    }
};

// For a token or two: a simdgroup handles ROWS rows, loading the activations once for all of
// them, and its threads split the chunks of the rows between them. A threadgroup has SETS
// simdgroups.
template <typename W, uint ROWS>
void multiply_rows(
    device const uint *w,
    device const float4 *x,
    device float *y,
    uint row0,
    uint n_out,
    uint n_blocks,
    bool accumulate,
    uint lane
) {
    const uint row_words = n_blocks * W::WORDS;
    const uint n_chunks = n_blocks * W::CHUNKS;

    // Rows past the end are clamped so that every read stays in bounds; their results are
    // discarded below.
    device const uint *rows[ROWS];
    float acc[ROWS];
    for (uint r = 0; r < ROWS; r++) {
        rows[r] = w + min(row0 + r, n_out - 1) * row_words;
        acc[r] = 0.0f;
    }
    for (uint n = lane; n < n_chunks; n += 32) {
        float4 a[8];
        for (uint k = 0; k < 8; k++) {
            a[k] = x[n * 8 + k];
        }
        for (uint r = 0; r < ROWS; r++) {
            float4 v[8];
            W::load(rows[r] + (n / W::CHUNKS) * W::WORDS, n % W::CHUNKS, v);
            float s = 0.0f;
            for (uint k = 0; k < 8; k++) {
                s += dot(v[k], a[k]);
            }
            acc[r] += s;
        }
    }
    for (uint r = 0; r < ROWS; r++) {
        const float sum = simd_sum(acc[r]);
        if (lane == 0 && row0 + r < n_out) {
            const uint at = row0 + r;
            y[at] = accumulate ? y[at] + sum : sum;
        }
    }
}

template <typename W, uint ROWS, uint SETS>
kernel void matmul_decode(
    device const uint *w [[buffer(0)]],
    device const float4 *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MatmulParams &pc [[buffer(3)]],
    EACH_THREAD
) {
    const uint row0 = ((group.x + group.z * pc.groups_x) * SETS + sg) * ROWS;
    if (row0 < pc.n_out) {
        device const float4 *x_tok = x + (pc.x_off + group.y * pc.x_stride) / 4;
        multiply_rows<W, ROWS>(w, x_tok, y + pc.y_off + group.y * pc.y_stride, row0, pc.n_out, pc.n_blocks, pc.accumulate != 0, lane);
    }
}

struct ExpertParams {
    MatmulParams m;  // of one expert; `n_tok` counts pairs of a token and one of its experts
    uint n_expert;
    uint x_pairs;    // consecutive pairs that share a row of X
};

// Y[pair, row] = dot(W[IDS[pair]][row, :], X[pair / x_pairs, :]): a matrix of its own for
// every pair, from a stack of them.
template <typename W, uint ROWS, uint SETS>
kernel void matmul_experts(
    device const uint *w [[buffer(0)]],
    device const float4 *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    device const uint *ids [[buffer(3)]],
    constant ExpertParams &pc [[buffer(4)]],
    EACH_THREAD
) {
    const uint row0 = (group.x * SETS + sg) * ROWS;
    if (row0 < pc.m.n_out) {
        const uint pair = group.y;
        device const uint *own = w + min(ids[pair], pc.n_expert - 1) * pc.m.n_out * pc.m.n_blocks * W::WORDS;
        device const float4 *x_tok = x + (pc.m.x_off + pair / pc.x_pairs * pc.m.x_stride) / 4;
        multiply_rows<W, ROWS>(own, x_tok, y + pc.m.y_off + pair * pc.m.y_stride, row0, pc.m.n_out, pc.m.n_blocks, false, lane);
    }
}

constant uint SHARE_TOKS = 8;

// matmul_experts for batches: ORDER lists the pairs by expert (see `share_experts`), and every
// run of pairs with the same one is a tile as in `matmul_tile`, of eight tokens or fewer.
template <typename W, uint ROWS, uint GROUPS>
kernel void matmul_shared(
    device const uint *w [[buffer(0)]],
    device const float4 *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    device const uint *ids [[buffer(3)]],
    device const uint2 *order [[buffer(4)]],
    constant ExpertParams &pc [[buffer(5)]],
    EACH_THREAD
) {
    constexpr uint N = GROUPS * 32;
    constexpr uint BR = ROWS / 8 / GROUPS;
    static_assert(N >= 64 && ROWS <= N && BR * 8 * GROUPS == ROWS && BR <= 8 && SHARE_TOKS == 8, "shared tile shape");
    threadgroup float wt[ROWS * 32]; // [row][element], at the end [row][token]
    threadgroup float xt[32 * 8];    // [element][token]

    device const uint2 *run = order + group.y;
    const uint n_toks = run[0].y;
    if (n_toks == 0) {
        return;
    }
    const uint row0 = group.x * ROWS;
    const uint n_chunks = pc.m.n_blocks * W::CHUNKS;
    const uint expert = min(ids[run[0].x], pc.n_expert - 1);
    device const uint *row = w + (expert * pc.m.n_out + min(row0 + i, pc.m.n_out - 1)) * pc.m.n_blocks * W::WORDS;
    simdgroup_float8x8 acc[BR];
    for (uint r = 0; r < BR; r++) {
        acc[r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    device const float4 *own = x + (pc.m.x_off + run[min(i / 8 % 8, n_toks - 1)].x / pc.x_pairs * pc.m.x_stride) / 4;
    for (uint n = 0; n < n_chunks; n++) {
        if (i < ROWS) {
            float4 v[8];
            W::load(row + (n / W::CHUNKS) * W::WORDS, n % W::CHUNKS, v);
            for (uint k = 0; k < 8; k++) {
                *(threadgroup float4 *)(wt + i * 32 + k * 4) = v[k];
            }
        }
        if (i < 64) {
            const float4 a = own[n * 8 + i % 8];
            for (uint e = 0; e < 4; e++) {
                xt[(i % 8 * 4 + e) * 8 + i / 8] = a[e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 32; k += 8) {
            simdgroup_float8x8 mx;
            simdgroup_load(mx, xt + k * 8, 8);
            for (uint r = 0; r < BR; r++) {
                simdgroup_float8x8 mw;
                simdgroup_load(mw, wt + (sg * BR + r) * 8 * 32 + k, 32);
                simdgroup_multiply_accumulate(acc[r], mw, mx, acc[r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint r = 0; r < BR; r++) {
        simdgroup_store(acc[r], wt + (sg * BR + r) * 8 * 8, 8);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = i; j < ROWS * 8; j += N) {
        const uint r = row0 + j / 8;
        if (r < pc.m.n_out && j % 8 < n_toks) {
            y[pc.m.y_off + run[j % 8].x * pc.m.y_stride + r] = wt[j];
        }
    }
}

struct ShareParams {
    uint n_pairs;
};

// Sort pairs by their expert. ORDER[i] is the number of a pair and, where a run of up to
// SHARE_TOKS pairs with the same expert starts, its length, else zero.
THREADS(64) kernel void share_experts(
    device const uint *ids [[buffer(0)]],
    device uint2 *order [[buffer(1)]],
    constant ShareParams &pc [[buffer(2)]],
    uint p [[thread_position_in_grid]]
) {
    if (p >= pc.n_pairs) {
        return;
    }
    const uint id = ids[p];
    uint lower = 0;
    uint before = 0;
    uint same = 0;
    for (uint q = 0; q < pc.n_pairs; q++) {
        const uint other = ids[q];
        lower += uint(other < id);
        same += uint(other == id);
        before += uint(other == id && q < p);
    }
    order[lower + before] = uint2(p, before % SHARE_TOKS == 0 ? min(same - before, SHARE_TOKS) : 0);
}

// For batches: a threadgroup of GROUPS simdgroups handles ROWS rows and TOKS tokens. Chunk by
// chunk it decodes the weights of its rows and gathers the activations of its tokens, then
// multiplies them as matrices of 8x8, each simdgroup for its share of the rows.
template <typename W, uint ROWS, uint TOKS, uint GROUPS>
kernel void matmul_tile(
    device const uint *w [[buffer(0)]],
    device const float4 *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MatmulParams &pc [[buffer(3)]],
    EACH_THREAD
) {
    constexpr uint N = GROUPS * 32;
    constexpr uint BR = ROWS / 8 / GROUPS;
    constexpr uint BT = TOKS / 8;
    static_assert(ROWS <= N && TOKS <= 32 && BR * 8 * GROUPS == ROWS && BT * 8 == TOKS, "matmul tile shape");
    static_assert(BR * BT <= 8, "more blocks of results than fit a simdgroup's registers");
    threadgroup float wt[ROWS * 32]; // [row][element], at the end [row][token]
    threadgroup float xt[32 * TOKS]; // [element][token]

    const uint row0 = (group.x + group.z * pc.groups_x) * ROWS;
    const uint tok0 = group.y * TOKS;
    const uint n_chunks = pc.n_blocks * W::CHUNKS;
    // Rows and tokens past the end are clamped, as above.
    device const uint *row = w + min(row0 + i, pc.n_out - 1) * pc.n_blocks * W::WORDS;

    simdgroup_float8x8 acc[BR * BT];
    for (uint j = 0; j < BR * BT; j++) {
        acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (uint n = 0; n < n_chunks; n++) {
        if (i < ROWS) {
            float4 v[8];
            W::load(row + (n / W::CHUNKS) * W::WORDS, n % W::CHUNKS, v);
            for (uint k = 0; k < 8; k++) {
                *(threadgroup float4 *)(wt + i * 32 + k * 4) = v[k];
            }
        }
        for (uint j = i; j < TOKS * 8; j += N) {
            const uint t = j / 8;
            const uint k = j % 8;
            const float4 a = x[(pc.x_off + min(tok0 + t, pc.n_tok - 1) * pc.x_stride) / 4 + n * 8 + k];
            for (uint e = 0; e < 4; e++) {
                xt[(k * 4 + e) * TOKS + t] = a[e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 32; k += 8) {
            simdgroup_float8x8 mx[BT];
            for (uint t = 0; t < BT; t++) {
                simdgroup_load(mx[t], xt + k * TOKS + t * 8, TOKS);
            }
            for (uint r = 0; r < BR; r++) {
                simdgroup_float8x8 mw;
                simdgroup_load(mw, wt + (sg * BR + r) * 8 * 32 + k, 32);
                for (uint t = 0; t < BT; t++) {
                    simdgroup_multiply_accumulate(acc[r * BT + t], mw, mx[t], acc[r * BT + t]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint r = 0; r < BR; r++) {
        for (uint t = 0; t < BT; t++) {
            simdgroup_store(acc[r * BT + t], wt + (sg * BR + r) * 8 * TOKS + t * 8, TOKS);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = i; j < ROWS * TOKS; j += N) {
        const uint r = row0 + j / TOKS;
        const uint t = tok0 + j % TOKS;
        if (r < pc.n_out && t < pc.n_tok) {
            const uint at = pc.y_off + t * pc.y_stride + r;
            y[at] = pc.accumulate != 0 ? y[at] + wt[j] : wt[j];
        }
    }
}

// The shapes (DECODE_*, BATCH_*, PROMPT_*) are those of `Gpu::MATMUL`.
#define MATMUL(name, W) \
    template [[host_name("matmul_" name)]] kernel decltype(matmul_decode<W, DECODE_ROWS, DECODE_SETS>) \
        matmul_decode<W, DECODE_ROWS, DECODE_SETS>; \
    template [[host_name("matmul_" name "_batch")]] kernel decltype(matmul_tile<W, BATCH_ROWS, BATCH_TOKS, BATCH_GROUPS>) \
        matmul_tile<W, BATCH_ROWS, BATCH_TOKS, BATCH_GROUPS>; \
    template [[host_name("matmul_" name "_prompt")]] kernel decltype(matmul_tile<W, PROMPT_ROWS, PROMPT_TOKS, PROMPT_GROUPS>) \
        matmul_tile<W, PROMPT_ROWS, PROMPT_TOKS, PROMPT_GROUPS>; \
    template [[host_name("matmul_" name "_experts")]] kernel decltype(matmul_experts<W, DECODE_ROWS, DECODE_SETS>) \
        matmul_experts<W, DECODE_ROWS, DECODE_SETS>; \
    template [[host_name("matmul_" name "_shared")]] kernel decltype(matmul_shared<W, SHARED_ROWS, SHARED_GROUPS>) \
        matmul_shared<W, SHARED_ROWS, SHARED_GROUPS>;

MATMUL("f32", F32)
MATMUL("f16", F16)
MATMUL("q4_0", Q4_0)
MATMUL("q5_0", Q5_0)
MATMUL("q8_0", Q8_0)
MATMUL("q3k", Q3K)
MATMUL("q4k", Q4K)
MATMUL("q5k", Q5K)
MATMUL("q6k", Q6K)
MATMUL("bf16", BF16)
MATMUL("iq2_xxs", IQ2_XXS)
MATMUL("iq2_xs", IQ2_XS)
MATMUL("iq2_s", IQ2_S)
MATMUL("iq3_xxs", IQ3_XXS)
MATMUL("iq4_nl", IQ4_NL)
MATMUL("iq4_xs", IQ4_XS)
