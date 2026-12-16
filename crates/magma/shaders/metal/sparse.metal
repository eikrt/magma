// Sparse attention: scoring blocks of earlier positions, choosing the best, and hiding the
// others from the softmax.

struct PoolParams {
    uint dim;
    uint members;
    uint first; // row of the first member of block 0
};

THREADS(64) kernel void pool(
    device const float *keys [[buffer(0)]], // [position][dim]
    device float *y [[buffer(1)]],          // [block][dim]
    constant PoolParams &pc [[buffer(2)]],
    uint2 at [[thread_position_in_grid]]
) {
    if (at.x >= pc.dim) {
        return;
    }
    float sum = 0.0f;
    for (uint m = 0; m < pc.members; m++) {
        sum += keys[(pc.first + at.y * pc.members + m) * pc.dim + at.x];
    }
    y[at.y * pc.dim + at.x] = sum / float(pc.members);
}

struct BlockScoresParams {
    uint n_head;
    uint dim;      // a multiple of four
    uint s_stride; // blocks reserved per token in S
    uint n_blocks;
    uint t_off;    // row of Q and S of token 0
    uint b_off;    // row of KEYS of block 0
};

THREADS(64) kernel void block_scores(
    device const float4 *q [[buffer(0)]],    // [tok][n_head][dim]
    device const float4 *keys [[buffer(1)]], // [block][dim]
    device float *s [[buffer(2)]],
    constant BlockScoresParams &pc [[buffer(3)]],
    uint2 at [[thread_position_in_grid]]
) {
    if (at.x >= pc.n_blocks) {
        return;
    }
    const uint d4 = pc.dim / 4;
    const uint tok = pc.t_off + at.y;
    device const float4 *key = keys + (pc.b_off + at.x) * d4;
    float total = 0.0f;
    for (uint h = 0; h < pc.n_head; h++) {
        device const float4 *query = q + (tok * pc.n_head + h) * d4;
        float4 acc = 0.0f;
        for (uint e = 0; e < d4; e++) {
            acc += query[e] * key[e];
        }
        total += max(dot(acc, float4(1.0f)), 0.0f);
    }
    s[tok * pc.s_stride + at.x] = total;
}

struct BlockCutParams {
    uint s_stride;
    uint members;
    uint n_past;
    uint budget;
    uint t_off;
};

// Scores are not negative, so their bits are in the order of their values.
THREADS(64) kernel void block_cut(
    device const uint *s [[buffer(0)]],
    device uint2 *cut [[buffer(1)]], // per token: the lowest score seen, and up to which block
    constant BlockCutParams &pc [[buffer(2)]],
    EACH_THREAD
) {
    threadgroup uint parts[2];
    const uint n_threads = n_sg * 32;
    const uint tok = pc.t_off + group.x;
    const uint n = (pc.n_past + group.x + 1) / pc.members;
    device const uint *own = s + tok * pc.s_stride;
    if (n <= pc.budget) {
        if (i == 0) {
            cut[tok] = uint2(0, 0xFFFFFFFF);
        }
        return;
    }
    // The highest score that enough blocks reach, bit by bit.
    uint score = 0;
    for (uint bit = 1u << 30; bit != 0; bit >>= 1) {
        uint reach = 0;
        for (uint b = i; b < n; b += n_threads) {
            reach += uint(own[b] >= (score | bit));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group_sum(reach, parts, sg, n_sg) >= pc.budget) {
            score |= bit;
        }
    }
    uint above = 0;
    for (uint b = i; b < n; b += n_threads) {
        above += uint(own[b] > score);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Of those with just this score the first ones fill the budget.
    const uint rest = pc.budget - group_sum(above, parts, sg, n_sg);
    uint last = 0;
    for (uint bit = 1u << (31 - clz(n)); bit != 0; bit >>= 1) {
        uint before = 0;
        for (uint b = i; b < min(n, last | bit); b += n_threads) {
            before += uint(own[b] == score);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group_sum(before, parts, sg, n_sg) < rest) {
            last |= bit;
        }
    }
    if (i == 0) {
        cut[tok] = uint2(score, last);
    }
}

struct HideBlocksParams {
    uint n_head;
    uint a_stride; // positions reserved per (token, head) in SCORES
    uint s_stride;
    uint members;
    uint n_past;
    uint t_off;
};

THREADS(64) kernel void hide_blocks(
    device float *scores [[buffer(0)]], // of the attention: [tok][head][position]
    device const uint *s [[buffer(1)]],
    device const uint2 *cut [[buffer(2)]],
    constant HideBlocksParams &pc [[buffer(3)]],
    uint3 at [[thread_position_in_grid]]
) {
    const uint n_vis = pc.n_past + at.z + 1;
    const uint b = at.x / pc.members;
    // Tokens see all of the block that is not complete yet.
    if (at.x >= n_vis || b >= n_vis / pc.members) {
        return;
    }
    const uint tok = pc.t_off + at.z;
    const uint score = s[tok * pc.s_stride + b];
    if (score < cut[tok].x || (score == cut[tok].x && b > cut[tok].y)) {
        scores[(tok * pc.n_head + at.y) * pc.a_stride + at.x] = -1.0e30f;
    }
}
