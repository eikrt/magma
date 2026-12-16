// Sparse attention: scoring blocks of earlier positions, choosing the best, and hiding the
// others from the softmax.

struct PoolParams {
    uint dim;
    uint members;
    uint first; // row of the first member of block 0, or of position 0 with a list
    uint listed_at;
};

THREADS(64) kernel void pool(
    device const float *keys [[buffer(0)]], // [position][dim]
    device float *y [[buffer(1)]],          // [block][dim]
    device const uint *list [[buffer(2)]],
    constant PoolParams &pc [[buffer(3)]],
    uint2 at [[thread_position_in_grid]]
) {
    if (at.x >= pc.dim) {
        return;
    }
    float sum = 0.0f;
    for (uint m = 0; m < pc.members; m++) {
        const uint p = pc.listed_at > 0 ? list[pc.listed_at + at.y * (pc.members + 1) + m] : at.y * pc.members + m;
        sum += keys[(pc.first + p) * pc.dim + at.x];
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
    uint base_blocks;
    uint rows_at;
    uint members;
    uint n_past;
    uint own_at;
    uint parents_at;
};

THREADS(64) kernel void block_scores(
    device const float4 *q [[buffer(0)]],    // [tok][n_head][dim]
    device const float4 *keys [[buffer(1)]], // [block][dim]
    device int *s [[buffer(2)]], // the bits of floats, or -1 for blocks that a token does not see
    device const uint *branch [[buffer(3)]],
    constant BlockScoresParams &pc [[buffer(4)]],
    uint2 at [[thread_position_in_grid]]
) {
    if (at.x >= pc.n_blocks) {
        return;
    }
    const uint d4 = pc.dim / 4;
    const uint tok = pc.t_off + at.y;
    if (pc.rows_at > 0 && at.x >= pc.base_blocks) {
        device const uint *row = branch + pc.rows_at + at.x * (pc.members + 1);
        const bool seen = row[0] == branch[pc.own_at + at.y] || row[0] == branch[pc.parents_at + tok];
        if (!seen || row[pc.members] > pc.n_past + at.y) {
            s[tok * pc.s_stride + at.x] = -1;
            return;
        }
    }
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
    s[tok * pc.s_stride + at.x] = as_type<int>(total);
}

struct BlockCutParams {
    uint s_stride;
    uint members;
    uint n_past;
    uint budget;
    uint t_off;
    uint n_blocks; // with branches the blocks of all of them, else 0
};

// Scores are not negative, so their bits are in the order of their values. Blocks that a token
// does not see have -1 and are never counted.
THREADS(64) kernel void block_cut(
    device const int *s [[buffer(0)]],
    device uint2 *cut [[buffer(1)]], // per token: the lowest score seen, and up to which block
    constant BlockCutParams &pc [[buffer(2)]],
    EACH_THREAD
) {
    threadgroup uint parts[2];
    const uint n_threads = n_sg * 32;
    const uint tok = pc.t_off + group.x;
    const uint n = pc.n_blocks > 0 ? pc.n_blocks : (pc.n_past + group.x + 1) / pc.members;
    device const int *own = s + tok * pc.s_stride;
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
            reach += uint(own[b] >= int(score | bit));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group_sum(reach, parts, sg, n_sg) >= pc.budget) {
            score |= bit;
        }
    }
    uint above = 0;
    for (uint b = i; b < n; b += n_threads) {
        above += uint(own[b] > int(score));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Of those with just this score the first ones fill the budget.
    const uint rest = pc.budget - group_sum(above, parts, sg, n_sg);
    uint last = 0;
    for (uint bit = 1u << (31 - clz(n)); bit != 0; bit >>= 1) {
        uint before = 0;
        for (uint b = i; b < min(n, last | bit); b += n_threads) {
            before += uint(own[b] == int(score));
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
    uint n_blocks; // with branches the blocks of all of them, else 0
    uint base_blocks;
    uint rows_at;
};

THREADS(64) kernel void hide_blocks(
    device float *scores [[buffer(0)]], // of the attention: [tok][head][position]
    device const int *s [[buffer(1)]],
    device const uint2 *cut [[buffer(2)]],
    device const uint *branch [[buffer(3)]],
    constant HideBlocksParams &pc [[buffer(4)]],
    uint3 at [[thread_position_in_grid]]
) {
    const uint b = at.x / pc.members;
    // Tokens see all of the block that is not complete yet.
    if (b >= (pc.n_blocks > 0 ? pc.n_blocks : (pc.n_past + at.z + 1) / pc.members)) {
        return;
    }
    const uint tok = pc.t_off + at.z;
    const int score = s[tok * pc.s_stride + b];
    if (score < 0) {
        return;
    }
    uint p = at.x;
    if (pc.rows_at > 0 && b >= pc.base_blocks) {
        p = branch[pc.rows_at + b * (pc.members + 1) + 1 + p % pc.members];
    }
    if (score < int(cut[tok].x) || (score == int(cut[tok].x) && b > cut[tok].y)) {
        scores[(tok * pc.n_head + at.y) * pc.a_stride + p] = -1.0e30f;
    }
}
