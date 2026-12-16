// Softmax attention in three steps: scores, softmax, and the weighted sum of the values.
//
// Reading the cached keys and values is most of the work, so unlike the GLSL kernels, a
// threadgroup of the first and the last step handles TILE tokens (`Gpu::ATTN_TOKENS`) at
// once, as products of 8x8 matrices. Fewer tokens than that take a path of their own, one
// token after the other.

constant uint TILE = 8;

struct AttnScoresParams {
    uint n_head;
    uint n_head_kv;
    uint head_dim;   // a multiple of 16
    uint n_past;
    uint s_stride;   // positions reserved per (token, head) in S
    float scale;
    // Branches (parents_at > 0): BRANCH holds the branch of every cached position, and from
    // `parents_at` on the parent of every token. A token sees the positions below `base`,
    // and after them those of its own branch and of its parent.
    uint base;
    uint parents_at;
    uint t_off;      // row of Q and S of token 0
    uint kv_off;     // row of K of position 0
    uint n_tok;
};

// A threadgroup handles 64 positions, a simdgroup 32 of them. Scores of positions that a
// token does not see are left undefined.
THREADS(64) kernel void attn_scores(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device float *s [[buffer(2)]],
    device const uint *branch [[buffer(3)]],
    constant AttnScoresParams &pc [[buffer(4)]],
    EACH_THREAD
) {
    const uint head = group.y;
    const uint tok0 = group.z * TILE;
    const uint n_live = min(TILE, pc.n_tok - tok0);
    const uint n_pos = pc.n_past + pc.n_tok;
    const uint kv_dim = pc.n_head_kv * pc.head_dim;
    const uint q_stride = pc.n_head * pc.head_dim;
    const uint s_row = pc.n_head * pc.s_stride;
    device const float *qh = q + (pc.t_off + tok0) * q_stride + head * pc.head_dim;
    device const float *kh = k + pc.kv_off * kv_dim + head / (pc.n_head / pc.n_head_kv) * pc.head_dim;
    device float *sh = s + (pc.t_off + tok0) * s_row + head * pc.s_stride;

    const uint p0 = group.x * 64 + sg * 32;
    if (n_live == TILE && pc.parents_at == 0 && p0 + 32 <= n_pos) {
        simdgroup_float8x8 acc[4];
        for (uint b = 0; b < 4; b++) {
            acc[b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint e = 0; e < pc.head_dim; e += 8) {
            simdgroup_float8x8 mq;
            simdgroup_load(mq, qh + e, q_stride);
            for (uint b = 0; b < 4; b++) {
                simdgroup_float8x8 mk; // [element][position]
                simdgroup_load(mk, kh + (p0 + b * 8) * kv_dim + e, kv_dim, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[b], mq, mk, acc[b]);
            }
        }
        const simdgroup_float8x8 scale = simdgroup_float8x8(pc.scale); // a diagonal matrix
        for (uint b = 0; b < 4; b++) {
            simdgroup_store(scale * acc[b], sh + p0 + b * 8, s_row);
        }
        return;
    }

    const uint p = p0 + lane;
    const uint n4 = pc.head_dim / 4;
    device const float4 *key = (device const float4 *)(kh + p * kv_dim);
    for (uint t = 0; t < n_live; t++) {
        const uint tok = tok0 + t;
        if (p > pc.n_past + tok) {
            continue;
        }
        if (pc.parents_at > 0 && p >= pc.base) {
            const uint owner = branch[pc.kv_off + p];
            if (owner != branch[pc.kv_off + pc.n_past + tok] && owner != branch[pc.parents_at + pc.t_off + tok]) {
                // Another branch's position: no weight after the softmax.
                sh[t * s_row + p] = -1.0e30f;
                continue;
            }
        }
        device const float4 *query = (device const float4 *)(qh + t * q_stride);
        float4 acc = 0.0f;
        for (uint e = 0; e < n4; e++) {
            acc += query[e] * key[e];
        }
        sh[t * s_row + p] = dot(acc, float4(1.0f)) * pc.scale;
    }
}

struct AttnSoftmaxParams {
    uint n_head;
    uint n_past;
    uint s_stride;
    uint t_off;
};

// A threadgroup per (token, head). Positions after the token get no weight.
THREADS(64) kernel void attn_softmax(
    device float *scores [[buffer(0)]],
    constant AttnSoftmaxParams &pc [[buffer(1)]],
    uint3 n_groups [[threadgroups_per_grid]],
    EACH_THREAD
) {
    threadgroup float parts[2];
    const uint n_threads = n_sg * 32;
    const uint head = group.x;
    const uint tok = group.y;
    const uint n_vis = pc.n_past + tok + 1;
    const uint n_pos = pc.n_past + n_groups.y;
    device float *s = scores + ((pc.t_off + tok) * pc.n_head + head) * pc.s_stride;

    float m = -3.0e38f;
    for (uint p = i; p < n_vis; p += n_threads) {
        m = max(m, s[p]);
    }
    m = simd_max(m);
    if (lane == 0) {
        parts[sg] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < n_sg; k++) {
        m = max(m, parts[k]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float part = 0.0f;
    for (uint p = i; p < n_vis; p += n_threads) {
        const float e = exp(s[p] - m);
        s[p] = e;
        part += e;
    }
    const float inv = 1.0f / group_sum(part, parts, sg, n_sg);
    for (uint p = i; p < n_pos; p += n_threads) {
        s[p] = p < n_vis ? s[p] * inv : 0.0f;
    }
}

struct AttnMixParams {
    uint n_head;
    uint n_head_kv;
    uint head_dim;
    uint n_past;
    uint s_stride;
    uint t_off;  // row of S and O of token 0
    uint kv_off; // row of V of position 0
    uint n_tok;
};

// A threadgroup handles 16 output dimensions of a head; its threads split the positions
// between them.
THREADS(64) kernel void attn_mix(
    device const float *scores [[buffer(0)]],
    device const float *v [[buffer(1)]],
    device float *o [[buffer(2)]],
    constant AttnMixParams &pc [[buffer(3)]],
    EACH_THREAD
) {
    constexpr uint DIMS = 16;
    constexpr uint DIMS4 = DIMS / 4;
    threadgroup float4 parts[2 * TILE * DIMS4]; // [simdgroup][token][dimensions]
    const uint n_threads = n_sg * 32;
    const uint per_head = pc.head_dim / DIMS;
    const uint head = group.x / per_head;
    const uint dim0 = group.x % per_head * DIMS;
    const uint tok0 = group.y * TILE;
    const uint n_live = min(TILE, pc.n_tok - tok0);
    const uint n_pos = pc.n_past + pc.n_tok;
    const uint kv_dim = pc.n_head_kv * pc.head_dim;
    const uint s_row = pc.n_head * pc.s_stride;
    const uint o_row = pc.n_head * pc.head_dim;
    device const float *sh = scores + (pc.t_off + tok0) * s_row + head * pc.s_stride;
    device const float *vh = v + pc.kv_off * kv_dim + head / (pc.n_head / pc.n_head_kv) * pc.head_dim + dim0;
    device float *oh = o + (pc.t_off + tok0) * o_row + head * pc.head_dim + dim0;

    if (n_live == TILE) {
        simdgroup_float8x8 acc[2];
        acc[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const uint whole = n_pos / 8 * 8;
        for (uint p = sg * 8; p < whole; p += n_sg * 8) {
            simdgroup_float8x8 ms; // [token][position]
            simdgroup_load(ms, sh + p, s_row);
            for (uint c = 0; c < 2; c++) {
                simdgroup_float8x8 mv; // [position][dimension]
                simdgroup_load(mv, vh + p * kv_dim + c * 8, kv_dim);
                simdgroup_multiply_accumulate(acc[c], ms, mv, acc[c]);
            }
        }
        threadgroup float *mine = (threadgroup float *)(parts + sg * TILE * DIMS4);
        simdgroup_store(acc[0], mine, DIMS);
        simdgroup_store(acc[1], mine + 8, DIMS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The threads of a simdgroup are as many as there are vectors to write.
        if (sg == 0) {
            const uint t = lane / DIMS4;
            const uint j = lane % DIMS4;
            float4 sum = 0.0f;
            for (uint p = whole; p < n_pos; p++) {
                sum += sh[t * s_row + p] * ((device const float4 *)(vh + p * kv_dim))[j];
            }
            for (uint g = 0; g < n_sg; g++) {
                sum += parts[g * TILE * DIMS4 + lane];
            }
            ((device float4 *)(oh + t * o_row))[j] = sum;
        }
        return;
    }

    for (uint t = 0; t < n_live; t++) {
        const uint n_vis = pc.n_past + tok0 + t + 1;
        device const float *s = sh + t * s_row;
        float4 acc[DIMS4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint p = i; p < n_vis; p += n_threads) {
            const float weight = s[p];
            if (weight == 0.0f) {
                continue; // nothing to read: a position of another branch, mostly
            }
            device const float4 *value = (device const float4 *)(vh + p * kv_dim);
            for (uint j = 0; j < DIMS4; j++) {
                acc[j] += weight * value[j];
            }
        }
        for (uint j = 0; j < DIMS4; j++) {
            const float4 sum = simd_sum(acc[j]);
            if (lane == 0) {
                parts[sg * DIMS4 + j] = sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i < DIMS4) {
            float4 sum = 0.0f;
            for (uint g = 0; g < n_sg; g++) {
                sum += parts[g * DIMS4 + i];
            }
            ((device float4 *)(oh + t * o_row))[i] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
