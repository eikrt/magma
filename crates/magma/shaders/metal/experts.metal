// Choosing experts, and adding up what they say. Their matmuls are in matmul.metal.

struct RouteParams {
    uint n_expert;
    uint n_used; // at most MAX_USED
};

constant uint MAX_USED = 64;

THREADS(64) kernel void route(
    device const float *scores [[buffer(0)]], // [tok][n_expert]
    device uint *ids [[buffer(1)]],           // [tok][n_used], the best first
    device float *weights [[buffer(2)]],      // [tok][n_used]
    constant RouteParams &pc [[buffer(3)]],
    EACH_THREAD
) {
    threadgroup uint chosen[MAX_USED];
    const uint n_threads = n_sg * 32;
    device const float *s = scores + group.x * pc.n_expert;
    // Scores that are not numbers leave places empty; they must still name an expert.
    for (uint j = i; j < MAX_USED; j += n_threads) {
        chosen[j] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = i; e < pc.n_expert; e += n_threads) {
        const float own = s[e];
        uint rank = 0;
        const uint whole = pc.n_expert / 4 * 4;
        uint4 ranks = 0;
        for (uint o = 0; o < whole; o += 4) {
            const float4 other = *(device const packed_float4 *)(s + o);
            ranks += uint4(other > own || (other == own && uint4(o, o + 1, o + 2, o + 3) < e));
        }
        rank = ranks.x + ranks.y + ranks.z + ranks.w;
        for (uint o = whole; o < pc.n_expert; o++) {
            rank += uint(s[o] > own || (s[o] == own && o < e));
        }
        if (rank < pc.n_used) {
            chosen[rank] = e;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Probabilities among all experts, divided by the sum of the chosen ones': the softmax
    // of the chosen alone.
    const float best = s[chosen[0]];
    float sum = 0.0f;
    for (uint j = 0; j < pc.n_used; j++) {
        sum += exp(s[chosen[j]] - best);
    }
    for (uint j = i; j < pc.n_used; j += n_threads) {
        ids[group.x * pc.n_used + j] = chosen[j];
        weights[group.x * pc.n_used + j] = exp(s[chosen[j]] - best) / sum;
    }
}

struct WeightedSumParams {
    uint n;
    uint terms;
    uint squash;     // 1: the weights are the sigmoids of what the buffer holds
    uint accumulate; // 1: add to Y instead of overwriting
};

THREADS(64) kernel void weighted_sum(
    device const float *v [[buffer(0)]],       // [tok][terms][n]
    device const float *weights [[buffer(1)]], // [tok][terms]
    device float *y [[buffer(2)]],             // [tok][n]
    constant WeightedSumParams &pc [[buffer(3)]],
    uint2 at [[thread_position_in_grid]]
) {
    if (at.x >= pc.n) {
        return;
    }
    const uint first = at.y * pc.terms;
    float sum = 0.0f;
    for (uint j = 0; j < pc.terms; j++) {
        const float w = weights[first + j];
        sum += (pc.squash != 0 ? sigmoid(w) : w) * v[(first + j) * pc.n + at.x];
    }
    device float &to = y[at.y * pc.n + at.x];
    to = pc.accumulate != 0 ? to + sum : sum;
}
