// The gated delta rule (see ../delta.comp). A threadgroup walks the tokens for eight rows of
// one value head's memory, a simdgroup for each row: its threads split the row's elements
// between them.

struct DeltaParams {
    uint dim;
    uint n_k;
    uint n_v;
    uint n_tok;
    uint s_off;
    uint v_off;
    uint v_stride;
    float scale;
    uint t_off; // the first token's row in QK, V, BETAALPHA and OUTPUT
};

THREADS(256) kernel void delta(
    device float4 *state [[buffer(0)]],           // from s_off: [n_v][dim][dim]
    device const float4 *qk [[buffer(1)]],        // [tok][q heads | k heads]
    device const float *values [[buffer(2)]],     // [tok] rows of value heads
    device const float *beta_alpha [[buffer(3)]], // [tok][beta | alpha]
    device const float *rates [[buffer(4)]],      // [decay bias | decay rate]
    device float *out [[buffer(5)]],              // [tok][n_v * dim]
    constant DeltaParams &pc [[buffer(6)]],
    EACH_THREAD
) {
    const uint j = group.x * 8 + sg;
    if (j >= pc.dim) {
        return;
    }
    const uint vh = group.y;
    // Value heads share the key heads in turn.
    const uint kh = vh % pc.n_k;
    const uint d4 = pc.dim / 4;
    device float4 *row = state + pc.s_off / 4 + (vh * pc.dim + j) * d4;

    for (uint t = pc.t_off; t < pc.t_off + pc.n_tok; t++) {
        device const float4 *q = qk + (t * 2 * pc.n_k + kh) * d4;
        device const float4 *k = q + pc.n_k * d4;
        device const float *ba = beta_alpha + t * 2 * pc.n_v;
        const float beta = sigmoid(ba[vh]);
        const float x = ba[pc.n_v + vh] + rates[vh];
        const float soft = x > 20.0f ? x : log(1.0f + exp(x));
        const float decay = exp(soft * rates[pc.n_v + vh]);

        float4 sk = 0.0f;
        for (uint e = lane; e < d4; e += 32) {
            sk += row[e] * k[e];
        }
        const float stored = simd_sum(dot(sk, float4(1.0f)));
        const float change = (values[pc.v_off + t * pc.v_stride + vh * pc.dim + j] - decay * stored) * beta;
        float4 sq = 0.0f;
        for (uint e = lane; e < d4; e += 32) {
            const float4 s = row[e] * decay + k[e] * change;
            row[e] = s;
            sq += s * q[e];
        }
        const float read = simd_sum(dot(sq, float4(1.0f)));
        if (lane == 0) {
            out[(t * pc.n_v + vh) * pc.dim + j] = read * pc.scale;
        }
    }
}
