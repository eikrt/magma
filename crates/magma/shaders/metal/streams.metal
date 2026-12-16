// Several residual streams: reading a block's input from them, writing its output back, and
// the n-gram embeddings that some layers add.

struct ScaledSiluParams {
    uint n;
    uint x_off;
    uint x_stride;
    float scale;
};

THREADS(64) kernel void scaled_silu(
    device const float *x [[buffer(0)]],
    device float *y [[buffer(1)]], // [tok][n]
    constant ScaledSiluParams &pc [[buffer(2)]],
    uint2 at [[thread_position_in_grid]]
) {
    if (at.x < pc.n) {
        const float v = x[pc.x_off + at.y * pc.x_stride + at.x] * pc.scale;
        y[at.y * pc.n + at.x] = v * sigmoid(v);
    }
}

struct ReadStreamsParams {
    uint n;
    uint n_streams;
    uint y_off;
};

THREADS(64) kernel void read_streams(
    device const float *x [[buffer(0)]],     // [tok][stream][n]
    device const float *gates [[buffer(1)]], // the same
    device float *y [[buffer(2)]],           // [tok][n]
    constant ReadStreamsParams &pc [[buffer(3)]],
    uint2 at [[thread_position_in_grid]]
) {
    if (at.x >= pc.n) {
        return;
    }
    float sum = 0.0f;
    for (uint s = 0; s < pc.n_streams; s++) {
        const uint from = (at.y * pc.n_streams + s) * pc.n + at.x;
        sum += x[from] * sigmoid(gates[from]);
    }
    y[pc.y_off + at.y * pc.n + at.x] = sum / float(pc.n_streams);
}

struct WriteStreamsParams {
    uint n;
    uint n_streams;
    uint i_off;
    uint i_stride;
};

THREADS(64) kernel void write_streams(
    device const float *block [[buffer(0)]],  // [tok][n]
    device const float *inject [[buffer(1)]], // rows of one per stream
    device float *x [[buffer(2)]],            // [tok][stream][n]
    constant WriteStreamsParams &pc [[buffer(3)]],
    uint2 at [[thread_position_in_grid]]
) {
    if (at.x < pc.n * pc.n_streams) {
        const float w = inject[pc.i_off + at.y * pc.i_stride + at.x / pc.n] / float(pc.n_streams);
        x[at.y * pc.n * pc.n_streams + at.x] += 2.0f * sigmoid(w) * block[at.y * pc.n + at.x % pc.n];
    }
}

struct MatchGateParams {
    uint n;
    uint n_streams;
};

THREADS(64) kernel void match_gate(
    device const float *keys [[buffer(0)]],    // [tok][stream][n]
    device const float *queries [[buffer(1)]], // the same
    device const float *values [[buffer(2)]],  // [tok][n]
    device float *y [[buffer(3)]],             // [tok][stream][n]
    constant MatchGateParams &pc [[buffer(4)]],
    EACH_THREAD
) {
    threadgroup float parts[2];
    const uint n_threads = n_sg * 32;
    const uint at = (group.y * pc.n_streams + group.x) * pc.n;
    float part = 0.0f;
    for (uint e = i; e < pc.n; e += n_threads) {
        part += keys[at + e] * queries[at + e];
    }
    const float s = group_sum(part, parts, sg, n_sg) / sqrt(float(pc.n));
    const float gate = sigmoid(sign(s) * sqrt(max(abs(s), 1.0e-6f)));
    for (uint e = i; e < pc.n; e += n_threads) {
        y[at + e] = values[group.y * pc.n + e] * gate;
    }
}

THREADS(64) kernel void add(
    device const float *x [[buffer(0)]],
    device float *y [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint at [[thread_position_in_grid]]
) {
    if (at < n) {
        y[at] += x[at];
    }
}
