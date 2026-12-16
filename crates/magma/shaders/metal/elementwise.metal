// Norms, rotary positions, biases, gates and the causal convolution.

struct RmsNormParams {
    uint n;     // row width in elements
    uint x_off; // in elements
    uint y_off;
    float eps;
};

THREADS(64) kernel void rmsnorm(
    device const float4 *x [[buffer(0)]],
    device const float4 *wt [[buffer(1)]],
    device float4 *y [[buffer(2)]],
    constant RmsNormParams &pc [[buffer(3)]],
    EACH_THREAD
) {
    const uint n_threads = n_sg * 32;
    threadgroup float parts[2];
    const uint n4 = pc.n / 4;
    device const float4 *from = x + (pc.x_off + group.x * pc.n) / 4;
    device float4 *to = y + (pc.y_off + group.x * pc.n) / 4;
    float4 s = 0.0f;
    for (uint e = i; e < n4; e += n_threads) {
        s += from[e] * from[e];
    }
    const float total = group_sum(dot(s, float4(1.0f)), parts, sg, n_sg);
    const float scale = 1.0f / sqrt(total / float(pc.n) + pc.eps);
    for (uint e = i; e < n4; e += n_threads) {
        to[e] = from[e] * scale * wt[e];
    }
}

struct NormGroupsParams {
    uint n;
    uint x_off;
    uint x_stride;
    uint x_group; // elements between the starts of consecutive groups in X
    uint y_off;
    uint y_stride;
    uint w_len;   // 0: no weight
    float eps;
    uint l2;
};

THREADS(64) kernel void norm_groups(
    device const float *x [[buffer(0)]],
    device const float *wt [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant NormGroupsParams &pc [[buffer(3)]],
    EACH_THREAD
) {
    const uint n_threads = n_sg * 32;
    threadgroup float parts[2];
    const uint g = group.x;
    device const float *from = x + pc.x_off + group.y * pc.x_stride + g * pc.x_group;
    device float *to = y + pc.y_off + group.y * pc.y_stride + g * pc.n;
    float s = 0.0f;
    for (uint e = i; e < pc.n; e += n_threads) {
        s += from[e] * from[e];
    }
    const float total = group_sum(s, parts, sg, n_sg);
    const float scale = 1.0f / sqrt((pc.l2 != 0 ? total : total / float(pc.n)) + pc.eps);
    for (uint e = i; e < pc.n; e += n_threads) {
        const float w = pc.w_len != 0 ? wt[(g * pc.n + e) % pc.w_len] : 1.0f;
        to[e] = from[e] * scale * w;
    }
}

struct RopeParams {
    uint src_off;
    uint src_stride; // elements between tokens in SRC
    uint dst_off;
    uint dst_stride;
    uint n_heads;
    uint head_dim;
    uint n_rot;      // 0: plain copy
    uint pos0;       // position of token 0
    uint adjacent;   // 1: pairs are neighbouring dimensions
    uint pos_at;     // 0: token t is at pos0 + t; else at POSITIONS[pos_at - 1 + t]
};

THREADS(64) kernel void rope(
    device const float *src [[buffer(0)]],
    device const float2 *table [[buffer(1)]], // (cos, sin) per position and pair
    device float *dst [[buffer(2)]],
    device const uint *positions [[buffer(3)]],
    constant RopeParams &pc [[buffer(4)]],
    uint2 at [[thread_position_in_grid]]
) {
    const uint idx = at.x;
    const uint tok = at.y;
    if (idx >= pc.n_heads * pc.head_dim) {
        return;
    }
    const uint e = idx % pc.head_dim;
    device const float *from = src + pc.src_off + tok * pc.src_stride + (idx - e);
    float v;
    if (e < pc.n_rot) {
        const uint half_rot = pc.n_rot / 2;
        const bool adjacent = pc.adjacent != 0;
        const bool first = adjacent ? (e & 1) == 0 : e < half_rot;
        const uint j = adjacent ? e >> 1 : (first ? e : e - half_rot);
        const uint pos = pc.pos_at == 0 ? pc.pos0 + tok : positions[pc.pos_at - 1 + tok];
        const float2 cs = table[pos * half_rot + j];
        const float x0 = from[adjacent ? 2 * j : j];
        const float x1 = from[adjacent ? 2 * j + 1 : j + half_rot];
        v = first ? x0 * cs.x - x1 * cs.y : x0 * cs.y + x1 * cs.x;
    } else {
        v = from[e];
    }
    dst[pc.dst_off + tok * pc.dst_stride + idx] = v;
}

struct BiasParams {
    uint n;
    uint dst_off;
    uint dst_stride; // elements between tokens in DST
};

THREADS(64) kernel void bias(
    device const float *b [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant BiasParams &pc [[buffer(2)]],
    uint2 at [[thread_position_in_grid]]
) {
    if (at.x < pc.n) {
        dst[pc.dst_off + at.y * pc.dst_stride + at.x] += b[at.x];
    }
}

struct SwigluParams {
    uint n;
};

THREADS(64) kernel void swiglu(
    device const float *up [[buffer(0)]],
    device float *act [[buffer(1)]],
    constant SwigluParams &pc [[buffer(2)]],
    uint2 at [[thread_position_in_grid]]
) {
    if (at.x < pc.n) {
        device const float *row = up + at.y * 2 * pc.n;
        const float g = row[at.x];
        act[at.y * pc.n + at.x] = g * sigmoid(g) * row[pc.n + at.x];
    }
}

struct GateParams {
    uint n;
    uint n_groups;
    uint s_off;
    uint s_stride;
    uint s_group;
    uint d_off;
    uint d_stride;
    uint silu;
};

THREADS(64) kernel void gate(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant GateParams &pc [[buffer(2)]],
    uint2 at [[thread_position_in_grid]]
) {
    const uint idx = at.x;
    if (idx < pc.n * pc.n_groups) {
        const float z = src[pc.s_off + at.y * pc.s_stride + (idx / pc.n) * pc.s_group + idx % pc.n];
        dst[pc.d_off + at.y * pc.d_stride + idx] *= pc.silu != 0 ? z * sigmoid(z) : sigmoid(z);
    }
}

struct ConvParams {
    uint channels;
    uint taps;
    uint h_off;
    uint x_off;
    uint x_stride;
    uint y_off;
    uint y_stride;
    uint silu;
    uint dilation;
};

THREADS(64) kernel void conv(
    device const float *history [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const float *wt [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant ConvParams &pc [[buffer(4)]],
    uint2 at [[thread_position_in_grid]]
) {
    const uint c = at.x;
    if (c >= pc.channels) {
        return;
    }
    const uint past = (pc.taps - 1) * pc.dilation;
    float sum = 0.0f;
    for (uint k = 0; k < pc.taps; k++) {
        // Position in [history | new inputs].
        const uint p = at.y + k * pc.dilation;
        const float v = p < past ? history[pc.h_off + p * pc.channels + c] : x[pc.x_off + (p - past) * pc.x_stride + c];
        sum += wt[k + c * pc.taps] * v;
    }
    y[pc.y_off + at.y * pc.y_stride + c] = pc.silu != 0 ? sum * sigmoid(sum) : sum;
}

// Copying and clearing words: what Vulkan has commands for. Here they are kernels too, since
// the commands would need another encoder.

THREADS(64) kernel void copy(
    device const uint *src [[buffer(0)]],
    device uint *dst [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint at [[thread_position_in_grid]]
) {
    if (at < n) {
        dst[at] = src[at];
    }
}

THREADS(64) kernel void zero(
    device uint *dst [[buffer(0)]],
    constant uint &n [[buffer(1)]],
    uint at [[thread_position_in_grid]]
) {
    if (at < n) {
        dst[at] = 0;
    }
}
