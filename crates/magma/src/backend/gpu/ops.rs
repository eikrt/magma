//! The tensor operations of the shared backend, and getting weights to the GPU.

use std::collections::HashMap;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;

use super::device::{CommandRunner, Commands, Device, GpuBuffer, MatmulShape, Placement};
use crate::error::{Error, Result};
use crate::gguf::GgmlType;
use crate::model::RopeKind;
use crate::quant::gpu::{GpuLayout, grid, repack};

/// Row groups handled along the x dimension of a matmul dispatch; further groups go along z.
/// Keeps group counts within the 65535 every implementation guarantees.
const MATMUL_GROUPS_X: u32 = 32768;

/// Copies CPU data into device buffers, through a reusable staging buffer if the CPU cannot
/// access them.
pub struct Uploader<G: Device> {
    staging: Option<G::Buffer>,
}

impl<G: Device> Uploader<G> {
    const STAGING_BYTES: usize = 64 << 20;

    pub fn new() -> Self {
        Self { staging: None }
    }

    fn staging(&mut self, gpu: &Arc<G>) -> Result<&mut G::Buffer> {
        if self.staging.is_none() {
            self.staging = Some(gpu.buffer(Self::STAGING_BYTES as u64, Placement::Host)?);
        }
        Ok(self.staging.as_mut().expect("just made"))
    }

    /// Create a device buffer holding `bytes`.
    pub fn buffer(&mut self, gpu: &Arc<G>, runner: &mut G::Runner, bytes: &[u8]) -> Result<G::Buffer> {
        let mut dst = gpu.buffer(bytes.len() as u64, Placement::Device)?;
        if dst.host_visible() {
            dst.write(0, bytes);
            return Ok(dst);
        }
        let staging = self.staging(gpu)?;
        let mut offset = 0u64;
        for chunk in bytes.chunks(Self::STAGING_BYTES) {
            staging.write(0, chunk);
            runner.run(|rec| rec.copy(staging, 0, &dst, offset, chunk.len() as u64))?;
            offset += chunk.len() as u64;
        }
        Ok(dst)
    }

    pub fn buffer_f32(&mut self, gpu: &Arc<G>, runner: &mut G::Runner, data: &[f32]) -> Result<G::Buffer> {
        self.buffer(gpu, runner, bytemuck::cast_slice(data))
    }

    /// Read `n` f32 elements back from the start of a device buffer.
    pub fn download_f32(&mut self, gpu: &Arc<G>, runner: &mut G::Runner, src: &G::Buffer, n: usize) -> Result<Vec<f32>> {
        assert!(n as u64 * 4 <= src.size(), "download past the end of the buffer");
        if src.host_visible() {
            return Ok(src.read_f32(0, n));
        }
        let staging = self.staging(gpu)?;
        let mut out = vec![0f32; n];
        let mut done = 0;
        for chunk in out.chunks_mut(Self::STAGING_BYTES / 4) {
            let bytes = chunk.len() as u64 * 4;
            runner.run(|rec| rec.copy(src, done, staging, 0, bytes))?;
            staging.read(0, bytemuck::cast_slice_mut(chunk));
            done += bytes;
        }
        Ok(out)
    }
}

impl<G: Device> Default for Uploader<G> {
    fn default() -> Self {
        Self::new()
    }
}

/// A weight matrix in video memory.
pub struct Weight<B> {
    pub buffer: B,
    pub layout: GpuLayout,
    pub n_in: usize,
    pub n_out: usize,
}

impl<B: GpuBuffer> Weight<B> {
    /// Repack and upload a `[n_in, n_out]` tensor from its raw GGUF bytes.
    pub fn upload<G: Device<Buffer = B>>(
        gpu: &Arc<G>,
        runner: &mut G::Runner,
        uploader: &mut Uploader<G>,
        ty: GgmlType,
        data: &[u8],
        n_in: usize,
        n_out: usize,
    ) -> Result<Self> {
        let layout = GpuLayout::of(ty)
            .ok_or_else(|| Error::Unsupported(format!("tensor type {ty} has no GPU kernel yet")))?;
        if n_in == 0 || n_in % layout.block_elems != 0 {
            return Err(Error::Unsupported(format!(
                "{ty} weights need a row length that is a multiple of {}, got {n_in}",
                layout.block_elems
            )));
        }
        let n_blocks = n_in / layout.block_elems * n_out;
        if data.len() != n_blocks * layout.src_block_bytes {
            return Err(Error::InvalidModel(format!(
                "{ty} tensor of shape [{n_in}, {n_out}] should be {} bytes, found {}",
                n_blocks * layout.src_block_bytes,
                data.len()
            )));
        }
        let mut packed = vec![0u8; n_blocks * layout.block_bytes()];
        // Repack in parallel, a few thousand blocks per task.
        const BLOCKS_PER_TASK: usize = 4096;
        packed
            .par_chunks_mut(BLOCKS_PER_TASK * layout.block_bytes())
            .zip(data.par_chunks(BLOCKS_PER_TASK * layout.src_block_bytes))
            .for_each(|(dst, src)| repack(ty, src, dst));
        if let Some(grid) = grid(ty).filter(|_| G::GRID_AFTER_WEIGHTS) {
            packed.extend(grid.iter().flat_map(|entry| entry.to_le_bytes()));
        }
        Ok(Self {
            buffer: uploader.buffer(gpu, runner, &packed)?,
            layout,
            n_in,
            n_out,
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MatmulParams {
    n_blocks: u32,
    n_out: u32,
    n_tok: u32,
    groups_x: u32,
    x_off: u32,
    x_stride: u32,
    y_off: u32,
    y_stride: u32,
    accumulate: u32,
}

/// [`MatmulParams`] of one expert, where `n_tok` counts pairs of a token and an expert.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ExpertParams {
    matmul: MatmulParams,
    n_expert: u32,
    x_pairs: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShareParams {
    n_pairs: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RouteParams {
    n_expert: u32,
    n_used: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WeightedSumParams {
    n: u32,
    terms: u32,
    squash: u32,
    accumulate: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ScaledSiluParams {
    n: u32,
    x_off: u32,
    x_stride: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ReadStreamsParams {
    n: u32,
    n_streams: u32,
    y_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WriteStreamsParams {
    n: u32,
    n_streams: u32,
    i_off: u32,
    i_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MatchGateParams {
    n: u32,
    n_streams: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AddParams {
    n: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PoolParams {
    dim: u32,
    members: u32,
    first: u32,
    listed_at: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BlockScoresParams {
    n_head: u32,
    dim: u32,
    s_stride: u32,
    n_blocks: u32,
    t_off: u32,
    b_off: u32,
    base_blocks: u32,
    rows_at: u32,
    members: u32,
    n_past: u32,
    own_at: u32,
    parents_at: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BlockCutParams {
    s_stride: u32,
    members: u32,
    n_past: u32,
    budget: u32,
    t_off: u32,
    n_blocks: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HideBlocksParams {
    n_head: u32,
    a_stride: u32,
    s_stride: u32,
    members: u32,
    n_past: u32,
    t_off: u32,
    n_blocks: u32,
    base_blocks: u32,
    rows_at: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RmsNormParams {
    n: u32,
    x_off: u32,
    y_off: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RopeParams {
    src_off: u32,
    src_stride: u32,
    dst_off: u32,
    dst_stride: u32,
    n_heads: u32,
    head_dim: u32,
    n_rot: u32,
    pos0: u32,
    adjacent: u32,
    pos_at: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BiasParams {
    n: u32,
    dst_off: u32,
    dst_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnScoresParams {
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    n_past: u32,
    s_stride: u32,
    scale: f32,
    base: u32,
    parents_at: u32,
    t_off: u32,
    kv_off: u32,
    /// Only for kernels that handle several tokens per workgroup.
    n_tok: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnSoftmaxParams {
    n_head: u32,
    n_past: u32,
    s_stride: u32,
    t_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnMixParams {
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    n_past: u32,
    s_stride: u32,
    t_off: u32,
    kv_off: u32,
    /// As in [`AttnScoresParams`].
    n_tok: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SwigluParams {
    n: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NormGroupsParams {
    n: u32,
    x_off: u32,
    x_stride: u32,
    x_group: u32,
    y_off: u32,
    y_stride: u32,
    w_len: u32,
    eps: f32,
    l2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GateParams {
    n: u32,
    n_groups: u32,
    s_off: u32,
    s_stride: u32,
    s_group: u32,
    d_off: u32,
    d_stride: u32,
    silu: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ConvParams {
    channels: u32,
    kernel: u32,
    h_off: u32,
    x_off: u32,
    x_stride: u32,
    y_off: u32,
    y_stride: u32,
    silu: u32,
    dilation: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DeltaParams {
    dim: u32,
    n_k: u32,
    n_v: u32,
    n_tok: u32,
    s_off: u32,
    v_off: u32,
    v_stride: u32,
    scale: f32,
    t_off: u32,
}

/// Where a run of token rows lives inside a buffer of f32 elements.
pub struct Rows<'a, B> {
    pub buffer: &'a B,
    /// Element index of the first row.
    pub offset: usize,
    /// Elements between the starts of consecutive rows.
    pub stride: usize,
}

impl<B> Clone for Rows<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B> Copy for Rows<'_, B> {}

impl<'a, B: GpuBuffer> Rows<'a, B> {
    pub fn new(buffer: &'a B, offset: usize, stride: usize) -> Self {
        Self {
            buffer,
            offset,
            stride,
        }
    }

    fn check(&self, n_rows: usize, width: usize, what: &str) {
        let end = if n_rows == 0 {
            0
        } else {
            self.offset + (n_rows - 1) * self.stride + width
        };
        assert!(
            end as u64 * 4 <= self.buffer.size(),
            "{what}: {n_rows} rows of {width} at offset {} stride {} exceed a buffer of {} elements",
            self.offset,
            self.stride,
            self.buffer.size() / 4
        );
    }
}

/// Geometry of a gated delta layer: `n_k` query and key heads and `n_v` value heads, each
/// `dim` wide. Value head `i` uses query and key head `i % n_k`.
#[derive(Debug, Clone, Copy)]
pub struct DeltaHeads {
    pub dim: usize,
    pub n_k: usize,
    pub n_v: usize,
}

/// Where [`Kernels::attention_from`] finds its tokens and positions in their buffers.
#[derive(Debug, Clone, Copy, Default)]
pub struct Window {
    /// The row of the first token in the queries, scores and output.
    pub t_off: usize,
    /// The row of the first position in the keys and values.
    pub kv_off: usize,
}

/// Which blocks of earlier positions each token attends to; made by
/// [`Kernels::choose_blocks`].
pub struct BlockChoice<'a, B> {
    /// `[token][stride]`
    pub scores: &'a B,
    /// Two integers per token.
    pub cuts: &'a B,
    /// Blocks reserved per token in `scores`.
    pub stride: usize,
    /// Positions per block.
    pub members: usize,
    /// Blocks that a token attends to at most.
    pub budget: usize,
    /// For the tokens of branches.
    pub branches: Option<BranchBlocks<'a, B>>,
}

/// The blocks of branches. Those complete before the branches part come first, and then those
/// of all branches in the order they were completed.
pub struct BranchBlocks<'a, B> {
    /// Integers: what the other fields give the places of.
    pub table: &'a B,
    /// `members + 1` for every block from this index on: its branch, and the positions of its
    /// members. Those of the shared blocks are not read.
    pub rows_at: usize,
    /// The branch of every new token.
    pub own_at: usize,
    /// The parent of every row of tokens, as in [`Kernels::attention_from`].
    pub parents_at: usize,
    pub n_shared: usize,
    pub n_blocks: usize,
}

/// Attention geometry.
#[derive(Debug, Clone, Copy)]
pub struct Heads {
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
}

/// Names of the matmul kernels, one for each weight layout.
const MATMUL_KERNELS: [&str; 16] = [
    "matmul_f32",
    "matmul_f16",
    "matmul_q4_0",
    "matmul_q5_0",
    "matmul_q8_0",
    "matmul_q3k",
    "matmul_q4k",
    "matmul_q5k",
    "matmul_q6k",
    "matmul_bf16",
    "matmul_iq2_xxs",
    "matmul_iq2_xs",
    "matmul_iq2_s",
    "matmul_iq3_xxs",
    "matmul_iq4_nl",
    "matmul_iq4_xs",
];

/// Experts per token that the routing kernel can choose.
pub const MAX_EXPERTS_USED: usize = 64;

/// All compute pipelines.
pub struct Kernels<G: Device> {
    /// By layout kernel name: one for each of [`Device::MATMUL`].
    matmul: HashMap<&'static str, Vec<G::Kernel>>,
    /// By layout kernel name, in the first shape.
    experts: HashMap<&'static str, G::Kernel>,
    /// The same for [`Device::SHARED_EXPERTS`], and the kernel that sorts pairs for them.
    shared: HashMap<&'static str, G::Kernel>,
    share_experts: Option<G::Kernel>,
    rmsnorm: G::Kernel,
    rope: G::Kernel,
    attn_scores: G::Kernel,
    attn_softmax: G::Kernel,
    attn_mix: G::Kernel,
    swiglu: G::Kernel,
    bias: G::Kernel,
    norm_groups: G::Kernel,
    gate: G::Kernel,
    conv: G::Kernel,
    delta: G::Kernel,
    route: G::Kernel,
    weighted_sum: G::Kernel,
    scaled_silu: G::Kernel,
    read_streams: G::Kernel,
    write_streams: G::Kernel,
    match_gate: G::Kernel,
    add: G::Kernel,
    pool: G::Kernel,
    block_scores: G::Kernel,
    block_cut: G::Kernel,
    hide_blocks: G::Kernel,
}

impl<G: Device> Kernels<G> {
    /// Output dimensions per workgroup of the attention mixing kernel; `head_dim` must be a
    /// multiple of this.
    pub const ATTN_DIMS_PER_GROUP: usize = 16;

    pub fn new(gpu: &Arc<G>) -> Result<Self> {
        let mut matmul = HashMap::new();
        let mut experts = HashMap::new();
        let mut shared = HashMap::new();
        for name in MATMUL_KERNELS {
            let shape = |s: &MatmulShape| gpu.kernel(&format!("{name}{}", s.suffix), 3, size_of::<MatmulParams>(), Some(s.local));
            matmul.insert(name, G::MATMUL.iter().map(shape).collect::<Result<Vec<_>>>()?);
            let local = G::MATMUL[0].local;
            experts.insert(name, gpu.kernel(&format!("{name}_experts"), 4, size_of::<ExpertParams>(), Some(local))?);
            if let Some(s) = G::SHARED_EXPERTS {
                shared.insert(name, gpu.kernel(&format!("{name}{}", s.suffix), 5, size_of::<ExpertParams>(), Some(s.local))?);
            }
        }
        let kernel = |name: &str, n_bindings: usize, push_size: usize| gpu.kernel(name, n_bindings, push_size, None);
        Ok(Self {
            matmul,
            experts,
            shared,
            share_experts: match G::SHARED_EXPERTS {
                Some(_) => Some(kernel("share_experts", 2, size_of::<ShareParams>())?),
                None => None,
            },
            rmsnorm: kernel("rmsnorm", 3, size_of::<RmsNormParams>())?,
            rope: kernel("rope", 4, size_of::<RopeParams>())?,
            attn_scores: kernel("attn_scores", 4, size_of::<AttnScoresParams>())?,
            attn_softmax: kernel("attn_softmax", 1, size_of::<AttnSoftmaxParams>())?,
            attn_mix: kernel("attn_mix", 3, size_of::<AttnMixParams>())?,
            swiglu: kernel("swiglu", 2, size_of::<SwigluParams>())?,
            bias: kernel("bias", 2, size_of::<BiasParams>())?,
            norm_groups: kernel("norm_groups", 3, size_of::<NormGroupsParams>())?,
            gate: kernel("gate", 2, size_of::<GateParams>())?,
            conv: kernel("conv", 4, size_of::<ConvParams>())?,
            delta: kernel("delta", 6, size_of::<DeltaParams>())?,
            route: kernel("route", 3, size_of::<RouteParams>())?,
            weighted_sum: kernel("weighted_sum", 3, size_of::<WeightedSumParams>())?,
            scaled_silu: kernel("scaled_silu", 2, size_of::<ScaledSiluParams>())?,
            read_streams: kernel("read_streams", 3, size_of::<ReadStreamsParams>())?,
            write_streams: kernel("write_streams", 3, size_of::<WriteStreamsParams>())?,
            match_gate: kernel("match_gate", 4, size_of::<MatchGateParams>())?,
            add: kernel("add", 2, size_of::<AddParams>())?,
            pool: kernel("pool", 3, size_of::<PoolParams>())?,
            block_scores: kernel("block_scores", 4, size_of::<BlockScoresParams>())?,
            block_cut: kernel("block_cut", 2, size_of::<BlockCutParams>())?,
            hide_blocks: kernel("hide_blocks", 4, size_of::<HideBlocksParams>())?,
        })
    }

    /// `y[t] = W x[t]` (or `y[t] += W x[t]` with `accumulate`) for `n_tok` rows.
    pub fn matmul(&self, rec: &G::Recorder<'_>, w: &Weight<G::Buffer>, x: Rows<'_, G::Buffer>, y: Rows<'_, G::Buffer>, n_tok: usize, accumulate: bool) {
        x.check(n_tok, w.n_in, "matmul input");
        y.check(n_tok, w.n_out, "matmul output");
        assert!(
            x.offset % 4 == 0 && x.stride % 4 == 0,
            "matmul input rows must start at multiples of four elements"
        );
        if n_tok == 0 || w.n_out == 0 {
            return;
        }
        let at = G::MATMUL.iter().rposition(|s| n_tok >= s.min_tokens).expect("the first shape takes any number of tokens");
        let (shape, kernel) = (G::MATMUL[at], &self.matmul[w.layout.kernel][at]);
        let row_groups = (w.n_out as u32).div_ceil(shape.rows * shape.sets);
        let groups_x = row_groups.min(MATMUL_GROUPS_X);
        let params = MatmulParams {
            n_blocks: (w.n_in / w.layout.block_elems) as u32,
            n_out: w.n_out as u32,
            n_tok: n_tok as u32,
            groups_x,
            x_off: x.offset as u32,
            x_stride: x.stride as u32,
            y_off: y.offset as u32,
            y_stride: y.stride as u32,
            accumulate: accumulate as u32,
        };
        rec.dispatch(
            kernel,
            &[&w.buffer, x.buffer, y.buffer],
            &params,
            [groups_x, (n_tok as u32).div_ceil(shape.tokens), row_groups.div_ceil(groups_x)],
        );
    }

    /// `dst[t] += bias` for `n_tok` rows of width `n`.
    pub fn add_bias(&self, rec: &G::Recorder<'_>, bias: &G::Buffer, dst: Rows<'_, G::Buffer>, n: usize, n_tok: usize) {
        dst.check(n_tok, n, "bias destination");
        assert!(bias.size() >= n as u64 * 4, "bias too small");
        if n == 0 || n_tok == 0 {
            return;
        }
        let params = BiasParams {
            n: n as u32,
            dst_off: dst.offset as u32,
            dst_stride: dst.stride as u32,
        };
        rec.dispatch(&self.bias, &[bias, dst.buffer], &params, [(n as u32).div_ceil(64), n_tok as u32, 1]);
    }

    /// RMS normalisation of `n_tok` contiguous rows of width `n`, scaled by `weight`.
    pub fn rms_norm(
        &self,
        rec: &G::Recorder<'_>,
        x: Rows<'_, G::Buffer>,
        weight: &G::Buffer,
        y: Rows<'_, G::Buffer>,
        n: usize,
        n_tok: usize,
        eps: f32,
    ) {
        assert!(x.stride == n && y.stride == n, "rms_norm rows must be contiguous");
        assert!(
            n % 4 == 0 && x.offset % 4 == 0 && y.offset % 4 == 0,
            "rms_norm rows must be multiples of four elements wide and 4-aligned"
        );
        x.check(n_tok, n, "rms_norm input");
        y.check(n_tok, n, "rms_norm output");
        assert!(weight.size() >= n as u64 * 4, "rms_norm weight too small");
        let params = RmsNormParams {
            n: n as u32,
            x_off: x.offset as u32,
            y_off: y.offset as u32,
            eps,
        };
        rec.dispatch(&self.rmsnorm, &[x.buffer, weight, y.buffer], &params, [n_tok as u32, 1, 1]);
    }

    /// Copy `n_heads` heads per token from `src` to `dst`, rotating the first `n_rot`
    /// dimensions of each head by the position (`pos0 + token`). `n_rot = 0` is a plain copy.
    /// `table` is `[position][n_rot / 2][cos, sin]`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope(
        &self,
        rec: &G::Recorder<'_>,
        src: Rows<'_, G::Buffer>,
        table: &G::Buffer,
        dst: Rows<'_, G::Buffer>,
        n_heads: usize,
        head_dim: usize,
        n_rot: usize,
        kind: RopeKind,
        pos0: usize,
        n_tok: usize,
    ) {
        self.rope_at(rec, src, table, dst, n_heads, head_dim, n_rot, kind, pos0, None, n_tok);
    }

    /// [`Kernels::rope`], where with `positions` token `t` is at the position that this
    /// buffer of integers holds at the given index plus `t`, instead of at `pos0 + t`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_at(
        &self,
        rec: &G::Recorder<'_>,
        src: Rows<'_, G::Buffer>,
        table: &G::Buffer,
        dst: Rows<'_, G::Buffer>,
        n_heads: usize,
        head_dim: usize,
        n_rot: usize,
        kind: RopeKind,
        pos0: usize,
        positions: Option<(&G::Buffer, usize)>,
        n_tok: usize,
    ) {
        let width = n_heads * head_dim;
        src.check(n_tok, width, "rope source");
        dst.check(n_tok, width, "rope destination");
        assert!(n_rot <= head_dim && n_rot % 2 == 0, "invalid rotation width");
        assert!(
            n_rot == 0 || n_tok == 0 || ((pos0 + n_tok) * n_rot) as u64 * 4 <= table.size(),
            "rope table too small for position {}",
            pos0 + n_tok
        );
        let params = RopeParams {
            src_off: src.offset as u32,
            src_stride: src.stride as u32,
            dst_off: dst.offset as u32,
            dst_stride: dst.stride as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            n_rot: n_rot as u32,
            pos0: pos0 as u32,
            adjacent: (kind == RopeKind::Norm) as u32,
            pos_at: positions.map_or(0, |(_, at)| at as u32 + 1),
        };
        rec.dispatch(
            &self.rope,
            // Without positions the last binding is not read.
            &[src.buffer, table, dst.buffer, positions.map_or(table, |(buffer, _)| buffer)],
            &params,
            [(width as u32).div_ceil(64), n_tok as u32, 1],
        );
    }

    /// Causal attention for `n_tok` new tokens at positions `n_past..`.
    ///
    /// * `q`: `[n_tok, n_head * head_dim]`
    /// * `k`, `v`: `[positions, n_head_kv * head_dim]`, already holding the new tokens
    /// * `scores`: scratch of at least `n_tok * n_head * s_stride` elements, `s_stride >= n_past + n_tok`
    /// * `out`: `[n_tok, n_head * head_dim]`
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &self,
        rec: &G::Recorder<'_>,
        q: &G::Buffer,
        k: &G::Buffer,
        v: &G::Buffer,
        scores: &G::Buffer,
        s_stride: usize,
        out: &G::Buffer,
        heads: Heads,
        n_past: usize,
        n_tok: usize,
    ) {
        self.attention_from(rec, q, k, v, scores, s_stride, out, heads, n_past, n_tok, Window::default(), None, None);
    }

    /// [`Kernels::attention`] for the tokens of branches: `branches` is a buffer of
    /// integers with the branch of every position, then the position after which the
    /// branches part, then where the buffer holds the parent of every token. A token sees
    /// the positions before the branches part, and after them those of its own branch and
    /// of its parent.
    ///
    /// `window` places the tokens and positions in their buffers: the tokens are the rows
    /// from `window.t_off` of `q`, `scores` and `out`, the positions those from
    /// `window.kv_off` of `k` and `v` (and of the branch of every position), so that one
    /// cache can hold several sequences side by side.
    ///
    /// With `blocks` each token only sees the blocks of positions chosen for it, and those
    /// that are not complete yet.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_from(
        &self,
        rec: &G::Recorder<'_>,
        q: &G::Buffer,
        k: &G::Buffer,
        v: &G::Buffer,
        scores: &G::Buffer,
        s_stride: usize,
        out: &G::Buffer,
        heads: Heads,
        n_past: usize,
        n_tok: usize,
        window: Window,
        branches: Option<(&G::Buffer, usize, usize)>,
        blocks: Option<&BlockChoice<'_, G::Buffer>>,
    ) {
        let Window { t_off, kv_off } = window;
        let Heads {
            n_head,
            n_head_kv,
            head_dim,
        } = heads;
        let n_pos = n_past + n_tok;
        let elems = |b: &G::Buffer| b.size() as usize / 4;
        assert!(n_head % n_head_kv == 0, "head grouping");
        assert!(
            head_dim % Self::ATTN_DIMS_PER_GROUP == 0,
            "head_dim must be a multiple of {}",
            Self::ATTN_DIMS_PER_GROUP
        );
        assert!(s_stride >= n_pos, "score stride smaller than the visible positions");
        let (rows, cached) = (t_off + n_tok, kv_off + n_pos);
        assert!(elems(q) >= rows * n_head * head_dim, "query buffer too small");
        assert!(elems(out) >= rows * n_head * head_dim, "attention output buffer too small");
        assert!(elems(k) >= cached * n_head_kv * head_dim, "key cache too small");
        assert!(elems(v) >= cached * n_head_kv * head_dim, "value cache too small");
        assert!(elems(scores) >= rows * n_head * s_stride, "score buffer too small");

        let params = AttnScoresParams {
            n_head: n_head as u32,
            n_head_kv: n_head_kv as u32,
            head_dim: head_dim as u32,
            n_past: n_past as u32,
            s_stride: s_stride as u32,
            scale: 1.0 / (head_dim as f32).sqrt(),
            base: branches.map_or(0, |(_, base, _)| base as u32),
            parents_at: branches.map_or(0, |(_, _, at)| at as u32),
            t_off: t_off as u32,
            kv_off: kv_off as u32,
            n_tok: n_tok as u32,
        };
        let tok_groups = n_tok.div_ceil(G::ATTN_TOKENS) as u32;
        assert!(branches.is_none_or(|(_, _, at)| at > 0), "parents at the start of the buffer");
        rec.dispatch(
            &self.attn_scores,
            // Without branches the last binding is not read.
            &[q, k, scores, branches.map_or(q, |(buffer, ..)| buffer)],
            &params,
            [(n_pos as u32).div_ceil(64), n_head as u32, tok_groups],
        );
        if let Some(b) = blocks {
            let n_blocks = b.branches.as_ref().map_or(n_pos / b.members, |br| br.n_blocks);
            assert!(b.stride >= n_blocks, "block score stride smaller than the visible blocks");
            assert!(elems(b.scores) >= rows * b.stride && elems(b.cuts) >= rows * 2, "block choice too small");
            let params = HideBlocksParams {
                n_head: n_head as u32,
                a_stride: s_stride as u32,
                s_stride: b.stride as u32,
                members: b.members as u32,
                n_past: n_past as u32,
                t_off: t_off as u32,
                n_blocks: b.branches.as_ref().map_or(0, |br| br.n_blocks as u32),
                base_blocks: b.branches.as_ref().map_or(0, |br| br.n_shared as u32),
                rows_at: b.branches.as_ref().map_or(0, |br| br.rows_at as u32),
            };
            let groups = [((n_blocks * b.members) as u32).div_ceil(64), n_head as u32, n_tok as u32];
            // Without branches the last binding is not read.
            let table = b.branches.as_ref().map_or(b.cuts, |br| br.table);
            rec.dispatch(&self.hide_blocks, &[scores, b.scores, b.cuts, table], &params, groups);
        }
        let params = AttnSoftmaxParams {
            n_head: n_head as u32,
            n_past: n_past as u32,
            s_stride: s_stride as u32,
            t_off: t_off as u32,
        };
        rec.dispatch(&self.attn_softmax, &[scores], &params, [n_head as u32, n_tok as u32, 1]);
        let params = AttnMixParams {
            n_head: n_head as u32,
            n_head_kv: n_head_kv as u32,
            head_dim: head_dim as u32,
            n_past: n_past as u32,
            s_stride: s_stride as u32,
            t_off: t_off as u32,
            kv_off: kv_off as u32,
            n_tok: n_tok as u32,
        };
        rec.dispatch(
            &self.attn_mix,
            &[scores, v, out],
            &params,
            [(n_head * head_dim / Self::ATTN_DIMS_PER_GROUP) as u32, tok_groups, 1],
        );
    }

    /// `act[t, e] = silu(up[t, e]) * up[t, n + e]` for contiguous rows.
    pub fn swiglu(&self, rec: &G::Recorder<'_>, up: &G::Buffer, act: &G::Buffer, n: usize, n_tok: usize) {
        assert!(up.size() as usize / 4 >= n_tok * 2 * n, "swiglu input too small");
        assert!(act.size() as usize / 4 >= n_tok * n, "swiglu output too small");
        let params = SwigluParams { n: n as u32 };
        rec.dispatch(&self.swiglu, &[up, act], &params, [(n as u32).div_ceil(64), n_tok as u32, 1]);
    }

    /// Normalise `n_groups` groups of `n` elements in each of `n_tok` rows, each group on
    /// its own. Groups start `x_group` elements apart in `x` and are written next to each
    /// other in `y`, which must be another buffer.
    ///
    /// With `weight`: `y = x / sqrt(mean(x^2) + eps) * weight`, the weight repeating over
    /// the row when it is shorter. Without: `y = x / sqrt(sum(x^2) + eps)`.
    #[allow(clippy::too_many_arguments)]
    pub fn norm_groups(
        &self,
        rec: &G::Recorder<'_>,
        x: Rows<'_, G::Buffer>,
        x_group: usize,
        weight: Option<&G::Buffer>,
        y: Rows<'_, G::Buffer>,
        n: usize,
        n_groups: usize,
        n_tok: usize,
        eps: f32,
    ) {
        if n == 0 || n_groups == 0 || n_tok == 0 {
            return;
        }
        assert!(x_group >= n, "norm_groups: groups overlap");
        assert!(!std::ptr::eq(x.buffer, y.buffer), "norm_groups: input and output must differ");
        x.check(n_tok, (n_groups - 1) * x_group + n, "norm_groups input");
        y.check(n_tok, n_groups * n, "norm_groups output");
        let w_len = weight.map_or(0, |w| w.size() as usize / 4);
        assert!(
            weight.is_none() || (w_len > 0 && w_len % n == 0 && (n_groups * n) % w_len == 0),
            "norm_groups: a weight of {w_len} elements does not fit {n_groups} groups of {n}"
        );
        let params = NormGroupsParams {
            n: n as u32,
            x_off: x.offset as u32,
            x_stride: x.stride as u32,
            x_group: x_group as u32,
            y_off: y.offset as u32,
            y_stride: y.stride as u32,
            w_len: w_len as u32,
            eps,
            l2: weight.is_none() as u32,
        };
        // The weight binding is never read without a weight; any buffer will do.
        let bound = weight.unwrap_or(x.buffer);
        rec.dispatch(&self.norm_groups, &[x.buffer, bound, y.buffer], &params, [n_groups as u32, n_tok as u32, 1]);
    }

    /// `dst *= sigmoid(src)`, or `dst *= silu(src)` with `silu`, for `n_groups` groups of
    /// `n` elements in each of `n_tok` rows. Groups are next to each other in `dst` and
    /// start `s_group` elements apart in `src`.
    #[allow(clippy::too_many_arguments)]
    pub fn gate(
        &self,
        rec: &G::Recorder<'_>,
        src: Rows<'_, G::Buffer>,
        s_group: usize,
        dst: Rows<'_, G::Buffer>,
        n: usize,
        n_groups: usize,
        n_tok: usize,
        silu: bool,
    ) {
        if n == 0 || n_groups == 0 || n_tok == 0 {
            return;
        }
        assert!(!std::ptr::eq(src.buffer, dst.buffer), "gate: source and destination must differ");
        src.check(n_tok, (n_groups - 1) * s_group + n, "gate source");
        dst.check(n_tok, n_groups * n, "gate destination");
        let params = GateParams {
            n: n as u32,
            n_groups: n_groups as u32,
            s_off: src.offset as u32,
            s_stride: src.stride as u32,
            s_group: s_group as u32,
            d_off: dst.offset as u32,
            d_stride: dst.stride as u32,
            silu: silu as u32,
        };
        rec.dispatch(
            &self.gate,
            &[src.buffer, dst.buffer],
            &params,
            [((n * n_groups) as u32).div_ceil(64), n_tok as u32, 1],
        );
    }

    /// Depthwise causal convolution over `n_tok` rows of `channels` inputs, then SiLU if
    /// `silu`: `y[t][c] = sum_k weight[k + c * kernel] * input[t - (kernel - 1 - k) * dilation][c]`.
    ///
    /// `history` holds, from element `h_off`, the `(kernel - 1) * dilation` input rows before `x`, oldest
    /// first; it is advanced past `x`, so the next call continues where this one ended.
    #[allow(clippy::too_many_arguments)]
    pub fn causal_conv(
        &self,
        rec: &G::Recorder<'_>,
        history: &G::Buffer,
        h_off: usize,
        x: Rows<'_, G::Buffer>,
        weight: &G::Buffer,
        y: Rows<'_, G::Buffer>,
        channels: usize,
        kernel: usize,
        dilation: usize,
        n_tok: usize,
        silu: bool,
    ) {
        if channels == 0 || n_tok == 0 {
            return;
        }
        let past = kernel.checked_sub(1).expect("causal_conv: empty kernel") * dilation;
        x.check(n_tok, channels, "causal_conv input");
        y.check(n_tok, channels, "causal_conv output");
        assert!(
            !std::ptr::eq(history, x.buffer) && !std::ptr::eq(history, y.buffer) && !std::ptr::eq(x.buffer, y.buffer),
            "causal_conv: history, input and output must be different buffers"
        );
        assert!((h_off + past * channels) as u64 * 4 <= history.size(), "causal_conv: history too small");
        assert!(weight.size() >= (kernel * channels) as u64 * 4, "causal_conv: weight too small");
        let params = ConvParams {
            channels: channels as u32,
            kernel: kernel as u32,
            h_off: h_off as u32,
            x_off: x.offset as u32,
            x_stride: x.stride as u32,
            y_off: y.offset as u32,
            y_stride: y.stride as u32,
            silu: silu as u32,
            dilation: dilation as u32,
        };
        rec.dispatch(
            &self.conv,
            &[history, x.buffer, weight, y.buffer],
            &params,
            [(channels as u32).div_ceil(64), n_tok as u32, 1],
        );

        // The history becomes the last `past` rows of [history | x]. Rows move one at a
        // time, towards the front, so no copy overlaps itself.
        let row = |i: usize| ((h_off + i * channels) * 4) as u64;
        let bytes = (channels * 4) as u64;
        let kept = past.saturating_sub(n_tok);
        for i in 0..kept {
            rec.copy(history, row(i + n_tok), history, row(i), bytes);
        }
        for i in kept..past {
            let token = n_tok - (past - i);
            rec.copy(x.buffer, ((x.offset + token * x.stride) * 4) as u64, history, row(i), bytes);
        }
    }

    /// The gated delta rule over `n_tok` tokens in order (see `shaders/delta.comp`).
    ///
    /// * `state`: from element `s_off` (a multiple of four, as `dim` is), `[n_v, dim, dim]`
    ///   memories, updated in place
    /// * `qk`: `[n_tok, 2 * n_k * dim]`, queries then keys
    /// * `v`: rows of `n_v * dim` values
    /// * `beta_alpha`: `[n_tok, 2 * n_v]`
    /// * `rates`: `[2 * n_v]`, the decay biases then the decay rates
    /// * `out`: `[n_tok, n_v * dim]`
    #[allow(clippy::too_many_arguments)]
    pub fn delta(
        &self,
        rec: &G::Recorder<'_>,
        state: &G::Buffer,
        s_off: usize,
        qk: &G::Buffer,
        v: Rows<'_, G::Buffer>,
        beta_alpha: &G::Buffer,
        rates: &G::Buffer,
        out: &G::Buffer,
        heads: DeltaHeads,
        n_tok: usize,
    ) {
        self.delta_from(rec, state, s_off, qk, v, beta_alpha, rates, out, heads, 0, n_tok);
    }

    /// [`Kernels::delta`] over the `n_tok` tokens from row `first` of `qk`, `v`,
    /// `beta_alpha` and `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn delta_from(
        &self,
        rec: &G::Recorder<'_>,
        state: &G::Buffer,
        s_off: usize,
        qk: &G::Buffer,
        v: Rows<'_, G::Buffer>,
        beta_alpha: &G::Buffer,
        rates: &G::Buffer,
        out: &G::Buffer,
        heads: DeltaHeads,
        first: usize,
        n_tok: usize,
    ) {
        let n_rows = first + n_tok;
        let DeltaHeads { dim, n_k, n_v } = heads;
        if n_tok == 0 || dim == 0 || n_v == 0 {
            return;
        }
        let elems = |b: &G::Buffer| b.size() as usize / 4;
        assert!(n_k > 0, "delta: no key heads");
        assert!(dim % 4 == 0 && s_off % 4 == 0, "delta: head width and state offset must be multiples of four");
        assert!(elems(state) >= s_off + n_v * dim * dim, "delta: state too small");
        assert!(elems(qk) >= n_rows * 2 * n_k * dim, "delta: query/key buffer too small");
        v.check(n_rows, n_v * dim, "delta values");
        assert!(elems(beta_alpha) >= n_rows * 2 * n_v, "delta: beta/alpha buffer too small");
        assert!(elems(rates) >= 2 * n_v, "delta: rates too small");
        assert!(elems(out) >= n_rows * n_v * dim, "delta: output too small");
        let others = [qk, v.buffer, beta_alpha, rates, out];
        assert!(!others.iter().any(|b| std::ptr::eq(*b, state)), "delta: the state must be a buffer of its own");
        assert!(!std::ptr::eq(out, qk) && !std::ptr::eq(out, v.buffer), "delta: output aliases an input");
        let params = DeltaParams {
            dim: dim as u32,
            n_k: n_k as u32,
            n_v: n_v as u32,
            n_tok: n_tok as u32,
            s_off: s_off as u32,
            v_off: v.offset as u32,
            v_stride: v.stride as u32,
            scale: 1.0 / (dim as f32).sqrt(),
            t_off: first as u32,
        };
        rec.dispatch(
            &self.delta,
            &[state, qk, v.buffer, beta_alpha, rates, out],
            &params,
            // Eight rows per workgroup (ROWS in the shader).
            [(dim as u32).div_ceil(8), n_v as u32, 1],
        );
    }

    /// Choose `n_used` of `n_expert` experts for each of `n_tok` tokens by their `scores`
    /// (`[n_tok, n_expert]`): their numbers go to `ids` and their shares of the output to
    /// `weights`, both `[n_tok, n_used]`.
    #[allow(clippy::too_many_arguments)]
    pub fn route(
        &self,
        rec: &G::Recorder<'_>,
        scores: &G::Buffer,
        ids: &G::Buffer,
        weights: &G::Buffer,
        n_expert: usize,
        n_used: usize,
        n_tok: usize,
    ) {
        assert!(0 < n_used && n_used <= n_expert.min(MAX_EXPERTS_USED), "route: {n_used} of {n_expert} experts");
        Rows::new(scores, 0, n_expert).check(n_tok, n_expert, "route scores");
        Rows::new(ids, 0, n_used).check(n_tok, n_used, "route ids");
        Rows::new(weights, 0, n_used).check(n_tok, n_used, "route weights");
        let params = RouteParams {
            n_expert: n_expert as u32,
            n_used: n_used as u32,
        };
        rec.dispatch(&self.route, &[scores, ids, weights], &params, [n_tok as u32, 1, 1]);
    }

    /// Prepare `order` (two integers per pair) for [`Kernels::matmul_experts`] with these
    /// `ids`, if that pays off on this device for a batch of `n_tok` tokens.
    pub fn share_experts<'a>(
        &self,
        rec: &G::Recorder<'_>,
        ids: &G::Buffer,
        order: &'a G::Buffer,
        n_pairs: usize,
        n_tok: usize,
    ) -> Option<&'a G::Buffer> {
        let kernel = self.share_experts.as_ref().filter(|_| G::SHARED_EXPERTS.is_some_and(|s| n_tok >= s.min_tokens))?;
        assert!(ids.size() >= n_pairs as u64 * 4 && order.size() >= n_pairs as u64 * 8, "share_experts: buffers too small");
        let params = ShareParams { n_pairs: n_pairs as u32 };
        rec.dispatch(kernel, &[ids, order], &params, [(n_pairs as u32).div_ceil(64), 1, 1]);
        Some(order)
    }

    /// `y[p] = W[ids[p]] x[p / x_pairs]` for `n_pairs` rows, where `w` is a stack of
    /// `n_expert` matrices of equal size. `order` is what [`Kernels::share_experts`] made of
    /// the same `ids`.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_experts(
        &self,
        rec: &G::Recorder<'_>,
        w: &Weight<G::Buffer>,
        n_expert: usize,
        ids: &G::Buffer,
        order: Option<&G::Buffer>,
        x: Rows<'_, G::Buffer>,
        x_pairs: usize,
        y: Rows<'_, G::Buffer>,
        n_pairs: usize,
    ) {
        assert!(n_expert > 0 && w.n_out % n_expert == 0, "matmul_experts: {} rows of {n_expert} experts", w.n_out);
        assert!(x.offset % 4 == 0 && x.stride % 4 == 0, "matmul input rows must start at multiples of four elements");
        let n_out = w.n_out / n_expert;
        x.check(n_pairs.div_ceil(x_pairs), w.n_in, "matmul_experts input");
        y.check(n_pairs, n_out, "matmul_experts output");
        assert!(ids.size() >= n_pairs as u64 * 4, "matmul_experts: too few ids");
        if n_pairs == 0 || n_out == 0 {
            return;
        }
        let shape = order.and(G::SHARED_EXPERTS).unwrap_or(G::MATMUL[0]);
        let row_groups = (n_out as u32).div_ceil(shape.rows * shape.sets);
        assert!(row_groups <= MATMUL_GROUPS_X, "matmul_experts: experts of {n_out} rows");
        let params = ExpertParams {
            matmul: MatmulParams {
                n_blocks: (w.n_in / w.layout.block_elems) as u32,
                n_out: n_out as u32,
                n_tok: n_pairs as u32,
                groups_x: row_groups,
                x_off: x.offset as u32,
                x_stride: x.stride as u32,
                y_off: y.offset as u32,
                y_stride: y.stride as u32,
                accumulate: 0,
            },
            n_expert: n_expert as u32,
            x_pairs: x_pairs as u32,
        };
        let groups = [row_groups, n_pairs as u32, 1];
        let name = w.layout.kernel;
        match order {
            Some(order) => rec.dispatch(&self.shared[name], &[&w.buffer, x.buffer, y.buffer, ids, order], &params, groups),
            None => rec.dispatch(&self.experts[name], &[&w.buffer, x.buffer, y.buffer, ids], &params, groups),
        }
    }

    /// `y[t] (+)= sum_j weights[t][j] * v[t][j]` for `n_tok` rows of `n` elements, `terms`
    /// of them to a sum. With `squash` the weights are the sigmoids of what the buffer holds.
    #[allow(clippy::too_many_arguments)]
    pub fn weighted_sum(
        &self,
        rec: &G::Recorder<'_>,
        v: &G::Buffer,
        weights: &G::Buffer,
        y: &G::Buffer,
        n: usize,
        terms: usize,
        n_tok: usize,
        squash: bool,
        accumulate: bool,
    ) {
        Rows::new(v, 0, terms * n).check(n_tok, terms * n, "weighted_sum input");
        Rows::new(weights, 0, terms).check(n_tok, terms, "weighted_sum weights");
        Rows::new(y, 0, n).check(n_tok, n, "weighted_sum output");
        let params = WeightedSumParams {
            n: n as u32,
            terms: terms as u32,
            squash: squash as u32,
            accumulate: accumulate as u32,
        };
        rec.dispatch(&self.weighted_sum, &[v, weights, y], &params, [(n as u32).div_ceil(64), n_tok as u32, 1]);
    }

    /// `y[t] = silu(x[t] * scale)` for `n_tok` rows of `n` elements.
    pub fn scaled_silu(&self, rec: &G::Recorder<'_>, x: Rows<'_, G::Buffer>, y: &G::Buffer, n: usize, scale: f32, n_tok: usize) {
        x.check(n_tok, n, "scaled_silu input");
        Rows::new(y, 0, n).check(n_tok, n, "scaled_silu output");
        let params = ScaledSiluParams {
            n: n as u32,
            x_off: x.offset as u32,
            x_stride: x.stride as u32,
            scale,
        };
        rec.dispatch(&self.scaled_silu, &[x.buffer, y], &params, [(n as u32).div_ceil(64), n_tok as u32, 1]);
    }

    /// The mean over the streams of `x * sigmoid(gates)`, both `[n_tok, n_streams, n]`, into
    /// the contiguous rows `y`.
    #[allow(clippy::too_many_arguments)]
    pub fn read_streams(
        &self,
        rec: &G::Recorder<'_>,
        x: &G::Buffer,
        gates: &G::Buffer,
        y: Rows<'_, G::Buffer>,
        n: usize,
        n_streams: usize,
        n_tok: usize,
    ) {
        assert!(y.stride == n, "read_streams rows must be contiguous");
        for b in [x, gates] {
            Rows::new(b, 0, n_streams * n).check(n_tok, n_streams * n, "read_streams input");
        }
        y.check(n_tok, n, "read_streams output");
        let params = ReadStreamsParams {
            n: n as u32,
            n_streams: n_streams as u32,
            y_off: y.offset as u32,
        };
        rec.dispatch(&self.read_streams, &[x, gates, y.buffer], &params, [(n as u32).div_ceil(64), n_tok as u32, 1]);
    }

    /// Add `block` (`[n_tok, n]`) to each stream of `x` (`[n_tok, n_streams, n]`), weighted
    /// with `2 * sigmoid(inject / n_streams)`, where rows of `inject` have one per stream.
    #[allow(clippy::too_many_arguments)]
    pub fn write_streams(
        &self,
        rec: &G::Recorder<'_>,
        block: &G::Buffer,
        inject: Rows<'_, G::Buffer>,
        x: &G::Buffer,
        n: usize,
        n_streams: usize,
        n_tok: usize,
    ) {
        Rows::new(block, 0, n).check(n_tok, n, "write_streams input");
        inject.check(n_tok, n_streams, "write_streams weights");
        Rows::new(x, 0, n_streams * n).check(n_tok, n_streams * n, "write_streams output");
        let params = WriteStreamsParams {
            n: n as u32,
            n_streams: n_streams as u32,
            i_off: inject.offset as u32,
            i_stride: inject.stride as u32,
        };
        let groups = [((n_streams * n) as u32).div_ceil(64), n_tok as u32, 1];
        rec.dispatch(&self.write_streams, &[block, inject.buffer, x], &params, groups);
    }

    /// `y[t][s] = values[t] * g`, where the gate `g` says how well `queries[t][s]` matches
    /// `keys[t][s]` (see `shaders/match_gate.comp`). Streams are `n` elements wide.
    #[allow(clippy::too_many_arguments)]
    pub fn match_gate(
        &self,
        rec: &G::Recorder<'_>,
        keys: &G::Buffer,
        queries: &G::Buffer,
        values: &G::Buffer,
        y: &G::Buffer,
        n: usize,
        n_streams: usize,
        n_tok: usize,
    ) {
        for b in [keys, queries, y] {
            Rows::new(b, 0, n_streams * n).check(n_tok, n_streams * n, "match_gate streams");
        }
        Rows::new(values, 0, n).check(n_tok, n, "match_gate values");
        let params = MatchGateParams {
            n: n as u32,
            n_streams: n_streams as u32,
        };
        rec.dispatch(&self.match_gate, &[keys, queries, values, y], &params, [n_streams as u32, n_tok as u32, 1]);
    }

    /// `y += x` for the first `n` elements.
    pub fn add(&self, rec: &G::Recorder<'_>, x: &G::Buffer, y: &G::Buffer, n: usize) {
        assert!(x.size() >= n as u64 * 4 && y.size() >= n as u64 * 4, "add: buffers too small");
        rec.dispatch(&self.add, &[x, y], &AddParams { n: n as u32 }, [(n as u32).div_ceil(64), 1, 1]);
    }

    /// The mean of every `members` rows of `keys`, from row `first`, into the `n_blocks`
    /// first rows of `y`. Rows are `dim` wide.
    #[allow(clippy::too_many_arguments)]
    pub fn pool(&self, rec: &G::Recorder<'_>, keys: &G::Buffer, first: usize, members: usize, y: &G::Buffer, dim: usize, n_blocks: usize) {
        Rows::new(keys, first * dim, dim).check(n_blocks * members, dim, "pool input");
        Rows::new(y, 0, dim).check(n_blocks, dim, "pool output");
        let params = PoolParams {
            dim: dim as u32,
            members: members as u32,
            first: first as u32,
            listed_at: 0,
        };
        // Without a list the last binding is not read.
        rec.dispatch(&self.pool, &[keys, y, keys], &params, [(dim as u32).div_ceil(64), n_blocks as u32, 1]);
    }

    /// [`Kernels::pool`] for the blocks of branches (see [`BranchBlocks`]) from number `block`
    /// on, whose positions are the rows of `keys` from `first`.
    #[allow(clippy::too_many_arguments)]
    pub fn pool_listed(
        &self,
        rec: &G::Recorder<'_>,
        keys: &G::Buffer,
        first: usize,
        members: usize,
        blocks: &BranchBlocks<'_, G::Buffer>,
        block: usize,
        y: &G::Buffer,
        dim: usize,
        n_blocks: usize,
    ) {
        Rows::new(y, 0, dim).check(n_blocks, dim, "pool output");
        // After the number of the branch.
        let listed_at = blocks.rows_at + block * (members + 1) + 1;
        assert!(blocks.table.size() as usize / 4 >= listed_at + n_blocks * (members + 1) - 1, "pool: the list is too short");
        let params = PoolParams {
            dim: dim as u32,
            members: members as u32,
            first: first as u32,
            listed_at: listed_at as u32,
        };
        rec.dispatch(&self.pool, &[keys, y, blocks.table], &params, [(dim as u32).div_ceil(64), n_blocks as u32, 1]);
    }

    /// Score the complete blocks for the `n_tok` tokens at positions `n_past..` and choose
    /// the best for each, into the buffers of `to`.
    ///
    /// * `q`: `[token, n_head, dim]`, of which the tokens are the rows from `window.t_off`
    ///   (also in `to`)
    /// * `keys`: `[block, dim]`, of which the blocks are the rows from `window.kv_off`
    ///
    /// The tokens of branches (`to.branches`) choose from the shared blocks and those of their
    /// own branch and its parent.
    #[allow(clippy::too_many_arguments)]
    pub fn choose_blocks(
        &self,
        rec: &G::Recorder<'_>,
        q: &G::Buffer,
        keys: &G::Buffer,
        to: &BlockChoice<'_, G::Buffer>,
        n_head: usize,
        dim: usize,
        n_past: usize,
        n_tok: usize,
        window: Window,
    ) {
        let branches = to.branches.as_ref();
        let n_blocks = branches.map_or((n_past + n_tok) / to.members, |br| br.n_blocks);
        assert!(branches.is_none_or(|br| br.rows_at > 0), "choose_blocks: blocks at the start of the table");
        let rows = window.t_off + n_tok;
        let elems = |b: &G::Buffer| b.size() as usize / 4;
        assert!(dim % 4 == 0 && to.budget > 0 && to.stride >= n_blocks, "choose_blocks: invalid geometry");
        assert!(elems(q) >= rows * n_head * dim, "choose_blocks: query buffer too small");
        assert!(elems(keys) >= (window.kv_off + n_blocks) * dim, "choose_blocks: key buffer too small");
        assert!(elems(to.scores) >= rows * to.stride && elems(to.cuts) >= rows * 2, "choose_blocks: output too small");
        let params = BlockScoresParams {
            n_head: n_head as u32,
            dim: dim as u32,
            s_stride: to.stride as u32,
            n_blocks: n_blocks as u32,
            t_off: window.t_off as u32,
            b_off: window.kv_off as u32,
            base_blocks: branches.map_or(0, |br| br.n_shared as u32),
            rows_at: branches.map_or(0, |br| br.rows_at as u32),
            members: to.members as u32,
            n_past: n_past as u32,
            own_at: branches.map_or(0, |br| br.own_at as u32),
            parents_at: branches.map_or(0, |br| br.parents_at as u32),
        };
        let groups = [(n_blocks as u32).div_ceil(64), n_tok as u32, 1];
        // Without branches the last binding is not read.
        let table = branches.map_or(q, |br| br.table);
        rec.dispatch(&self.block_scores, &[q, keys, to.scores, table], &params, groups);
        let params = BlockCutParams {
            s_stride: to.stride as u32,
            members: to.members as u32,
            n_past: n_past as u32,
            budget: to.budget as u32,
            t_off: window.t_off as u32,
            n_blocks: branches.map_or(0, |br| br.n_blocks as u32),
        };
        rec.dispatch(&self.block_cut, &[to.scores, to.cuts], &params, [n_tok as u32, 1, 1]);
    }
}
