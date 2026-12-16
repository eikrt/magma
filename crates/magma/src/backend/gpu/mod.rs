//! The GPU backend: a model's layers, caches and slots on any [`Device`], which is to say on
//! Vulkan ([`super::vk`]) or Metal ([`super::metal`]).

mod device;
mod ops;

use std::ops::Range;
use std::sync::Arc;

use rayon::prelude::*;

use crate::backend::cpu::ops as cpu_ops;
use crate::backend::cpu::ngram_embeddings;
use crate::backend::branches::Branches;
use crate::backend::{Backend, BranchToken, FrontStage, LastStage, MultiBackend, Work, check_branch_args, check_eval_args, new_branches};
use crate::error::{Error, Result};
use crate::gguf::{GgmlType, TensorInfo};
use crate::model::{Ffn, HyperMix, Linear, Mixer, Model, Pre, RopeKind};
use crate::quant::gpu::GpuLayout;
use crate::tokenizer::TokenId;

pub(crate) use device::KernelTimes;
pub use device::{CommandRunner, Commands, Device, GpuBuffer, GpuOptions, MatmulShape, Placement};
pub use ops::{BlockChoice, BranchBlocks, DeltaHeads, Heads, Kernels, MAX_EXPERTS_USED, Rows, Uploader, Weight, Window};

/// Tokens evaluated per submission during prompt processing.
const MAX_BATCH: usize = 32;

/// Guessed tokens that can be checked along with a certain one in one submission.
const MAX_DRAFT: usize = 7;

/// Branch tokens whose logits one call returns.
const MAX_BRANCHES: usize = 16;

/// Blocks of sparse attention per slot beyond those that fill its context: where branches part
/// in the middle of a block, each of them completes one of its own with the same shared
/// positions. This is enough for 85 branches (blocks of four, three of them shared, at worst).
const SPARE_BLOCKS: usize = 64;

/// Tokens whose logits can be read after one submission: any of a batch, which holds the
/// tokens of several slots, each wanting the logits after a few of its own.
const MAX_ROWS: usize = MAX_BATCH;

/// `[position][pair][cos, sin]` rotation table, scaled by `scale`.
pub fn rope_table(rope: &cpu_ops::Rope, n_positions: usize) -> Vec<f32> {
    let half = rope.n_rot / 2;
    let mut table = vec![0f32; n_positions * half * 2];
    table.par_chunks_mut(half * 2).enumerate().for_each(|(pos, row)| {
        for (j, cs) in row.chunks_exact_mut(2).enumerate() {
            let (sin, cos) = (pos as f32 * rope.inv_freq[j]).sin_cos();
            cs[0] = cos * rope.scale;
            cs[1] = sin * rope.scale;
        }
    });
    table
}

/// A linear layer in video memory whose output starts at `column` of its destination rows.
struct Part<B> {
    weight: Weight<B>,
    bias: Option<B>,
    column: usize,
}

/// Scores blocks of earlier positions, so that attention only reads the best ones.
struct Indexer<B> {
    q_proj: Part<B>,
    k_proj: Part<B>,
    q_norm: B,
    k_norm: B,
    /// `[n_ctx, dim]` per slot: the key of every position as it was projected.
    keys: B,
    /// `[block_rows, dim]` per slot: the mean key of every complete block, normalised and
    /// rotated to the block's first position. Those of branches follow the shared ones.
    pooled: B,
}

/// What mixes information between positions in a block.
enum MixerState<B> {
    Attention {
        /// Fills `[q | k | v]`, where with `gated` each query head is `[query | gate]`.
        qkv: Vec<Part<B>>,
        /// The output is multiplied by the sigmoid of the gates.
        gated: bool,
        /// Per-head norm weights of queries and keys.
        q_norm: Option<B>,
        k_norm: Option<B>,
        output: Part<B>,
        /// `[n_ctx, kv_dim]`
        k: B,
        v: B,
        indexer: Option<Indexer<B>>,
    },
    Delta {
        /// Fills `[q | k | v | z]`.
        qkvz: Vec<Part<B>>,
        /// Fills `[beta | alpha]`.
        beta_alpha: Vec<Part<B>>,
        /// `[kernel, conv_dim]` taps of the convolution over `[q | k | v]`.
        conv: B,
        /// `[decay bias | decay rate]`, one of each per value head.
        rates: B,
        /// `[head_dim]`
        norm: B,
        output: Part<B>,
        /// Where this layer's state starts in the recurrent buffer, in elements: the
        /// memories of the value heads, then the convolution's history.
        state: usize,
    },
}

/// What turns the residual into the input of a block.
enum PreState<B> {
    /// RMS norm with this weight.
    Norm(B),
    /// A mixer that reads from several residual streams.
    Hyper {
        /// `[n_streams * n_embd]`
        norm: B,
        /// Fills `[low rank | inject]`.
        down: Vec<Part<B>>,
        rank: usize,
        /// Weights per stream for the output of the block; none in the output head.
        n_inject: usize,
        up: Part<B>,
    },
}

/// The expert that every token passes through.
struct SharedExpert<B> {
    /// One row: scores how much of its output a token takes.
    gate_inp: Weight<B>,
    gate_up: Vec<Part<B>>,
    down: Part<B>,
}

enum FfnState<B> {
    Dense {
        /// Fills `[gate | up]`.
        gate_up: Vec<Part<B>>,
        down: Part<B>,
    },
    Moe {
        router: Part<B>,
        /// The matrices of all experts, one below the other.
        gate: Weight<B>,
        up: Weight<B>,
        down: Weight<B>,
        shared: Option<SharedExpert<B>>,
    },
}

/// Adds what the embeddings of a token's n-grams say to the residual streams.
struct Ngrams<B> {
    key: Part<B>,
    value: Part<B>,
    norm_key: B,
    norm_query: B,
    norm_conv: B,
    conv: B,
    /// Where the convolution's history starts in the recurrent buffer, in elements.
    state: usize,
}

struct Layer<B> {
    ngrams: Option<Ngrams<B>>,
    attn_pre: PreState<B>,
    mixer: MixerState<B>,
    ffn_pre: PreState<B>,
    ffn: FfnState<B>,
}

/// Activation buffers, each sized for `MAX_BATCH` tokens.
struct Scratch<B> {
    /// Host-visible staging for input embeddings.
    embd: B,
    /// Residual `[n_streams, n_embd]`.
    x: B,
    /// Normalised activations `[n_embd]`.
    h: B,
    /// Projections of the mixer: `[q | k | v]` or `[q | k | v | z]`.
    qkv: B,
    /// Queries and keys after their norm, before rotation.
    normed: B,
    q: B,
    /// Output of the mixer before its output projection.
    attn: B,
    /// Delta layers: `[beta | alpha]`, `[q | k | v]` after the convolution, normalised
    /// `[q | k]`, and what was read from the memories.
    beta_alpha: B,
    conv: B,
    qk: B,
    read: B,
    /// Feed-forward blocks: `[gate | up]` and their product, for every expert of a token.
    up: B,
    act: B,
    /// Expert models: the router's scores, the experts it chooses, those sorted, their
    /// weights, what they say (`[n_used, n_embd]`), and the weight of the shared expert.
    routed: B,
    experts: B,
    expert_order: B,
    expert_weights: B,
    expert_out: B,
    shared_gate: B,
    /// Models with several residual streams: the streams after their norm, `[low rank |
    /// inject]`, the low-rank part after SiLU, the gates of the streams, and the output of a
    /// block before it goes to the streams.
    streams: B,
    low: B,
    low_act: B,
    stream_gates: B,
    block: B,
    /// N-gram embeddings (host-visible), and their keys, values, normalised keys, gated
    /// values and those after the convolution.
    ngrams: B,
    ngram_key: B,
    ngram_value: B,
    ngram_keyed: B,
    ngram_gated: B,
    ngram_conv: B,
    /// Sparse attention: queries, the scores of all blocks, and which of them to keep.
    index_q: B,
    block_scores: B,
    block_cuts: B,
    /// Attention scores `[n_head, n_ctx]` per token.
    scores: B,
    /// Host-visible integers: the branch of each of the cached positions of all slots, then
    /// the parent and the position of each token of a batch, then the first positions of the
    /// blocks that a batch completes, then with sparse attention the branch and the positions
    /// of every block of all slots (see [`BranchBlocks`]).
    branches: B,
    /// Host-visible logits `[n_vocab]` for up to `MAX_ROWS` tokens (one element without the
    /// output head).
    logits: B,
    /// Host-visible residual after the last layer (one element with the output head).
    hidden: B,
}

/// The state of all recurrent layers, which cannot be cut back to an earlier position the
/// way a key/value cache can: it is saved at chosen positions instead.
struct Recurrent<B> {
    /// Empty (one element) for models without recurrent layers.
    state: B,
    /// Elements in use.
    len: usize,
    /// `(position, state there)`, oldest first.
    checkpoints: Vec<(usize, B)>,
    /// A change of `state` to make before the next evaluation.
    pending: Option<Restore>,
}

#[derive(Clone, Copy)]
enum Restore {
    /// To the state before the first token.
    Zero,
    /// To the checkpoint with this index.
    Checkpoint(usize),
}

impl<B> Recurrent<B> {
    fn restore<G: Device<Buffer = B>>(&self, rec: &G::Recorder<'_>) {
        let bytes = self.len as u64 * 4;
        match self.pending {
            None => {}
            Some(Restore::Zero) => rec.zero(&self.state, 0, bytes),
            Some(Restore::Checkpoint(i)) => rec.copy(&self.checkpoints[i].1, 0, &self.state, 0, bytes),
        }
    }
}

/// One sequence of a backend with several: its part of the key/value caches, its
/// recurrent state, and the states of its branches.
struct Slot<B> {
    /// Its first position in the key/value caches and in the branch of every position.
    start: usize,
    n_past: usize,
    /// The cached tokens, for n-gram embeddings, if this part of the model has them. Those
    /// from `n_past` on are no longer valid.
    tokens: Vec<TokenId>,
    recurrent: Recurrent<B>,
    /// The recurrent state of every branch, laid out like the shared one, of which it
    /// started as a copy (or of its parent's). Empty for models without recurrent layers.
    branch_states: Vec<(u32, B)>,
    /// The sequences of its branches, for sparse attention and n-gram embeddings.
    branches: Option<Branches>,
}

/// The blocks of positions that a slot's work completes.
struct Completed {
    /// Their numbers.
    blocks: Range<usize>,
    /// Where their first positions are listed.
    starts_at: usize,
    /// The most complete blocks that one of the tokens sees.
    most: usize,
    /// For branches, how many blocks they share.
    shared: Option<usize>,
}

/// A slot's work in a step, where it is in the batch.
struct Group<'a> {
    slot: usize,
    /// Its first token's row in the batch.
    first: usize,
    count: usize,
    n_out: usize,
    /// The slot's cached positions before the step and where they start.
    n_past: usize,
    start: usize,
    /// The base of its branches.
    base: Option<usize>,
    tokens: Option<&'a [BranchToken]>,
}

/// The part of a model that a backend holds: some of its layers, and the output head or not.
/// The stages of a model, each on its own device, evaluate a step in turn: the first starts
/// from the tokens and each other one from the residual of the one before it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stage {
    pub layers: Range<usize>,
    pub head: bool,
}

pub struct GpuBackend<G: Device> {
    // Field order is drop order: everything that owns GPU objects goes before `gpu`'s last
    // reference is released (each object also holds on to the device itself).
    runner: G::Runner,
    kernels: Kernels<G>,
    layers: Vec<Layer<G::Buffer>>,
    /// The output norm and projection, if this is the last stage.
    head: Option<(PreState<G::Buffer>, Part<G::Buffer>)>,
    rope_table: G::Buffer,
    /// The rotation of the keys and queries that score blocks of positions.
    index_rope: Option<G::Buffer>,
    scratch: Scratch<G::Buffer>,
    slots: Vec<Slot<G::Buffer>>,
    gpu: Arc<G>,
    model: Arc<Model>,
    stage: Stage,
    /// Positions per block of sparse attention layers; one without such layers.
    block: usize,
    /// Rows for blocks per slot.
    block_rows: usize,
    /// Positions per slot.
    n_ctx: usize,
    device_bytes: u64,
    /// Host time spent looking up embeddings and reading back logits.
    host_time: [std::time::Duration; 2],
}

/// Positions per block in the sparse attention layers of `model`, if it has any.
fn index_block(model: &Model) -> Option<usize> {
    model.tensors.layers.iter().find_map(|l| match &l.mixer {
        Mixer::Attention(a) => a.indexer.as_ref().map(|i| i.block),
        Mixer::Delta(_) => None,
    })
}

/// Puts a model's tensors in video memory.
struct Loader<'a, G: Device> {
    gpu: &'a Arc<G>,
    runner: &'a mut G::Runner,
    uploader: Uploader<G>,
    model: &'a Model,
    /// Video memory used so far.
    bytes: u64,
}

impl<G: Device> Loader<'_, G> {
    /// An uninitialised buffer of `elems` elements.
    fn device(&mut self, elems: usize) -> Result<G::Buffer> {
        let b = self.gpu.buffer(elems.max(1) as u64 * 4, Placement::Device)?;
        self.bytes += b.size();
        Ok(b)
    }

    fn numbers(&mut self, data: &[f32]) -> Result<G::Buffer> {
        let b = self.uploader.buffer_f32(self.gpu, self.runner, data)?;
        self.bytes += b.size();
        Ok(b)
    }

    /// A small tensor that is read as plain numbers.
    fn tensor(&mut self, t: &TensorInfo, len: usize) -> Result<G::Buffer> {
        let data = self.model.tensor_f32(t)?;
        if data.len() != len {
            return Err(Error::InvalidModel(format!("tensor `{}` has {} elements instead of {len}", t.name, data.len())));
        }
        self.numbers(&data)
    }

    /// A matrix, or a stack of them as one with all their rows.
    fn weight(&mut self, t: &TensorInfo) -> Result<Weight<G::Buffer>> {
        let n_in = t.dims[0] as usize;
        let n_out = t.dims[1..].iter().product::<u64>() as usize;
        let data = self.model.gguf.tensor_data(t)?;
        let weight = Weight::upload(self.gpu, self.runner, &mut self.uploader, t.ty, data, n_in, n_out).map_err(|e| match e {
            Error::Unsupported(m) => Error::Unsupported(format!("tensor `{}`: {m}", t.name)),
            other => other,
        })?;
        self.model.gguf.release(t);
        self.bytes += weight.buffer.size();
        Ok(weight)
    }

    fn part(&mut self, l: &Linear, column: usize) -> Result<Part<G::Buffer>> {
        let weight = self.weight(&l.weight)?;
        let bias = match &l.bias {
            Some(b) => Some(self.tensor(b, l.n_out())?),
            None => None,
        };
        Ok(Part { weight, bias, column })
    }

    fn parts(&mut self, layers: Vec<(&Linear, usize)>) -> Result<Vec<Part<G::Buffer>>> {
        layers.into_iter().map(|(l, column)| self.part(l, column)).collect()
    }

    fn pre(&mut self, pre: &Pre) -> Result<PreState<G::Buffer>> {
        let c = &self.model.config;
        Ok(match pre {
            Pre::Norm(t) => PreState::Norm(self.tensor(t, c.n_embd)?),
            Pre::Hyper(h) => PreState::Hyper {
                norm: self.tensor(&h.norm, c.residual_dim())?,
                down: self.parts(h.down_parts())?,
                rank: h.low_rank(),
                n_inject: h.n_inject,
                up: self.part(&h.up, 0)?,
            },
        })
    }

    fn ffn(&mut self, ffn: &Ffn) -> Result<FfnState<G::Buffer>> {
        Ok(match ffn {
            Ffn::Dense { proj, down } => FfnState::Dense {
                gate_up: self.parts(proj.parts())?,
                down: self.part(down, 0)?,
            },
            Ffn::Moe(t) => FfnState::Moe {
                router: self.part(&t.router, 0)?,
                gate: self.weight(&t.gate)?,
                up: self.weight(&t.up)?,
                down: self.weight(&t.down)?,
                shared: match &t.shared {
                    Some(s) => Some(SharedExpert {
                        gate_inp: {
                            let row = self.model.tensor_f32(&s.gate_inp)?;
                            let (data, n_in) = (bytemuck::cast_slice(&row), row.len());
                            let w = Weight::upload(self.gpu, self.runner, &mut self.uploader, GgmlType::F32, data, n_in, 1)?;
                            self.bytes += w.buffer.size();
                            w
                        },
                        gate_up: self.parts(s.proj.parts())?,
                        down: self.part(&s.down, 0)?,
                    }),
                    None => None,
                },
            },
        })
    }
}

/// The bytes that a tensor takes in video memory as a [`Weight`].
fn gpu_bytes(t: &TensorInfo) -> u64 {
    GpuLayout::of(t.ty).map_or(0, |l| t.n_elements() / l.block_elems as u64 * l.block_bytes() as u64)
}

fn unsupported<G: Device>(what: &str) -> Error {
    Error::Unsupported(format!("{what} on the {} backend (use the CPU backend)", G::TITLE))
}

impl<G: Device> GpuBackend<G> {
    pub fn new(model: Arc<Model>, n_ctx: usize, options: &GpuOptions) -> Result<Self> {
        Self::with_slots(model, n_ctx, 1, options)
    }

    /// A backend with `n_slots` sequences of `n_ctx` positions each (see [`MultiBackend`]);
    /// as a [`Backend`] it uses the first.
    pub fn with_slots(model: Arc<Model>, n_ctx: usize, n_slots: usize, options: &GpuOptions) -> Result<Self> {
        let stage = Stage {
            layers: 0..model.config.n_layer,
            head: true,
        };
        Self::with_stage(model, n_ctx, n_slots, stage, options)
    }

    /// Fails if this backend cannot run `model`.
    pub fn check_model(model: &Model) -> Result<()> {
        let c = &model.config;
        let block = index_block(model);
        for l in &model.tensors.layers {
            if let Mixer::Attention(a) = &l.mixer {
                // Gated queries are unpacked by their norm.
                if a.gated && a.q_norm.is_none() {
                    return Err(unsupported::<G>("gated attention without a norm of the queries"));
                }
                if a.indexer.as_ref().is_some_and(|i| Some(i.block) != block) {
                    return Err(unsupported::<G>("sparse attention over blocks of different sizes"));
                }
            }
            if l.ple.is_some() && (model.tensors.ple_table.is_none() || c.ple.is_none()) {
                return Err(Error::InvalidModel("n-gram embedding layer without its table".into()));
            }
        }
        if let Some(m) = c.moe.as_ref().filter(|m| m.n_used > MAX_EXPERTS_USED) {
            return Err(unsupported::<G>(&format!("{} experts per token", m.n_used)));
        }
        if c.sparse.as_ref().is_some_and(|s| c.rope.n_rot > s.head_dim) {
            return Err(Error::Unsupported("sparse attention keys narrower than the rotation".into()));
        }
        // The kernels read activations four at a time and mix attention values in groups.
        let widths = [
            c.n_embd,
            c.n_ff,
            c.delta.as_ref().map_or(0, |d| d.head_dim),
            c.moe.as_ref().map_or(0, |m| m.n_ff),
            c.moe.as_ref().map_or(0, |m| m.n_ff_shared),
            c.hyper.as_ref().map_or(0, |h| h.low_rank),
            c.sparse.as_ref().map_or(0, |s| s.head_dim),
            c.ple.as_ref().map_or(0, |p| p.width()),
        ];
        if widths.iter().any(|w| w % 4 != 0) || c.head_dim % Kernels::<G>::ATTN_DIMS_PER_GROUP != 0 {
            return Err(Error::Unsupported(format!(
                "the {} backend needs layer widths that are multiples of 4 and a head dimension \
                 that is a multiple of {} (model has widths {widths:?}, head_dim {})",
                G::TITLE,
                Kernels::<G>::ATTN_DIMS_PER_GROUP,
                c.head_dim
            )));
        }
        Ok(())
    }

    /// [`GpuBackend::with_slots`] for a part of the model. One without the output head gives
    /// no logits and is only of use as a [`FrontStage`]; one that does not start at the first
    /// layer needs the residual of the stage before it (see [`LastStage`]).
    pub fn with_stage(model: Arc<Model>, n_ctx: usize, n_slots: usize, stage: Stage, options: &GpuOptions) -> Result<Self> {
        let c = &model.config;
        if n_slots == 0 {
            return Err(Error::InvalidInput("a backend needs at least one slot".into()));
        }
        if stage.layers.start > stage.layers.end || stage.layers.end > c.n_layer || stage.head && stage.layers.end != c.n_layer {
            return Err(Error::InvalidInput(format!("{stage:?} is not a part of a model of {} layers", c.n_layer)));
        }
        // Refuse what cannot run before touching the device.
        Self::check_model(&model)?;
        let tensors = &model.tensors.layers[stage.layers.clone()];
        let delta = c.delta.as_ref();

        let gpu = Arc::new(G::new(options)?);
        let n_ctx = n_ctx.clamp(1, c.n_ctx_train);
        let (q_dim, kv_dim, residual) = (c.q_dim(), c.kv_dim(), c.residual_dim());
        // Say that a model is too large before spending the time to load most of it.
        if let Some(limit) = gpu.memory_limit() {
            let mut needed = 0;
            for l in tensors {
                needed += l.tensors().into_iter().map(gpu_bytes).sum::<u64>();
                if matches!(l.mixer, Mixer::Attention(_)) {
                    needed += (n_slots * n_ctx * kv_dim * 2 * 4) as u64;
                }
            }
            needed += if stage.head { gpu_bytes(&model.tensors.output.weight) } else { 0 };
            if needed > limit {
                let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
                return Err(Error::Gpu(format!(
                    "layers {}..{} of this model take {:.1} GiB with {n_slots} x {n_ctx} positions, and {} lets a \
                     program use {:.1} GiB; a smaller quantization, the CPU backend or a worker on another machine can help",
                    stage.layers.start,
                    stage.layers.end,
                    gib(needed),
                    gpu.name(),
                    gib(limit)
                )));
            }
        }
        let kernels = Kernels::new(&gpu)?;
        let mut runner = gpu.runner()?;
        let mut loader = Loader::<G> {
            gpu: &gpu,
            runner: &mut runner,
            uploader: Uploader::new(),
            model: &model,
            bytes: 0,
        };

        let block = index_block(&model).unwrap_or(1);
        let block_rows = n_ctx / block + SPARE_BLOCKS;
        let mut layers = Vec::with_capacity(tensors.len());
        let mut recurrent_len = 0;
        for l in tensors {
            let ngrams = match (&l.ple, &c.ple) {
                (Some(t), Some(p)) => {
                    let state = recurrent_len;
                    recurrent_len += p.conv_history() * residual;
                    Some(Ngrams {
                        key: loader.part(&t.key, 0)?,
                        value: loader.part(&t.value, 0)?,
                        norm_key: loader.tensor(&t.norm_key, residual)?,
                        norm_query: loader.tensor(&t.norm_query, residual)?,
                        norm_conv: loader.tensor(&t.norm_conv, residual)?,
                        conv: loader.tensor(&t.conv, p.conv_kernel * residual)?,
                        state,
                    })
                }
                _ => None,
            };
            let mixer = match &l.mixer {
                Mixer::Attention(a) => MixerState::Attention {
                    qkv: loader.parts(a.qkv_parts())?,
                    gated: a.gated,
                    q_norm: a.q_norm.as_ref().map(|t| loader.tensor(t, c.head_dim)).transpose()?,
                    k_norm: a.k_norm.as_ref().map(|t| loader.tensor(t, c.head_dim)).transpose()?,
                    output: loader.part(&a.output, 0)?,
                    k: loader.device(n_slots * n_ctx * kv_dim)?,
                    v: loader.device(n_slots * n_ctx * kv_dim)?,
                    indexer: match (&a.indexer, &c.sparse) {
                        (Some(i), Some(sp)) => Some(Indexer {
                            q_proj: loader.part(&i.q_proj, 0)?,
                            k_proj: loader.part(&i.k_proj, 0)?,
                            q_norm: loader.tensor(&i.q_norm, sp.head_dim)?,
                            k_norm: loader.tensor(&i.k_norm, sp.head_dim)?,
                            keys: loader.device(n_slots * n_ctx * sp.head_dim)?,
                            pooled: loader.device(n_slots * block_rows * sp.head_dim)?,
                        }),
                        _ => None,
                    },
                },
                Mixer::Delta(t) => {
                    let d = delta.ok_or_else(|| Error::InvalidModel("a recurrent layer without its parameters".into()))?;
                    let state = recurrent_len;
                    recurrent_len += d.state_len() + (d.conv_kernel - 1) * d.conv_dim();
                    let mut rates = model.tensor_f32(&t.dt_bias)?;
                    rates.extend(model.tensor_f32(&t.a)?);
                    if rates.len() != 2 * d.n_v_heads {
                        return Err(Error::InvalidModel(format!("tensor `{}`: unexpected size", t.dt_bias.name)));
                    }
                    MixerState::Delta {
                        qkvz: loader.parts(t.qkvz_parts())?,
                        beta_alpha: loader.parts(t.beta_alpha_parts())?,
                        conv: loader.tensor(&t.conv, d.conv_kernel * d.conv_dim())?,
                        rates: loader.numbers(&rates)?,
                        norm: loader.tensor(&t.norm, d.head_dim)?,
                        output: loader.part(&t.output, 0)?,
                        state,
                    }
                }
            };
            layers.push(Layer {
                ngrams,
                attn_pre: loader.pre(&l.attn_pre)?,
                mixer,
                ffn_pre: loader.pre(&l.ffn_pre)?,
                ffn: loader.ffn(&l.ffn)?,
            });
        }
        let head = match stage.head {
            true => Some((loader.pre(&model.tensors.output_pre)?, loader.part(&model.tensors.output, 0)?)),
            false => None,
        };

        let (kind, n_rot, freq_base) = (c.rope.kind, c.rope.n_rot, c.rope.freq_base);
        let rope = cpu_ops::Rope::new(kind, c.head_dim, n_rot, freq_base, c.rope.attn_factor, &model.rope_factors(n_ctx)?);
        let rope_table = loader.numbers(&self::rope_table(&rope, n_ctx))?;
        // As on the CPU: always in the split-half pairing, without the model's factors.
        let index_rope = match &c.sparse {
            Some(sp) => {
                let rope = cpu_ops::Rope::new(RopeKind::Neox, sp.head_dim, n_rot, freq_base, 1.0, &vec![1.0; n_rot / 2]);
                Some(loader.numbers(&self::rope_table(&rope, n_ctx))?)
            }
            None => None,
        };

        let b = MAX_BATCH;
        // Widths of the activations of delta layers, expert blocks, several streams, n-gram
        // embeddings and sparse attention; nothing without those.
        let (key_dim, value_dim, conv_dim, n_v) =
            delta.map_or((0, 0, 0, 0), |d| (d.key_dim(), d.value_dim(), d.conv_dim(), d.n_v_heads));
        let (n_expert, n_used) = c.moe.as_ref().map_or((0, 0), |m| (m.n_expert, m.n_used));
        let ffn_width = c.moe.as_ref().map_or(c.n_ff, |m| (m.n_used * m.n_ff).max(m.n_ff_shared).max(c.n_ff));
        let hyper = c.hyper.as_ref().map_or(0, |_| residual);
        let mixes = tensors.iter().flat_map(|l| [&l.attn_pre, &l.ffn_pre]).chain([&model.tensors.output_pre]);
        let mixes: Vec<&HyperMix> = mixes.filter_map(|p| if let Pre::Hyper(h) = p { Some(h) } else { None }).collect();
        let low = mixes.iter().map(|h| h.low_rank() + h.n_inject).max().unwrap_or(0);
        let here = tensors.iter().any(|l| l.ple.is_some());
        let (ngram_width, ngram_dim) = c.ple.as_ref().filter(|_| here).map_or((0, 0), |p| (p.width(), residual));
        let (index_dim, index_heads) = c.sparse.as_ref().map_or((0, 0), |s| (s.head_dim, s.n_head));
        let host = |elems: usize| gpu.buffer(elems.max(1) as u64 * 4, Placement::Host);
        let qkv_width = (2 * q_dim + 2 * kv_dim).max(conv_dim + value_dim).max(index_dim * index_heads);
        let mut device = |elems: usize| loader.device(b * elems);
        let scratch = Scratch {
            embd: host(b * residual)?,
            x: device(residual)?,
            h: device(c.n_embd)?,
            qkv: device(qkv_width)?,
            normed: device(q_dim.max(kv_dim).max(index_dim * index_heads))?,
            q: device(q_dim)?,
            attn: device(q_dim.max(value_dim))?,
            beta_alpha: device(2 * n_v)?,
            conv: device(conv_dim)?,
            qk: device(2 * key_dim)?,
            read: device(value_dim)?,
            up: device(2 * ffn_width)?,
            act: device(ffn_width)?,
            routed: device(n_expert)?,
            experts: device(n_used)?,
            expert_order: device(2 * n_used)?,
            expert_weights: device(n_used)?,
            expert_out: device(n_used * c.n_embd)?,
            shared_gate: device(n_expert.min(1))?,
            streams: device(hyper)?,
            low: device(low)?,
            low_act: device(low)?,
            stream_gates: device(hyper)?,
            block: device(hyper.min(c.n_embd))?,
            ngrams: host(b * ngram_width)?,
            ngram_key: device(ngram_dim)?,
            ngram_value: device(ngram_dim.min(c.n_embd))?,
            ngram_keyed: device(ngram_dim)?,
            ngram_gated: device(ngram_dim)?,
            ngram_conv: device(ngram_dim)?,
            index_q: device(index_dim * index_heads)?,
            block_scores: device(if index_dim > 0 { block_rows } else { 0 })?,
            block_cuts: device(2 * index_heads.min(1))?,
            scores: device(c.n_head * n_ctx)?,
            branches: host(n_slots * n_ctx + 3 * b + if index_dim > 0 { n_slots * block_rows * (block + 1) } else { 0 })?,
            logits: host(if stage.head { MAX_ROWS * c.n_vocab } else { 1 })?,
            hidden: host(if stage.head { 1 } else { b * residual })?,
        };
        let mut slots = Vec::with_capacity(n_slots);
        for i in 0..n_slots {
            slots.push(Slot {
                start: i * n_ctx,
                n_past: 0,
                tokens: Vec::new(),
                recurrent: Recurrent {
                    state: loader.device(recurrent_len)?,
                    len: recurrent_len,
                    checkpoints: Vec::new(),
                    // Fresh video memory holds anything.
                    pending: Some(Restore::Zero),
                },
                branch_states: Vec::new(),
                branches: None,
            });
        }
        let device_bytes = loader.bytes;

        Ok(Self {
            runner,
            kernels,
            layers,
            head,
            rope_table,
            index_rope,
            scratch,
            slots,
            gpu,
            model,
            stage,
            block,
            block_rows,
            n_ctx,
            device_bytes,
            host_time: Default::default(),
        })
    }

    pub fn gpu(&self) -> &G {
        &self.gpu
    }

    /// Measure GPU time per kernel from now on; see [`GpuBackend::profile`].
    pub fn enable_profiling(&mut self) -> Result<()> {
        self.runner.enable_profiling()
    }

    /// `(kernel, dispatches, total milliseconds)` since profiling was enabled, slowest first.
    pub fn profile(&self) -> Vec<(String, u64, f64)> {
        self.runner.profile()
    }

    /// Host time by phase, in milliseconds, since the backend was created or
    /// [`GpuBackend::reset_host_profile`] was called.
    pub fn host_profile(&self) -> [(&'static str, f64); 4] {
        let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
        let [record, wait] = self.runner.host_time();
        [
            ("embed", ms(self.host_time[0])),
            ("record", ms(record)),
            ("submit+wait", ms(wait)),
            ("read logits", ms(self.host_time[1])),
        ]
    }

    pub fn reset_host_profile(&mut self) {
        self.host_time = Default::default();
        self.runner.reset_host_time();
    }

    /// Video memory held by weights, caches and activations, in bytes (saved recurrent
    /// states come on top).
    pub fn device_bytes(&self) -> u64 {
        self.device_bytes
    }
}

impl<G: Device> GpuBackend<G> {
    /// A step costs about the same for any number of tokens up to a multiple of this. Not with
    /// experts, as every token needs matrices of its own.
    fn free_tokens(&self) -> usize {
        if self.model.config.moe.is_some() { 1 } else { G::TOKEN_GROUP }
    }

    /// Fails if `work` cannot be evaluated as it is.
    fn check_work(&self, w: &Work<'_>) -> Result<()> {
        let slot = self.slots.get(w.slot).ok_or_else(|| {
            Error::InvalidInput(format!("slot {} does not exist; there are {}", w.slot, self.slots.len()))
        })?;
        let n_vocab = self.model.config.n_vocab;
        match w.branches {
            Some((base, tokens)) => {
                if tokens.len() != w.tokens.len() || tokens.iter().zip(w.tokens).any(|(t, &id)| t.token != id) {
                    return Err(Error::InvalidInput("branch tokens that do not match their ids".into()));
                }
                check_branch_args(base, tokens, w.n_out, slot.n_past, self.n_ctx, n_vocab, MAX_BRANCHES)
            }
            None => {
                check_eval_args(w.tokens, slot.n_past, self.n_ctx, n_vocab)?;
                if w.n_out > w.tokens.len() {
                    return Err(Error::InvalidInput(format!(
                        "logits after {} of {} tokens were asked for",
                        w.n_out,
                        w.tokens.len()
                    )));
                }
                Ok(())
            }
        }
    }

    /// Evaluate the work of the slots in one submission and leave the logits after each
    /// item's last `n_out` tokens in `scratch.logits`, the items' rows in turn. Tokens of
    /// branches share the positions of their slot before their base (see
    /// [`Backend::eval_branches`]).
    ///
    /// `input` is the residual of the tokens after the stage before this one; the first
    /// stage has none. Without the output head the residual of all tokens is left in
    /// `scratch.hidden` instead of logits.
    fn run(&mut self, work: &[Work<'_>], input: Option<&[f32]>) -> Result<()> {
        let n: usize = work.iter().map(|w| w.tokens.len()).sum();
        let n_rows: usize = work.iter().map(|w| w.n_out).sum();
        if n == 0 {
            return Err(Error::InvalidInput("no tokens to evaluate".into()));
        }
        if n > MAX_BATCH || n_rows > MAX_ROWS {
            return Err(Error::InvalidInput(format!(
                "{n} tokens with {n_rows} rows of logits exceed the batch limit of {MAX_BATCH}"
            )));
        }
        let expected = (self.stage.layers.start > 0).then_some(n * self.model.config.residual_dim());
        if input.map(<[f32]>::len) != expected {
            return Err(Error::InvalidInput(format!(
                "a stage of layers {:?} got {:?} input elements for {n} tokens, not {expected:?}",
                self.stage.layers,
                input.map(<[f32]>::len)
            )));
        }
        for (i, w) in work.iter().enumerate() {
            self.check_work(w)?;
            if work[..i].iter().any(|other| other.slot == w.slot) {
                return Err(Error::InvalidInput(format!("slot {} has two items in one step", w.slot)));
            }
        }
        let recurrent_model = self.model.config.is_recurrent();
        // Branches that start here get a copy of the state they continue: (slot, index of
        // the new state, index of the parent's).
        let mut forks: Vec<(usize, usize, Option<usize>)> = Vec::new();
        for w in work {
            let (Some((_, tokens)), true) = (w.branches, recurrent_model) else { continue };
            let new = {
                let states = &self.slots[w.slot].branch_states;
                new_branches(tokens, |b| states.iter().any(|&(known, _)| known == b))?
            };
            for (branch, parent) in new {
                let state = self.gpu.buffer(self.slots[w.slot].recurrent.len.max(1) as u64 * 4, Placement::Device)?;
                let states = &mut self.slots[w.slot].branch_states;
                let parent = states.iter().position(|&(b, _)| b == parent);
                states.push((branch, state));
                forks.push((w.slot, states.len() - 1, parent));
            }
        }

        // Where each item's tokens are in the batch.
        let mut groups = Vec::with_capacity(work.len());
        let mut first = 0;
        for w in work {
            let slot = &self.slots[w.slot];
            groups.push(Group {
                slot: w.slot,
                first,
                count: w.tokens.len(),
                n_out: w.n_out,
                n_past: slot.n_past,
                start: slot.start,
                base: w.branches.map(|(base, _)| base),
                tokens: w.branches.map(|(_, tokens)| tokens),
            });
            first += w.tokens.len();
        }

        // The position of every token, and for branches the branch of every new position and
        // the parent of every token.
        let n_cached = self.slots.len() * self.n_ctx;
        let (parents_at, positions_at) = (n_cached, n_cached + MAX_BATCH);
        let mut positions = Vec::with_capacity(n);
        for g in &groups {
            match g.tokens {
                Some(tokens) => {
                    let ints = |f: fn(&BranchToken) -> u32| tokens.iter().map(f).collect::<Vec<u32>>();
                    let meta = &mut self.scratch.branches;
                    meta.write((g.start + g.n_past) * 4, bytemuck::cast_slice(&ints(|t| t.branch)));
                    meta.write((parents_at + g.first) * 4, bytemuck::cast_slice(&ints(|t| t.parent)));
                    positions.extend(tokens.iter().map(|t| t.position as u32));
                }
                None => positions.extend((g.n_past..g.n_past + g.count).map(|p| p as u32)),
            }
        }
        self.scratch.branches.write(positions_at * 4, bytemuck::cast_slice(&positions));

        // What the tokens of branches add to the sequences of these; the slots take that over
        // once the step is done.
        let ple = self.model.config.ple.as_ref().filter(|_| self.layers.iter().any(|l| l.ngrams.is_some()));
        let (block, block_rows) = (self.block, self.block_rows);
        let mut extended = Vec::with_capacity(groups.len());
        for g in &groups {
            extended.push(g.base.zip(g.tokens).map(|(base, tokens)| {
                let slot = &self.slots[g.slot];
                let known = slot.branches.as_ref().filter(|b| b.base == base && g.n_past > base);
                let shared = || &slot.tokens[..base.min(slot.tokens.len())];
                let mut branches = known.cloned().unwrap_or_else(|| Branches::new(base, shared(), block, ple.map_or(0, |p| p.ngram)));
                let added = branches.extend(tokens, g.n_past);
                (branches, added)
            }));
        }

        // The blocks of positions that each item completes.
        let blocks_at = positions_at + MAX_BATCH;
        let rows_at = |slot: usize| blocks_at + MAX_BATCH + slot * block_rows * (block + 1);
        let mut completed: Vec<Completed> = Vec::with_capacity(groups.len());
        if self.index_rope.is_some() {
            let mut starts: Vec<u32> = Vec::new();
            for (g, extended) in groups.iter().zip(&extended) {
                let starts_at = blocks_at + starts.len();
                completed.push(match extended {
                    None => {
                        let blocks = g.n_past / block..(g.n_past + g.count) / block;
                        starts.extend(blocks.clone().map(|b| (b * block) as u32));
                        Completed { starts_at, most: blocks.end, blocks, shared: None }
                    }
                    Some((branches, added)) => {
                        let blocks = branches.n_blocks - added.blocks.len()..branches.n_blocks;
                        if blocks.end > block_rows {
                            return Err(Error::InvalidInput(format!("too many branches from position {}", branches.base)));
                        }
                        starts.extend(added.blocks.iter().map(|b| b.first as u32));
                        let rows: Vec<u32> = added.blocks.iter().flat_map(|b| [&[b.branch], &b.members[..]].concat()).collect();
                        let at = rows_at(g.slot) + blocks.start * (block + 1);
                        self.scratch.branches.write(at * 4, bytemuck::cast_slice(&rows));
                        Completed { starts_at, most: added.most_blocks, blocks, shared: Some(branches.shared_blocks()) }
                    }
                });
            }
            self.scratch.branches.write(blocks_at * 4, bytemuck::cast_slice(&starts));
        }

        if let Some(p) = ple {
            let started = std::time::Instant::now();
            for ((g, w), extended) in groups.iter().zip(work).zip(&extended) {
                let tokens = &mut self.slots[g.slot].tokens;
                tokens.truncate(g.n_past);
                tokens.extend_from_slice(w.tokens);
                let rows = match extended {
                    None => ngram_embeddings(&self.model, (g.n_past..tokens.len()).map(|at| &tokens[..=at]))?,
                    Some((_, added)) => ngram_embeddings(&self.model, added.windows.iter().map(Vec::as_slice))?,
                };
                self.scratch.ngrams.write_f32(g.first * p.width(), &rows);
            }
            self.host_time[0] += started.elapsed();
        }

        let model = &*self.model;
        let c = &model.config;
        let ids: Vec<TokenId> = work.iter().flat_map(|w| w.tokens.iter().copied()).collect();
        let (n_streams, residual) = (c.n_streams(), c.residual_dim());
        let (n_embd, q_dim, kv_dim, head_dim) = (c.n_embd, c.q_dim(), c.kv_dim(), c.head_dim);
        let heads = Heads {
            n_head: c.n_head,
            n_head_kv: c.n_head_kv,
            head_dim,
        };

        let started = std::time::Instant::now();
        match input {
            Some(residual) => self.scratch.embd.write_f32(0, residual),
            None => {
                // Every residual stream starts as the token embedding.
                let rows = cpu_ops::embed(model, &model.tensors.token_embd, &ids)?;
                for (i, row) in rows.chunks_exact(n_embd).enumerate() {
                    for s in 0..n_streams {
                        self.scratch.embd.write_f32((i * n_streams + s) * n_embd, row);
                    }
                }
            }
        }
        self.host_time[0] += started.elapsed();

        let (k, s) = (&self.kernels, &self.scratch);
        let (layers, rope_table, index_rope, head) = (&self.layers, &self.rope_table, &self.index_rope, &self.head);
        let slots = &self.slots;
        // The tokens that continue one recurrent state, in order: those of a slot, or of
        // branches each on its own.
        let mut runs: Vec<(&G::Buffer, usize, usize)> = Vec::new();
        for g in &groups {
            let slot = &slots[g.slot];
            match g.tokens {
                Some(tokens) if c.is_recurrent() => {
                    for (i, t) in tokens.iter().enumerate() {
                        let state = slot.branch_states.iter().find(|(b, _)| *b == t.branch).expect("made above");
                        runs.push((&state.1, g.first + i, 1));
                    }
                }
                _ => runs.push((&slot.recurrent.state, g.first, g.count)),
            }
        }
        let n_ctx = self.n_ctx;
        let kind = c.rope.kind;
        let at = |first: usize| Some((&s.branches, positions_at + first));
        self.runner.run(|rec| {
            for g in &groups {
                slots[g.slot].recurrent.restore::<G>(rec);
            }
            for &(slot, state, parent) in &forks {
                let slot = &slots[slot];
                let from = parent.map_or(&slot.recurrent.state, |p| &slot.branch_states[p].1);
                rec.copy(from, 0, &slot.branch_states[state].1, 0, slot.recurrent.len as u64 * 4);
            }
            rec.copy(&s.embd, 0, &s.x, 0, (n * residual) as u64 * 4);
            let h = Rows::new(&s.h, 0, n_embd);
            // `out (+)= W src + b`, written at the part's column.
            let linear = |p: &Part<G::Buffer>, src: Rows<'_, G::Buffer>, out: Rows<'_, G::Buffer>, n_tok: usize, accumulate: bool| {
                let out = Rows::new(out.buffer, out.offset + p.column, out.stride);
                k.matmul(rec, &p.weight, src, out, n_tok, accumulate);
                if let Some(bias) = &p.bias {
                    k.add_bias(rec, bias, out, p.weight.n_out, n_tok);
                }
            };
            // The input of a block, rows `to` of `h`, from the residual of `n_tok` tokens
            // from token `first`.
            let read = |pre: &PreState<G::Buffer>, first: usize, to: usize, n_tok: usize| {
                let x = Rows::new(&s.x, first * residual, residual);
                let to = Rows::new(&s.h, to * n_embd, n_embd);
                match pre {
                    PreState::Norm(weight) => k.rms_norm(rec, x, weight, to, n_embd, n_tok, c.norm_eps),
                    PreState::Hyper {
                        norm,
                        down,
                        rank,
                        n_inject,
                        up,
                    } => {
                        // Each stream is normalised on its own. A low-rank bottleneck over all
                        // of them decides how much of each element is read, and how much each
                        // stream takes of the block's output.
                        let streams = Rows::new(&s.streams, 0, residual);
                        k.norm_groups(rec, x, n_embd, Some(norm), streams, n_embd, n_streams, n_tok, c.norm_eps);
                        let low = Rows::new(&s.low, 0, rank + n_inject);
                        rec.together(|| down.iter().for_each(|p| linear(p, streams, low, n_tok, false)));
                        k.scaled_silu(rec, low, &s.low_act, *rank, 1.0 / n_streams as f32, n_tok);
                        linear(up, Rows::new(&s.low_act, 0, *rank), Rows::new(&s.stream_gates, 0, residual), n_tok, false);
                        k.read_streams(rec, &s.streams, &s.stream_gates, to, n_embd, n_streams, n_tok);
                    }
                }
            };
            // Where a block that was read with `pre` leaves its output, and whether it adds
            // to what is there; `write` then brings it to the residual streams.
            let target = |pre: &PreState<G::Buffer>| match pre {
                PreState::Norm(_) => (&s.x, true),
                PreState::Hyper { .. } => (&s.block, false),
            };
            let write = |pre: &PreState<G::Buffer>| {
                if let PreState::Hyper { rank, n_inject, .. } = pre {
                    let inject = Rows::new(&s.low, *rank, rank + n_inject);
                    k.write_streams(rec, &s.block, inject, &s.x, n_embd, n_streams, n);
                }
            };

            // `dst = W h + b` for every part of every `(parts, dst, stride)`. The matmuls are
            // independent (parts write columns of their own), so they run together.
            let project = |sets: &[(&[Part<G::Buffer>], &G::Buffer, usize)]| {
                let parts = || sets.iter().flat_map(|&(parts, dst, stride)| parts.iter().map(move |p| (p, Rows::new(dst, p.column, stride))));
                rec.together(|| {
                    for (p, out) in parts() {
                        k.matmul(rec, &p.weight, h, out, n, false);
                    }
                });
                rec.together(|| {
                    for (p, out) in parts() {
                        if let Some(bias) = &p.bias {
                            k.add_bias(rec, bias, out, p.weight.n_out, n);
                        }
                    }
                });
            };
            // Rows `first..` of `rows`.
            fn from<B: GpuBuffer>(rows: Rows<'_, B>, first: usize) -> Rows<'_, B> {
                Rows::new(rows.buffer, rows.offset + first * rows.stride, rows.stride)
            }

            for l in layers {
                if let (Some(t), Some(p)) = (&l.ngrams, &c.ple) {
                    let wide = |b| Rows::new(b, 0, residual);
                    let rows = Rows::new(&s.ngrams, 0, p.width());
                    rec.together(|| {
                        linear(&t.key, rows, wide(&s.ngram_key), n, false);
                        linear(&t.value, rows, Rows::new(&s.ngram_value, 0, n_embd), n, false);
                    });
                    // How much each stream takes of the value depends on how well the key
                    // matches what the stream holds.
                    let norm = |x, weight, y| k.norm_groups(rec, wide(x), n_embd, Some(weight), wide(y), n_embd, n_streams, n, c.norm_eps);
                    norm(&s.ngram_key, &t.norm_key, &s.ngram_keyed);
                    norm(&s.x, &t.norm_query, &s.streams);
                    k.match_gate(rec, &s.ngram_keyed, &s.streams, &s.ngram_value, &s.ngram_gated, n_embd, n_streams, n);
                    // A convolution over the last few n-gram spans smooths it over time.
                    norm(&s.ngram_gated, &t.norm_conv, &s.ngram_keyed);
                    for &(state, first, count) in &runs {
                        let (from, to) = (from(wide(&s.ngram_keyed), first), from(wide(&s.ngram_conv), first));
                        k.causal_conv(rec, state, t.state, from, &t.conv, to, residual, p.conv_kernel, p.ngram, count, true);
                    }
                    k.add(rec, &s.ngram_gated, &s.x, n * residual);
                    k.add(rec, &s.ngram_conv, &s.x, n * residual);
                }

                read(&l.attn_pre, 0, 0, n);
                let (block_out, adds) = target(&l.attn_pre);
                let block_out = Rows::new(block_out, 0, n_embd);
                match &l.mixer {
                    MixerState::Attention {
                        qkv,
                        gated,
                        q_norm,
                        k_norm,
                        output,
                        k: keys,
                        v: values,
                        indexer,
                    } => {
                        // Which earlier blocks of positions each token reads, for the slots
                        // that have more of them than a token may.
                        let choice = |g: &Group<'_>, done: &Completed, budget: usize| BlockChoice {
                            scores: &s.block_scores,
                            cuts: &s.block_cuts,
                            stride: block_rows,
                            members: block,
                            budget,
                            branches: done.shared.map(|n_shared| BranchBlocks {
                                table: &s.branches,
                                rows_at: rows_at(g.slot),
                                own_at: g.start + g.n_past,
                                parents_at,
                                n_shared,
                                n_blocks: done.blocks.end,
                            }),
                        };
                        if let (Some(ix), Some(sp), Some(table)) = (indexer, &c.sparse, index_rope) {
                            let dim = sp.head_dim;
                            for (g, done) in groups.iter().zip(&completed) {
                                let (blocks, choice) = (&done.blocks, choice(g, done, sp.top_k / block));
                                let input = from(h, g.first);
                                linear(&ix.k_proj, input, Rows::new(&ix.keys, (g.start + g.n_past) * dim, dim), g.count, false);
                                let slot_blocks = g.slot * block_rows;
                                if !blocks.is_empty() {
                                    let count = blocks.len();
                                    let normed = Rows::new(&s.normed, 0, dim);
                                    match &choice.branches {
                                        None => k.pool(rec, &ix.keys, g.start + blocks.start * block, block, &s.qkv, dim, count),
                                        Some(listed) => k.pool_listed(rec, &ix.keys, g.start, block, listed, blocks.start, &s.qkv, dim, count),
                                    }
                                    let mean = Rows::new(&s.qkv, 0, dim);
                                    k.norm_groups(rec, mean, dim, Some(&ix.k_norm), normed, dim, 1, count, c.norm_eps);
                                    let to = Rows::new(&ix.pooled, (slot_blocks + blocks.start) * dim, dim);
                                    let starts = Some((&s.branches, done.starts_at));
                                    k.rope_at(rec, normed, table, to, 1, dim, c.rope.n_rot, RopeKind::Neox, 0, starts, count);
                                }
                                if done.most > choice.budget {
                                    let width = sp.n_head * dim;
                                    let (raw, normed) = (Rows::new(&s.qkv, 0, width), Rows::new(&s.normed, 0, width));
                                    linear(&ix.q_proj, input, raw, g.count, false);
                                    k.norm_groups(rec, raw, dim, Some(&ix.q_norm), normed, dim, sp.n_head, g.count, c.norm_eps);
                                    let to = Rows::new(&s.index_q, g.first * width, width);
                                    k.rope_at(rec, normed, table, to, sp.n_head, dim, c.rope.n_rot, RopeKind::Neox, 0, at(g.first), g.count);
                                    let window = Window {
                                        t_off: g.first,
                                        kv_off: slot_blocks,
                                    };
                                    k.choose_blocks(rec, &s.index_q, &ix.pooled, &choice, sp.n_head, dim, g.n_past, g.count, window);
                                }
                            }
                        }

                        // With gates, each query head is followed by its gates.
                        let q_head = if *gated { 2 * head_dim } else { head_dim };
                        let q_width = c.n_head * q_head;
                        let width = q_width + 2 * kv_dim;
                        project(&[(qkv, &s.qkv, width)]);
                        let rot = c.rope.n_rot;

                        let mut q = Rows::new(&s.qkv, 0, width);
                        if let Some(w) = q_norm {
                            let normed = Rows::new(&s.normed, 0, q_dim);
                            k.norm_groups(rec, q, q_head, Some(w), normed, head_dim, c.n_head, n, c.norm_eps);
                            q = normed;
                        }
                        k.rope_at(rec, q, rope_table, Rows::new(&s.q, 0, q_dim), c.n_head, head_dim, rot, kind, 0, at(0), n);

                        let mut key = Rows::new(&s.qkv, q_width, width);
                        if let Some(w) = k_norm {
                            let normed = Rows::new(&s.normed, 0, kv_dim);
                            k.norm_groups(rec, key, head_dim, Some(w), normed, head_dim, c.n_head_kv, n, c.norm_eps);
                            key = normed;
                        }
                        let value = Rows::new(&s.qkv, q_width + kv_dim, width);
                        // Each slot's keys and values go to its part of the caches.
                        for g in &groups {
                            let cached = Rows::new(keys, (g.start + g.n_past) * kv_dim, kv_dim);
                            k.rope_at(rec, from(key, g.first), rope_table, cached, c.n_head_kv, head_dim, rot, kind, 0, at(g.first), g.count);
                            let cached = Rows::new(values, (g.start + g.n_past) * kv_dim, kv_dim);
                            k.rope(rec, from(value, g.first), rope_table, cached, c.n_head_kv, head_dim, 0, kind, 0, g.count);
                        }
                        for (i, g) in groups.iter().enumerate() {
                            let window = Window {
                                t_off: g.first,
                                kv_off: g.start,
                            };
                            let chosen = match (indexer, &c.sparse) {
                                (Some(_), Some(sp)) if completed[i].most > sp.top_k / block => Some(choice(g, &completed[i], sp.top_k / block)),
                                _ => None,
                            };
                            let masked = g.base.map(|base| (&s.branches, base, parents_at));
                            k.attention_from(rec, &s.q, keys, values, &s.scores, n_ctx, &s.attn, heads, g.n_past, g.count, window, masked, chosen.as_ref());
                        }
                        let attn = Rows::new(&s.attn, 0, q_dim);
                        if *gated {
                            let gates = Rows::new(&s.qkv, head_dim, width);
                            k.gate(rec, gates, q_head, attn, head_dim, c.n_head, n, false);
                        }
                        linear(output, attn, block_out, n, adds);
                    }
                    MixerState::Delta {
                        qkvz,
                        beta_alpha,
                        conv,
                        rates,
                        norm,
                        output,
                        state,
                    } => {
                        let d = c.delta.as_ref().expect("delta layers imply their parameters");
                        let (dim, n_k, n_v) = (d.head_dim, d.n_k_heads, d.n_v_heads);
                        let (key_dim, value_dim, conv_dim) = (d.key_dim(), d.value_dim(), d.conv_dim());
                        let width = conv_dim + value_dim;
                        project(&[(qkvz, &s.qkv, width), (beta_alpha, &s.beta_alpha, 2 * n_v)]);

                        // Queries, keys and values first pass a short causal convolution.
                        let history = state + d.state_len();
                        let mixed = Rows::new(&s.conv, 0, conv_dim);
                        for &(state, first, count) in &runs {
                            let input = Rows::new(&s.qkv, first * width, width);
                            let mixed = Rows::new(&s.conv, first * conv_dim, conv_dim);
                            k.causal_conv(rec, state, history, input, conv, mixed, conv_dim, d.conv_kernel, 1, count, true);
                        }
                        let qk = Rows::new(&s.qk, 0, 2 * key_dim);
                        k.norm_groups(rec, mixed, dim, None, qk, dim, 2 * n_k, n, c.norm_eps);

                        let value = Rows::new(&s.conv, 2 * key_dim, conv_dim);
                        let geometry = DeltaHeads { dim, n_k, n_v };
                        for &(memory, first, count) in &runs {
                            k.delta_from(rec, memory, *state, &s.qk, value, &s.beta_alpha, rates, &s.read, geometry, first, count);
                        }

                        // Normalise each head's output and gate it with `z`.
                        let out = Rows::new(&s.attn, 0, value_dim);
                        k.norm_groups(rec, Rows::new(&s.read, 0, value_dim), dim, Some(norm), out, dim, n_v, n, c.norm_eps);
                        k.gate(rec, Rows::new(&s.qkv, conv_dim, width), dim, out, dim, n_v, n, !d.sigmoid_gate);
                        linear(output, out, block_out, n, adds);
                    }
                }
                write(&l.attn_pre);

                // Feed-forward.
                read(&l.ffn_pre, 0, 0, n);
                let (block_out, adds) = target(&l.ffn_pre);
                match &l.ffn {
                    FfnState::Dense { gate_up, down } => {
                        project(&[(gate_up, &s.up, 2 * c.n_ff)]);
                        k.swiglu(rec, &s.up, &s.act, c.n_ff, n);
                        linear(down, Rows::new(&s.act, 0, c.n_ff), Rows::new(block_out, 0, n_embd), n, adds);
                    }
                    FfnState::Moe {
                        router,
                        gate,
                        up,
                        down,
                        shared,
                    } => {
                        let m = c.moe.as_ref().expect("expert tensors imply expert parameters");
                        let pairs = n * m.n_used;
                        linear(router, h, Rows::new(&s.routed, 0, m.n_expert), n, false);
                        k.route(rec, &s.routed, &s.experts, &s.expert_weights, m.n_expert, m.n_used, n);
                        let order = k.share_experts(rec, &s.experts, &s.expert_order, pairs, n);
                        rec.together(|| {
                            for (w, column) in [(gate, 0), (up, m.n_ff)] {
                                let to = Rows::new(&s.up, column, 2 * m.n_ff);
                                k.matmul_experts(rec, w, m.n_expert, &s.experts, order, h, m.n_used, to, pairs);
                            }
                        });
                        k.swiglu(rec, &s.up, &s.act, m.n_ff, pairs);
                        let (act, said) = (Rows::new(&s.act, 0, m.n_ff), Rows::new(&s.expert_out, 0, n_embd));
                        k.matmul_experts(rec, down, m.n_expert, &s.experts, order, act, 1, said, pairs);
                        k.weighted_sum(rec, &s.expert_out, &s.expert_weights, block_out, n_embd, m.n_used, n, false, adds);
                        if let Some(shared) = shared {
                            let n_ff = m.n_ff_shared;
                            k.matmul(rec, &shared.gate_inp, h, Rows::new(&s.shared_gate, 0, 1), n, false);
                            project(&[(&shared.gate_up, &s.up, 2 * n_ff)]);
                            k.swiglu(rec, &s.up, &s.act, n_ff, n);
                            linear(&shared.down, Rows::new(&s.act, 0, n_ff), said, n, false);
                            k.weighted_sum(rec, &s.expert_out, &s.shared_gate, block_out, n_embd, 1, n, true, true);
                        }
                    }
                }
                write(&l.ffn_pre);
            }

            let Some((output_pre, output)) = head else {
                rec.copy(&s.x, 0, &s.hidden, 0, (n * residual) as u64 * 4);
                return;
            };
            // Logits for each item's last tokens only, gathered into consecutive rows.
            if n_rows == 0 {
                return;
            }
            let mut row = 0;
            for g in groups.iter().filter(|g| g.n_out > 0) {
                read(output_pre, g.first + g.count - g.n_out, row, g.n_out);
                row += g.n_out;
            }
            linear(output, h, Rows::new(&s.logits, 0, c.n_vocab), n_rows, false);
        })?;

        for (g, extended) in groups.iter().zip(extended) {
            let slot = &mut self.slots[g.slot];
            slot.recurrent.pending = None;
            slot.n_past += g.count;
            slot.branches = extended.map(|(branches, _)| branches);
        }
        Ok(())
    }

    fn read_logits(&mut self, row: usize) -> Vec<f32> {
        let n_vocab = self.model.config.n_vocab;
        let started = std::time::Instant::now();
        let logits = self.scratch.logits.read_f32(row * n_vocab, n_vocab);
        self.host_time[1] += started.elapsed();
        logits
    }
}

impl<G: Device> GpuBackend<G> {
    /// Forget the cached positions `>= n` of a slot (see [`Backend::truncate`]).
    fn truncate_slot(&mut self, slot: usize, n: usize) {
        let recurrent_model = self.model.config.is_recurrent();
        let Some(slot) = self.slots.get_mut(slot) else { return };
        if n >= slot.n_past {
            return;
        }
        slot.branch_states.clear();
        slot.branches = None;
        if !recurrent_model {
            slot.n_past = n;
            return;
        }
        // The recurrent state exists only for the positions it was saved at: go back to the
        // latest of those, or to the start. The state itself changes with the next
        // evaluation.
        let r = &mut slot.recurrent;
        r.checkpoints.retain(|(at, _)| *at <= n);
        match r.checkpoints.len().checked_sub(1) {
            Some(last) => {
                slot.n_past = r.checkpoints[last].0;
                r.pending = Some(Restore::Checkpoint(last));
            }
            None => {
                slot.n_past = 0;
                r.pending = Some(Restore::Zero);
            }
        }
    }

    /// Save a slot's recurrent state at its current position (see [`Backend::checkpoint`]).
    fn checkpoint_slot(&mut self, slot: usize) {
        if !self.model.config.is_recurrent() {
            return;
        }
        let Some(slot) = self.slots.get_mut(slot) else { return };
        let n_past = slot.n_past;
        let r = &mut slot.recurrent;
        // A state that is still to be restored is one of the checkpoints already, at this
        // very position.
        if n_past == 0 || r.pending.is_some() {
            return;
        }
        r.checkpoints.retain(|(at, _)| *at < n_past);
        // Reuse a checkpoint's memory once there are enough of them, or no room for more: the
        // most crowded one's.
        let bytes = r.len.max(1) as u64 * 4;
        let room = self.gpu.can_spare(bytes);
        let buffer = if r.checkpoints.len() >= super::MAX_CHECKPOINTS || !room && !r.checkpoints.is_empty() {
            let crowded = super::crowded_checkpoint(r.checkpoints.iter().map(|(at, _)| *at)).unwrap_or(0);
            Ok(r.checkpoints.remove(crowded).1)
        } else if room {
            self.gpu.buffer(bytes, Placement::Device)
        } else {
            return;
        };
        // Without video memory to spare there is no checkpoint; going back then costs a
        // re-evaluation from an earlier one.
        let Ok(buffer) = buffer else { return };
        let (state, bytes) = (&r.state, r.len as u64 * 4);
        if self.runner.run(|rec| rec.copy(state, 0, &buffer, 0, bytes)).is_ok() {
            r.checkpoints.push((n_past, buffer));
        }
    }
}

impl<G: Device> GpuBackend<G> {
    /// [`GpuBackend::run`] with the logits of each item.
    fn run_rows(&mut self, work: &[Work<'_>], input: Option<&[f32]>) -> Result<Vec<Vec<Vec<f32>>>> {
        if self.head.is_none() && work.iter().any(|w| w.n_out > 0) {
            return Err(Error::InvalidInput("logits were asked of a stage without the output head".into()));
        }
        self.run(work, input)?;
        let mut row = 0;
        let mut out = Vec::with_capacity(work.len());
        for w in work {
            out.push((row..row + w.n_out).map(|r| self.read_logits(r)).collect());
            row += w.n_out;
        }
        Ok(out)
    }

    /// [`GpuBackend::run_rows`] for the first slot.
    fn run_one(&mut self, tokens: &[TokenId], n_out: usize, branches: Option<(usize, &[BranchToken])>) -> Result<Vec<Vec<f32>>> {
        let work = Work {
            slot: 0,
            tokens,
            n_out,
            branches,
        };
        Ok(self.run_rows(&[work], None)?.remove(0))
    }
}

impl<G: Device> FrontStage for GpuBackend<G> {
    fn forward(&mut self, work: &[Work<'_>], input: Option<&[f32]>) -> Result<Vec<f32>> {
        if self.head.is_some() {
            return Err(Error::InvalidInput("the last stage gives logits, not a residual".into()));
        }
        self.run(work, input)?;
        let n: usize = work.iter().map(|w| w.tokens.len()).sum();
        let started = std::time::Instant::now();
        let hidden = self.scratch.hidden.read_f32(0, n * self.model.config.residual_dim());
        self.host_time[1] += started.elapsed();
        Ok(hidden)
    }

    fn n_slots(&self) -> usize {
        self.slots.len()
    }

    fn n_past(&self, slot: usize) -> usize {
        MultiBackend::n_past(self, slot)
    }

    fn truncate(&mut self, slot: usize, n: usize) {
        self.truncate_slot(slot, n);
    }

    fn checkpoint(&mut self, slot: usize) {
        self.checkpoint_slot(slot);
    }

    fn forget_branches(&mut self, slot: usize, branches: &[u32]) {
        MultiBackend::forget_branches(self, slot, branches);
    }
}

impl<G: Device> LastStage for GpuBackend<G> {
    fn step_from(&mut self, work: &[Work<'_>], input: Option<&[f32]>) -> Result<Vec<Vec<Vec<f32>>>> {
        self.run_rows(work, input)
    }
}

impl<G: Device> Backend for GpuBackend<G> {
    fn eval(&mut self, tokens: &[TokenId]) -> Result<Vec<f32>> {
        Ok(self.run_one(tokens, 1, None)?.remove(0))
    }

    fn eval_each(&mut self, tokens: &[TokenId]) -> Result<Vec<Vec<f32>>> {
        if tokens.len() > MAX_DRAFT + 1 {
            return Err(Error::InvalidInput(format!(
                "logits for {} tokens were asked for at once; the limit is {}",
                tokens.len(),
                MAX_DRAFT + 1
            )));
        }
        self.run_one(tokens, tokens.len(), None)
    }

    fn max_branches(&self) -> usize {
        MAX_BRANCHES
    }

    fn eval_branches(&mut self, base: usize, tokens: &[BranchToken], n_out: usize) -> Result<Vec<Vec<f32>>> {
        let ids: Vec<TokenId> = tokens.iter().map(|t| t.token).collect();
        self.run_one(&ids, n_out, Some((base, tokens)))
    }

    fn n_past(&self) -> usize {
        self.slots[0].n_past
    }

    fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    fn forget_branches(&mut self, branches: &[u32]) {
        MultiBackend::forget_branches(self, 0, branches);
    }

    fn truncate(&mut self, n: usize) {
        self.truncate_slot(0, n);
    }

    fn checkpoint(&mut self) {
        self.checkpoint_slot(0);
    }

    fn keeps_checkpoints(&self) -> bool {
        self.model.config.is_recurrent()
    }

    fn max_batch(&self) -> usize {
        MAX_BATCH
    }

    fn token_group(&self) -> usize {
        self.free_tokens()
    }

    fn max_draft(&self) -> usize {
        MAX_DRAFT
    }

    fn name(&self) -> &'static str {
        G::NAME
    }
}

impl<G: Device> MultiBackend for GpuBackend<G> {
    fn n_slots(&self) -> usize {
        self.slots.len()
    }

    fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    fn max_batch(&self) -> usize {
        MAX_BATCH
    }

    fn max_rows(&self) -> usize {
        MAX_ROWS
    }

    fn token_group(&self) -> usize {
        self.free_tokens()
    }

    fn max_draft(&self) -> usize {
        MAX_DRAFT
    }

    fn max_branches(&self) -> usize {
        MAX_BRANCHES
    }

    fn keeps_checkpoints(&self) -> bool {
        self.model.config.is_recurrent()
    }

    fn n_past(&self, slot: usize) -> usize {
        self.slots.get(slot).map_or(0, |s| s.n_past)
    }

    fn truncate(&mut self, slot: usize, n: usize) {
        self.truncate_slot(slot, n);
    }

    fn checkpoint(&mut self, slot: usize) {
        self.checkpoint_slot(slot);
    }

    fn forget_branches(&mut self, slot: usize, branches: &[u32]) {
        if let Some(slot) = self.slots.get_mut(slot) {
            slot.branch_states.retain(|(branch, _)| !branches.contains(branch));
            if let Some(known) = &mut slot.branches {
                known.forget(branches);
            }
        }
    }

    fn check(&self, work: &Work<'_>) -> Result<()> {
        self.check_work(work)?;
        if work.tokens.len() > MAX_BATCH || work.n_out > MAX_ROWS {
            return Err(Error::InvalidInput(format!(
                "{} tokens with {} rows of logits exceed the batch limit of {MAX_BATCH}",
                work.tokens.len(),
                work.n_out
            )));
        }
        Ok(())
    }

    fn step(&mut self, work: &[Work<'_>]) -> Result<Vec<Vec<Vec<f32>>>> {
        self.run_rows(work, None)
    }

    fn name(&self) -> &'static str {
        G::NAME
    }
}
