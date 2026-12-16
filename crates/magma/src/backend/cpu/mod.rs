//! CPU reference backend: a direct, unoptimised f32 implementation of the forward pass.

pub mod ops;

use std::collections::HashMap;
use std::sync::Arc;

use rayon::prelude::*;

use crate::backend::{Backend, BranchToken, check_branch_args, check_eval_args, new_branches};
use crate::error::{Error, Result};
use crate::gguf::TensorInfo;
use crate::model::{
    AttnTensors, DeltaConfig, DeltaTensors, Ffn, HyperMix, IndexerTensors, LayerTensors, Mixer, Model, MoeTensors,
    PleConfig, PleTensors, Pre, RopeKind,
};
use crate::quant;
use crate::tokenizer::TokenId;

use ops::Rope;


/// Branch tokens whose logits one call returns.
const MAX_BRANCHES: usize = 16;

/// Decoded small tensors of a [`Pre`].
struct PreWeights {
    norm: Vec<f32>,
}

/// Scores blocks of earlier positions so attention can skip most of them.
struct Indexer {
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    /// `[n_ctx, head_dim]`, unnormalised and unrotated.
    keys: Vec<f32>,
    /// `[n_ctx / block, head_dim]`: the mean key of each complete block, normalised and
    /// rotated to the block's first position.
    pooled: Vec<f32>,
}

enum MixerState {
    Attention {
        q_norm: Option<Vec<f32>>,
        k_norm: Option<Vec<f32>>,
        /// `[n_ctx, kv_dim]`
        k: Vec<f32>,
        v: Vec<f32>,
        indexer: Option<Indexer>,
    },
    Delta {
        conv: Vec<f32>,
        dt_bias: Vec<f32>,
        a: Vec<f32>,
        norm: Vec<f32>,
    },
}

struct PleWeights {
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv: Vec<f32>,
}

struct Layer {
    ple: Option<PleWeights>,
    attn_pre: PreWeights,
    mixer: MixerState,
    ffn_pre: PreWeights,
    /// Gate direction of the shared expert.
    shared_gate: Option<Vec<f32>>,
}

/// State of one layer that depends on every token seen so far and cannot be cut back to an
/// earlier position (unlike the key/value caches). Empty where a layer has none.
#[derive(Clone, Default)]
struct Recurrent {
    /// Inputs still inside the mixer's convolution window.
    conv: Vec<f32>,
    /// Memory matrices of the delta rule, `[n_v_heads, head_dim, head_dim]`.
    memory: Vec<f32>,
    /// Inputs still inside the n-gram embedding convolution window.
    ple_conv: Vec<f32>,
}

pub struct CpuBackend {
    model: Arc<Model>,
    layers: Vec<Layer>,
    output_pre: PreWeights,
    rope: Rope,
    /// Rotation of the sparse-attention scoring keys and queries.
    index_rope: Option<Rope>,
    recurrent: Vec<Recurrent>,
    /// `(n_past, state)` at earlier points, oldest first.
    checkpoints: Vec<(usize, Vec<Recurrent>)>,
    /// The cached tokens, for n-gram embeddings.
    tokens: Vec<TokenId>,
    /// The branch that each position after the shared ones belongs to, while branches are
    /// evaluated.
    owners: Vec<u32>,
    /// The recurrent state of every branch, which started as a copy of its parent's or of
    /// the shared one. Empty for models without recurrent layers.
    branch_states: HashMap<u32, Vec<Recurrent>>,
    /// For every cached position the smallest lead that an expert chosen for it had over the
    /// best one left out; infinite without experts.
    leads: Vec<f32>,
    n_ctx: usize,
    n_past: usize,
}

fn pre_weights(model: &Model, pre: &Pre) -> Result<PreWeights> {
    let norm = match pre {
        Pre::Norm(t) => t,
        Pre::Hyper(h) => &h.norm,
    };
    Ok(PreWeights {
        norm: model.tensor_f32(norm)?,
    })
}

impl CpuBackend {
    pub fn new(model: Arc<Model>, n_ctx: usize) -> Result<Self> {
        let c = &model.config;
        let n_ctx = n_ctx.clamp(1, c.n_ctx_train);
        let mut layers = Vec::with_capacity(c.n_layer);
        let mut recurrent = Vec::with_capacity(c.n_layer);
        for l in &model.tensors.layers {
            let mut rec = Recurrent::default();
            let mixer = match &l.mixer {
                Mixer::Attention(a) => {
                    let norm = |t: &Option<TensorInfo>| t.as_ref().map(|t| model.tensor_f32(t)).transpose();
                    let indexer = match (&a.indexer, &c.sparse) {
                        (Some(i), Some(sp)) => Some(Indexer {
                            q_norm: model.tensor_f32(&i.q_norm)?,
                            k_norm: model.tensor_f32(&i.k_norm)?,
                            keys: vec![0.0; n_ctx * sp.head_dim],
                            pooled: vec![0.0; (n_ctx / i.block) * sp.head_dim],
                        }),
                        _ => None,
                    };
                    MixerState::Attention {
                        q_norm: norm(&a.q_norm)?,
                        k_norm: norm(&a.k_norm)?,
                        k: vec![0.0; n_ctx * c.kv_dim()],
                        v: vec![0.0; n_ctx * c.kv_dim()],
                        indexer,
                    }
                }
                Mixer::Delta(d) => {
                    let dc = delta_config(&model)?;
                    rec.conv = vec![0.0; (dc.conv_kernel - 1) * dc.conv_dim()];
                    rec.memory = vec![0.0; dc.state_len()];
                    MixerState::Delta {
                        conv: model.tensor_f32(&d.conv)?,
                        dt_bias: model.tensor_f32(&d.dt_bias)?,
                        a: model.tensor_f32(&d.a)?,
                        norm: model.tensor_f32(&d.norm)?,
                    }
                }
            };
            let ple = match (&l.ple, &c.ple) {
                (Some(p), Some(pc)) => {
                    rec.ple_conv = vec![0.0; pc.conv_history() * c.residual_dim()];
                    Some(PleWeights {
                        norm_key: model.tensor_f32(&p.norm_key)?,
                        norm_query: model.tensor_f32(&p.norm_query)?,
                        norm_conv: model.tensor_f32(&p.norm_conv)?,
                        conv: model.tensor_f32(&p.conv)?,
                    })
                }
                _ => None,
            };
            let shared_gate = match &l.ffn {
                Ffn::Moe(MoeTensors { shared: Some(s), .. }) => Some(model.tensor_f32(&s.gate_inp)?),
                _ => None,
            };
            layers.push(Layer {
                ple,
                attn_pre: pre_weights(&model, &l.attn_pre)?,
                mixer,
                ffn_pre: pre_weights(&model, &l.ffn_pre)?,
                shared_gate,
            });
            recurrent.push(rec);
        }
        let rope = Rope::new(
            c.rope.kind,
            c.head_dim,
            c.rope.n_rot,
            c.rope.freq_base,
            c.rope.attn_factor,
            &model.rope_factors(n_ctx)?,
        );
        // Scoring keys rotate like attention keys, but always in the split-half pairing and
        // without the model's frequency factors.
        let index_rope = match &c.sparse {
            Some(sp) if c.rope.n_rot <= sp.head_dim => Some(Rope::new(
                RopeKind::Neox,
                sp.head_dim,
                c.rope.n_rot,
                c.rope.freq_base,
                1.0,
                &vec![1.0; c.rope.n_rot / 2],
            )),
            Some(_) => return Err(Error::Unsupported("sparse attention keys narrower than the rotation".into())),
            None => None,
        };
        let output_pre = pre_weights(&model, &model.tensors.output_pre)?;
        Ok(Self {
            model,
            layers,
            output_pre,
            rope,
            index_rope,
            recurrent,
            checkpoints: Vec::new(),
            tokens: Vec::new(),
            owners: vec![0; n_ctx],
            branch_states: HashMap::new(),
            leads: Vec::new(),
            n_ctx,
            n_past: 0,
        })
    }
}

impl CpuBackend {
    /// The closest decision between two experts in the cached positions, as the difference of
    /// their scores. Where it is no larger than rounding errors another backend may rightly
    /// choose the other expert, and all logits from there on differ.
    pub fn closest_choice(&self) -> f32 {
        self.leads.iter().take(self.n_past).copied().fold(f32::INFINITY, f32::min)
    }
}

fn delta_config(model: &Model) -> Result<&DeltaConfig> {
    model
        .config
        .delta
        .as_ref()
        .ok_or_else(|| Error::InvalidModel("a recurrent layer without its parameters".into()))
}

/// Turn the residual `x` (`[n, residual_dim]`) into the block input (`[n, n_embd]`). With
/// several streams, also returns the weight of each stream for writing the block output
/// back (`[n, n_streams]`, before the sigmoid).
fn read_residual(model: &Model, pre: &Pre, w: &PreWeights, x: &[f32], n: usize) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
    let c = &model.config;
    let mix: &HyperMix = match pre {
        Pre::Norm(_) => return Ok((ops::rms_norm(x, &w.norm, c.norm_eps), None)),
        Pre::Hyper(mix) => mix,
    };
    let (n_embd, n_streams) = (c.n_embd, c.n_streams());
    let share = 1.0 / n_streams as f32;
    // Each stream is normalised on its own.
    let xn = ops::rms_norm_groups(x, &w.norm, n_embd, c.norm_eps);

    // A low-rank bottleneck over all streams decides how much of each element is read...
    let rank = mix.low_rank();
    let width = rank + mix.n_inject;
    let low = ops::linear_parts(model, &mix.down_parts(), width, &xn, n)?;
    let mut hidden = Vec::with_capacity(n * rank);
    let mut inject = Vec::with_capacity(n * mix.n_inject);
    for row in low.chunks_exact(width) {
        hidden.extend(row[..rank].iter().map(|&v| ops::silu(v * share)));
        // ... and, from the same projection, how much each stream takes of the output.
        inject.extend(row[rank..].iter().map(|&v| v * share));
    }
    let gate = ops::linear_layer(model, &mix.up, &hidden, n)?;

    // The block input is the mean of the gated streams.
    let mut mixed = vec![0f32; n * n_embd];
    for ((out, xn), gate) in mixed
        .chunks_exact_mut(n_embd)
        .zip(xn.chunks_exact(n_streams * n_embd))
        .zip(gate.chunks_exact(n_streams * n_embd))
    {
        for (xs, gs) in xn.chunks_exact(n_embd).zip(gate.chunks_exact(n_embd)) {
            for ((o, &x), &g) in out.iter_mut().zip(xs).zip(gs) {
                *o += x * ops::sigmoid(g) * share;
            }
        }
    }
    Ok((mixed, (mix.n_inject > 0).then_some(inject)))
}

/// Add a block's output (`[n, n_embd]`) to the residual: plainly, or to each stream with its
/// own weight, `2 * sigmoid(inject)`, which is one for a zero injection.
fn write_residual(x: &mut [f32], block: &[f32], inject: Option<&[f32]>, n_embd: usize) {
    let Some(inject) = inject else {
        ops::add_assign(x, block);
        return;
    };
    let n_streams = x.len() / block.len();
    for ((xt, bt), it) in x
        .chunks_exact_mut(n_streams * n_embd)
        .zip(block.chunks_exact(n_embd))
        .zip(inject.chunks_exact(n_streams))
    {
        for (xs, &i) in xt.chunks_exact_mut(n_embd).zip(it) {
            let w = 2.0 * ops::sigmoid(i);
            for (x, &b) in xs.iter_mut().zip(bt) {
                *x += b * w;
            }
        }
    }
}

/// The positions each of `n` new tokens attends to when its layer skips blocks of earlier
/// positions: the best-scoring complete blocks within the budget, and the tokens of its
/// own, still incomplete block. An empty list stands for every position so far.
#[allow(clippy::too_many_arguments)]
fn select_positions(
    model: &Model,
    t: &IndexerTensors,
    ix: &mut Indexer,
    rope: &Rope,
    h: &[f32],
    n_past: usize,
    n: usize,
) -> Result<Vec<Vec<u32>>> {
    let c = &model.config;
    let sp = c.sparse.as_ref().expect("an indexer implies sparse attention parameters");
    let (dim, block) = (sp.head_dim, t.block);
    let budget = sp.top_k / block;

    // Remember the scoring key of every new position, and pool the blocks they complete.
    let keys = ops::linear_layer(model, &t.k_proj, h, n)?;
    ix.keys[n_past * dim..(n_past + n) * dim].copy_from_slice(&keys);
    for b in n_past / block..(n_past + n) / block {
        let pooled = pooled_key(ix, rope, b * block..(b + 1) * block, dim, b * block, c.norm_eps);
        ix.pooled[b * dim..(b + 1) * dim].copy_from_slice(&pooled);
    }

    if (n_past + n) / block <= budget {
        return Ok(vec![Vec::new(); n]);
    }
    let q = ops::linear_layer(model, &t.q_proj, h, n)?;
    let mut q = ops::rms_norm(&q, &ix.q_norm, c.norm_eps);
    rope.apply(&mut q, sp.n_head, n_past);
    let pooled = &ix.pooled;
    Ok(q
        .par_chunks_exact(sp.n_head * dim)
        .enumerate()
        .map(|(i, q)| {
            let pos = n_past + i;
            // A block is visible once its last member is.
            let n_blocks = (pos + 1) / block;
            if n_blocks <= budget {
                return Vec::new();
            }
            let blocks = best_blocks(q, &pooled[..n_blocks * dim], dim, budget);
            let mut seen: Vec<u32> = blocks.iter().flat_map(|&b| b * block..(b + 1) * block).map(|p| p as u32).collect();
            seen.extend(n_blocks as u32 * block as u32..=pos as u32);
            seen
        })
        .collect())
}

/// The numbers of the `budget` best of the blocks with these `pooled` keys for a token with
/// the scoring queries `q`, in order; there must be at least as many. Of blocks with the same
/// score the first ones are chosen.
fn best_blocks(q: &[f32], pooled: &[f32], dim: usize, budget: usize) -> Vec<usize> {
    let scale = 1.0 / (dim as f32).sqrt();
    // A block's score is the sum of what each scoring head finds relevant in it.
    let mut scored: Vec<(f32, usize)> = pooled
        .chunks_exact(dim)
        .enumerate()
        .map(|(b, key)| {
            let score: f32 = q.chunks_exact(dim).map(|qh| ops::dot(qh, key).max(0.0)).sum();
            (score * scale, b)
        })
        .collect();
    scored.select_nth_unstable_by(budget - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut blocks: Vec<usize> = scored[..budget].iter().map(|&(_, b)| b).collect();
    blocks.sort_unstable();
    blocks
}

/// [`select_positions`] for the tokens of branches from `base` on, where `visible` has the
/// cached positions of each token's sequence up to itself. Its blocks are those of the
/// sequence: they need not lie side by side in the cache.
#[allow(clippy::too_many_arguments)]
fn select_branch_positions(
    model: &Model,
    t: &IndexerTensors,
    ix: &mut Indexer,
    rope: &Rope,
    h: &[f32],
    n_past: usize,
    base: usize,
    visible: Vec<Vec<u32>>,
) -> Result<Vec<Vec<u32>>> {
    let c = &model.config;
    let sp = c.sparse.as_ref().expect("an indexer implies sparse attention parameters");
    let (dim, block, n) = (sp.head_dim, t.block, visible.len());
    let budget = sp.top_k / block;

    let keys = ops::linear_layer(model, &t.k_proj, h, n)?;
    ix.keys[n_past * dim..(n_past + n) * dim].copy_from_slice(&keys);
    if visible.iter().all(|seen| seen.len() / block <= budget) {
        return Ok(visible);
    }
    let q = ops::linear_layer(model, &t.q_proj, h, n)?;
    let mut q = ops::rms_norm(&q, &ix.q_norm, c.norm_eps);
    let ix = &*ix;
    Ok(q.par_chunks_exact_mut(sp.n_head * dim)
        .zip(visible)
        .map(|(q, seen)| {
            let n_blocks = seen.len() / block;
            if n_blocks <= budget {
                return seen;
            }
            rope.apply(q, sp.n_head, seen.len() - 1);
            // The blocks before the base are the same for all; the others are made here.
            let shared = base / block;
            let mut pooled = ix.pooled[..shared * dim].to_vec();
            for b in shared..n_blocks {
                let members = &seen[b * block..(b + 1) * block];
                pooled.extend(pooled_key(ix, rope, members.iter().map(|&p| p as usize), dim, b * block, c.norm_eps));
            }
            let blocks = best_blocks(q, &pooled, dim, budget);
            let mut chosen: Vec<u32> = blocks.iter().flat_map(|&b| &seen[b * block..(b + 1) * block]).copied().collect();
            chosen.extend(&seen[n_blocks * block..]);
            chosen
        })
        .collect())
}

/// The scoring key of a block of these cached positions, the first of which stands at `first`
/// in its sequence.
fn pooled_key(ix: &Indexer, rope: &Rope, members: impl ExactSizeIterator<Item = usize>, dim: usize, first: usize, eps: f32) -> Vec<f32> {
    let n = members.len() as f32;
    let mut mean = vec![0f32; dim];
    for p in members {
        ops::add_assign(&mut mean, &ix.keys[p * dim..(p + 1) * dim]);
    }
    mean.iter_mut().for_each(|v| *v /= n);
    let mut pooled = ops::rms_norm(&mean, &ix.k_norm, eps);
    rope.apply(&mut pooled, 1, first);
    pooled
}

/// The cached positions of the sequence that ends with the branch token `t` at position `at`:
/// the shared ones, and after them those of its parent and of its own branch.
fn branch_positions(base: usize, t: &BranchToken, owners: &[u32], at: usize) -> Vec<u32> {
    let own = |p: &usize| owners[*p] == t.branch || (t.parent != 0 && owners[*p] == t.parent);
    (0..base).chain((base..=at).filter(own)).map(|p| p as u32).collect()
}

/// Softmax attention over the cached keys and values of earlier positions.
#[allow(clippy::too_many_arguments)]
fn attention_mixer(
    model: &Model,
    t: &AttnTensors,
    state: &mut MixerState,
    rope: &Rope,
    index_rope: Option<&Rope>,
    h: &[f32],
    n_past: usize,
    n: usize,
    branches: Option<(usize, &[BranchToken], &[u32])>,
) -> Result<Vec<f32>> {
    let MixerState::Attention {
        q_norm,
        k_norm,
        k,
        v,
        indexer,
    } = state
    else {
        unreachable!("layer state matches the layer's tensors");
    };
    let c = &model.config;
    let (q_dim, kv_dim, head_dim) = (c.q_dim(), c.kv_dim(), c.head_dim);
    let q_width = if t.gated { 2 * q_dim } else { q_dim };

    let visible = match (&t.indexer, indexer, index_rope, branches) {
        (it, ix, rope, Some((base, tokens, owners))) => {
            let visible = tokens.iter().enumerate().map(|(i, t)| branch_positions(base, t, owners, n_past + i)).collect();
            Some(match (it, ix, rope) {
                (Some(it), Some(ix), Some(rope)) => select_branch_positions(model, it, ix, rope, h, n_past, base, visible)?,
                _ => visible,
            })
        }
        (Some(it), Some(ix), Some(rope), None) => Some(select_positions(model, it, ix, rope, h, n_past, n)?),
        _ => None,
    };

    let qkv = ops::linear_parts(model, &t.qkv_parts(), q_width + 2 * kv_dim, h, n)?;
    let mut q = Vec::with_capacity(n * q_dim);
    let mut gate = Vec::with_capacity(if t.gated { n * q_dim } else { 0 });
    for (i, row) in qkv.chunks_exact(q_width + 2 * kv_dim).enumerate() {
        if t.gated {
            // Each head is `[query | gate]`.
            for head in row[..q_width].chunks_exact(2 * head_dim) {
                q.extend_from_slice(&head[..head_dim]);
                gate.extend_from_slice(&head[head_dim..]);
            }
        } else {
            q.extend_from_slice(&row[..q_width]);
        }
        let at = (n_past + i) * kv_dim;
        k[at..at + kv_dim].copy_from_slice(&row[q_width..q_width + kv_dim]);
        v[at..at + kv_dim].copy_from_slice(&row[q_width + kv_dim..]);
    }
    let k_new = &mut k[n_past * kv_dim..(n_past + n) * kv_dim];
    if let Some(w) = q_norm {
        q = ops::rms_norm(&q, w, c.norm_eps);
    }
    if let Some(w) = k_norm {
        let normed = ops::rms_norm(k_new, w, c.norm_eps);
        k_new.copy_from_slice(&normed);
    }
    match branches {
        None => {
            rope.apply(&mut q, c.n_head, n_past);
            rope.apply(k_new, c.n_head_kv, n_past);
        }
        Some((_, tokens, _)) => {
            for ((q, k), t) in q.chunks_exact_mut(q_dim).zip(k_new.chunks_exact_mut(kv_dim)).zip(tokens) {
                rope.apply(q, c.n_head, t.position);
                rope.apply(k, c.n_head_kv, t.position);
            }
        }
    }

    let mut attn = ops::attention_over(&q, k, v, n_past, c.n_head, c.n_head_kv, head_dim, visible.as_deref());
    for (a, &g) in attn.iter_mut().zip(&gate) {
        *a *= ops::sigmoid(g);
    }
    ops::linear_layer(model, &t.output, &attn, n)
}

/// The recurrent mixer: every value head keeps a matrix that maps keys to values, corrected
/// a little towards each new key/value pair and read with the token's query.
fn delta_mixer(
    model: &Model,
    t: &DeltaTensors,
    state: &MixerState,
    rec: &mut Recurrent,
    h: &[f32],
    n: usize,
) -> Result<Vec<f32>> {
    let MixerState::Delta { conv, dt_bias, a, norm } = state else {
        unreachable!("layer state matches the layer's tensors");
    };
    let c = &model.config;
    let d = delta_config(model)?;
    let (dim, n_k, n_v) = (d.head_dim, d.n_k_heads, d.n_v_heads);
    let (key_dim, value_dim, conv_dim) = (d.key_dim(), d.value_dim(), d.conv_dim());

    let qkvz = ops::linear_parts(model, &t.qkvz_parts(), conv_dim + value_dim, h, n)?;
    let beta_alpha = ops::linear_parts(model, &t.beta_alpha_parts(), 2 * n_v, h, n)?;

    // Queries, keys and values first pass a short causal convolution.
    let mut qkv = Vec::with_capacity(n * conv_dim);
    for row in qkvz.chunks_exact(conv_dim + value_dim) {
        qkv.extend_from_slice(&row[..conv_dim]);
    }
    let mut qkv = ops::causal_conv(&mut rec.conv, &qkv, conv, conv_dim, d.conv_kernel, 1);
    for (i, row) in qkv.chunks_exact_mut(conv_dim).enumerate() {
        row.iter_mut().for_each(|v| *v = ops::silu(*v));
        ops::l2_norm(&mut row[..2 * key_dim], dim, c.norm_eps);
        debug_assert!(i < n);
    }

    // Heads are independent, tokens are not: each head walks the tokens in order.
    // `out` is `[n_v, n, dim]` here and transposed below.
    let mut by_head = vec![0f32; n_v * n * dim];
    by_head
        .par_chunks_mut(n * dim)
        .zip(rec.memory.par_chunks_mut(dim * dim))
        .enumerate()
        .for_each(|(vh, (out, memory))| {
            // Value heads share the key heads in turn.
            let kh = vh % n_k;
            for (i, out) in out.chunks_exact_mut(dim).enumerate() {
                let row = &qkv[i * conv_dim..(i + 1) * conv_dim];
                let q = &row[kh * dim..(kh + 1) * dim];
                let k = &row[key_dim + kh * dim..key_dim + (kh + 1) * dim];
                let v = &row[2 * key_dim + vh * dim..2 * key_dim + (vh + 1) * dim];
                let beta = ops::sigmoid(beta_alpha[i * 2 * n_v + vh]);
                let alpha = beta_alpha[i * 2 * n_v + n_v + vh];
                // `a` is negative, so the memory decays by a factor in (0, 1].
                let decay = (ops::softplus(alpha + dt_bias[vh]) * a[vh]).exp();
                ops::delta_step(memory, q, k, v, decay, beta, out);
            }
        });

    // Normalise each head's output and gate it with `z`.
    let mut out = vec![0f32; n * value_dim];
    for (i, (out, row)) in out.chunks_exact_mut(value_dim).zip(qkvz.chunks_exact(conv_dim + value_dim)).enumerate() {
        let z = &row[conv_dim..];
        for vh in 0..n_v {
            let read = &by_head[(vh * n + i) * dim..(vh * n + i + 1) * dim];
            let normed = ops::rms_norm(read, norm, c.norm_eps);
            for ((o, &x), &z) in out[vh * dim..(vh + 1) * dim].iter_mut().zip(&normed).zip(&z[vh * dim..]) {
                *o = x * if d.sigmoid_gate { ops::sigmoid(z) } else { ops::silu(z) };
            }
        }
    }
    ops::linear_layer(model, &t.output, &out, n)
}

/// Raw bytes of expert `e` in a stack of `n_expert` equally sized matrices.
fn expert<'a>(model: &'a Model, stack: &TensorInfo, e: usize, n_expert: usize) -> Result<&'a [u8]> {
    let data = model.gguf.tensor_data(stack)?;
    let each = data.len() / n_expert;
    if stack.ty.byte_size(stack.n_elements() / n_expert as u64) != Some(each as u64) {
        return Err(Error::Unsupported(format!(
            "tensor `{}`: experts do not start on block boundaries of {}",
            stack.name, stack.ty
        )));
    }
    Ok(&data[e * each..(e + 1) * each])
}

/// Feed-forward block made of many small ones, of which each token uses the few its router
/// scores highest, plus one shared by all tokens.
fn moe_ffn(model: &Model, t: &MoeTensors, shared_gate: Option<&[f32]>, h: &[f32], n: usize, leads: &mut [f32]) -> Result<Vec<f32>> {
    let c = &model.config;
    let m = c.moe.as_ref().expect("expert tensors imply expert parameters");
    let n_embd = c.n_embd;
    let scores = ops::linear_layer(model, &t.router, h, n)?;

    let mut out = vec![0f32; n * n_embd];
    for (((out, x), scores), lead) in out
        .chunks_exact_mut(n_embd)
        .zip(h.chunks_exact(n_embd))
        .zip(scores.chunks_exact(m.n_expert))
        .zip(leads)
    {
        let mut probs = scores.to_vec();
        ops::softmax(&mut probs);
        let mut order: Vec<usize> = (0..m.n_expert).collect();
        order.sort_unstable_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
        let chosen = &order[..m.n_used];
        if let Some(&next) = order.get(m.n_used) {
            *lead = lead.min(scores[chosen[m.n_used - 1]] - scores[next]);
        }
        let total: f32 = chosen.iter().map(|&e| probs[e]).sum();
        for &e in chosen {
            let gate = ops::linear_raw(t.gate.ty, expert(model, &t.gate, e, m.n_expert)?, n_embd, m.n_ff, x, 1)?;
            let up = ops::linear_raw(t.up.ty, expert(model, &t.up, e, m.n_expert)?, n_embd, m.n_ff, x, 1)?;
            let act: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| ops::silu(g) * u).collect();
            let down = ops::linear_raw(t.down.ty, expert(model, &t.down, e, m.n_expert)?, m.n_ff, n_embd, &act, 1)?;
            let weight = probs[e] / total;
            for (o, &d) in out.iter_mut().zip(&down) {
                *o += weight * d;
            }
        }
    }

    if let (Some(s), Some(gate_inp)) = (&t.shared, shared_gate) {
        let up = ops::linear_parts(model, &s.proj.parts(), 2 * m.n_ff_shared, h, n)?;
        let act = ops::swiglu(&up, m.n_ff_shared);
        let down = ops::linear_layer(model, &s.down, &act, n)?;
        for ((out, down), x) in out.chunks_exact_mut(n_embd).zip(down.chunks_exact(n_embd)).zip(h.chunks_exact(n_embd)) {
            let weight = ops::sigmoid(ops::dot(gate_inp, x));
            for (o, &d) in out.iter_mut().zip(down) {
                *o += weight * d;
            }
        }
    }
    Ok(out)
}

/// Rows of the n-gram embedding table for the token at `at` of `tokens`: each n-gram ending
/// there is hashed to one row per head.
fn ple_rows(p: &PleConfig, tokens: &[TokenId], at: usize, rows: &mut Vec<u64>) {
    // The window, newest first. An end token, or the start, cuts it: everything at and
    // before the cut reads as the end token. A token's own end token does not.
    let mut window = vec![tokens[at] as u64; p.ngram];
    let mut cut = false;
    for (back, slot) in window.iter_mut().enumerate().skip(1) {
        cut = cut || back > at || tokens[at - back] == p.eos;
        *slot = if cut { p.eos as u64 } else { tokens[at - back] as u64 };
    }
    for n in 2..=p.ngram {
        let mixed = window[..n]
            .iter()
            .zip(&p.multipliers)
            .fold(0u64, |acc, (&t, &m)| acc ^ t.wrapping_mul(m));
        for g in 0..p.heads_per_ngram {
            let head = (n - 2) * p.heads_per_ngram + g;
            rows.push(mixed % p.head_sizes[head] + p.head_offsets[head]);
        }
    }
}

/// The n-gram embeddings (`[tokens, width]`) of the tokens that these sequences end with; of
/// a longer one the last tokens, as many as the longest n-gram has, are enough.
pub(crate) fn ngram_embeddings<'a>(model: &Model, sequences: impl Iterator<Item = &'a [TokenId]>) -> Result<Vec<f32>> {
    let (Some(p), Some(table)) = (&model.config.ple, &model.tensors.ple_table) else {
        return Err(Error::InvalidModel("n-gram embedding layer without its table".into()));
    };
    let data = model.gguf.tensor_data(table)?;
    let row_bytes = table
        .ty
        .byte_size(p.head_dim as u64)
        .ok_or_else(|| Error::Unsupported(format!("tensor `{}`: rows are not whole blocks", table.name)))?
        as usize;
    let mut rows = Vec::new();
    for tokens in sequences {
        ple_rows(p, tokens, tokens.len() - 1, &mut rows);
    }
    // The rows of each token side by side. They are all over a table that may not be in
    // memory yet: several threads wait for the disk at once.
    let mut emb = vec![0f32; rows.len() * p.head_dim];
    rows.par_iter().zip(emb.par_chunks_exact_mut(p.head_dim)).try_for_each(|(&row, out)| {
        let start = row as usize * row_bytes;
        quant::dequantize(table.ty, &data[start..start + row_bytes], out)
    })?;
    if model.tensors.ple_scale != 1.0 {
        emb.iter_mut().for_each(|v| *v *= model.tensors.ple_scale);
    }
    Ok(emb)
}

/// Add what the n-gram embeddings `emb` of the new tokens say to the residual streams.
/// `smooth` passes rows of these through the convolution with the state they continue.
fn ple_inject(
    model: &Model,
    t: &PleTensors,
    w: &PleWeights,
    emb: &[f32],
    x: &mut [f32],
    n: usize,
    smooth: impl FnOnce(&[f32], &dyn Fn(&mut Recurrent, &[f32]) -> Vec<f32>) -> Vec<f32>,
) -> Result<()> {
    let c = &model.config;
    let p = c.ple.as_ref().expect("the embeddings need it too");
    let (n_embd, n_streams) = (c.n_embd, c.n_streams());

    // How much each stream takes of the embedding's value depends on how well the
    // embedding's key matches what the stream holds.
    let key = ops::linear_layer(model, &t.key, emb, n)?;
    let value = ops::linear_layer(model, &t.value, emb, n)?;
    let key = ops::rms_norm_groups(&key, &w.norm_key, n_embd, c.norm_eps);
    let query = ops::rms_norm_groups(x, &w.norm_query, n_embd, c.norm_eps);
    let mut gated = vec![0f32; x.len()];
    for (((gated, key), query), value) in gated
        .chunks_exact_mut(n_streams * n_embd)
        .zip(key.chunks_exact(n_streams * n_embd))
        .zip(query.chunks_exact(n_streams * n_embd))
        .zip(value.chunks_exact(n_embd))
    {
        for ((gs, ks), qs) in gated.chunks_exact_mut(n_embd).zip(key.chunks_exact(n_embd)).zip(query.chunks_exact(n_embd)) {
            let s = ops::dot(ks, qs) / (n_embd as f32).sqrt();
            // Signed square root, then sigmoid.
            let sign = if s > 0.0 { 1.0 } else if s < 0.0 { -1.0 } else { 0.0 };
            let gate = ops::sigmoid(sign * s.abs().max(1e-6).sqrt());
            for (g, &v) in gs.iter_mut().zip(value) {
                *g = v * gate;
            }
        }
    }

    // A convolution over the last few n-gram spans smooths the injection over time.
    let normed = ops::rms_norm_groups(&gated, &w.norm_conv, n_embd, c.norm_eps);
    let conv = smooth(&normed, &|rec, rows| {
        ops::causal_conv(&mut rec.ple_conv, rows, &w.conv, n_streams * n_embd, p.conv_kernel, p.ngram)
    });
    for ((x, &g), &cv) in x.iter_mut().zip(&gated).zip(&conv) {
        *x += g + ops::silu(cv);
    }
    Ok(())
}

impl CpuBackend {
    /// Evaluate `tokens`, as branches from the given position if there is one, and return
    /// the logits after each of the last `n_out` of them.
    fn run(
        &mut self,
        tokens: &[TokenId],
        n_out: usize,
        branches: Option<(usize, &[BranchToken])>,
    ) -> Result<Vec<Vec<f32>>> {
        let model = &*self.model;
        let c = &model.config;
        let n = tokens.len();
        let n_past = self.n_past;
        let (n_embd, n_streams) = (c.n_embd, c.n_streams());
        self.tokens.truncate(n_past);
        self.tokens.extend_from_slice(tokens);
        self.leads.truncate(n_past);
        self.leads.resize(n_past + n, f32::INFINITY);

        // Every residual stream starts as the token embedding.
        let embd = ops::embed(model, &model.tensors.token_embd, tokens)?;
        let mut x = Vec::with_capacity(n * n_streams * n_embd);
        for row in embd.chunks_exact(n_embd) {
            for _ in 0..n_streams {
                x.extend_from_slice(row);
            }
        }

        let layers = self.layers.iter_mut().zip(&model.tensors.layers).zip(&mut self.recurrent);
        for (l, ((layer, w), rec)) in layers.enumerate() {
            if let (Some(t), Some(pw)) = (&w.ple, &layer.ple) {
                let tokens = &self.tokens;
                match branches {
                    None => {
                        let emb = ngram_embeddings(model, (n_past..n_past + n).map(|at| &tokens[..=at]))?;
                        ple_inject(model, t, pw, &emb, &mut x, n, |rows, conv| conv(rec, rows))?;
                    }
                    // Every token follows those of its own branch.
                    Some((base, new)) => {
                        let sequence = |(i, t)| branch_positions(base, t, &self.owners, n_past + i);
                        let sequences: Vec<Vec<TokenId>> =
                            new.iter().enumerate().map(|at| sequence(at).iter().map(|&p| tokens[p as usize]).collect()).collect();
                        let emb = ngram_embeddings(model, sequences.iter().map(Vec::as_slice))?;
                        let states = &mut self.branch_states;
                        ple_inject(model, t, pw, &emb, &mut x, n, |rows, conv| {
                            let mut out = Vec::with_capacity(rows.len());
                            for (t, row) in new.iter().zip(rows.chunks_exact(n_streams * n_embd)) {
                                let state = states.get_mut(&t.branch).expect("made before the layers");
                                out.extend(conv(&mut state[l], row));
                            }
                            out
                        })?;
                    }
                }
            }

            // Token mixer.
            let (h, inject) = read_residual(model, &w.attn_pre, &layer.attn_pre, &x, n)?;
            let mixed = match &w.mixer {
                Mixer::Attention(t) => {
                    let index_rope = self.index_rope.as_ref();
                    let branches = branches.map(|(base, tokens)| (base, tokens, &self.owners[..]));
                    attention_mixer(model, t, &mut layer.mixer, &self.rope, index_rope, &h, n_past, n, branches)?
                }
                Mixer::Delta(t) => match branches {
                    None => delta_mixer(model, t, &layer.mixer, rec, &h, n)?,
                    // Every token continues the state of its own branch.
                    Some((_, tokens)) => {
                        let mut mixed = Vec::with_capacity(h.len());
                        for (token, h) in tokens.iter().zip(h.chunks_exact(n_embd)) {
                            let state = self.branch_states.get_mut(&token.branch).expect("made before the layers");
                            mixed.extend(delta_mixer(model, t, &layer.mixer, &mut state[l], h, 1)?);
                        }
                        mixed
                    }
                },
            };
            write_residual(&mut x, &mixed, inject.as_deref(), n_embd);

            // Feed-forward.
            let (h, inject) = read_residual(model, &w.ffn_pre, &layer.ffn_pre, &x, n)?;
            let down = feed_forward(model, w, layer, &h, n, &mut self.leads[n_past..])?;
            write_residual(&mut x, &down, inject.as_deref(), n_embd);
        }

        self.n_past += n;
        if n_out == 0 {
            return Ok(Vec::new());
        }
        let last = &x[(n - n_out) * n_streams * n_embd..];
        let (h, _) = read_residual(model, &model.tensors.output_pre, &self.output_pre, last, n_out)?;
        let logits = ops::linear_layer(model, &model.tensors.output, &h, n_out)?;
        Ok(logits.chunks_exact(c.n_vocab).map(<[f32]>::to_vec).collect())
    }
}

impl Backend for CpuBackend {
    fn eval(&mut self, tokens: &[TokenId]) -> Result<Vec<f32>> {
        check_eval_args(tokens, self.n_past, self.n_ctx, self.model.config.n_vocab)?;
        Ok(self.run(tokens, 1, None)?.pop().expect("one row of logits"))
    }

    fn max_branches(&self) -> usize {
        // Branches share the cached keys and values, and have recurrent states of their own.
        MAX_BRANCHES
    }

    fn eval_branches(&mut self, base: usize, tokens: &[BranchToken], n_out: usize) -> Result<Vec<Vec<f32>>> {
        let n_vocab = self.model.config.n_vocab;
        check_branch_args(base, tokens, n_out, self.n_past, self.n_ctx, n_vocab, self.max_branches())?;
        if self.model.config.is_recurrent() {
            for (branch, parent) in new_branches(tokens, |b| self.branch_states.contains_key(&b))? {
                let state = self.branch_states.get(&parent).unwrap_or(&self.recurrent).clone();
                self.branch_states.insert(branch, state);
            }
        }
        for (owner, t) in self.owners[self.n_past..].iter_mut().zip(tokens) {
            *owner = t.branch;
        }
        let ids: Vec<TokenId> = tokens.iter().map(|t| t.token).collect();
        self.run(&ids, n_out, Some((base, tokens)))
    }

    fn n_past(&self) -> usize {
        self.n_past
    }

    fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    fn forget_branches(&mut self, branches: &[u32]) {
        self.branch_states.retain(|branch, _| !branches.contains(branch));
    }

    fn truncate(&mut self, n: usize) {
        if n >= self.n_past {
            return;
        }
        self.branch_states.clear();
        if !self.model.config.is_recurrent() {
            self.n_past = n;
            return;
        }
        // The recurrent state exists only for the positions it was saved at: go back to the
        // latest of those, or to the start.
        self.checkpoints.retain(|(at, _)| *at <= n);
        match self.checkpoints.last() {
            Some((at, state)) => {
                self.n_past = *at;
                self.recurrent.clone_from(state);
            }
            None => {
                self.n_past = 0;
                for rec in &mut self.recurrent {
                    rec.conv.fill(0.0);
                    rec.memory.fill(0.0);
                    rec.ple_conv.fill(0.0);
                }
            }
        }
        self.tokens.truncate(self.n_past);
    }

    fn checkpoint(&mut self) {
        if !self.model.config.is_recurrent() || self.n_past == 0 {
            return;
        }
        self.checkpoints.retain(|(at, _)| *at < self.n_past);
        if self.checkpoints.len() >= super::MAX_CHECKPOINTS {
            let crowded = super::crowded_checkpoint(self.checkpoints.iter().map(|(at, _)| *at)).unwrap_or(0);
            self.checkpoints.remove(crowded);
        }
        self.checkpoints.push((self.n_past, self.recurrent.clone()));
    }

    fn keeps_checkpoints(&self) -> bool {
        self.model.config.is_recurrent()
    }

    fn max_batch(&self) -> usize {
        64
    }

    fn name(&self) -> &'static str {
        "cpu"
    }
}

fn feed_forward(model: &Model, w: &LayerTensors, layer: &Layer, h: &[f32], n: usize, leads: &mut [f32]) -> Result<Vec<f32>> {
    match &w.ffn {
        Ffn::Dense { proj, down } => {
            let n_ff = model.config.n_ff;
            let up = ops::linear_parts(model, &proj.parts(), 2 * n_ff, h, n)?;
            ops::linear_layer(model, down, &ops::swiglu(&up, n_ff), n)
        }
        Ffn::Moe(t) => moe_ffn(model, t, layer.shared_gate.as_deref(), h, n, leads),
    }
}
