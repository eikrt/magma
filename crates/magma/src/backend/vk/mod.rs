//! Vulkan compute backend.

mod buffer;
mod device;
mod kernel;

use std::sync::Arc;

use rayon::prelude::*;

use crate::backend::cpu::ops;
use crate::backend::{Backend, BranchToken, check_branch_args, check_eval_args, new_branches};
use crate::error::{Error, Result};
use crate::model::{Ffn, Linear, Mixer, Model, Pre};
use crate::tokenizer::TokenId;

pub use buffer::{Buffer, Placement};
pub use device::{Gpu, GpuOptions};
pub use kernel::{DeltaHeads, Heads, Kernels, Recorder, Rows, Runner, Uploader, Weight};

/// Tokens evaluated per submission during prompt processing.
const MAX_BATCH: usize = 32;

/// Guessed tokens that can be checked along with a certain one in one submission.
const MAX_DRAFT: usize = 7;

/// Branch tokens whose logits one call returns.
const MAX_BRANCHES: usize = 16;

/// Tokens whose logits can be read after one submission.
const MAX_LOGIT_ROWS: usize = if MAX_BRANCHES > MAX_DRAFT + 1 { MAX_BRANCHES } else { MAX_DRAFT + 1 };

/// Saved recurrent states kept for going back to an earlier position.
const MAX_CHECKPOINTS: usize = 3;

/// `[position][pair][cos, sin]` rotation table, scaled by `scale`.
pub fn rope_table(rope: &ops::Rope, n_positions: usize) -> Vec<f32> {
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
struct Part {
    weight: Weight,
    bias: Option<Buffer>,
    column: usize,
}

/// What mixes information between positions in a block.
enum MixerState {
    Attention {
        /// Fills `[q | k | v]`, where with `gated` each query head is `[query | gate]`.
        qkv: Vec<Part>,
        /// The output is multiplied by the sigmoid of the gates.
        gated: bool,
        /// Per-head norm weights of queries and keys.
        q_norm: Option<Buffer>,
        k_norm: Option<Buffer>,
        output: Part,
        /// `[n_ctx, kv_dim]`
        k: Buffer,
        v: Buffer,
    },
    Delta {
        /// Fills `[q | k | v | z]`.
        qkvz: Vec<Part>,
        /// Fills `[beta | alpha]`.
        beta_alpha: Vec<Part>,
        /// `[kernel, conv_dim]` taps of the convolution over `[q | k | v]`.
        conv: Buffer,
        /// `[decay bias | decay rate]`, one of each per value head.
        rates: Buffer,
        /// `[head_dim]`
        norm: Buffer,
        output: Part,
        /// Where this layer's state starts in the recurrent buffer, in elements: the
        /// memories of the value heads, then the convolution's history.
        state: usize,
    },
}

struct Layer {
    attn_norm: Buffer,
    mixer: MixerState,
    ffn_norm: Buffer,
    /// Fills `[gate | up]`.
    gate_up: Vec<Part>,
    ffn_down: Part,
}

/// Activation buffers, each sized for `MAX_BATCH` tokens.
struct Scratch {
    /// Host-visible staging for input embeddings.
    embd: Buffer,
    /// Residual stream `[n_embd]`.
    x: Buffer,
    /// Normalised activations `[n_embd]`.
    h: Buffer,
    /// Projections of the mixer: `[q | k | v]` or `[q | k | v | z]`.
    qkv: Buffer,
    /// Queries and keys after their norm, before rotation.
    normed: Buffer,
    q: Buffer,
    /// Output of the mixer before its output projection.
    attn: Buffer,
    /// Delta layers: `[beta | alpha]`, `[q | k | v]` after the convolution, normalised
    /// `[q | k]`, and what was read from the memories.
    beta_alpha: Buffer,
    conv: Buffer,
    qk: Buffer,
    read: Buffer,
    up: Buffer,
    act: Buffer,
    /// Attention scores `[n_head, n_ctx]` per token.
    scores: Buffer,
    /// Host-visible integers for the tokens of branches: the branch of each of the `n_ctx`
    /// positions, then the parent and the position of each token of a batch.
    branches: Buffer,
    /// Host-visible logits `[n_vocab]` for up to `MAX_LOGIT_ROWS` tokens.
    logits: Buffer,
}

/// The state of all recurrent layers, which cannot be cut back to an earlier position the
/// way a key/value cache can: it is saved at chosen positions instead.
struct Recurrent {
    /// Empty (one element) for models without recurrent layers.
    state: Buffer,
    /// Elements in use.
    len: usize,
    /// `(position, state there)`, oldest first.
    checkpoints: Vec<(usize, Buffer)>,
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

impl Recurrent {
    fn restore(&self, rec: &Recorder<'_>) {
        let bytes = self.len as u64 * 4;
        match self.pending {
            None => {}
            Some(Restore::Zero) => rec.zero(&self.state, 0, bytes),
            Some(Restore::Checkpoint(i)) => rec.copy(&self.checkpoints[i].1, 0, &self.state, 0, bytes),
        }
    }
}

pub struct VkBackend {
    // Field order is drop order: everything that owns GPU objects goes before `gpu`'s last
    // reference is released (each object also holds its own `Arc<Gpu>`).
    runner: Runner,
    kernels: Kernels,
    layers: Vec<Layer>,
    output_norm: Buffer,
    output: Part,
    rope_table: Buffer,
    scratch: Scratch,
    recurrent: Recurrent,
    /// The recurrent state of every branch, laid out like the shared one, of which it
    /// started as a copy (or of its parent's). Empty for models without recurrent layers.
    branch_states: Vec<(u32, Buffer)>,
    gpu: Arc<Gpu>,
    model: Arc<Model>,
    n_ctx: usize,
    n_past: usize,
    device_bytes: u64,
    /// Host time spent looking up embeddings and reading back logits.
    host_time: [std::time::Duration; 2],
}

fn unsupported(what: &str) -> Error {
    Error::Unsupported(format!("{what} on the Vulkan backend (use the CPU backend)"))
}

impl VkBackend {
    pub fn new(model: Arc<Model>, n_ctx: usize, options: &GpuOptions) -> Result<Self> {
        let c = &model.config;
        // Refuse what cannot run before touching the device.
        let Pre::Norm(output_norm) = &model.tensors.output_pre else {
            return Err(unsupported("this model's output head"));
        };
        for l in &model.tensors.layers {
            let plain = l.ple.is_none()
                && matches!(l.attn_pre, Pre::Norm(_))
                && matches!(l.ffn_pre, Pre::Norm(_))
                && matches!(l.ffn, Ffn::Dense { .. });
            let mixer = match &l.mixer {
                // Gated queries are unpacked by their norm.
                Mixer::Attention(a) => a.indexer.is_none() && (!a.gated || a.q_norm.is_some()),
                Mixer::Delta(_) => c.delta.is_some(),
            };
            if !plain || !mixer {
                return Err(unsupported("this model's layers"));
            }
        }
        let delta = c.delta.as_ref();

        let gpu = Arc::new(Gpu::new(options)?);
        let n_ctx = n_ctx.clamp(1, c.n_ctx_train);
        let (q_dim, kv_dim) = (c.q_dim(), c.kv_dim());

        // The kernels read activations four at a time and mix attention values in groups.
        let delta_widths = delta.map_or(true, |d| d.head_dim % 4 == 0);
        if c.n_embd % 4 != 0 || c.n_ff % 4 != 0 || c.head_dim % Kernels::ATTN_DIMS_PER_GROUP != 0 || !delta_widths {
            return Err(Error::Unsupported(format!(
                "the Vulkan backend needs layer widths that are multiples of 4 and a head dimension \
                 that is a multiple of {} (model has n_embd {}, n_ff {}, head_dim {})",
                Kernels::ATTN_DIMS_PER_GROUP,
                c.n_embd,
                c.n_ff,
                c.head_dim
            )));
        }
        let kernels = Kernels::new(&gpu)?;
        let mut runner = Runner::new(&gpu)?;
        let mut uploader = Uploader::new(&gpu)?;
        let device_bytes = std::cell::Cell::new(0u64);

        let mut part = |l: &Linear, column: usize| -> Result<Part> {
            let t = &l.weight;
            let weight = Weight::upload(
                &gpu,
                &mut runner,
                &mut uploader,
                t.ty,
                model.gguf.tensor_data(t)?,
                t.dims[0] as usize,
                t.dims[1] as usize,
            )
            .map_err(|e| match e {
                Error::Unsupported(m) => Error::Unsupported(format!("tensor `{}`: {m}", t.name)),
                other => other,
            })?;
            let bias = match &l.bias {
                Some(b) => Some(uploader.buffer_f32(&gpu, &mut runner, &model.tensor_f32(b)?)?),
                None => None,
            };
            let bias_bytes = bias.as_ref().map_or(0, |b| b.size());
            device_bytes.set(device_bytes.get() + weight.buffer.size() + bias_bytes);
            Ok(Part {
                weight,
                bias,
                column,
            })
        };
        let device = |elems: usize| -> Result<Buffer> {
            let b = Buffer::new(&gpu, elems.max(1) as u64 * 4, Placement::Device)?;
            device_bytes.set(device_bytes.get() + b.size());
            Ok(b)
        };

        let mut layers = Vec::with_capacity(c.n_layer);
        let mut recurrent_len = 0;
        for l in &model.tensors.layers {
            let mut group = |layers: Vec<(&Linear, usize)>| -> Result<Vec<Part>> {
                layers.into_iter().map(|(l, column)| part(l, column)).collect()
            };
            let mixer = match &l.mixer {
                Mixer::Attention(a) => MixerState::Attention {
                    qkv: group(a.qkv_parts())?,
                    gated: a.gated,
                    q_norm: None,
                    k_norm: None,
                    output: group(vec![(&a.output, 0)])?.remove(0),
                    k: device(n_ctx * kv_dim)?,
                    v: device(n_ctx * kv_dim)?,
                },
                Mixer::Delta(t) => {
                    let d = delta.expect("checked above");
                    let state = recurrent_len;
                    recurrent_len += d.state_len() + (d.conv_kernel - 1) * d.conv_dim();
                    MixerState::Delta {
                        qkvz: group(t.qkvz_parts())?,
                        beta_alpha: group(t.beta_alpha_parts())?,
                        conv: Buffer::new(&gpu, 4, Placement::Device)?,
                        rates: Buffer::new(&gpu, 4, Placement::Device)?,
                        norm: Buffer::new(&gpu, 4, Placement::Device)?,
                        output: group(vec![(&t.output, 0)])?.remove(0),
                        state,
                    }
                }
            };
            let Ffn::Dense { proj, down } = &l.ffn else {
                unreachable!("checked above");
            };
            let gate_up = group(proj.parts())?;
            let ffn_down = part(down, 0)?;
            layers.push((mixer, gate_up, ffn_down));
        }
        let output = part(&model.tensors.output, 0)?;

        // Small tensors that are read as plain numbers.
        let mut small = |data: &[f32]| -> Result<Buffer> {
            let b = uploader.buffer_f32(&gpu, &mut runner, data)?;
            device_bytes.set(device_bytes.get() + b.size());
            Ok(b)
        };
        let mut built = Vec::with_capacity(c.n_layer);
        for (l, (mut mixer, gate_up, ffn_down)) in model.tensors.layers.iter().zip(layers) {
            let (Pre::Norm(attn_norm), Pre::Norm(ffn_norm)) = (&l.attn_pre, &l.ffn_pre) else {
                unreachable!("checked above");
            };
            match (&l.mixer, &mut mixer) {
                (Mixer::Attention(a), MixerState::Attention { q_norm, k_norm, .. }) => {
                    for (tensor, slot) in [(&a.q_norm, q_norm), (&a.k_norm, k_norm)] {
                        if let Some(t) = tensor {
                            let w = model.tensor_f32(t)?;
                            if w.len() != c.head_dim {
                                return Err(Error::InvalidModel(format!("tensor `{}`: unexpected size", t.name)));
                            }
                            *slot = Some(small(&w)?);
                        }
                    }
                }
                (Mixer::Delta(t), MixerState::Delta { conv, rates, norm, .. }) => {
                    let d = delta.expect("checked above");
                    let taps = model.tensor_f32(&t.conv)?;
                    let mut both = model.tensor_f32(&t.dt_bias)?;
                    both.extend(model.tensor_f32(&t.a)?);
                    let weight = model.tensor_f32(&t.norm)?;
                    if taps.len() != d.conv_kernel * d.conv_dim() || both.len() != 2 * d.n_v_heads || weight.len() != d.head_dim {
                        return Err(Error::InvalidModel(format!(
                            "the tensors around `{}` do not have the sizes the model's parameters call for",
                            t.conv.name
                        )));
                    }
                    *conv = small(&taps)?;
                    *rates = small(&both)?;
                    *norm = small(&weight)?;
                }
                _ => unreachable!("built from the same layer"),
            }
            built.push(Layer {
                attn_norm: small(&model.tensor_f32(attn_norm)?)?,
                mixer,
                ffn_norm: small(&model.tensor_f32(ffn_norm)?)?,
                gate_up,
                ffn_down,
            });
        }
        let layers = built;
        let output_norm = small(&model.tensor_f32(output_norm)?)?;

        let rope = ops::Rope::new(
            c.rope.kind,
            c.head_dim,
            c.rope.n_rot,
            c.rope.freq_base,
            c.rope.attn_factor,
            &model.rope_factors(n_ctx)?,
        );
        let rope_table = small(&rope_table(&rope, n_ctx))?;

        let b = MAX_BATCH;
        // Widths of the delta layers' activations; nothing without such layers.
        let (key_dim, value_dim, conv_dim, n_v) =
            delta.map_or((0, 0, 0, 0), |d| (d.key_dim(), d.value_dim(), d.conv_dim(), d.n_v_heads));
        let scratch = Scratch {
            embd: Buffer::new(&gpu, (b * c.n_embd) as u64 * 4, Placement::Host)?,
            x: device(b * c.n_embd)?,
            h: device(b * c.n_embd)?,
            qkv: device(b * (2 * q_dim + 2 * kv_dim).max(conv_dim + value_dim))?,
            normed: device(b * q_dim.max(kv_dim))?,
            q: device(b * q_dim)?,
            attn: device(b * q_dim.max(value_dim))?,
            beta_alpha: device(b * 2 * n_v)?,
            conv: device(b * conv_dim)?,
            qk: device(b * 2 * key_dim)?,
            read: device(b * value_dim)?,
            up: device(b * 2 * c.n_ff)?,
            act: device(b * c.n_ff)?,
            scores: device(b * c.n_head * n_ctx)?,
            branches: Buffer::new(&gpu, (n_ctx + 2 * b) as u64 * 4, Placement::Host)?,
            logits: Buffer::new(&gpu, (MAX_LOGIT_ROWS * c.n_vocab) as u64 * 4, Placement::Host)?,
        };
        let recurrent = Recurrent {
            state: device(recurrent_len)?,
            len: recurrent_len,
            checkpoints: Vec::new(),
            // Fresh video memory holds anything.
            pending: Some(Restore::Zero),
        };

        Ok(Self {
            runner,
            kernels,
            layers,
            output_norm,
            output,
            rope_table,
            scratch,
            recurrent,
            branch_states: Vec::new(),
            gpu,
            model,
            n_ctx,
            n_past: 0,
            device_bytes: device_bytes.get(),
            host_time: Default::default(),
        })
    }

    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    /// Measure GPU time per kernel from now on; see [`VkBackend::profile`].
    pub fn enable_profiling(&mut self) -> Result<()> {
        self.runner.enable_profiling()
    }

    /// `(kernel, dispatches, total milliseconds)` since profiling was enabled, slowest first.
    pub fn profile(&self) -> Vec<(&'static str, u64, f64)> {
        self.runner.profile()
    }

    /// Host time by phase, in milliseconds, since the backend was created or
    /// [`VkBackend::reset_host_profile`] was called.
    pub fn host_profile(&self) -> [(&'static str, f64); 4] {
        let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
        [
            ("embed", ms(self.host_time[0])),
            ("record", ms(self.runner.host_time[0])),
            ("submit+wait", ms(self.runner.host_time[1])),
            ("read logits", ms(self.host_time[1])),
        ]
    }

    pub fn reset_host_profile(&mut self) {
        self.host_time = Default::default();
        self.runner.host_time = Default::default();
    }

    /// Video memory held by weights, caches and activations, in bytes (saved recurrent
    /// states come on top).
    pub fn device_bytes(&self) -> u64 {
        self.device_bytes
    }
}

impl VkBackend {
    /// Evaluate `tokens` and leave the logits after each of the last `n_out` of them in
    /// `scratch.logits`. With `branches`, the tokens are those of branches that share the
    /// positions before the one given (see [`Backend::eval_branches`]).
    fn run(&mut self, tokens: &[TokenId], n_out: usize, branches: Option<(usize, &[BranchToken])>) -> Result<()> {
        // Branches that start here get a copy of the state they continue.
        let mut forks = Vec::new();
        if let (Some((_, tokens)), true) = (branches, self.model.config.is_recurrent()) {
            let states = &self.branch_states;
            let at = |branch: u32| states.iter().position(|&(b, _)| b == branch);
            for (branch, parent) in new_branches(tokens, |b| at(b).is_some())? {
                forks.push((branch, at(parent)));
            }
            for &(branch, _) in &forks {
                let state = Buffer::new(&self.gpu, self.recurrent.len.max(1) as u64 * 4, Placement::Device)?;
                self.branch_states.push((branch, state));
            }
        }
        let n_known = self.branch_states.len() - forks.len();
        let model = &*self.model;
        let c = &model.config;
        check_eval_args(tokens, self.n_past, self.n_ctx, c.n_vocab)?;
        let n = tokens.len();
        if n > MAX_BATCH {
            return Err(Error::InvalidInput(format!(
                "{n} tokens exceed the batch limit of {MAX_BATCH}"
            )));
        }
        // Where the parents and the positions of the tokens are in the buffer of branches.
        let (parents_at, positions_at) = (self.n_ctx, self.n_ctx + MAX_BATCH);
        if let Some((_, tokens)) = branches {
            let ints = |f: fn(&BranchToken) -> u32| tokens.iter().map(f).collect::<Vec<u32>>();
            let meta = &mut self.scratch.branches;
            meta.write(self.n_past * 4, bytemuck::cast_slice(&ints(|t| t.branch)));
            meta.write(parents_at * 4, bytemuck::cast_slice(&ints(|t| t.parent)));
            meta.write(positions_at * 4, bytemuck::cast_slice(&ints(|t| t.position as u32)));
        }
        let (n_embd, q_dim, kv_dim, head_dim) = (c.n_embd, c.q_dim(), c.kv_dim(), c.head_dim);
        let n_past = self.n_past;
        let heads = Heads {
            n_head: c.n_head,
            n_head_kv: c.n_head_kv,
            head_dim,
        };

        let started = std::time::Instant::now();
        let embd = ops::embed(model, &model.tensors.token_embd, tokens)?;
        self.scratch.embd.write_f32(0, &embd);
        self.host_time[0] += started.elapsed();

        let (k, s) = (&self.kernels, &self.scratch);
        let (layers, rope_table, output_norm, output) =
            (&self.layers, &self.rope_table, &self.output_norm, &self.output);
        let recurrent = &self.recurrent;
        let branch_states = &self.branch_states;
        // The tokens that continue one recurrent state, in order: all of them, or with
        // branches each on its own.
        let runs: Vec<(&Buffer, usize, usize)> = match branches {
            Some((_, tokens)) if c.is_recurrent() => tokens
                .iter()
                .enumerate()
                .map(|(i, t)| {
                    let state = branch_states.iter().find(|(b, _)| *b == t.branch).expect("made above");
                    (&state.1, i, 1)
                })
                .collect(),
            _ => vec![(&recurrent.state, 0, n)],
        };
        let n_ctx = self.n_ctx;
        let kind = c.rope.kind;
        let positions = branches.map(|_| (&s.branches, positions_at));
        let masked = branches.map(|(base, _)| (&s.branches, base, parents_at));
        self.runner.run(|rec| {
            recurrent.restore(rec);
            for (i, &(_, parent)) in forks.iter().enumerate() {
                let from = parent.map_or(&recurrent.state, |p| &branch_states[p].1);
                rec.copy(from, 0, &branch_states[n_known + i].1, 0, recurrent.len as u64 * 4);
            }
            rec.copy(&s.embd, 0, &s.x, 0, (n * n_embd) as u64 * 4);
            let x = Rows::new(&s.x, 0, n_embd);
            let h = Rows::new(&s.h, 0, n_embd);
            // `dst (+)= W src + b`, written at the part's column of rows `stride` wide.
            let linear = |p: &Part, src: Rows<'_>, dst: &Buffer, stride: usize, n_tok: usize, accumulate: bool| {
                let out = Rows::new(dst, p.column, stride);
                k.matmul(rec, &p.weight, src, out, n_tok, accumulate);
                if let Some(bias) = &p.bias {
                    k.add_bias(rec, bias, out, p.weight.n_out, n_tok);
                }
            };

            // `dst = W h + b` for every part of every `(parts, dst, stride)`. The matmuls are
            // independent (parts write columns of their own), so they run together.
            let project = |sets: &[(&[Part], &Buffer, usize)]| {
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

            for l in layers {
                k.rms_norm(rec, x, &l.attn_norm, h, n_embd, n, c.norm_eps);
                match &l.mixer {
                    MixerState::Attention {
                        qkv,
                        gated,
                        q_norm,
                        k_norm,
                        output,
                        k: keys,
                        v: values,
                    } => {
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
                        k.rope_at(rec, q, rope_table, Rows::new(&s.q, 0, q_dim), c.n_head, head_dim, rot, kind, n_past, positions, n);

                        let mut key = Rows::new(&s.qkv, q_width, width);
                        if let Some(w) = k_norm {
                            let normed = Rows::new(&s.normed, 0, kv_dim);
                            k.norm_groups(rec, key, head_dim, Some(w), normed, head_dim, c.n_head_kv, n, c.norm_eps);
                            key = normed;
                        }
                        let cached = Rows::new(keys, n_past * kv_dim, kv_dim);
                        k.rope_at(rec, key, rope_table, cached, c.n_head_kv, head_dim, rot, kind, n_past, positions, n);

                        let value = Rows::new(&s.qkv, q_width + kv_dim, width);
                        let cached = Rows::new(values, n_past * kv_dim, kv_dim);
                        k.rope(rec, value, rope_table, cached, c.n_head_kv, head_dim, 0, kind, n_past, n);

                        k.attention_from(rec, &s.q, keys, values, &s.scores, n_ctx, &s.attn, heads, n_past, n, masked);
                        let attn = Rows::new(&s.attn, 0, q_dim);
                        if *gated {
                            let gates = Rows::new(&s.qkv, head_dim, width);
                            k.gate(rec, gates, q_head, attn, head_dim, c.n_head, n, false);
                        }
                        linear(output, attn, &s.x, n_embd, n, true);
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
                            k.causal_conv(rec, state, history, input, conv, mixed, conv_dim, d.conv_kernel, count, true);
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
                        linear(output, out, &s.x, n_embd, n, true);
                    }
                }

                // Feed-forward.
                k.rms_norm(rec, x, &l.ffn_norm, h, n_embd, n, c.norm_eps);
                project(&[(&l.gate_up, &s.up, 2 * c.n_ff)]);
                k.swiglu(rec, &s.up, &s.act, c.n_ff, n);
                linear(&l.ffn_down, Rows::new(&s.act, 0, c.n_ff), &s.x, n_embd, n, true);
            }

            // Logits for the last tokens only.
            if n_out == 0 {
                return;
            }
            k.rms_norm(rec, Rows::new(&s.x, (n - n_out) * n_embd, n_embd), output_norm, h, n_embd, n_out, c.norm_eps);
            linear(output, h, &s.logits, c.n_vocab, n_out, false);
        })?;

        self.recurrent.pending = None;
        self.n_past += n;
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

impl Backend for VkBackend {
    fn eval(&mut self, tokens: &[TokenId]) -> Result<Vec<f32>> {
        self.run(tokens, 1, None)?;
        Ok(self.read_logits(0))
    }

    fn eval_each(&mut self, tokens: &[TokenId]) -> Result<Vec<Vec<f32>>> {
        if tokens.len() > MAX_DRAFT + 1 {
            return Err(Error::InvalidInput(format!(
                "logits for {} tokens were asked for at once; the limit is {}",
                tokens.len(),
                MAX_DRAFT + 1
            )));
        }
        self.run(tokens, tokens.len(), None)?;
        Ok((0..tokens.len()).map(|row| self.read_logits(row)).collect())
    }

    fn max_branches(&self) -> usize {
        // Branches share the cached keys and values, and have recurrent states of their own.
        MAX_BRANCHES
    }

    fn eval_branches(&mut self, base: usize, tokens: &[BranchToken], n_out: usize) -> Result<Vec<Vec<f32>>> {
        let n_vocab = self.model.config.n_vocab;
        check_branch_args(base, tokens, n_out, self.n_past, self.n_ctx, n_vocab, self.max_branches())?;
        let ids: Vec<TokenId> = tokens.iter().map(|t| t.token).collect();
        self.run(&ids, n_out, Some((base, tokens)))?;
        Ok((0..n_out).map(|row| self.read_logits(row)).collect())
    }

    fn n_past(&self) -> usize {
        self.n_past
    }

    fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    fn forget_branches(&mut self, branches: &[u32]) {
        self.branch_states.retain(|(branch, _)| !branches.contains(branch));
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
        // latest of those, or to the start. The state itself changes with the next
        // evaluation.
        let r = &mut self.recurrent;
        r.checkpoints.retain(|(at, _)| *at <= n);
        match r.checkpoints.len().checked_sub(1) {
            Some(last) => {
                self.n_past = r.checkpoints[last].0;
                r.pending = Some(Restore::Checkpoint(last));
            }
            None => {
                self.n_past = 0;
                r.pending = Some(Restore::Zero);
            }
        }
    }

    fn checkpoint(&mut self) {
        if !self.model.config.is_recurrent() || self.n_past == 0 {
            return;
        }
        let n_past = self.n_past;
        let r = &mut self.recurrent;
        // A state that is still to be restored is one of the checkpoints already, at this
        // very position.
        if r.pending.is_some() {
            return;
        }
        r.checkpoints.retain(|(at, _)| *at < n_past);
        // Reuse the oldest checkpoint's memory once there are enough of them.
        let buffer = if r.checkpoints.len() >= MAX_CHECKPOINTS {
            Ok(r.checkpoints.remove(0).1)
        } else {
            Buffer::new(&self.gpu, r.len.max(1) as u64 * 4, Placement::Device)
        };
        // Without video memory to spare there is no checkpoint; going back then costs a
        // re-evaluation from an earlier one.
        let Ok(buffer) = buffer else { return };
        let (state, bytes) = (&r.state, r.len as u64 * 4);
        if self.runner.run(|rec| rec.copy(state, 0, &buffer, 0, bytes)).is_ok() {
            r.checkpoints.push((n_past, buffer));
        }
    }

    fn keeps_checkpoints(&self) -> bool {
        self.model.config.is_recurrent()
    }

    fn max_batch(&self) -> usize {
        MAX_BATCH
    }

    fn name(&self) -> &'static str {
        "vulkan"
    }
}
