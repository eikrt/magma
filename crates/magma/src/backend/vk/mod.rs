//! Vulkan compute backend.

mod buffer;
mod device;
mod kernel;

use std::sync::Arc;

use rayon::prelude::*;

use crate::backend::cpu::ops;
use crate::backend::{Backend, check_eval_args};
use crate::error::{Error, Result};
use crate::model::{Linear, Model};
use crate::tokenizer::TokenId;

pub use buffer::{Buffer, Placement};
pub use device::{Gpu, GpuOptions};
pub use kernel::{Heads, Kernels, Recorder, Rows, Runner, Uploader, Weight};

/// Tokens evaluated per submission during prompt processing.
const MAX_BATCH: usize = 32;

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

struct Layer {
    attn_norm: Buffer,
    /// Fills `[q | k | v]`.
    qkv: Vec<Part>,
    attn_output: Part,
    ffn_norm: Buffer,
    /// Fills `[gate | up]`.
    gate_up: Vec<Part>,
    ffn_down: Part,
    /// `[n_ctx, kv_dim]`
    k: Buffer,
    v: Buffer,
}

/// Activation buffers, each sized for `MAX_BATCH` tokens.
struct Scratch {
    /// Host-visible staging for input embeddings.
    embd: Buffer,
    /// Residual stream `[n_embd]`.
    x: Buffer,
    /// Normalised activations `[n_embd]`.
    h: Buffer,
    qkv: Buffer,
    q: Buffer,
    attn: Buffer,
    up: Buffer,
    act: Buffer,
    /// Attention scores `[n_head, n_ctx]` per token.
    scores: Buffer,
    /// Host-visible logits `[n_vocab]`.
    logits: Buffer,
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
    gpu: Arc<Gpu>,
    model: Arc<Model>,
    n_ctx: usize,
    n_past: usize,
    device_bytes: u64,
}

impl VkBackend {
    pub fn new(model: Arc<Model>, n_ctx: usize, options: &GpuOptions) -> Result<Self> {
        let gpu = Arc::new(Gpu::new(options)?);
        let c = &model.config;
        let n_ctx = n_ctx.clamp(1, c.n_ctx_train);
        let (q_dim, kv_dim) = (c.q_dim(), c.kv_dim());

        // The kernels read activations four at a time and mix attention values in groups.
        if c.n_embd % 4 != 0 || c.n_ff % 4 != 0 || c.head_dim % Kernels::ATTN_DIMS_PER_GROUP != 0 {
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
        let mut parts = Vec::with_capacity(c.n_layer);
        for l in &model.tensors.layers {
            let mut group = |layers: Vec<(&Linear, usize)>| -> Result<Vec<Part>> {
                layers.into_iter().map(|(l, column)| part(l, column)).collect()
            };
            let qkv = group(l.qkv_parts())?;
            let gate_up = group(l.gate_up_parts())?;
            parts.push((qkv, part(&l.attn_output, 0)?, gate_up, part(&l.ffn_down, 0)?));
        }
        let output = part(&model.tensors.output, 0)?;

        let device = |elems: usize| -> Result<Buffer> {
            let b = Buffer::new(&gpu, elems as u64 * 4, Placement::Device)?;
            device_bytes.set(device_bytes.get() + b.size());
            Ok(b)
        };
        let mut layers = Vec::with_capacity(c.n_layer);
        for (l, (qkv, attn_output, gate_up, ffn_down)) in model.tensors.layers.iter().zip(parts) {
            layers.push(Layer {
                attn_norm: uploader.buffer_f32(&gpu, &mut runner, &model.tensor_f32(&l.attn_norm)?)?,
                qkv,
                attn_output,
                ffn_norm: uploader.buffer_f32(&gpu, &mut runner, &model.tensor_f32(&l.ffn_norm)?)?,
                gate_up,
                ffn_down,
                k: device(n_ctx * kv_dim)?,
                v: device(n_ctx * kv_dim)?,
            });
        }
        let output_norm = uploader.buffer_f32(&gpu, &mut runner, &model.tensor_f32(&model.tensors.output_norm)?)?;

        let rope = ops::Rope::new(
            c.rope.kind,
            c.head_dim,
            c.rope.n_rot,
            c.rope.freq_base,
            c.rope.attn_factor,
            &model.rope_factors(n_ctx)?,
        );
        let table = rope_table(&rope, n_ctx);
        let rope_table = uploader.buffer_f32(&gpu, &mut runner, &table)?;
        device_bytes.set(device_bytes.get() + rope_table.size());

        let b = MAX_BATCH;
        let scratch = Scratch {
            embd: Buffer::new(&gpu, (b * c.n_embd) as u64 * 4, Placement::Host)?,
            x: device(b * c.n_embd)?,
            h: device(b * c.n_embd)?,
            qkv: device(b * (q_dim + 2 * kv_dim))?,
            q: device(b * q_dim)?,
            attn: device(b * q_dim)?,
            up: device(b * 2 * c.n_ff)?,
            act: device(b * c.n_ff)?,
            scores: device(b * c.n_head * n_ctx)?,
            logits: Buffer::new(&gpu, c.n_vocab as u64 * 4, Placement::Host)?,
        };

        Ok(Self {
            runner,
            kernels,
            layers,
            output_norm,
            output,
            rope_table,
            scratch,
            gpu,
            model,
            n_ctx,
            n_past: 0,
            device_bytes: device_bytes.get(),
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

    /// Video memory held by weights, caches and activations, in bytes.
    pub fn device_bytes(&self) -> u64 {
        self.device_bytes
    }
}

impl Backend for VkBackend {
    fn eval(&mut self, tokens: &[TokenId]) -> Result<Vec<f32>> {
        let model = &*self.model;
        let c = &model.config;
        check_eval_args(tokens, self.n_past, self.n_ctx, c.n_vocab)?;
        let n = tokens.len();
        if n > MAX_BATCH {
            return Err(Error::InvalidInput(format!(
                "{n} tokens exceed the batch limit of {MAX_BATCH}"
            )));
        }
        let (n_embd, q_dim, kv_dim) = (c.n_embd, c.q_dim(), c.kv_dim());
        let qkv_dim = q_dim + 2 * kv_dim;
        let n_past = self.n_past;
        let heads = Heads {
            n_head: c.n_head,
            n_head_kv: c.n_head_kv,
            head_dim: c.head_dim,
        };

        let embd = ops::embed(model, &model.tensors.token_embd, tokens)?;
        self.scratch.embd.write_f32(0, &embd);

        let (k, s) = (&self.kernels, &self.scratch);
        let (layers, rope_table, output_norm, output) =
            (&self.layers, &self.rope_table, &self.output_norm, &self.output);
        let n_ctx = self.n_ctx;
        let kind = c.rope.kind;
        self.runner.run(|rec| {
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

            for l in layers {
                // Self-attention.
                k.rms_norm(rec, x, &l.attn_norm, h, n_embd, n, c.norm_eps);
                for p in &l.qkv {
                    linear(p, h, &s.qkv, qkv_dim, n, false);
                }
                let q = Rows::new(&s.qkv, 0, qkv_dim);
                let key = Rows::new(&s.qkv, q_dim, qkv_dim);
                let value = Rows::new(&s.qkv, q_dim + kv_dim, qkv_dim);
                let rot = c.rope.n_rot;
                k.rope(rec, q, rope_table, Rows::new(&s.q, 0, q_dim), c.n_head, c.head_dim, rot, kind, n_past, n);
                let cached = Rows::new(&l.k, n_past * kv_dim, kv_dim);
                k.rope(rec, key, rope_table, cached, c.n_head_kv, c.head_dim, rot, kind, n_past, n);
                let cached = Rows::new(&l.v, n_past * kv_dim, kv_dim);
                k.rope(rec, value, rope_table, cached, c.n_head_kv, c.head_dim, 0, kind, n_past, n);
                k.attention(rec, &s.q, &l.k, &l.v, &s.scores, n_ctx, &s.attn, heads, n_past, n);
                linear(&l.attn_output, Rows::new(&s.attn, 0, q_dim), &s.x, n_embd, n, true);

                // Feed-forward.
                k.rms_norm(rec, x, &l.ffn_norm, h, n_embd, n, c.norm_eps);
                for p in &l.gate_up {
                    linear(p, h, &s.up, 2 * c.n_ff, n, false);
                }
                k.swiglu(rec, &s.up, &s.act, c.n_ff, n);
                linear(&l.ffn_down, Rows::new(&s.act, 0, c.n_ff), &s.x, n_embd, n, true);
            }

            // Logits for the last token only.
            k.rms_norm(rec, Rows::new(&s.x, (n - 1) * n_embd, n_embd), output_norm, h, n_embd, 1, c.norm_eps);
            linear(output, h, &s.logits, c.n_vocab, 1, false);
        })?;

        self.n_past += n;
        Ok(self.scratch.logits.read_f32(0, c.n_vocab))
    }

    fn n_past(&self) -> usize {
        self.n_past
    }

    fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    fn truncate(&mut self, n: usize) {
        self.n_past = self.n_past.min(n);
    }

    fn max_batch(&self) -> usize {
        MAX_BATCH
    }

    fn name(&self) -> &'static str {
        "vulkan"
    }
}
