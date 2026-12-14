//! CPU reference backend: a direct, unoptimised f32 implementation of the forward pass.

pub mod ops;

use std::sync::Arc;

use crate::backend::{Backend, check_eval_args};
use crate::error::Result;
use crate::model::Model;
use crate::tokenizer::TokenId;

use ops::Rope;

struct Layer {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    /// `[n_ctx, kv_dim]`
    k: Vec<f32>,
    v: Vec<f32>,
}

pub struct CpuBackend {
    model: Arc<Model>,
    layers: Vec<Layer>,
    output_norm: Vec<f32>,
    rope: Rope,
    n_ctx: usize,
    n_past: usize,
}

impl CpuBackend {
    pub fn new(model: Arc<Model>, n_ctx: usize) -> Result<Self> {
        let c = &model.config;
        let n_ctx = n_ctx.clamp(1, c.n_ctx_train);
        let mut layers = Vec::with_capacity(c.n_layer);
        for l in &model.tensors.layers {
            layers.push(Layer {
                attn_norm: model.tensor_f32(&l.attn_norm)?,
                ffn_norm: model.tensor_f32(&l.ffn_norm)?,
                k: vec![0.0; n_ctx * c.kv_dim()],
                v: vec![0.0; n_ctx * c.kv_dim()],
            });
        }
        let rope = Rope::new(
            c.rope.kind,
            c.head_dim,
            c.rope.n_rot,
            c.rope.freq_base,
            c.rope.attn_factor,
            &model.rope_factors(n_ctx)?,
        );
        let output_norm = model.tensor_f32(&model.tensors.output_norm)?;
        Ok(Self {
            model,
            layers,
            output_norm,
            rope,
            n_ctx,
            n_past: 0,
        })
    }
}

impl Backend for CpuBackend {
    fn eval(&mut self, tokens: &[TokenId]) -> Result<Vec<f32>> {
        let model = &*self.model;
        let c = &model.config;
        check_eval_args(tokens, self.n_past, self.n_ctx, c.n_vocab)?;
        let n = tokens.len();
        let (q_dim, kv_dim) = (c.q_dim(), c.kv_dim());
        let n_past = self.n_past;

        let mut x = ops::embed(model, &model.tensors.token_embd, tokens)?;

        for (layer, w) in self.layers.iter_mut().zip(&model.tensors.layers) {
            // Self-attention.
            let h = ops::rms_norm(&x, &layer.attn_norm, c.norm_eps);
            let qkv = ops::linear_parts(model, &w.qkv_parts(), c.qkv_dim(), &h, n)?;
            let mut q = Vec::with_capacity(n * q_dim);
            for (t, row) in qkv.chunks_exact(q_dim + 2 * kv_dim).enumerate() {
                q.extend_from_slice(&row[..q_dim]);
                let at = (n_past + t) * kv_dim;
                layer.k[at..at + kv_dim].copy_from_slice(&row[q_dim..q_dim + kv_dim]);
                layer.v[at..at + kv_dim].copy_from_slice(&row[q_dim + kv_dim..]);
            }
            self.rope.apply(&mut q, c.n_head, n_past);
            self.rope.apply(
                &mut layer.k[n_past * kv_dim..(n_past + n) * kv_dim],
                c.n_head_kv,
                n_past,
            );
            let attn = ops::attention(&q, &layer.k, &layer.v, n_past, c.n_head, c.n_head_kv, c.head_dim);
            let attn = ops::linear_layer(model, &w.attn_output, &attn, n)?;
            ops::add_assign(&mut x, &attn);

            // Feed-forward.
            let h = ops::rms_norm(&x, &layer.ffn_norm, c.norm_eps);
            let up = ops::linear_parts(model, &w.gate_up_parts(), 2 * c.n_ff, &h, n)?;
            let act = ops::swiglu(&up, c.n_ff);
            let down = ops::linear_layer(model, &w.ffn_down, &act, n)?;
            ops::add_assign(&mut x, &down);
        }

        let last = &x[(n - 1) * c.n_embd..];
        let h = ops::rms_norm(last, &self.output_norm, c.norm_eps);
        let logits = ops::linear_layer(model, &model.tensors.output, &h, 1)?;
        self.n_past += n;
        Ok(logits)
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
        64
    }

    fn name(&self) -> &'static str {
        "cpu"
    }
}
