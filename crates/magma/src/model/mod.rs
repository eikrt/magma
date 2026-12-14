//! Model description derived from GGUF metadata: hyper-parameters and the tensors of each
//! layer. Covers pre-norm decoder-only transformers with RMSNorm, rotary positions, grouped
//! attention heads and a SiLU-gated feed-forward block (`phi3`, `llama`, `qwen2`).

use std::path::Path;
use std::sync::Arc;

use crate::error::{Error, Result};
use crate::gguf::{Gguf, TensorInfo};
use crate::quant;
use crate::tokenizer::Tokenizer;

/// Architectures (`general.architecture`) this runtime can run, with their RoPE pairing.
const ARCHITECTURES: &[(&str, RopeKind)] = &[
    ("phi3", RopeKind::Neox),
    ("qwen2", RopeKind::Neox),
    ("llama", RopeKind::Norm),
];

/// Which dimensions of a head form a rotation pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeKind {
    /// Pairs are `(i, i + n_rot/2)`.
    Neox,
    /// Pairs are `(2i, 2i + 1)`.
    Norm,
}

/// Rotary position embedding parameters.
#[derive(Debug, Clone)]
pub struct RopeConfig {
    pub kind: RopeKind,
    /// Number of leading dimensions of each head that are rotated.
    pub n_rot: usize,
    pub freq_base: f32,
    /// Magnitude applied to the rotated dimensions of both Q and K.
    pub attn_factor: f32,
    /// Context length the model was trained with before long-context scaling.
    pub n_ctx_orig: usize,
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub arch: String,
    pub name: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_vocab: usize,
    pub n_ctx_train: usize,
    pub norm_eps: f32,
    pub rope: RopeConfig,
}

impl ModelConfig {
    /// Width of the query projection (`n_head * head_dim`).
    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }

    /// Width of the key and value projections (`n_head_kv * head_dim`).
    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    /// Width of the concatenated `[q | k | v]` projection.
    pub fn qkv_dim(&self) -> usize {
        self.q_dim() + 2 * self.kv_dim()
    }
}

/// A linear layer: `y = W x (+ b)`.
#[derive(Debug, Clone)]
pub struct Linear {
    /// `[n_in, n_out]`
    pub weight: TensorInfo,
    pub bias: Option<TensorInfo>,
}

impl Linear {
    pub fn n_in(&self) -> usize {
        self.weight.dims[0] as usize
    }

    pub fn n_out(&self) -> usize {
        self.weight.dims[1] as usize
    }
}

/// The query/key/value projections of a block.
#[derive(Debug, Clone)]
pub enum AttnProj {
    /// One matrix producing `[q | k | v]`.
    Fused(Linear),
    Split { q: Linear, k: Linear, v: Linear },
}

/// The first half of the feed-forward block; its output is `silu(gate) * up`.
#[derive(Debug, Clone)]
pub enum FfnProj {
    /// One matrix producing `[gate | up]`.
    Fused(Linear),
    Split { gate: Linear, up: Linear },
}

/// Tensors of one transformer block.
#[derive(Debug, Clone)]
pub struct LayerTensors {
    pub attn_norm: TensorInfo,
    pub attn_proj: AttnProj,
    pub attn_output: Linear,
    pub ffn_norm: TensorInfo,
    pub ffn_proj: FfnProj,
    pub ffn_down: Linear,
}

impl LayerTensors {
    /// The linear layers that together fill a `[q | k | v]` row, with the column each
    /// starts at.
    pub fn qkv_parts(&self) -> Vec<(&Linear, usize)> {
        match &self.attn_proj {
            AttnProj::Fused(l) => vec![(l, 0)],
            AttnProj::Split { q, k, v } => vec![(q, 0), (k, q.n_out()), (v, q.n_out() + k.n_out())],
        }
    }

    /// The linear layers that together fill a `[gate | up]` row, with the column each
    /// starts at.
    pub fn gate_up_parts(&self) -> Vec<(&Linear, usize)> {
        match &self.ffn_proj {
            FfnProj::Fused(l) => vec![(l, 0)],
            FfnProj::Split { gate, up } => vec![(gate, 0), (up, gate.n_out())],
        }
    }

    fn linears(&self) -> Vec<&Linear> {
        let mut v: Vec<&Linear> = self.qkv_parts().into_iter().map(|(l, _)| l).collect();
        v.push(&self.attn_output);
        v.extend(self.gate_up_parts().into_iter().map(|(l, _)| l));
        v.push(&self.ffn_down);
        v
    }
}

#[derive(Debug, Clone)]
pub struct ModelTensors {
    pub token_embd: TensorInfo,
    pub output_norm: TensorInfo,
    /// Output head; its weight is the same tensor as `token_embd` when the model ties them.
    pub output: Linear,
    pub layers: Vec<LayerTensors>,
    /// RoPE frequency divisors that apply at every context size.
    pub rope_freqs: Option<TensorInfo>,
    pub rope_factors_short: Option<TensorInfo>,
    pub rope_factors_long: Option<TensorInfo>,
}

impl ModelTensors {
    /// Every linear layer of the model.
    pub fn linears(&self) -> impl Iterator<Item = &Linear> {
        self.layers.iter().flat_map(|l| l.linears()).chain([&self.output])
    }
}

/// A loaded model: the mapped file plus everything derived from its metadata.
pub struct Model {
    pub gguf: Gguf,
    pub config: ModelConfig,
    pub tensors: ModelTensors,
    pub tokenizer: Arc<Tokenizer>,
}

impl Model {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let gguf = Gguf::open(path)?;
        let arch = gguf.str("general.architecture")?.to_string();
        let Some(&(_, rope_kind)) = ARCHITECTURES.iter().find(|(name, _)| *name == arch) else {
            let known: Vec<&str> = ARCHITECTURES.iter().map(|(name, _)| *name).collect();
            return Err(Error::Unsupported(format!(
                "architecture `{arch}` (supported: {})",
                known.join(", ")
            )));
        };
        let tokenizer = Arc::new(Tokenizer::from_gguf(&gguf)?);
        let (config, tensors) = load_decoder(&gguf, &arch, rope_kind, tokenizer.n_vocab())?;
        Ok(Self {
            gguf,
            config,
            tensors,
            tokenizer,
        })
    }

    /// Decode a whole tensor to f32.
    pub fn tensor_f32(&self, info: &TensorInfo) -> Result<Vec<f32>> {
        let mut out = vec![0f32; info.n_elements() as usize];
        quant::dequantize(info.ty, self.gguf.tensor_data(info)?, &mut out)?;
        Ok(out)
    }

    /// RoPE frequency divisors for a context of `n_ctx` tokens (all ones if the model has none).
    /// Models with long-context factors use the short set up to their original context length.
    pub fn rope_factors(&self, n_ctx: usize) -> Result<Vec<f32>> {
        let rope = &self.config.rope;
        let t = if self.tensors.rope_freqs.is_some() {
            self.tensors.rope_freqs.as_ref()
        } else if n_ctx > rope.n_ctx_orig {
            self.tensors.rope_factors_long.as_ref()
        } else {
            self.tensors.rope_factors_short.as_ref()
        };
        match t {
            Some(t) => self.tensor_f32(t),
            None => Ok(vec![1.0; rope.n_rot / 2]),
        }
    }
}

fn usize_key(gguf: &Gguf, key: &str) -> Result<usize> {
    Ok(gguf.u64(key)? as usize)
}

fn expect_shape(t: &TensorInfo, dims: &[usize]) -> Result<()> {
    if t.dims.len() != dims.len() || t.dims.iter().zip(dims).any(|(&a, &b)| a != b as u64) {
        return Err(Error::InvalidModel(format!(
            "tensor `{}` has shape {:?}, expected {:?}",
            t.name, t.dims, dims
        )));
    }
    Ok(())
}

fn checked(gguf: &Gguf, name: &str, dims: &[usize]) -> Result<TensorInfo> {
    let t = gguf.require_tensor(name)?;
    expect_shape(t, dims)?;
    if !quant::is_supported(t.ty) {
        return Err(Error::Unsupported(format!(
            "tensor `{}` uses type {}",
            t.name, t.ty
        )));
    }
    Ok(t.clone())
}

fn vector(gguf: &Gguf, name: &str, n: usize) -> Result<TensorInfo> {
    checked(gguf, name, &[n])
}

/// `<prefix>.weight` of shape `[n_in, n_out]` with an optional `<prefix>.bias`.
fn linear(gguf: &Gguf, prefix: &str, n_in: usize, n_out: usize) -> Result<Linear> {
    let bias_name = format!("{prefix}.bias");
    Ok(Linear {
        weight: checked(gguf, &format!("{prefix}.weight"), &[n_in, n_out])?,
        bias: match gguf.tensor(&bias_name) {
            Some(_) => Some(vector(gguf, &bias_name, n_out)?),
            None => None,
        },
    })
}

fn load_decoder(
    gguf: &Gguf,
    arch: &str,
    rope_kind: RopeKind,
    n_vocab: usize,
) -> Result<(ModelConfig, ModelTensors)> {
    let key = |k: &str| format!("{arch}.{k}");

    let n_layer = usize_key(gguf, &key("block_count"))?;
    let n_embd = usize_key(gguf, &key("embedding_length"))?;
    let n_ff = usize_key(gguf, &key("feed_forward_length"))?;
    let n_head = usize_key(gguf, &key("attention.head_count"))?;
    let n_head_kv = match gguf.get(&key("attention.head_count_kv")) {
        Some(_) => usize_key(gguf, &key("attention.head_count_kv"))?,
        None => n_head,
    };
    let n_ctx_train = usize_key(gguf, &key("context_length"))?;
    let norm_eps = gguf.f32(&key("attention.layer_norm_rms_epsilon"))?;

    if n_layer == 0 || n_embd == 0 || n_ff == 0 || n_head == 0 || n_head_kv == 0 || n_ctx_train == 0 {
        return Err(Error::InvalidModel("a model dimension is zero".into()));
    }
    if n_embd % n_head != 0 || n_head % n_head_kv != 0 {
        return Err(Error::InvalidModel(format!(
            "embedding length {n_embd}, {n_head} heads and {n_head_kv} KV heads do not divide evenly"
        )));
    }
    let head_dim = n_embd / n_head;

    let opt_usize = |k: &str, default: usize| -> Result<usize> {
        match gguf.get(&key(k)) {
            Some(_) => usize_key(gguf, &key(k)),
            None => Ok(default),
        }
    };
    let opt_f32 = |k: &str, default: f32| -> Result<f32> {
        match gguf.get(&key(k)) {
            Some(_) => Ok(gguf.f32(&key(k))?),
            None => Ok(default),
        }
    };
    for (k, what) in [("attention.key_length", "key"), ("attention.value_length", "value")] {
        if opt_usize(k, head_dim)? != head_dim {
            return Err(Error::Unsupported(format!(
                "a {what} head size different from embedding_length / head_count"
            )));
        }
    }
    let n_rot = opt_usize("rope.dimension_count", head_dim)?;
    if n_rot == 0 || n_rot % 2 != 0 || n_rot > head_dim {
        return Err(Error::InvalidModel(format!(
            "rope dimension count {n_rot} is invalid for head dimension {head_dim}"
        )));
    }
    // Position scaling other than the frequency-factor tensors handled below.
    let scaling = match gguf.get(&key("rope.scaling.type")) {
        Some(_) => gguf.str(&key("rope.scaling.type"))?,
        None => "none",
    };
    let factor = opt_f32("rope.scaling.factor", 1.0)?;
    if !matches!(scaling, "none" | "linear") || (factor != 1.0 && factor != 0.0) {
        return Err(Error::Unsupported(format!(
            "RoPE scaling `{scaling}` with factor {factor}"
        )));
    }
    if opt_f32("attention.scale", 0.0)? != 0.0 {
        return Err(Error::Unsupported("a custom attention scale".into()));
    }
    let rope = RopeConfig {
        kind: rope_kind,
        n_rot,
        freq_base: opt_f32("rope.freq_base", 10000.0)?,
        attn_factor: opt_f32("rope.scaling.attn_factor", 1.0)?,
        n_ctx_orig: opt_usize("rope.scaling.original_context_length", n_ctx_train)?,
    };

    let q_dim = n_head * head_dim;
    let kv_dim = n_head_kv * head_dim;

    // Structures this runtime does not implement announce themselves through extra tensors.
    for (tensor, what) in [
        ("blk.0.ffn_gate_inp.weight", "mixture-of-experts layers"),
        ("blk.0.attn_q_norm.weight", "normalised attention queries"),
        ("blk.0.attn_k_norm.weight", "normalised attention keys"),
        ("blk.0.ssm_in.weight", "state-space layers"),
        ("blk.0.attn_norm.bias", "normalisation layers with a bias"),
        ("blk.0.attn_norm_2.weight", "post-attention normalisation"),
        ("blk.0.post_attention_norm.weight", "post-attention normalisation"),
        ("position_embd.weight", "learned position embeddings"),
    ] {
        if gguf.tensor(tensor).is_some() {
            return Err(Error::Unsupported(format!("{what} (tensor `{tensor}`)")));
        }
    }

    let token_embd = checked(gguf, "token_embd.weight", &[n_embd, n_vocab])?;
    let output = match gguf.tensor("output.weight") {
        Some(_) => linear(gguf, "output", n_embd, n_vocab)?,
        None => Linear {
            weight: token_embd.clone(),
            bias: match gguf.tensor("output.bias") {
                Some(_) => Some(vector(gguf, "output.bias", n_vocab)?),
                None => None,
            },
        },
    };

    let mut layers = Vec::with_capacity(n_layer);
    for i in 0..n_layer {
        let name = |s: &str| format!("blk.{i}.{s}");
        let has = |s: &str| gguf.tensor(&format!("blk.{i}.{s}.weight")).is_some();
        let attn_proj = if has("attn_qkv") {
            AttnProj::Fused(linear(gguf, &name("attn_qkv"), n_embd, q_dim + 2 * kv_dim)?)
        } else {
            AttnProj::Split {
                q: linear(gguf, &name("attn_q"), n_embd, q_dim)?,
                k: linear(gguf, &name("attn_k"), n_embd, kv_dim)?,
                v: linear(gguf, &name("attn_v"), n_embd, kv_dim)?,
            }
        };
        let ffn_proj = if has("ffn_gate") {
            FfnProj::Split {
                gate: linear(gguf, &name("ffn_gate"), n_embd, n_ff)?,
                up: linear(gguf, &name("ffn_up"), n_embd, n_ff)?,
            }
        } else {
            FfnProj::Fused(linear(gguf, &name("ffn_up"), n_embd, 2 * n_ff)?)
        };
        layers.push(LayerTensors {
            attn_norm: vector(gguf, &name("attn_norm.weight"), n_embd)?,
            attn_proj,
            attn_output: linear(gguf, &name("attn_output"), q_dim, n_embd)?,
            ffn_norm: vector(gguf, &name("ffn_norm.weight"), n_embd)?,
            ffn_proj,
            ffn_down: linear(gguf, &name("ffn_down"), n_ff, n_embd)?,
        });
    }

    let rope_factors = |name: &str| -> Result<Option<TensorInfo>> {
        match gguf.tensor(name) {
            Some(_) => Ok(Some(vector(gguf, name, n_rot / 2)?)),
            None => Ok(None),
        }
    };

    let config = ModelConfig {
        arch: arch.to_string(),
        name: gguf
            .get("general.name")
            .and_then(|v| v.as_str())
            .unwrap_or(arch)
            .to_string(),
        n_layer,
        n_embd,
        n_ff,
        n_head,
        n_head_kv,
        head_dim,
        n_vocab,
        n_ctx_train,
        norm_eps,
        rope,
    };
    let tensors = ModelTensors {
        token_embd,
        output_norm: vector(gguf, "output_norm.weight", n_embd)?,
        output,
        layers,
        rope_freqs: rope_factors("rope_freqs.weight")?,
        rope_factors_short: rope_factors("rope_factors_short.weight")?,
        rope_factors_long: rope_factors("rope_factors_long.weight")?,
    };
    Ok((config, tensors))
}
