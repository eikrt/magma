//! Model description derived from GGUF metadata: hyper-parameters and the tensors of each
//! layer. Covers pre-norm decoder-only transformers with RMSNorm, rotary positions, grouped
//! attention heads and a SiLU-gated feed-forward block (`phi3`, `llama`, `qwen2`, `qwen3`) or
//! one of many experts (`qwen3moe`), and the Qwen 3.5 and Qwen 4 variations of it: gated
//! attention, a recurrent mixer in most layers and several residual streams.

use std::path::Path;
use std::sync::Arc;

use crate::error::{Error, Result};
use crate::gguf::{Array, Gguf, TensorInfo, Value};
use crate::quant;
use crate::tokenizer::Tokenizer;

/// Architectures (`general.architecture`) this runtime can run.
const ARCHITECTURES: &[(&str, RopeKind, Family)] = &[
    ("phi3", RopeKind::Neox, Family::Plain),
    ("qwen2", RopeKind::Neox, Family::Plain),
    ("qwen3", RopeKind::Neox, Family::Plain),
    ("llama", RopeKind::Norm, Family::Plain),
    ("qwen3moe", RopeKind::Neox, Family::Plain),
    ("qwen35", RopeKind::Neox, Family::Hybrid),
    ("qwen35moe", RopeKind::Neox, Family::Hybrid),
    ("qwen4exp", RopeKind::Neox, Family::Hyper),
];

/// Those whose feed-forward blocks may consist of experts.
const EXPERT_ARCHITECTURES: &[&str] = &["qwen3moe", "qwen35moe", "qwen4exp"];

/// How the blocks of an architecture are put together.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// Pre-norm attention and feed-forward blocks on one residual stream.
    Plain,
    /// As `Plain`, with gated attention in some blocks and a recurrent mixer in the others
    /// (Qwen 3.5).
    Hybrid,
    /// As `Hybrid`, on several residual streams that learned mixers read from and write to
    /// in place of the norms, with n-gram embeddings (Qwen 4).
    Hyper,
}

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

/// Geometry of the recurrent ("gated delta") mixer.
#[derive(Debug, Clone)]
pub struct DeltaConfig {
    /// Width of one key, query or value head; the state of a value head is its square.
    pub head_dim: usize,
    pub n_k_heads: usize,
    pub n_v_heads: usize,
    /// Taps of the causal convolution over the projected input.
    pub conv_kernel: usize,
    /// The output gate is a sigmoid (Qwen 4) instead of SiLU (Qwen 3.5).
    pub sigmoid_gate: bool,
}

impl DeltaConfig {
    pub fn key_dim(&self) -> usize {
        self.head_dim * self.n_k_heads
    }

    pub fn value_dim(&self) -> usize {
        self.head_dim * self.n_v_heads
    }

    /// Width of `[q | k | v]`, the channels of the convolution.
    pub fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }

    /// Elements of the recurrent state.
    pub fn state_len(&self) -> usize {
        self.n_v_heads * self.head_dim * self.head_dim
    }
}

/// Residual streams and the rank of the mixers between them.
#[derive(Debug, Clone)]
pub struct HyperConfig {
    pub n_streams: usize,
    pub low_rank: usize,
}

#[derive(Debug, Clone)]
pub struct MoeConfig {
    pub n_expert: usize,
    pub n_used: usize,
    /// Hidden width of one expert.
    pub n_ff: usize,
    /// Hidden width of the expert every token passes through.
    pub n_ff_shared: usize,
}

/// N-gram hash embeddings added to the residual streams of some layers.
#[derive(Debug, Clone)]
pub struct PleConfig {
    /// Longest n-gram; n-grams of 2..=`ngram` tokens are hashed.
    pub ngram: usize,
    pub heads_per_ngram: usize,
    /// Width of one table row.
    pub head_dim: usize,
    pub conv_kernel: usize,
    /// Token that cuts the n-gram window, and stands in for tokens before the start.
    pub eos: u32,
    /// One multiplier per position of the n-gram, newest token first.
    pub multipliers: Vec<u64>,
    /// First table row and number of rows of each head.
    pub head_offsets: Vec<u64>,
    pub head_sizes: Vec<u64>,
}

impl PleConfig {
    pub fn n_heads(&self) -> usize {
        (self.ngram - 1) * self.heads_per_ngram
    }

    /// Width of the concatenated rows of one token.
    pub fn width(&self) -> usize {
        self.n_heads() * self.head_dim
    }

    /// Earlier positions the convolution reads.
    pub fn conv_history(&self) -> usize {
        (self.conv_kernel - 1) * self.ngram
    }
}

/// Attention that only reads the best-scoring blocks of earlier positions.
#[derive(Debug, Clone)]
pub struct SparseConfig {
    /// Positions attended to at most; below this, attention is dense.
    pub top_k: usize,
    pub n_head: usize,
    pub head_dim: usize,
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub arch: String,
    pub family: Family,
    pub name: String,
    pub n_layer: usize,
    pub n_embd: usize,
    /// Hidden width of the feed-forward block (of one expert in expert models).
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_vocab: usize,
    pub n_ctx_train: usize,
    pub norm_eps: f32,
    pub rope: RopeConfig,
    pub delta: Option<DeltaConfig>,
    pub hyper: Option<HyperConfig>,
    pub moe: Option<MoeConfig>,
    pub ple: Option<PleConfig>,
    pub sparse: Option<SparseConfig>,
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

    /// Residual streams (one unless the model uses hyper-connections).
    pub fn n_streams(&self) -> usize {
        self.hyper.as_ref().map_or(1, |h| h.n_streams)
    }

    /// Width of the residual of one token over all streams.
    pub fn residual_dim(&self) -> usize {
        self.n_streams() * self.n_embd
    }

    /// Whether a backend can evaluate branches that share a prefix. The positions chosen for
    /// one sequence of tokens, and the embeddings of its n-grams, are not kept per branch.
    pub fn can_branch(&self) -> bool {
        self.sparse.is_none() && self.ple.is_none()
    }

    /// Whether some layers carry state that cannot be rewound position by position.
    pub fn is_recurrent(&self) -> bool {
        self.delta.is_some()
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

/// Linear layers whose outputs sit side by side in one row, with the column each starts at.
pub type Parts = Vec<(Linear, usize)>;

fn part_refs(parts: &Parts) -> Vec<(&Linear, usize)> {
    parts.iter().map(|(l, c)| (l, *c)).collect()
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

impl FfnProj {
    /// The linear layers that together fill a `[gate | up]` row.
    pub fn parts(&self) -> Vec<(&Linear, usize)> {
        match self {
            FfnProj::Fused(l) => vec![(l, 0)],
            FfnProj::Split { gate, up } => vec![(gate, 0), (up, gate.n_out())],
        }
    }
}

/// Projections that score blocks of earlier positions for sparse attention.
#[derive(Debug, Clone)]
pub struct IndexerTensors {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub q_norm: TensorInfo,
    pub k_norm: TensorInfo,
    /// Positions per scored block.
    pub block: usize,
}

/// Softmax attention over cached keys and values.
#[derive(Debug, Clone)]
pub struct AttnTensors {
    pub proj: AttnProj,
    /// The query projection is twice as wide: each head is `[query | gate]`, and the
    /// attention output is multiplied by `sigmoid(gate)`.
    pub gated: bool,
    /// Per-head RMS norms applied to queries and keys before rotation.
    pub q_norm: Option<TensorInfo>,
    pub k_norm: Option<TensorInfo>,
    pub output: Linear,
    pub indexer: Option<IndexerTensors>,
}

impl AttnTensors {
    /// The linear layers that together fill a `[q | k | v]` row, with the column each
    /// starts at. The query part is twice as wide when `gated`.
    pub fn qkv_parts(&self) -> Vec<(&Linear, usize)> {
        match &self.proj {
            AttnProj::Fused(l) => vec![(l, 0)],
            AttnProj::Split { q, k, v } => vec![(q, 0), (k, q.n_out()), (v, q.n_out() + k.n_out())],
        }
    }
}

/// The recurrent mixer: a per-head matrix state updated by a gated delta rule.
#[derive(Debug, Clone)]
pub struct DeltaTensors {
    /// Fills `[q | k | v | z]`; `z` gates the output.
    pub qkvz: Parts,
    /// `[kernel, conv_dim]`, depthwise.
    pub conv: TensorInfo,
    /// Per value head: bias of the decay, and its (negative) rate.
    pub dt_bias: TensorInfo,
    pub a: TensorInfo,
    /// Fills `[beta | alpha]`, one of each per value head.
    pub beta_alpha: Parts,
    /// Per-head norm of the output, `[head_dim]`.
    pub norm: TensorInfo,
    pub output: Linear,
}

impl DeltaTensors {
    pub fn qkvz_parts(&self) -> Vec<(&Linear, usize)> {
        part_refs(&self.qkvz)
    }

    pub fn beta_alpha_parts(&self) -> Vec<(&Linear, usize)> {
        part_refs(&self.beta_alpha)
    }
}

#[derive(Debug, Clone)]
pub enum Mixer {
    Attention(AttnTensors),
    Delta(DeltaTensors),
}

/// Reads the block input from several residual streams, and tells how to write back.
#[derive(Debug, Clone)]
pub struct HyperMix {
    /// `[n_streams * n_embd]`, applied after normalising each stream.
    pub norm: TensorInfo,
    /// Fills `[low rank | inject]`; `inject` (one per stream, absent in the output head)
    /// weights the block output written back to each stream.
    pub down: Parts,
    pub n_inject: usize,
    /// `[low_rank -> n_streams * n_embd]`
    pub up: Linear,
}

impl HyperMix {
    pub fn down_parts(&self) -> Vec<(&Linear, usize)> {
        part_refs(&self.down)
    }

    pub fn low_rank(&self) -> usize {
        self.up.n_in()
    }
}

/// What turns the residual into the input of a block.
#[derive(Debug, Clone)]
pub enum Pre {
    /// RMS norm with this weight.
    Norm(TensorInfo),
    Hyper(HyperMix),
}

/// The expert every token passes through, scaled by `sigmoid(gate_inp . x)`.
#[derive(Debug, Clone)]
pub struct SharedExpert {
    pub gate_inp: TensorInfo,
    pub proj: FfnProj,
    pub down: Linear,
}

#[derive(Debug, Clone)]
pub struct MoeTensors {
    /// Scores the experts for a token.
    pub router: Linear,
    /// `[n_embd, n_ff, n_expert]`
    pub gate: TensorInfo,
    pub up: TensorInfo,
    /// `[n_ff, n_embd, n_expert]`
    pub down: TensorInfo,
    pub shared: Option<SharedExpert>,
}

#[derive(Debug, Clone)]
pub enum Ffn {
    Dense { proj: FfnProj, down: Linear },
    Moe(MoeTensors),
}

/// N-gram embedding injection in front of a layer.
#[derive(Debug, Clone)]
pub struct PleTensors {
    /// `[ple width -> n_streams * n_embd]`
    pub key: Linear,
    /// `[ple width -> n_embd]`
    pub value: Linear,
    /// `[n_streams * n_embd]` each.
    pub norm_key: TensorInfo,
    pub norm_query: TensorInfo,
    pub norm_conv: TensorInfo,
    /// `[kernel, n_streams * n_embd]`, depthwise and dilated by the n-gram size.
    pub conv: TensorInfo,
}

/// Tensors of one transformer block.
#[derive(Debug, Clone)]
pub struct LayerTensors {
    pub ple: Option<PleTensors>,
    pub attn_pre: Pre,
    pub mixer: Mixer,
    pub ffn_pre: Pre,
    pub ffn: Ffn,
}

fn pre_linears(pre: &Pre) -> Vec<&Linear> {
    match pre {
        Pre::Norm(_) => Vec::new(),
        Pre::Hyper(h) => h.down.iter().map(|(l, _)| l).chain([&h.up]).collect(),
    }
}

impl LayerTensors {
    /// The matrices of this layer, and stacks of them.
    pub fn tensors(&self) -> Vec<&TensorInfo> {
        let mut v: Vec<_> = self.linears().into_iter().map(|l| &l.weight).collect();
        if let Ffn::Moe(m) = &self.ffn {
            v.extend([&m.gate, &m.up, &m.down]);
        }
        v
    }

    fn linears(&self) -> Vec<&Linear> {
        let mut v = pre_linears(&self.attn_pre);
        if let Some(p) = &self.ple {
            v.extend([&p.key, &p.value]);
        }
        match &self.mixer {
            Mixer::Attention(a) => {
                v.extend(a.qkv_parts().into_iter().map(|(l, _)| l));
                v.push(&a.output);
                if let Some(i) = &a.indexer {
                    v.extend([&i.q_proj, &i.k_proj]);
                }
            }
            Mixer::Delta(d) => {
                v.extend(d.qkvz.iter().chain(&d.beta_alpha).map(|(l, _)| l));
                v.push(&d.output);
            }
        }
        v.extend(pre_linears(&self.ffn_pre));
        match &self.ffn {
            Ffn::Dense { proj, down } => {
                v.extend(proj.parts().into_iter().map(|(l, _)| l));
                v.push(down);
            }
            Ffn::Moe(m) => {
                v.push(&m.router);
                if let Some(s) = &m.shared {
                    v.extend(s.proj.parts().into_iter().map(|(l, _)| l));
                    v.push(&s.down);
                }
            }
        }
        v
    }
}

#[derive(Debug, Clone)]
pub struct ModelTensors {
    pub token_embd: TensorInfo,
    /// Rows of all n-gram embedding heads, `[head_dim, rows]`, and their common scale.
    pub ple_table: Option<TensorInfo>,
    pub ple_scale: f32,
    /// Norm (or stream mixer) in front of the output head.
    pub output_pre: Pre,
    /// Output head; its weight is the same tensor as `token_embd` when the model ties them.
    pub output: Linear,
    pub layers: Vec<LayerTensors>,
    /// RoPE frequency divisors that apply at every context size.
    pub rope_freqs: Option<TensorInfo>,
    pub rope_factors_short: Option<TensorInfo>,
    pub rope_factors_long: Option<TensorInfo>,
}

impl ModelTensors {
    /// Every linear layer of the model that is applied as a whole (expert stacks are not).
    pub fn linears(&self) -> impl Iterator<Item = &Linear> {
        self.layers
            .iter()
            .flat_map(|l| l.linears())
            .chain(pre_linears(&self.output_pre))
            .chain([&self.output])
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
        let Some(&(_, rope_kind, family)) = ARCHITECTURES.iter().find(|(name, ..)| *name == arch) else {
            let known: Vec<&str> = ARCHITECTURES.iter().map(|(name, ..)| *name).collect();
            return Err(Error::Unsupported(format!(
                "architecture `{arch}` (supported: {})",
                known.join(", ")
            )));
        };
        let tokenizer = Arc::new(Tokenizer::from_gguf(&gguf)?);
        let (config, tensors) = load_decoder(&gguf, &arch, rope_kind, family, tokenizer.n_vocab())?;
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

/// One matrix producing `[a | b]` if the file has it, else the two separate ones.
fn merged_or_split(
    gguf: &Gguf,
    merged: &str,
    a: &str,
    b: &str,
    n_in: usize,
    n_a: usize,
    n_b: usize,
) -> Result<Parts> {
    if gguf.tensor(&format!("{merged}.weight")).is_some() {
        return Ok(vec![(linear(gguf, merged, n_in, n_a + n_b)?, 0)]);
    }
    Ok(vec![(linear(gguf, a, n_in, n_a)?, 0), (linear(gguf, b, n_in, n_b)?, n_a)])
}

fn int_array(gguf: &Gguf, key: &str) -> Result<Vec<u64>> {
    gguf.array(key)?
        .to_i64()
        .and_then(|v| v.into_iter().map(|x| u64::try_from(x).ok()).collect::<Option<Vec<u64>>>())
        .ok_or_else(|| Error::InvalidModel(format!("`{key}` is not an array of unsigned integers")))
}

fn load_decoder(
    gguf: &Gguf,
    arch: &str,
    rope_kind: RopeKind,
    family: Family,
    n_vocab: usize,
) -> Result<(ModelConfig, ModelTensors)> {
    let key = |k: &str| format!("{arch}.{k}");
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
    let nonzero = |k: &str| -> Result<usize> {
        match usize_key(gguf, &key(k))? {
            0 => Err(Error::InvalidModel(format!("`{}` is zero", key(k)))),
            n => Ok(n),
        }
    };

    // Trailing blocks that predict several tokens ahead are for drafting and not evaluated.
    let n_block = nonzero("block_count")?;
    let n_layer = n_block
        .checked_sub(opt_usize("nextn_predict_layers", 0)?)
        .filter(|&n| n > 0)
        .ok_or_else(|| Error::InvalidModel("the model has no layers besides its draft head".into()))?;
    let n_embd = nonzero("embedding_length")?;
    let n_head = nonzero("attention.head_count")?;
    let n_head_kv = match opt_usize("attention.head_count_kv", n_head)? {
        0 => n_head,
        n => n,
    };
    let n_ctx_train = nonzero("context_length")?;
    let norm_eps = gguf.f32(&key("attention.layer_norm_rms_epsilon"))?;

    let experts = EXPERT_ARCHITECTURES.contains(&arch);
    let moe = match opt_usize("expert_count", 0)? {
        0 => None,
        n_expert if experts => {
            let n_ff = nonzero("expert_feed_forward_length")?;
            let n_used = nonzero("expert_used_count")?;
            if n_used > n_expert {
                return Err(Error::InvalidModel(format!("{n_used} of {n_expert} experts are used")));
            }
            if opt_f32("expert_weights_scale", 0.0)? != 0.0 {
                return Err(Error::Unsupported("scaled expert weights".into()));
            }
            Some(MoeConfig {
                n_expert,
                n_used,
                n_ff,
                n_ff_shared: opt_usize("expert_shared_feed_forward_length", n_ff)?,
            })
        }
        _ => return Err(Error::Unsupported("mixture-of-experts layers in this architecture".into())),
    };
    let n_ff = match &moe {
        Some(m) => m.n_ff,
        None => nonzero("feed_forward_length")?,
    };

    if n_head % n_head_kv != 0 {
        return Err(Error::InvalidModel(format!(
            "{n_head} heads and {n_head_kv} KV heads do not divide evenly"
        )));
    }
    // Heads are `embedding_length / head_count` wide unless the model says otherwise.
    let head_dim = match opt_usize("attention.key_length", 0)? {
        0 if n_embd % n_head != 0 => {
            return Err(Error::InvalidModel(format!(
                "embedding length {n_embd} and {n_head} heads do not divide evenly"
            )));
        }
        0 => n_embd / n_head,
        n => n,
    };
    if opt_usize("attention.value_length", head_dim)? != head_dim {
        return Err(Error::Unsupported("value heads of a different size than key heads".into()));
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
    // `rope.dimension_sections` splits the rotated pairs between time, height and width of
    // image patches. Text has the same position on all three, where it changes nothing.
    let rope = RopeConfig {
        kind: rope_kind,
        n_rot,
        freq_base: opt_f32("rope.freq_base", 10000.0)?,
        attn_factor: opt_f32("rope.scaling.attn_factor", 1.0)?,
        n_ctx_orig: opt_usize("rope.scaling.original_context_length", n_ctx_train)?,
    };

    let q_dim = n_head * head_dim;
    let kv_dim = n_head_kv * head_dim;

    // Structures this runtime does not implement (for this family) announce themselves
    // through extra tensors.
    use Family::{Hybrid, Hyper, Plain};
    for (tensor, what, known_in) in [
        ("blk.0.ffn_gate_inp.weight", "mixture-of-experts layers", if experts { &[Plain, Hybrid, Hyper][..] } else { &[] }),
        ("blk.0.ssm_in.weight", "state-space layers", &[]),
        ("blk.0.ssm_conv1d.weight", "recurrent layers", &[Hybrid, Hyper]),
        ("blk.0.attn_norm.bias", "normalisation layers with a bias", &[]),
        ("blk.0.attn_norm_2.weight", "post-attention normalisation", &[]),
        ("blk.0.post_attention_norm.weight", "post-attention normalisation", &[Hybrid]),
        ("blk.0.hc_attn_norm.weight", "hyper-connections", &[Hyper]),
        ("position_embd.weight", "learned position embeddings", &[]),
    ] {
        if gguf.tensor(tensor).is_some() && !known_in.contains(&family) {
            return Err(Error::Unsupported(format!("{what} (tensor `{tensor}`)")));
        }
    }

    let delta = match family {
        Plain => None,
        Hybrid | Hyper => {
            let d = DeltaConfig {
                head_dim: nonzero("ssm.state_size")?,
                n_k_heads: nonzero("ssm.group_count")?,
                n_v_heads: nonzero("ssm.time_step_rank")?,
                conv_kernel: nonzero("ssm.conv_kernel")?,
                sigmoid_gate: family == Hyper,
            };
            if d.n_v_heads % d.n_k_heads != 0 || opt_usize("ssm.inner_size", d.value_dim())? != d.value_dim() {
                return Err(Error::InvalidModel(format!(
                    "recurrent layers with {} key heads, {} value heads of {} and an inner size of {}",
                    d.n_k_heads,
                    d.n_v_heads,
                    d.head_dim,
                    opt_usize("ssm.inner_size", 0)?
                )));
            }
            Some(d)
        }
    };
    // Which layers are recurrent: listed, or all but every n-th.
    let recurrent: Vec<bool> = match (&delta, gguf.get(&key("attention.recurrent_layers"))) {
        (None, _) => vec![false; n_layer],
        (Some(_), Some(Value::Array(Array::Bool(v)))) if v.len() >= n_layer => v[..n_layer].to_vec(),
        (Some(_), Some(_)) => {
            return Err(Error::InvalidModel(format!(
                "`{}` is not a list of one flag per layer",
                key("attention.recurrent_layers")
            )));
        }
        (Some(_), None) => {
            let interval = match opt_usize("full_attention_interval", 4)? {
                0 => return Err(Error::InvalidModel("the full attention interval is zero".into())),
                n => n,
            };
            (0..n_layer).map(|i| (i + 1) % interval != 0).collect()
        }
    };

    let hyper = match family {
        Hyper => {
            let h = HyperConfig {
                n_streams: nonzero("hyper_connection.count")?,
                low_rank: nonzero("hyper_connection.low_rank")?,
            };
            if h.n_streams < 2 {
                return Err(Error::InvalidModel("hyper-connections over a single stream".into()));
            }
            Some(h)
        }
        _ => None,
    };
    let n_streams = hyper.as_ref().map_or(1, |h| h.n_streams);
    let hc_dim = n_streams * n_embd;

    let sparse = match gguf.get(&key("attention.indexer.top_k")) {
        Some(_) if family == Hyper => Some(SparseConfig {
            top_k: nonzero("attention.indexer.top_k")?,
            n_head: nonzero("attention.indexer.head_count")?,
            head_dim: nonzero("attention.indexer.key_length")?,
        }),
        _ => None,
    };
    // Positions per scored block, per layer; zero for dense attention.
    let sparse_blocks: Vec<u64> = match (&sparse, gguf.get(&key("attention.compress_ratios"))) {
        (Some(_), Some(_)) => {
            let mut v = int_array(gguf, &key("attention.compress_ratios"))?;
            v.resize(n_layer.max(v.len()), 0);
            v
        }
        _ => vec![0; n_layer],
    };

    let ple = match gguf.get(&key("ple.layers")) {
        Some(_) if family == Hyper => {
            let p = PleConfig {
                ngram: nonzero("ple.ngram_size")?,
                heads_per_ngram: nonzero("ple.heads_per_ngram")?,
                head_dim: nonzero("embedding_length_per_layer_input")?,
                conv_kernel: nonzero("ple.conv_kernel")?,
                eos: gguf.u32(&key("ple.eos_token_id"))?,
                multipliers: int_array(gguf, &key("ple.layer_multipliers"))?,
                head_offsets: int_array(gguf, &key("ple.head_offsets"))?,
                head_sizes: int_array(gguf, &key("ple.head_vocab_sizes"))?,
            };
            let n = p.n_heads();
            if p.ngram < 2
                || p.multipliers.len() < p.ngram
                || p.head_offsets.len() < n
                || p.head_sizes.len() < n
                || p.head_sizes[..n].contains(&0)
            {
                return Err(Error::InvalidModel("inconsistent n-gram embedding parameters".into()));
            }
            Some(p)
        }
        Some(_) => return Err(Error::Unsupported("n-gram embeddings in this architecture".into())),
        None => None,
    };
    let ple_layers: Vec<u64> = match &ple {
        Some(_) => int_array(gguf, &key("ple.layers"))?,
        None => Vec::new(),
    };
    if let Some(&bad) = ple_layers.iter().find(|&&l| l as usize >= n_layer) {
        return Err(Error::InvalidModel(format!("n-gram embeddings in layer {bad} of {n_layer}")));
    }
    let (ple_table, ple_scale) = match &ple {
        Some(p) => {
            let t = gguf.require_tensor("per_layer_token_embd.weight")?;
            let rows = (0..p.n_heads()).map(|h| p.head_offsets[h] + p.head_sizes[h]).max().unwrap_or(0);
            if t.dims.len() != 2 || t.dims[0] != p.head_dim as u64 || t.dims[1] < rows {
                return Err(Error::InvalidModel(format!(
                    "tensor `{}` has shape {:?}, expected [{}, >= {rows}]",
                    t.name, t.dims, p.head_dim
                )));
            }
            if !quant::is_supported(t.ty) || t.ty.byte_size(p.head_dim as u64).is_none() {
                return Err(Error::Unsupported(format!("tensor `{}` uses type {}", t.name, t.ty)));
            }
            let scale = match gguf.tensor("per_layer_token_embd.scale") {
                Some(_) => {
                    let s = vector(gguf, "per_layer_token_embd.scale", 1)?;
                    let mut v = [0f32];
                    quant::dequantize(s.ty, gguf.tensor_data(&s)?, &mut v)?;
                    v[0]
                }
                None => 1.0,
            };
            (Some(t.clone()), scale)
        }
        None => (None, 1.0),
    };

    let hyper_mix = |prefix: &str, n_inject: usize| -> Result<HyperMix> {
        let low_rank = hyper.as_ref().map_or(0, |h| h.low_rank);
        let down = match n_inject {
            0 => vec![(linear(gguf, &format!("{prefix}_down"), hc_dim, low_rank)?, 0)],
            n => merged_or_split(
                gguf,
                &format!("{prefix}_down_inject"),
                &format!("{prefix}_down"),
                &format!("{prefix}_inject"),
                hc_dim,
                low_rank,
                n,
            )?,
        };
        Ok(HyperMix {
            norm: vector(gguf, &format!("{prefix}_norm.weight"), hc_dim)?,
            down,
            n_inject,
            up: linear(gguf, &format!("{prefix}_up"), low_rank, hc_dim)?,
        })
    };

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

        let mixer = match (&delta, recurrent[i]) {
            (Some(d), true) => Mixer::Delta(DeltaTensors {
                qkvz: merged_or_split(
                    gguf,
                    &name("attn_qkv_gate"),
                    &name("attn_qkv"),
                    &name("attn_gate"),
                    n_embd,
                    d.conv_dim(),
                    d.value_dim(),
                )?,
                conv: checked(gguf, &name("ssm_conv1d.weight"), &[d.conv_kernel, d.conv_dim()])?,
                dt_bias: vector(gguf, &name("ssm_dt.bias"), d.n_v_heads)?,
                a: vector(gguf, &name("ssm_a"), d.n_v_heads)?,
                beta_alpha: merged_or_split(
                    gguf,
                    &name("ssm_beta_alpha"),
                    &name("ssm_beta"),
                    &name("ssm_alpha"),
                    n_embd,
                    d.n_v_heads,
                    d.n_v_heads,
                )?,
                norm: vector(gguf, &name("ssm_norm.weight"), d.head_dim)?,
                output: linear(gguf, &name("ssm_out"), d.value_dim(), n_embd)?,
            }),
            _ => {
                let gated = family != Plain;
                let q_width = if gated { 2 * q_dim } else { q_dim };
                let proj = if has("attn_qkv") {
                    AttnProj::Fused(linear(gguf, &name("attn_qkv"), n_embd, q_width + 2 * kv_dim)?)
                } else {
                    AttnProj::Split {
                        q: linear(gguf, &name("attn_q"), n_embd, q_width)?,
                        k: linear(gguf, &name("attn_k"), n_embd, kv_dim)?,
                        v: linear(gguf, &name("attn_v"), n_embd, kv_dim)?,
                    }
                };
                let (q_norm, k_norm) = if gated || has("attn_q_norm") || has("attn_k_norm") {
                    (
                        Some(vector(gguf, &name("attn_q_norm.weight"), head_dim)?),
                        Some(vector(gguf, &name("attn_k_norm.weight"), head_dim)?),
                    )
                } else {
                    (None, None)
                };
                let indexer = match (&sparse, sparse_blocks[i] as usize) {
                    (Some(sp), block) if block > 0 && has("indexer.q_proj") => {
                        if block == 1 || sp.top_k % block != 0 || sp.head_dim % 2 != 0 {
                            return Err(Error::InvalidModel(format!(
                                "sparse attention over blocks of {block} with a budget of {}",
                                sp.top_k
                            )));
                        }
                        Some(IndexerTensors {
                            q_proj: linear(gguf, &name("indexer.q_proj"), n_embd, sp.n_head * sp.head_dim)?,
                            k_proj: linear(gguf, &name("indexer.k_proj"), n_embd, sp.head_dim)?,
                            q_norm: vector(gguf, &name("indexer.q_norm.weight"), sp.head_dim)?,
                            k_norm: vector(gguf, &name("indexer.k_norm.weight"), sp.head_dim)?,
                            block,
                        })
                    }
                    _ => None,
                };
                Mixer::Attention(AttnTensors {
                    proj,
                    gated,
                    q_norm,
                    k_norm,
                    output: linear(gguf, &name("attn_output"), q_dim, n_embd)?,
                    indexer,
                })
            }
        };

        let dense_proj = |gate: &str, up: &str, n_ff: usize| -> Result<FfnProj> {
            Ok(if has(gate) {
                FfnProj::Split {
                    gate: linear(gguf, &name(gate), n_embd, n_ff)?,
                    up: linear(gguf, &name(up), n_embd, n_ff)?,
                }
            } else {
                FfnProj::Fused(linear(gguf, &name(up), n_embd, 2 * n_ff)?)
            })
        };
        let ffn = match &moe {
            Some(m) => Ffn::Moe(MoeTensors {
                router: linear(gguf, &name("ffn_gate_inp"), n_embd, m.n_expert)?,
                gate: checked(gguf, &name("ffn_gate_exps.weight"), &[n_embd, m.n_ff, m.n_expert])?,
                up: checked(gguf, &name("ffn_up_exps.weight"), &[n_embd, m.n_ff, m.n_expert])?,
                down: checked(gguf, &name("ffn_down_exps.weight"), &[m.n_ff, n_embd, m.n_expert])?,
                shared: match has("ffn_up_shexp") {
                    true => Some(SharedExpert {
                        gate_inp: vector(gguf, &name("ffn_gate_inp_shexp.weight"), n_embd)?,
                        proj: dense_proj("ffn_gate_shexp", "ffn_up_shexp", m.n_ff_shared)?,
                        down: linear(gguf, &name("ffn_down_shexp"), m.n_ff_shared, n_embd)?,
                    }),
                    false => None,
                },
            }),
            None => Ffn::Dense {
                proj: dense_proj("ffn_gate", "ffn_up", n_ff)?,
                down: linear(gguf, &name("ffn_down"), n_ff, n_embd)?,
            },
        };

        let (attn_pre, ffn_pre) = match family {
            Plain => (
                Pre::Norm(vector(gguf, &name("attn_norm.weight"), n_embd)?),
                Pre::Norm(vector(gguf, &name("ffn_norm.weight"), n_embd)?),
            ),
            Hybrid => (
                Pre::Norm(vector(gguf, &name("attn_norm.weight"), n_embd)?),
                Pre::Norm(vector(gguf, &name("post_attention_norm.weight"), n_embd)?),
            ),
            Hyper => (
                Pre::Hyper(hyper_mix(&name("hc_attn"), n_streams)?),
                Pre::Hyper(hyper_mix(&name("hc_ffn"), n_streams)?),
            ),
        };

        let ple_tensors = match &ple {
            Some(p) if ple_layers.contains(&(i as u64)) => {
                // The convolution's history is kept with the recurrent state.
                if !recurrent[i] {
                    return Err(Error::Unsupported(format!("n-gram embeddings in attention layer {i}")));
                }
                Some(PleTensors {
                    key: linear(gguf, &name("ple_key"), p.width(), hc_dim)?,
                    value: linear(gguf, &name("ple_value"), p.width(), n_embd)?,
                    norm_key: vector(gguf, &name("ple_norm_key.weight"), hc_dim)?,
                    norm_query: vector(gguf, &name("ple_norm_query.weight"), hc_dim)?,
                    norm_conv: vector(gguf, &name("ple_norm_conv.weight"), hc_dim)?,
                    conv: checked(gguf, &name("ple_conv1d.weight"), &[p.conv_kernel, hc_dim])?,
                })
            }
            _ => None,
        };

        layers.push(LayerTensors {
            ple: ple_tensors,
            attn_pre,
            mixer,
            ffn_pre,
            ffn,
        });
    }

    let rope_factors = |name: &str| -> Result<Option<TensorInfo>> {
        match gguf.tensor(name) {
            Some(_) => Ok(Some(vector(gguf, name, n_rot / 2)?)),
            None => Ok(None),
        }
    };
    let output_pre = match family {
        Hyper => Pre::Hyper(hyper_mix("output_hc", 0)?),
        _ => Pre::Norm(vector(gguf, "output_norm.weight", n_embd)?),
    };

    let config = ModelConfig {
        arch: arch.to_string(),
        family,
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
        delta,
        hyper,
        moe,
        ple,
        sparse,
    };
    let tensors = ModelTensors {
        token_embd,
        ple_table,
        ple_scale,
        output_pre,
        output,
        layers,
        rope_freqs: rope_factors("rope_freqs.weight")?,
        rope_factors_short: rope_factors("rope_factors_short.weight")?,
        rope_factors_long: rope_factors("rope_factors_long.weight")?,
    };
    Ok((config, tensors))
}
