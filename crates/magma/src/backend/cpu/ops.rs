//! Reference implementations of the tensor operations, in plain f32. The GPU kernels are
//! tested against these, so clarity wins over speed here.
//!
//! Activations are row-major `[n_tok, width]` slices.

use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::gguf::{GgmlType, TensorInfo};
use crate::model::{Linear, Model, RopeKind};
use crate::quant;

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    const LANES: usize = 16;
    let mut acc = [0f32; LANES];
    let (ac, bc) = (a.chunks_exact(LANES), b.chunks_exact(LANES));
    let tail: f32 = ac.remainder().iter().zip(bc.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ac.zip(bc) {
        for i in 0..LANES {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

/// `y[t] = W x[t]` for a weight tensor of shape `[n_in, n_out]`, dequantizing one row at a time.
pub fn linear(model: &Model, w: &TensorInfo, x: &[f32], n_tok: usize) -> Result<Vec<f32>> {
    let (n_in, n_out) = (w.dims[0] as usize, w.dims[1] as usize);
    linear_raw(w.ty, model.gguf.tensor_data(w)?, n_in, n_out, x, n_tok)
}

/// `y[t] = W x[t] + b` for a model layer.
pub fn linear_layer(model: &Model, layer: &Linear, x: &[f32], n_tok: usize) -> Result<Vec<f32>> {
    let mut y = linear(model, &layer.weight, x, n_tok)?;
    if let Some(bias) = &layer.bias {
        let bias = model.tensor_f32(bias)?;
        for row in y.chunks_exact_mut(bias.len()) {
            add_assign(row, &bias);
        }
    }
    Ok(y)
}

/// Evaluate layers whose outputs sit side by side in rows of `width` elements: each
/// `(layer, column)` writes its output starting at `column`.
pub fn linear_parts(
    model: &Model,
    parts: &[(&Linear, usize)],
    width: usize,
    x: &[f32],
    n_tok: usize,
) -> Result<Vec<f32>> {
    if let [(layer, 0)] = parts {
        if layer.n_out() == width {
            return linear_layer(model, layer, x, n_tok);
        }
    }
    let mut out = vec![0f32; n_tok * width];
    for &(layer, column) in parts {
        let y = linear_layer(model, layer, x, n_tok)?;
        let n = layer.n_out();
        for (row, part) in out.chunks_exact_mut(width).zip(y.chunks_exact(n)) {
            row[column..column + n].copy_from_slice(part);
        }
    }
    Ok(out)
}

/// [`linear`] on raw tensor bytes: `data` holds `n_out` rows of `n_in` elements of type `ty`.
pub fn linear_raw(
    ty: GgmlType,
    data: &[u8],
    n_in: usize,
    n_out: usize,
    x: &[f32],
    n_tok: usize,
) -> Result<Vec<f32>> {
    assert_eq!(x.len(), n_tok * n_in, "linear: input width");
    if n_out == 0 || n_tok == 0 {
        return Ok(Vec::new());
    }
    if ty.byte_size((n_in * n_out) as u64) != Some(data.len() as u64) || data.len() % n_out != 0 {
        return Err(Error::InvalidInput(format!(
            "linear: {} bytes do not hold a [{n_in}, {n_out}] tensor of {ty}",
            data.len()
        )));
    }
    let row_bytes = data.len() / n_out;

    // Computed as [n_out, n_tok] so each weight row is decoded once, then transposed.
    let mut by_row = vec![0f32; n_out * n_tok];
    by_row
        .par_chunks_mut(n_tok)
        .zip(data.par_chunks_exact(row_bytes))
        .try_for_each_init(
            || vec![0f32; n_in],
            |row, (out, bytes)| -> Result<()> {
                quant::dequantize(ty, bytes, row)?;
                for (o, xt) in out.iter_mut().zip(x.chunks_exact(n_in)) {
                    *o = dot(row, xt);
                }
                Ok(())
            },
        )?;
    if n_tok == 1 {
        return Ok(by_row);
    }
    let mut y = vec![0f32; n_tok * n_out];
    y.par_chunks_mut(n_out).enumerate().for_each(|(t, yt)| {
        for (o, v) in yt.iter_mut().enumerate() {
            *v = by_row[o * n_tok + t];
        }
    });
    Ok(y)
}

/// Decode rows `ids` of an embedding table `[n_embd, n_vocab]` into `[ids.len(), n_embd]`.
pub fn embed(model: &Model, table: &TensorInfo, ids: &[u32]) -> Result<Vec<f32>> {
    let (n_embd, n_vocab) = (table.dims[0] as usize, table.dims[1] as usize);
    let data = model.gguf.tensor_data(table)?;
    let row_bytes = data.len() / n_vocab;
    let mut out = vec![0f32; ids.len() * n_embd];
    for (&id, row) in ids.iter().zip(out.chunks_exact_mut(n_embd)) {
        let start = id as usize * row_bytes;
        quant::dequantize(table.ty, &data[start..start + row_bytes], row)?;
    }
    Ok(out)
}

/// `y = x / sqrt(mean(x^2) + eps) * weight`, per row of `width` elements.
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let width = weight.len();
    let mut y = vec![0f32; x.len()];
    for (xr, yr) in x.chunks_exact(width).zip(y.chunks_exact_mut(width)) {
        let sum: f64 = xr.iter().map(|&v| (v * v) as f64).sum();
        let scale = 1.0 / ((sum / width as f64) as f32 + eps).sqrt();
        for ((y, &x), &w) in yr.iter_mut().zip(xr).zip(weight) {
            *y = x * scale * w;
        }
    }
    y
}

/// Rotary position parameters shared by all heads and layers.
pub struct Rope {
    pub kind: RopeKind,
    pub head_dim: usize,
    pub n_rot: usize,
    /// Per-pair angular frequency (already divided by the model's frequency factors).
    pub inv_freq: Vec<f32>,
    /// Scale applied to the rotated dimensions.
    pub scale: f32,
}

impl Rope {
    pub fn new(
        kind: RopeKind,
        head_dim: usize,
        n_rot: usize,
        freq_base: f32,
        scale: f32,
        factors: &[f32],
    ) -> Self {
        let theta_scale = freq_base.powf(-2.0 / n_rot as f32);
        let mut inv_freq = Vec::with_capacity(n_rot / 2);
        let mut theta = 1.0f32;
        for &f in &factors[..n_rot / 2] {
            inv_freq.push(theta / f);
            theta *= theta_scale;
        }
        Self {
            kind,
            head_dim,
            n_rot,
            inv_freq,
            scale,
        }
    }

    /// The two dimensions rotated by pair `i`.
    pub fn pair(&self, i: usize) -> (usize, usize) {
        match self.kind {
            RopeKind::Neox => (i, i + self.n_rot / 2),
            RopeKind::Norm => (2 * i, 2 * i + 1),
        }
    }

    /// Rotate every head of `x` (`[n_tok, n_heads * head_dim]`) in place; token `t` is at
    /// position `pos0 + t`. Dimensions past `n_rot` are untouched.
    pub fn apply(&self, x: &mut [f32], n_heads: usize, pos0: usize) {
        let half = self.n_rot / 2;
        for (t, tok) in x.chunks_exact_mut(n_heads * self.head_dim).enumerate() {
            let pos = (pos0 + t) as f32;
            for head in tok.chunks_exact_mut(self.head_dim) {
                for i in 0..half {
                    let (sin, cos) = (pos * self.inv_freq[i]).sin_cos();
                    let (sin, cos) = (sin * self.scale, cos * self.scale);
                    let (a, b) = self.pair(i);
                    let (x0, x1) = (head[a], head[b]);
                    head[a] = x0 * cos - x1 * sin;
                    head[b] = x0 * sin + x1 * cos;
                }
            }
        }
    }
}

/// Causal multi-head attention with grouped KV heads.
///
/// * `q`: `[n_tok, n_head * head_dim]`, queries for positions `n_past..n_past + n_tok`.
/// * `k_cache`, `v_cache`: `[>= n_past + n_tok, n_head_kv * head_dim]`, already containing the
///   entries for the current tokens.
///
/// Query head `h` attends over KV head `h / (n_head / n_head_kv)`.
pub fn attention(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_past: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
) -> Vec<f32> {
    let q_dim = n_head * head_dim;
    let kv_dim = n_head_kv * head_dim;
    let group = n_head / n_head_kv;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0f32; q.len()];

    out.par_chunks_mut(q_dim)
        .zip(q.par_chunks_exact(q_dim))
        .enumerate()
        .for_each_init(Vec::new, |scores: &mut Vec<f32>, (t, (out_t, q_t))| {
            let n_visible = n_past + t + 1;
            for h in 0..n_head {
                let kv = (h / group) * head_dim;
                let qh = &q_t[h * head_dim..(h + 1) * head_dim];
                scores.clear();
                scores.extend((0..n_visible).map(|p| {
                    let k = &k_cache[p * kv_dim + kv..p * kv_dim + kv + head_dim];
                    dot(qh, k) * scale
                }));
                softmax(scores);
                let oh = &mut out_t[h * head_dim..(h + 1) * head_dim];
                for (p, &w) in scores.iter().enumerate() {
                    let v = &v_cache[p * kv_dim + kv..p * kv_dim + kv + head_dim];
                    for (o, &v) in oh.iter_mut().zip(v) {
                        *o += w * v;
                    }
                }
            }
        });
    out
}

pub fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

/// `y = silu(x[..n]) * x[n..]` for each row of `2n` elements.
pub fn swiglu(x: &[f32], n: usize) -> Vec<f32> {
    let mut y = Vec::with_capacity(x.len() / 2);
    for row in x.chunks_exact(2 * n) {
        let (gate, up) = row.split_at(n);
        y.extend(gate.iter().zip(up).map(|(&g, &u)| g / (1.0 + (-g).exp()) * u));
    }
    y
}

pub fn add_assign(x: &mut [f32], y: &[f32]) {
    debug_assert_eq!(x.len(), y.len());
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_norm_unit_scale() {
        let y = rms_norm(&[3.0, 4.0, 0.0, 0.0], &[1.0, 2.0, 1.0, 1.0], 0.0);
        // mean square = 25/4, rms = 2.5
        assert_eq!(y, [1.2, 3.2, 0.0, 0.0]);
    }

    #[test]
    fn rope_rotates_pairs_and_keeps_the_rest() {
        // One pair rotated (n_rot = 2), head_dim 4: dims 2,3 pass through.
        let rope = Rope::new(RopeKind::Neox, 4, 2, 10000.0, 1.0, &[1.0]);
        let mut x = vec![1.0, 0.0, 5.0, 6.0];
        rope.apply(&mut x, 1, 0);
        assert_eq!(x, [1.0, 0.0, 5.0, 6.0]);
        rope.apply(&mut x, 1, 1); // angle 1 rad
        assert!((x[0] - 1f32.cos()).abs() < 1e-6 && (x[1] - 1f32.sin()).abs() < 1e-6);
        assert_eq!(&x[2..], [5.0, 6.0]);
        // The rotation preserves the dot product between equally shifted vectors.
        for kind in [RopeKind::Neox, RopeKind::Norm] {
            let rope = Rope::new(kind, 8, 8, 10000.0, 1.0, &[1.0; 4]);
            let (mut a, mut b) = (vec![0.3, -1.0, 2.0, 0.5, 1.5, 0.1, -0.7, 0.9], vec![1.0; 8]);
            let before = dot(&a, &b);
            rope.apply(&mut a, 1, 7);
            rope.apply(&mut b, 1, 7);
            assert!((dot(&a, &b) - before).abs() < 1e-4);
        }
        // Adjacent pairing rotates (0, 1) by the first frequency and leaves (2, 3) for the next.
        let rope = Rope::new(RopeKind::Norm, 4, 4, 10000.0, 1.0, &[1.0; 2]);
        let mut x = vec![1.0, 0.0, 0.0, 0.0];
        rope.apply(&mut x, 1, 1);
        assert!((x[0] - 1f32.cos()).abs() < 1e-6 && (x[1] - 1f32.sin()).abs() < 1e-6);
        assert_eq!(&x[2..], [0.0, 0.0]);
    }

    #[test]
    fn attention_is_causal_and_groups_heads() {
        // 2 query heads sharing 1 KV head, head_dim 1, two tokens, empty cache.
        let q = [0.0, 0.0, 0.0, 0.0];
        let k = [1.0, 1.0];
        let v = [2.0, 4.0];
        let out = attention(&q, &k, &v, 0, 2, 1, 1);
        // token 0 sees only itself; token 1 averages both (zero queries => uniform weights)
        assert_eq!(out, [2.0, 2.0, 3.0, 3.0]);
    }

    #[test]
    fn swiglu_gates_first_half() {
        let y = swiglu(&[0.0, 100.0, 3.0, 5.0], 2);
        assert_eq!(y[0], 0.0);
        assert!((y[1] - 500.0).abs() < 1e-3);
    }
}
