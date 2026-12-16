//! Each GPU kernel against its CPU reference on synthetic data.
//!
//! The files next to this directory include these tests, each for the device `super::Gpu`.
//! They run with validation when it is available and fail on any validation message. Without
//! a usable device they are skipped with a note.

use std::sync::Arc;

use half::{bf16, f16};
use magma::backend::cpu::ops;
use magma::backend::gpu::{
    BlockChoice, BranchBlocks, CommandRunner, Commands, DeltaHeads, Device, GpuOptions, Heads, Kernels, Placement, Rows, Uploader, Weight,
    Window, rope_table,
};
use magma::gguf::GgmlType;

use super::Gpu;

type Buffer = <Gpu as Device>::Buffer;

struct Ctx {
    gpu: Arc<Gpu>,
    kernels: Kernels<Gpu>,
    runner: <Gpu as Device>::Runner,
    uploader: Uploader<Gpu>,
}

impl Ctx {
    fn new() -> Option<Self> {
        let gpu = Gpu::new(&GpuOptions {
            validation: true,
            ..Default::default()
        })
        .or_else(|_| Gpu::new(&GpuOptions::default()));
        let gpu = match gpu {
            Ok(gpu) => Arc::new(gpu),
            Err(e) => {
                eprintln!("SKIPPED: no usable {} device ({e})", Gpu::TITLE);
                return None;
            }
        };
        Some(Self {
            kernels: Kernels::new(&gpu).unwrap(),
            runner: gpu.runner().unwrap(),
            uploader: Uploader::new(),
            gpu,
        })
    }

    fn upload(&mut self, data: &[f32]) -> Buffer {
        self.uploader.buffer_f32(&self.gpu, &mut self.runner, data).unwrap()
    }

    fn device(&self, elems: usize) -> Buffer {
        self.gpu.buffer(elems as u64 * 4, Placement::Device).unwrap()
    }

    fn download(&mut self, b: &Buffer, n: usize) -> Vec<f32> {
        self.uploader.download_f32(&self.gpu, &mut self.runner, b, n).unwrap()
    }

    fn finish(self) {
        assert_eq!(self.gpu.validation_issues(), 0, "validation reported problems");
    }
}

/// Deterministic pseudo-random numbers (xorshift).
struct Rng(u64);

impl Rng {
    fn u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn byte(&mut self) -> u8 {
        (self.u64() >> 32) as u8
    }
    /// Uniform in [-1, 1).
    fn f32(&mut self) -> f32 {
        ((self.u64() >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.f32()).collect()
    }
}

/// Random but well-formed tensor data: random codes, small finite block scales.
fn random_weights(rng: &mut Rng, ty: GgmlType, n_elems: usize) -> Vec<u8> {
    let small = |rng: &mut Rng| f16::from_f32(0.002 + rng.f32().abs() * 0.01).to_le_bytes();
    let n_bytes = ty.byte_size(n_elems as u64).unwrap() as usize;
    let mut data: Vec<u8> = (0..n_bytes).map(|_| rng.byte()).collect();
    match ty {
        GgmlType::F32 => {
            for c in data.chunks_exact_mut(4) {
                c.copy_from_slice(&(rng.f32() * 0.1).to_le_bytes());
            }
        }
        GgmlType::F16 => {
            for c in data.chunks_exact_mut(2) {
                c.copy_from_slice(&f16::from_f32(rng.f32() * 0.1).to_le_bytes());
            }
        }
        GgmlType::BF16 => {
            for c in data.chunks_exact_mut(2) {
                c.copy_from_slice(&bf16::from_f32(rng.f32() * 0.1).to_le_bytes());
            }
        }
        GgmlType::Q4K | GgmlType::Q5K => {
            let block = if ty == GgmlType::Q4K { 144 } else { 176 };
            for b in data.chunks_exact_mut(block) {
                b[0..2].copy_from_slice(&small(rng));
                b[2..4].copy_from_slice(&small(rng));
            }
        }
        GgmlType::Q6K => {
            for b in data.chunks_exact_mut(210) {
                b[208..210].copy_from_slice(&small(rng));
            }
        }
        GgmlType::Q3K => {
            for b in data.chunks_exact_mut(110) {
                b[108..110].copy_from_slice(&small(rng));
            }
        }
        // A scale at the start of every block, and codes of which all values are valid.
        GgmlType::Q4_0
        | GgmlType::Q5_0
        | GgmlType::Q8_0
        | GgmlType::IQ4NL
        | GgmlType::IQ4XS
        | GgmlType::IQ2XXS
        | GgmlType::IQ2XS
        | GgmlType::IQ2S
        | GgmlType::IQ3XXS => {
            let block = ty.block_layout().unwrap().1 as usize;
            for b in data.chunks_exact_mut(block) {
                b[0..2].copy_from_slice(&small(rng));
            }
        }
        other => panic!("no generator for {other}"),
    }
    data
}

#[track_caller]
fn assert_close(got: &[f32], want: &[f32], rel: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= rel * scale,
            "{what}: element {i}: gpu {g} vs cpu {w} (tolerance {} of scale {scale})",
            rel
        );
    }
}

#[test]
fn matmul_matches_cpu_for_every_weight_type() {
    let Some(mut ctx) = Ctx::new() else { return };
    let mut rng = Rng(0x1234_5678_9abc_def1);
    // (type, row length, rows): row lengths cover one block, several blocks per invocation,
    // and more blocks than invocations.
    let cases = [
        (GgmlType::Q4K, 256, 5),
        (GgmlType::Q4K, 3072, 19),
        (GgmlType::Q5K, 768, 33),
        (GgmlType::Q6K, 2560, 17),
        (GgmlType::Q6K, 256, 3),
        (GgmlType::Q3K, 512, 13),
        (GgmlType::Q3K, 256, 4),
        (GgmlType::Q8_0, 896, 11),
        (GgmlType::Q5_0, 896, 23),
        (GgmlType::Q5_0, 32, 2),
        (GgmlType::Q4_0, 160, 7),
        (GgmlType::F16, 96, 21),
        (GgmlType::F32, 1024, 9),
        (GgmlType::BF16, 96, 21),
        (GgmlType::IQ4NL, 160, 7),
        (GgmlType::IQ4XS, 768, 33),
        (GgmlType::IQ2XXS, 256, 5),
        (GgmlType::IQ2XXS, 2048, 70),
        (GgmlType::IQ2XS, 512, 19),
        (GgmlType::IQ2S, 512, 67),
        (GgmlType::IQ3XXS, 768, 12),
    ];
    // Token counts for every shape of the kernels, including ones that do not fill the last
    // group of tokens.
    for ((ty, n_in, n_out), n_tok) in cases.into_iter().flat_map(|c| [1, 3, 4, 6, 20, 32].map(|n| (c, n))) {
        let data = random_weights(&mut rng, ty, n_in * n_out);
        let w = Weight::upload(&ctx.gpu, &mut ctx.runner, &mut ctx.uploader, ty, &data, n_in, n_out).unwrap();

        // Rows are embedded with padding on both sides to exercise offsets and strides.
        // (The kernel reads activations four at a time, so input rows are 4-aligned.)
        let (x_off, x_stride) = (8, n_in + 12);
        let (y_off, y_stride) = (3, n_out + 2);
        let x = rng.vec(n_tok * n_in);
        let mut x_padded = vec![1e9f32; x_off + n_tok * x_stride];
        for t in 0..n_tok {
            x_padded[x_off + t * x_stride..][..n_in].copy_from_slice(&x[t * n_in..][..n_in]);
        }
        let y_len = y_off + n_tok * y_stride;
        let y_init = rng.vec(y_len);
        let xb = ctx.upload(&x_padded);
        let want = ops::linear_raw(ty, &data, n_in, n_out, &x, n_tok).unwrap();

        for accumulate in [false, true] {
            let yb = ctx.upload(&y_init);
            ctx.runner
                .run(|rec| {
                    ctx.kernels.matmul(
                        rec,
                        &w,
                        Rows::new(&xb, x_off, x_stride),
                        Rows::new(&yb, y_off, y_stride),
                        n_tok,
                        accumulate,
                    )
                })
                .unwrap();
            let got = ctx.download(&yb, y_len);
            let mut expect = y_init.clone();
            for t in 0..n_tok {
                for r in 0..n_out {
                    let at = y_off + t * y_stride + r;
                    let v = want[t * n_out + r];
                    expect[at] = if accumulate { expect[at] + v } else { v };
                }
            }
            assert_close(&got, &expect, 2e-5, &format!("matmul {ty} [{n_in}, {n_out}] x{n_tok} accumulate={accumulate}"));
        }
    }
    ctx.finish();
}

#[test]
fn matmul_handles_more_rows_than_one_dispatch_dimension() {
    let Some(mut ctx) = Ctx::new() else { return };
    let mut rng = Rng(77);
    let (ty, n_in, n_out) = (GgmlType::Q4K, 256, 40_000);
    let data = random_weights(&mut rng, ty, n_in * n_out);
    let w = Weight::upload(&ctx.gpu, &mut ctx.runner, &mut ctx.uploader, ty, &data, n_in, n_out).unwrap();
    let x = rng.vec(n_in);
    let xb = ctx.upload(&x);
    // One extra element after the output detects writes past the last row.
    let yb = ctx.upload(&vec![7.0; n_out + 1]);
    ctx.runner
        .run(|rec| ctx.kernels.matmul(rec, &w, Rows::new(&xb, 0, n_in), Rows::new(&yb, 0, n_out), 1, false))
        .unwrap();
    let got = ctx.download(&yb, n_out + 1);
    let want = ops::linear_raw(ty, &data, n_in, n_out, &x, 1).unwrap();
    assert_close(&got[..n_out], &want, 2e-5, "tall matmul");
    assert_eq!(got[n_out], 7.0, "wrote past the last row");
    ctx.finish();
}

#[test]
fn rms_norm_matches_cpu() {
    let Some(mut ctx) = Ctx::new() else { return };
    let mut rng = Rng(3);
    for n in [4, 60, 64, 100, 3072] {
        let n_tok = 4;
        let x = rng.vec((n_tok + 1) * n);
        let weight = rng.vec(n);
        let (xb, wb, yb) = (ctx.upload(&x), ctx.upload(&weight), ctx.upload(&vec![5.0; (n_tok + 2) * n]));
        // Skip the first input row and write from the second output row.
        ctx.runner
            .run(|rec| {
                ctx.kernels.rms_norm(rec, Rows::new(&xb, n, n), &wb, Rows::new(&yb, n, n), n, n_tok, 1e-5)
            })
            .unwrap();
        let got = ctx.download(&yb, (n_tok + 2) * n);
        let want = ops::rms_norm(&x[n..], &weight, 1e-5);
        assert_close(&got[n..(n_tok + 1) * n], &want, 1e-5, &format!("rms_norm n={n}"));
        assert!(got[..n].iter().chain(&got[(n_tok + 1) * n..]).all(|&v| v == 5.0), "wrote outside the rows");
    }
    ctx.finish();
}

#[test]
fn rope_matches_cpu() {
    use magma::model::RopeKind::{Neox, Norm};
    let Some(mut ctx) = Ctx::new() else { return };
    let mut rng = Rng(11);
    let (n_heads, head_dim, n_tok, pos0, n_ctx) = (3, 16, 5, 37, 64);
    let width = n_heads * head_dim;
    for (n_rot, kind) in [(16, Neox), (12, Neox), (0, Neox), (16, Norm), (12, Norm)] {
        let factors: Vec<f32> = (0..8).map(|i| 1.0 + i as f32 * 0.1).collect();
        let rope = ops::Rope::new(kind, head_dim, n_rot.max(2), 10000.0, 1.19, &factors);
        let table = rope_table(&rope, n_ctx);
        let tb = ctx.upload(&table);

        // Source rows sit inside wider rows, like K inside the fused QKV output.
        let (src_off, src_stride) = (9, width + 20);
        let src = rng.vec(src_off + n_tok * src_stride);
        let sb = ctx.upload(&src);
        let (dst_off, dst_len) = (width, (n_tok + 2) * width);
        let db = ctx.upload(&vec![-3.0; dst_len]);
        ctx.runner
            .run(|rec| {
                ctx.kernels.rope(
                    rec,
                    Rows::new(&sb, src_off, src_stride),
                    &tb,
                    Rows::new(&db, dst_off, width),
                    n_heads,
                    head_dim,
                    n_rot,
                    kind,
                    pos0,
                    n_tok,
                )
            })
            .unwrap();
        let got = ctx.download(&db, dst_len);

        let mut want: Vec<f32> = (0..n_tok)
            .flat_map(|t| src[src_off + t * src_stride..][..width].to_vec())
            .collect();
        if n_rot > 0 {
            rope.apply(&mut want, n_heads, pos0);
        }
        assert_close(&got[dst_off..dst_off + n_tok * width], &want, 1e-5, &format!("rope n_rot={n_rot} {kind:?}"));
        assert!(got[..dst_off].iter().chain(&got[dst_off + n_tok * width..]).all(|&v| v == -3.0));
    }
    ctx.finish();
}

#[test]
fn add_bias_matches_cpu() {
    let Some(mut ctx) = Ctx::new() else { return };
    let mut rng = Rng(21);
    // Rows of 70 inside rows 100 wide, starting at column 13 (like K's bias inside QKV).
    let (n, n_tok, off, stride) = (70, 5, 13, 100);
    let bias = rng.vec(n);
    let dst = rng.vec(off + n_tok * stride);
    let (bb, db) = (ctx.upload(&bias), ctx.upload(&dst));
    ctx.runner
        .run(|rec| ctx.kernels.add_bias(rec, &bb, Rows::new(&db, off, stride), n, n_tok))
        .unwrap();
    let got = ctx.download(&db, dst.len());
    for (i, (&g, &d)) in got.iter().zip(&dst).enumerate() {
        let column = (i + stride - off) % stride;
        let want = if i >= off && column < n { d + bias[column] } else { d };
        assert_eq!(g, want, "element {i}");
    }
    ctx.finish();
}

#[test]
fn attention_of_branches_matches_cpu() {
    let Some(mut ctx) = Ctx::new() else { return };
    let mut rng = Rng(22);
    let (n_head, n_head_kv, head_dim) = (4, 2, 32);
    // Ten shared positions, thirty of three branches in turn, and four new tokens: one of
    // each branch, and one of a new branch that also sees the second.
    let (base, n_past, n_tok) = (10, 40, 4);
    let n_pos = n_past + n_tok;
    let mut owners: Vec<u32> = (0..n_past).map(|p| if p < base { 0 } else { (p % 3) as u32 + 1 }).collect();
    owners.extend([1, 2, 3, 4]);
    let parents = [0, 0, 0, 2];
    let kv_dim = n_head_kv * head_dim;
    let q = rng.vec(n_tok * n_head * head_dim);
    let (k, v) = (rng.vec(n_pos * kv_dim), rng.vec(n_pos * kv_dim));
    let s_stride = n_pos;

    let (qb, kb, vb) = (ctx.upload(&q), ctx.upload(&k), ctx.upload(&v));
    // Integers, passed through as the bits of floats.
    let branches = ctx.upload(bytemuck::cast_slice(&[&owners[..], &parents[..]].concat()));
    let scores = ctx.upload(&vec![f32::NAN; n_tok * n_head * s_stride]);
    let out = ctx.device(n_tok * n_head * head_dim);
    let heads = Heads {
        n_head,
        n_head_kv,
        head_dim,
    };
    ctx.runner
        .run(|rec| {
            let masked = Some((&branches, base, n_pos));
            ctx.kernels.attention_from(rec, &qb, &kb, &vb, &scores, s_stride, &out, heads, n_past, n_tok, Window::default(), masked, None)
        })
        .unwrap();
    let got = ctx.download(&out, q.len());
    let visible: Vec<Vec<u32>> = (0..n_tok)
        .map(|t| {
            let own = |p: &usize| *p < base || owners[*p] == owners[n_past + t] || owners[*p] == parents[t];
            (0..=n_past + t).filter(own).map(|p| p as u32).collect()
        })
        .collect();
    assert_eq!(visible[3].len(), base + 10 + 1 + 1, "the child sees its parent's positions and its own");
    let want = ops::attention_over(&q, &k, &v, n_past, n_head, n_head_kv, head_dim, Some(&visible));
    assert_close(&got, &want, 2e-5, "attention of branches");
    ctx.finish();
}

#[test]
fn attention_in_a_window_sees_only_its_sequence() {
    let Some(mut ctx) = Ctx::new() else { return };
    let mut rng = Rng(23);
    let (n_head, n_head_kv, head_dim) = (4, 2, 32);
    let kv_dim = n_head_kv * head_dim;
    // A cache of two sequences of 64 positions each; the second holds 20 cached positions
    // and gets 3 new tokens, which are rows 5.. of a batch of 8.
    let (capacity, n_past, n_tok, t_off) = (64, 20, 3, 5);
    let kv_off = capacity;
    let n_pos = n_past + n_tok;
    let own_q = rng.vec(n_tok * n_head * head_dim);
    let own_k = rng.vec(n_pos * kv_dim);
    let own_v = rng.vec(n_pos * kv_dim);
    // Everything outside the window is poison: it must never be read.
    let poison = |n: usize| vec![f32::NAN; n];
    let q = [poison(t_off * n_head * head_dim), own_q.clone(), poison(n_head * head_dim)].concat();
    let k = [poison(kv_off * kv_dim), own_k.clone(), poison((capacity - n_pos) * kv_dim)].concat();
    let v = [poison(kv_off * kv_dim), own_v.clone(), poison((capacity - n_pos) * kv_dim)].concat();
    let rows = t_off + n_tok + 1;
    let s_stride = capacity;
    let (qb, kb, vb) = (ctx.upload(&q), ctx.upload(&k), ctx.upload(&v));
    let scores = ctx.upload(&poison(rows * n_head * s_stride));
    let out = ctx.upload(&vec![7.0; rows * n_head * head_dim]);
    let heads = Heads {
        n_head,
        n_head_kv,
        head_dim,
    };
    let window = Window { t_off, kv_off };
    ctx.runner
        .run(|rec| ctx.kernels.attention_from(rec, &qb, &kb, &vb, &scores, s_stride, &out, heads, n_past, n_tok, window, None, None))
        .unwrap();
    let got = ctx.download(&out, rows * n_head * head_dim);
    let width = n_head * head_dim;
    let want = ops::attention(&own_q, &own_k, &own_v, n_past, n_head, n_head_kv, head_dim);
    assert_close(&got[t_off * width..(t_off + n_tok) * width], &want, 2e-5, "attention in a window");
    assert!(got[..t_off * width].iter().chain(&got[(t_off + n_tok) * width..]).all(|&x| x == 7.0), "rows of other tokens were written");
    ctx.finish();
}

#[test]
fn attention_matches_cpu() {
    let Some(mut ctx) = Ctx::new() else { return };
    let mut rng = Rng(21);
    // (heads, kv heads, head_dim, cached positions, new tokens)
    let cases = [
        (4, 2, 32, 0, 1),
        (4, 2, 32, 0, 6),
        (6, 2, 128, 70, 3),
        (2, 2, 16, 200, 1),
        (3, 1, 64, 63, 2),
        (2, 1, 48, 1000, 4),
        // Whole groups of tokens, and groups with a rest.
        (4, 2, 32, 0, 8),
        (6, 2, 128, 91, 32),
        (3, 1, 48, 250, 21),
    ];
    for (n_head, n_head_kv, head_dim, n_past, n_tok) in cases {
        let n_pos = n_past + n_tok;
        let kv_dim = n_head_kv * head_dim;
        let q = rng.vec(n_tok * n_head * head_dim);
        // Entries beyond the visible positions are poison: they must never be read.
        let mut k = rng.vec(n_pos * kv_dim);
        let mut v = rng.vec(n_pos * kv_dim);
        k.extend(std::iter::repeat_n(f32::NAN, kv_dim));
        v.extend(std::iter::repeat_n(f32::NAN, kv_dim));
        let s_stride = n_pos + 5;

        let (qb, kb, vb) = (ctx.upload(&q), ctx.upload(&k), ctx.upload(&v));
        let scores = ctx.upload(&vec![f32::NAN; n_tok * n_head * s_stride]);
        let out = ctx.device(n_tok * n_head * head_dim);
        let heads = Heads {
            n_head,
            n_head_kv,
            head_dim,
        };
        ctx.runner
            .run(|rec| ctx.kernels.attention(rec, &qb, &kb, &vb, &scores, s_stride, &out, heads, n_past, n_tok))
            .unwrap();
        let got = ctx.download(&out, q.len());
        let want = ops::attention(&q, &k, &v, n_past, n_head, n_head_kv, head_dim);
        assert_close(
            &got,
            &want,
            2e-5,
            &format!("attention heads={n_head}/{n_head_kv} dim={head_dim} past={n_past} new={n_tok}"),
        );
    }
    ctx.finish();
}

#[test]
fn swiglu_matches_cpu() {
    let Some(mut ctx) = Ctx::new() else { return };
    let mut rng = Rng(5);
    for n in [1, 64, 1000] {
        let n_tok = 3;
        let up: Vec<f32> = rng.vec(n_tok * 2 * n).iter().map(|v| v * 12.0).collect();
        let (ub, ab) = (ctx.upload(&up), ctx.upload(&vec![9.0; n_tok * n + 1]));
        ctx.runner.run(|rec| ctx.kernels.swiglu(rec, &ub, &ab, n, n_tok)).unwrap();
        let got = ctx.download(&ab, n_tok * n + 1);
        assert_close(&got[..n_tok * n], &ops::swiglu(&up, n), 1e-5, &format!("swiglu n={n}"));
        assert_eq!(got[n_tok * n], 9.0);
    }
    ctx.finish();
}

#[test]
fn norm_groups_matches_cpu() {
    let Some(mut ctx) = Ctx::new() else { return };
    let mut rng = Rng(8);
    // (group width, groups, elements between group starts, weight groups; 0: L2, no weight)
    for (n, n_groups, x_group, w_groups) in [(4, 1, 4, 1), (64, 3, 64, 1), (100, 2, 150, 2), (256, 5, 512, 1), (128, 6, 128, 0)] {
        let n_tok = 3;
        let x_stride = n_groups * x_group + 3;
        let y_stride = n_groups * n + 1;
        let x = rng.vec(2 + n_tok * x_stride);
        let weight = rng.vec(w_groups * n);
        let (xb, yb) = (ctx.upload(&x), ctx.upload(&vec![5.0; 1 + n_tok * y_stride]));
        let wb = (w_groups > 0).then(|| ctx.upload(&weight));
        ctx.runner
            .run(|rec| {
                let (src, dst) = (Rows::new(&xb, 2, x_stride), Rows::new(&yb, 1, y_stride));
                ctx.kernels.norm_groups(rec, src, x_group, wb.as_ref(), dst, n, n_groups, n_tok, 1e-6)
            })
            .unwrap();
        let got = ctx.download(&yb, 1 + n_tok * y_stride);
        assert_eq!(got[0], 5.0, "wrote before the rows");
        for t in 0..n_tok {
            let mut row: Vec<f32> = (0..n_groups)
                .flat_map(|g| x[2 + t * x_stride + g * x_group..][..n].to_vec())
                .collect();
            let want = if w_groups > 0 {
                ops::rms_norm_groups(&row, &weight, n, 1e-6)
            } else {
                ops::l2_norm(&mut row, n, 1e-6);
                row
            };
            let at = 1 + t * y_stride;
            assert_close(&got[at..at + n_groups * n], &want, 1e-5, &format!("norm_groups n={n} token {t}"));
            assert_eq!(got[at + n_groups * n], 5.0, "wrote between the rows");
        }
    }
    ctx.finish();
}

#[test]
fn gate_matches_cpu() {
    let Some(mut ctx) = Ctx::new() else { return };
    let mut rng = Rng(13);
    for (n, n_groups, s_group, silu) in [(3, 1, 3, false), (64, 4, 128, false), (100, 3, 100, true)] {
        let n_tok = 3;
        let s_stride = n_groups * s_group + 2;
        let d_stride = n_groups * n + 1;
        let src: Vec<f32> = rng.vec(1 + n_tok * s_stride).iter().map(|v| v * 8.0).collect();
        let dst = rng.vec(n_tok * d_stride);
        let (sb, db) = (ctx.upload(&src), ctx.upload(&dst));
        ctx.runner
            .run(|rec| {
                let (s, d) = (Rows::new(&sb, 1, s_stride), Rows::new(&db, 0, d_stride));
                ctx.kernels.gate(rec, s, s_group, d, n, n_groups, n_tok, silu)
            })
            .unwrap();
        let got = ctx.download(&db, dst.len());
        let mut want = dst.clone();
        for t in 0..n_tok {
            for i in 0..n_groups * n {
                let z = src[1 + t * s_stride + (i / n) * s_group + i % n];
                want[t * d_stride + i] *= if silu { ops::silu(z) } else { ops::sigmoid(z) };
            }
        }
        assert_close(&got, &want, 1e-5, &format!("gate n={n} silu={silu}"));
    }
    ctx.finish();
}

#[test]
fn causal_conv_matches_cpu_across_calls() {
    let Some(mut ctx) = Ctx::new() else { return };
    let mut rng = Rng(34);
    let cases = [(5, 4, 1, false), (200, 4, 1, true), (64, 2, 1, true), (7, 1, 1, false), (70, 4, 3, true), (9, 2, 5, false)];
    for (channels, kernel, dilation, silu) in cases {
        let past = (kernel - 1) * dilation;
        let weight = rng.vec(kernel * channels);
        let wb = ctx.upload(&weight);
        // The history sits at an offset in a larger buffer and starts out as zeros.
        let h_off = 8;
        let hb = ctx.upload(&vec![0.0; h_off + past * channels + 4]);
        let mut history = vec![0.0; past * channels];
        // Calls shorter than, as long as and longer than the history.
        for n_tok in [1, 2, 1, past.max(1), past + 3, 1] {
            let x_stride = channels + 3;
            let x = rng.vec(n_tok * x_stride);
            let rows: Vec<f32> = x.chunks(x_stride).flat_map(|r| r[..channels].to_vec()).collect();
            let (xb, yb) = (ctx.upload(&x), ctx.device(n_tok * channels));
            ctx.runner
                .run(|rec| {
                    let (src, dst) = (Rows::new(&xb, 0, x_stride), Rows::new(&yb, 0, channels));
                    ctx.kernels.causal_conv(rec, &hb, h_off, src, &wb, dst, channels, kernel, dilation, n_tok, silu)
                })
                .unwrap();
            let mut want = ops::causal_conv(&mut history, &rows, &weight, channels, kernel, dilation);
            if silu {
                want.iter_mut().for_each(|v| *v = ops::silu(*v));
            }
            let what = format!("causal_conv channels={channels} kernel={kernel}x{dilation} tokens={n_tok}");
            assert_close(&ctx.download(&yb, n_tok * channels), &want, 1e-5, &what);
            let stored = ctx.download(&hb, h_off + past * channels + 4);
            assert_eq!(stored[h_off..h_off + past * channels], history[..], "{what}: history");
            assert!(stored[..h_off].iter().chain(&stored[h_off + past * channels..]).all(|&v| v == 0.0));
        }
    }
    ctx.finish();
}

#[test]
fn delta_matches_cpu_across_calls() {
    let Some(mut ctx) = Ctx::new() else { return };
    let mut rng = Rng(55);
    for (dim, n_k, n_v) in [(4, 1, 1), (64, 2, 4), (128, 3, 3), (68, 2, 3)] {
        let heads = DeltaHeads { dim, n_k, n_v };
        let (key_dim, value_dim) = (n_k * dim, n_v * dim);
        // Decay biases, then rates, which are negative.
        let mut rates = rng.vec(n_v);
        rates.extend(rng.vec(n_v).iter().map(|v| -v.abs() - 0.05));
        let rb = ctx.upload(&rates);
        let s_off = 12;
        let sb = ctx.upload(&vec![0.0; s_off + n_v * dim * dim + 4]);
        let mut memory = vec![0f32; n_v * dim * dim];

        for n_tok in [1, 3, 1, 5] {
            // Queries and keys of unit length, as the layer provides them.
            let mut qk = rng.vec(n_tok * 2 * key_dim);
            ops::l2_norm(&mut qk, dim, 1e-6);
            let v_stride = value_dim + 5;
            let v = rng.vec(2 + n_tok * v_stride);
            let ba: Vec<f32> = rng.vec(n_tok * 2 * n_v).iter().map(|x| x * 3.0).collect();
            let (qkb, vb, bab) = (ctx.upload(&qk), ctx.upload(&v), ctx.upload(&ba));
            let ob = ctx.device(n_tok * value_dim);
            ctx.runner
                .run(|rec| {
                    let values = Rows::new(&vb, 2, v_stride);
                    ctx.kernels.delta(rec, &sb, s_off, &qkb, values, &bab, &rb, &ob, heads, n_tok)
                })
                .unwrap();

            let mut want = vec![0f32; n_tok * value_dim];
            for t in 0..n_tok {
                for vh in 0..n_v {
                    let kh = vh % n_k;
                    let q = &qk[t * 2 * key_dim + kh * dim..][..dim];
                    let k = &qk[t * 2 * key_dim + key_dim + kh * dim..][..dim];
                    let value = &v[2 + t * v_stride + vh * dim..][..dim];
                    let beta = ops::sigmoid(ba[t * 2 * n_v + vh]);
                    let decay = (ops::softplus(ba[t * 2 * n_v + n_v + vh] + rates[vh]) * rates[n_v + vh]).exp();
                    let state = &mut memory[vh * dim * dim..][..dim * dim];
                    ops::delta_step(state, q, k, value, decay, beta, &mut want[t * value_dim + vh * dim..][..dim]);
                }
            }
            let what = format!("delta dim={dim} heads={n_k}/{n_v} tokens={n_tok}");
            assert_close(&ctx.download(&ob, n_tok * value_dim), &want, 2e-5, &what);
            let stored = ctx.download(&sb, s_off + memory.len() + 4);
            assert_close(&stored[s_off..s_off + memory.len()], &memory, 2e-5, &format!("{what}: memory"));
            assert!(stored[..s_off].iter().chain(&stored[s_off + memory.len()..]).all(|&x| x == 0.0));
        }
    }
    ctx.finish();
}

#[test]
fn copy_moves_only_its_range() {
    let Some(mut ctx) = Ctx::new() else { return };
    let mut rng = Rng(91);
    let src = rng.vec(400);
    let (sb, db) = (ctx.upload(&src), ctx.upload(&[7.0; 400]));
    ctx.runner.run(|rec| rec.copy(&sb, 12, &db, 40, 300 * 4)).unwrap();
    let got = ctx.download(&db, 400);
    assert_eq!(got[10..310], src[3..303]);
    assert!(got[..10].iter().chain(&got[310..]).all(|&v| v == 7.0), "wrote outside the range");
    ctx.finish();
}

#[test]
fn profiling_counts_every_dispatch_and_changes_no_result() {
    let Some(mut ctx) = Ctx::new() else { return };
    if let Err(e) = ctx.runner.enable_profiling() {
        eprintln!("SKIPPED: {e}");
        return;
    }
    let b = ctx.upload(&vec![1.0; 4096]);
    // Each bias adds one to what the one before it wrote.
    let total = ctx.upload(&vec![0.0; 4096]);
    ctx.runner
        .run(|rec| {
            for _ in 0..50 {
                ctx.kernels.add_bias(rec, &b, Rows::new(&total, 0, 4096), 4096, 1);
            }
        })
        .unwrap();
    assert!(ctx.download(&total, 4096).iter().all(|&v| v == 50.0));
    let rows = ctx.runner.profile();
    let bias = rows.iter().find(|r| r.0 == "bias").expect("a row for the kernel");
    assert_eq!(bias.1, 50);
    assert!(bias.2 > 0.0 && bias.2 < 1e3, "{} ms", bias.2);
    ctx.finish();
}

#[test]
fn zero_clears_only_its_range() {
    let Some(mut ctx) = Ctx::new() else { return };
    let b = ctx.upload(&[7.0; 16]);
    ctx.runner.run(|rec| rec.zero(&b, 16, 32)).unwrap();
    let got = ctx.download(&b, 16);
    assert!(got[..4].iter().chain(&got[12..]).all(|&v| v == 7.0) && got[4..12].iter().all(|&v| v == 0.0), "{got:?}");
    ctx.finish();
}

/// The numbers that a buffer of integers holds.
fn integers(ctx: &mut Ctx, b: &Buffer, n: usize) -> Vec<u32> {
    ctx.download(b, n).iter().map(|v| v.to_bits()).collect()
}

fn upload_integers(ctx: &mut Ctx, data: &[u32]) -> Buffer {
    ctx.uploader.buffer(&ctx.gpu, &mut ctx.runner, bytemuck::cast_slice(data)).unwrap()
}

#[test]
fn route_chooses_the_best_experts() {
    let Some(mut ctx) = Ctx::new() else { return };
    let mut rng = Rng(101);
    for (n_expert, n_used) in [(1, 1), (8, 2), (60, 4), (256, 8), (130, 64)] {
        let n_tok = 5;
        let mut scores: Vec<f32> = rng.vec(n_tok * n_expert).iter().map(|v| v * 9.0).collect();
        // Equal scores: the first expert comes first.
        scores[..n_expert].iter_mut().for_each(|v| *v = (*v * 0.3).round());
        let sb = ctx.upload(&scores);
        let (ib, wb) = (ctx.device(n_tok * n_used), ctx.device(n_tok * n_used));
        ctx.runner.run(|rec| ctx.kernels.route(rec, &sb, &ib, &wb, n_expert, n_used, n_tok)).unwrap();
        let (ids, weights) = (integers(&mut ctx, &ib, n_tok * n_used), ctx.download(&wb, n_tok * n_used));
        for (t, s) in scores.chunks_exact(n_expert).enumerate() {
            let mut probs = s.to_vec();
            ops::softmax(&mut probs);
            let mut order: Vec<u32> = (0..n_expert as u32).collect();
            order.sort_by(|&a, &b| s[b as usize].partial_cmp(&s[a as usize]).unwrap().then(a.cmp(&b)));
            let chosen = &order[..n_used];
            let total: f32 = chosen.iter().map(|&e| probs[e as usize]).sum();
            let want: Vec<f32> = chosen.iter().map(|&e| probs[e as usize] / total).collect();
            let what = format!("{n_used} of {n_expert} experts, token {t}");
            assert_eq!(&ids[t * n_used..][..n_used], chosen, "{what}");
            assert_close(&weights[t * n_used..][..n_used], &want, 1e-5, &what);
        }
    }
    ctx.finish();
}

#[test]
fn expert_matmuls_match_cpu_for_every_weight_type() {
    let Some(mut ctx) = Ctx::new() else { return };
    let mut rng = Rng(202);
    let cases = [
        (GgmlType::Q3K, 256, 4),
        (GgmlType::Q4K, 512, 70),
        (GgmlType::Q5K, 256, 33),
        (GgmlType::Q6K, 512, 17),
        (GgmlType::Q4_0, 160, 7),
        (GgmlType::Q5_0, 96, 5),
        (GgmlType::Q8_0, 96, 130),
        (GgmlType::F16, 96, 3),
        (GgmlType::F32, 64, 9),
        (GgmlType::BF16, 96, 21),
        (GgmlType::IQ4NL, 160, 7),
        (GgmlType::IQ4XS, 256, 33),
        (GgmlType::IQ2XXS, 2048, 66),
        (GgmlType::IQ2XS, 512, 19),
        (GgmlType::IQ2S, 512, 65),
        (GgmlType::IQ3XXS, 256, 12),
    ];
    for (ty, n_in, n_out) in cases {
        let (n_expert, n_used) = (7, 3);
        let data = random_weights(&mut rng, ty, n_in * n_out * n_expert);
        let each = data.len() / n_expert;
        let w = Weight::upload(&ctx.gpu, &mut ctx.runner, &mut ctx.uploader, ty, &data, n_in, n_out * n_expert).unwrap();
        // One token, and batches in which many tokens choose the same expert.
        for (n_tok, x_pairs) in [(1, n_used), (2, 1), (9, n_used), (32, n_used), (32, 1)] {
            let n_pairs = n_tok * n_used;
            let n_rows = n_pairs / x_pairs;
            let ids: Vec<u32> = (0..n_pairs).map(|p| if n_tok == 32 && p % 2 == 0 { 4 } else { rng.byte() as u32 % 7 }).collect();
            let (x_off, x_stride, y_off, y_stride) = (4, n_in + 8, 3, n_out + 2);
            let x = rng.vec(x_off + n_rows * x_stride);
            let (xb, ib) = (ctx.upload(&x), upload_integers(&mut ctx, &ids));
            let yb = ctx.upload(&vec![7.0; y_off + n_pairs * y_stride]);
            let order = ctx.device(2 * n_pairs);
            ctx.runner
                .run(|rec| {
                    let order = ctx.kernels.share_experts(rec, &ib, &order, n_pairs, n_tok);
                    let (x, y) = (Rows::new(&xb, x_off, x_stride), Rows::new(&yb, y_off, y_stride));
                    ctx.kernels.matmul_experts(rec, &w, n_expert, &ib, order, x, x_pairs, y, n_pairs)
                })
                .unwrap();
            let got = ctx.download(&yb, y_off + n_pairs * y_stride);
            let mut want = vec![7.0; got.len()];
            for (p, &e) in ids.iter().enumerate() {
                let x = &x[x_off + p / x_pairs * x_stride..][..n_in];
                let row = ops::linear_raw(ty, &data[e as usize * each..][..each], n_in, n_out, x, 1).unwrap();
                want[y_off + p * y_stride..][..n_out].copy_from_slice(&row);
            }
            assert_close(&got, &want, 2e-5, &format!("experts {ty} [{n_in}, {n_out}] tokens={n_tok} x_pairs={x_pairs}"));
        }
    }
    ctx.finish();
}

#[test]
fn weighted_sum_matches_cpu() {
    let Some(mut ctx) = Ctx::new() else { return };
    let mut rng = Rng(303);
    for (n, terms, squash, accumulate) in [(100, 8, false, false), (64, 3, false, true), (70, 1, true, true)] {
        let n_tok = 3;
        let (v, weights, y) = (rng.vec(n_tok * terms * n), rng.vec(n_tok * terms), rng.vec(n_tok * n + 1));
        let (vb, wb, yb) = (ctx.upload(&v), ctx.upload(&weights), ctx.upload(&y));
        ctx.runner.run(|rec| ctx.kernels.weighted_sum(rec, &vb, &wb, &yb, n, terms, n_tok, squash, accumulate)).unwrap();
        let mut want = y.clone();
        for (at, want) in want[..n_tok * n].iter_mut().enumerate() {
            let first = at / n * terms;
            let weight = |j: usize| if squash { ops::sigmoid(weights[first + j]) } else { weights[first + j] };
            let sum: f32 = (0..terms).map(|j| weight(j) * v[(first + j) * n + at % n]).sum();
            *want = if accumulate { *want + sum } else { sum };
        }
        assert_close(&ctx.download(&yb, y.len()), &want, 1e-5, &format!("weighted_sum n={n} terms={terms}"));
    }
    ctx.finish();
}

#[test]
fn residual_streams_match_cpu() {
    let Some(mut ctx) = Ctx::new() else { return };
    let mut rng = Rng(404);
    for (n, n_streams) in [(64, 4), (100, 3), (4, 1)] {
        let n_tok = 3;
        let wide = n_streams * n;
        let (x, gates, block) = (rng.vec(n_tok * wide), rng.vec(n_tok * wide), rng.vec(n_tok * n));
        let values = rng.vec(n_tok * n);
        // Rows of `[low rank | inject]`.
        let (rank, stride) = (12, 12 + n_streams);
        let low: Vec<f32> = rng.vec(n_tok * stride).iter().map(|v| v * 6.0).collect();
        let [xb, gb, bb, vb, lb] = [&x, &gates, &block, &values, &low].map(|d| ctx.upload(d));
        let (read, act, gated) = (ctx.upload(&vec![5.0; (n_tok + 1) * n]), ctx.device(n_tok * rank), ctx.device(n_tok * wide));
        let written = ctx.upload(&x);
        let share = 1.0 / n_streams as f32;
        ctx.runner
            .run(|rec| {
                let k = &ctx.kernels;
                k.read_streams(rec, &xb, &gb, Rows::new(&read, n, n), n, n_streams, n_tok);
                k.write_streams(rec, &bb, Rows::new(&lb, rank, stride), &written, n, n_streams, n_tok);
                k.scaled_silu(rec, Rows::new(&lb, 0, stride), &act, rank, share, n_tok);
                k.match_gate(rec, &xb, &gb, &vb, &gated, n, n_streams, n_tok);
                k.add(rec, &xb, &written, n_tok * wide - 1);
            })
            .unwrap();

        let at = |t: usize, s: usize, e: usize| (t * n_streams + s) * n + e;
        let mut want = vec![5.0; n];
        for (t, e) in (0..n_tok).flat_map(|t| (0..n).map(move |e| (t, e))) {
            want.push((0..n_streams).map(|s| x[at(t, s, e)] * ops::sigmoid(gates[at(t, s, e)])).sum::<f32>() * share);
        }
        assert_close(&ctx.download(&read, want.len()), &want, 1e-5, "read_streams");

        let silu: Vec<f32> = (0..n_tok * rank).map(|i| ops::silu(low[i / rank * stride + i % rank] * share)).collect();
        assert_close(&ctx.download(&act, silu.len()), &silu, 1e-5, "scaled_silu");

        let (mut want, mut want_gated) = (x.clone(), vec![0.0; n_tok * wide]);
        for (t, s) in (0..n_tok).flat_map(|t| (0..n_streams).map(move |s| (t, s))) {
            let weight = 2.0 * ops::sigmoid(low[t * stride + rank + s] * share);
            let product: f32 = (0..n).map(|e| x[at(t, s, e)] * gates[at(t, s, e)]).sum::<f32>() / (n as f32).sqrt();
            let gate = ops::sigmoid(product.signum() * product.abs().max(1e-6).sqrt());
            for e in 0..n {
                want[at(t, s, e)] += weight * block[t * n + e];
                want_gated[at(t, s, e)] = values[t * n + e] * gate;
            }
        }
        // `add` leaves the last element alone.
        want.iter_mut().zip(&x).take(n_tok * wide - 1).for_each(|(w, x)| *w += x);
        assert_close(&ctx.download(&written, want.len()), &want, 1e-5, "write_streams and add");
        assert_close(&ctx.download(&gated, want_gated.len()), &want_gated, 1e-5, "match_gate");
    }
    ctx.finish();
}

#[test]
fn pool_matches_cpu() {
    let Some(mut ctx) = Ctx::new() else { return };
    let mut rng = Rng(505);
    let (dim, members, first, n_blocks) = (68, 16, 5, 3);
    let keys = rng.vec((first + members * n_blocks) * dim);
    let (kb, yb) = (ctx.upload(&keys), ctx.device(n_blocks * dim));
    ctx.runner.run(|rec| ctx.kernels.pool(rec, &kb, first, members, &yb, dim, n_blocks)).unwrap();
    let mean = |at: usize| (0..members).map(|m| keys[(first + at / dim * members + m) * dim + at % dim]).sum::<f32>() / members as f32;
    let want: Vec<f32> = (0..n_blocks * dim).map(mean).collect();
    assert_close(&ctx.download(&yb, want.len()), &want, 1e-5, "pool");
    ctx.finish();
}

#[test]
fn sparse_attention_matches_cpu() {
    let Some(mut ctx) = Ctx::new() else { return };
    let mut rng = Rng(606);
    let (n_index, index_dim) = (2, 12);
    let heads = Heads {
        n_head: 4,
        n_head_kv: 2,
        head_dim: 32,
    };
    let (q_dim, kv_dim) = (4 * 32, 2 * 32);
    // (positions per block, blocks to read, cached positions, new tokens, equal scores)
    let cases = [
        (4, 3, 100, 1, false),
        // The first tokens of the batch still see all blocks.
        (4, 5, 14, 12, false),
        (16, 1, 70, 9, false),
        (2, 70, 400, 3, false),
        // Of blocks with the same score the first ones are read.
        (4, 6, 200, 5, true),
    ];
    for (members, budget, n_past, n_tok, equal) in cases {
        let (t_off, slot_start) = (2, 3 * members);
        let n_pos = n_past + n_tok;
        let n_blocks = n_pos / members;
        let stride = n_blocks + 2;
        let index_q = rng.vec((t_off + n_tok) * n_index * index_dim);
        let mut index_k = rng.vec((3 + n_blocks) * index_dim);
        if equal {
            // Three different keys in turn.
            for b in 3..3 + n_blocks {
                index_k.copy_within(b % 3 * index_dim..(b % 3 + 1) * index_dim, b * index_dim);
            }
        }
        let q = rng.vec((t_off + n_tok) * q_dim);
        let (k, v) = (rng.vec((slot_start + n_pos) * kv_dim), rng.vec((slot_start + n_pos) * kv_dim));
        let [iq, ik, qb, kb, vb] = [&index_q, &index_k, &q, &k, &v].map(|d| ctx.upload(d));
        let s_stride = n_pos + 1;
        let scores = ctx.device((t_off + n_tok) * 4 * s_stride);
        let (block_scores, cuts) = (ctx.device((t_off + n_tok) * stride), ctx.device((t_off + n_tok) * 2));
        let out = ctx.device((t_off + n_tok) * q_dim);
        let choice = BlockChoice {
            scores: &block_scores,
            cuts: &cuts,
            stride,
            members,
            budget,
            branches: None,
        };
        ctx.runner
            .run(|rec| {
                let kernels = &ctx.kernels;
                kernels.choose_blocks(rec, &iq, &ik, &choice, n_index, index_dim, n_past, n_tok, Window { t_off, kv_off: 3 });
                let window = Window {
                    t_off,
                    kv_off: slot_start,
                };
                kernels.attention_from(rec, &qb, &kb, &vb, &scores, s_stride, &out, heads, n_past, n_tok, window, None, Some(&choice));
            })
            .unwrap();

        let visible: Vec<Vec<u32>> = (0..n_tok)
            .map(|t| {
                let complete = (n_past + t + 1) / members;
                let score = |b: usize| -> f32 {
                    let key = &index_k[(3 + b) * index_dim..][..index_dim];
                    let queries = index_q[(t_off + t) * n_index * index_dim..].chunks_exact(index_dim).take(n_index);
                    queries.map(|q| ops::dot(q, key).max(0.0)).sum()
                };
                let mut order: Vec<usize> = (0..complete).collect();
                order.sort_by(|&a, &b| score(b).total_cmp(&score(a)).then(a.cmp(&b)));
                order.truncate(budget);
                order.sort();
                let chosen = order.iter().flat_map(|b| b * members..(b + 1) * members);
                chosen.chain(complete * members..n_past + t + 1).map(|p| p as u32).collect()
            })
            .collect();
        let (k, v) = (&k[slot_start * kv_dim..], &v[slot_start * kv_dim..]);
        let want = ops::attention_over(&q[t_off * q_dim..], k, v, n_past, 4, 2, 32, Some(&visible));
        let got = ctx.download(&out, (t_off + n_tok) * q_dim);
        let what = format!("sparse attention {budget} blocks of {members}, past={n_past} new={n_tok} equal={equal}");
        assert_close(&got[t_off * q_dim..], &want, 2e-5, &what);
    }
    ctx.finish();
}

#[test]
fn sparse_attention_of_branches_matches_cpu() {
    let Some(mut ctx) = Ctx::new() else { return };
    let mut rng = Rng(707);
    let (n_index, index_dim) = (2, 12);
    let heads = Heads {
        n_head: 4,
        n_head_kv: 2,
        head_dim: 32,
    };
    let (q_dim, kv_dim) = (4 * 32, 2 * 32);
    // (positions per block, blocks to read, shared positions)
    for (members, budget, base) in [(4, 3, 22), (4, 9, 24), (3, 1, 100), (4, 100, 41)] {
        // Branches 1 to 3 take turns, in steps that the first one has two tokens of; then 4
        // continues 1. The last step is the one that is evaluated.
        let mut steps: Vec<Vec<(u32, u32)>> = vec![vec![(1, 0), (2, 0), (1, 0), (3, 0)]; 5];
        steps.push(vec![(2, 0), (4, 1), (3, 0), (4, 1), (4, 1), (4, 1), (2, 0)]);
        let new = steps.last().unwrap().clone();
        let owners: Vec<(u32, u32)> = steps.concat();
        let n_pos = base + owners.len();
        let (n_tok, n_past) = (new.len(), n_pos - new.len());
        let (t_off, slot_start, slot_block) = (2, 5, 3);

        // The sequence that ends at each position after the shared ones.
        let sequence = |at: usize| -> Vec<usize> {
            let (own, parent) = owners[at - base];
            let seen = |p: &usize| owners[*p - base].0 == own || parent != 0 && owners[*p - base].0 == parent;
            (0..base).chain((base..=at).filter(seen)).collect()
        };
        let n_shared = base / members;
        let mut blocks: Vec<(u32, Vec<usize>)> = (0..n_shared).map(|b| (0, (b * members..(b + 1) * members).collect())).collect();
        for at in base..n_pos {
            let s = sequence(at);
            if s.len() % members == 0 {
                blocks.push((owners[at - base].0, s[s.len() - members..].to_vec()));
            }
        }
        let n_blocks = blocks.len();

        // The table: the branch of every position, the parents, and the rows of the blocks.
        let parents_at = slot_start + n_pos;
        let rows_at = parents_at + t_off + n_tok;
        let mut table = vec![99u32; rows_at];
        for (p, &(own, _)) in owners.iter().enumerate() {
            table[slot_start + base + p] = own;
        }
        for (t, &(_, parent)) in new.iter().enumerate() {
            table[parents_at + t_off + t] = parent;
        }
        for (branch, positions) in &blocks {
            table.push(*branch);
            table.extend(positions.iter().map(|&p| p as u32));
        }
        let table: Vec<f32> = table.into_iter().map(f32::from_bits).collect();

        let index_q = rng.vec((t_off + n_tok) * n_index * index_dim);
        let index_k = rng.vec((slot_block + n_blocks) * index_dim);
        let q = rng.vec((t_off + n_tok) * q_dim);
        let (k, v) = (rng.vec((slot_start + n_pos) * kv_dim), rng.vec((slot_start + n_pos) * kv_dim));
        let [iq, ik, qb, kb, vb, tb] = [&index_q, &index_k, &q, &k, &v, &table].map(|d| ctx.upload(d));
        let (stride, s_stride) = (n_blocks + 2, n_pos + 1);
        let scores = ctx.device((t_off + n_tok) * 4 * s_stride);
        let (block_scores, cuts) = (ctx.device((t_off + n_tok) * stride), ctx.device((t_off + n_tok) * 2));
        let out = ctx.device((t_off + n_tok) * q_dim);
        let means = ctx.device((n_blocks - n_shared) * kv_dim);
        let listed = || BranchBlocks {
            table: &tb,
            rows_at,
            own_at: slot_start + n_past,
            parents_at,
            n_shared,
            n_blocks,
        };
        let choice = BlockChoice {
            scores: &block_scores,
            cuts: &cuts,
            stride,
            members,
            budget,
            branches: Some(listed()),
        };
        ctx.runner
            .run(|rec| {
                let kernels = &ctx.kernels;
                // Any rows will do for keys.
                kernels.pool_listed(rec, &kb, slot_start, members, &listed(), n_shared, &means, kv_dim, n_blocks - n_shared);
                let window = Window {
                    t_off,
                    kv_off: slot_block,
                };
                kernels.choose_blocks(rec, &iq, &ik, &choice, n_index, index_dim, n_past, n_tok, window);
                let window = Window {
                    t_off,
                    kv_off: slot_start,
                };
                let branches = Some((&tb, base, parents_at));
                kernels.attention_from(rec, &qb, &kb, &vb, &scores, s_stride, &out, heads, n_past, n_tok, window, branches, Some(&choice));
            })
            .unwrap();

        let (k, v) = (&k[slot_start * kv_dim..], &v[slot_start * kv_dim..]);
        let what = format!("{budget} blocks of {members} after {base} shared positions");
        let mean = |at: usize| {
            let row = &blocks[n_shared + at / kv_dim].1;
            row.iter().map(|&p| k[p * kv_dim + at % kv_dim]).sum::<f32>() / members as f32
        };
        let want: Vec<f32> = (0..(n_blocks - n_shared) * kv_dim).map(mean).collect();
        assert_close(&ctx.download(&means, want.len()), &want, 1e-5, &format!("pool, {what}"));

        let visible: Vec<Vec<u32>> = (0..n_tok)
            .map(|t| {
                let seen = sequence(n_past + t);
                let score = |b: usize| -> f32 {
                    let key = &index_k[(slot_block + b) * index_dim..][..index_dim];
                    let queries = index_q[(t_off + t) * n_index * index_dim..].chunks_exact(index_dim).take(n_index);
                    queries.map(|q| ops::dot(q, key).max(0.0)).sum()
                };
                // Those that end in the token's own sequence.
                let mut order: Vec<usize> = (0..n_blocks).filter(|&b| blocks[b].1.iter().all(|p| seen.contains(p))).collect();
                assert_eq!(order.len(), seen.len() / members);
                order.sort_by(|&a, &b| score(b).total_cmp(&score(a)).then(a.cmp(&b)));
                order.truncate(budget);
                let chosen = order.iter().flat_map(|&b| blocks[b].1.iter().copied());
                let mut all: Vec<u32> = chosen.chain(seen[seen.len() / members * members..].iter().copied()).map(|p| p as u32).collect();
                all.sort();
                all
            })
            .collect();
        let want = ops::attention_over(&q[t_off * q_dim..], k, v, n_past, 4, 2, 32, Some(&visible));
        let got = ctx.download(&out, (t_off + n_tok) * q_dim);
        assert_close(&got[t_off * q_dim..], &want, 2e-5, &format!("sparse attention of branches, {what}"));
    }
    ctx.finish();
}
