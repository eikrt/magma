//! Each GPU kernel against its CPU reference on synthetic data.
//!
//! These tests need a Vulkan device. They run with the validation layer when it is installed
//! and fail on any validation message. Without a usable device they are skipped with a note.

use std::sync::Arc;

use half::f16;
use magma::backend::cpu::ops;
use magma::backend::vk::{
    Buffer, DeltaHeads, Gpu, GpuOptions, Heads, Kernels, Placement, Rows, Runner, Uploader, Weight, Window, rope_table,
};
use magma::gguf::GgmlType;

struct Ctx {
    gpu: Arc<Gpu>,
    kernels: Kernels,
    runner: Runner,
    uploader: Uploader,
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
                eprintln!("SKIPPED: no usable Vulkan device ({e})");
                return None;
            }
        };
        Some(Self {
            kernels: Kernels::new(&gpu).unwrap(),
            runner: Runner::new(&gpu).unwrap(),
            uploader: Uploader::new(&gpu).unwrap(),
            gpu,
        })
    }

    fn upload(&mut self, data: &[f32]) -> Buffer {
        self.uploader.buffer_f32(&self.gpu, &mut self.runner, data).unwrap()
    }

    fn device(&self, elems: usize) -> Buffer {
        Buffer::new(&self.gpu, elems as u64 * 4, Placement::Device).unwrap()
    }

    fn download(&mut self, b: &Buffer, n: usize) -> Vec<f32> {
        self.uploader.download_f32(&mut self.runner, b, n).unwrap()
    }

    fn finish(self) {
        assert_eq!(self.gpu.validation_issues(), 0, "Vulkan validation reported problems");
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
        GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q8_0 => {
            let block = ty.byte_size(32).unwrap() as usize;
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
    ];
    // Token counts on both sides of the switch to the batch-shaped kernels, including ones
    // that do not fill the last group of tokens.
    for ((ty, n_in, n_out), n_tok) in cases.into_iter().flat_map(|c| [1, 3, 4, 6].map(|n| (c, n))) {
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
            ctx.kernels.attention_from(rec, &qb, &kb, &vb, &scores, s_stride, &out, heads, n_past, n_tok, Window::default(), masked)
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
        .run(|rec| ctx.kernels.attention_from(rec, &qb, &kb, &vb, &scores, s_stride, &out, heads, n_past, n_tok, window, None))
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
    let cases = [(4, 2, 32, 0, 1), (4, 2, 32, 0, 6), (6, 2, 128, 70, 3), (2, 2, 16, 200, 1), (3, 1, 64, 63, 2), (2, 1, 48, 1000, 4)];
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
    for (channels, kernel, silu) in [(5, 4, false), (200, 4, true), (64, 2, true), (7, 1, false)] {
        let past = kernel - 1;
        let weight = rng.vec(kernel * channels);
        let wb = ctx.upload(&weight);
        // The history sits at an offset in a larger buffer and starts out as zeros.
        let h_off = 8;
        let hb = ctx.upload(&vec![0.0; h_off + past * channels + 4]);
        let mut history = vec![0.0; past * channels];
        // Calls shorter than, as long as and longer than the history.
        for n_tok in [1, 2, 1, past.max(1), 6, 1] {
            let x_stride = channels + 3;
            let x = rng.vec(n_tok * x_stride);
            let rows: Vec<f32> = x.chunks(x_stride).flat_map(|r| r[..channels].to_vec()).collect();
            let (xb, yb) = (ctx.upload(&x), ctx.device(n_tok * channels));
            ctx.runner
                .run(|rec| {
                    let (src, dst) = (Rows::new(&xb, 0, x_stride), Rows::new(&yb, 0, channels));
                    ctx.kernels.causal_conv(rec, &hb, h_off, src, &wb, dst, channels, kernel, n_tok, silu)
                })
                .unwrap();
            let mut want = ops::causal_conv(&mut history, &rows, &weight, channels, kernel, 1);
            if silu {
                want.iter_mut().for_each(|v| *v = ops::silu(*v));
            }
            let what = format!("causal_conv channels={channels} kernel={kernel} tokens={n_tok}");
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
fn zero_clears_only_its_range() {
    let Some(mut ctx) = Ctx::new() else { return };
    let b = ctx.upload(&[7.0; 16]);
    ctx.runner.run(|rec| rec.zero(&b, 16, 32)).unwrap();
    let got = ctx.download(&b, 16);
    assert!(got[..4].iter().chain(&got[12..]).all(|&v| v == 7.0) && got[4..12].iter().all(|&v| v == 0.0), "{got:?}");
    ctx.finish();
}
