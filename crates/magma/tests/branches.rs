//! Long branches side by side against the same sequences on their own.
//!
//! Needs a GPU and a model that fits its memory, named by `$MAGMA_TEST_MODEL`; without them it
//! is skipped with a note. With sparse attention it only says much about a model whose budget
//! is smaller than these sequences.

use std::sync::Arc;

use magma::Model;
use magma::backend::gpu::{GpuBackend, GpuOptions};
#[cfg(target_os = "macos")]
use magma::backend::metal::Gpu;
#[cfg(not(target_os = "macos"))]
use magma::backend::vk::Gpu;
use magma::backend::{Backend, BranchToken};

const N_BRANCHES: usize = 5;
const N_STEPS: usize = 40;
const N_CHILD: usize = 12;

fn worst(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, |m, d| if d.is_nan() { f32::INFINITY } else { m.max(d) })
}

#[test]
fn long_branches_give_the_logits_of_their_sequences() {
    let Some(path) = std::env::var_os("MAGMA_TEST_MODEL") else {
        eprintln!("SKIPPED: MAGMA_TEST_MODEL names no model");
        return;
    };
    let model = Arc::new(Model::open(path).unwrap());
    let n_vocab = model.config.n_vocab;
    let mut gpu = GpuBackend::<Gpu>::new(model, 512, &GpuOptions::default()).unwrap();
    let mut state = 1u64;
    let mut random = move || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 33) as usize % n_vocab.min(50_000)) as u32
    };
    // The branches part at the beginning, in the middle and at the end of a block of four.
    for base in [64, 37, 39] {
        let shared: Vec<u32> = (0..base).map(|_| random()).collect();
        let branches: Vec<Vec<u32>> = (0..N_BRANCHES).map(|_| (0..N_STEPS).map(|_| random()).collect()).collect();
        // Two children of every branch but the last, which ends in the middle of a block.
        let children: Vec<Vec<u32>> = (0..2 * (N_BRANCHES - 1)).map(|_| (0..N_CHILD).map(|_| random()).collect()).collect();
        let length = |b: usize| N_STEPS - b;

        Backend::truncate(&mut gpu, 0);
        for chunk in shared.chunks(Backend::max_batch(&gpu)) {
            gpu.eval(chunk).unwrap();
        }
        Backend::checkpoint(&mut gpu);
        let mut seen: Vec<Vec<Vec<f32>>> = vec![Vec::new(); N_BRANCHES + children.len()];
        // First several tokens of each in one call, then one at a time.
        let first = 3;
        let at = |b: usize, parent: usize, step: usize, from: usize, token: u32| BranchToken {
            token,
            branch: b as u32 + 1,
            parent: parent as u32,
            position: from + step,
        };
        let tokens: Vec<BranchToken> = (0..N_BRANCHES).flat_map(|b| (0..first).map(move |s| (b, s))).map(|(b, s)| at(b, 0, s, base, branches[b][s])).collect();
        let rows = gpu.eval_branches(base, &tokens, tokens.len()).unwrap();
        for (i, row) in rows.into_iter().enumerate() {
            seen[i / first].push(row);
        }
        for s in first..N_STEPS {
            let step: Vec<(usize, BranchToken)> = (0..N_BRANCHES).filter(|&b| s < length(b)).map(|b| (b, at(b, 0, s, base, branches[b][s]))).collect();
            let tokens: Vec<BranchToken> = step.iter().map(|&(_, t)| t).collect();
            for ((b, _), row) in step.iter().zip(gpu.eval_branches(base, &tokens, tokens.len()).unwrap()) {
                seen[*b].push(row);
            }
        }
        for s in 0..N_CHILD {
            let tokens: Vec<BranchToken> =
                (0..children.len()).map(|c| at(N_BRANCHES + c, c / 2 + 1, s, base + length(c / 2), children[c][s])).collect();
            for (c, row) in gpu.eval_branches(base, &tokens, tokens.len()).unwrap().into_iter().enumerate() {
                seen[N_BRANCHES + c].push(row);
            }
        }

        for (i, rows) in seen.iter().enumerate() {
            let (parent, own) = match i.checked_sub(N_BRANCHES) {
                None => (&[][..], &branches[i][..length(i)]),
                Some(c) => (&branches[c / 2][..length(c / 2)], &children[c][..]),
            };
            Backend::truncate(&mut gpu, base);
            assert_eq!(Backend::n_past(&gpu), base);
            parent.iter().for_each(|&t| drop(gpu.eval(&[t]).unwrap()));
            assert_eq!(rows.len(), own.len());
            for (s, (&t, row)) in own.iter().zip(rows).enumerate() {
                let diff = worst(&gpu.eval(&[t]).unwrap(), row);
                assert!(diff < 0.02, "base {base}, branch {i}, step {s}: off by {diff}");
            }
        }
    }
}
