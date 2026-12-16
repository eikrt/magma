//! A model in parts against the same model as a whole.
//!
//! These tests need a GPU and a model that fits its memory twice over, named by
//! `$MAGMA_TEST_MODEL`. Without them they are skipped with a note. They use Metal on macOS and
//! Vulkan elsewhere.

use std::sync::Arc;

use magma::Model;
use magma::backend::gpu::{GpuBackend, GpuOptions, Stage};
#[cfg(target_os = "macos")]
use magma::backend::metal::Gpu;
#[cfg(not(target_os = "macos"))]
use magma::backend::vk::Gpu;
use magma::backend::{Backend, FrontStage, MultiBackend};
use magma::rpc::{PipelineBackend, RpcOptions, Worker};

const N_CTX: usize = 256;

fn model() -> Option<Arc<Model>> {
    let Some(path) = std::env::var_os("MAGMA_TEST_MODEL") else {
        eprintln!("SKIPPED: MAGMA_TEST_MODEL names no model");
        return None;
    };
    Some(Arc::new(Model::open(path).unwrap()))
}

/// A worker on this machine that serves connections until the test ends; its address.
fn worker(cache: std::path::PathBuf) -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap().to_string();
    std::thread::spawn(move || {
        let loader = |model, n_ctx, n_slots, layers| -> magma::Result<Box<dyn FrontStage>> {
            let stage = Stage { layers, head: false };
            Ok(Box::new(GpuBackend::<Gpu>::with_stage(model, n_ctx, n_slots, stage, &GpuOptions::default())?))
        };
        Worker::new("test".into(), 1 << 30, cache, Box::new(loader)).serve(&listener)
    });
    address
}

#[test]
fn a_pipeline_gives_exactly_the_logits_of_the_whole_model() {
    let Some(model) = model() else { return };
    let cache = std::env::temp_dir().join(format!("magma-stages-{}", std::process::id()));
    let options = GpuOptions::default();
    let tokens = model.tokenizer.encode(&"The history of computing is a story of abstraction. ".repeat(12), true, true);
    assert!(tokens.len() > 110);

    let mut whole = GpuBackend::<Gpu>::new(model.clone(), N_CTX, &options).unwrap();
    let mut expected = Vec::new();
    for chunk in tokens[..100].chunks(Backend::max_batch(&whole)) {
        expected = whole.eval(chunk).unwrap();
    }
    Backend::checkpoint(&mut whole);
    let each = whole.eval_each(&tokens[100..104]).unwrap();
    Backend::truncate(&mut whole, 100);
    let again = whole.eval(&tokens[104..105]).unwrap();

    let n = model.config.n_layer;
    let addresses = vec![worker(cache.join("a")), worker(cache.join("b"))];
    for (workers, split) in [(&addresses[..1], vec![n / 2]), (&addresses[..1], vec![n]), (&addresses[..], vec![1, n / 2])] {
        let what = format!("{split:?} of {n} layers");
        let rpc = RpcOptions { workers: workers.to_vec(), split: Some(split) };
        let mut p = PipelineBackend::connect::<Gpu>(model.clone(), N_CTX, 1, &rpc, &options, &|_| {}).unwrap();
        // All at once: the steps overlap.
        assert!(p.eval(&tokens[..100]).unwrap() == expected, "{what}: prompt");
        Backend::checkpoint(&mut p);
        assert!(p.eval_each(&tokens[100..104]).unwrap() == each, "{what}: several rows");
        Backend::truncate(&mut p, 100);
        assert_eq!(MultiBackend::n_past(&p, 0), 100);
        assert!(p.eval(&tokens[104..105]).unwrap() == again, "{what}: after going back");
    }
    let _ = std::fs::remove_dir_all(&cache);
}
