use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::Parser;
use magma::Model;
use magma::backend::{Backend, MultiBackend};
use magma::backend::cpu::CpuBackend;
use magma::backend::gpu::{Device, GpuBackend, GpuOptions};
use magma::rpc::{PipelineBackend, RpcOptions};
use magma::template::ChatTemplate;
use magma_server::engine::Engine;
use magma_server::{AppState, router};

/// OpenAI-compatible server for a GGUF model.
#[derive(Parser)]
#[command(name = "magma-server", version)]
struct Args {
    /// Path to a .gguf file (the first shard of a split set).
    #[arg(short, long)]
    model: PathBuf,
    /// Address to listen on. The default only accepts local connections; there is no
    /// authentication, so think before exposing it.
    #[arg(long, default_value = "127.0.0.1")]
    host: std::net::IpAddr,
    #[arg(short, long, default_value_t = 8080)]
    port: u16,
    /// Context size in tokens, of each slot.
    #[arg(short, long, default_value_t = 4096)]
    ctx: usize,
    /// Requests generated at the same time, each in a slot with a cache of its own (not with
    /// the CPU backend). A step for several costs little more than one for a single request, so the
    /// throughput grows with the slots that are busy, best in multiples of four (eight on Metal); each slot
    /// takes the video memory of a cache of `--ctx` positions.
    #[arg(short = 's', long, default_value_t = 1)]
    slots: usize,
    #[arg(long, value_enum, default_value_t)]
    backend: BackendKind,
    /// Workers on other machines (`magma rpc-server`) that take the first layers of the
    /// model, as HOST[:PORT],... in the order of the layers.
    #[arg(long, value_delimiter = ',', value_name = "HOST[:PORT]")]
    rpc: Vec<String>,
    /// How many layers each worker takes; the rest stay here [default: by video memory].
    #[arg(long, value_delimiter = ',', value_name = "LAYERS", requires = "rpc")]
    rpc_split: Option<Vec<usize>>,
    /// Model name reported by the API (defaults to the file name without extension).
    #[arg(long)]
    alias: Option<String>,
    /// Configuration file [default: $MAGMA_CONFIG, else ./config.toml if it exists].
    #[arg(long)]
    config: Option<PathBuf>,
    /// Print every rendered chat prompt to stderr (for debugging chat templates).
    #[arg(long)]
    log_prompts: bool,
}

#[derive(Clone, Copy, Default, clap::ValueEnum)]
enum BackendKind {
    /// On Apple silicon.
    #[cfg(target_os = "macos")]
    #[default]
    Metal,
    #[cfg_attr(not(target_os = "macos"), default)]
    Vulkan,
    /// Reference implementation; slow.
    Cpu,
}

/// The engine on a `G`, or on remote workers and a `G`.
fn gpu_engine<G: Device>(args: &Args, model: &Arc<Model>) -> Result<std::io::Result<Engine>> {
    let options = GpuOptions::from_env();
    if !args.rpc.is_empty() {
        let rpc = RpcOptions {
            workers: args.rpc.clone(),
            split: args.rpc_split.clone(),
        };
        let progress = |text: &str| eprintln!("[rpc] {text}");
        let backend = PipelineBackend::connect::<G>(model.clone(), args.ctx, args.slots, &rpc, &options, &progress)?;
        return Ok(engine(args, model, backend));
    }
    let backend = GpuBackend::<G>::with_slots(model.clone(), args.ctx, args.slots, &options)?;
    eprintln!(
        "{}: {:.2} GiB of video memory in use",
        backend.gpu().name(),
        backend.device_bytes() as f64 / (1u64 << 30) as f64
    );
    Ok(engine(args, model, backend))
}

fn engine(args: &Args, model: &Model, backend: impl Backend + MultiBackend + 'static) -> std::io::Result<Engine> {
    if args.slots == 1 {
        Engine::new(model.tokenizer.clone(), Box::new(backend))
    } else {
        Engine::with_slots(model.tokenizer.clone(), Box::new(backend))
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    let config = magma::config::Config::load(args.config.as_deref())?;

    let model = Arc::new(Model::open(&args.model).with_context(|| format!("loading {}", args.model.display()))?);
    anyhow::ensure!(args.slots >= 1, "--slots must be at least 1");
    let engine = match args.backend {
        BackendKind::Cpu => {
            anyhow::ensure!(args.rpc.is_empty(), "--rpc needs a GPU backend");
            anyhow::ensure!(args.slots == 1, "the CPU backend serves one slot only");
            let backend: Box<dyn Backend> = Box::new(CpuBackend::new(model.clone(), args.ctx)?);
            Engine::new(model.tokenizer.clone(), backend)
        }
        #[cfg(target_os = "macos")]
        BackendKind::Metal => gpu_engine::<magma::backend::metal::Gpu>(&args, &model)?,
        BackendKind::Vulkan => gpu_engine::<magma::backend::vk::Gpu>(&args, &model)?,
    }
    .context("starting the worker threads")?;
    let n_ctx = engine.n_ctx();
    let template = ChatTemplate::from_tokenizer(&model.tokenizer)?;
    if template.is_none() {
        eprintln!("warning: the model has no chat template; /v1/chat/completions is unavailable");
    }
    let model_id = args.alias.unwrap_or_else(|| {
        args.model
            .file_stem()
            .map_or_else(|| model.config.name.clone(), |s| s.to_string_lossy().into_owned())
    });
    let mut state = AppState::new(engine, model.tokenizer.clone(), template, model_id.clone());
    state.log_prompts = args.log_prompts;
    state.draft = config.draft();
    if state.draft > 0 {
        eprintln!("speculative decoding is on (up to {} tokens ahead)", state.draft);
    }
    state.parallel = config.parallel.enabled;
    state.parallel_params = config.parallel.params();
    if state.parallel && state.engine.max_branches() < 2 {
        eprintln!("warning: planned parallel decoding is on, but the backend cannot write parts side by side with this model; answers are written as usual");
    } else if state.parallel {
        eprintln!("planned parallel decoding is on (up to {} parts side by side)", state.parallel_params.max_chunks);
    }
    state.max_tokens = config.generation.max_tokens;
    state.reasoning_effort = config.generation.reasoning_effort.clone();
    if let Some(limit) = state.max_tokens {
        eprintln!("replies are limited to {limit} tokens unless a request says otherwise");
    }
    if let Some(effort) = &state.reasoning_effort {
        eprintln!("reasoning effort is `{effort}` unless a request says otherwise");
    }
    let state = Arc::new(state);

    let addr = SocketAddr::new(args.host, args.port);
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .context("starting the async runtime")?;
    runtime.block_on(async move {
        let listener = tokio::net::TcpListener::bind(addr)
            .await
            .with_context(|| format!("listening on {addr}"))?;
        let slots = match args.slots {
            1 => String::new(),
            n => format!(", {n} slots"),
        };
        eprintln!("serving `{model_id}` (context {n_ctx}{slots}) at http://{addr}/v1");
        let stopping = state.clone();
        axum::serve(listener, router(state))
            .with_graceful_shutdown(async move {
                let _ = tokio::signal::ctrl_c().await;
                eprintln!("shutting down (press Ctrl-C again to quit at once)");
                // Replies in progress end here instead of running to their token limit.
                stopping.engine.stop();
                tokio::spawn(async {
                    let _ = tokio::signal::ctrl_c().await;
                    std::process::exit(130);
                });
            })
            .await
            .context("serving")
    })
}
