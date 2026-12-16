use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use magma::backend::{Backend, FrontStage, MultiBackend};
use magma::backend::cpu::CpuBackend;
use magma::backend::gpu::{Device, GpuBackend, GpuOptions, Stage};
use magma::gguf::Gguf;
use magma::rpc::{self, PipelineBackend, RpcOptions};
use magma::sampler::SamplerParams;
use magma::session::{GenerateParams, Session};
use magma::Model;
use std::io::Write;
use std::sync::Arc;

#[derive(Clone, Copy, Default, clap::ValueEnum)]
enum BackendKind {
    /// Reference implementation; slow.
    Cpu,
    /// Metal compute, on Apple silicon.
    #[cfg(target_os = "macos")]
    #[default]
    Metal,
    /// Vulkan compute.
    #[cfg_attr(not(target_os = "macos"), default)]
    Vulkan,
}

/// `with_gpu!(kind, G => a, cpu => b)`: `a` with `G` as the device type of a GPU backend, or
/// `b` for the CPU.
macro_rules! with_gpu {
    ($kind:expr, $gpu:ident => $with:expr, cpu => $without:expr) => {
        match $kind {
            BackendKind::Cpu => $without,
            #[cfg(target_os = "macos")]
            BackendKind::Metal => {
                type $gpu = magma::backend::metal::Gpu;
                $with
            }
            BackendKind::Vulkan => {
                type $gpu = magma::backend::vk::Gpu;
                $with
            }
        }
    };
}

#[derive(Parser)]
#[command(name = "magma", version, about = "A GGUF runtime on Vulkan and Metal")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Print a model's metadata and tensor table.
    Inspect {
        /// Path to a .gguf file (the first shard of a split set).
        model: PathBuf,
        /// List every tensor instead of a per-type summary.
        #[arg(long)]
        tensors: bool,
    },
    /// Show how a text is split into tokens.
    Tokenize {
        model: PathBuf,
        text: String,
        /// Treat special tokens written in the text (e.g. `<|user|>`) as plain text.
        #[arg(long)]
        no_special: bool,
        /// Print only the token ids, space separated.
        #[arg(long)]
        ids: bool,
    },
    /// Generate a continuation of a prompt.
    Run(RunArgs),
    /// Compare a GPU backend's logits with the CPU reference, position by position.
    Verify {
        #[arg(short, long)]
        model: PathBuf,
        #[arg(short, long, default_value = "The quick brown fox jumps over the lazy dog. In 1969, humans first")]
        prompt: String,
        /// Tokens to generate greedily (with the CPU reference) after the prompt.
        #[arg(short = 'n', long, default_value_t = 8)]
        steps: usize,
        /// Largest allowed difference between any two logits.
        #[arg(long, default_value_t = 0.02)]
        tolerance: f32,
        /// The backend to check.
        #[arg(long, value_enum, default_value_t)]
        backend: BackendKind,
        #[command(flatten)]
        rpc: RpcArgs,
    },
    /// Measure prompt and generation speed.
    Bench {
        #[arg(short, long)]
        model: PathBuf,
        /// Prompt length in tokens.
        #[arg(long, default_value_t = 256)]
        prompt_tokens: usize,
        /// Tokens to generate.
        #[arg(short = 'n', long, default_value_t = 64)]
        gen_tokens: usize,
        #[arg(short, long, default_value_t = 4096)]
        ctx: usize,
        #[arg(long, value_enum, default_value_t)]
        backend: BackendKind,
        /// Print GPU time per kernel for the generation phase (not with the CPU backend).
        #[arg(long)]
        profile: bool,
        /// Tokens evaluated per step of the generation phase, with logits for each of
        /// them: what a step of speculative decoding costs.
        #[arg(long, default_value_t = 1)]
        batch: usize,
        /// Measure instead what a step of planned parallel decoding costs for every number
        /// of parts: `-n` steps of each width after the prompt.
        #[arg(long)]
        branches: bool,
        #[command(flatten)]
        rpc: RpcArgs,
    },
    /// Lend this machine's GPU to magma on another machine (its `--rpc` option). There is no
    /// authentication or encryption: use it only in a network you trust.
    RpcServer {
        /// Address to listen on. The default only accepts local connections.
        #[arg(long, default_value = "127.0.0.1")]
        host: std::net::IpAddr,
        #[arg(short, long, default_value_t = rpc::DEFAULT_PORT)]
        port: u16,
        /// Where to keep the weights received [default: magma/rpc in $XDG_CACHE_HOME, else
        /// in ~/.cache].
        #[arg(long)]
        cache: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t)]
        backend: BackendKind,
    },
    /// Print the most likely next tokens after a prompt, with their probabilities.
    Top {
        #[arg(short, long)]
        model: PathBuf,
        #[arg(short, long)]
        prompt: String,
        #[arg(short, default_value_t = 10)]
        k: usize,
        #[arg(short, long, default_value_t = 4096)]
        ctx: usize,
        #[arg(long, value_enum, default_value_t)]
        backend: BackendKind,
    },
}

/// Workers on other machines.
#[derive(clap::Args)]
struct RpcArgs {
    /// Workers (`magma rpc-server`) that take the first layers of the model, as
    /// HOST[:PORT],... in the order of the layers.
    #[arg(long, value_delimiter = ',', value_name = "HOST[:PORT]")]
    rpc: Vec<String>,
    /// How many layers each worker takes; the rest stay here [default: by video memory].
    #[arg(long, value_delimiter = ',', value_name = "LAYERS", requires = "rpc")]
    rpc_split: Option<Vec<usize>>,
}

impl RpcArgs {
    /// `None` without workers.
    fn connect(&self, kind: BackendKind, model: &Arc<Model>, n_ctx: usize, n_slots: usize) -> Result<Option<PipelineBackend>> {
        if self.rpc.is_empty() {
            return Ok(None);
        }
        let options = RpcOptions {
            workers: self.rpc.clone(),
            split: self.rpc_split.clone(),
        };
        let gpu = GpuOptions::from_env();
        let progress = |text: &str| eprintln!("[rpc] {text}");
        Ok(Some(with_gpu!(
            kind,
            G => PipelineBackend::connect::<G>(model.clone(), n_ctx, n_slots, &options, &gpu, &progress)?,
            cpu => anyhow::bail!("--rpc needs a GPU backend")
        )))
    }
}

#[derive(clap::Args)]
struct RunArgs {
    #[arg(short, long)]
    model: PathBuf,
    #[arg(short, long)]
    prompt: String,
    /// Maximum number of tokens to generate [default: what the configuration file says,
    /// else 128].
    #[arg(short = 'n', long)]
    max_tokens: Option<usize>,
    /// Context size in tokens.
    #[arg(short, long, default_value_t = 4096)]
    ctx: usize,
    #[arg(long, value_enum, default_value_t)]
    backend: BackendKind,
    /// Sampling temperature; 0 is greedy.
    #[arg(long, default_value_t = 0.8)]
    temp: f32,
    #[arg(long, default_value_t = 40)]
    top_k: usize,
    #[arg(long, default_value_t = 0.95)]
    top_p: f32,
    #[arg(long, default_value_t = 0.05)]
    min_p: f32,
    #[arg(long, default_value_t = 1.0)]
    repeat_penalty: f32,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Speculative decoding: guess up to this many tokens ahead from earlier text and
    /// check them in one step (at most 7 are used; 0 turns it off). The output is the same.
    /// Defaults to what the configuration file says.
    #[arg(long)]
    draft: Option<usize>,
    /// Planned parallel decoding: outline the answer first, then write up to this many
    /// parts of it side by side (at most 16 are used; 0 turns it off). Changes the output;
    /// meant for prompts that end where an answer begins. Defaults to what the
    /// configuration file says.
    #[arg(long)]
    parallel: Option<usize>,
    /// Configuration file [default: $MAGMA_CONFIG, else ./config.toml if it exists].
    #[arg(long)]
    config: Option<PathBuf>,
    /// Stop when this string is generated (repeatable).
    #[arg(long)]
    stop: Vec<String>,
    /// Treat special tokens written in the prompt as plain text.
    #[arg(long)]
    no_special: bool,
    #[command(flatten)]
    rpc: RpcArgs,
}

fn make_backend(kind: BackendKind, model: &Arc<Model>, n_ctx: usize) -> Result<Box<dyn Backend>> {
    Ok(with_gpu!(
        kind,
        G => {
            let start = std::time::Instant::now();
            let backend = GpuBackend::<G>::new(model.clone(), n_ctx, &GpuOptions::from_env())?;
            eprintln!(
                "[{}] {}: {:.2} GiB of video memory in use, loaded in {:.2?}",
                G::NAME,
                backend.gpu().name(),
                backend.device_bytes() as f64 / (1u64 << 30) as f64,
                start.elapsed()
            );
            Box::new(backend)
        },
        cpu => Box::new(CpuBackend::new(model.clone(), n_ctx)?)
    ))
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Inspect { model, tensors } => inspect(&model, tensors),
        Command::Tokenize {
            model,
            text,
            no_special,
            ids,
        } => tokenize(&model, &text, !no_special, ids),
        Command::Run(args) => run(args),
        Command::Verify {
            model,
            prompt,
            steps,
            tolerance,
            backend,
            rpc,
        } => with_gpu!(
            backend,
            G => verify::<G>(&model, &prompt, steps, tolerance, backend, &rpc),
            cpu => anyhow::bail!("the CPU backend is the reference; name a GPU backend to compare with it")
        ),
        Command::Bench {
            model,
            prompt_tokens,
            gen_tokens,
            ctx,
            backend,
            profile,
            batch,
            branches,
            rpc,
        } => {
            if branches {
                bench_branches(&model, prompt_tokens, gen_tokens, ctx, backend, &rpc)
            } else {
                bench(&model, prompt_tokens, gen_tokens, ctx, backend, profile, batch, &rpc)
            }
        }
        Command::RpcServer { host, port, cache, backend } => with_gpu!(
            backend,
            G => rpc_server::<G>(host, port, cache),
            cpu => anyhow::bail!("a worker needs a GPU backend")
        ),
        Command::Top {
            model,
            prompt,
            k,
            ctx,
            backend,
        } => top(&model, &prompt, k, ctx, backend),
    }
}

/// The backend that the options ask for.
fn open_backend(kind: BackendKind, model: &Arc<Model>, n_ctx: usize, rpc: &RpcArgs) -> Result<Box<dyn Backend>> {
    match rpc.connect(kind, model, n_ctx, 1)? {
        Some(pipeline) => Ok(Box::new(pipeline)),
        None => make_backend(kind, model, n_ctx),
    }
}

fn rpc_server<G: Device>(host: std::net::IpAddr, port: u16, cache: Option<PathBuf>) -> Result<()> {
    let set = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from);
    let cache = match cache {
        Some(dir) => dir,
        None => set("XDG_CACHE_HOME")
            .or_else(|| set("HOME").map(|home| home.join(".cache")))
            .context("there is no home directory for the weights; name one with --cache")?
            .join("magma/rpc"),
    };
    let options = GpuOptions::from_env();
    let (name, bytes) = {
        let gpu = G::new(&options)?;
        (gpu.name().to_string(), gpu.device_local_bytes())
    };
    let listener = std::net::TcpListener::bind((host, port)).with_context(|| format!("listening on {host}:{port}"))?;
    eprintln!("{name}: {:.1} GiB, at {}", bytes as f64 / (1u64 << 30) as f64, listener.local_addr()?);
    eprintln!("weights are kept in {}", cache.display());
    if !host.is_loopback() {
        eprintln!("warning: anyone who can reach this address can use it; there is no authentication or encryption");
    }
    let loader = move |model, n_ctx, n_slots, layers| -> magma::Result<Box<dyn FrontStage>> {
        let stage = Stage { layers, head: false };
        Ok(Box::new(GpuBackend::<G>::with_stage(model, n_ctx, n_slots, stage, &options)?))
    };
    rpc::Worker::new(name, bytes, cache, Box::new(loader)).serve(&listener)?;
    Ok(())
}

fn inspect(path: &PathBuf, list_tensors: bool) -> Result<()> {
    let gguf = Gguf::open(path).with_context(|| format!("opening {}", path.display()))?;

    for p in gguf.paths() {
        println!("file: {}", p.display());
    }
    println!(
        "GGUF v{}, {} metadata keys, {} tensors",
        gguf.version,
        gguf.metadata().len(),
        gguf.tensors().len()
    );

    println!("\nmetadata:");
    for (key, value) in gguf.metadata() {
        println!("  {key} = {value}");
    }

    let mut by_type: BTreeMap<String, (usize, u64, u64)> = BTreeMap::new();
    let (mut total_elems, mut total_bytes) = (0u64, 0u64);
    for t in gguf.tensors() {
        let bytes = t.byte_size().unwrap_or(0);
        let e = by_type.entry(t.ty.to_string()).or_default();
        e.0 += 1;
        e.1 += t.n_elements();
        e.2 += bytes;
        total_elems += t.n_elements();
        total_bytes += bytes;
    }
    println!("\ntensors by type:");
    for (ty, (count, elems, bytes)) in &by_type {
        println!(
            "  {ty:<6} {count:>5} tensors  {:>9.1} M params  {:>9.1} MiB",
            *elems as f64 / 1e6,
            *bytes as f64 / (1 << 20) as f64
        );
    }
    println!(
        "  total  {:>5} tensors  {:>9.1} M params  {:>9.1} MiB  ({:.2} bits/weight)",
        gguf.tensors().len(),
        total_elems as f64 / 1e6,
        total_bytes as f64 / (1 << 20) as f64,
        total_bytes as f64 * 8.0 / total_elems.max(1) as f64
    );

    if list_tensors {
        println!("\ntensors:");
        for t in gguf.tensors() {
            println!("  {:<40} {:<6} {:?}", t.name, t.ty.to_string(), t.dims);
        }
    }
    Ok(())
}

fn open_model(path: &PathBuf) -> Result<Arc<Model>> {
    let model = Model::open(path).with_context(|| format!("loading {}", path.display()))?;
    Ok(Arc::new(model))
}

fn tokenize(path: &PathBuf, text: &str, parse_special: bool, ids_only: bool) -> Result<()> {
    // Only the tokenizer is needed, so skip model validation and accept any architecture.
    let gguf = Gguf::open(path).with_context(|| format!("opening {}", path.display()))?;
    let tokenizer = magma::tokenizer::Tokenizer::from_gguf(&gguf)?;
    let tokens = tokenizer.encode(text, true, parse_special);
    if ids_only {
        let ids: Vec<String> = tokens.iter().map(u32::to_string).collect();
        println!("{}", ids.join(" "));
        return Ok(());
    }
    for &t in &tokens {
        println!("{t:>7}  {:?}", String::from_utf8_lossy(tokenizer.piece(t)));
    }
    println!("{} tokens", tokens.len());
    Ok(())
}

fn run(args: RunArgs) -> Result<()> {
    let config = magma::config::Config::load(args.config.as_deref())?;
    let model = open_model(&args.model)?;
    let backend = open_backend(args.backend, &model, args.ctx, &args.rpc)?;
    let mut session = Session::new(backend);

    let prompt = model.tokenizer.encode(&args.prompt, true, !args.no_special);
    let params = GenerateParams {
        max_tokens: args.max_tokens.or(config.generation.max_tokens).unwrap_or(128),
        sampler: SamplerParams {
            temperature: args.temp,
            top_k: args.top_k,
            top_p: args.top_p,
            min_p: args.min_p,
            repeat_penalty: args.repeat_penalty,
            seed: args.seed,
            ..SamplerParams::default()
        },
        stop: args.stop,
        draft: args.draft.unwrap_or(config.draft()),
        parallel: match args.parallel {
            None => config.parallel(),
            Some(0) => None,
            Some(max_chunks) => Some(magma::plan::ParallelParams {
                max_chunks,
                ..config.parallel.params()
            }),
        },
        ..GenerateParams::default()
    };

    let mut stdout = std::io::stdout();
    print!("{}", args.prompt);
    stdout.flush().ok();
    let out = session.generate(&model.tokenizer, &prompt, &params, |text| {
        print!("{text}");
        stdout.flush().ok();
        true
    })?;
    println!();

    let rate = |n: usize, d: std::time::Duration| n as f64 / d.as_secs_f64().max(1e-9);
    eprintln!(
        "[{}] prompt: {} tokens in {:.2?} ({:.1} tok/s) | generated: {} tokens in {:.2?} ({:.1} tok/s) | stop: {:?}",
        session.backend().name(),
        out.prompt_tokens,
        out.prompt_time,
        rate(out.prompt_tokens - out.cached_tokens, out.prompt_time),
        out.tokens.len(),
        out.generate_time,
        rate(out.tokens.len(), out.generate_time),
        out.stop_reason,
    );
    if !out.outline.is_empty() {
        eprintln!(
            "planned: {} parts side by side after an outline of {} tokens, {} seam(s) mended",
            out.outline.len(),
            out.plan_tokens,
            out.seams_repaired
        );
        if let Some(words) = out.estimated_words {
            eprintln!("  fitted to an answer of about {words} words");
        }
        for (i, line) in out.outline.iter().enumerate() {
            eprintln!("  {}. {line}", i + 1);
        }
    }
    if out.drafted > 0 {
        eprintln!(
            "guessed ahead: {} of {} tokens kept ({:.0}% of the output)",
            out.draft_kept,
            out.drafted,
            out.draft_kept as f64 * 100.0 / out.tokens.len().max(1) as f64
        );
    }
    Ok(())
}

fn top(path: &PathBuf, prompt: &str, k: usize, ctx: usize, backend: BackendKind) -> Result<()> {
    let model = open_model(path)?;
    let mut session = Session::new(make_backend(backend, &model, ctx)?);
    let tokens = model.tokenizer.encode(prompt, true, true);
    let (logits, _) = session.prime(&tokens)?;

    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let log_sum = logits.iter().map(|&l| ((l - max) as f64).exp()).sum::<f64>().ln();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    for &id in order.iter().take(k) {
        let logprob = (logits[id] - max) as f64 - log_sum;
        println!(
            "{id:>7}  logit {:>9.4}  p {:.6}  {:?}",
            logits[id],
            logprob.exp(),
            String::from_utf8_lossy(model.tokenizer.piece(id as u32))
        );
    }
    Ok(())
}

fn argmax(logits: &[f32]) -> usize {
    (0..logits.len())
        .max_by(|&a, &b| logits[a].total_cmp(&logits[b]).then(b.cmp(&a)))
        .unwrap_or(0)
}

fn top_n(logits: &[f32], n: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    order.truncate(n);
    order
}

/// Evaluate `tokens` in the largest batches the backend accepts; returns the final logits.
fn eval_batched(backend: &mut dyn Backend, tokens: &[u32]) -> Result<Vec<f32>> {
    let mut logits = Vec::new();
    for chunk in tokens.chunks(backend.max_batch().max(1)) {
        logits = backend.eval(chunk)?;
    }
    Ok(logits)
}

/// Scores of experts that are closer than this count as equal: rounding alone makes a
/// difference of about this size.
const TIE: f32 = 1e-5;

fn verify<G: Device>(path: &PathBuf, prompt: &str, steps: usize, tolerance: f32, kind: BackendKind, rpc: &RpcArgs) -> Result<()> {
    let model = open_model(path)?;
    let n_ctx = 512;
    let mut cpu = CpuBackend::new(model.clone(), n_ctx)?;
    // Kept concrete, for its validation messages.
    let mut whole = None;
    let mut pipeline = rpc.connect(kind, &model, n_ctx, 1)?;
    let gpu: &mut dyn Backend = match &mut pipeline {
        Some(p) => p,
        None => {
            let w = whole.insert(GpuBackend::<G>::new(model.clone(), n_ctx, &GpuOptions::from_env())?);
            println!("device: {} ({})", w.gpu().name(), G::TITLE);
            w
        }
    };

    let tokens = model.tokenizer.encode(prompt, true, true);
    anyhow::ensure!(tokens.len() >= 2, "the prompt must be at least two tokens long");
    anyhow::ensure!(tokens.len() + steps <= n_ctx, "prompt and steps exceed {n_ctx} tokens");

    let mut issues = 0;
    let mut worst = 0f32;
    let mut failures = 0;
    let mut undecided = 0;
    // `lead`: of the closest choice between two experts up to there.
    let mut check = |what: &str, cpu: &[f32], gpu: &[f32], lead: f32| {
        let max_diff = cpu
            .iter()
            .zip(gpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, |m, d| if d.is_nan() { f32::INFINITY } else { m.max(d) });
        let same_top1 = argmax(cpu) == argmax(gpu);
        let (tc, tg) = (top_n(cpu, 10), top_n(gpu, 10));
        let overlap = tc.iter().filter(|t| tg.contains(t)).count();
        let ok = max_diff <= tolerance && same_top1;
        // Two experts as good as tied: which one is chosen is up to rounding.
        let tied = !ok && max_diff.is_finite() && lead < TIE;
        println!(
            "  {what:<28} max |diff| {max_diff:>9.5}  top-1 {}  top-10 overlap {overlap}/10  {}",
            if same_top1 { "same" } else { "DIFFERENT" },
            if ok { "ok" } else if tied { "undecided" } else { "FAIL" }
        );
        if tied {
            undecided += 1;
            return;
        }
        worst = worst.max(max_diff);
        failures += usize::from(!ok);
    };

    // 1. The first half as one batch, then the rest token by token: exercises batched
    //    evaluation, the KV cache across calls, and single-token decoding.
    let split = tokens.len() / 2;
    println!("prompt: {} tokens", tokens.len());
    let (c, g) = (eval_batched(&mut cpu, &tokens[..split])?, eval_batched(gpu, &tokens[..split])?);
    check(&format!("batch of {split}"), &c, &g, cpu.closest_choice());
    // Models with recurrent layers can only go back to a position saved like this.
    cpu.checkpoint();
    gpu.checkpoint();
    let mut last = Vec::new();
    for (i, &t) in tokens[split..].iter().enumerate() {
        let (c, g) = (cpu.eval(&[t])?, gpu.eval(&[t])?);
        check(&format!("position {}", split + i), &c, &g, cpu.closest_choice());
        last = c;
    }

    // 2. Greedy continuation chosen by the reference, fed to both.
    for i in 0..steps {
        let t = argmax(&last) as u32;
        let (c, g) = (cpu.eval(&[t])?, gpu.eval(&[t])?);
        check(
            &format!("generated {i} {:?}", String::from_utf8_lossy(model.tokenizer.piece(t))),
            &c,
            &g,
            cpu.closest_choice(),
        );
        last = c;
    }

    // 3. Rewind and re-evaluate the tail as a batch on the GPU: truncation plus a batch that
    //    attends to cached positions must reproduce the same logits.
    gpu.truncate(split);
    cpu.truncate(split);
    let keep = gpu.n_past();
    anyhow::ensure!(
        keep == cpu.n_past() && keep <= split,
        "after rewinding to {split} the GPU is at {keep} and the CPU at {}",
        cpu.n_past()
    );
    let g = eval_batched(gpu, &tokens[keep..])?;
    let c = eval_batched(&mut cpu, &tokens[keep..])?;
    check(&format!("rewind to {keep}, batch of {}", tokens.len() - keep), &c, &g, cpu.closest_choice());

    // 4. Branches: sequences continued from a shared beginning in one cache must each give
    //    the logits they give alone. Branch `b` continues with the tokens that follow,
    //    starting `b` places later, and stops `b` steps before the first one does; a child
    //    of the first branch then continues that one.
    let rest = &tokens[split..];
    let fan = 3.min(cpu.max_branches()).min(gpu.max_branches());
    cpu.truncate(split);
    gpu.truncate(split);
    if fan >= 2 && rest.len() > 2 * fan && cpu.n_past() == split && gpu.n_past() == split {
        use magma::backend::BranchToken;
        let n_steps = fan + 1;
        let at = |branch: usize, parent: usize, token: u32, step: usize| BranchToken {
            token,
            branch: branch as u32 + 1,
            parent: parent as u32,
            position: split + step,
        };
        let mut side_by_side = Vec::new();
        for s in 0..n_steps {
            let step: Vec<BranchToken> = (0..fan).filter(|b| s + b < n_steps).map(|b| at(b, 0, rest[b + s], s)).collect();
            let n_out = step.len();
            side_by_side.push((cpu.eval_branches(split, &step, n_out)?, gpu.eval_branches(split, &step, n_out)?));
        }
        // After all of the first branch, a token it was not given.
        let child = [at(fan, 1, rest[0], n_steps)];
        let (child_cpu, child_gpu) = (cpu.eval_branches(split, &child, 1)?, gpu.eval_branches(split, &child, 1)?);
        for b in 0..fan {
            cpu.truncate(split);
            anyhow::ensure!(cpu.n_past() == split, "the CPU cannot return to position {split}");
            for s in (0..n_steps).filter(|s| s + b < n_steps) {
                let alone = cpu.eval(&[rest[b + s]])?;
                let (c, g) = &side_by_side[s];
                check(&format!("branch {b} step {s} (cpu)"), &alone, &c[b], f32::INFINITY);
                check(&format!("branch {b} step {s}"), &alone, &g[b], cpu.closest_choice());
            }
            if b == 0 {
                let alone = cpu.eval(&[rest[0]])?;
                check("child of branch 0 (cpu)", &alone, &child_cpu[0], f32::INFINITY);
                check("child of branch 0", &alone, &child_gpu[0], cpu.closest_choice());
            }
        }
        gpu.truncate(split);
        cpu.truncate(split);
    } else {
        println!("  branches: not checked (not supported for this model, or the prompt is too short)");
    }

    // 5. Slots: sequences side by side in one backend, at different lengths and with
    //    different numbers of tokens per step, must each give the logits they give alone.
    if tokens.len() >= 8 {
        use magma::backend::Work;
        let n_slots = 3;
        // Large models do not fit twice.
        issues += whole.take().map_or(0, |w| w.gpu().validation_issues());
        // A worker serves one connection at a time.
        let remote = pipeline.take().is_some();
        let mut multi: Box<dyn MultiBackend> = match rpc.connect(kind, &model, n_ctx, n_slots)? {
            Some(p) if remote => Box::new(p),
            _ => Box::new(GpuBackend::<G>::with_slots(model.clone(), n_ctx, n_slots, &GpuOptions::from_env())?),
        };
        let seqs: Vec<&[u32]> = (0..n_slots).map(|s| &tokens[s..]).collect();
        // Tokens fed per step: a prompt chunk first, then one or two at a time.
        let first = [seqs[0].len() / 2, 1, 3];
        let per_step = [1, 2, 1];
        let mut fed = [0usize; 3];
        // (slot, index of the token whose logits these are, logits)
        let mut seen: Vec<(usize, usize, Vec<f32>)> = Vec::new();
        for round in 0.. {
            let mut items = Vec::new();
            for s in 0..n_slots {
                let want = if round == 0 { first[s] } else { per_step[s] };
                let n = want.min(seqs[s].len() - fed[s]);
                if n > 0 {
                    items.push((s, fed[s], n));
                }
            }
            if items.is_empty() {
                break;
            }
            let work: Vec<Work<'_>> = items
                .iter()
                .map(|&(s, from, n)| Work {
                    slot: s,
                    tokens: &seqs[s][from..from + n],
                    n_out: n.min(2),
                    branches: None,
                })
                .collect();
            let rows = multi.step(&work)?;
            for (&(s, from, n), rows) in items.iter().zip(rows) {
                let k = rows.len();
                for (j, row) in rows.into_iter().enumerate() {
                    seen.push((s, from + n - k + j, row));
                }
                fed[s] += n;
            }
            if round == 2 {
                // Going back in one slot leaves the others alone.
                multi.checkpoint(1);
                let at = multi.n_past(1);
                let more = Work {
                    slot: 1,
                    tokens: &seqs[0][..2],
                    n_out: 1,
                    branches: None,
                };
                multi.step(&[more])?;
                multi.truncate(1, at);
                anyhow::ensure!(multi.n_past(1) == at, "slot 1 did not return to position {at}");
            }
        }
        for s in 0..n_slots {
            cpu.truncate(0);
            for (i, &t) in seqs[s].iter().enumerate() {
                let alone = cpu.eval(&[t])?;
                for (_, _, row) in seen.iter().filter(|(slot, at, _)| *slot == s && *at == i) {
                    check(&format!("slot {s} position {i}"), &alone, row, cpu.closest_choice());
                }
            }
        }
        cpu.truncate(0);
    } else {
        println!("  slots: not checked (the prompt is too short)");
    }

    issues += whole.as_ref().map_or(0, |w| w.gpu().validation_issues());
    println!("worst difference: {worst:.5} (tolerance {tolerance}), validation messages: {issues}");
    if undecided > 0 {
        println!(
            "{undecided} comparison(s) undecided: before them two experts scored within {TIE} of each other, so that \
             rounding decides between them; another --prompt avoids that"
        );
    }
    anyhow::ensure!(failures == 0, "{failures} comparison(s) failed");
    anyhow::ensure!(issues == 0, "{} validation reported {issues} problem(s)", G::TITLE);
    println!("OK");
    Ok(())
}

/// Time steps of planned parallel decoding: one token of each of `width` branches after a
/// shared prompt, for every width the backend allows.
fn bench_branches(path: &PathBuf, prompt_tokens: usize, steps: usize, ctx: usize, kind: BackendKind, rpc: &RpcArgs) -> Result<()> {
    let model = open_model(path)?;
    let mut backend = open_backend(kind, &model, ctx, rpc)?;
    let max = backend.max_branches();
    anyhow::ensure!(max > 0, "this backend cannot evaluate branches for this model");
    anyhow::ensure!(prompt_tokens >= 1 && steps >= 4, "the prompt needs a token and a width at least four steps");
    anyhow::ensure!(prompt_tokens + max * steps <= ctx, "prompt and {max} branches of {steps} tokens exceed the context");

    let text = "The history of computing is a story of abstraction layered upon abstraction. ";
    let unit = model.tokenizer.encode(text, false, false);
    let filler = |i: usize| unit[i % unit.len()];
    let prompt: Vec<u32> = (0..prompt_tokens).map(filler).collect();
    backend.eval(&prompt[..1])?;
    backend.truncate(0);
    for chunk in prompt.chunks(backend.max_batch()) {
        backend.eval(chunk)?;
    }
    backend.checkpoint();

    let median = |times: &mut [f64]| {
        times.sort_by(f64::total_cmp);
        times[times.len() / 2]
    };
    // A step of ordinary decoding, for comparison.
    let mut times: Vec<f64> = Vec::new();
    for i in 0..steps {
        let start = std::time::Instant::now();
        backend.eval(&[filler(i)])?;
        times.push(start.elapsed().as_secs_f64() * 1e3);
    }
    backend.truncate(prompt_tokens);
    let single = median(&mut times);
    println!("{}: {prompt_tokens} shared tokens, {steps} steps per width; times are medians", backend.name());
    println!("ordinary decoding: {single:.2} ms per token = {:.1} tok/s", 1e3 / single);
    println!("parts   ms/step (first quarter, last quarter)   ms/token   tok/s   against ordinary");
    for width in 1..=max {
        let mut times = Vec::new();
        for step in 0..steps {
            let tokens: Vec<magma::backend::BranchToken> = (0..width)
                .map(|b| magma::backend::BranchToken {
                    token: filler(step + b),
                    branch: b as u32 + 1,
                    parent: 0,
                    position: prompt_tokens + step,
                })
                .collect();
            let start = std::time::Instant::now();
            backend.eval_branches(prompt_tokens, &tokens, width)?;
            times.push(start.elapsed().as_secs_f64() * 1e3);
        }
        backend.truncate(prompt_tokens);
        let quarter = (steps / 4).max(1);
        let (first, last) = (median(&mut times[..quarter].to_vec()), median(&mut times[steps - quarter..].to_vec()));
        let all = median(&mut times);
        println!(
            "{width:>5}   {all:>7.2} ({first:>6.2}, {last:>6.2})                    {:>8.2}   {:>5.1}   {:>4.2}x",
            all / width as f64,
            width as f64 * 1e3 / all,
            width as f64 * single / all
        );
    }
    Ok(())
}

/// A GPU backend with its profiler, whatever its device.
trait Profiled: Backend {
    /// Measure from now on.
    fn start(&mut self) -> magma::Result<()>;
    /// `(kernel, dispatches, total milliseconds)`, slowest first.
    fn kernels(&self) -> Vec<(String, u64, f64)>;
    /// Host time by phase, in milliseconds.
    fn host(&self) -> [(&'static str, f64); 4];
}

impl<G: Device> Profiled for GpuBackend<G> {
    fn start(&mut self) -> magma::Result<()> {
        self.enable_profiling()?;
        self.reset_host_profile();
        Ok(())
    }

    fn kernels(&self) -> Vec<(String, u64, f64)> {
        self.profile()
    }

    fn host(&self) -> [(&'static str, f64); 4] {
        self.host_profile()
    }
}

#[allow(clippy::too_many_arguments)]
fn bench(
    path: &PathBuf,
    prompt_tokens: usize,
    gen_tokens: usize,
    ctx: usize,
    kind: BackendKind,
    profile: bool,
    batch: usize,
    rpc: &RpcArgs,
) -> Result<()> {
    anyhow::ensure!(batch >= 1, "a step needs at least one token");
    let model = open_model(path)?;
    anyhow::ensure!(prompt_tokens >= 1, "the prompt needs at least one token");
    anyhow::ensure!(prompt_tokens + gen_tokens <= ctx, "prompt and generated tokens exceed the context");

    let mut gpu: Option<Box<dyn Profiled>> = None;
    let mut other = None;
    let mut pipeline = rpc.connect(kind, &model, ctx, 1)?;
    anyhow::ensure!(!profile || pipeline.is_none(), "--profile does not work with --rpc");
    if pipeline.is_none() {
        with_gpu!(
            kind,
            G => gpu = Some(Box::new(GpuBackend::<G>::new(model.clone(), ctx, &GpuOptions::from_env())?)),
            cpu => other = Some(make_backend(kind, &model, ctx)?)
        );
    }
    anyhow::ensure!(!profile || gpu.is_some(), "--profile needs a GPU backend");
    let backend: &mut dyn Backend = match (&mut gpu, &mut other, &mut pipeline) {
        (Some(g), ..) => &mut **g,
        (_, Some(o), _) => &mut **o,
        (.., Some(p)) => p,
        _ => unreachable!("one backend was created"),
    };

    // A deterministic prompt of ordinary text tokens.
    let text = "The history of computing is a story of abstraction layered upon abstraction. ";
    let unit = model.tokenizer.encode(text, false, false);
    let prompt: Vec<u32> = unit.iter().copied().cycle().take(prompt_tokens).collect();

    // Warm-up: first submissions include one-time driver work.
    backend.eval(&prompt[..1])?;
    backend.truncate(0);

    // Without tokens to generate, the profile is that of the prompt.
    if profile && gen_tokens == 0 {
        gpu.as_mut().expect("checked above").start()?;
    }
    let backend: &mut dyn Backend = match (&mut gpu, &mut other, &mut pipeline) {
        (Some(g), ..) => &mut **g,
        (_, Some(o), _) => &mut **o,
        (.., Some(p)) => p,
        _ => unreachable!("one backend was created"),
    };
    let start = std::time::Instant::now();
    let mut logits = Vec::new();
    for chunk in prompt.chunks(backend.max_batch()) {
        logits = backend.eval(chunk)?;
    }
    let prompt_time = start.elapsed();

    if let Some(p) = &mut pipeline {
        p.take_times();
    }
    if profile && gen_tokens > 0 {
        gpu.as_mut().expect("checked above").start()?;
    }
    let backend: &mut dyn Backend = match (&mut gpu, &mut other, &mut pipeline) {
        (Some(g), ..) => &mut **g,
        (_, Some(o), _) => &mut **o,
        (.., Some(p)) => p,
        _ => unreachable!("one backend was created"),
    };
    let start = std::time::Instant::now();
    if batch == 1 {
        for _ in 0..gen_tokens {
            let t = argmax(&logits) as u32;
            logits = backend.eval(&[t])?;
        }
    } else {
        // Steps of `batch` tokens: the most likely one and filler after it.
        let mut step = prompt[..batch].to_vec();
        for _ in 0..gen_tokens / batch {
            step[0] = argmax(&logits) as u32;
            logits = backend.eval_each(&step)?.pop().expect("one row of logits per token");
        }
    }
    let gen_time = start.elapsed();
    if batch > 1 {
        let steps = (gen_tokens / batch).max(1);
        println!("{:.2} ms per step of {batch} tokens", gen_time.as_secs_f64() * 1e3 / steps as f64);
    }

    println!(
        "{}: prompt {prompt_tokens} tokens in {prompt_time:.2?} = {:.1} tok/s | generation {gen_tokens} tokens in {gen_time:.2?} = {:.1} tok/s",
        backend.name(),
        prompt_tokens as f64 / prompt_time.as_secs_f64(),
        gen_tokens as f64 / gen_time.as_secs_f64().max(1e-9),
    );
    if let Some(p) = &mut pipeline {
        let t = p.take_times();
        let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3 / t.steps.max(1) as f64;
        println!(
            "per step of the generation: {:.2} ms = workers {:.2} + here {:.2} + network {:.2}",
            ms(t.total),
            ms(t.workers),
            ms(t.local),
            ms(t.network())
        );
    }
    if let Some(g) = gpu.as_ref().filter(|_| profile) {
        let (what, n_tokens, time) = match gen_tokens {
            0 => ("prompt", prompt_tokens, prompt_time),
            n => ("generated", n, gen_time),
        };
        let rows = g.kernels();
        let total: f64 = rows.iter().map(|r| r.2).sum();
        println!("GPU time per {what} token: {:.2} ms (wall {:.2} ms)", total / n_tokens as f64, time.as_secs_f64() * 1e3 / n_tokens as f64);
        for (name, n, ms) in rows {
            println!(
                "  {name:<22} {:>5.1}%  {:>8.3} ms/token  {:>4} dispatches/token",
                ms / total * 100.0,
                ms / n_tokens as f64,
                n / n_tokens as u64
            );
        }
        println!("Host time per {what} token:");
        for (name, ms) in g.host() {
            println!("  {name:<12} {:>8.3} ms/token", ms / n_tokens as f64);
        }
    }
    Ok(())
}
