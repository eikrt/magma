//! The generating end: a backend whose first layers are on other machines.

use std::cell::Cell;
use std::net::{TcpStream, ToSocketAddrs};
use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::DEFAULT_PORT;
use super::proto::{Conn, Kind};
use super::weights::{Hash, hash, stage_tensors};
use crate::backend::gpu::{Device, GpuBackend, GpuOptions, Stage};
use crate::backend::{Backend, BranchToken, LastStage, MultiBackend, Work, check_eval_args};
use crate::error::{Error, Result};
use crate::model::{Mixer, Model};
use crate::tokenizer::TokenId;

/// Steps of a prompt that are under way at once: while this machine evaluates one, the
/// workers evaluate the ones after it.
const PROMPT_STEPS: usize = 4;
/// Bytes of a tensor per message.
const PIECE: usize = 4 << 20;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
/// For a worker to write and load its weights.
const LOAD_TIMEOUT: Duration = Duration::from_secs(600);
/// For a worker to answer a step.
const STEP_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Debug, Clone, Default)]
pub struct RpcOptions {
    /// `host` or `host:port` of every worker, in the order of their layers.
    pub workers: Vec<String>,
    /// How many layers each worker gets; the rest stay here. Without it they are divided by
    /// video memory.
    pub split: Option<Vec<usize>>,
}

/// Where the time of the steps since the last [`PipelineBackend::take_times`] went.
#[derive(Debug, Clone, Copy, Default)]
pub struct RpcTimes {
    pub steps: usize,
    pub total: Duration,
    /// Evaluating the layers here, and those of all workers. With several steps under way at
    /// once these overlap, and can exceed the total.
    pub local: Duration,
    pub workers: Duration,
}

impl RpcTimes {
    /// What is left of the total: the network, and the workers' handling of messages.
    pub fn network(&self) -> Duration {
        self.total.saturating_sub(self.local + self.workers)
    }
}

/// The error with the worker it came from.
fn named(address: &str, e: Error) -> Error {
    match e {
        Error::Remote(m) => Error::Remote(format!("{address}: {m}")),
        other => other,
    }
}

/// A worker, and how to reach it and have it load its layers.
struct Remote {
    address: String,
    connect: Box<dyn FnMut() -> Result<Conn> + Send>,
    conn: Option<Conn>,
}

impl Remote {
    fn conn(&mut self) -> Result<&mut Conn> {
        self.conn.as_mut().ok_or_else(|| Error::Remote("not connected".into()))
    }

    fn named(&self, e: Error) -> Error {
        named(&self.address, e)
    }

    /// The time the worker took for a step, and the residual after its layers.
    fn hidden(&mut self, elements: usize) -> Result<(Duration, Vec<f32>)> {
        let mut r = self.conn()?.expect(Kind::Hidden)?;
        let time = Duration::from_micros(r.u64()?);
        let hidden = r.f32s()?;
        if hidden.len() != elements {
            return Err(Error::Remote(format!("{} elements came back instead of {elements}", hidden.len())));
        }
        Ok((time, hidden))
    }
}

/// A model whose first layers are on workers and whose last ones are here.
///
/// When a worker is lost, the request under way fails and all caches are empty; the next
/// request connects again and reads its prompt from the start.
pub struct PipelineBackend {
    workers: Vec<Remote>,
    /// Its `n_past` stands for all stages.
    local: Box<dyn LastStage>,
    name: &'static str,
    /// Elements per token that go from one stage to the next.
    residual_dim: usize,
    n_vocab: usize,
    /// Slots whose cache went away without their having been told.
    lost: Vec<Cell<bool>>,
    times: RpcTimes,
}

impl PipelineBackend {
    /// Connect to the workers, have them load the first layers of `model`, and load the rest
    /// on a `G` here. `progress` is told what is going on.
    pub fn connect<G: Device>(
        model: Arc<Model>,
        n_ctx: usize,
        n_slots: usize,
        options: &RpcOptions,
        gpu: &GpuOptions,
        progress: &(dyn Fn(&str) + Sync),
    ) -> Result<Self> {
        if options.workers.is_empty() {
            return Err(Error::InvalidInput("no workers were named".into()));
        }
        GpuBackend::<G>::check_model(&model)?;
        let c = &model.config;
        let n_ctx = n_ctx.clamp(1, c.n_ctx_train);
        let mut found = Vec::new();
        for address in &options.workers {
            found.push(dial(address).map_err(|e| named(address, e))?);
        }
        let counts = match &options.split {
            Some(split) => {
                if split.len() != found.len() || split.contains(&0) || split.iter().sum::<usize>() > c.n_layer {
                    return Err(Error::InvalidInput(format!(
                        "the split {split:?} does not give each of {} workers some of the {} layers",
                        found.len(),
                        c.n_layer
                    )));
                }
                split.clone()
            }
            None => {
                let mut memory: Vec<u64> = found.iter().map(|f| f.device_bytes).collect();
                memory.push(G::new(gpu)?.device_local_bytes());
                let (layers, head) = costs(&model, n_ctx, n_slots);
                divide(&layers, head, &memory)?
            }
        };

        let mut first = 0;
        let mut jobs = Vec::new();
        for (found, (address, n)) in found.into_iter().zip(options.workers.iter().zip(counts)) {
            let layers = first..first + n;
            progress(&format!(
                "{address}: {}, {:.1} GiB: layers {}..{}",
                found.name,
                found.device_bytes as f64 / (1u64 << 30) as f64,
                layers.start,
                layers.end
            ));
            first += n;
            jobs.push((address.clone(), found.conn, layers));
        }
        progress(&format!("here: layers {first}..{} and the output", c.n_layer));
        // The workers load side by side.
        let workers = std::thread::scope(|scope| {
            let threads: Vec<_> = jobs
                .into_iter()
                .map(|(address, mut conn, layers)| {
                    let model = model.clone();
                    scope.spawn(move || -> Result<Remote> {
                        let mut hashes = Vec::new();
                        for t in stage_tensors(&model, &layers) {
                            hashes.push(hash(model.gguf.tensor_data(&t)?));
                        }
                        let mut remote = Remote {
                            address: address.clone(),
                            connect: Box::new(|| Err(Error::Remote("not connected".into()))),
                            conn: None,
                        };
                        let note = |text: &str| progress(&format!("{address}: {text}"));
                        load(&mut conn, &model, n_ctx, n_slots, &layers, &hashes, &note).map_err(|e| remote.named(e))?;
                        remote.conn = Some(conn);
                        remote.connect = Box::new(move || {
                            let mut conn = dial(&address)?.conn;
                            load(&mut conn, &model, n_ctx, n_slots, &layers, &hashes, &|_| {})?;
                            Ok(conn)
                        });
                        Ok(remote)
                    })
                })
                .collect();
            threads.into_iter().map(|t| t.join().expect("loading does not panic")).collect::<Result<Vec<_>>>()
        })?;
        let stage = Stage {
            layers: first..c.n_layer,
            head: true,
        };
        let local = GpuBackend::<G>::with_stage(model.clone(), n_ctx, n_slots, stage, gpu)?;
        Ok(Self::from_parts(workers, Box::new(local), G::PIPELINE_NAME, c.residual_dim(), c.n_vocab))
    }

    fn from_parts(workers: Vec<Remote>, local: Box<dyn LastStage>, name: &'static str, residual_dim: usize, n_vocab: usize) -> Self {
        Self {
            lost: vec![Cell::new(false); local.n_slots()],
            workers,
            local,
            name,
            residual_dim,
            n_vocab,
            times: RpcTimes::default(),
        }
    }

    pub fn take_times(&mut self) -> RpcTimes {
        std::mem::take(&mut self.times)
    }

    /// Give up the connections and with them all caches. The slots in `told` learn of it
    /// from the call that this happens in; the others from the next one that evaluates.
    fn reset(&mut self, told: &[usize]) {
        for w in &mut self.workers {
            w.conn = None;
        }
        for slot in 0..self.local.n_slots() {
            if self.local.n_past(slot) > 0 && !told.contains(&slot) {
                self.lost[slot].set(true);
            }
            self.local.truncate(slot, 0);
        }
    }

    /// Fails, once, if the slot's cache went away unnoticed.
    fn check_lost(&self, slot: usize) -> Result<()> {
        if self.lost.get(slot).is_some_and(|l| l.replace(false)) {
            return Err(Error::Remote("the connection to a worker was lost and the cache with it; try again".into()));
        }
        Ok(())
    }

    /// Evaluate steps one after the other, overlapping where they can; returns the rows of
    /// logits of each item of each step.
    fn run(&mut self, steps: &[Vec<Work<'_>>]) -> Result<Vec<Vec<Vec<Vec<f32>>>>> {
        let result = self.try_run(steps);
        if result.is_err() {
            // Answers may still be on their way, and the stages may be at different
            // positions: start over rather than sort that out.
            let told: Vec<usize> = steps.iter().flatten().map(|w| w.slot).collect();
            self.reset(&told);
        }
        result
    }

    fn try_run(&mut self, steps: &[Vec<Work<'_>>]) -> Result<Vec<Vec<Vec<Vec<f32>>>>> {
        for w in &mut self.workers {
            if w.conn.is_none() {
                let conn = (w.connect)().map_err(|e| w.named(e))?;
                w.conn = Some(conn);
            }
        }
        let started = Instant::now();
        // The positions of every item's slot before its step.
        let mut positions: Vec<usize> = (0..self.local.n_slots()).map(|s| self.local.n_past(s)).collect();
        let mut n_past = Vec::with_capacity(steps.len());
        for step in steps {
            n_past.push(step.iter().map(|w| positions[w.slot]).collect::<Vec<_>>());
            step.iter().for_each(|w| positions[w.slot] += w.tokens.len());
        }
        let elements: Vec<usize> = steps.iter().map(|s| s.iter().map(|w| w.tokens.len()).sum::<usize>() * self.residual_dim).collect();

        // Token ids take next to no room: the first worker gets all steps at once.
        let first = &mut self.workers[0];
        for (step, n_past) in steps.iter().zip(&n_past) {
            first.conn()?.send_step(step, n_past, None).map_err(|e| first.named(e))?;
        }
        // In round `t`, worker `w` finishes step `t - w`. The last worker is asked first, so
        // that each is free when it gets the step that the one before it finished; and the
        // layers here come last, so that all workers are busy meanwhile.
        let n_workers = self.workers.len();
        let mut out = Vec::with_capacity(steps.len());
        for round in 0..steps.len() + n_workers - 1 {
            let mut ready = None;
            for w in (0..n_workers).rev() {
                let Some(i) = round.checked_sub(w).filter(|&i| i < steps.len()) else { continue };
                let worker = &mut self.workers[w];
                let (time, hidden) = worker.hidden(elements[i]).map_err(|e| worker.named(e))?;
                self.times.workers += time;
                match self.workers.get_mut(w + 1) {
                    Some(next) => next.conn()?.send_step(&steps[i], &n_past[i], Some(&hidden)).map_err(|e| next.named(e))?,
                    None => ready = Some((i, hidden)),
                }
            }
            if let Some((i, hidden)) = ready {
                let local = Instant::now();
                out.push(self.local.step_from(&steps[i], Some(&hidden))?);
                self.times.local += local.elapsed();
            }
        }
        self.times.steps += steps.len();
        self.times.total += started.elapsed();
        Ok(out)
    }

    /// Evaluate tokens of the first slot, as many as fit the context.
    fn evaluate(&mut self, tokens: &[TokenId], n_out: usize, branches: Option<(usize, &[BranchToken])>) -> Result<Vec<Vec<f32>>> {
        self.check_lost(0)?;
        check_eval_args(tokens, self.local.n_past(0), self.local.n_ctx(), self.n_vocab)?;
        let size = self.local.max_batch();
        let wanted_from = tokens.len().checked_sub(n_out).ok_or_else(|| {
            Error::InvalidInput(format!("logits after {n_out} of {} tokens were asked for", tokens.len()))
        })?;
        let steps: Vec<Vec<Work<'_>>> = (0..tokens.len())
            .step_by(size)
            .map(|from| {
                let to = (from + size).min(tokens.len());
                vec![Work {
                    slot: 0,
                    tokens: &tokens[from..to],
                    n_out: to.saturating_sub(wanted_from.max(from)),
                    branches: branches.map(|(base, all)| (base, &all[from..to])),
                }]
            })
            .collect();
        // Nothing is sent that could not be evaluated here.
        for step in &steps {
            self.local.check(&step[0])?;
        }
        Ok(self.run(&steps)?.into_iter().flatten().flatten().collect())
    }

    /// Send every worker a message without an answer. If one is gone, the slots learn of it
    /// when they evaluate next.
    fn tell(&mut self, message: impl Fn(&mut Conn) -> Result<()>) {
        let sent = self.workers.iter_mut().filter_map(|w| w.conn.as_mut()).try_for_each(message);
        if sent.is_err() {
            self.reset(&[]);
        }
    }

    fn cut(&mut self, slot: usize, n: usize) {
        if slot >= self.lost.len() {
            return;
        }
        // The caller looks at what remains.
        self.lost[slot].set(false);
        // A request starts with this call: a worker that went away since the last one is
        // noticed here, where nothing is lost but the cache.
        if self.workers.iter().any(|w| w.conn.as_ref().is_some_and(|c| !c.is_idle())) {
            return self.reset(&[slot]);
        }
        if n >= self.local.n_past(slot) || self.workers.iter().any(|w| w.conn.is_none()) {
            return self.local.truncate(slot, n);
        }
        if self.try_cut(slot, n).is_err() {
            self.reset(&[slot]);
        }
    }

    fn try_cut(&mut self, slot: usize, n: usize) -> Result<()> {
        // With recurrent layers a stage goes back to a position it saved, which another may
        // not have been able to save: all go to the earliest until they agree.
        let exact = !self.local.keeps_checkpoints();
        self.local.truncate(slot, n);
        let mut at = self.local.n_past(slot);
        loop {
            for w in &mut self.workers {
                w.conn()?.begin(Kind::Truncate).put_u32(slot).put_u32(at).put_u32(usize::from(!exact)).send()?;
            }
            if exact {
                return Ok(());
            }
            let mut lowest = at;
            for w in &mut self.workers {
                let mut r = w.conn()?.expect(Kind::Position)?;
                lowest = lowest.min(r.u32()?);
            }
            if lowest == at {
                return Ok(());
            }
            self.local.truncate(slot, lowest);
            at = self.local.n_past(slot);
        }
    }

    fn save(&mut self, slot: usize) {
        if self.local.keeps_checkpoints() {
            self.local.checkpoint(slot);
            self.tell(|c| c.begin(Kind::Checkpoint).put_u32(slot).send());
        }
    }

    fn forget(&mut self, slot: usize, branches: &[u32]) {
        if self.local.keeps_checkpoints() && !branches.is_empty() {
            self.local.forget_branches(slot, branches);
            let ids = bytemuck::cast_slice(branches);
            self.tell(|c| c.begin(Kind::Forget).put_u32(slot).put_u32(branches.len()).put_raw(ids).send());
        }
    }
}

impl Backend for PipelineBackend {
    fn eval(&mut self, tokens: &[TokenId]) -> Result<Vec<f32>> {
        check_eval_args(tokens, 0, usize::MAX, self.n_vocab)?;
        Ok(self.evaluate(tokens, 1, None)?.remove(0))
    }

    fn eval_each(&mut self, tokens: &[TokenId]) -> Result<Vec<Vec<f32>>> {
        let limit = self.local.max_draft() + 1;
        if tokens.len() > limit {
            return Err(Error::InvalidInput(format!(
                "logits for {} tokens were asked for at once; the limit is {limit}",
                tokens.len()
            )));
        }
        self.evaluate(tokens, tokens.len(), None)
    }

    fn eval_branches(&mut self, base: usize, tokens: &[BranchToken], n_out: usize) -> Result<Vec<Vec<f32>>> {
        let ids: Vec<TokenId> = tokens.iter().map(|t| t.token).collect();
        self.evaluate(&ids, n_out, Some((base, tokens)))
    }

    fn n_past(&self) -> usize {
        self.local.n_past(0)
    }

    fn n_ctx(&self) -> usize {
        self.local.n_ctx()
    }

    fn truncate(&mut self, n: usize) {
        self.cut(0, n);
    }

    fn checkpoint(&mut self) {
        self.save(0);
    }

    fn keeps_checkpoints(&self) -> bool {
        self.local.keeps_checkpoints()
    }

    fn max_batch(&self) -> usize {
        self.local.max_batch() * PROMPT_STEPS
    }

    fn token_group(&self) -> usize {
        self.local.token_group()
    }

    fn max_draft(&self) -> usize {
        self.local.max_draft()
    }

    fn max_branches(&self) -> usize {
        self.local.max_branches()
    }

    fn forget_branches(&mut self, branches: &[u32]) {
        self.forget(0, branches);
    }

    fn name(&self) -> &'static str {
        self.name
    }
}

impl MultiBackend for PipelineBackend {
    fn n_slots(&self) -> usize {
        self.local.n_slots()
    }

    fn n_ctx(&self) -> usize {
        self.local.n_ctx()
    }

    fn max_batch(&self) -> usize {
        self.local.max_batch()
    }

    fn max_rows(&self) -> usize {
        self.local.max_rows()
    }

    fn token_group(&self) -> usize {
        self.local.token_group()
    }

    fn max_draft(&self) -> usize {
        self.local.max_draft()
    }

    fn max_branches(&self) -> usize {
        self.local.max_branches()
    }

    fn keeps_checkpoints(&self) -> bool {
        self.local.keeps_checkpoints()
    }

    fn n_past(&self, slot: usize) -> usize {
        self.local.n_past(slot)
    }

    fn truncate(&mut self, slot: usize, n: usize) {
        self.cut(slot, n);
    }

    fn checkpoint(&mut self, slot: usize) {
        self.save(slot);
    }

    fn forget_branches(&mut self, slot: usize, branches: &[u32]) {
        self.forget(slot, branches);
    }

    fn check(&self, work: &Work<'_>) -> Result<()> {
        self.check_lost(work.slot)?;
        self.local.check(work)
    }

    fn step(&mut self, work: &[Work<'_>]) -> Result<Vec<Vec<Vec<f32>>>> {
        for (i, w) in work.iter().enumerate() {
            MultiBackend::check(self, w)?;
            if work[..i].iter().any(|other| other.slot == w.slot) {
                return Err(Error::InvalidInput(format!("slot {} has two items in one step", w.slot)));
            }
        }
        Ok(self.run(&[work.to_vec()])?.remove(0))
    }

    fn name(&self) -> &'static str {
        self.name
    }
}

/// A worker that answered.
struct Found {
    conn: Conn,
    name: String,
    device_bytes: u64,
}

fn dial(address: &str) -> Result<Found> {
    let failed = |e: &dyn std::fmt::Display| Error::Remote(e.to_string());
    let resolved = match address.to_socket_addrs() {
        Ok(found) => found.collect::<Vec<_>>(),
        // Without a port.
        Err(_) => (address, DEFAULT_PORT).to_socket_addrs().map_err(|e| failed(&e))?.collect(),
    };
    let mut result = Err(failed(&"the name has no address"));
    for at in resolved {
        match TcpStream::connect_timeout(&at, CONNECT_TIMEOUT) {
            Ok(stream) => {
                result = Ok(stream);
                break;
            }
            Err(e) => result = Err(failed(&e)),
        }
    }
    let mut conn = Conn::new(result?)?;
    let mut greet = || {
        // A worker that serves someone else does not answer.
        conn.set_timeout(Some(CONNECT_TIMEOUT))?;
        conn.begin_hello().send()?;
        let mut r = conn.expect_hello()?;
        Ok((r.u64()?, String::from_utf8_lossy(r.rest()).into_owned()))
    };
    let (device_bytes, name) = greet().map_err(|e: Error| match e {
        Error::Remote(m) => failed(&format!("{m} (a worker serves one client at a time)")),
        other => other,
    })?;
    Ok(Found {
        conn,
        name,
        device_bytes,
    })
}

/// Have a worker load `layers`, sending it the weights it lacks.
fn load(
    conn: &mut Conn,
    model: &Model,
    n_ctx: usize,
    n_slots: usize,
    layers: &Range<usize>,
    hashes: &[Hash],
    progress: &dyn Fn(&str),
) -> Result<()> {
    conn.set_timeout(Some(LOAD_TIMEOUT))?;
    let headers: Vec<_> = model.gguf.headers().collect();
    conn.begin(Kind::Load).put_u32(n_ctx).put_u32(n_slots).put_u32(layers.start).put_u32(layers.end);
    conn.put_u32(headers.len());
    for (header, len) in headers {
        conn.put_u64(len).put_bytes(header);
    }
    conn.put_raw(hashes.as_flattened()).send()?;

    let mut r = conn.expect(Kind::Missing)?;
    let n = r.u32()?;
    let missing = r.u32s(n)?;
    let tensors = stage_tensors(model, layers);
    let mut data = Vec::with_capacity(missing.len());
    for i in missing {
        let t = tensors.get(i as usize).ok_or_else(|| Error::Remote("it asked for a tensor that does not exist".into()))?;
        data.push(model.gguf.tensor_data(t)?);
    }
    let gib = data.iter().map(|d| d.len()).sum::<usize>() as f64 / (1u64 << 30) as f64;
    if !data.is_empty() {
        progress(&format!("sending {gib:.2} GiB of weights"));
    }
    let started = Instant::now();
    for piece in data.iter().flat_map(|d| d.chunks(PIECE)) {
        // A worker that gives up says why before it closes the connection.
        if let Err(e) = conn.begin(Kind::Data).put_raw(piece).send() {
            return Err(conn.expect(Kind::Ready).err().unwrap_or(e));
        }
    }
    if !data.is_empty() {
        progress(&format!("sent in {:.1?}", started.elapsed()));
    }
    conn.expect(Kind::Ready)?.end()?;
    conn.set_timeout(Some(STEP_TIMEOUT))
}

/// The video memory each layer takes with its caches, and that of the output head.
fn costs(model: &Model, n_ctx: usize, n_slots: usize) -> (Vec<u64>, u64) {
    let c = &model.config;
    let mut layers = vec![0u64; c.n_layer];
    for t in model.gguf.tensors() {
        let layer = t.name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|n| n.parse::<usize>().ok());
        if let Some(cost) = layer.and_then(|i| layers.get_mut(i)) {
            *cost += t.byte_size().unwrap_or(0);
        }
    }
    for (cost, l) in layers.iter_mut().zip(&model.tensors.layers) {
        *cost += match &l.mixer {
            Mixer::Attention(_) => (2 * n_slots * n_ctx * c.kv_dim() * 4) as u64,
            Mixer::Delta(_) => c.delta.as_ref().map_or(0, |d| (n_slots * d.state_len() * 4) as u64),
        };
    }
    (layers, model.tensors.output.weight.byte_size().unwrap_or(0))
}

/// How many layers each worker gets when every device takes a share of the model that
/// matches its share of the `memory`, whose last entry is this machine's.
fn divide(layers: &[u64], head: u64, memory: &[u64]) -> Result<Vec<usize>> {
    let n_workers = memory.len() - 1;
    if layers.len() < n_workers {
        return Err(Error::InvalidInput(format!("{} layers are too few for {n_workers} workers", layers.len())));
    }
    let total = (layers.iter().sum::<u64>() + head) as f64;
    let all = memory.iter().sum::<u64>().max(1) as f64;
    let (mut next, mut used, mut share) = (0, 0f64, 0f64);
    let mut counts = Vec::with_capacity(n_workers);
    for (i, &m) in memory[..n_workers].iter().enumerate() {
        share += m as f64 / all * total;
        // At least one for this worker and each one after it.
        let most = layers.len() - (n_workers - 1 - i);
        let first = next;
        while next < most && (next == first || used + layers[next] as f64 / 2.0 <= share) {
            used += layers[next] as f64;
            next += 1;
        }
        counts.push(next - first);
    }
    Ok(counts)
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;
    use std::sync::Mutex;

    use super::super::server::serve_stage;
    use super::*;
    use crate::backend::FrontStage;

    #[test]
    fn layers_are_divided_by_memory() {
        assert_eq!(divide(&[1; 30], 0, &[10, 10, 10]).unwrap(), [10, 10]);
        assert_eq!(divide(&[1; 30], 0, &[20, 10]).unwrap(), [20]);
        // The output head counts for this machine.
        assert_eq!(divide(&[1; 28], 4, &[10, 10]).unwrap(), [16]);
        // Everybody gets something, and unknown memory is no reason to fail.
        assert_eq!(divide(&[1; 3], 0, &[0, 0, 100]).unwrap(), [1, 1]);
        assert_eq!(divide(&[1; 3], 0, &[0, 0]).unwrap(), [1]);
        assert_eq!(divide(&[1; 3], 0, &[1000, 1, 1]).unwrap(), [2, 1]);
        assert!(divide(&[1; 2], 0, &[1, 1, 1, 1]).is_err());
    }

    const N_EMBD: usize = 2;

    /// Stages whose residual per token is `[sum of all tokens so far, stages passed]`, which
    /// goes back only to saved positions if `saving`. `full` ones cannot save any.
    #[derive(Clone)]
    struct Sums {
        slots: Vec<Vec<f32>>,
        saved: Vec<Vec<usize>>,
        saving: bool,
        full: bool,
    }

    impl Sums {
        fn new(saving: bool, full: bool) -> Self {
            Self { slots: vec![Vec::new(); 2], saved: vec![Vec::new(); 2], saving, full }
        }

        fn pass(&mut self, work: &[Work<'_>], input: Option<&[f32]>) -> Vec<f32> {
            let mut out = Vec::new();
            for w in work {
                for &t in w.tokens {
                    let row = out.len() / N_EMBD;
                    let sum = self.slots[w.slot].last().unwrap_or(&0.0) + t as f32;
                    self.slots[w.slot].push(sum);
                    let passed = input.map_or(0.0, |i| {
                        assert_eq!(i[row * N_EMBD], sum, "the stages hold different tokens");
                        i[row * N_EMBD + 1]
                    });
                    out.extend([sum, passed + 1.0]);
                }
            }
            out
        }

        fn cut(&mut self, slot: usize, mut n: usize) {
            if n >= self.slots[slot].len() {
                return;
            }
            if self.saving {
                self.saved[slot].retain(|&at| at <= n);
                n = self.saved[slot].last().copied().unwrap_or(0);
            }
            self.slots[slot].truncate(n);
        }

        fn save(&mut self, slot: usize) {
            let at = self.slots[slot].len();
            if !self.full && !self.saved[slot].contains(&at) {
                self.saved[slot].push(at);
            }
        }
    }

    impl FrontStage for Sums {
        fn forward(&mut self, work: &[Work<'_>], input: Option<&[f32]>) -> Result<Vec<f32>> {
            if work.iter().any(|w| w.tokens.contains(&99)) {
                return Err(Error::Gpu("device lost".into()));
            }
            Ok(self.pass(work, input))
        }
        fn n_slots(&self) -> usize {
            2
        }
        fn n_past(&self, slot: usize) -> usize {
            self.slots[slot].len()
        }
        fn truncate(&mut self, slot: usize, n: usize) {
            self.cut(slot, n);
        }
        fn checkpoint(&mut self, slot: usize) {
            self.save(slot);
        }
        fn forget_branches(&mut self, _: usize, _: &[u32]) {}
    }

    impl MultiBackend for Sums {
        fn n_slots(&self) -> usize {
            2
        }
        fn n_ctx(&self) -> usize {
            100
        }
        fn max_batch(&self) -> usize {
            4
        }
        fn max_rows(&self) -> usize {
            4
        }
        fn max_draft(&self) -> usize {
            3
        }
        fn max_branches(&self) -> usize {
            0
        }
        fn keeps_checkpoints(&self) -> bool {
            self.saving
        }
        fn n_past(&self, slot: usize) -> usize {
            self.slots[slot].len()
        }
        fn truncate(&mut self, slot: usize, n: usize) {
            self.cut(slot, n);
        }
        fn checkpoint(&mut self, slot: usize) {
            self.save(slot);
        }
        fn forget_branches(&mut self, _: usize, _: &[u32]) {}
        fn check(&self, _: &Work<'_>) -> Result<()> {
            Ok(())
        }
        fn step(&mut self, _: &[Work<'_>]) -> Result<Vec<Vec<Vec<f32>>>> {
            unreachable!("the last stage needs an input")
        }
        fn name(&self) -> &'static str {
            "sums"
        }
    }

    impl LastStage for Sums {
        fn step_from(&mut self, work: &[Work<'_>], input: Option<&[f32]>) -> Result<Vec<Vec<Vec<f32>>>> {
            let out = self.pass(work, Some(input.expect("a residual")));
            let mut rows = out.chunks(N_EMBD).map(<[f32]>::to_vec);
            Ok(work
                .iter()
                .map(|w| {
                    let all: Vec<_> = rows.by_ref().take(w.tokens.len()).collect();
                    all[w.tokens.len() - w.n_out..].to_vec()
                })
                .collect())
        }
    }

    /// A worker that starts with an empty cache on every connection, and a handle that cuts
    /// the current one.
    fn remote(stage: Sums) -> (Remote, Arc<Mutex<Option<TcpStream>>>) {
        let current = Arc::new(Mutex::new(None));
        let held = current.clone();
        let connect = move || {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let conn = Conn::new(TcpStream::connect(listener.local_addr().unwrap()).unwrap())?;
            let stream = listener.accept().unwrap().0;
            *held.lock().unwrap() = Some(stream.try_clone().unwrap());
            let mut stage = stage.clone();
            std::thread::spawn(move || serve_stage(Conn::new(stream).unwrap(), &mut stage));
            conn.set_timeout(Some(Duration::from_secs(5)))?;
            Ok(conn)
        };
        let remote = Remote { address: "test".into(), connect: Box::new(connect), conn: None };
        (remote, current)
    }

    fn pipeline(stages: Vec<Sums>, local: Sums) -> (PipelineBackend, Vec<Arc<Mutex<Option<TcpStream>>>>) {
        let (workers, cuts) = stages.into_iter().map(remote).unzip();
        (PipelineBackend::from_parts(workers, Box::new(local), "test+rpc", N_EMBD, 100), cuts)
    }

    fn cut(handle: &Arc<Mutex<Option<TcpStream>>>) {
        handle.lock().unwrap().take().unwrap().shutdown(std::net::Shutdown::Both).unwrap();
        std::thread::sleep(Duration::from_millis(50));
    }

    #[test]
    fn steps_pass_through_all_stages() {
        for n_workers in 1..=3 {
            let (mut p, _) = pipeline(vec![Sums::new(false, false); n_workers], Sums::new(false, false));
            let stages = n_workers as f32 + 1.0;
            assert_eq!(Backend::max_batch(&p), 16);
            // Four steps, the last one short.
            let tokens: Vec<u32> = (1..=14).collect();
            assert_eq!(p.eval(&tokens).unwrap(), [105.0, stages]);
            // More rows than the last step holds.
            let rows = p.evaluate(&[1, 1, 1, 1, 1], 3, None).unwrap();
            assert_eq!(rows, [[108.0, stages], [109.0, stages], [110.0, stages]]);
            Backend::truncate(&mut p, 2);
            assert_eq!(p.eval_each(&[10, 20]).unwrap(), [[13.0, stages], [33.0, stages]]);
            assert_eq!(Backend::n_past(&p), 4);
            // Refused without touching the caches.
            assert!(p.eval(&[]).is_err() && p.eval(&[100]).is_err() && p.eval(&[1; 97]).is_err());
            assert_eq!(p.eval(&[1]).unwrap(), [34.0, stages]);
            assert!(p.take_times().steps >= 8);

            // Both slots in one step.
            let item = |slot, tokens, n_out| Work { slot, tokens, n_out, branches: None };
            let rows = p.step(&[item(1, &[5, 6], 2), item(0, &[1], 1)]).unwrap();
            assert_eq!(rows, [vec![vec![5.0, stages], vec![11.0, stages]], vec![vec![35.0, stages]]]);
        }
    }

    #[test]
    fn stages_agree_on_where_to_go_back_to() {
        let (mut p, _) = pipeline(vec![Sums::new(true, false), Sums::new(true, false)], Sums::new(true, false));
        p.eval(&[1, 1, 1]).unwrap();
        Backend::checkpoint(&mut p);
        p.eval(&[1, 1]).unwrap();
        Backend::truncate(&mut p, 4);
        assert_eq!(Backend::n_past(&p), 3);
        assert_eq!(p.eval(&[7]).unwrap()[0], 10.0);

        // One that could not save anything takes the others back to the start with it.
        for full in 0..3 {
            let stage = |i| Sums::new(true, i == full);
            let (mut p, _) = pipeline(vec![stage(0), stage(1)], stage(2));
            p.eval(&[1, 1, 1]).unwrap();
            Backend::checkpoint(&mut p);
            p.eval(&[1, 1]).unwrap();
            Backend::truncate(&mut p, 4);
            assert_eq!(Backend::n_past(&p), 0, "stage {full}");
            assert_eq!(p.eval(&[7]).unwrap()[0], 7.0);
        }
    }

    #[test]
    fn a_lost_worker_costs_the_cache_and_at_most_a_request() {
        let sums = || Sums::new(false, false);
        let (mut p, cuts) = pipeline(vec![sums(), sums()], sums());
        let item = |slot, tokens, n_out| Work { slot, tokens, n_out, branches: None };
        p.step(&[item(0, &[1, 2], 1), item(1, &[3], 1)]).unwrap();

        // While evaluating: an error, and nothing cached. The other slot hears of it too,
        // once, instead of going on from an empty cache.
        cut(&cuts[1]);
        assert!(matches!(p.step(&[item(0, &[1], 1)]), Err(Error::Remote(_))));
        assert_eq!((MultiBackend::n_past(&p, 0), MultiBackend::n_past(&p, 1)), (0, 0));
        assert_eq!(p.step(&[item(0, &[4], 1)]).unwrap()[0][0][0], 4.0);
        assert!(matches!(MultiBackend::check(&p, &item(1, &[1], 1)), Err(Error::Remote(_))));
        assert_eq!(p.step(&[item(1, &[5], 1)]).unwrap()[0][0][0], 5.0);

        // Between requests: noticed when the next one looks for what is cached.
        cut(&cuts[0]);
        Backend::truncate(&mut p, 1);
        assert_eq!(Backend::n_past(&p), 0);
        assert_eq!(p.eval(&[6]).unwrap()[0], 6.0);

        // A worker whose device fails says so, and the next request starts over.
        let e = p.eval(&[99]).unwrap_err().to_string();
        assert!(e.contains("device lost"), "{e}");
        assert_eq!(p.eval(&[8]).unwrap()[0], 8.0);
    }
}
