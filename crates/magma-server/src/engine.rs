//! The generation workers: one thread per slot, each with its own session. With one slot
//! it owns the backend (and with it the GPU) and serves queued requests one at a time;
//! with several, the slots share a [`MultiBackend`] through a batch scheduler, which
//! evaluates what all of them ask for together (see [`magma::batch`]).
//!
//! A request goes to the slot it names (`id_slot`), else to the free slot whose cache
//! shares the longest beginning with its prompt, so that a conversation keeps finding its
//! cache where it left it.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use magma::backend::{Backend, MultiBackend};
use magma::batch::{self, Batcher, SlotControl};
use magma::session::{GenerateParams, Session, StopReason};
use magma::tokenizer::{TokenId, Tokenizer};
use tokio::sync::mpsc;

use crate::api::ApiError;

/// Requests waiting for a slot.
const QUEUE_DEPTH: usize = 16;
/// Events buffered per request before the worker waits for the client to catch up.
const EVENT_BUFFER: usize = 256;

#[derive(Debug)]
pub enum Event {
    /// A piece of generated text.
    Text(String),
    /// Generation finished; always the last event of a successful request.
    Done {
        reason: StopReason,
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_tokens: usize,
        /// Time spent evaluating the prompt, and then writing the reply.
        prompt_time: Duration,
        generate_time: Duration,
        /// The slot that served the request.
        slot: usize,
        /// Planned parallel decoding: the parts of the outline (none if the answer was not
        /// planned), and the tokens of the parts and the time spent writing them side by side.
        parts: usize,
        parallel_tokens: usize,
        parallel_time: Duration,
    },
    /// Generation failed; always the last event.
    Failed(ApiError),
}

struct Job {
    prompt: Vec<TokenId>,
    params: GenerateParams,
    /// The slot asked for, if any.
    slot: Option<usize>,
    events: mpsc::Sender<Event>,
}

struct Queue {
    jobs: VecDeque<Job>,
    /// Per slot: whether it is free, and the tokens its cache held after its last job.
    free: Vec<bool>,
    cached: Vec<Vec<TokenId>>,
    closed: bool,
}

impl Queue {
    /// The free slot that should take `job`: the one it names, else the one whose cache
    /// shares the longest beginning with its prompt (of equals, the first).
    fn slot_for(&self, job: &Job) -> Option<usize> {
        if let Some(slot) = job.slot.filter(|&s| s < self.free.len()) {
            return self.free[slot].then_some(slot);
        }
        let common = |s: usize| self.cached[s].iter().zip(&job.prompt).take_while(|(a, b)| a == b).count();
        (0..self.free.len()).filter(|&s| self.free[s]).max_by_key(|&s| (common(s), std::cmp::Reverse(s)))
    }

    /// The first job that slot `slot` should take now.
    fn take_for(&mut self, slot: usize) -> Option<Job> {
        let at = self.jobs.iter().position(|job| self.slot_for(job) == Some(slot))?;
        self.jobs.remove(at)
    }
}

struct Shared {
    queue: Mutex<Queue>,
    changed: Condvar,
    /// Set by [`Engine::stop`]: generations in progress end at their next step.
    stopping: AtomicBool,
}

/// Handle to the worker threads.
pub struct Engine {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    /// Kept until the workers have stopped.
    batcher: Option<Batcher>,
    n_ctx: usize,
    max_branches: usize,
}

impl Engine {
    /// One slot on `backend`.
    pub fn new(tokenizer: Arc<Tokenizer>, backend: Box<dyn Backend>) -> std::io::Result<Self> {
        let (n_ctx, max_branches) = (backend.n_ctx(), backend.max_branches());
        let shared = Self::shared(1);
        let worker = spawn_worker(0, Session::new(backend), None, tokenizer, shared.clone())?;
        Ok(Self {
            shared,
            workers: vec![worker],
            batcher: None,
            n_ctx,
            max_branches,
        })
    }

    /// A slot for every sequence of `backend`, evaluated together.
    pub fn with_slots(tokenizer: Arc<Tokenizer>, backend: Box<dyn MultiBackend>) -> std::io::Result<Self> {
        let (n_ctx, max_branches) = (backend.n_ctx(), backend.max_branches());
        let (batcher, handles) = batch::start(backend)?;
        let shared = Self::shared(handles.len());
        let mut workers = Vec::new();
        for handle in handles {
            let control = handle.control();
            let slot = handle.slot();
            let session = Session::new(Box::new(handle));
            workers.push(spawn_worker(slot, session, Some(control), tokenizer.clone(), shared.clone())?);
        }
        Ok(Self {
            shared,
            workers,
            batcher: Some(batcher),
            n_ctx,
            max_branches,
        })
    }

    fn shared(n_slots: usize) -> Arc<Shared> {
        Arc::new(Shared {
            queue: Mutex::new(Queue {
                jobs: VecDeque::new(),
                free: vec![true; n_slots],
                cached: vec![Vec::new(); n_slots],
                closed: false,
            }),
            changed: Condvar::new(),
            stopping: AtomicBool::new(false),
        })
    }

    /// Positions per slot.
    pub fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    /// The most parts of an answer that can be written side by side; planned parallel
    /// decoding needs two.
    pub fn max_branches(&self) -> usize {
        self.max_branches
    }

    pub fn n_slots(&self) -> usize {
        self.workers.len()
    }

    /// Queue a generation, on `slot` if it names one. Events arrive on the returned
    /// channel; dropping the receiver cancels the request.
    pub fn submit(
        &self,
        prompt: Vec<TokenId>,
        params: GenerateParams,
        slot: Option<usize>,
    ) -> Result<mpsc::Receiver<Event>, ApiError> {
        let (events, rx) = mpsc::channel(EVENT_BUFFER);
        let mut queue = self.shared.queue.lock().expect("queue lock");
        if queue.closed {
            return Err(ApiError::internal("the generation workers have stopped"));
        }
        if queue.jobs.len() >= QUEUE_DEPTH {
            return Err(ApiError::overloaded(
                "the server is busy: too many requests are queued, try again shortly",
            ));
        }
        queue.jobs.push_back(Job {
            prompt,
            params,
            slot,
            events,
        });
        drop(queue);
        self.shared.changed.notify_all();
        Ok(rx)
    }
}

impl Engine {
    /// Stop generating, for shutting down: no further request is accepted, queued ones are
    /// dropped (their channels close without a last event), and generations in progress end
    /// at their next step as cancelled.
    pub fn stop(&self) {
        self.shared.stopping.store(true, Ordering::Relaxed);
        if let Ok(mut queue) = self.shared.queue.lock() {
            queue.closed = true;
            queue.jobs.clear();
        }
        self.shared.changed.notify_all();
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // Stopping ends the worker loops; joining lets them release the GPU cleanly.
        self.stop();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
        // The scheduler ends once the workers' handles are gone.
        self.batcher.take();
    }
}

fn spawn_worker(
    slot: usize,
    session: Session,
    control: Option<SlotControl>,
    tokenizer: Arc<Tokenizer>,
    shared: Arc<Shared>,
) -> std::io::Result<JoinHandle<()>> {
    std::thread::Builder::new()
        .name(format!("magma-slot-{slot}"))
        .spawn(move || work(slot, session, control, &tokenizer, &shared))
}

fn work(slot: usize, mut session: Session, control: Option<SlotControl>, tokenizer: &Tokenizer, shared: &Shared) {
    loop {
        let job = {
            let mut queue = shared.queue.lock().expect("queue lock");
            loop {
                if let Some(job) = queue.take_for(slot) {
                    queue.free[slot] = false;
                    break job;
                }
                if queue.closed {
                    return;
                }
                queue = shared.changed.wait(queue).expect("queue lock");
            }
        };
        let Job {
            prompt, params, events, ..
        } = job;
        if !events.is_closed() {
            // Steps wait for this slot only while it generates.
            if let Some(c) = &control {
                c.set_busy(true);
            }
            let last = serve(slot, &mut session, tokenizer, &prompt, &params, &events, &shared.stopping);
            if let Some(c) = &control {
                c.set_busy(false);
            }
            let _ = events.blocking_send(last);
        }
        let mut queue = shared.queue.lock().expect("queue lock");
        queue.free[slot] = true;
        queue.cached[slot] = session.tokens().to_vec();
        drop(queue);
        shared.changed.notify_all();
    }
}

/// Generate the reply to one request; returns its last event.
fn serve(
    slot: usize,
    session: &mut Session,
    tokenizer: &Tokenizer,
    prompt: &[TokenId],
    params: &GenerateParams,
    events: &mpsc::Sender<Event>,
    stopping: &AtomicBool,
) -> Event {
    let result = session.generate(tokenizer, prompt, params, |text| {
        if stopping.load(Ordering::Relaxed) {
            false
        } else if text.is_empty() {
            !events.is_closed()
        } else {
            events.blocking_send(Event::Text(text.to_string())).is_ok()
        }
    });
    match result {
        Ok(out) => Event::Done {
            reason: out.stop_reason,
            prompt_tokens: out.prompt_tokens,
            completion_tokens: out.tokens.len(),
            cached_tokens: out.cached_tokens,
            prompt_time: out.prompt_time,
            generate_time: out.generate_time,
            slot,
            parts: out.outline.len(),
            parallel_tokens: out.parallel_tokens,
            parallel_time: out.parallel_time,
        },
        Err(magma::Error::InvalidInput(message)) => Event::Failed(ApiError::invalid(message)),
        Err(e) => {
            // The cache may be in an unknown state after a backend failure.
            session.clear();
            eprintln!("generation failed: {e}");
            Event::Failed(ApiError::internal(format!("generation failed: {e}")))
        }
    }
}
