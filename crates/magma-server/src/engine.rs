//! The generation worker: one thread that owns the session (and with it the GPU) and serves
//! queued requests one at a time.

use std::sync::Arc;
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::thread::JoinHandle;
use std::time::Duration;

use magma::backend::Backend;
use magma::session::{GenerateParams, Session, StopReason};
use magma::tokenizer::{TokenId, Tokenizer};
use tokio::sync::mpsc;

use crate::api::ApiError;

/// Requests waiting for the worker beyond the one in progress.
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
    },
    /// Generation failed; always the last event.
    Failed(ApiError),
}

struct Job {
    prompt: Vec<TokenId>,
    params: GenerateParams,
    events: mpsc::Sender<Event>,
}

/// Handle to the worker thread.
pub struct Engine {
    jobs: Option<SyncSender<Job>>,
    worker: Option<JoinHandle<()>>,
    n_ctx: usize,
}

impl Engine {
    pub fn new(tokenizer: Arc<Tokenizer>, backend: Box<dyn Backend>) -> std::io::Result<Self> {
        let n_ctx = backend.n_ctx();
        let (jobs, queue) = sync_channel(QUEUE_DEPTH);
        let worker = std::thread::Builder::new()
            .name("magma-worker".into())
            .spawn(move || work(Session::new(backend), &tokenizer, queue))?;
        Ok(Self {
            jobs: Some(jobs),
            worker: Some(worker),
            n_ctx,
        })
    }

    pub fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    /// Queue a generation. Events arrive on the returned channel; dropping the receiver
    /// cancels the request.
    pub fn submit(&self, prompt: Vec<TokenId>, params: GenerateParams) -> Result<mpsc::Receiver<Event>, ApiError> {
        let (events, rx) = mpsc::channel(EVENT_BUFFER);
        let job = Job {
            prompt,
            params,
            events,
        };
        match self.jobs.as_ref().expect("present until drop").try_send(job) {
            Ok(()) => Ok(rx),
            Err(TrySendError::Full(_)) => Err(ApiError::overloaded(
                "the server is busy: too many requests are queued, try again shortly",
            )),
            Err(TrySendError::Disconnected(_)) => Err(ApiError::internal("the generation worker has stopped")),
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // Closing the queue ends the worker loop; joining lets it release the GPU cleanly.
        self.jobs = None;
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn work(mut session: Session, tokenizer: &Tokenizer, queue: Receiver<Job>) {
    while let Ok(job) = queue.recv() {
        let Job {
            prompt,
            params,
            events,
        } = job;
        if events.is_closed() {
            continue; // the client went away while the request was queued
        }
        let result = session.generate(tokenizer, &prompt, &params, |text| {
            if text.is_empty() {
                !events.is_closed()
            } else {
                events.blocking_send(Event::Text(text.to_string())).is_ok()
            }
        });
        let last = match result {
            Ok(out) => Event::Done {
                reason: out.stop_reason,
                prompt_tokens: out.prompt_tokens,
                completion_tokens: out.tokens.len(),
                cached_tokens: out.cached_tokens,
                prompt_time: out.prompt_time,
                generate_time: out.generate_time,
            },
            Err(magma::Error::InvalidInput(message)) => Event::Failed(ApiError::invalid(message)),
            Err(e) => {
                // The cache may be in an unknown state after a backend failure.
                session.clear();
                eprintln!("generation failed: {e}");
                Event::Failed(ApiError::internal(format!("generation failed: {e}")))
            }
        };
        let _ = events.blocking_send(last);
    }
}
