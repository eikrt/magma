//! Serving several sequences from one [`MultiBackend`]: each slot is a [`Backend`] of its
//! own ([`SlotHandle`]), to be driven by its own thread (a [`crate::Session`] each), and
//! a scheduler thread evaluates what the slots ask for together, one step for all of them.
//!
//! A step costs about as much for a token of each of several slots as for one token of a
//! single one, since the weights are read once either way: with four sequences decoding,
//! each one gets nearly the speed it would have alone. To have work from several slots in
//! a step, the scheduler waits, after the first request of a step, until every slot that
//! is busy has asked for something, but no longer than [`WAIT`].
//!
//! Requests larger than a step (prompt chunks) are split, and their tokens fill the room
//! that the others leave, so a slot that reads a long prompt slows the others down only to
//! the cost of a full step.

use std::collections::VecDeque;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::backend::{Backend, BranchToken, MultiBackend, Work};
use crate::error::{Error, Result};
use crate::tokenizer::TokenId;

/// The longest the scheduler waits for the other busy slots after the first request of a
/// step. Slots spend this long at most on the host between steps (sampling, matching stop
/// strings and grammars); one that takes longer misses the step.
pub const WAIT: Duration = Duration::from_millis(3);

enum Msg {
    Eval {
        slot: usize,
        tokens: Vec<TokenId>,
        n_out: usize,
        branches: Option<(usize, Vec<BranchToken>)>,
        reply: Sender<Reply>,
    },
    Truncate {
        slot: usize,
        n: usize,
        reply: Sender<usize>,
    },
    Checkpoint(usize),
    Forget(usize, Vec<u32>),
    /// Whether the slot is generating, so that steps wait for it.
    Busy(usize, bool),
}

struct Reply {
    rows: Result<Vec<Vec<f32>>>,
    /// The slot's cached positions afterwards.
    n_past: usize,
}

/// A request in progress: `done` of its tokens are evaluated.
struct Pending {
    slot: usize,
    tokens: Vec<TokenId>,
    n_out: usize,
    branches: Option<(usize, Vec<BranchToken>)>,
    done: usize,
    rows: Vec<Vec<f32>>,
    reply: Sender<Reply>,
}

/// What a backend offers, as each slot sees it.
#[derive(Debug, Clone, Copy)]
struct Limits {
    n_ctx: usize,
    max_batch: usize,
    token_group: usize,
    max_draft: usize,
    max_branches: usize,
    keeps_checkpoints: bool,
    name: &'static str,
}

/// The scheduler thread; dropping it (after the handles) ends it.
pub struct Batcher {
    thread: Option<JoinHandle<()>>,
}

impl Drop for Batcher {
    fn drop(&mut self) {
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Start the scheduler for `backend`; returns it and a handle per slot. The thread ends
/// once every handle (and every [`SlotControl`]) is dropped.
pub fn start(backend: Box<dyn MultiBackend>) -> std::io::Result<(Batcher, Vec<SlotHandle>)> {
    let wait = std::env::var("MAGMA_BATCH_WAIT_MS")
        .ok()
        .and_then(|ms| ms.parse::<f64>().ok())
        .map_or(WAIT, |ms| Duration::from_secs_f64(ms.max(0.0) / 1e3));
    start_with(backend, wait)
}

/// [`start`] with the longest wait for the other busy slots instead of [`WAIT`] (or
/// `$MAGMA_BATCH_WAIT_MS`).
pub fn start_with(backend: Box<dyn MultiBackend>, wait: Duration) -> std::io::Result<(Batcher, Vec<SlotHandle>)> {
    let limits = Limits {
        n_ctx: backend.n_ctx(),
        max_batch: backend.max_batch(),
        token_group: backend.token_group(),
        max_draft: backend.max_draft(),
        max_branches: backend.max_branches(),
        keeps_checkpoints: backend.keeps_checkpoints(),
        name: backend.name(),
    };
    let n_slots = backend.n_slots();
    let (tx, rx) = mpsc::channel();
    let thread = std::thread::Builder::new()
        .name("magma-batcher".into())
        .spawn(move || schedule(backend, rx, wait))?;
    let handles = (0..n_slots)
        .map(|slot| SlotHandle {
            slot,
            tx: tx.clone(),
            limits,
            n_past: 0,
        })
        .collect();
    Ok((Batcher { thread: Some(thread) }, handles))
}

/// One slot of a [`MultiBackend`] as a [`Backend`]. Its calls block until the scheduler has
/// evaluated them in a step.
pub struct SlotHandle {
    slot: usize,
    tx: Sender<Msg>,
    limits: Limits,
    n_past: usize,
}

/// Tells the scheduler whether a slot is generating (see [`SlotHandle::control`]).
#[derive(Clone)]
pub struct SlotControl {
    slot: usize,
    tx: Sender<Msg>,
}

impl SlotControl {
    /// Say that the slot starts (`true`) or stops (`false`) generating: while it does,
    /// steps wait a moment for its requests.
    pub fn set_busy(&self, busy: bool) {
        let _ = self.tx.send(Msg::Busy(self.slot, busy));
    }
}

impl SlotHandle {
    pub fn slot(&self) -> usize {
        self.slot
    }

    pub fn control(&self) -> SlotControl {
        SlotControl {
            slot: self.slot,
            tx: self.tx.clone(),
        }
    }

    fn stopped() -> Error {
        Error::Gpu("the batch scheduler has stopped".into())
    }

    fn request(&mut self, tokens: &[TokenId], n_out: usize, branches: Option<(usize, &[BranchToken])>) -> Result<Vec<Vec<f32>>> {
        let (reply, answer) = mpsc::channel();
        let msg = Msg::Eval {
            slot: self.slot,
            tokens: tokens.to_vec(),
            n_out,
            branches: branches.map(|(base, tokens)| (base, tokens.to_vec())),
            reply,
        };
        self.tx.send(msg).map_err(|_| Self::stopped())?;
        let Reply { rows, n_past } = answer.recv().map_err(|_| Self::stopped())?;
        self.n_past = n_past;
        rows
    }
}

impl Backend for SlotHandle {
    fn eval(&mut self, tokens: &[TokenId]) -> Result<Vec<f32>> {
        let mut rows = self.request(tokens, 1, None)?;
        rows.pop().ok_or_else(|| Error::Gpu("no logits came back".into()))
    }

    fn eval_each(&mut self, tokens: &[TokenId]) -> Result<Vec<Vec<f32>>> {
        if tokens.is_empty() {
            return Err(Error::InvalidInput("no tokens to evaluate".into()));
        }
        if tokens.len() > self.limits.max_draft + 1 {
            return Err(Error::InvalidInput(format!(
                "logits for {} tokens were asked for at once; the limit is {}",
                tokens.len(),
                self.limits.max_draft + 1
            )));
        }
        self.request(tokens, tokens.len(), None)
    }

    fn eval_branches(&mut self, base: usize, tokens: &[BranchToken], n_out: usize) -> Result<Vec<Vec<f32>>> {
        let ids: Vec<TokenId> = tokens.iter().map(|t| t.token).collect();
        self.request(&ids, n_out, Some((base, tokens)))
    }

    fn forget_branches(&mut self, branches: &[u32]) {
        let _ = self.tx.send(Msg::Forget(self.slot, branches.to_vec()));
    }

    fn n_past(&self) -> usize {
        self.n_past
    }

    fn n_ctx(&self) -> usize {
        self.limits.n_ctx
    }

    fn truncate(&mut self, n: usize) {
        if n >= self.n_past {
            return;
        }
        let (reply, answer) = mpsc::channel();
        if self.tx.send(Msg::Truncate { slot: self.slot, n, reply }).is_ok() {
            if let Ok(n_past) = answer.recv() {
                self.n_past = n_past;
            }
        }
    }

    fn checkpoint(&mut self) {
        let _ = self.tx.send(Msg::Checkpoint(self.slot));
    }

    fn keeps_checkpoints(&self) -> bool {
        self.limits.keeps_checkpoints
    }

    fn max_batch(&self) -> usize {
        self.limits.max_batch
    }

    fn token_group(&self) -> usize {
        self.limits.token_group
    }

    fn max_draft(&self) -> usize {
        self.limits.max_draft
    }

    fn max_branches(&self) -> usize {
        self.limits.max_branches
    }

    fn name(&self) -> &'static str {
        self.limits.name
    }
}

/// The scheduler's loop.
fn schedule(mut backend: Box<dyn MultiBackend>, rx: Receiver<Msg>, wait: Duration) {
    let n_slots = backend.n_slots();
    let mut busy = vec![false; n_slots];
    let mut pending: VecDeque<Pending> = VecDeque::new();
    // When the first request of the next step came.
    let mut since: Option<Instant> = None;
    loop {
        // Everyone who is busy has asked, or it is time.
        let ready = |pending: &VecDeque<Pending>, busy: &[bool], since: Option<Instant>| {
            !pending.is_empty()
                && ((0..n_slots).all(|s| !busy[s] || pending.iter().any(|p| p.slot == s))
                    || since.is_some_and(|t| t.elapsed() >= wait))
        };
        while !ready(&pending, &busy, since) {
            let msg = match since {
                None if pending.is_empty() => match rx.recv() {
                    Ok(msg) => msg,
                    Err(_) => return,
                },
                _ => {
                    let deadline = since.unwrap_or_else(Instant::now) + wait;
                    match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
                        Ok(msg) => msg,
                        Err(RecvTimeoutError::Timeout) => {
                            since.get_or_insert_with(Instant::now);
                            continue;
                        }
                        Err(RecvTimeoutError::Disconnected) => return,
                    }
                }
            };
            match msg {
                Msg::Eval {
                    slot,
                    tokens,
                    n_out,
                    branches,
                    reply,
                } => {
                    let request = Pending {
                        slot,
                        tokens,
                        n_out,
                        branches,
                        done: 0,
                        rows: Vec::new(),
                        reply,
                    };
                    match check(&*backend, &request) {
                        Ok(()) => {
                            pending.push_back(request);
                            since.get_or_insert_with(Instant::now);
                        }
                        Err(e) => {
                            let n_past = backend.n_past(slot);
                            let _ = request.reply.send(Reply { rows: Err(e), n_past });
                        }
                    }
                }
                Msg::Truncate { slot, n, reply } => {
                    backend.truncate(slot, n);
                    let _ = reply.send(backend.n_past(slot));
                }
                Msg::Checkpoint(slot) => backend.checkpoint(slot),
                Msg::Forget(slot, branches) => backend.forget_branches(slot, &branches),
                Msg::Busy(slot, b) => {
                    if let Some(flag) = busy.get_mut(slot) {
                        *flag = b;
                    }
                }
            }
        }
        step(&mut *backend, &mut pending);
        since = (!pending.is_empty()).then(Instant::now);
    }
}

/// Whether a request could be evaluated, in parts if need be.
fn check(backend: &dyn MultiBackend, p: &Pending) -> Result<()> {
    if p.n_out > backend.max_rows() || p.n_out > p.tokens.len() {
        return Err(Error::InvalidInput(format!(
            "logits after {} of {} tokens were asked for; the limit is {}",
            p.n_out,
            p.tokens.len(),
            backend.max_rows()
        )));
    }
    let n_past = backend.n_past(p.slot);
    if n_past + p.tokens.len() > backend.n_ctx() {
        return Err(Error::InvalidInput(format!(
            "context overflow: {n_past} cached + {} new tokens exceed the context size of {}",
            p.tokens.len(),
            backend.n_ctx()
        )));
    }
    // A request larger than a step is checked part by part as the parts are sent.
    if p.tokens.len() <= backend.max_batch() {
        backend.check(&part(p, 0, p.tokens.len(), p.n_out))
    } else {
        Ok(())
    }
}

/// The work for tokens `from..to` of a request, with logits after the last `n_out`.
fn part(p: &Pending, from: usize, to: usize, n_out: usize) -> Work<'_> {
    Work {
        slot: p.slot,
        tokens: &p.tokens[from..to],
        n_out,
        branches: p.branches.as_ref().map(|(base, tokens)| (*base, &tokens[from..to])),
    }
}

/// Evaluate one step: whole small requests first (each a slot's next token or a few), then
/// as much of the larger ones as fits.
fn step(backend: &mut dyn MultiBackend, pending: &mut VecDeque<Pending>) {
    let (max_batch, max_rows, group) = (backend.max_batch(), backend.max_rows(), backend.token_group().max(1));
    // Smallest first; among equals, oldest first.
    let mut order: Vec<usize> = (0..pending.len()).collect();
    order.sort_by_key(|&i| pending[i].tokens.len() - pending[i].done);
    let (mut room, mut rows) = (max_batch, max_rows);
    // (request, tokens taken, rows wanted)
    let mut taken: Vec<(usize, usize, usize)> = Vec::new();
    for &i in &order {
        let p = &pending[i];
        let left = p.tokens.len() - p.done;
        if left <= room && p.n_out <= rows {
            taken.push((i, left, p.n_out));
            room -= left;
            rows -= p.n_out;
        } else if room > 0 {
            // A part that stops short of the tokens whose logits are wanted.
            let mut n = room.min(left - p.n_out.min(left));
            // A step whose size is a multiple of the token group costs no more than one a
            // little smaller.
            let used = max_batch - room;
            let even = (used + n) / group * group;
            if even > used && n > group {
                n = even - used;
            }
            if n > 0 {
                taken.push((i, n, 0));
                room -= n;
            }
        }
    }
    if taken.is_empty() {
        // Nothing fits, which the checks rule out; fail the oldest rather than spin.
        if let Some(p) = pending.pop_front() {
            let n_past = backend.n_past(p.slot);
            let _ = p.reply.send(Reply {
                rows: Err(Error::InvalidInput("the request does not fit a step".into())),
                n_past,
            });
        }
        return;
    }
    // In the order of the batch: the order of the requests.
    taken.sort_by_key(|&(i, ..)| i);
    let work: Vec<Work<'_>> = taken
        .iter()
        .map(|&(i, n, n_out)| {
            let p = &pending[i];
            part(p, p.done, p.done + n, n_out)
        })
        .collect();
    // An item that cannot be evaluated is answered on its own; the rest go ahead.
    let mut bad = Vec::new();
    let work: Vec<(usize, Work<'_>)> = taken
        .iter()
        .zip(work)
        .filter_map(|(&(i, ..), w)| match backend.check(&w) {
            Ok(()) => Some((i, w)),
            Err(e) => {
                bad.push((i, e));
                None
            }
        })
        .collect();
    let items: Vec<Work<'_>> = work.iter().map(|(_, w)| *w).collect();
    let result = if items.is_empty() { Ok(Vec::new()) } else { backend.step(&items) };
    let ran: Vec<usize> = work.iter().map(|(i, _)| *i).collect();
    drop(work);

    let mut finished: Vec<(usize, Result<Vec<Vec<f32>>>)> = bad.into_iter().map(|(i, e)| (i, Err(e))).collect();
    match result {
        Ok(out) => {
            for (i, rows) in ran.iter().zip(out) {
                let n = taken.iter().find(|t| t.0 == *i).expect("taken").1;
                let p = &mut pending[*i];
                p.done += n;
                p.rows.extend(rows);
                if p.done == p.tokens.len() {
                    finished.push((*i, Ok(std::mem::take(&mut p.rows))));
                }
            }
        }
        Err(e) => {
            let message = e.to_string();
            for &i in &ran {
                let error = match &e {
                    Error::InvalidInput(m) => Error::InvalidInput(m.clone()),
                    _ => Error::Gpu(message.clone()),
                };
                finished.push((i, Err(error)));
            }
        }
    }
    // Answer and remove, from the back so that indices stay valid.
    finished.sort_by_key(|(i, _)| std::cmp::Reverse(*i));
    for (i, rows) in finished {
        let p = pending.remove(i).expect("a pending request");
        let n_past = backend.n_past(p.slot);
        let _ = p.reply.send(Reply { rows, n_past });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    /// Slots of a model whose logits favour `(last token + 1) % 50`; records every step's
    /// items as (slot, tokens, rows).
    struct Counting {
        n_past: Vec<usize>,
        steps: Arc<Mutex<Vec<Vec<(usize, usize, usize)>>>>,
    }

    impl MultiBackend for Counting {
        fn n_slots(&self) -> usize {
            self.n_past.len()
        }
        fn n_ctx(&self) -> usize {
            64
        }
        fn max_batch(&self) -> usize {
            8
        }
        fn max_rows(&self) -> usize {
            8
        }
        fn max_draft(&self) -> usize {
            3
        }
        fn max_branches(&self) -> usize {
            0
        }
        fn keeps_checkpoints(&self) -> bool {
            false
        }
        fn n_past(&self, slot: usize) -> usize {
            self.n_past[slot]
        }
        fn truncate(&mut self, slot: usize, n: usize) {
            self.n_past[slot] = self.n_past[slot].min(n);
        }
        fn checkpoint(&mut self, _: usize) {}
        fn forget_branches(&mut self, _: usize, _: &[u32]) {}
        fn check(&self, w: &Work<'_>) -> Result<()> {
            crate::backend::check_eval_args(w.tokens, self.n_past[w.slot], 64, 50)
        }
        fn step(&mut self, work: &[Work<'_>]) -> Result<Vec<Vec<Vec<f32>>>> {
            assert!(work.iter().map(|w| w.tokens.len()).sum::<usize>() <= 8, "a step too large");
            self.steps.lock().unwrap().push(work.iter().map(|w| (w.slot, w.tokens.len(), w.n_out)).collect());
            Ok(work
                .iter()
                .map(|w| {
                    self.n_past[w.slot] += w.tokens.len();
                    let n = w.tokens.len();
                    w.tokens[n - w.n_out..]
                        .iter()
                        .map(|&t| {
                            let mut logits = vec![0.0; 50];
                            logits[(t as usize + 1) % 50] = 1.0;
                            logits
                        })
                        .collect()
                })
                .collect())
        }
        fn name(&self) -> &'static str {
            "counting"
        }
    }

    fn argmax(logits: &[f32]) -> TokenId {
        logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as TokenId
    }

    #[test]
    fn busy_slots_share_steps() {
        let steps = Arc::new(Mutex::new(Vec::new()));
        let backend = Counting {
            n_past: vec![0; 3],
            steps: steps.clone(),
        };
        // Waiting long enough for everyone makes the steps certain.
        let (batcher, handles) = start_with(Box::new(backend), Duration::from_secs(5)).unwrap();
        for h in &handles {
            h.control().set_busy(true);
        }
        let threads: Vec<_> = handles
            .into_iter()
            .map(|mut h| {
                std::thread::spawn(move || {
                    let control = h.control();
                    let mut token = h.slot() as TokenId * 10;
                    let mut seen = vec![token];
                    for _ in 0..6 {
                        token = argmax(&h.eval(&[token]).unwrap());
                        seen.push(token);
                    }
                    control.set_busy(false);
                    assert_eq!(h.n_past(), 6);
                    seen
                })
            })
            .collect();
        for (slot, t) in threads.into_iter().enumerate() {
            let start = slot as TokenId * 10;
            assert_eq!(t.join().unwrap(), (start..start + 7).collect::<Vec<_>>());
        }
        drop(batcher);
        let steps = steps.lock().unwrap();
        // Three slots of six tokens each, in six steps of three tokens.
        assert_eq!(steps.len(), 6, "{steps:?}");
        assert!(steps.iter().all(|s| s.len() == 3), "{steps:?}");
    }

    #[test]
    fn long_requests_are_split_and_answered_once_whole() {
        let steps = Arc::new(Mutex::new(Vec::new()));
        let backend = Counting {
            n_past: vec![0; 2],
            steps: steps.clone(),
        };
        let (batcher, mut handles) = start(Box::new(backend)).unwrap();
        let mut h = handles.remove(0);
        let prompt: Vec<TokenId> = (0..21).collect();
        let rows = h.eval_each(&prompt[..4]).unwrap();
        assert_eq!(rows.len(), 4);
        let logits = h.eval(&prompt[4..]).unwrap();
        assert_eq!(argmax(&logits), 21);
        assert_eq!(h.n_past(), 21);
        h.truncate(5);
        assert_eq!(h.n_past(), 5);
        // A request past the context fails alone.
        assert!(h.eval(&vec![1; 60]).is_err());
        assert_eq!(h.n_past(), 5);
        drop(handles);
        drop(h);
        drop(batcher);
        let steps = steps.lock().unwrap();
        // 4 tokens, then 17 in parts of at most 8, the logits with the last.
        assert_eq!(steps[0], vec![(0, 4, 4)]);
        let parts: Vec<(usize, usize, usize)> = steps[1..].iter().map(|s| s[0]).collect();
        assert_eq!(parts.iter().map(|p| p.1).sum::<usize>(), 17);
        assert!(parts[..parts.len() - 1].iter().all(|p| p.2 == 0) && parts.last().unwrap().2 == 1, "{parts:?}");
    }
}
