//! The worker: holds some layers of a model and evaluates them for a pipeline.

use std::net::TcpListener;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::proto::{Conn, Kind, Reader};
use super::weights::{Hash, Store, stage_tensors};
use crate::backend::FrontStage;
use crate::error::{Error, Result};
use crate::model::Model;

/// How long a new connection may take to say what it wants.
const GREETING: Duration = Duration::from_secs(10);

/// Loads layers of a model: the model, the context size of a slot, the slots, the layers.
pub type Loader = Box<dyn Fn(Arc<Model>, usize, usize, Range<usize>) -> Result<Box<dyn FrontStage>>>;

pub struct Worker {
    /// What it is called, and its video memory, by which layers are divided.
    name: String,
    device_bytes: u64,
    cache: PathBuf,
    loader: Loader,
    /// The stage loaded last and what it was loaded for: kept between connections.
    loaded: Option<(Hash, Box<dyn FrontStage>)>,
}

/// How the evaluation for a connection ended.
enum End {
    /// The other end went away; the stage is fine.
    Gone,
    /// The stage failed, or was asked for something impossible.
    Failed(Error),
}

impl Worker {
    pub fn new(name: String, device_bytes: u64, cache: PathBuf, loader: Loader) -> Self {
        Self {
            name,
            device_bytes,
            cache,
            loader,
            loaded: None,
        }
    }

    /// Serve connections one after the other, forever.
    pub fn serve(&mut self, listener: &TcpListener) -> Result<()> {
        loop {
            let (stream, peer) = match listener.accept() {
                Ok(accepted) => accepted,
                Err(e) => {
                    eprintln!("accepting a connection: {e}");
                    std::thread::sleep(Duration::from_millis(100));
                    continue;
                }
            };
            eprintln!("{peer}: connected");
            match Conn::new(stream).and_then(|mut conn| self.connection(&mut conn)) {
                Ok(()) => eprintln!("{peer}: disconnected"),
                Err(e) => eprintln!("{peer}: {e}"),
            }
        }
    }

    fn connection(&mut self, conn: &mut Conn) -> Result<()> {
        conn.set_timeout(Some(GREETING))?;
        let greeted = conn.expect_hello().and_then(Reader::end);
        // Also to a peer of another version, so that it can say what is wrong.
        conn.begin_hello().put_u64(self.device_bytes).put_raw(self.name.as_bytes()).send()?;
        greeted?;
        // The other end hashes its part of the weights before it asks for them to be loaded.
        conn.set_timeout(Some(Duration::from_secs(600)))?;
        if let Err(e) = self.load(conn) {
            let _ = conn.send_error(&e.to_string());
            return Err(e);
        }
        // From here on it may be idle for as long as it likes.
        conn.set_timeout(None)?;
        let (_, stage) = self.loaded.as_mut().expect("just loaded");
        match steps(conn, &mut **stage) {
            End::Gone => Ok(()),
            End::Failed(e) => {
                let _ = conn.send_error(&e.to_string());
                self.loaded = None;
                Err(e)
            }
        }
    }

    /// Answer `Load`: get the weights that are missing and load the layers.
    fn load(&mut self, conn: &mut Conn) -> Result<()> {
        let mut r = conn.expect(Kind::Load)?;
        let (n_ctx, n_slots) = (r.u32()?, r.u32()?);
        let layers = r.u32()?..r.u32()?;
        let mut shards = Vec::new();
        for _ in 0..r.u32()? {
            let len = r.u64()?;
            shards.push((r.bytes()?, len));
        }
        let rest = r.rest();
        let (hashes, cut) = rest.as_chunks::<32>();
        if !cut.is_empty() {
            return Err(Error::Remote("malformed message: a hash is cut off".into()));
        }
        let hashes: Vec<Hash> = hashes.to_vec();

        let mut key = blake3::Hasher::new();
        for n in [n_ctx, n_slots, layers.start, layers.end] {
            key.update(&(n as u64).to_le_bytes());
        }
        for (header, len) in &shards {
            key.update(&len.to_le_bytes()).update(blake3::hash(header).as_bytes());
        }
        let key = *key.update(rest).finalize().as_bytes();
        if let Some((_, stage)) = self.loaded.as_mut().filter(|(k, _)| *k == key) {
            for slot in 0..stage.n_slots() {
                stage.truncate(slot, 0);
            }
            conn.begin(Kind::Missing).put_u32(0).send()?;
            return conn.begin(Kind::Ready).send();
        }
        // Its files may be about to change, and its video memory is needed.
        self.loaded = None;

        let mut store = Store::open(&self.cache, &shards)?;
        // Which tensors these are, and where, follows from the headers; nothing about it is
        // taken from the message. The model is opened again once its data is there.
        let (at, sizes) = {
            let model = Model::open(store.first())?;
            let tensors = stage_tensors(&model, &layers);
            let at: Vec<_> = tensors.iter().map(|t| model.gguf.data_range(t)).collect::<std::result::Result<_, _>>()?;
            let total: u64 = at.iter().map(|a: &(usize, u64, u64)| a.2).sum();
            (at, total)
        };
        if hashes.len() != at.len() {
            return Err(Error::Remote(format!("{} hashes for {} tensors", hashes.len(), at.len())));
        }
        let missing: Vec<usize> = (0..at.len()).filter(|&i| !store.has(at[i], &hashes[i])).collect();
        let bytes: u64 = missing.iter().map(|&i| at[i].2).sum();
        eprintln!(
            "layers {}..{}: {:.2} GiB of weights, {:.2} GiB of them to receive",
            layers.start,
            layers.end,
            sizes as f64 / (1u64 << 30) as f64,
            bytes as f64 / (1u64 << 30) as f64
        );
        conn.begin(Kind::Missing).put_u32(missing.len());
        for &i in &missing {
            conn.put_u32(i);
        }
        conn.send()?;
        for &i in &missing {
            store.fill(at[i], &hashes[i], |write| write(conn.expect(Kind::Data)?.rest()))?;
        }
        let model = Arc::new(Model::open(store.first())?);
        let started = Instant::now();
        let stage = (self.loader)(model, n_ctx, n_slots, layers)?;
        eprintln!("loaded in {:.2?}", started.elapsed());
        self.loaded = Some((key, stage));
        conn.begin(Kind::Ready).send()
    }
}

/// What a message is answered with.
enum Answer {
    None,
    /// The microseconds the step took, and the residual.
    Hidden(u64, Vec<f32>),
    Position(usize),
}

/// Evaluate what the other end asks for until it goes away.
fn steps(conn: &mut Conn, stage: &mut dyn FrontStage) -> End {
    loop {
        let answer = match conn.recv() {
            Ok((kind, body)) => handle(kind, body, stage),
            Err(_) => return End::Gone,
        };
        let sent = match answer {
            Ok(Answer::None) => Ok(()),
            Ok(Answer::Hidden(micros, hidden)) => {
                conn.begin(Kind::Hidden).put_u64(micros).put_raw(bytemuck::cast_slice(&hidden)).send()
            }
            Ok(Answer::Position(at)) => conn.begin(Kind::Position).put_u32(at).send(),
            Err(e) => return End::Failed(e),
        };
        if sent.is_err() {
            return End::Gone;
        }
    }
}

fn handle(kind: Kind, mut r: Reader<'_>, stage: &mut dyn FrontStage) -> Result<Answer> {
    match kind {
        Kind::Step => {
            let (items, input) = r.step()?;
            if let Some(i) = items.iter().find(|i| stage.n_past(i.slot) != i.n_past) {
                return Err(Error::Remote(format!(
                    "slot {} holds {} positions here and {} at the other end",
                    i.slot,
                    stage.n_past(i.slot),
                    i.n_past
                )));
            }
            let work: Vec<_> = items.iter().map(|i| i.work()).collect();
            let started = Instant::now();
            let hidden = stage.forward(&work, input.as_deref())?;
            Ok(Answer::Hidden(started.elapsed().as_micros() as u64, hidden))
        }
        Kind::Truncate => {
            let (slot, n, reply) = (r.u32()?, r.u32()?, r.u32()?);
            stage.truncate(slot, n);
            Ok(if reply == 0 { Answer::None } else { Answer::Position(stage.n_past(slot)) })
        }
        Kind::Checkpoint => {
            stage.checkpoint(r.u32()?);
            Ok(Answer::None)
        }
        Kind::Forget => {
            let (slot, n) = (r.u32()?, r.u32()?);
            stage.forget_branches(slot, &r.u32s(n)?);
            Ok(Answer::None)
        }
        other => Err(Error::Remote(format!("malformed message: {other:?} out of turn"))),
    }
}

/// [`steps`] for the tests of the other end.
#[cfg(test)]
pub(super) fn serve_stage(mut conn: Conn, stage: &mut dyn FrontStage) {
    if let End::Failed(e) = steps(&mut conn, stage) {
        let _ = conn.send_error(&e.to_string());
    }
}
