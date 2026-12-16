//! The wire format between a pipeline and its workers.
//!
//! A frame is the length of its body (`u32`), its [`Kind`] (`u8`) and the body; all numbers
//! are little-endian. Frames are written with a single call on a socket without Nagle's
//! delay, so a step costs one packet exchange plus the time its data takes on the wire.

use std::io::{ErrorKind, Read, Write};
use std::net::TcpStream;
use std::time::Duration;

use crate::backend::{BranchToken, Work};
use crate::error::{Error, Result};
use crate::tokenizer::TokenId;

/// Both ends must speak the same version.
pub const VERSION: u32 = 2;
const MAGIC: &[u8] = b"magma-rpc";
/// Longer frames are refused. The longest hold the header of a model file.
const MAX_FRAME: usize = 256 << 20;

#[cfg(target_endian = "big")]
compile_error!("the rpc format is read and written without swapping bytes, on little-endian machines only");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    /// Both ways, first: magic and version; a worker adds its name and video memory.
    Hello = 1,
    /// The layers to load, the headers of the model's files, and the hashes of the tensors.
    Load,
    /// Worker: the tensors it does not have.
    Missing,
    /// A piece of a tensor.
    Data,
    /// Worker: loaded; the video memory in use is not known for every backend.
    Ready,
    /// The work of a step, and the residual to start from.
    Step,
    /// Worker: the time the step took there, and the residual after its layers.
    Hidden,
    /// Cut a slot's cache; answered with `Position` if asked to.
    Truncate,
    Position,
    Checkpoint,
    Forget,
    /// Worker: why it gave up. The connection ends.
    Error,
}

impl Kind {
    fn from_byte(b: u8) -> Option<Self> {
        use Kind::*;
        [Hello, Load, Missing, Data, Ready, Step, Hidden, Truncate, Position, Checkpoint, Forget, Error]
            .into_iter()
            .find(|&k| k as u8 == b)
    }
}

fn io(what: &str) -> impl Fn(std::io::Error) -> Error + '_ {
    move |e| {
        Error::Remote(match e.kind() {
            ErrorKind::UnexpectedEof => format!("{what}: the connection was closed"),
            ErrorKind::WouldBlock | ErrorKind::TimedOut => format!("{what}: no answer in time"),
            _ => format!("{what}: {e}"),
        })
    }
}

fn malformed(what: &str) -> Error {
    Error::Remote(format!("malformed message: {what}"))
}

/// The bytes, whose number is a multiple of four, as numbers; they need not be aligned.
fn numbers<T: bytemuck::Pod>(bytes: &[u8]) -> Vec<T> {
    let mut out = vec![T::zeroed(); bytes.len() / size_of::<T>()];
    bytemuck::cast_slice_mut(&mut out).copy_from_slice(bytes);
    out
}

/// A connection; its buffers are kept from frame to frame.
pub struct Conn {
    stream: TcpStream,
    out: Vec<u8>,
    body: Vec<u8>,
}

impl Conn {
    pub fn new(stream: TcpStream) -> Result<Self> {
        stream.set_nodelay(true).map_err(io("setting up the connection"))?;
        // Notices a peer that vanished without closing the connection, also while idle.
        let keepalive = socket2::TcpKeepalive::new()
            .with_time(Duration::from_secs(30))
            .with_interval(Duration::from_secs(10));
        socket2::SockRef::from(&stream)
            .set_tcp_keepalive(&keepalive)
            .map_err(io("setting up the connection"))?;
        Ok(Self {
            stream,
            out: Vec::new(),
            body: Vec::new(),
        })
    }

    /// How long to wait for a frame, and for the peer to take one; `None` is forever.
    pub fn set_timeout(&self, timeout: Option<Duration>) -> Result<()> {
        self.stream.set_read_timeout(timeout).map_err(io("setting up the connection"))?;
        self.stream.set_write_timeout(timeout).map_err(io("setting up the connection"))
    }

    /// Whether the connection still stands and nothing unasked for has arrived.
    pub fn is_idle(&self) -> bool {
        if self.stream.set_nonblocking(true).is_err() {
            return false;
        }
        let idle = matches!(self.stream.peek(&mut [0]), Err(e) if e.kind() == ErrorKind::WouldBlock);
        self.stream.set_nonblocking(false).is_ok() && idle
    }

    /// Start a frame; add to it with the `put` functions and then [`Conn::send`] it.
    pub fn begin(&mut self, kind: Kind) -> &mut Self {
        self.out.clear();
        self.out.extend_from_slice(&[0, 0, 0, 0, kind as u8]);
        self
    }

    pub fn put_u32(&mut self, v: usize) -> &mut Self {
        // Counts and positions, which fit by far.
        self.out.extend_from_slice(&u32::try_from(v).expect("a number below 2^32").to_le_bytes());
        self
    }

    pub fn put_u64(&mut self, v: u64) -> &mut Self {
        self.out.extend_from_slice(&v.to_le_bytes());
        self
    }

    /// Bytes without their length.
    pub fn put_raw(&mut self, bytes: &[u8]) -> &mut Self {
        self.out.extend_from_slice(bytes);
        self
    }

    /// Bytes after their length.
    pub fn put_bytes(&mut self, bytes: &[u8]) -> &mut Self {
        self.put_u64(bytes.len() as u64).put_raw(bytes)
    }

    pub fn send(&mut self) -> Result<()> {
        let len = self.out.len() - 5;
        if len > MAX_FRAME {
            return Err(Error::Remote(format!("a message of {len} bytes is too long to send")));
        }
        self.out[..4].copy_from_slice(&(len as u32).to_le_bytes());
        self.stream.write_all(&self.out).map_err(io("sending"))
    }

    /// The next frame.
    pub fn recv(&mut self) -> Result<(Kind, Reader<'_>)> {
        let mut head = [0u8; 5];
        self.stream.read_exact(&mut head).map_err(io("receiving"))?;
        let len = u32::from_le_bytes([head[0], head[1], head[2], head[3]]) as usize;
        let kind = Kind::from_byte(head[4]).ok_or_else(|| malformed("unknown kind"))?;
        if len > MAX_FRAME {
            return Err(malformed("too long"));
        }
        self.body.clear();
        // Grows as the bytes arrive: a length alone does not make it allocate.
        let got = (&mut self.stream).take(len as u64).read_to_end(&mut self.body).map_err(io("receiving"))?;
        if got < len {
            return Err(io("receiving")(ErrorKind::UnexpectedEof.into()));
        }
        Ok((kind, Reader { rest: &self.body }))
    }

    /// The next frame, which must be of this kind; the peer's reason if it gave up.
    pub fn expect(&mut self, kind: Kind) -> Result<Reader<'_>> {
        match self.recv()? {
            (k, r) if k == kind => Ok(r),
            (Kind::Error, r) => Err(Error::Remote(String::from_utf8_lossy(r.rest).into_owned())),
            (k, _) => Err(malformed(&format!("{k:?} instead of {kind:?}"))),
        }
    }

    pub fn send_error(&mut self, message: &str) -> Result<()> {
        self.begin(Kind::Error).put_raw(message.as_bytes()).send()
    }

    pub fn begin_hello(&mut self) -> &mut Self {
        self.begin(Kind::Hello).put_raw(MAGIC).put_u32(VERSION as usize)
    }

    /// The peer's greeting, up to what follows the version.
    pub fn expect_hello(&mut self) -> Result<Reader<'_>> {
        let mut r = self.expect(Kind::Hello)?;
        if r.raw(MAGIC.len())? != MAGIC {
            return Err(malformed("not a magma peer"));
        }
        let version = r.u32()?;
        if version != VERSION as usize {
            return Err(Error::Remote(format!(
                "the peer speaks version {version} of the protocol and this build version {VERSION}; use the same build on both machines"
            )));
        }
        Ok(r)
    }

    /// `work` as a `Step`, where `n_past` are the cached positions of each item's slot
    /// before it. The number of logits wanted is not sent: workers give none.
    pub fn send_step(&mut self, work: &[Work<'_>], n_past: &[usize], input: Option<&[f32]>) -> Result<()> {
        self.begin(Kind::Step).put_u32(work.len());
        for (w, &n_past) in work.iter().zip(n_past) {
            self.put_u32(w.slot).put_u32(n_past).put_u32(w.tokens.len());
            // A base is never zero.
            self.put_u32(w.branches.map_or(0, |(base, _)| base));
            self.put_raw(bytemuck::cast_slice(w.tokens));
            for t in w.branches.map_or(&[][..], |(_, tokens)| tokens) {
                self.put_u32(t.branch as usize).put_u32(t.parent as usize).put_u32(t.position);
            }
        }
        self.put_raw(bytemuck::cast_slice(input.unwrap_or(&[])));
        self.send()
    }
}

/// One slot's work as it arrived.
#[derive(Debug, PartialEq)]
pub struct Item {
    pub slot: usize,
    pub n_past: usize,
    pub tokens: Vec<TokenId>,
    pub branches: Option<(usize, Vec<BranchToken>)>,
}

impl Item {
    pub fn work(&self) -> Work<'_> {
        Work {
            slot: self.slot,
            tokens: &self.tokens,
            n_out: 0,
            branches: self.branches.as_ref().map(|(base, tokens)| (*base, &tokens[..])),
        }
    }
}

/// Reads the body of a frame. Every count is checked against the bytes that are there.
pub struct Reader<'a> {
    rest: &'a [u8],
}

impl<'a> Reader<'a> {
    pub fn raw(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.rest.len() {
            return Err(malformed("it ends early"));
        }
        let (bytes, rest) = self.rest.split_at(n);
        self.rest = rest;
        Ok(bytes)
    }

    pub fn u32(&mut self) -> Result<usize> {
        Ok(u32::from_le_bytes(self.raw(4)?.try_into().expect("four bytes")) as usize)
    }

    pub fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.raw(8)?.try_into().expect("eight bytes")))
    }

    pub fn bytes(&mut self) -> Result<&'a [u8]> {
        let n = self.u64()?;
        self.raw(usize::try_from(n).map_err(|_| malformed("it ends early"))?)
    }

    pub fn u32s(&mut self, n: usize) -> Result<Vec<u32>> {
        let bytes = self.raw(n.checked_mul(4).ok_or_else(|| malformed("it ends early"))?)?;
        Ok(numbers(bytes))
    }

    pub fn rest(self) -> &'a [u8] {
        self.rest
    }

    /// The remaining bytes as numbers.
    pub fn f32s(self) -> Result<Vec<f32>> {
        if self.rest.len() % 4 != 0 {
            return Err(malformed("a number is cut off"));
        }
        Ok(numbers(self.rest))
    }

    pub fn end(self) -> Result<()> {
        if self.rest.is_empty() { Ok(()) } else { Err(malformed("it is too long")) }
    }

    /// What [`Conn::send_step`] sent.
    pub fn step(mut self) -> Result<(Vec<Item>, Option<Vec<f32>>)> {
        let n_items = self.u32()?;
        let mut items = Vec::new();
        for _ in 0..n_items {
            let (slot, n_past, n, base) = (self.u32()?, self.u32()?, self.u32()?, self.u32()?);
            let tokens = self.u32s(n)?;
            let branches = if base == 0 {
                None
            } else {
                let fields = self.u32s(n.checked_mul(3).ok_or_else(|| malformed("it ends early"))?)?;
                let branch = |(&token, f): (&TokenId, &[u32])| BranchToken {
                    token,
                    branch: f[0],
                    parent: f[1],
                    position: f[2] as usize,
                };
                Some((base, tokens.iter().zip(fields.chunks_exact(3)).map(branch).collect()))
            };
            items.push(Item {
                slot,
                n_past,
                tokens,
                branches,
            });
        }
        let input = self.f32s()?;
        Ok((items, (!input.is_empty()).then_some(input)))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Two connected ends.
    pub(crate) fn pair() -> (Conn, Conn) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let a = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let b = listener.accept().unwrap().0;
        (Conn::new(a).unwrap(), Conn::new(b).unwrap())
    }

    #[test]
    fn steps_arrive_as_they_were_sent() {
        let (mut a, mut b) = pair();
        let branch = |token, branch, position| BranchToken { token, branch, parent: 0, position };
        let branches = [branch(7, 1, 9), branch(8, 2, 9)];
        let work = [
            Work { slot: 0, tokens: &[1, 2, 3], n_out: 1, branches: None },
            Work { slot: 2, tokens: &[7, 8], n_out: 2, branches: Some((9, &branches)) },
        ];
        a.send_step(&work, &[4, 9], Some(&[0.5, -1.0, f32::MIN_POSITIVE])).unwrap();
        let (items, input) = b.expect(Kind::Step).unwrap().step().unwrap();
        assert_eq!(items[0], Item { slot: 0, n_past: 4, tokens: vec![1, 2, 3], branches: None });
        assert_eq!(items[1], Item { slot: 2, n_past: 9, tokens: vec![7, 8], branches: Some((9, branches.to_vec())) });
        assert_eq!(input, Some(vec![0.5, -1.0, f32::MIN_POSITIVE]));
        a.send_step(&work[..1], &[4], None).unwrap();
        assert_eq!(b.expect(Kind::Step).unwrap().step().unwrap().1, None);
    }

    #[test]
    fn malformed_frames_are_refused() {
        // A count far beyond the bytes that follow.
        let (mut a, mut b) = pair();
        a.begin(Kind::Step).put_u32(1).put_u32(0).put_u32(0).put_u32(u32::MAX as usize).put_u32(0).send().unwrap();
        assert!(b.expect(Kind::Step).unwrap().step().is_err());
        a.begin(Kind::Load).put_u64(u64::MAX).send().unwrap();
        assert!(b.expect(Kind::Load).unwrap().bytes().is_err());
        // A peer's reason is passed on; another kind is an error.
        a.send_error("out of memory").unwrap();
        assert!(b.expect(Kind::Hidden).err().unwrap().to_string().contains("out of memory"));
        a.begin(Kind::Ready).send().unwrap();
        assert!(b.expect(Kind::Hidden).is_err());

        // Too long, of an unknown kind, or cut off.
        for bytes in [&[255, 255, 255, 255, 1][..], &[0, 0, 0, 0, 99], &[9, 0, 0, 0, 1, 5], &[1, 0]] {
            let (a, mut b) = pair();
            (&a.stream).write_all(bytes).unwrap();
            drop(a);
            assert!(b.recv().is_err(), "{bytes:?}");
        }
    }

    #[test]
    fn greetings_check_the_version() {
        let (mut a, mut b) = pair();
        a.begin_hello().put_u64(5).send().unwrap();
        assert_eq!(b.expect_hello().unwrap().u64().unwrap(), 5);
        a.begin(Kind::Hello).put_raw(MAGIC).put_u32(VERSION as usize + 1).send().unwrap();
        assert!(b.expect_hello().err().unwrap().to_string().contains("version"));
    }

    #[test]
    fn a_closed_connection_is_noticed() {
        let (a, b) = pair();
        assert!(b.is_idle());
        drop(a);
        std::thread::sleep(Duration::from_millis(50));
        assert!(!b.is_idle());
    }
}
