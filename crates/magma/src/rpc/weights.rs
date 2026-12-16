//! The weights a worker needs, and where it keeps them.
//!
//! A worker stores what it gets in files laid out like the model's own, with holes where the
//! tensors of other layers are: [`Model::open`] reads them as it reads the originals. They
//! stay on disk, so that the next start only compares hashes.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use crate::gguf::TensorInfo;
use crate::model::Model;

pub type Hash = [u8; 32];

/// The most files of one model.
const MAX_SHARDS: usize = 4096;

pub fn hash(bytes: &[u8]) -> Hash {
    *blake3::Hasher::new().update_rayon(bytes).finalize().as_bytes()
}

/// The tensors that a stage of these layers reads, in an order both ends agree on.
pub fn stage_tensors(model: &Model, layers: &Range<usize>) -> Vec<TensorInfo> {
    let ngrams = model.tensors.layers.get(layers.clone()).is_some_and(|l| l.iter().any(|l| l.ple.is_some()));
    let table = model.tensors.ple_table.as_ref().filter(|_| ngrams).map(|t| t.name.as_str());
    let needed = |name: &str| match name.strip_prefix("blk.") {
        Some(rest) => rest.split('.').next().and_then(|n| n.parse().ok()).is_some_and(|n: usize| layers.contains(&n)),
        None => Some(name) == table || name.starts_with("rope_") || name == "token_embd.weight" && layers.start == 0,
    };
    // Types without a known size are refused when the model is loaded, if it uses them.
    let tensors = model.gguf.tensors().iter();
    tensors.filter(|t| needed(&t.name) && t.byte_size().is_some()).cloned().collect()
}

fn io(path: &Path) -> impl Fn(std::io::Error) -> Error + '_ {
    move |e| Error::Remote(format!("weight cache {}: {e}", path.display()))
}

/// A model's files in a worker's cache.
pub struct Store {
    files: Vec<(PathBuf, File)>,
    /// The hashes of the tensors that are complete, by file and offset, and the list of
    /// them on disk.
    done: HashMap<(usize, u64), Hash>,
    log: File,
    log_path: PathBuf,
}

impl Store {
    /// The files under `root` for a model whose own files have these headers and lengths.
    pub fn open(root: &Path, shards: &[(&[u8], u64)]) -> Result<Self> {
        if shards.is_empty() || shards.len() > MAX_SHARDS || shards.iter().any(|(h, len)| h.len() as u64 > *len) {
            return Err(Error::Remote("the model's files make no sense".into()));
        }
        let mut id = blake3::Hasher::new();
        for (header, len) in shards {
            id.update(&len.to_le_bytes()).update(&(header.len() as u64).to_le_bytes()).update(header);
        }
        let dir = root.join(&id.finalize().to_hex()[..32]);
        std::fs::create_dir_all(&dir).map_err(io(&dir))?;
        let mut files = Vec::with_capacity(shards.len());
        for (i, (header, len)) in shards.iter().enumerate() {
            let path = dir.join(match shards.len() {
                1 => "model.gguf".to_string(),
                n => format!("model-{:05}-of-{n:05}.gguf", i + 1),
            });
            let file = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(&path).map_err(io(&path))?;
            // Without data yet: the file system stores only what is written.
            file.set_len(*len).map_err(io(&path))?;
            file.write_all_at(header, 0).map_err(io(&path))?;
            files.push((path, file));
        }
        let log_path = dir.join("complete");
        let mut done = HashMap::new();
        let text = match std::fs::read_to_string(&log_path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => return Err(io(&log_path)(e)),
        };
        // A line cut off by a crash has no valid hash and counts for nothing.
        for line in text.lines() {
            let mut fields = line.split(' ');
            let (Some(file), Some(offset), Some(hex)) = (fields.next(), fields.next(), fields.next()) else { continue };
            let (Ok(file), Ok(offset)) = (file.parse(), offset.parse()) else { continue };
            match blake3::Hash::from_hex(hex) {
                Ok(h) => done.insert((file, offset), *h.as_bytes()),
                Err(_) => done.remove(&(file, offset)),
            };
        }
        let mut log = OpenOptions::new().append(true).create(true).open(&log_path).map_err(io(&log_path))?;
        if !text.is_empty() && !text.ends_with('\n') {
            log.write_all(b"\n").map_err(io(&log_path))?;
        }
        Ok(Self {
            files,
            done,
            log,
            log_path,
        })
    }

    /// The file to open the model from.
    pub fn first(&self) -> &Path {
        &self.files[0].0
    }

    pub fn has(&self, (file, offset, _): (usize, u64, u64), hash: &Hash) -> bool {
        self.done.get(&(file, offset)) == Some(hash)
    }

    fn note(&mut self, file: usize, offset: u64, hash: Option<Hash>) -> Result<()> {
        let hex = hash.map_or("-".to_string(), |h| blake3::Hash::from_bytes(h).to_hex().to_string());
        let written = self.log.write_all(format!("{file} {offset} {hex}\n").as_bytes()).and_then(|()| self.log.sync_data());
        written.map_err(io(&self.log_path))?;
        match hash {
            Some(h) => self.done.insert((file, offset), h),
            None => self.done.remove(&(file, offset)),
        };
        Ok(())
    }

    /// Write a tensor from the pieces that `next` gives in turn, and check it.
    pub fn fill(&mut self, at: (usize, u64, u64), expected: &Hash, mut next: impl FnMut(&mut dyn FnMut(&[u8]) -> Result<()>) -> Result<()>) -> Result<()> {
        let (file, offset, size) = at;
        // What was there is of no use from here on, also if this is interrupted.
        if self.done.contains_key(&(file, offset)) {
            self.note(file, offset, None)?;
        }
        let mut hasher = blake3::Hasher::new();
        let mut written = 0u64;
        while written < size {
            let (path, f) = &self.files[file];
            next(&mut |piece| {
                if piece.is_empty() || piece.len() as u64 > size - written {
                    return Err(Error::Remote("a piece of a tensor has the wrong size".into()));
                }
                f.write_all_at(piece, offset + written).map_err(io(path))?;
                hasher.update(piece);
                written += piece.len() as u64;
                Ok(())
            })?;
        }
        if hasher.finalize().as_bytes() != expected {
            return Err(Error::Remote("a tensor arrived damaged".into()));
        }
        let (path, f) = &self.files[file];
        f.sync_data().map_err(io(path))?;
        self.note(file, offset, Some(*expected))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill(store: &mut Store, at: (usize, u64, u64), data: &[u8], hash: Hash) -> Result<()> {
        let mut pieces = data.chunks(3);
        store.fill(at, &hash, |write| match pieces.next() {
            Some(p) => write(p),
            None => Err(Error::Remote("gone".into())),
        })
    }

    #[test]
    fn a_store_keeps_what_is_complete() {
        let root = std::env::temp_dir().join(format!("magma-store-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let shards = [(&b"first"[..], 100u64), (&b"second"[..], 50)];
        let (a, b) = ((0, 10, 7), (1, 20, 5));
        {
            let mut s = Store::open(&root, &shards).unwrap();
            assert!(s.first().ends_with("model-00001-of-00002.gguf"));
            fill(&mut s, a, b"tensor1", hash(b"tensor1")).unwrap();
            assert!(s.has(a, &hash(b"tensor1")) && !s.has(a, &hash(b"another")));
            // Cut off, damaged, or of the wrong size: not complete.
            assert!(fill(&mut s, b, b"abc", hash(b"abcde")).is_err());
            assert!(fill(&mut s, b, b"abcdX", hash(b"abcde")).is_err());
            assert!(fill(&mut s, b, b"abcdef", hash(b"abcdef")).is_err());
            assert!(!s.has(b, &hash(b"abcde")));
        }
        // The next start finds the first one; a line cut off by a crash does no harm.
        std::fs::OpenOptions::new().append(true).open(root.join(dir(&root)).join("complete")).unwrap().write_all(b"1 20 ab").unwrap();
        let mut s = Store::open(&root, &shards).unwrap();
        assert!(s.has(a, &hash(b"tensor1")) && !s.has(b, &hash(b"abcde")));
        fill(&mut s, b, b"abcde", hash(b"abcde")).unwrap();
        // Other contents in the same place replace it, and an interruption leaves neither.
        assert!(fill(&mut s, a, b"ten", hash(b"tensor2")).is_err());
        let s = Store::open(&root, &shards).unwrap();
        assert!(s.has(b, &hash(b"abcde")) && !s.has(a, &hash(b"tensor1")) && !s.has(a, &hash(b"tensor2")));
        let bytes = std::fs::read(&s.files[1].0).unwrap();
        assert_eq!((bytes.len(), &bytes[..6], &bytes[20..25]), (50, &b"second"[..], &b"abcde"[..]));

        assert!(Store::open(&root, &[]).is_err());
        assert!(Store::open(&root, &[(b"long", 3)]).is_err());
        std::fs::remove_dir_all(&root).unwrap();
    }

    fn dir(root: &Path) -> PathBuf {
        std::fs::read_dir(root).unwrap().next().unwrap().unwrap().path()
    }
}
