//! GGUF container: header, metadata, tensor table and memory-mapped tensor data.
//!
//! Layout (all little-endian):
//! `magic "GGUF" | version u32 | n_tensors u64 | n_kv u64 | kv pairs | tensor infos | pad | data`.

mod types;

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::{Mmap, UncheckedAdvice};

pub use types::{Array, GgmlType, Value};

const MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: u64 = 32;
/// Upper bound on a tensor's rank; GGML itself supports 4.
const MAX_DIMS: u32 = 8;

#[derive(Debug, thiserror::Error)]
pub enum GgufError {
    #[error("{path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("not a GGUF file (bad magic)")]
    BadMagic,
    #[error("unsupported GGUF version {0} (supported: 2, 3)")]
    UnsupportedVersion(u32),
    #[error("file is truncated or corrupt at byte {offset}: {what}")]
    Corrupt { offset: usize, what: String },
    #[error("metadata key `{0}` is missing")]
    MissingKey(String),
    #[error("metadata key `{key}` has type {found}, expected {expected}")]
    WrongType {
        key: String,
        found: &'static str,
        expected: &'static str,
    },
    #[error("tensor `{0}` is missing")]
    MissingTensor(String),
    #[error("split file set is inconsistent: {0}")]
    Split(String),
}

type Result<T> = std::result::Result<T, GgufError>;

/// One entry of the tensor table.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// Dimensions in GGML order: innermost (fastest-varying) first. A linear layer's weight is
    /// `[n_in, n_out]`, stored as `n_out` rows of `n_in` elements.
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    /// Offset relative to the start of the data section of its file.
    pub offset: u64,
    /// Index of the file (shard) holding the data.
    pub file: usize,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }

    pub fn byte_size(&self) -> Option<u64> {
        self.ty.byte_size(self.n_elements())
    }
}

struct Shard {
    path: PathBuf,
    mmap: Mmap,
    data_start: usize,
}

/// An opened GGUF model: one file, or all shards of a split file set.
pub struct Gguf {
    pub version: u32,
    metadata: Vec<(String, Value)>,
    meta_index: HashMap<String, usize>,
    tensors: Vec<TensorInfo>,
    tensor_index: HashMap<String, usize>,
    shards: Vec<Shard>,
}

struct Parsed {
    version: u32,
    metadata: Vec<(String, Value)>,
    tensors: Vec<TensorInfo>,
    data_start: usize,
}

impl Gguf {
    /// Open a GGUF file. If it is the first shard of a split set (`split.count > 1`), the
    /// sibling shards are opened too and their tensors merged.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let (mmap, first) = map_and_parse(path, 0)?;

        let split_count = find(&first.metadata, "split.count")
            .and_then(Value::as_u64)
            .unwrap_or(1);
        let mut shards = vec![Shard {
            path: path.to_path_buf(),
            mmap,
            data_start: first.data_start,
        }];
        let mut tensors = first.tensors;

        if split_count > 1 {
            let split_no = find(&first.metadata, "split.no")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            if split_no != 0 {
                return Err(GgufError::Split(format!(
                    "{} is shard {} of {}; open the first shard",
                    path.display(),
                    split_no + 1,
                    split_count
                )));
            }
            for no in 1..split_count {
                let shard_path = sibling_shard(path, no, split_count)?;
                let (mmap, parsed) = map_and_parse(&shard_path, no as usize)?;
                shards.push(Shard {
                    path: shard_path,
                    mmap,
                    data_start: parsed.data_start,
                });
                tensors.extend(parsed.tensors);
            }
        }

        let meta_index = first
            .metadata
            .iter()
            .enumerate()
            .map(|(i, (k, _))| (k.clone(), i))
            .collect();
        let tensor_index = tensors
            .iter()
            .enumerate()
            .map(|(i, t)| (t.name.clone(), i))
            .collect();

        let gguf = Self {
            version: first.version,
            metadata: first.metadata,
            meta_index,
            tensors,
            tensor_index,
            shards,
        };
        gguf.check_tensor_bounds()?;
        Ok(gguf)
    }

    fn check_tensor_bounds(&self) -> Result<()> {
        for t in &self.tensors {
            // Unknown types have no known size; they fail later, when their data is requested.
            let Some(size) = t.byte_size() else { continue };
            let shard = &self.shards[t.file];
            let end = (shard.data_start as u64)
                .checked_add(t.offset)
                .and_then(|s| s.checked_add(size));
            if end.is_none_or(|end| end > shard.mmap.len() as u64) {
                return Err(GgufError::Corrupt {
                    offset: shard.mmap.len(),
                    what: format!(
                        "tensor `{}` ({} bytes at data offset {}) extends past the end of {}",
                        t.name,
                        size,
                        t.offset,
                        shard.path.display()
                    ),
                });
            }
        }
        Ok(())
    }

    /// Paths of all files backing this model.
    pub fn paths(&self) -> impl Iterator<Item = &Path> {
        self.shards.iter().map(|s| s.path.as_path())
    }

    /// Metadata in file order.
    pub fn metadata(&self) -> &[(String, Value)] {
        &self.metadata
    }

    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.meta_index.get(key).map(|&i| &self.metadata[i].1)
    }

    fn require(&self, key: &str) -> Result<&Value> {
        self.get(key)
            .ok_or_else(|| GgufError::MissingKey(key.to_string()))
    }

    fn typed<'a, T>(
        &'a self,
        key: &str,
        expected: &'static str,
        f: impl FnOnce(&'a Value) -> Option<T>,
    ) -> Result<T> {
        let v = self.require(key)?;
        f(v).ok_or_else(|| GgufError::WrongType {
            key: key.to_string(),
            found: v.type_name(),
            expected,
        })
    }

    pub fn str(&self, key: &str) -> Result<&str> {
        self.typed(key, "str", Value::as_str)
    }

    pub fn u64(&self, key: &str) -> Result<u64> {
        self.typed(key, "unsigned integer", Value::as_u64)
    }

    pub fn u32(&self, key: &str) -> Result<u32> {
        self.typed(key, "u32", |v| {
            v.as_u64().and_then(|v| u32::try_from(v).ok())
        })
    }

    pub fn f32(&self, key: &str) -> Result<f32> {
        self.typed(key, "number", |v| v.as_f64().map(|v| v as f32))
    }

    pub fn bool(&self, key: &str) -> Result<bool> {
        self.typed(key, "bool", Value::as_bool)
    }

    pub fn array(&self, key: &str) -> Result<&Array> {
        self.typed(key, "array", Value::as_array)
    }

    pub fn strings(&self, key: &str) -> Result<&[String]> {
        self.typed(key, "array of str", |v| match v {
            Value::Array(Array::String(s)) => Some(s.as_slice()),
            _ => None,
        })
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index.get(name).map(|&i| &self.tensors[i])
    }

    pub fn require_tensor(&self, name: &str) -> Result<&TensorInfo> {
        self.tensor(name)
            .ok_or_else(|| GgufError::MissingTensor(name.to_string()))
    }

    /// Every file's bytes before its tensor data, and its length.
    pub fn headers(&self) -> impl Iterator<Item = (&[u8], u64)> {
        self.shards.iter().map(|s| (&s.mmap[..s.data_start.min(s.mmap.len())], s.mmap.len() as u64))
    }

    /// Where the data of a tensor is: the file, the offset in it, and the size.
    pub fn data_range(&self, info: &TensorInfo) -> Result<(usize, u64, u64)> {
        let size = self.tensor_data(info)?.len() as u64;
        Ok((info.file, self.shards[info.file].data_start as u64 + info.offset, size))
    }

    /// Raw bytes of a tensor, straight from the memory map.
    pub fn tensor_data(&self, info: &TensorInfo) -> Result<&[u8]> {
        let shard = &self.shards[info.file];
        let size = info.byte_size().ok_or_else(|| GgufError::Corrupt {
            offset: shard.data_start,
            what: format!(
                "tensor `{}` has unsupported type {} or a shape that is not a whole number of blocks",
                info.name, info.ty
            ),
        })?;
        // Bounds were validated in `open`.
        let start = shard.data_start + info.offset as usize;
        Ok(&shard.mmap[start..start + size as usize])
    }

    /// Tell the system that a tensor's data will not be read again soon, so that it is the
    /// first to go when memory is short. Reading it still works.
    pub fn release(&self, info: &TensorInfo) {
        let Some(size) = info.byte_size() else { return };
        let shard = &self.shards[info.file];
        // SAFETY: the map is a shared one of a file and never written, so that dropped pages
        // come back from the file with the same contents.
        let _ = unsafe {
            shard.mmap.unchecked_advise_range(UncheckedAdvice::DontNeed, shard.data_start + info.offset as usize, size as usize)
        };
    }
}

fn find<'a>(metadata: &'a [(String, Value)], key: &str) -> Option<&'a Value> {
    metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

/// `foo-00001-of-00003.gguf` -> path of shard `no` (zero-based).
fn sibling_shard(first: &Path, no: u64, count: u64) -> Result<PathBuf> {
    let name = first
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| GgufError::Split("file name is not valid UTF-8".into()))?;
    let suffix = format!("-{:05}-of-{:05}.gguf", 1, count);
    let stem = name.strip_suffix(&suffix).ok_or_else(|| {
        GgufError::Split(format!(
            "{name} declares {count} shards but is not named `<name>{suffix}`"
        ))
    })?;
    Ok(first.with_file_name(format!("{stem}-{:05}-of-{:05}.gguf", no + 1, count)))
}

fn map_and_parse(path: &Path, file: usize) -> Result<(Mmap, Parsed)> {
    let io = |source| GgufError::Io {
        path: path.to_path_buf(),
        source,
    };
    let f = File::open(path).map_err(io)?;
    // SAFETY: the map is read-only and private to this process. As with any mmap, the bytes
    // can change if another process truncates or rewrites the file while it is open; model
    // files are treated as immutable for the lifetime of the runtime.
    let mmap = unsafe { Mmap::map(&f) }.map_err(io)?;
    let parsed = parse(&mmap, file)?;
    Ok((mmap, parsed))
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
    version: u32,
}

impl<'a> Reader<'a> {
    fn corrupt<T>(&self, what: impl Into<String>) -> Result<T> {
        Err(GgufError::Corrupt {
            offset: self.pos,
            what: what.into(),
        })
    }

    fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        match self.pos.checked_add(n).and_then(|end| self.buf.get(self.pos..end)) {
            Some(s) => {
                self.pos += n;
                Ok(s)
            }
            None => self.corrupt(format!("need {n} more bytes")),
        }
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.bytes(N)?.try_into().expect("length checked"))
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.array::<1>()?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.array()?))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    /// Lengths and counts are u64 in v3 and u32 in v2... except v2 already moved to u64;
    /// only v1 used u32. Kept as a single place to change.
    fn len(&mut self) -> Result<usize> {
        let n = self.u64()?;
        // Any count larger than the remaining bytes is certainly corrupt; this also guards
        // every `Vec::with_capacity` below against absurd allocations.
        if n > (self.buf.len() - self.pos) as u64 {
            return self.corrupt(format!("length {n} exceeds remaining file size"));
        }
        Ok(n as usize)
    }

    fn string(&mut self) -> Result<String> {
        let n = self.len()?;
        let bytes = self.bytes(n)?;
        // Token tables can legitimately contain byte sequences that are not valid UTF-8.
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn value(&mut self, ty: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.u8()? as i8),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.u16()? as i16),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_bits(self.u32()?)),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::String(self.string()?),
            9 => Value::Array(self.array_value(0)?),
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_bits(self.u64()?)),
            other => return self.corrupt(format!("unknown metadata value type {other}")),
        })
    }

    fn array_value(&mut self, depth: u32) -> Result<Array> {
        if depth > 4 {
            return self.corrupt("metadata arrays nested too deeply");
        }
        let ty = self.u32()?;
        let n = self.len()?;

        macro_rules! fixed {
            ($variant:ident, $t:ty) => {{
                const W: usize = size_of::<$t>();
                let Some(total) = n.checked_mul(W) else {
                    return self.corrupt("array byte size overflows");
                };
                let raw = self.bytes(total)?;
                Array::$variant(
                    raw.chunks_exact(W)
                        .map(|c| <$t>::from_le_bytes(c.try_into().expect("chunk width")))
                        .collect(),
                )
            }};
        }

        Ok(match ty {
            0 => Array::U8(self.bytes(n)?.to_vec()),
            1 => fixed!(I8, i8),
            2 => fixed!(U16, u16),
            3 => fixed!(I16, i16),
            4 => fixed!(U32, u32),
            5 => fixed!(I32, i32),
            6 => fixed!(F32, f32),
            7 => Array::Bool(self.bytes(n)?.iter().map(|&b| b != 0).collect()),
            8 => {
                let mut v = Vec::with_capacity(n.min(1 << 20));
                for _ in 0..n {
                    v.push(self.string()?);
                }
                Array::String(v)
            }
            9 => {
                let mut v = Vec::with_capacity(n.min(1 << 10));
                for _ in 0..n {
                    v.push(self.array_value(depth + 1)?);
                }
                Array::Nested(v)
            }
            10 => fixed!(U64, u64),
            11 => fixed!(I64, i64),
            12 => fixed!(F64, f64),
            other => return self.corrupt(format!("unknown metadata array element type {other}")),
        })
    }
}

fn parse(buf: &[u8], file: usize) -> Result<Parsed> {
    let mut r = Reader {
        buf,
        pos: 0,
        version: 0,
    };
    if r.bytes(4).ok() != Some(MAGIC.as_slice()) {
        return Err(GgufError::BadMagic);
    }
    r.version = r.u32()?;
    if !(2..=3).contains(&r.version) {
        return Err(GgufError::UnsupportedVersion(r.version));
    }
    let n_tensors = r.len()?;
    let n_kv = r.len()?;

    let mut metadata = Vec::with_capacity(n_kv.min(1 << 16));
    for _ in 0..n_kv {
        let key = r.string()?;
        let ty = r.u32()?;
        let value = r.value(ty)?;
        metadata.push((key, value));
    }

    let mut tensors = Vec::with_capacity(n_tensors.min(1 << 16));
    for _ in 0..n_tensors {
        let name = r.string()?;
        let n_dims = r.u32()?;
        if n_dims > MAX_DIMS {
            return r.corrupt(format!("tensor `{name}` has {n_dims} dimensions"));
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        let mut n_elements = 1u64;
        for _ in 0..n_dims {
            let d = r.u64()?;
            n_elements = match n_elements.checked_mul(d) {
                Some(n) => n,
                None => return r.corrupt(format!("tensor `{name}` element count overflows")),
            };
            dims.push(d);
        }
        let ty = GgmlType::from_id(r.u32()?);
        let offset = r.u64()?;
        tensors.push(TensorInfo {
            name,
            dims,
            ty,
            offset,
            file,
        });
    }

    let alignment = match find(&metadata, "general.alignment").and_then(Value::as_u64) {
        Some(0) => return r.corrupt("general.alignment is zero"),
        Some(a) => a,
        None => DEFAULT_ALIGNMENT,
    };
    let data_start = (r.pos as u64).div_ceil(alignment) * alignment;
    // A file with no tensor data may end right after the header, before the padding.
    let data_start = (data_start as usize).min(buf.len().max(r.pos));

    Ok(Parsed {
        version: r.version,
        metadata,
        tensors,
        data_start,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_str(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }

    /// A tiny hand-built v3 file: two KVs and one F32 tensor of 4 elements.
    fn sample() -> Vec<u8> {
        let mut b = Vec::new();
        b.extend(MAGIC);
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes()); // tensors
        b.extend(2u64.to_le_bytes()); // kvs
        put_str(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        put_str(&mut b, "test");
        put_str(&mut b, "test.dims");
        b.extend(9u32.to_le_bytes());
        b.extend(4u32.to_le_bytes()); // u32 elements
        b.extend(3u64.to_le_bytes());
        for v in [7u32, 8, 9] {
            b.extend(v.to_le_bytes());
        }
        put_str(&mut b, "w");
        b.extend(2u32.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        b.extend(0u32.to_le_bytes()); // F32
        b.extend(0u64.to_le_bytes()); // offset
        while b.len() % 32 != 0 {
            b.push(0);
        }
        for v in [1.0f32, 2.0, 3.0, 4.0] {
            b.extend(v.to_le_bytes());
        }
        b
    }

    #[test]
    fn parses_header_metadata_and_tensors() {
        let buf = sample();
        let p = parse(&buf, 0).unwrap();
        assert_eq!(p.version, 3);
        assert_eq!(
            find(&p.metadata, "general.architecture").unwrap().as_str(),
            Some("test")
        );
        assert_eq!(
            find(&p.metadata, "test.dims"),
            Some(&Value::Array(Array::U32(vec![7, 8, 9])))
        );
        assert_eq!(p.tensors.len(), 1);
        let t = &p.tensors[0];
        assert_eq!((t.name.as_str(), t.dims.as_slice(), t.ty), ("w", &[2, 2][..], GgmlType::F32));
        assert_eq!(p.data_start % 32, 0);
        assert_eq!(buf.len() - p.data_start, 16);
    }

    #[test]
    fn rejects_bad_magic_and_truncation() {
        assert!(matches!(parse(b"GGML\x03\0\0\0", 0), Err(GgufError::BadMagic)));
        let buf = sample();
        // Every strict prefix that cuts into the header must fail cleanly, never panic.
        for cut in 0..buf.len() - 16 - 20 {
            assert!(parse(&buf[..cut], 0).is_err(), "prefix of {cut} bytes parsed");
        }
    }

    #[test]
    fn rejects_absurd_lengths() {
        let mut b = Vec::new();
        b.extend(MAGIC);
        b.extend(3u32.to_le_bytes());
        b.extend(u64::MAX.to_le_bytes());
        b.extend(u64::MAX.to_le_bytes());
        assert!(matches!(parse(&b, 0), Err(GgufError::Corrupt { .. })));
    }

    #[test]
    fn block_sizes() {
        assert_eq!(GgmlType::Q4K.byte_size(256 * 3), Some(144 * 3));
        assert_eq!(GgmlType::Q6K.byte_size(256), Some(210));
        assert_eq!(GgmlType::Q4K.byte_size(100), None);
        assert_eq!(GgmlType::Unknown(99).byte_size(1), None);
    }

    #[test]
    fn shard_names() {
        let p = Path::new("/m/Model-Q4-00001-of-00002.gguf");
        assert_eq!(
            sibling_shard(p, 1, 2).unwrap(),
            Path::new("/m/Model-Q4-00002-of-00002.gguf")
        );
        assert!(sibling_shard(Path::new("/m/model.gguf"), 1, 2).is_err());
    }
}
