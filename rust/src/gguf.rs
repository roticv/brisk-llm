//! GGUF parsing: the header, the metadata and the tensor index of a model
//! file, every read bounds-checked. Values and tensor data borrow the file's
//! bytes; arrays are left encoded until asked for (a vocabulary has over 100k
//! strings).

use std::collections::HashMap;
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "gguf: {}", self.0)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

fn fail<T>(what: impl Into<String>) -> Result<T> {
    Err(Error(what.into()))
}

const MAGIC: u32 = 0x4655_4747; // "GGUF"
const DEFAULT_ALIGNMENT: u32 = 32;
const MAX_DIMS: u32 = 4;
// Smallest possible encodings, used to reject absurd counts before reserving.
const MIN_KEY_VALUE_BYTES: usize = 8 + 4;
const MIN_TENSOR_INFO_BYTES: usize = 8 + 4 + 4 + 8;

/// Metadata value types, numbered as in the GGUF specification.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Type {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    U64 = 10,
    I64 = 11,
    F64 = 12,
}

impl Type {
    fn from_raw(raw: u32) -> Result<Type> {
        Ok(match raw {
            0 => Type::U8,
            1 => Type::I8,
            2 => Type::U16,
            3 => Type::I16,
            4 => Type::U32,
            5 => Type::I32,
            6 => Type::F32,
            7 => Type::Bool,
            8 => Type::String,
            9 => Type::Array,
            10 => Type::U64,
            11 => Type::I64,
            12 => Type::F64,
            _ => return fail(format!("unknown metadata type {raw}")),
        })
    }

    /// Byte size of a fixed-width type; 0 for String and Array.
    fn scalar_size(self) -> u64 {
        match self {
            Type::U8 | Type::I8 | Type::Bool => 1,
            Type::U16 | Type::I16 => 2,
            Type::U32 | Type::I32 | Type::F32 => 4,
            Type::U64 | Type::I64 | Type::F64 => 8,
            Type::String | Type::Array => 0,
        }
    }
}

/// An array value, left encoded in the file.
#[derive(Debug, Clone, Copy)]
pub struct Array<'a> {
    pub elem_type: Type,
    pub count: u64,
    /// The encoded elements, already bounds-checked.
    pub data: &'a [u8],
}

/// A fixed-width element type an array can be decoded to.
pub trait Scalar: Copy {
    const TYPE: Type;
    fn from_le(bytes: &[u8]) -> Self;
}

macro_rules! scalar {
    ($t:ty, $variant:ident) => {
        impl Scalar for $t {
            const TYPE: Type = Type::$variant;
            fn from_le(bytes: &[u8]) -> Self {
                <$t>::from_le_bytes(bytes.try_into().expect("element width"))
            }
        }
    };
}
scalar!(u8, U8);
scalar!(i8, I8);
scalar!(u16, U16);
scalar!(i16, I16);
scalar!(u32, U32);
scalar!(i32, I32);
scalar!(f32, F32);
scalar!(u64, U64);
scalar!(i64, I64);
scalar!(f64, F64);

impl<'a> Array<'a> {
    /// The strings of a string array, as byte slices of the file.
    pub fn strings(&self) -> Result<Vec<&'a [u8]>> {
        if self.elem_type != Type::String {
            return fail("array does not hold strings");
        }
        let mut r = Reader::new(self.data);
        let mut out = Vec::with_capacity(usize::try_from(self.count).unwrap_or(0).min(self.data.len() / 8));
        for _ in 0..self.count {
            out.push(r.string()?);
        }
        Ok(out)
    }

    /// The elements of a fixed-width array; the type must match exactly.
    pub fn values<T: Scalar>(&self) -> Result<Vec<T>> {
        if self.elem_type != T::TYPE {
            return fail("array element type mismatch");
        }
        let width = T::TYPE.scalar_size() as usize;
        Ok(self.data.chunks_exact(width).map(T::from_le).collect())
    }
}

#[derive(Debug, Clone, Copy)]
pub enum Value<'a> {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(&'a [u8]),
    Array(Array<'a>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value<'_> {
    pub fn kind(&self) -> Type {
        match self {
            Value::U8(_) => Type::U8,
            Value::I8(_) => Type::I8,
            Value::U16(_) => Type::U16,
            Value::I16(_) => Type::I16,
            Value::U32(_) => Type::U32,
            Value::I32(_) => Type::I32,
            Value::F32(_) => Type::F32,
            Value::Bool(_) => Type::Bool,
            Value::String(_) => Type::String,
            Value::Array(_) => Type::Array,
            Value::U64(_) => Type::U64,
            Value::I64(_) => Type::I64,
            Value::F64(_) => Type::F64,
        }
    }
}

/// A tensor's entry in the index.
#[derive(Debug, Clone)]
pub struct Tensor<'a> {
    pub name: &'a [u8],
    /// ggml order: innermost dimension first.
    pub dims: Vec<u64>,
    /// ggml's type number (kept raw: types brisk does not know still list).
    pub kind: u32,
    /// Relative to the start of the tensor data section.
    pub offset: u64,
    /// The tensor's bytes; empty when the type is unknown to brisk.
    pub data: &'a [u8],
}

impl Tensor<'_> {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product() // parse() already rejected overflow
    }
}

/// Elements and bytes per storage block of a ggml type, as ggml's type traits.
pub fn block_layout(kind: u32) -> Option<(u64, u64)> {
    Some(match kind {
        0 => (1, 4),      // F32
        1 => (1, 2),      // F16
        30 => (1, 2),     // BF16
        28 => (1, 8),     // F64
        24 => (1, 1),     // I8
        25 => (1, 2),     // I16
        26 => (1, 4),     // I32
        27 => (1, 8),     // I64
        2 => (32, 18),    // Q4_0
        3 => (32, 20),    // Q4_1
        6 => (32, 22),    // Q5_0
        7 => (32, 24),    // Q5_1
        8 => (32, 34),    // Q8_0
        9 => (32, 36),    // Q8_1
        10 => (256, 84),  // Q2_K
        11 => (256, 110), // Q3_K
        12 => (256, 144), // Q4_K
        13 => (256, 176), // Q5_K
        14 => (256, 210), // Q6_K
        15 => (256, 292), // Q8_K
        20 => (32, 18),   // IQ4_NL
        34 => (256, 54),  // TQ1_0
        35 => (256, 66),  // TQ2_0
        40 => (64, 36),   // NVFP4
        _ => return None,
    })
}

/// A ggml tensor type's name ("unknown" for a type brisk does not recognise).
pub fn tensor_type_name(kind: u32) -> &'static str {
    match kind {
        0 => "F32",
        1 => "F16",
        30 => "BF16",
        28 => "F64",
        24 => "I8",
        25 => "I16",
        26 => "I32",
        27 => "I64",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        34 => "TQ1_0",
        35 => "TQ2_0",
        20 => "IQ4_NL",
        40 => "NVFP4",
        _ => "unknown",
    }
}

/// A metadata type's name.
pub fn type_name(kind: Type) -> &'static str {
    match kind {
        Type::U8 => "u8",
        Type::I8 => "i8",
        Type::U16 => "u16",
        Type::I16 => "i16",
        Type::U32 => "u32",
        Type::I32 => "i32",
        Type::F32 => "f32",
        Type::Bool => "bool",
        Type::String => "string",
        Type::Array => "array",
        Type::U64 => "u64",
        Type::I64 => "i64",
        Type::F64 => "f64",
    }
}

/// Bounds-checked cursor over the file's bytes.
#[derive(Clone)]
struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Reader { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    fn take(&mut self, n: u64) -> Result<&'a [u8]> {
        match usize::try_from(n) {
            Ok(n) if n <= self.remaining() => {
                let out = &self.buf[self.pos..self.pos + n];
                self.pos += n;
                Ok(out)
            }
            _ => fail("unexpected end of file"),
        }
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.take(N as u64)?.try_into().expect("N bytes"))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn string(&mut self) -> Result<&'a [u8]> {
        let len = self.u64()?;
        self.take(len)
    }

    fn kind(&mut self) -> Result<Type> {
        Type::from_raw(self.u32()?)
    }

    fn array_value(&mut self) -> Result<Array<'a>> {
        let elem_type = self.kind()?;
        let count = self.u64()?;
        if elem_type == Type::Array {
            return fail("nested arrays are not supported");
        }
        if elem_type == Type::String {
            let mut scan = self.clone();
            for _ in 0..count {
                scan.string()?;
            }
            let data = self.take((scan.pos - self.pos) as u64)?;
            return Ok(Array { elem_type, count, data });
        }
        let Some(bytes) = count.checked_mul(elem_type.scalar_size()) else {
            return fail("array size overflows");
        };
        let data = self.take(bytes)?;
        Ok(Array { elem_type, count, data })
    }

    fn value(&mut self, kind: Type) -> Result<Value<'a>> {
        Ok(match kind {
            Type::U8 => Value::U8(self.array::<1>()?[0]),
            Type::I8 => Value::I8(i8::from_le_bytes(self.array()?)),
            Type::U16 => Value::U16(u16::from_le_bytes(self.array()?)),
            Type::I16 => Value::I16(i16::from_le_bytes(self.array()?)),
            Type::U32 => Value::U32(self.u32()?),
            Type::I32 => Value::I32(i32::from_le_bytes(self.array()?)),
            Type::F32 => Value::F32(f32::from_le_bytes(self.array()?)),
            Type::Bool => Value::Bool(self.array::<1>()?[0] != 0),
            Type::String => Value::String(self.string()?),
            Type::Array => Value::Array(self.array_value()?),
            Type::U64 => Value::U64(self.u64()?),
            Type::I64 => Value::I64(i64::from_le_bytes(self.array()?)),
            Type::F64 => Value::F64(f64::from_le_bytes(self.array()?)),
        })
    }
}

/// A parsed GGUF file, borrowing its bytes.
#[derive(Debug, Clone)]
pub struct Gguf<'a> {
    pub version: u32,
    pub metadata: Vec<(&'a [u8], Value<'a>)>,
    pub tensors: Vec<Tensor<'a>>,
    metadata_index: HashMap<&'a [u8], usize>,
    tensor_index: HashMap<&'a [u8], usize>,
}

fn lossy(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

impl<'a> Gguf<'a> {
    /// Parses the header, metadata and tensor index. Never reads outside `bytes`.
    pub fn parse(bytes: &'a [u8]) -> Result<Gguf<'a>> {
        let mut r = Reader::new(bytes);
        if r.u32()? != MAGIC {
            return fail("bad magic, not a GGUF file");
        }
        let version = r.u32()?;
        if version != 2 && version != 3 {
            return fail(format!("unsupported version {version}"));
        }
        let tensor_count = r.u64()?;
        let kv_count = r.u64()?;
        if kv_count > (r.remaining() / MIN_KEY_VALUE_BYTES) as u64 {
            return fail("metadata count exceeds file size");
        }
        if tensor_count > (r.remaining() / MIN_TENSOR_INFO_BYTES) as u64 {
            return fail("tensor count exceeds file size");
        }

        let mut file = Gguf {
            version,
            metadata: Vec::with_capacity(kv_count as usize),
            tensors: Vec::with_capacity(tensor_count as usize),
            metadata_index: HashMap::with_capacity(kv_count as usize),
            tensor_index: HashMap::with_capacity(tensor_count as usize),
        };
        for _ in 0..kv_count {
            let key = r.string()?;
            let kind = r.kind()?;
            let value = r.value(kind)?;
            if file.metadata_index.insert(key, file.metadata.len()).is_some() {
                return fail(format!("duplicate metadata key '{}'", lossy(key)));
            }
            file.metadata.push((key, value));
        }

        for _ in 0..tensor_count {
            let name = r.string()?;
            let n_dims = r.u32()?;
            if n_dims > MAX_DIMS {
                return fail(format!("tensor '{}' has too many dimensions", lossy(name)));
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            let mut elements: u64 = 1;
            for _ in 0..n_dims {
                let dim = r.u64()?;
                elements = match elements.checked_mul(dim) {
                    Some(e) => e,
                    None => {
                        return fail(format!("tensor '{}' element count overflows", lossy(name)));
                    }
                };
                dims.push(dim);
            }
            let kind = r.u32()?;
            let offset = r.u64()?;
            if file.tensor_index.insert(name, file.tensors.len()).is_some() {
                return fail(format!("duplicate tensor name '{}'", lossy(name)));
            }
            file.tensors.push(Tensor {
                name,
                dims,
                kind,
                offset,
                data: &[],
            });
        }

        let alignment = match file.get("general.alignment") {
            Some(Value::U32(a)) => a,
            _ => DEFAULT_ALIGNMENT,
        };
        if !alignment.is_power_of_two() {
            return fail("alignment is not a power of two");
        }
        let alignment = alignment as usize;
        let padding = (alignment - r.pos % alignment) % alignment;
        r.take(padding as u64)?;
        let data = &bytes[r.pos..];

        for info in &mut file.tensors {
            let Some((block_elements, block_bytes)) = block_layout(info.kind) else {
                continue; // unknown type: keep the entry, leave data empty
            };
            let elements = info.n_elements();
            if elements % block_elements != 0 {
                return fail(format!(
                    "tensor '{}' size is not a whole number of blocks",
                    lossy(info.name)
                ));
            }
            let Some(size) = (elements / block_elements).checked_mul(block_bytes) else {
                return fail(format!("tensor '{}' byte size overflows", lossy(info.name)));
            };
            let len = data.len() as u64;
            if info.offset > len || size > len - info.offset {
                return fail(format!("tensor '{}' data lies outside the file", lossy(info.name)));
            }
            info.data = &data[info.offset as usize..(info.offset + size) as usize];
        }
        Ok(file)
    }

    /// Adds the tensors of another shard of a split model (its metadata is
    /// ignored: the first shard carries it). Fails on a tensor name both
    /// shards hold.
    pub fn add_split(&mut self, shard: Gguf<'a>) -> Result<()> {
        for info in shard.tensors {
            if self.tensor_index.insert(info.name, self.tensors.len()).is_some() {
                return fail(format!("tensor '{}' is in more than one shard", lossy(info.name)));
            }
            self.tensors.push(info);
        }
        Ok(())
    }

    pub fn get(&self, key: &str) -> Option<Value<'a>> {
        self.metadata_index.get(key.as_bytes()).map(|&i| self.metadata[i].1)
    }

    pub fn get_str(&self, key: &str) -> Option<&'a [u8]> {
        match self.get(key)? {
            Value::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn get_u32(&self, key: &str) -> Option<u32> {
        match self.get(key)? {
            Value::U32(v) => Some(v),
            _ => None,
        }
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        match self.get(key)? {
            Value::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub fn get_array(&self, key: &str) -> Option<Array<'a>> {
        match self.get(key)? {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }

    pub fn tensor(&self, name: &str) -> Option<&Tensor<'a>> {
        self.tensor_index.get(name.as_bytes()).map(|&i| &self.tensors[i])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // A small file: two metadata values (a u32 and a string array), one F32 tensor.
    fn sample() -> Vec<u8> {
        let mut b = Vec::new();
        let string = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        b.extend_from_slice(&MAGIC.to_le_bytes());
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes()); // tensors
        b.extend_from_slice(&2u64.to_le_bytes()); // metadata
        string(&mut b, "general.alignment");
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&32u32.to_le_bytes());
        string(&mut b, "tokens");
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&8u32.to_le_bytes());
        b.extend_from_slice(&2u64.to_le_bytes());
        string(&mut b, "a");
        string(&mut b, "bc");
        string(&mut b, "w");
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&2u64.to_le_bytes());
        b.extend_from_slice(&3u64.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes()); // F32
        b.extend_from_slice(&0u64.to_le_bytes());
        while b.len() % 32 != 0 {
            b.push(0);
        }
        for i in 0..6 {
            b.extend_from_slice(&(i as f32).to_le_bytes());
        }
        b
    }

    #[test]
    fn parses_metadata_and_tensors() {
        let bytes = sample();
        let file = Gguf::parse(&bytes).unwrap();
        assert_eq!(file.version, 3);
        assert_eq!(file.get_u32("general.alignment"), Some(32));
        let tokens = file.get_array("tokens").unwrap().strings().unwrap();
        assert_eq!(tokens, vec![b"a".as_slice(), b"bc".as_slice()]);
        let w = file.tensor("w").unwrap();
        assert_eq!(w.n_elements(), 6);
        assert_eq!(w.data.len(), 24);
    }

    #[test]
    fn every_truncation_fails_cleanly() {
        let bytes = sample();
        for len in 0..bytes.len() - 24 {
            assert!(Gguf::parse(&bytes[..len]).is_err(), "prefix of {len} bytes parsed");
        }
    }

    // Builds GGUF bytes by hand, so the parser is tested against the format
    // rather than against another implementation's writer.
    #[derive(Default)]
    struct Builder(Vec<u8>);

    impl Builder {
        fn header(tensors: u64, kvs: u64) -> Builder {
            let mut b = Builder::default();
            b.u32(MAGIC).u32(3).u64(tensors).u64(kvs);
            b
        }
        fn u8(&mut self, v: u8) -> &mut Builder {
            self.0.push(v);
            self
        }
        fn u32(&mut self, v: u32) -> &mut Builder {
            self.0.extend_from_slice(&v.to_le_bytes());
            self
        }
        fn u64(&mut self, v: u64) -> &mut Builder {
            self.0.extend_from_slice(&v.to_le_bytes());
            self
        }
        fn f32(&mut self, v: f32) -> &mut Builder {
            self.0.extend_from_slice(&v.to_le_bytes());
            self
        }
        fn str(&mut self, s: &str) -> &mut Builder {
            self.u64(s.len() as u64);
            self.0.extend_from_slice(s.as_bytes());
            self
        }
        fn kind(&mut self, t: Type) -> &mut Builder {
            self.u32(t as u32)
        }
        fn pad_to(&mut self, alignment: usize) -> &mut Builder {
            while self.0.len() % alignment != 0 {
                self.0.push(0);
            }
            self
        }
    }

    const F32: u32 = 0;
    const Q4_0: u32 = 2;
    const IQ4_NL: u32 = 20;

    // Metadata of several kinds, and an F32 and a Q4_0 tensor.
    fn typed_sample() -> Vec<u8> {
        let mut b = Builder::header(2, 4);
        b.str("general.architecture").kind(Type::String).str("qwen3");
        b.str("qwen3.block_count").kind(Type::U32).u32(28);
        b.str("tokenizer.ggml.tokens")
            .kind(Type::Array)
            .kind(Type::String)
            .u64(3);
        b.str("a").str("").str("hello");
        b.str("tokenizer.ggml.scores").kind(Type::Array).kind(Type::F32).u64(2);
        b.f32(1.5).f32(-2.0);
        b.str("w.f32").u32(2).u64(3).u64(2).u32(F32).u64(0);
        b.str("w.q4_0").u32(2).u64(32).u64(2).u32(Q4_0).u64(32);
        b.pad_to(32);
        for i in 0..6 {
            b.f32(i as f32);
        }
        b.pad_to(32);
        for i in 0..36 {
            b.u8(i);
        }
        b.0
    }

    #[test]
    fn reads_typed_values_and_quantised_tensors() {
        let bytes = typed_sample();
        let file = Gguf::parse(&bytes).unwrap();
        assert_eq!(file.metadata.len(), 4);
        assert_eq!(file.get_str("general.architecture"), Some(b"qwen3".as_slice()));
        assert_eq!(file.get_u32("qwen3.block_count"), Some(28));
        assert!(matches!(file.get("qwen3.block_count"), Some(Value::U32(28))));
        assert_eq!(file.get_u32("missing"), None);
        assert_eq!(file.get_str("qwen3.block_count"), None); // wrong type

        let tokens = file.get_array("tokenizer.ggml.tokens").unwrap().strings().unwrap();
        assert_eq!(tokens, vec![b"a".as_slice(), b"".as_slice(), b"hello".as_slice()]);
        let scores = file.get_array("tokenizer.ggml.scores").unwrap();
        assert_eq!(scores.values::<f32>().unwrap(), vec![1.5, -2.0]);
        assert!(scores.values::<f64>().is_err()); // element type mismatch

        let f32 = file.tensor("w.f32").unwrap();
        assert_eq!(
            (f32.kind, f32.dims.as_slice(), f32.data.len()),
            (F32, [3u64, 2].as_slice(), 24)
        );
        assert_eq!(f32.data[20..24], 5.0f32.to_le_bytes());
        let q4 = file.tensor("w.q4_0").unwrap();
        assert_eq!(q4.data.len(), 36); // 64 weights: 2 blocks of 18 bytes
        assert_eq!((q4.data[0], q4.data[35]), (0, 35));
        assert!(file.tensor("missing").is_none());

        for len in 0..bytes.len() {
            assert!(Gguf::parse(&bytes[..len]).is_err(), "prefix of {len} bytes parsed");
        }
    }

    #[test]
    fn rejects_malformed_input() {
        let rejects = |bytes: &[u8], what: &str| assert!(Gguf::parse(bytes).is_err(), "accepted: {what}");

        let mut bad_magic = typed_sample();
        bad_magic[0] = b'X';
        rejects(&bad_magic, "bad magic");
        let mut version = Builder::header(0, 0);
        version.0[4] = 9;
        rejects(&version.0, "unsupported version");
        rejects(&Builder::header(0, u64::MAX).0, "metadata count beyond the file");
        rejects(&Builder::header(u64::MAX, 0).0, "tensor count beyond the file");

        let mut b = Builder::header(0, 1);
        b.str("k").u32(99);
        rejects(&b.0, "unknown value type");
        let mut b = Builder::header(0, 1);
        b.str("k").kind(Type::String).u64(u64::MAX);
        rejects(&b.0, "string length beyond the file");
        let mut b = Builder::header(0, 1);
        b.str("k").kind(Type::Array).kind(Type::U64).u64(u64::MAX);
        rejects(&b.0, "array byte size overflows");
        let mut b = Builder::header(0, 2);
        b.str("k").kind(Type::U8).u8(1);
        b.str("k").kind(Type::U8).u8(2);
        rejects(&b.0, "duplicate key");

        let mut b = Builder::header(1, 0);
        b.str("t").u32(2).u64(1 << 40).u64(1 << 40).u32(F32).u64(0);
        rejects(&b.0, "element count overflows");
        let mut b = Builder::header(1, 0);
        b.str("t").u32(1).u64(4).u32(F32).u64(1 << 60);
        b.pad_to(32).f32(0.0).f32(0.0).f32(0.0).f32(0.0);
        rejects(&b.0, "tensor offset outside the file");
        let mut b = Builder::header(1, 0);
        b.str("t").u32(1).u64(33).u32(Q4_0).u64(0);
        b.pad_to(32);
        for _ in 0..64 {
            b.u8(0);
        }
        rejects(&b.0, "33 weights is not a whole Q4_0 block");
    }

    #[test]
    fn keeps_unknown_tensor_types() {
        let mut b = Builder::header(1, 0);
        b.str("t").u32(1).u64(8).u32(999).u64(0);
        b.pad_to(32);
        let file = Gguf::parse(&b.0).unwrap();
        let t = file.tensor("t").unwrap();
        assert!(t.data.is_empty());
        assert_eq!(tensor_type_name(t.kind), "unknown");
    }

    // One tensor `name` of 32 IQ4_NL weights (one 18-byte block), first byte `tag`.
    fn one_tensor_file(name: &str, tag: u8) -> Vec<u8> {
        let mut b = Builder::header(1, 0);
        b.str(name).u32(1).u64(32).u32(IQ4_NL).u64(0);
        b.pad_to(32).u8(tag);
        for _ in 1..18 {
            b.u8(0);
        }
        b.0
    }

    // A split model's shards merge into one tensor index; each tensor's data
    // stays in its own shard's bytes.
    #[test]
    fn merges_split_shards() {
        let (first, second) = (one_tensor_file("a", 7), one_tensor_file("b", 9));
        let mut file = Gguf::parse(&first).unwrap();
        file.add_split(Gguf::parse(&second).unwrap()).unwrap();
        assert_eq!(file.tensors.len(), 2);
        let (a, b) = (file.tensor("a").unwrap(), file.tensor("b").unwrap());
        assert_eq!(tensor_type_name(a.kind), "IQ4_NL");
        assert_eq!((a.data.len(), b.data.len()), (18, 18));
        assert_eq!((a.data[0], b.data[0]), (7, 9));
        assert!(file.add_split(Gguf::parse(&second).unwrap()).is_err()); // "b" again
    }
}
