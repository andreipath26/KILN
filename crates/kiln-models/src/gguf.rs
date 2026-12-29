//! Partial GGUF loader.
//!
//! See docs/runtime-loading-design.md for the full design. This first version
//! implements the header parser. Metadata, tensor table, and data
//! section access land in subsequent commits.

use std::fs;
use std::io::Read;
use std::path::Path;

/// The GGUF magic number: "GGUF" as a little-endian u32.
pub const GGUF_MAGIC: u32 = 0x46554747;

/// The GGUF versions KILN supports.
pub const GGUF_VERSION_3: u32 = 3;

/// Errors from the GGUF loader.
#[derive(Debug)]
pub enum GgufError {
    Io(std::io::Error),
    BadMagic { expected: u32, got: u32 },
    UnsupportedVersion(u32),
    TruncatedFile { needed: usize, got: usize },
    Metadata(String),
    Tensor(String),
    Alignment(String),
}

impl std::fmt::Display for GgufError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GgufError::Io(e) => write!(f, "io error: {}", e),
            GgufError::BadMagic { expected, got } => {
                write!(f, "bad magic: expected {:#x}, got {:#x}", expected, got)
            }
            GgufError::UnsupportedVersion(v) => {
                write!(f, "unsupported GGUF version: {}", v)
            }
            GgufError::TruncatedFile { needed, got } => {
                write!(f, "truncated file: needed {} bytes, got {}", needed, got)
            }
            GgufError::Metadata(msg) => write!(f, "metadata error: {}", msg),
            GgufError::Tensor(msg) => write!(f, "tensor error: {}", msg),
            GgufError::Alignment(msg) => write!(f, "alignment error: {}", msg),
        }
    }
}

impl std::error::Error for GgufError {}

impl From<std::io::Error> for GgufError {
    fn from(e: std::io::Error) -> Self {
        GgufError::Io(e)
    }
}

/// The GGUF header. The first 24 bytes of every GGUF file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgufHeader {
    pub magic: u32,
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_kv_count: u64,
}

impl GgufHeader {
    /// The byte size of the header.
    pub const SIZE: usize = 4 + 4 + 8 + 8;

    /// Parse a header from the first 24 bytes of a file.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, GgufError> {
        if bytes.len() < Self::SIZE {
            return Err(GgufError::TruncatedFile {
                needed: Self::SIZE,
                got: bytes.len(),
            });
        }
        let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if magic != GGUF_MAGIC {
            return Err(GgufError::BadMagic {
                expected: GGUF_MAGIC,
                got: magic,
            });
        }
        let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if version != GGUF_VERSION_3 {
            return Err(GgufError::UnsupportedVersion(version));
        }
        let tensor_count = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11],
            bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let metadata_kv_count = u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19],
            bytes[20], bytes[21], bytes[22], bytes[23],
        ]);
        Ok(Self {
            magic,
            version,
            tensor_count,
            metadata_kv_count,
        })
    }
}

/// Read the header from a GGUF file.
pub fn read_header(path: &Path) -> Result<GgufHeader, GgufError> {
    let mut f = fs::File::open(path)?;
    let mut buf = [0u8; GgufHeader::SIZE];
    f.read_exact(&mut buf)?;
    GgufHeader::from_bytes(&buf)
}

/// The nine GGUF metadata value types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufValueType {
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
}

impl GgufValueType {
    pub fn from_u32(v: u32) -> Result<Self, GgufError> {
        match v {
            0 => Ok(GgufValueType::Uint8),
            1 => Ok(GgufValueType::Int8),
            2 => Ok(GgufValueType::Uint16),
            3 => Ok(GgufValueType::Int16),
            4 => Ok(GgufValueType::Uint32),
            5 => Ok(GgufValueType::Int32),
            6 => Ok(GgufValueType::Float32),
            7 => Ok(GgufValueType::Bool),
            8 => Ok(GgufValueType::String),
            9 => Ok(GgufValueType::Array),
            other => Err(GgufError::Metadata(format!("unknown value type: {}", other))),
        }
    }
}

/// A GGUF metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array {
        element_type: GgufValueType,
        values: Vec<GgufValue>,
    },
}

impl GgufValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        match self {
            GgufValue::Uint8(v) => Some(*v as u32),
            GgufValue::Uint16(v) => Some(*v as u32),
            GgufValue::Uint32(v) => Some(*v),
            GgufValue::Int8(v) if *v >= 0 => Some(*v as u32),
            GgufValue::Int16(v) if *v >= 0 => Some(*v as u32),
            GgufValue::Int32(v) if *v >= 0 => Some(*v as u32),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            GgufValue::Float32(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            GgufValue::Bool(v) => Some(*v),
            _ => None,
        }
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }

    fn need(&self, n: usize) -> Result<(), GgufError> {
        if self.remaining() < n {
            return Err(GgufError::TruncatedFile {
                needed: n,
                got: self.remaining(),
            });
        }
        Ok(())
    }

    fn u8(&mut self) -> Result<u8, GgufError> {
        self.need(1)?;
        let v = self.bytes[self.pos];
        self.pos += 1;
        Ok(v)
    }

    fn i8(&mut self) -> Result<i8, GgufError> {
        Ok(self.u8()? as i8)
    }

    fn u16(&mut self) -> Result<u16, GgufError> {
        self.need(2)?;
        let v = u16::from_le_bytes([self.bytes[self.pos], self.bytes[self.pos + 1]]);
        self.pos += 2;
        Ok(v)
    }

    fn i16(&mut self) -> Result<i16, GgufError> {
        Ok(self.u16()? as i16)
    }

    fn u32(&mut self) -> Result<u32, GgufError> {
        self.need(4)?;
        let v = u32::from_le_bytes([
            self.bytes[self.pos],
            self.bytes[self.pos + 1],
            self.bytes[self.pos + 2],
            self.bytes[self.pos + 3],
        ]);
        self.pos += 4;
        Ok(v)
    }

    fn i32(&mut self) -> Result<i32, GgufError> {
        Ok(self.u32()? as i32)
    }

    fn f32(&mut self) -> Result<f32, GgufError> {
        Ok(f32::from_bits(self.u32()?))
    }

    fn u64(&mut self) -> Result<u64, GgufError> {
        self.need(8)?;
        let v = u64::from_le_bytes([
            self.bytes[self.pos],
            self.bytes[self.pos + 1],
            self.bytes[self.pos + 2],
            self.bytes[self.pos + 3],
            self.bytes[self.pos + 4],
            self.bytes[self.pos + 5],
            self.bytes[self.pos + 6],
            self.bytes[self.pos + 7],
        ]);
        self.pos += 8;
        Ok(v)
    }

    fn bool(&mut self) -> Result<bool, GgufError> {
        Ok(self.u8()? != 0)
    }

    fn string(&mut self) -> Result<String, GgufError> {
        let size = self.u64()?;
        let len = usize::try_from(size)
            .map_err(|_| GgufError::Metadata("GGUF string length exceeds addressable memory".into()))?;
        self.need(len)?;
        let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + len])
            .map_err(|e| GgufError::Metadata(format!("invalid UTF-8: {}", e)))?
            .to_string();
        self.pos += len;
        Ok(s)
    }

    fn value(&mut self, t: GgufValueType) -> Result<GgufValue, GgufError> {
        match t {
            GgufValueType::Uint8 => Ok(GgufValue::Uint8(self.u8()?)),
            GgufValueType::Int8 => Ok(GgufValue::Int8(self.i8()?)),
            GgufValueType::Uint16 => Ok(GgufValue::Uint16(self.u16()?)),
            GgufValueType::Int16 => Ok(GgufValue::Int16(self.i16()?)),
            GgufValueType::Uint32 => Ok(GgufValue::Uint32(self.u32()?)),
            GgufValueType::Int32 => Ok(GgufValue::Int32(self.i32()?)),
            GgufValueType::Float32 => Ok(GgufValue::Float32(self.f32()?)),
            GgufValueType::Bool => Ok(GgufValue::Bool(self.bool()?)),
            GgufValueType::String => Ok(GgufValue::String(self.string()?)),
            GgufValueType::Array => {
                let element_type_raw = self.u32()?;
                let element_type = GgufValueType::from_u32(element_type_raw)?;
                let count = self.u64()? as usize;
                let mut values = Vec::with_capacity(count.min(1024));
                for _ in 0..count {
                    values.push(self.value(element_type)?);
                }
                Ok(GgufValue::Array { element_type, values })
            }
        }
    }
}

/// Parse the metadata key-value table from a byte slice starting at the
/// offset immediately after the header.
pub fn parse_metadata(
    bytes: &[u8],
    start_offset: usize,
    kv_count: u64,
) -> Result<(std::collections::HashMap<String, GgufValue>, usize), GgufError> {
    let slice = bytes.get(start_offset..).ok_or(GgufError::TruncatedFile {
        needed: start_offset, got: bytes.len(),
    })?;
    let mut reader = Reader::new(slice);
    let mut map = std::collections::HashMap::new();

    for i in 0..kv_count {
        let key = reader.string().map_err(|e| {
            GgufError::Metadata(format!("key {} read failed: {}", i, e))
        })?;
        let type_raw = reader.u32().map_err(|e| {
            GgufError::Metadata(format!("value type for key '{}' failed: {}", key, e))
        })?;
        let vt = GgufValueType::from_u32(type_raw).map_err(|e| {
            GgufError::Metadata(format!("value type for key '{}' failed: {}", key, e))
        })?;
        let value = reader.value(vt).map_err(|e| {
            GgufError::Metadata(format!("value for key '{}' failed: {}", key, e))
        })?;
        map.insert(key, value);
    }

    Ok((map, start_offset + reader.pos))
}

/// The dtype of a GGUF tensor. KILN supports three, rejects the rest.
///
/// No explicit discriminants because Unknown(u32) carries data.
/// The numeric codes are mapped in from_u32.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum GgufType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_K,
    Tq1_0,
    /// OpenSet-LLM / Bonsai-2-27B packed ternary format (128 weights, 28 bytes).
    /// Explicitly separated from GGML_TYPE_TQ1_0 (34) using a non-colliding ID.
    Ptq1_0,
    /// OpenSet-LLM / KILN quantized KV cache formats (OS-06):
    /// 256-value blocks with f32 scale (132 / 164 / 196 bytes).
    Kv4,
    Kv5,
    Kv6,
    Unknown(u32),
}

/// Non-colliding GGUF type ID for PTQ1_0 (outside GGML_TYPE_COUNT = 43).
pub const GGUF_TYPE_PTQ1_0: u32 = 134;
/// Non-colliding GGUF type IDs for KV4/KV5/KV6 (OS-06, outside GGML_TYPE_COUNT = 43).
pub const GGUF_TYPE_KV4: u32 = 139;
pub const GGUF_TYPE_KV5: u32 = 140;
pub const GGUF_TYPE_KV6: u32 = 141;

impl GgufType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => GgufType::F32,
            1 => GgufType::F16,
            2 => GgufType::Q4_0,
            3 => GgufType::Q4_1,
            6 => GgufType::Q5_0,
            7 => GgufType::Q5_1,
            8 => GgufType::Q8_0,
            9 => GgufType::Q8_1,
            10 => GgufType::Q2_K,
            11 => GgufType::Q3_K,
            12 => GgufType::Q4_K,
            13 => GgufType::Q5_K,
            14 => GgufType::Q6_K,
            15 => GgufType::Q8_K,
            34 => GgufType::Tq1_0,
            GGUF_TYPE_PTQ1_0 => GgufType::Ptq1_0,
            GGUF_TYPE_KV4 => GgufType::Kv4,
            GGUF_TYPE_KV5 => GgufType::Kv5,
            GGUF_TYPE_KV6 => GgufType::Kv6,
            other => GgufType::Unknown(other),
        }
    }

    /// Returns true if a type ID collides with standard GGML type IDs (0..43).
    pub fn is_standard_ggml_id(id: u32) -> bool {
        id < 43
    }

    /// The number of weights per block for this type.
    /// Returns None for types that do not use blocks.
    pub fn block_size(&self) -> Option<u64> {
        match self {
            GgufType::Q4_0 | GgufType::Q4_1 => Some(32),
            GgufType::Q5_0 | GgufType::Q5_1 => Some(32),
            GgufType::Q8_0 | GgufType::Q8_1 => Some(32),
            GgufType::Q2_K | GgufType::Q3_K => Some(256),
            GgufType::Q4_K | GgufType::Q5_K => Some(256),
            GgufType::Q6_K | GgufType::Q8_K | GgufType::Tq1_0 => Some(256),
            GgufType::Kv4 | GgufType::Kv5 | GgufType::Kv6 => Some(256),
            GgufType::Ptq1_0 => Some(128),
            _ => None,
        }
    }

    /// The number of bytes per block for this type.
    pub fn block_bytes(&self) -> Option<u64> {
        match self {
            GgufType::Q4_0 => Some(18),   // 2 F16 scale + 16
            GgufType::Q4_1 => Some(20),   // 2 F16 scale + 2 F16 min + 16
            GgufType::Q5_0 => Some(22),   // 2 F16 scale + 4 + 16
            GgufType::Q5_1 => Some(24),   // 2 F16 scale + 2 F16 min + 4 + 16
            GgufType::Q8_0 => Some(34),   // 2 F16 scale + 32
            GgufType::Q8_1 => Some(36),   // 2 F16 scale + 2 F16 sum + 32
            GgufType::Q2_K => Some(84),   // 256 weights at 2.625 bits
            GgufType::Q3_K => Some(110),  // 256 weights at 3.4375 bits
            GgufType::Q4_K => Some(144),  // 256 weights at 4.5 bits
            GgufType::Q5_K => Some(176),  // 256 weights at 5.5 bits
            GgufType::Q6_K => Some(210),  // 256 weights at 6.5625 bits
            GgufType::Q8_K => Some(292),  // 256 weights at 8.0 bits
            GgufType::Tq1_0 => Some(54),  // GGML TQ1_0: 48 qs + 4 qh + fp16 scale
            GgufType::Ptq1_0 => Some(28), // PTQ1_0: 24 qs + 2 qh + fp16 scale
            GgufType::Kv4 => Some(132),   // KV4: f32 scale + 128 bytes
            GgufType::Kv5 => Some(164),   // KV5: f32 scale + 160 bytes
            GgufType::Kv6 => Some(196),   // KV6: f32 scale + 192 bytes
            _ => None,
        }
    }

    /// The byte size of one element of this type. Returns None for
    /// blocked quantized formats where the size depends on the block.
    pub fn element_size(&self) -> Option<usize> {
        match self {
            GgufType::F32 => Some(4),
            GgufType::F16 => Some(2),
            GgufType::Tq1_0 | GgufType::Ptq1_0 => None,
            GgufType::Kv4 | GgufType::Kv5 | GgufType::Kv6 => None,
            GgufType::Q4_0 | GgufType::Q4_1 => None,
            GgufType::Q5_0 | GgufType::Q5_1 => None,
            GgufType::Q8_0 | GgufType::Q8_1 => None,
            GgufType::Q2_K | GgufType::Q3_K => None,
            GgufType::Q4_K | GgufType::Q5_K => None,
            GgufType::Q6_K | GgufType::Q8_K => None,
            GgufType::Unknown(_) => None,
        }
    }
}

/// One tensor in the GGUF file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorInfo {
    pub name: String,
    pub shape: Vec<u64>,
    pub dtype: GgufType,
    pub offset: u64,
}

impl GgufTensorInfo {
    /// Exact tensor element count, or None if dimensions overflow.
    pub fn checked_num_elements(&self) -> Option<u64> {
        self.shape.iter().try_fold(1u64, |n, dim| n.checked_mul(*dim))
    }

    /// Backwards-compatible saturating element count. Source validation
    /// always uses checked_num_elements instead of trusting this estimate.
    pub fn num_elements(&self) -> u64 {
        self.checked_num_elements().unwrap_or(u64::MAX)
    }

    /// Exact GGUF-encoded bytes, computed *per contiguous row* with checked
    /// arithmetic. Never round a flattened tensor across quantization rows;
    /// every GGUF row has its own block packing requirements.
    pub fn byte_size(&self) -> Option<u64> {
        let width = *self.shape.first()?;
        if width == 0 || self.shape.iter().any(|n| *n == 0) { return None; }
        let rows = self.shape[1..].iter()
            .try_fold(1u64, |n, dim| n.checked_mul(*dim))?;
        let row_bytes = match self.dtype {
            GgufType::F32 => width.checked_mul(4)?,
            GgufType::F16 => width.checked_mul(2)?,
            GgufType::Tq1_0 => {
                if width % 256 != 0 { return None; }
                (width / 256).checked_mul(54)?
            },
            GgufType::Unknown(_) => return None,
            ref t => {
                let block = t.block_size()?;
                if width % block != 0 { return None; }
                (width / block).checked_mul(t.block_bytes()?)?
            }
        };
        row_bytes.checked_mul(rows)
    }
}

/// Parse the tensor table from a byte slice starting at the offset
/// immediately after the metadata table.
///
/// Returns the tensor list and the byte offset where the tensor table
/// ends and the data section begins.
pub fn parse_tensor_table(
    bytes: &[u8],
    start_offset: usize,
    tensor_count: u64,
) -> Result<(Vec<GgufTensorInfo>, usize), GgufError> {
    let slice = bytes.get(start_offset..).ok_or(GgufError::TruncatedFile {
        needed: start_offset, got: bytes.len(),
    })?;
    let mut reader = Reader::new(slice);
    let mut tensors = Vec::with_capacity(tensor_count.min(4096) as usize);

    for i in 0..tensor_count {
        let name = reader.string().map_err(|e| {
            GgufError::Tensor(format!("tensor {} name read failed: {}", i, e))
        })?;
        let dims = reader.u32().map_err(|e| {
            GgufError::Tensor(format!("tensor '{}' ndims read failed: {}", name, e))
        })?;
        if dims > 8 {
            return Err(GgufError::Tensor(format!(
                "tensor '{}' has {} dimensions, max is 8",
                name, dims
            )));
        }
        let mut shape = Vec::with_capacity(dims as usize);
        for d in 0..dims {
            let v = reader.u64().map_err(|e| {
                GgufError::Tensor(format!(
                    "tensor '{}' dim {} read failed: {}",
                    name, d, e
                ))
            })?;
            shape.push(v);
        }
        let dtype_raw = reader.u32().map_err(|e| {
            GgufError::Tensor(format!("tensor '{}' dtype read failed: {}", name, e))
        })?;
        let dtype = GgufType::from_u32(dtype_raw);
        let offset = reader.u64().map_err(|e| {
            GgufError::Tensor(format!("tensor '{}' offset read failed: {}", name, e))
        })?;
        tensors.push(GgufTensorInfo {
            name,
            shape,
            dtype,
            offset,
        });
    }

    Ok((tensors, start_offset + reader.pos))
}

/// A fully-loaded GGUF file with its data section mapped.
pub struct GgufFile {
    pub header: GgufHeader,
    pub metadata: std::collections::HashMap<String, GgufValue>,
    pub tensors: Vec<GgufTensorInfo>,
    pub data_offset: u64,
    mmap: memmap2::Mmap,
}

impl std::fmt::Debug for GgufFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GgufFile")
            .field("header", &self.header)
            .field("metadata_count", &self.metadata.len())
            .field("tensor_count", &self.tensors.len())
            .field("data_offset", &self.data_offset)
            .field("mmap_len", &self.mmap.len())
            .finish()
    }
}

impl GgufFile {
    /// Load a GGUF file from disk.
    pub fn open(path: &Path) -> Result<Self, GgufError> {
        let file = fs::File::open(path)?;
        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        let bytes: &[u8] = &mmap;

        // Parse header.
        let header = GgufHeader::from_bytes(bytes)?;

        // Parse metadata.
        let (metadata, after_metadata) =
            parse_metadata(bytes, GgufHeader::SIZE, header.metadata_kv_count)?;

        // Parse tensor table.
        let (tensors, after_tensor_table) =
            parse_tensor_table(bytes, after_metadata, header.tensor_count)?;

        // Read the alignment from metadata. Default 32 if not present.
        let alignment: u64 = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u32())
            .map(|v| v as u64)
            .unwrap_or(32);

        if alignment == 0 || (alignment & (alignment - 1)) != 0 {
            return Err(GgufError::Alignment(format!(
                "alignment {} is not a power of two",
                alignment
            )));
        }

        // Round the offset up to the alignment boundary.
        let data_offset = align_up(after_tensor_table as u64, alignment)
            .ok_or_else(|| GgufError::Alignment("GGUF data offset overflow".into()))?;
        if data_offset > bytes.len() as u64 {
            return Err(GgufError::TruncatedFile {
                needed: usize::try_from(data_offset).unwrap_or(usize::MAX),
                got: bytes.len(),
            });
        }

        // Verify that every tensor with a known dtype fits within the
        // file. Tensors with unknown dtypes are skipped. The loader
        // opens any GGUF file regardless of dtype. It only refuses to
        // decode tensors whose type it does not support, and that
        // refusal happens in tensor_bytes when the caller asks for
        // the bytes.
        for t in &tensors {
            let byte_size = match t.byte_size() {
                Some(n) => n,
                None if matches!(t.dtype, GgufType::Unknown(_)) => {
                    // Preserve unknown formats for diagnostics, but their
                    // starting offset still must belong to this file.
                    let start = data_offset.checked_add(t.offset)
                        .ok_or_else(|| GgufError::Tensor(format!(
                            "unknown tensor '{}' offset overflow",t.name)))?;
                    if start > bytes.len() as u64 {
                        return Err(GgufError::Tensor(format!(
                            "unknown tensor '{}' starts past end of GGUF",t.name)));
                    }
                    continue;
                },
                None => return Err(GgufError::Tensor(format!(
                    "tensor '{}' has invalid, non-aligned or overflowing dimensions",
                    t.name
                ))),
            };
            let end = data_offset
                .checked_add(t.offset)
                .and_then(|v| v.checked_add(byte_size))
                .ok_or_else(|| GgufError::Tensor(format!(
                    "tensor '{}' offset overflow",
                    t.name
                )))?;
            if end > bytes.len() as u64 {
                return Err(GgufError::Tensor(format!(
                    "tensor '{}' extends past end of file (end={}, file={})",
                    t.name,
                    end,
                    bytes.len()
                )));
            }
        }

        Ok(Self {
            header,
            metadata,
            tensors,
            data_offset,
            mmap,
        })
    }

    /// Look up a tensor by name.
    pub fn tensor(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Get the raw bytes of a tensor.
    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let t = self.tensor(name)?;
        let byte_size = usize::try_from(t.byte_size()?).ok()?;
        let offset = self.data_offset.checked_add(t.offset)?;
        let start = usize::try_from(offset).ok()?;
        let end = start.checked_add(byte_size)?;
        self.mmap.get(start..end)
    }

    /// The total bytes of the file.
    pub fn file_size(&self) -> u64 {
        self.mmap.len() as u64
    }

    /// The number of tensors.
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// The number of metadata entries.
    pub fn metadata_count(&self) -> usize {
        self.metadata.len()
    }

    /// Get a metadata string by key.
    pub fn metadata_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(|v| v.as_str())
    }

    /// Get a metadata u32 by key.
    pub fn metadata_u32(&self, key: &str) -> Option<u32> {
        self.metadata.get(key).and_then(|v| v.as_u32())
    }
}

/// Round `value` up to the nearest multiple of `alignment`.
fn align_up(value: u64, alignment: u64) -> Option<u64> {
    if alignment == 0 { return Some(value); }
    value.checked_add(alignment - 1)
        .map(|rounded| rounded & !(alignment - 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_header_bytes(magic: u32, version: u32, tc: u64, mc: u64) -> [u8; 24] {
        let mut buf = [0u8; 24];
        buf[0..4].copy_from_slice(&magic.to_le_bytes());
        buf[4..8].copy_from_slice(&version.to_le_bytes());
        buf[8..16].copy_from_slice(&tc.to_le_bytes());
        buf[16..24].copy_from_slice(&mc.to_le_bytes());
        buf
    }

    #[test]
    fn parse_valid_header() {
        let buf = make_header_bytes(GGUF_MAGIC, 3, 100, 25);
        let h = GgufHeader::from_bytes(&buf).unwrap();
        assert_eq!(h.magic, GGUF_MAGIC);
        assert_eq!(h.version, 3);
        assert_eq!(h.tensor_count, 100);
        assert_eq!(h.metadata_kv_count, 25);
    }

    #[test]
    fn reject_bad_magic() {
        let buf = make_header_bytes(0xDEADBEEF, 3, 0, 0);
        let result = GgufHeader::from_bytes(&buf);
        assert!(matches!(result, Err(GgufError::BadMagic { .. })));
    }

    #[test]
    fn reject_bad_version() {
        let buf = make_header_bytes(GGUF_MAGIC, 99, 0, 0);
        let result = GgufHeader::from_bytes(&buf);
        assert!(matches!(result, Err(GgufError::UnsupportedVersion(99))));
    }

    #[test]
    fn reject_truncated_header() {
        let buf = [0u8; 10];
        let result = GgufHeader::from_bytes(&buf);
        assert!(matches!(result, Err(GgufError::TruncatedFile { .. })));
    }

    #[test]
    fn parse_metadata_single_string() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(b"name");
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes());
        buf.extend_from_slice(b"abc");
        let (map, end) = parse_metadata(&buf, 0, 1).unwrap();
        assert_eq!(end, buf.len());
        assert_eq!(map.get("name").unwrap().as_str().unwrap(), "abc");
    }

    #[test]
    fn parse_metadata_mixed_types() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(b"a");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&42u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(b"b");
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&3.5f32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(b"c");
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.push(1);
        let (map, _) = parse_metadata(&buf, 0, 3).unwrap();
        assert_eq!(map.get("a").unwrap().as_u32().unwrap(), 42);
        assert_eq!(map.get("b").unwrap().as_f32().unwrap(), 3.5);
        assert!(map.get("c").unwrap().as_bool().unwrap());
    }

    #[test]
    fn parse_metadata_array_of_strings() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(b"tags");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes());
        buf.extend_from_slice(b"one");
        buf.extend_from_slice(&3u64.to_le_bytes());
        buf.extend_from_slice(b"two");
        let (map, _) = parse_metadata(&buf, 0, 1).unwrap();
        match map.get("tags").unwrap() {
            GgufValue::Array { element_type, values } => {
                assert_eq!(*element_type, GgufValueType::String);
                assert_eq!(values.len(), 2);
                assert_eq!(values[0].as_str().unwrap(), "one");
                assert_eq!(values[1].as_str().unwrap(), "two");
            }
            other => panic!("expected array, got {:?}", other),
        }
    }

    #[test]
    fn parse_metadata_rejects_unknown_type() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(b"x");
        buf.extend_from_slice(&99u32.to_le_bytes());
        let result = parse_metadata(&buf, 0, 1);
        assert!(result.is_err());
    }

    #[test]
    fn parse_tensor_table_single_f32() {
        // One tensor: name "w", 2 dims [4, 3], dtype F32 (0), offset 0
        let mut buf = Vec::new();
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(b"w");
        buf.extend_from_slice(&2u32.to_le_bytes()); // ndims
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&0u64.to_le_bytes()); // offset

        let (tensors, end) = parse_tensor_table(&buf, 0, 1).unwrap();
        assert_eq!(end, buf.len());
        assert_eq!(tensors.len(), 1);
        let t = &tensors[0];
        assert_eq!(t.name, "w");
        assert_eq!(t.shape, vec![4, 3]);
        assert_eq!(t.dtype, GgufType::F32);
        assert_eq!(t.offset, 0);
        assert_eq!(t.num_elements(), 12);
        assert_eq!(t.byte_size(), Some(48));
    }

    #[test]
    fn tensor_sizes_are_row_aligned_and_overflow_safe() {
        let tensor = |shape:Vec<u64>, dtype| GgufTensorInfo {
            name:"test".into(),shape,dtype,offset:0
        };
        assert_eq!(tensor(vec![256,2],GgufType::Q4_K).byte_size(),Some(288));
        assert_eq!(tensor(vec![255,2],GgufType::Q4_K).byte_size(),None);
        assert_eq!(tensor(vec![256,2],GgufType::Tq1_0).byte_size(),Some(108));
        assert_eq!(tensor(vec![255,2],GgufType::Tq1_0).byte_size(),None);
        assert_eq!(tensor(vec![128,2],GgufType::Ptq1_0).byte_size(),Some(56));
        assert_eq!(tensor(vec![127,2],GgufType::Ptq1_0).byte_size(),None);
        assert_eq!(tensor(vec![u64::MAX,2],GgufType::F32).byte_size(),None);
        assert_eq!(tensor(vec![0,2],GgufType::F16).byte_size(),None);
        let huge=tensor(vec![u64::MAX,2],GgufType::F16);
        assert_eq!(huge.checked_num_elements(),None);
        assert_eq!(huge.num_elements(),u64::MAX);
    }

    #[test]
    fn ptq1_0_is_separate_from_tq1_0_and_non_colliding() {
        assert_ne!(GgufType::from_u32(34), GgufType::Ptq1_0);
        assert_eq!(GgufType::from_u32(34), GgufType::Tq1_0);
        assert_eq!(GgufType::from_u32(GGUF_TYPE_PTQ1_0), GgufType::Ptq1_0);
        assert!(!GgufType::is_standard_ggml_id(GGUF_TYPE_PTQ1_0));
        assert!(GgufType::is_standard_ggml_id(34));
        assert_eq!(GgufType::Ptq1_0.block_size(), Some(128));
        assert_eq!(GgufType::Ptq1_0.block_bytes(), Some(28));
        assert_eq!(GgufType::Tq1_0.block_size(), Some(256));
        assert_eq!(GgufType::Tq1_0.block_bytes(), Some(54));
    }

    #[test]
    fn kv4_kv5_kv6_ids_139_141_are_non_colliding() {
        for &(id, expected, bytes) in &[
            (GGUF_TYPE_KV4, GgufType::Kv4, 132u64),
            (GGUF_TYPE_KV5, GgufType::Kv5, 164u64),
            (GGUF_TYPE_KV6, GgufType::Kv6, 196u64),
        ] {
            assert!(!GgufType::is_standard_ggml_id(id));
            assert_eq!(GgufType::from_u32(id), expected);
            assert_eq!(expected.block_size(), Some(256));
            assert_eq!(expected.block_bytes(), Some(bytes));
        }
    }

    #[test]
    fn offset_overflow_cannot_escape_a_tensor_slice() {
        let tensor=GgufTensorInfo {
            name:"overflow".into(),shape:vec![u64::MAX,2],
            dtype:GgufType::F32,offset:u64::MAX
        };
        assert!(tensor.byte_size().is_none());
    }

    #[test]
    fn parse_tensor_table_tq1_0() {
        // A TQ1_0 tensor with 256 elements occupies one standard 54-byte block.
        let mut buf = Vec::new();
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(b"tern");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&256u64.to_le_bytes());
        buf.extend_from_slice(&34u32.to_le_bytes()); // Tq1_0
        buf.extend_from_slice(&0u64.to_le_bytes());

        let (tensors, _) = parse_tensor_table(&buf, 0, 1).unwrap();
        let t = &tensors[0];
        assert_eq!(t.dtype, GgufType::Tq1_0);
        assert_eq!(t.num_elements(), 256);
        assert_eq!(t.byte_size(), Some(54));
    }

    #[test]
    fn parse_tensor_table_unknown_dtype_preserved() {
        // An unknown dtype should be preserved as Unknown(n), not rejected.
        // The loader decides what to do with it later.
        let mut buf = Vec::new();
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(b"x");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&8u64.to_le_bytes());
        buf.extend_from_slice(&9999u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        let (tensors, _) = parse_tensor_table(&buf, 0, 1).unwrap();
        assert_eq!(tensors[0].dtype, GgufType::Unknown(9999));
        assert_eq!(tensors[0].byte_size(), None);
    }

    #[test]
    fn parse_tensor_table_rejects_too_many_dims() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(b"x");
        buf.extend_from_slice(&16u32.to_le_bytes()); // 16 dims, max is 8
        let result = parse_tensor_table(&buf, 0, 1);
        assert!(result.is_err());
    }

    #[test]
    fn bad_offsets_do_not_panic_in_parsers() {
        assert!(parse_metadata(&[0u8;4], 100, 1).is_err());
        assert!(parse_tensor_table(&[0u8;4], 100, 1).is_err());
        assert_eq!(align_up(u64::MAX,32),None);
    }

    #[test]
    fn align_up_basics() {
        assert_eq!(align_up(0, 32), Some(0));
        assert_eq!(align_up(1, 32), Some(32));
        assert_eq!(align_up(32, 32), Some(32));
        assert_eq!(align_up(33, 32), Some(64));
        assert_eq!(align_up(0, 1), Some(0));
    }

    /// Build a minimal valid GGUF file in memory and write it to a
    /// temp path. Returns the path.
    fn write_minimal_gguf(name: &str) -> std::path::PathBuf {
        let mut buf = Vec::new();
        // Header: magic, version 3, tensor_count=1, metadata_count=1
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        // Metadata: key "general.alignment", type Uint32, value 32
        let key = b"general.alignment";
        buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buf.extend_from_slice(key);
        buf.extend_from_slice(&4u32.to_le_bytes()); // Uint32
        buf.extend_from_slice(&32u32.to_le_bytes());
        // Tensor table: 1 tensor "w", 1 dim [256], TQ1_0, offset 0
        let tensor_name = b"w";
        buf.extend_from_slice(&(tensor_name.len() as u64).to_le_bytes());
        buf.extend_from_slice(tensor_name);
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&256u64.to_le_bytes());
        buf.extend_from_slice(&34u32.to_le_bytes()); // Tq1_0
        buf.extend_from_slice(&0u64.to_le_bytes());
        // Pad to alignment 32
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        // Tensor data: one standard TQ1_0 block (54 bytes).
        buf.extend_from_slice(&[0x11; 54]);

        let mut p = std::env::temp_dir();
        p.push(format!("kiln_gguf_test_{}_{}.gguf", name, std::process::id()));
        std::fs::write(&p, &buf).unwrap();
        p
    }

    #[test]
    fn gguf_file_open_and_read_tensor() {
        let path = write_minimal_gguf("open");
        let g = GgufFile::open(&path).unwrap();
        assert_eq!(g.tensor_count(), 1);
        assert_eq!(g.metadata_count(), 1);
        assert_eq!(g.metadata_u32("general.alignment"), Some(32));
        let t = g.tensor("w").unwrap();
        assert_eq!(t.dtype, GgufType::Tq1_0);
        assert_eq!(t.shape, vec![256]);
        let bytes = g.tensor_bytes("w").unwrap();
        assert_eq!(bytes.len(), 54);
        assert!(bytes.iter().all(|byte| *byte == 0x11));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn gguf_file_missing_tensor_returns_none() {
        let path = write_minimal_gguf("missing");
        let g = GgufFile::open(&path).unwrap();
        assert!(g.tensor("does-not-exist").is_none());
        assert!(g.tensor_bytes("does-not-exist").is_none());
        std::fs::remove_file(&path).ok();
    }
}
