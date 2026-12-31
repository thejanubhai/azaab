//! AZAAB's native `.azm` (`AZM1`) binary model weight container.
//!
//! Layout (all integers little-endian, zero external dependencies):
//!   [0..4]    Magic: b"AZM1"
//!   [4..6]    Format version: u16 = 1
//!   [6]       DType tag: 1=t2 (I2_S 4/byte), 2=i8, 3=i32, 4=u32, 5=f32, 6=f16, 7=bool
//!   [7]       Rank: u8 (1..=8)
//!   [8..16]   Payload byte length: u64
//!   [16..24]  FNV-1a 64-bit checksum over payload bytes
//!   [24..24+rank*8]  Dimensions: rank x u64
//!   [..aligned to 8] Zero padding for zero-copy mmap alignment
//!   [payload..]      Raw tensor bytes (I2_S packed for t2)

use std::fs;
use std::path::Path;

use crate::ast::{ScalarType, Type};
use crate::diagnostics::{Diagnostic, DiagnosticKind};

pub const AZM_MAGIC: &[u8; 4] = b"AZM1";
pub const AZM_VERSION: u16 = 1;
pub const AZM_ALIGN: usize = 8;

/// 64-bit FNV-1a checksum (fast, deterministic, zero-dependency).
pub fn fnv1a_64(data: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

pub fn dtype_to_tag(dt: ScalarType) -> u8 {
    match dt {
        ScalarType::T2 => 1,
        ScalarType::I8 => 2,
        ScalarType::I32 => 3,
        ScalarType::U32 => 4,
        ScalarType::F32 => 5,
        ScalarType::F16 => 6,
        ScalarType::Bool => 7,
    }
}

pub fn tag_to_dtype(tag: u8) -> Option<ScalarType> {
    match tag {
        1 => Some(ScalarType::T2),
        2 => Some(ScalarType::I8),
        3 => Some(ScalarType::I32),
        4 => Some(ScalarType::U32),
        5 => Some(ScalarType::F32),
        6 => Some(ScalarType::F16),
        7 => Some(ScalarType::Bool),
        _ => None,
    }
}

#[derive(Debug, Clone)]
pub struct AzmTensor {
    pub dtype: ScalarType,
    pub dims: Vec<usize>,
    pub checksum: u64,
    pub payload: Vec<u8>,
}

impl AzmTensor {
    pub fn element_count(&self) -> usize {
        self.dims
            .iter()
            .copied()
            .fold(1usize, |acc, d| acc.saturating_mul(d))
    }

    pub fn expected_payload_len(dtype: ScalarType, dims: &[usize]) -> usize {
        let count = dims
            .iter()
            .copied()
            .fold(1usize, |acc, d| acc.saturating_mul(d));
        if dtype == ScalarType::T2 {
            count.div_ceil(4)
        } else {
            count.saturating_mul(dtype.byte_size())
        }
    }

    /// Quantize signed integer values into BitNet 1.58-bit `t2` I2_S packed bytes.
    /// Uses AbsMean thresholding (threshold = max(1, mean(|x|) / 2)) matching BitNet b1.58.
    pub fn from_i8_quantized_t2(values: &[i8], dims: Vec<usize>) -> Self {
        let count = dims
            .iter()
            .copied()
            .fold(1usize, |acc, d| acc.saturating_mul(d));
        let mut sum_abs: u64 = 0;
        for &v in values.iter().take(count) {
            sum_abs = sum_abs.saturating_add((v as i32).unsigned_abs() as u64);
        }
        let mean = if count > 0 {
            sum_abs / (count as u64)
        } else {
            0
        };
        let threshold = (mean / 2).max(1) as i32;

        let mut payload = vec![0u8; count.div_ceil(4)];
        for (idx, &v) in values.iter().take(count).enumerate() {
            let vi = v as i32;
            let trit: u8 = if vi >= threshold {
                1 // +1
            } else if vi <= -threshold {
                2 // -1
            } else {
                0 // 0
            };
            let shift = (idx & 3) * 2;
            payload[idx >> 2] |= trit << shift;
        }
        let checksum = fnv1a_64(&payload);
        Self {
            dtype: ScalarType::T2,
            dims,
            checksum,
            payload,
        }
    }

    /// Pack explicit ternary values `{-1, 0, +1}` into I2_S layout (4 weights/byte).
    pub fn from_trits(trits: &[i8], dims: Vec<usize>) -> Result<Self, Diagnostic> {
        let count = dims
            .iter()
            .copied()
            .fold(1usize, |acc, d| acc.saturating_mul(d));
        if trits.len() != count {
            return Err(Diagnostic::new(
                DiagnosticKind::Type,
                format!(
                    "expected {} ternary values for shape {:?}, got {}",
                    count,
                    dims,
                    trits.len()
                ),
                None,
            ));
        }
        let mut payload = vec![0u8; count.div_ceil(4)];
        for (idx, &v) in trits.iter().enumerate() {
            let code: u8 = match v {
                0 => 0,
                1 => 1,
                -1 => 2,
                other => {
                    return Err(Diagnostic::new(
                        DiagnosticKind::Type,
                        format!(
                            "invalid t2 trit {} at index {} (must be -1, 0, or 1)",
                            other, idx
                        ),
                        None,
                    ));
                }
            };
            let shift = (idx & 3) * 2;
            payload[idx >> 2] |= code << shift;
        }
        let checksum = fnv1a_64(&payload);
        Ok(Self {
            dtype: ScalarType::T2,
            dims,
            checksum,
            payload,
        })
    }

    /// Pack raw `i8` tensor values.
    pub fn from_i8(values: &[i8], dims: Vec<usize>) -> Result<Self, Diagnostic> {
        let count = dims
            .iter()
            .copied()
            .fold(1usize, |acc, d| acc.saturating_mul(d));
        if values.len() != count {
            return Err(Diagnostic::new(
                DiagnosticKind::Type,
                format!(
                    "expected {} i8 values for shape {:?}, got {}",
                    count,
                    dims,
                    values.len()
                ),
                None,
            ));
        }
        let payload: Vec<u8> = values.iter().map(|&v| v as u8).collect();
        let checksum = fnv1a_64(&payload);
        Ok(Self {
            dtype: ScalarType::I8,
            dims,
            checksum,
            payload,
        })
    }

    /// Pack `i32` values in little-endian bytes.
    pub fn from_i32(values: &[i32], dims: Vec<usize>) -> Result<Self, Diagnostic> {
        let count = dims
            .iter()
            .copied()
            .fold(1usize, |acc, d| acc.saturating_mul(d));
        if values.len() != count {
            return Err(Diagnostic::new(
                DiagnosticKind::Type,
                format!(
                    "expected {} i32 values for shape {:?}, got {}",
                    count,
                    dims,
                    values.len()
                ),
                None,
            ));
        }
        let mut payload = Vec::with_capacity(count * 4);
        for &v in values {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let checksum = fnv1a_64(&payload);
        Ok(Self {
            dtype: ScalarType::I32,
            dims,
            checksum,
            payload,
        })
    }

    /// Serialize into canonical aligned `AZM1` binary bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let header_unaligned = 24 + self.dims.len() * 8;
        let header_len = header_unaligned.div_ceil(AZM_ALIGN) * AZM_ALIGN;
        let mut out = Vec::with_capacity(header_len + self.payload.len());

        out.extend_from_slice(AZM_MAGIC);
        out.extend_from_slice(&AZM_VERSION.to_le_bytes());
        out.push(dtype_to_tag(self.dtype));
        out.push(self.dims.len() as u8);
        out.extend_from_slice(&(self.payload.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.checksum.to_le_bytes());
        for &d in &self.dims {
            out.extend_from_slice(&(d as u64).to_le_bytes());
        }
        out.resize(header_len, 0u8);
        out.extend_from_slice(&self.payload);
        out
    }

    /// Parse and cryptographically/integrity-verify an `AZM1` binary buffer.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Diagnostic> {
        if bytes.len() < 24 {
            return Err(Diagnostic::new(
                DiagnosticKind::Security,
                format!(
                    "invalid .azm file: too short ({} bytes, minimum 24)",
                    bytes.len()
                ),
                None,
            ));
        }
        if &bytes[0..4] != AZM_MAGIC {
            return Err(Diagnostic::new(
                DiagnosticKind::Security,
                "invalid .azm file: bad magic header (expected `AZM1`)",
                None,
            ));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != AZM_VERSION {
            return Err(Diagnostic::new(
                DiagnosticKind::Security,
                format!(
                    "unsupported .azm version {} (expected {})",
                    version, AZM_VERSION
                ),
                None,
            ));
        }
        let dtype = tag_to_dtype(bytes[6]).ok_or_else(|| {
            Diagnostic::new(
                DiagnosticKind::Security,
                format!("invalid .azm dtype tag {}", bytes[6]),
                None,
            )
        })?;
        let rank = bytes[7] as usize;
        if rank == 0 || rank > 8 {
            return Err(Diagnostic::new(
                DiagnosticKind::Security,
                format!("invalid .azm tensor rank {} (must be 1..=8)", rank),
                None,
            ));
        }
        let payload_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        let stored_checksum = u64::from_le_bytes(bytes[16..24].try_into().unwrap());

        let header_unaligned = 24 + rank * 8;
        let header_len = header_unaligned.div_ceil(AZM_ALIGN) * AZM_ALIGN;
        if bytes.len() < header_len {
            return Err(Diagnostic::new(
                DiagnosticKind::Security,
                "truncated .azm header",
                None,
            ));
        }

        let mut dims = Vec::with_capacity(rank);
        for i in 0..rank {
            let off = 24 + i * 8;
            let d = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
            if d == 0 {
                return Err(Diagnostic::new(
                    DiagnosticKind::Security,
                    "invalid .azm tensor: zero dimension",
                    None,
                ));
            }
            dims.push(d as usize);
        }

        let expected_len = Self::expected_payload_len(dtype, &dims);
        if payload_len != expected_len {
            return Err(Diagnostic::new(
                DiagnosticKind::Security,
                format!(
                    ".azm payload length mismatch: header says {} B, shape {:?} ({}) requires {} B",
                    payload_len, dims, dtype, expected_len
                ),
                None,
            ));
        }
        if bytes.len() < header_len + payload_len {
            return Err(Diagnostic::new(
                DiagnosticKind::Security,
                format!(
                    "truncated .azm payload: file has {} B, expected {} B",
                    bytes.len(),
                    header_len + payload_len
                ),
                None,
            ));
        }

        let payload = bytes[header_len..header_len + payload_len].to_vec();
        let actual_checksum = fnv1a_64(&payload);
        if actual_checksum != stored_checksum {
            return Err(Diagnostic::new(
                DiagnosticKind::Security,
                format!(
                    ".azm integrity checksum mismatch: stored 0x{:016x}, computed 0x{:016x}",
                    stored_checksum, actual_checksum
                ),
                None,
            )
            .with_help(
                "the weight file is corrupted or tampered with; re-pack with `azaab pack`",
            ));
        }

        // Verify no illegal 2-bit ternary code (11) exists in t2 payload.
        if dtype == ScalarType::T2 {
            let count = dims
                .iter()
                .copied()
                .fold(1usize, |acc, d| acc.saturating_mul(d));
            for idx in 0..count {
                let code = (payload[idx >> 2] >> ((idx & 3) * 2)) & 0x03;
                if code == 3 {
                    return Err(Diagnostic::new(
                        DiagnosticKind::Security,
                        format!(
                            "corrupt .azm ternary payload: illegal 2-bit code `11` at element {}",
                            idx
                        ),
                        None,
                    ));
                }
            }
        }

        Ok(Self {
            dtype,
            dims,
            checksum: actual_checksum,
            payload,
        })
    }

    pub fn load_file(path: &Path) -> Result<Self, Diagnostic> {
        let bytes = fs::read(path).map_err(|e| {
            Diagnostic::new(
                DiagnosticKind::Io,
                format!("failed to read .azm file `{}`: {}", path.display(), e),
                None,
            )
        })?;
        Self::from_bytes(&bytes)
    }

    pub fn save_file(&self, path: &Path) -> Result<(), Diagnostic> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    Diagnostic::new(
                        DiagnosticKind::Io,
                        format!("failed to create directory `{}`: {}", parent.display(), e),
                        None,
                    )
                })?;
            }
        }
        fs::write(path, self.to_bytes()).map_err(|e| {
            Diagnostic::new(
                DiagnosticKind::Io,
                format!("failed to write .azm file `{}`: {}", path.display(), e),
                None,
            )
        })
    }

    pub fn verify_matches_type(&self, expected: &Type, label: &str) -> Result<(), Diagnostic> {
        match expected {
            Type::Tensor { elem, dims } => {
                if self.dtype != *elem {
                    return Err(Diagnostic::new(
                        DiagnosticKind::Type,
                        format!(
                            ".azm dtype mismatch for `{}`: expected `{}`, file contains `{}`",
                            label, elem, self.dtype
                        ),
                        None,
                    ));
                }
                if self.dims != *dims {
                    return Err(Diagnostic::new(
                        DiagnosticKind::Type,
                        format!(
                            ".azm shape mismatch for `{}`: expected {:?}, file contains {:?}",
                            label, dims, self.dims
                        ),
                        None,
                    ));
                }
                Ok(())
            }
            _ => Err(Diagnostic::new(
                DiagnosticKind::Type,
                format!(
                    "`.azm` tensor file can only initialize a Tensor constant (`{}`)",
                    label
                ),
                None,
            )),
        }
    }

    pub fn format_summary(&self, path: &Path) -> String {
        let count = self.element_count();
        let dense_bytes = count.saturating_mul(self.dtype.byte_size());
        let ratio = if self.dtype == ScalarType::T2 && !self.payload.is_empty() {
            format!(
                " ({:.2}x smaller than i8)",
                (count as f64) / (self.payload.len() as f64)
            )
        } else {
            String::new()
        };
        let header_unaligned = 24 + self.dims.len() * 8;
        let header_len = header_unaligned.div_ceil(AZM_ALIGN) * AZM_ALIGN;
        let _ = dense_bytes;
        format!(
            "AZM1 model file: {}\n  dtype         : {}\n  shape         : {:?} ({} elements)\n  packing       : {}\n  header        : {} B (aligned to {} B)\n  payload       : {} B{}\n  checksum      : 0x{:016x} (FNV-1a verified)\n",
            path.display(),
            self.dtype,
            self.dims,
            count,
            if self.dtype == ScalarType::T2 {
                "I2_S (4 ternary weights/byte)"
            } else {
                "dense little-endian"
            },
            header_len,
            AZM_ALIGN,
            self.payload.len(),
            ratio,
            self.checksum
        )
    }

    /// Generate deterministic diagonal/sign-pattern ternary weights for demos/testing.
    /// Row `i` fires strongest on indices where `j % rows == i`, with sparse zeros.
    pub fn generate_demo_weights(dtype: ScalarType, dims: Vec<usize>) -> Result<Self, Diagnostic> {
        let count = dims
            .iter()
            .copied()
            .fold(1usize, |acc, d| acc.saturating_mul(d));
        let cols = *dims.last().unwrap_or(&1).max(&1);
        match dtype {
            ScalarType::T2 => {
                let mut trits = Vec::with_capacity(count);
                for idx in 0..count {
                    let r = idx / cols;
                    let c = idx % cols;
                    let v = if (c + r) % 7 == 0 {
                        1i8
                    } else if (c + r) % 11 == 0 {
                        -1i8
                    } else {
                        0i8
                    };
                    trits.push(v);
                }
                Self::from_trits(&trits, dims)
            }
            ScalarType::I8 => {
                let mut vals = Vec::with_capacity(count);
                for idx in 0..count {
                    let r = idx / cols;
                    let c = idx % cols;
                    let v = if (c + r) % 7 == 0 {
                        1i8
                    } else if (c + r) % 11 == 0 {
                        -1i8
                    } else {
                        0i8
                    };
                    vals.push(v);
                }
                Self::from_i8(&vals, dims)
            }
            ScalarType::I32 => {
                let mut vals = Vec::with_capacity(count);
                for idx in 0..count {
                    vals.push(((idx as i32) % 17) - 8);
                }
                Self::from_i32(&vals, dims)
            }
            other => Err(Diagnostic::new(
                DiagnosticKind::Type,
                format!("demo packing supports t2, i8, or i32 (got `{}`)", other),
                None,
            )),
        }
    }
}

/// Resolve a `load("...")` path relative to the `.azb` source file's directory.
pub fn resolve_weight_path(source_file: &Path, weight_ref: &str) -> std::path::PathBuf {
    let p = Path::new(weight_ref);
    if p.is_absolute() {
        return p.to_path_buf();
    }
    if let Some(dir) = source_file.parent() {
        if !dir.as_os_str().is_empty() {
            let joined = dir.join(p);
            if joined.exists() {
                return joined;
            }
        }
    }
    p.to_path_buf()
}

/// Zero-full-load Flash/SSD row-chunk reader for `StreamTensor[t2, R, C, chunk_rows]`.
/// Only reads the header into memory; streams strictly `chunk_rows` at a time from disk
/// so a model much larger than physical RAM never loads fully into memory.
pub struct AzmStreamReader {
    file: fs::File,
    pub dtype: ScalarType,
    pub dims: Vec<usize>,
    pub payload_offset: u64,
    pub payload_len: u64,
}

impl AzmStreamReader {
    pub fn open(path: &Path) -> Result<Self, Diagnostic> {
        use std::io::{Read, Seek, SeekFrom};

        let mut file = fs::File::open(path).map_err(|e| {
            Diagnostic::new(
                DiagnosticKind::Io,
                format!("failed to open .azm stream `{}`: {}", path.display(), e),
                None,
            )
        })?;
        let mut fixed = [0u8; 24];
        file.read_exact(&mut fixed).map_err(|_| {
            Diagnostic::new(
                DiagnosticKind::Security,
                "invalid .azm stream: header shorter than 24 bytes",
                None,
            )
        })?;
        if &fixed[0..4] != AZM_MAGIC {
            return Err(Diagnostic::new(
                DiagnosticKind::Security,
                "invalid .azm stream: bad magic header (expected `AZM1`)",
                None,
            ));
        }
        let version = u16::from_le_bytes([fixed[4], fixed[5]]);
        if version != AZM_VERSION {
            return Err(Diagnostic::new(
                DiagnosticKind::Security,
                format!("unsupported .azm stream version {}", version),
                None,
            ));
        }
        let dtype = tag_to_dtype(fixed[6]).ok_or_else(|| {
            Diagnostic::new(
                DiagnosticKind::Security,
                format!("invalid .azm stream dtype tag {}", fixed[6]),
                None,
            )
        })?;
        let rank = fixed[7] as usize;
        if rank == 0 || rank > 8 {
            return Err(Diagnostic::new(
                DiagnosticKind::Security,
                format!("invalid .azm stream rank {}", rank),
                None,
            ));
        }
        let payload_len = u64::from_le_bytes(fixed[8..16].try_into().unwrap());
        let mut dim_bytes = vec![0u8; rank * 8];
        file.read_exact(&mut dim_bytes).map_err(|_| {
            Diagnostic::new(
                DiagnosticKind::Security,
                "truncated .azm stream dimensions",
                None,
            )
        })?;
        let mut dims = Vec::with_capacity(rank);
        for chunk in dim_bytes.as_chunks::<8>().0 {
            let d = u64::from_le_bytes(*chunk);
            if d == 0 {
                return Err(Diagnostic::new(
                    DiagnosticKind::Security,
                    "invalid .azm stream: zero dimension",
                    None,
                ));
            }
            dims.push(d as usize);
        }
        let expected_len = AzmTensor::expected_payload_len(dtype, &dims) as u64;
        if payload_len != expected_len {
            return Err(Diagnostic::new(
                DiagnosticKind::Security,
                format!(
                    ".azm stream payload mismatch: header {} B != expected {} B",
                    payload_len, expected_len
                ),
                None,
            ));
        }
        let header_unaligned = 24 + rank * 8;
        let payload_offset = (header_unaligned.div_ceil(AZM_ALIGN) * AZM_ALIGN) as u64;
        let file_len = file.seek(SeekFrom::End(0)).map_err(|e| {
            Diagnostic::new(
                DiagnosticKind::Io,
                format!("failed to seek .azm stream: {}", e),
                None,
            )
        })?;
        if file_len < payload_offset + payload_len {
            return Err(Diagnostic::new(
                DiagnosticKind::Security,
                "truncated .azm stream payload",
                None,
            ));
        }

        Ok(Self {
            file,
            dtype,
            dims,
            payload_offset,
            payload_len,
        })
    }

    /// Read strictly `byte_len` contiguous bytes starting at `offset` inside the payload.
    pub fn read_chunk(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), Diagnostic> {
        use std::io::{Read, Seek, SeekFrom};

        let end = offset.saturating_add(dst.len() as u64);
        if end > self.payload_len {
            return Err(Diagnostic::new(
                DiagnosticKind::Security,
                "AZAAB TRAP: .azm stream chunk out of bounds",
                None,
            ));
        }
        self.file
            .seek(SeekFrom::Start(self.payload_offset + offset))
            .map_err(|e| {
                Diagnostic::new(
                    DiagnosticKind::Io,
                    format!("failed to seek .azm stream: {}", e),
                    None,
                )
            })?;
        self.file.read_exact(dst).map_err(|e| {
            Diagnostic::new(
                DiagnosticKind::Io,
                format!("failed to read .azm chunk: {}", e),
                None,
            )
        })
    }
}
