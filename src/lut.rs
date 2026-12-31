//! Compiler-compiled T-MAC style table-lookup (LUT) ternary kernel.
//!
//! Each packed `I2_S` byte holds 4 ternary weights `{-1, 0, +1}` encoded as 2-bit lanes:
//!   `00 -> 0`, `01 -> +1`, `10 -> -1`, `11 -> illegal trap`
//!
//! For each group of 4 activations `[a0, a1, a2, a3]`, we precompute a 256-entry `i32`
//! table once per input vector (amortized across all `rows` output neurons). Every row
//! dot product then becomes 1 byte load + 1 table read + 1 integer add per 4 weights:
//! zero multiplications, zero per-weight bit shifts, zero inner branches.

use crate::ast::ScalarType;

pub const INVALID_LUT_SENTINEL: i64 = i64::MIN;

/// Automatic compiler kernel selection policy (tuned from real `azaab bench` measurements).
/// - `Lut`: amortizes 256-entry table setup across `rows >= 32` and `cols >= 64` (aligned to 4).
/// - `Swar`: faster for small/medium layers (`< 32` rows) via 32-weight zero-byte skipping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TernaryKernel {
    Lut,
    Swar,
}

pub fn select_kernel(rows: usize, cols: usize) -> TernaryKernel {
    if rows >= 32 && cols >= 64 && (cols & 3) == 0 {
        TernaryKernel::Lut
    } else {
        TernaryKernel::Swar
    }
}

/// Build `ceil(cols / 4)` lookup tables of 256 entries each for input activations `x`.
/// Any byte containing the illegal 2-bit code `11` stores `INVALID_LUT_SENTINEL` so the
/// hot loop detects corrupt ternary payloads cleanly without per-lane checks.
pub fn build_byte_luts(
    x_buf: &[u8],
    cols: usize,
    x_dtype: ScalarType,
) -> Result<Vec<[i64; 256]>, String> {
    let groups = cols.div_ceil(4);
    let mut tables = Vec::with_capacity(groups);

    for g in 0..groups {
        let base_col = g * 4;
        let mut acts = [0i64; 4];
        for (lane, act) in acts.iter_mut().enumerate() {
            let col = base_col + lane;
            if col < cols {
                *act = read_activation_i64(x_buf, col, x_dtype)?;
            }
        }
        let mut table = [0i64; 256];
        for (byte_val, slot) in table.iter_mut().enumerate() {
            let mut sum = 0i64;
            let mut invalid = false;
            for (lane, &a) in acts.iter().enumerate() {
                let code = (byte_val >> (lane * 2)) & 0x03;
                match code {
                    0 => {}
                    1 => sum += a,
                    2 => sum -= a,
                    _ => {
                        invalid = true;
                        break;
                    }
                }
            }
            *slot = if invalid { INVALID_LUT_SENTINEL } else { sum };
        }
        tables.push(table);
    }

    Ok(tables)
}

/// Execute a full byte-aligned `I2_S` matrix-vector multiply using precomputed T-MAC LUTs.
/// Updates `ternary_ops` and `zero_skips` counters for exact benchmarking parity.
pub fn lut_matvec(
    w_buf: &[u8],
    rows: usize,
    cols: usize,
    luts: &[[i64; 256]],
    ternary_ops: &mut u64,
    zero_skips: &mut u64,
) -> Result<Vec<i32>, String> {
    let row_bytes = cols / 4;
    let mut out = Vec::with_capacity(rows);

    for r in 0..rows {
        let start = r * row_bytes;
        let end = start + row_bytes;
        let w_row = w_buf
            .get(start..end)
            .ok_or_else(|| "AZAAB TRAP: tensor index out of bounds".to_string())?;
        let mut acc: i64 = 0;
        for (b, &w_byte) in w_row.iter().enumerate() {
            *ternary_ops += 4;
            if w_byte == 0 {
                *zero_skips += 4;
                continue;
            }
            let partial = luts[b][w_byte as usize];
            if partial == INVALID_LUT_SENTINEL {
                return Err("AZAAB TRAP: invalid 2-bit ternary t2 encoding".to_string());
            }
            acc += partial;
        }
        if acc < (i32::MIN as i64) || acc > (i32::MAX as i64) {
            return Err("AZAAB TRAP: i32 overflow in tmatvec_lut".to_string());
        }
        out.push(acc as i32);
    }

    Ok(out)
}

#[inline]
fn read_activation_i64(buf: &[u8], idx: usize, dtype: ScalarType) -> Result<i64, String> {
    match dtype {
        ScalarType::T2 => {
            let byte = *buf
                .get(idx >> 2)
                .ok_or_else(|| "AZAAB TRAP: tensor index out of bounds".to_string())?;
            let code = (byte >> ((idx & 3) * 2)) & 0x03;
            match code {
                0 => Ok(0),
                1 => Ok(1),
                2 => Ok(-1),
                _ => Err("AZAAB TRAP: invalid 2-bit ternary t2 encoding".to_string()),
            }
        }
        ScalarType::I8 => Ok(*buf
            .get(idx)
            .ok_or_else(|| "AZAAB TRAP: tensor index out of bounds".to_string())?
            as i8 as i64),
        ScalarType::I32 => {
            let off = idx * 4;
            let slice = buf
                .get(off..off + 4)
                .ok_or_else(|| "AZAAB TRAP: tensor index out of bounds".to_string())?;
            Ok(i32::from_le_bytes(slice.try_into().unwrap()) as i64)
        }
        _ => Err("AZAAB TRAP: unsupported LUT input dtype".to_string()),
    }
}
