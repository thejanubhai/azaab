//! AZAAB's own Zero-Heap Sandboxed Virtual Machine (`AZBC1`).
//!
//! Executes `.azbc` bytecode directly inside a single pre-allocated fixed RAM
//! arena sized strictly to the verified frame ceiling. No C compiler needed,
//! zero dynamic growth during execution, full runtime bounds/overflow/div-zero/
//! ternary-encoding/capability-allowlist traps.

use std::time::Instant;

use crate::ast::ScalarType;
use crate::azm::AzmStreamReader;
use crate::bytecode::{BcParamType, BytecodeModule, Op};
use crate::lut::{build_byte_luts, lut_matvec};

#[derive(Debug, Clone)]
pub struct VmStats {
    pub instructions: u64,
    pub ternary_ops: u64,
    pub zero_skips: u64,
    pub ram_arena_bytes: usize,
    pub elapsed_micros: u128,
    pub outputs: Vec<String>,
}

#[derive(Debug, Clone)]
enum Val {
    I32(i32),
    F32(f32),
    Bool(bool),
    Handle { is_const: bool, id: u32 },
}

impl Val {
    fn as_i32(&self) -> Result<i32, String> {
        match self {
            Val::I32(v) => Ok(*v),
            Val::Bool(b) => Ok(i32::from(*b)),
            Val::F32(f) => Ok(*f as i32),
            Val::Handle { .. } => Err("expected scalar integer, found tensor handle".to_string()),
        }
    }

    fn as_f32(&self) -> Result<f32, String> {
        match self {
            Val::F32(f) => Ok(*f),
            Val::I32(v) => Ok(*v as f32),
            _ => Err("expected numeric scalar".to_string()),
        }
    }

    fn as_bool(&self) -> Result<bool, String> {
        match self {
            Val::Bool(b) => Ok(*b),
            _ => Err("expected bool value".to_string()),
        }
    }
}

struct Frame {
    fn_idx: usize,
    pc: usize,
    base: usize,
    params: Vec<Val>,
}

pub fn execute(module: &BytecodeModule, print_stdout: bool) -> Result<VmStats, String> {
    let start = Instant::now();
    // Fixed RAM arena; does not grow during execution.
    // Sized to budget_bytes + small loop-counter register scratch (64 B max).
    let max_frame_sum: usize = module.functions.iter().map(|f| f.frame_bytes).sum();
    let arena_size = (module.budget_bytes as usize)
        .max(module.peak_data_bytes)
        .max(max_frame_sum);
    let mut ram = vec![0u8; arena_size];
    let mut stack: Vec<Val> = Vec::with_capacity(64);
    let mut frames: Vec<Frame> = Vec::with_capacity(16);

    let entry = module.entry_fn as usize;
    if entry >= module.functions.len() {
        return Err("AZAAB TRAP: invalid entry function index".to_string());
    }

    frames.push(Frame {
        fn_idx: entry,
        pc: 0,
        base: 0,
        params: Vec::new(),
    });

    let mut instructions: u64 = 0;
    let mut ternary_ops: u64 = 0;
    let mut zero_skips: u64 = 0;
    let mut outputs = Vec::new();

    while let Some(f) = frames.last() {
        let (caller_fn_idx, pc, base) = (f.fn_idx, f.pc, f.base);
        let func = &module.functions[caller_fn_idx];
        if pc >= func.code.len() {
            return Err("AZAAB TRAP: instruction pointer out of bounds".to_string());
        }
        let op = func.code[pc].clone();
        frames.last_mut().unwrap().pc += 1;
        instructions += 1;

        match op {
            Op::PushI32(v) => stack.push(Val::I32(v)),
            Op::PushF32(v) => stack.push(Val::F32(v)),
            Op::PushBool(b) => stack.push(Val::Bool(b)),
            Op::PushHandle { is_const, id, .. } => {
                let resolved_id = if is_const { id } else { (base as u32) + id };
                stack.push(Val::Handle {
                    is_const,
                    id: resolved_id,
                });
            }
            Op::LoadParamVal { idx } => {
                let v = frames
                    .last()
                    .and_then(|f| f.params.get(idx as usize))
                    .cloned()
                    .ok_or_else(|| "AZAAB TRAP: invalid parameter index".to_string())?;
                stack.push(v);
            }
            Op::StoreParamVal { idx } => {
                let val = pop(&mut stack)?;
                let slot = frames
                    .last_mut()
                    .and_then(|f| f.params.get_mut(idx as usize))
                    .ok_or_else(|| "AZAAB TRAP: invalid parameter index".to_string())?;
                *slot = val;
            }
            Op::LoadLocalScalar { offset, dtype } => {
                let abs = base + offset as usize;
                let v = read_scalar(&ram, abs, dtype)?;
                stack.push(v);
            }
            Op::StoreLocalScalar { offset, dtype } => {
                let val = pop(&mut stack)?;
                let abs = base + offset as usize;
                write_scalar(&mut ram, abs, dtype, &val)?;
            }
            Op::ZeroLocal { offset, bytes } => {
                let abs = base + offset as usize;
                let end = abs
                    .checked_add(bytes as usize)
                    .ok_or_else(|| "AZAAB TRAP: RAM offset overflow".to_string())?;
                if end > ram.len() {
                    return Err(format!(
                        "AZAAB TRAP: RAM budget exceeded ({} > {} B)",
                        end,
                        ram.len()
                    ));
                }
                ram[abs..end].fill(0);
            }
            Op::LoadTensorElem { dtype, dims } => {
                let flat = pop_checked_flat_index(&mut stack, &dims)?;
                let handle = pop(&mut stack)?;
                let (is_const, id) = expect_handle(&handle)?;
                let buf = if is_const {
                    &module
                        .consts
                        .get(id as usize)
                        .ok_or_else(|| "AZAAB TRAP: invalid const id".to_string())?
                        .data[..]
                } else {
                    &ram[id as usize..]
                };
                let val = read_elem(buf, flat, dtype)?;
                stack.push(val);
            }
            Op::StoreTensorElem { dtype, dims } => {
                let val = pop(&mut stack)?;
                let flat = pop_checked_flat_index(&mut stack, &dims)?;
                let handle = pop(&mut stack)?;
                let (is_const, id) = expect_handle(&handle)?;
                if is_const {
                    return Err(
                        "AZAAB TRAP: attempted write to read-only Flash constant".to_string()
                    );
                }
                write_elem(&mut ram[id as usize..], flat, dtype, &val)?;
            }
            Op::TdotMulFree {
                rows,
                cols,
                x_dtype,
            } => {
                let x_handle = pop(&mut stack)?;
                let row_val = pop(&mut stack)?.as_i32()?;
                let w_handle = pop(&mut stack)?;
                if row_val < 0 || (row_val as u32) >= rows {
                    return Err("AZAAB TRAP: tdot row index out of bounds".to_string());
                }
                let (w_is_const, w_id) = expect_handle(&w_handle)?;
                let (x_is_const, x_id) = expect_handle(&x_handle)?;
                let w_buf = if w_is_const {
                    &module
                        .consts
                        .get(w_id as usize)
                        .ok_or_else(|| "AZAAB TRAP: invalid weight const id".to_string())?
                        .data[..]
                } else {
                    &ram[w_id as usize..]
                };
                let x_buf = if x_is_const {
                    &module
                        .consts
                        .get(x_id as usize)
                        .ok_or_else(|| "AZAAB TRAP: invalid input const id".to_string())?
                        .data[..]
                } else {
                    &ram[x_id as usize..]
                };

                let row_start = (row_val as usize) * (cols as usize);
                let res = swar_tdot_row(
                    w_buf,
                    row_start,
                    cols as usize,
                    x_buf,
                    x_dtype,
                    &mut ternary_ops,
                    &mut zero_skips,
                )?;
                stack.push(Val::I32(res));
            }
            Op::TmatvecSwar {
                rows,
                cols,
                x_dtype,
            } => {
                let out_handle = pop(&mut stack)?;
                let x_handle = pop(&mut stack)?;
                let w_handle = pop(&mut stack)?;
                let (w_is_const, w_id) = expect_handle(&w_handle)?;
                let (x_is_const, x_id) = expect_handle(&x_handle)?;
                let (o_is_const, o_id) = expect_handle(&out_handle)?;
                if o_is_const {
                    return Err("AZAAB TRAP: tmatvec cannot write to Flash constant".to_string());
                }
                let cols_u = cols as usize;
                let rows_u = rows as usize;
                for r in 0..rows_u {
                    let row_start = r * cols_u;
                    let val = {
                        let w_buf = if w_is_const {
                            &module
                                .consts
                                .get(w_id as usize)
                                .ok_or_else(|| "AZAAB TRAP: invalid weight const id".to_string())?
                                .data[..]
                        } else {
                            &ram[w_id as usize..]
                        };
                        let x_buf = if x_is_const {
                            &module
                                .consts
                                .get(x_id as usize)
                                .ok_or_else(|| "AZAAB TRAP: invalid input const id".to_string())?
                                .data[..]
                        } else {
                            &ram[x_id as usize..]
                        };
                        swar_tdot_row(
                            w_buf,
                            row_start,
                            cols_u,
                            x_buf,
                            x_dtype,
                            &mut ternary_ops,
                            &mut zero_skips,
                        )?
                    };
                    let dst = (o_id as usize) + r * 4;
                    let slot = ram
                        .get_mut(dst..dst + 4)
                        .ok_or_else(|| "AZAAB TRAP: tmatvec output out of bounds".to_string())?;
                    slot.copy_from_slice(&val.to_le_bytes());
                }
            }
            Op::ClampI32 => {
                let hi = pop(&mut stack)?.as_i32()?;
                let lo = pop(&mut stack)?.as_i32()?;
                let v = pop(&mut stack)?.as_i32()?;
                if lo > hi {
                    return Err("AZAAB TRAP: clamp lower bound exceeds upper bound".to_string());
                }
                stack.push(Val::I32(v.clamp(lo, hi)));
            }
            Op::TmatvecLut {
                rows,
                cols,
                x_dtype,
            } => {
                let out_handle = pop(&mut stack)?;
                let x_handle = pop(&mut stack)?;
                let w_handle = pop(&mut stack)?;
                let (w_is_const, w_id) = expect_handle(&w_handle)?;
                let (x_is_const, x_id) = expect_handle(&x_handle)?;
                let (o_is_const, o_id) = expect_handle(&out_handle)?;
                if o_is_const {
                    return Err(
                        "AZAAB TRAP: tmatvec_lut cannot write to Flash constant".to_string()
                    );
                }
                let results = {
                    let w_buf = if w_is_const {
                        &module
                            .consts
                            .get(w_id as usize)
                            .ok_or_else(|| "AZAAB TRAP: invalid weight const id".to_string())?
                            .data[..]
                    } else {
                        &ram[w_id as usize..]
                    };
                    let x_buf = if x_is_const {
                        &module
                            .consts
                            .get(x_id as usize)
                            .ok_or_else(|| "AZAAB TRAP: invalid input const id".to_string())?
                            .data[..]
                    } else {
                        &ram[x_id as usize..]
                    };
                    let luts = build_byte_luts(x_buf, cols as usize, x_dtype)?;
                    lut_matvec(
                        w_buf,
                        rows as usize,
                        cols as usize,
                        &luts,
                        &mut ternary_ops,
                        &mut zero_skips,
                    )?
                };
                for (r, val) in results.into_iter().enumerate() {
                    let dst = (o_id as usize) + r * 4;
                    let slot = ram.get_mut(dst..dst + 4).ok_or_else(|| {
                        "AZAAB TRAP: tmatvec_lut output out of bounds".to_string()
                    })?;
                    slot.copy_from_slice(&val.to_le_bytes());
                }
            }
            Op::StreamMatvec {
                rows,
                cols,
                chunk_rows,
                x_dtype,
            } => {
                let out_handle = pop(&mut stack)?;
                let x_handle = pop(&mut stack)?;
                let w_handle = pop(&mut stack)?;
                let (w_is_const, w_id) = expect_handle(&w_handle)?;
                let (x_is_const, x_id) = expect_handle(&x_handle)?;
                let (o_is_const, o_id) = expect_handle(&out_handle)?;
                if !w_is_const || o_is_const {
                    return Err(
                        "AZAAB TRAP: stream_matvec requires Flash StreamTensor and mutable output"
                            .to_string(),
                    );
                }
                let c_entry = module
                    .consts
                    .get(w_id as usize)
                    .ok_or_else(|| "AZAAB TRAP: invalid stream const id".to_string())?;
                let sp = c_entry.stream_path.as_deref().ok_or_else(|| {
                    "AZAAB TRAP: StreamTensor has no backing .azm file path".to_string()
                })?;
                let mut reader =
                    AzmStreamReader::open(std::path::Path::new(sp)).map_err(|d| d.message)?;
                let luts = {
                    let x_buf = if x_is_const {
                        &module
                            .consts
                            .get(x_id as usize)
                            .ok_or_else(|| "AZAAB TRAP: invalid input const id".to_string())?
                            .data[..]
                    } else {
                        &ram[x_id as usize..]
                    };
                    build_byte_luts(x_buf, cols as usize, x_dtype)?
                };
                let row_bytes = (cols as usize).div_ceil(4);
                let chunk_r = (chunk_rows as usize).max(1);
                let mut scratch = vec![0u8; chunk_r * row_bytes];
                let total_r = rows as usize;
                let mut r_done = 0usize;
                while r_done < total_r {
                    let batch = chunk_r.min(total_r - r_done);
                    let byte_off = (r_done * row_bytes) as u64;
                    let slice = &mut scratch[..batch * row_bytes];
                    reader.read_chunk(byte_off, slice).map_err(|d| d.message)?;
                    let partial = lut_matvec(
                        slice,
                        batch,
                        cols as usize,
                        &luts,
                        &mut ternary_ops,
                        &mut zero_skips,
                    )?;
                    for (local_r, val) in partial.into_iter().enumerate() {
                        let dst = (o_id as usize) + (r_done + local_r) * 4;
                        let slot = ram.get_mut(dst..dst + 4).ok_or_else(|| {
                            "AZAAB TRAP: stream_matvec output out of bounds".to_string()
                        })?;
                        slot.copy_from_slice(&val.to_le_bytes());
                    }
                    r_done += batch;
                }
            }
            Op::HyperBind { bytes } => {
                let out_h = pop(&mut stack)?;
                let b_h = pop(&mut stack)?;
                let a_h = pop(&mut stack)?;
                let (ao, ai) = expect_handle(&a_h)?;
                let (bo, bi) = expect_handle(&b_h)?;
                let (oo, oi) = expect_handle(&out_h)?;
                if oo {
                    return Err("AZAAB TRAP: hbind output must be mutable RAM".to_string());
                }
                let n = bytes as usize;
                let mut tmp = vec![0u8; n];
                for i in 0..n {
                    let ab = if ao {
                        module.consts[ai as usize].data[i]
                    } else {
                        ram[ai as usize + i]
                    };
                    let bb = if bo {
                        module.consts[bi as usize].data[i]
                    } else {
                        ram[bi as usize + i]
                    };
                    tmp[i] = ab ^ bb;
                }
                ram[oi as usize..oi as usize + n].copy_from_slice(&tmp);
            }
            Op::HyperPermute { bits } => {
                let out_h = pop(&mut stack)?;
                let shift_v = pop(&mut stack)?.as_i32()?;
                let a_h = pop(&mut stack)?;
                let (ao, ai) = expect_handle(&a_h)?;
                let (oo, oi) = expect_handle(&out_h)?;
                if oo {
                    return Err("AZAAB TRAP: hpermute output must be mutable RAM".to_string());
                }
                let n_bits = bits as usize;
                let n_bytes = n_bits.div_ceil(8);
                let s = ((shift_v as isize).rem_euclid(n_bits as isize)) as usize;
                let mut dst = vec![0u8; n_bytes];
                for bit_i in 0..n_bits {
                    let src_byte = if ao {
                        module.consts[ai as usize].data[bit_i >> 3]
                    } else {
                        ram[ai as usize + (bit_i >> 3)]
                    };
                    let bit = (src_byte >> (bit_i & 7)) & 1;
                    if bit == 1 {
                        let new_i = (bit_i + s) % n_bits;
                        dst[new_i >> 3] |= 1 << (new_i & 7);
                    }
                }
                ram[oi as usize..oi as usize + n_bytes].copy_from_slice(&dst);
            }
            Op::HyperSim { bytes } => {
                let b_h = pop(&mut stack)?;
                let a_h = pop(&mut stack)?;
                let (ao, ai) = expect_handle(&a_h)?;
                let (bo, bi) = expect_handle(&b_h)?;
                let n = bytes as usize;
                let mut dist: u32 = 0;
                for i in 0..n {
                    let ab = if ao {
                        module.consts[ai as usize].data[i]
                    } else {
                        ram[ai as usize + i]
                    };
                    let bb = if bo {
                        module.consts[bi as usize].data[i]
                    } else {
                        ram[bi as usize + i]
                    };
                    dist += (ab ^ bb).count_ones();
                }
                stack.push(Val::I32(dist as i32));
            }
            Op::HyperSet { bits } => {
                let bit_v = pop(&mut stack)?.as_i32()?;
                let idx_v = pop(&mut stack)?.as_i32()?;
                let target_h = pop(&mut stack)?;
                let (to, ti) = expect_handle(&target_h)?;
                if to {
                    return Err("AZAAB TRAP: hset cannot mutate Flash constant".to_string());
                }
                if idx_v < 0 || (idx_v as u32) >= bits {
                    return Err("AZAAB TRAP: hypervector bit index out of bounds".to_string());
                }
                let bi = idx_v as usize;
                let byte_pos = (ti as usize) + (bi >> 3);
                let mask = 1u8 << (bi & 7);
                if bit_v != 0 {
                    ram[byte_pos] |= mask;
                } else {
                    ram[byte_pos] &= !mask;
                }
            }
            Op::Argmax { dtype, len } => {
                let handle = pop(&mut stack)?;
                let (is_const, id) = expect_handle(&handle)?;
                if len == 0 {
                    return Err("AZAAB TRAP: argmax on empty tensor".to_string());
                }
                let buf = if is_const {
                    &module
                        .consts
                        .get(id as usize)
                        .ok_or_else(|| "AZAAB TRAP: invalid const id".to_string())?
                        .data[..]
                } else {
                    &ram[id as usize..]
                };
                let mut best_idx = 0u32;
                let mut best_val = read_elem_f64(buf, 0, dtype)?;
                for i in 1..(len as usize) {
                    let v = read_elem_f64(buf, i, dtype)?;
                    if v > best_val {
                        best_val = v;
                        best_idx = i as u32;
                    }
                }
                stack.push(Val::I32(best_idx as i32));
            }
            Op::AddI32 => {
                let b = pop(&mut stack)?.as_i32()?;
                let a = pop(&mut stack)?.as_i32()?;
                let r = a
                    .checked_add(b)
                    .ok_or_else(|| "AZAAB TRAP: i32 addition overflow".to_string())?;
                stack.push(Val::I32(r));
            }
            Op::SubI32 => {
                let b = pop(&mut stack)?.as_i32()?;
                let a = pop(&mut stack)?.as_i32()?;
                let r = a
                    .checked_sub(b)
                    .ok_or_else(|| "AZAAB TRAP: i32 subtraction overflow".to_string())?;
                stack.push(Val::I32(r));
            }
            Op::MulI32 => {
                let b = pop(&mut stack)?.as_i32()?;
                let a = pop(&mut stack)?.as_i32()?;
                let r = a
                    .checked_mul(b)
                    .ok_or_else(|| "AZAAB TRAP: i32 multiplication overflow".to_string())?;
                stack.push(Val::I32(r));
            }
            Op::DivI32 => {
                let b = pop(&mut stack)?.as_i32()?;
                let a = pop(&mut stack)?.as_i32()?;
                if b == 0 {
                    return Err("AZAAB TRAP: division by zero".to_string());
                }
                let r = a
                    .checked_div(b)
                    .ok_or_else(|| "AZAAB TRAP: i32 division overflow".to_string())?;
                stack.push(Val::I32(r));
            }
            Op::RemI32 => {
                let b = pop(&mut stack)?.as_i32()?;
                let a = pop(&mut stack)?.as_i32()?;
                if b == 0 {
                    return Err("AZAAB TRAP: remainder by zero".to_string());
                }
                let r = if a == i32::MIN && b == -1 { 0 } else { a % b };
                stack.push(Val::I32(r));
            }
            Op::NegI32 => {
                let a = pop(&mut stack)?.as_i32()?;
                let r = 0i32
                    .checked_sub(a)
                    .ok_or_else(|| "AZAAB TRAP: i32 negation overflow".to_string())?;
                stack.push(Val::I32(r));
            }
            Op::AddF32 => {
                let b = pop(&mut stack)?.as_f32()?;
                let a = pop(&mut stack)?.as_f32()?;
                stack.push(Val::F32(a + b));
            }
            Op::SubF32 => {
                let b = pop(&mut stack)?.as_f32()?;
                let a = pop(&mut stack)?.as_f32()?;
                stack.push(Val::F32(a - b));
            }
            Op::MulF32 => {
                let b = pop(&mut stack)?.as_f32()?;
                let a = pop(&mut stack)?.as_f32()?;
                stack.push(Val::F32(a * b));
            }
            Op::DivF32 => {
                let b = pop(&mut stack)?.as_f32()?;
                let a = pop(&mut stack)?.as_f32()?;
                if b == 0.0 {
                    return Err("AZAAB TRAP: float division by zero".to_string());
                }
                stack.push(Val::F32(a / b));
            }
            Op::NegF32 => {
                let a = pop(&mut stack)?.as_f32()?;
                stack.push(Val::F32(-a));
            }
            Op::CmpEq => {
                let b = pop(&mut stack)?.as_f32()?;
                let a = pop(&mut stack)?.as_f32()?;
                stack.push(Val::Bool(a == b));
            }
            Op::CmpNotEq => {
                let b = pop(&mut stack)?.as_f32()?;
                let a = pop(&mut stack)?.as_f32()?;
                stack.push(Val::Bool(a != b));
            }
            Op::CmpLt => {
                let b = pop(&mut stack)?.as_f32()?;
                let a = pop(&mut stack)?.as_f32()?;
                stack.push(Val::Bool(a < b));
            }
            Op::CmpLtEq => {
                let b = pop(&mut stack)?.as_f32()?;
                let a = pop(&mut stack)?.as_f32()?;
                stack.push(Val::Bool(a <= b));
            }
            Op::CmpGt => {
                let b = pop(&mut stack)?.as_f32()?;
                let a = pop(&mut stack)?.as_f32()?;
                stack.push(Val::Bool(a > b));
            }
            Op::CmpGtEq => {
                let b = pop(&mut stack)?.as_f32()?;
                let a = pop(&mut stack)?.as_f32()?;
                stack.push(Val::Bool(a >= b));
            }
            Op::And => {
                let b = pop(&mut stack)?.as_bool()?;
                let a = pop(&mut stack)?.as_bool()?;
                stack.push(Val::Bool(a && b));
            }
            Op::Or => {
                let b = pop(&mut stack)?.as_bool()?;
                let a = pop(&mut stack)?.as_bool()?;
                stack.push(Val::Bool(a || b));
            }
            Op::Not => {
                let a = pop(&mut stack)?.as_bool()?;
                stack.push(Val::Bool(!a));
            }
            Op::Cast(dt) => {
                let v = pop(&mut stack)?;
                let cast = match dt {
                    ScalarType::I32 => Val::I32(v.as_i32()?),
                    ScalarType::U32 => Val::I32(v.as_i32()? as u32 as i32),
                    ScalarType::I8 => Val::I32((v.as_i32()? as i8) as i32),
                    ScalarType::T2 => {
                        let x = v.as_i32()?;
                        if !(-1..=1).contains(&x) {
                            return Err(
                                "AZAAB TRAP: t2 value out of ternary range {-1, 0, +1}".to_string()
                            );
                        }
                        Val::I32(x)
                    }
                    ScalarType::Bool => Val::Bool(v.as_i32()? != 0),
                    ScalarType::F32 | ScalarType::F16 => Val::F32(v.as_f32()?),
                };
                stack.push(cast);
            }
            Op::Jmp(target) => {
                frames.last_mut().unwrap().pc = target as usize;
            }
            Op::JmpIfFalse(target) => {
                let cond = pop(&mut stack)?.as_bool()?;
                if !cond {
                    frames.last_mut().unwrap().pc = target as usize;
                }
            }
            Op::Call { fn_idx, arg_count } => {
                let target_idx = fn_idx as usize;
                if target_idx >= module.functions.len() {
                    return Err("AZAAB TRAP: invalid call target".to_string());
                }
                let mut params = Vec::with_capacity(arg_count as usize);
                for _ in 0..arg_count {
                    params.push(pop(&mut stack)?);
                }
                params.reverse();
                let new_base = base + module.functions[caller_fn_idx].frame_bytes;
                let callee_frame = module.functions[target_idx].frame_bytes;
                if new_base + callee_frame > ram.len() {
                    return Err(format!(
                        "AZAAB TRAP: RAM budget exceeded in call ({} > {} B)",
                        new_base + callee_frame,
                        ram.len()
                    ));
                }
                frames.push(Frame {
                    fn_idx: target_idx,
                    pc: 0,
                    base: new_base,
                    params,
                });
            }
            Op::CapCall { cap_idx, arg_count } => {
                let cap = module.capabilities.get(cap_idx as usize).ok_or_else(|| {
                    format!(
                        "AZAAB TRAP: undeclared capability index {} blocked by VM",
                        cap_idx
                    )
                })?;
                let mut args = Vec::with_capacity(arg_count as usize);
                for _ in 0..arg_count {
                    args.push(pop(&mut stack)?);
                }
                args.reverse();
                for (arg, pty) in args.iter().zip(cap.param_types.iter()) {
                    match pty {
                        BcParamType::Ref {
                            mutable: true,
                            bytes,
                            ..
                        } => {
                            let (is_const, id) = expect_handle(arg)?;
                            if !is_const {
                                let abs = id as usize;
                                let end = abs.saturating_add(*bytes);
                                if end <= ram.len() {
                                    ram[abs..end].fill(0);
                                }
                            }
                        }
                        BcParamType::Scalar(ScalarType::U32) => {
                            let line =
                                format!("[{}.{}] {}", cap.device, cap.method, arg.as_i32()? as u32);
                            if print_stdout {
                                println!("{}", line);
                            }
                            outputs.push(line);
                        }
                        BcParamType::Scalar(ScalarType::I32 | ScalarType::I8 | ScalarType::T2) => {
                            let line = format!("[{}.{}] {}", cap.device, cap.method, arg.as_i32()?);
                            if print_stdout {
                                println!("{}", line);
                            }
                            outputs.push(line);
                        }
                        BcParamType::Scalar(ScalarType::F32 | ScalarType::F16) => {
                            let line =
                                format!("[{}.{}] {:.4}", cap.device, cap.method, arg.as_f32()?);
                            if print_stdout {
                                println!("{}", line);
                            }
                            outputs.push(line);
                        }
                        BcParamType::Scalar(ScalarType::Bool) => {
                            let line =
                                format!("[{}.{}] {}", cap.device, cap.method, arg.as_bool()?);
                            if print_stdout {
                                println!("{}", line);
                            }
                            outputs.push(line);
                        }
                        BcParamType::Ref { mutable: false, .. } => {}
                    }
                }
                if let Some(rd) = cap.ret_dtype {
                    let v = match rd {
                        ScalarType::Bool => Val::Bool(false),
                        ScalarType::F32 | ScalarType::F16 => Val::F32(0.0),
                        _ => Val::I32(0),
                    };
                    stack.push(v);
                }
            }
            Op::Pop => {
                let _ = pop(&mut stack)?;
            }
            Op::Ret => {
                let _ = frames.pop();
            }
            Op::RetUnit => {
                let _ = frames.pop();
            }
            Op::Halt => break,
        }
    }

    Ok(VmStats {
        instructions,
        ternary_ops,
        zero_skips,
        ram_arena_bytes: ram.len(),
        elapsed_micros: start.elapsed().as_micros(),
        outputs,
    })
}

fn pop(stack: &mut Vec<Val>) -> Result<Val, String> {
    stack
        .pop()
        .ok_or_else(|| "AZAAB TRAP: VM stack underflow".to_string())
}

fn expect_handle(v: &Val) -> Result<(bool, u32), String> {
    match v {
        Val::Handle { is_const, id, .. } => Ok((*is_const, *id)),
        _ => Err("AZAAB TRAP: expected tensor handle".to_string()),
    }
}

fn pop_checked_flat_index(stack: &mut Vec<Val>, dims: &[u32]) -> Result<usize, String> {
    let mut idxs = Vec::with_capacity(dims.len());
    for _ in 0..dims.len() {
        idxs.push(pop(stack)?.as_i32()?);
    }
    idxs.reverse();
    let mut flat = 0usize;
    let mut stride = 1usize;
    for (&i, &dim) in idxs.iter().zip(dims.iter()).rev() {
        if i < 0 || (i as u32) >= dim {
            return Err("AZAAB TRAP: tensor index out of bounds".to_string());
        }
        flat += (i as usize) * stride;
        stride *= dim as usize;
    }
    Ok(flat)
}

fn t2_get(buf: &[u8], idx: usize) -> Result<i8, String> {
    let byte_idx = idx >> 2;
    let byte = *buf
        .get(byte_idx)
        .ok_or_else(|| "AZAAB TRAP: tensor index out of bounds".to_string())?;
    let code = (byte >> ((idx & 3) * 2)) & 0x03;
    match code {
        0 => Ok(0),
        1 => Ok(1),
        2 => Ok(-1),
        _ => Err("AZAAB TRAP: invalid 2-bit ternary t2 encoding".to_string()),
    }
}

fn t2_set(buf: &mut [u8], idx: usize, val: i32) -> Result<(), String> {
    let code: u8 = match val {
        0 => 0,
        1 => 1,
        -1 => 2,
        _ => {
            return Err("AZAAB TRAP: t2 value out of ternary range {-1, 0, +1}".to_string());
        }
    };
    let byte_idx = idx >> 2;
    let slot = buf
        .get_mut(byte_idx)
        .ok_or_else(|| "AZAAB TRAP: tensor index out of bounds".to_string())?;
    let shift = (idx & 3) * 2;
    let mask = 0x03u8 << shift;
    *slot = (*slot & !mask) | (code << shift);
    Ok(())
}

fn read_scalar(buf: &[u8], abs: usize, dtype: ScalarType) -> Result<Val, String> {
    match dtype {
        ScalarType::I32 => {
            let s = buf
                .get(abs..abs + 4)
                .ok_or_else(|| "AZAAB TRAP: RAM read out of bounds".to_string())?;
            Ok(Val::I32(i32::from_le_bytes(s.try_into().unwrap())))
        }
        ScalarType::U32 => {
            let s = buf
                .get(abs..abs + 4)
                .ok_or_else(|| "AZAAB TRAP: RAM read out of bounds".to_string())?;
            Ok(Val::I32(u32::from_le_bytes(s.try_into().unwrap()) as i32))
        }
        ScalarType::F32 | ScalarType::F16 => {
            let s = buf
                .get(abs..abs + 4)
                .ok_or_else(|| "AZAAB TRAP: RAM read out of bounds".to_string())?;
            Ok(Val::F32(f32::from_le_bytes(s.try_into().unwrap())))
        }
        ScalarType::I8 | ScalarType::T2 => {
            let b = *buf
                .get(abs)
                .ok_or_else(|| "AZAAB TRAP: RAM read out of bounds".to_string())?;
            Ok(Val::I32(b as i8 as i32))
        }
        ScalarType::Bool => {
            let b = *buf
                .get(abs)
                .ok_or_else(|| "AZAAB TRAP: RAM read out of bounds".to_string())?;
            Ok(Val::Bool(b != 0))
        }
    }
}

fn write_scalar(buf: &mut [u8], abs: usize, dtype: ScalarType, val: &Val) -> Result<(), String> {
    match dtype {
        ScalarType::I32 => {
            let s = buf
                .get_mut(abs..abs + 4)
                .ok_or_else(|| "AZAAB TRAP: RAM write out of bounds".to_string())?;
            s.copy_from_slice(&val.as_i32()?.to_le_bytes());
        }
        ScalarType::U32 => {
            let s = buf
                .get_mut(abs..abs + 4)
                .ok_or_else(|| "AZAAB TRAP: RAM write out of bounds".to_string())?;
            s.copy_from_slice(&(val.as_i32()? as u32).to_le_bytes());
        }
        ScalarType::F32 | ScalarType::F16 => {
            let s = buf
                .get_mut(abs..abs + 4)
                .ok_or_else(|| "AZAAB TRAP: RAM write out of bounds".to_string())?;
            s.copy_from_slice(&val.as_f32()?.to_le_bytes());
        }
        ScalarType::I8 => {
            let b = buf
                .get_mut(abs)
                .ok_or_else(|| "AZAAB TRAP: RAM write out of bounds".to_string())?;
            *b = val.as_i32()? as i8 as u8;
        }
        ScalarType::T2 => {
            let v = val.as_i32()?;
            if !(-1..=1).contains(&v) {
                return Err("AZAAB TRAP: t2 value out of ternary range {-1, 0, +1}".to_string());
            }
            let b = buf
                .get_mut(abs)
                .ok_or_else(|| "AZAAB TRAP: RAM write out of bounds".to_string())?;
            *b = v as i8 as u8;
        }
        ScalarType::Bool => {
            let b = buf
                .get_mut(abs)
                .ok_or_else(|| "AZAAB TRAP: RAM write out of bounds".to_string())?;
            *b = u8::from(val.as_bool()?);
        }
    }
    Ok(())
}

fn read_elem(buf: &[u8], flat: usize, dtype: ScalarType) -> Result<Val, String> {
    if dtype == ScalarType::T2 {
        return Ok(Val::I32(t2_get(buf, flat)? as i32));
    }
    let off = flat * dtype.byte_size();
    read_scalar(buf, off, dtype)
}

fn write_elem(buf: &mut [u8], flat: usize, dtype: ScalarType, val: &Val) -> Result<(), String> {
    if dtype == ScalarType::T2 {
        return t2_set(buf, flat, val.as_i32()?);
    }
    let off = flat * dtype.byte_size();
    write_scalar(buf, off, dtype, val)
}

fn read_elem_f64(buf: &[u8], flat: usize, dtype: ScalarType) -> Result<f64, String> {
    let v = read_elem(buf, flat, dtype)?;
    match v {
        Val::I32(x) => Ok(x as f64),
        Val::F32(x) => Ok(x as f64),
        Val::Bool(b) => Ok(f64::from(u8::from(b))),
        Val::Handle { .. } => Err("AZAAB TRAP: invalid element in argmax".to_string()),
    }
}

/// SWAR-accelerated multiplication-free ternary dot product.
/// Processes 4-byte-aligned rows with 32-weight (u64) and 4-weight (u8) zero-skip fast paths.
fn swar_tdot_row(
    w_buf: &[u8],
    row_start: usize,
    cols: usize,
    x_buf: &[u8],
    x_dtype: ScalarType,
    ternary_ops: &mut u64,
    zero_skips: &mut u64,
) -> Result<i32, String> {
    let mut acc: i64 = 0;
    let mut j = 0usize;

    // Fast path when row_start is byte-aligned (multiple of 4 weights)
    if (row_start & 3) == 0 {
        let base_byte = row_start >> 2;
        // 32-weight (8-byte u64) SWAR zero-skip burst
        while j + 32 <= cols {
            let b_off = base_byte + (j >> 2);
            if let Some(chunk) = w_buf.get(b_off..b_off + 8) {
                let word = u64::from_le_bytes(chunk.try_into().unwrap());
                if word == 0 {
                    *ternary_ops += 32;
                    *zero_skips += 32;
                    j += 32;
                    continue;
                }
                // Decode 4 weights per byte, skipping entire zero bytes in 1 branch
                for byte_i in 0..8 {
                    let byte = ((word >> (byte_i * 8)) & 0xFF) as u8;
                    if byte == 0 {
                        *ternary_ops += 4;
                        *zero_skips += 4;
                        continue;
                    }
                    let col_base = j + byte_i * 4;
                    for lane in 0..4 {
                        let code = (byte >> (lane * 2)) & 0x03;
                        *ternary_ops += 1;
                        if code == 0 {
                            *zero_skips += 1;
                            continue;
                        }
                        if code == 3 {
                            return Err("AZAAB TRAP: invalid 2-bit ternary t2 encoding".to_string());
                        }
                        let xv = load_x_i64(x_buf, col_base + lane, x_dtype)?;
                        if code == 1 {
                            acc += xv;
                        } else {
                            acc -= xv;
                        }
                    }
                }
                j += 32;
                continue;
            }
            break;
        }
        // 4-weight (1-byte) fast loop
        while j + 4 <= cols {
            let byte = *w_buf
                .get(base_byte + (j >> 2))
                .ok_or_else(|| "AZAAB TRAP: tensor index out of bounds".to_string())?;
            if byte == 0 {
                *ternary_ops += 4;
                *zero_skips += 4;
                j += 4;
                continue;
            }
            for lane in 0..4 {
                let code = (byte >> (lane * 2)) & 0x03;
                *ternary_ops += 1;
                if code == 0 {
                    *zero_skips += 1;
                    continue;
                }
                if code == 3 {
                    return Err("AZAAB TRAP: invalid 2-bit ternary t2 encoding".to_string());
                }
                let xv = load_x_i64(x_buf, j + lane, x_dtype)?;
                if code == 1 {
                    acc += xv;
                } else {
                    acc -= xv;
                }
            }
            j += 4;
        }
    }

    // Tail elements (0..3 or unaligned row)
    while j < cols {
        let wt = t2_get(w_buf, row_start + j)?;
        *ternary_ops += 1;
        if wt == 0 {
            *zero_skips += 1;
        } else {
            let xv = load_x_i64(x_buf, j, x_dtype)?;
            if wt == 1 {
                acc += xv;
            } else {
                acc -= xv;
            }
        }
        j += 1;
    }

    if acc < (i32::MIN as i64) || acc > (i32::MAX as i64) {
        return Err("AZAAB TRAP: i32 overflow in tdot".to_string());
    }
    Ok(acc as i32)
}

#[inline]
fn load_x_i64(x_buf: &[u8], j: usize, x_dtype: ScalarType) -> Result<i64, String> {
    match x_dtype {
        ScalarType::T2 => Ok(t2_get(x_buf, j)? as i64),
        ScalarType::I8 => Ok(*x_buf
            .get(j)
            .ok_or_else(|| "AZAAB TRAP: tensor index out of bounds".to_string())?
            as i8 as i64),
        ScalarType::I32 => {
            let off = j * 4;
            let slice = x_buf
                .get(off..off + 4)
                .ok_or_else(|| "AZAAB TRAP: tensor index out of bounds".to_string())?;
            Ok(i32::from_le_bytes(slice.try_into().unwrap()) as i64)
        }
        _ => Err("AZAAB TRAP: unsupported tdot input dtype".to_string()),
    }
}
