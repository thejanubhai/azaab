use std::collections::HashMap;

use crate::ast::{BinaryOp, Type};
use crate::ir::comp_ir::{CompExpr, CompFunction, CompModule, CompStmt};

/// Level 3 IR: Machine IR
/// Concrete static memory slot allocations, byte offsets, frame peaks,
/// and explicit runtime safety trap operations (`TrapBounds`, `TrapOverflow`, `TrapDivZero`).
#[derive(Debug, Clone)]
pub struct MachineModule {
    pub functions: Vec<MachineFunction>,
}

#[derive(Debug, Clone)]
pub struct MachineFunction {
    pub name: String,
    pub slots: Vec<MemorySlot>,
    pub frame_peak_bytes: usize,
    pub ops: Vec<MachineOp>,
}

#[derive(Debug, Clone)]
pub struct MemorySlot {
    pub slot_id: usize,
    pub name: String,
    pub ty: Type,
    pub offset: usize,
    pub size_bytes: usize,
    pub scope_label: String,
}

#[derive(Debug, Clone)]
pub enum MachineOp {
    AllocFrame {
        bytes: usize,
    },
    ZeroSlot {
        slot_id: usize,
        bytes: usize,
    },
    TrapBounds {
        target: String,
    },
    TrapOverflow {
        op: &'static str,
    },
    TrapDivZero,
    T2Unpack {
        target: String,
    },
    T2Pack {
        target: String,
    },
    TdotMulFree {
        weights: String,
    },
    TmatvecSwar {
        weights: String,
    },
    TmatvecLut {
        weights: String,
    },
    StreamMatvec {
        weights: String,
    },
    HyperOp {
        op: &'static str,
    },
    ClampI32,
    LoopBegin {
        var: String,
    },
    LoopEnd {
        var: String,
    },
    ParBegin {
        left_bytes: usize,
        right_bytes: usize,
    },
    ParJoin,
    Call {
        callee: String,
        callee_frame_bytes: usize,
    },
    DeviceCall {
        device: String,
        method: String,
    },
    Return,
}

pub fn lower_machine_ir(comp: &CompModule) -> MachineModule {
    let mut frame_peaks: HashMap<String, usize> = HashMap::new();
    let mut functions = Vec::new();

    // Process in reverse or iterative dependency order? Compute local slots + callee peaks.
    // Call graph is verified acyclic; iterate until frame peaks converge (bounded by fn count).
    for _ in 0..=comp.functions.len() {
        let mut changed = false;
        functions.clear();
        for f in &comp.functions {
            let mf = lower_function(f, &frame_peaks);
            let prev = frame_peaks.insert(f.name.clone(), mf.frame_peak_bytes);
            if prev != Some(mf.frame_peak_bytes) {
                changed = true;
            }
            functions.push(mf);
        }
        if !changed {
            break;
        }
    }

    MachineModule { functions }
}

fn lower_function(func: &CompFunction, callee_peaks: &HashMap<String, usize>) -> MachineFunction {
    let mut slots = Vec::new();
    let mut ops = Vec::new();
    let mut next_slot = 0usize;
    let peak = emit_block(
        &func.body,
        0,
        "fn",
        callee_peaks,
        &mut next_slot,
        &mut slots,
        &mut ops,
    );
    ops.insert(0, MachineOp::AllocFrame { bytes: peak });
    MachineFunction {
        name: func.name.clone(),
        slots,
        frame_peak_bytes: peak,
        ops,
    }
}

fn emit_block(
    stmts: &[CompStmt],
    base_offset: usize,
    scope_label: &str,
    callee_peaks: &HashMap<String, usize>,
    next_slot: &mut usize,
    slots: &mut Vec<MemorySlot>,
    ops: &mut Vec<MachineOp>,
) -> usize {
    let mut cursor = base_offset;
    let mut peak = base_offset;

    for stmt in stmts {
        match stmt {
            CompStmt::Let { name, ty, init, .. } => {
                emit_expr_ops(init, callee_peaks, cursor, &mut peak, ops);
                let size = ty.byte_size();
                if size > 0 {
                    let slot_id = *next_slot;
                    *next_slot += 1;
                    slots.push(MemorySlot {
                        slot_id,
                        name: name.clone(),
                        ty: ty.clone(),
                        offset: cursor,
                        size_bytes: size,
                        scope_label: scope_label.to_string(),
                    });
                    if matches!(init, CompExpr::Zeros(_)) {
                        ops.push(MachineOp::ZeroSlot {
                            slot_id,
                            bytes: size,
                        });
                    }
                    cursor = cursor.saturating_add(size);
                    peak = peak.max(cursor);
                }
            }
            CompStmt::AssignVar { value, .. } => {
                emit_expr_ops(value, callee_peaks, cursor, &mut peak, ops);
            }
            CompStmt::StoreElem {
                target,
                is_ternary,
                indices,
                value,
                ..
            } => {
                for idx in indices {
                    emit_expr_ops(idx, callee_peaks, cursor, &mut peak, ops);
                }
                emit_expr_ops(value, callee_peaks, cursor, &mut peak, ops);
                ops.push(MachineOp::TrapBounds {
                    target: target.clone(),
                });
                if *is_ternary {
                    ops.push(MachineOp::T2Pack {
                        target: target.clone(),
                    });
                }
            }
            CompStmt::For {
                var,
                start,
                end,
                body,
            } => {
                emit_expr_ops(start, callee_peaks, cursor, &mut peak, ops);
                emit_expr_ops(end, callee_peaks, cursor, &mut peak, ops);
                ops.push(MachineOp::LoopBegin { var: var.clone() });
                let child_label = format!("{}.for({})", scope_label, var);
                let child_peak = emit_block(
                    body,
                    cursor,
                    &child_label,
                    callee_peaks,
                    next_slot,
                    slots,
                    ops,
                );
                peak = peak.max(child_peak);
                ops.push(MachineOp::LoopEnd { var: var.clone() });
            }
            CompStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                emit_expr_ops(cond, callee_peaks, cursor, &mut peak, ops);
                let then_peak = emit_block(
                    then_body,
                    cursor,
                    &format!("{}.then", scope_label),
                    callee_peaks,
                    next_slot,
                    slots,
                    ops,
                );
                let else_peak = emit_block(
                    else_body,
                    cursor,
                    &format!("{}.else", scope_label),
                    callee_peaks,
                    next_slot,
                    slots,
                    ops,
                );
                peak = peak.max(then_peak.max(else_peak));
            }
            CompStmt::Par { left, right } => {
                let left_peak = emit_block(
                    left,
                    cursor,
                    &format!("{}.par_left", scope_label),
                    callee_peaks,
                    next_slot,
                    slots,
                    ops,
                );
                let left_bytes = left_peak.saturating_sub(cursor);
                // Place right branch immediately AFTER left branch's peak offset so RAM sums.
                let right_base = cursor.saturating_add(left_bytes);
                let right_peak = emit_block(
                    right,
                    right_base,
                    &format!("{}.par_right", scope_label),
                    callee_peaks,
                    next_slot,
                    slots,
                    ops,
                );
                let right_bytes = right_peak.saturating_sub(right_base);
                ops.push(MachineOp::ParBegin {
                    left_bytes,
                    right_bytes,
                });
                ops.push(MachineOp::ParJoin);
                peak = peak.max(right_peak);
            }
            CompStmt::Return(Some(e)) => {
                emit_expr_ops(e, callee_peaks, cursor, &mut peak, ops);
                ops.push(MachineOp::Return);
            }
            CompStmt::Return(None) => {
                ops.push(MachineOp::Return);
            }
            CompStmt::Eval(e) => {
                emit_expr_ops(e, callee_peaks, cursor, &mut peak, ops);
            }
        }
    }

    peak
}

fn emit_expr_ops(
    expr: &CompExpr,
    callee_peaks: &HashMap<String, usize>,
    cursor: usize,
    peak: &mut usize,
    ops: &mut Vec<MachineOp>,
) {
    match expr {
        CompExpr::TensorLoad {
            name,
            is_ternary,
            indices,
            ..
        } => {
            for i in indices {
                emit_expr_ops(i, callee_peaks, cursor, peak, ops);
            }
            ops.push(MachineOp::TrapBounds {
                target: name.clone(),
            });
            if *is_ternary {
                ops.push(MachineOp::T2Unpack {
                    target: name.clone(),
                });
            }
        }
        CompExpr::Binary { op, left, right } => {
            emit_expr_ops(left, callee_peaks, cursor, peak, ops);
            emit_expr_ops(right, callee_peaks, cursor, peak, ops);
            match op {
                BinaryOp::Add => ops.push(MachineOp::TrapOverflow { op: "add" }),
                BinaryOp::Sub => ops.push(MachineOp::TrapOverflow { op: "sub" }),
                BinaryOp::Mul => ops.push(MachineOp::TrapOverflow { op: "mul" }),
                BinaryOp::Div | BinaryOp::Rem => {
                    ops.push(MachineOp::TrapDivZero);
                    ops.push(MachineOp::TrapOverflow { op: "div" });
                }
                _ => {}
            }
        }
        CompExpr::Unary { operand, .. }
        | CompExpr::Cast { operand, .. }
        | CompExpr::Argmax(operand) => {
            emit_expr_ops(operand, callee_peaks, cursor, peak, ops);
        }
        CompExpr::Call { name, args } => {
            for a in args {
                emit_expr_ops(a, callee_peaks, cursor, peak, ops);
            }
            let callee_frame_bytes = callee_peaks.get(name).copied().unwrap_or(0);
            *peak = (*peak).max(cursor.saturating_add(callee_frame_bytes));
            ops.push(MachineOp::Call {
                callee: name.clone(),
                callee_frame_bytes,
            });
        }
        CompExpr::DeviceCall {
            device,
            method,
            args,
        } => {
            for a in args {
                emit_expr_ops(a, callee_peaks, cursor, peak, ops);
            }
            ops.push(MachineOp::DeviceCall {
                device: device.clone(),
                method: method.clone(),
            });
        }
        CompExpr::Int(_)
        | CompExpr::Float(_)
        | CompExpr::Bool(_)
        | CompExpr::Var(_)
        | CompExpr::Borrow { .. }
        | CompExpr::Zeros(_) => {}
        CompExpr::Tdot {
            weights,
            row,
            input,
        } => {
            emit_expr_ops(row, callee_peaks, cursor, peak, ops);
            emit_expr_ops(input, callee_peaks, cursor, peak, ops);
            ops.push(MachineOp::TrapBounds {
                target: weights.clone(),
            });
            ops.push(MachineOp::TdotMulFree {
                weights: weights.clone(),
            });
        }
        CompExpr::Tmatvec {
            weights,
            input,
            output,
        } => {
            emit_expr_ops(input, callee_peaks, cursor, peak, ops);
            emit_expr_ops(output, callee_peaks, cursor, peak, ops);
            ops.push(MachineOp::TmatvecSwar {
                weights: weights.clone(),
            });
        }
        CompExpr::Clamp { value, lo, hi } => {
            emit_expr_ops(value, callee_peaks, cursor, peak, ops);
            emit_expr_ops(lo, callee_peaks, cursor, peak, ops);
            emit_expr_ops(hi, callee_peaks, cursor, peak, ops);
            ops.push(MachineOp::ClampI32);
        }
        CompExpr::TmatvecLut {
            weights,
            input,
            output,
        } => {
            emit_expr_ops(input, callee_peaks, cursor, peak, ops);
            emit_expr_ops(output, callee_peaks, cursor, peak, ops);
            ops.push(MachineOp::TmatvecLut {
                weights: weights.clone(),
            });
        }
        CompExpr::StreamMatvec {
            weights,
            input,
            output,
        } => {
            emit_expr_ops(input, callee_peaks, cursor, peak, ops);
            emit_expr_ops(output, callee_peaks, cursor, peak, ops);
            ops.push(MachineOp::StreamMatvec {
                weights: weights.clone(),
            });
        }
        CompExpr::Hbind { a, b, output } => {
            emit_expr_ops(a, callee_peaks, cursor, peak, ops);
            emit_expr_ops(b, callee_peaks, cursor, peak, ops);
            emit_expr_ops(output, callee_peaks, cursor, peak, ops);
            ops.push(MachineOp::HyperOp { op: "XOR_BIND" });
        }
        CompExpr::Hpermute { a, shift, output } => {
            emit_expr_ops(a, callee_peaks, cursor, peak, ops);
            emit_expr_ops(shift, callee_peaks, cursor, peak, ops);
            emit_expr_ops(output, callee_peaks, cursor, peak, ops);
            ops.push(MachineOp::HyperOp { op: "ROT_PERMUTE" });
        }
        CompExpr::Hsim { a, b } => {
            emit_expr_ops(a, callee_peaks, cursor, peak, ops);
            emit_expr_ops(b, callee_peaks, cursor, peak, ops);
            ops.push(MachineOp::HyperOp { op: "POPCNT_SIM" });
        }
        CompExpr::Hset { target, idx, bit } => {
            emit_expr_ops(target, callee_peaks, cursor, peak, ops);
            emit_expr_ops(idx, callee_peaks, cursor, peak, ops);
            emit_expr_ops(bit, callee_peaks, cursor, peak, ops);
            ops.push(MachineOp::HyperOp { op: "SET_BIT" });
        }
    }
}

impl MachineModule {
    pub fn pretty_print(&self) -> String {
        let mut out = String::new();
        out.push_str("=== LEVEL 3: MACHINE IR ===\n");
        for f in &self.functions {
            out.push_str(&format!(
                "frame {} (peak = {} B) {{\n",
                f.name, f.frame_peak_bytes
            ));
            out.push_str("  static_slots:\n");
            if f.slots.is_empty() {
                out.push_str("    (none)\n");
            } else {
                for s in &f.slots {
                    out.push_str(&format!(
                        "    slot#{} @ {:>4}..{:<4} ({:>4} B) : {:<12} : {} [{}]\n",
                        s.slot_id,
                        s.offset,
                        s.offset + s.size_bytes,
                        s.size_bytes,
                        s.name,
                        s.ty,
                        s.scope_label
                    ));
                }
            }
            out.push_str("  ops:\n");
            for op in &f.ops {
                out.push_str(&format!("    {}\n", fmt_machine_op(op)));
            }
            out.push_str("}\n");
        }
        out
    }
}

fn fmt_machine_op(op: &MachineOp) -> String {
    match op {
        MachineOp::AllocFrame { bytes } => format!("ALLOC_FRAME {} B", bytes),
        MachineOp::ZeroSlot { slot_id, bytes } => {
            format!("ZERO_SLOT slot#{} ({} B)", slot_id, bytes)
        }
        MachineOp::TrapBounds { target } => format!("TRAP_BOUNDS {}", target),
        MachineOp::TrapOverflow { op } => format!("TRAP_OVERFLOW {}", op),
        MachineOp::TrapDivZero => "TRAP_DIV_ZERO".to_string(),
        MachineOp::T2Unpack { target } => format!("T2_UNPACK {} (I2_S 2-bit)", target),
        MachineOp::T2Pack { target } => format!("T2_PACK {} (I2_S 2-bit)", target),
        MachineOp::TdotMulFree { weights } => {
            format!("TDOT_MULFREE {} (BitNet add/sub, 0 multiplies)", weights)
        }
        MachineOp::TmatvecSwar { weights } => {
            format!(
                "TMATVEC_SWAR {} (fused matvec, 32-weight zero-byte skip)",
                weights
            )
        }
        MachineOp::TmatvecLut { weights } => {
            format!(
                "TMATVEC_LUT {} (T-MAC 256-entry byte lookup, 0 mul)",
                weights
            )
        }
        MachineOp::StreamMatvec { weights } => {
            format!(
                "STREAM_MATVEC {} (Flash/SSD chunk streaming, bounded RAM)",
                weights
            )
        }
        MachineOp::HyperOp { op } => format!("HYPER_{} (u64 bitwise HDC)", op),
        MachineOp::ClampI32 => "CLAMP_I32 (branchless safe bounds)".to_string(),
        MachineOp::LoopBegin { var } => format!("LOOP_BEGIN {}", var),
        MachineOp::LoopEnd { var } => format!("LOOP_END {}", var),
        MachineOp::ParBegin {
            left_bytes,
            right_bytes,
        } => format!(
            "PAR_SUM_BARRIER left={} B + right={} B (= {} B)",
            left_bytes,
            right_bytes,
            left_bytes + right_bytes
        ),
        MachineOp::ParJoin => "PAR_JOIN".to_string(),
        MachineOp::Call {
            callee,
            callee_frame_bytes,
        } => format!("CALL {} (frame +{} B)", callee, callee_frame_bytes),
        MachineOp::DeviceCall { device, method } => {
            format!("CAP_CALL {}.{}", device, method)
        }
        MachineOp::Return => "RET".to_string(),
    }
}
