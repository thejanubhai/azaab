//! Static Scratchpad Arena Optimizer (Last-Use Liveness Interval Coloring).
//!
//! Analyzes exact `[def_step, last_use_step]` live intervals for every top-level
//! stack buffer inside each function. Non-overlapping buffers automatically share
//! the same static RAM byte offset, shrinking peak RAM without changing source code.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::comp_ir::{CompExpr, CompFunction, CompModule, CompStmt};

#[derive(Debug, Clone)]
pub struct ArenaSlot {
    pub var: String,
    pub ty: String,
    pub size_bytes: usize,
    pub def_step: usize,
    pub last_use_step: usize,
    pub arena_offset: usize,
    pub reused_from: Option<String>,
}

#[derive(Debug, Clone)]
pub struct FunctionArena {
    pub name: String,
    pub naive_bytes: usize,
    pub arena_bytes: usize,
    pub saved_bytes: usize,
    pub slots: Vec<ArenaSlot>,
}

#[derive(Debug, Clone)]
pub struct ArenaReport {
    pub functions: Vec<FunctionArena>,
    pub main_naive_bytes: usize,
    pub main_arena_bytes: usize,
    pub main_saved_bytes: usize,
}

impl ArenaReport {
    pub fn pretty_print(&self) -> String {
        let mut out = String::new();
        out.push_str("=== STATIC SCRATCHPAD ARENA (LIVENESS COLORING) ===\n");
        for f in &self.functions {
            if f.slots.is_empty() {
                continue;
            }
            out.push_str(&format!(
                "arena {} : naive {} B -> colored {} B (saved {} B)\n",
                f.name, f.naive_bytes, f.arena_bytes, f.saved_bytes
            ));
            for s in &f.slots {
                let reuse_note = match &s.reused_from {
                    Some(prev) => format!(" [REUSES slot of `{}`]", prev),
                    None => String::new(),
                };
                out.push_str(&format!(
                    "  {:<14} @ {:>4}..{:<4} ({:>4} B) : {:<16} live=[{}..{}]{}\n",
                    s.var,
                    s.arena_offset,
                    s.arena_offset + s.size_bytes,
                    s.size_bytes,
                    s.ty,
                    s.def_step,
                    s.last_use_step,
                    reuse_note
                ));
            }
        }
        out
    }
}

pub fn optimize_arena(comp: &CompModule) -> ArenaReport {
    let mut functions = Vec::new();
    let mut main_naive = 0usize;
    let mut main_arena = 0usize;

    for f in &comp.functions {
        let fa = analyze_function(f);
        if f.name == "main" {
            main_naive = fa.naive_bytes;
            main_arena = fa.arena_bytes;
        }
        functions.push(fa);
    }

    ArenaReport {
        functions,
        main_naive_bytes: main_naive,
        main_arena_bytes: main_arena,
        main_saved_bytes: main_naive.saturating_sub(main_arena),
    }
}

struct LiveInfo {
    ty: String,
    size: usize,
    def_step: usize,
    last_use_step: usize,
}

fn analyze_function(func: &CompFunction) -> FunctionArena {
    let mut info: BTreeMap<String, LiveInfo> = BTreeMap::new();
    let mut order: Vec<String> = Vec::new();

    // Collect definitions & last uses of top-level function locals.
    // Variables referenced inside loops/par extend their last_use to the end of that construct.
    for (stmt_start, stmt) in func.body.iter().enumerate() {
        match stmt {
            CompStmt::Let { name, ty, init, .. } => {
                let mut reads = BTreeSet::new();
                collect_expr_reads(init, &mut reads);
                for r in reads {
                    if let Some(entry) = info.get_mut(&r) {
                        entry.last_use_step = entry.last_use_step.max(stmt_start);
                    }
                }
                let size = ty.byte_size();
                if size > 0 {
                    info.insert(
                        name.clone(),
                        LiveInfo {
                            ty: ty.to_string(),
                            size,
                            def_step: stmt_start,
                            last_use_step: stmt_start,
                        },
                    );
                    order.push(name.clone());
                }
            }
            other => {
                let mut refs = BTreeSet::new();
                collect_stmt_refs(other, &mut refs);
                for r in refs {
                    if let Some(entry) = info.get_mut(&r) {
                        entry.last_use_step = entry.last_use_step.max(stmt_start);
                    }
                }
            }
        }
    }

    let naive_bytes: usize = order.iter().map(|n| info[n].size).sum();

    // First-fit interval coloring in definition order.
    let mut placed: Vec<ArenaSlot> = Vec::new();
    let mut arena_bytes = 0usize;

    for name in order {
        let li = &info[&name];
        // Collect occupied intervals overlapping [li.def_step, li.last_use_step].
        let mut occupied: Vec<(usize, usize, String)> = Vec::new();
        for p in &placed {
            let overlaps = !(p.last_use_step < li.def_step || li.last_use_step < p.def_step);
            if overlaps {
                occupied.push((p.arena_offset, p.arena_offset + p.size_bytes, p.var.clone()));
            }
        }
        occupied.sort_by_key(|(s, e, _)| (*s, *e));

        let mut candidate = 0usize;
        for (start, end, _) in &occupied {
            if candidate + li.size <= *start {
                break;
            }
            if *end > candidate {
                candidate = *end;
            }
        }

        // Check if this slot actually reuses memory previously held by a dead variable.
        let reused_from = placed
            .iter()
            .find(|p| {
                let p_end = p.arena_offset + p.size_bytes;
                let c_end = candidate + li.size;
                let addr_overlap = !(p_end <= candidate || c_end <= p.arena_offset);
                let dead = p.last_use_step < li.def_step;
                addr_overlap && dead
            })
            .map(|p| p.var.clone());

        arena_bytes = arena_bytes.max(candidate + li.size);
        placed.push(ArenaSlot {
            var: name,
            ty: li.ty.clone(),
            size_bytes: li.size,
            def_step: li.def_step,
            last_use_step: li.last_use_step,
            arena_offset: candidate,
            reused_from,
        });
    }

    FunctionArena {
        name: func.name.clone(),
        naive_bytes,
        arena_bytes,
        saved_bytes: naive_bytes.saturating_sub(arena_bytes),
        slots: placed,
    }
}

fn collect_stmt_refs(stmt: &CompStmt, out: &mut BTreeSet<String>) {
    match stmt {
        CompStmt::Let { init, .. } => collect_expr_reads(init, out),
        CompStmt::AssignVar { name, value } => {
            out.insert(name.clone());
            collect_expr_reads(value, out);
        }
        CompStmt::StoreElem {
            target,
            indices,
            value,
            ..
        } => {
            out.insert(target.clone());
            for i in indices {
                collect_expr_reads(i, out);
            }
            collect_expr_reads(value, out);
        }
        CompStmt::For {
            start, end, body, ..
        } => {
            collect_expr_reads(start, out);
            collect_expr_reads(end, out);
            for s in body {
                collect_stmt_refs(s, out);
            }
        }
        CompStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            collect_expr_reads(cond, out);
            for s in then_body {
                collect_stmt_refs(s, out);
            }
            for s in else_body {
                collect_stmt_refs(s, out);
            }
        }
        CompStmt::Par { left, right } => {
            for s in left {
                collect_stmt_refs(s, out);
            }
            for s in right {
                collect_stmt_refs(s, out);
            }
        }
        CompStmt::Return(Some(e)) | CompStmt::Eval(e) => collect_expr_reads(e, out),
        CompStmt::Return(None) => {}
    }
}

fn collect_expr_reads(expr: &CompExpr, out: &mut BTreeSet<String>) {
    match expr {
        CompExpr::Var(n) | CompExpr::Borrow { name: n, .. } => {
            out.insert(n.clone());
        }
        CompExpr::TensorLoad { name, indices, .. } => {
            out.insert(name.clone());
            for i in indices {
                collect_expr_reads(i, out);
            }
        }
        CompExpr::Binary { left, right, .. } => {
            collect_expr_reads(left, out);
            collect_expr_reads(right, out);
        }
        CompExpr::Unary { operand, .. }
        | CompExpr::Cast { operand, .. }
        | CompExpr::Argmax(operand) => collect_expr_reads(operand, out),
        CompExpr::Tdot {
            weights,
            row,
            input,
        } => {
            out.insert(weights.clone());
            collect_expr_reads(row, out);
            collect_expr_reads(input, out);
        }
        CompExpr::Tmatvec {
            weights,
            input,
            output,
        } => {
            out.insert(weights.clone());
            collect_expr_reads(input, out);
            collect_expr_reads(output, out);
        }
        CompExpr::Clamp { value, lo, hi } => {
            collect_expr_reads(value, out);
            collect_expr_reads(lo, out);
            collect_expr_reads(hi, out);
        }
        CompExpr::TmatvecLut {
            weights,
            input,
            output,
        }
        | CompExpr::StreamMatvec {
            weights,
            input,
            output,
        } => {
            out.insert(weights.clone());
            collect_expr_reads(input, out);
            collect_expr_reads(output, out);
        }
        CompExpr::Hbind { a, b, output } => {
            collect_expr_reads(a, out);
            collect_expr_reads(b, out);
            collect_expr_reads(output, out);
        }
        CompExpr::Hpermute { a, shift, output } => {
            collect_expr_reads(a, out);
            collect_expr_reads(shift, out);
            collect_expr_reads(output, out);
        }
        CompExpr::Hsim { a, b } => {
            collect_expr_reads(a, out);
            collect_expr_reads(b, out);
        }
        CompExpr::Hset { target, idx, bit } => {
            collect_expr_reads(target, out);
            collect_expr_reads(idx, out);
            collect_expr_reads(bit, out);
        }
        CompExpr::Call { args, .. } | CompExpr::DeviceCall { args, .. } => {
            for a in args {
                collect_expr_reads(a, out);
            }
        }
        CompExpr::Int(_) | CompExpr::Float(_) | CompExpr::Bool(_) | CompExpr::Zeros(_) => {}
    }
}
