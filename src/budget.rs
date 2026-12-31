use std::collections::HashMap;

use crate::diagnostics::{json_escape, Diagnostic, DiagnosticKind};
use crate::ir::comp_ir::{CompExpr, CompStmt};
use crate::ir::IrPipeline;
use crate::sema::CheckedProgram;

#[derive(Debug, Clone)]
pub struct AllocationWitness {
    pub name: String,
    pub ty: String,
    pub bytes: usize,
    pub scope: String,
}

#[derive(Debug, Clone)]
pub struct BudgetReport {
    pub budget_bytes: u64,
    pub peak_data_bytes: usize,
    pub flash_const_bytes: usize,
    pub flash_budget_bytes: Option<u64>,
    pub estimated_ops: u64,
    pub ops_budget: Option<u64>,
    pub witness: Vec<AllocationWitness>,
    pub function_peaks: Vec<(String, usize)>,
}

#[derive(Debug, Clone)]
struct PeakResult {
    bytes: usize,
    witness: Vec<AllocationWitness>,
}

impl BudgetReport {
    pub fn format_ok(&self) -> String {
        let mut out = format!(
            "OK: verified within RAM budget ({} B / {} B data RAM, {} B flash constants)\n",
            self.peak_data_bytes, self.budget_bytes, self.flash_const_bytes
        );
        if let Some(fb) = self.flash_budget_bytes {
            out.push_str(&format!(
                "  flash budget  : {} B / {} B\n",
                self.flash_const_bytes, fb
            ));
        }
        if let Some(ob) = self.ops_budget {
            out.push_str(&format!(
                "  ops budget    : {} / {} worst-case ops\n",
                self.estimated_ops, ob
            ));
        }
        if !self.witness.is_empty() {
            out.push_str("  peak data RAM breakdown:\n");
            for item in &self.witness {
                out.push_str(&format!(
                    "    - {}: {} B ({}, scope: {})\n",
                    item.name, item.bytes, item.ty, item.scope
                ));
            }
        }
        out
    }

    pub fn to_json(&self, ok: bool, filename: &str) -> String {
        let witness_json = self
            .witness
            .iter()
            .map(|w| {
                format!(
                    "{{\"name\":\"{}\",\"type\":\"{}\",\"bytes\":{},\"scope\":\"{}\"}}",
                    json_escape(&w.name),
                    json_escape(&w.ty),
                    w.bytes,
                    json_escape(&w.scope)
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        let fn_json = self
            .function_peaks
            .iter()
            .map(|(n, b)| format!("{{\"name\":\"{}\",\"peak_bytes\":{}}}", json_escape(n), b))
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "{{\"ok\":{},\"file\":\"{}\",\"peak_data_bytes\":{},\"budget_bytes\":{},\"flash_const_bytes\":{},\"breakdown\":[{}],\"functions\":[{}]}}",
            ok,
            json_escape(filename),
            self.peak_data_bytes,
            self.budget_bytes,
            self.flash_const_bytes,
            witness_json,
            fn_json
        )
    }
}

pub fn verify_budget(
    checked: &CheckedProgram,
    ir: &IrPipeline,
) -> Result<BudgetReport, Box<(BudgetReport, Diagnostic)>> {
    let budget_bytes = checked.program.budget.bytes;
    let flash_const_bytes = checked.const_flash_bytes;

    let fn_map: HashMap<String, usize> = ir
        .comp_ir
        .functions
        .iter()
        .map(|f| (f.name.clone(), 0usize))
        .collect();
    let mut fn_peaks: HashMap<String, PeakResult> = HashMap::new();

    // Evaluate bottom-up using verified topological order (callees before callers).
    for name in &checked.topo_order {
        if let Some(f) = ir.comp_ir.functions.iter().find(|cf| &cf.name == name) {
            let res = compute_block_peak(&f.body, &format!("fn {}", f.name), &fn_peaks);
            fn_peaks.insert(f.name.clone(), res);
        }
    }
    // Fallback for any function not reached in topo_order.
    for f in &ir.comp_ir.functions {
        if !fn_peaks.contains_key(&f.name) {
            let res = compute_block_peak(&f.body, &format!("fn {}", f.name), &fn_peaks);
            fn_peaks.insert(f.name.clone(), res);
        }
    }
    let _ = fn_map;

    let main_peak = fn_peaks.get("main").cloned().unwrap_or(PeakResult {
        bytes: 0,
        witness: Vec::new(),
    });

    let function_peaks = ir
        .comp_ir
        .functions
        .iter()
        .map(|f| {
            let p = fn_peaks.get(&f.name).map(|r| r.bytes).unwrap_or(0);
            (f.name.clone(), p)
        })
        .collect();

    let estimated_ops = estimate_module_ops(&checked.program, &ir.comp_ir);
    let flash_budget_bytes = checked.program.flash_budget.as_ref().map(|b| b.bytes);
    let ops_budget = checked.program.ops_budget.as_ref().map(|b| b.max_ops);

    let report = BudgetReport {
        budget_bytes,
        peak_data_bytes: main_peak.bytes,
        flash_const_bytes,
        flash_budget_bytes,
        estimated_ops,
        ops_budget,
        witness: main_peak.witness,
        function_peaks,
    };

    if (report.peak_data_bytes as u64) > budget_bytes {
        let mut diag = Diagnostic::new(
            DiagnosticKind::Budget,
            format!(
                "program needs at least {} B of data memory, budget is {} B",
                report.peak_data_bytes, budget_bytes
            ),
            Some(checked.program.budget.span),
        );
        for item in &report.witness {
            diag = diag.with_note(format!(
                "{}: {} B ({}, scope: {})",
                item.name, item.bytes, item.ty, item.scope
            ));
        }
        diag = diag.with_help(format!(
            "reduce peak data RAM by {} B (e.g. quantize tensors to BitNet `t2` for 4x packing or use `StreamTensor`) or raise `budget ram`",
            (report.peak_data_bytes as u64) - budget_bytes
        ));
        return Err(Box::new((report, diag)));
    }

    if let Some(fb) = flash_budget_bytes {
        if (flash_const_bytes as u64) > fb {
            let span = checked.program.flash_budget.as_ref().map(|b| b.span);
            let diag = Diagnostic::new(
                DiagnosticKind::Budget,
                format!(
                    "program needs {} B of flash constants, flash budget is {} B",
                    flash_const_bytes, fb
                ),
                span,
            )
            .with_help("quantize weights to `t2` (4x smaller than i8) or raise `budget flash`");
            return Err(Box::new((report, diag)));
        }
    }

    if let Some(ob) = ops_budget {
        if estimated_ops > ob {
            let span = checked.program.ops_budget.as_ref().map(|b| b.span);
            let diag = Diagnostic::new(
                DiagnosticKind::Budget,
                format!(
                    "program worst-case cost is {} ops, ops budget is {} ops",
                    estimated_ops, ob
                ),
                span,
            )
            .with_help("reduce loop bounds, shrink tensor dimensions, or raise `budget ops`");
            return Err(Box::new((report, diag)));
        }
    }

    Ok(report)
}

fn compute_block_peak(
    stmts: &[CompStmt],
    scope: &str,
    fn_peaks: &HashMap<String, PeakResult>,
) -> PeakResult {
    let mut live_bytes = 0usize;
    let mut live_witness: Vec<AllocationWitness> = Vec::new();
    let mut best_bytes = 0usize;
    let mut best_witness: Vec<AllocationWitness> = Vec::new();

    for stmt in stmts {
        match stmt {
            CompStmt::Let { name, ty, init, .. } => {
                // Evaluate any calls inside the initializer before the new binding is live.
                let init_call = max_call_in_expr(init, fn_peaks);
                let init_total = live_bytes.saturating_add(init_call.bytes);
                if init_total > best_bytes {
                    best_bytes = init_total;
                    best_witness = live_witness.clone();
                    best_witness.extend(init_call.witness);
                }

                let size = ty.byte_size();
                if size > 0 {
                    live_bytes = live_bytes.saturating_add(size);
                    live_witness.push(AllocationWitness {
                        name: name.clone(),
                        ty: ty.to_string(),
                        bytes: size,
                        scope: scope.to_string(),
                    });
                    if live_bytes > best_bytes {
                        best_bytes = live_bytes;
                        best_witness = live_witness.clone();
                    }
                }
            }
            CompStmt::AssignVar { value, .. } => {
                let c = max_call_in_expr(value, fn_peaks);
                let total = live_bytes.saturating_add(c.bytes);
                if total > best_bytes {
                    best_bytes = total;
                    best_witness = live_witness.clone();
                    best_witness.extend(c.witness);
                }
            }
            CompStmt::StoreElem { indices, value, .. } => {
                let mut child = max_call_in_expr(value, fn_peaks);
                for idx in indices {
                    let c = max_call_in_expr(idx, fn_peaks);
                    if c.bytes > child.bytes {
                        child = c;
                    }
                }
                let total = live_bytes.saturating_add(child.bytes);
                if total > best_bytes {
                    best_bytes = total;
                    best_witness = live_witness.clone();
                    best_witness.extend(child.witness);
                }
            }
            CompStmt::For {
                var,
                start,
                end,
                body,
            } => {
                for bound in [start, end] {
                    let c = max_call_in_expr(bound, fn_peaks);
                    let total = live_bytes.saturating_add(c.bytes);
                    if total > best_bytes {
                        best_bytes = total;
                        best_witness = live_witness.clone();
                        best_witness.extend(c.witness);
                    }
                }
                let body_peak = compute_block_peak(body, &format!("for {}", var), fn_peaks);
                let total = live_bytes.saturating_add(body_peak.bytes);
                if total > best_bytes {
                    best_bytes = total;
                    best_witness = live_witness.clone();
                    best_witness.extend(body_peak.witness);
                }
            }
            CompStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let c = max_call_in_expr(cond, fn_peaks);
                let cond_total = live_bytes.saturating_add(c.bytes);
                if cond_total > best_bytes {
                    best_bytes = cond_total;
                    best_witness = live_witness.clone();
                    best_witness.extend(c.witness);
                }
                let then_peak = compute_block_peak(then_body, "if.then", fn_peaks);
                let else_peak = compute_block_peak(else_body, "if.else", fn_peaks);
                let branch = if else_peak.bytes > then_peak.bytes {
                    else_peak
                } else {
                    then_peak
                };
                let total = live_bytes.saturating_add(branch.bytes);
                if total > best_bytes {
                    best_bytes = total;
                    best_witness = live_witness.clone();
                    best_witness.extend(branch.witness);
                }
            }
            CompStmt::Par { left, right } => {
                let left_peak = compute_block_peak(left, "par.left", fn_peaks);
                let right_peak = compute_block_peak(right, "par.right", fn_peaks);
                let total = live_bytes
                    .saturating_add(left_peak.bytes)
                    .saturating_add(right_peak.bytes);
                if total > best_bytes {
                    best_bytes = total;
                    best_witness = live_witness.clone();
                    best_witness.extend(left_peak.witness);
                    best_witness.extend(right_peak.witness);
                }
            }
            CompStmt::Return(Some(e)) | CompStmt::Eval(e) => {
                let c = max_call_in_expr(e, fn_peaks);
                let total = live_bytes.saturating_add(c.bytes);
                if total > best_bytes {
                    best_bytes = total;
                    best_witness = live_witness.clone();
                    best_witness.extend(c.witness);
                }
            }
            CompStmt::Return(None) => {}
        }
    }

    PeakResult {
        bytes: best_bytes,
        witness: best_witness,
    }
}

fn max_call_in_expr(expr: &CompExpr, fn_peaks: &HashMap<String, PeakResult>) -> PeakResult {
    let empty = PeakResult {
        bytes: 0,
        witness: Vec::new(),
    };
    match expr {
        CompExpr::Call { name, args } => {
            let mut best = fn_peaks.get(name).cloned().unwrap_or(empty);
            for a in args {
                let sub = max_call_in_expr(a, fn_peaks);
                if sub.bytes > best.bytes {
                    best = sub;
                }
            }
            best
        }
        CompExpr::DeviceCall { args, .. } => {
            let mut best = empty;
            for a in args {
                let sub = max_call_in_expr(a, fn_peaks);
                if sub.bytes > best.bytes {
                    best = sub;
                }
            }
            best
        }
        CompExpr::TensorLoad { indices, .. } => {
            let mut best = empty;
            for i in indices {
                let sub = max_call_in_expr(i, fn_peaks);
                if sub.bytes > best.bytes {
                    best = sub;
                }
            }
            best
        }
        CompExpr::Binary { left, right, .. } => {
            let l = max_call_in_expr(left, fn_peaks);
            let r = max_call_in_expr(right, fn_peaks);
            if r.bytes > l.bytes {
                r
            } else {
                l
            }
        }
        CompExpr::Unary { operand, .. }
        | CompExpr::Cast { operand, .. }
        | CompExpr::Argmax(operand) => max_call_in_expr(operand, fn_peaks),
        CompExpr::Tdot { row, input, .. } => {
            let l = max_call_in_expr(row, fn_peaks);
            let r = max_call_in_expr(input, fn_peaks);
            if r.bytes > l.bytes {
                r
            } else {
                l
            }
        }
        CompExpr::Tmatvec { input, output, .. } => {
            let l = max_call_in_expr(input, fn_peaks);
            let r = max_call_in_expr(output, fn_peaks);
            if r.bytes > l.bytes {
                r
            } else {
                l
            }
        }
        CompExpr::Clamp { value, lo, hi } => {
            let mut best = max_call_in_expr(value, fn_peaks);
            let l = max_call_in_expr(lo, fn_peaks);
            if l.bytes > best.bytes {
                best = l;
            }
            let h = max_call_in_expr(hi, fn_peaks);
            if h.bytes > best.bytes {
                best = h;
            }
            best
        }
        CompExpr::TmatvecLut { input, output, .. }
        | CompExpr::StreamMatvec { input, output, .. } => {
            let l = max_call_in_expr(input, fn_peaks);
            let r = max_call_in_expr(output, fn_peaks);
            if r.bytes > l.bytes {
                r
            } else {
                l
            }
        }
        CompExpr::Hbind { a, b, output } => {
            let mut best = max_call_in_expr(a, fn_peaks);
            let sb = max_call_in_expr(b, fn_peaks);
            if sb.bytes > best.bytes {
                best = sb;
            }
            let so = max_call_in_expr(output, fn_peaks);
            if so.bytes > best.bytes {
                best = so;
            }
            best
        }
        CompExpr::Hpermute { a, shift, output } => {
            let mut best = max_call_in_expr(a, fn_peaks);
            let ss = max_call_in_expr(shift, fn_peaks);
            if ss.bytes > best.bytes {
                best = ss;
            }
            let so = max_call_in_expr(output, fn_peaks);
            if so.bytes > best.bytes {
                best = so;
            }
            best
        }
        CompExpr::Hsim { a, b } => {
            let l = max_call_in_expr(a, fn_peaks);
            let r = max_call_in_expr(b, fn_peaks);
            if r.bytes > l.bytes {
                r
            } else {
                l
            }
        }
        CompExpr::Hset { target, idx, bit } => {
            let mut best = max_call_in_expr(target, fn_peaks);
            let si = max_call_in_expr(idx, fn_peaks);
            if si.bytes > best.bytes {
                best = si;
            }
            let sb = max_call_in_expr(bit, fn_peaks);
            if sb.bytes > best.bytes {
                best = sb;
            }
            best
        }
        _ => empty,
    }
}

fn estimate_module_ops(
    program: &crate::ast::Program,
    comp: &crate::ir::comp_ir::CompModule,
) -> u64 {
    let mut const_elems: HashMap<String, u64> = HashMap::new();
    for c in &program.consts {
        const_elems.insert(c.name.clone(), c.ty.element_count() as u64);
    }
    let mut fn_ops: HashMap<String, u64> = HashMap::new();
    for _ in 0..=comp.functions.len() {
        let mut changed = false;
        for f in &comp.functions {
            let cost = estimate_block_ops(&f.body, &const_elems, &fn_ops);
            if fn_ops.insert(f.name.clone(), cost) != Some(cost) {
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    fn_ops.get("main").copied().unwrap_or(0)
}

fn estimate_block_ops(
    stmts: &[CompStmt],
    const_elems: &HashMap<String, u64>,
    fn_ops: &HashMap<String, u64>,
) -> u64 {
    let mut total: u64 = 0;
    for stmt in stmts {
        total = total.saturating_add(match stmt {
            CompStmt::Let { init, .. } => {
                1u64.saturating_add(estimate_expr_ops(init, const_elems, fn_ops))
            }
            CompStmt::AssignVar { value, .. } => {
                1u64.saturating_add(estimate_expr_ops(value, const_elems, fn_ops))
            }
            CompStmt::StoreElem { indices, value, .. } => {
                let mut c = 1u64.saturating_add(estimate_expr_ops(value, const_elems, fn_ops));
                for idx in indices {
                    c = c.saturating_add(estimate_expr_ops(idx, const_elems, fn_ops));
                }
                c
            }
            CompStmt::For {
                start, end, body, ..
            } => {
                let iters = match (const_int(start), const_int(end)) {
                    (Some(s), Some(e)) if e >= s => (e - s) as u64,
                    _ => 1,
                };
                let body_c = estimate_block_ops(body, const_elems, fn_ops);
                iters.saturating_mul(body_c.max(1))
            }
            CompStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let cond_c = estimate_expr_ops(cond, const_elems, fn_ops);
                let t_c = estimate_block_ops(then_body, const_elems, fn_ops);
                let e_c = estimate_block_ops(else_body, const_elems, fn_ops);
                cond_c.saturating_add(t_c.max(e_c))
            }
            CompStmt::Par { left, right } => estimate_block_ops(left, const_elems, fn_ops)
                .saturating_add(estimate_block_ops(right, const_elems, fn_ops)),
            CompStmt::Return(Some(e)) | CompStmt::Eval(e) => {
                estimate_expr_ops(e, const_elems, fn_ops)
            }
            CompStmt::Return(None) => 1,
        });
    }
    total
}

fn estimate_expr_ops(
    expr: &CompExpr,
    const_elems: &HashMap<String, u64>,
    fn_ops: &HashMap<String, u64>,
) -> u64 {
    match expr {
        CompExpr::Tmatvec { weights, .. }
        | CompExpr::TmatvecLut { weights, .. }
        | CompExpr::StreamMatvec { weights, .. } => const_elems.get(weights).copied().unwrap_or(1),
        CompExpr::Tdot {
            weights,
            row,
            input,
        } => {
            let w_cost = const_elems.get(weights).copied().unwrap_or(1);
            estimate_expr_ops(row, const_elems, fn_ops)
                .saturating_add(estimate_expr_ops(input, const_elems, fn_ops))
                .saturating_add((w_cost / 4).max(1))
        }
        CompExpr::Hbind { a, b, output } => 1u64
            .saturating_add(estimate_expr_ops(a, const_elems, fn_ops))
            .saturating_add(estimate_expr_ops(b, const_elems, fn_ops))
            .saturating_add(estimate_expr_ops(output, const_elems, fn_ops)),
        CompExpr::Hpermute { a, shift, output } => 1u64
            .saturating_add(estimate_expr_ops(a, const_elems, fn_ops))
            .saturating_add(estimate_expr_ops(shift, const_elems, fn_ops))
            .saturating_add(estimate_expr_ops(output, const_elems, fn_ops)),
        CompExpr::Hsim { a, b } => 1u64
            .saturating_add(estimate_expr_ops(a, const_elems, fn_ops))
            .saturating_add(estimate_expr_ops(b, const_elems, fn_ops)),
        CompExpr::Call { name, args } => {
            let mut c = fn_ops.get(name).copied().unwrap_or(1);
            for a in args {
                c = c.saturating_add(estimate_expr_ops(a, const_elems, fn_ops));
            }
            c
        }
        CompExpr::Binary { left, right, .. } => 1u64
            .saturating_add(estimate_expr_ops(left, const_elems, fn_ops))
            .saturating_add(estimate_expr_ops(right, const_elems, fn_ops)),
        CompExpr::Unary { operand, .. }
        | CompExpr::Cast { operand, .. }
        | CompExpr::Argmax(operand) => {
            1u64.saturating_add(estimate_expr_ops(operand, const_elems, fn_ops))
        }
        CompExpr::Clamp { value, lo, hi } => 1u64
            .saturating_add(estimate_expr_ops(value, const_elems, fn_ops))
            .saturating_add(estimate_expr_ops(lo, const_elems, fn_ops))
            .saturating_add(estimate_expr_ops(hi, const_elems, fn_ops)),
        CompExpr::TensorLoad { indices, .. } => {
            let mut c = 1u64;
            for i in indices {
                c = c.saturating_add(estimate_expr_ops(i, const_elems, fn_ops));
            }
            c
        }
        _ => 0,
    }
}

fn const_int(expr: &CompExpr) -> Option<i128> {
    match expr {
        CompExpr::Int(v) => Some(*v),
        _ => None,
    }
}
