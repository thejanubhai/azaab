use std::collections::HashMap;

use crate::ast::{
    AssignTarget, BinaryOp, Block, Expr, ExprKind, FunctionDecl, ScalarType, Stmt, Type, UnaryOp,
};
use crate::sema::CheckedProgram;

/// Level 2 IR: Computation IR
/// Structured high-level tensor/scalar operations, explicit loop bounds,
/// ternary `t2` access nodes, and scope-level variable lifetimes.
#[derive(Debug, Clone)]
pub struct CompModule {
    pub functions: Vec<CompFunction>,
}

#[derive(Debug, Clone)]
pub struct CompFunction {
    pub name: String,
    pub ret_type: Type,
    pub lifetimes: Vec<LifetimeSpan>,
    pub body: Vec<CompStmt>,
}

#[derive(Debug, Clone)]
pub struct LifetimeSpan {
    pub var: String,
    pub ty: Type,
    pub data_bytes: usize,
    pub scope_depth: usize,
    pub is_register_only: bool,
}

#[derive(Debug, Clone)]
pub enum CompStmt {
    Let {
        name: String,
        mutable: bool,
        ty: Type,
        init: CompExpr,
    },
    AssignVar {
        name: String,
        value: CompExpr,
    },
    StoreElem {
        target: String,
        elem_ty: ScalarType,
        is_ternary: bool,
        indices: Vec<CompExpr>,
        value: CompExpr,
    },
    For {
        var: String,
        start: CompExpr,
        end: CompExpr,
        body: Vec<CompStmt>,
    },
    If {
        cond: CompExpr,
        then_body: Vec<CompStmt>,
        else_body: Vec<CompStmt>,
    },
    Par {
        left: Vec<CompStmt>,
        right: Vec<CompStmt>,
    },
    Return(Option<CompExpr>),
    Eval(CompExpr),
}

#[derive(Debug, Clone)]
pub enum CompExpr {
    Int(i128),
    Float(f64),
    Bool(bool),
    Var(String),
    Borrow {
        mutable: bool,
        name: String,
    },
    TensorLoad {
        name: String,
        elem_ty: ScalarType,
        is_ternary: bool,
        indices: Vec<CompExpr>,
    },
    Binary {
        op: BinaryOp,
        left: Box<CompExpr>,
        right: Box<CompExpr>,
    },
    Unary {
        op: UnaryOp,
        operand: Box<CompExpr>,
    },
    Cast {
        target: ScalarType,
        operand: Box<CompExpr>,
    },
    Call {
        name: String,
        args: Vec<CompExpr>,
    },
    DeviceCall {
        device: String,
        method: String,
        args: Vec<CompExpr>,
    },
    Zeros(Type),
    Argmax(Box<CompExpr>),
    Tdot {
        weights: String,
        row: Box<CompExpr>,
        input: Box<CompExpr>,
    },
    Tmatvec {
        weights: String,
        input: Box<CompExpr>,
        output: Box<CompExpr>,
    },
    Clamp {
        value: Box<CompExpr>,
        lo: Box<CompExpr>,
        hi: Box<CompExpr>,
    },
    TmatvecLut {
        weights: String,
        input: Box<CompExpr>,
        output: Box<CompExpr>,
    },
    StreamMatvec {
        weights: String,
        input: Box<CompExpr>,
        output: Box<CompExpr>,
    },
    Hbind {
        a: Box<CompExpr>,
        b: Box<CompExpr>,
        output: Box<CompExpr>,
    },
    Hpermute {
        a: Box<CompExpr>,
        shift: Box<CompExpr>,
        output: Box<CompExpr>,
    },
    Hsim {
        a: Box<CompExpr>,
        b: Box<CompExpr>,
    },
    Hset {
        target: Box<CompExpr>,
        idx: Box<CompExpr>,
        bit: Box<CompExpr>,
    },
}

struct CompLowerer<'a> {
    checked: &'a CheckedProgram,
    types: HashMap<String, Type>,
    lifetimes: Vec<LifetimeSpan>,
}

pub fn lower_comp_ir(checked: &CheckedProgram) -> CompModule {
    let mut functions = Vec::new();
    for f in &checked.program.functions {
        functions.push(lower_function(checked, f));
    }
    CompModule { functions }
}

fn lower_function(checked: &CheckedProgram, func: &FunctionDecl) -> CompFunction {
    let mut lowerer = CompLowerer {
        checked,
        types: HashMap::new(),
        lifetimes: Vec::new(),
    };
    for c in &checked.program.consts {
        lowerer.types.insert(c.name.clone(), c.ty.clone());
    }
    for p in &func.params {
        lowerer.types.insert(p.name.clone(), p.ty.clone());
        lowerer.lifetimes.push(LifetimeSpan {
            var: p.name.clone(),
            ty: p.ty.clone(),
            data_bytes: 0, // parameter or reference lives in caller frame
            scope_depth: 0,
            is_register_only: true,
        });
    }
    let body = lowerer.lower_block(&func.body, 0);
    CompFunction {
        name: func.name.clone(),
        ret_type: func.ret_type.clone(),
        lifetimes: lowerer.lifetimes,
        body,
    }
}

impl<'a> CompLowerer<'a> {
    fn lower_block(&mut self, block: &Block, depth: usize) -> Vec<CompStmt> {
        let mut out = Vec::new();
        for stmt in &block.stmts {
            out.push(self.lower_stmt(stmt, depth));
        }
        out
    }

    fn lower_stmt(&mut self, stmt: &Stmt, depth: usize) -> CompStmt {
        match stmt {
            Stmt::Let {
                name,
                mutable,
                ty,
                init,
                ..
            } => {
                let resolved_ty = ty
                    .clone()
                    .or_else(|| self.checked.expr_types.get(&init.span.offset).cloned())
                    .unwrap_or(Type::Unit);
                let data_bytes = resolved_ty.byte_size();
                self.types.insert(name.clone(), resolved_ty.clone());
                self.lifetimes.push(LifetimeSpan {
                    var: name.clone(),
                    ty: resolved_ty.clone(),
                    data_bytes,
                    scope_depth: depth,
                    is_register_only: data_bytes == 0,
                });
                let init_expr = if matches!(init.kind, ExprKind::Zeros) {
                    CompExpr::Zeros(resolved_ty.clone())
                } else {
                    self.lower_expr(init)
                };
                CompStmt::Let {
                    name: name.clone(),
                    mutable: *mutable,
                    ty: resolved_ty,
                    init: init_expr,
                }
            }
            Stmt::Assign { target, value, .. } => {
                let val = self.lower_expr(value);
                match target {
                    AssignTarget::Var { name, .. } => CompStmt::AssignVar {
                        name: name.clone(),
                        value: val,
                    },
                    AssignTarget::Index { name, indices, .. } => {
                        let elem_ty = self.elem_type_of(name);
                        CompStmt::StoreElem {
                            target: name.clone(),
                            elem_ty,
                            is_ternary: elem_ty == ScalarType::T2,
                            indices: indices.iter().map(|e| self.lower_expr(e)).collect(),
                            value: val,
                        }
                    }
                }
            }
            Stmt::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                self.lifetimes.push(LifetimeSpan {
                    var: var.clone(),
                    ty: Type::Scalar(ScalarType::I32),
                    data_bytes: 0,
                    scope_depth: depth + 1,
                    is_register_only: true,
                });
                CompStmt::For {
                    var: var.clone(),
                    start: self.lower_expr(start),
                    end: self.lower_expr(end),
                    body: self.lower_block(body, depth + 1),
                }
            }
            Stmt::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => CompStmt::If {
                cond: self.lower_expr(cond),
                then_body: self.lower_block(then_branch, depth + 1),
                else_body: else_branch
                    .as_ref()
                    .map(|b| self.lower_block(b, depth + 1))
                    .unwrap_or_default(),
            },
            Stmt::Par { left, right, .. } => CompStmt::Par {
                left: self.lower_block(left, depth + 1),
                right: self.lower_block(right, depth + 1),
            },
            Stmt::Return { value, .. } => {
                CompStmt::Return(value.as_ref().map(|e| self.lower_expr(e)))
            }
            Stmt::Expr { expr, .. } => CompStmt::Eval(self.lower_expr(expr)),
        }
    }

    fn lower_expr(&self, expr: &Expr) -> CompExpr {
        match &expr.kind {
            ExprKind::Int(v) => CompExpr::Int(*v),
            ExprKind::Float(v) => CompExpr::Float(*v),
            ExprKind::Bool(b) => CompExpr::Bool(*b),
            ExprKind::Str(_) | ExprKind::Load(_) => CompExpr::Int(0),
            ExprKind::Var(n) => CompExpr::Var(n.clone()),
            ExprKind::Borrow { mutable, name } => CompExpr::Borrow {
                mutable: *mutable,
                name: name.clone(),
            },
            ExprKind::Index { name, indices } => {
                let elem_ty = self.elem_type_of(name);
                CompExpr::TensorLoad {
                    name: name.clone(),
                    elem_ty,
                    is_ternary: elem_ty == ScalarType::T2,
                    indices: indices.iter().map(|i| self.lower_expr(i)).collect(),
                }
            }
            ExprKind::Binary { op, left, right } => CompExpr::Binary {
                op: *op,
                left: Box::new(self.lower_expr(left)),
                right: Box::new(self.lower_expr(right)),
            },
            ExprKind::Unary { op, operand } => CompExpr::Unary {
                op: *op,
                operand: Box::new(self.lower_expr(operand)),
            },
            ExprKind::Cast { target, operand } => CompExpr::Cast {
                target: *target,
                operand: Box::new(self.lower_expr(operand)),
            },
            ExprKind::Call { name, args } => CompExpr::Call {
                name: name.clone(),
                args: args.iter().map(|a| self.lower_expr(a)).collect(),
            },
            ExprKind::MethodCall {
                object,
                method,
                args,
            } => CompExpr::DeviceCall {
                device: object.clone(),
                method: method.clone(),
                args: args.iter().map(|a| self.lower_expr(a)).collect(),
            },
            ExprKind::Zeros => CompExpr::Zeros(
                self.checked
                    .expr_types
                    .get(&expr.span.offset)
                    .cloned()
                    .unwrap_or(Type::Unit),
            ),
            ExprKind::Argmax(op) => CompExpr::Argmax(Box::new(self.lower_expr(op))),
            ExprKind::Tdot {
                weights,
                row,
                input,
            } => CompExpr::Tdot {
                weights: weights.clone(),
                row: Box::new(self.lower_expr(row)),
                input: Box::new(self.lower_expr(input)),
            },
            ExprKind::Tmatvec {
                weights,
                input,
                output,
            } => CompExpr::Tmatvec {
                weights: weights.clone(),
                input: Box::new(self.lower_expr(input)),
                output: Box::new(self.lower_expr(output)),
            },
            ExprKind::Clamp { value, lo, hi } => CompExpr::Clamp {
                value: Box::new(self.lower_expr(value)),
                lo: Box::new(self.lower_expr(lo)),
                hi: Box::new(self.lower_expr(hi)),
            },
            ExprKind::TmatvecLut {
                weights,
                input,
                output,
            } => CompExpr::TmatvecLut {
                weights: weights.clone(),
                input: Box::new(self.lower_expr(input)),
                output: Box::new(self.lower_expr(output)),
            },
            ExprKind::StreamMatvec {
                weights,
                input,
                output,
            } => CompExpr::StreamMatvec {
                weights: weights.clone(),
                input: Box::new(self.lower_expr(input)),
                output: Box::new(self.lower_expr(output)),
            },
            ExprKind::Hbind { a, b, output } => CompExpr::Hbind {
                a: Box::new(self.lower_expr(a)),
                b: Box::new(self.lower_expr(b)),
                output: Box::new(self.lower_expr(output)),
            },
            ExprKind::Hpermute { a, shift, output } => CompExpr::Hpermute {
                a: Box::new(self.lower_expr(a)),
                shift: Box::new(self.lower_expr(shift)),
                output: Box::new(self.lower_expr(output)),
            },
            ExprKind::Hsim { a, b } => CompExpr::Hsim {
                a: Box::new(self.lower_expr(a)),
                b: Box::new(self.lower_expr(b)),
            },
            ExprKind::Hset { target, idx, bit } => CompExpr::Hset {
                target: Box::new(self.lower_expr(target)),
                idx: Box::new(self.lower_expr(idx)),
                bit: Box::new(self.lower_expr(bit)),
            },
        }
    }

    fn elem_type_of(&self, name: &str) -> ScalarType {
        self.types
            .get(name)
            .and_then(|t| t.strip_ref().as_tensor())
            .map(|(elem, _)| elem)
            .unwrap_or(ScalarType::I32)
    }
}

impl CompModule {
    pub fn pretty_print(&self) -> String {
        let mut out = String::new();
        out.push_str("=== LEVEL 2: COMPUTATION IR ===\n");
        for f in &self.functions {
            out.push_str(&format!("fn {}() -> {} {{\n", f.name, f.ret_type));
            out.push_str("  lifetimes:\n");
            for l in &f.lifetimes {
                let storage = if l.is_register_only {
                    "reg/ref (0 B)".to_string()
                } else {
                    format!("{} B stack", l.data_bytes)
                };
                out.push_str(&format!(
                    "    depth={} {:<14} : {:<20} [{}]\n",
                    l.scope_depth,
                    l.var,
                    l.ty.to_string(),
                    storage
                ));
            }
            out.push_str("  body:\n");
            for stmt in &f.body {
                fmt_comp_stmt(stmt, 2, &mut out);
            }
            out.push_str("}\n");
        }
        out
    }
}

fn fmt_comp_stmt(stmt: &CompStmt, indent: usize, out: &mut String) {
    let pad = "  ".repeat(indent);
    match stmt {
        CompStmt::Let {
            name,
            mutable,
            ty,
            init,
        } => {
            let m = if *mutable { "mut " } else { "" };
            out.push_str(&format!(
                "{}LET {}{}: {} = {}\n",
                pad,
                m,
                name,
                ty,
                fmt_comp_expr(init)
            ));
        }
        CompStmt::AssignVar { name, value } => {
            out.push_str(&format!(
                "{}STORE {} = {}\n",
                pad,
                name,
                fmt_comp_expr(value)
            ));
        }
        CompStmt::StoreElem {
            target,
            elem_ty,
            is_ternary,
            indices,
            value,
        } => {
            let op = if *is_ternary {
                "T2_STORE"
            } else {
                "STORE_ELEM"
            };
            let idx = indices
                .iter()
                .map(fmt_comp_expr)
                .collect::<Vec<_>>()
                .join(", ");
            out.push_str(&format!(
                "{}{}<{}> {}[{}] = {}\n",
                pad,
                op,
                elem_ty,
                target,
                idx,
                fmt_comp_expr(value)
            ));
        }
        CompStmt::For {
            var,
            start,
            end,
            body,
        } => {
            out.push_str(&format!(
                "{}FOR {} in {}..{} {{\n",
                pad,
                var,
                fmt_comp_expr(start),
                fmt_comp_expr(end)
            ));
            for s in body {
                fmt_comp_stmt(s, indent + 1, out);
            }
            out.push_str(&format!("{}}}\n", pad));
        }
        CompStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            out.push_str(&format!("{}IF {} {{\n", pad, fmt_comp_expr(cond)));
            for s in then_body {
                fmt_comp_stmt(s, indent + 1, out);
            }
            if !else_body.is_empty() {
                out.push_str(&format!("{}}} ELSE {{\n", pad));
                for s in else_body {
                    fmt_comp_stmt(s, indent + 1, out);
                }
            }
            out.push_str(&format!("{}}}\n", pad));
        }
        CompStmt::Par { left, right } => {
            out.push_str(&format!("{}PAR_LEFT {{\n", pad));
            for s in left {
                fmt_comp_stmt(s, indent + 1, out);
            }
            out.push_str(&format!("{}}} PAR_RIGHT {{\n", pad));
            for s in right {
                fmt_comp_stmt(s, indent + 1, out);
            }
            out.push_str(&format!("{}}}\n", pad));
        }
        CompStmt::Return(Some(e)) => {
            out.push_str(&format!("{}RET {}\n", pad, fmt_comp_expr(e)));
        }
        CompStmt::Return(None) => {
            out.push_str(&format!("{}RET ()\n", pad));
        }
        CompStmt::Eval(e) => {
            out.push_str(&format!("{}EVAL {}\n", pad, fmt_comp_expr(e)));
        }
    }
}

fn fmt_comp_expr(expr: &CompExpr) -> String {
    match expr {
        CompExpr::Int(v) => v.to_string(),
        CompExpr::Float(v) => format!("{}", v),
        CompExpr::Bool(b) => b.to_string(),
        CompExpr::Var(n) => n.clone(),
        CompExpr::Borrow { mutable, name } => {
            if *mutable {
                format!("&mut {}", name)
            } else {
                format!("&{}", name)
            }
        }
        CompExpr::TensorLoad {
            name,
            elem_ty,
            is_ternary,
            indices,
        } => {
            let idx = indices
                .iter()
                .map(fmt_comp_expr)
                .collect::<Vec<_>>()
                .join(", ");
            if *is_ternary {
                format!("T2_LOAD<{}>({}[{}])", elem_ty, name, idx)
            } else {
                format!("LOAD<{}>({}[{}])", elem_ty, name, idx)
            }
        }
        CompExpr::Binary { op, left, right } => {
            format!(
                "({} {} {})",
                fmt_comp_expr(left),
                op.symbol(),
                fmt_comp_expr(right)
            )
        }
        CompExpr::Unary { op, operand } => {
            let s = match op {
                UnaryOp::Neg => "-",
                UnaryOp::Not => "!",
            };
            format!("({}{})", s, fmt_comp_expr(operand))
        }
        CompExpr::Cast { target, operand } => {
            format!("{}({})", target, fmt_comp_expr(operand))
        }
        CompExpr::Call { name, args } => {
            let a = args
                .iter()
                .map(fmt_comp_expr)
                .collect::<Vec<_>>()
                .join(", ");
            format!("CALL {}({})", name, a)
        }
        CompExpr::DeviceCall {
            device,
            method,
            args,
        } => {
            let a = args
                .iter()
                .map(fmt_comp_expr)
                .collect::<Vec<_>>()
                .join(", ");
            format!("CAP_CALL {}.{}({})", device, method, a)
        }
        CompExpr::Zeros(ty) => format!("ZEROS({})", ty),
        CompExpr::Argmax(op) => format!("ARGMAX({})", fmt_comp_expr(op)),
        CompExpr::Tdot {
            weights,
            row,
            input,
        } => format!(
            "TDOT_MULFREE({}, row={}, {})",
            weights,
            fmt_comp_expr(row),
            fmt_comp_expr(input)
        ),
        CompExpr::Tmatvec {
            weights,
            input,
            output,
        } => format!(
            "TMATVEC_SWAR({}, {}, {})",
            weights,
            fmt_comp_expr(input),
            fmt_comp_expr(output)
        ),
        CompExpr::Clamp { value, lo, hi } => format!(
            "CLAMP({}, {}, {})",
            fmt_comp_expr(value),
            fmt_comp_expr(lo),
            fmt_comp_expr(hi)
        ),
        CompExpr::TmatvecLut {
            weights,
            input,
            output,
        } => format!(
            "TMATVEC_LUT({}, {}, {})",
            weights,
            fmt_comp_expr(input),
            fmt_comp_expr(output)
        ),
        CompExpr::StreamMatvec {
            weights,
            input,
            output,
        } => format!(
            "STREAM_MATVEC({}, {}, {})",
            weights,
            fmt_comp_expr(input),
            fmt_comp_expr(output)
        ),
        CompExpr::Hbind { a, b, output } => format!(
            "HYPER_BIND({}, {}, {})",
            fmt_comp_expr(a),
            fmt_comp_expr(b),
            fmt_comp_expr(output)
        ),
        CompExpr::Hpermute { a, shift, output } => format!(
            "HYPER_PERMUTE({}, {}, {})",
            fmt_comp_expr(a),
            fmt_comp_expr(shift),
            fmt_comp_expr(output)
        ),
        CompExpr::Hsim { a, b } => {
            format!("HYPER_SIM({}, {})", fmt_comp_expr(a), fmt_comp_expr(b))
        }
        CompExpr::Hset { target, idx, bit } => format!(
            "HYPER_SET({}, {}, {})",
            fmt_comp_expr(target),
            fmt_comp_expr(idx),
            fmt_comp_expr(bit)
        ),
    }
}
