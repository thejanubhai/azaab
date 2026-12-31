use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::ast::{
    AssignTarget, Block, ConstDecl, DeviceDecl, DeviceMethod, Expr, ExprKind, FunctionDecl,
    Program, ScalarType, Stmt, Type, UnaryOp,
};
use crate::diagnostics::{Diagnostic, DiagnosticKind, Span};

#[derive(Debug, Clone)]
pub struct CheckedProgram {
    pub program: Program,
    pub expr_types: HashMap<usize, Type>,
    pub used_capabilities: BTreeSet<(String, String)>,
    pub call_graph: BTreeMap<String, Vec<String>>,
    pub device_calls: BTreeMap<String, Vec<(String, String)>>,
    pub topo_order: Vec<String>,
    pub const_flash_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BindingKind {
    Const,
    Param,
    Local,
    LoopVar,
}

#[derive(Debug, Clone)]
struct Binding {
    ty: Type,
    mutable: bool,
    kind: BindingKind,
    #[allow(dead_code)]
    span: Span,
}

#[derive(Debug, Default)]
struct AccessSet {
    reads: BTreeMap<String, Span>,
    writes: BTreeMap<String, Span>,
}

struct Analyzer<'a> {
    program: &'a Program,
    consts: HashMap<String, &'a ConstDecl>,
    devices: HashMap<String, (&'a DeviceDecl, HashMap<String, &'a DeviceMethod>)>,
    functions: HashMap<String, &'a FunctionDecl>,
    scopes: Vec<HashMap<String, Binding>>,
    expr_types: HashMap<usize, Type>,
    used_capabilities: BTreeSet<(String, String)>,
    call_graph: BTreeMap<String, Vec<String>>,
    device_calls: BTreeMap<String, Vec<(String, String)>>,
    current_fn: Option<String>,
    current_ret: Type,
    in_par: bool,
    errors: Vec<Diagnostic>,
}

pub fn analyze(program: Program) -> Result<CheckedProgram, Vec<Diagnostic>> {
    let mut errors = Vec::new();
    let mut consts = HashMap::new();
    let mut const_flash_bytes = 0usize;

    for c in &program.consts {
        if consts.contains_key(&c.name) {
            errors.push(Diagnostic::new(
                DiagnosticKind::Type,
                format!("duplicate constant declaration `{}`", c.name),
                Some(c.span),
            ));
            continue;
        }
        if let Type::Tensor { dims, .. } = &c.ty {
            let mut acc = 1usize;
            for &d in dims {
                match acc.checked_mul(d) {
                    Some(next) => acc = next,
                    None => {
                        errors.push(Diagnostic::new(
                            DiagnosticKind::Type,
                            format!(
                                "constant tensor `{}` shape overflows addressable memory",
                                c.name
                            ),
                            Some(c.span),
                        ));
                    }
                }
            }
        }
        if c.ty.is_ref() {
            errors.push(Diagnostic::new(
                DiagnosticKind::Type,
                format!("constant `{}` cannot be a reference type", c.name),
                Some(c.span),
            ));
        }
        const_flash_bytes = const_flash_bytes.saturating_add(c.ty.flash_bytes());
        consts.insert(c.name.clone(), c);
    }

    let mut devices: HashMap<String, (&DeviceDecl, HashMap<String, &DeviceMethod>)> =
        HashMap::new();
    for dev in &program.devices {
        if devices.contains_key(&dev.name) {
            errors.push(Diagnostic::new(
                DiagnosticKind::Security,
                format!("duplicate device declaration `{}`", dev.name),
                Some(dev.span),
            ));
            continue;
        }
        let mut method_map = HashMap::new();
        for m in &dev.methods {
            if method_map.contains_key(&m.name) {
                errors.push(Diagnostic::new(
                    DiagnosticKind::Security,
                    format!("duplicate method `{}` on device `{}`", m.name, dev.name),
                    Some(m.span),
                ));
                continue;
            }
            method_map.insert(m.name.clone(), m);
        }
        devices.insert(dev.name.clone(), (dev, method_map));
    }

    let mut functions = HashMap::new();
    for f in &program.functions {
        if functions.contains_key(&f.name) {
            errors.push(Diagnostic::new(
                DiagnosticKind::Type,
                format!("duplicate function declaration `{}`", f.name),
                Some(f.span),
            ));
            continue;
        }
        if matches!(
            f.name.as_str(),
            "zeros"
                | "load"
                | "argmax"
                | "tdot"
                | "tmatvec"
                | "tmatvec_lut"
                | "stream_matvec"
                | "clamp"
                | "hbind"
                | "hpermute"
                | "hsim"
                | "hset"
                | "i8"
                | "i32"
                | "u32"
                | "f32"
                | "f16"
                | "t2"
                | "bool"
        ) {
            errors.push(Diagnostic::new(
                DiagnosticKind::Type,
                format!("cannot redefine built-in `{}`", f.name),
                Some(f.span),
            ));
            continue;
        }
        functions.insert(f.name.clone(), f);
    }

    match functions.get("main") {
        None => {
            errors.push(
                Diagnostic::new(
                    DiagnosticKind::Type,
                    "missing required entry point `fn main()`",
                    None,
                )
                .with_help("define `fn main() { ... }` as the program entry point"),
            );
        }
        Some(main_fn) => {
            if !main_fn.params.is_empty() {
                errors.push(Diagnostic::new(
                    DiagnosticKind::Type,
                    "`fn main()` must not take parameters",
                    Some(main_fn.span),
                ));
            }
            if main_fn.ret_type != Type::Unit {
                errors.push(Diagnostic::new(
                    DiagnosticKind::Type,
                    "`fn main()` must have unit return type",
                    Some(main_fn.span),
                ));
            }
        }
    }

    let mut analyzer = Analyzer {
        program: &program,
        consts,
        devices,
        functions,
        scopes: Vec::new(),
        expr_types: HashMap::new(),
        used_capabilities: BTreeSet::new(),
        call_graph: BTreeMap::new(),
        device_calls: BTreeMap::new(),
        current_fn: None,
        current_ret: Type::Unit,
        in_par: false,
        errors,
    };

    analyzer.check_consts();
    for f in &program.functions {
        analyzer.check_function(f);
    }

    let topo_order = analyzer.check_recursion();

    if !analyzer.errors.is_empty() {
        return Err(analyzer.errors);
    }

    Ok(CheckedProgram {
        expr_types: analyzer.expr_types,
        used_capabilities: analyzer.used_capabilities,
        call_graph: analyzer.call_graph,
        device_calls: analyzer.device_calls,
        topo_order,
        const_flash_bytes,
        program,
    })
}

impl<'a> Analyzer<'a> {
    fn check_consts(&mut self) {
        for c in &self.program.consts {
            match &c.value.kind {
                ExprKind::Load(_) | ExprKind::Zeros => {
                    self.expr_types.insert(c.value.span.offset, c.ty.clone());
                }
                _ => {
                    let val_ty = self.check_expr(&c.value, Some(&c.ty));
                    if let Some(t) = val_ty {
                        if !self.types_compatible(&c.ty, &t) {
                            self.errors.push(Diagnostic::new(
                                DiagnosticKind::Type,
                                format!(
                                    "constant `{}` declared as `{}`, but initializer has type `{}`",
                                    c.name, c.ty, t
                                ),
                                Some(c.value.span),
                            ));
                        }
                    }
                }
            }
        }
    }

    fn check_function(&mut self, func: &'a FunctionDecl) {
        self.current_fn = Some(func.name.clone());
        self.current_ret = func.ret_type.clone();
        self.call_graph.entry(func.name.clone()).or_default();
        self.device_calls.entry(func.name.clone()).or_default();
        self.scopes.clear();
        self.push_scope();

        let mut seen_params = HashMap::new();
        for p in &func.params {
            if seen_params.contains_key(&p.name) {
                self.errors.push(Diagnostic::new(
                    DiagnosticKind::Type,
                    format!(
                        "duplicate parameter `{}` in function `{}`",
                        p.name, func.name
                    ),
                    Some(p.span),
                ));
                continue;
            }
            seen_params.insert(p.name.clone(), ());
            let param_mutable = matches!(p.ty, Type::Ref { mutable: true, .. });
            self.insert_binding(
                p.name.clone(),
                Binding {
                    ty: p.ty.clone(),
                    mutable: param_mutable,
                    kind: BindingKind::Param,
                    span: p.span,
                },
            );
        }

        self.check_block(&func.body);

        if func.ret_type != Type::Unit && !block_always_returns(&func.body) {
            self.errors.push(Diagnostic::new(
                DiagnosticKind::Type,
                format!(
                    "function `{}` declares return type `{}` but not all control paths return a value",
                    func.name, func.ret_type
                ),
                Some(func.span),
            ));
        }

        self.pop_scope();
        self.current_fn = None;
    }

    fn check_block(&mut self, block: &Block) {
        self.push_scope();
        for stmt in &block.stmts {
            self.check_stmt(stmt);
        }
        self.pop_scope();
    }

    fn check_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Let {
                name,
                mutable,
                ty,
                init,
                span,
            } => {
                if self.consts.contains_key(name) {
                    self.errors.push(Diagnostic::new(
                        DiagnosticKind::Borrow,
                        format!("local binding `{}` cannot shadow top-level constant", name),
                        Some(*span),
                    ));
                }
                let inferred = match (&init.kind, ty) {
                    (ExprKind::Zeros, Some(expected)) => {
                        if expected.is_ref() {
                            self.errors.push(Diagnostic::new(
                                DiagnosticKind::Type,
                                "`zeros()` cannot initialize a reference type",
                                Some(init.span),
                            ));
                        }
                        self.expr_types.insert(init.span.offset, expected.clone());
                        Some(expected.clone())
                    }
                    (ExprKind::Zeros, None) => {
                        self.errors.push(Diagnostic::new(
                            DiagnosticKind::Type,
                            "`zeros()` requires an explicit type annotation (e.g. `let x: Tensor[i32, 10] = zeros()`)",
                            Some(init.span),
                        ));
                        None
                    }
                    (ExprKind::Load(_), _) => {
                        self.errors.push(
                            Diagnostic::new(
                                DiagnosticKind::Security,
                                "`load()` is only permitted in top-level `const` Flash declarations",
                                Some(init.span),
                            )
                            .with_help("move weight loading to `const W: Tensor[...] = load(\"...\")` so it lives in Flash/ROM"),
                        );
                        ty.clone()
                    }
                    _ => self.check_expr(init, ty.as_ref()),
                };

                let final_ty = match (ty, inferred) {
                    (Some(expected), Some(actual)) => {
                        if !self.types_compatible(expected, &actual) {
                            self.errors.push(Diagnostic::new(
                                DiagnosticKind::Type,
                                format!(
                                    "cannot initialize `{}` of type `{}` with value of type `{}`",
                                    name, expected, actual
                                ),
                                Some(init.span),
                            ));
                        }
                        if matches!(expected, Type::Scalar(ScalarType::T2)) {
                            self.check_t2_literal_range(init);
                        }
                        expected.clone()
                    }
                    (Some(expected), None) => expected.clone(),
                    (None, Some(actual)) => actual,
                    (None, None) => Type::Unit,
                };

                if let Type::Tensor { dims, .. } = &final_ty {
                    if dims.contains(&0) {
                        self.errors.push(Diagnostic::new(
                            DiagnosticKind::Type,
                            format!("tensor `{}` cannot have a zero-sized dimension", name),
                            Some(*span),
                        ));
                    }
                }

                self.insert_binding(
                    name.clone(),
                    Binding {
                        ty: final_ty,
                        mutable: *mutable,
                        kind: BindingKind::Local,
                        span: *span,
                    },
                );
            }
            Stmt::Assign {
                target,
                value,
                span,
            } => match target {
                AssignTarget::Var { name, span: t_span } => {
                    let binding = self.lookup_binding(name);
                    match binding {
                        None => {
                            self.errors.push(Diagnostic::new(
                                DiagnosticKind::Type,
                                format!("cannot assign to undeclared variable `{}`", name),
                                Some(*t_span),
                            ));
                            let _ = self.check_expr(value, None);
                        }
                        Some(b) => {
                            if b.kind == BindingKind::Const {
                                self.errors.push(Diagnostic::new(
                                    DiagnosticKind::Borrow,
                                    format!("cannot assign to immutable constant `{}`", name),
                                    Some(*span),
                                ));
                            } else if b.kind == BindingKind::LoopVar {
                                self.errors.push(Diagnostic::new(
                                    DiagnosticKind::Borrow,
                                    format!("cannot assign to immutable loop index `{}`", name),
                                    Some(*span),
                                ));
                            } else if !b.mutable {
                                self.errors.push(
                                    Diagnostic::new(
                                        DiagnosticKind::Borrow,
                                        format!("cannot assign to immutable binding `{}`", name),
                                        Some(*span),
                                    )
                                    .with_help(format!(
                                        "declare it as `let mut {}: {} = ...`",
                                        name, b.ty
                                    )),
                                );
                            }
                            let val_ty = self.check_expr(value, Some(&b.ty));
                            if let Some(vt) = val_ty {
                                if !self.types_compatible(&b.ty, &vt) {
                                    self.errors.push(Diagnostic::new(
                                        DiagnosticKind::Type,
                                        format!(
                                            "cannot assign value of type `{}` to `{}` of type `{}`",
                                            vt, name, b.ty
                                        ),
                                        Some(value.span),
                                    ));
                                }
                                if matches!(b.ty, Type::Scalar(ScalarType::T2)) {
                                    self.check_t2_literal_range(value);
                                }
                            }
                        }
                    }
                }
                AssignTarget::Index {
                    name,
                    indices,
                    span: t_span,
                } => {
                    let elem_ty = self.check_index_access(name, indices, *t_span, true);
                    let val_ty = self.check_expr(value, elem_ty.as_ref());
                    if let (Some(et), Some(vt)) = (elem_ty, val_ty) {
                        if !self.types_compatible(&et, &vt) {
                            self.errors.push(Diagnostic::new(
                                DiagnosticKind::Type,
                                format!(
                                    "cannot assign value of type `{}` to element of type `{}`",
                                    vt, et
                                ),
                                Some(value.span),
                            ));
                        }
                        if matches!(et, Type::Scalar(ScalarType::T2)) {
                            self.check_t2_literal_range(value);
                        }
                    }
                }
            },
            Stmt::For {
                var,
                start,
                end,
                body,
                span,
            } => {
                let s_ty = self.check_expr(start, Some(&Type::Scalar(ScalarType::I32)));
                let e_ty = self.check_expr(end, Some(&Type::Scalar(ScalarType::I32)));
                if let Some(t) = s_ty {
                    if !is_int_type(&t) {
                        self.errors.push(Diagnostic::new(
                            DiagnosticKind::Type,
                            format!("loop range start must be an integer, found `{}`", t),
                            Some(start.span),
                        ));
                    }
                }
                if let Some(t) = e_ty {
                    if !is_int_type(&t) {
                        self.errors.push(Diagnostic::new(
                            DiagnosticKind::Type,
                            format!("loop range end must be an integer, found `{}`", t),
                            Some(end.span),
                        ));
                    }
                }
                if let (Some(s_val), Some(e_val)) = (eval_const_int(start), eval_const_int(end)) {
                    if s_val > e_val {
                        self.errors.push(Diagnostic::new(
                            DiagnosticKind::Type,
                            format!(
                                "invalid loop range `{}..{}`: start exceeds end",
                                s_val, e_val
                            ),
                            Some(*span),
                        ));
                    }
                }
                self.push_scope();
                self.insert_binding(
                    var.clone(),
                    Binding {
                        ty: Type::Scalar(ScalarType::I32),
                        mutable: false,
                        kind: BindingKind::LoopVar,
                        span: *span,
                    },
                );
                for inner in &body.stmts {
                    self.check_stmt(inner);
                }
                self.pop_scope();
            }
            Stmt::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                let c_ty = self.check_expr(cond, Some(&Type::Scalar(ScalarType::Bool)));
                if let Some(t) = c_ty {
                    if t != Type::Scalar(ScalarType::Bool) {
                        self.errors.push(Diagnostic::new(
                            DiagnosticKind::Type,
                            format!("`if` condition must be `bool`, found `{}`", t),
                            Some(cond.span),
                        ));
                    }
                }
                self.check_block(then_branch);
                if let Some(eb) = else_branch {
                    self.check_block(eb);
                }
            }
            Stmt::Par { left, right, span } => {
                let outer_vars = self.visible_outer_names();
                let mut left_acc = AccessSet::default();
                let mut right_acc = AccessSet::default();
                collect_block_accesses(left, &outer_vars, &mut BTreeSet::new(), &mut left_acc);
                collect_block_accesses(right, &outer_vars, &mut BTreeSet::new(), &mut right_acc);

                for (var, w_span) in &left_acc.writes {
                    if let Some(r_span) = right_acc.writes.get(var) {
                        self.errors.push(
                            Diagnostic::new(
                                DiagnosticKind::DataRace,
                                format!("conflicting writes to `{}` in both branches of `par` block", var),
                                Some(*r_span),
                            )
                            .with_note(format!("left branch also writes `{}` at line {}:{}", var, w_span.line, w_span.col))
                            .with_help("split output buffers so each `par` branch writes to disjoint memory"),
                        );
                    } else if let Some(r_span) = right_acc.reads.get(var) {
                        self.errors.push(
                            Diagnostic::new(
                                DiagnosticKind::DataRace,
                                format!("`{}` is mutated in left `par` branch and read in right branch", var),
                                Some(*r_span),
                            )
                            .with_note(format!("left branch mutates `{}` at line {}:{}", var, w_span.line, w_span.col))
                            .with_help("move the read after the `par` block or copy into an independent buffer"),
                        );
                    }
                }

                for (var, w_span) in &right_acc.writes {
                    if left_acc.writes.contains_key(var) {
                        continue; // already reported above
                    }
                    if let Some(l_span) = left_acc.reads.get(var) {
                        self.errors.push(
                            Diagnostic::new(
                                DiagnosticKind::DataRace,
                                format!(
                                    "`{}` is mutated in right `par` branch and read in left branch",
                                    var
                                ),
                                Some(*l_span),
                            )
                            .with_note(format!(
                                "right branch mutates `{}` at line {}:{}",
                                var, w_span.line, w_span.col
                            ))
                            .with_help(
                                "move the read after the `par` block or use disjoint buffers",
                            ),
                        );
                    }
                }

                let prev_par = self.in_par;
                self.in_par = true;
                self.check_block(left);
                self.check_block(right);
                self.in_par = prev_par;
                let _ = span;
            }
            Stmt::Return { value, span } => {
                if self.in_par {
                    self.errors.push(Diagnostic::new(
                        DiagnosticKind::Type,
                        "`return` is not allowed inside a `par` block",
                        Some(*span),
                    ));
                }
                match value {
                    None => {
                        if self.current_ret != Type::Unit {
                            self.errors.push(Diagnostic::new(
                                DiagnosticKind::Type,
                                format!("missing return value: expected `{}`", self.current_ret),
                                Some(*span),
                            ));
                        }
                    }
                    Some(expr) => {
                        let expected = self.current_ret.clone();
                        let actual = self.check_expr(expr, Some(&expected));
                        if expected == Type::Unit {
                            self.errors.push(Diagnostic::new(
                                DiagnosticKind::Type,
                                "unexpected return value in function returning unit",
                                Some(expr.span),
                            ));
                        } else if let Some(t) = actual {
                            if !self.types_compatible(&expected, &t) {
                                self.errors.push(Diagnostic::new(
                                    DiagnosticKind::Type,
                                    format!("expected return type `{}`, found `{}`", expected, t),
                                    Some(expr.span),
                                ));
                            }
                        }
                    }
                }
            }
            Stmt::Expr { expr, .. } => {
                let _ = self.check_expr(expr, None);
            }
        }
    }

    fn check_expr(&mut self, expr: &Expr, expected: Option<&Type>) -> Option<Type> {
        let ty = match &expr.kind {
            ExprKind::Int(_) => match expected {
                Some(Type::Scalar(s)) if s.is_integer() => Some(Type::Scalar(*s)),
                Some(Type::Scalar(s)) if s.is_float() => Some(Type::Scalar(*s)),
                _ => Some(Type::Scalar(ScalarType::I32)),
            },
            ExprKind::Float(_) => match expected {
                Some(Type::Scalar(ScalarType::F16)) => Some(Type::Scalar(ScalarType::F16)),
                _ => Some(Type::Scalar(ScalarType::F32)),
            },
            ExprKind::Bool(_) => Some(Type::Scalar(ScalarType::Bool)),
            ExprKind::Str(_) => None,
            ExprKind::Var(name) => match self.lookup_binding(name) {
                Some(b) => Some(b.ty),
                None => {
                    self.errors.push(Diagnostic::new(
                        DiagnosticKind::Type,
                        format!("undeclared identifier `{}`", name),
                        Some(expr.span),
                    ));
                    None
                }
            },
            ExprKind::Borrow { mutable, name } => {
                let binding = self.lookup_binding(name);
                match binding {
                    None => {
                        self.errors.push(Diagnostic::new(
                            DiagnosticKind::Type,
                            format!("cannot borrow undeclared identifier `{}`", name),
                            Some(expr.span),
                        ));
                        None
                    }
                    Some(b) => {
                        if *mutable {
                            if b.kind == BindingKind::Const {
                                self.errors.push(Diagnostic::new(
                                    DiagnosticKind::Borrow,
                                    format!(
                                        "cannot borrow immutable constant `{}` as `&mut`",
                                        name
                                    ),
                                    Some(expr.span),
                                ));
                            } else if b.kind == BindingKind::LoopVar {
                                self.errors.push(Diagnostic::new(
                                    DiagnosticKind::Borrow,
                                    format!(
                                        "cannot borrow immutable loop index `{}` as `&mut`",
                                        name
                                    ),
                                    Some(expr.span),
                                ));
                            } else if !b.mutable {
                                self.errors.push(
                                    Diagnostic::new(
                                        DiagnosticKind::Borrow,
                                        format!(
                                            "cannot borrow immutable binding `{}` as `&mut`",
                                            name
                                        ),
                                        Some(expr.span),
                                    )
                                    .with_help(format!(
                                        "declare it as `let mut {}: {} = ...`",
                                        name, b.ty
                                    )),
                                );
                            }
                        }
                        if let Type::Ref {
                            mutable: inner_mut,
                            inner,
                        } = b.ty
                        {
                            if *mutable && !inner_mut {
                                self.errors.push(Diagnostic::new(
                                    DiagnosticKind::Borrow,
                                    format!(
                                        "cannot reborrow immutable reference `{}` as `&mut`",
                                        name
                                    ),
                                    Some(expr.span),
                                ));
                            }
                            Some(Type::Ref {
                                mutable: *mutable,
                                inner,
                            })
                        } else {
                            Some(Type::Ref {
                                mutable: *mutable,
                                inner: Box::new(b.ty),
                            })
                        }
                    }
                }
            }
            ExprKind::Index { name, indices } => {
                self.check_index_access(name, indices, expr.span, false)
            }
            ExprKind::Unary { op, operand } => {
                let inner = self.check_expr(operand, expected)?;
                match op {
                    UnaryOp::Neg => {
                        if matches!(inner, Type::Scalar(s) if s.is_numeric()) {
                            Some(inner)
                        } else {
                            self.errors.push(Diagnostic::new(
                                DiagnosticKind::Type,
                                format!("unary `-` cannot be applied to type `{}`", inner),
                                Some(expr.span),
                            ));
                            None
                        }
                    }
                    UnaryOp::Not => {
                        if inner == Type::Scalar(ScalarType::Bool) {
                            Some(Type::Scalar(ScalarType::Bool))
                        } else {
                            self.errors.push(Diagnostic::new(
                                DiagnosticKind::Type,
                                format!("logical `!` expects `bool`, found `{}`", inner),
                                Some(expr.span),
                            ));
                            None
                        }
                    }
                }
            }
            ExprKind::Binary { op, left, right } => {
                let lt = self.check_expr(left, None);
                let rt = self.check_expr(right, lt.as_ref());
                match (lt, rt) {
                    (Some(l), Some(r)) => {
                        if op.is_logical() {
                            if l != Type::Scalar(ScalarType::Bool)
                                || r != Type::Scalar(ScalarType::Bool)
                            {
                                self.errors.push(Diagnostic::new(
                                    DiagnosticKind::Type,
                                    format!(
                                        "logical operator `{}` expects `bool` operands, found `{}` and `{}`",
                                        op.symbol(),
                                        l,
                                        r
                                    ),
                                    Some(expr.span),
                                ));
                            }
                            Some(Type::Scalar(ScalarType::Bool))
                        } else if op.is_comparison() {
                            if !self.types_compatible(&l, &r) && !self.types_compatible(&r, &l) {
                                self.errors.push(Diagnostic::new(
                                    DiagnosticKind::Type,
                                    format!(
                                        "cannot compare `{}` with `{}` using `{}`",
                                        l,
                                        r,
                                        op.symbol()
                                    ),
                                    Some(expr.span),
                                ));
                            }
                            Some(Type::Scalar(ScalarType::Bool))
                        } else {
                            // arithmetic
                            if !self.types_compatible(&l, &r) {
                                self.errors.push(Diagnostic::new(
                                    DiagnosticKind::Type,
                                    format!(
                                        "binary operator `{}` requires matching scalar types, found `{}` and `{}`",
                                        op.symbol(),
                                        l,
                                        r
                                    ),
                                    Some(expr.span),
                                ));
                            }
                            if !matches!(l, Type::Scalar(s) if s.is_numeric()) {
                                self.errors.push(Diagnostic::new(
                                    DiagnosticKind::Type,
                                    format!(
                                        "arithmetic operator `{}` cannot be applied to type `{}`",
                                        op.symbol(),
                                        l
                                    ),
                                    Some(expr.span),
                                ));
                            }
                            Some(l)
                        }
                    }
                    _ => None,
                }
            }
            ExprKind::Cast { target, operand } => {
                let src = self.check_expr(operand, None);
                if let Some(s) = src {
                    if !matches!(s, Type::Scalar(_)) {
                        self.errors.push(Diagnostic::new(
                            DiagnosticKind::Type,
                            format!("cannot cast non-scalar type `{}` to `{}`", s, target),
                            Some(operand.span),
                        ));
                    }
                }
                if *target == ScalarType::T2 {
                    self.check_t2_literal_range(operand);
                }
                Some(Type::Scalar(*target))
            }
            ExprKind::Zeros => {
                if let Some(exp) = expected {
                    Some(exp.clone())
                } else {
                    self.errors.push(Diagnostic::new(
                        DiagnosticKind::Type,
                        "`zeros()` requires a known target type",
                        Some(expr.span),
                    ));
                    None
                }
            }
            ExprKind::Load(_) => {
                self.errors.push(Diagnostic::new(
                    DiagnosticKind::Security,
                    "`load()` is only permitted in top-level `const` declarations",
                    Some(expr.span),
                ));
                None
            }
            ExprKind::Argmax(operand) => {
                let arg_ty = self.check_expr(operand, None);
                if let Some(t) = arg_ty {
                    match t {
                        Type::Ref { inner, .. } => match inner.as_ref() {
                            Type::Tensor { elem, dims } if dims.len() == 1 => {
                                if !elem.is_numeric() {
                                    self.errors.push(Diagnostic::new(
                                        DiagnosticKind::Type,
                                        format!("`argmax()` requires numeric tensor elements, found `{}`", elem),
                                        Some(operand.span),
                                    ));
                                }
                            }
                            other => {
                                self.errors.push(Diagnostic::new(
                                    DiagnosticKind::Type,
                                    format!("`argmax()` requires a reference to a 1D tensor, found `&{}`", other),
                                    Some(operand.span),
                                ));
                            }
                        },
                        other => {
                            self.errors.push(
                                Diagnostic::new(
                                    DiagnosticKind::Type,
                                    format!("`argmax()` requires a tensor reference `&Tensor[T, N]`, found `{}`", other),
                                    Some(operand.span),
                                )
                                .with_help("pass a reference, e.g. `argmax(&scores)`"),
                            );
                        }
                    }
                }
                Some(Type::Scalar(ScalarType::U32))
            }
            ExprKind::Tdot {
                weights,
                row,
                input,
            } => {
                let w_cols = match self.lookup_binding(weights) {
                    None => {
                        self.errors.push(Diagnostic::new(
                            DiagnosticKind::Type,
                            format!("undeclared weight tensor `{}` in `tdot()`", weights),
                            Some(expr.span),
                        ));
                        None
                    }
                    Some(b) => match b.ty.strip_ref() {
                        Type::Tensor {
                            elem: ScalarType::T2,
                            dims,
                        } if dims.len() == 2 => Some(dims[1]),
                        other => {
                            self.errors.push(Diagnostic::new(
                                DiagnosticKind::Type,
                                format!(
                                    "`tdot()` weight matrix `{}` must be 2D `Tensor[t2, R, C]`, found `{}`",
                                    weights, other
                                ),
                                Some(expr.span),
                            ));
                            None
                        }
                    },
                };
                if let Some(rt) = self.check_expr(row, Some(&Type::Scalar(ScalarType::I32))) {
                    if !is_int_type(&rt) {
                        self.errors.push(Diagnostic::new(
                            DiagnosticKind::Type,
                            format!("`tdot()` row index must be an integer, found `{}`", rt),
                            Some(row.span),
                        ));
                    }
                }
                if let Some(it) = self.check_expr(input, None) {
                    match it {
                        Type::Ref { inner, .. } => match inner.as_ref() {
                            Type::Tensor { elem, dims }
                                if dims.len() == 1
                                    && matches!(
                                        elem,
                                        ScalarType::T2 | ScalarType::I8 | ScalarType::I32
                                    ) =>
                            {
                                if let Some(cols) = w_cols {
                                    if dims[0] != cols {
                                        self.errors.push(Diagnostic::new(
                                            DiagnosticKind::Type,
                                            format!(
                                                "`tdot()` shape mismatch: `{}` has {} columns, input vector has length {}",
                                                weights, cols, dims[0]
                                            ),
                                            Some(input.span),
                                        ));
                                    }
                                }
                            }
                            other => {
                                self.errors.push(Diagnostic::new(
                                    DiagnosticKind::Type,
                                    format!(
                                        "`tdot()` input must be `&Tensor[t2|i8|i32, C]`, found `&{}`",
                                        other
                                    ),
                                    Some(input.span),
                                ));
                            }
                        },
                        other => {
                            self.errors.push(
                                Diagnostic::new(
                                    DiagnosticKind::Type,
                                    format!(
                                        "`tdot()` input must be a tensor reference `&Tensor[t2|i8|i32, C]`, found `{}`",
                                        other
                                    ),
                                    Some(input.span),
                                )
                                .with_help("pass a reference, e.g. `tdot(W, i, &image)`"),
                            );
                        }
                    }
                }
                Some(Type::Scalar(ScalarType::I32))
            }
            ExprKind::Tmatvec {
                weights,
                input,
                output,
            } => {
                let w_shape = match self.lookup_binding(weights) {
                    None => {
                        self.errors.push(Diagnostic::new(
                            DiagnosticKind::Type,
                            format!("undeclared weight tensor `{}` in `tmatvec()`", weights),
                            Some(expr.span),
                        ));
                        None
                    }
                    Some(b) => match b.ty.strip_ref() {
                        Type::Tensor {
                            elem: ScalarType::T2,
                            dims,
                        } if dims.len() == 2 => Some((dims[0], dims[1])),
                        other => {
                            self.errors.push(Diagnostic::new(
                                DiagnosticKind::Type,
                                format!(
                                    "`tmatvec()` weight matrix `{}` must be 2D `Tensor[t2, R, C]`, found `{}`",
                                    weights, other
                                ),
                                Some(expr.span),
                            ));
                            None
                        }
                    },
                };
                if let Some(it) = self.check_expr(input, None) {
                    match it {
                        Type::Ref { inner, .. } => match inner.as_ref() {
                            Type::Tensor { elem, dims }
                                if dims.len() == 1
                                    && matches!(
                                        elem,
                                        ScalarType::T2 | ScalarType::I8 | ScalarType::I32
                                    ) =>
                            {
                                if let Some((_, cols)) = w_shape {
                                    if dims[0] != cols {
                                        self.errors.push(Diagnostic::new(
                                            DiagnosticKind::Type,
                                            format!(
                                                "`tmatvec()` input length mismatch: `{}` has {} cols, input has {}",
                                                weights, cols, dims[0]
                                            ),
                                            Some(input.span),
                                        ));
                                    }
                                }
                            }
                            other => {
                                self.errors.push(Diagnostic::new(
                                    DiagnosticKind::Type,
                                    format!(
                                        "`tmatvec()` input must be `&Tensor[t2|i8|i32, C]`, found `&{}`",
                                        other
                                    ),
                                    Some(input.span),
                                ));
                            }
                        },
                        other => {
                            self.errors.push(Diagnostic::new(
                                DiagnosticKind::Type,
                                format!(
                                    "`tmatvec()` input must be a reference `&Tensor[t2|i8|i32, C]`, found `{}`",
                                    other
                                ),
                                Some(input.span),
                            ));
                        }
                    }
                }
                if let Some(ot) = self.check_expr(output, None) {
                    match ot {
                        Type::Ref {
                            mutable: true,
                            inner,
                        } => match inner.as_ref() {
                            Type::Tensor {
                                elem: ScalarType::I32,
                                dims,
                            } if dims.len() == 1 => {
                                if let Some((rows, _)) = w_shape {
                                    if dims[0] != rows {
                                        self.errors.push(Diagnostic::new(
                                            DiagnosticKind::Type,
                                            format!(
                                                "`tmatvec()` output length mismatch: `{}` has {} rows, output has {}",
                                                weights, rows, dims[0]
                                            ),
                                            Some(output.span),
                                        ));
                                    }
                                }
                            }
                            other => {
                                self.errors.push(Diagnostic::new(
                                    DiagnosticKind::Type,
                                    format!(
                                        "`tmatvec()` output must be `&mut Tensor[i32, R]`, found `&mut {}`",
                                        other
                                    ),
                                    Some(output.span),
                                ));
                            }
                        },
                        _ => {
                            self.errors.push(Diagnostic::new(
                                DiagnosticKind::Borrow,
                                "`tmatvec()` output must be a mutable reference `&mut Tensor[i32, R]`",
                                Some(output.span),
                            ));
                        }
                    }
                }
                Some(Type::Unit)
            }
            ExprKind::Clamp { value, lo, hi } => {
                if let Some(vt) = self.check_expr(value, Some(&Type::Scalar(ScalarType::I32))) {
                    if vt != Type::Scalar(ScalarType::I32) {
                        self.errors.push(Diagnostic::new(
                            DiagnosticKind::Type,
                            format!("`clamp()` value must be `i32`, found `{}`", vt),
                            Some(value.span),
                        ));
                    }
                }
                if let Some(lt) = self.check_expr(lo, Some(&Type::Scalar(ScalarType::I32))) {
                    if lt != Type::Scalar(ScalarType::I32) {
                        self.errors.push(Diagnostic::new(
                            DiagnosticKind::Type,
                            format!("`clamp()` lower bound must be `i32`, found `{}`", lt),
                            Some(lo.span),
                        ));
                    }
                }
                if let Some(ht) = self.check_expr(hi, Some(&Type::Scalar(ScalarType::I32))) {
                    if ht != Type::Scalar(ScalarType::I32) {
                        self.errors.push(Diagnostic::new(
                            DiagnosticKind::Type,
                            format!("`clamp()` upper bound must be `i32`, found `{}`", ht),
                            Some(hi.span),
                        ));
                    }
                }
                Some(Type::Scalar(ScalarType::I32))
            }
            ExprKind::TmatvecLut {
                weights,
                input,
                output,
            } => {
                self.check_tmatvec_like(weights, input, output, expr.span, "tmatvec_lut", false);
                Some(Type::Unit)
            }
            ExprKind::StreamMatvec {
                weights,
                input,
                output,
            } => {
                self.check_tmatvec_like(weights, input, output, expr.span, "stream_matvec", true);
                Some(Type::Unit)
            }
            ExprKind::Hbind { a, b, output } => {
                let ba = self.check_hyper_ref(a, false, "hbind");
                let bb = self.check_hyper_ref(b, false, "hbind");
                let bo = self.check_hyper_ref(output, true, "hbind");
                if let (Some(wa), Some(wb)) = (ba, bb) {
                    if wa != wb {
                        self.errors.push(Diagnostic::new(
                            DiagnosticKind::Type,
                            format!("`hbind()` width mismatch: Hyper[{}] vs Hyper[{}]", wa, wb),
                            Some(expr.span),
                        ));
                    }
                    if let Some(wo) = bo {
                        if wo != wa {
                            self.errors.push(Diagnostic::new(
                                DiagnosticKind::Type,
                                format!(
                                    "`hbind()` output width mismatch: Hyper[{}] vs Hyper[{}]",
                                    wo, wa
                                ),
                                Some(expr.span),
                            ));
                        }
                    }
                }
                Some(Type::Unit)
            }
            ExprKind::Hpermute { a, shift, output } => {
                let ba = self.check_hyper_ref(a, false, "hpermute");
                if let Some(st) = self.check_expr(shift, Some(&Type::Scalar(ScalarType::I32))) {
                    if !is_int_type(&st) {
                        self.errors.push(Diagnostic::new(
                            DiagnosticKind::Type,
                            format!("`hpermute()` shift must be an integer, found `{}`", st),
                            Some(shift.span),
                        ));
                    }
                }
                let bo = self.check_hyper_ref(output, true, "hpermute");
                if let (Some(wa), Some(wo)) = (ba, bo) {
                    if wa != wo {
                        self.errors.push(Diagnostic::new(
                            DiagnosticKind::Type,
                            format!(
                                "`hpermute()` width mismatch: Hyper[{}] vs Hyper[{}]",
                                wa, wo
                            ),
                            Some(expr.span),
                        ));
                    }
                }
                Some(Type::Unit)
            }
            ExprKind::Hsim { a, b } => {
                let ba = self.check_hyper_ref(a, false, "hsim");
                let bb = self.check_hyper_ref(b, false, "hsim");
                if let (Some(wa), Some(wb)) = (ba, bb) {
                    if wa != wb {
                        self.errors.push(Diagnostic::new(
                            DiagnosticKind::Type,
                            format!("`hsim()` width mismatch: Hyper[{}] vs Hyper[{}]", wa, wb),
                            Some(expr.span),
                        ));
                    }
                }
                Some(Type::Scalar(ScalarType::U32))
            }
            ExprKind::Hset { target, idx, bit } => {
                let _ = self.check_hyper_ref(target, true, "hset");
                if let Some(it) = self.check_expr(idx, Some(&Type::Scalar(ScalarType::I32))) {
                    if !is_int_type(&it) {
                        self.errors.push(Diagnostic::new(
                            DiagnosticKind::Type,
                            format!("`hset()` bit index must be an integer, found `{}`", it),
                            Some(idx.span),
                        ));
                    }
                }
                if let Some(bt) = self.check_expr(bit, Some(&Type::Scalar(ScalarType::I32))) {
                    if !is_int_type(&bt) {
                        self.errors.push(Diagnostic::new(
                            DiagnosticKind::Type,
                            format!(
                                "`hset()` bit value must be an integer (0 or 1), found `{}`",
                                bt
                            ),
                            Some(bit.span),
                        ));
                    }
                }
                Some(Type::Unit)
            }
            ExprKind::Call { name, args } => {
                if let Some(caller) = self.current_fn.clone() {
                    let entry = self.call_graph.entry(caller).or_default();
                    if !entry.contains(name) {
                        entry.push(name.clone());
                    }
                }
                let target_fn = self.functions.get(name).copied();
                match target_fn {
                    None => {
                        self.errors.push(Diagnostic::new(
                            DiagnosticKind::Type,
                            format!("call to undeclared function `{}`", name),
                            Some(expr.span),
                        ));
                        for a in args {
                            let _ = self.check_expr(a, None);
                        }
                        None
                    }
                    Some(f) => {
                        self.check_arg_aliasing(args);
                        if args.len() != f.params.len() {
                            self.errors.push(Diagnostic::new(
                                DiagnosticKind::Type,
                                format!(
                                    "function `{}` expects {} argument(s), found {}",
                                    name,
                                    f.params.len(),
                                    args.len()
                                ),
                                Some(expr.span),
                            ));
                        }
                        for (arg, param) in args.iter().zip(f.params.iter()) {
                            let at = self.check_expr(arg, Some(&param.ty));
                            if let Some(t) = at {
                                if !self.types_compatible(&param.ty, &t) {
                                    self.errors.push(Diagnostic::new(
                                        DiagnosticKind::Type,
                                        format!(
                                            "argument `{}` to `{}` expects `{}`, found `{}`",
                                            param.name, name, param.ty, t
                                        ),
                                        Some(arg.span),
                                    ));
                                }
                            }
                        }
                        Some(f.ret_type.clone())
                    }
                }
            }
            ExprKind::MethodCall {
                object,
                method,
                args,
            } => {
                self.check_arg_aliasing(args);
                let dev_entry = self.devices.get(object).map(|(d, m)| (*d, m.clone()));
                match dev_entry {
                    None => {
                        self.errors.push(
                            Diagnostic::new(
                                DiagnosticKind::Security,
                                format!("undeclared device `{}`", object),
                                Some(expr.span),
                            )
                            .with_help(format!(
                                "declare `device {} {{ fn {}(...) }}` at top level to grant this capability",
                                object, method
                            )),
                        );
                        for a in args {
                            let _ = self.check_expr(a, None);
                        }
                        None
                    }
                    Some((_, methods)) => match methods.get(method) {
                        None => {
                            self.errors.push(
                                Diagnostic::new(
                                    DiagnosticKind::Security,
                                    format!("undeclared capability `{}.{}`", object, method),
                                    Some(expr.span),
                                )
                                .with_help(format!(
                                    "add `fn {}(...)` inside `device {} {{ ... }}` if this capability is intended",
                                    method, object
                                )),
                            );
                            for a in args {
                                let _ = self.check_expr(a, None);
                            }
                            None
                        }
                        Some(m) => {
                            self.used_capabilities
                                .insert((object.clone(), method.clone()));
                            if let Some(caller) = self.current_fn.clone() {
                                let entry = self.device_calls.entry(caller).or_default();
                                let pair = (object.clone(), method.clone());
                                if !entry.contains(&pair) {
                                    entry.push(pair);
                                }
                            }
                            if args.len() != m.params.len() {
                                self.errors.push(Diagnostic::new(
                                    DiagnosticKind::Security,
                                    format!(
                                        "capability `{}.{}` expects {} argument(s), found {}",
                                        object,
                                        method,
                                        m.params.len(),
                                        args.len()
                                    ),
                                    Some(expr.span),
                                ));
                            }
                            for (arg, param) in args.iter().zip(m.params.iter()) {
                                let at = self.check_expr(arg, Some(&param.ty));
                                if let Some(t) = at {
                                    if !self.types_compatible(&param.ty, &t) {
                                        self.errors.push(Diagnostic::new(
                                            DiagnosticKind::Type,
                                            format!(
                                                "argument `{}` to `{}.{}` expects `{}`, found `{}`",
                                                param.name, object, method, param.ty, t
                                            ),
                                            Some(arg.span),
                                        ));
                                    }
                                }
                            }
                            Some(m.ret_type.clone())
                        }
                    },
                }
            }
        };

        if let Some(ref t) = ty {
            self.expr_types.insert(expr.span.offset, t.clone());
        }
        ty
    }

    fn check_index_access(
        &mut self,
        name: &str,
        indices: &[Expr],
        span: Span,
        for_write: bool,
    ) -> Option<Type> {
        let binding = self.lookup_binding(name);
        let binding = match binding {
            Some(b) => b,
            None => {
                self.errors.push(Diagnostic::new(
                    DiagnosticKind::Type,
                    format!("undeclared tensor `{}`", name),
                    Some(span),
                ));
                return None;
            }
        };

        if for_write {
            match &binding.ty {
                Type::Ref { mutable: false, .. } => {
                    self.errors.push(Diagnostic::new(
                        DiagnosticKind::Borrow,
                        format!("cannot mutate element of immutable reference `{}`", name),
                        Some(span),
                    ));
                }
                Type::Ref { mutable: true, .. } => {}
                _ => {
                    if binding.kind == BindingKind::Const {
                        self.errors.push(Diagnostic::new(
                            DiagnosticKind::Borrow,
                            format!("cannot mutate constant tensor `{}`", name),
                            Some(span),
                        ));
                    } else if !binding.mutable {
                        self.errors.push(
                            Diagnostic::new(
                                DiagnosticKind::Borrow,
                                format!("cannot mutate immutable tensor `{}`", name),
                                Some(span),
                            )
                            .with_help(format!(
                                "declare it as `let mut {}: {} = ...`",
                                name, binding.ty
                            )),
                        );
                    }
                }
            }
        }

        let (elem, rank) = match binding.ty.strip_ref() {
            Type::Tensor { elem, dims } => (*elem, dims.len()),
            other => {
                self.errors.push(Diagnostic::new(
                    DiagnosticKind::Type,
                    format!("cannot index non-tensor `{}` of type `{}`", name, other),
                    Some(span),
                ));
                return None;
            }
        };

        if indices.len() != rank {
            self.errors.push(Diagnostic::new(
                DiagnosticKind::Type,
                format!(
                    "tensor `{}` has rank {}, but {} index expression(s) were supplied",
                    name,
                    rank,
                    indices.len()
                ),
                Some(span),
            ));
        }

        for idx in indices {
            let it = self.check_expr(idx, Some(&Type::Scalar(ScalarType::I32)));
            if let Some(t) = it {
                if !is_int_type(&t) {
                    self.errors.push(Diagnostic::new(
                        DiagnosticKind::Type,
                        format!("tensor index must be an integer, found `{}`", t),
                        Some(idx.span),
                    ));
                }
            }
        }

        Some(Type::Scalar(elem))
    }

    fn check_tmatvec_like(
        &mut self,
        weights: &str,
        input: &Expr,
        output: &Expr,
        span: Span,
        label: &str,
        require_stream: bool,
    ) {
        let w_shape = match self.lookup_binding(weights) {
            None => {
                self.errors.push(Diagnostic::new(
                    DiagnosticKind::Type,
                    format!("undeclared weight tensor `{}` in `{}()`", weights, label),
                    Some(span),
                ));
                None
            }
            Some(b) => match b.ty.strip_ref() {
                Type::StreamTensor {
                    elem: ScalarType::T2,
                    rows,
                    cols,
                    ..
                } if require_stream => Some((*rows, *cols)),
                Type::Tensor {
                    elem: ScalarType::T2,
                    dims,
                } if !require_stream && dims.len() == 2 => Some((dims[0], dims[1])),
                other => {
                    let expected = if require_stream {
                        "StreamTensor[t2, R, C, chunk_rows]"
                    } else {
                        "2D Tensor[t2, R, C]"
                    };
                    self.errors.push(Diagnostic::new(
                        DiagnosticKind::Type,
                        format!(
                            "`{}()` weight matrix `{}` must be `{}`, found `{}`",
                            label, weights, expected, other
                        ),
                        Some(span),
                    ));
                    None
                }
            },
        };
        if let Some(it) = self.check_expr(input, None) {
            match it {
                Type::Ref { inner, .. } => match inner.as_ref() {
                    Type::Tensor { elem, dims }
                        if dims.len() == 1
                            && matches!(
                                elem,
                                ScalarType::T2 | ScalarType::I8 | ScalarType::I32
                            ) =>
                    {
                        if let Some((_, cols)) = w_shape {
                            if dims[0] != cols {
                                self.errors.push(Diagnostic::new(
                                    DiagnosticKind::Type,
                                    format!(
                                        "`{}()` input length mismatch: `{}` has {} cols, input has {}",
                                        label, weights, cols, dims[0]
                                    ),
                                    Some(input.span),
                                ));
                            }
                        }
                    }
                    other => {
                        self.errors.push(Diagnostic::new(
                            DiagnosticKind::Type,
                            format!(
                                "`{}()` input must be `&Tensor[t2|i8|i32, C]`, found `&{}`",
                                label, other
                            ),
                            Some(input.span),
                        ));
                    }
                },
                other => {
                    self.errors.push(Diagnostic::new(
                        DiagnosticKind::Type,
                        format!(
                            "`{}()` input must be a reference `&Tensor[t2|i8|i32, C]`, found `{}`",
                            label, other
                        ),
                        Some(input.span),
                    ));
                }
            }
        }
        if let Some(ot) = self.check_expr(output, None) {
            match ot {
                Type::Ref {
                    mutable: true,
                    inner,
                } => match inner.as_ref() {
                    Type::Tensor {
                        elem: ScalarType::I32,
                        dims,
                    } if dims.len() == 1 => {
                        if let Some((rows, _)) = w_shape {
                            if dims[0] != rows {
                                self.errors.push(Diagnostic::new(
                                    DiagnosticKind::Type,
                                    format!(
                                        "`{}()` output length mismatch: `{}` has {} rows, output has {}",
                                        label, weights, rows, dims[0]
                                    ),
                                    Some(output.span),
                                ));
                            }
                        }
                    }
                    other => {
                        self.errors.push(Diagnostic::new(
                            DiagnosticKind::Type,
                            format!(
                                "`{}()` output must be `&mut Tensor[i32, R]`, found `&mut {}`",
                                label, other
                            ),
                            Some(output.span),
                        ));
                    }
                },
                _ => {
                    self.errors.push(Diagnostic::new(
                        DiagnosticKind::Borrow,
                        format!(
                            "`{}()` output must be a mutable reference `&mut Tensor[i32, R]`",
                            label
                        ),
                        Some(output.span),
                    ));
                }
            }
        }
    }

    fn check_hyper_ref(&mut self, expr: &Expr, require_mut: bool, label: &str) -> Option<usize> {
        let ty = self.check_expr(expr, None)?;
        match ty {
            Type::Ref { mutable, inner } => {
                if require_mut && !mutable {
                    self.errors.push(Diagnostic::new(
                        DiagnosticKind::Borrow,
                        format!("`{}()` requires a mutable reference `&mut Hyper[N]`", label),
                        Some(expr.span),
                    ));
                }
                match inner.as_ref() {
                    Type::Hyper { bits } => Some(*bits),
                    other => {
                        self.errors.push(Diagnostic::new(
                            DiagnosticKind::Type,
                            format!("`{}()` expects `Hyper[N]`, found `{}`", label, other),
                            Some(expr.span),
                        ));
                        None
                    }
                }
            }
            other => {
                self.errors.push(Diagnostic::new(
                    DiagnosticKind::Type,
                    format!(
                        "`{}()` expects `{}` reference to `Hyper[N]`, found `{}`",
                        label,
                        if require_mut { "&mut" } else { "&" },
                        other
                    ),
                    Some(expr.span),
                ));
                None
            }
        }
    }

    fn check_arg_aliasing(&mut self, args: &[Expr]) {
        let mut mut_borrows: HashMap<String, Span> = HashMap::new();
        let mut imm_borrows: HashMap<String, Span> = HashMap::new();
        for arg in args {
            if let ExprKind::Borrow { mutable, name } = &arg.kind {
                if *mutable {
                    if let Some(prev) = mut_borrows.get(name) {
                        self.errors.push(
                            Diagnostic::new(
                                DiagnosticKind::Borrow,
                                format!(
                                    "cannot pass `{}` as `&mut` more than once in the same call",
                                    name
                                ),
                                Some(arg.span),
                            )
                            .with_note(format!(
                                "first mutable borrow at line {}:{}",
                                prev.line, prev.col
                            )),
                        );
                    } else if let Some(prev) = imm_borrows.get(name) {
                        self.errors.push(
                            Diagnostic::new(
                                DiagnosticKind::Borrow,
                                format!(
                                    "cannot borrow `{}` as both `&` and `&mut` in the same call",
                                    name
                                ),
                                Some(arg.span),
                            )
                            .with_note(format!(
                                "immutable borrow at line {}:{}",
                                prev.line, prev.col
                            )),
                        );
                    }
                    mut_borrows.insert(name.clone(), arg.span);
                } else {
                    if let Some(prev) = mut_borrows.get(name) {
                        self.errors.push(
                            Diagnostic::new(
                                DiagnosticKind::Borrow,
                                format!(
                                    "cannot borrow `{}` as both `&mut` and `&` in the same call",
                                    name
                                ),
                                Some(arg.span),
                            )
                            .with_note(format!(
                                "mutable borrow at line {}:{}",
                                prev.line, prev.col
                            )),
                        );
                    }
                    imm_borrows.insert(name.clone(), arg.span);
                }
            }
        }
    }

    fn check_t2_literal_range(&mut self, expr: &Expr) {
        if let Some(val) = eval_const_int(expr) {
            if !(-1..=1).contains(&val) {
                self.errors.push(Diagnostic::new(
                    DiagnosticKind::Type,
                    format!(
                        "BitNet `t2` ternary value must be in {{-1, 0, +1}}, found `{}`",
                        val
                    ),
                    Some(expr.span),
                ));
            }
        }
    }

    fn check_recursion(&mut self) -> Vec<String> {
        // 0 = unvisited, 1 = visiting (on stack), 2 = done
        let mut color: HashMap<String, u8> = HashMap::new();
        let mut stack: Vec<String> = Vec::new();
        let mut post_order: Vec<String> = Vec::new();
        let names: Vec<String> = self
            .program
            .functions
            .iter()
            .map(|f| f.name.clone())
            .collect();

        for name in &names {
            if color.get(name).copied().unwrap_or(0) == 0 {
                self.dfs_call_graph(name, &mut color, &mut stack, &mut post_order);
            }
        }
        post_order
    }

    fn dfs_call_graph(
        &mut self,
        node: &str,
        color: &mut HashMap<String, u8>,
        stack: &mut Vec<String>,
        post_order: &mut Vec<String>,
    ) {
        color.insert(node.to_string(), 1);
        stack.push(node.to_string());

        let callees = self.call_graph.get(node).cloned().unwrap_or_default();
        for callee in callees {
            if !self.functions.contains_key(&callee) {
                continue;
            }
            match color.get(&callee).copied().unwrap_or(0) {
                1 => {
                    let start_idx = stack.iter().position(|n| n == &callee).unwrap_or(0);
                    let mut cycle = stack[start_idx..].to_vec();
                    cycle.push(callee.clone());
                    let span = self.functions.get(node).map(|f| f.span);
                    self.errors.push(
                        Diagnostic::new(
                            DiagnosticKind::Recursion,
                            format!(
                                "unbounded stack recursion detected: {}",
                                cycle.join(" -> ")
                            ),
                            span,
                        )
                        .with_help("AZAAB v0.1 forbids direct and mutual recursion so peak RAM is statically provable; rewrite using a bounded `for` loop"),
                    );
                }
                0 => self.dfs_call_graph(&callee, color, stack, post_order),
                _ => {}
            }
        }

        stack.pop();
        color.insert(node.to_string(), 2);
        post_order.push(node.to_string());
    }

    fn types_compatible(&self, expected: &Type, actual: &Type) -> bool {
        if expected == actual {
            return true;
        }
        match (expected, actual) {
            (
                Type::Ref {
                    mutable: false,
                    inner: e_inner,
                },
                Type::Ref {
                    mutable: true,
                    inner: a_inner,
                },
            ) => e_inner == a_inner,
            _ => false,
        }
    }

    fn lookup_binding(&self, name: &str) -> Option<Binding> {
        for scope in self.scopes.iter().rev() {
            if let Some(b) = scope.get(name) {
                return Some(b.clone());
            }
        }
        self.consts.get(name).map(|c| Binding {
            ty: c.ty.clone(),
            mutable: false,
            kind: BindingKind::Const,
            span: c.span,
        })
    }

    fn visible_outer_names(&self) -> BTreeSet<String> {
        let mut names = BTreeSet::new();
        for scope in &self.scopes {
            for k in scope.keys() {
                names.insert(k.clone());
            }
        }
        for k in self.consts.keys() {
            names.insert(k.clone());
        }
        names
    }

    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    fn insert_binding(&mut self, name: String, binding: Binding) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name, binding);
        }
    }
}

fn is_int_type(ty: &Type) -> bool {
    matches!(ty, Type::Scalar(s) if s.is_integer())
}

fn eval_const_int(expr: &Expr) -> Option<i128> {
    match &expr.kind {
        ExprKind::Int(v) => Some(*v),
        ExprKind::Unary {
            op: UnaryOp::Neg,
            operand,
        } => eval_const_int(operand).map(|v| -v),
        _ => None,
    }
}

fn block_always_returns(block: &Block) -> bool {
    for stmt in &block.stmts {
        match stmt {
            Stmt::Return { .. } => return true,
            Stmt::If {
                then_branch,
                else_branch: Some(else_b),
                ..
            } if block_always_returns(then_branch) && block_always_returns(else_b) => {
                return true;
            }
            _ => {}
        }
    }
    false
}

fn collect_block_accesses(
    block: &Block,
    outer_vars: &BTreeSet<String>,
    local_shadow: &mut BTreeSet<String>,
    acc: &mut AccessSet,
) {
    let mut added_locals = Vec::new();
    for stmt in &block.stmts {
        match stmt {
            Stmt::Let { name, init, .. } => {
                collect_expr_accesses(init, outer_vars, local_shadow, acc);
                if local_shadow.insert(name.clone()) {
                    added_locals.push(name.clone());
                }
            }
            Stmt::Assign { target, value, .. } => {
                match target {
                    AssignTarget::Var { name, span } => {
                        if outer_vars.contains(name) && !local_shadow.contains(name) {
                            acc.writes.entry(name.clone()).or_insert(*span);
                        }
                    }
                    AssignTarget::Index {
                        name,
                        indices,
                        span,
                    } => {
                        if outer_vars.contains(name) && !local_shadow.contains(name) {
                            acc.writes.entry(name.clone()).or_insert(*span);
                        }
                        for idx in indices {
                            collect_expr_accesses(idx, outer_vars, local_shadow, acc);
                        }
                    }
                }
                collect_expr_accesses(value, outer_vars, local_shadow, acc);
            }
            Stmt::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                collect_expr_accesses(start, outer_vars, local_shadow, acc);
                collect_expr_accesses(end, outer_vars, local_shadow, acc);
                let inserted = local_shadow.insert(var.clone());
                collect_block_accesses(body, outer_vars, local_shadow, acc);
                if inserted {
                    local_shadow.remove(var);
                }
            }
            Stmt::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                collect_expr_accesses(cond, outer_vars, local_shadow, acc);
                collect_block_accesses(then_branch, outer_vars, local_shadow, acc);
                if let Some(eb) = else_branch {
                    collect_block_accesses(eb, outer_vars, local_shadow, acc);
                }
            }
            Stmt::Par { left, right, .. } => {
                collect_block_accesses(left, outer_vars, local_shadow, acc);
                collect_block_accesses(right, outer_vars, local_shadow, acc);
            }
            Stmt::Return { value: Some(e), .. } => {
                collect_expr_accesses(e, outer_vars, local_shadow, acc);
            }
            Stmt::Return { value: None, .. } => {}
            Stmt::Expr { expr, .. } => {
                collect_expr_accesses(expr, outer_vars, local_shadow, acc);
            }
        }
    }
    for name in added_locals {
        local_shadow.remove(&name);
    }
}

fn collect_expr_accesses(
    expr: &Expr,
    outer_vars: &BTreeSet<String>,
    local_shadow: &BTreeSet<String>,
    acc: &mut AccessSet,
) {
    match &expr.kind {
        ExprKind::Var(name) => {
            if outer_vars.contains(name) && !local_shadow.contains(name) {
                acc.reads.entry(name.clone()).or_insert(expr.span);
            }
        }
        ExprKind::Borrow { mutable, name } => {
            if outer_vars.contains(name) && !local_shadow.contains(name) {
                if *mutable {
                    acc.writes.entry(name.clone()).or_insert(expr.span);
                } else {
                    acc.reads.entry(name.clone()).or_insert(expr.span);
                }
            }
        }
        ExprKind::Index { name, indices } => {
            if outer_vars.contains(name) && !local_shadow.contains(name) {
                acc.reads.entry(name.clone()).or_insert(expr.span);
            }
            for idx in indices {
                collect_expr_accesses(idx, outer_vars, local_shadow, acc);
            }
        }
        ExprKind::Binary { left, right, .. } => {
            collect_expr_accesses(left, outer_vars, local_shadow, acc);
            collect_expr_accesses(right, outer_vars, local_shadow, acc);
        }
        ExprKind::Unary { operand, .. }
        | ExprKind::Cast { operand, .. }
        | ExprKind::Argmax(operand) => {
            collect_expr_accesses(operand, outer_vars, local_shadow, acc);
        }
        ExprKind::Tdot {
            weights,
            row,
            input,
        } => {
            if outer_vars.contains(weights) && !local_shadow.contains(weights) {
                acc.reads.entry(weights.clone()).or_insert(expr.span);
            }
            collect_expr_accesses(row, outer_vars, local_shadow, acc);
            collect_expr_accesses(input, outer_vars, local_shadow, acc);
        }
        ExprKind::Tmatvec {
            weights,
            input,
            output,
        } => {
            if outer_vars.contains(weights) && !local_shadow.contains(weights) {
                acc.reads.entry(weights.clone()).or_insert(expr.span);
            }
            collect_expr_accesses(input, outer_vars, local_shadow, acc);
            collect_expr_accesses(output, outer_vars, local_shadow, acc);
        }
        ExprKind::Clamp { value, lo, hi } => {
            collect_expr_accesses(value, outer_vars, local_shadow, acc);
            collect_expr_accesses(lo, outer_vars, local_shadow, acc);
            collect_expr_accesses(hi, outer_vars, local_shadow, acc);
        }
        ExprKind::TmatvecLut {
            weights,
            input,
            output,
        }
        | ExprKind::StreamMatvec {
            weights,
            input,
            output,
        } => {
            if outer_vars.contains(weights) && !local_shadow.contains(weights) {
                acc.reads.entry(weights.clone()).or_insert(expr.span);
            }
            collect_expr_accesses(input, outer_vars, local_shadow, acc);
            collect_expr_accesses(output, outer_vars, local_shadow, acc);
        }
        ExprKind::Hbind { a, b, output } => {
            collect_expr_accesses(a, outer_vars, local_shadow, acc);
            collect_expr_accesses(b, outer_vars, local_shadow, acc);
            collect_expr_accesses(output, outer_vars, local_shadow, acc);
        }
        ExprKind::Hpermute { a, shift, output } => {
            collect_expr_accesses(a, outer_vars, local_shadow, acc);
            collect_expr_accesses(shift, outer_vars, local_shadow, acc);
            collect_expr_accesses(output, outer_vars, local_shadow, acc);
        }
        ExprKind::Hsim { a, b } => {
            collect_expr_accesses(a, outer_vars, local_shadow, acc);
            collect_expr_accesses(b, outer_vars, local_shadow, acc);
        }
        ExprKind::Hset { target, idx, bit } => {
            collect_expr_accesses(target, outer_vars, local_shadow, acc);
            collect_expr_accesses(idx, outer_vars, local_shadow, acc);
            collect_expr_accesses(bit, outer_vars, local_shadow, acc);
        }
        ExprKind::Call { args, .. } | ExprKind::MethodCall { args, .. } => {
            for a in args {
                collect_expr_accesses(a, outer_vars, local_shadow, acc);
            }
        }
        ExprKind::Int(_)
        | ExprKind::Float(_)
        | ExprKind::Bool(_)
        | ExprKind::Str(_)
        | ExprKind::Zeros
        | ExprKind::Load(_) => {}
    }
}
