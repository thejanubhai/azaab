use crate::ast::{
    AssignTarget, BinaryOp, Block, BudgetDecl, BudgetUnit, ConstDecl, DeviceDecl, DeviceMethod,
    Expr, ExprKind, FunctionDecl, OpsBudgetDecl, Param, Program, ScalarType, Stmt, Type, UnaryOp,
};
use crate::diagnostics::{Diagnostic, DiagnosticKind, Span};
use crate::lexer::{Token, TokenKind};

enum ParsedBudget {
    Ram(BudgetDecl),
    Flash(BudgetDecl),
    Ops(OpsBudgetDecl),
}

pub struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    errors: Vec<Diagnostic>,
}

impl Parser {
    pub fn new(tokens: Vec<Token>) -> Self {
        Self {
            tokens,
            pos: 0,
            errors: Vec::new(),
        }
    }

    pub fn parse_program(mut self) -> Result<Program, Vec<Diagnostic>> {
        let mut budget: Option<BudgetDecl> = None;
        let mut flash_budget: Option<BudgetDecl> = None;
        let mut ops_budget: Option<OpsBudgetDecl> = None;
        let mut consts = Vec::new();
        let mut devices = Vec::new();
        let mut functions = Vec::new();

        self.skip_separators();
        while !self.is_eof() {
            match self.peek_kind() {
                TokenKind::Budget => match self.parse_any_budget() {
                    Ok(ParsedBudget::Ram(decl)) => {
                        if budget.is_some() {
                            self.errors.push(Diagnostic::new(
                                DiagnosticKind::Parse,
                                "duplicate `budget ram` declaration (only one is allowed per module)",
                                Some(decl.span),
                            ));
                        } else {
                            budget = Some(decl);
                        }
                    }
                    Ok(ParsedBudget::Flash(decl)) => {
                        if flash_budget.is_some() {
                            self.errors.push(Diagnostic::new(
                                DiagnosticKind::Parse,
                                "duplicate `budget flash` declaration",
                                Some(decl.span),
                            ));
                        } else {
                            flash_budget = Some(decl);
                        }
                    }
                    Ok(ParsedBudget::Ops(decl)) => {
                        if ops_budget.is_some() {
                            self.errors.push(Diagnostic::new(
                                DiagnosticKind::Parse,
                                "duplicate `budget ops` declaration",
                                Some(decl.span),
                            ));
                        } else {
                            ops_budget = Some(decl);
                        }
                    }
                    Err(d) => {
                        self.errors.push(d);
                        self.sync_top_level();
                    }
                },
                TokenKind::Const => match self.parse_const() {
                    Ok(c) => consts.push(c),
                    Err(d) => {
                        self.errors.push(d);
                        self.sync_top_level();
                    }
                },
                TokenKind::Device => match self.parse_device() {
                    Ok(dev) => devices.push(dev),
                    Err(d) => {
                        self.errors.push(d);
                        self.sync_top_level();
                    }
                },
                TokenKind::Fn => match self.parse_function() {
                    Ok(f) => functions.push(f),
                    Err(d) => {
                        self.errors.push(d);
                        self.sync_top_level();
                    }
                },
                _ => {
                    let tok = self.peek().clone();
                    self.errors.push(
                        Diagnostic::new(
                            DiagnosticKind::Parse,
                            format!(
                                "expected top-level declaration (`budget`, `const`, `device`, or `fn`), found {}",
                                token_desc(&tok.kind)
                            ),
                            Some(tok.span),
                        )
                        .with_help("AZAAB programs require a `budget ram = ...` header and `fn main()` entry point"),
                    );
                    self.sync_top_level();
                }
            }
            self.skip_separators();
        }

        let budget = match budget {
            Some(b) => b,
            None => {
                self.errors.push(
                    Diagnostic::new(
                        DiagnosticKind::Parse,
                        "missing mandatory `budget ram = <INT> <B|KiB|MiB|GiB>` declaration",
                        None,
                    )
                    .with_help("add e.g. `budget ram = 512 B` at the top of the file"),
                );
                return Err(self.errors);
            }
        };

        if !self.errors.is_empty() {
            return Err(self.errors);
        }

        Ok(Program {
            budget,
            flash_budget,
            ops_budget,
            consts,
            devices,
            functions,
        })
    }

    fn parse_any_budget(&mut self) -> Result<ParsedBudget, Diagnostic> {
        let start = self.expect_simple(TokenKind::Budget, "`budget`")?.span;
        if self.match_kind(TokenKind::Ram) {
            return Ok(ParsedBudget::Ram(self.parse_byte_budget(start)?));
        }
        let (kind_name, kind_span) = self.expect_ident("`ram`, `flash`, or `ops`")?;
        match kind_name.as_str() {
            "flash" => Ok(ParsedBudget::Flash(self.parse_byte_budget(start)?)),
            "ops" => {
                self.expect_simple(TokenKind::Eq, "`=`")?;
                let (val_i128, val_span) = match self.advance().clone() {
                    Token {
                        kind: TokenKind::Int(v),
                        span,
                    } => (v, span),
                    other => {
                        return Err(Diagnostic::new(
                            DiagnosticKind::Parse,
                            format!(
                                "expected integer ops budget value, found {}",
                                token_desc(&other.kind)
                            ),
                            Some(other.span),
                        ));
                    }
                };
                if val_i128 <= 0 {
                    return Err(Diagnostic::new(
                        DiagnosticKind::Parse,
                        "ops budget must be a positive integer",
                        Some(val_span),
                    ));
                }
                let max_ops = u64::try_from(val_i128).map_err(|_| {
                    Diagnostic::new(
                        DiagnosticKind::Parse,
                        "ops budget integer overflows u64",
                        Some(val_span),
                    )
                })?;
                Ok(ParsedBudget::Ops(OpsBudgetDecl {
                    max_ops,
                    span: start.merge(val_span),
                }))
            }
            other => Err(Diagnostic::new(
                DiagnosticKind::Parse,
                format!(
                    "unknown budget kind '{}' (expected `ram`, `flash`, or `ops`)",
                    other
                ),
                Some(kind_span),
            )),
        }
    }

    fn parse_byte_budget(&mut self, start: Span) -> Result<BudgetDecl, Diagnostic> {
        self.expect_simple(TokenKind::Eq, "`=`")?;

        let (val_i128, val_span) = match self.advance().clone() {
            Token {
                kind: TokenKind::Int(v),
                span,
            } => (v, span),
            other => {
                return Err(Diagnostic::new(
                    DiagnosticKind::Parse,
                    format!(
                        "expected integer RAM budget value, found {}",
                        token_desc(&other.kind)
                    ),
                    Some(other.span),
                ));
            }
        };

        if val_i128 <= 0 {
            return Err(Diagnostic::new(
                DiagnosticKind::Parse,
                "RAM budget must be a positive integer",
                Some(val_span),
            ));
        }
        let raw_value = u64::try_from(val_i128).map_err(|_| {
            Diagnostic::new(
                DiagnosticKind::Parse,
                "RAM budget integer overflows u64",
                Some(val_span),
            )
        })?;

        let unit_tok = self.advance().clone();
        let (unit, unit_span) = match unit_tok.kind {
            TokenKind::Ident(ref s) => match BudgetUnit::from_str(s) {
                Some(u) => (u, unit_tok.span),
                None => {
                    return Err(Diagnostic::new(
                        DiagnosticKind::Parse,
                        format!(
                            "invalid RAM budget unit '{}' (expected B, KiB, MiB, or GiB)",
                            s
                        ),
                        Some(unit_tok.span),
                    ));
                }
            },
            _ => {
                return Err(Diagnostic::new(
                    DiagnosticKind::Parse,
                    format!(
                        "expected RAM budget unit (B, KiB, MiB, or GiB), found {}",
                        token_desc(&unit_tok.kind)
                    ),
                    Some(unit_tok.span),
                ));
            }
        };

        let bytes = raw_value.checked_mul(unit.multiplier()).ok_or_else(|| {
            Diagnostic::new(
                DiagnosticKind::Parse,
                "RAM budget size overflows 64-bit byte count",
                Some(start.merge(unit_span)),
            )
        })?;

        Ok(BudgetDecl {
            raw_value,
            unit,
            bytes,
            span: start.merge(unit_span),
        })
    }

    fn parse_const(&mut self) -> Result<ConstDecl, Diagnostic> {
        let start = self.expect_simple(TokenKind::Const, "`const`")?.span;
        let (name, _) = self.expect_ident("constant name")?;
        self.expect_simple(TokenKind::Colon, "`:`")?;
        let ty = self.parse_type()?;
        self.expect_simple(TokenKind::Eq, "`=`")?;
        let value = self.parse_expr()?;
        let end = value.span;
        Ok(ConstDecl {
            name,
            ty,
            value,
            span: start.merge(end),
        })
    }

    fn parse_device(&mut self) -> Result<DeviceDecl, Diagnostic> {
        let start = self.expect_simple(TokenKind::Device, "`device`")?.span;
        let (name, _) = self.expect_ident("device name")?;
        self.expect_simple(TokenKind::LBrace, "`{`")?;
        self.skip_separators();

        let mut methods = Vec::new();
        while !matches!(self.peek_kind(), TokenKind::RBrace | TokenKind::Eof) {
            let m_start = self
                .expect_simple(TokenKind::Fn, "`fn` inside device block")?
                .span;
            let (m_name, _) = self.expect_ident("device method name")?;
            let params = self.parse_params()?;
            let ret_type = if self.match_kind(TokenKind::Arrow) {
                self.parse_type()?
            } else {
                Type::Unit
            };
            let end = self.prev_span();
            methods.push(DeviceMethod {
                name: m_name,
                params,
                ret_type,
                span: m_start.merge(end),
            });
            self.skip_separators();
        }
        let end = self.expect_simple(TokenKind::RBrace, "`}`")?.span;
        Ok(DeviceDecl {
            name,
            methods,
            span: start.merge(end),
        })
    }

    fn parse_function(&mut self) -> Result<FunctionDecl, Diagnostic> {
        let start = self.expect_simple(TokenKind::Fn, "`fn`")?.span;
        let (name, _) = self.expect_ident("function name")?;
        let params = self.parse_params()?;
        let ret_type = if self.match_kind(TokenKind::Arrow) {
            self.parse_type()?
        } else {
            Type::Unit
        };
        self.skip_newlines();
        let body = self.parse_block()?;
        let end = body.span;
        Ok(FunctionDecl {
            name,
            params,
            ret_type,
            body,
            span: start.merge(end),
        })
    }

    fn parse_params(&mut self) -> Result<Vec<Param>, Diagnostic> {
        self.expect_simple(TokenKind::LParen, "`(`")?;
        self.skip_newlines();
        let mut params = Vec::new();
        while !matches!(self.peek_kind(), TokenKind::RParen | TokenKind::Eof) {
            let (name, p_start) = self.expect_ident("parameter name")?;
            self.expect_simple(TokenKind::Colon, "`:`")?;
            let ty = self.parse_type()?;
            let p_end = self.prev_span();
            params.push(Param {
                name,
                ty,
                span: p_start.merge(p_end),
            });
            self.skip_newlines();
            if !self.match_kind(TokenKind::Comma) {
                break;
            }
            self.skip_newlines();
        }
        self.expect_simple(TokenKind::RParen, "`)`")?;
        Ok(params)
    }

    fn parse_type(&mut self) -> Result<Type, Diagnostic> {
        if self.match_kind(TokenKind::Amp) {
            let mutable = self.match_kind(TokenKind::Mut);
            let inner = self.parse_type()?;
            return Ok(Type::Ref {
                mutable,
                inner: Box::new(inner),
            });
        }

        if self.match_kind(TokenKind::Tensor) {
            self.expect_simple(TokenKind::LBracket, "`[`")?;
            let (elem_name, elem_span) = self.expect_ident("tensor scalar type")?;
            let elem = ScalarType::from_name(&elem_name).ok_or_else(|| {
                Diagnostic::new(
                    DiagnosticKind::Parse,
                    format!(
                        "unknown tensor element type '{}' (expected bool, t2, i8, f16, i32, u32, or f32)",
                        elem_name
                    ),
                    Some(elem_span),
                )
            })?;

            let mut dims = Vec::new();
            while self.match_kind(TokenKind::Comma) {
                let tok = self.advance().clone();
                match tok.kind {
                    TokenKind::Int(v) if v > 0 => {
                        let dim = usize::try_from(v).map_err(|_| {
                            Diagnostic::new(
                                DiagnosticKind::Parse,
                                "tensor dimension exceeds platform addressable limit",
                                Some(tok.span),
                            )
                        })?;
                        dims.push(dim);
                    }
                    TokenKind::Int(_) => {
                        return Err(Diagnostic::new(
                            DiagnosticKind::Parse,
                            "tensor dimensions must be positive compile-time integers",
                            Some(tok.span),
                        ));
                    }
                    _ => {
                        return Err(Diagnostic::new(
                            DiagnosticKind::Parse,
                            format!(
                                "expected compile-time integer tensor dimension, found {}",
                                token_desc(&tok.kind)
                            ),
                            Some(tok.span),
                        ));
                    }
                }
            }
            if dims.is_empty() {
                return Err(Diagnostic::new(
                    DiagnosticKind::Parse,
                    "tensor type must specify at least one compile-time dimension",
                    Some(elem_span),
                ));
            }
            self.expect_simple(TokenKind::RBracket, "`]`")?;
            return Ok(Type::Tensor { elem, dims });
        }

        let tok = self.advance().clone();
        match tok.kind {
            TokenKind::Ident(ref name) if name == "Hyper" => {
                self.expect_simple(TokenKind::LBracket, "`[`")?;
                let dim_tok = self.advance().clone();
                let bits = match dim_tok.kind {
                    TokenKind::Int(v) if v >= 64 && v % 64 == 0 => {
                        usize::try_from(v).map_err(|_| {
                            Diagnostic::new(
                                DiagnosticKind::Parse,
                                "Hyper bit width overflows usize",
                                Some(dim_tok.span),
                            )
                        })?
                    }
                    _ => {
                        return Err(Diagnostic::new(
                            DiagnosticKind::Parse,
                            "Hyper[N] width must be a positive multiple of 64 (e.g. Hyper[1024])",
                            Some(dim_tok.span),
                        ));
                    }
                };
                self.expect_simple(TokenKind::RBracket, "`]`")?;
                Ok(Type::Hyper { bits })
            }
            TokenKind::Ident(ref name) if name == "StreamTensor" => {
                self.expect_simple(TokenKind::LBracket, "`[`")?;
                let (elem_name, elem_span) = self.expect_ident("stream tensor scalar type")?;
                let elem = ScalarType::from_name(&elem_name).ok_or_else(|| {
                    Diagnostic::new(
                        DiagnosticKind::Parse,
                        format!("unknown StreamTensor element type '{}'", elem_name),
                        Some(elem_span),
                    )
                })?;
                let mut dims = Vec::new();
                while self.match_kind(TokenKind::Comma) {
                    let dt = self.advance().clone();
                    match dt.kind {
                        TokenKind::Int(v) if v > 0 => {
                            dims.push(usize::try_from(v).map_err(|_| {
                                Diagnostic::new(
                                    DiagnosticKind::Parse,
                                    "StreamTensor dimension overflows usize",
                                    Some(dt.span),
                                )
                            })?)
                        }
                        _ => {
                            return Err(Diagnostic::new(
                                DiagnosticKind::Parse,
                                "expected positive integer in StreamTensor[elem, rows, cols, chunk_rows]",
                                Some(dt.span),
                            ));
                        }
                    }
                }
                if dims.len() != 3 {
                    return Err(Diagnostic::new(
                        DiagnosticKind::Parse,
                        "StreamTensor requires exactly 3 dimensions: StreamTensor[elem, rows, cols, chunk_rows]",
                        Some(elem_span),
                    ));
                }
                if dims[2] > dims[0] {
                    return Err(Diagnostic::new(
                        DiagnosticKind::Parse,
                        format!(
                            "StreamTensor chunk_rows ({}) cannot exceed total rows ({})",
                            dims[2], dims[0]
                        ),
                        Some(elem_span),
                    ));
                }
                self.expect_simple(TokenKind::RBracket, "`]`")?;
                Ok(Type::StreamTensor {
                    elem,
                    rows: dims[0],
                    cols: dims[1],
                    chunk_rows: dims[2],
                })
            }
            TokenKind::Ident(ref name) => {
                let scalar = ScalarType::from_name(name).ok_or_else(|| {
                    Diagnostic::new(
                        DiagnosticKind::Parse,
                        format!(
                            "unknown type '{}' (expected bool, t2, i8, f16, i32, u32, f32, or Tensor[...])",
                            name
                        ),
                        Some(tok.span),
                    )
                })?;
                Ok(Type::Scalar(scalar))
            }
            _ => Err(Diagnostic::new(
                DiagnosticKind::Parse,
                format!("expected type annotation, found {}", token_desc(&tok.kind)),
                Some(tok.span),
            )),
        }
    }

    fn parse_block(&mut self) -> Result<Block, Diagnostic> {
        let start = self.expect_simple(TokenKind::LBrace, "`{`")?.span;
        self.skip_separators();
        let mut stmts = Vec::new();
        while !matches!(self.peek_kind(), TokenKind::RBrace | TokenKind::Eof) {
            stmts.push(self.parse_stmt()?);
            self.skip_separators();
        }
        let end = self.expect_simple(TokenKind::RBrace, "`}`")?.span;
        Ok(Block {
            stmts,
            span: start.merge(end),
        })
    }

    fn parse_stmt(&mut self) -> Result<Stmt, Diagnostic> {
        match self.peek_kind() {
            TokenKind::Let => self.parse_let(),
            TokenKind::For => self.parse_for(),
            TokenKind::If => self.parse_if(),
            TokenKind::Par => self.parse_par(),
            TokenKind::Return => self.parse_return(),
            TokenKind::Ident(_) => self.parse_assign_or_expr_stmt(),
            _ => {
                let expr = self.parse_expr()?;
                Ok(Stmt::Expr { expr })
            }
        }
    }

    fn parse_let(&mut self) -> Result<Stmt, Diagnostic> {
        let start = self.expect_simple(TokenKind::Let, "`let`")?.span;
        let mutable = self.match_kind(TokenKind::Mut);
        let (name, _) = self.expect_ident("variable name")?;
        let ty = if self.match_kind(TokenKind::Colon) {
            Some(self.parse_type()?)
        } else {
            None
        };
        self.expect_simple(TokenKind::Eq, "`=`")?;
        let init = self.parse_expr()?;
        let span = start.merge(init.span);
        Ok(Stmt::Let {
            name,
            mutable,
            ty,
            init,
            span,
        })
    }

    fn parse_for(&mut self) -> Result<Stmt, Diagnostic> {
        let start_span = self.expect_simple(TokenKind::For, "`for`")?.span;
        let (var, _) = self.expect_ident("loop variable name")?;
        self.expect_simple(TokenKind::In, "`in`")?;
        let start = self.parse_expr()?;
        self.expect_simple(TokenKind::DotDot, "`..`")?;
        let end = self.parse_expr()?;
        self.skip_newlines();
        let body = self.parse_block()?;
        let span = start_span.merge(body.span);
        Ok(Stmt::For {
            var,
            start,
            end,
            body,
            span,
        })
    }

    fn parse_if(&mut self) -> Result<Stmt, Diagnostic> {
        let start = self.expect_simple(TokenKind::If, "`if`")?.span;
        let cond = self.parse_expr()?;
        self.skip_newlines();
        let then_branch = self.parse_block()?;
        self.skip_newlines();
        let else_branch = if self.match_kind(TokenKind::Else) {
            self.skip_newlines();
            if matches!(self.peek_kind(), TokenKind::If) {
                let nested_if = self.parse_if()?;
                let nested_span = match &nested_if {
                    Stmt::If { span, .. } => *span,
                    _ => unreachable!(),
                };
                Some(Block {
                    stmts: vec![nested_if],
                    span: nested_span,
                })
            } else {
                Some(self.parse_block()?)
            }
        } else {
            None
        };
        let end = else_branch
            .as_ref()
            .map(|b| b.span)
            .unwrap_or(then_branch.span);
        Ok(Stmt::If {
            cond,
            then_branch,
            else_branch,
            span: start.merge(end),
        })
    }

    fn parse_par(&mut self) -> Result<Stmt, Diagnostic> {
        let start = self.expect_simple(TokenKind::Par, "`par`")?.span;
        self.skip_newlines();
        let left = self.parse_block()?;
        self.skip_newlines();
        let right = self.parse_block()?;
        let span = start.merge(right.span);
        Ok(Stmt::Par { left, right, span })
    }

    fn parse_return(&mut self) -> Result<Stmt, Diagnostic> {
        let start = self.expect_simple(TokenKind::Return, "`return`")?.span;
        let value = if matches!(
            self.peek_kind(),
            TokenKind::Newline | TokenKind::Semi | TokenKind::RBrace | TokenKind::Eof
        ) {
            None
        } else {
            Some(self.parse_expr()?)
        };
        let end = value.as_ref().map(|e| e.span).unwrap_or(start);
        Ok(Stmt::Return {
            value,
            span: start.merge(end),
        })
    }

    fn parse_assign_or_expr_stmt(&mut self) -> Result<Stmt, Diagnostic> {
        let expr = self.parse_expr()?;
        if self.match_kind(TokenKind::Eq) {
            let value = self.parse_expr()?;
            let span = expr.span.merge(value.span);
            let target = match expr.kind {
                ExprKind::Var(name) => AssignTarget::Var {
                    name,
                    span: expr.span,
                },
                ExprKind::Index { name, indices } => AssignTarget::Index {
                    name,
                    indices,
                    span: expr.span,
                },
                _ => {
                    return Err(Diagnostic::new(
                        DiagnosticKind::Parse,
                        "invalid assignment target (expected variable or tensor element)",
                        Some(expr.span),
                    ));
                }
            };
            Ok(Stmt::Assign {
                target,
                value,
                span,
            })
        } else {
            Ok(Stmt::Expr { expr })
        }
    }

    fn parse_expr(&mut self) -> Result<Expr, Diagnostic> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> Result<Expr, Diagnostic> {
        let mut left = self.parse_and()?;
        while self.match_kind(TokenKind::PipePipe) {
            let right = self.parse_and()?;
            let span = left.span.merge(right.span);
            left = Expr {
                kind: ExprKind::Binary {
                    op: BinaryOp::Or,
                    left: Box::new(left),
                    right: Box::new(right),
                },
                span,
            };
        }
        Ok(left)
    }

    fn parse_and(&mut self) -> Result<Expr, Diagnostic> {
        let mut left = self.parse_equality()?;
        while self.match_kind(TokenKind::AmpAmp) {
            let right = self.parse_equality()?;
            let span = left.span.merge(right.span);
            left = Expr {
                kind: ExprKind::Binary {
                    op: BinaryOp::And,
                    left: Box::new(left),
                    right: Box::new(right),
                },
                span,
            };
        }
        Ok(left)
    }

    fn parse_equality(&mut self) -> Result<Expr, Diagnostic> {
        let mut left = self.parse_comparison()?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::EqEq => BinaryOp::Eq,
                TokenKind::NotEq => BinaryOp::NotEq,
                _ => break,
            };
            self.advance();
            let right = self.parse_comparison()?;
            let span = left.span.merge(right.span);
            left = Expr {
                kind: ExprKind::Binary {
                    op,
                    left: Box::new(left),
                    right: Box::new(right),
                },
                span,
            };
        }
        Ok(left)
    }

    fn parse_comparison(&mut self) -> Result<Expr, Diagnostic> {
        let mut left = self.parse_additive()?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::Lt => BinaryOp::Lt,
                TokenKind::LtEq => BinaryOp::LtEq,
                TokenKind::Gt => BinaryOp::Gt,
                TokenKind::GtEq => BinaryOp::GtEq,
                _ => break,
            };
            self.advance();
            let right = self.parse_additive()?;
            let span = left.span.merge(right.span);
            left = Expr {
                kind: ExprKind::Binary {
                    op,
                    left: Box::new(left),
                    right: Box::new(right),
                },
                span,
            };
        }
        Ok(left)
    }

    fn parse_additive(&mut self) -> Result<Expr, Diagnostic> {
        let mut left = self.parse_multiplicative()?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::Plus => BinaryOp::Add,
                TokenKind::Minus => BinaryOp::Sub,
                _ => break,
            };
            self.advance();
            let right = self.parse_multiplicative()?;
            let span = left.span.merge(right.span);
            left = Expr {
                kind: ExprKind::Binary {
                    op,
                    left: Box::new(left),
                    right: Box::new(right),
                },
                span,
            };
        }
        Ok(left)
    }

    fn parse_multiplicative(&mut self) -> Result<Expr, Diagnostic> {
        let mut left = self.parse_unary()?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::Star => BinaryOp::Mul,
                TokenKind::Slash => BinaryOp::Div,
                TokenKind::Percent => BinaryOp::Rem,
                _ => break,
            };
            self.advance();
            let right = self.parse_unary()?;
            let span = left.span.merge(right.span);
            left = Expr {
                kind: ExprKind::Binary {
                    op,
                    left: Box::new(left),
                    right: Box::new(right),
                },
                span,
            };
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> Result<Expr, Diagnostic> {
        match self.peek_kind() {
            TokenKind::Minus => {
                let start = self.advance().span;
                let operand = self.parse_unary()?;
                let span = start.merge(operand.span);
                Ok(Expr {
                    kind: ExprKind::Unary {
                        op: UnaryOp::Neg,
                        operand: Box::new(operand),
                    },
                    span,
                })
            }
            TokenKind::Bang => {
                let start = self.advance().span;
                let operand = self.parse_unary()?;
                let span = start.merge(operand.span);
                Ok(Expr {
                    kind: ExprKind::Unary {
                        op: UnaryOp::Not,
                        operand: Box::new(operand),
                    },
                    span,
                })
            }
            TokenKind::Amp => {
                let start = self.advance().span;
                let mutable = self.match_kind(TokenKind::Mut);
                let (name, end) = self.expect_ident("variable name after `&`")?;
                Ok(Expr {
                    kind: ExprKind::Borrow { mutable, name },
                    span: start.merge(end),
                })
            }
            _ => self.parse_postfix(),
        }
    }

    fn parse_postfix(&mut self) -> Result<Expr, Diagnostic> {
        let mut expr = self.parse_primary()?;

        loop {
            match self.peek_kind() {
                TokenKind::LBracket => {
                    self.advance();
                    let mut indices = Vec::new();
                    self.skip_newlines();
                    while !matches!(self.peek_kind(), TokenKind::RBracket | TokenKind::Eof) {
                        indices.push(self.parse_expr()?);
                        self.skip_newlines();
                        if !self.match_kind(TokenKind::Comma) {
                            break;
                        }
                        self.skip_newlines();
                    }
                    let end = self.expect_simple(TokenKind::RBracket, "`]`")?.span;
                    if indices.is_empty() {
                        return Err(Diagnostic::new(
                            DiagnosticKind::Parse,
                            "tensor indexing requires at least one index expression",
                            Some(expr.span.merge(end)),
                        ));
                    }
                    let target_name = match expr.kind {
                        ExprKind::Var(name) => name,
                        _ => {
                            return Err(Diagnostic::new(
                                DiagnosticKind::Parse,
                                "only named tensors can be indexed directly",
                                Some(expr.span),
                            ));
                        }
                    };
                    expr = Expr {
                        kind: ExprKind::Index {
                            name: target_name,
                            indices,
                        },
                        span: expr.span.merge(end),
                    };
                }
                TokenKind::Dot => {
                    self.advance();
                    let (method, _) = self.expect_ident("method name after `.`")?;
                    let args = self.parse_arg_list()?;
                    let end = self.prev_span();
                    let object = match expr.kind {
                        ExprKind::Var(name) => name,
                        _ => {
                            return Err(Diagnostic::new(
                                DiagnosticKind::Parse,
                                "capability method call requires a declared device name",
                                Some(expr.span),
                            ));
                        }
                    };
                    expr = Expr {
                        kind: ExprKind::MethodCall {
                            object,
                            method,
                            args,
                        },
                        span: expr.span.merge(end),
                    };
                }
                TokenKind::LParen => {
                    let args = self.parse_arg_list()?;
                    let end = self.prev_span();
                    let span = expr.span.merge(end);
                    let name = match expr.kind {
                        ExprKind::Var(name) => name,
                        _ => {
                            return Err(Diagnostic::new(
                                DiagnosticKind::Parse,
                                "only named functions or built-ins can be called",
                                Some(expr.span),
                            ));
                        }
                    };
                    expr = self.build_call_expr(name, args, span)?;
                }
                _ => break,
            }
        }

        Ok(expr)
    }

    fn build_call_expr(
        &self,
        name: String,
        args: Vec<Expr>,
        span: Span,
    ) -> Result<Expr, Diagnostic> {
        match name.as_str() {
            "zeros" => {
                if !args.is_empty() {
                    return Err(Diagnostic::new(
                        DiagnosticKind::Type,
                        format!("`zeros()` expects 0 arguments, found {}", args.len()),
                        Some(span),
                    ));
                }
                Ok(Expr {
                    kind: ExprKind::Zeros,
                    span,
                })
            }
            "load" => {
                if args.len() != 1 {
                    return Err(Diagnostic::new(
                        DiagnosticKind::Type,
                        format!(
                            "`load()` expects 1 string path argument, found {}",
                            args.len()
                        ),
                        Some(span),
                    ));
                }
                let path = match &args[0].kind {
                    ExprKind::Str(s) => s.clone(),
                    _ => {
                        return Err(Diagnostic::new(
                            DiagnosticKind::Type,
                            "`load()` argument must be a string literal weight path",
                            Some(args[0].span),
                        ));
                    }
                };
                Ok(Expr {
                    kind: ExprKind::Load(path),
                    span,
                })
            }
            "argmax" => {
                if args.len() != 1 {
                    return Err(Diagnostic::new(
                        DiagnosticKind::Type,
                        format!(
                            "`argmax()` expects 1 tensor reference argument, found {}",
                            args.len()
                        ),
                        Some(span),
                    ));
                }
                let operand = args.into_iter().next().expect("checked length 1");
                Ok(Expr {
                    kind: ExprKind::Argmax(Box::new(operand)),
                    span,
                })
            }
            "tdot" => {
                if args.len() != 3 {
                    return Err(Diagnostic::new(
                        DiagnosticKind::Type,
                        format!(
                            "`tdot(W, row, &x)` expects 3 arguments, found {}",
                            args.len()
                        ),
                        Some(span),
                    ));
                }
                let mut iter = args.into_iter();
                let w_arg = iter.next().expect("arg 0");
                let row = iter.next().expect("arg 1");
                let input = iter.next().expect("arg 2");
                let weights = match w_arg.kind {
                    ExprKind::Var(w_name) => w_name,
                    _ => {
                        return Err(Diagnostic::new(
                            DiagnosticKind::Type,
                            "`tdot()` first argument must be a named 2D `Tensor[t2, R, C]`",
                            Some(w_arg.span),
                        ));
                    }
                };
                Ok(Expr {
                    kind: ExprKind::Tdot {
                        weights,
                        row: Box::new(row),
                        input: Box::new(input),
                    },
                    span,
                })
            }
            "tmatvec" => {
                if args.len() != 3 {
                    return Err(Diagnostic::new(
                        DiagnosticKind::Type,
                        format!(
                            "`tmatvec(W, &x, &mut out)` expects 3 arguments, found {}",
                            args.len()
                        ),
                        Some(span),
                    ));
                }
                let mut iter = args.into_iter();
                let w_arg = iter.next().expect("arg 0");
                let input = iter.next().expect("arg 1");
                let output = iter.next().expect("arg 2");
                let weights = match w_arg.kind {
                    ExprKind::Var(w_name) => w_name,
                    _ => {
                        return Err(Diagnostic::new(
                            DiagnosticKind::Type,
                            "`tmatvec()` first argument must be a named 2D `Tensor[t2, R, C]`",
                            Some(w_arg.span),
                        ));
                    }
                };
                Ok(Expr {
                    kind: ExprKind::Tmatvec {
                        weights,
                        input: Box::new(input),
                        output: Box::new(output),
                    },
                    span,
                })
            }
            "clamp" => {
                if args.len() != 3 {
                    return Err(Diagnostic::new(
                        DiagnosticKind::Type,
                        format!(
                            "`clamp(val, lo, hi)` expects 3 arguments, found {}",
                            args.len()
                        ),
                        Some(span),
                    ));
                }
                let mut iter = args.into_iter();
                let value = iter.next().expect("arg 0");
                let lo = iter.next().expect("arg 1");
                let hi = iter.next().expect("arg 2");
                Ok(Expr {
                    kind: ExprKind::Clamp {
                        value: Box::new(value),
                        lo: Box::new(lo),
                        hi: Box::new(hi),
                    },
                    span,
                })
            }
            "tmatvec_lut" => {
                if args.len() != 3 {
                    return Err(Diagnostic::new(
                        DiagnosticKind::Type,
                        format!(
                            "`tmatvec_lut(W, &x, &mut out)` expects 3 arguments, found {}",
                            args.len()
                        ),
                        Some(span),
                    ));
                }
                let mut iter = args.into_iter();
                let w_arg = iter.next().expect("arg 0");
                let input = iter.next().expect("arg 1");
                let output = iter.next().expect("arg 2");
                let weights = match w_arg.kind {
                    ExprKind::Var(w_name) => w_name,
                    _ => {
                        return Err(Diagnostic::new(
                            DiagnosticKind::Type,
                            "`tmatvec_lut()` first argument must be a named 2D `Tensor[t2, R, C]`",
                            Some(w_arg.span),
                        ));
                    }
                };
                Ok(Expr {
                    kind: ExprKind::TmatvecLut {
                        weights,
                        input: Box::new(input),
                        output: Box::new(output),
                    },
                    span,
                })
            }
            "stream_matvec" => {
                if args.len() != 3 {
                    return Err(Diagnostic::new(
                        DiagnosticKind::Type,
                        format!(
                            "`stream_matvec(W, &x, &mut out)` expects 3 arguments, found {}",
                            args.len()
                        ),
                        Some(span),
                    ));
                }
                let mut iter = args.into_iter();
                let w_arg = iter.next().expect("arg 0");
                let input = iter.next().expect("arg 1");
                let output = iter.next().expect("arg 2");
                let weights = match w_arg.kind {
                    ExprKind::Var(w_name) => w_name,
                    _ => {
                        return Err(Diagnostic::new(
                            DiagnosticKind::Type,
                            "`stream_matvec()` first argument must be a named `StreamTensor[t2, R, C, chunk]`",
                            Some(w_arg.span),
                        ));
                    }
                };
                Ok(Expr {
                    kind: ExprKind::StreamMatvec {
                        weights,
                        input: Box::new(input),
                        output: Box::new(output),
                    },
                    span,
                })
            }
            "hbind" => {
                if args.len() != 3 {
                    return Err(Diagnostic::new(
                        DiagnosticKind::Type,
                        format!(
                            "`hbind(&a, &b, &mut out)` expects 3 arguments, found {}",
                            args.len()
                        ),
                        Some(span),
                    ));
                }
                let mut iter = args.into_iter();
                Ok(Expr {
                    kind: ExprKind::Hbind {
                        a: Box::new(iter.next().expect("arg 0")),
                        b: Box::new(iter.next().expect("arg 1")),
                        output: Box::new(iter.next().expect("arg 2")),
                    },
                    span,
                })
            }
            "hpermute" => {
                if args.len() != 3 {
                    return Err(Diagnostic::new(
                        DiagnosticKind::Type,
                        format!(
                            "`hpermute(&a, shift, &mut out)` expects 3 arguments, found {}",
                            args.len()
                        ),
                        Some(span),
                    ));
                }
                let mut iter = args.into_iter();
                Ok(Expr {
                    kind: ExprKind::Hpermute {
                        a: Box::new(iter.next().expect("arg 0")),
                        shift: Box::new(iter.next().expect("arg 1")),
                        output: Box::new(iter.next().expect("arg 2")),
                    },
                    span,
                })
            }
            "hsim" => {
                if args.len() != 2 {
                    return Err(Diagnostic::new(
                        DiagnosticKind::Type,
                        format!("`hsim(&a, &b)` expects 2 arguments, found {}", args.len()),
                        Some(span),
                    ));
                }
                let mut iter = args.into_iter();
                Ok(Expr {
                    kind: ExprKind::Hsim {
                        a: Box::new(iter.next().expect("arg 0")),
                        b: Box::new(iter.next().expect("arg 1")),
                    },
                    span,
                })
            }
            "hset" => {
                if args.len() != 3 {
                    return Err(Diagnostic::new(
                        DiagnosticKind::Type,
                        format!(
                            "`hset(&mut a, idx, bit)` expects 3 arguments, found {}",
                            args.len()
                        ),
                        Some(span),
                    ));
                }
                let mut iter = args.into_iter();
                Ok(Expr {
                    kind: ExprKind::Hset {
                        target: Box::new(iter.next().expect("arg 0")),
                        idx: Box::new(iter.next().expect("arg 1")),
                        bit: Box::new(iter.next().expect("arg 2")),
                    },
                    span,
                })
            }
            "i8" | "i32" | "u32" | "f32" | "f16" | "t2" | "bool" => {
                if args.len() != 1 {
                    return Err(Diagnostic::new(
                        DiagnosticKind::Type,
                        format!(
                            "scalar cast `{}(...)` expects 1 argument, found {}",
                            name,
                            args.len()
                        ),
                        Some(span),
                    ));
                }
                let target = ScalarType::from_name(&name).expect("matched scalar cast name");
                let operand = args.into_iter().next().expect("checked length 1");
                Ok(Expr {
                    kind: ExprKind::Cast {
                        target,
                        operand: Box::new(operand),
                    },
                    span,
                })
            }
            _ => Ok(Expr {
                kind: ExprKind::Call { name, args },
                span,
            }),
        }
    }

    fn parse_arg_list(&mut self) -> Result<Vec<Expr>, Diagnostic> {
        self.expect_simple(TokenKind::LParen, "`(`")?;
        self.skip_newlines();
        let mut args = Vec::new();
        while !matches!(self.peek_kind(), TokenKind::RParen | TokenKind::Eof) {
            args.push(self.parse_expr()?);
            self.skip_newlines();
            if !self.match_kind(TokenKind::Comma) {
                break;
            }
            self.skip_newlines();
        }
        self.expect_simple(TokenKind::RParen, "`)`")?;
        Ok(args)
    }

    fn parse_primary(&mut self) -> Result<Expr, Diagnostic> {
        let tok = self.advance().clone();
        match tok.kind {
            TokenKind::Int(v) => Ok(Expr {
                kind: ExprKind::Int(v),
                span: tok.span,
            }),
            TokenKind::Float(v) => Ok(Expr {
                kind: ExprKind::Float(v),
                span: tok.span,
            }),
            TokenKind::True => Ok(Expr {
                kind: ExprKind::Bool(true),
                span: tok.span,
            }),
            TokenKind::False => Ok(Expr {
                kind: ExprKind::Bool(false),
                span: tok.span,
            }),
            TokenKind::Str(s) => Ok(Expr {
                kind: ExprKind::Str(s),
                span: tok.span,
            }),
            TokenKind::Ident(name) => Ok(Expr {
                kind: ExprKind::Var(name),
                span: tok.span,
            }),
            TokenKind::LParen => {
                let inner = self.parse_expr()?;
                self.expect_simple(TokenKind::RParen, "`)`")?;
                Ok(inner)
            }
            other => Err(Diagnostic::new(
                DiagnosticKind::Parse,
                format!("expected expression, found {}", token_desc(&other)),
                Some(tok.span),
            )),
        }
    }

    fn expect_ident(&mut self, what: &str) -> Result<(String, Span), Diagnostic> {
        let tok = self.advance().clone();
        match tok.kind {
            TokenKind::Ident(s) => Ok((s, tok.span)),
            other => Err(Diagnostic::new(
                DiagnosticKind::Parse,
                format!("expected {}, found {}", what, token_desc(&other)),
                Some(tok.span),
            )),
        }
    }

    fn expect_simple(&mut self, expected: TokenKind, label: &str) -> Result<Token, Diagnostic> {
        if *self.peek_kind() == expected {
            Ok(self.advance().clone())
        } else {
            let tok = self.peek().clone();
            Err(Diagnostic::new(
                DiagnosticKind::Parse,
                format!("expected {}, found {}", label, token_desc(&tok.kind)),
                Some(tok.span),
            ))
        }
    }

    fn match_kind(&mut self, expected: TokenKind) -> bool {
        if *self.peek_kind() == expected {
            self.advance();
            true
        } else {
            false
        }
    }

    fn skip_newlines(&mut self) {
        while matches!(self.peek_kind(), TokenKind::Newline) {
            self.advance();
        }
    }

    fn skip_separators(&mut self) {
        while matches!(self.peek_kind(), TokenKind::Newline | TokenKind::Semi) {
            self.advance();
        }
    }

    fn sync_top_level(&mut self) {
        while !self.is_eof() {
            match self.peek_kind() {
                TokenKind::Budget | TokenKind::Const | TokenKind::Device | TokenKind::Fn => break,
                _ => {
                    self.advance();
                }
            }
        }
    }

    fn peek(&self) -> &Token {
        self.tokens
            .get(self.pos)
            .unwrap_or_else(|| self.tokens.last().expect("EOF token present"))
    }

    fn peek_kind(&self) -> &TokenKind {
        &self.peek().kind
    }

    fn prev_span(&self) -> Span {
        if self.pos > 0 {
            self.tokens[self.pos - 1].span
        } else {
            Span::default()
        }
    }

    fn advance(&mut self) -> &Token {
        let idx = self.pos;
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        &self.tokens[idx]
    }

    fn is_eof(&self) -> bool {
        matches!(self.peek_kind(), TokenKind::Eof)
    }
}

fn token_desc(kind: &TokenKind) -> String {
    match kind {
        TokenKind::Budget => "`budget`".to_string(),
        TokenKind::Ram => "`ram`".to_string(),
        TokenKind::Const => "`const`".to_string(),
        TokenKind::Device => "`device`".to_string(),
        TokenKind::Fn => "`fn`".to_string(),
        TokenKind::Let => "`let`".to_string(),
        TokenKind::Mut => "`mut`".to_string(),
        TokenKind::For => "`for`".to_string(),
        TokenKind::In => "`in`".to_string(),
        TokenKind::If => "`if`".to_string(),
        TokenKind::Else => "`else`".to_string(),
        TokenKind::Par => "`par`".to_string(),
        TokenKind::Return => "`return`".to_string(),
        TokenKind::True => "`true`".to_string(),
        TokenKind::False => "`false`".to_string(),
        TokenKind::Tensor => "`Tensor`".to_string(),
        TokenKind::Ident(s) => format!("identifier `{}`", s),
        TokenKind::Int(v) => format!("integer `{}`", v),
        TokenKind::Float(v) => format!("float `{}`", v),
        TokenKind::Str(s) => format!("string \"{}\"", s),
        TokenKind::LParen => "`(`".to_string(),
        TokenKind::RParen => "`)`".to_string(),
        TokenKind::LBrace => "`{`".to_string(),
        TokenKind::RBrace => "`}`".to_string(),
        TokenKind::LBracket => "`[`".to_string(),
        TokenKind::RBracket => "`]`".to_string(),
        TokenKind::Colon => "`:`".to_string(),
        TokenKind::Semi => "`;`".to_string(),
        TokenKind::Comma => "`,`".to_string(),
        TokenKind::Dot => "`.`".to_string(),
        TokenKind::DotDot => "`..`".to_string(),
        TokenKind::Arrow => "`->`".to_string(),
        TokenKind::Eq => "`=`".to_string(),
        TokenKind::EqEq => "`==`".to_string(),
        TokenKind::NotEq => "`!=`".to_string(),
        TokenKind::Lt => "`<`".to_string(),
        TokenKind::LtEq => "`<=`".to_string(),
        TokenKind::Gt => "`>`".to_string(),
        TokenKind::GtEq => "`>=`".to_string(),
        TokenKind::Plus => "`+`".to_string(),
        TokenKind::Minus => "`-`".to_string(),
        TokenKind::Star => "`*`".to_string(),
        TokenKind::Slash => "`/`".to_string(),
        TokenKind::Percent => "`%`".to_string(),
        TokenKind::Amp => "`&`".to_string(),
        TokenKind::AmpAmp => "`&&`".to_string(),
        TokenKind::PipePipe => "`||`".to_string(),
        TokenKind::Bang => "`!`".to_string(),
        TokenKind::Newline => "newline".to_string(),
        TokenKind::Eof => "end of file".to_string(),
    }
}
