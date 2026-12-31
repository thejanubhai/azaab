use std::fmt;

use crate::diagnostics::Span;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScalarType {
    Bool,
    T2,
    I8,
    F16,
    I32,
    U32,
    F32,
}

impl ScalarType {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "bool" => Some(Self::Bool),
            "t2" => Some(Self::T2),
            "i8" => Some(Self::I8),
            "f16" => Some(Self::F16),
            "i32" => Some(Self::I32),
            "u32" => Some(Self::U32),
            "f32" => Some(Self::F32),
            _ => None,
        }
    }

    pub fn byte_size(self) -> usize {
        match self {
            Self::Bool | Self::T2 | Self::I8 => 1,
            Self::F16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::T2 => "t2",
            Self::I8 => "i8",
            Self::F16 => "f16",
            Self::I32 => "i32",
            Self::U32 => "u32",
            Self::F32 => "f32",
        }
    }

    pub fn c_type(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::T2 => "int8_t",
            Self::I8 => "int8_t",
            Self::F16 => "float",
            Self::I32 => "int32_t",
            Self::U32 => "uint32_t",
            Self::F32 => "float",
        }
    }

    pub fn is_integer(self) -> bool {
        matches!(self, Self::T2 | Self::I8 | Self::I32 | Self::U32)
    }

    pub fn is_float(self) -> bool {
        matches!(self, Self::F16 | Self::F32)
    }

    pub fn is_numeric(self) -> bool {
        self.is_integer() || self.is_float()
    }
}

impl fmt::Display for ScalarType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Type {
    Unit,
    Scalar(ScalarType),
    Tensor {
        elem: ScalarType,
        dims: Vec<usize>,
    },
    /// Fixed-width binary hypervector for Hyperdimensional Computing (HDC / VSA).
    Hyper {
        bits: usize,
    },
    /// Flash-paged ternary matrix streamed through a fixed chunk scratchpad buffer.
    /// Occupies `0 B` permanent Data RAM; runtime scratchpad is `chunk_rows * ceil(cols / 4)`.
    StreamTensor {
        elem: ScalarType,
        rows: usize,
        cols: usize,
        chunk_rows: usize,
    },
    Ref {
        mutable: bool,
        inner: Box<Type>,
    },
}

impl Type {
    pub fn element_count(&self) -> usize {
        match self {
            Self::Tensor { dims, .. } => dims
                .iter()
                .copied()
                .fold(1usize, |acc, d| acc.saturating_mul(d)),
            Self::Hyper { bits } => *bits,
            Self::StreamTensor { rows, cols, .. } => rows.saturating_mul(*cols),
            Self::Scalar(_) => 1,
            Self::Unit | Self::Ref { .. } => 0,
        }
    }

    /// Data RAM byte footprint.
    /// References occupy 0 extra Data RAM bytes; `t2` tensors pack 4 elements per byte (I2_S).
    /// `StreamTensor` lives in Flash/SSD storage and reports only its streaming row-chunk buffer.
    pub fn byte_size(&self) -> usize {
        match self {
            Self::Unit | Self::Ref { .. } => 0,
            Self::Scalar(s) => s.byte_size(),
            Self::Hyper { bits } => bits.div_ceil(8),
            Self::StreamTensor {
                elem: ScalarType::T2,
                cols,
                chunk_rows,
                ..
            } => chunk_rows.saturating_mul(cols.div_ceil(4)),
            Self::StreamTensor {
                elem,
                cols,
                chunk_rows,
                ..
            } => chunk_rows.saturating_mul(cols.saturating_mul(elem.byte_size())),
            Self::Tensor {
                elem: ScalarType::T2,
                dims,
            } => {
                let count = dims
                    .iter()
                    .copied()
                    .fold(1usize, |acc, d| acc.saturating_mul(d));
                count.div_ceil(4)
            }
            Self::Tensor { elem, dims } => {
                let count = dims
                    .iter()
                    .copied()
                    .fold(1usize, |acc, d| acc.saturating_mul(d));
                count.saturating_mul(elem.byte_size())
            }
        }
    }

    /// Total Flash / ROM byte footprint for constants.
    pub fn flash_bytes(&self) -> usize {
        match self {
            Self::StreamTensor {
                elem: ScalarType::T2,
                rows,
                cols,
                ..
            } => rows.saturating_mul(*cols).div_ceil(4),
            Self::StreamTensor {
                elem, rows, cols, ..
            } => rows.saturating_mul(*cols).saturating_mul(elem.byte_size()),
            other => other.byte_size(),
        }
    }

    pub fn is_ref(&self) -> bool {
        matches!(self, Self::Ref { .. })
    }

    pub fn is_tensor(&self) -> bool {
        matches!(self, Self::Tensor { .. })
    }

    pub fn as_tensor(&self) -> Option<(ScalarType, &[usize])> {
        match self {
            Self::Tensor { elem, dims } => Some((*elem, dims.as_slice())),
            _ => None,
        }
    }

    pub fn strip_ref(&self) -> &Type {
        match self {
            Self::Ref { inner, .. } => inner.as_ref(),
            other => other,
        }
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unit => f.write_str("()"),
            Self::Scalar(s) => write!(f, "{}", s),
            Self::Tensor { elem, dims } => {
                write!(f, "Tensor[{}", elem)?;
                for d in dims {
                    write!(f, ", {}", d)?;
                }
                f.write_str("]")
            }
            Self::Hyper { bits } => write!(f, "Hyper[{}]", bits),
            Self::StreamTensor {
                elem,
                rows,
                cols,
                chunk_rows,
            } => write!(
                f,
                "StreamTensor[{}, {}, {}, {}]",
                elem, rows, cols, chunk_rows
            ),
            Self::Ref { mutable, inner } => {
                if *mutable {
                    write!(f, "&mut {}", inner)
                } else {
                    write!(f, "&{}", inner)
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetUnit {
    B,
    KiB,
    MiB,
    GiB,
}

impl BudgetUnit {
    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "B" => Some(Self::B),
            "KiB" => Some(Self::KiB),
            "MiB" => Some(Self::MiB),
            "GiB" => Some(Self::GiB),
            _ => None,
        }
    }

    pub fn multiplier(self) -> u64 {
        match self {
            Self::B => 1,
            Self::KiB => 1024,
            Self::MiB => 1024 * 1024,
            Self::GiB => 1024 * 1024 * 1024,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::B => "B",
            Self::KiB => "KiB",
            Self::MiB => "MiB",
            Self::GiB => "GiB",
        }
    }
}

#[derive(Debug, Clone)]
pub struct BudgetDecl {
    pub raw_value: u64,
    pub unit: BudgetUnit,
    pub bytes: u64,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct ConstDecl {
    pub name: String,
    pub ty: Type,
    pub value: Expr,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct Param {
    pub name: String,
    pub ty: Type,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct DeviceMethod {
    pub name: String,
    pub params: Vec<Param>,
    pub ret_type: Type,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct DeviceDecl {
    pub name: String,
    pub methods: Vec<DeviceMethod>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct FunctionDecl {
    pub name: String,
    pub params: Vec<Param>,
    pub ret_type: Type,
    pub body: Block,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct OpsBudgetDecl {
    pub max_ops: u64,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct Program {
    pub budget: BudgetDecl,
    pub flash_budget: Option<BudgetDecl>,
    pub ops_budget: Option<OpsBudgetDecl>,
    pub consts: Vec<ConstDecl>,
    pub devices: Vec<DeviceDecl>,
    pub functions: Vec<FunctionDecl>,
}

#[derive(Debug, Clone)]
pub struct Block {
    pub stmts: Vec<Stmt>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub enum AssignTarget {
    Var {
        name: String,
        span: Span,
    },
    Index {
        name: String,
        indices: Vec<Expr>,
        span: Span,
    },
}

#[derive(Debug, Clone)]
pub enum Stmt {
    Let {
        name: String,
        mutable: bool,
        ty: Option<Type>,
        init: Expr,
        span: Span,
    },
    Assign {
        target: AssignTarget,
        value: Expr,
        span: Span,
    },
    For {
        var: String,
        start: Expr,
        end: Expr,
        body: Block,
        span: Span,
    },
    If {
        cond: Expr,
        then_branch: Block,
        else_branch: Option<Block>,
        span: Span,
    },
    Par {
        left: Block,
        right: Block,
        span: Span,
    },
    Return {
        value: Option<Expr>,
        span: Span,
    },
    Expr {
        expr: Expr,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Eq,
    NotEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    And,
    Or,
}

impl BinaryOp {
    pub fn symbol(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
            Self::Rem => "%",
            Self::Eq => "==",
            Self::NotEq => "!=",
            Self::Lt => "<",
            Self::LtEq => "<=",
            Self::Gt => ">",
            Self::GtEq => ">=",
            Self::And => "&&",
            Self::Or => "||",
        }
    }

    pub fn is_comparison(self) -> bool {
        matches!(
            self,
            Self::Eq | Self::NotEq | Self::Lt | Self::LtEq | Self::Gt | Self::GtEq
        )
    }

    pub fn is_logical(self) -> bool {
        matches!(self, Self::And | Self::Or)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Not,
}

#[derive(Debug, Clone)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub enum ExprKind {
    Int(i128),
    Float(f64),
    Bool(bool),
    Str(String),
    Var(String),
    Borrow {
        mutable: bool,
        name: String,
    },
    Index {
        name: String,
        indices: Vec<Expr>,
    },
    Binary {
        op: BinaryOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },
    Unary {
        op: UnaryOp,
        operand: Box<Expr>,
    },
    Call {
        name: String,
        args: Vec<Expr>,
    },
    MethodCall {
        object: String,
        method: String,
        args: Vec<Expr>,
    },
    Cast {
        target: ScalarType,
        operand: Box<Expr>,
    },
    Zeros,
    Load(String),
    Argmax(Box<Expr>),
    /// Native multiplication-free 1.58-bit BitNet ternary dot product: `tdot(W, row, &x) -> i32`.
    Tdot {
        weights: String,
        row: Box<Expr>,
        input: Box<Expr>,
    },
    /// Fused zero-allocation BitNet matrix-vector multiply: `tmatvec(W, &x, &mut out)`.
    Tmatvec {
        weights: String,
        input: Box<Expr>,
        output: Box<Expr>,
    },
    /// Branchless safe integer clamp: `clamp(val, lo, hi) -> i32`.
    Clamp {
        value: Box<Expr>,
        lo: Box<Expr>,
        hi: Box<Expr>,
    },
    /// Explicit T-MAC 256-entry table-lookup ternary matrix-vector multiply.
    TmatvecLut {
        weights: String,
        input: Box<Expr>,
        output: Box<Expr>,
    },
    /// Bounded Flash/SSD-paged ternary matrix-vector multiply.
    StreamMatvec {
        weights: String,
        input: Box<Expr>,
        output: Box<Expr>,
    },
    /// Hyperdimensional Computing (HDC) bitwise XOR bind: `hbind(&a, &b, &mut out)`.
    Hbind {
        a: Box<Expr>,
        b: Box<Expr>,
        output: Box<Expr>,
    },
    /// Hyperdimensional cyclic bit-rotate permute: `hpermute(&a, shift, &mut out)`.
    Hpermute {
        a: Box<Expr>,
        shift: Box<Expr>,
        output: Box<Expr>,
    },
    /// Hyperdimensional Hamming distance similarity: `hsim(&a, &b) -> u32`.
    Hsim {
        a: Box<Expr>,
        b: Box<Expr>,
    },
    /// Set a single bit inside a hypervector: `hset(&mut a, idx, bit)`.
    Hset {
        target: Box<Expr>,
        idx: Box<Expr>,
        bit: Box<Expr>,
    },
}
